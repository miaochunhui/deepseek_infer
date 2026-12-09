#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0c_multisrc.py -- isolate the multi-source block-addressing behaviour of ub_scatter with ub_ep's exact shapes.

8 ranks = 2 boards x 4. Each board runs the same experiment independently:
  cb=100, M=1032 bf16 rows (2064-byte rows). Rank s (brank) sends to each dst d a deterministic count
  CNT[s][d] rows (sum <= 90); row (s->d, pos) is filled with unique values encoding (s, d, pos, j) and is written
  to dst's buffer at row index s*cb + pos (byte offset (s*cb+pos)*M*2). After a global barrier every rank reads its own
  buffer blocks A[s, :CNT[s][brank]] and verifies every row exactly.
Run: MASTER_PORT=29721 PYTHONPATH=/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950:$PYTHONPATH python3 -u ub_m0c_multisrc.py
"""
import datetime
import os
import traceback

CNT = [[16, 10, 22, 12], [11, 28, 18, 23], [21, 12, 16, 18], [13, 14, 14, 19]]


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def worker(rank: int, world: int, q) -> None:
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
        import torch
        import torch_npu  # noqa: F401
        import torch.distributed as dist
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL
        torch.npu.set_device(0)
        dist.init_process_group("gloo", rank=rank, world_size=world)

        def mk(ranks):
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(list(ranks), backend="hccl", pg_options=opt)
            if rank in ranks:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=g)
                torch.npu.synchronize()
            return g

        gA = mk([0, 1, 2, 3]); gB = mk([4, 5, 6, 7])
        board, brank = rank // 4, rank % 4
        bg = gA if board == 0 else gB
        S, cb, M, blocks = 4, int(os.environ.get("M0C_CB", "100")), int(os.environ.get("M0C_M", "1032")), int(os.environ.get("M0C_BLOCKS", "32"))
        dev = torch.device("npu")
        import deep_ep
        from deep_ep import _C
        sym = torch.zeros((2 * S * cb, M), dtype=torch.bfloat16, device=dev)
        gname = bg._get_backend(torch.device("npu")).get_hccl_comm_name(brank)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(gname, sym.data_ptr(), sym.numel() * 2, brank, S,
                                                      "ubm0c/%s/%d/%d" % (os.environ.get("MASTER_PORT", "0"), board, brank), True)]
        # build rows: for each dst d: CNT[brank][d] rows, value = (brank*1000 + d*100000 + pos)*1000 + j (exact in bf16? use int16-exact ints: keep values < 2048 not possible for 60 rows*1032) -> use float32 view trick:
        # fill each row with a unique float32 pattern stored in a bf16 tensor via .view(torch.bfloat16) of an int16 tensor: value = int16((brank<<12) | (d<<10) | (pos<<4) | (j&15))
        total = sum(CNT[brank])
        src = torch.empty((total, M), dtype=torch.bfloat16, device=dev)
        src_i16 = src.view(torch.int16)
        d_list, off_list = [], []
        cur = 0
        for d in range(S):
            for p in range(CNT[brank][d]):
                tag = ((brank & 0xF) << 12) | ((cur & 0xF) << 8) | ((d & 0xF) << 4) | (p & 0xF)
                src_i16[cur, :] = tag
                # make rows unique beyond the 16-bit tag using head element
                src_i16[cur, 0] = (p * 256 + cur) & 0x7FFF
                d_list.append(d); off_list.append((brank * cb + p) * M * 2)
                cur += 1
        d_t = torch.tensor(d_list, dtype=torch.int64, device=dev)
        off_t = torch.tensor(off_list, dtype=torch.int64, device=dev)
        pp_t = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        _C.ub_scatter_probe(src.data_ptr(), d_t.data_ptr(), off_t.data_ptr(), pp_t.data_ptr(), total, M * 2, blocks)
        torch.npu.synchronize()
        dist.barrier()  # gloo barrier across both boards; per-board independence guaranteed by separate buffers
        torch.npu.synchronize()
        A = sym[: S * cb].view(S, cb, M).view(torch.int16)
        bad = []
        cur = 0
        for s in range(S):
            n_exp = CNT[s][brank]
            # recompute sender s's row layout
            row = 0
            ok_rows = 0
            pat = []
            for d in range(S):
                for p in range(CNT[s][d]):
                    if d == brank:
                        got = A[s, p]
                        tag = ((s & 0xF) << 12) | ((row & 0xF) << 8) | ((d & 0xF) << 4) | (p & 0xF)
                        body_n = int((got[1:] == tag).sum().item())
                        body_len = M - 1
                        full = body_n == body_len
                        head_ok = int(got[0].item()) == ((p * 256 + row) & 0x7FFF)
                        if full and head_ok:
                            ok_rows += 1
                            pat.append("O")
                        else:
                            pat.append("x%d" % (body_n * 100 // body_len))   # percent of words landed
                    row += 1
            if ok_rows != n_exp:
                bad.append("s%d: %d/%d rows ok [%s]" % (s, ok_rows, n_exp, " ".join(pat)))
            else:
                bad_pat = None
        status = "all_blocks_exact" if not bad else " | ".join(bad)
        print("[%s r%d] board=%d brank=%d sent=%d %s" % (now(), rank, board, brank, total, status), flush=True)
        q.put(("r%d" % rank, not bad))
        dist.barrier()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main() -> None:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=180)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    ok = sum(1 for v in res.values() if v)
    print("UB_M0C verdict=%s ok_ranks=%d/8" % ("PASS" if ok == 8 else "FAIL", ok), flush=True)


if __name__ == "__main__":
    main()
