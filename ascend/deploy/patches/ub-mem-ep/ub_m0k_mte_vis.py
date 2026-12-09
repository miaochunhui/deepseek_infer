#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0k_mte_vis.py -- focused check: MTE segment copy with device-computed dynamic counts + auto fence +
async D2D pull-in, NO host sync between write and read. Compare MTE vs SIMT."""
import os
import traceback


def worker(rank, world, q):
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
        dev = torch.device("npu")
        dist.init_process_group("gloo", rank=rank, world_size=world)
        opt = ProcessGroupHCCL.Options()
        boards = []
        for b in range(2):
            g = dist.new_group([b * 4 + i for i in range(4)], backend="hccl", pg_options=opt)
            if rank // 4 == b:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device=dev), group=g)
                torch.npu.synchronize()
            boards.append(g)
        board, brank = rank // 4, rank % 4
        bg = boards[board]
        from deep_ep import _C
        S, M = 4, 512
        rb = M * 2
        cb = 256
        capA = S * cb
        capB = 8
        num_bytes = (capA + capB) * rb
        sym_ptr = int(_C.ub_ep_alloc(num_bytes, True))
        torch.npu.synchronize()
        gname = bg._get_backend(dev).get_hccl_comm_name(brank)
        tag = "ubm0k/%d/%d/%d" % (os.getpid(), board, brank)
        pp = [int(x) for x in _C.ub_ep_acquire(gname, sym_ptr, num_bytes, brank, S, tag, True)]
        torch.npu.synchronize()
        pp_dev = torch.tensor(pp, dtype=torch.int64, device=dev)
        flags_off = (capA + capB) * rb
        epoch = torch.zeros((1,), dtype=torch.int64, device=dev)
        ok = True
        for label, fn in (("mte", _C.ub_copy_segments), ("simt", _C.ub_copy_simt)):
            for rnd in range(5):
                counts_host = [40, 25, 0, 15] if rnd % 2 == 0 else [15, 40, 25, 0]
                R = sum(counts_host)
                counts = torch.tensor(counts_host, dtype=torch.int64, device=dev)
                src_off = torch.cumsum(counts, 0) - counts
                dst_rank = torch.arange(S, dtype=torch.int64, device=dev)
                dst_row = torch.full((S,), brank * cb, dtype=torch.int64, device=dev)
                src = (torch.arange(R, dtype=torch.int64, device=dev) + rank * 100000).to(torch.int32)
                src = src.unsqueeze(1).expand(R, M // 2).contiguous()
                out = torch.zeros((S * cb, M // 2), dtype=torch.int32, device=dev)
                dist.barrier(group=bg)
                fn(src.data_ptr(), src_off.data_ptr(), dst_rank.data_ptr(), dst_row.data_ptr(),
                   counts.data_ptr(), pp_dev.data_ptr(), S, rb, 56)
                _C.ub_signal_auto(pp_dev.data_ptr(), flags_off, brank, S, epoch.data_ptr())
                _C.ub_wait_auto(sym_ptr + flags_off, S, epoch.data_ptr(), 2000000000)
                _C.ub_ep_d2d_copy_async(out.data_ptr(), sym_ptr, S * cb * rb)
                torch.npu.synchronize()
                out_v = out.view(S * cb, M // 2)
                g = True
                # my buffer is destination rank brank: source s's segment brank (counts_host[brank]) landed in
                # block [s*cb : s*cb + counts_host[brank])
                c = counts_host[brank]
                off = int(src_off[brank].item())
                for s in range(S):
                    src_rank = board * 4 + s
                    if c > 0:
                        exp = torch.arange(off, off + c, dtype=torch.int64, device=dev) + src_rank * 100000
                        exp = exp.to(torch.int32).unsqueeze(1).expand(c, M // 2)
                        got = out_v[s * cb:s * cb + c]
                        if not torch.equal(got, exp):
                            g = False
                ok = ok and g
                if rank in (0, 4):
                    print("[r%d] %s round=%d exact=%s" % (rank, label, rnd, g), flush=True)
        q.put(("r%d" % rank, bool(ok)))
        _C.ub_ep_release(tag)
        _C.ub_ep_free(sym_ptr)
        dist.barrier()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    for p in ps:
        p.start()
    ok = 0
    for _ in ps:
        try:
            k, v = q.get(timeout=180)
            ok += int(v)
        except Exception as exc:  # noqa: BLE001
            print("wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=10)
    print("UB_M0K verdict=%s ok_ranks=%d/8" % ("PASS" if ok == 8 else "FAIL", ok), flush=True)


if __name__ == "__main__":
    main()
