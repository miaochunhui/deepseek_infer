#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0d_fence.py -- isolate ub_signal / ub_wait (epoch flags) on the 4-rank board groups.

Each rank: allocates sym [2*S*cb + 8, M] bf16, acquires UB_MEM channels, launches ub_signal(epoch=7) + ub_wait(epoch=7),
then (after sync) prints the flag row (uint64 per source slot at row 2*S*cb, 64-byte stride).
Run: MASTER_PORT=29761 PYTHONPATH=/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950:$PYTHONPATH python3 -u ub_m0d_fence.py
"""
import datetime
import os
import traceback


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
        S, cb, M = 4, 100, 1280
        dev = torch.device("npu")
        import deep_ep
        from deep_ep import _C
        sym = torch.zeros((2 * S * cb + 8, M), dtype=torch.bfloat16, device=dev)
        gname = bg._get_backend(torch.device("npu")).get_hccl_comm_name(brank)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(gname, sym.data_ptr(), sym.numel() * 2, brank, S,
                                                      "ubm0d/%s/%d/%d" % (os.environ.get("MASTER_PORT", "0"), board, brank), True)]
        pp_t = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        flags_off = 2 * S * cb * M * 2
        t0 = datetime.datetime.now()
        _C.ub_signal(pp_t.data_ptr(), flags_off, brank, S, 7)
        if os.environ.get("M0D_NOWAIT") == "1":
            torch.npu.synchronize()
            import time
            time.sleep(1.5)
        else:
            _C.ub_wait(sym.data_ptr() + flags_off, S, 7, 50000000)     # bounded spins (~seconds) to observe raw flags
            torch.npu.synchronize()
        flags_row = sym.view(torch.int64)[2 * S * cb]        # first row of flags area: M bf16 = M/4 int64 -> 64B stride = 8 int64
        vals = [int(flags_row[s * 8].item()) for s in range(S)]
        dt = (datetime.datetime.now() - t0).total_seconds()
        print("[%s r%d] board=%d brank=%d flags=%s dt=%.2fs %s" % (now(), rank, board, brank, vals, dt,
              "OK" if all(v == 7 for v in vals) else "INCOMPLETE"), flush=True)
        q.put(("r%d" % rank, all(v == 7 for v in vals)))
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
            k, v = q.get(timeout=120)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=10)
    ok = sum(1 for v in res.values() if v)
    print("UB_M0D verdict=%s ok_ranks=%d/8" % ("PASS" if ok == 8 else "FAIL", ok), flush=True)


if __name__ == "__main__":
    main()
