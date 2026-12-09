#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0j_zero_a2a.py -- does torch_npu HCCL all_to_all_single accept 0-row tensors / all-zero split sizes?"""
import os
import hashlib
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
        dist.init_process_group("gloo", rank=rank, world_size=world)
        dev = torch.device("npu")
        opt = ProcessGroupHCCL.Options()
        gw = dist.new_group(list(range(world)), backend="hccl", pg_options=opt)
        dist.all_reduce(torch.zeros(1, dtype=torch.float32, device=dev), group=gw)
        torch.npu.synchronize()
        M = 16
        # test 1: all ranks 0 rows, splits all 0
        a = torch.empty((0, M), dtype=torch.int32, device=dev)
        b = torch.empty((0, M), dtype=torch.int32, device=dev)
        z = [0] * world
        ok1 = False
        try:
            dist.all_to_all_single(b, a, output_split_sizes=z, input_split_sizes=z, group=gw)
            torch.npu.synchronize()
            ok1 = True
            print("[r%d] test1 all-zero rows OK" % rank, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("[r%d] test1 all-zero rows FAILED: %r" % (rank, exc), flush=True)
        # test 2: pair (0,4): rank 0 sends 3 rows to rank4, rank4 sends 0 rows to rank0; others 0/0
        # rank r's twin is r^4; each rank sends to twin slot
        peer = rank ^ 4
        cnt_mr = 3 if rank == 0 else 0
        cnt_th = 3 if rank == 4 else 0
        in_sp = [0] * world
        in_sp[peer] = cnt_mr
        out_sp = [0] * world
        out_sp[peer] = cnt_th
        send = torch.full((cnt_mr, M), 100 + rank, dtype=torch.int32, device=dev)
        recv = torch.empty((cnt_th, M), dtype=torch.int32, device=dev)
        ok2 = False
        try:
            dist.all_to_all_single(recv, send, output_split_sizes=out_sp, input_split_sizes=in_sp, group=gw)
            torch.npu.synchronize()
            if rank == 4:
                ok2 = bool(torch.all(recv == 100 + 0).item()) and recv.shape[0] == 3
            elif rank == 0:
                ok2 = recv.shape[0] == 0
            else:
                ok2 = recv.shape[0] == 0
            print("[r%d] test2 asymmetric 0/%d OK=%s recv_shape=%s" % (rank, cnt_mr, ok2, tuple(recv.shape)), flush=True)
        except Exception as exc:  # noqa: BLE001
            print("[r%d] test2 asymmetric FAILED: %r" % (rank, exc), flush=True)
        # test 3: output shape 1 but splits all zero? (does torch validate shape vs split sum)
        ok3 = None
        try:
            o = torch.empty((1, M), dtype=torch.int32, device=dev)
            i = torch.empty((0, M), dtype=torch.int32, device=dev)
            dist.all_to_all_single(o, i, output_split_sizes=z, input_split_sizes=z, group=gw)
            torch.npu.synchronize()
            ok3 = "accepted"
        except Exception as exc:  # noqa: BLE001
            ok3 = "rejected:%s" % str(exc)[:100]
        if rank == 0:
            print("[r%d] test3 output-shape-1-with-zero-splits: %s" % (rank, ok3), flush=True)
        q.put(("r%d" % rank, bool(ok1 and ok2)))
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
            k, v = q.get(timeout=60)
            ok += int(v)
        except Exception as exc:  # noqa: BLE001
            print("parent wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=10)
    print("UB_M0J verdict=%s ok_ranks=%d/8" % ("PASS" if ok == 8 else "FAIL", ok), flush=True)


if __name__ == "__main__":
    main()
