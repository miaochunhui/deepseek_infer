#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0h_remote_dma.py -- 4-rank probe: can aclrtMemcpy (DMA engine) write straight into the UB_MEM
remote symmetric window VA returned by HcclChannelGetRemoteMems? Correctness + throughput."""
import datetime
import os
import time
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
        dev = torch.device("npu")
        opt = ProcessGroupHCCL.Options()
        bg = dist.new_group([0, 1, 2, 3], backend="hccl", pg_options=opt)
        dist.all_reduce(torch.zeros(1, dtype=torch.float32, device=dev), group=bg)
        torch.npu.synchronize()
        from deep_ep import _C
        S = 4
        # 4 segments of 16 MiB region so each test has room
        seg_bytes = 16 * 1024 * 1024
        num_bytes = S * seg_bytes + 4096
        sym_ptr = int(_C.ub_ep_alloc(num_bytes, True))
        torch.npu.synchronize()
        gname = bg._get_backend(dev).get_hccl_comm_name(rank)
        tag = "ubm0h/%s/%d" % (os.environ.get("MASTER_PORT", "0"), rank)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(gname, sym_ptr, num_bytes, rank, S, tag, True)]
        torch.npu.synchronize()
        # each rank writes to its peer (rank+1)%4's segment [rank] (unique destination per src)
        dst = (rank + 1) % S
        dst_off = rank * seg_bytes
        remote_ptr = peer_ptrs[dst] + dst_off
        ok_dma = True
        # correctness small + medium
        for mb in (1, 8):
            nbytes = mb * 1024 * 1024
            n = nbytes // 4
            src = torch.full((n,), 1000 + rank * 100 + mb, dtype=torch.int32, device=dev)
            torch.npu.synchronize()
            try:
                _C.ub_ep_d2d_copy(remote_ptr, src.data_ptr(), nbytes)
                torch.npu.synchronize()
            except Exception as exc:  # noqa: BLE001
                ok_dma = False
                print("[%s r%d] DMA write %dMB to peer %d FAILED: %r" % (now(), rank, mb, dst, exc), flush=True)
                break
        dist.barrier(group=bg)
        if ok_dma:
            # each rank reads its own buffer segment written by src=(rank-1)%S at offset src*seg_bytes
            srcrank = (rank - 1) % S
            for mb in (1, 8):
                nbytes = mb * 1024 * 1024
                n = nbytes // 4
                back = torch.zeros((n,), dtype=torch.int32, device=dev)
                _C.ub_ep_d2d_copy(back.data_ptr(), sym_ptr + srcrank * seg_bytes, nbytes)
                torch.npu.synchronize()
                exp = 1000 + srcrank * 100 + mb
                good = bool(torch.all(back == exp).item())
                print("[%s r%d] readback from src r%d %dMB exact=%s" % (now(), rank, srcrank, mb, good), flush=True)
                if not good:
                    ok_dma = False
        # throughput: 8MB copy to remote UB window (sync API wall time)
        if ok_dma:
            nbytes = 8 * 1024 * 1024
            src = torch.ones((nbytes // 4,), dtype=torch.int32, device=dev)
            torch.npu.synchronize()
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                _C.ub_ep_d2d_copy(remote_ptr, src.data_ptr(), nbytes)
                ts.append(time.perf_counter() - t0)
            dist.barrier(group=bg)
            med = sorted(ts)[2]
            print("[%s r%d] remote aclrtMemcpy 8MB: median %.3f ms (%.1f GB/s) samples_ms=%s" % (
                now(), rank, med * 1000, nbytes / med / 1e9, [round(x * 1000, 3) for x in ts]), flush=True)
        # local d2d async? not exposed yet
        try:
            _C.ub_ep_release(tag)
            _C.ub_ep_free(sym_ptr)
        except Exception:  # noqa: BLE001
            pass
        dist.barrier(group=bg)
        q.put(("r%d" % rank, bool(ok_dma)))
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main() -> None:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 4, q)) for r in range(4)]
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=90)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=10)
    ok = sum(1 for v in res.values() if v)
    print("UB_M0H verdict=%s ok_ranks=%d/4" % ("PASS" if ok == 4 else "FAIL", ok), flush=True)


if __name__ == "__main__":
    main()
