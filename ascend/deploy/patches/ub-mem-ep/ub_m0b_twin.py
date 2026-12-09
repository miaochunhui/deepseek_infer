#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0b_twin.py -- M0b: cross-board twin exchange smoke (rank r <-> rank r^4) for the UB_MEM EP operator.

Tests, on 8 ranks split into 4 twin pairs [(0,4),(1,5),(2,6),(3,7)] plus the two 4-rank board groups:
  1. correctness of a full-duplex twin exchange via `all_to_all_single` on the 2-rank twin HCCL subgroup;
  2. correctness of `dist.isend/irecv` between twins (on the twin subgroup);
  3. rough host-observed latency of each (50 iters, C=64 rows x 7186 bf16 = 919 KB per direction).

Run: MASTER_PORT=29691 python3 -u ub_m0b_twin.py   (no PYTHONPATH override needed; plain torch_npu + gloo default)
"""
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

        def mk_and_warm(ranks):
            t0 = time.time()
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(list(ranks), backend="hccl", pg_options=opt)
            if rank in ranks:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=g)
                torch.npu.synchronize()
            if rank == ranks[0]:
                print("[%s r%d] group %s created+warmed %.2fs" % (now(), rank, ranks, time.time() - t0), flush=True)
            return g

        # 4 twin pairs, then the two boards (every rank calls new_group in the same order)
        twins = {r: mk_and_warm([r, r + 4]) for r in range(4)}
        gA = mk_and_warm([0, 1, 2, 3])
        gB = mk_and_warm([4, 5, 6, 7])
        board = rank // 4
        brank = rank % 4
        tg = twins[brank]
        peer = rank ^ 4
        dev = torch.device("npu")

        C, M = 64, 7186
        torch.manual_seed(7000 + rank)
        send = torch.randn(C, M, dtype=torch.float32).to(torch.bfloat16)
        recv = torch.empty(C, M, dtype=torch.bfloat16, device=dev)
        send_d = send.to(dev)

        # 1) twin all_to_all_single
        dist.all_to_all_single(recv, send_d, group=tg)
        torch.npu.synchronize()
        obj = [None, None]
        dist.all_gather_object(obj, {"rank": rank, "rows": send.view(torch.uint16).numpy().tobytes()} if False else rank, group=tg)
        # exact byte check without pickling bf16: exchange expected via a second a2a on a 1-D view? simplest: sha256 via all_gather_object
        import hashlib
        digest = hashlib.sha256(open("/dev/null", "rb").read()).hexdigest()  # placeholder to keep imports local
        dist.all_gather_object(obj, {"rank": rank, "sum": float(send.float().sum().item()), "sq": float((send.float() ** 2).sum().item())}, group=tg)
        exp = [o for o in obj if o["rank"] == peer][0]
        got = recv.float().cpu()
        ok_sum = abs(float(got.sum().item()) - exp["sum"]) < 1e-2 * max(1.0, abs(exp["sum"]))
        ok_sq = abs(float((got * got).sum().item()) - exp["sq"]) < 1e-2 * max(1.0, abs(exp["sq"]))
        a2a_ok = ok_sum and ok_sq
        # latency
        t0 = time.perf_counter()
        iters = 50
        for i in range(iters):
            dist.all_to_all_single(recv, send_d, group=tg)
        torch.npu.synchronize()
        a2a_ms = (time.perf_counter() - t0) * 1000 / iters

        # 2) isend / irecv between twins
        recv2 = torch.empty(C, M, dtype=torch.bfloat16, device=dev)
        reqs = [dist.P2POp(dist.isend, send_d, peer, group=tg), dist.P2POp(dist.irecv, recv2, peer, group=tg)]
        for w in dist.batch_isend_irecv(reqs):
            w.wait()
        torch.npu.synchronize()
        recv.copy_(recv2)
        got2 = recv.float().cpu()
        p2p_ok = abs(float(got2.sum().item()) - exp["sum"]) < 1e-2 * max(1.0, abs(exp["sum"])) and \
            abs(float((got2 * got2).sum().item()) - exp["sq"]) < 1e-2 * max(1.0, abs(exp["sq"]))
        t0 = time.perf_counter()
        for i in range(iters):
            reqs = [dist.P2POp(dist.isend, send_d, peer, group=tg), dist.P2POp(dist.irecv, recv2, peer, group=tg)]
            for w in dist.batch_isend_irecv(reqs):
                w.wait()
        torch.npu.synchronize()
        p2p_ms = (time.perf_counter() - t0) * 1000 / iters

        # 3) 1-row tiny message latency (dispatch metadata style)
        tiny = torch.zeros(1, 128, dtype=torch.bfloat16, device=dev)
        tr = torch.empty_like(tiny)
        for _ in range(5):
            reqs = [dist.P2POp(dist.isend, tiny, peer, group=tg), dist.P2POp(dist.irecv, tr, peer, group=tg)]
            for w in dist.batch_isend_irecv(reqs):
                w.wait()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for i in range(iters):
            reqs = [dist.P2POp(dist.isend, tiny, peer, group=tg), dist.P2POp(dist.irecv, tr, peer, group=tg)]
            for w in dist.batch_isend_irecv(reqs):
                w.wait()
        torch.npu.synchronize()
        tiny_ms = (time.perf_counter() - t0) * 1000 / iters

        print("[%s r%d] twin=%d a2a[C=%d,M=%d]=%.3f ms ok=%s | p2p=%.3f ms ok=%s | p2p_tiny=%.3f ms" % (
            now(), rank, peer, C, M, a2a_ms, a2a_ok, p2p_ms, p2p_ok, tiny_ms), flush=True)
        q.put(("r%d" % rank, bool(a2a_ok and p2p_ok)))
        dist.barrier()
        dist.destroy_process_group()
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
    print("UB_M0B verdict=%s ok_ranks=%d/8" % ("PASS" if ok == 8 else "FAIL", ok), flush=True)


if __name__ == "__main__":
    main()
