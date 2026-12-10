#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline 8-rank test of DeepInfer DP decode graph-size consensus helper.

Runs gloo-only (no NPU), monkeypatches PG/环境 to route through a gloo world group, and
verifies `worker.dp_graph_consensus_total_q` returns the DP-group MAX for every rank and
that every rank maps to the same cuda graph bucket (including placeholder local_q=1).

Verdict: DEEPINFER_DP_CONSENSUS_TEST verdict=PASS|FAIL ranks=8 cases=N
"""
from __future__ import annotations

import os
import sys
import traceback

import torch
import torch.distributed as dist


def worker(rank, world, port, out_q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["RANK"] = str(rank)
        dist.init_process_group("gloo", rank=rank, world_size=world)
        for p in ("/home/mch/dev/DeepInfer", "/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import deepinfer  # noqa: F401
        from deepinfer import envs
        from deepinfer.model_executor.parallel_utils import parallel_state as ps
        from deepinfer.worker.cuda_graph_runner import build_graph_batch_sizes
        from deepinfer.worker.worker import dp_graph_consensus_total_q

        # route helper through our raw gloo world group
        ps.PG.cpu_data_parallel_group = staticmethod(lambda: dist.group.WORLD)
        ps.PG.data_parallel_group = staticmethod(lambda: dist.group.WORLD)
        envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = True
        batches = build_graph_batch_sizes(32, 8)
        from bisect import bisect_left

        cases = [
            [4, 4, 4, 4, 1, 1, 1, 1],
            [1, 2, 3, 4, 4, 3, 2, 1],
            [32, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ]
        failures = []
        for ci, values in enumerate(cases):
            local = values[rank]
            got = dp_graph_consensus_total_q(local)
            exp = max(values)
            bucket = batches[bisect_left(batches, max(local, got))]
            # gather bucket across ranks to verify identical selection
            b = torch.tensor([bucket], dtype=torch.int64)
            allb = [torch.zeros(1, dtype=torch.int64) for _ in range(world)]
            dist.all_gather(allb, b)
            bucket_set = {int(x.item()) for x in allb}
            if got != exp:
                failures.append("case%d local=%d got=%d exp=%d" % (ci, local, got, exp))
            if bucket_set != {batches[bisect_left(batches, exp)]}:
                failures.append("case%d buckets=%r" % (ci, sorted(bucket_set)))
        out_q.put((rank, failures))
        if rank == 0:
            pass
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        traceback.print_exc()
        out_q.put((rank, ["exception:" + traceback.format_exc().splitlines()[-1][:200]]))


def main():
    import multiprocessing as mp

    world = 8
    port = int(os.environ.get("CONSENSUS_TEST_PORT", "30581"))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, world, port, q)) for r in range(world)]
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            r, f = q.get(timeout=120)
            res[r] = f
        except Exception as exc:  # noqa: BLE001
            print("queue wait failed", exc)
            break
    for p in ps:
        p.join(timeout=15)
    failures = [f for fs in res.values() for f in fs]
    ok = len(res) == world and not failures
    print("DEEPINFER_DP_CONSENSUS_TEST verdict=%s ranks=%d/%d cases=4 failures=%r ts=%s"
          % ("PASS" if ok else "FAIL", len(res), world, failures[:5],
             __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z")))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
