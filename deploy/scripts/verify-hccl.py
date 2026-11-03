#!/usr/bin/env python3
"""多 rank HCCL 验证：建 gloo 默认组 + hccl 子组，allreduce 后核对结果 == rank 数。

用法：python3 scripts/verify-hccl.py --ranks 8
判定行：ALLREDUCE value=<x> ranks=<n> verdict=PASS|FAIL（每 rank 一行）
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pathlib
import sys


def worker(rank: int, world: int, port: int) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", str(rank))
    import torch
    import torch.distributed as dist

    try:
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
    except Exception:  # noqa: BLE001
        pass
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.new_group(list(range(world)), backend="hccl")
    x = torch.ones(4, dtype=torch.float32, device="npu")
    dist.all_reduce(x, group=group)
    torch.npu.synchronize()
    value = float(x.cpu()[0])
    print("ALLREDUCE value=%.1f ranks=%d verdict=%s rank=%d"
          % (value, world, "PASS" if abs(value - world) < 1e-3 else "FAIL", rank), flush=True)
    dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser(description="多 rank HCCL allreduce 验证")
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--port", type=int, default=30011)
    args = ap.parse_args()
    if args.ranks < 2:
        print("HCCL verdict=INVALID reason=ranks<2")
        return 2
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(r, args.ranks, args.port)) for r in range(args.ranks)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    print("HCCL verdict=%s ranks=%d failed=%s" % ("PASS" if not failed else "FAIL", args.ranks, failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
