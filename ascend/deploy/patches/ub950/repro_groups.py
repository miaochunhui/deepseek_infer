#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""repro_groups.py -- does pre-creating several HCCL groups before the first collective stall 8-rank bring-up
on the 4P+4P 950PR box? PHASES=A,B,C,D selects what to run (each phase adds to the previous ones):

  A: one 8-rank hccl group, no options           -> new_group + allreduce (same shape as verify-hccl.py)
  B: one more 8-rank hccl group WITH ProcessGroupHCCL.Options, warmed immediately
  C: pre-create 8 singleton groups + one 8-rank group + a second 8-rank group (DeepInfer pattern), THEN warm
  D: (fresh state) interleaved: create 8-rank group -> warm -> create 2nd -> warm -> singletons (create+warm)
Run:  source deepinfer-env.sh; HCCL_CONNECT_TIMEOUT=30 PHASES=A,B,C python3 repro_groups.py
Every step prints one flushed line per rank with elapsed seconds; parent prints REPRO verdict=PASS|FAIL phase=...
"""
import multiprocessing as mp
import os
import sys
import time
import traceback
import datetime


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def worker(rank: int, world: int, phases: list[str], q) -> None:
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29541")
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
        if os.environ.get("REPRO_CONNECT_TIMEOUT"):
            os.environ.setdefault("HCCL_CONNECT_TIMEOUT", os.environ["REPRO_CONNECT_TIMEOUT"])
        import torch
        import torch_npu  # noqa: F401
        import torch.distributed as dist
        torch.npu.set_device(0)
        dist.init_process_group("gloo", rank=rank, world_size=world)

        def log(*a):
            if rank == 0:
                print("[%s r%d]" % (now(), rank), *a, flush=True)

        def mk(ranks, opts=None):
            if opts is None:
                return dist.new_group(list(ranks), backend="hccl")   # exactly like verify-hccl.py
            return dist.new_group(list(ranks), backend="hccl", pg_options=opts)

        def warm(g, name, log_all=False):
            t = time.time()
            print("[%s r%d] warm start %s" % (now(), rank, name), flush=True)
            dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=g)
            torch.npu.synchronize()
            print("[%s r%d] warm done  %s %.2fs" % (now(), rank, name, time.time() - t), flush=True)

        allr = list(range(world))
        last = "init"
        for ph in phases:
            if ph == "A":
                last = "A_world_plain"
                t = time.time(); g = mk(allr, None); log("A new_group %.2fs" % (time.time() - t)); warm(g, last)
            elif ph == "B":
                from torch_npu._C._distributed_c10d import ProcessGroupHCCL
                last = "B_world_options"
                opt = ProcessGroupHCCL.Options(); g = mk(allr, opt); warm(g, last)
            elif ph.startswith("C"):
                from torch_npu._C._distributed_c10d import ProcessGroupHCCL
                last = "C_precreate"
                t = time.time()
                opt = ProcessGroupHCCL.Options()
                singles = [mk([i], opt) for i in range(world)]
                g_world = mk(allr, opt)
                g_big2 = mk(allr, opt)
                log("C pre-created %d groups in %.2fs (8 singletons + world + big2)" % (world + 2, time.time() - t))
                last = "C_world_after_precreate"; warm(g_world, last)
                last = "C_big2"; warm(g_big2, last)
                last = "C_singletons"
                mine = singles[rank]
                warm(mine, "C_single_own")
            elif ph == "D":
                from torch_npu._C._distributed_c10d import ProcessGroupHCCL
                last = "D_interleaved"
                opt = ProcessGroupHCCL.Options()
                t = time.time(); g1 = mk(allr, opt); log("D new world %.2fs" % (time.time() - t)); warm(g1, "D_world")
                g2 = mk(allr, opt); warm(g2, "D_big2")
                for i in range(world):
                    sg = mk([i], opt)
                    if i == rank:
                        warm(sg, "D_single_own")
                log("D interleaved done")
        log("PHASE_ALL_OK", phases)
        q.put((rank, "OK", last))
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001
        print("[%s r%d] EXC %s: %s" % (now(), rank, type(exc).__name__, str(exc)[:200].replace("\n", " | ")), flush=True)
        q.put((rank, "FAIL:" + type(exc).__name__ + ":" + str(exc)[:120].replace("\n", " "), ""))


def main() -> int:
    phases = [p.strip().upper() for p in os.environ.get("PHASES", "A,B,C").split(",") if p.strip()]
    world = int(os.environ.get("WORLD", "8"))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, phases, q)) for r in range(world)]
    for p in procs:
        p.start()
    results = {}
    t0 = time.time()
    while len(results) < world and time.time() - t0 < 420:
        try:
            rank, status, last = q.get(timeout=5)
            results[rank] = (status, last)
        except Exception:  # noqa: BLE001
            if not any(p.is_alive() for p in procs):
                break
    alive = [i for i, p in enumerate(procs) if p.is_alive()]
    bad = {r: s for r, (s, _l) in results.items() if s != "OK"}
    ok = (len(results) == world and not bad)   # children may still be inside dist.destroy_process_group(); not a failure
    print("REPRO verdict=%s phases=%s world=%d wall_s=%.1f reported=%d bad=%s hung_ranks=%s last_ok=%s" % (
        "PASS" if ok else "FAIL", ",".join(phases), world, time.time() - t0, len(results),
        ",".join("%d=%s" % (r, s) for r, s in sorted(bad.items())) or "-", alive or "-",
        ",".join(sorted({l for s, l in results.values() if l})) or "-"), flush=True)
    for i, p in enumerate(procs):
        if p.is_alive():
            p.kill()
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
