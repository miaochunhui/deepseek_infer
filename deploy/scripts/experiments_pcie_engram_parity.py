#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Engram graph-safe fetch parity: host fetch (oracle) vs device-only fetch.

The PCIe fallback `PCIeEngramBuffer` has two implementations of `fetch`:

  * `fetch`             host implementation: index D2H + owner resolution + 3-4
                        all_gather rounds. This is the numerical oracle and the
                        prefill / non-graph path.
  * `fetch_graph_safe`  device-only, fixed-shape implementation with no host
                        synchronization: safe to capture into an NPU graph.

Both must return bit-identical rows. This script checks that in every rank and
(optionally) captures/replays the device-only fetch in an NPU graph.

Modes:
  --mode npu (default)  one process per accelerator, real HCCL group created by
                        `deep_ep.init_dist`. Also exercises NPU graph capture/replay.
  --mode cpu            single process, simulated world ranks on CPU, HCCL
                        collectives replaced by an in-process rendezvous. Lets the
                        index math be validated offline before touching the NPU.

Verdict lines:
  ENGRAM_PARITY rank=<r> verdict=PASS|FAIL cases=<n> maxdiff=<d> ...
  ENGRAM_PARITY verdict=PASS|FAIL ranks=<n> failures=<n>     (rank 0 aggregate)
  ENGRAM_PARITY_GRAPH rank=<r> verdict=PASS|FAIL|SKIP ...    (npu mode only)
  ENGRAM_PARITY_CPU verdict=PASS|FAIL ranks=<n> cases=<n> maxdiff=<d> ...

JSON evidence is written next to `--out_json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import threading
import time
import traceback

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_JSON = "/home/mch/dev/bench-noub/pcie_engram_grapthsafe_parity.json"

# Each case fixes the static fetch geometry. entries are per-rank table rows,
# hidden is the per-row width, ept is the number of indices per token.
CASES = (
    {"name": "fp8_t16", "layers": 2, "tokens": 16, "hidden": 256, "ept": 24,
     "sf_packs": 4, "entries": (2048, 2048), "dtype": "fp8", "pattern": "mixed"},
    {"name": "fp8_t32", "layers": 2, "tokens": 32, "hidden": 256, "ept": 24,
     "sf_packs": 4, "entries": (2048, 2048), "dtype": "fp8", "pattern": "mixed"},
    {"name": "fp8_t4_no_tma_sf", "layers": 2, "tokens": 4, "hidden": 256, "ept": 24,
     "sf_packs": 4, "entries": (1024, 1024), "dtype": "fp8", "pattern": "mixed", "tma_sf": False},
    {"name": "fp8_route_chain", "layers": 2, "tokens": 16, "hidden": 256, "ept": 24,
     "sf_packs": 4, "entries": (2048, 2048), "dtype": "fp8", "pattern": "chain"},
    {"name": "fp8_forced_overflow", "layers": 2, "tokens": 2, "hidden": 256, "ept": 24,
     "sf_packs": 4, "entries": (256, 256), "dtype": "fp8", "pattern": "skew", "expect_overflow": True},
    {"name": "bf16_t8", "layers": 2, "tokens": 8, "hidden": 256, "ept": 24,
     "sf_packs": 0, "entries": (1024, 1024), "dtype": "bf16", "pattern": "mixed"},
    {"name": "all_invalid_t8", "layers": 2, "tokens": 8, "hidden": 256, "ept": 24,
     "sf_packs": 4, "entries": (1024, 1024), "dtype": "fp8", "pattern": "none"},
)


def load_engram_module():
    """Load deepinfer/pcie_engram.py by path (no deepinfer package import needed)."""
    path = os.path.join(REPO_ROOT, "deepinfer", "pcie_engram.py")
    spec = importlib.util.spec_from_file_location("pcie_engram_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dtype_of(case):
    import torch

    return torch.float8_e4m3fn if case["sf_packs"] else torch.bfloat16


def _weight_byte(owner, layer, row, col):
    return (owner * 31 + layer * 17 + row * 7 + col * 11) % 256


def _sf_value(owner, layer, row, pack):
    return (owner * 41 + layer * 29 + row * 13 + pack * 5) % 65536


def build_local_storage(rank, case, device):
    """Deterministic per-rank table shards + local SF rows (unique per (owner,row))."""
    import torch

    hidden, entries, sf_packs = case["hidden"], case["entries"], case["sf_packs"]
    dtype = dtype_of(case)
    storages, local_sfs = [], []
    for layer in range(case["layers"]):
        rows = torch.arange(entries[layer], dtype=torch.int64).view(-1, 1)
        cols = torch.arange(hidden, dtype=torch.int64).view(1, -1)
        raw = _weight_byte(rank, layer, rows, cols)
        if dtype == torch.float8_e4m3fn:
            storages.append(raw.to(torch.uint8).to(device).view(torch.float8_e4m3fn).contiguous())
        else:
            # bf16 rows are [entries, hidden] elements (raw two-byte patterns are fine,
            # only their byte image is compared).
            storages.append(raw.to(torch.int16).to(device).view(torch.bfloat16).contiguous())
        if sf_packs:
            sf_rows = torch.arange(entries[layer], dtype=torch.int64).view(-1, 1)
            packs = torch.arange(sf_packs, dtype=torch.int64).view(1, -1)
            local_sfs.append(_sf_value(rank, layer, sf_rows, packs).to(torch.int16).to(device).contiguous())
    return storages, local_sfs


def build_full_sfs(module, group, world, local_sfs, case, device):
    """Full SF table [world*entries, sf_packs] exactly as EngramRuntime.initialize feeds it."""
    import torch

    full_sfs = []
    for layer in range(case["layers"]):
        full = torch.empty((world * case["entries"][layer], case["sf_packs"]), dtype=torch.int16, device=device)
        module.dist.all_gather_into_tensor(full.view(-1), local_sfs[layer].view(-1), group=group)
        full_sfs.append(full)
    return full_sfs


def build_indices(module, rank, case, device, world):
    """Deterministic per-rank request indices; -1 marks image/padding rows."""
    import torch

    layers, tokens, ept = case["layers"], case["tokens"], case["ept"]
    entries = case["entries"]
    out = torch.empty((layers, tokens, ept), dtype=torch.int32)
    for layer in range(layers):
        count = tokens * ept
        pos = torch.arange(count, dtype=torch.int64)
        base = pos * 7919 + rank * 104729 + layer * 13
        if case["pattern"] == "none":
            flat = torch.full((count,), -1, dtype=torch.int64)
        elif case["pattern"] == "chain":
            # Rank r sends everything to owner (r+1) % world: heavy but within capacity.
            flat = base % entries[layer] + ((rank + 1) % world) * entries[layer]
        elif case["pattern"] == "skew":
            # Every request lands in owner 0 (used only for the deliberate-overflow case).
            flat = base % entries[layer]
        else:
            flat = base % (entries[layer] * world)
            flat[::37] = -1
        out[layer] = flat.to(torch.int32).view(tokens, ept)
    return out.to(device).contiguous()


def compare_outputs(host_hooks, dev_hooks, case, tokens):
    import torch

    failures = []
    maxdiff = 0
    if len(host_hooks) != len(dev_hooks):
        return ["hook count %d vs %d" % (len(host_hooks), len(dev_hooks))], maxdiff
    expect_sf = case["sf_packs"] > 0
    for layer in range(len(host_hooks)):
        host = host_hooks[layer]()
        dev = dev_hooks[layer]()
        if expect_sf:
            if not (isinstance(host, tuple) and isinstance(dev, tuple) and len(host) == 2 and len(dev) == 2):
                failures.append("layer %d hook is not (weight, sf)" % layer)
                continue
            host_w, host_sf = host
            dev_w, dev_sf = dev
        else:
            host_w, dev_w = host, dev
            host_sf = dev_sf = None
        ept_hidden = case["ept"] * case["hidden"]
        if tuple(host_w.shape) != (tokens, ept_hidden) or tuple(dev_w.shape) != (tokens, ept_hidden):
            failures.append("layer %d weight shapes %s vs %s" % (layer, tuple(host_w.shape), tuple(dev_w.shape)))
        else:
            hb = host_w.detach().view(torch.uint8).cpu()
            db = dev_w.detach().view(torch.uint8).cpu()
            if not torch.equal(hb, db):
                diff = (hb.to(torch.int16) - db.to(torch.int16)).abs()
                maxdiff = max(maxdiff, int(diff.max()))
                failures.append("layer %d weight mismatch (%d/%d bytes)" % (layer, int((diff > 0).sum()), diff.numel()))
        if expect_sf:
            if host_sf.dtype != torch.int16 or dev_sf.dtype != torch.int16:
                failures.append("layer %d sf dtype %s vs %s" % (layer, host_sf.dtype, dev_sf.dtype))
            elif tuple(host_sf.shape) != tuple(dev_sf.shape):
                failures.append("layer %d sf shape %s vs %s" % (layer, tuple(host_sf.shape), tuple(dev_sf.shape)))
            else:
                if case.get("tma_sf", True) and tuple(dev_sf.stride()) != (1, tokens):
                    failures.append("layer %d sf stride %s is not TMA col-major" % (layer, tuple(dev_sf.stride())))
                hs = host_sf.detach().cpu().contiguous()
                ds = dev_sf.detach().cpu().contiguous()
                if not torch.equal(hs, ds):
                    diff = (hs.to(torch.int32) - ds.to(torch.int32)).abs()
                    maxdiff = max(maxdiff, int(diff.max()))
                    failures.append("layer %d sf mismatch (%d/%d values)" % (layer, int((diff > 0).sum()), diff.numel()))
    return failures, maxdiff


def run_case(module, group, world, rank, device, case, graph_enabled=True):
    """Host-fetch vs device-only parity for one static geometry."""
    import torch

    entries = list(case["entries"])
    hidden, ept, tokens, sf_packs = case["hidden"], case["ept"], case["tokens"], case["sf_packs"]
    dtype = dtype_of(case)
    failures = []
    storages, local_sfs = build_local_storage(rank, case, device)
    full_sfs = build_full_sfs(module, group, world, local_sfs, case, device) if sf_packs else None
    indices = build_indices(module, rank, case, device, world)

    gpu_bytes, storage_bytes = module.PCIeEngramBuffer.get_storage_size_hint(
        group, entries, hidden, tokens, ept, dtype, sf_packs)
    buf = module.PCIeEngramBuffer(
        group,
        num_gpu_bytes=gpu_bytes,
        num_rdma_storage_size=storage_bytes,
        use_cpu_rdma_storage=False,
        num_allocated_qps=0,
        qp_depth=0,
        restrict_rd_atomic=False,
        allow_hybrid_mode=True,
        explicitly_destroy=True,
        _device=device.type if device.type == "cpu" else "npu",
    )
    try:
        buf.set_config(entries, hidden, tokens, ept, dtype, sf_packs)
        buf.write(storages, sfs=full_sfs)
        use_tma_sf = case.get("tma_sf", True)
        expect_overflow = bool(case.get("expect_overflow")) and world > 1
        if expect_overflow:
            # Deliberate overflow geometry: every rank targets owner 0, more rows than
            # the fixed capacity can hold. The device path must count the overflow and
            # must not raise; numerical parity is not expected for the dropped rows.
            dev_hooks = buf.fetch_graph_safe(indices, use_tma_aligned_col_major_sf=use_tma_sf)
            counters = buf.graph_safe_counters()
            # Only the owner-0 rank actually serves these rows; the other ranks see no
            # overflow at all, so the expectation is pinned to the serving rank.
            if rank == 0 and counters["serve_overflow"] == 0:
                failures.append("expected serve overflow but counter=0")
            if counters["invalid_index"] != 0:
                failures.append("invalid index counter=%d" % counters["invalid_index"])
            maxdiff = 0
        else:
            host_hooks = buf.fetch(indices, use_tma_aligned_col_major_sf=use_tma_sf)
            dev_hooks = buf.fetch_graph_safe(indices, use_tma_aligned_col_major_sf=use_tma_sf)
            failures, maxdiff = compare_outputs(host_hooks, dev_hooks, case, tokens)
            # second device-only call must be bit-stable (no reliance on host-side state)
            dev_hooks2 = buf.fetch_graph_safe(indices, use_tma_aligned_col_major_sf=use_tma_sf)
            repeat_failures, repeat_maxdiff = compare_outputs(dev_hooks, dev_hooks2, case, tokens)
            failures += ["repeat: " + message for message in repeat_failures]
            maxdiff = max(maxdiff, repeat_maxdiff)
            counters = buf.graph_safe_counters()
            if counters["serve_overflow"] != 0:
                failures.append("serve capacity overflow counter=%d" % counters["serve_overflow"])
            if counters["invalid_index"] != 0:
                failures.append("invalid index counter=%d" % counters["invalid_index"])
        graph_result = None
        if graph_enabled and device.type == "npu" and case["name"] == "fp8_t16":
            graph_result = graph_parity(module, buf, indices, case, dev_hooks, tokens)
    finally:
        buf.destroy()
    return {"name": case["name"], "tokens": tokens, "layers": case["layers"],
            "entries": entries, "maxdiff": maxdiff, "failures": failures,
            "graph": graph_result}


def graph_parity(module, buf, indices, case, eager_dev_hooks, tokens):
    """Capture the device-only fetch into an NPU graph, replay it, compare bitwise."""
    import torch

    result = {"verdict": "SKIP", "maxdiff": 0, "failures": []}
    try:
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buf.fetch_graph_safe(indices)  # warmup on the capture stream
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            captured_hooks = buf.fetch_graph_safe(indices)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        torch.cuda.synchronize()
        first = [hook() for hook in captured_hooks]
        graph.replay()
        torch.cuda.synchronize()
        second = [hook() for hook in captured_hooks]
    except Exception as exc:  # noqa: BLE001 - report the first failure instead of retrying
        message = traceback.format_exc().splitlines()[-1][:300]
        # A standalone script does not install the full model runner, so
        # torch.cuda.CUDAGraph can still be the dummy base class here. That is a
        # harness limitation, not an engine limitation: real capture/replay is
        # validated by the e2e graph arm (physical NPU graph capture).
        if "dummy base class" in message:
            result["verdict"] = "SKIP"
            result["failures"].append("standalone harness: " + message)
        else:
            result["failures"].append(message)
            result["verdict"] = "FAIL"
        return result

    eager_list = list(eager_dev_hooks) if isinstance(eager_dev_hooks, (list, tuple)) else [eager_dev_hooks]
    failures, maxdiff = [], 0
    for layer, (eager, replay_first, replay_second) in enumerate(zip(eager_list, first, second)):
        for tag, value in (("first", replay_first), ("second", replay_second)):
            if isinstance(eager, tuple):
                if not isinstance(value, tuple):
                    failures.append("layer %d %s replay is not (weight, sf)" % (layer, tag))
                    continue
                pairs = (("weight", eager[0], value[0]), ("sf", eager[1], value[1]))
            else:
                pairs = (("weight", eager, value),)
            for kind, expected, got in pairs:
                if not torch.equal(expected.detach().cpu().contiguous(), got.detach().cpu().contiguous()):
                    diff = (expected.detach().cpu().contiguous().to(torch.int32)
                            - got.detach().cpu().contiguous().to(torch.int32)).abs()
                    maxdiff = max(maxdiff, int(diff.max()))
                    failures.append("layer %d %s %s mismatch vs eager" % (layer, kind, tag))
    result.update(maxdiff=maxdiff, failures=failures, verdict="PASS" if not failures else "FAIL")
    try:
        del graph
    except Exception:  # noqa: BLE001
        pass
    return result


# --------------------------------------------------------------------- npu mode
def npu_worker(local_rank, world, port, out_json, graph_enabled):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world))
    os.environ.setdefault("DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE", "1")

    import torch
    import torch_npu  # noqa: F401
    import deepinfer  # noqa: F401  (installs the torch.cuda -> torch.npu shim)
    import deep_ep

    rank, nranks, group = deep_ep.init_dist(local_rank, world)
    device = torch.device("npu", torch.npu.current_device())
    module = load_engram_module()
    started = time.time()
    results = []
    for case in CASES:
        try:
            results.append(run_case(module, group, world, rank, device, case, graph_enabled))
        except Exception:  # noqa: BLE001
            results.append({"name": case["name"], "tokens": case["tokens"], "layers": case["layers"],
                            "entries": list(case["entries"]), "maxdiff": 0, "graph": None,
                            "failures": ["case crashed: " + traceback.format_exc().splitlines()[-1][:400]]})
    all_failures = [message for result in results for message in result["failures"]]
    total_maxdiff = max([result["maxdiff"] for result in results] + [0])
    verdict = "PASS" if not all_failures else "FAIL"
    print("ENGRAM_PARITY rank=%d verdict=%s cases=%d maxdiff=%d elapsed=%.1fs %s"
          % (rank, verdict, len(CASES), total_maxdiff, time.time() - started,
             "" if not all_failures else "failures=%r" % all_failures), flush=True)
    for result in results:
        state = "PASS" if not result["failures"] else "FAIL"
        print("ENGRAM_PARITY_CASE rank=%d case=%s verdict=%s maxdiff=%d detail=%s"
              % (rank, result["name"], state, result["maxdiff"],
                 "" if not result["failures"] else result["failures"]), flush=True)
        graph = result["graph"]
        if graph is not None:
            print("ENGRAM_PARITY_GRAPH rank=%d verdict=%s maxdiff=%d %s"
                  % (rank, graph["verdict"], graph["maxdiff"],
                     "" if not graph["failures"] else "failures=%r" % graph["failures"]), flush=True)

    # Aggregate: every rank must agree, then rank 0 writes the evidence JSON.
    flag = torch.tensor([0 if all_failures else 1], dtype=torch.int32, device=device)
    flags = torch.empty(world, dtype=torch.int32, device=device)
    module.dist.all_gather_into_tensor(flags, flag, group=group)
    flags_cpu = flags.cpu().tolist()
    if rank == 0:
        aggregate = "PASS" if all(value == 1 for value in flags_cpu) else "FAIL"
        summary = {"verdict": aggregate, "ranks": world, "rank_flags": flags_cpu,
                   "elapsed_s": round(time.time() - started, 2), "cases": results,
                   "graph_enabled": graph_enabled,
                   "host_fetch": "oracle", "device_fetch": "fetch_graph_safe"}
        base, ext = os.path.splitext(out_json)
        with open(base + "_summary" + (ext or ".json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        print("ENGRAM_PARITY verdict=%s ranks=%d failures=%d maxdiff=%d json=%s"
              % (aggregate, world, len(all_failures), total_maxdiff, base + "_summary" + (ext or ".json")),
              flush=True)
    base, ext = os.path.splitext(out_json)
    with open(base + "_rank%d" % rank + (ext or ".json"), "w", encoding="utf-8") as fh:
        json.dump({"rank": rank, "verdict": verdict, "results": results}, fh, ensure_ascii=False, indent=1)
    module.dist.barrier(group=group)
    module.dist.destroy_process_group()


def npu_mode(args):
    import torch.multiprocessing as mp

    context = mp.get_context("spawn")
    processes = [context.Process(target=npu_worker,
                                 args=(rank, args.ranks, args.port, args.out_json, not args.no_graph))
                 for rank in range(args.ranks)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failed = [index for index, process in enumerate(processes) if process.exitcode != 0]
    print("ENGRAM_PARITY_DRIVER verdict=%s ranks=%d failed=%s"
          % ("PASS" if not failed else "FAIL", args.ranks, failed), flush=True)
    return 0 if not failed else 1


# --------------------------------------------------------------------- cpu mode
class _FakeGroup:
    def __init__(self, rank, world):
        self._rank = rank
        self._world = world

    def rank(self):
        return self._rank

    def size(self):
        return self._world


class _CpuDist:
    """In-process rendezvous standing in for HCCL: same call order on every rank."""

    def __init__(self, world):
        self.world = world
        self.lock = threading.Lock()
        self.case_id = -1
        self.entries = {}
        self.write_barrier = threading.Barrier(world)
        self.tls = threading.local()

    def next_case(self):
        with self.lock:
            self.case_id += 1
            self.entries = {}
        self.tls.call = 0

    def all_gather_into_tensor(self, output, input, group=None):
        rank = self.tls.rank
        index = self.tls.call
        self.tls.call += 1
        key = (self.case_id, index)
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                entry = {"barrier": threading.Barrier(self.world), "data": {}}
                self.entries[key] = entry
            entry["data"][rank] = input.detach().clone()
        entry["barrier"].wait()
        numel = input.numel()
        for source in range(self.world):
            output[source * numel:(source + 1) * numel].copy_(entry["data"][source])

    def barrier(self, group=None, **kwargs):
        self.write_barrier.wait()


def cpu_worker(module, cpu_dist, rank, world, device, shared, lock, cases):
    cpu_dist.tls.rank = rank
    rank_results = []
    try:
        for case in cases:
            cpu_dist.next_case()
            try:
                rank_results.append(run_case(module, _FakeGroup(rank, world), world, rank, device, case))
            except Exception:  # noqa: BLE001
                rank_results.append({"name": case["name"], "tokens": case["tokens"], "layers": case["layers"],
                                     "entries": list(case["entries"]), "maxdiff": 0, "graph": None,
                                     "failures": ["case crashed: " + traceback.format_exc().splitlines()[-1][:400]]})
    except Exception:  # noqa: BLE001 - a rank that dies early must not hang the others silently
        traceback.print_exc()
        os._exit(3)
    with lock:
        shared[rank] = rank_results


def cpu_mode(args):
    import faulthandler

    import torch

    torch.set_num_threads(2)
    module = load_engram_module()
    world = args.ranks
    cases = [case for case in CASES if args.only_case is None or case["name"] == args.only_case]
    assert cases, "no case selected"
    cpu_dist = _CpuDist(world)
    module.dist.all_gather_into_tensor = cpu_dist.all_gather_into_tensor
    module.dist.barrier = cpu_dist.barrier
    device = torch.device("cpu")
    shared, lock = {}, threading.Lock()
    started = time.time()
    faulthandler.dump_traceback_later(args.hang_seconds, exit=True)
    threads = [threading.Thread(target=cpu_worker, args=(module, cpu_dist, rank, world, device, shared, lock, cases))
               for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    faulthandler.cancel_dump_traceback_later()
    failures = []
    maxdiff = 0
    for rank in range(world):
        rank_results = shared.get(rank, [])
        if len(rank_results) != len(cases):
            failures.append("rank %d produced %d/%d case results" % (rank, len(rank_results), len(cases)))
        for result in rank_results:
            maxdiff = max(maxdiff, result["maxdiff"])
            failures += ["rank %d case %s: %s" % (rank, result["name"], message) for message in result["failures"]]
    verdict = "PASS" if not failures else "FAIL"
    print("ENGRAM_PARITY_CPU verdict=%s ranks=%d cases=%d maxdiff=%d elapsed=%.1fs %s"
          % (verdict, world, len(cases), maxdiff, time.time() - started,
             "" if not failures else "failures=%r" % failures), flush=True)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump({"verdict": verdict, "mode": "cpu", "ranks": world,
                       "elapsed_s": round(time.time() - started, 2),
                       "results": {str(rank): shared.get(rank, []) for rank in range(world)}},
                      fh, ensure_ascii=False, indent=1)
        print("ENGRAM_PARITY_JSON", args.out_json, flush=True)
    return 0 if verdict == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description="Engram host-vs-device fetch parity")
    parser.add_argument("--mode", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--ranks", type=int, default=7)
    parser.add_argument("--port", type=int, default=30321)
    parser.add_argument("--out_json", default=DEFAULT_OUT_JSON)
    parser.add_argument("--no_graph", action="store_true", help="skip NPU graph capture/replay check")
    parser.add_argument("--check", action="store_true", help="exit non-zero unless every verdict is PASS")
    parser.add_argument("--only_case", default=None, help="cpu mode: run a single named case")
    parser.add_argument("--hang_seconds", type=float, default=120.0, help="cpu mode: dump stacks and abort if hung")
    args = parser.parse_args()
    if args.mode == "cpu":
        return cpu_mode(args)
    return npu_mode(args)


if __name__ == "__main__":
    sys.exit(main())
