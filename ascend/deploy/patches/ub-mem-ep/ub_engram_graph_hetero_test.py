#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Engram fetch_graph_safe heterogeneous DP graph-size test (8-rank NPU HCCL).

Safety model under test:
  * Engine DP graph-size consensus (`worker.py::dp_graph_consensus_total_q`) makes every
    DP rank select the same decode graph bucket each step; ranks with fewer real tokens are
    padded with placeholder rows (-1 hashes in this oracle test).
  * `fetch_graph_safe(graph_shape_guard=True)` adds a fixed-shape [world] token-count
    handshake that counts any cross-rank shape mismatch in `graph_safe_counters()`.

Modes:
  --mode positive : compute consensus max over ranks, pad local indices to the consensus
                    shape with -1, capture/replay NPUGraph with different *local real token
                    counts* per rank; expect bitwise oracle parity + shape_mismatch=0.
  --mode negative : skip consensus; each rank captures its own local T graph (hetero shapes);
                    guard must flag mismatch (and/or HCCL fails) -> FAIL(reproduced).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

ENGRAM_PATH = os.environ.get("DEEPINFER_PCIE_ENGRAM_FILE", "/home/mch/dev/DeepInfer/deepinfer/pcie_engram.py")

CASES = (
    {"name": "fp8_layers2_T4x4_T1x4", "layers": 2, "max_tokens": 16,
     "hidden": 256, "ept": 24, "sf_packs": 4, "entries": (1024, 1024),
     "tokens_by_rank": [4, 4, 4, 4, 1, 1, 1, 1]},
    {"name": "fp8_layers2_mixed_1_2_3_4", "layers": 2, "max_tokens": 16,
     "hidden": 256, "ept": 24, "sf_packs": 4, "entries": (1024, 1024),
     "tokens_by_rank": [1, 2, 3, 4, 4, 3, 2, 1]},
)


def load_engram_module(path=ENGRAM_PATH):
    spec = importlib.util.spec_from_file_location("pcie_engram_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _weight_byte(owner, layer, row, col):
    return (owner * 31 + layer * 17 + row * 7 + col * 11) % 256


def _sf_value(owner, layer, row, pack):
    return (owner * 41 + layer * 29 + row * 13 + pack * 5) % 65536


def build_local_storage(rank, case, device):
    import torch

    hidden, entries = case["hidden"], case["entries"]
    storages, local_sfs = [], []
    for layer in range(case["layers"]):
        rows = torch.arange(entries[layer], dtype=torch.int64, device="cpu").view(-1, 1)
        cols = torch.arange(hidden, dtype=torch.int64, device="cpu").view(1, -1)
        raw = _weight_byte(rank, layer, rows, cols).to(torch.uint8)
        storages.append(raw.to(device).view(torch.float8_e4m3fn).contiguous())
        sf_rows = torch.arange(entries[layer], dtype=torch.int64, device="cpu").view(-1, 1)
        packs = torch.arange(case["sf_packs"], dtype=torch.int64, device="cpu").view(1, -1)
        local_sfs.append(_sf_value(rank, layer, sf_rows, packs).to(torch.int16).to(device).contiguous())
    return storages, local_sfs


def build_full_sfs(module, group, world, local_sfs, case, device):
    import torch

    full_sfs = []
    for layer in range(case["layers"]):
        full = torch.empty((world * case["entries"][layer], case["sf_packs"]), dtype=torch.int16, device=device)
        module.dist.all_gather_into_tensor(full.view(-1), local_sfs[layer].view(-1), group=group)
        full_sfs.append(full)
    return full_sfs


def consensus_max(module, group, world, device, local_value: int) -> int:
    """Mirror engine DP consensus (MAX all-reduce) with a device tensor."""
    import torch

    t = torch.tensor([int(local_value)], dtype=torch.int64, device=device)
    module.dist.all_reduce(t, op=module.dist.ReduceOp.MAX, group=group)
    return int(t.item())


def fill_indices(indices, case, call_idx, rank, world, valid_tokens):
    """Fill first valid_tokens rows with routes; remaining padded rows stay -1."""
    import torch

    layers, ept = case["layers"], case["ept"]
    entries = case["entries"]
    host = torch.full((layers, int(indices.shape[1]), ept), -1, dtype=torch.int32, device="cpu")
    for layer in range(layers):
        count = valid_tokens * ept
        pos = torch.arange(count, dtype=torch.int64, device="cpu")
        base = pos * 7919 + rank * 104729 + call_idx * 15485863 + layer * 13
        flat = base % (entries[layer] * world)
        flat[::37] = -1
        host[layer, :valid_tokens] = flat.to(torch.int32).view(valid_tokens, ept)
    indices.copy_(host.to(indices.device))


def expected_rows(case, indices_layer, layer):
    import torch

    tokens, ept = int(indices_layer.shape[0]), int(indices_layer.shape[1])
    entries_l = case["entries"][layer]
    hidden, sf_packs = case["hidden"], case["sf_packs"]
    flat = indices_layer.detach().cpu().to(torch.int64).reshape(-1)
    valid = flat >= 0
    owner = torch.zeros(flat.shape, dtype=torch.int64, device="cpu")
    row = torch.zeros(flat.shape, dtype=torch.int64, device="cpu")
    owner[valid] = flat[valid] // entries_l
    row[valid] = flat[valid] % entries_l
    cols = torch.arange(hidden, dtype=torch.int64, device="cpu").view(1, -1)
    w = _weight_byte(owner.view(-1, 1), layer, row.view(-1, 1), cols)
    w[~valid, :] = 0
    w = w.view(tokens, ept * hidden)
    packs = torch.arange(sf_packs, dtype=torch.int64, device="cpu").view(1, -1)
    sf = _sf_value(owner.view(-1, 1), layer, row.view(-1, 1), packs)
    sf[~valid, :] = 0
    return w, sf.to(torch.int16).view(tokens, ept * sf_packs)


def check_hooks(case, indices, hooks, tag):
    import torch

    failures = []
    maxdiff = 0
    tokens = int(indices.shape[1])
    ept, hidden, sf_packs = case["ept"], case["hidden"], case["sf_packs"]
    if len(hooks) != case["layers"]:
        return ["%s: hook count %d != %d" % (tag, len(hooks), case["layers"])], 0
    for layer in range(case["layers"]):
        out = hooks[layer]()
        if not (isinstance(out, tuple) and len(out) == 2):
            failures.append("%s layer %d: hook not (weight, sf)" % (tag, layer))
            continue
        got_w, got_sf = out
        exp_w, exp_sf = expected_rows(case, indices[layer], layer)
        if tuple(got_w.shape) != (tokens, ept * hidden):
            failures.append("%s layer %d: weight shape %s != %s" % (tag, layer, tuple(got_w.shape), (tokens, ept * hidden)))
            continue
        got_bytes = got_w.detach().view(torch.uint8).cpu()
        exp_bytes = exp_w.to(torch.uint8)
        if not torch.equal(got_bytes, exp_bytes):
            diff = (got_bytes.to(torch.int64) - exp_bytes.to(torch.int64)).abs()
            maxdiff = max(maxdiff, int(diff.max()))
            failures.append("%s layer %d: weight mismatch %d/%d" % (tag, layer, int((diff > 0).sum()), diff.numel()))
        if tuple(got_sf.shape) != (tokens, ept * sf_packs):
            failures.append("%s layer %d: sf shape %s != %s" % (tag, layer, tuple(got_sf.shape), (tokens, ept * sf_packs)))
        elif tokens > 1 and tuple(got_sf.stride()) != (1, tokens):
            failures.append("%s layer %d: sf stride %s != (1,%d)" % (tag, layer, tuple(got_sf.stride()), tokens))
        got_sf_cpu = got_sf.detach().cpu().contiguous()
        if got_sf_cpu.shape == exp_sf.shape and not torch.equal(got_sf_cpu, exp_sf):
            diff = (got_sf_cpu.to(torch.int64) - exp_sf.to(torch.int64)).abs()
            maxdiff = max(maxdiff, int(diff.max()))
            failures.append("%s layer %d: sf mismatch %d/%d" % (tag, layer, int((diff > 0).sum()), diff.numel()))
    return failures, maxdiff


def run_case(module, group, world, rank, device, case, mode):
    import torch

    dtype = torch.float8_e4m3fn
    entries = list(case["entries"])
    local_tokens = case["tokens_by_rank"][rank]
    if mode == "positive":
        graph_tokens = consensus_max(module, group, world, device, local_tokens)
        assert graph_tokens == max(case["tokens_by_rank"]), (graph_tokens, case["tokens_by_rank"])
        valid_tokens = local_tokens
    else:
        graph_tokens = local_tokens
        valid_tokens = local_tokens
    storages, local_sfs = build_local_storage(rank, case, device)
    full_sfs = build_full_sfs(module, group, world, local_sfs, case, device)
    gpu_bytes, storage_bytes = module.PCIeEngramBuffer.get_storage_size_hint(
        group, entries, case["hidden"], case["max_tokens"], case["ept"], dtype, case["sf_packs"])
    buf = module.PCIeEngramBuffer(
        group, num_gpu_bytes=gpu_bytes, num_rdma_storage_size=storage_bytes,
        use_cpu_rdma_storage=False, num_allocated_qps=0, qp_depth=0,
        restrict_rd_atomic=False, allow_hybrid_mode=True, explicitly_destroy=True,
        _device="npu",
    )
    failures = []
    maxdiff = 0
    replays = 1 if mode == "negative" else 5
    try:
        buf.set_config(entries, case["hidden"], case["max_tokens"], case["ept"], dtype,
                       case["sf_packs"], graph_shape_guard=True)
        buf.write(storages, sfs=full_sfs)

        indices = torch.full((case["layers"], graph_tokens, case["ept"]), -1, dtype=torch.int32, device=device)
        fill_indices(indices, case, 0, rank, world, valid_tokens)
        torch.npu.synchronize()

        def step():
            return buf.fetch_graph_safe(indices, use_tma_aligned_col_major_sf=True)

        scratch = step()
        torch.npu.synchronize()
        del scratch
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured_hooks = step()
        torch.npu.synchronize()
        module.dist.barrier(group=group)

        for rnd in range(replays):
            fill_indices(indices, case, rnd + 1, rank, world, valid_tokens)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            if mode == "positive":
                f, d = check_hooks(case, indices, captured_hooks, case["name"] + ":replay%d" % rnd)
                failures += f
                maxdiff = max(maxdiff, d)
        counters = buf.graph_safe_counters()
        if mode == "positive":
            if counters["shape_mismatch"] != 0:
                failures.append("shape_mismatch=%d" % counters["shape_mismatch"])
            if counters["serve_overflow"] != 0:
                failures.append("serve_overflow=%d" % counters["serve_overflow"])
            if counters["invalid_index"] != 0:
                failures.append("invalid_index=%d" % counters["invalid_index"])
        else:
            if counters["shape_mismatch"] == 0:
                failures.append("guard did not observe graph-size mismatch")
            else:
                failures.append("shape_mismatch_detected=%d" % counters["shape_mismatch"])
        del graph
    finally:
        try:
            buf.destroy()
        except Exception:
            pass
    return graph_tokens, failures, maxdiff, replays, (counters if 'counters' in locals() else {})


def worker(local_rank, world, port, mode, out_prefix):
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(port)
        os.environ["WORLD_SIZE"] = "1"
        os.environ["RANK"] = "0"
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world))
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world))
        for p in ("/home/mch/dev/DeepInfer", "/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        import torch_npu  # noqa: F401
        import deepinfer  # noqa: F401
        import deep_ep

        rank, nranks, group = deep_ep.init_dist(local_rank, world)
        assert rank == local_rank and nranks == world
        device = torch.device("npu", torch.npu.current_device())
        module = load_engram_module()
        all_failures, maxdiff, total_replays = [], 0, 0
        for case in CASES:
            tokens, failures, d, reps, counters = run_case(module, group, world, rank, device, case, mode)
            all_failures += ["%s: %s" % (case["name"], m) for m in failures]
            maxdiff = max(maxdiff, d)
            total_replays += reps
        verdict = "PASS" if not all_failures else "FAIL"
        if mode == "negative":
            # repro is expected: any mismatch detection or crash counts as reproduced
            verdict = "REPRODUCED" if all_failures else "UNEXPECTED_PASS"
        print("ENGRAM_GRAPH_HETERO_RANK rank=%d mode=%s verdict=%s cases=%d replays=%d maxdiff=%d failures=%r"
              % (rank, mode, verdict, len(CASES), total_replays, maxdiff, all_failures[:4]), flush=True)
        with open("%s.rank%d.json" % (out_prefix, rank), "w", encoding="utf-8") as fh:
            json.dump({"rank": rank, "verdict": verdict, "failures": all_failures, "maxdiff": maxdiff}, fh)
        module.dist.barrier(group=group)
        module.dist.destroy_process_group()
        os._exit(0)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        os._exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["positive", "negative"], default="positive")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--port", type=int, default=30477)
    ap.add_argument("--out_prefix", default="/home/mch/dev/bench-noub/n1opt-20261210/engram_graph_hetero")
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args()
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(r, args.ranks, args.port, args.mode, args.out_prefix)) for r in range(args.ranks)]
    t0 = time.time()
    for p in procs:
        p.start()
    timed_out = False
    deadline = t0 + (60.0 if args.mode == "negative" else args.timeout)
    while any(p.is_alive() for p in procs):
        if time.time() > deadline:
            timed_out = True
            break
        time.sleep(0.5)
    if timed_out:
        for p in procs:
            if p.is_alive():
                p.kill()
    for p in procs:
        p.join(timeout=15)
    exit_codes = [p.exitcode for p in procs]
    per_rank = []
    for r in range(args.ranks):
        path = "%s.rank%d.json" % (args.out_prefix, r)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                per_rank.append(json.load(fh))
    wall = time.time() - t0
    if args.mode == "positive":
        ok = (not timed_out) and len(per_rank) == args.ranks and all(x["verdict"] == "PASS" for x in per_rank)
        print("ENGRAM_GRAPH_HETERO verdict=%s ranks=%d mode=positive cases=%d maxdiff=%d timed_out=%d exit_codes=%r wall_s=%.1f"
              % ("PASS" if ok else "FAIL", args.ranks, len(CASES),
                 max([x["maxdiff"] for x in per_rank] + [0]), int(timed_out), exit_codes, wall), flush=True)
        return 0 if ok else 2
    detected = len(per_rank) == args.ranks and any(x["verdict"] == "REPRODUCED" for x in per_rank)
    reproduced = timed_out or any(c != 0 for c in exit_codes) or detected
    unexpected = (not reproduced) and len(per_rank) == args.ranks and all(x["verdict"] == "UNEXPECTED_PASS" for x in per_rank)
    verdict = "FAIL(reproduced)" if reproduced else ("UNEXPECTED_PASS" if unexpected else "INCONCLUSIVE")
    print("ENGRAM_GRAPH_HETERO_NEG verdict=%s ranks=%d mode=negative mode_reason=%s timed_out=%d exit_codes=%r wall_s=%.1f"
          % (verdict, args.ranks,
             "timeout" if timed_out else ("rank_exit" if any(c != 0 for c in exit_codes) else "guard_detected"),
             int(timed_out), exit_codes, wall), flush=True)
    return 0 if reproduced else 3


if __name__ == "__main__":
    sys.exit(main())
