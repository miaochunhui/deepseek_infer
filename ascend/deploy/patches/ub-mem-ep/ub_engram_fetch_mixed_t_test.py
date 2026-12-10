#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mixed-T correctness test for PCIeEngramBuffer.fetch (8-rank NPU HCCL).

Reproduces the production DP-attention prompt step geometry: in the same engine step some
ranks run a real prompt (e.g. T=9) while other ranks execute the empty prompt placeholder
(T=1), so per-rank token counts differ across the engram group. The host `fetch` oracle must
pad its metadata exchange to the group-max token count and still return exact rows.

Oracle is analytic: weights/SF are deterministic functions of (owner, layer, row, col/pack)
defined here, independent of `fetch` itself. Checks bytes/int16 values, shapes, SF layout
(col-major vs row-major), invalid (-1) rows -> zeros, repeated mixed calls, and graph-safe
parity at uniform T=1.

Verdict lines:
  ENGRAM_MIXED_T_RANK rank=<r> verdict=PASS|FAIL cases=<n> calls=<n> maxdiff=<d>
  ENGRAM_MIXED_T verdict=PASS|FAIL ranks=8 cases=<n> calls=<n> maxdiff=<d> json=<path>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

ENGRAM_PATH = "/home/mch/dev/DeepInfer/deepinfer/pcie_engram.py"

CASES = (
    {
        "name": "fp8_mixed_9_1",
        "layers": 2, "max_tokens": 16, "hidden": 256, "ept": 24, "sf_packs": 4,
        "entries": (1024, 1024), "dtype": "fp8", "tma_sf": True,
        # production split: 3 real-prefill ranks (T=9) + 5 placeholder ranks (T=1), then swapped
        "calls": [
            {"tokens": [9, 9, 9, 1, 1, 1, 1, 1], "all_invalid_ranks": []},
            {"tokens": [1, 1, 1, 1, 1, 9, 9, 9], "all_invalid_ranks": [7]},
        ],
    },
    {
        "name": "fp8_mixed_varied",
        "layers": 2, "max_tokens": 16, "hidden": 256, "ept": 24, "sf_packs": 4,
        "entries": (512, 768), "dtype": "fp8", "tma_sf": True,
        "calls": [
            {"tokens": [1, 2, 3, 4, 5, 6, 7, 8], "all_invalid_ranks": []},
            {"tokens": [8, 7, 6, 5, 4, 3, 2, 1], "all_invalid_ranks": [2, 5]},
        ],
    },
    {
        "name": "fp8_mixed_no_tma",
        "layers": 2, "max_tokens": 16, "hidden": 256, "ept": 24, "sf_packs": 4,
        "entries": (512, 512), "dtype": "fp8", "tma_sf": False,
        "calls": [
            {"tokens": [9, 9, 9, 1, 1, 1, 1, 1], "all_invalid_ranks": []},
        ],
    },
    {
        "name": "bf16_mixed_9_1",
        "layers": 2, "max_tokens": 16, "hidden": 256, "ept": 24, "sf_packs": 0,
        "entries": (1024, 1024), "dtype": "bf16", "tma_sf": True,
        "calls": [
            {"tokens": [9, 9, 9, 1, 1, 1, 1, 1], "all_invalid_ranks": []},
            {"tokens": [1, 9, 1, 9, 1, 9, 1, 9], "all_invalid_ranks": []},
        ],
    },
    {
        "name": "fp8_uniform_t1_graphsafe",
        "layers": 2, "max_tokens": 16, "hidden": 256, "ept": 24, "sf_packs": 4,
        "entries": (1024, 1024), "dtype": "fp8", "tma_sf": True,
        "calls": [
            {"tokens": [1, 1, 1, 1, 1, 1, 1, 1], "all_invalid_ranks": []},
        ],
        "check_graph_safe": True,
    },
    {
        "name": "fp8_uniform_t16",
        "layers": 2, "max_tokens": 16, "hidden": 256, "ept": 24, "sf_packs": 4,
        "entries": (1024, 1024), "dtype": "fp8", "tma_sf": True,
        "calls": [
            {"tokens": [16, 16, 16, 16, 16, 16, 16, 16], "all_invalid_ranks": []},
        ],
    },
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


def dtype_of(case):
    import torch

    return torch.float8_e4m3fn if case["sf_packs"] else torch.bfloat16


def build_local_storage(rank, case, device):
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
            storages.append(raw.to(torch.int16).to(device).view(torch.bfloat16).contiguous())
        if sf_packs:
            sf_rows = torch.arange(entries[layer], dtype=torch.int64).view(-1, 1)
            packs = torch.arange(sf_packs, dtype=torch.int64).view(1, -1)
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


def build_indices(case, call_idx, call, rank, world, device):
    import torch

    layers, ept = case["layers"], case["ept"]
    tokens = call["tokens"][rank]
    entries = case["entries"]
    out = torch.empty((layers, tokens, ept), dtype=torch.int32)
    for layer in range(layers):
        count = tokens * ept
        pos = torch.arange(count, dtype=torch.int64)
        base = pos * 7919 + rank * 104729 + call_idx * 15485863 + layer * 13
        flat = base % (entries[layer] * world)
        flat[::37] = -1
        if rank in call.get("all_invalid_ranks", []):
            flat[:] = -1
        out[layer] = flat.to(torch.int32).view(tokens, ept)
    return out.to(device).contiguous()


def expected_rows(case, indices_layer, layer):
    """Return (expected weight values, expected sf values) in CPU tensors matching hook output."""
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
    w = (_weight_byte(owner.view(-1, 1), layer, row.view(-1, 1), cols)) % 256
    w[~valid, :] = 0
    w = w.view(tokens, ept * hidden)
    sf = None
    if sf_packs:
        packs = torch.arange(sf_packs, dtype=torch.int64, device="cpu").view(1, -1)
        sf = (_sf_value(owner.view(-1, 1), layer, row.view(-1, 1), packs)) % 65536
        sf[~valid, :] = 0
        sf = sf.to(torch.int16).view(tokens, ept * sf_packs)
    return w, sf


def check_hooks(case, indices, hooks, tag, tma_sf):
    import torch

    failures = []
    maxdiff = 0
    tokens = int(indices.shape[1])
    ept, hidden, sf_packs = case["ept"], case["hidden"], case["sf_packs"]
    if len(hooks) != case["layers"]:
        return ["%s: hook count %d != %d" % (tag, len(hooks), case["layers"])], maxdiff
    for layer in range(case["layers"]):
        out = hooks[layer]()
        if sf_packs:
            if not (isinstance(out, tuple) and len(out) == 2):
                failures.append("%s layer %d: hook is not (weight, sf)" % (tag, layer))
                continue
            got_w, got_sf = out
        else:
            got_w, got_sf = out, None
        exp_w, exp_sf = expected_rows(case, indices[layer], layer)
        if tuple(got_w.shape) != (tokens, ept * hidden):
            failures.append("%s layer %d: weight shape %s != %s" % (tag, layer, tuple(got_w.shape), (tokens, ept * hidden)))
            continue
        if sf_packs:
            got_bytes = got_w.detach().view(torch.uint8).cpu()
            exp_bytes = exp_w.to(torch.uint8)
        else:
            got_bytes = got_w.detach().view(torch.int16).cpu()
            exp_bytes = exp_w.to(torch.int16)
        if not torch.equal(got_bytes, exp_bytes):
            diff = (got_bytes.to(torch.int64) - exp_bytes.to(torch.int64)).abs()
            maxdiff = max(maxdiff, int(diff.max()))
            failures.append("%s layer %d: weight mismatch %d/%d" % (tag, layer, int((diff > 0).sum()), diff.numel()))
        if sf_packs:
            if got_sf.dtype != torch.int16:
                failures.append("%s layer %d: sf dtype %s" % (tag, layer, got_sf.dtype))
                continue
            if tuple(got_sf.shape) != (tokens, ept * sf_packs):
                failures.append("%s layer %d: sf shape %s != %s" % (tag, layer, tuple(got_sf.shape), (tokens, ept * sf_packs)))
                continue
            # With tokens == 1 the stride of the size-1 leading dim is degenerate (both
            # (1, 1) and (E*P, 1) address the same row), so only assert col-major for T > 1.
            if tma_sf and tokens > 1 and tuple(got_sf.stride()) != (1, tokens):
                failures.append("%s layer %d: sf stride %s != (1, %d)" % (tag, layer, tuple(got_sf.stride()), tokens))
            if not tma_sf and not got_sf.is_contiguous():
                failures.append("%s layer %d: sf not contiguous stride=%s" % (tag, layer, tuple(got_sf.stride())))
            got_sf_cpu = got_sf.detach().cpu().contiguous()
            if not torch.equal(got_sf_cpu, exp_sf):
                diff = (got_sf_cpu.to(torch.int64) - exp_sf.to(torch.int64)).abs()
                maxdiff = max(maxdiff, int(diff.max()))
                failures.append("%s layer %d: sf mismatch %d/%d" % (tag, layer, int((diff > 0).sum()), diff.numel()))
    return failures, maxdiff


def run_rank_checks(module, group, world, rank, device, out_json):
    all_results = []
    all_failures = []
    maxdiff = 0
    total_calls = 0
    for case in CASES:
        entries = list(case["entries"])
        dtype = dtype_of(case)
        failures = []
        case_maxdiff = 0
        storages, local_sfs = build_local_storage(rank, case, device)
        full_sfs = build_full_sfs(module, group, world, local_sfs, case, device) if case["sf_packs"] else None
        gpu_bytes, storage_bytes = module.PCIeEngramBuffer.get_storage_size_hint(
            group, entries, case["hidden"], case["max_tokens"], case["ept"], dtype, case["sf_packs"])
        buf = module.PCIeEngramBuffer(
            group, num_gpu_bytes=gpu_bytes, num_rdma_storage_size=storage_bytes,
            use_cpu_rdma_storage=False, num_allocated_qps=0, qp_depth=0,
            restrict_rd_atomic=False, allow_hybrid_mode=True, explicitly_destroy=True,
            _device="npu",
        )
        try:
            buf.set_config(entries, case["hidden"], case["max_tokens"], case["ept"], dtype, case["sf_packs"])
            buf.write(storages, sfs=full_sfs)
            for call_idx, call in enumerate(case["calls"]):
                total_calls += 1
                indices = build_indices(case, call_idx, call, rank, world, device)
                tokens = int(indices.shape[1])
                tag = "call%d(T=%d)" % (call_idx, tokens)
                try:
                    hooks = buf.fetch(indices, use_tma_aligned_col_major_sf=case["tma_sf"])
                    f, d = check_hooks(case, indices, hooks, tag + ":fetch", case["tma_sf"])
                except Exception:  # noqa: BLE001
                    f = [tag + ":fetch crashed " + " | ".join(traceback.format_exc().splitlines()[-8:])[:1200]]
                    d = 0
                failures += f
                case_maxdiff = max(case_maxdiff, d)
                if case.get("check_graph_safe") and not f:
                    try:
                        dev_hooks = buf.fetch_graph_safe(indices, use_tma_aligned_col_major_sf=case["tma_sf"])
                        gf, gd = check_hooks(case, indices, dev_hooks, tag + ":graph_safe", case["tma_sf"])
                        failures += gf
                        case_maxdiff = max(case_maxdiff, gd)
                    except Exception:  # noqa: BLE001
                        failures.append(tag + ":graph_safe crashed " + " | ".join(traceback.format_exc().splitlines()[-8:])[:1200])
        finally:
            buf.destroy()
        all_results.append({"name": case["name"], "tokens_by_rank": [c["tokens"] for c in case["calls"]],
                            "maxdiff": case_maxdiff, "failures": failures})
        all_failures += ["%s: %s" % (case["name"], m) for m in failures]
        maxdiff = max(maxdiff, case_maxdiff)

    verdict = "PASS" if not all_failures else "FAIL"
    print("ENGRAM_MIXED_T_RANK rank=%d verdict=%s cases=%d calls=%d maxdiff=%d %s"
          % (rank, verdict, len(CASES), total_calls, maxdiff,
             "" if not all_failures else "failures=%r" % all_failures), flush=True)

    import torch

    flag = torch.tensor([0 if all_failures else 1], dtype=torch.int32, device=device)
    flags = torch.empty(world, dtype=torch.int32, device=device)
    module.dist.all_gather_into_tensor(flags, flag, group=group)
    flags_cpu = flags.cpu().tolist()
    if rank == 0:
        aggregate = "PASS" if all(v == 1 for v in flags_cpu) else "FAIL"
        summary = {
            "verdict": aggregate, "ranks": world, "rank_flags": flags_cpu,
            "cases": len(CASES), "calls": total_calls, "maxdiff": maxdiff,
            "module": ENGRAM_PATH, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "case_names": [c["name"] for c in CASES],
            "rank0_failures": all_failures,
        }
        if out_json:
            with open(out_json, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, ensure_ascii=False, indent=1)
        print("ENGRAM_MIXED_T verdict=%s ranks=%d cases=%d calls=%d maxdiff=%d json=%s"
              % (aggregate, world, len(CASES), total_calls, maxdiff, out_json), flush=True)
    module.dist.barrier(group=group)
    module.dist.destroy_process_group()


def worker(local_rank, world, port, out_json):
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
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
        import deepinfer  # noqa: F401
        import deep_ep

        rank, nranks, group = deep_ep.init_dist(local_rank, world)
        assert rank == local_rank and nranks == world, (rank, nranks, local_rank, world)
        device = torch.device("npu", torch.npu.current_device())
        module = load_engram_module()
        started = time.time()
        run_rank_checks(module, group, world, rank, device, out_json)
        if rank == 0:
            print("ENGRAM_MIXED_T_DONE elapsed_s=%.2f" % (time.time() - started), flush=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        os._exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--port", type=int, default=30419)
    ap.add_argument("--out_json", default="/home/mch/dev/bench-noub/n1opt-20261210/engram_mixed_t.json")
    args = ap.parse_args()
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(r, args.ranks, args.port, args.out_json)) for r in range(args.ranks)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    print("ENGRAM_MIXED_T_DRIVER verdict=%s ranks=%d failed=%s"
          % ("PASS" if not failed else "FAIL", args.ranks, failed), flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
