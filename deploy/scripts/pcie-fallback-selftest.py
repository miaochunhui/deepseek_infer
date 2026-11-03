#!/usr/bin/env python3
"""PCIe (no-UB) EP7 fallback selftest: non-EPBuffer parts.

Covers:
  1. PCIeEngramBuffer direct FP8 write/fetch round-trip (index resolution across
     7 ranks, -1 image-token indices, TMA-aligned column-major SF layout).
  2. userbuffer.allocate_engram wiring under DEEPINFER_PCIE_ENGRAM=1.
  3. userbuffer.allocate_ep wiring under DEEPINFER_PCIE_EP=1 (fake pcie_ep module).
  4. _mega_moe_enabled gating under DEEPINFER_PCIE_FALLBACK.
  5. Optional real-geometry Engram preallocate (--real-preallocate).

Usage:
  source /home/mch/dev/deepinfer-env.sh
  cd /home/mch/dev/DeepInfer
  python <this script> --ranks 7 [--real-preallocate]

Verdict lines:
  DEFAULTS verdict=PASS|FAIL ...
  PCIeENGRAM verdict=PASS|FAIL rank=<r> ...
  USERBUFFER_ENGRAM verdict=PASS|FAIL rank=<r> ...
  EP_HOOK verdict=PASS|FAIL rank=<r> ...
  MEGA_MOE verdict=PASS|FAIL rank=<r> ...
  REAL_PREALLOCATE verdict=PASS|FAIL rank=<r> ...
  PCIE_FALLBACK verdict=PASS|FAIL ranks=<n> failed=[...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

FLAG_NAMES = ("DEEPINFER_PCIE_FALLBACK", "DEEPINFER_PCIE_ENGRAM", "DEEPINFER_PCIE_EP")
REAL_TOTALS = (384006168, 384016682)   # engram_num_embeddings from config.json text_config
REAL_ALIGN = 1792                      # lcm(256, 7): per-rank shard alignment
REAL_HIDDEN = 256                      # engram_head_dim * engram_n_heads / engram_n_heads
REAL_EPT = 24                          # (engram_max_ngram_size - 1) * engram_n_heads
REAL_SF_PACKS = 4                      # (hidden // 32) // int16.itemsize
REAL_MAX_TOKENS = 8192


# --------------------------------------------------------------- deterministic data
def weight_byte(owner: int, layer: int, row: int, col) -> "torch.Tensor":
    return ((owner * 31 + layer * 17 + row * 7 + col * 11) % 256)


def sf_value(owner: int, layer: int, row: int, pack) -> "torch.Tensor":
    return ((owner * 41 + layer * 29 + row * 13 + pack * 5) % 65536)


def build_case_tensors(world, rank, device, entries, hidden, sf_packs, num_tokens, ept):
    import torch

    layers = len(entries)
    storages = []
    local_sfs = []
    for layer in range(layers):
        rows = torch.arange(entries[layer], dtype=torch.int64).view(-1, 1)
        cols = torch.arange(hidden, dtype=torch.int64).view(1, -1)
        raw = weight_byte(rank, layer, rows, cols).to(torch.uint8)
        storages.append(raw.to(device).view(torch.float8_e4m3fn).contiguous())
        rows_sf = torch.arange(entries[layer], dtype=torch.int64).view(-1, 1)
        packs = torch.arange(sf_packs, dtype=torch.int64).view(1, -1)
        local_sfs.append(sf_value(rank, layer, rows_sf, packs).to(torch.int16).to(device).contiguous())
    full_sfs = []
    import torch.distributed as dist
    for layer in range(layers):
        full = torch.empty((world * entries[layer], sf_packs), dtype=torch.int16, device=device)
        dist.all_gather_into_tensor(full.view(-1), local_sfs[layer].view(-1), group=None)
        full_sfs.append(full)
    idx_cpu = (torch.arange(layers * num_tokens * ept, dtype=torch.int64, device="cpu") * 7919 + rank * 104729) % (world * entries[0])
    idx_cpu = idx_cpu.to(torch.int32).view(layers, num_tokens, ept)
    flat = idx_cpu.view(-1)
    flat[::37] = -1
    indices = flat.view(layers, num_tokens, ept).to(device).contiguous()
    return storages, full_sfs, indices


def expected_outputs(indices, world, entries, hidden, sf_packs):
    import torch

    layers, num_tokens, ept = (int(size) for size in indices.shape)
    flat = indices.detach().to("cpu").to(torch.int64).reshape(-1)
    total = flat.numel()
    host = torch.device("cpu")
    positions = torch.arange(total, dtype=torch.int64, device=host)
    layer_of = positions // (num_tokens * ept)
    token_of = (positions // ept) % num_tokens
    entry_of = positions % ept
    entries_t = torch.tensor(entries, dtype=torch.int64, device=host)
    valid = flat >= 0
    owner = torch.zeros(total, dtype=torch.int64, device=host)
    row = torch.zeros(total, dtype=torch.int64, device=host)
    owner[valid] = flat[valid] // entries_t[layer_of[valid]]
    row[valid] = flat[valid] % entries_t[layer_of[valid]]
    exp_w = [torch.zeros((num_tokens, ept * hidden), dtype=torch.uint8, device=host) for _ in range(layers)]
    exp_sf = [torch.zeros((num_tokens, ept * sf_packs), dtype=torch.int16, device=host) for _ in range(layers)]
    cols = torch.arange(hidden, dtype=torch.int64, device=host)
    packs = torch.arange(sf_packs, dtype=torch.int64, device=host)
    for pos in range(total):
        if not bool(valid[pos]):
            continue
        layer, token, entry = int(layer_of[pos]), int(token_of[pos]), int(entry_of[pos])
        own, local_row = int(owner[pos]), int(row[pos])
        exp_w[layer][token, entry * hidden : (entry + 1) * hidden] = weight_byte(own, layer, local_row, cols).to(torch.uint8)
        exp_sf[layer][token, entry * sf_packs : (entry + 1) * sf_packs] = sf_value(own, layer, local_row, packs).to(torch.int16)
    return exp_w, exp_sf


# --------------------------------------------------------------------- test cases
def test_engram_direct(group, world, rank, device, out):
    import torch
    from deepinfer.pcie_engram import PCIeEngramBuffer

    hidden, ept, sf_packs, num_tokens = 256, 24, 4, 16
    entries = [2048, 2048]
    storages, full_sfs, indices = build_case_tensors(world, rank, device, entries, hidden, sf_packs, num_tokens, ept)
    gpu_bytes, storage_bytes = PCIeEngramBuffer.get_storage_size_hint(
        group, entries, hidden, num_tokens, ept, torch.float8_e4m3fn, sf_packs)
    buf = PCIeEngramBuffer(
        group, num_gpu_bytes=gpu_bytes, num_rdma_storage_size=storage_bytes,
        use_cpu_rdma_storage=False, num_allocated_qps=0, qp_depth=0,
        restrict_rd_atomic=False, allow_hybrid_mode=True, explicitly_destroy=True)
    buf.set_config(entries, hidden, num_tokens, ept, torch.float8_e4m3fn, sf_packs)
    buf.write(storages, sfs=full_sfs)
    hooks = buf.fetch(indices, use_tma_aligned_col_major_sf=True)
    exp_w, exp_sf = expected_outputs(indices, world, entries, hidden, sf_packs)
    failures = []
    if len(hooks) != len(entries):
        failures.append("hook count=%d" % len(hooks))
    for layer in range(len(entries)):
        got = hooks[layer]()
        if not isinstance(got, tuple) or len(got) != 2:
            failures.append("layer %d hook is not (weight, sf)" % layer)
            continue
        weight, sf = got
        if tuple(weight.shape) != (num_tokens, ept * hidden) or weight.dtype != torch.float8_e4m3fn:
            failures.append("layer %d weight %s %s" % (layer, tuple(weight.shape), weight.dtype))
        elif not torch.equal(weight.detach().view(torch.uint8).cpu(), exp_w[layer]):
            failures.append("layer %d weight bytes mismatch" % layer)
        if tuple(sf.shape) != (num_tokens, ept * sf_packs) or sf.dtype != torch.int16:
            failures.append("layer %d sf %s %s" % (layer, tuple(sf.shape), sf.dtype))
        else:
            if tuple(sf.stride()) != (1, num_tokens):
                failures.append("layer %d sf stride %s != column-major" % (layer, tuple(sf.stride())))
            if not torch.equal(sf.detach().cpu().contiguous(), exp_sf[layer]):
                failures.append("layer %d sf values mismatch" % layer)
    buf.destroy()
    out.append(("PCIeENGRAM", not failures, "rank=%d layers=%d tokens=%d %s" % (rank, len(entries), num_tokens, ";".join(failures))))


def test_userbuffer_engram(group, world, rank, device, out):
    import torch
    import torch.distributed as dist
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

    hidden, ept, sf_packs, num_tokens = 256, 24, 4, 8
    entries = [1024, 1024]
    storages, full_sfs, indices = build_case_tensors(world, rank, device, entries, hidden, sf_packs, num_tokens, ept)
    failures = []
    try:
        buf = userbuffer.allocate_engram(
            engram_group=group, num_entries_per_layer=entries, hidden_size=hidden,
            max_num_tokens=num_tokens, num_entries_per_token=ept,
            dtype=torch.float8_e4m3fn, num_sf_packs=sf_packs)
        if type(buf).__name__ != "PCIeEngramBuffer":
            failures.append("allocate_engram returned %s" % type(buf).__name__)
        buf.write(storages, sfs=full_sfs)
        hooks = buf.fetch(indices)
        weight, sf = hooks[0]()
        if tuple(weight.shape) != (num_tokens, ept * hidden) or tuple(sf.shape) != (num_tokens, ept * sf_packs):
            failures.append("fetch shapes %s %s" % (tuple(weight.shape), tuple(sf.shape)))
    except Exception:  # noqa: BLE001
        failures.append(traceback.format_exc().splitlines()[-1][:200])
    finally:
        try:
            userbuffer.close()
        except Exception:  # noqa: BLE001
            pass
    out.append(("USERBUFFER_ENGRAM", not failures, "rank=%d %s" % (rank, ";".join(failures))))


def test_ep_hook(group, world, rank, device, out):
    import types
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

    failures = []
    fake = types.ModuleType("deepinfer.pcie_ep")

    class PCIeEPBuffer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.num_bytes = 2 << 20
            self.destroyed = False

        def get_theoretical_num_sms(self, **_kwargs):
            return 4

        def destroy(self):
            self.destroyed = True

    fake.PCIeEPBuffer = PCIeEPBuffer
    saved = sys.modules.get("deepinfer.pcie_ep")
    sys.modules["deepinfer.pcie_ep"] = fake
    try:
        buffer = userbuffer.allocate_ep(
            group, max_num_tokens=16, hidden_size=256, num_topk=2,
            num_experts=28, use_fp8_dispatch=True)
        if not isinstance(buffer, PCIeEPBuffer):
            failures.append("allocate_ep returned %s" % type(buffer).__name__)
        elif buffer.kwargs.get("group") is not group:
            failures.append("group not forwarded")
        buffer.destroy()
    except Exception:  # noqa: BLE001
        failures.append(traceback.format_exc().splitlines()[-1][:200])
    finally:
        userbuffer.ep = None
        if saved is None:
            sys.modules.pop("deepinfer.pcie_ep", None)
        else:
            sys.modules["deepinfer.pcie_ep"] = saved
    out.append(("EP_HOOK", not failures, "rank=%d %s" % (rank, ";".join(failures))))


def test_mega_moe(out):
    import torch
    from deepinfer import envs
    from deepinfer.model_executor.models.v4_modules.mlp import _mega_moe_enabled

    class _Group:
        def size(self):
            return 1

    failures = []
    if envs.DEEPINFER_PCIE_FALLBACK is not True:
        failures.append("env fallback flag not parsed")
    if _mega_moe_enabled("fp8xfp4", _Group(), fallback=True) is not False:
        failures.append("fallback did not disable mega_moe")
    if _mega_moe_enabled("fp8xfp4", _Group(), fallback=False) is not True:
        failures.append("non-fallback fp8xfp4 lost mega_moe eligibility")
    if _mega_moe_enabled("fp8xfp4", _Group()) is not False:
        failures.append("env default not honored by _mega_moe_enabled")
    if _mega_moe_enabled("bf16xbf16", _Group(), fallback=False) is not False:
        failures.append("non-NPU-or-fp8xfp4 dtype wrongly eligible")
    out.append(("MEGA_MOE", not failures, ";".join(failures)))


def test_real_preallocate(group, world, rank, out):
    import torch
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

    failures = []
    entries = [((total + REAL_ALIGN - 1) // REAL_ALIGN * REAL_ALIGN) // world for total in REAL_TOTALS]
    try:
        buffer = userbuffer.allocate_engram(
            engram_group=group, num_entries_per_layer=entries, hidden_size=REAL_HIDDEN,
            max_num_tokens=REAL_MAX_TOKENS, num_entries_per_token=REAL_EPT,
            dtype=torch.float8_e4m3fn, num_sf_packs=REAL_SF_PACKS)
        gpu_bytes, storage_bytes = buffer.get_storage_size_hint(
            group, entries, REAL_HIDDEN, REAL_MAX_TOKENS, REAL_EPT, torch.float8_e4m3fn, REAL_SF_PACKS)
        detail = "rank=%d entries=%s recv=%.2fGiB storage_hint=%.2fGiB" % (
            rank, entries, gpu_bytes / (1 << 30), storage_bytes / (1 << 30))
        buffer.destroy()
    except Exception:  # noqa: BLE001
        failures.append(traceback.format_exc().splitlines()[-1][:300])
        detail = "rank=%d %s" % (rank, failures[0])
    finally:
        userbuffer.engram = None
    out.append(("REAL_PREALLOCATE", not failures, detail))


# ------------------------------------------------------------------------ worker
def worker(local_rank: int, world: int, port: int, real_preallocate: bool) -> None:
    for name in FLAG_NAMES:
        os.environ[name] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world))
    results = []
    started = time.time()
    rank = local_rank
    failures = []
    try:
        import torch
        import torch_npu  # noqa: F401
        import deepinfer  # noqa: F401
        import deep_ep
        rank, nranks, group = deep_ep.init_dist(local_rank, world)
        device = torch.device("npu", torch.npu.current_device())
        for name, fn in (
            ("PCIeENGRAM", lambda: test_engram_direct(group, world, rank, device, results)),
            ("MEGA_MOE", lambda: test_mega_moe(results)),
            ("EP_HOOK", lambda: test_ep_hook(group, world, rank, device, results)),
            ("USERBUFFER_ENGRAM", lambda: test_userbuffer_engram(group, world, rank, device, results)),
        ):
            try:
                fn()
            except Exception:  # noqa: BLE001
                results.append((name, False, "rank=%d %s" % (rank, traceback.format_exc().splitlines()[-1][:300])))
        if real_preallocate:
            try:
                test_real_preallocate(group, world, rank, results)
            except Exception:  # noqa: BLE001
                results.append(("REAL_PREALLOCATE", False, "rank=%d %s" % (rank, traceback.format_exc().splitlines()[-1][:300])))
        import torch.distributed as dist
        dist.barrier(group=group)
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        failures.append(traceback.format_exc())
    for name, passed, detail in results:
        print("%s verdict=%s %s" % (name, "PASS" if passed else "FAIL", detail), flush=True)
        if not passed:
            failures.append(name)
    print("PCIE_FALLBACK_RANK rank=%d elapsed=%.1fs verdict=%s failed=%s" % (
        rank, time.time() - started, "PASS" if not failures else "FAIL", failures), flush=True)
    sys.exit(0 if not failures else 1)


# -------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description="PCIe no-UB EP7 fallback selftest")
    parser.add_argument("--ranks", type=int, default=7)
    parser.add_argument("--port", type=int, default=30311)
    parser.add_argument("--real-preallocate", action="store_true")
    parser.add_argument("--mode", choices=("full", "defaults"), default="full")
    args = parser.parse_args()

    for name in FLAG_NAMES:
        os.environ.pop(name, None)
    repo = os.getcwd()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    defaults_ok = True
    try:
        from deepinfer import envs
        values = tuple(getattr(envs, name) for name in FLAG_NAMES)
        defaults_ok = values == (False, False, False)
        print("DEFAULTS verdict=%s values=%s" % ("PASS" if defaults_ok else "FAIL", values), flush=True)
    except Exception:  # noqa: BLE001
        defaults_ok = False
        print("DEFAULTS verdict=FAIL %s" % traceback.format_exc().splitlines()[-1][:200], flush=True)
    if args.mode == "defaults":
        return 0 if defaults_ok else 1

    import torch.multiprocessing as mp
    context = mp.get_context("spawn")
    processes = [context.Process(target=worker, args=(rank, args.ranks, args.port, args.real_preallocate))
                 for rank in range(args.ranks)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failed = [index for index, process in enumerate(processes) if process.exitcode != 0]
    print("PCIE_FALLBACK verdict=%s ranks=%d defaults=%s failed=%s" % (
        "PASS" if not failed and defaults_ok else "FAIL", args.ranks,
        "PASS" if defaults_ok else "FAIL", failed), flush=True)
    return 0 if not failed and defaults_ok else 1


if __name__ == "__main__":
    sys.exit(main())

