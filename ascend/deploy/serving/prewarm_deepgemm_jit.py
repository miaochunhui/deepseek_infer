#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prewarm_deepgemm_jit.py -- 为 V4.1 Flash 服务构建有界 DeepGEMM/DeepJIT 预热缓存根。

背景
----
DeepGEMM-Ascend 的 `select_gemm_config` 以精确 M（prefill token 数）选择 tile /
pipeline / L2 hint / direct-store / resident 等配置，这些值作为模板实参编进 kernel
（csrc/jit_kernels/heuristics.hpp）。kernel 本身已支持 runtime M（compiled_dims="nk"），
但新 M 跨过启发式分界点时会触发新的 bisheng 编译，服务表现为冷 prompt 首 token 阻塞
17-21 s。`sparse_mqa_logits_metadata` 的模板参数也随 T 变化。

本工具**不改热路径启发式**（零性能/数值风险），而是用 DeepGEMM 官方
`deep_gemm.testing.par_compile.dry_run()` + meta tensor（不占 HBM、不启动 kernel）
把服务允许的全部形状对应的 kernel 预编译到独立缓存根，并可用 `--verify` 证明同一
枚举在只读预热根上 0 次编译。

并行方式：DeepGEMM C++ 接口在多线程 Python 调用下实测触发过堆损坏（double free，
见 WORKLOG ROI-1 首轮失败），因此采用**多进程分片**：每个子进程单线程顺序调用 API，
子进程 i 绑定 NPU 卡 i%8；分片按 (kind, shape) 组内 M 区间连续切分，避免相邻 M 的
同 config 跨进程重复编译，同时均衡各进程的编译量。

服务约束（ascend/deploy/serving/config.example.json）:
  max_num_batched_tokens=2048, max_num_seqs=1, chunked_prefill=True,
  max_seq_len=32768。

覆盖集合（由 2026-12-10 capture_deepgemm_calls.py 实捕清单核验，全部命中 0 漏）:
  1) fp8_fp4_gemm_nt Normal：7 个 (N,K) 形状，M = 1..2048 逐值；
  2) bf16_gemm_nt Normal：4 个 (N,K,out) 形状 M=1..2048；KProject (128,512)
     M=1..2048（捕获实测：C2 层用 floor(T/2)、C1 层直接用 T；首版按 floor(T/2) 只扫到 1024，
     服务 1674-token 冷形状探测抓到 1 次 KProject 编译后已修正为全量 1..2048）；lm_head (129280,5120) M=1；
  3) fp8_einsum "bhr,hdr->bhd"：T=1..2048（batch=8, N=1024, K=4096）；
  4) m_grouped_fp8_fp4_gemm_nt_contiguous：2 个专家形状（N=4608,K=5120 与
     N=5120,K=2304, G=52），M ∈ {1, 3329} ∪ {64,128,...,101632}。上界推导：
     每个 DP rank 每步最多 T=2048 token × topk 6，8 rank 全局 ≤ 98304 条
     token-expert 对；m_pad = Σ_e 64*ceil(cnt_e/64) ≤ 全局对 + 52*63 = 101580，
     向上取 64 倍数 = 101632；3329 = 52*64+1 为 T=1 fast 路径持久行容量，M=1 为
     实捕到的单行形状；
  5) get_sparse_mqa_logits_metadata：T=1..2048（模板含
     min(56,ceil(T/4)) / min(28,T) / min(...,ceil(T/512))），qk_dtype=int8(FP4),
     sparse_block_kv=8；
  6) 其余与 T 无关的 attention / paged / transform_sf kernel 来自基线缓存
     （--base-cache 复制补齐，保证根自包含）。

边界
----
* 仅覆盖当前服务约束（max_num_batched_tokens=2048 / max_num_seqs=1）；若调大
  max_num_batched_tokens 或启用 max_num_seqs>1（static decode 桶），需扩大 sweep。
* DeepJIT cache key 含 DeepGEMM 版本/头文件/编译器版本哈希：升级 DeepGEMM、改
  头文件或 bisheng/CANN 后必须重建本缓存根（MANIFEST.json 记录版本与条目校验和）。
* TileLang 缓存不在本工具范围（见 README「冷形状 JIT 预热」节）。

用法（950PR，source deepinfer-env-ub950.sh 后）:
  build : python3 prewarm_deepgemm_jit.py --build --out-root /home/mch/dev/jit-warmup-v1/deep_gemm \
              [--base-cache /home/mch/.dj] [--workers 8]
  verify: python3 prewarm_deepgemm_jit.py --verify --out-root /home/mch/dev/jit-warmup-v1/deep_gemm
  plan  : python3 prewarm_deepgemm_jit.py --plan
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# 模型/服务形状常量（与 docs / capture 对齐）
# --------------------------------------------------------------------------- #
MAX_PREFILL_TOKENS = 2048                 # config max_num_batched_tokens
FP8_NT_SHAPES = [
    (1792, 5120), (5120, 8192), (4608, 5120), (5120, 2304),
    (32768, 1280), (36864, 1280), (25600, 6144),
]
BF16_NT_SHAPES = [                        # (N, K, cd_dtype)
    (384, 5120, "float32"),
    (1056, 5120, "float32"),
    (512, 5120, "bfloat16"),
    (32, 5120, "bfloat16"),
    (129280, 5120, "float32"),            # lm_head, M=1
]
BF16_KPROJ_SHAPE = (128, 512, "bfloat16")  # KProject: C1 layers M=T, C2 layers M=floor(T/2) -> 1..2048
EINSUM_BATCH, EINSUM_H = 8, 4096
MG_SHAPES = [                             # (N, K, G)
    (4608, 5120, 52),
    (5120, 2304, 52),
]
MG_MAX_M = 8 * MAX_PREFILL_TOKENS * 6 + 52 * 63      # 101580
MG_MAX_M = (MG_MAX_M + 63) // 64 * 64                # 101632
MG_SPECIAL_M = [1, 52 * 64 + 1]                      # 1, 3329
SPARSE_BLOCK_KV = 8
# DeepInfer MQA 把 prefill query 按 compute_chunk_size 切片后再调 metadata：
# chunk = min(8192, DEEPINFER_INDEX_ATTN_MEMORY_LIMIT // (max_kv_len*2) // 8 * 8)，
# 生产 env=16777216 / config max_model_len=32768 下实测 chunk=512（capture T=2048 -> 4x512），
# 故 T<=512，num_schedule_cores 恒为 1；T>512 的 schedule>1 模板会在 bisheng 15.0.5 触发 ICE（见 README 边界）。
SPARSE_MAX_TOKENS = 512
RECIPE_FP8 = (1, 1, 32)


def mg_m_values() -> list[int]:
    vals = list(range(64, MG_MAX_M + 1, 64))
    vals.extend(MG_SPECIAL_M)
    return sorted(set(vals))


def task_groups() -> list[tuple[str, tuple, list[int]]]:
    """(kind, shape_params, m_values)；子进程按组内 M 连续分片。"""
    groups: list[tuple[str, tuple, list[int]]] = []
    ms_full = list(range(1, MAX_PREFILL_TOKENS + 1))
    for N, K in FP8_NT_SHAPES:
        groups.append(("fp8_nt", (N, K), ms_full))
    for N, K, cd in BF16_NT_SHAPES:
        groups.append(("bf16_nt", (N, K, cd), [1] if N == 129280 else ms_full))
    N, K, cd = BF16_KPROJ_SHAPE
    groups.append(("bf16_nt", (N, K, cd), ms_full))
    groups.append(("einsum", (), ms_full))
    for N, K, G in MG_SHAPES:
        groups.append(("mgrouped", (N, K, G), mg_m_values()))
    groups.append(("sparse_meta", (), list(range(1, SPARSE_MAX_TOKENS + 1))))
    return groups


def split_contiguous(values: list[int], shard_id: int, shard_count: int) -> list[int]:
    """第 shard_id 片（其余片轮流分担余数），保持连续 M 区间以减少跨进程重复编译。"""
    if not values:
        return []
    base, rem = divmod(len(values), shard_count)
    sizes = [base + (1 if i < rem else 0) for i in range(shard_count)]
    lo = sum(sizes[:shard_id])
    return values[lo:lo + sizes[shard_id]]


def shard_groups(shard_id: int, shard_count: int) -> list[tuple[str, tuple, list[int]]]:
    out = []
    for kind, params, ms in task_groups():
        part = split_contiguous(ms, shard_id, shard_count)
        if part:
            out.append((kind, params, part))
    return out


# --------------------------------------------------------------------------- #
# 单进程 dry-run 调用实现（meta tensor）
# --------------------------------------------------------------------------- #
def meta(shape, stride, dtype):
    import torch
    return torch.empty_strided(tuple(shape), tuple(stride), dtype=dtype, device="meta")


def call_one(kind: str, params: tuple, M: int):
    import torch, deep_gemm
    if kind == "fp8_nt":
        N, K = params
        a = meta([M, K], [K, 1], torch.float8_e4m3fn)
        sfa = meta([M, K // 64], [1, M], torch.int16)
        b = meta([N, K], [K, 1], torch.float8_e4m3fn)
        sfb = meta([N, K // 64], [1, N], torch.int16)
        d = meta([M, N], [N, 1], torch.bfloat16)
        deep_gemm.fp8_fp4_gemm_nt((a, sfa), (b, sfb), d, None, recipe=RECIPE_FP8)
    elif kind == "bf16_nt":
        N, K, cd_name = params
        cd = getattr(torch, cd_name)
        a = meta([M, K], [K, 1], torch.bfloat16)
        b = meta([N, K], [K, 1], torch.bfloat16)
        d = meta([M, N], [N, 1], cd)
        deep_gemm.bf16_gemm_nt(a, b, d)
    elif kind == "einsum":
        T = M
        a = meta([T, EINSUM_BATCH, EINSUM_H],
                 [EINSUM_BATCH * EINSUM_H, EINSUM_H, 1], torch.float8_e4m3fn)
        sfa = meta([T, EINSUM_BATCH, 64], [1, 64 * T, T], torch.int16)
        b = meta([EINSUM_BATCH, 1024, EINSUM_H],
                 [1024 * EINSUM_H, EINSUM_H, 1], torch.float8_e4m3fn)
        sfb = meta([EINSUM_BATCH, 1024, 64], [1024 * 64, 1, 1024], torch.int16)
        d = meta([T, EINSUM_BATCH, 1024], [8192, 1024, 1], torch.bfloat16)
        deep_gemm.fp8_einsum("bhr,hdr->bhd", (a, sfa), (b, sfb), d, None, recipe=RECIPE_FP8)
    elif kind == "mgrouped":
        N, K, G = params
        a = meta([M, K], [K, 1], torch.float8_e4m3fn)
        sfa = meta([M, K // 64], [1, M], torch.int16)
        b = meta([G, N, K // 2], [N * (K // 2), K // 2, 1], torch.int8)
        sfb = meta([G, N, K // 64], [N * (K // 64), 1, N], torch.int16)
        d = meta([M, N], [N, 1], torch.bfloat16)
        gl = meta([G], [1], torch.int32)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a, sfa), (b, sfb), d, gl, recipe_a=(1, 32), recipe_b=(1, 32),
            use_psum_layout=True, expected_m_for_psum_layout=None)
    elif kind == "sparse_meta":
        T = M
        cu_start = meta([T], [1], torch.int32)
        cu_end = meta([T], [1], torch.int32)
        idx = meta([T, 2048], [2048, 1], torch.int32)
        deep_gemm.get_sparse_mqa_logits_metadata(
            cu_start, cu_end, MAX_PREFILL_TOKENS, idx, torch.int8, SPARSE_BLOCK_KV)
    else:
        raise ValueError(kind)


def child_worker(shard_id: int, shard_count: int, cache_dir: str, result_path: Path) -> int:
    # 环境变量必须早于 deep_gemm/deep_jit Runtime 构造（set_dry_run 首次触发）
    os.environ["DG_JIT_CACHE_DIR"] = cache_dir
    t0 = time.time()
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(0)
    import deep_gemm
    from deep_gemm.testing.par_compile import dry_run

    groups = shard_groups(shard_id, shard_count)
    n_calls = 0
    with dry_run():
        for kind, params, ms in groups:
            for M in ms:
                call_one(kind, params, M)
                n_calls += 1
    result = {
        "shard_id": shard_id,
        "calls": n_calls,
        "elapsed_s": round(time.time() - t0, 2),
        "cache_dir": cache_dir,
        "deep_gemm": getattr(deep_gemm, "__version__", "unknown"),
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", "unknown"),
        "python": sys.version.split()[0],
    }
    result_path.write_text(json.dumps(result), encoding="utf-8")
    return 0


def count_entries(root: Path) -> dict[str, int]:
    cache = root / "cache"
    if not cache.is_dir():
        return {}
    counts: dict[str, int] = {}
    for p in cache.iterdir():
        if p.is_dir() and (p / ".committed").exists():
            tag = p.name.split(".", 1)[0]
            counts[tag] = counts.get(tag, 0) + 1
    return counts


def copy_missing_base(base_cache: Path, out_root: Path) -> int:
    src = base_cache / "cache"
    dst = out_root / "cache"
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    if not src.is_dir():
        return copied
    for entry in sorted(src.iterdir()):
        if not (entry / ".committed").exists():
            continue
        target = dst / entry.name
        if target.exists():
            continue
        shutil.copytree(entry, target, symlinks=True)
        copied += 1
    return copied


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_root: Path, elapsed: float, shard_results: list[dict], base_cache: Path | None):
    cache = out_root / "cache"
    entries = []
    total_bytes = 0
    for p in sorted(cache.iterdir()):
        if not (p / ".committed").exists():
            continue
        files = {}
        for child in sorted(p.iterdir()):
            if child.is_file():
                sz = child.stat().st_size
                total_bytes += sz
                files[child.name] = {"bytes": sz, "sha256": sha256_file(child)}
        entries.append({"name": p.name, "files": files})
    r0 = shard_results[0] if shard_results else {}
    manifest = {
        "schema": "ub950-deepgemm-warmup-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": os.uname().nodename,
        "model_constraints": {
            "max_prefill_tokens": MAX_PREFILL_TOKENS,
            "max_num_seqs": 1,
            "fp8_nt_shapes": FP8_NT_SHAPES,
            "bf16_nt_shapes": BF16_NT_SHAPES,
            "bf16_kproj_shape": BF16_KPROJ_SHAPE,
            "mg_shapes": MG_SHAPES,
            "mg_max_m": MG_MAX_M,
            "mg_special_m": MG_SPECIAL_M,
            "sparse_block_kv": SPARSE_BLOCK_KV,
            "sparse_max_tokens": SPARSE_MAX_TOKENS,
        },
        "versions": {
            "deep_gemm": r0.get("deep_gemm"),
            "torch": r0.get("torch"),
            "torch_npu": r0.get("torch_npu"),
            "python": r0.get("python"),
        },
        "base_cache": str(base_cache) if base_cache else None,
        "shards": shard_results,
        "sweep_wall_s": round(elapsed, 2),
        "entry_counts": count_entries(out_root),
        "total_entries": len(entries),
        "total_bytes": total_bytes,
        "entries": entries,
    }
    (out_root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def spawn_shards(shard_count: int, mode: str, out_root: Path, base_cache: Path,
                 tmp_root: Path | None) -> list[dict]:
    """多进程分片执行；每个子进程绑定一张卡 (i % 8)。"""
    shard_count = max(1, min(shard_count, 16))
    logs_dir = Path(tempfile.mkdtemp(prefix="prewarm_shard_logs_"))
    print(f"PREWARM_LOGS shard_logs={logs_dir}", flush=True)
    procs = []
    results_files = []
    for i in range(shard_count):
        result_path = logs_dir / f"shard-{i}.json"
        log_path = logs_dir / f"shard-{i}.log"
        if mode == "build":
            cache_dir = f"{out_root}:{base_cache}"
        else:
            shard_tmp = tmp_root / f"shard-{i}"
            shard_tmp.mkdir(parents=True, exist_ok=True)
            cache_dir = f"{shard_tmp}:{out_root}"
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(i % 8)
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--_child-worker",
            "--shard-id", str(i),
            "--shard-count", str(shard_count),
            "--cache-dir", cache_dir,
            "--result-path", str(result_path),
        ]
        lf = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((i, proc, lf, result_path, log_path))
        results_files.append(result_path)
    failures = []
    for i, proc, lf, result_path, log_path in procs:
        rc = proc.wait()
        lf.close()
        if rc != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            failures.append(f"shard {i} rc={rc} log={log_path}\n{tail}")
    if failures:
        raise RuntimeError("child shard failures:\n" + "\n---\n".join(failures))
    return [json.loads(p.read_text(encoding="utf-8")) for p in results_files], logs_dir


def main() -> int:
    argv = sys.argv[1:]
    # 隐藏内部子进程入口（不走 argparse 主参数校验）
    if "--_child-worker" in argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--_child-worker", action="store_true")
        ap.add_argument("--shard-id", type=int, required=True)
        ap.add_argument("--shard-count", type=int, required=True)
        ap.add_argument("--cache-dir", required=True)
        ap.add_argument("--result-path", type=Path, required=True)
        a = ap.parse_args(argv)
        return child_worker(a.shard_id, a.shard_count, a.cache_dir, a.result_path)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="仅打印枚举任务数，不导入 torch/NPU")
    g.add_argument("--build", action="store_true", help="编译缺失 kernel 到 --out-root 并复制基线/写 manifest")
    g.add_argument("--verify", action="store_true", help="用临时可写首根 + 只读 out-root 验证 0 编译")
    ap.add_argument("--out-root", type=Path, default=Path("/home/mch/dev/jit-warmup-v1/deep_gemm"))
    ap.add_argument("--base-cache", type=Path, default=Path("/home/mch/.dj"))
    ap.add_argument("--workers", type=int, default=8, help="子进程数（1..16，绑定 NPU 卡 i%%8）")
    ap.add_argument("--skip-copy", action="store_true", help="build 时不把 base-cache 缺失条目复制进根")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    groups = task_groups()
    n_calls = sum(len(ms) for _k, _p, ms in groups)
    by_kind: dict[str, int] = {}
    for kind, _p, ms in groups:
        by_kind[kind] = by_kind.get(kind, 0) + len(ms)
    print(f"PREWARM_PLAN calls={n_calls} by_kind={by_kind} groups={len(groups)} "
          f"mg_max_m={MG_MAX_M} ts={time.strftime('%FT%T%z')}", flush=True)
    if args.plan:
        print("PREWARM_PLAN verdict=PASS (no torch/npu imported)")
        return 0

    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.verify:
        tmp = Path(tempfile.mkdtemp(prefix="prewarm_verify_"))
        try:
            results, logs_dir = spawn_shards(args.workers, "verify", args.out_root, args.base_cache, tmp)
            elapsed = max(r["elapsed_s"] for r in results) if results else 0.0
            leaked = {}
            total_missing = 0
            for i in range(len(results)):
                for tag, n in count_entries(tmp / f"shard-{i}").items():
                    leaked[tag] = leaked.get(tag, 0) + n
                    total_missing += n
            verdict = "PASS" if total_missing == 0 else "FAIL"
            print(f"PREWARM_VERIFY verdict={verdict} calls={n_calls} shards={len(results)} "
                  f"missing_kernels={total_missing} max_shard_s={elapsed:.2f} leaked={leaked} "
                  f"shard_logs={logs_dir} ts={time.strftime('%FT%T%z')}")
            return 0 if total_missing == 0 else 2
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # --build
    before = count_entries(args.out_root)
    results, logs_dir = spawn_shards(args.workers, "build", args.out_root, args.base_cache, None)
    elapsed = max(r["elapsed_s"] for r in results) if results else 0.0
    mid = count_entries(args.out_root)
    copied = 0 if args.skip_copy else copy_missing_base(args.base_cache, args.out_root)
    if not args.skip_manifest:
        manifest = write_manifest(args.out_root, elapsed, results, args.base_cache)
    else:
        manifest = {"total_entries": sum(count_entries(args.out_root).values()), "total_bytes": -1}
    new_by_kind = {k: mid.get(k, 0) - before.get(k, 0) for k in sorted(set(mid) | set(before))}
    print(f"PREWARM_BUILD verdict=PASS out_root={args.out_root} calls={n_calls} "
          f"new_entries={new_by_kind} baseline_copied={copied} total_entries={manifest['total_entries']} "
          f"total_bytes={manifest['total_bytes']} max_shard_s={elapsed:.2f} "
          f"wall_s={time.time()-t0:.2f} shard_logs={logs_dir} ts={time.strftime('%FT%T%z')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
