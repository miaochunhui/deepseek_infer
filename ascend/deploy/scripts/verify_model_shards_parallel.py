#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_model_shards_parallel.py -- 并行权重分片 sha256 校验（多进程；对照 ModelScope 官方清单）。

背景：verify-model.py --sha256 单进程顺序哈希，单核实测 ~33% 等效速度（约 550 MB/s），510 GB 需 ~15 分钟；
本机有 256 逻辑核 + NVMe RAID，瓶颈纯粹在“只用一个核”。本脚本用多进程把 48 个分片并行哈希，并把结果与
ModelScope API 的官方 sha256 清单逐文件对照（不把官方哈希写死在脚本里）。

用法：
  python3 verify_model_shards_parallel.py --dir /home/mch/dev/models/DeepSeek-V4.1-Flash-1017 --jobs 16 [--out result.tsv]
  python3 verify_model_shards_parallel.py --selftest
判定行：
  MODEL_SHA256 verdict=PASS|FAIL files=<n> bytes=<n> jobs=<j> wall_s=<sec> mb_per_s=<x> matched=<n> mismatched=<n> missing_in_local=<n> missing_in_manifest=<n>
每行 SHA256 结果立即 flush（SHA256 <hex> <name>），中断可续看已完成的分片。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import pathlib
import sys
import tempfile
import time
import urllib.request

API = "https://modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
BUF = 32 * 1024 * 1024


def sha256_file(path_str: str) -> tuple[str, str, int, int]:
    p = pathlib.Path(path_str)
    h = hashlib.sha256()
    n = 0
    with p.open("rb") as fh:
        while True:
            buf = fh.read(BUF)
            if not buf:
                break
            h.update(buf)
            n += len(buf)
    return h.hexdigest(), p.name, n, int(time.time())


def fetch_manifest(timeout: int = 60) -> dict[str, dict]:
    req = urllib.request.Request(API, headers={"User-Agent": "verify-model-parallel/1"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        data = json.load(fh)
    out = {}
    for item in data["Data"]["ModelInfos"]["safetensor"]["files"]:
        out[item["name"]] = {"size": int(item.get("size", -1)), "sha256": (item.get("sha256") or "").lower()}
    return out


def run_hash(files: list[pathlib.Path], jobs: int, out_fh=None) -> tuple[dict[str, str], int, float]:
    t0 = time.time()
    results: dict[str, str] = {}
    total = sum(f.stat().st_size for f in files)
    with mp.Pool(processes=jobs) as pool:
        for digest, name, nbytes, _ts in pool.imap_unordered(sha256_file, [str(f) for f in files], chunksize=1):
            results[name] = digest
            line = "SHA256 %s %s (%d bytes, done %d/%d, %.0fs)" % (digest, name, nbytes, len(results), len(files), time.time() - t0)
            print(line, flush=True)
            if out_fh is not None:
                out_fh.write("%s\t%s\n" % (name, digest))
                out_fh.flush()
    return results, total, time.time() - t0


def selftest() -> int:
    with tempfile.TemporaryDirectory() as td:
        files = []
        want = {}
        for i in range(5):
            p = pathlib.Path(td) / ("shard-%02d.bin" % i)
            payload = bytes([i]) * (1024 * (i + 1))
            p.write_bytes(payload)
            files.append(p)
            want[p.name] = hashlib.sha256(payload).hexdigest()
        got, total, _wall = run_hash(files, 3, out_fh=None)
        ok = got == want and total == sum(len(bytes([i]) * (1024 * (i + 1))) for i in range(5))
    print("MODEL_SHA256_SELFTEST verdict=%s files=%d matched=%d" % ("PASS" if ok else "FAIL", len(want), sum(1 for k in want if got.get(k) == want[k])))
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="/home/mch/dev/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default="", help="TSV 落盘（name<TAB>sha256），可断点查看")
    ap.add_argument("--manifest-json", default="", help="离线官方清单 JSON（缺省从 ModelScope API 现取）")
    ap.add_argument("--no-manifest", action="store_true", help="只算哈希，不与官方清单对照")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    root = pathlib.Path(args.dir)
    files = sorted(root.glob("model-*.safetensors"))
    if not files:
        print("MODEL_SHA256 verdict=FAIL reason=no_shards dir=%s" % root)
        return 2
    out_fh = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        got, total, wall = run_hash(files, max(1, args.jobs), out_fh)
    finally:
        if out_fh is not None:
            out_fh.close()
    mbps = (total / 1e6) / wall if wall > 0 else 0.0
    if args.no_manifest:
        print("MODEL_SHA256 verdict=HASHED files=%d bytes=%d jobs=%d wall_s=%.1f mb_per_s=%.0f manifest=skipped" % (
            len(files), total, args.jobs, wall, mbps))
        return 0
    try:
        if args.manifest_json:
            raw = json.loads(pathlib.Path(args.manifest_json).read_text(encoding="utf-8"))
            manifest = {x["name"]: {"size": int(x.get("size", -1)), "sha256": (x.get("sha256") or "").lower()}
                        for x in raw["Data"]["ModelInfos"]["safetensor"]["files"]}
        else:
            manifest = fetch_manifest()
    except Exception as exc:  # noqa: BLE001
        print("MODEL_SHA256 verdict=FAIL reason=manifest_fetch_failed err=%s:%s" % (type(exc).__name__, str(exc)[:120]))
        return 2
    local_names = {f.name for f in files}
    man_shards = {k: v for k, v in manifest.items() if k.startswith("model-") and k.endswith(".safetensors")}
    matched = sum(1 for k in local_names & set(man_shards) if got.get(k) == man_shards[k]["sha256"])
    mismatched = sorted(k for k in local_names & set(man_shards) if got.get(k) != man_shards[k]["sha256"])
    missing_local = sorted(set(man_shards) - local_names)
    missing_manifest = sorted(local_names - set(man_shards))
    for k in mismatched:
        print("MISMATCH %s local=%s manifest=%s manifest_size=%s local_size=%s" % (
            k, got.get(k, "?")[:16], man_shards[k]["sha256"][:16], man_shards[k]["size"],
            next((f.stat().st_size for f in files if f.name == k), -1)), flush=True)
    ok = not mismatched and not missing_local and not missing_manifest
    print("MODEL_SHA256 verdict=%s files=%d bytes=%d jobs=%d wall_s=%.1f mb_per_s=%.0f matched=%d mismatched=%d missing_in_local=%d missing_in_manifest=%d manifest_shards=%d" % (
        "PASS" if ok else "FAIL", len(files), total, args.jobs, wall, mbps, matched, len(mismatched),
        len(missing_local), len(missing_manifest), len(man_shards)))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
