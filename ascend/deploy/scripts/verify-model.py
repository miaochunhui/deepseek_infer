#!/usr/bin/env python3
"""模型完整性校验：48 个 shard 存在、index/tokenizer 可解析、可选 sha256 与 ModelScope 对照。

用法：python3 scripts/verify-model.py [--dir /home/mch/dev/models/DeepSeek-V4.1-Flash-1017] [--sha256]
判定行：MODEL verdict=PASS|FAIL shards=<n> bytes=<n>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

EXPECTED_SHARDS = 48
EXPECTED_BYTES = 510310549975


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(64 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash 模型完整性校验")
    ap.add_argument("--dir", default="/home/mch/dev/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--sha256", action="store_true", help="逐文件算 sha256（慢，约 5 分钟）")
    args = ap.parse_args()
    root = pathlib.Path(args.dir)
    ok = True
    shards = sorted(root.glob("model-*.safetensors"))
    parts = sorted(root.glob("*.part"))
    index = root / "model.safetensors.index.json"
    print("shards=%d expected=%d parts=%d" % (len(shards), EXPECTED_SHARDS, len(parts)))
    if len(shards) != EXPECTED_SHARDS or parts:
        ok = False
    total = sum(p.stat().st_size for p in shards)
    print("bytes=%d expected=%d" % (total, EXPECTED_BYTES))
    if total != EXPECTED_BYTES:
        ok = False
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
        print("index tensors=%d total_size=%s" % (len(data.get("weight_map", {})), data.get("metadata", {}).get("total_size")))
    except Exception as exc:  # noqa: BLE001
        print("index parse FAIL", repr(exc)[:160])
        ok = False
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (root / name).is_file():
            print("missing", name)
            ok = False
    if args.sha256:
        # 逐 shard 计算并打印；与 ModelScope 清单对照由调用方完成（避免把官方 sha 写死在脚本里）
        for p in shards:
            print("SHA256 %s %s" % (sha256_of(p), p.name))
    print("MODEL verdict=%s shards=%d bytes=%d" % ("PASS" if ok else "FAIL", len(shards), total))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
