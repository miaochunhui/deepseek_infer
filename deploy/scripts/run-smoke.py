#!/usr/bin/env python3
"""DeepInfer 冒烟入口：设置环境后调用 examples/offline_inference.py。

用法：python3 scripts/run-smoke.py --ep 8 [--repo /home/mch/dev/DeepInfer] [--timeout 1800]
判定行：SMOKE verdict=PASS|FAIL rc=<n>
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepInfer EP 冒烟")
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--repo", default="/home/mch/dev/DeepInfer")
    ap.add_argument("--model-dir", default="/home/mch/dev/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    repo = pathlib.Path(args.repo)
    if not (repo / "examples" / "offline_inference.py").is_file():
        print("SMOKE verdict=FAIL reason=repo_missing path=%s" % repo)
        return 2
    env = dict(os.environ)
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES", ",".join(str(i) for i in range(args.ep)))
    env.setdefault("CUDA_VISIBLE_DEVICES", env["ASCEND_RT_VISIBLE_DEVICES"])
    env.setdefault("WORLD_SIZE", "1")
    env.setdefault("RANK", "0")
    env["DEEPINFER_HF_MODEL_DIR"] = args.model_dir
    cmd = [sys.executable, "examples/offline_inference.py", "--ep", str(args.ep), "--cp", "1"]
    print("RUN", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=repo, env=env, timeout=args.timeout)
    print("SMOKE verdict=%s rc=%d ep=%d" % ("PASS" if proc.returncode == 0 else "FAIL", proc.returncode, args.ep))
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
