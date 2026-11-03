#!/usr/bin/env python3
"""环境自检：CANN 组件、torch/torch_npu、NPU 数量。判定行 ENV verdict=PASS|FAIL。"""
from __future__ import annotations

import argparse
import glob
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="昇腾 950PR 环境自检")
    ap.add_argument("--cann-root", default=os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.1"))
    args = ap.parse_args()
    ok = True
    checks: list[tuple[str, bool, str]] = []

    libhccl = os.path.join(args.cann_root, "x86_64-linux", "lib64", "libhccl.so")
    checks.append(("libhccl.so", os.path.isfile(libhccl), libhccl))
    ops_glob = os.path.join(args.cann_root, "opp", "built-in", "op_impl", "ai_core", "tbe", "impl", "*")
    ops = sorted(os.path.basename(p) for p in glob.glob(ops_glob) if os.path.isdir(p))
    checks.append(("950 ops impl", len(ops) >= 2, ",".join(ops)))

    try:
        import torch
        import torch_npu  # noqa: F401

        count = int(torch.npu.device_count())
        name = torch.npu.get_device_name(0) if count else "-"
        checks.append(("torch_npu devices", count > 0, "%d %s" % (count, name)))
    except Exception as exc:  # noqa: BLE001
        checks.append(("torch_npu import", False, repr(exc)[:160]))

    for name, passed, detail in checks:
        print("%-20s %s  %s" % (name, "PASS" if passed else "FAIL", detail))
        ok = ok and passed
    print("ENV verdict=%s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
