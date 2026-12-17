#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""8-rank launcher for the W1 direct-path real-model smoke.

Runs the pinned gate5 script inside each rank via w1_smoke_probe.probe_entry,
which injects instrumentation through an instrumented _config.create_llm.
Usage: same arguments as gate5 (passed through via W1_GATE5_ARGV_JSON).
Env: W1_SMOKE_EXP (isolated DeepInfer exp copy), W1_SMOKE_PROBE_DIR, W1_SMOKE_EP=8,
     GATE5_EXP_PATH (pinned gate5 path).
"""
from __future__ import annotations

import json
import os
import sys


def main():
    taskdir = os.path.dirname(os.path.abspath(__file__))
    exp = os.environ.get("W1_SMOKE_EXP") or os.environ.get("EXP")
    if not exp:
        print("FATAL W1_SMOKE_EXP/EXP missing", file=sys.stderr)
        return 2
    examples = os.path.join(exp, "examples")
    for path in (taskdir, examples):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ["W1_SMOKE_EXP"] = exp
    pp = os.environ.get("PYTHONPATH", "")
    if taskdir not in pp.split(":"):
        os.environ["PYTHONPATH"] = (pp + ":" + taskdir) if pp else taskdir
    os.environ["W1_SMOKE_TASKDIR"] = taskdir
    os.environ["W1_GATE5_ARGV_JSON"] = json.dumps(sys.argv[1:])
    gate5 = os.environ.get("GATE5_EXP_PATH") or os.path.join(examples, "experiments_pcie_metrics_gate5.py")
    os.environ["W1_GATE5_PATH"] = gate5
    if not os.path.isfile(gate5):
        print("FATAL gate5 missing: %s" % gate5, file=sys.stderr)
        return 2
    from _launch import launch_dp
    from w1_smoke_probe import probe_entry
    ep = int(os.environ.get("W1_SMOKE_EP", "8"))
    launch_dp(probe_entry, ep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
