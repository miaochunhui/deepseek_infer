#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""npu_power_sampler.py -- bounded read-only NPU power/status sampler (runs on 950PR).

Emits one JSON line per sample plus a final POWER_SUMMARY line. Never calls npu-smi set
and never modifies system/service state.
"""
from __future__ import annotations

import argparse
import json
import re
import ssl
import statistics
import subprocess
import time
import urllib.request

CARD_RE = re.compile(r"^\|\s*(\d+)\s+")


def read_loadavg():
    with open("/proc/loadavg", encoding="utf-8") as fh:
        parts = fh.read().split()
    return [float(parts[0]), float(parts[1]), float(parts[2])]


def sample_power():
    vals = []
    for card_id in range(8):
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "power", "-i", str(card_id)], text=True, timeout=15)
        m = re.search(r"NPU Real-time Power\(W\)\s*:\s*([0-9.]+)", out)
        if not m:
            raise RuntimeError("power field missing for card %d" % card_id)
        vals.append({"id": card_id, "power_w": float(m.group(1))})
    return vals


def sample_health():
    ctx = ssl._create_unverified_context()
    try:
        with urllib.request.urlopen("https://127.0.0.1:9500/healthz", context=ctx, timeout=3) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001
        return {"error": type(exc).__name__}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--health", action="store_true")
    args = ap.parse_args()
    t_end = time.time() + args.duration
    rows = []
    while time.time() < t_end:
        t0 = time.time()
        try:
            cards = sample_power()
        except Exception as exc:  # noqa: BLE001
            cards = [{"error": type(exc).__name__}]
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "epoch": round(t0, 3),
            "phase": args.phase,
            "load": read_loadavg(),
            "cards": cards,
        }
        if args.health:
            rec["healthz"] = sample_health()
        rec["dur_ms"] = round((time.time() - t0) * 1000, 1)
        print("POWER_SAMPLE " + json.dumps(rec, ensure_ascii=False), flush=True)
        rows.append(rec)
        dt = args.interval - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)
    good = [r for r in rows if len(r["cards"]) == 8 and all("power_w" in c for c in r["cards"])]
    per_card_med = {}
    for card_id in range(8):
        vals = [r["cards"][card_id]["power_w"] for r in good]
        if vals:
            per_card_med[str(card_id)] = {
                "min": min(vals), "median": statistics.median(vals), "max": max(vals),
            }
    sums = [sum(c["power_w"] for c in r["cards"]) for r in good]
    summary = {
        "phase": args.phase,
        "samples": len(rows),
        "good_samples": len(good),
        "duration_s": args.duration,
        "interval_s": args.interval,
        "load1_min_med_max": (
            min((r["load"][0] for r in rows), default=None),
            statistics.median([r["load"][0] for r in rows]) if rows else None,
            max((r["load"][0] for r in rows), default=None),
        ),
        "node_sum_w": {
            "min": min(sums) if sums else None,
            "median": statistics.median(sums) if sums else None,
            "max": max(sums) if sums else None,
        },
        "per_card": per_card_med,
    }
    print("POWER_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
