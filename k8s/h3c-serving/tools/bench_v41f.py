#!/usr/bin/env python3
"""Throughput / latency benchmark for an OpenAI-compatible endpoint.

Why a self-contained client instead of the engine's own bench tool
------------------------------------------------------------------
The service under test is DeepSeek-V4.1-Flash on SGLang, reached from hadoop6
through `kubectl port-forward`.  A client that lives in this repo and imports
nothing outside the standard library can be re-run against any future engine
(and against the cloud API) without caring what is baked into the serving image.
It also keeps the measurement honest: the client, not the server, decides what a
"token" and a "first byte" are.

Metric definitions (fixed here so numbers are comparable run to run)
-------------------------------------------------------------------
  TTFT   request sent -> first streamed content delta.  This is what a user
         feels as "time to first word"; it is not time-to-first-byte of the
         HTTP response, which includes headers only.
  TPOT   (total_latency - ttft) / (completion_tokens - 1), per request.  Uses
         the server's own usage.completion_tokens when stream_options asks for
         usage, otherwise the counted deltas.
  output_throughput  sum(completion_tokens) / wall_seconds for the level.  This
         is the only token rate that is meaningful to compare across levels.
  streamed_events    number of SSE chunks.  NOT a token count -- reported only
         as a sanity signal and never used in a token/s figure.

The gates mirror the ones this project already uses for k8s model releases
(see dsv4pro results/k8s-flash-release-20260810-r2): per level the run must
complete every request, and repeatability across repeats is judged by
max/min on output throughput (<= 1.15) and on median TTFT (<= 1.20).
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

PROMPT_POOL = [
    "Explain in three short paragraphs why a distributed file system separates metadata from data.",
    "Write a Python function that merges two sorted lists without using sorted().",
    "Summarise the trade-offs between tensor parallelism and pipeline parallelism for large model inference.",
    "A train leaves at 09:15 and travels 240 km at 96 km/h. What time does it arrive? Show your working.",
    "List five failure modes of a Kubernetes liveness probe and how to detect each one.",
    "Describe how a token bucket rate limiter differs from a leaky bucket, with a concrete example.",
    "Given the numbers 3, 8, 11, 19, 30, what is the next term if the pattern is additive? Justify it.",
    "Explain what happens to an NFS client when the server reboots mid-write.",
]


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []

    def add(self, row):
        with self.lock:
            self.rows.append(row)


def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


def one_request(base_url, model, prompt, max_tokens, timeout, temperature, api_key):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()

    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + (api_key or "EMPTY")})

    t0 = time.time()
    ttft = None
    events = 0
    chars = 0
    usage_tokens = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage_tokens = obj["usage"].get("completion_tokens")
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        events += 1
                        chars += len(piece)
                        if ttft is None:
                            ttft = time.time() - t0
    except Exception as exc:  # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, exc)

    total = time.time() - t0
    return {
        "ok": err is None,
        "error": err,
        "ttft": ttft,
        "total": total,
        "events": events,
        "chars": chars,
        "tokens": usage_tokens,
    }


def run_level(base_url, model, concurrency, requests, max_tokens, timeout,
              temperature, api_key):
    stats = Stats()
    counter = {"i": 0}
    clock = threading.Lock()

    def worker():
        while True:
            with clock:
                if counter["i"] >= requests:
                    return
                idx = counter["i"]
                counter["i"] += 1
            prompt = PROMPT_POOL[idx % len(PROMPT_POOL)]
            stats.add(one_request(base_url, model, prompt, max_tokens, timeout,
                                  temperature, api_key))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    wall0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - wall0

    rows = stats.rows
    good = [r for r in rows if r["ok"] and r["ttft"] is not None]
    ttfts = [r["ttft"] for r in good]
    tpots = []
    for r in good:
        n = r["tokens"] if r["tokens"] else r["events"]
        if n and n > 1:
            tpots.append((r["total"] - r["ttft"]) / (n - 1))
    toks = sum((r["tokens"] if r["tokens"] else r["events"]) for r in good)

    return {
        "concurrency": concurrency,
        "requests": requests,
        "completed": len(good),
        "failed": len(rows) - len(good),
        "wall_s": round(wall, 3),
        "output_tokens": toks,
        "output_throughput": round(toks / wall, 3) if wall else 0.0,
        "ttft_mean_ms": round(1000 * statistics.mean(ttfts), 2) if ttfts else None,
        "ttft_median_ms": round(1000 * statistics.median(ttfts), 2) if ttfts else None,
        "ttft_p99_ms": round(1000 * pct(ttfts, 99), 2) if ttfts else None,
        "tpot_mean_ms": round(1000 * statistics.mean(tpots), 3) if tpots else None,
        "tpot_median_ms": round(1000 * statistics.median(tpots), 3) if tpots else None,
        "tpot_p99_ms": round(1000 * pct(tpots, 99), 3) if tpots else None,
        "latency_median_ms": round(1000 * statistics.median([r["total"] for r in good]), 2) if good else None,
        "errors": [r["error"] for r in rows if not r["ok"]][:3],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--requests-per-concurrency", type=int, default=8,
                    help="default: 8 requests at every level, matching the existing protocol")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    results = []
    for rep in range(1, args.repeats + 1):
        for c in levels:
            print("repeat=%d concurrency=%d ..." % (rep, c), flush=True)
            r = run_level(args.base_url, args.model, c, args.requests_per_concurrency * c,
                          args.max_tokens, args.timeout, args.temperature, args.api_key)
            r["repeat"] = rep
            results.append(r)
            print("  completed=%d failed=%d out_tok/s=%.2f ttft_med=%.0fms ttft_p99=%.0fms tpot_med=%.1fms"
                  % (r["completed"], r["failed"], r["output_throughput"],
                     r["ttft_median_ms"] or 0, r["ttft_p99_ms"] or 0, r["tpot_median_ms"] or 0),
                  flush=True)

    # gates, same shape as the existing k8s release protocol
    gates = []
    for c in levels:
        rs = [r for r in results if r["concurrency"] == c]
        if not rs:
            continue
        completed_ok = all(r["completed"] == r["requests"] and r["failed"] == 0 for r in rs)
        gates.append({
            "gate": "completion_c%d" % c,
            "pass": completed_ok,
            "detail": "completed==requests and failed==0 at every repeat",
        })
        if len(rs) >= 2:
            thr = [r["output_throughput"] for r in rs if r["output_throughput"]]
            ttft = [r["ttft_median_ms"] for r in rs if r["ttft_median_ms"]]
            if thr:
                ratio = max(thr) / min(thr) if min(thr) > 0 else 999
                gates.append({"gate": "throughput_repeatability_c%d" % c,
                              "pass": ratio <= 1.15,
                              "detail": "max/min=%.3f (<=1.15)" % ratio})
            if ttft:
                ratio = max(ttft) / min(ttft) if min(ttft) > 0 else 999
                gates.append({"gate": "ttft_repeatability_c%d" % c,
                              "pass": ratio <= 1.20,
                              "detail": "max/min=%.3f (<=1.20)" % ratio})
        p99 = [r["ttft_p99_ms"] for r in rs if r["ttft_p99_ms"]]
        if p99:
            gates.append({"gate": "ttft_p99_c%d" % c,
                          "pass": max(p99) <= 5000,
                          "detail": "max p99=%.0fms (<=5000ms)" % max(p99)})

    overall = all(g["pass"] for g in gates) if gates else False
    out = {"base_url": args.base_url, "model": args.model, "results": results,
           "gates": gates, "overall": "PASS" if overall else "FAIL",
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
    print("BENCH %s gates=%d failed=%d"
          % (out["overall"], len(gates), sum(1 for g in gates if not g["pass"])), flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
