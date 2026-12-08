#!/usr/bin/env python3
"""Render the user manual's performance table from a bench_v41f.py result file.

Why this exists: the table in 《用户手册》 is deliberately empty until the service
has actually been measured, and the mapping from bench keys to table rows is the
kind of thing that silently goes wrong when it is done by hand at the end of a
long session (transposed columns, a c8 number copied into the c4 cell, a stale
file).  This reads the JSON the bench already writes and prints the rows
verbatim, so the edit is a paste and the numbers cannot be mistyped.

  python3 tools/perf_table.py                      # newest results/smoke-*/bench.json
  python3 tools/perf_table.py --bench X/bench.json
  python3 tools/perf_table.py --check              # exit 1 unless the bench gates passed

Target table (docs-src/user-guide-body.html.frag, section ⑤): columns c1/c2/c4/c8,
rows output tok/s, TTFT median/P99, TPOT median, completed/failed.  With repeats
the published figure is the median across repeats, and the plain-text summary also
prints the min..max spread the reproducibility gate was checking.
"""
import argparse
import glob
import json
import os
import statistics
import sys

ROWS = [
    ("output tok/s", lambda r: fmt(r.get("output_throughput"), 2)),
    ("TTFT 中位 / P99", lambda r: "%s / %s" % (fmt(r.get("ttft_median_ms"), 0), fmt(r.get("ttft_p99_ms"), 0))),
    ("TPOT 中位", lambda r: fmt(r.get("tpot_median_ms"), 1)),
    ("完成 / 失败", lambda r: "%s / %s" % (fmt(r.get("completed"), 0), fmt(r.get("failed"), 0))),
]
METRIC_KEYS = ["output_throughput", "ttft_median_ms", "ttft_p99_ms", "tpot_median_ms"]


def fmt(v, nd):
    if v is None:
        return "—"
    if nd == 0:
        return "%d" % round(v)
    return ("%." + str(nd) + "f") % v


def newest_bench():
    """The bench.json of the NEWEST smoke run, or None if that run has none.

    Deliberately not "newest bench.json anywhere": when a smoke run dies before
    the benchmark (endpoint unreachable, empty completion, ...), the newest
    bench.json on disk belongs to an *older, passing* run, and --check would
    print CHECK PASS off stale data.  Falling back to an older run has to be an
    explicit --bench.
    """
    dirs = [d for d in glob.glob(os.path.join("results", "smoke-*")) if os.path.isdir(d)]
    if not dirs:
        return None
    newest = max(dirs, key=os.path.getmtime)
    cand = os.path.join(newest, "bench.json")
    return cand if os.path.exists(cand) else None


def median_of(records, key):
    vals = [r[key] for r in records if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=None, help="bench_v41f.py --out file (default: newest under results/)")
    ap.add_argument("--check", action="store_true", help="also fail unless the bench reported overall=PASS")
    args = ap.parse_args()

    path = args.bench or newest_bench()
    if not path or not os.path.exists(path):
        dirs = [d for d in glob.glob(os.path.join("results", "smoke-*")) if os.path.isdir(d)]
        if dirs:
            newest = max(dirs, key=os.path.getmtime)
            print("the newest smoke run (%s) has no bench.json -- that run did not reach the "
                  "benchmark.  Refusing to fall back to an older, passing run; pass "
                  "--bench <file> if reading an older one is deliberate." % newest, file=sys.stderr)
        else:
            print("no bench.json found (pass --bench) -- the service has not been measured yet", file=sys.stderr)
        return 2
    d = json.load(open(path))
    results = d.get("results", [])
    if not results:
        print("bench file %s has no results" % path, file=sys.stderr)
        return 2

    levels = sorted({r["concurrency"] for r in results})
    print("# source: %s" % path)
    print("# model=%s base_url=%s generated=%s overall=%s"
          % (d.get("model"), d.get("base_url"), d.get("generated"), d.get("overall")))
    print()

    print("per-level (median across repeats, with the min..max the gate checked):")
    for c in levels:
        rs = [r for r in results if r["concurrency"] == c]
        parts = []
        for k in METRIC_KEYS:
            vals = [r[k] for r in rs if r.get(k) is not None]
            if not vals:
                parts.append("%s=—" % k)
            elif len(vals) == 1:
                parts.append("%s=%s" % (k, fmt(vals[0], 2)))
            else:
                parts.append("%s=%s [%s..%s]" % (k, fmt(statistics.median(vals), 2), fmt(min(vals), 2), fmt(max(vals), 2)))
        print("  c%-2d n=%-3d %s" % (c, len(rs), "  ".join(parts)))
    print()

    missing = [c for c in (1, 2, 4, 8) if c not in levels]
    if missing:
        print("# WARN the manual's table has columns for c1/c2/c4/c8 but this run has no data for: %s"
              % ", ".join("c%d" % c for c in missing))
        print()

    print("paste these rows into docs-src/user-guide-body.html.frag ⑤ (between <tbody> and </tbody>):")
    for label, render in ROWS:
        cells = []
        for c in (1, 2, 4, 8):
            rs = [r for r in results if r["concurrency"] == c]
            if not rs:
                cells.append("—")
            elif label == "完成 / 失败":
                cells.append(render(rs[-1]))
            else:
                merged = dict(rs[-1])
                for k in METRIC_KEYS:
                    merged[k] = median_of(rs, k)
                cells.append(render(merged))
        print("<tr><td>%s</td>%s</tr>" % (label, "".join("<td>%s</td>" % c for c in cells)))
    print()

    fails = [g for g in d.get("gates", []) if not g.get("pass")]
    print("gates: %d/%d pass%s" % (len(d.get("gates", [])) - len(fails), len(d.get("gates", [])),
                                   ("  FAILED: " + "; ".join("%s (%s)" % (g["gate"], g["detail"]) for g in fails)) if fails else ""))
    if args.check and (d.get("overall") != "PASS" or fails):
        print("CHECK FAIL: bench overall=%s" % d.get("overall"), file=sys.stderr)
        return 1
    if args.check:
        print("CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
