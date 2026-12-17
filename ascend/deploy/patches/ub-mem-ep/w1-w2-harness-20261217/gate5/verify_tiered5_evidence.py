#!/usr/bin/env python3
"""Verify tiered single-process 5-point baseline evidence (N=1/4/8/16/32).

Checks (all ranks, all N):
  - JSON ladder has N=1,4,8,16,32; repeats=3 with >=K decode steps per rep.
  - 8/8 rank CAP_GATE_RESET, CAP_GATE_CHECK (gate=PASS, capacity=pad=bad_meta=0),
    CAP_REPORT (cap_policy=tiered, expected last_cap_tier/C/m_recv/fast_tn,
    static cache entries match the per-T formula).
  - 8/8 METRICS_RESULT verdict=PASS rows=5; no Traceback/CAP_RESET_ERR/FAIL.
  - optional two runs: per-N drift <= 2%; canonical step = median of runs.
This is a local offline verifier; it does not run NPU.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
import tempfile

K_DEFAULT = 16  # decode output tokens K in harness protocol
TOPK_DEFAULT = 6  # num_topk used by stat_capacity
GUARD_DEFAULT = 720
TIERS = ((8, 6.0, 16, "cap6"), (16, 8.0, 32, "default"), (32, 8.0, 80, "margin80"))
# Graph bucket set observed in capfix2 logs: 1,2,4,8,16,24,32 (plus 32 = max_num_seqs).
GRAPH_BUCKETS = (1, 2, 4, 8, 16, 24, 32)


def stat_capacity(num_rows: int, num_buckets: int, sigma: float, margin: int) -> int:
    if num_rows <= 0:
        return 1
    p = 1.0 / num_buckets
    mean = num_rows * p
    std = math.sqrt(num_rows * p * (1.0 - p))
    return int(min(num_rows, max(1, math.ceil(mean + sigma * std) + margin)))


def expected_for_t(T: int, K: int = 6, S: int = 4, E_r: int = 52, align: int = 64,
                   H: int = 5120, guard: int = GUARD_DEFAULT):
    n = T * K
    for t_max, sigma, margin, tier in TIERS:
        if T <= t_max:
            C = stat_capacity(2 * n, 2 * S, sigma, margin)
            break
    else:
        sigma, margin, tier = None, None, "exact"
        C = 2 * n
    m = S * C
    fast_t1 = (T == 1 and E_r <= 128 and S <= 8 and m <= 128 and m % 4 == 0
               and H <= 16384 and H % 16 == 0)
    fast_tn = (T > 1 and T <= 64 and n <= 192 and E_r <= 128 and S <= 8
               and m <= guard and m % 4 == 0 and H % 128 == 0)
    return {"T": T, "tier": tier, "sigma": sigma, "margin": margin, "C": C,
            "m_recv": m, "fast_t1": bool(fast_t1), "fast_tn": bool(fast_tn)}


def parse_log(path: str):
    text = open(path, encoding="utf-8", errors="replace").read()
    gates, reports, resets, results = {}, {}, {}, []
    finals = []
    errors = []
    for line in text.splitlines():
        if line.startswith("CAP_GATE_CHECK "):
            m = re.match(r"CAP_GATE_CHECK rank=(\d+) N=(\d+) info=(\{.*\})$", line)
            if not m:
                errors.append("bad CAP_GATE_CHECK line: " + line[:160])
                continue
            rank, N = int(m.group(1)), int(m.group(2))
            try:
                info = json.loads(m.group(3))
            except Exception as exc:
                errors.append("bad CAP_GATE_CHECK json: %r" % exc)
                continue
            gates.setdefault(N, {})[rank] = info
        elif line.startswith("CAP_REPORT "):
            m = re.match(r"CAP_REPORT rank=(\d+) N=(\d+) idx=(\d+) report=(\{.*\}) cache=(\{.*\})$", line)
            if not m:
                errors.append("bad CAP_REPORT line: " + line[:160])
                continue
            rank, N = int(m.group(1)), int(m.group(2))
            try:
                rep = json.loads(m.group(4))
                cache = json.loads(m.group(5))
            except Exception as exc:
                errors.append("bad CAP_REPORT json: %r" % exc)
                continue
            reports.setdefault(N, {}).setdefault(rank, []).append((int(m.group(3)), rep, cache))
        elif line.startswith("CAP_GATE_RESET "):
            m = re.match(r"CAP_GATE_RESET rank=(\d+) N=(\d+) buffers=(\d+)", line)
            if m:
                resets.setdefault(int(m.group(2)), {})[int(m.group(1))] = int(m.group(3))
            if "error=" in line:
                errors.append("CAP_GATE_RESET error: " + line[:160])
        elif line.startswith("CAP_GATE_FINAL "):
            finals.append(line)
            if "verdict=FAIL" in line:
                errors.append("CAP_GATE_FINAL FAIL: " + line[:160])
        elif line.startswith("METRICS_RESULT "):
            results.append(line)
        if "CAP_RESET_ERR" in line or "Traceback (most recent call last)" in line:
            errors.append("fatal log line: " + line[:160])
        if "CAP_GATE_CHECK" in line and '"gate": "FAIL"' in line:
            errors.append("CAP_GATE_CHECK gate FAIL: " + line[:160])
    return {"gates": gates, "reports": reports, "resets": resets,
            "results": results, "finals": finals, "errors": errors, "text": text}


def expected_tier_for_n(N: int):
    return expected_for_t(N)


def check_run(json_path: str, log_path: str, expect_fast_tn_n32: bool = True,
              guard: int = GUARD_DEFAULT, K: int = K_DEFAULT, allow_k_ge: bool = True):
    errors, warnings = [], []
    res = {"json": json_path, "log": log_path, "errors": errors, "warnings": warnings}
    if not os.path.exists(json_path):
        errors.append("missing JSON: " + json_path)
        return res, None
    if not os.path.exists(log_path):
        errors.append("missing LOG: " + log_path)
        return res, None
    data = json.load(open(json_path, encoding="utf-8"))
    cg = data.get("capacity_gate")
    if isinstance(cg, dict):
        if cg.get("verdict") != "PASS":
            errors.append("JSON capacity_gate verdict=%r" % (cg.get("verdict"),))
        if cg.get("require_fast_tn") is True:
            errors.append("JSON capacity_gate.require_fast_tn=true: v2 path geometry assumes global sigma/margin and false-fails tiered")
    ladder = data.get("ladder", [])
    Ns = [r.get("N") for r in ladder]
    if Ns != [1, 4, 8, 16, 32]:
        errors.append("ladder Ns=%r, expected [1, 4, 8, 16, 32]" % (Ns,))
    rows_ok = {}
    for row in ladder:
        N = row.get("N")
        step = row.get("decode_step_ms")
        if not isinstance(step, (int, float)) or not (step > 0):
            errors.append("N=%r bad decode_step_ms=%r" % (N, step))
            continue
        steps = row.get("samples", {}).get("decode_steps_per_rep", [])
        if len(steps) != 3:
            errors.append("N=%r decode_steps_per_rep len=%d != 3" % (N, len(steps)))
        for s in steps:
            if allow_k_ge and not (s >= K):
                errors.append("N=%r decode step count %r < K=%d" % (N, s, K))
            if not allow_k_ge and s != K:
                errors.append("N=%r decode step count %r != K=%d" % (N, s, K))
        cap = row.get("capacity_overflow")
        if isinstance(cap, dict):
            if cap.get("gate") != "PASS" or any(cap.get(k, 0) != 0 for k in ("capacity", "pad", "bad_meta")):
                errors.append("N=%r JSON capacity_overflow not clean: %r" % (N, cap))
        else:
            warnings.append("N=%r JSON missing capacity_overflow (log gate still authoritative)" % (N,))
        rows_ok[N] = {"decode_step_ms": step,
                      "decode_tok_s_whole_node": row.get("decode_tok_s_whole_node"),
                      "cap_report_json": cap}
    if len([n for n in Ns if n in (1, 4, 8, 16, 32)]) != 5:
        errors.append("expected 5 ladder rows, got %r" % (Ns,))

    parsed = parse_log(log_path)
    errors.extend(parsed["errors"])
    if len(parsed["results"]) < 8:
        errors.append("only %d METRICS_RESULT lines (need 8 ranks)" % len(parsed["results"]))
    if parsed["finals"] and len([x for x in parsed["finals"] if "verdict=PASS" in x]) < 8:
        errors.append("only %d/8 CAP_GATE_FINAL PASS lines" % len([x for x in parsed["finals"] if "verdict=PASS" in x]))
    pass_lines = [x for x in parsed["results"] if "verdict=PASS" in x and "rows=5" in x]
    if len(pass_lines) < 8:
        errors.append("only %d/8 METRICS_RESULT PASS rows=5 lines" % len(pass_lines))
    if any("verdict=FAIL" in x for x in parsed["results"]):
        errors.append("METRICS_RESULT FAIL present")
    if "METRICS_JSON " not in parsed["text"]:
        errors.append("missing METRICS_JSON marker")
    if "CAP_GATE_RESET" not in parsed["text"]:
        errors.append("missing CAP_GATE_RESET (capacity gate may not be active)")

    for N in (1, 4, 8, 16, 32):
        exp = expected_for_t(N, K=TOPK_DEFAULT, guard=guard)
        rank_gates = parsed["gates"].get(N, {})
        if len(rank_gates) != 8:
            errors.append("N=%d only %d/8 CAP_GATE_CHECK ranks" % (N, len(rank_gates)))
        for rank in range(8):
            info = rank_gates.get(rank)
            if info is None:
                continue
            if info.get("gate") != "PASS":
                errors.append("N=%d rank=%d gate=%r" % (N, rank, info.get("gate")))
            for k in ("capacity", "pad", "bad_meta"):
                if info.get(k, None) != 0:
                    errors.append("N=%d rank=%d %s=%r (expected 0)" % (N, rank, k, info.get(k)))
            if info.get("n_buffers", 0) < 1:
                errors.append("N=%d rank=%d n_buffers=%r" % (N, rank, info.get("n_buffers")))
        resets = parsed["resets"].get(N, {})
        if len(resets) != 8:
            errors.append("N=%d only %d/8 CAP_GATE_RESET ranks" % (N, len(resets)))
        for rank, nb in resets.items():
            if nb < 1:
                errors.append("N=%d rank=%d reset buffers=%d" % (N, rank, nb))
        reps = parsed["reports"].get(N, {})
        if len(reps) != 8:
            errors.append("N=%d only %d/8 CAP_REPORT ranks" % (N, len(reps)))
        expect_fast_tn = exp["fast_tn"]
        if N == 32 and not expect_fast_tn_n32:
            expect_fast_tn = False
        for rank in range(8):
            entries = reps.get(rank, [])
            if not entries:
                continue
            idx, rep, cache = entries[0]
            if len(entries) != 1:
                warnings.append("N=%d rank=%d multiple buffers (%d); checked first" % (N, rank, len(entries)))
            if rep.get("cap_policy") != "tiered":
                errors.append("N=%d rank=%d cap_policy=%r (expected tiered)" % (N, rank, rep.get("cap_policy")))
            if rep.get("last_cap_tier") != exp["tier"]:
                errors.append("N=%d rank=%d last_cap_tier=%r expected %r" % (N, rank, rep.get("last_cap_tier"), exp["tier"]))
            if rep.get("last_capacity") != exp["C"]:
                errors.append("N=%d rank=%d last_capacity=%r expected %d" % (N, rank, rep.get("last_capacity"), exp["C"]))
            if rep.get("last_m_recv") != exp["m_recv"]:
                errors.append("N=%d rank=%d last_m_recv=%r expected %d" % (N, rank, rep.get("last_m_recv"), exp["m_recv"]))
            if rep.get("last_fast_tn") is not expect_fast_tn:
                errors.append("N=%d rank=%d last_fast_tn=%r expected %r" % (N, rank, rep.get("last_fast_tn"), expect_fast_tn))
            # cache entries: validate every known T present; require T=N present
            by_t = {}
            for k, v in cache.items():
                if isinstance(v, dict) and v.get("T") is not None:
                    by_t[int(v["T"])] = v
            if N not in by_t:
                errors.append("N=%d rank=%d static cache missing T=%d" % (N, rank, N))
            for T, v in sorted(by_t.items()):
                if T not in GRAPH_BUCKETS:
                    warnings.append("N=%d rank=%d unexpected cached T=%d" % (N, rank, T))
                    continue
                e = expected_for_t(T, K=TOPK_DEFAULT, guard=guard)
                if e["tier"] == "exact":
                    continue
                ef_tn = e["fast_tn"]
                if T == 32 and not expect_fast_tn_n32:
                    ef_tn = False
                if v.get("C") != e["C"] or v.get("m_recv") != e["m_recv"]:
                    errors.append("N=%d rank=%d cache T=%d C/m=%r/%r expected %d/%d" % (
                        N, rank, T, v.get("C"), v.get("m_recv"), e["C"], e["m_recv"]))
                if v.get("cap_tier") != e["tier"]:
                    errors.append("N=%d rank=%d cache T=%d tier=%r expected %r" % (N, rank, T, v.get("cap_tier"), e["tier"]))
                if v.get("cap_sigma") != e["sigma"] or v.get("cap_margin") != e["margin"]:
                    errors.append("N=%d rank=%d cache T=%d sigma/margin=%r/%r expected %r/%r" % (
                        N, rank, T, v.get("cap_sigma"), v.get("cap_margin"), e["sigma"], e["margin"]))
                if bool(v.get("fast_tn")) is not ef_tn:
                    errors.append("N=%d rank=%d cache T=%d fast_tn=%r expected %r" % (N, rank, T, v.get("fast_tn"), ef_tn))
                if bool(v.get("fast_t1")) is not e["fast_t1"]:
                    errors.append("N=%d rank=%d cache T=%d fast_t1=%r expected %r" % (N, rank, T, v.get("fast_t1"), e["fast_t1"]))
            for opt_t in (2, 24):
                if opt_t not in by_t:
                    warnings.append("N=%d rank=%d cache T=%d absent (graph bucket not captured/prewarmed)" % (N, rank, opt_t))
                elif opt_t == 24 and by_t[24].get("cap_tier") != "margin80":
                    errors.append("N=%d rank=%d cache T=24 tier=%r expected margin80" % (N, rank, by_t[24].get("cap_tier")))
    res["rows"] = rows_ok
    res["ok"] = not errors
    return res, data


def combine_runs(results):
    errors = []
    table = []
    by_N = {}
    for res in results:
        if res is None:
            continue
        for N, row in res.get("rows", {}).items():
            by_N.setdefault(N, []).append(row)
    for N in (1, 4, 8, 16, 32):
        rows = by_N.get(N, [])
        if not rows:
            errors.append("missing N=%d data" % N)
            continue
        steps = [r["decode_step_ms"] for r in rows]
        step = statistics.median(steps)
        drift = None
        if len(steps) >= 2:
            lo, hi = min(steps), max(steps)
            drift = (hi - lo) / lo
            if drift > 0.02:
                errors.append("N=%d run drift %.4f > 0.02 (steps=%r)" % (N, drift, steps))
        table.append({"N": N, "runs": len(steps), "decode_step_ms_runs": steps,
                      "decode_step_ms_canonical": step,
                      "decode_tok_s_whole_node": N * 1000.0 / step,
                      "run_drift": drift})
    # capacity clean per run is already checked in check_run
    return {"table": table, "errors": errors}


def selftest():
    root = tempfile.mkdtemp(prefix="tiered5_selftest_")
    os.makedirs(os.path.join(root, "r1"), exist_ok=True)
    # construct a passing synthetic run
    def make_run(base, clean=True, tier_override=None):
        json_path = os.path.join(base, "tiered5_r1.json")
        log_path = os.path.join(base, "tiered5_r1.log")
        ladder = []
        for N in (1, 4, 8, 16, 32):
            e = expected_for_t(N)
            ladder.append({
                "N": N, "decode_step_ms": 100.0 / N + 10.0,
                "decode_tok_s_whole_node": N * 1000.0 / (100.0 / N + 10.0),
                "samples": {"decode_steps_per_rep": [16, 16, 16], "prefill_short_ms": [1.0, 1.0, 1.0]},
                "capacity_overflow": {"rank": 0, "n_buffers": 1, "capacity": 0, "pad": 0,
                                      "bad_meta": 0, "gate": "PASS" if clean else "FAIL"},
            })
        json.dump({"ladder": ladder,
                   "capacity_gate": {"verdict": "PASS" if clean else "FAIL",
                                     "rank": 0, "require_fast_tn": False,
                                     "failures": [] if clean else [{"N": 4}]}},
                  open(json_path, "w"))
        lines = []
        for N in (1, 4, 8, 16, 32):
            e = expected_for_t(N, K=TOPK_DEFAULT)
            tier = tier_override.get(N, e["tier"]) if tier_override else e["tier"]
            C = e["C"] if clean else e["C"] - 1
            m = e["m_recv"] if clean else e["m_recv"] - 4
            fast_tn = e["fast_tn"]
            cache = {}
            for T in GRAPH_BUCKETS:
                et = expected_for_t(T, K=TOPK_DEFAULT)
                cache[str(("dev", T, 6, 416, 64, 5120))] = {
                    "T": T, "C": et["C"], "m_recv": et["m_recv"], "cap_tier": et["tier"],
                    "cap_sigma": et["sigma"], "cap_margin": et["margin"],
                    "fast_t1": et["fast_t1"], "fast_tn": et["fast_tn"],
                }
            for rank in range(8):
                lines.append("CAP_GATE_RESET rank=%d N=%d buffers=1" % (rank, N))
                cap = 0 if clean else 3
                info = {"rank": rank, "n_buffers": 1, "capacity": cap, "pad": 0, "bad_meta": 0,
                        "buffers": [{"capacity": cap, "pad": 0, "bad_meta": 0}],
                        "gate": "PASS" if clean else "FAIL"}
                lines.append("CAP_GATE_CHECK rank=%d N=%d info=%s" % (rank, N, json.dumps(info, sort_keys=True)))
                rep = {"cap_policy": "tiered", "cap_tiers": [list(t) for t in TIERS],
                       "cap_sigma": 8.0, "cap_margin": 32, "watch_overflow": True,
                       "last_cap_tier": tier, "last_fast_tn": fast_tn,
                       "num_max_tokens_per_rank": 64, "hidden": 5120, "num_topk": 6,
                       "capA": 3072, "capB": 768, "last_n": N * 6, "last_capacity": C,
                       "last_m_recv": m, "last_m_pad_max": 52 * 64}
                lines.append("CAP_REPORT rank=%d N=%d idx=0 report=%s cache=%s" % (
                    rank, N, json.dumps(rep, sort_keys=True), json.dumps(cache, sort_keys=True)))
            for rank in range(8):
                lines.append("CAP_GATE_FINAL rank=%d verdict=%s failures=[]" % (rank, "PASS" if clean else "FAIL"))
                lines.append("METRICS_RESULT verdict=%s mode=test rows=5" % ("PASS" if clean else "FAIL"))
        lines.append("METRICS_JSON " + json_path)
        open(log_path, "w").write("\n".join(lines) + "\n")
        return json_path, log_path
    bad_logs = []
    jp, lp = make_run(os.path.join(root, "r1"), clean=True)
    res, _ = check_run(jp, lp)
    if not res["ok"]:
        bad_logs.append(("pass_case_failed", res["errors"]))
    # failure injection: capacity nonzero in CAP_GATE_CHECK + gate FAIL
    bdir = os.path.join(root, "rbad"); os.makedirs(bdir, exist_ok=True)
    jp2, lp2 = make_run(bdir, clean=False)
    res2, _ = check_run(jp2, lp2)
    if res2["ok"]:
        bad_logs.append(("bad_case_not_detected", []))
    # failure injection: wrong tier (all default)
    tdir = os.path.join(root, "rtier"); os.makedirs(tdir, exist_ok=True)
    jp3, lp3 = make_run(tdir, clean=True, tier_override={1: "legacy", 4: "legacy", 8: "legacy", 16: "legacy", 32: "legacy"})
    res3, _ = check_run(jp3, lp3)
    if res3["ok"]:
        bad_logs.append(("tier_case_not_detected", []))
    print("SELFTEST root=%s pass_ok=%s bad_detected=%s tier_detected=%s" % (
        root, res["ok"], not res2["ok"], not res3["ok"]))
    if bad_logs:
        print("SELFTEST_FAIL", bad_logs)
        return 1
    print("SELFTEST_PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-dir", help="directory containing tiered5_*.json/log runs")
    ap.add_argument("--json", action="append", default=[], help="run json path (paired with --log)")
    ap.add_argument("--log", action="append", default=[])
    ap.add_argument("--expect-fast-tn-n32", default="true", choices=("true", "false"))
    ap.add_argument("--guard", type=int, default=GUARD_DEFAULT)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    pairs = list(zip(args.json, args.log))
    if args.window_dir:
        wd = args.window_dir
        for fn in sorted(os.listdir(wd)):
            if fn.endswith(".log") and ("tiered5" in fn or "5pt" in fn):
                jp = os.path.join(wd, fn[:-4] + ".json")
                if os.path.exists(jp):
                    pairs.append((jp, os.path.join(wd, fn)))
    if not pairs:
        print("VERIFY_FAIL no runs found", file=sys.stderr)
        return 2
    expect = args.expect_fast_tn_n32 == "true"
    results = []
    all_errors = []
    for jp, lp in pairs:
        res, data = check_run(jp, lp, expect_fast_tn_n32=expect, guard=args.guard)
        results.append(res)
        for e in res["errors"]:
            all_errors.append("%s: %s" % (os.path.basename(lp), e))
    comb = combine_runs(results)
    all_errors.extend(comb["errors"])
    out = {"runs": [{k: v for k, v in r.items() if k != "rows"} for r in results],
           "table": comb["table"], "errors": all_errors, "ok": not all_errors}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TIERED5_VERIFY verdict=%s runs=%d errors=%d" % ("PASS" if not all_errors else "FAIL", len(results), len(all_errors)))
    return 0 if not all_errors else 1


if __name__ == "__main__":
    sys.exit(main())
