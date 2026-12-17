#!/usr/bin/env python3
"""Compare ABBA real-model parity arm files produced by real_model_tn_parity_final.py v3-tiered.

Final combo adapter:
  * --mode base_vs_engram: A1/A2 = isolated DeepInfer-exp-base (arm=base),
    B1/B2 = isolated DeepInfer-exp-engram (arm=engram), both on the same p1b
    DeepEP fork and both fast_tn path. Verifies isolated DeepInfer provenance:
    EXP path, pcie_engram.py sha256, gate5 injection sha256, deepinfer _C.so,
    no production PYTHONPATH leak, same fork/py/tn/t1/_C between groups.
  * Keeps P1b adapter t1 pin checks and all strict/relative parity gates.

v3 fixes (see p2-c1-parity-fix/REPORT.md):
  * graph-mode path evidence comes from capture-time dispatch counters
    (capture_evidence) + per-buffer static cache geometry; timed replay delta is
    only checked for wrong-path calls (no requirement that Python counters grow
    during CUDAGraph replay);
  * PASS_STRICT additionally requires AA self-noise <= strict bounds, otherwise
    the verdict is downgraded to PASS_RELATIVE at best;
  * top-k rows are mandatory and complete (len == top_logprobs, finite, plausible),
    top1_n must equal ranks*N*M, placeholder zero/constant logprobs are rejected;
  * model is pinned to --expect-model (default 1214), model_fingerprint must be
    present/consistent; worker top-level ok/failures/ranks/rank are hard checked;
  * thresholds use raw (unrounded) statistics; rounding is display-only;
  * tiered final-pair adapter: schema v3_tiered, UB950_EP_CAP_POLICY=tiered,
    UB950_EP_CAP_SIGMA/MARGIN unset, expected geometry per T from tier2 table:
    T<=4 (6,16,'cap6'), T<=16 (8,32,'default'), T<=8 (8,32,'default'), T<=16 (8,40,'default40'), T<=32 (8,124,'margin124');
    cache entries must match C/m_recv/tier/sigma/margin; final-pair provenance
    markers (kMaxRecv=720, out_pack constexpr, P0/C1 static_asserts, tier2 table)
    are required.

Local-only stdlib aggregator. Supports three comparisons:
  --mode fast_vs_generic (default): A1/A2 = fast_tn, B1/B2 = generic
      in the SAME fork; verifies same fork/hpp/ub_ep/_C provenance.
  --mode fast_vs_baseline_fast: A1/A2 = fast_tn (C1 fork), B1/B2 = fast_tn
      (baseline fork) in a different fork; verifies A/B fork+hpp differ,
      ub_ep.py and _C.so stay identical, and both routes are fast_tn.
  --mode base_vs_engram: A1/A2 = isolated exp-base, B1/B2 = isolated
      exp-engram on the same p1b fork; both fast_tn; A/B differ only by
      DeepInfer pcie_engram.py pin and EXP path.
  --mode p1b_vs_visfix2_direct: W1 relative parity; A1/A2 = p1b fork old path
      (UB950_EP_COMBINE_DIRECT=0), B1/B2 = DeepEP-direct-visfix2 fork direct
      path (UB950_EP_COMBINE_DIRECT=1), both on the SAME engram DeepInfer copy.
      Validates explicit direct/old pins, path evidence, capacity, bad_combine/
      bad_wait, token_err/relay_err/bad_route, and identical inputs.

Verdicts per (N, scenario):
  PASS_STRICT : AB max_abs<=--strict-max and mean_abs<=--strict-mean AND
                AA noise max_abs<=--strict-max and mean_abs<=--strict-mean
                (and all hard gates)
  PASS_RELATIVE: AB within 1.25*AA + strict thresholds and top1 drop <= --top1-drop-pp
                (only allowed when AA noise exceeds strict; NOT numeric equivalence)
  FAIL_HARD   : missing arm/rank, top-level ok/failures bad, model/model_fingerprint
                mismatch, schema != v3, env/spec/cache/graph-path/overflow/golden/
                top-k/logprob sanity check failed
  FAIL_PARITY : AB exceeds strict and relative bounds
Exit: 0 all PASS_STRICT; 2 all PASS_STRICT/PASS_RELATIVE (some relative); 1 any FAIL.
"""
import argparse
import glob
import json
import math
import os
import re
import sys


def al32(v):
    return (int(v) + 31) // 32 * 32


def stat_capacity(num_rows, num_buckets, sigma, margin):
    if num_rows <= 0:
        return 1
    p = 1.0 / num_buckets
    mean = num_rows * p
    std = math.sqrt(num_rows * p * (1.0 - p))
    return int(min(num_rows, max(1, math.ceil(mean + sigma * std) + margin)))


CAP_POLICY = 'tiered'
CAP_POLICY_TIERS = ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124'))
EXPECTED_CAP_TIERS = [[t_max, sigma, margin, tier] for t_max, sigma, margin, tier in CAP_POLICY_TIERS]


def cap_params_for_t(T):
    for t_max, sigma, margin, tier in CAP_POLICY_TIERS:
        if T <= t_max:
            return float(sigma), int(margin), tier
    return None, None, 'exact'


def expected_capacity(N, K=6, S=4):
    n = N * K
    sigma, margin, tier = cap_params_for_t(N)
    if sigma is None:
        C_bd = 2 * n
    else:
        C_bd = stat_capacity(2 * n, 2 * S, sigma, margin)
    return {'T': N, 'K': K, 'S': S, 'policy': CAP_POLICY, 'tier': tier,
            'sigma': sigma, 'margin': margin, 'C': C_bd, 'm_recv': S * C_bd}


def uses_fast_path(arm):
    """old/direct/base/engram/fast_tn all use the fast_tn dispatch path; only generic does not."""
    return arm in ('fast_tn', 'base', 'engram', 'old', 'direct')


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def load_arm(dirpath, tag, expect_ranks=8):
    files = sorted(glob.glob(os.path.join(dirpath, tag + '_rank*.json')))
    ranks = {}
    errors = []
    pat = re.compile(r'^' + re.escape(tag) + r'_rank(\d+)\.json$')
    for path in files:
        try:
            d = json.load(open(path, encoding='utf-8'))
        except Exception as exc:
            errors.append('parse %s: %r' % (path, exc))
            continue
        if d.get('tag') != tag:
            errors.append('%s: tag %r != %r' % (path, d.get('tag'), tag))
            continue
        m = pat.match(os.path.basename(path))
        if not m:
            errors.append('%s: filename does not match %s_rank<N>.json' % (path, tag))
            continue
        file_rank = int(m.group(1))
        r = d.get('rank')
        if not isinstance(r, int) or r != file_rank:
            errors.append('%s: json rank %r != filename rank %d' % (path, r, file_rank))
            continue
        if r in ranks:
            errors.append('%s: duplicate rank %d' % (path, r))
            continue
        if d.get('ranks') != expect_ranks:
            errors.append('%s: ranks=%r expected %d' % (path, d.get('ranks'), expect_ranks))
        if d.get('ok') is not True:
            errors.append('%s: top-level ok=%r (must be true)' % (path, d.get('ok')))
        if d.get('failures'):
            errors.append('%s: top-level failures=%r (must be empty)' % (path, d.get('failures')))
        ranks[r] = d
    return ranks, errors


def get_result(arm_dict, N, scen):
    out = {}
    for r, d in arm_dict.items():
        found = None
        for row in d.get('results', []):
            if row.get('N') == N and row.get('scenario') == scen:
                found = row
                break
        if found is None:
            out[r] = None
        else:
            out[r] = found
    return out


def _top_row_ok(ids, lps, top_logprobs):
    if not isinstance(ids, list) or not isinstance(lps, list):
        return False
    if len(ids) != top_logprobs or len(lps) != top_logprobs:
        return False
    for v in ids:
        if isinstance(v, bool) or not isinstance(v, int):
            return False
    for v in lps:
        if v is None or isinstance(v, bool):
            return False
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fv) or fv > 1e-6:
            return False
    if all(abs(float(v)) < 1e-9 for v in lps):
        return False
    return True


def _validate_sample(s, i, goldens, M, top_logprobs):
    """Return a list of raw-evidence errors for one sample (v3 strict gates)."""
    errs = []
    ids = s.get('ids')
    if not isinstance(ids, list) or len(ids) != M:
        errs.append('bad ids length')
    g = list(goldens[i]) if i < len(goldens) else []
    if ids != g:
        errs.append('ids!=golden')
    lps = s.get('lps')
    if not isinstance(lps, list) or len(lps) != M:
        errs.append('bad lps length')
        lps = []
    vals = []
    for v in lps:
        if v is None or isinstance(v, bool):
            errs.append('non-finite lps')
            vals = []
            break
        try:
            fv = float(v)
        except (TypeError, ValueError):
            errs.append('non-finite lps')
            vals = []
            break
        if not math.isfinite(fv):
            errs.append('non-finite lps')
            vals = []
            break
        if fv > 1e-6:
            errs.append('positive logprob %r' % fv)
        vals.append(fv)
    if len(vals) == M:
        if all(abs(v) < 1e-9 for v in vals):
            errs.append('placeholder all-zero lps')
        elif max(vals) - min(vals) < 1e-9:
            errs.append('constant lps')
    tids_all = s.get('top_ids')
    tlps_all = s.get('top_lps')
    if not isinstance(tids_all, list) or len(tids_all) != M:
        errs.append('bad top_ids rows')
    if not isinstance(tlps_all, list) or len(tlps_all) != M:
        errs.append('bad top_lps rows')
    if isinstance(tids_all, list) and isinstance(tlps_all, list):
        for j in range(min(M, len(tids_all), len(tlps_all))):
            ta = tids_all[j]
            la_top = tlps_all[j]
            if not _top_row_ok(ta, la_top, top_logprobs):
                errs.append('bad top-k row j=%d' % j)
                continue
            if len(vals) == M and la_top[0] + 1e-3 < vals[j]:
                errs.append('top_lps[0] < lps[j] at j=%d' % j)
    return errs


def pair_stats(resA, resB, N, M, top_logprobs=3):
    diffs_all, diffs_pre, diffs_dec, matched = [], [], [], []
    top1_ok = top1_n = 0
    top3_sum = 0.0
    top3_n = 0
    worst = None
    per_rank_max = {}
    ranks = sorted(r for r in resA if r in resB and resA[r] is not None and resB[r] is not None)
    for rank in ranks:
        sa = {s['i']: s for s in resA[rank]['samples']}
        sb = {s['i']: s for s in resB[rank]['samples']}
        rmax = 0.0
        for i in range(N):
            if i not in sa or i not in sb:
                raise ValueError('missing sample rank=%s i=%s' % (rank, i))
            a, b = sa[i], sb[i]
            la, lb = a['lps'], b['lps']
            if len(la) != M or len(lb) != M:
                raise ValueError('bad lps length rank=%s i=%s' % (rank, i))
            for j in range(M):
                x, y = la[j], lb[j]
                if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
                    raise ValueError('non-finite lp rank=%s i=%s j=%s' % (rank, i, j))
                d = abs(float(x) - float(y))
                diffs_all.append(d)
                (diffs_pre if j == 0 else diffs_dec).append(d)
                if d > rmax:
                    rmax = d
                if worst is None or d > worst['abs']:
                    worst = {'abs': d, 'rank': rank, 'sample': i, 'pos': j, 'a': float(x), 'b': float(y)}
                ta = a.get('top_ids', [])[j] if isinstance(a.get('top_ids'), list) and j < len(a.get('top_ids', [])) else None
                tb = b.get('top_ids', [])[j] if isinstance(b.get('top_ids'), list) and j < len(b.get('top_ids', [])) else None
                la_top = a.get('top_lps', [])[j] if isinstance(a.get('top_lps'), list) and j < len(a.get('top_lps', [])) else None
                lb_top = b.get('top_lps', [])[j] if isinstance(b.get('top_lps'), list) and j < len(b.get('top_lps', [])) else None
                if not _top_row_ok(ta, la_top, top_logprobs) or not _top_row_ok(tb, lb_top, top_logprobs):
                    raise ValueError('missing/incomplete top-k rank=%s i=%s j=%s' % (rank, i, j))
                top1_n += 1
                if ta[0] == tb[0]:
                    top1_ok += 1
                top3_n += 1
                kk = min(3, top_logprobs)
                top3_sum += len(set(ta[:kk]) & set(tb[:kk])) / float(kk)
                for k in range(top_logprobs):
                    if ta[k] == tb[k]:
                        matched.append(abs(float(la_top[k]) - float(lb_top[k])))
        per_rank_max[rank] = rmax
    s_all = sorted(diffs_all)
    s_dec = sorted(diffs_dec)
    if not s_all:
        raise ValueError('no positions compared')
    expected_top1_n = len(ranks) * N * M
    if top1_n != expected_top1_n:
        raise ValueError('top1_n=%d expected %d' % (top1_n, expected_top1_n))
    mean_abs = sum(s_all) / len(s_all)
    rmse = math.sqrt(sum(d * d for d in s_all) / len(s_all))
    # Raw statistics are the decision basis; do not round before threshold checks.
    return {
        'n': len(s_all), 'max_abs': s_all[-1], 'mean_abs': mean_abs,
        'rmse': rmse, 'p95_abs': pct(s_all, 0.95),
        'p99_abs': pct(s_all, 0.99),
        'decode_n': len(s_dec),
        'decode_max_abs': s_dec[-1] if s_dec else None,
        'decode_mean_abs': sum(s_dec) / len(s_dec) if s_dec else None,
        'prefill_max_abs': max(diffs_pre) if diffs_pre else None,
        'prefill_mean_abs': sum(diffs_pre) / len(diffs_pre) if diffs_pre else None,
        'top1_n': top1_n,
        'top1_agree': top1_ok / top1_n if top1_n else None,
        'top3_overlap': top3_sum / top3_n if top3_n else None,
        'matched_lp_mean': sum(matched) / len(matched) if matched else None,
        'matched_lp_max': max(matched) if matched else None,
        'per_rank_max': per_rank_max,
        'worst': worst,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--a1', default='A1')
    ap.add_argument('--a2', default='A2')
    ap.add_argument('--b1', default='B1')
    ap.add_argument('--b2', default='B2')
    ap.add_argument('--control', default='')
    ap.add_argument('--mode', choices=['fast_vs_generic', 'fast_vs_baseline_fast', 'base_vs_engram', 'p1b_vs_visfix2_direct'],
                    default='fast_vs_generic')
    ap.add_argument('--cap-policy', choices=['tiered'], default='tiered')
    ap.add_argument('--expect-a-fork', default='')
    ap.add_argument('--expect-b-fork', default='')
    ap.add_argument('--expect-a-hpp-sha', default='')
    ap.add_argument('--expect-b-hpp-sha', default='')
    ap.add_argument('--expect-a-t1-sha', default='')
    ap.add_argument('--expect-b-t1-sha', default='')
    ap.add_argument('--expect-a-ub-ep-sha', default='')
    ap.add_argument('--expect-b-ub-ep-sha', default='')
    ap.add_argument('--expect-a-c-so-sha', default='')
    ap.add_argument('--expect-b-c-so-sha', default='')
    ap.add_argument('--expect-a-exp', default='')
    ap.add_argument('--expect-b-exp', default='')
    ap.add_argument('--expect-a-pcie-engram-sha', default='')
    ap.add_argument('--expect-b-pcie-engram-sha', default='')
    ap.add_argument('--expect-a-gate5-sha', default='')
    ap.add_argument('--expect-b-gate5-sha', default='')
    ap.add_argument('--expect-a-deepinfer-c-so-sha', default='')
    ap.add_argument('--expect-b-deepinfer-c-so-sha', default='')
    ap.add_argument('--expect-prod-di', default='/home/mch/dev/DeepInfer')
    ap.add_argument('--expect-model', default='/home/mch/dev/models/DeepSeek-V4.1-Flash-1214')
    ap.add_argument('--top-logprobs', type=int, default=3)
    ap.add_argument('--expect-a-c1-marker', choices=['auto', '1', '0'], default='auto')
    ap.add_argument('--expect-b-c1-marker', choices=['auto', '1', '0'], default='auto')
    ap.add_argument('--expect-a-jit-cache', default='')
    ap.add_argument('--expect-b-jit-cache', default='')
    ap.add_argument('--expect-a-direct-sha', default='')
    ap.add_argument('--expect-b-direct-sha', default='')
    ap.add_argument('--expect-a-layout-sha', default='')
    ap.add_argument('--expect-b-layout-sha', default='')
    ap.add_argument('--expect-a-scatter-sha', default='')
    ap.add_argument('--expect-b-scatter-sha', default='')
    ap.add_argument('--expect-a-combine-direct', default='')
    ap.add_argument('--expect-b-combine-direct', default='')
    ap.add_argument('--ns', default='4,8,16,32')
    ap.add_argument('--scenarios', default='identical,diverse')
    ap.add_argument('--expect-ranks', type=int, default=8)
    ap.add_argument('--strict-max', type=float, default=0.02)
    ap.add_argument('--strict-mean', type=float, default=0.005)
    ap.add_argument('--top1-drop-pp', type=float, default=1.0)
    ap.add_argument('--golden-len', type=int, default=17)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    if args.expect_model and os.path.basename(str(args.expect_model).rstrip('/')) != 'DeepSeek-V4.1-Flash-1214':
        ap.error('--expect-model must be DeepSeek-V4.1-Flash-1214 (got %r)' % args.expect_model)
    NS = [int(x) for x in args.ns.split(',') if x.strip()]
    for _N in NS:
        if _N < 2 or _N > 32:
            ap.error('--ns supports 2..32 tiered fast_tn only (got %r)' % _N)
    SCEN = [x for x in args.scenarios.split(',') if x.strip()]
    M = args.golden_len
    arms = {}
    global_errors = []
    for tag in (args.a1, args.a2, args.b1, args.b2) + ((args.control,) if args.control else ()):
        if tag in arms:
            continue
        ranks, errs = load_arm(args.dir, tag, args.expect_ranks)
        arms[tag] = ranks
        global_errors.extend(errs)
        missing = [r for r in range(args.expect_ranks) if r not in ranks]
        extra = [r for r in ranks if r < 0 or r >= args.expect_ranks]
        if missing:
            global_errors.append('%s missing ranks %s' % (tag, missing))
        if extra:
            global_errors.append('%s unexpected ranks %s' % (tag, extra))
    # arm-level provenance/env consistency (v2 + C1 modes)
    main_tags = [args.a1, args.a2, args.b1, args.b2]
    if args.mode == 'fast_vs_generic':
        tag_arm = {args.a1: 'fast_tn', args.a2: 'fast_tn',
                   args.b1: 'generic', args.b2: 'generic'}
    elif args.mode == 'fast_vs_baseline_fast':
        tag_arm = {t: 'fast_tn' for t in main_tags}
    elif args.mode == 'p1b_vs_visfix2_direct':
        tag_arm = {args.a1: 'old', args.a2: 'old', args.b1: 'direct', args.b2: 'direct'}
    else:
        tag_arm = {args.a1: 'base', args.a2: 'base',
                   args.b1: 'engram', args.b2: 'engram'}
    tag_group = {args.a1: 'A', args.a2: 'A', args.b1: 'B', args.b2: 'B'}
    engram_mode = (args.mode == 'base_vs_engram')
    w1_mode = (args.mode == 'p1b_vs_visfix2_direct')
    final_mode = engram_mode or w1_mode
    meta_errors = []
    OFF_VALUES = ('0', 'false', 'no', 'off')

    def _prov(doc):
        p = doc.get('provenance') or {}
        return p if isinstance(p, dict) else {}

    def _dprov(doc):
        p = doc.get('deepinfer_provenance') or {}
        return p if isinstance(p, dict) else {}

    prod_di_real = os.path.realpath(args.expect_prod_di) if args.expect_prod_di else ''

    def _model_ok(actual, expected):
        if not expected:
            return True
        if str(actual) == str(expected):
            return True
        if os.path.isabs(str(expected)):
            return bool(actual) and os.path.realpath(str(actual)) == os.path.realpath(str(expected))
        return bool(actual) and os.path.basename(str(actual).rstrip('/')) == os.path.basename(str(expected).rstrip('/'))

    def _off(v):
        return str(v if v is not None else '').lower() in OFF_VALUES

    for tag in main_tags:
        expect_arm = tag_arm[tag]
        for r, d in arms.get(tag, {}).items():
            if d.get('arm') != expect_arm:
                meta_errors.append('%s rank%s arm=%r expected %r' % (tag, r, d.get('arm'), expect_arm))
            want_schema = 'real_model_tn_parity_w1_relative_v1' if w1_mode else 'real_model_tn_parity_v3_tiered'
            if d.get('schema') != want_schema:
                meta_errors.append('%s rank%s schema=%r expected %r' % (tag, r, d.get('schema'), want_schema))
            if w1_mode and d.get('adapter') != 'p1b_old_vs_visfix2_direct':
                meta_errors.append('%s rank%s adapter=%r expected p1b_old_vs_visfix2_direct' % (tag, r, d.get('adapter')))
            if d.get('cap_policy') != CAP_POLICY or args.cap_policy != CAP_POLICY:
                meta_errors.append('%s rank%s cap_policy=%r expected %r (arg=%r)' % (
                    tag, r, d.get('cap_policy'), CAP_POLICY, args.cap_policy))
            if d.get('model_expect_ok') is not True:
                meta_errors.append('%s rank%s model_expect_ok=%r' % (tag, r, d.get('model_expect_ok')))
            if not isinstance(d.get('pid'), int) or not d.get('started_at') or not d.get('finished_at'):
                meta_errors.append('%s rank%s missing pid/started_at/finished_at' % (tag, r))
            env = d.get('env') or {}
            ft = str(env.get('UB950_EP_FAST_TN', '')).lower()
            want = '1' if uses_fast_path(expect_arm) else '0'
            if ft not in (want, 'true' if want == '1' else 'false'):
                meta_errors.append('%s rank%s FAST_TN env=%r expected %r' % (tag, r, ft, want))
            if str(env.get('UB950_EP_CAP_POLICY') or '').strip().lower() != CAP_POLICY:
                meta_errors.append('%s rank%s cap_policy env=%r expected %r' % (
                    tag, r, env.get('UB950_EP_CAP_POLICY'), CAP_POLICY))
            if env.get('UB950_EP_CAP_SIGMA') is not None:
                meta_errors.append('%s rank%s sigma env=%r must be unset for tiered' % (
                    tag, r, env.get('UB950_EP_CAP_SIGMA')))
            if env.get('UB950_EP_CAP_MARGIN') is not None:
                meta_errors.append('%s rank%s margin env=%r must be unset for tiered' % (
                    tag, r, env.get('UB950_EP_CAP_MARGIN')))
            if str(env.get('DEEPINFER_UB_EP')) != '1' or str(env.get('DEEPINFER_PCIE_EP')) != '0':
                meta_errors.append('%s rank%s UB/PCIE env mismatch' % (tag, r))
            if not _off(env.get('DEEPINFER_ENFORCE_EAGER')):
                meta_errors.append('%s rank%s DEEPINFER_ENFORCE_EAGER=%r not off (graph required)' % (
                    tag, r, env.get('DEEPINFER_ENFORCE_EAGER')))
            if _off(env.get('UB950_EP_FAST')):
                meta_errors.append('%s rank%s UB950_EP_FAST is off' % (tag, r))
            if _off(env.get('UB950_EP_OVERLAP_TN')):
                meta_errors.append('%s rank%s UB950_EP_OVERLAP_TN is off' % (tag, r))
            if w1_mode:
                group = tag_group[tag]
                want_cd = (args.expect_a_combine_direct or '0') if group == 'A' else (args.expect_b_combine_direct or '1')
                if str(d.get('combine_direct_env')) != want_cd:
                    meta_errors.append('%s rank%s combine_direct_env=%r expected %r' % (tag, r, d.get('combine_direct_env'), want_cd))
                if str(env.get('UB950_EP_COMBINE_DIRECT')) != want_cd:
                    meta_errors.append('%s rank%s env UB950_EP_COMBINE_DIRECT=%r expected %r' % (tag, r, env.get('UB950_EP_COMBINE_DIRECT'), want_cd))
                if str(env.get('UB950_EP_FAST_TN')) not in ('1', 'true'):
                    meta_errors.append('%s rank%s FAST_TN env=%r expected 1' % (tag, r, env.get('UB950_EP_FAST_TN')))
            if final_mode:
                group = tag_group[tag]
                exp_expected = args.expect_a_exp if group == 'A' else args.expect_b_exp
                peng_expected = args.expect_a_pcie_engram_sha if group == 'A' else args.expect_b_pcie_engram_sha
                g5_expected = args.expect_a_gate5_sha if group == 'A' else args.expect_b_gate5_sha
                di_cso_expected = (args.expect_a_deepinfer_c_so_sha if group == 'A'
                                   else args.expect_b_deepinfer_c_so_sha)
                doc_exp = str(d.get('exp') or '')
                env_exp = str(env.get('EXP') or '')
                if not doc_exp or not env_exp:
                    meta_errors.append('%s rank%s exp empty doc=%r env=%r' % (tag, r, doc_exp, env_exp))
                elif os.path.realpath(doc_exp) != os.path.realpath(env_exp):
                    meta_errors.append('%s rank%s exp doc=%r env=%r mismatch' % (tag, r, doc_exp, env_exp))
                if exp_expected and doc_exp and os.path.realpath(doc_exp) != os.path.realpath(exp_expected):
                    meta_errors.append('%s rank%s exp=%r expected %r' % (tag, r, doc_exp, exp_expected))
                if str(env.get('DEEPINFER_PCIE_ENGRAM')) != '1' or str(env.get('DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE')) != '1':
                    meta_errors.append('%s rank%s DEEPINFER_PCIE_ENGRAM/GRAPH_SAFE env mismatch' % (tag, r))
                if (env.get('DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD') or '').strip().lower() in ('1', 'true'):
                    meta_errors.append('%s rank%s DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD=%r must be off/unset' % (
                        tag, r, env.get('DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD')))
                if env.get('DEEPINFER_PCIE_ENGRAM_DEBUG'):
                    meta_errors.append('%s rank%s DEEPINFER_PCIE_ENGRAM_DEBUG=%r must be unset' % (
                        tag, r, env.get('DEEPINFER_PCIE_ENGRAM_DEBUG')))
                if _off(env.get('DEEPINFER_DP_GRAPH_CONSENSUS')):
                    meta_errors.append('%s rank%s DEEPINFER_DP_GRAPH_CONSENSUS is off' % (tag, r))
                if str(env.get('PYTHONDONTWRITEBYTECODE')) != '1':
                    meta_errors.append('%s rank%s PYTHONDONTWRITEBYTECODE=%r expected 1' % (
                        tag, r, env.get('PYTHONDONTWRITEBYTECODE')))
                if _off(env.get('UB950_EP_OVERFLOW_WATCH')):
                    meta_errors.append('%s rank%s UB950_EP_OVERFLOW_WATCH is off' % (tag, r))
                if not str(env.get('EXP_ROOT') or ''):
                    meta_errors.append('%s rank%s EXP_ROOT missing' % (tag, r))
                elif doc_exp:
                    er = os.path.realpath(str(env.get('EXP_ROOT')))
                    dr = os.path.realpath(doc_exp)
                    if not (dr == er or dr.startswith(er.rstrip(os.sep) + os.sep)):
                        meta_errors.append('%s rank%s exp=%r not under EXP_ROOT=%r' % (
                            tag, r, doc_exp, env.get('EXP_ROOT')))
                g5_env = str(env.get('GATE5_EXP_PATH') or '')
                if not g5_env or not doc_exp or not os.path.realpath(g5_env).startswith(os.path.realpath(doc_exp).rstrip(os.sep) + os.sep):
                    meta_errors.append('%s rank%s GATE5_EXP_PATH=%r not under exp=%r' % (
                        tag, r, g5_env, doc_exp))
                pp_tokens = [x for x in str(env.get('PYTHONPATH') or '').split(':') if x]
                for tok in pp_tokens:
                    trp = os.path.realpath(tok)
                    if prod_di_real and (trp == prod_di_real or trp.startswith(prod_di_real.rstrip(os.sep) + os.sep)):
                        meta_errors.append('%s rank%s PYTHONPATH leaks prod path %r' % (tag, r, tok))
                dp = _dprov(d)
                if not dp:
                    meta_errors.append('%s rank%s missing deepinfer_provenance' % (tag, r))
                else:
                    for flag in ('deepinfer_under_exp', 'pcie_engram_under_exp', 'gate5_under_exp',
                                 'config_under_exp', 'launch_under_exp', 'deepinfer_c_so_under_exp',
                                 'pythonpath_no_prod'):
                        if dp.get(flag) is not True:
                            meta_errors.append('%s rank%s deepinfer_provenance.%s=%r' % (
                                tag, r, flag, dp.get(flag)))
                    if dp.get('sys_path_has_prod') is not False:
                        meta_errors.append('%s rank%s deepinfer_provenance.sys_path_has_prod=%r' % (
                            tag, r, dp.get('sys_path_has_prod')))
                    for field in ('exp', 'deepinfer_file', 'pcie_engram_path', 'pcie_engram_sha256',
                                  'gate5_path', 'gate5_sha256', 'config_path', 'launch_path',
                                  'deepinfer_c_so_sha256'):
                        if not dp.get(field):
                            meta_errors.append('%s rank%s deepinfer_provenance.%s missing' % (tag, r, field))
                    if exp_expected and dp.get('exp') and os.path.realpath(str(dp.get('exp'))) != os.path.realpath(exp_expected):
                        meta_errors.append('%s rank%s deepinfer_provenance.exp=%r expected %r' % (
                            tag, r, dp.get('exp'), exp_expected))
                    if peng_expected and str(dp.get('pcie_engram_sha256', '')).lower() != peng_expected.lower():
                        meta_errors.append('%s rank%s pcie_engram_sha256=%r expected %r' % (
                            tag, r, dp.get('pcie_engram_sha256'), peng_expected))
                    if g5_expected and str(dp.get('gate5_sha256', '')).lower() != g5_expected.lower():
                        meta_errors.append('%s rank%s gate5_sha256=%r expected %r' % (
                            tag, r, dp.get('gate5_sha256'), g5_expected))
                    if di_cso_expected and str(dp.get('deepinfer_c_so_sha256', '')).lower() != di_cso_expected.lower():
                        meta_errors.append('%s rank%s deepinfer_c_so_sha256=%r expected %r' % (
                            tag, r, dp.get('deepinfer_c_so_sha256'), di_cso_expected))
                    if doc_exp and dp.get('pcie_engram_path') and not os.path.realpath(str(dp.get('pcie_engram_path'))).startswith(os.path.realpath(doc_exp).rstrip(os.sep) + os.sep):
                        meta_errors.append('%s rank%s pcie_engram_path=%r not under exp=%r' % (
                            tag, r, dp.get('pcie_engram_path'), doc_exp))
                    if g5_env and dp.get('gate5_path') and os.path.realpath(str(dp.get('gate5_path'))) != os.path.realpath(g5_env):
                        meta_errors.append('%s rank%s gate5_path=%r != GATE5_EXP_PATH=%r' % (
                            tag, r, dp.get('gate5_path'), g5_env))
            env_after = d.get('env_after_create') or {}
            for ek in ('UB950_EP_FAST_TN', 'UB950_EP_FAST', 'UB950_EP_OVERLAP_TN',
                       'UB950_EP_CAP_POLICY', 'UB950_EP_CAP_SIGMA', 'UB950_EP_CAP_MARGIN',
                       'DEEPINFER_ENFORCE_EAGER',
                       'DEEPINFER_UB_EP', 'DEEPINFER_PCIE_EP', 'UB950_UB_FORK', 'EP_JIT_CACHE_DIR',
                       'EXP', 'GATE5_EXP_PATH', 'UB950_EP_COMBINE_DIRECT'):
                before_v = env.get(ek)
                after_v = env_after.get(ek)
                if ek == 'EP_JIT_CACHE_DIR' and before_v and after_v and after_v != before_v:
                    parts = [p for p in str(after_v).split(':') if p]
                    base = os.path.dirname(str(before_v))
                    try:
                        base_r = os.path.realpath(base)
                        appended_ok = bool(parts) and parts[0] == before_v and all(
                            os.path.commonpath([base_r, os.path.realpath(p)]) == base_r for p in parts[1:])
                    except ValueError:
                        appended_ok = False
                    if appended_ok:
                        continue
                if after_v != before_v:
                    meta_errors.append('%s rank%s env %s changed after create_llm: %r -> %r' % (
                        tag, r, ek, before_v, after_v))
            jit_roots = [x for x in str(env.get('EP_JIT_CACHE_DIR', '')).split(':') if x]
            if not jit_roots or os.path.realpath(jit_roots[0]) == os.path.realpath('/home/mch/.dj'):
                meta_errors.append('%s rank%s EP_JIT_CACHE_DIR not isolated: %r' % (
                    tag, r, env.get('EP_JIT_CACHE_DIR')))
            exp_cache = (args.expect_a_jit_cache if tag_group[tag] == 'A' else args.expect_b_jit_cache)
            if exp_cache and (not jit_roots or os.path.realpath(jit_roots[0]) != os.path.realpath(exp_cache)):
                meta_errors.append('%s rank%s EP_JIT_CACHE_DIR first root=%r expected %r' % (
                    tag, r, jit_roots[0] if jit_roots else None, exp_cache))
            p = _prov(d)
            if not p:
                meta_errors.append('%s rank%s missing provenance' % (tag, r))
                continue
            if p.get('fork_ok') is not True:
                meta_errors.append('%s rank%s provenance.fork_ok=%r' % (tag, r, p.get('fork_ok')))
            fork = str(d.get('fork') or '')
            if not fork or fork != str(p.get('fork_env') or ''):
                meta_errors.append('%s rank%s fork=%r provenance.fork_env=%r mismatch' % (
                    tag, r, fork, p.get('fork_env')))
            dep = str(d.get('deep_ep_file') or '')
            if not dep:
                meta_errors.append('%s rank%s missing deep_ep_file' % (tag, r))
            elif fork:
                fork_from_dep = os.path.dirname(os.path.dirname(os.path.realpath(dep)))
                if os.path.realpath(fork) != fork_from_dep:
                    meta_errors.append('%s rank%s deep_ep_file %s not under fork %s' % (
                        tag, r, dep, fork))
            for field in ('hpp_sha256', 't1_sha256', 'ub_ep_sha256', 'c_so_sha256'):
                if not p.get(field):
                    meta_errors.append('%s rank%s provenance.%s missing' % (tag, r, field))
            for field in ('c_so_fork_ok', 't1_fork_ok', 'ub_ep_fork_ok'):
                if p.get(field) is not True:
                    meta_errors.append('%s rank%s provenance.%s=%r' % (tag, r, field, p.get(field)))
            if p.get('t1_has_p1b_gather_skip') is not True:
                meta_errors.append('%s rank%s provenance.t1_has_p1b_gather_skip=%r (P1b t1 marker required)' % (
                    tag, r, p.get('t1_has_p1b_gather_skip')))
            if fork:
                froot = os.path.realpath(fork).rstrip(os.sep) + os.sep
                for pfield in ('ub_ep_path', 't1_path', 'c_so_path'):
                    pv = str(p.get(pfield) or '')
                    if not pv or not os.path.realpath(pv).startswith(froot):
                        meta_errors.append('%s rank%s provenance.%s=%r not under fork %s' % (
                            tag, r, pfield, pv, fork))
            if p.get('hpp_has_c1_marker') not in (True, False):
                meta_errors.append('%s rank%s provenance.hpp_has_c1_marker=%r' % (
                    tag, r, p.get('hpp_has_c1_marker')))
            for flag in ('ub_ep_has_tier2_table', 'ub_ep_has_cap_policy_env', 'ub_ep_has_guard_720',
                         'hpp_has_kmaxrecv_720', 'hpp_has_outpack_constexpr', 'hpp_has_outpack_array',
                         'hpp_has_c1_scratch_asserts'):
                if p.get(flag) is not True:
                    meta_errors.append('%s rank%s provenance.%s=%r (final pair marker required)' % (
                        tag, r, flag, p.get(flag)))
            try:
                sa_count = int(p.get('hpp_static_assert_count', 0) or 0)
            except (TypeError, ValueError):
                sa_count = 0
            if sa_count < 11:
                meta_errors.append('%s rank%s provenance.hpp_static_assert_count=%r < 11' % (
                    tag, r, p.get('hpp_static_assert_count')))
            if w1_mode:
                group = tag_group[tag]
                if group == 'B':
                    for flag in ('ub_ep_has_combine_direct_env', 'ub_ep_has_direct_error_tensors',
                                 'direct_fork_ok', 'layout_fork_ok', 'scatter_fork_ok',
                                 'direct_has_error_scan', 'direct_has_combine_direct',
                                 'direct_has_relay_reduce', 'direct_has_combine_final_direct'):
                        if p.get(flag) is not True:
                            meta_errors.append('%s rank%s provenance.%s=%r (direct arm required)' % (tag, r, flag, p.get(flag)))
                    for pf, af in (('direct_sha256', 'expect_b_direct_sha'), ('layout_sha256', 'expect_b_layout_sha'),
                                   ('scatter_sha256', 'expect_b_scatter_sha')):
                        want = getattr(args, af)
                        if want and str(p.get(pf, '')).lower() != want.lower():
                            meta_errors.append('%s rank%s provenance.%s=%r expected %r' % (tag, r, pf, p.get(pf), want))
                    for pfield in ('direct_path', 'layout_path', 'scatter_path'):
                        pv = str(p.get(pfield) or '')
                        if not pv or not os.path.realpath(pv).startswith(os.path.realpath(str(d.get('fork') or '')).rstrip(os.sep) + os.sep):
                            meta_errors.append('%s rank%s provenance.%s=%r not under fork' % (tag, r, pfield, pv))
                else:
                    if p.get('ub_ep_has_combine_direct_env') is True:
                        meta_errors.append('%s rank%s old arm upstream unexpectedly has UB950_EP_COMBINE_DIRECT' % (tag, r))
                    if str(p.get('direct_sha256') or '') != '':
                        meta_errors.append('%s rank%s old arm has direct header sha=%r' % (tag, r, p.get('direct_sha256')))
    all_files = [(tag, r, d) for tag in main_tags if tag in arms
                 for r, d in arms[tag].items()]
    base = all_files[0] if all_files else None
    if base:
        for tag, r, d in all_files:
            if d.get('spec_hash') != base[2].get('spec_hash'):
                meta_errors.append('%s rank%s spec_hash differs' % (tag, r))
            if d.get('model') != base[2].get('model'):
                meta_errors.append('%s rank%s model differs' % (tag, r))
            if args.expect_model and not _model_ok(d.get('model'), args.expect_model):
                meta_errors.append('%s rank%s model=%r expected %r' % (
                    tag, r, d.get('model'), args.expect_model))
            if d.get('config') != base[2].get('config'):
                meta_errors.append('%s rank%s config differs' % (tag, r))
        mf0 = base[2].get('model_fingerprint')
        if not isinstance(mf0, dict) or not mf0:
            meta_errors.append('missing model_fingerprint')
        else:
            for tag, r, d in all_files:
                if d.get('model_fingerprint') != mf0:
                    meta_errors.append('%s rank%s model_fingerprint differs' % (tag, r))
            if mf0.get('model_dir_exists') is not True:
                meta_errors.append('model_fingerprint model_dir_exists=%r (explicit local 1214 dir required)' % (
                    mf0.get('model_dir_exists')))
            if not mf0.get('config_sha256'):
                meta_errors.append('model_fingerprint config_sha256 missing for existing model dir')
            if not mf0.get('files_list_sha256'):
                meta_errors.append('model_fingerprint files_list_sha256 missing')
            mdir = str(mf0.get('model_dir') or '')
            if not mdir or os.path.basename(mdir.rstrip('/')) != 'DeepSeek-V4.1-Flash-1214':
                meta_errors.append('model_fingerprint model_dir=%r is not DeepSeek-V4.1-Flash-1214' % mdir)
            elif os.path.isabs(str(args.expect_model)):
                if os.path.realpath(mdir) != os.path.realpath(str(args.expect_model)):
                    meta_errors.append('model_fingerprint model_dir=%r expected %r' % (
                        mdir, args.expect_model))
    group_repr = {}
    for g in ('A', 'B'):
        files = [(t, r, d) for t, r, d in all_files if tag_group[t] == g]
        if not files:
            meta_errors.append('group %s has no arm files' % g)
            continue
        ref = files[0][2]
        refp = _prov(ref)
        for tag, r, d in files[1:]:
            p = _prov(d)
            if str(d.get('fork')) != str(ref.get('fork')):
                meta_errors.append('group %s %s rank%s fork differs within group' % (g, tag, r))
            if str(d.get('deep_ep_file')) != str(ref.get('deep_ep_file')):
                meta_errors.append('group %s %s rank%s deep_ep_file differs within group' % (g, tag, r))
            _gfields = ['hpp_sha256', 't1_sha256', 't1_fork_ok', 'ub_ep_sha256', 't1_path', 'c_so_sha256', 'hpp_has_c1_marker']
            if w1_mode:
                _gfields += ['direct_sha256', 'layout_sha256', 'scatter_sha256', 'ub_ep_has_combine_direct_env', 'ub_ep_has_direct_error_tensors']
            for field in _gfields:
                if p.get(field) != refp.get(field):
                    meta_errors.append('group %s %s rank%s provenance.%s differs within group' % (
                        g, tag, r, field))
            if final_mode:
                dp = _dprov(d)
                refdp = _dprov(ref)
                if str(d.get('exp')) != str(ref.get('exp')):
                    meta_errors.append('group %s %s rank%s exp differs within group' % (g, tag, r))
                for dfield in ('exp', 'deepinfer_file', 'pcie_engram_path', 'pcie_engram_sha256',
                               'gate5_path', 'gate5_sha256', 'config_path', 'launch_path',
                               'deepinfer_c_so_sha256'):
                    if dp.get(dfield) != refdp.get(dfield):
                        meta_errors.append('group %s %s rank%s deepinfer_provenance.%s differs within group' % (
                            g, tag, r, dfield))
        refdp0 = _dprov(ref)
        group_repr[g] = {
            'fork': ref.get('fork'),
            'deep_ep_file': ref.get('deep_ep_file'),
            'hpp_sha256': refp.get('hpp_sha256'),
            't1_sha256': refp.get('t1_sha256'),
            't1_fork_ok': refp.get('t1_fork_ok'),
            't1_path': refp.get('t1_path'),
            't1_has_p1b_gather_skip': refp.get('t1_has_p1b_gather_skip'),
            'ub_ep_sha256': refp.get('ub_ep_sha256'),
            'c_so_sha256': refp.get('c_so_sha256'),
            'hpp_has_c1_marker': refp.get('hpp_has_c1_marker'),
            'exp': ref.get('exp') or refdp0.get('exp'),
            'deepinfer_file': refdp0.get('deepinfer_file'),
            'pcie_engram_path': refdp0.get('pcie_engram_path'),
            'pcie_engram_sha256': refdp0.get('pcie_engram_sha256'),
            'gate5_path': refdp0.get('gate5_path'),
            'gate5_sha256': refdp0.get('gate5_sha256'),
            'config_path': refdp0.get('config_path'),
            'launch_path': refdp0.get('launch_path'),
            'deepinfer_c_so_sha256': refdp0.get('deepinfer_c_so_sha256'),
            'direct_sha256': refp.get('direct_sha256'),
            'layout_sha256': refp.get('layout_sha256'),
            'scatter_sha256': refp.get('scatter_sha256'),
            'ub_ep_has_combine_direct_env': refp.get('ub_ep_has_combine_direct_env'),
            'ub_ep_has_direct_error_tensors': refp.get('ub_ep_has_direct_error_tensors'),
        }
    if 'A' in group_repr and 'B' in group_repr:
        ga, gb = group_repr['A'], group_repr['B']
        if args.mode == 'fast_vs_generic':
            for field in ('fork', 'deep_ep_file', 'hpp_sha256', 't1_sha256', 'ub_ep_sha256',
                          'c_so_sha256', 'hpp_has_c1_marker'):
                if ga.get(field) != gb.get(field):
                    meta_errors.append('fast_vs_generic groups must share %s: A=%r B=%r' % (
                        field, ga.get(field), gb.get(field)))
            marker_expect = {'A': True, 'B': True}
        elif args.mode == 'fast_vs_baseline_fast':
            if ga.get('fork') and gb.get('fork') and (
                    os.path.realpath(str(ga['fork'])) == os.path.realpath(str(gb['fork']))):
                meta_errors.append('baseline fork equals C1 fork: %r' % ga['fork'])
            if ga.get('hpp_sha256') == gb.get('hpp_sha256'):
                meta_errors.append('C1 and baseline hpp sha256 are identical: %r' % ga.get('hpp_sha256'))
            if ga.get('ub_ep_sha256') != gb.get('ub_ep_sha256'):
                meta_errors.append('ub_ep.py sha256 differs between C1 and baseline: %r vs %r' % (
                    ga.get('ub_ep_sha256'), gb.get('ub_ep_sha256')))
            if ga.get('c_so_sha256') != gb.get('c_so_sha256'):
                meta_errors.append('_C.so sha256 differs between C1 and baseline: %r vs %r' % (
                    ga.get('c_so_sha256'), gb.get('c_so_sha256')))
            marker_expect = {'A': True, 'B': False}
        elif engram_mode:
            for field in ('fork', 'deep_ep_file', 'hpp_sha256', 't1_sha256', 'ub_ep_sha256',
                          'c_so_sha256', 'hpp_has_c1_marker', 'gate5_sha256',
                          'deepinfer_c_so_sha256'):
                if ga.get(field) != gb.get(field):
                    meta_errors.append('base_vs_engram groups must share %s: A=%r B=%r' % (
                        field, ga.get(field), gb.get(field)))
            if ga.get('exp') and gb.get('exp') and (
                    os.path.realpath(str(ga['exp'])) == os.path.realpath(str(gb['exp']))):
                meta_errors.append('base_vs_engram A/B exp are identical: %r' % ga.get('exp'))
            if ga.get('pcie_engram_sha256') and ga.get('pcie_engram_sha256') == gb.get('pcie_engram_sha256'):
                meta_errors.append('base_vs_engram A/B pcie_engram sha256 are identical: %r' % (
                    ga.get('pcie_engram_sha256')))
            marker_expect = {'A': True, 'B': True}
        else:
            # p1b old path vs visfix2 direct=1: fork/hpp/ub_ep/_C must differ; t1/gate5/engram/exp shared.
            if ga.get('fork') and gb.get('fork') and os.path.realpath(str(ga['fork'])) == os.path.realpath(str(gb['fork'])):
                meta_errors.append('p1b_vs_visfix2_direct A/B fork are identical: %r' % ga.get('fork'))
            for field in ('hpp_sha256', 'ub_ep_sha256', 'c_so_sha256'):
                if ga.get(field) == gb.get(field):
                    meta_errors.append('p1b_vs_visfix2_direct A/B must differ in %s: %r' % (field, ga.get(field)))
            for field in ('t1_sha256', 'gate5_sha256', 'deepinfer_c_so_sha256', 'exp', 'pcie_engram_sha256', 'hpp_has_c1_marker'):
                if ga.get(field) != gb.get(field):
                    meta_errors.append('p1b_vs_visfix2_direct groups must share %s: A=%r B=%r' % (field, ga.get(field), gb.get(field)))
            if ga.get('ub_ep_has_combine_direct_env') is True or gb.get('ub_ep_has_combine_direct_env') is not True:
                meta_errors.append('p1b_vs_visfix2_direct upstream direct env mismatch A=%r B=%r' % (ga.get('ub_ep_has_combine_direct_env'), gb.get('ub_ep_has_combine_direct_env')))
            if not gb.get('direct_sha256') or gb.get('direct_sha256') == ga.get('direct_sha256'):
                meta_errors.append('p1b_vs_visfix2_direct B direct header sha missing/equal')
            marker_expect = {'A': True, 'B': True}
        exp = {
            'A': {'fork': args.expect_a_fork, 'hpp': args.expect_a_hpp_sha,
                  't1': args.expect_a_t1_sha,
                  'ub_ep': args.expect_a_ub_ep_sha, 'c_so': args.expect_a_c_so_sha,
                  'marker': args.expect_a_c1_marker,
                  'exp': args.expect_a_exp,
                  'pcie_engram': args.expect_a_pcie_engram_sha,
                  'gate5': args.expect_a_gate5_sha,
                  'di_cso': args.expect_a_deepinfer_c_so_sha,
                  'direct': args.expect_a_direct_sha, 'layout': args.expect_a_layout_sha,
                  'scatter': args.expect_a_scatter_sha, 'combine_direct': args.expect_a_combine_direct},
            'B': {'fork': args.expect_b_fork, 'hpp': args.expect_b_hpp_sha,
                  't1': args.expect_b_t1_sha,
                  'ub_ep': args.expect_b_ub_ep_sha, 'c_so': args.expect_b_c_so_sha,
                  'marker': args.expect_b_c1_marker,
                  'exp': args.expect_b_exp,
                  'pcie_engram': args.expect_b_pcie_engram_sha,
                  'gate5': args.expect_b_gate5_sha,
                  'di_cso': args.expect_b_deepinfer_c_so_sha,
                  'direct': args.expect_b_direct_sha, 'layout': args.expect_b_layout_sha,
                  'scatter': args.expect_b_scatter_sha, 'combine_direct': args.expect_b_combine_direct},
        }
        for g, gr in (('A', ga), ('B', gb)):
            want_e = exp[g]
            if want_e['fork'] and os.path.realpath(str(gr.get('fork'))) != os.path.realpath(want_e['fork']):
                meta_errors.append('group %s fork=%r expected %r' % (g, gr.get('fork'), want_e['fork']))
            if want_e['hpp'] and str(gr.get('hpp_sha256', '')).lower() != want_e['hpp'].lower():
                meta_errors.append('group %s hpp_sha256=%r expected %r' % (
                    g, gr.get('hpp_sha256'), want_e['hpp']))
            if want_e.get('t1') and str(gr.get('t1_sha256', '')).lower() != want_e['t1'].lower():
                meta_errors.append('group %s t1_sha256=%r expected %r' % (
                    g, gr.get('t1_sha256'), want_e['t1']))
            if want_e['ub_ep'] and str(gr.get('ub_ep_sha256', '')).lower() != want_e['ub_ep'].lower():
                meta_errors.append('group %s ub_ep_sha256=%r expected %r' % (
                    g, gr.get('ub_ep_sha256'), want_e['ub_ep']))
            if want_e['c_so'] and str(gr.get('c_so_sha256', '')).lower() != want_e['c_so'].lower():
                meta_errors.append('group %s c_so_sha256=%r expected %r' % (
                    g, gr.get('c_so_sha256'), want_e['c_so']))
            if final_mode:
                if want_e.get('exp') and os.path.realpath(str(gr.get('exp'))) != os.path.realpath(want_e['exp']):
                    meta_errors.append('group %s exp=%r expected %r' % (g, gr.get('exp'), want_e['exp']))
                if want_e.get('pcie_engram') and str(gr.get('pcie_engram_sha256', '')).lower() != want_e['pcie_engram'].lower():
                    meta_errors.append('group %s pcie_engram_sha256=%r expected %r' % (
                        g, gr.get('pcie_engram_sha256'), want_e['pcie_engram']))
                if want_e.get('gate5') and str(gr.get('gate5_sha256', '')).lower() != want_e['gate5'].lower():
                    meta_errors.append('group %s gate5_sha256=%r expected %r' % (
                        g, gr.get('gate5_sha256'), want_e['gate5']))
                if want_e.get('di_cso') and str(gr.get('deepinfer_c_so_sha256', '')).lower() != want_e['di_cso'].lower():
                    meta_errors.append('group %s deepinfer_c_so_sha256=%r expected %r' % (
                        g, gr.get('deepinfer_c_so_sha256'), want_e['di_cso']))
            marker_want = marker_expect[g] if want_e['marker'] == 'auto' else (want_e['marker'] == '1')
            if gr.get('hpp_has_c1_marker') is not marker_want:
                meta_errors.append('group %s hpp_has_c1_marker=%r expected %r' % (
                    g, gr.get('hpp_has_c1_marker'), marker_want))
            if w1_mode:
                if want_e.get('direct') and str(gr.get('direct_sha256', '')).lower() != want_e['direct'].lower():
                    meta_errors.append('group %s direct_sha256=%r expected %r' % (g, gr.get('direct_sha256'), want_e['direct']))
                if want_e.get('layout') and str(gr.get('layout_sha256', '')).lower() != want_e['layout'].lower():
                    meta_errors.append('group %s layout_sha256=%r expected %r' % (g, gr.get('layout_sha256'), want_e['layout']))
                if want_e.get('scatter') and str(gr.get('scatter_sha256', '')).lower() != want_e['scatter'].lower():
                    meta_errors.append('group %s scatter_sha256=%r expected %r' % (g, gr.get('scatter_sha256'), want_e['scatter']))
                wcd = '0' if g == 'A' else '1'
                if want_e.get('combine_direct') and want_e['combine_direct'] != wcd:
                    meta_errors.append('group %s combine_direct arg=%r expected %r' % (g, want_e['combine_direct'], wcd))
    hard_global = global_errors + meta_errors
    report = {'schema': ('real_model_parity_compare_w1_relative_v1' if w1_mode else 'real_model_parity_compare_v3_tiered'), 'mode': args.mode,
              'cap_policy': CAP_POLICY, 'args': vars(args),
              'provenance': group_repr, 'global_errors': hard_global,
              'configs': [], 'control': []}
    all_strict = True
    any_fail = bool(hard_global)
    for N in NS:
        # cap768 policy: T<=4 (6,16,'cap6'), T<=16 (8,32,'default'), T<=32 (8,92,'margin92')
        exp_geom = expected_capacity(N)
        C_exp, m_exp = exp_geom['C'], exp_geom['m_recv']
        for scen in SCEN:
            hard = list(hard_global)
            res = {}
            for tag in (args.a1, args.a2, args.b1, args.b2):
                rmap = get_result(arms.get(tag, {}), N, scen)
                res[tag] = rmap
                for r in range(args.expect_ranks):
                    row = rmap.get(r)
                    if row is None:
                        hard.append('%s rank%s missing result N=%d %s' % (tag, r, N, scen))
                        continue
                    row_arm = tag_arm[tag]
                    checks = row.get('checks') or {}
                    for ck in ('golden_ok', 'length_ok', 'finite_ok', 'overflow_ok', 'path_ok',
                               'cache_ok', 'env_ok', 'provenance_ok', 'last_ok',
                               'capture_path_ok', 'topk_ok', 'logprob_sane_ok',
                               'channels_ok'):
                        if checks.get(ck) is not True:
                            hard.append('%s rank%s N=%d %s check %s=%r' % (tag, r, N, scen, ck, checks.get(ck)))
                    ovf = row.get('overflow') or {}
                    if not isinstance(ovf, dict) or (ovf.get('n_buffers', 0) or 0) <= 0 or \
                            ovf.get('capacity') != 0 or ovf.get('pad') != 0 or \
                            ovf.get('bad_meta') != 0 or ovf.get('errors') != []:
                        hard.append('%s rank%s N=%d %s overflow=%s' % (tag, r, N, scen, ovf))
                    elif w1_mode:
                        if tag_group[tag] == 'B':
                            if ovf.get('bad_combine') != 0 or ovf.get('bad_wait') != 0:
                                hard.append('%s rank%s N=%d %s direct overflow bad_combine=%r bad_wait=%r' % (
                                    tag, r, N, scen, ovf.get('bad_combine'), ovf.get('bad_wait')))
                        else:
                            if ovf.get('bad_combine') not in (None, 0) or ovf.get('bad_wait') not in (None, 0):
                                hard.append('%s rank%s N=%d %s old overflow bad_combine=%r bad_wait=%r' % (
                                    tag, r, N, scen, ovf.get('bad_combine'), ovf.get('bad_wait')))
                    if w1_mode:
                        ch = row.get('channels') or {}
                        if not isinstance(ch, dict) or ch.get('ok') is not True:
                            hard.append('%s rank%s N=%d %s channels gate failed: %r' % (
                                tag, r, N, scen, ch.get('errors') if isinstance(ch, dict) else ch))
                        else:
                            csum = ch.get('summary') or {}
                            if tag_group[tag] == 'B':
                                for ck in ('token_err_nonzero', 'relay_err_nonzero', 'bad_route_nonzero'):
                                    if csum.get(ck) != 0:
                                        hard.append('%s rank%s N=%d %s %s=%r want 0' % (
                                            tag, r, N, scen, ck, csum.get(ck)))
                                if not (csum.get('direct_caches') or []):
                                    hard.append('%s rank%s N=%d %s missing direct caches' % (tag, r, N, scen))
                                if csum.get('sync_skipped'):
                                    hard.append('%s rank%s N=%d %s sync_skipped in eager read' % (tag, r, N, scen))
                            else:
                                for ck in ('token_err_nonzero', 'relay_err_nonzero', 'bad_route_nonzero'):
                                    if csum.get(ck) not in (None, 0):
                                        hard.append('%s rank%s N=%d %s old %s=%r want 0/absent' % (
                                            tag, r, N, scen, ck, csum.get(ck)))
                    exp = row.get('expected') or {}
                    exp_ok = (isinstance(exp, dict)
                              and exp.get('policy') == CAP_POLICY
                              and exp.get('tier') == exp_geom['tier']
                              and exp.get('C') == C_exp
                              and exp.get('m_recv') == m_exp
                              and exp.get('T') == N
                              and exp.get('K') == 6
                              and exp.get('S') == 4
                              and exp.get('margin') == exp_geom['margin'])
                    if exp_ok:
                        try:
                            exp_ok = abs(float(exp.get('sigma')) - float(exp_geom['sigma'])) <= 1e-9
                        except (TypeError, ValueError):
                            exp_ok = False
                    if not exp_ok:
                        hard.append('%s rank%s N=%d %s expected=%s vs %s' % (
                            tag, r, N, scen, exp, exp_geom))
                    cache_rows = row.get('cache')
                    if not isinstance(cache_rows, list) or not cache_rows:
                        hard.append('%s rank%s N=%d %s cache empty' % (tag, r, N, scen))
                    else:
                        for c in cache_rows:
                            c_ok = (isinstance(c, dict) and c.get('T') == N and c.get('K') == 6
                                    and c.get('C') == C_exp and c.get('m_recv') == m_exp
                                    and c.get('cap_tier') == exp_geom['tier']
                                    and c.get('cap_margin') == exp_geom['margin']
                                    and (not uses_fast_path(row_arm) or c.get('fast_tn')))
                            if c_ok:
                                try:
                                    c_ok = abs(float(c.get('cap_sigma')) - float(exp_geom['sigma'])) <= 1e-9
                                except (TypeError, ValueError):
                                    c_ok = False
                            if c_ok and w1_mode:
                                if tag_group[tag] == 'B':
                                    if c.get('direct_ready') is not True or c.get('direct_guard_reason'):
                                        c_ok = False
                                else:
                                    if c.get('direct_ready') is True:
                                        c_ok = False
                            if not c_ok:
                                hard.append('%s rank%s N=%d %s cache entry invalid: %s' % (
                                    tag, r, N, scen, c))
                    br = row.get('buffer_report') or {}
                    if (br.get('cap_policy') != CAP_POLICY or
                            br.get('cap_tiers') != EXPECTED_CAP_TIERS or
                            br.get('_cap_policy') != CAP_POLICY or
                            br.get('capacity_report_ok') is not True):
                        hard.append('%s rank%s N=%d %s buffer cap policy/tiers=%r/%r/%r ok=%r' % (
                            tag, r, N, scen, br.get('cap_policy'), br.get('cap_tiers'),
                            br.get('_cap_policy'), br.get('capacity_report_ok')))
                    if int(br.get('num_max_tokens_per_rank', -1)) != 2048 or br.get('use_fp8_dispatch') is not True:
                        hard.append('%s rank%s N=%d %s buffer params invalid' % (tag, r, N, scen))
                    # Graph-mode evidence: capture-time counters prove the captured batch-N graph
                    # took the expected static path. Timed delta may be empty on CUDAGraph replay;
                    # only reject wrong-path calls, never require Python replay counters to grow.
                    ce = row.get('capture_evidence')
                    if not isinstance(ce, dict) or ce.get('T') != N:
                        hard.append('%s rank%s N=%d %s missing/bad capture_evidence' % (tag, r, N, scen))
                    else:
                        cc = ce.get('counts') if isinstance(ce.get('counts'), dict) else {}
                        ft_c = int(cc.get('dispatch_fast_tn_T%d' % N, 0) or 0)
                        gn_c = int(cc.get('dispatch_generic_T%d' % N, 0) or 0)
                        t1_c = int(cc.get('dispatch_fast_t1_T%d' % N, 0) or 0)
                        cbt = int(ce.get('combine_begin_tn', 0) or 0)
                        cft = int(ce.get('combine_fast_tn_full', 0) or 0)
                        cgf = int(ce.get('combine_generic_full', 0) or 0)
                        if w1_mode:
                            cside = int(ce.get('combine_fast_tn_side', 0) or 0)
                            cfin = int(ce.get('combine_fast_tn_final', 0) or 0)
                            cdside = int(ce.get('combine_direct_side_tn', 0) or 0)
                            cdfin = int(ce.get('combine_direct_final_tn', 0) or 0)
                            cdt = int(ce.get('combine_begin_direct', 0) or 0)
                            if tag_group[tag] == 'B':
                                capture_ok = (ft_c > 0 and gn_c == 0 and t1_c == 0 and cbt > 0 and cdt > 0
                                              and cdside > 0 and cdfin > 0 and cside == 0 and cfin == 0 and cft == 0)
                            else:
                                capture_ok = (ft_c > 0 and gn_c == 0 and t1_c == 0 and cbt > 0
                                              and (cside > 0 or cft > 0) and cdside == 0 and cdfin == 0 and cdt == 0)
                        elif uses_fast_path(row_arm):
                            capture_ok = (ft_c > 0 and gn_c == 0 and t1_c == 0 and (cbt > 0 or cft > 0))
                        else:
                            capture_ok = (gn_c > 0 and ft_c == 0 and t1_c == 0 and cgf > 0)
                        if not capture_ok:
                            hard.append('%s rank%s N=%d %s arm=%s capture_evidence invalid: %s' % (
                                tag, r, N, scen, row_arm, ce))
                    pc = row.get('path_counts')
                    if not isinstance(pc, dict):
                        hard.append('%s rank%s N=%d %s path_counts not dict: %r' % (tag, r, N, scen, pc))
                        pc = {}
                    ft_n = int(pc.get('dispatch_fast_tn_T%d' % N, 0) or 0)
                    gn_n = int(pc.get('dispatch_generic_T%d' % N, 0) or 0)
                    t1_n = int(pc.get('dispatch_fast_t1_T%d' % N, 0) or 0)
                    if w1_mode:
                        wside = int(pc.get('combine_fast_tn_side', 0) or 0)
                        wfin = int(pc.get('combine_fast_tn_final', 0) or 0)
                        wdside = int(pc.get('combine_direct_side_tn', 0) or 0)
                        wdfin = int(pc.get('combine_direct_final_tn', 0) or 0)
                        if tag_group[tag] == 'B':
                            timed_path_ok = (gn_n == 0 and t1_n == 0 and wside == 0 and wfin == 0 and int(pc.get('combine_fast_tn_full', 0) or 0) == 0)
                        else:
                            timed_path_ok = (gn_n == 0 and t1_n == 0 and wdside == 0 and wdfin == 0)
                    elif uses_fast_path(row_arm):
                        timed_path_ok = (gn_n == 0 and t1_n == 0)
                    else:
                        timed_path_ok = (ft_n == 0 and t1_n == 0)
                    if not timed_path_ok:
                        hard.append('%s rank%s N=%d %s arm=%s timed replay delta has wrong-path calls: %s' % (
                            tag, r, N, scen, row_arm, pc))
                    samples = row.get('samples') or []
                    spec = row.get('spec') or {}
                    goldens = spec.get('goldens') or []
                    if len(samples) != N:
                        hard.append('%s rank%s N=%d %s samples=%d expected %d' % (
                            tag, r, N, scen, len(samples), N))
                    seen_i = set()
                    for s in samples:
                        i = s.get('i')
                        if not isinstance(i, int) or i < 0 or i >= N:
                            hard.append('%s rank%s N=%d %s bad sample index %r' % (tag, r, N, scen, i))
                            continue
                        if i in seen_i:
                            hard.append('%s rank%s N=%d %s duplicate sample index %d' % (tag, r, N, scen, i))
                            continue
                        seen_i.add(i)
                        for serr in _validate_sample(s, i, goldens, M, args.top_logprobs):
                            hard.append('%s rank%s N=%d %s sample=%d %s' % (
                                tag, r, N, scen, i, serr))
                    if seen_i != set(range(N)):
                        hard.append('%s rank%s N=%d %s sample indices incomplete: %s' % (
                            tag, r, N, scen, sorted(seen_i)))
            # spec equality across arms/ranks
            spec0 = None
            for tag in (args.a1, args.a2, args.b1, args.b2):
                for r, row in res[tag].items():
                    if row is None:
                        continue
                    sp = row.get('spec')
                    if spec0 is None:
                        spec0 = sp
                    elif sp != spec0:
                        hard.append('%s rank%s N=%d %s spec differs from other arms' % (tag, r, N, scen))
                    if not isinstance(sp, dict) or sp.get('N') != N or sp.get('scenario') != scen:
                        hard.append('%s rank%s N=%d %s spec label mismatch' % (tag, r, N, scen))
            # all four arms must have all ranks and identical spec
            stats = {}
            if not hard:
                try:
                    pairs = {
                        'A1_vs_A2': (res[args.a1], res[args.a2]),
                        'B1_vs_B2': (res[args.b1], res[args.b2]),
                        'A1_vs_B1': (res[args.a1], res[args.b1]),
                        'A1_vs_B2': (res[args.a1], res[args.b2]),
                        'A2_vs_B1': (res[args.a2], res[args.b1]),
                        'A2_vs_B2': (res[args.a2], res[args.b2]),
                    }
                    for name, (ra, rb) in pairs.items():
                        stats[name] = pair_stats(ra, rb, N, M, args.top_logprobs)
                except Exception as exc:
                    import traceback as _tb
                    _tb.print_exc()
                    hard.append('pair_stats failed N=%d %s: %r' % (N, scen, exc))
            if hard:
                verdict = 'FAIL_HARD'
                reasons = hard[:20]
                entry = {'N': N, 'scenario': scen, 'verdict': verdict, 'reasons': reasons,
                         'noise': {}, 'ab': {}, 'pair_stats': stats}
                report['configs'].append(entry)
                any_fail = True
                all_strict = False
                print('PARITY_VERDICT N=%d scenario=%s verdict=%s reasons=%s' % (
                    N, scen, verdict, json.dumps(reasons[:5], ensure_ascii=False)), flush=True)
                continue
            aa = [stats['A1_vs_A2'], stats['B1_vs_B2']]
            ab_names = ['A1_vs_B1', 'A1_vs_B2', 'A2_vs_B1', 'A2_vs_B2']
            ab = [stats[n] for n in ab_names]
            noise_max = max(s['max_abs'] for s in aa)
            noise_mean = max(s['mean_abs'] for s in aa)
            ab_max = max(s['max_abs'] for s in ab)
            ab_mean = max(s['mean_abs'] for s in ab)
            aa_top1 = [s['top1_agree'] for s in aa if s['top1_agree'] is not None]
            ab_top1 = [s['top1_agree'] for s in ab if s['top1_agree'] is not None]
            noise_top1 = min(aa_top1) if aa_top1 else None
            ab_top1_min = min(ab_top1) if ab_top1 else None
            if noise_top1 is None or ab_top1_min is None:
                reasons = ['missing top1 agreement evidence (top_k gate must fail hard)']
                entry = {'N': N, 'scenario': scen, 'verdict': 'FAIL_HARD', 'reasons': reasons,
                         'noise': {}, 'ab': {}, 'pair_stats': stats}
                report['configs'].append(entry)
                any_fail = True
                all_strict = False
                print('PARITY_VERDICT N=%d scenario=%s verdict=FAIL_HARD reasons=%s' % (
                    N, scen, json.dumps(reasons, ensure_ascii=False)), flush=True)
                continue
            # Strict requires BOTH AB within absolute bounds AND AA self-noise within
            # the same bounds; if AA noise exceeds strict, verdict is at best PASS_RELATIVE.
            strict = (ab_max <= args.strict_max and ab_mean <= args.strict_mean and
                      noise_max <= args.strict_max and noise_mean <= args.strict_mean)
            rel_max = 1.25 * noise_max + args.strict_max
            rel_mean = 1.25 * noise_mean + args.strict_mean
            top1_ok = ab_top1_min >= noise_top1 - args.top1_drop_pp / 100.0 - 1e-12
            relative = (ab_max <= rel_max and ab_mean <= rel_mean and top1_ok)
            if strict:
                verdict = 'PASS_STRICT'
            elif relative:
                verdict = 'PASS_RELATIVE'
            else:
                verdict = 'FAIL_PARITY'
                all_strict = False
                any_fail = True
            if verdict == 'PASS_RELATIVE':
                all_strict = False
            reasons = []
            if not strict:
                reasons.append('strict bounds: ab_max %.6g>%.6g or ab_mean %.6g>%.6g or '
                               'noise_max %.6g>%.6g or noise_mean %.6g>%.6g' % (
                                   ab_max, args.strict_max, ab_mean, args.strict_mean,
                                   noise_max, args.strict_max, noise_mean, args.strict_mean))
            if not relative:
                reasons.append('relative bounds: ab_max %.6g>%.6g or ab_mean %.6g>%.6g or top1 %s<%s-%.1fpp' % (
                    ab_max, rel_max, ab_mean, rel_mean, ab_top1_min, noise_top1, args.top1_drop_pp))
            entry = {'N': N, 'scenario': scen, 'verdict': verdict, 'reasons': reasons,
                     'noise': {'max_abs': noise_max, 'mean_abs': noise_mean, 'top1_min': noise_top1},
                     'ab': {'max_abs': ab_max, 'mean_abs': ab_mean, 'top1_min': ab_top1_min,
                            'relative_max_bound': rel_max, 'relative_mean_bound': rel_mean},
                     'strict': {'max_abs': args.strict_max, 'mean_abs': args.strict_mean},
                     'pair_stats': stats}
            report['configs'].append(entry)
            for name, st in stats.items():
                print('PARITY_PAIR N=%d scenario=%s pair=%s n=%d max_abs=%.6f mean_abs=%.6f p95=%.6g p99=%.6g decode_max=%s decode_mean=%s top1=%s top3=%s' % (
                    N, scen, name, st['n'], st['max_abs'], st['mean_abs'], st['p95_abs'], st['p99_abs'],
                    st['decode_max_abs'], st['decode_mean_abs'], st['top1_agree'], st['top3_overlap']), flush=True)
            print('PARITY_VERDICT N=%d scenario=%s verdict=%s noise_max=%.6g noise_mean=%.6g ab_max=%.6g ab_mean=%.6g noise_top1=%s ab_top1=%s reasons=%s' % (
                N, scen, verdict, noise_max, noise_mean, ab_max, ab_mean, noise_top1, ab_top1_min,
                json.dumps(reasons, ensure_ascii=False)), flush=True)
    # optional control arm (e.g., prod fork generic) vs B1/B2
    if args.control:
        cr = arms.get(args.control, {})
        for N in NS:
            for scen in SCEN:
                c_res = get_result(cr, N, scen)
                hard = []
                for r in range(args.expect_ranks):
                    row = c_res.get(r)
                    if row is None:
                        hard.append('control %s rank%s missing N=%d %s' % (args.control, r, N, scen))
                        continue
                    checks = row.get('checks') or {}
                    for ck in ('golden_ok', 'length_ok', 'finite_ok', 'overflow_ok', 'path_ok',
                               'cache_ok', 'env_ok', 'provenance_ok', 'last_ok',
                               'capture_path_ok', 'topk_ok', 'logprob_sane_ok',
                               'channels_ok'):
                        if checks.get(ck) is not True:
                            hard.append('control %s rank%s N=%d %s check %s=%r' % (
                                args.control, r, N, scen, ck, checks.get(ck)))
                    ovf = row.get('overflow') or {}
                    if not isinstance(ovf, dict) or (ovf.get('n_buffers', 0) or 0) <= 0 or \
                            ovf.get('capacity') != 0 or ovf.get('pad') != 0 or \
                            ovf.get('bad_meta') != 0 or ovf.get('errors') != []:
                        hard.append('control %s rank%s overflow=%s' % (args.control, r, ovf))
                if hard:
                    print('CONTROL_VERDICT N=%d scenario=%s verdict=FAIL_HARD reasons=%s' % (N, scen, json.dumps(hard[:5])))
                    report['control'].append({'N': N, 'scenario': scen, 'verdict': 'FAIL_HARD', 'reasons': hard})
                    any_fail = True
                    continue
                cstats = {}
                for btag in (args.b1, args.b2):
                    try:
                        cstats[btag] = pair_stats(c_res, get_result(arms[btag], N, scen), N, M,
                                                  args.top_logprobs)
                    except Exception as exc:
                        hard.append('control pair failed: %r' % (exc,))
                if hard:
                    print('CONTROL_VERDICT N=%d scenario=%s verdict=FAIL_HARD reasons=%s' % (N, scen, json.dumps(hard[:5])))
                    report['control'].append({'N': N, 'scenario': scen, 'verdict': 'FAIL_HARD', 'reasons': hard})
                    any_fail = True
                    continue
                # find associated main config noise/AB entry if present
                main_entry = next((e for e in report['configs'] if e['N'] == N and e['scenario'] == scen), None)
                noise_max = (main_entry or {}).get('noise', {}).get('max_abs')
                noise_mean = (main_entry or {}).get('noise', {}).get('mean_abs')
                noise_top1 = (main_entry or {}).get('noise', {}).get('top1_min')
                c_max = max(s['max_abs'] for s in cstats.values())
                c_mean = max(s['mean_abs'] for s in cstats.values())
                c_top1 = min(s['top1_agree'] for s in cstats.values() if s['top1_agree'] is not None) \
                    if any(s['top1_agree'] is not None for s in cstats.values()) else None
                if main_entry is None or noise_max is None or noise_mean is None or \
                        noise_top1 is None or c_top1 is None:
                    hard.append('control missing associated noise/top1 evidence')
                    print('CONTROL_VERDICT N=%d scenario=%s verdict=FAIL_HARD reasons=%s' % (
                        N, scen, json.dumps(hard[:5])))
                    report['control'].append({'N': N, 'scenario': scen, 'verdict': 'FAIL_HARD',
                                              'reasons': hard})
                    any_fail = True
                    continue
                c_strict = (c_max <= args.strict_max and c_mean <= args.strict_mean and
                            noise_max <= args.strict_max and noise_mean <= args.strict_mean)
                c_top1_ok = c_top1 >= noise_top1 - args.top1_drop_pp / 100.0 - 1e-12
                c_rel = (c_max <= 1.25 * noise_max + args.strict_max and
                         c_mean <= 1.25 * noise_mean + args.strict_mean and c_top1_ok)
                cv = 'PASS_STRICT' if c_strict else ('PASS_RELATIVE' if c_rel else 'FAIL_PARITY')
                if cv == 'FAIL_PARITY':
                    any_fail = True
                if cv == 'PASS_RELATIVE':
                    all_strict = False
                report['control'].append({'N': N, 'scenario': scen, 'verdict': cv,
                                          'c_max_abs': c_max, 'c_mean_abs': c_mean,
                                          'pair_stats': cstats})
                print('CONTROL_VERDICT N=%d scenario=%s verdict=%s c_max=%.6g c_mean=%.6g noise_max=%.6g noise_mean=%.6g' % (
                    N, scen, cv, c_max, c_mean, noise_max, noise_mean), flush=True)
    if any_fail:
        overall = 'FAIL'
        rc = 1
    elif all_strict:
        overall = 'PASS_STRICT'
        rc = 0
    else:
        overall = 'PASS_RELATIVE_ONLY'
        rc = 2
    report['overall'] = overall
    report['overall_rc'] = rc
    out = args.out or os.path.join(args.dir, 'parity_compare.json')
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
    print('REAL_MODEL_PARITY verdict=%s rc=%d configs=%d control=%d out=%s' % (
        overall, rc, len(report['configs']), len(report['control']), out), flush=True)
    sys.exit(rc)


if __name__ == '__main__':
    main()
