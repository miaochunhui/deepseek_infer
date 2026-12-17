#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only analyzer for W2 error_scan model-level trace (8 ranks, N=32).

Reads the pinned trace driver output (raw/r0..7/kernel_details.csv,
capture_manifest.json, status/r*.json) and measures under profiler:
  - error_scan_ms_per_step = sum(Duration(us) of old or v2 error-scan kernel)
    across all 8 ranks / active_steps, then 8-rank median;
  - final_direct_ms_per_step = same for ub_tn_combine_final_direct_kernel;
  - step_cycle_ms = layer-0 anchor start-to-start under profiler;
  - share_pct = error_scan_ms_per_step / step_cycle_ms * 100.
Profiler caveat: these are profiled (Level1 Text) numbers, not unprofiled gate5 wall.
"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w2_error_scan_profiler as P  # noqa: E402

SCHEMA = 'w2-error-scan-model-trace-analysis-v1'
ANCHOR = 'ub_tn_combine_final_direct_kernel'
KERNEL_OLD = 'ub_direct_error_scan_kernel'
KERNEL_V2 = 'ub_direct_error_scan_v2_kernel'
LEGACY_COMBINE_KERNELS = (
    'ub_tn_combine_prep_kernel', 'ub_tn_combine_final_kernel',
    'ub_t1_combine_pack_kernel', 'ub_t1_combine_twin_kernel',
    'ub_copy_segments_kernel', 'ub_t1_combine_prep_kernel',
    'ub_t1_combine_final_kernel',
)
LAYERS_PER_STEP = 40
RANKS = 8
ACTIVE_STEPS = 2


def med(xs):
    return float(statistics.median(xs)) if xs else None


def analyze_run(run_dir, arm, active_steps_req=ACTIVE_STEPS):
    errors = []
    if arm not in ('old', 'v2'):
        raise ValueError('arm must be old or v2')
    kernel = KERNEL_OLD if arm == 'old' else KERNEL_V2
    opposite = KERNEL_V2 if arm == 'old' else KERNEL_OLD
    intent_path = os.path.join(run_dir, 'run_intent.json')
    cap_path = os.path.join(run_dir, 'capture_manifest.json')
    intent = {}
    cap = {}
    try:
        intent = json.load(open(intent_path, 'r', encoding='utf-8'))
    except Exception as exc:
        errors.append('missing_or_bad_run_intent: %r' % (exc,))
    try:
        cap = json.load(open(cap_path, 'r', encoding='utf-8'))
    except Exception as exc:
        errors.append('missing_or_bad_capture_manifest: %r' % (exc,))
    n = int(intent.get('n', cap.get('n', -1)))
    active_steps = int(intent.get('active_steps', cap.get('active_steps', -1)))
    if n != 32:
        errors.append('n=%r want=32' % n)
    if active_steps != active_steps_req or active_steps != ACTIVE_STEPS:
        errors.append('active_steps=%r want=%r' % (active_steps, active_steps_req))
    if cap and (cap.get('capture_ok') is not True or cap.get('n') != 32 or cap.get('layers_per_step') != LAYERS_PER_STEP):
        errors.append('capture_manifest_bad capture_ok=%r n=%r layers=%r' % (
                      cap.get('capture_ok'), cap.get('n'), cap.get('layers_per_step')))
    per_rank = []
    for rank in range(RANKS):
        rank_errs = []
        csv_path = os.path.join(run_dir, 'raw', 'r%d' % rank, 'kernel_details.csv')
        if not os.path.isfile(csv_path):
            rank_errs.append('missing_csv')
            per_rank.append(dict(rank=rank, ok=False, errors=rank_errs))
            continue
        csv_sha = P.sha256_file(csv_path)
        cap_ranks = (cap.get('ranks') or {}) if isinstance(cap, dict) else {}
        rinfo = cap_ranks.get(str(rank), {}) if isinstance(cap_ranks, dict) else {}
        if rinfo.get('status') != 'ok':
            rank_errs.append('capture_rank_status=%r' % rinfo.get('status'))
        if rinfo.get('kernel_details_sha256') and rinfo.get('kernel_details_sha256') != csv_sha:
            rank_errs.append('kernel_details_sha_mismatch')
        try:
            rows = P.parse_kernel_details(csv_path)
        except Exception as exc:
            rank_errs.append('csv_parse_error:%r' % (exc,))
            per_rank.append(dict(rank=rank, ok=False, errors=rank_errs))
            continue
        anchors = [r for r in rows if r['name'] == ANCHOR]
        target = P.find_kernel_rows(rows, kernel)
        opp = P.find_kernel_rows(rows, opposite)
        legacy = [r for r in rows if r['name'] in LEGACY_COMBINE_KERNELS]
        expect = active_steps * LAYERS_PER_STEP
        if len(anchors) != expect:
            rank_errs.append('anchor_count=%d want=%d' % (len(anchors), expect))
        if len(target) != expect:
            rank_errs.append('target_count=%d want=%d kernel=%s' % (len(target), expect, kernel))
        if len(opp) != 0:
            rank_errs.append('opposite_kernel_count=%d want=0 kernel=%s' % (len(opp), opposite))
        if len(legacy) != 0:
            rank_errs.append('legacy_combine_count=%d want=0' % len(legacy))
        err_scan_ms = sum(r['dur_us'] for r in target) / 1000.0 / active_steps if active_steps > 0 else None
        final_ms = sum(r['dur_us'] for r in anchors) / 1000.0 / active_steps if active_steps > 0 else None
        cycle_vals = []
        if len(anchors) == expect and expect >= LAYERS_PER_STEP:
            anchors_sorted = sorted(anchors, key=lambda r: r['start_us'])
            for i in range(0, len(anchors_sorted) - LAYERS_PER_STEP, LAYERS_PER_STEP):
                cycle_vals.append((anchors_sorted[i + LAYERS_PER_STEP]['start_us'] - anchors_sorted[i]['start_us']) / 1000.0)
        step_cycle_ms = med(cycle_vals)
        if not cycle_vals:
            rank_errs.append('no_step_cycle_anchor')
        wall_step_ms = None
        st_path = os.path.join(run_dir, 'status', 'r%d.json' % rank)
        if os.path.isfile(st_path):
            try:
                st = json.load(open(st_path, 'r', encoding='utf-8'))
                ws = [float(x['wall_ms']) for x in (st.get('step_markers') or []) if 'wall_ms' in x]
                wall_step_ms = med(ws)
            except Exception as exc:
                rank_errs.append('status_read_error:%r' % (exc,))
        share_pct = (err_scan_ms / step_cycle_ms * 100.0) if (step_cycle_ms and err_scan_ms is not None) else None
        rec = dict(rank=rank, ok=not rank_errs, errors=rank_errs, csv_sha256=csv_sha,
                   anchor_count=len(anchors), target_count=len(target), opposite_count=len(opp), legacy_count=len(legacy),
                   error_scan_ms_per_step=err_scan_ms, final_direct_ms_per_step=final_ms,
                   step_cycle_ms=step_cycle_ms, share_pct=share_pct, wall_step_ms=wall_step_ms,
                   target_kernel=kernel, anchor_kernel=ANCHOR)
        per_rank.append(rec)
    good = [r for r in per_rank if r.get('ok')]
    metrics = {}
    if len(good) == RANKS:
        for key in ('error_scan_ms_per_step', 'final_direct_ms_per_step', 'step_cycle_ms', 'share_pct', 'wall_step_ms'):
            vals = [float(r[key]) for r in good if r.get(key) is not None]
            metrics[key] = dict(median=med(vals), min=min(vals) if vals else None, max=max(vals) if vals else None, n=len(vals))
    else:
        errors.append('ranks_ok=%d want=%d' % (len(good), RANKS))
    for r in per_rank:
        for e in r.get('errors', []):
            errors.append('rank%d:%s' % (r['rank'], e))
    ok = not errors and len(good) == RANKS
    result = dict(schema=SCHEMA, arm=arm, kernel=kernel, opposite_kernel=opposite,
                  n=n, active_steps=active_steps, layers_per_step=LAYERS_PER_STEP,
                  ranks=RANKS, metrics=metrics, per_rank=per_rank,
                  errors=errors, ok=bool(ok), verdict='PASS' if ok else 'FAIL',
                  caveat='profiled Level1 Text trace numbers; not unprofiled gate5 wall; single AB pair is measurement only')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--arm', choices=('old', 'v2'), required=True)
    ap.add_argument('--active-steps', type=int, default=ACTIVE_STEPS)
    ap.add_argument('--out-json', required=True)
    args = ap.parse_args()
    res = analyze_run(args.run_dir, args.arm, args.active_steps)
    with open(args.out_json, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2)
    for e in res['errors']:
        print('W2_ERROR_SCAN_MODEL_ANALYSIS_ERROR ' + e)
    m = res.get('metrics', {})
    def mv(k):
        x = (m.get(k) or {}).get('median')
        return ('%.4f' % x) if x is not None else 'NA'
    print('W2_ERROR_SCAN_MODEL_ANALYSIS arm=%s kernel=%s ranks=%d active_steps=%d n=%d error_scan_ms_per_step=%s final_direct_ms_per_step=%s step_cycle_ms=%s share_pct=%s ok=%d' % (
          res['arm'], res['kernel'], len([r for r in res['per_rank'] if r.get('ok')]), res['active_steps'], res['n'],
          mv('error_scan_ms_per_step'), mv('final_direct_ms_per_step'), mv('step_cycle_ms'), mv('share_pct'), 1 if res['ok'] else 0))
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
