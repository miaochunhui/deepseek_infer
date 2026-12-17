#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare model-level bench (env=0 old vs env=1 v2) from trace analysis JSON."""
import argparse
import json
import sys

SCHEMA = 'w2-error-scan-model-bench-compare-v1'


def compare(old, new):
    errors = []
    if old.get('arm') != 'old' or new.get('arm') != 'v2':
        errors.append('arm_mismatch old=%r new=%r' % (old.get('arm'), new.get('arm')))
    for tag, obj, kernel in (('old', old, 'ub_direct_error_scan_kernel'), ('v2', new, 'ub_direct_error_scan_v2_kernel')):
        if obj.get('ok') is not True or obj.get('verdict') != 'PASS':
            errors.append('%s:not_ok' % tag)
        if obj.get('kernel') != kernel:
            errors.append('%s:kernel=%r want=%r' % (tag, obj.get('kernel'), kernel))
        if obj.get('ranks') != 8 or obj.get('n') != 32 or obj.get('active_steps') != 2:
            errors.append('%s:shape ranks=%r n=%r active_steps=%r' % (tag, obj.get('ranks'), obj.get('n'), obj.get('active_steps')))
        if obj.get('errors'):
            errors.append('%s:errors=%r' % (tag, obj.get('errors')))
    def med(obj, key):
        v = ((obj.get('metrics') or {}).get(key) or {}).get('median')
        return float(v) if v is not None else None
    old_err = med(old, 'error_scan_ms_per_step')
    new_err = med(new, 'error_scan_ms_per_step')
    old_step = med(old, 'step_cycle_ms')
    new_step = med(new, 'step_cycle_ms')
    old_final = med(old, 'final_direct_ms_per_step')
    new_final = med(new, 'final_direct_ms_per_step')
    old_share = med(old, 'share_pct')
    new_share = med(new, 'share_pct')
    if old_err is None or new_err is None:
        errors.append('missing_error_scan_metric')
    if old_step is None or new_step is None:
        errors.append('missing_step_cycle_metric')
    out = dict(schema=SCHEMA, verdict='FAIL', errors=errors,
               old_error_scan_ms_per_step=old_err, v2_error_scan_ms_per_step=new_err,
               old_final_direct_ms_per_step=old_final, v2_final_direct_ms_per_step=new_final,
               old_step_cycle_ms=old_step, v2_step_cycle_ms=new_step,
               old_share_pct=old_share, new_share_pct=new_share,
               profiler='level1_text_profiled', gate='FAIL')
    if old_err is not None and new_err is not None:
        out['reduction_ms'] = old_err - new_err
        out['reduction_pct'] = (old_err - new_err) / old_err * 100.0 if old_err > 0 else None
        out['speedup'] = old_err / new_err if new_err > 0 else None
        if new_err <= old_err and new_err > 0:
            out['gate'] = 'PASS'
        else:
            errors.append('model_error_scan_regression old_ms=%.4f v2_ms=%.4f' % (old_err, new_err))
    if old_step is not None and new_step is not None:
        out['step_delta_ms'] = old_step - new_step
        out['step_delta_pct'] = (old_step - new_step) / old_step * 100.0 if old_step > 0 else None
    out['errors'] = errors
    out['verdict'] = 'PASS' if not errors and out['gate'] == 'PASS' else 'FAIL'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-json', required=True)
    ap.add_argument('--new-json', required=True)
    ap.add_argument('--out-json', required=True)
    args = ap.parse_args()
    old = json.load(open(args.old_json, 'r', encoding='utf-8'))
    new = json.load(open(args.new_json, 'r', encoding='utf-8'))
    out = compare(old, new)
    with open(args.out_json, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    for e in out['errors']:
        print('W2_ERROR_SCAN_MODEL_BENCH_ERROR ' + e)
    def f(x):
        return ('%.4f' % x) if isinstance(x, (int, float)) else 'NA'
    if out['verdict'] == 'PASS':
        print('W2_ERROR_SCAN_MODEL_BENCH verdict=PASS old_error_scan_ms_per_step=%s v2_error_scan_ms_per_step=%s reduction_ms=%s reduction_pct=%s speedup=%s old_step_cycle_ms=%s v2_step_cycle_ms=%s step_delta_ms=%s profiler=level1_text_profiled' % (
              f(out['old_error_scan_ms_per_step']), f(out['v2_error_scan_ms_per_step']), f(out.get('reduction_ms')),
              f(out.get('reduction_pct')), f(out.get('speedup')), f(out['old_step_cycle_ms']), f(out['v2_step_cycle_ms']),
              f(out.get('step_delta_ms'))))
    else:
        print('W2_ERROR_SCAN_MODEL_BENCH verdict=FAIL errors=%d gate=%s old_ms=%s v2_ms=%s' % (
              len(out['errors']), out['gate'], f(out['old_error_scan_ms_per_step']), f(out['v2_error_scan_ms_per_step'])))
    return 0 if out['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
