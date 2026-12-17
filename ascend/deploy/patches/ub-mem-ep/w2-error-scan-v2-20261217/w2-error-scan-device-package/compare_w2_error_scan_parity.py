#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comparator for W2 error_scan env=0 (old scalar) vs env=1 (v2 MTE2+SIMT).

Byte-for-byte comparison of every saved bad_combine value and guarded canary
area, independent oracle re-computation, coverage gate and kernel-bench gate.
"""
import argparse
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w2_error_scan_cases as C  # noqa: E402

SCHEMA = 'w2-error-scan-parity-compare-v1'
BENCH_GEOM_NAMES = ('model_T32_M896', 'chunk_T2049_M2049', 'large_T5000_M4099')
PRIMARY_BENCH_GEOM = 'model_T32_M896'


def load_arm(arm_dir):
    p = os.path.join(arm_dir, 'runner.json')
    if not os.path.isfile(p):
        return None, ['missing runner.json: ' + p]
    try:
        obj = json.load(open(p, 'r', encoding='utf-8'))
    except Exception as exc:
        return None, ['bad runner.json %s: %r' % (p, exc)]
    return obj, []


def read_bytes(path):
    with open(path, 'rb') as fh:
        return fh.read()


def compare(env0_dir, env1_dir):
    errors = []
    a0, e = load_arm(env0_dir)
    errors.extend(('E0:' + x) for x in e)
    a1, e = load_arm(env1_dir)
    errors.extend(('E1:' + x) for x in e)
    result = dict(schema=SCHEMA, verdict='FAIL', errors=errors, cases=0, steps=0, outputs=0,
                  byte_diff=0, oracle_diff=0, coverage={}, bench={}, bench_gate='FAIL')
    if a0 is None or a1 is None:
        return result
    for tag, a, want_env in (('E0', a0, 0), ('E1', a1, 1)):
        if a.get('schema') != 'w2-error-scan-device-runner-v1':
            errors.append('%s:schema=%r' % (tag, a.get('schema')))
        if int(a.get('env', -1)) != want_env:
            errors.append('%s:env=%r want=%d' % (tag, a.get('env'), want_env))
        if a.get('verdict') != 'PASS':
            errors.append('%s:verdict=%r' % (tag, a.get('verdict')))
        if a.get('failures'):
            errors.append('%s:runner_failures=%r' % (tag, a.get('failures')))
    if os.path.realpath(a0.get('fork', '')) != os.path.realpath(a1.get('fork', '')):
        errors.append('fork_mismatch E0=%r E1=%r' % (a0.get('fork'), a1.get('fork')))
    if a0.get('pins', {}).get('c_so') != a1.get('pins', {}).get('c_so'):
        errors.append('c_so_pin_mismatch')
    if a0.get('selected_api') != 'ub_direct_error_scan':
        errors.append('E0:selected_api=%r want=ub_direct_error_scan' % a0.get('selected_api'))
    if a1.get('selected_api') != 'ub_direct_error_scan_v2':
        errors.append('E1:selected_api=%r want=ub_direct_error_scan_v2' % a1.get('selected_api'))
    if a0.get('expected_kernel') != 'ub_direct_error_scan_kernel':
        errors.append('E0:expected_kernel=%r' % a0.get('expected_kernel'))
    if a1.get('expected_kernel') != 'ub_direct_error_scan_v2_kernel':
        errors.append('E1:expected_kernel=%r' % a1.get('expected_kernel'))

    cases = C.case_matrix()
    cov = C.matrix_coverage()
    cov_errs = C.coverage_errors(cov)
    errors.extend('coverage:' + x for x in cov_errs)
    result['coverage'] = cov
    map0 = {e['name']: e for e in a0.get('entries', [])}
    map1 = {e['name']: e for e in a1.get('entries', [])}
    expected_names = {c['name'] for c in cases}
    if set(map0) != expected_names:
        errors.append('E0:case_set_mismatch missing=%r extra=%r' % (sorted(expected_names - set(map0)), sorted(set(map0) - expected_names)))
    if set(map1) != expected_names:
        errors.append('E1:case_set_mismatch missing=%r extra=%r' % (sorted(expected_names - set(map1)), sorted(set(map1) - expected_names)))

    steps_total = sum(len(c['steps']) for c in cases)
    expected_outputs = steps_total * 2
    for tag, a in (('E0', a0), ('E1', a1)):
        cnt = a.get('counts', {})
        if cnt.get('root_cases') != len(cases) or cnt.get('steps') != steps_total or cnt.get('outputs') != expected_outputs:
            errors.append('%s:counts=%r want=(%d,%d,%d)' % (tag, cnt, len(cases), steps_total, expected_outputs))
    total_bc_bytes = 0
    for case in cases:
        name = case['name']
        e0, e1 = map0.get(name), map1.get(name)
        if e0 is None or e1 is None:
            continue
        oracle = C.oracle(case)
        for tag, ent in (('E0', e0), ('E1', e1)):
            for k in ('cls', 'T', 'm_recv', 'init', 'tags'):
                want = oracle[k] if k in oracle else case[k]
                if ent.get(k) != want:
                    errors.append('%s:%s:meta_%s=%r want=%r' % (tag, name, k, ent.get(k), want))
            if ent.get('expected_trajectory') != oracle['trajectory']:
                errors.append('%s:%s:expected_trajectory_mismatch' % (tag, name))
            if ent.get('case_ok') is not True:
                errors.append('%s:%s:case_ok=%r' % (tag, name, ent.get('case_ok')))
            steps = ent.get('steps', [])
            if len(steps) != len(oracle['steps']):
                errors.append('%s:%s:step_count=%d want=%d' % (tag, name, len(steps), len(oracle['steps'])))
                continue
            prev = int(case['init'])
            for si, rec in enumerate(steps):
                ost = oracle['steps'][si]
                if rec.get('step') != si:
                    errors.append('%s:%s:step_%d:index=%r' % (tag, name, si, rec.get('step')))
                if rec.get('expected') != ost['expected']:
                    errors.append('%s:%s:step_%d:expected=%r want=%r' % (tag, name, si, rec.get('expected'), ost['expected']))
                if rec.get('actual') != ost['expected']:
                    errors.append('%s:%s:step_%d:actual=%r want=%r' % (tag, name, si, rec.get('actual'), ost['expected']))
                for flag in ('oracle_ok', 'monotonic_ok', 'canaries_ok', 'inputs_unchanged'):
                    if rec.get(flag) is not True:
                        errors.append('%s:%s:step_%d:%s=%r' % (tag, name, si, flag, rec.get(flag)))
                if rec.get('zero_no_write') != ost['zero_no_write']:
                    errors.append('%s:%s:step_%d:zero_no_write=%r want=%r' % (tag, name, si, rec.get('zero_no_write'), ost['zero_no_write']))
                if int(rec.get('actual', -10**30)) < prev:
                    errors.append('%s:%s:step_%d:not_monotonic prev=%d actual=%r' % (tag, name, si, prev, rec.get('actual')))
                prev = int(rec.get('actual', prev))
                for key in ('token_sha256', 'relay_sha256', 'route_sha256'):
                    if rec.get(key) != ost[key]:
                        errors.append('%s:%s:step_%d:%s_mismatch' % (tag, name, si, key))
        for si in range(len(case['steps'])):
            f_bc = 'step_%02d_bad_combine.bin' % si
            f_area = 'step_%02d_bc_area.bin' % si
            p0_bc, p1_bc = os.path.join(env0_dir, 'cases', name, f_bc), os.path.join(env1_dir, 'cases', name, f_bc)
            p0_area, p1_area = os.path.join(env0_dir, 'cases', name, f_area), os.path.join(env1_dir, 'cases', name, f_area)
            try:
                b0_bc, b1_bc = read_bytes(p0_bc), read_bytes(p1_bc)
                b0_area, b1_area = read_bytes(p0_area), read_bytes(p1_area)
            except Exception as exc:
                errors.append('%s:step_%d:missing_output:%r' % (name, si, exc))
                result['byte_diff'] += 1
                continue
            total_bc_bytes += len(b0_bc) + len(b1_bc) + len(b0_area) + len(b1_area)
            if b0_bc != b1_bc:
                result['byte_diff'] += 1
                errors.append('%s:step_%d:bad_combine_byte_diff' % (name, si))
            if b0_area != b1_area:
                result['byte_diff'] += 1
                errors.append('%s:step_%d:bc_area_byte_diff' % (name, si))
            if len(b0_bc) != 8:
                errors.append('%s:step_%d:bad_combine_len=%d' % (name, si, len(b0_bc)))
                continue
            val = struct.unpack('<q', b0_bc)[0]
            ost = C.oracle(case)['steps'][si]
            if val != ost['expected']:
                result['oracle_diff'] += 1
                errors.append('%s:step_%d:file_value=%d want=%d' % (name, si, val, ost['expected']))
            for tag, ent in (('E0', e0), ('E1', e1)):
                if ent is None:
                    continue
                rec = ent['steps'][si]
                if rec.get('bad_combine_sha256') != C.sha256_bytes(b0_bc):
                    errors.append('%s:%s:step_%d:bc_sha_mismatch' % (tag, name, si))
                if rec.get('bc_area_sha256') != C.sha256_bytes(b0_area):
                    errors.append('%s:%s:step_%d:area_sha_mismatch' % (tag, name, si))
        result['cases'] += 1
        result['steps'] += len(case['steps'])
    result['outputs'] = expected_outputs
    result['byte_diff'] = result['byte_diff']
    # kernel-level benchmark comparison (profiled device duration primary)
    b0, b1 = a0.get('bench'), a1.get('bench')
    bench_out = dict(geometries={}, gate='FAIL')
    if not isinstance(b0, dict) or not isinstance(b1, dict):
        errors.append('bench_missing')
    else:
        for tag, b, want_env in (('E0', b0, 0), ('E1', b1, 1)):
            if b.get('env') != want_env or b.get('ok') is not True:
                errors.append('%s:bench_env_or_ok=%r/%r' % (tag, b.get('env'), b.get('ok')))
            if b.get('errors'):
                errors.append('%s:bench_errors=%r' % (tag, b.get('errors')))
        g0 = {g['name']: g for g in b0.get('geometries', [])}
        g1 = {g['name']: g for g in b1.get('geometries', [])}
        primary_ok = True
        for gname in BENCH_GEOM_NAMES:
            x0, x1 = g0.get(gname), g1.get(gname)
            if x0 is None or x1 is None:
                errors.append('bench_missing_geom=%s' % gname)
                primary_ok = False
                continue
            p0, p1 = x0.get('profiled'), x1.get('profiled')
            w0, w1 = x0.get('wall_sync_batch'), x1.get('wall_sync_batch')
            if not isinstance(p0, dict) or not isinstance(p1, dict):
                errors.append('bench_missing_profiled=%s' % gname)
                primary_ok = False
                continue
            if not (p0.get('parity_ok') is True and p1.get('parity_ok') is True):
                errors.append('bench_profiled_parity=%s' % gname)
                primary_ok = False
            if not (isinstance(w0, dict) and isinstance(w1, dict) and w0.get('parity_ok') is True and w1.get('parity_ok') is True):
                errors.append('bench_wall_parity=%s' % gname)
                primary_ok = False
            try:
                u0, u1 = float(p0['median_us']), float(p1['median_us'])
            except Exception:
                errors.append('bench_bad_median=%s' % gname)
                primary_ok = False
                continue
            if not (u0 > 0 and u1 > 0):
                errors.append('bench_nonpositive_median=%s old=%r new=%r' % (gname, u0, u1))
                primary_ok = False
            if p0.get('count') != p1.get('count') or not p0.get('count'):
                errors.append('bench_count_mismatch=%s old=%r new=%r' % (gname, p0.get('count'), p1.get('count')))
                primary_ok = False
            rec = dict(old_profiled_us=u0, v2_profiled_us=u1,
                       delta_us=u0 - u1, speedup=(u0 / u1 if u1 > 0 else None),
                       old_wall_us=w0.get('us_median') if isinstance(w0, dict) else None,
                       v2_wall_us=w1.get('us_median') if isinstance(w1, dict) else None,
                       old_count=p0.get('count'), v2_count=p1.get('count'),
                       profiler_config=p0.get('profiler_config'))
            bench_out['geometries'][gname] = rec
            if gname == PRIMARY_BENCH_GEOM and not (u1 <= u0):
                errors.append('bench_regression primary_geom=%s old_us=%.3f v2_us=%.3f' % (gname, u0, u1))
                primary_ok = False
        if primary_ok:
            bench_out['gate'] = 'PASS'
            result['bench_gate'] = 'PASS'
        result['bench'] = bench_out
        bench_out['gate'] = 'PASS' if primary_ok else 'FAIL'
    result['errors'] = errors
    result['verdict'] = 'PASS' if not errors else 'FAIL'
    return result


def print_result(res):
    for e in res['errors']:
        print('W2_ERROR_SCAN_PARITY_ERROR ' + e)
    m = res.get('bench', {}).get('geometries', {}).get(PRIMARY_BENCH_GEOM, {})
    if res['verdict'] == 'PASS':
        print('W2_ERROR_SCAN_PARITY verdict=PASS cases=%d steps=%d outputs=%d errors=0 byte_diff=0 oracle_diff=0 coverage=PASS bench_gate=PASS bench_model_old_us=%.3f bench_model_v2_us=%.3f bench_speedup=%.3f' % (
              res['cases'], res['steps'], res['outputs'],
              m.get('old_profiled_us', 0.0), m.get('v2_profiled_us', 0.0), m.get('speedup', 0.0) or 0.0))
    else:
        print('W2_ERROR_SCAN_PARITY verdict=FAIL cases=%d steps=%d errors=%d byte_diff=%d oracle_diff=%d bench_gate=%s' % (
              res['cases'], res['steps'], len(res['errors']), res['byte_diff'], res['oracle_diff'], res.get('bench_gate', 'FAIL')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='')
    ap.add_argument('--env0-dir', default='')
    ap.add_argument('--env1-dir', default='')
    ap.add_argument('--out-json', default='')
    args = ap.parse_args()
    d0 = args.env0_dir or (os.path.join(args.root, 'E0') if args.root else '')
    d1 = args.env1_dir or (os.path.join(args.root, 'E1') if args.root else '')
    if not d0 or not d1:
        ap.error('--root or --env0-dir/--env1-dir required')
    res = compare(d0, d1)
    outp = args.out_json or (os.path.join(args.root, 'compare.json') if args.root else '')
    if outp:
        with open(outp, 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=2)
    print_result(res)
    return 0 if res['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
