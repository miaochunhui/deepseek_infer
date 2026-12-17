#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2-2 combine_final persistent env=0 vs env=1 comparator and gate enforcer."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w22_device_cases import (  # noqa: E402
    SCHEMA, LAYER_US_GATE, PARITY_CHUNK_BYTES, case_matrix, all_output_names,
    chunk64_equal, sha256_bytes, sha256_file,
)


def load_arm(arm_dir, env):
    p = os.path.join(arm_dir, 'runner.json')
    if not os.path.isfile(p):
        return None, 'missing %s' % p
    with open(p, 'r', encoding='utf-8') as f:
        m = json.load(f)
    if m.get('schema') != SCHEMA:
        return None, 'schema mismatch in %s' % p
    if m.get('env') != env:
        return None, 'manifest env=%r want %d' % (m.get('env'), env)
    ev = m.get('env_vars', {})
    if str(ev.get('UB950_EP_COMBINE_DIRECT', '')).strip().lower() not in ('1', 'true', 'yes', 'on'):
        return None, 'env%d UB950_EP_COMBINE_DIRECT not on' % env
    pers = str(ev.get('UB950_EP_COMB_FINAL_PERSISTENT', '')).strip().lower()
    if env == 0 and pers in ('1', 'true', 'yes', 'on'):
        return None, 'env0 persistent flag is on'
    if env == 1 and pers not in ('1', 'true', 'yes', 'on'):
        return None, 'env1 persistent flag not on'
    if m.get('verdict') != 'PASS':
        return None, 'env%d runner verdict=%r' % (env, m.get('verdict'))
    return m, ''


def read_bytes(arm_dir, name, key):
    p = os.path.join(arm_dir, 'cases', name, key)
    if not os.path.isfile(p):
        return None
    with open(p, 'rb') as f:
        return f.read()


def compare(root, env0_dir, env1_dir, gate_us=LAYER_US_GATE):
    errors = []
    warnings = []
    m0, e = load_arm(env0_dir, 0)
    if e:
        errors.append('env0:' + e)
    m1, e = load_arm(env1_dir, 1)
    if e:
        errors.append('env1:' + e)
    summary = dict(schema=SCHEMA, gate_us=gate_us, byte_diff=0, chunk64_diff=0,
                   cases=0, entries=0, graph_pass=0, failures=[])
    if m0 is None or m1 is None:
        summary['verdict'] = 'FAIL'
        summary['errors'] = errors
        return summary, errors
    if m0.get('pins') != m1.get('pins'):
        errors.append('pin_snapshot_mismatch_between_env0_env1')
    e0 = {x['name']: x for x in m0.get('entries', [])}
    e1 = {x['name']: x for x in m1.get('entries', [])}
    want_names = set(all_output_names())
    got_names = set(e0) | set(e1)
    for name in sorted(want_names):
        if name not in e0 or name not in e1:
            errors.append('missing_case:' + name)
    for name in sorted(got_names - want_names):
        errors.append('unexpected_case:' + name)
    if set(e0) != set(e1):
        errors.append('entry_set_mismatch')
    root_by_name = {c['name']: c for c in case_matrix()}
    coverage = dict(T=set(), bias_mode=set(), inject=set(), graph=0, multistep=0, neg=0)
    for name in sorted(want_names & got_names):
        if name not in e0 or name not in e1:
            continue
        r0, r1 = e0[name], e1[name]
        root_case = root_by_name[r0['root_case']]
        coverage['T'].add(int(r0['T']))
        coverage['bias_mode'].add(int(r0['bias_mode']))
        coverage['inject'].add(r0['inject'])
        if r0['cls'] == 'graph':
            coverage['graph'] += 1
        if r0['cls'] == 'multistep':
            coverage['multistep'] += 1
        if r0['cls'] == 'neg':
            coverage['neg'] += 1
        if r0['cls'] != r1['cls'] or r0['root_case'] != r1['root_case']:
            errors.append('meta_mismatch:' + name)
        if not (r0.get('y_matches_oracle') and r0.get('token_err_matches_oracle') and r0.get('bad_combine_matches_oracle')):
            errors.append('env0_oracle_mismatch:' + name)
        if not (r1.get('y_matches_oracle') and r1.get('token_err_matches_oracle') and r1.get('bad_combine_matches_oracle')):
            errors.append('env1_oracle_mismatch:' + name)
        if r0['expected_err_min'] and r0['device_counts']['token_err'] < r0['expected_err_min']:
            errors.append('env0_expected_err_min:' + name)
        if r1['expected_err_min'] and r1['device_counts']['token_err'] < r1['expected_err_min']:
            errors.append('env1_expected_err_min:' + name)
        for rec_idx, rec in ((0, r0), (1, r1)):
            if rec['device_counts']['bad_combine'] != rec['device_counts']['token_err']:
                errors.append('env%d_bad_combine_ne_token_err:%s' % (rec_idx, name))
            if rec['cls'] == 'graph' and rec['graph'].get('graph_status') != 'PASS':
                errors.append('env%d_graph_not_pass:%s' % (rec_idx, name))
        for key in ('y_out', 'token_err', 'bad_combine'):
            b0 = read_bytes(env0_dir, name, key + '.bin')
            b1 = read_bytes(env1_dir, name, key + '.bin')
            if b0 is None or b1 is None:
                errors.append('missing_output:%s:%s' % (name, key))
                continue
            if sha256_bytes(b0) != r0['outputs'][key]['sha256']:
                errors.append('env0_manifest_sha:%s:%s' % (name, key))
            if sha256_bytes(b1) != r1['outputs'][key]['sha256']:
                errors.append('env1_manifest_sha:%s:%s' % (name, key))
            if b0 != b1:
                errors.append('byte_diff:%s:%s' % (name, key))
                summary['byte_diff'] += 1
            if key in ('y_out', 'token_err') and not chunk64_equal(b0, b1, PARITY_CHUNK_BYTES):
                errors.append('chunk64_diff:%s:%s' % (name, key))
                summary['chunk64_diff'] += 1
        summary['entries'] += 1
    summary['cases'] = len(want_names)
    # coverage gates: T=4/8/16/32, bias 0/1/2, all 6 fault injections, graph all T, multistep all T
    if coverage['T'] != {4, 8, 16, 32}:
        errors.append('coverage_T=%s' % sorted(coverage['T']))
    if coverage['bias_mode'] != {0, 1, 2}:
        errors.append('coverage_bias_mode=%s' % sorted(coverage['bias_mode']))
    want_inj = {'none', 'bad_seq', 'bad_rid', 'bad_kind', 'bad_flags', 'invalid_route', 'bad_status'}
    if not want_inj.issubset(coverage['inject']):
        errors.append('coverage_inject_missing=%s' % sorted(want_inj - coverage['inject']))
    if coverage['graph'] < 4:
        errors.append('coverage_graph=%d' % coverage['graph'])
    if coverage['multistep'] < 12:
        errors.append('coverage_multistep=%d' % coverage['multistep'])
    summary['coverage'] = dict(T=sorted(coverage['T']), bias_mode=sorted(coverage['bias_mode']),
                               inject=sorted(coverage['inject']), graph=coverage['graph'],
                               multistep=coverage['multistep'], neg=coverage['neg'])
    summary['graph_pass'] = min(m0.get('graph_pass', 0), m1.get('graph_pass', 0))
    # microbench gate
    mb0 = m0.get('microbench') or {}
    mb1 = m1.get('microbench') or {}
    if not mb0 or not mb1:
        errors.append('microbench_missing')
    else:
        if not (mb0.get('microbench_parity_ok') and mb1.get('microbench_parity_ok')):
            errors.append('microbench_parity_failed')
        try:
            base_us = float(mb0['final_only']['us_median'])
            pers_us = float(mb1['final_only']['us_median'])
            summary['baseline_layer_us'] = base_us
            summary['persistent_layer_us'] = pers_us
            summary['baseline_plus_scan_us'] = float(mb0['final_plus_scan']['us_median'])
            summary['persistent_plus_scan_us'] = float(mb1['final_plus_scan']['us_median'])
            summary['gate_us'] = gate_us
            if pers_us > gate_us:
                errors.append('microbench_gate_fail:persistent_layer_us=%.3f>%.3f' % (pers_us, gate_us))
        except Exception as ex:
            errors.append('microbench_format:%s' % ex)
    summary['verdict'] = 'PASS' if not errors else 'FAIL'
    summary['errors'] = errors
    summary['warnings'] = warnings
    return summary, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--env0-dir', default='')
    ap.add_argument('--env1-dir', default='')
    ap.add_argument('--out-json', default='')
    ap.add_argument('--gate-us', type=float, default=LAYER_US_GATE)
    args = ap.parse_args()
    d0 = args.env0_dir or os.path.join(args.root, 'E0')
    d1 = args.env1_dir or os.path.join(args.root, 'E1')
    summary, errors = compare(args.root, d0, d1, args.gate_us)
    out_json = args.out_json or os.path.join(args.root, 'compare.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    if errors:
        for err in errors[:20]:
            print('W22_DEVICE_PARITY_ERROR %s' % err)
        print('W22_DEVICE_PARITY verdict=FAIL cases=%s entries=%s errors=%d byte_diff=%s chunk64_diff=%s' % (
            summary.get('cases', 0), summary.get('entries', 0), len(errors),
            summary.get('byte_diff', 0), summary.get('chunk64_diff', 0)))
        return 1
    print('W22_DEVICE_PARITY verdict=PASS cases=%s entries=%s errors=0 byte_diff=0 chunk64_diff=0 graph_pass=%s baseline_layer_us=%.3f persistent_layer_us=%.3f gate_us=%.1f persistent_plus_scan_us=%.3f' % (
        summary['cases'], summary['entries'], summary['graph_pass'],
        summary['baseline_layer_us'], summary['persistent_layer_us'],
        summary['gate_us'], summary['persistent_plus_scan_us']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
