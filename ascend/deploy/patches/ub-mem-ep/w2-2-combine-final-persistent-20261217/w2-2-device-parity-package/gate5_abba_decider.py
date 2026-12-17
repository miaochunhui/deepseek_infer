#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-registered N=32 gate5 four-arm ABBA decider for W2-2 (template, host-testable).

Expects OUT/<ARM>/repeats.json for ARM in A1,B1,B2,A2; each file is a JSON list
of >=3 repeat records with keys: decode_step_ms (float), gate5_pass (bool),
cap_pass (int 0/8), parity_pass (bool), env (0 for A arms, 1 for B arms).
"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w22_device_cases import gate5_abba_verdict  # noqa: E402

ARMS = (('A1', 0), ('B1', 1), ('B2', 1), ('A2', 0))
REPEATS = 3


def load_arm(root, arm, env):
    p = os.path.join(root, arm, 'repeats.json')
    if not os.path.isfile(p):
        return None, 'missing %s' % p
    try:
        recs = json.load(open(p, 'r', encoding='utf-8'))
    except Exception as e:
        return None, 'bad json %s: %s' % (p, e)
    if not isinstance(recs, list) or len(recs) < REPEATS:
        return None, '%s repeats=%s want>=%d' % (arm, len(recs) if isinstance(recs, list) else 'bad', REPEATS)
    vals = []
    for i, r in enumerate(recs):
        if not isinstance(r, dict):
            return None, '%s repeat %d not object' % (arm, i)
        if int(r.get('env', -1)) != env:
            return None, '%s repeat %d env=%r want=%d' % (arm, i, r.get('env'), env)
        if not bool(r.get('gate5_pass')):
            return None, '%s repeat %d gate5_pass false' % (arm, i)
        if int(r.get('cap_pass', -1)) != 8:
            return None, '%s repeat %d cap_pass=%r want=8' % (arm, i, r.get('cap_pass'))
        if not bool(r.get('parity_pass')):
            return None, '%s repeat %d parity_pass false' % (arm, i)
        try:
            v = float(r['decode_step_ms'])
        except Exception:
            return None, '%s repeat %d missing decode_step_ms' % (arm, i)
        if not (v > 0):
            return None, '%s repeat %d nonpositive decode_step_ms' % (arm, i)
        vals.append(v)
    return statistics.median(vals), ''


def decide(root):
    med = {}
    errors = []
    for arm, env in ARMS:
        val, err = load_arm(root, arm, env)
        if err:
            errors.append(err)
        else:
            med[arm] = val
    if errors:
        return dict(verdict='HARD_FAIL', errors=errors, arms=med), errors
    res = gate5_abba_verdict(med['A1'], med['B1'], med['B2'], med['A2'])
    out = dict(verdict=res['verdict'], arms=med, stats=res, errors=[])
    return out, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out-json', default='')
    args = ap.parse_args()
    out, errors = decide(args.root)
    outp = args.out_json or os.path.join(args.root, 'gate5_abba_decision.json')
    with open(outp, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    if errors:
        for e in errors:
            print('W22_GATE5_ABBA_ERROR %s' % e)
        print('W22_GATE5_ABBA verdict=HARD_FAIL errors=%d' % len(errors))
        return 1
    s = out['stats']
    a = out['arms']
    print('W22_GATE5_ABBA verdict=%s A1=%.4f B1=%.4f B2=%.4f A2=%.4f A_mean=%.4f B_mean=%.4f savings_ms=%.4f savings_pct=%.3f driftA=%.3f%% driftB=%.3f%% floor_ms=%.4f pair1=%.4f pair2=%.4f' % (
        out['verdict'], a['A1'], a['B1'], a['B2'], a['A2'], s['a_mean'], s['b_mean'],
        s['savings_ms'], s['savings_pct'], s['drift_a'], s['drift_b'], s['floor_ms'],
        s['pair1'], s['pair2']))
    return 0 if out['verdict'] == 'BENEFIT' else 1


if __name__ == '__main__':
    sys.exit(main())
