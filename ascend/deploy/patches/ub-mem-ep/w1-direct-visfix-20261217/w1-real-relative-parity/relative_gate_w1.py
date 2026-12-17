#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Statistical relative parity gate for the W1 p1b-old vs visfix2-direct real-model parity window.

Reads <window>/p1b_vs_visfix2/parity_compare.json produced by
compare_relative_parity_w1.py (--mode p1b_vs_visfix2_direct) and re-derives the post-hoc
statistical relative gate against same-window AA noise:
  mean_abs(AB worst) <= 1.25 * mean_abs(AA worst)
  p99_abs(AB worst)  <= 1.25 * p99_abs(AA worst)
  top1_agree difference one-sided z <= 1.959963984540054 (95% two-sided critical)
Additionally every requested (N, scenario) must have original comparator verdict
PASS_RELATIVE or PASS_STRICT (FAIL_PARITY / FAIL_HARD is never rescued by this gate).

Outputs are written to caller-specified --out-json (never the shared
p2-parity-relative-gate directory) and a single PARITY_RELATIVE_GATE verdict line.
"""
import argparse
import json
import math
import os
import sys
import time

AA = ('A1_vs_A2', 'B1_vs_B2')
AB = ('A1_vs_B1', 'A1_vs_B2', 'A2_vs_B1', 'A2_vs_B2')
OK_COMPARATOR = ('PASS_RELATIVE', 'PASS_STRICT')


def fail_line(window, errors, original_overall):
    print('PARITY_RELATIVE_GATE verdict=POSTHOC_RELATIVE_FAIL window=%s gate=mean<=1.25xAA_p99<=1.25xAA_top1_z<=1.96 original_overall=%s errors=%d' % (
        window or '?', original_overall, len(errors)), flush=True)
    for e in errors[:20]:
        print('PARITY_RELATIVE_GATE_ERROR ' + e, flush=True)


def write_json(path, payload):
    if not path:
        return
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write('\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--compare-json', required=True)
    ap.add_argument('--out-json', default='')
    ap.add_argument('--window', default='')
    ap.add_argument('--ns', default='4,8,16,32')
    ap.add_argument('--scenarios', default='diverse')
    ap.add_argument('--max-ratio', type=float, default=1.25)
    ap.add_argument('--z-max', type=float, default=1.959963984540054)
    ap.add_argument('--expect-mode', default='p1b_vs_visfix2_direct')
    a = ap.parse_args()
    NS = [int(x) for x in a.ns.split(',') if x.strip()]
    SCEN = [x for x in a.scenarios.split(',') if x.strip()]
    window = a.window or str(a.compare_json)
    errors = []
    if not os.path.isfile(a.compare_json):
        errors.append('compare_json missing: %s' % a.compare_json)
        fail_line(window, errors, '?')
        write_json(a.out_json, dict(verdict='POSTHOC_RELATIVE_FAIL', window=window,
                                    errors=errors, rows=[], generated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
        return 1
    try:
        with open(a.compare_json, encoding='utf-8') as fh:
            j = json.load(fh)
    except Exception as exc:
        errors.append('compare_json parse error: %r' % (exc,))
        fail_line(window, errors, '?')
        write_json(a.out_json, dict(verdict='POSTHOC_RELATIVE_FAIL', window=window,
                                    errors=errors, rows=[], generated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
        return 1
    explicit_window = bool(a.window)
    if not explicit_window:
        window = str(j.get('window') or '') or str(a.compare_json)
    if a.expect_mode and j.get('mode') != a.expect_mode:
        errors.append('compare mode=%r expected %r' % (j.get('mode'), a.expect_mode))
    original_overall = j.get('overall')
    if original_overall not in ('PASS_RELATIVE_ONLY', 'PASS_STRICT'):
        errors.append('comparator overall=%r not PASS_RELATIVE_ONLY/PASS_STRICT' % (original_overall,))
    configs = j.get('configs')
    if not isinstance(configs, list):
        errors.append('compare_json configs missing or not list')
        configs = []
    by_key = {}
    for c in configs:
        if not isinstance(c, dict):
            continue
        key = (c.get('N'), c.get('scenario'))
        if key in by_key:
            errors.append('duplicate config %r' % (key,))
        by_key[key] = c
    rows = []
    comparator_verdicts = {}
    ok = not errors
    for N in NS:
        for scen in SCEN:
            key = (N, scen)
            c = by_key.get(key)
            if c is None:
                errors.append('missing config N=%s scenario=%s' % (N, scen))
                ok = False
                continue
            verdict = c.get('verdict')
            comparator_verdicts['%s:%s' % (N, scen)] = verdict
            ps = c.get('pair_stats')
            if not isinstance(ps, dict):
                errors.append('N=%s %s pair_stats missing' % (N, scen))
                ok = False
                continue
            missing = [k for k in AA + AB if not isinstance(ps.get(k), dict)]
            if missing:
                errors.append('N=%s %s pair_stats missing keys %r' % (N, scen, missing))
                ok = False
                continue
            try:
                nm = max(float(ps[k]['mean_abs']) for k in AA)
                am = max(float(ps[k]['mean_abs']) for k in AB)
                np99 = max(float(ps[k]['p99_abs']) for k in AA)
                ap99 = max(float(ps[k]['p99_abs']) for k in AB)
                na = min(AA, key=lambda k: float(ps[k]['top1_agree']))
                nb = min(AB, key=lambda k: float(ps[k]['top1_agree']))
                pna = float(ps[na]['top1_agree'])
                pab = float(ps[nb]['top1_agree'])
                nna = int(ps[na]['top1_n'])
                nab = int(ps[nb]['top1_n'])
            except (KeyError, TypeError, ValueError) as exc:
                errors.append('N=%s %s pair_stats invalid: %r' % (N, scen, exc))
                ok = False
                continue
            if nna <= 0 or nab <= 0:
                errors.append('N=%s %s top1_n invalid nna=%r nab=%r' % (N, scen, nna, nab))
                ok = False
                continue
            se = math.sqrt(pna * (1.0 - pna) / nna + pab * (1.0 - pab) / nab)
            z = (pna - pab) / se if se > 0 else 0.0
            z_ok = z <= a.z_max
            mean_ok = am <= a.max_ratio * nm
            p99_ok = ap99 <= a.max_ratio * np99
            comp_ok = verdict in OK_COMPARATOR
            if not comp_ok:
                errors.append('N=%s %s comparator verdict=%r not in %r' % (N, scen, verdict, OK_COMPARATOR))
            good = bool(z_ok and mean_ok and p99_ok and comp_ok)
            ok = ok and good
            rows.append({
                'N': N, 'scenario': scen,
                'mean_noise': nm, 'mean_ab': am,
                'mean_ratio': (am / nm) if nm else None,
                'p99_noise': np99, 'p99_ab': ap99,
                'p99_ratio': (ap99 / np99) if np99 else None,
                'top1_noise': pna, 'top1_ab': pab,
                'top1_drop_pp': (pna - pab) * 100.0,
                'top1_z': z, 'top1_n_noise': nna, 'top1_n_ab': nab, 'top1_n': nna,
                'top1_aa_pair': na, 'top1_ab_pair': nb,
                'z_ok': bool(z_ok), 'mean_ok': bool(mean_ok), 'p99_ok': bool(p99_ok),
                'comparator_ok': bool(comp_ok), 'pass_': good,
                'strict_verdict': verdict,
            })
            if nm <= 0 or np99 <= 0:
                errors.append('N=%s %s zero AA noise baseline' % (N, scen))
                ok = False
    verdict = 'POSTHOC_RELATIVE_PASS' if (ok and not errors and len(rows) == len(NS) * len(SCEN)) else 'POSTHOC_RELATIVE_FAIL'
    if verdict != 'POSTHOC_RELATIVE_PASS':
        fail_line(window, errors or ['statistical gate failed'], original_overall)
    else:
        comp_all = 1 if all(r['comparator_ok'] for r in rows) else 0
        print('PARITY_RELATIVE_GATE verdict=POSTHOC_RELATIVE_PASS window=%s gate=mean<=1.25xAA_p99<=1.25xAA_top1_z<=1.96 ns=%s scenarios=%s original_overall=%s comparator_all_relative=%d' % (
            window, a.ns, a.scenarios, original_overall, comp_all), flush=True)
        for r in rows:
            print('N=%(N)d scenario=%(scenario)s mean_ratio=%(mean_ratio).4f p99_ratio=%(p99_ratio).4f top1_drop=%(top1_drop_pp).3fpp z=%(top1_z).3f top1_n=%(top1_n)d top1_noise=%(top1_noise).6f top1_ab=%(top1_ab).6f pass=%(pass_)s strict=%(strict_verdict)s' % r, flush=True)
    payload = {
        'gate': 'post-hoc statistical relative gate; AA noise from same-window A1_vs_A2/B1_vs_B2; descriptive, not model-level equivalence',
        'window': window, 'compare_json': os.path.abspath(a.compare_json),
        'mode': j.get('mode'),
        'ns': a.ns, 'scenarios': a.scenarios, 'max_ratio': a.max_ratio, 'z_max': a.z_max,
        'rows': rows, 'original_overall': original_overall,
        'comparator_verdicts': comparator_verdicts, 'errors': errors,
        'verdict': verdict, 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    write_json(a.out_json, payload)
    return 0 if verdict == 'POSTHOC_RELATIVE_PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
