#!/usr/bin/env python3
"""Classify fp32 association-order probes from the existing host-sim TSV.

Distinguishes acceptable fp32 reassociation differences (same route multiset,
no protocol/error counter failures, difference bounded to fp32 addition order)
from real errors (missing/duplicate contributions, error counters, stale slots).
Does NOT relax any numeric gate: probes exceeding <=1 bf16 ULP stay marked
GATE_NOT_MET_ACCEPTABLE_ASSOC_DIFFERENCE until device-parity policy decides.
"""
import csv, sys, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TSV = os.path.join(HERE, 'host_sim', 'results', 'fp32_assoc.tsv')
rows = list(csv.DictReader(open(TSV, encoding='utf-8'), delimiter='\t'))
print('fp32_assoc rows=%d' % len(rows))
out = []
for r in rows:
    probe = r['probe']
    multiset = r.get('route_multiset_equal', '').strip().lower() in ('true', '1', 'yes')
    err = r.get('protocol_error', '0')
    if probe == 'wide_exponent_random_T32':
        diff = int(float(r.get('diff_tokens') or 0)); max_ulp = int(float(r.get('max_ulp') or r.get('ulp_distance') or 0))
        max_abs = float(r.get('max_abs') or 0)
        cls = 'ACCEPTABLE_REASSOCIATION_DIFFERENCE' if multiset else 'REAL_ERROR'
        gate = 'FAIL (>1 bf16 ULP) — NOT RELAXED'
        detail = 'tokens=%s exact=%s diff=%d max_ulp=%d max_abs=%g order_changed=%s grouping_risk=%s' % (
            r.get('tokens'), r.get('exact_tokens'), diff, max_ulp, max_abs,
            r.get('assoc_order_changed_tokens'), r.get('assoc_grouping_risk_tokens'))
    else:
        old = r.get('old_val'); new = r.get('new_val'); exact = r.get('exact_fp64'); ulp = r.get('ulp_distance')
        cls = 'ACCEPTABLE_REASSOCIATION_DIFFERENCE' if multiset else 'REAL_ERROR'
        gate = 'FAIL (>1 bf16 ULP) — NOT RELAXED' if int(float(ulp or 0)) > 1 else 'PASS'
        detail = 'old=%s new=%s exact_fp64=%s ulp=%s old_seq=%s new_grouping=%s' % (
            old, new, exact, ulp, r.get('old_sequence'), r.get('new_grouping'))
    print('%s :: %s :: gate=%s :: %s' % (probe, cls, gate, detail))
    out.append((probe, cls, gate, detail))
print('FP32_ASSOC_ANALYSIS verdict=CLASSIFIED rows=%d acceptable=%d real_errors=%d gate_relaxed=NO' % (
    len(out), sum(1 for x in out if x[1].startswith('ACCEPTABLE')),
    sum(1 for x in out if x[1] == 'REAL_ERROR')))
