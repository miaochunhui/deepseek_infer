# -*- coding: utf-8 -*-
"""Summarize W1 host simulation result TSVs for the report (no simulation logic here)."""
from __future__ import annotations
import csv, json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results'
def load(name):
    with open(ROOT / name, encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))

clean = load('coverage_matrix.tsv')
replay = load('replay.tsv')
neg = load('negative_results.tsv')
assoc = load('fp32_assoc.tsv')
a2a = load('a2a_bytes.tsv')
layout = load('layout_checks.tsv')

def num(x):
    try:
        return int(x)
    except Exception:
        try: return float(x)
        except Exception: return x

out = {}
# overall clean
tot_tokens = sum(int(r['tokens']) for r in clean)
tot_exact = sum(int(r['exact_tokens']) for r in clean)
tot_diff = sum(int(r['diff_tokens']) for r in clean)
out['clean'] = {'cases': len(clean), 'pass': sum(r['status'] == 'PASS' for r in clean),
                'tokens': tot_tokens, 'exact_tokens': tot_exact, 'diff_tokens': tot_diff,
                'max_ulp': max(int(r['max_ulp']) for r in clean),
                'assoc_exact_violations': sum(int(r['assoc_exact_violations']) for r in clean),
                'assoc_order_changed_tokens': sum(int(r['assoc_order_changed_tokens']) for r in clean),
                'assoc_grouping_risk_tokens': sum(int(r['assoc_grouping_risk_tokens']) for r in clean),
                'total_ulp_hist': dict(Counter(int(r['max_ulp']) for r in clean)),
                'oob_events': sum(int(r['oob_events']) for r in clean),
                'old_path_writes': sum(int(r['old_path_writes']) for r in clean),
                'bad_combine': sum(int(r['bad_combine_sum']) for r in clean),
                'token_err': sum(int(r['token_err_sum']) for r in clean),
                'direct_writes': sum(int(r['direct_writes']) for r in clean),
                'valid_routes': sum(int(r['valid_routes']) for r in clean),
                'a2a_formula_ok': all(r['a2a_bytes_per_rank'] == str((int(r['T'])+1)*5120*4) for r in clean),
                'seq_plus1_ok': all(r['seq_plus1_ok'] == 'True' for r in clean),
                'max_cap_peak': max(int(r['cap_peak']) for r in clean),
                'cap_over_nonzero': sum(int(r['cap_over']) != 0 for r in clean),}
# by suite/pattern/bias
grp = defaultdict(lambda: {'cases':0,'tokens':0,'exact':0,'diff':0,'max_ulp':0,'order_changed':0,'grouping_risk':0,'pass':0})
for r in clean:
    for key in (('suite', r['suite']), ('suite_pattern', r['suite']+':'+r['pattern']), ('tier', 'T'+r['T']), ('bias', 'b'+r['bias_mode'])):
        g = grp[key]
        g['cases'] += 1; g['tokens'] += int(r['tokens']); g['exact'] += int(r['exact_tokens']);
        g['diff'] += int(r['diff_tokens']); g['max_ulp'] = max(g['max_ulp'], int(r['max_ulp']));
        g['order_changed'] += int(r['assoc_order_changed_tokens']);
        g['grouping_risk'] += int(r['assoc_grouping_risk_tokens']);
        g['pass'] += (r['status'] == 'PASS')
out['groups'] = {':'.join(k): v for k, v in grp.items()}
# tier table by T
tier = {}
for T in ['1','2','4','8','16','24','32']:
    rows = [r for r in clean if r['suite'] == 'tier' and r['T'] == T]
    if rows:
        tier[T] = {'cases': len(rows), 'C': rows[0]['C'], 'm_recv': rows[0]['m_recv'], 'n': rows[0]['n'],
                   'path': rows[0]['path_class'], 'patterns': sorted(set(r['pattern'] for r in rows)),
                   'bias_modes': sorted(set(r['bias_mode'] for r in rows)),
                   'tokens': sum(int(r['tokens']) for r in rows),
                   'exact_tokens': sum(int(r['exact_tokens']) for r in rows),
                   'diff_tokens': sum(int(r['diff_tokens']) for r in rows),
                   'max_ulp': max(int(r['max_ulp']) for r in rows),
                   'order_changed': sum(int(r['assoc_order_changed_tokens']) for r in rows),
                   'grouping_risk': sum(int(r['assoc_grouping_risk_tokens']) for r in rows),
                   'cap_peak': max(int(r['cap_peak']) for r in rows),
                   'status': 'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL'}
out['tier'] = tier
# cross matrix per T x C
cross = {}
for T in ['1','2','4','8','16','24','32']:
    for r in clean:
        if r['suite'] == 'cross' and r['T'] == T:
            cross.setdefault(T, {})[r['C']] = {
                'm_recv': r['m_recv'], 'n': r['n'], 'mode': r['mode'], 'pattern': r['pattern'],
                'max_ulp': int(r['max_ulp']), 'exact': int(r['exact_tokens']), 'tokens': int(r['tokens']),
                'status': r['status'], 'cap_peak': int(r['cap_peak'])}
out['cross'] = cross
# cross aggregated per T,C across patterns
cross_agg = {}
for T in ['1','2','4','8','16','24','32']:
    for C in ['12','24','36','70','101','205','224']:
        rows = [r for r in clean if r['suite']=='cross' and r['T']==T and r['C']==C]
        if rows:
            cross_agg.setdefault(T, {})[C] = {
                'cases': len(rows), 'patterns': sorted(set(r['pattern'] for r in rows)),
                'mode': sorted(set(r['mode'] for r in rows)),
                'max_ulp': max(int(r['max_ulp']) for r in rows),
                'diff_tokens': sum(int(r['diff_tokens']) for r in rows),
                'tokens': sum(int(r['tokens']) for r in rows),
                'order_changed': sum(int(r['assoc_order_changed_tokens']) for r in rows),
                'grouping_risk': sum(int(r['assoc_grouping_risk_tokens']) for r in rows),
                'status': 'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL',
                'cap_peak': max(int(r['cap_peak']) for r in rows),
                'm_recv': rows[0]['m_recv']}
out['cross_agg'] = cross_agg
out['replay'] = replay
out['negative'] = {'cases': len(neg), 'pass': sum(r['status']=='PASS' for r in neg), 'rows': neg}
out['assoc'] = assoc
out['a2a'] = a2a
out['layout_failed'] = [r for r in layout if r['ok'] != 'True']
out['layout_cases'] = len(layout)

with open(ROOT / 'coverage_summary.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('clean:', out['clean'])
print('tier:', json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ()} for k, v in tier.items()}, ensure_ascii=False))
print('cross summary:')
for T, row in cross_agg.items():
    print(' T'+T, ' '.join(f"C{C}:{v['status']}/{v['max_ulp']}ulp/{v['diff_tokens']}diff[{','.join(v['mode'])}]" for C, v in row.items()))
print('replay:', json.dumps(replay, ensure_ascii=False))
print('assoc:', json.dumps(assoc, ensure_ascii=False))
print('a2a:', [(r['T'], r['old_bytes_per_rank'], r['new_bytes_per_rank'], r['ratio_new_over_old']) for r in a2a])
print('layout failed:', out['layout_failed'])