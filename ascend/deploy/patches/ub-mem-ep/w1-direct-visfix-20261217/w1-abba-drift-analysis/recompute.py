#!/usr/bin/env python3
"""Recompute W1 N=32 ABBA drift/attribution numbers from the frozen window evidence."""
import json, statistics as st, itertools, random
from pathlib import Path

BASE = Path(__file__).resolve().parent
EV = BASE / 'evidence'
ARMS = ['A1', 'B1', 'B2', 'A2']

def load_arm(arm):
    d = json.load(open(EV / arm / 'perf_n32.json', encoding='utf-8'))
    lad = [x for x in d['ladder'] if x['N'] == 32][0]
    s = lad['samples']
    reps = s['decode_walls_all_ms']
    repmed = s['decode_walls_median_ms']
    return {
        'mode': d['mode'],
        'generated_at': d.get('generated_at'),
        'updated_at': d.get('updated_at'),
        'decode_step_ms': lad['decode_step_ms'],
        'decode_tok_s_user': lad['decode_tok_s_user'],
        'decode_tok_s_whole_node': lad['decode_tok_s_whole_node'],
        'prefill_tok_s': lad['prefill_tok_s'],
        'ttft_ms_direct': lad['ttft_ms_direct'],
        'prefill_short_ms': s['prefill_short_ms'],
        'prefill_long_ms': s['prefill_long_ms'],
        'decode_walls_median_ms': repmed,
        'decode_walls_reps_ms': reps,
        'decode_steps_per_rep': s['decode_steps_per_rep'],
        'repeat_means_ms': [round(st.mean(r), 6) for r in reps],
        'per_step_median_ms': [round(st.median([r[i] for r in reps]), 6) for i in range(16)],
        'repeat_range_ms': round(max(repmed) - min(repmed), 6),
        'repeat_range_pct_of_min': round((max(repmed) - min(repmed)) / min(repmed) * 100, 4),
        'repeat_sd_ms': round(st.stdev(repmed), 6),
        'capacity_gate': d['capacity_gate']['verdict'],
    }

def parse_log(arm):
    txt = (EV / arm / 'perf_n32.log').read_text(encoding='utf-8', errors='replace')
    row = next((ln for ln in txt.splitlines() if ln.startswith('METRICS_ROW ')), None)
    return {
        'metrics_row': row,
        'metrics_result_pass_count': txt.count('METRICS_RESULT verdict=PASS'),
        'cap_gate_final_pass_count': txt.count('CAP_GATE_FINAL') - txt.count('CAP_GATE_FINAL rank=') + sum(1 for ln in txt.splitlines() if ln.startswith('CAP_GATE_FINAL') and 'verdict=PASS' in ln),
    }

def parse_window():
    txt = (EV / 'window.log').read_text(encoding='utf-8', errors='replace')
    out = {'perf_lines': [], 'cache_new': {}, 'cap_counts': {}, 'arm_verdict': [], 'restore': None, 'cache_iso': None}
    for ln in txt.splitlines():
        if '_PERF 2026' in ln or 'PERF_RC' in ln:
            out['perf_lines'].append(ln)
        if ln.startswith('ARM_CACHE_NEW'):
            parts = dict(p.split('=', 1) for p in ln.split()[1:] if '=' in p)
            out['cache_new'][parts['label']] = int(parts['delta'])
        if ln.startswith('CAP_COUNTS'):
            parts = dict(p.split('=', 1) for p in ln.split()[1:] if '=' in p)
            out['cap_counts'][parts['label']] = parts['pass'] + '/' + parts['all']
        if ln.startswith('ARM_VERDICT'):
            out['arm_verdict'].append(ln)
        if ln.startswith('RESTORE_DONE'):
            out['restore'] = ln
        if ln.startswith('CACHE_ISOLATION'):
            out['cache_iso'] = ln
    return out

def perm_test_mean(x, y):
    vals = list(x) + list(y)
    n = len(x)
    obs = abs(st.mean(x) - st.mean(y))
    ge = 0
    tot = 0
    for idx in itertools.combinations(range(len(vals)), n):
        a = [vals[i] for i in idx]
        b = [vals[i] for i in range(len(vals)) if i not in idx]
        tot += 1
        if abs(st.mean(a) - st.mean(b)) >= obs - 1e-12:
            ge += 1
    return {'obs_abs_mean_diff_ms': round(obs, 6), 'p_two_sided_exact': round(ge / tot, 4), 'assignments': tot}

def bootstrap_drift(x, y, n_boot=20000, seed=11):
    random.seed(seed)
    vals = []
    for _ in range(n_boot):
        bx = st.median(random.choices(x, k=3))
        by = st.median(random.choices(y, k=3))
        vals.append(abs(bx - by) / min(bx, by) * 100)
    vals.sort()
    return {
        'p2.5': round(vals[int(0.025 * n_boot)], 4),
        'p50': round(vals[int(0.5 * n_boot)], 4),
        'p97.5': round(vals[int(0.975 * n_boot)], 4),
        'prob_gt_0.5pct': round(sum(v > 0.5 for v in vals) / n_boot, 4),
        'note': 'diagnostic only: resample the 3 repeat medians with replacement within each arm',
    }

def bootstrap_joint(D, n_boot=20000, seed=21):
    random.seed(seed)
    both_pass = 0
    sav = []
    for _ in range(n_boot):
        a1 = st.median(random.choices(D['A1']['decode_walls_median_ms'], k=3))
        a2 = st.median(random.choices(D['A2']['decode_walls_median_ms'], k=3))
        b1 = st.median(random.choices(D['B1']['decode_walls_median_ms'], k=3))
        b2 = st.median(random.choices(D['B2']['decode_walls_median_ms'], k=3))
        da = abs(a1 - a2) / min(a1, a2) * 100
        db = abs(b1 - b2) / min(b1, b2) * 100
        sav.append((a1 + a2) / 2 - (b1 + b2) / 2)
        if da <= 0.5 and db <= 0.5:
            both_pass += 1
    sav.sort()
    return {
        'prob_both_drifts_le_0.5pct': round(both_pass / n_boot, 4),
        'savings_ci95_ms': [round(sav[int(0.025 * n_boot)], 4), round(sav[int(0.975 * n_boot)], 4)],
        'savings_min_ms': round(min(sav), 4),
        'note': 'diagnostic only; independent resampling of 3 repeat medians per arm',
    }

def main():
    D = {a: load_arm(a) for a in ARMS}
    L = {a: parse_log(a) for a in ARMS}
    W = parse_window()
    dec = json.load(open(EV / 'decision.json', encoding='utf-8'))
    A1, A2, B1, B2 = (D[a]['decode_step_ms'] for a in ['A1', 'A2', 'B1', 'B2'])
    A_mean = (A1 + A2) / 2
    B_mean = (B1 + B2) / 2
    savings = A_mean - B_mean
    floor = max(0.5, 0.01 * A_mean)
    rep = {
        'window_id': dec['win_id'],
        'source_window_dir': dec['window_dir'],
        'original_verdict': dec['verdict'],
        'original_window_verdict': dec['window_verdict'],
        'exit_code': dec['exit_code'],
        'thresholds': dec['thresholds'],
        'arms': D,
        'log_checks': L,
        'window_log_checks': W,
        'computed': {
            'a_mean_ms': round(A_mean, 6),
            'b_mean_ms': round(B_mean, 6),
            'savings_ms': round(savings, 6),
            'savings_pct': round(savings / A_mean * 100, 4),
            'pair1_ms': round(A1 - B1, 6),
            'pair2_ms': round(A2 - B2, 6),
            'pair1_vs_pair2_diff_ms': round((A1 - B1) - (A2 - B2), 6),
            'driftA_pct': round(abs(A1 - A2) / min(A1, A2) * 100, 4),
            'driftB_pct': round(abs(B1 - B2) / min(B1, B2) * 100, 4),
            'floor_ms': round(floor, 6),
            'driftA_allowed_ms': round(0.005 * min(A1, A2), 6),
            'driftB_allowed_ms': round(0.005 * min(B1, B2), 6),
            'driftB_excess_ms': round(abs(B1 - B2) - 0.005 * min(B1, B2), 6),
            'savings_over_floor': round(savings / floor, 3),
            'savings_over_driftB_ms': round(savings / abs(B1 - B2), 3),
            'all_repeat_pair_diffs_ms': {
                a + '-' + b: [round(x - y, 6) for x, y in zip(D[a]['decode_walls_median_ms'], D[b]['decode_walls_median_ms'])]
                for a in ['A1', 'A2'] for b in ['B1', 'B2']
            },
            'min_repeat_pair_diff_ms': round(min(x - y for a in ['A1', 'A2'] for b in ['B1', 'B2'] for x, y in zip(D[a]['decode_walls_median_ms'], D[b]['decode_walls_median_ms'])), 6),
            'prefill_long_mean_ms': {a: round(st.mean(D[a]['prefill_long_ms']), 6) for a in ARMS},
            'prefill_short_mean_ms': {a: round(st.mean(D[a]['prefill_short_ms']), 6) for a in ARMS},
            'second_occurrence_minus_first_ms': {'A': round(A2 - A1, 6), 'B': round(B2 - B1, 6)},
            'second_occurrence_pct': {'A': round((A2 - A1) / A1 * 100, 4), 'B': round((B2 - B1) / B1 * 100, 4)},
            'permutation_repeat_medians': {'A1_vs_A2': perm_test_mean(D['A1']['decode_walls_median_ms'], D['A2']['decode_walls_median_ms']), 'B1_vs_B2': perm_test_mean(D['B1']['decode_walls_median_ms'], D['B2']['decode_walls_median_ms'])},
            'bootstrap_drift_diagnostic': {'A1_vs_A2': bootstrap_drift(D['A1']['decode_walls_median_ms'], D['A2']['decode_walls_median_ms'], seed=11), 'B1_vs_B2': bootstrap_drift(D['B1']['decode_walls_median_ms'], D['B2']['decode_walls_median_ms'], seed=12)},
            'bootstrap_joint_diagnostic': bootstrap_joint(D),
            'load_1m_samples_in_decision': dec.get('loads_1m'),
            'load_max_1m': dec.get('load_max_1m'),
            'load_status': dec.get('load_status'),
            'nproc': 256,
            'cache_new_files': W['cache_new'],
        },
    }
    out = BASE / 'recompute.json'
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote', out)
    print('computed:', json.dumps(rep['computed'], ensure_ascii=False)[:1200])

if __name__ == '__main__':
    main()