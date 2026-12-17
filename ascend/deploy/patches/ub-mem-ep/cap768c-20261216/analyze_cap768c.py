#!/usr/bin/env python3
"""Summarize cap768 validation/ABBA arm JSONs + log CAP gate counts."""
import argparse, json, pathlib, statistics, re, sys

def load_arm(d, label):
    jp = d / label / 'perf_n32.json'
    lp = d / label / 'perf_n32.log'
    if not jp.exists() and (d / (label + '_perf_n32.json')).exists():
        jp = d / (label + '_perf_n32.json')
        lp = d / (label + '_perf_n32.log')
    out = {'label': label}
    if jp.exists():
        j = json.loads(jp.read_text())
        row = j['ladder'][0]
        out['decode_step_ms'] = row['decode_step_ms']
        out['tok_s_whole_node'] = row['decode_tok_s_whole_node']
        out['tok_s_user'] = row['decode_tok_s_user']
        out['prefill_tok_s'] = row['prefill_tok_s']
        out['samples'] = row['samples']['decode_walls_median_ms']
        out['cap_verdict_json'] = (j.get('capacity_gate') or {}).get('verdict')
    if lp.exists():
        text = lp.read_text(errors='replace')
        caps = re.findall(r'^CAP_GATE_FINAL rank=(\d+) verdict=(\w+)', text, re.M)
        out['cap_ranks'] = len(caps)
        out['cap_pass'] = sum(1 for _, v in caps if v == 'PASS')
        out['cap_fail'] = sum(1 for _, v in caps if v == 'FAIL')
        out['metrics_fail'] = len(re.findall(r'^METRICS_RESULT verdict=FAIL', text, re.M))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', help='local evidence directory with arm subdirs')
    ap.add_argument('--arms', default='A1,B1,B2,A2', help='comma labels')
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    rows = {a: load_arm(d, a) for a in arms}
    for a in arms:
        print(json.dumps(rows[a], ensure_ascii=False))
    if all('decode_step_ms' in rows[a] for a in arms):
        if arms == ['A1', 'B1', 'B2', 'A2']:
            A = [rows['A1']['decode_step_ms'], rows['A2']['decode_step_ms']]
            B = [rows['B1']['decode_step_ms'], rows['B2']['decode_step_ms']]
            am, bm = statistics.mean(A), statistics.mean(B)
            delta = bm - am
            print('ABBA A_mean_ms=%.5f B_mean_ms=%.5f delta_ms=%.5f delta_step_pct=%.4f tok_s_A=%.3f tok_s_B=%.3f delta_tok_pct=%.4f drift_A=%.4f drift_B=%.4f' % (
                am, bm, delta, 100.0 * delta / am, 32000.0 / am, 32000.0 / bm, 100.0 * (am - bm) / bm,
                abs(A[0] - A[1]), abs(B[0] - B[1])))
        elif len(arms) == 2:
            am, bm = rows[arms[0]]['decode_step_ms'], rows[arms[1]]['decode_step_ms']
            print('SCREEN %s=%.4f %s=%.4f delta=%.4fms (%.3f%% step) tok %.2f->%.2f (+%.3f%%)' % (
                arms[0], am, arms[1], bm, bm - am, 100.0 * (bm - am) / am,
                32000.0 / am, 32000.0 / bm, 100.0 * (am - bm) / bm))
    ok = all(r.get('cap_ranks') == 8 and r.get('cap_pass') == 8 and r.get('cap_fail') == 0 and r.get('metrics_fail') == 0 and r.get('cap_verdict_json', 'PASS') == 'PASS' for r in rows.values())
    print('ARMS_CAP_GATE_ALL_PASS', ok)

if __name__ == '__main__':
    main()
