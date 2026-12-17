#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, hashlib, json, os, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--old-shas', required=True)  # tn,t1,py
    ap.add_argument('--new-shas', required=True)
    ap.add_argument('--out-json', default='')
    a = ap.parse_args()
    old = dict(zip(('tn','t1','py'), a.old_shas.split(',')))
    new = dict(zip(('tn','t1','py'), a.new_shas.split(',')))
    arms = ('A1','B1','B2','A2')
    metas = {'A1': ('old', old), 'A2': ('old', old), 'B1': ('new', new), 'B2': ('new', new)}
    errs = []; mans = {}
    for arm in arms:
        p = os.path.join(a.root, arm, 'manifest.json')
        try: m = json.load(open(p, encoding='utf-8'))
        except Exception as e: errs.append('%s manifest %r' % (arm, e)); continue
        mans[arm] = m; mode, want = metas[arm]
        if m.get('mode') != mode: errs.append('%s mode' % arm)
        if m.get('verdict') != 'PASS': errs.append('%s verdict' % arm)
        if m.get('tn_hpp_sha') != want['tn']: errs.append('%s tn sha' % arm)
        if m.get('t1_hpp_sha') != want['t1']: errs.append('%s t1 sha' % arm)
        if m.get('py_sha') != want['py']: errs.append('%s py sha' % arm)
        if m.get('prod_dj_new') != []: errs.append('%s prod cache changed' % arm)
        for need in ('ub_tn_recv_meta.', 'ub_t1_gather_rows.', 'ub_t1_combine_pack.', 'ub_tn_combine_prep.'):
            if not any(e.startswith(need) for e in (m.get('cache_new_entries') or [])):
                errs.append('%s missing cache %s' % (arm, need))
    if errs:
        print('P1B_VALID_ONLY_PARITY verdict=FAIL errors=' + json.dumps(errs[:12], ensure_ascii=False))
        if a.out_json: json.dump(dict(verdict='FAIL', errors=errs), open(a.out_json, 'w'), indent=2)
        return 1
    cm = {arm: {c['name']: c for c in mans[arm]['cases']} for arm in arms}
    if not all(set(cm[arm]) == set(cm['A1']) for arm in arms):
        print('P1B_VALID_ONLY_PARITY verdict=FAIL case_names'); return 1
    outs = 0
    for name in sorted(cm['A1']):
        recs = [cm[arm][name] for arm in arms]
        if any(r['input_sha256'] != recs[0]['input_sha256'] for r in recs): errs.append(name + ' input sha')
        if any(r['params'] != recs[0]['params'] for r in recs): errs.append(name + ' params')
        flag = [r['recvmeta_invalid_perm_all_minus1'] for r in recs]
        if flag != [False, True, True, False]: errs.append('%s recvmeta invalid perm flag %r' % (name, flag))
        for k in sorted(recs[0]['files']):
            datas = []
            for arm, r in zip(arms, recs):
                b = open(os.path.join(a.root, arm, r['files'][k]), 'rb').read(); datas.append(b)
                if hashlib.sha256(b).hexdigest() != r['output_sha256'][k]: errs.append('%s/%s sha arm=%s' % (name, k, arm))
            outs += 1
            if any(x != datas[0] for x in datas[1:]): errs.append('%s/%s byte mismatch' % (name, k))
    verdict = 'PASS' if not errs else 'FAIL'
    print('P1B_VALID_ONLY_PARITY verdict=%s cases=%d outputs=%d arms=4 errors=%d' % (verdict, len(cm['A1']), outs, len(errs)))
    for e in errs[:20]: print('P1B_VALID_ONLY_PARITY_ERROR ' + e)
    if a.out_json: json.dump(dict(verdict=verdict, cases=len(cm['A1']), outputs=outs, errors=errs), open(a.out_json, 'w'), indent=2)
    return 0 if verdict == 'PASS' else 1

if __name__ == '__main__': sys.exit(main())
