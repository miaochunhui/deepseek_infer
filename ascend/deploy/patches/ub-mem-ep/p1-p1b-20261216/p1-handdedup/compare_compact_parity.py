#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, hashlib, json, os, sys

def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--old-hpp', required=True); ap.add_argument('--new-hpp', required=True)
    ap.add_argument('--old-py', required=True); ap.add_argument('--new-py', required=True)
    ap.add_argument('--out-json', default='')
    a = ap.parse_args()
    arms = ('A1', 'B1', 'B2', 'A2')
    metas = {'A1': ('old', a.old_hpp, a.old_py), 'A2': ('old', a.old_hpp, a.old_py),
             'B1': ('new', a.new_hpp, a.new_py), 'B2': ('new', a.new_hpp, a.new_py)}
    mans = {}; errs = []
    for arm in arms:
        try: m = json.load(open(os.path.join(a.root, arm, 'manifest.json'), encoding='utf-8'))
        except Exception as e: errs.append('%s manifest: %r' % (arm, e)); continue
        mans[arm] = m
        mode, eh, ep = metas[arm]
        if m.get('mode') != mode: errs.append('%s mode %r != %s' % (arm, m.get('mode'), mode))
        if m.get('verdict') != 'PASS': errs.append('%s verdict %r' % (arm, m.get('verdict')))
        if m.get('hpp_sha') != eh: errs.append('%s hpp mismatch' % arm)
        if m.get('py_sha') != ep: errs.append('%s py mismatch' % arm)
        if m.get('prod_dj_new') != []: errs.append('%s prod cache changed' % arm)
        if not any(e.startswith('ub_tn_dispatch_prep.') for e in (m.get('cache_new_entries') or [])):
            errs.append('%s missing prep cache entry' % arm)
    if errs:
        print('P1_COMPACT_HAND_PARITY verdict=FAIL errors=%s' % json.dumps(errs[:12], ensure_ascii=False))
        if a.out_json: json.dump(dict(verdict='FAIL', errors=errs), open(a.out_json, 'w'), indent=2)
        return 1
    cm = {arm: {c['name']: c for c in mans[arm]['cases']} for arm in arms}
    if not all(set(cm[arm]) == set(cm['A1']) for arm in arms):
        print('P1_COMPACT_HAND_PARITY verdict=FAIL case_names_differ'); return 1
    outs = 0
    for name in sorted(cm['A1']):
        recs = [cm[arm][name] for arm in arms]
        if any(r['input_sha256'] != recs[0]['input_sha256'] for r in recs):
            errs.append('%s input_sha differ' % name)
        if any(r['params'] != recs[0]['params'] for r in recs):
            errs.append('%s params differ' % name)
        for k in sorted(recs[0]['files']):
            datas = []
            for arm, r in zip(arms, recs):
                p = os.path.join(a.root, arm, r['files'][k])
                b = open(p, 'rb').read(); datas.append(b)
                if hashlib.sha256(b).hexdigest() != r['output_sha256'][k]:
                    errs.append('%s/%s sha mismatch arm=%s' % (name, k, arm))
            outs += 1
            if any(x != datas[0] for x in datas[1:]):
                errs.append('%s/%s byte mismatch' % (name, k))
    verdict = 'PASS' if not errs else 'FAIL'
    print('P1_COMPACT_HAND_PARITY verdict=%s cases=%d outputs=%d arms=4 errors=%d' % (verdict, len(cm['A1']), outs, len(errs)))
    for e in errs[:20]: print('P1_COMPACT_HAND_PARITY_ERROR ' + e)
    if a.out_json: json.dump(dict(verdict=verdict, cases=len(cm['A1']), outputs=outs, errors=errs), open(a.out_json, 'w'), indent=2)
    return 0 if verdict == 'PASS' else 1

if __name__ == '__main__':
    sys.exit(main())
