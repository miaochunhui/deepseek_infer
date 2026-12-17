#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only selftest for W2 error_scan v2 device parity/benchmark package (no NPU/SSH)."""
import copy
import hashlib
import json
import os
import py_compile
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w2_error_scan_cases as C  # noqa: E402
import compare_w2_error_scan_parity as CMP  # noqa: E402
import w2_error_scan_profiler as P  # noqa: E402
import analyze_w2_error_scan_model_trace as MA  # noqa: E402
import compare_w2_error_scan_model_bench as MC  # noqa: E402
import w2_error_scan_abba_decider as DEC  # noqa: E402
import w2_error_scan_device_runner as RUN  # noqa: E402

CHECKS = []


def check(name, cond, detail=''):
    CHECKS.append((name, bool(cond), detail))
    print('HOST_CHECK name=%s ok=%s %s' % (name, bool(cond), detail))


def sha_file(p):
    return C.sha256_file(p)


def read_text(p):
    with open(p, 'r', encoding='utf-8') as fh:
        return fh.read()


def test_matrix():
    cs = C.case_matrix()
    cov = C.matrix_coverage()
    check('matrix_cases_56', len(cs) == 56, 'got=%d' % len(cs))
    check('matrix_steps_68', cov['steps'] == 68, 'got=%d' % cov['steps'])
    check('matrix_outputs_136', cov['outputs'] == 136, 'got=%d' % cov['outputs'])
    check('coverage_no_errors', not C.coverage_errors(cov), str(C.coverage_errors(cov)))
    for t in (0, 1, 127, 128, 129, 2047, 2048, 2049, 5000):
        check('T_covered_%d' % t, t in cov['T_values'])
    for m in (0, 1, 17, 129, 2048, 2049, 4099):
        check('M_covered_%d' % m, m in cov['m_recv_values'])
    check('patterns_all', set(C.REQUIRED_PATTERNS).issubset(cov['patterns']))
    check('channel_token_only', cov['has_token_only'])
    check('channel_relay_only', cov['has_relay_only'])
    check('channel_route_only', cov['has_route_only'])
    check('zero_no_write_cases', len(cov['zero_no_write']) >= 4, str(cov['zero_no_write'][:6]))
    check('multistep_cases', len(cov['multistep']) == 3)
    check('negative_length_cases', len(cov['negative_length']) == 3)
    check('illegal_cases', len(cov['illegal_cases']) >= 3)
    check('negative_cases', cov['has_negative'])
    check('init_values_variety', len(cov['init_values']) >= 5 and any(v < 0 for v in cov['init_values']) and any(v > 1 << 30 for v in cov['init_values']))
    # oracle arithmetic spot checks
    c_tok = C.case_by_name('channel_token_only')
    o = C.oracle(c_tok)
    check('oracle_token_only', o['steps'][0]['token_count'] == 129 and o['steps'][0]['relay_count'] == 0 and o['steps'][0]['route_count'] == 0 and o['final'] == 129)
    c_zero = C.case_by_name('channel_none_zero')
    o = C.oracle(c_zero)
    check('oracle_zero_no_write', o['total_add'] == 0 and o['final'] == 123456789 and o['steps'][0]['zero_no_write'])
    c_ms = C.case_by_name('multistep_6')
    o = C.oracle(c_ms)
    check('oracle_multistep_monotonic', o['monotonic'] and all(o['trajectory'][i] >= o['trajectory'][i - 1] for i in range(1, len(o['trajectory']))))
    c_neg = C.case_by_name('neg_T')
    o = C.oracle(c_neg)
    check('oracle_neg_T_no_token_reads', o['steps'][0]['token_count'] == 0 and o['steps'][0]['relay_count'] == 0 and o['steps'][0]['route_count'] == 129)
    c_init = C.case_by_name('init_nonzero_zero_b')
    o = C.oracle(c_init)
    check('oracle_large_init_preserved', o['final'] == 1 << 40)
    # deterministic fixture
    a = C.make_step_arrays(c_ms, 3)
    b = C.make_step_arrays(c_ms, 3)
    check('fixture_deterministic', all(np.array_equal(x, y) for x, y in zip(a, b)))
    check('fixture_has_negative_illegal', any(np.any(x < 0) for x in a) and any(np.any((x != 0) & (x != 1)) for x in a))


def test_pins():
    p_patch = os.path.join(HERE, 'PATCH', 'w2-error-scan-opt.patch')
    check('patch_copy_exists', os.path.isfile(p_patch))
    check('patch_sha_matches', sha_file(p_patch) == C.CANDIDATE['patch_sha'], sha_file(p_patch))
    for rel, key in (('reference/ub_ep.py', 'py_sha'), ('reference/ub_ep_direct.hpp', 'direct_sha'), ('reference/ub_ep_probe.hpp', 'probe_sha')):
        p = os.path.join(HERE, rel)
        check('ref_present_' + key, os.path.isfile(p) and sha_file(p) == C.CANDIDATE[key], sha_file(p) if os.path.isfile(p) else 'missing')
    check('driver_pin', sha_file(os.path.join(HERE, 'w2_error_scan_trace_driver.py')) == '3abf2a6f33aea56f8dbd33aaaa622f81f75425cedb732be07e3929232712a648')
    check('base_direct_differs_candidate', C.PIN_BASE['direct'] != C.CANDIDATE['direct_sha'])
    check('base_probe_differs_candidate', C.PIN_BASE['probe_base'] != C.CANDIDATE['probe_sha'])
    check('base_py_differs_candidate', C.PIN_BASE['py'] != C.CANDIDATE['py_sha'])


def test_context_init():
    src = read_text(os.path.join(HERE, 'w2_error_scan_device_runner.py'))
    i_def = src.index('def init_npu_context')
    i_call = src.index('context = init_npu_context(torch, torch_npu)')
    i_c = src.index('from deep_ep import _C')
    i_pre = src.index('prewarm_fn()')
    check('context_init_defined', i_def < i_call)
    check('context_init_before_C_import', i_call < i_c)
    check('context_init_before_prewarm', i_call < i_pre)
    check('context_init_set_device_0', 'DEVICE_INDEX = 0' in src and 'torch.npu.set_device(DEVICE_INDEX)' in src)
    class FakeNPU:
        def __init__(self): self.calls = []; self.cur = -1
        def set_device(self, idx): self.calls.append(('set_device', idx)); self.cur = idx
        def current_device(self): return self.cur
    class FakeTorch:
        def __init__(self): self.npu = FakeNPU()
    for env in (0, 1):
        ft = FakeTorch()
        out = RUN.init_npu_context(ft, object())
        check('context_init_arm_env%d' % env,
              out.get('device') == 0 and out.get('ok') is True and out.get('current_device') == 0
              and ft.npu.calls == [('set_device', 0)], str(out) + str(ft.npu.calls))


def make_arm(root, env):
    cases_dir = os.path.join(root, 'cases')
    os.makedirs(cases_dir, exist_ok=True)
    entries = []
    for case in C.case_matrix():
        oracle = C.oracle(case)
        odir = os.path.join(cases_dir, case['name'])
        os.makedirs(odir, exist_ok=True)
        steps = []
        prev = int(case['init'])
        for si, ost in enumerate(oracle['steps']):
            val = int(ost['expected'])
            bc = struct.pack('<q', val)
            area = np.array([1234567890123456789, -1234567890123456789, val, -1234567890123456789, 1234567890123456789, -1234567890123456789], dtype='<i8').tobytes()
            with open(os.path.join(odir, 'step_%02d_bad_combine.bin' % si), 'wb') as fh:
                fh.write(bc)
            with open(os.path.join(odir, 'step_%02d_bc_area.bin' % si), 'wb') as fh:
                fh.write(area)
            steps.append(dict(step=si, expected=val, expected_add=ost['add'], actual=val,
                              oracle_ok=True, monotonic_ok=bool(val >= prev),
                              zero_no_write=bool(ost['zero_no_write'] and val == ost['expected']),
                              canaries_ok=True, inputs_unchanged=True,
                              token_sha256=ost['token_sha256'], relay_sha256=ost['relay_sha256'],
                              route_sha256=ost['route_sha256'],
                              bad_combine_sha256=C.sha256_bytes(bc),
                              bc_area_sha256=C.sha256_bytes(area),
                              files=['step_%02d_bad_combine.bin' % si, 'step_%02d_bc_area.bin' % si]))
            prev = val
        entries.append(dict(name=case['name'], cls=case['cls'], tags=list(case['tags']),
                            T=int(case['T']), m_recv=int(case['m_recv']), init=int(case['init']),
                            case_ok=True, steps=steps, trajectory=[s['actual'] for s in steps],
                            expected_trajectory=oracle['trajectory']))
    old = env == 0
    geoms = []
    for gname, old_us, new_us in (('model_T32_M896', 100.0, 25.0), ('chunk_T2049_M2049', 180.0, 40.0), ('large_T5000_M4099', 250.0, 55.0)):
        geoms.append(dict(name=gname, T=32, m_recv=896,
                          wall_sync_batch=dict(us_median=(old_us if old else new_us) + 10.0, parity_ok=True),
                          profiled=dict(count=100, median_us=(old_us if old else new_us), min_us=1.0, max_us=999.0,
                                        parity_ok=True, profiler_config='level1_aicnone_text')))
    runner = dict(schema='w2-error-scan-device-runner-v1', label='E%d' % env, env=env,
                  fork='/tmp/fake-fork', pins=dict(c_so='c' * 64, probe=C.CANDIDATE['probe_sha']),
                  selected_api='ub_direct_error_scan' if old else 'ub_direct_error_scan_v2',
                  expected_kernel='ub_direct_error_scan_kernel' if old else 'ub_direct_error_scan_v2_kernel',
                  entries=entries, counts=dict(root_cases=56, steps=68, outputs=136), failures=[], verdict='PASS',
                  bench=dict(ok=True, errors=[], env=env, geometries=geoms))
    with open(os.path.join(root, 'runner.json'), 'w', encoding='utf-8') as fh:
        json.dump(runner, fh, indent=2)


def load_runner(root):
    return json.load(open(os.path.join(root, 'runner.json'), 'r', encoding='utf-8'))


def store_runner(root, obj):
    with open(os.path.join(root, 'runner.json'), 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2)


def test_comparator(tmp):
    base0 = os.path.join(tmp, 'base0')
    base1 = os.path.join(tmp, 'base1')
    make_arm(base0, 0)
    make_arm(base1, 1)
    res = CMP.compare(base0, base1)
    check('compare_positive', res['verdict'] == 'PASS' and res['byte_diff'] == 0 and res['oracle_diff'] == 0, str(res['errors'][:3]))
    check('compare_positive_bench', res['bench_gate'] == 'PASS')

    def mutated(name, fn):
        d0, d1 = os.path.join(tmp, name + '_0'), os.path.join(tmp, name + '_1')
        shutil.copytree(base0, d0); shutil.copytree(base1, d1)
        fn(d0, d1)
        return CMP.compare(d0, d1)

    def flip_byte(d0, d1):
        p = os.path.join(d1, 'cases', 'bnd_T_1', 'step_00_bad_combine.bin')
        with open(p, 'r+b') as fh:
            b = bytearray(fh.read()); b[0] ^= 1; fh.seek(0); fh.write(b)
    check('compare_neg_byte_diff', mutated('byte', flip_byte)['verdict'] == 'FAIL')

    def bad_expected(d0, d1):
        o = load_runner(d1); o['entries'][0]['steps'][0]['expected'] += 1; store_runner(d1, o)
    check('compare_neg_expected', mutated('expected', bad_expected)['verdict'] == 'FAIL')

    def missing_case(d0, d1):
        o = load_runner(d1); o['entries'] = o['entries'][:-1]; store_runner(d1, o)
    check('compare_neg_missing_case', mutated('missing', missing_case)['verdict'] == 'FAIL')

    def slow_bench(d0, d1):
        o = load_runner(d1); o['bench']['geometries'][0]['profiled']['median_us'] = 999.0; store_runner(d1, o)
    check('compare_neg_bench_regression', mutated('bench', slow_bench)['verdict'] == 'FAIL')

    def wrong_api(d0, d1):
        o = load_runner(d1); o['selected_api'] = 'ub_direct_error_scan'; store_runner(d1, o)
    check('compare_neg_env_arm', mutated('api', wrong_api)['verdict'] == 'FAIL')

    def no_profiled(d0, d1):
        o = load_runner(d1); o['bench']['geometries'][1]['profiled'] = None; store_runner(d1, o)
    check('compare_neg_missing_profiled', mutated('noprof', no_profiled)['verdict'] == 'FAIL')

    def bad_canary(d0, d1):
        o = load_runner(d1); o['entries'][1]['steps'][0]['canaries_ok'] = False; store_runner(d1, o)
    check('compare_neg_canary', mutated('canary', bad_canary)['verdict'] == 'FAIL')

    def wrong_env(d0, d1):
        o = load_runner(d1); o['env'] = 0; store_runner(d1, o)
    check('compare_neg_env_field', mutated('env', wrong_env)['verdict'] == 'FAIL')

    def zero_count(d0, d1):
        o = load_runner(d1); o['counts']['steps'] = 67; store_runner(d1, o)
    check('compare_neg_counts', mutated('counts', zero_count)['verdict'] == 'FAIL')


def test_profiler(tmp):
    prof = os.path.join(tmp, 'prof')
    os.makedirs(prof)
    csv_path = os.path.join(prof, 'kernel_details.csv')
    lines = ['Name,Start Time(us),Duration(us),Stream ID']
    for i in range(5):
        lines.append('ub_direct_error_scan_kernel,%.1f,%.3f,25' % (i * 10.0, 30.0 + i))
        lines.append('ub_direct_error_scan_v2_kernel,%.1f,%.3f,25' % (i * 10.0 + 1, 5.0 + i))
    open(csv_path, 'w').write('\n'.join(lines) + '\n')
    rows = P.parse_kernel_details(csv_path)
    check('profiler_rows', len(rows) == 10, str(len(rows)))
    old = P.find_kernel_rows(rows, 'ub_direct_error_scan_kernel')
    new = P.find_kernel_rows(rows, 'ub_direct_error_scan_v2_kernel')
    check('profiler_old_count', len(old) == 5)
    check('profiler_v2_count', len(new) == 5)
    check('profiler_no_cross_match', all('_v2_' not in r['name'] for r in old) and all(r['name'] == 'ub_direct_error_scan_v2_kernel' for r in new))
    st = P.summarize_profile_dir(prof, 'ub_direct_error_scan_v2_kernel', expected_count=5)
    check('profiler_stats_median', abs(st['median_us'] - 7.0) < 1e-9 and st['count'] == 5, str(st['median_us']))
    try:
        P.summarize_profile_dir(prof, 'ub_direct_error_scan_v2_kernel', expected_count=4)
        ok = False
    except ValueError:
        ok = True
    check('profiler_wrong_count_raises', ok)
    check('profiler_wrong_kernel_zero', P.summarize_profile_dir(prof, 'ub_nope_kernel')['count'] == 0)


def make_trace(root, arm):
    kernel = 'ub_direct_error_scan_kernel' if arm == 'old' else 'ub_direct_error_scan_v2_kernel'
    os.makedirs(root, exist_ok=True)
    json.dump(dict(n=32, active_steps=2), open(os.path.join(root, 'run_intent.json'), 'w'))
    ranks = {}
    for r in range(8):
        raw = os.path.join(root, 'raw', 'r%d' % r); os.makedirs(raw, exist_ok=True)
        rows = ['Name,Start Time(us),Duration(us),Stream ID']
        for step in range(2):
            for layer in range(40):
                astart = step * 61702.0 + layer * 1542.55
                rows.append('ub_tn_combine_final_direct_kernel,%.2f,40.000,25' % astart)
                dur = 77.8875 if arm == 'old' else 4.0
                rows.append('%s,%.2f,%.5f,25' % (kernel, astart + 100.0, dur))
        p = os.path.join(raw, 'kernel_details.csv')
        open(p, 'w').write('\n'.join(rows) + '\n')
        ranks[str(r)] = dict(status='ok', kernel_details_sha256=sha_file(p))
        st = os.path.join(root, 'status'); os.makedirs(st, exist_ok=True)
        json.dump(dict(status='ok', step_markers=[dict(wall_ms=62.0), dict(wall_ms=62.2)]), open(os.path.join(st, 'r%d.json' % r), 'w'))
    json.dump(dict(capture_ok=True, n=32, layers_per_step=40, ranks=ranks), open(os.path.join(root, 'capture_manifest.json'), 'w'))


def test_model(tmp):
    old_dir = os.path.join(tmp, 'mold'); new_dir = os.path.join(tmp, 'mnew')
    make_trace(old_dir, 'old'); make_trace(new_dir, 'v2')
    a_old = MA.analyze_run(old_dir, 'old')
    a_new = MA.analyze_run(new_dir, 'v2')
    check('model_old_ok', a_old['ok'], str(a_old['errors'][:2]))
    check('model_new_ok', a_new['ok'], str(a_new['errors'][:2]))
    check('model_old_ms_3_1155', abs(a_old['metrics']['error_scan_ms_per_step']['median'] - 3.1155) < 1e-6, str(a_old['metrics']['error_scan_ms_per_step']))
    check('model_v2_ms_0_16', abs(a_new['metrics']['error_scan_ms_per_step']['median'] - 0.16) < 1e-6, str(a_new['metrics']['error_scan_ms_per_step']))
    check('model_cycle_61_702', abs(a_old['metrics']['step_cycle_ms']['median'] - 61.702) < 1e-4, str(a_old['metrics']['step_cycle_ms']))
    check('model_old_final_1_6', abs(a_old['metrics']['final_direct_ms_per_step']['median'] - 1.6) < 1e-6)
    check('model_cross_arm_fails', not MA.analyze_run(old_dir, 'v2')['ok'])
    bad = os.path.join(tmp, 'mbad'); shutil.copytree(new_dir, bad)
    p = os.path.join(bad, 'raw', 'r0', 'kernel_details.csv')
    rows = open(p).read().splitlines()
    rows = [x for x in rows if not x.startswith('ub_direct_error_scan_v2_kernel')] + ['ub_direct_error_scan_v2_kernel,1.0,2.0,25']
    open(p, 'w').write('\n'.join(rows) + '\n')
    check('model_wrong_count_fails', not MA.analyze_run(bad, 'v2')['ok'])
    legacy = os.path.join(tmp, 'mlegacy'); shutil.copytree(new_dir, legacy)
    p = os.path.join(legacy, 'raw', 'r0', 'kernel_details.csv')
    open(p, 'a').write('ub_tn_combine_final_kernel,1.0,2.0,25\n')
    check('model_legacy_kernel_fails', not MA.analyze_run(legacy, 'v2')['ok'])
    cmp1 = MC.compare(a_old, a_new)
    check('model_compare_pass', cmp1['verdict'] == 'PASS' and cmp1['gate'] == 'PASS', str(cmp1['errors']))
    a_bad = copy.deepcopy(a_new); a_bad['metrics']['error_scan_ms_per_step']['median'] = 4.0
    check('model_compare_regression_fail', MC.compare(a_old, a_bad)['verdict'] == 'FAIL')
    a_ok_bad = copy.deepcopy(a_new); a_ok_bad['ok'] = False
    check('model_compare_not_ok_fail', MC.compare(a_old, a_ok_bad)['verdict'] == 'FAIL')


def test_decider(tmp):
    root = os.path.join(tmp, 'abba')
    for arm, env, vals in (('A1', 0, [100.0, 100.1, 99.9]), ('B1', 1, [98.0, 98.1, 97.9]),
                           ('B2', 1, [98.1, 98.0, 98.05]), ('A2', 0, [100.05, 100.0, 100.1])):
        os.makedirs(os.path.join(root, arm), exist_ok=True)
        recs = [dict(decode_step_ms=v, gate5_pass=True, cap_pass=8, parity_pass=True, env=env) for v in vals]
        json.dump(recs, open(os.path.join(root, arm, 'repeats.json'), 'w'))
    out, errs = DEC.decide(root)
    check('decider_benefit', not errs and out['verdict'] == 'BENEFIT', str(errs) + str(out.get('verdict')))
    def set_vals(arm, env, vals):
        recs = [dict(decode_step_ms=v, gate5_pass=True, cap_pass=8, parity_pass=True, env=env) for v in vals]
        json.dump(recs, open(os.path.join(root, arm, 'repeats.json'), 'w'))
    set_vals('B1', 1, [99.5, 99.6, 99.4]); set_vals('B2', 1, [99.5, 99.4, 99.6])
    out, errs = DEC.decide(root)
    check('decider_no_benefit', not errs and out['verdict'] == 'NO_BENEFIT', str(out.get('verdict')))
    set_vals('B1', 1, [101.0, 101.1, 100.9]); set_vals('B2', 1, [98.0, 98.1, 97.9])
    out, errs = DEC.decide(root)
    check('decider_hard_fail', not errs and out['verdict'] == 'HARD_FAIL', str(out.get('verdict')))
    set_vals('A1', 0, [100.0, 100.0]); 
    out, errs = DEC.decide(root)
    check('decider_bad_repeats', bool(errs) and out['verdict'] == 'HARD_FAIL')


def test_static():
    py_files = ['w2_error_scan_cases.py', 'w2_error_scan_profiler.py', 'w2_error_scan_device_runner.py',
                'compare_w2_error_scan_parity.py', 'analyze_w2_error_scan_model_trace.py',
                'compare_w2_error_scan_model_bench.py', 'w2_error_scan_abba_decider.py',
                'w2_error_scan_trace_driver.py', 'selftest_w2_error_scan_package.py']
    for f in py_files:
        py_compile.compile(os.path.join(HERE, f), doraise=True)
    check('py_compile_all', True)
    shs = ['build_w2_error_scan_isolated.sh', 'run_w2_error_scan_device_window.sh', 'npu_w2_error_scan_abba_n32_prereg.sh']
    for s in shs:
        r = subprocess.run(['bash', '-n', os.path.join(HERE, s)], capture_output=True, text=True)
        check('bash_n_' + s, r.returncode == 0, r.stderr[-200:])
    r = subprocess.run([sys.executable, os.path.join(HERE, 'w2_error_scan_device_runner.py'), '--check-only'], capture_output=True, text=True)
    check('runner_check_only', r.returncode == 0 and 'W2_ERROR_SCAN_RUNNER_CHECK_ONLY verdict=PASS' in r.stdout, r.stdout + r.stderr)
    win = read_text(os.path.join(HERE, 'run_w2_error_scan_device_window.sh'))
    for tok in ('flock -n', 'window.lock', 'trap on_exit EXIT', "trap 'on_signal INT 130' INT",
                'systemctl stop ub950-api.service', 'PREFLIGHT_ONLY" = 1', 'restore', 'prod_cache_before',
                'CACHE_ISOLATION', 'RESTORE_DONE', 'UB950_EP_ERROR_SCAN_V2', 'MODEL_BENCH', 'model_bench',
                'W2_ERROR_SCAN_DEVICE_WINDOW verdict='):
        check('window_has_' + re.sub(r'\W+', '_', tok)[:44], tok in win)
    check('window_preflight_before_stop', win.index('PREFLIGHT_ONLY" = 1') < win.index('systemctl stop ub950-api.service'))
    check('window_restore_before_pass', win.index('\nrestore\n') < win.index('W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS'))
    check('window_no_placeholders', '__EXPECT_' not in win)
    for f, keys in (('w2_error_scan_device_runner.py', ['torch_npu.profiler', 'kernel_details.csv', 'bench_it', 'canaries_ok', 'monotonic_ok', 'selected_api', 'W2_ERROR_SCAN_CONTEXT_INIT', 'init_npu_context']),
                    ('run_w2_error_scan_device_window.sh', ['TRACE_DRIVER', 'profiler', 'MODEL_TIMEOUT', 'env_check_ok.txt', 'analysis.json', 'model_bench_compare.json', 'ARM_CONTEXT_INIT_MISSING']),
                    ('build_w2_error_scan_isolated.sh', ['OVERLAY_DIR', 'setup.py build_ext', '_C.baseline.so', 'strings', 'c_so_sha256', 'probe_sha256', 'direct_sha256', 'py_sha256']),
                    ('npu_w2_error_scan_abba_n32_prereg.sh', ['ALLOW_TEMPLATE_EXEC', 'W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS ', 'UB950_EP_ERROR_SCAN_V2', 'REPEATS']),
                    ('PREREG_GATE5_ABBA.md', ['driftA', 'floor_ms', 'pair1', 'W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS'])):
        txt = read_text(os.path.join(HERE, f))
        for k in keys:
            check('static_%s_%s' % (f.split('.')[0][:18], re.sub(r'\W+', '_', k)[:26]), k in txt)
    # hashes embedded in window match actual script files
    for var, fname in (('EXPECT_RUNNER_SHA', 'w2_error_scan_device_runner.py'), ('EXPECT_CASES_SHA', 'w2_error_scan_cases.py'),
                       ('EXPECT_PROFILER_SHA', 'w2_error_scan_profiler.py'), ('EXPECT_COMPARE_SHA', 'compare_w2_error_scan_parity.py'),
                       ('EXPECT_MODEL_ANALYZER_SHA', 'analyze_w2_error_scan_model_trace.py'),
                       ('EXPECT_MODEL_COMPARE_SHA', 'compare_w2_error_scan_model_bench.py')):
        m = re.search(r'^%s="(?:\$\{%s:-)?([0-9a-f]{64})\}?"' % (var, var), win, re.M)
        check('pin_%s' % var, bool(m) and m.group(1) == sha_file(os.path.join(HERE, fname)), m.group(1) if m else 'missing')


def test_report():
    for f in ('REPORT.md', 'README.md'):
        check('report_exists_' + f, os.path.isfile(os.path.join(HERE, f)))
    rp = read_text(os.path.join(HERE, 'REPORT.md')) if os.path.isfile(os.path.join(HERE, 'REPORT.md')) else ''
    for tok in ('build_w2_error_scan_isolated.sh', 'run_w2_error_scan_device_window.sh',
                'w2_error_scan_device_runner.py', 'compare_w2_error_scan_parity.py',
                'analyze_w2_error_scan_model_trace.py', 'compare_w2_error_scan_model_bench.py',
                'PREREG_GATE5_ABBA.md', 'window.lock', 'trap', 'prod cache', 'profiler',
                'kernel_details.csv', '56', '68', 'NPU_RUN=NO'):
        check('report_has_' + re.sub(r'\W+', '_', tok)[:40], tok in rp)


def main():
    test_matrix()
    test_pins()
    test_context_init()
    with tempfile.TemporaryDirectory(prefix='w2errscan-selftest-') as tmp:
        test_comparator(tmp)
        test_profiler(tmp)
        test_model(tmp)
        test_decider(tmp)
    test_static()
    test_report()
    failed = [c for c in CHECKS if not c[1]]
    print('SELFTEST_W2_ERROR_SCAN_PACKAGE verdict=%s checks=%d failed=%d' % ('PASS' if not failed else 'FAIL', len(CHECKS), len(failed)))
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
