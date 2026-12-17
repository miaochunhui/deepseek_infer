#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only selftest for the W2-2 combine_final persistent parity/microbench package."""
import copy
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w22_device_cases as C  # noqa: E402
import compare_w22_parity as CMP  # noqa: E402
import gate5_abba_decider as DEC  # noqa: E402

CHECKS = []


def check(name, cond, detail=''):
    CHECKS.append((name, bool(cond), detail))
    print('HOST_CHECK name=%s ok=%s %s' % (name, bool(cond), detail))


def sha_file(p):
    return C.sha256_file(p)


def test_cases():
    cs = C.case_matrix()
    counts = C.matrix_counts()
    check('matrix_root_cases', len(cs) == 45, 'got=%d' % len(cs))
    check('matrix_output_entries', counts['output_entries'] == 53, 'got=%d' % counts['output_entries'])
    check('matrix_class_counts', counts == dict(root_cases=45, output_entries=53, parity=12, neg=25, graph=4, multistep=4),
          str(counts))
    Ts = sorted({c['T'] for c in cs})
    check('matrix_T_4_8_16_32', Ts == [4, 8, 16, 32], str(Ts))
    bios = sorted({c['bias_mode'] for c in cs})
    check('matrix_bias_0_1_2', bios == [0, 1, 2], str(bios))
    inj = {c['inject'] for c in cs}
    check('matrix_fault_injections', {'bad_seq', 'bad_rid', 'bad_kind', 'bad_flags', 'invalid_route', 'bad_status'}.issubset(inj),
          str(sorted(inj)))
    check('matrix_has_multistep', any(c['cls'] == 'multistep' and c['steps'] == 3 for c in cs))
    check('matrix_has_graph', sum(1 for c in cs if c['cls'] == 'graph') == 4)
    check('matrix_short_n', any(c['n'] < c['T'] * C.K for c in cs))
    check('gate_layer_us_45', C.LAYER_US_GATE == 45.0)
    check('gate_chunk_64', C.PARITY_CHUNK_BYTES == 64)
    check('target_band_info', C.TARGET_LAYER_US == (12.5, 30.0))


def test_pins():
    cand_dir = os.path.join(os.path.dirname(HERE), 'w2-2-combine-final-persistent')
    p_patch = os.path.join(HERE, 'PATCH', 'w2-2-combine-final-persistent.patch')
    check('patch_copy_exists', os.path.isfile(p_patch))
    check('patch_sha', sha_file(p_patch) == C.CANDIDATE['patch_sha'], sha_file(p_patch))
    p_probe = os.path.join(cand_dir, 'work-deepep-direct-visfix2', 'csrc', 'ub_ep_probe.hpp')
    p_header = os.path.join(cand_dir, 'work-deepep-direct-visfix2', 'deep_ep', 'include', 'deep_ep', 'impls', 'comm',
                            'ub_ep_combine_final_persistent.hpp')
    if os.path.isfile(p_probe):
        check('probe_sha_matches_candidate', sha_file(p_probe) == C.CANDIDATE['probe_sha'], sha_file(p_probe))
    else:
        check('probe_sha_matches_candidate', False, 'missing ' + p_probe)
    if os.path.isfile(p_header):
        check('header_sha_matches_candidate', sha_file(p_header) == C.CANDIDATE['header_sha'], sha_file(p_header))
    else:
        check('header_sha_matches_candidate', False, 'missing ' + p_header)
    for key, v in C.PIN_BASE.items():
        if not check('pin_format_' + key, isinstance(v, str) and len(v) == 64 and all(ch in '0123456789abcdef' for ch in v), v[:12]):
            break
    check('base_pins_distinct_probe', C.PIN_BASE['probe_base'] != C.CANDIDATE['probe_sha'])
    check('base_c_so_pin_expected', C.PIN_BASE['c_so_base'].startswith('df3b8490'))


def test_bf16_and_oracle():
    f = np.array([1.0, -0.0, np.inf, 0.0], dtype=np.float32)
    u = C.bf16_round(f)
    check('bf16_round_basic', u.tolist() == [0x3f80, 0x8000, 0x7f80, 0x0000], str(u.tolist()))
    tie = np.array([0x3f818000, 0x3f808000], dtype=np.uint32).view(np.float32)
    ut = C.bf16_round(tie)
    check('bf16_round_tie_to_even', ut.tolist() == [0x3f82, 0x3f80], str(ut.tolist()))
    back = C.bf16_to_f32(np.array([0x3f80, 0xbf80], dtype=np.uint16))
    check('bf16_to_f32', np.allclose(back, [1.0, -1.0]))
    check('slot_stride', C.slot_stride(5120) == 5120 * 2 + 64)

    # Valid case: T=4, bias mode 2, no errors; oracle must match kernel arithmetic order.
    case = C.case_by_name()['T4_bias2_parity']
    inp = C.make_inputs(case, 123)
    orc = C.oracle_output(inp)
    check('oracle_valid_counts', int(orc['token_err'].sum()) == 0 and int(orc['bad_combine'][0]) == 0,
          str(orc['counts']))
    # independent token 0 arithmetic: local rids 0,1,4 + remote[0] + bias row 0
    rk = inp['route_kind'][:6]
    check('oracle_route_pattern', rk.tolist() == [1, 1, 2, 0, 1, 2], str(rk.tolist()))
    acc = np.zeros(C.H, dtype=np.float32)
    for rid in (0, 1, 4):
        acc = acc + C.bf16_to_f32(inp['payload'][rid])
    remote_view = inp['remote'][:4 * C.H * 4].view(np.float32).reshape(4, C.H)
    acc = acc + remote_view[0]
    acc = acc + C.bf16_to_f32(inp['bias_u16'][0])
    y0 = C.bf16_round(acc)
    check('oracle_token0_bit_exact', np.array_equal(y0, orc['y_u16'][0]))
    check('oracle_nonzero_y', bool(np.any(orc['y_u16'] != 0)))

    # Fault cases must flag exactly oracle-detected tokens (at least one).
    for name in ('T4_bad_seq', 'T4_bad_rid', 'T4_bad_kind', 'T4_bad_flags', 'T4_invalid_route',
                 'T4_bad_status', 'T8_bad_seq', 'T16_bad_rid', 'T32_bad_status'):
        c = C.case_by_name()[name]
        inpf = C.make_inputs(c, 200)
        o = C.oracle_output(inpf)
        err_tokens = int(o['token_err'].sum())
        check('oracle_fault_' + name, err_tokens >= 1 and o['counts']['bad_combine'] == err_tokens,
              'err_tokens=%d' % err_tokens)
    short = C.case_by_name()['T4_short_n_rid_ge_n']
    oshort = C.oracle_output(C.make_inputs(short, 300))
    check('oracle_short_n', oshort['token_err'].tolist() == [0, 0, 0, 1], str(oshort['token_err'].tolist()))
    for T in (4, 8, 16, 32):
        for bm in (0, 1, 2):
            nm = 'T%d_bias%d_parity' % (T, bm)
            o = C.oracle_output(C.make_inputs(C.case_by_name()[nm], 400 + bm))
            check('oracle_%s' % nm, int(o['token_err'].sum()) == 0 and o['y_u16'].shape == (T, C.H))


def test_parity_helpers():
    a = bytes(range(256)) * 4
    b = bytearray(a)
    check('chunk64_equal_positive', C.chunk64_equal(a, bytes(b)))
    b[192] ^= 1
    check('chunk64_equal_detects_byte_diff', not C.chunk64_equal(a, bytes(b)))
    check('chunk64_equal_detects_len_diff', not C.chunk64_equal(a, a[:-1]))
    odd = bytes(range(100))
    check('chunk64_equal_nonmultiple_len', C.chunk64_equal(odd, bytes(odd)))
    check('microbench_gate_boundary', C.microbench_gate(45.0) and not C.microbench_gate(45.0001))
    check('microbench_gate_below', C.microbench_gate(29.7))


def make_manifest(env, entries, us):
    ev = dict(UB950_EP_COMBINE_DIRECT='1',
              UB950_EP_COMB_FINAL_PERSISTENT='1' if env == 1 else '0',
              EP_JIT_CACHE_DIR='/tmp/fake-jit-env%d' % env)
    return dict(schema=C.SCHEMA, label='E%d' % env, env=env, fork='/tmp/fake-fork',
                host='host', pins={'probe': C.CANDIDATE['probe_sha']},
                pins_file='/tmp/fake-pins.json', env_vars=ev, entries=entries,
                microbench=dict(geometry=dict(T=32, K=6, n=192, H=C.H, bias_mode=2),
                                final_only=dict(us_median=us), final_plus_scan=dict(us_median=us + 2.0),
                                layer_us_gate=C.LAYER_US_GATE, microbench_parity_ok=True),
                graph_pass=sum(1 for e in entries if e['cls'] == 'graph'),
                verdict='PASS', failures=[])


def make_fake_arms(root, mutate=None, us1=30.0):
    cases = {c['name']: c for c in C.case_matrix()}
    entries0, entries1 = [], []
    for name in C.all_output_names():
        if '__e' in name:
            root_name, step = name.rsplit('__e', 1)
            rc = cases[root_name]
        else:
            step = '0'
            rc = cases[name]
        T = rc['T']
        if rc['cls'] == 'neg':
            err_n = 1
        else:
            err_n = 0
        y = (bytes([0, 0, 0, 0]) * 16) + bytes([0x80, 0x3f] * 16) + name.encode()[:8].ljust(8, b'\0')
        te = np.full((T,), err_n, dtype=np.int32).tobytes()
        bc = np.array([err_n], dtype=np.int64).tobytes()
        for env, arr in ((0, entries0), (1, entries1)):
            od = os.path.join(root, 'E%d' % env, 'cases', name)
            os.makedirs(od, exist_ok=True)
            for fn, data in (('y_out.bin', y), ('token_err.bin', te), ('bad_combine.bin', bc)):
                with open(os.path.join(od, fn), 'wb') as f:
                    f.write(data)
            rec = dict(name=name, root_case=name if '__e' not in name else name.rsplit('__e', 1)[0],
                       cls=rc['cls'], tags=rc['tags'], T=T, n=rc['n'], K=C.K, H=C.H,
                       bias_mode=rc['bias_mode'], inject=rc['inject'],
                       epoch=int(step), steps=rc['steps'], expected_err_min=rc['expected_err_min'],
                       outputs=dict(
                           y_out=dict(sha256=C.sha256_bytes(y), bytes=len(y)),
                           token_err=dict(sha256=C.sha256_bytes(te), bytes=len(te)),
                           bad_combine=dict(sha256=C.sha256_bytes(bc), bytes=len(bc))),
                       device_counts=dict(token_err=err_n, bad_combine=err_n),
                       oracle_counts=dict(token_err=err_n, bad_combine=err_n),
                       y_matches_oracle=True, token_err_matches_oracle=True,
                       bad_combine_matches_oracle=True,
                       graph=dict(graph_status='PASS' if rc['cls'] == 'graph' else '', graph_reason='',
                                  graph_replay_match=True if rc['cls'] == 'graph' else None))
            arr.append(rec)
    m0 = make_manifest(0, entries0, 35.0)
    m1 = make_manifest(1, entries1, us1)
    if mutate:
        mutate(root, m0, m1)
    for env, m in ((0, m0), (1, m1)):
        with open(os.path.join(root, 'E%d' % env, 'runner.json'), 'w', encoding='utf-8') as f:
            json.dump(m, f)


def test_comparator():
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_positive_pass', s['verdict'] == 'PASS' and not errs and s['entries'] == 53,
              'verdict=%s errs=%s entries=%s' % (s['verdict'], errs[:2], s.get('entries')))
        check('compare_positive_microbench', s['persistent_layer_us'] == 30.0 and s['baseline_layer_us'] == 35.0)

    def mutate_diff(root, m0, m1):
        p = os.path.join(root, 'E1', 'cases', 'T4_bias0_parity', 'y_out.bin')
        b = bytearray(open(p, 'rb').read()); b[70] ^= 0xff; open(p, 'wb').write(bytes(b))
        for rec in m1['entries']:
            if rec['name'] == 'T4_bias0_parity':
                rec['outputs']['y_out']['sha256'] = C.sha256_bytes(bytes(b))
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td, mutate_diff)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_negative_byte_diff', s['verdict'] == 'FAIL' and any('byte_diff' in e for e in errs) and
              any('chunk64_diff' in e for e in errs), 'errs=%d' % len(errs))

    def mutate_us(root, m0, m1):
        m1['microbench']['final_only']['us_median'] = 45.5
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td, mutate_us)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_negative_microbench_gate', s['verdict'] == 'FAIL' and any('microbench_gate_fail' in e for e in errs),
              str(errs[:2]))

    def mutate_graph(root, m0, m1):
        for rec in m1['entries']:
            if rec['cls'] == 'graph':
                rec['graph']['graph_status'] = 'SKIP'
                break
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td, mutate_graph)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_negative_graph_skip', s['verdict'] == 'FAIL' and any('graph_not_pass' in e for e in errs),
              str(errs[:2]))

    def mutate_missing(root, m0, m1):
        m1['entries'] = [e for e in m1['entries'] if e['name'] != 'T8_graph_replay']
        p = os.path.join(root, 'E1', 'cases', 'T8_graph_replay')
        shutil.rmtree(p)
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td, mutate_missing)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_negative_missing_case', s['verdict'] == 'FAIL' and any('missing_case:T8_graph_replay' in e for e in errs),
              str(errs[:2]))

    def mutate_envflag(root, m0, m1):
        m1['env_vars']['UB950_EP_COMB_FINAL_PERSISTENT'] = '0'
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td, mutate_envflag)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_negative_envflag', s['verdict'] == 'FAIL' and any('persistent flag' in e for e in errs),
              str(errs[:2]))

    def mutate_errmiss(root, m0, m1):
        for rec in m1['entries']:
            if rec['name'] == 'T4_bad_seq':
                rec['device_counts']['token_err'] = 0
                rec['device_counts']['bad_combine'] = 0
    with tempfile.TemporaryDirectory(prefix='w22cmp-') as td:
        make_fake_arms(td, mutate_errmiss)
        s, errs = CMP.compare(td, os.path.join(td, 'E0'), os.path.join(td, 'E1'))
        check('compare_negative_expected_error', s['verdict'] == 'FAIL' and any('expected_err_min' in e for e in errs),
              str(errs[:2]))


def test_decider():
    r1 = C.gate5_abba_verdict(10.0, 9.0, 9.0, 10.0)
    check('abba_benefit', r1['verdict'] == 'BENEFIT', str(r1))
    r2 = C.gate5_abba_verdict(10.0, 9.8, 9.8, 10.0)
    check('abba_no_benefit', r2['verdict'] == 'NO_BENEFIT', str(r2))
    r3 = C.gate5_abba_verdict(10.0, 9.0, 9.0, 10.1)
    check('abba_drift_fail', r3['verdict'] == 'HARD_FAIL' and r3['drift_a'] > 0.5, str(r3))
    r4 = C.gate5_abba_verdict(10.0, 10.2, 8.9, 10.0)
    check('abba_pair_fail', r4['verdict'] == 'HARD_FAIL' and r4['pair1'] <= 0, str(r4))
    r5 = C.gate5_abba_verdict(10.0, 9.0, 9.0, 10.0, drift_pct_max=1.0)
    check('abba_threshold_arg', r5['verdict'] == 'BENEFIT')

    def write_arms(root, vals, bad=None):
        for arm, env, v in (('A1', 0, vals[0]), ('B1', 1, vals[1]), ('B2', 1, vals[2]), ('A2', 0, vals[3])):
            os.makedirs(os.path.join(root, arm), exist_ok=True)
            recs = [dict(decode_step_ms=v, gate5_pass=True, cap_pass=8, parity_pass=True, env=env) for _ in range(3)]
            if bad:
                bad(arm, recs)
            with open(os.path.join(root, arm, 'repeats.json'), 'w', encoding='utf-8') as f:
                json.dump(recs, f)
    with tempfile.TemporaryDirectory(prefix='w22abba-') as td:
        write_arms(td, (10.0, 9.0, 9.0, 10.0))
        out, errs = DEC.decide(td)
        check('decider_benefit', out['verdict'] == 'BENEFIT' and not errs, str(out['verdict']))
    with tempfile.TemporaryDirectory(prefix='w22abba-') as td:
        write_arms(td, (10.0, 9.0, 9.0, 10.0), bad=lambda a, recs: recs[1].update(gate5_pass=False))
        out, errs = DEC.decide(td)
        check('decider_gate5_flag_required', out['verdict'] == 'HARD_FAIL' and any('gate5_pass' in e for e in errs), str(errs[:1]))
    with tempfile.TemporaryDirectory(prefix='w22abba-') as td:
        write_arms(td, (10.0, 9.0, 9.0, 10.0), bad=lambda a, recs: recs[0].update(cap_pass=7))
        out, errs = DEC.decide(td)
        check('decider_cap8_required', out['verdict'] == 'HARD_FAIL' and any('cap_pass' in e for e in errs), str(errs[:1]))
    with tempfile.TemporaryDirectory(prefix='w22abba-') as td:
        write_arms(td, (10.0, 9.0, 9.0, 10.0), bad=lambda a, recs: recs[0].update(env=1))
        out, errs = DEC.decide(td)
        check('decider_env_required', out['verdict'] == 'HARD_FAIL' and any('env=' in e for e in errs), str(errs[:1]))
    with tempfile.TemporaryDirectory(prefix='w22abba-') as td:
        write_arms(td, (10.0, 9.0, 9.0, 10.0))
        p = os.path.join(td, 'B2', 'repeats.json')
        recs = json.load(open(p))
        recs = recs[:2]
        json.dump(recs, open(p, 'w'))
        out, errs = DEC.decide(td)
        check('decider_repeats_ge3', out['verdict'] == 'HARD_FAIL', str(errs[:1]))


def read_text(name):
    with open(os.path.join(HERE, name), 'r', encoding='utf-8') as f:
        return f.read()


def test_static_scripts():
    py_files = ['w22_device_cases.py', 'w22_device_runner.py', 'compare_w22_parity.py',
                'gate5_abba_decider.py', 'selftest_w22_package.py']
    ok = True
    for f in py_files:
        try:
            py_compile.compile(os.path.join(HERE, f), doraise=True)
        except Exception as e:
            ok = False
            print('PY_COMPILE_FAIL %s %s' % (f, e))
    check('py_compile_all', ok, 'files=%d' % len(py_files))
    for sh in ('run_w22_device_parity_window.sh', 'build_w22_isolated.sh', 'npu_w22_gate5_abba_n32_prereg.sh'):
        r = subprocess.run(['bash', '-n', os.path.join(HERE, sh)], capture_output=True, text=True)
        check('bash_n_' + sh, r.returncode == 0, r.stderr.strip()[:120])

    runner = read_text('w22_device_runner.py')
    for tok in ('UB950_EP_COMB_FINAL_PERSISTENT', 'UB950_EP_COMBINE_DIRECT', 'ub_tn_combine_final_direct',
                'ub_direct_error_scan', 'NPUGraph', 'g.replay()', 'oracle_output', 'final_only',
                'final_plus_scan', 'LAYER_US_GATE', 'token_err', 'bad_combine', 'pins_file',
                '_C.cpython-312-x86_64-linux-gnu.so', '64'):
        check('runner_has_' + tok, tok in runner)
    check('runner_graph_fail_not_skip_as_pass', "graph_status='FAIL'" in runner)
    check('runner_requires_env1_flag', 'requires UB950_EP_COMB_FINAL_PERSISTENT=1' in runner)

    win = read_text('run_w22_device_parity_window.sh')
    for tok in ('flock -n', 'window.lock', 'trap on_exit EXIT', "trap 'on_signal INT 130' INT",
                "trap 'on_signal TERM 143' TERM", 'systemctl stop ub950-api.service',
                'systemctl start ub950-api.service', 'healthz', 'NRestarts', 'npu-smi', 'PREFLIGHT_ONLY',
                'PROD_DJ', 'EP_JIT_CACHE_DIR', 'UB950_EP_COMB_FINAL_PERSISTENT', 'run_arm E0 0', 'run_arm E1 1',
                'W22_DEVICE_PARITY_PREFLIGHT', 'W22_DEVICE_PARITY_WINDOW', 'exit 98', 'exit 5', 'exit 4', 'exit 3',
                'compare_w22_parity.py', 'FATAL OUT exists', 'pins_file_missing', 'ub_tn_combine_final_direct_persistent',
                'CACHE_ISOLATION', 'RESTORE_DONE', 'EXPECT_RUNNER_SHA', 'EXPECT_COMPARE_SHA', 'EXPECT_CASES_SHA'):
        check('window_has_' + tok.replace(' ', '_'), tok in win)
    check('window_placeholders_replaced', '__EXPECT_RUNNER_SHA__' not in win and '__EXPECT_COMPARE_SHA__' not in win and '__EXPECT_CASES_SHA__' not in win)
    check('window_preflight_exits_before_stop', win.index('PREFLIGHT_ONLY" = 1') < win.index('systemctl stop ub950-api.service'))
    check('window_restore_before_verdict', win.index('\nrestore\n') < win.index('W22_DEVICE_PARITY_WINDOW verdict=PASS'))

    build = read_text('build_w22_isolated.sh')
    for tok in ('cp -a', 'patch -p1', 'setup.py build_ext --build-lib', '--build-temp', 'EP_JIT_CACHE_DIR',
                'refuse_site_packages', 'refuse_prod', 'WANT_PROBE', 'WANT_HEADER', 'WANT_PATCH',
                '_C.baseline.so', 'strings', 'c_so_sha256', 'probe_sha256', 'header_sha256',
                'base_pins_unchanged', 'prod_cache_changed_during_build'):
        check('build_has_' + tok.replace(' ', '_').replace('/', '_'), tok in build)
    check('build_refuses_existing_fork', 'fork_new_exists' in build)
    check('build_probe_post_check', 'must_sha probe_post "$WANT_PROBE"' in build)
    check('build_c_so_rebuilt_differs', 'rebuilt_c_so_sha_unchanged' in build)

    abba = read_text('npu_w22_gate5_abba_n32_prereg.sh')
    for tok in ('TEMPLATE_ONLY', 'ALLOW_TEMPLATE_EXEC', 'W22_DEVICE_PARITY_WINDOW verdict=PASS',
                'A1 B1 B2 A2', 'N_TOKENS:-32', 'N_RANKS:-8', 'REPEATS:-3', 'EXPECT_DRIFT_MAX="0.5"',
                'EXPECT_FLOOR_MS="0.5"', 'EXPECT_FLOOR_PCT="1.0"', 'W22_GATE5_ABBA_WINDOW',
                'RESTORE_CMD', 'EP_JIT_CACHE_DIR', 'WARM_SEED_DIR', 'gate5_abba_decider.py',
                'device_parity_not_passed_file', 'W22_GATE5_PREREG'):
        check('abba_has_' + tok.replace(' ', '_').replace('-', '_'), tok in abba)
    check('abba_inert_by_default', 'ALLOW_TEMPLATE_EXEC:-0' in abba and '!= 1' in abba)

    rep = read_text('REPORT.md')
    for tok in ('W22_2_DEVICE_PARITY_PACKAGE', 'build_w22_isolated.sh', 'run_w22_device_parity_window.sh',
                'compare_w22_parity.py', 'w22_device_runner.py', 'w22_device_cases.py',
                'selftest_w22_package.py', 'npu_w22_gate5_abba_n32_prereg.sh', 'gate5_abba_decider.py',
                '45', '64', 'T=4', 'T=8', 'T=16', 'T=32', 'bias', 'bad token', 'graph', 'multi-step',
                'window.lock', 'trap', 'prod cache', 'ABBA', 'PREREG_GATE5_ABBA.md'):
        check('report_has_' + tok.replace(' ', '_').replace('=', '_'), tok in rep)


def main():
    test_cases()
    test_pins()
    test_bf16_and_oracle()
    test_parity_helpers()
    test_comparator()
    test_decider()
    test_static_scripts()
    failed = [c for c in CHECKS if not c[1]]
    print('SELFTEST_W22_PACKAGE verdict=%s checks=%d failed=%d' % ('PASS' if not failed else 'FAIL',
                                                                 len(CHECKS), len(failed)))
    if failed:
        for name, _, detail in failed:
            print('FAILED_CHECK name=%s detail=%s' % (name, detail))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
