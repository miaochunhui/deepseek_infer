#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only selftest for W1 real-model relative parity package (no torch, no NPU, no ssh)."""
import argparse, copy, json, os, subprocess, sys, tempfile
import w1_relative_channels as rc

PINS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pins.json')))


class FakeTensor:
    def __init__(self, vals, dtype='torch.int32'):
        self.vals = list(vals); self.dtype = dtype; self.shape = (len(vals),)
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return list(self.vals)


class FakeBuf:
    def __init__(self, static):
        self._static_cache = static


def fail(msg):
    raise AssertionError(msg)


def test_channels():
    old = {'T': 4, 'K': 6, 'direct_ready': False, 'fast_tn': True}
    ok, summ, errs = rc.validate_channels('old', rc.probe_cache_channels(FakeBuf({(4,4,6,8): old})))
    assert ok and not errs, ('old clean', errs)
    assert summ['unavailable_all'] == ['token_err', 'relay_err', 'bad_route'], summ
    direct = {'T': 32, 'K': 6, 'direct_ready': True, 'direct_guard_reason': '',
              'token_err': FakeTensor([0]*32), 'relay_err': FakeTensor([0]*32), 'bad_route': FakeTensor([0]*192)}
    buf = FakeBuf({(4,4,6,8): old, (32,32,6,8): direct})
    cc = rc.probe_cache_channels(buf)
    ok, summ, errs = rc.validate_channels('direct', cc)
    assert ok and not errs, ('direct clean', errs)
    assert summ['token_err_nonzero'] == 0 and summ['relay_err_nonzero'] == 0, summ
    direct['token_err'] = FakeTensor([0]*31 + [1])
    ok, summ, errs = rc.validate_channels('direct', rc.probe_cache_channels(FakeBuf({(32,32,6,8): direct})))
    assert not ok and any('token_err' in e for e in errs), (ok, errs)
    bad = copy.deepcopy(direct); bad.pop('relay_err'); bad['token_err'] = FakeTensor([0]*32)
    ok, summ, errs = rc.validate_channels('direct', rc.probe_cache_channels(FakeBuf({(32,32,6,8): bad})))
    assert not ok and any('relay_err' in e for e in errs), (ok, errs)
    graph = rc.probe_cache_channels(FakeBuf({(32,32,6,8): direct}), mode='capture')
    ok, summ, errs = rc.validate_channels('direct', graph)
    assert not ok and any('sync_skipped' in e for e in errs), (ok, errs)
    print('SELFTEST_CHANNELS verdict=PASS')


def test_overflow():
    infos_old = [{'capacity': 0, 'pad': 0, 'bad_meta': 0, 'bad_combine': None}]
    out = rc.validate_overflow_payload(infos_old, [], 1, 'old')
    assert out['errors'] == [] and out['capacity'] == 0, out
    infos_d = [{'capacity': 0, 'pad': 0, 'bad_meta': 0}]
    out = rc.validate_overflow_payload(infos_d, [], 1, 'direct')
    assert any('bad_combine' in e for e in out['errors']), out
    infos_d = [{'capacity': 0, 'pad': 0, 'bad_meta': 0, 'bad_combine': 1, 'bad_wait': 0}]
    out = rc.validate_overflow_payload(infos_d, [], 1, 'direct')
    assert out['bad_combine'] == 1 and out['bad_wait'] == 0, out
    print('SELFTEST_OVERFLOW verdict=PASS')


def _mk_arm(tag, N, scen, base, off, fork, exp, grp, direct):
    M, K, S, topk = 4, 6, 4, 3
    cap = PINS['expected_capacity'][str(N)]
    exp_geom = {'T': N, 'K': 6, 'S': 4, 'policy': 'tiered', 'tier': cap['tier'],
                'sigma': {4: 6.0, 8: 8.0, 16: 8.0, 32: 8.0}[N],
                'margin': {4: 16, 8: 32, 16: 40, 32: 124}[N], 'C': cap['C'], 'm_recv': cap['m_recv']}
    goldens = [[11 + i + j for j in range(M)] for i in range(N)]
    spec = {'N': N, 'scenario': scen, 'goldens': goldens, 'golden_len': M, 'prompt_len': 2,
            'prompts': [[1] * 2 for _ in range(N)], 'seeds': [1000 + i for i in range(N)], 'top_logprobs': topk}
    samples = []
    for i in range(N):
        lps = [-1.0 + off + (0.001 * pos) for pos in range(M)]
        samples.append({'i': i, 'ids': list(goldens[i]), 'lps': lps,
                        'top_ids': [[21 + k for k in range(topk)] for _ in range(M)],
                        'top_lps': [[-0.5, -1.0, -2.0] for _ in range(M)]})
    cache = {'key': str((N, N, 6, 8)), 'T': N, 'K': 6, 'C': cap['C'], 'm_recv': cap['m_recv'],
             'cap_tier': cap['tier'], 'cap_sigma': exp_geom['sigma'], 'cap_margin': exp_geom['margin'],
             'fast_tn': True, 'fast_t1': False, 'direct_ready': direct, 'direct_guard_reason': ''}
    ce = {'T': N, 'counts': {'dispatch_fast_tn_T%d' % N: 2},
          'combine_begin_tn': 2, 'combine_begin_direct': 2 if direct else 0,
          'combine_fast_tn_side': 0 if direct else 2, 'combine_fast_tn_final': 0 if direct else 2,
          'combine_fast_tn_full': 0, 'combine_direct_side_tn': 2 if direct else 0,
          'combine_direct_final_tn': 2 if direct else 0, 'combine_generic_full': 0}
    ovf = {'n_buffers': 1, 'errors': [], 'capacity': 0, 'pad': 0, 'bad_meta': 0,
           'buffers': [{'capacity': 0, 'pad': 0, 'bad_meta': 0}]}
    if direct: ovf.update({'bad_combine': 0, 'bad_wait': 0}); ovf['buffers'][0].update({'bad_combine': 0, 'bad_wait': 0})
    else: ovf.update({'bad_combine': None, 'bad_wait': None})
    ch_sum = {'cache_count': 1, 'direct_caches': ['T%d_K6' % N] if direct else [],
              'present_fields': {'token_err': direct, 'relay_err': direct, 'bad_route': direct},
              'unavailable_all': [] if direct else ['token_err', 'relay_err', 'bad_route'],
              'token_err_nonzero': 0 if direct else None, 'relay_err_nonzero': 0 if direct else None,
              'bad_route_nonzero': 0 if direct else None, 'sync_skipped': False, 'ok': True, 'errors': []}
    checks = {k: True for k in ('golden_ok', 'length_ok', 'finite_ok', 'overflow_ok', 'path_ok',
              'cache_ok', 'env_ok', 'provenance_ok', 'last_ok', 'capture_path_ok', 'topk_ok',
              'logprob_sane_ok', 'channels_ok')}
    env = {'UB950_EP_FAST_TN': '1', 'UB950_EP_FAST': '1', 'UB950_EP_OVERLAP_TN': '1',
           'UB950_EP_CAP_POLICY': 'tiered', 'UB950_EP_CAP_SIGMA': None, 'UB950_EP_CAP_MARGIN': None,
           'DEEPINFER_ENFORCE_EAGER': '0', 'DEEPINFER_UB_EP': '1', 'DEEPINFER_PCIE_EP': '0',
           'UB950_UB_FORK': fork, 'EP_JIT_CACHE_DIR': '/fake/out/%s/cache/deepinfer/deep_ep' % tag,
           'EXP': exp, 'GATE5_EXP_PATH': exp + '/examples/experiments_pcie_metrics_gate5.py',
           'EXP_ROOT': '/fake/iso', 'DEEPINFER_PCIE_ENGRAM': '1',
           'DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE': '1', 'DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD': None,
           'DEEPINFER_PCIE_ENGRAM_DEBUG': None, 'DEEPINFER_DP_GRAPH_CONSENSUS': 'auto',
           'PYTHONDONTWRITEBYTECODE': '1', 'UB950_EP_OVERFLOW_WATCH': '1',
           'PYTHONPATH': fork + ':' + exp + '/vendor/DeepSelect:' + exp + ':' + exp + '/examples',
           'UB950_EP_COMBINE_DIRECT': '1' if direct else '0'}
    prov = {'fork_env': fork, 'fork_ok': True, 'hpp_sha256': PINS['fork_a_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp'] if not direct else PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp'],
            't1_sha256': PINS['fork_a_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp'],
            'ub_ep_sha256': PINS['fork_a_files']['deep_ep/buffers/ub_ep.py'] if not direct else PINS['fork_b_files']['deep_ep/buffers/ub_ep.py'],
            'c_so_sha256': PINS['fork_a_files']['deep_ep/_C.cpython-312-x86_64-linux-gnu.so'] if not direct else PINS['fork_b_files']['deep_ep/_C.cpython-312-x86_64-linux-gnu.so'],
            't1_fork_ok': True, 'ub_ep_fork_ok': True, 'c_so_fork_ok': True, 'hpp_fork_ok': True,
            't1_has_p1b_gather_skip': True, 'ub_ep_has_tier2_table': True,
            'ub_ep_has_cap_policy_env': True, 'ub_ep_has_guard_720': True,
            'hpp_has_kmaxrecv_720': True, 'hpp_has_outpack_constexpr': True,
            'hpp_has_outpack_array': True, 'hpp_has_c1_marker': True,
            'hpp_has_c1_scratch_asserts': True, 'hpp_static_assert_count': 13,
            'ub_ep_path': fork + '/deep_ep/buffers/ub_ep.py', 't1_path': fork + '/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp',
            'c_so_path': fork + '/deep_ep/_C.so', 'hpp_path': fork + '/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp',
            'ub_ep_has_combine_direct_env': direct, 'ub_ep_has_direct_error_tensors': direct,
            'direct_sha256': PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp'] if direct else '',
            'layout_sha256': PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp'] if direct else '',
            'scatter_sha256': PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp'] if direct else '',
            'direct_path': fork + '/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp' if direct else fork + '/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp',
            'layout_path': fork + '/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp' if direct else fork + '/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp',
            'scatter_path': fork + '/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp' if direct else fork + '/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp',
            'direct_fork_ok': direct, 'layout_fork_ok': direct, 'scatter_fork_ok': direct,
            'direct_has_error_scan': direct, 'direct_has_combine_direct': direct,
            'direct_has_relay_reduce': direct, 'direct_has_combine_final_direct': direct}
    dp = {'exp': exp, 'deepinfer_file': exp + '/deepinfer/__init__.py', 'pcie_engram_path': exp + '/deepinfer/pcie_engram.py',
          'pcie_engram_sha256': PINS['engram_files']['deepinfer/pcie_engram.py'],
          'gate5_path': exp + '/examples/experiments_pcie_metrics_gate5.py',
          'gate5_sha256': PINS['engram_files']['examples/experiments_pcie_metrics_gate5.py'],
          'config_path': exp + '/examples/_config.py', 'launch_path': exp + '/examples/_launch.py',
          'deepinfer_c_so_sha256': PINS['engram_files']['build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so'],
          'deepinfer_under_exp': True, 'pcie_engram_under_exp': True, 'gate5_under_exp': True,
          'config_under_exp': True, 'launch_under_exp': True, 'deepinfer_c_so_under_exp': True,
          'pythonpath_no_prod': True, 'sys_path_has_prod': False}
    mf = {'model_name': '/home/mch/dev/models/DeepSeek-V4.1-Flash-1214', 'model_dir': '/home/mch/dev/models/DeepSeek-V4.1-Flash-1214',
          'model_dir_exists': True, 'config_sha256': 'a'*64, 'files_list_sha256': 'b'*64, 'top_level_files': ['config.json:1:f']}
    doc = {'schema': 'real_model_tn_parity_w1_relative_v1', 'tag': tag, 'arm': 'direct' if direct else 'old',
           'adapter': 'p1b_old_vs_visfix2_direct', 'cap_policy': 'tiered', 'model_expect_ok': True,
           'pid': 1234, 'started_at': 't0', 'finished_at': 't1', 'model': '/home/mch/dev/models/DeepSeek-V4.1-Flash-1214',
           'model_fingerprint': mf, 'fork': fork, 'deep_ep_file': fork + '/deep_ep/__init__.py',
           'exp': exp, 'provenance': prov, 'deepinfer_provenance': dp, 'env': env, 'env_after_create': dict(env),
           'combine_direct_env': '1' if direct else '0', 'spec_hash': 's' * 64,
           'ok': True, 'failures': [], 'ranks': 8, 'rank': 0,
           'config': {'Ns': [4, 8, 16, 32], 'scenarios': ['diverse'], 'golden_len': M, 'top_logprobs': topk},
           'results': [{'N': N, 'scenario': scen, 'wall_s': 1.0, 'spec_hash': 's' * 64, 'spec': spec,
                        'samples': samples, 'cache': [cache], 'capture_evidence': ce,
                        'buffer_report': {'cap_policy': 'tiered', 'cap_tiers': [[4,6.0,16,'cap6'],[8,8.0,32,'default'],[16,8.0,40,'default40'],[32,8.0,124,'margin124']], '_cap_policy': 'tiered', 'capacity_report_ok': True, 'num_max_tokens_per_rank': 2048, 'use_fp8_dispatch': True, 'n_buffers': 1},
                        'path_counts': {}, 'overflow': ovf, 'expected': exp_geom,
                        'channels': {'ok': True, 'summary': ch_sum, 'errors': [], 'caches': []}, 'checks': checks}]}
    return doc


def make_fixture(root):
    exp = '/fake/iso/DeepInfer-exp-engram'; forkA = '/fake/forkA'; forkB = '/fake/forkB'
    for tag, direct in (('A1', False), ('A2', False), ('B1', True), ('B2', True)):
        fork = forkB if direct else forkA
        for N in (4, 8, 16, 32):
            off = {'A1': 0.0, 'A2': -0.012, 'B1': -0.002, 'B2': -0.010}[tag]
            doc = _mk_arm(tag, N, 'diverse', -1.0, off, fork, exp, 'A' if not direct else 'B', direct)
            with open(os.path.join(root, '%s_rank0.json' % tag), 'w') as fh:
                pass
        docs = []
        for r in range(8):
            rows = []
            for N in (4, 8, 16, 32):
                off = {'A1': 0.0, 'A2': -0.012, 'B1': -0.002, 'B2': -0.010}[tag]
                d = _mk_arm(tag, N, 'diverse', -1.0, off + 0.0001 * r, fork, exp, 'A' if not direct else 'B', direct)
                rows.append(d['results'][0])
            doc = _mk_arm(tag, 4, 'diverse', -1.0, 0.0, fork, exp, 'A' if not direct else 'B', direct)
            doc['rank'] = r; doc['ranks'] = 8; doc['results'] = rows; doc['pid'] = 1000 + r
            with open(os.path.join(root, '%s_rank%d.json' % (tag, r)), 'w') as fh: json.dump(doc, fh)
        # remove stub rank0 from first loop
    return exp, forkA, forkB


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage-src', default=os.path.dirname(os.path.abspath(__file__))); a = ap.parse_args()
    src = os.path.abspath(a.stage_src)
    # pin/window static consistency
    win = open(os.path.join(src, 'npu_w1_real_relative_parity.sh')).read()
    for k in ('fork_a_files', 'fork_b_files'):
        for f, sha in PINS[k].items():
            if sha not in win: fail('pin missing from window script: %s %s' % (k, f))
    for k in ('engram_files', 'iso_script_files'):
        for f, sha in PINS[k].items():
            if sha not in win: fail('pin missing from window script: %s %s' % (k, f))
    if PINS['prod_files']['deepinfer/pcie_engram.py'] not in win: fail('prod pin missing')
    test_channels(); test_overflow()
    with tempfile.TemporaryDirectory() as td:
        src_dir = os.path.join(td, 'fixtures'); os.makedirs(src_dir)
        exp, forkA, forkB = make_fixture(src_dir)
        cmp_py = os.path.join(src, 'compare_relative_parity_w1.py')
        rel_py = os.path.join(src, 'relative_gate_w1.py')
        base = [sys.executable, '-B', cmp_py, '--dir', src_dir, '--mode', 'p1b_vs_visfix2_direct',
                '--cap-policy', 'tiered', '--ns', '4,8,16,32', '--scenarios', 'diverse', '--expect-ranks', '8',
                '--strict-max', '0.02', '--strict-mean', '0.005', '--top1-drop-pp', '1.0', '--golden-len', '4',
                '--expect-model', '/home/mch/dev/models/DeepSeek-V4.1-Flash-1214',
                '--expect-a-fork', forkA, '--expect-b-fork', forkB,
                '--expect-a-hpp-sha', PINS['fork_a_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp'],
                '--expect-b-hpp-sha', PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp'],
                '--expect-a-t1-sha', PINS['fork_a_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp'],
                '--expect-b-t1-sha', PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp'],
                '--expect-a-ub-ep-sha', PINS['fork_a_files']['deep_ep/buffers/ub_ep.py'],
                '--expect-b-ub-ep-sha', PINS['fork_b_files']['deep_ep/buffers/ub_ep.py'],
                '--expect-a-c-so-sha', PINS['fork_a_files']['deep_ep/_C.cpython-312-x86_64-linux-gnu.so'],
                '--expect-b-c-so-sha', PINS['fork_b_files']['deep_ep/_C.cpython-312-x86_64-linux-gnu.so'],
                '--expect-a-exp', exp, '--expect-b-exp', exp,
                '--expect-a-pcie-engram-sha', PINS['engram_files']['deepinfer/pcie_engram.py'],
                '--expect-b-pcie-engram-sha', PINS['engram_files']['deepinfer/pcie_engram.py'],
                '--expect-a-gate5-sha', PINS['engram_files']['examples/experiments_pcie_metrics_gate5.py'],
                '--expect-b-gate5-sha', PINS['engram_files']['examples/experiments_pcie_metrics_gate5.py'],
                '--expect-a-deepinfer-c-so-sha', PINS['engram_files']['build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so'],
                '--expect-b-deepinfer-c-so-sha', PINS['engram_files']['build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so'],
                '--expect-prod-di', '/home/mch/dev/DeepInfer', '--expect-a-c1-marker', '1', '--expect-b-c1-marker', '1',
                '--expect-a-combine-direct', '0', '--expect-b-combine-direct', '1',
                '--expect-b-direct-sha', PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp'],
                '--expect-b-layout-sha', PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp'],
                '--expect-b-scatter-sha', PINS['fork_b_files']['deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp'],
                '--out', os.path.join(src_dir, 'compare.json')]
        rcode, out = run(base, src)
        if rcode != 2 or 'REAL_MODEL_PARITY verdict=PASS_RELATIVE_ONLY' not in out:
            fail('clean comparator: rc=%s out=%s' % (rcode, out[-2000:]))
        rcode, out = run([sys.executable, '-B', rel_py, '--compare-json', os.path.join(src_dir, 'compare.json'), '--ns', '4,8,16,32', '--scenarios', 'diverse', '--expect-mode', 'p1b_vs_visfix2_direct', '--out-json', os.path.join(src_dir, 'rel.json')], src)
        if rcode != 0 or 'PARITY_RELATIVE_GATE verdict=POSTHOC_RELATIVE_PASS' not in out:
            fail('clean relative gate: rc=%s out=%s' % (rcode, out[-2000:]))
        print('SELFTEST_COMPARATOR_CLEAN verdict=PASS')
        # negative mutations
        def mutate_and_run(name, fn, expect_rc):
            d2 = os.path.join(td, 'neg_' + name); os.makedirs(d2)
            for tag in ('A1', 'A2', 'B1', 'B2'):
                for r in range(8):
                    import shutil; shutil.copy(os.path.join(src_dir, '%s_rank%d.json' % (tag, r)), os.path.join(d2, '%s_rank%d.json' % (tag, r)))
            fn(d2)
            cmd = list(base); cmd[cmd.index('--dir') + 1] = d2; cmd[cmd.index('--out') + 1] = os.path.join(d2, 'compare.json')
            code, text = run(cmd, src)
            if code != expect_rc: fail('negative %s rc=%s want %s out=%s' % (name, code, expect_rc, text[-1500:]))
            return text
        def mut_env(d2):
            p = os.path.join(d2, 'B1_rank0.json'); d = json.load(open(p)); d['env']['UB950_EP_COMBINE_DIRECT'] = '0'; d['env_after_create']['UB950_EP_COMBINE_DIRECT'] = '0'; d['combine_direct_env'] = '0'; json.dump(d, open(p, 'w'))
        mutate_and_run('env_flag', mut_env, 1)
        def mut_ovf(d2):
            p = os.path.join(d2, 'B2_rank0.json'); d = json.load(open(p)); d['results'][0]['overflow']['bad_combine'] = 5; json.dump(d, open(p, 'w'))
        mutate_and_run('bad_combine', mut_ovf, 1)
        def mut_ch(d2):
            p = os.path.join(d2, 'B1_rank0.json'); d = json.load(open(p)); d['results'][0]['channels']['summary']['token_err_nonzero'] = 1; json.dump(d, open(p, 'w'))
        mutate_and_run('token_err', mut_ch, 1)
        def mut_cap(d2):
            p = os.path.join(d2, 'B1_rank0.json'); d = json.load(open(p)); d['results'][0]['cache'][0]['C'] = 999; json.dump(d, open(p, 'w'))
        mutate_and_run('capacity', mut_cap, 1)
        def mut_path(d2):
            p = os.path.join(d2, 'B2_rank0.json'); d = json.load(open(p)); d['results'][0]['capture_evidence']['combine_direct_side_tn'] = 0; json.dump(d, open(p, 'w'))
        mutate_and_run('path_evidence', mut_path, 1)
        def mut_param(d2):
            p = os.path.join(d2, 'A1_rank0.json'); d = json.load(open(p)); d['provenance']['direct_sha256'] = 'x'; json.dump(d, open(p, 'w'))
        mutate_and_run('pin_mismatch', mut_param, 1)
        def mut_parity(d2):
            for tag in ('B1', 'B2'):
                p = os.path.join(d2, '%s_rank0.json' % tag); d = json.load(open(p))
                for s in d['results'][0]['samples']: s['lps'] = [x + 0.5 for x in s['lps']]
                json.dump(d, open(p, 'w'))
        txt = mutate_and_run('parity_fail', mut_parity, 1)
        if 'FAIL_PARITY' not in txt: fail('parity_fail did not emit FAIL_PARITY: %s' % txt[-1000:])
        print('SELFTEST_COMPARATOR_NEGATIVES verdict=PASS cases=7')
    print('SELFTEST_W1_RELATIVE_ALL verdict=PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
