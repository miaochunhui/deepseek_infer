#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2-2 combine_final persistent device runner (env=0 baseline vs env=1 candidate).

Runs only the direct combine final kernel + direct error scan over the shared
w22_device_cases matrix; records raw output bytes per case for the comparator.
Requires a real NPU host and the isolated fork rebuilt by build_w22_isolated.sh.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w22_device_cases import (  # noqa: E402
    SCHEMA, H, K, LAYER_US_GATE, PIN_BASE, CANDIDATE, case_matrix, make_inputs,
    oracle_output, expanded_names, sha256_file, sha256_bytes, slot_stride,
)


def fail(label, env, reason, rc=1):
    print('W22_DEVICE_ARM label=%s env=%s verdict=FAIL reason=%s' % (label, env, reason))
    sys.exit(rc)


def truthy(v):
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


def check_env(env):
    direct = os.environ.get('UB950_EP_COMBINE_DIRECT', '')
    pers = os.environ.get('UB950_EP_COMB_FINAL_PERSISTENT', '')
    if not truthy(direct):
        return 'UB950_EP_COMBINE_DIRECT=1 required (got %r)' % direct
    if env == 1 and not truthy(pers):
        return 'env1 requires UB950_EP_COMB_FINAL_PERSISTENT=1 (got %r)' % pers
    if env == 0 and truthy(pers):
        return 'env0 requires UB950_EP_COMB_FINAL_PERSISTENT off (got %r)' % pers
    return ''


def check_fork_pins(fork, pins_file):
    want = dict(
        py=PIN_BASE['py'], tn=PIN_BASE['tn'], t1=PIN_BASE['t1'],
        direct=PIN_BASE['direct'], layout=PIN_BASE['layout'], scatter=PIN_BASE['scatter'],
        probe=CANDIDATE['probe_sha'], header=CANDIDATE['header_sha'])
    files = dict(
        py='deep_ep/buffers/ub_ep.py',
        tn='deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp',
        t1='deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp',
        direct='deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp',
        layout='deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp',
        scatter='deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp',
        probe='csrc/ub_ep_probe.hpp',
        header='deep_ep/include/deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp')
    observed = {}
    for key, rel in files.items():
        p = os.path.join(fork, rel)
        if not os.path.isfile(p):
            return None, 'missing %s (%s)' % (key, p)
        got = sha256_file(p)
        observed[key] = got
        if got != want[key]:
            return None, 'pin mismatch %s got=%s want=%s' % (key, got, want[key])
    if pins_file:
        if not os.path.isfile(pins_file):
            return None, 'pins file missing: %s' % pins_file
        with open(pins_file, 'r', encoding='utf-8') as f:
            pins = json.load(f)
        want_c = pins.get('c_so_sha256', '')
        if not want_c:
            return None, 'pins file missing c_so_sha256: %s' % pins_file
        c_files = []
        for name in sorted(os.listdir(os.path.join(fork, 'deep_ep'))):
            if name.startswith('_C') and name.endswith('.so'):
                c_files.append(os.path.join(fork, 'deep_ep', name))
        if len(c_files) != 1:
            return None, 'expected exactly one _C*.so in fork deep_ep, got %d' % len(c_files)
        real = os.path.realpath(c_files[0])
        if not real.startswith(os.path.realpath(fork) + os.sep):
            return None, '_C.so resolves outside fork: %s' % real
        got_c = sha256_file(real)
        observed['c_so'] = got_c
        if got_c != want_c:
            return None, 'pin mismatch c_so got=%s want=%s' % (got_c, want_c)
    return observed, ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', type=int, choices=(0, 1), required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--fork', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pins-file', default=os.environ.get('W22_PINS_FILE', ''))
    ap.add_argument('--microbench', action='store_true', default=True)
    ap.add_argument('--no-microbench', dest='microbench', action='store_false')
    ap.add_argument('--only', default='', help='optional comma-separated root case names')
    args = ap.parse_args()

    env = args.env
    label = args.label
    bad = check_env(env)
    if bad:
        fail(label, env, 'env:' + bad, 2)
    if not os.path.isdir(args.fork):
        fail(label, env, 'fork_missing=' + args.fork, 2)
    pins, bad = check_fork_pins(os.path.realpath(args.fork), args.pins_file)
    if bad:
        fail(label, env, 'pins:' + bad, 2)
    c_so = os.path.join(os.path.realpath(args.fork), 'deep_ep', '_C.cpython-312-x86_64-linux-gnu.so')

    import torch
    import torch_npu  # noqa: F401
    from deep_ep import _C
    if not os.path.realpath(_C.__file__).startswith(os.path.realpath(args.fork) + os.sep):
        fail(label, env, '_C_imported_outside_fork=%s' % _C.__file__, 2)

    dev = torch.device('npu:0')

    def raw(t):
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.uint8)
        return t.numpy().tobytes()

    def to_dev(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dev).contiguous()

    entries = []
    os.makedirs(args.out, exist_ok=True)
    cases_dir = os.path.join(args.out, 'cases')
    os.makedirs(cases_dir, exist_ok=True)

    def run_one(case, epoch, entry_name, graph=False):
        inp = make_inputs(case, epoch)
        orc = oracle_output(inp)
        T, n, bias_mode = inp['T'], inp['n'], inp['bias_mode']
        local_d = to_dev(inp['local_slot'])
        route_d = to_dev(inp['route_kind'])
        remote_d = to_dev(inp['remote'])
        if bias_mode == 0:
            bias_d = None
            bias_ptr = 0
        else:
            bias_d = torch.from_numpy(inp['bias_u16'].view(np.int16)).to(dev).contiguous()
            bias_ptr = int(bias_d.data_ptr())
        epoch_d = torch.from_numpy(np.array([epoch], dtype=np.int64)).to(dev).contiguous()
        y_d = torch.zeros((T * H,), dtype=torch.int16, device=dev)
        te_d = torch.zeros((T,), dtype=torch.int32, device=dev)
        re_d = torch.zeros((T,), dtype=torch.int32, device=dev)
        bc_d = torch.zeros((1,), dtype=torch.int64, device=dev)
        br_d = torch.zeros((1,), dtype=torch.int32, device=dev)
        loc_ptr = int(local_d.data_ptr())
        rk_ptr = int(route_d.data_ptr())
        rem_ptr = int(remote_d.data_ptr())
        y_ptr = int(y_d.data_ptr())
        ep_ptr = int(epoch_d.data_ptr())
        te_ptr = int(te_d.data_ptr())
        re_ptr = int(re_d.data_ptr())
        bc_ptr = int(bc_d.data_ptr())
        br_ptr = int(br_d.data_ptr())
        nb = T * (H // 128)

        def launch():
            _C.ub_tn_combine_final_direct(loc_ptr, rk_ptr, rem_ptr, bias_ptr, y_ptr, ep_ptr,
                                          te_ptr, T, K, n, H, bias_mode, nb)
            _C.ub_direct_error_scan(te_ptr, re_ptr, T, bc_ptr, br_ptr, 0)

        def reset_out():
            y_d.zero_(); te_d.zero_(); re_d.zero_(); bc_d.zero_(); br_d.zero_()

        launch()
        torch.npu.synchronize()
        eager_y = raw(y_d)
        eager_te = raw(te_d)
        eager_bc = raw(bc_d)
        y_ok = (eager_y == orc['y_u16'].tobytes())
        te_ok = (eager_te == orc['token_err'].tobytes())
        bc_ok = (eager_bc == orc['bad_combine'].tobytes())
        counts = dict(token_err=int(np.frombuffer(eager_te, dtype=np.int32).sum()),
                      bad_combine=int(np.frombuffer(eager_bc, dtype=np.int64)[0]))
        graph_info = dict(graph_status='', graph_reason='', graph_replay_match=None)
        out_y, out_te, out_bc = eager_y, eager_te, eager_bc
        if graph:
            try:
                reset_out()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                if hasattr(torch.npu, 'graph'):
                    with torch.npu.graph(g):
                        launch()
                else:
                    g.capture_begin()
                    try:
                        launch()
                    finally:
                        g.capture_end()
                torch.npu.synchronize()
                cap_y = raw(y_d)
                reset_out()
                torch.npu.synchronize()
                g.replay()
                torch.npu.synchronize()
                rep_y = raw(y_d)
                rep_te = raw(te_d)
                rep_bc = raw(bc_d)
                replay_match = (rep_y == eager_y and rep_te == eager_te and rep_bc == eager_bc)
                graph_ok = replay_match and (rep_y == orc['y_u16'].tobytes()) and (rep_te == orc['token_err'].tobytes())
                graph_info = dict(graph_status='PASS' if graph_ok else 'FAIL', graph_reason='',
                                  graph_replay_match=bool(replay_match),
                                  graph_capture_y_sha=sha256_bytes(cap_y))
                out_y, out_te, out_bc = rep_y, rep_te, rep_bc
            except Exception as ge:  # graph gate requires PASS; exception is a FAIL, never SKIP-as-pass
                graph_info = dict(graph_status='FAIL',
                                  graph_reason='%s: %s' % (type(ge).__name__, ge),
                                  graph_replay_match=None)
                torch.npu.synchronize()
        od = os.path.join(cases_dir, entry_name)
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, 'y_out.bin'), 'wb') as f:
            f.write(out_y)
        with open(os.path.join(od, 'token_err.bin'), 'wb') as f:
            f.write(out_te)
        with open(os.path.join(od, 'bad_combine.bin'), 'wb') as f:
            f.write(out_bc)
        if graph:
            with open(os.path.join(od, 'eager_y_out.bin'), 'wb') as f:
                f.write(eager_y)
        rec = dict(name=entry_name, root_case=case['name'], cls=case['cls'],
                   tags=case['tags'], T=T, n=n, K=K, H=H, bias_mode=bias_mode,
                   inject=case['inject'], epoch=int(epoch), steps=case['steps'],
                   expected_err_min=case['expected_err_min'],
                   outputs=dict(
                       y_out=dict(sha256=sha256_bytes(out_y), bytes=len(out_y)),
                       token_err=dict(sha256=sha256_bytes(out_te), bytes=len(out_te)),
                       bad_combine=dict(sha256=sha256_bytes(out_bc), bytes=len(out_bc))),
                   device_counts=counts, oracle_counts=orc['counts'],
                   y_matches_oracle=bool(y_ok and (out_y == orc['y_u16'].tobytes())),
                   token_err_matches_oracle=bool(te_ok),
                   bad_combine_matches_oracle=bool(bc_ok),
                   graph=graph_info)
        return rec

    root_cases = case_matrix()
    if args.only:
        wanted = set(x.strip() for x in args.only.split(',') if x.strip())
        root_cases = [c for c in root_cases if c['name'] in wanted]
        if not root_cases:
            fail(label, env, 'only_selected_no_cases', 2)
    base_epoch = 100
    for ci, case in enumerate(root_cases):
        names = expanded_names(case)
        for si, entry_name in enumerate(names):
            epoch = base_epoch + ci * 10 + si
            rec = run_one(case, epoch, entry_name, graph=(case['cls'] == 'graph'))
            entries.append(rec)
            print('CASE name=%s env=%s cls=%s y_oracle=%s te_oracle=%s bc_oracle=%s graph=%s' % (
                entry_name, env, case['cls'], rec['y_matches_oracle'],
                rec['token_err_matches_oracle'], rec['bad_combine_matches_oracle'],
                rec['graph'].get('graph_status', '')))

    failures = []
    for rec in entries:
        if not (rec['y_matches_oracle'] and rec['token_err_matches_oracle'] and rec['bad_combine_matches_oracle']):
            failures.append(rec['name'] + ':oracle_mismatch')
        if rec['expected_err_min'] and rec['device_counts']['token_err'] < rec['expected_err_min']:
            failures.append(rec['name'] + ':expected_err_min')
        if rec['device_counts']['bad_combine'] != rec['device_counts']['token_err']:
            failures.append(rec['name'] + ':bad_combine_ne_token_err')
        if rec['cls'] == 'graph' and rec['graph'].get('graph_status') != 'PASS':
            failures.append(rec['name'] + ':graph_not_pass')

    micro = {}
    if args.microbench:
        mb_case = dict(name='microbench_T32_bias2', T=32, C=224, m_recv=896, n=192, K=6,
                       cls='parity', bias_mode=2, inject='none', tags=['microbench'],
                       steps=1, expected_err_min=0, seed=0)
        inp = make_inputs(mb_case, 777)
        orc = oracle_output(inp)
        T, n, bias_mode = 32, 192, 2
        local_d = to_dev(inp['local_slot'])
        route_d = to_dev(inp['route_kind'])
        remote_d = to_dev(inp['remote'])
        bias_d = torch.from_numpy(inp['bias_u16'].view(np.int16)).to(dev).contiguous()
        epoch_d = torch.from_numpy(np.array([777], dtype=np.int64)).to(dev).contiguous()
        y_d = torch.zeros((T * H,), dtype=torch.int16, device=dev)
        te_d = torch.zeros((T,), dtype=torch.int32, device=dev)
        re_d = torch.zeros((T,), dtype=torch.int32, device=dev)
        bc_d = torch.zeros((1,), dtype=torch.int64, device=dev)
        br_d = torch.zeros((1,), dtype=torch.int32, device=dev)

        def final_only():
            _C.ub_tn_combine_final_direct(int(local_d.data_ptr()), int(route_d.data_ptr()),
                                          int(remote_d.data_ptr()), int(bias_d.data_ptr()),
                                          int(y_d.data_ptr()), int(epoch_d.data_ptr()),
                                          int(te_d.data_ptr()), T, K, n, H, bias_mode, T * (H // 128))

        def final_plus_scan():
            final_only()
            _C.ub_direct_error_scan(int(te_d.data_ptr()), int(re_d.data_ptr()), T,
                                    int(bc_d.data_ptr()), int(br_d.data_ptr()), 0)

        def measure(fn, warm=20, iters=200, batches=5):
            for _ in range(warm):
                fn()
            torch.npu.synchronize()
            vals = []
            for _ in range(batches):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.npu.synchronize()
                dt = time.perf_counter() - t0
                vals.append(dt * 1e6 / iters)
            return dict(us_median=float(np.median(vals)), us_min=float(min(vals)),
                        us_max=float(max(vals)), batches=batches, iters=iters, values_us=vals)

        m_final = measure(final_only)
        m_plus = measure(final_plus_scan)
        torch.npu.synchronize()
        mb_y_ok = (raw(y_d) == orc['y_u16'].tobytes())
        mb_te_ok = (raw(te_d) == orc['token_err'].tobytes())
        micro = dict(geometry=dict(T=T, K=K, n=n, H=H, bias_mode=bias_mode),
                     final_only=m_final, final_plus_scan=m_plus,
                     layer_us_gate=LAYER_US_GATE,
                     microbench_parity_ok=bool(mb_y_ok and mb_te_ok))
        if not micro['microbench_parity_ok']:
            failures.append('microbench:parity_mismatch')
        if env == 1 and m_final['us_median'] > LAYER_US_GATE:
            failures.append('microbench:persistent_layer_us_gt_%s' % LAYER_US_GATE)

    graph_pass = sum(1 for r in entries if r['cls'] == 'graph' and r['graph'].get('graph_status') == 'PASS')
    graph_fail = sum(1 for r in entries if r['cls'] == 'graph' and r['graph'].get('graph_status') != 'PASS')
    total_bytes = sum(r['outputs']['y_out']['bytes'] + r['outputs']['token_err']['bytes'] +
                      r['outputs']['bad_combine']['bytes'] for r in entries)
    manifest = dict(schema=SCHEMA, label=label, env=env, fork=os.path.realpath(args.fork),
                    host=os.uname().nodename, pins=pins, pins_file=args.pins_file,
                    env_vars=dict(UB950_EP_COMBINE_DIRECT=os.environ.get('UB950_EP_COMBINE_DIRECT', ''),
                                  UB950_EP_COMB_FINAL_PERSISTENT=os.environ.get('UB950_EP_COMB_FINAL_PERSISTENT', ''),
                                  EP_JIT_CACHE_DIR=os.environ.get('EP_JIT_CACHE_DIR', '')),
                    entries=entries, microbench=micro, graph_pass=graph_pass,
                    graph_fail=graph_fail, failures=failures,
                    verdict='PASS' if not failures else 'FAIL')
    with open(os.path.join(args.out, 'runner.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    if failures:
        print('W22_DEVICE_ARM label=%s env=%s verdict=FAIL reason=%s cases=%d' % (
            label, env, ','.join(failures[:5]), len(entries)))
        return 1
    mb_us = micro.get('final_only', {}).get('us_median') if micro else None
    mb_plus = micro.get('final_plus_scan', {}).get('us_median') if micro else None
    print('W22_DEVICE_ARM label=%s env=%s verdict=PASS cases=%d outputs=%d graph_pass=%d graph_fail=0 microbench_final_us=%s microbench_plus_scan_us=%s' % (
        label, env, len(entries), total_bytes, graph_pass,
        ('%.3f' % mb_us) if mb_us is not None else 'NA',
        ('%.3f' % mb_plus) if mb_plus is not None else 'NA'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
