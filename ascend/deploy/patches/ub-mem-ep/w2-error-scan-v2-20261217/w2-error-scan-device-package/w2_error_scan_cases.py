#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2 error_scan v2 device parity case matrix + CPU oracle (numpy only).

Shared by the device runner, comparator and host selftest so all three use one
pre-registered contract.  No torch / torch_npu imports here.
"""
import hashlib
import numpy as np

SCHEMA = 'w2-error-scan-device-parity-v1'
ENV_VAR = 'UB950_EP_ERROR_SCAN_V2'
REGISTRY_PATHS = {
    'py': 'deep_ep/buffers/ub_ep.py',
    'direct': 'deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp',
    'probe': 'csrc/ub_ep_probe.hpp',
    'tn': 'deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp',
    't1': 'deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp',
    'layout': 'deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp',
    'scatter': 'deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp',
}

# visfix2 baseline pins (must be unchanged before the patch, and the four
# untouched headers must stay identical after the w2-error-scan-opt patch).
PIN_BASE = dict(
    py='e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf',
    tn='d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929',
    t1='0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766',
    direct='0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2',
    layout='6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b',
    scatter='e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0',
    probe_base='847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b',
    c_so_base='df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201',
)

# Post-patch (w2-error-scan-opt) pins for the three changed files + patch sha.
CANDIDATE = dict(
    py_sha='f170747946e28cb0664b2ff155c0b83bedeb06765c5d40f8dfa6ca50757f0d8e',
    direct_sha='5822cfb572c96df81e8ab315cc66caa321de4ccfcc34256736a0c9e1187b38e2',
    probe_sha='a42b80f435c5a8614ee11e380c3b07c1626fbe93f08ffcc3cf754174af77b14d',
    patch_sha='06902a5fb4537be3bd43b969c888d98dce0e576e8aeef66049e6726a9c5763e4',
)

# Baseline trace context (historical, NOT measured by this package).
HISTORICAL_TRACE_BASELINE = dict(
    source='w1v2-postdirect-trace / perf-curve note (2026-12-17)',
    error_scan_ms_per_step=3.1155,
    note='historical profiled trace value for ub_direct_error_scan_kernel at N=32; not a gate and not re-measured here',
)

REQUIRED_T = (0, 1, 127, 128, 129, 2047, 2048, 2049, 5000)
REQUIRED_M = (0, 1, 17, 129, 2048, 2049, 4099)
REQUIRED_PATTERNS = ('zero', 'all_one', 'neg_mix', 'illegal', 'sparse')

PATTERNS = {
    'zero': [0],
    'all_one': [1],
    'neg_mix': [0, -1, 2, 0, -7, 17, -2147483648, 2147483647, 0, 1],
    'illegal': [-1, 2, 7, -123456, 2147483647, -2147483648, 0, 1, 42, -999999],
}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_values(kind, n, seed):
    """Deterministic int32 vector of length max(n,0) for the requested pattern."""
    n = max(int(n), 0)
    if kind == 'zero' or n == 0:
        return np.zeros((n,), dtype=np.int32)
    if kind == 'all_one':
        return np.ones((n,), dtype=np.int32)
    if kind in ('neg_mix', 'illegal'):
        base = np.array(PATTERNS[kind], dtype=np.int64)
        seq = np.resize(np.roll(base, int(seed) % len(base)), n).astype(np.int64)
        if not np.any(seq != 0):
            seq[0] = -1
        return seq.astype(np.int32)
    if kind == 'sparse':
        rng = np.random.default_rng(int(seed) & 0xffffffff)
        vals = np.array([0, 0, 0, 1, -1, 2], dtype=np.int64)
        seq = vals[rng.integers(0, len(vals), size=n)].astype(np.int64)
        if not np.any(seq != 0):
            seq[0] = 1
        return seq.astype(np.int32)
    raise ValueError('unknown pattern kind: %r' % (kind,))


def count_nonzero(arr):
    return int(np.count_nonzero(arr))


def _step(token='zero', relay='zero', route='zero'):
    return dict(token=token, relay=relay, route=route)


def _case(name, cls, T, m_recv, init, steps, tags):
    return dict(name=name, cls=cls, T=int(T), m_recv=int(m_recv), init=int(init),
                steps=list(steps), tags=list(tags))


_CASES = [
    # --- T boundary sweep (m_recv=0): 0, 1, 127/128/129, 2047/2048/2049, 4096/4097, 5000
    *[_case('bnd_T_%d' % T, 'boundary', T, 0, 0,
            [_step('neg_mix', 'illegal', 'zero')], ['T_boundary'])
      for T in (0, 1, 2, 7, 127, 128, 129, 2047, 2048, 2049, 4096, 4097, 5000)],
    # --- m_recv boundary sweep (T=0): 0, 1, 3/4, 17, 127/128/129, 2047/2048/2049, 4099
    *[_case('bnd_M_%d' % M, 'boundary', 0, M, 0,
            [_step('zero', 'zero', 'illegal')], ['M_boundary'])
      for M in (0, 1, 3, 4, 17, 127, 128, 129, 2047, 2048, 2049, 4099)],
    # --- combined boundaries and model geometry
    _case('both_2048_2048', 'boundary', 2048, 2048, 0, [_step('all_one', 'all_one', 'all_one')], ['both_boundary']),
    _case('both_2049_2049', 'boundary', 2049, 2049, 0, [_step('neg_mix', 'sparse', 'illegal')], ['both_boundary']),
    _case('both_2047_2049', 'boundary', 2047, 2049, 0, [_step('illegal', 'zero', 'sparse')], ['both_boundary']),
    _case('both_4097_17', 'boundary', 4097, 17, 0, [_step('sparse', 'all_one', 'zero')], ['both_boundary']),
    _case('model_T32_M896', 'model_geometry', 32, 896, 0, [_step('sparse', 'sparse', 'sparse')], ['model_geometry']),
    _case('both_5000_4099', 'boundary', 5000, 4099, 0, [_step('neg_mix', 'neg_mix', 'neg_mix')], ['both_boundary']),
    _case('both_127_128', 'boundary', 127, 128, 0, [_step('all_one', 'zero', 'all_one')], ['both_boundary']),
    _case('both_128_127', 'boundary', 128, 127, 0, [_step('zero', 'all_one', 'all_one')], ['both_boundary']),
    _case('both_129_129', 'boundary', 129, 129, 0, [_step('all_one', 'all_one', 'all_one')], ['both_boundary']),
    # --- channel isolation: exactly one of token_err/relay_err/bad_route nonzero
    _case('channel_token_only', 'channel', 129, 129, 0, [_step('all_one', 'zero', 'zero')], ['channel_token_only']),
    _case('channel_relay_only', 'channel', 129, 129, 0, [_step('zero', 'all_one', 'zero')], ['channel_relay_only']),
    _case('channel_route_only', 'channel', 129, 129, 0, [_step('zero', 'zero', 'all_one')], ['channel_route_only']),
    _case('channel_none_zero', 'zero_no_write', 2049, 2048, 123456789,
          [_step('zero', 'zero', 'zero')], ['channel_none', 'zero_no_write']),
    _case('channel_all_nonzero', 'channel', 129, 129, 77,
          [_step('all_one', 'all_one', 'all_one')], ['channel_all']),
    # --- negative values / illegal (non 0/1) counts
    _case('neg_values', 'negative', 2049, 129, 0,
          [_step('neg_mix', 'neg_mix', 'neg_mix')], ['negative_values', 'illegal_counts']),
    _case('illegal_ints', 'illegal', 5000, 2049, 1,
          [_step('illegal', 'zero', 'illegal')], ['illegal_counts', 'negative_values']),
    _case('mixed_illegal', 'illegal', 129, 4099, 0,
          [_step('illegal', 'neg_mix', 'illegal')], ['illegal_counts', 'negative_values']),
    # --- bad_combine initial values (including zero / large / negative)
    _case('init_zero_zero', 'init', 129, 129, 0,
          [_step('zero', 'zero', 'zero')], ['zero_no_write', 'init_value']),
    _case('init_nonzero_zero_a', 'init', 129, 129, 7,
          [_step('zero', 'zero', 'zero')], ['zero_no_write', 'init_value']),
    _case('init_nonzero_zero_b', 'init', 5000, 4099, 1 << 40,
          [_step('zero', 'zero', 'zero')], ['zero_no_write', 'init_value']),
    _case('init_nonzero_single', 'init', 129, 129, 13,
          [_step('sparse', 'sparse', 'sparse')], ['init_value']),
    _case('init_negative', 'init', 129, 129, -5,
          [_step('all_one', 'all_one', 'all_one')], ['init_value', 'negative_init']),
    _case('init_large', 'init', 32, 896, 1 << 50,
          [_step('all_one', 'all_one', 'all_one')], ['init_value']),
    # --- consecutive multi-step monotonic accumulation
    _case('multistep_6', 'multistep', 129, 131, 42, [
        _step('all_one', 'zero', 'zero'),
        _step('zero', 'all_one', 'zero'),
        _step('zero', 'zero', 'all_one'),
        _step('illegal', 'neg_mix', 'sparse'),
        _step('zero', 'zero', 'zero'),
        _step('sparse', 'illegal', 'all_one'),
    ], ['multistep', 'zero_no_write_step', 'illegal_counts', 'negative_values']),
    _case('multistep_chunk', 'multistep', 2049, 2048, 1000, [
        _step('sparse', 'sparse', 'sparse'),
        _step('zero', 'zero', 'zero'),
        _step('illegal', 'zero', 'illegal'),
        _step('all_one', 'all_one', 'all_one'),
    ], ['multistep', 'zero_no_write_step']),
    _case('multistep_model', 'multistep', 32, 896, 37, [
        _step('sparse', 'sparse', 'sparse'),
        _step('zero', 'zero', 'zero'),
        _step('neg_mix', 'neg_mix', 'neg_mix'),
        _step('zero', 'zero', 'all_one'),
        _step('all_one', 'all_one', 'all_one'),
    ], ['multistep', 'zero_no_write_step', 'negative_values']),
    # --- negative T / m_recv: loops skipped, no read/write
    _case('neg_T', 'negative_length', -1, 129, 11,
          [_step('zero', 'zero', 'all_one')], ['negative_length']),
    _case('neg_mrecv', 'negative_length', 129, -3, 5,
          [_step('all_one', 'zero', 'all_one')], ['negative_length']),
    _case('neg_both', 'negative_length', -5, -7, 99,
          [_step('zero', 'zero', 'zero')], ['negative_length', 'zero_no_write']),
    # --- multi-chunk stress (>4 x 2048 elements)
    _case('stress_T8193', 'stress', 8193, 0, 3,
          [_step('sparse', 'illegal', 'zero')], ['multi_chunk']),
    _case('stress_M9217', 'stress', 0, 9217, 8,
          [_step('zero', 'zero', 'illegal')], ['multi_chunk']),
]


def case_matrix():
    return [dict(c) for c in _CASES]


def case_by_name(name):
    for c in _CASES:
        if c['name'] == name:
            return c
    raise KeyError(name)


def case_seed(case):
    return int(hashlib.sha256(case['name'].encode('utf-8')).hexdigest()[:8], 16)


def make_step_arrays(case, step_idx):
    """Return (token, relay, route) int32 numpy arrays for one step."""
    st = case['steps'][step_idx]
    base = case_seed(case) + step_idx * 1009
    nt = max(int(case['T']), 0)
    nm = max(int(case['m_recv']), 0)
    token = make_values(st['token'], nt, base + 11)
    relay = make_values(st['relay'], nt, base + 23)
    route = make_values(st['route'], nm, base + 37)
    return token, relay, route


def oracle(case):
    """Compute exact expected bad_combine trajectory and fixture digests."""
    init = int(case['init'])
    steps = []
    cur = init
    total_add = 0
    prev = None
    monotonic = True
    any_neg = False
    any_illegal = False
    for i in range(len(case['steps'])):
        token, relay, route = make_step_arrays(case, i)
        tc, rc, bc = count_nonzero(token), count_nonzero(relay), count_nonzero(route)
        add = tc + rc + bc
        cur = cur + add
        total_add += add
        if prev is not None and cur < prev:
            monotonic = False
        prev = cur
        for arr in (token, relay, route):
            if arr.size:
                if np.any(arr < 0):
                    any_neg = True
                if np.any((arr != 0) & (arr != 1)):
                    any_illegal = True
        steps.append(dict(
            step=i, token_count=tc, relay_count=rc, route_count=bc, add=add,
            expected=cur, zero_no_write=(add == 0),
            input_bytes=dict(token=int(token.nbytes), relay=int(relay.nbytes), route=int(route.nbytes)),
            token_sha256=sha256_bytes(token.tobytes()),
            relay_sha256=sha256_bytes(relay.tobytes()),
            route_sha256=sha256_bytes(route.tobytes()),
        ))
    return dict(name=case['name'], cls=case['cls'], tags=list(case['tags']),
                T=int(case['T']), m_recv=int(case['m_recv']), init=init,
                steps=steps, trajectory=[s['expected'] for s in steps],
                total_add=total_add, final=steps[-1]['expected'] if steps else init,
                monotonic=monotonic, any_negative=any_neg, any_illegal=any_illegal)


def matrix_coverage():
    cases = case_matrix()
    T_vals, M_vals, patterns = set(), set(), set()
    token_only, relay_only, route_only = [], [], []
    zero_no_write, multistep, neg_length, illegal_cases, negative_cases = [], [], [], [], []
    init_vals = set()
    steps_total = 0
    for c in cases:
        T_vals.add(int(c['T']))
        M_vals.add(int(c['m_recv']))
        init_vals.add(int(c['init']))
        if len(c['steps']) > 1:
            multistep.append(c['name'])
        if int(c['T']) < 0 or int(c['m_recv']) < 0:
            neg_length.append(c['name'])
        o = oracle(c)
        steps_total += len(o['steps'])
        for i, st in enumerate(c['steps']):
            patterns.update([st['token'], st['relay'], st['route']])
        for s in o['steps']:
            if s['token_count'] > 0 and s['relay_count'] == 0 and s['route_count'] == 0:
                token_only.append('%s:%d' % (c['name'], s['step']))
            if s['relay_count'] > 0 and s['token_count'] == 0 and s['route_count'] == 0:
                relay_only.append('%s:%d' % (c['name'], s['step']))
            if s['route_count'] > 0 and s['token_count'] == 0 and s['relay_count'] == 0:
                route_only.append('%s:%d' % (c['name'], s['step']))
            if s['add'] == 0 and s['expected'] == int(c['init']):
                zero_no_write.append('%s:%d' % (c['name'], s['step']))
        if o['any_illegal']:
            illegal_cases.append(c['name'])
        if o['any_negative']:
            negative_cases.append(c['name'])
    return dict(
        root_cases=len(cases), steps=steps_total, outputs=steps_total * 2,
        T_values=sorted(T_vals), m_recv_values=sorted(M_vals), patterns=sorted(patterns),
        token_only=token_only, relay_only=relay_only, route_only=route_only,
        zero_no_write=zero_no_write, multistep=multistep, negative_length=neg_length,
        illegal_cases=illegal_cases, negative_cases=negative_cases,
        init_values=sorted(init_vals),
        required_T_covered=set(REQUIRED_T).issubset(T_vals),
        required_M_covered=set(REQUIRED_M).issubset(M_vals),
        required_patterns_covered=set(REQUIRED_PATTERNS).issubset(patterns),
        has_token_only=bool(token_only), has_relay_only=bool(relay_only), has_route_only=bool(route_only),
        has_zero_no_write=bool(zero_no_write), has_multistep=bool(multistep),
        has_negative_length=bool(neg_length), has_illegal=bool(illegal_cases),
        has_negative=bool(negative_cases),
    )


def coverage_errors(cov):
    errs = []
    if not cov['required_T_covered']:
        errs.append('required_T_missing want=%r got=%r' % (list(REQUIRED_T), cov['T_values']))
    if not cov['required_M_covered']:
        errs.append('required_m_recv_missing want=%r got=%r' % (list(REQUIRED_M), cov['m_recv_values']))
    if not cov['required_patterns_covered']:
        errs.append('required_patterns_missing want=%r got=%r' % (list(REQUIRED_PATTERNS), cov['patterns']))
    for key in ('has_token_only', 'has_relay_only', 'has_route_only', 'has_zero_no_write',
                'has_multistep', 'has_negative_length', 'has_illegal', 'has_negative'):
        if not cov[key]:
            errs.append(key + '_false')
    if len(cov['init_values']) < 3:
        errs.append('init_values_too_few=%r' % cov['init_values'])
    return errs


if __name__ == '__main__':
    import json
    import sys
    cov = matrix_coverage()
    errs = coverage_errors(cov)
    print(json.dumps(dict(schema=SCHEMA, coverage=cov, errors=errs,
                          pins=dict(base=PIN_BASE, candidate=CANDIDATE)), indent=2))
    sys.exit(0 if not errs else 1)
