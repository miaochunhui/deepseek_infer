#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2-2 combine_final persistent device parity/microbench case matrix + CPU oracle.

Pure host-side (numpy only; no torch/NPU imports).  Used by the device runner,
the comparator and the host selftest so all three share one pre-registered contract.
"""
import hashlib
import numpy as np

SCHEMA = 'w2-2-device-parity-v1'
H = 5120
K = 6
META_BYTES = 64
LAYER_US_GATE = 45.0
TARGET_LAYER_US = (12.5, 30.0)
PARITY_CHUNK_BYTES = 64
TIERS = {4: (36, 144, 24), 8: (70, 280, 48), 16: (101, 404, 96), 32: (224, 896, 192)}

# Baseline DeepEP-direct-visfix2 pins (unchanged by the W2-2 patch).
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
CANDIDATE = dict(
    header_sha='b035a77607ad9d6961e9dfd57ad5a74c8d503464ab91f1a7961ea35668bd5389',
    probe_sha='8b0482bdd6b5bf3a712df3b905c692610f71835deee1341d0ffa3f2fe62b48ab',
    patch_sha='ed1a86629b46b75a6752d51278dfa6b64ad615b765d43a9dd79c5f38ea85d8af',
)

PREREG = dict(
    parity='byte-exact: y_out bytes, token_err int32 bytes, bad_combine int64 bytes, 0 byte diff',
    chunk64='every 64-byte stripe of y_out and token_err byte-identical between env=0 and env=1',
    env0='UB950_EP_COMBINE_DIRECT=1 UB950_EP_COMB_FINAL_PERSISTENT=0 (baseline direct kernel)',
    env1='UB950_EP_COMBINE_DIRECT=1 UB950_EP_COMB_FINAL_PERSISTENT=1 (persistent candidate)',
    graph='capture+replay must PASS and replay bytes == eager bytes == oracle bytes',
    multistep='3 monotonic epochs (e, e+1, e+2), each step byte-exact vs oracle and between envs',
    microbench='same window/fork/geometry T=32,K=6,H=5120,bias=2: 5 batches x 200 launches, median per-layer us; env=1 <= 45.0 us gate (target 12.5-30 us is informational only)',
    errors='fault cases must produce token_err==oracle and bad_combine==token_err.sum(); env=0/1 identical',
    cache='each arm fresh EP_JIT_CACHE_DIR under OUT; production ~/.dj/cache entries added/removed == 0',
    abba='only after device window PASS: N=32 8-rank gate5 A1(env0)->B1(env1)->B2(env1)->A2(env0), 3 repeats/arm, driftA/B<=0.5%, floor=max(0.5ms,1%*A_mean), pair1>0 and pair2>0',
)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def bf16_round(f32):
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7fff + lsb) >> 16).astype(np.uint16)


def bf16_to_f32(u16):
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def slot_stride(hidden=H):
    return int(hidden) * 2 + META_BYTES


def _base(name, T, C, m_recv, n, cls, bias_mode, inject, tags, steps=1, expected_err_min=0):
    return dict(name=name, T=int(T), C=int(C), m_recv=int(m_recv), n=int(n), K=K,
                cls=cls, bias_mode=int(bias_mode), inject=inject, tags=list(tags),
                steps=int(steps), expected_err_min=int(expected_err_min), seed=0)


def case_matrix():
    cases = []
    for T, (C, m_recv, n) in TIERS.items():
        g = ['T%d' % T, 'geom_C%d_m%d_n%d' % (C, m_recv, n)]
        cases.append(_base('T%d_bias0_parity' % T, T, C, m_recv, n, 'parity', 0, 'none', g + ['bias0']))
        cases.append(_base('T%d_bias1_parity' % T, T, C, m_recv, n, 'parity', 1, 'none', g + ['bias1']))
        cases.append(_base('T%d_bias2_parity' % T, T, C, m_recv, n, 'parity', 2, 'none', g + ['bias2']))
        for inj in ('bad_seq', 'bad_rid', 'bad_kind', 'bad_flags', 'invalid_route', 'bad_status'):
            cls = 'neg'
            cases.append(_base('T%d_%s' % (T, inj), T, C, m_recv, n, cls, 1 if inj != 'bad_status' else 2,
                               inj, g + ['neg', inj], expected_err_min=1))
        cases.append(_base('T%d_graph_replay' % T, T, C, m_recv, n, 'graph', 1, 'none', g + ['graph', 'replay']))
        cases.append(_base('T%d_multistep_epoch' % T, T, C, m_recv, n, 'multistep', 2, 'none',
                           g + ['multistep', 'epoch'], steps=3))
    cases.append(_base('T4_short_n_rid_ge_n', 4, 36, 144, 20, 'neg', 0, 'none',
                       ['T4', 'neg', 'short_n', 'rid_ge_n'], expected_err_min=1))
    return cases


def case_by_name():
    return {c['name']: c for c in case_matrix()}


def expanded_names(case):
    if case['cls'] == 'multistep' and case['steps'] > 1:
        return ['%s__e%d' % (case['name'], i) for i in range(case['steps'])]
    return [case['name']]


def all_output_names():
    out = []
    for c in case_matrix():
        out.extend(expanded_names(c))
    return out


def matrix_counts():
    cs = case_matrix()
    return dict(root_cases=len(cs), output_entries=len(all_output_names()),
                parity=sum(1 for c in cs if c['cls'] == 'parity'),
                neg=sum(1 for c in cs if c['cls'] == 'neg'),
                graph=sum(1 for c in cs if c['cls'] == 'graph'),
                multistep=sum(1 for c in cs if c['cls'] == 'multistep'))


def _mix_route(rng, n):
    rk = np.zeros(n, dtype=np.uint8)
    for rid in range(n):
        m = rid % 6
        rk[rid] = 1 if m in (0, 1, 4) else (2 if m in (2, 5) else 0)
    return rk


def _pack_slot(buf, rid, seq, ridv, brank, kind, flags, payload_u16):
    stride = slot_stride(H)
    off = rid * stride
    buf[off:off + H * 2] = np.frombuffer(payload_u16.tobytes(), dtype=np.uint8)
    meta = off + H * 2
    buf[meta:meta + 64] = 0
    buf[meta + 0:meta + 8] = np.frombuffer(np.array([seq], dtype='<u8').tobytes(), dtype=np.uint8)
    buf[meta + 8:meta + 12] = np.frombuffer(np.array([ridv], dtype='<u4').tobytes(), dtype=np.uint8)
    src = (int(brank) & 0xFFFF) | ((int(kind) & 0xFFFF) << 16)
    buf[meta + 12:meta + 16] = np.frombuffer(np.array([src], dtype='<u4').tobytes(), dtype=np.uint8)
    buf[meta + 16:meta + 20] = np.frombuffer(np.array([flags], dtype='<u4').tobytes(), dtype=np.uint8)


def make_inputs(case, epoch):
    """Build deterministic host inputs for one root case / one epoch."""
    T, n, Hh, bias_mode, inj = case['T'], case['n'], H, case['bias_mode'], case['inject']
    rng = np.random.default_rng(22000 + T * 1000 + sum(ord(ch) for ch in case['name']) + int(epoch))
    payload = bf16_round(rng.normal(0.0, 0.5, size=(n, Hh)).astype(np.float32))
    route_kind = _mix_route(rng, n)
    local_slot = np.zeros(n * slot_stride(Hh), dtype=np.uint8)
    for rid in range(n):
        _pack_slot(local_slot, rid, epoch, rid, 1, 1, 1, payload[rid])
    # remote_part = [T*H fp32 payload | T*8 status]
    remote = np.zeros(T * Hh * 4 + T * 8, dtype=np.uint8)
    rpayload = rng.normal(0.0, 0.5, size=(T, Hh)).astype(np.float32)
    remote[:T * Hh * 4] = np.frombuffer(rpayload.tobytes(), dtype=np.uint8)
    status = np.zeros(T, dtype=np.uint64)
    for t in range(T):
        toks = route_kind[t * K:(t + 1) * K]
        if np.any(toks == 2):
            status[t] = np.uint64(epoch)
    remote[T * Hh * 4:T * Hh * 4 + T * 8] = np.frombuffer(status.tobytes(), dtype=np.uint8)
    if bias_mode == 0:
        bias = np.zeros((1, Hh), dtype=np.uint16)
    elif bias_mode == 1:
        bias = bf16_round(rng.normal(0.0, 0.25, size=(1, Hh)).astype(np.float32))
    else:
        bias = bf16_round(rng.normal(0.0, 0.25, size=(T, Hh)).astype(np.float32))

    def rid_of_token(t):
        return t * K + 0

    if inj == 'bad_seq':
        t = 0
        rid = rid_of_token(t)
        _pack_slot(local_slot, rid, epoch - 1, rid, 1, 1, 1, payload[rid])
    elif inj == 'bad_rid':
        t = 0
        rid = rid_of_token(t)
        _pack_slot(local_slot, rid, epoch, rid + 1, 1, 1, 1, payload[rid])
    elif inj == 'bad_kind':
        t = 0
        rid = rid_of_token(t)
        _pack_slot(local_slot, rid, epoch, rid, 1, 2, 1, payload[rid])
    elif inj == 'bad_flags':
        t = 0
        rid = rid_of_token(t)
        _pack_slot(local_slot, rid, epoch, rid, 1, 1, 0, payload[rid])
    elif inj == 'invalid_route':
        rid = rid_of_token(0)
        route_kind[rid] = 3
    elif inj == 'bad_status':
        # token 0 has route_kind[0]=1; pick token 1 (rid 6..11 includes rk=2 at rid 8)
        t = 1
        assert any(route_kind[t * K + k] == 2 for k in range(K)), 'bad_status needs rk==2 token'
        st = status.copy(); st[t] = np.uint64(epoch - 1)
        remote[T * Hh * 4:T * Hh * 4 + T * 8] = np.frombuffer(st.tobytes(), dtype=np.uint8)
    return dict(case=case, epoch=int(epoch), T=T, K=K, n=n, H=Hh, bias_mode=bias_mode,
                payload=payload, route_kind=route_kind, local_slot=local_slot,
                remote=remote, bias_u16=bias, inject=inj)


def oracle_output(inp):
    """Exact CPU model of ub_tn_combine_final_direct_persistent_kernel + error scan."""
    T, Kk, n, Hh = inp['T'], inp['K'], inp['n'], inp['H']
    epoch = int(inp['epoch'])
    route_kind = inp['route_kind']
    local_slot = inp['local_slot']
    remote = inp['remote']
    bias = inp['bias_u16']
    stride = slot_stride(Hh)
    status_bytes = remote[T * Hh * 4:T * Hh * 4 + T * 8]
    status = np.frombuffer(status_bytes.tobytes(), dtype='<u8')
    y = np.zeros((T, Hh), dtype=np.uint16)
    token_err = np.zeros(T, dtype=np.int32)
    for t in range(T):
        err = False
        has_remote = False
        locs = []
        for k in range(Kk):
            rid = t * Kk + k
            if rid >= n:
                err = True
                break
            rk = int(route_kind[rid])
            if rk == 0:
                continue
            if rk == 1:
                off = rid * stride
                meta = off + Hh * 2
                seq = int(np.frombuffer(local_slot[meta:meta + 8].tobytes(), dtype='<u8')[0])
                srid = int(np.frombuffer(local_slot[meta + 8:meta + 12].tobytes(), dtype='<u4')[0])
                srckind = int(np.frombuffer(local_slot[meta + 12:meta + 16].tobytes(), dtype='<u4')[0])
                flags = int(np.frombuffer(local_slot[meta + 16:meta + 20].tobytes(), dtype='<u4')[0])
                skind = srckind >> 16
                if seq == epoch and srid == rid and skind == 1 and (flags & 1):
                    locs.append(rid)
                else:
                    err = True
            elif rk == 2:
                has_remote = True
            else:
                err = True
        if has_remote and int(status[t]) != epoch:
            err = True
        if err:
            token_err[t] = 1
            y[t] = 0
            continue
        acc = np.zeros(Hh, dtype=np.float32)
        for rid in locs:
            acc = acc + bf16_to_f32(inp['payload'][rid])
        if has_remote:
            acc = acc + remote[:T * Hh * 4].view(np.float32).reshape(T, Hh)[t]
        if inp['bias_mode'] == 1:
            acc = acc + bf16_to_f32(bias[0])
        elif inp['bias_mode'] == 2:
            acc = acc + bf16_to_f32(bias[t])
        y[t] = bf16_round(acc)
    bad_combine = np.array([int(token_err.sum())], dtype=np.int64)
    return dict(y_u16=y, token_err=token_err, bad_combine=bad_combine,
                counts=dict(token_err=int(token_err.sum()), bad_combine=int(token_err.sum())))


def chunk64_equal(a, b, chunk=PARITY_CHUNK_BYTES):
    """True iff both byte strings are equal and every 64-byte stripe hashes equal."""
    if len(a) != len(b) or a != b:
        return False
    for off in range(0, len(a), chunk):
        if sha256_bytes(a[off:off + chunk]) != sha256_bytes(b[off:off + chunk]):
            return False
    return True


def microbench_gate(us):
    return float(us) <= float(LAYER_US_GATE)


def gate5_abba_verdict(a1, b1, b2, a2, drift_pct_max=0.5, floor_ms=0.5, floor_pct=1.0):
    """Pure pre-registered N=32 gate5 ABBA decision (step ms values)."""
    a_mean = (a1 + a2) / 2.0
    b_mean = (b1 + b2) / 2.0
    savings_ms = a_mean - b_mean
    savings_pct = savings_ms / a_mean * 100.0 if a_mean else 0.0
    drift_a = abs(a1 - a2) / min(a1, a2) * 100.0 if min(a1, a2) else 999.0
    drift_b = abs(b1 - b2) / min(b1, b2) * 100.0 if min(b1, b2) else 999.0
    floor = max(floor_ms, floor_pct / 100.0 * a_mean)
    pair1 = a1 - b1
    pair2 = a2 - b2
    hard = drift_a <= drift_pct_max and drift_b <= drift_pct_max and pair1 > 0 and pair2 > 0
    benefit = hard and savings_ms >= floor and savings_pct >= floor_pct
    verdict = 'BENEFIT' if benefit else ('HARD_FAIL' if not hard else 'NO_BENEFIT')
    return dict(a_mean=a_mean, b_mean=b_mean, savings_ms=savings_ms,
                savings_pct=savings_pct, drift_a=drift_a, drift_b=drift_b,
                floor_ms=floor, pair1=pair1, pair2=pair2, verdict=verdict)


if __name__ == '__main__':
    import json
    import sys
    print(json.dumps(dict(schema=SCHEMA, counts=matrix_counts(),
                          gate_us=LAYER_US_GATE, pins=PIN_BASE, candidate=CANDIDATE),
                     indent=2))
    sys.exit(0)
