#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Device parity runner for P1 compact-hand dispatch_prep (old full-hand vs new compact+expand)."""
import argparse, hashlib, json, os, platform, socket, sys, time
import numpy as np

H, K, E, E_r, E_half, S, BOARD = 5120, 6, 416, 52, 208, 4, 0
M = (H + 8 + 255) // 256 * 256
ROW_BYTES = M * 2
CASES = [
    ('T4_mixed_b0', 4, 'mixed', 0, 1, 5101),
    ('T8_invalid_b1', 8, 'invalid', 1, 0, 5102),
    ('T16_mixed_b0', 16, 'mixed', 0, 1, 5103),
    ('T16_edges_b0', 16, 'edges', 0, 1, 5104),
    ('T32_mixed_b0', 32, 'mixed', 0, 1, 5105),
    ('T32_valid_b1', 32, 'valid', 1, 0, 5106),
]


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def list_cache(root):
    cd = os.path.join(root, 'cache')
    return sorted(os.listdir(cd)) if os.path.isdir(cd) else []


def prod_snap():
    root = os.path.join(os.environ.get('HOME', '/home/mch'), '.dj', 'cache')
    return sorted(os.listdir(root)) if os.path.isdir(root) else []


def fail(msg, mp, man):
    man['verdict'] = 'FAIL'; man['error'] = str(msg); man['ts_end'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    json.dump(man, open(mp, 'w'), indent=2, ensure_ascii=False)
    print('COMPACT_PARITY_ARM verdict=FAIL reason=' + json.dumps(str(msg), ensure_ascii=False), flush=True)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['old', 'new'])
    ap.add_argument('--label', required=True)
    ap.add_argument('--fork', required=True)
    ap.add_argument('--expect-hpp-sha', required=True)
    ap.add_argument('--expect-py-sha', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, 'manifest.json')
    man = dict(schema='p1-compact-hand-parity-v1', mode=a.mode, label=a.label, ts_start=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               host=socket.gethostname(), platform=platform.platform(), argv=sys.argv, cases=[], verdict='FAIL')
    json.dump(man, open(mp, 'w'), indent=2)
    ec = os.environ.get('EP_JIT_CACHE_DIR', '')
    if not ec or ':' in ec:
        fail('EP_JIT_CACHE_DIR must be one isolated root', mp, man)
    cr = os.path.realpath(ec)
    if cr == '/home/mch/.dj' or cr.startswith('/home/mch/.dj/'):
        fail('EP_JIT_CACHE_DIR must not be production ~/.dj', mp, man)
    before = list_cache(cr)
    if before:
        fail('EP_JIT_CACHE_DIR must be fresh empty: %r' % (before[:5],), mp, man)
    pb = prod_snap()
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(a.device)
    import deep_ep
    from deep_ep import _C
    fork = os.path.realpath(a.fork)
    ff = os.path.realpath(deep_ep.__file__)
    if not ff.startswith(fork + os.sep):
        fail('deep_ep not loaded from fork', mp, man)
    pkg = os.path.dirname(ff)
    hpp = os.path.join(pkg, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_tn.hpp')
    py = os.path.join(pkg, 'buffers', 'ub_ep.py')
    hs, ps = sha_file(hpp), sha_file(py)
    if hs != a.expect_hpp_sha: fail('hpp sha mismatch %s' % hs, mp, man)
    if ps != a.expect_py_sha: fail('py sha mismatch %s' % ps, mp, man)
    man.update(dict(fork=fork, deep_ep_file=ff, hpp_sha=hs, py_sha=ps))

    def to_u8(arr):
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8)).to(torch.device('npu', a.device)).contiguous()

    def to_i64(arr):
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int64)).to(torch.device('npu', a.device)).contiguous()

    def b(t):
        return t.detach().cpu().contiguous().numpy().tobytes()

    def write_case(name, params, ins, outb):
        shas = {}
        files = {}
        for k, v in outb.items():
            fn = '%s.%s.bin' % (name, k)
            open(os.path.join(a.out, fn), 'wb').write(v)
            files[k] = fn
            shas[k] = sha_bytes(v)
        man['cases'].append(dict(name=name, params=params, input_sha256={k: sha_bytes(v) for k, v in ins.items()}, files=files, output_sha256=shas))
        json.dump(man, open(mp, 'w'), indent=2)
        print('[%s] %s' % (a.label, name), flush=True)

    for name, T, mode, own_board, peer_board, seed in CASES:
        n = T * K
        rng = np.random.default_rng(seed)
        if mode == 'mixed':
            idx = rng.integers(-2, E + 6, size=n, dtype=np.int64)
        elif mode == 'valid':
            idx = rng.integers(0, E, size=n, dtype=np.int64)
        elif mode == 'invalid':
            idx = np.full(n, -1, dtype=np.int64); idx[::3] = -7
        else:
            vals = np.array([0, E_r - 1, E_r, 2 * E_r, E_half - 1, E_half, E - 1, E, E + 5, -1, -3], dtype=np.int64)
            idx = vals[np.arange(n) % len(vals)]
        x = rng.integers(0, 256, size=(T * H * 2,), dtype=np.uint8)
        w = rng.integers(0, 256, size=(n * 4,), dtype=np.uint8)
        expected_compact = x.tobytes() + idx.tobytes() + w.tobytes()
        x_d, idx_d, w_d = to_u8(x), to_i64(idx), to_u8(w)
        payload_bytes = T * H * 2
        ins = dict(x=x.tobytes(), idx=idx.tobytes(), w=w.tobytes(),
                   compact_expected=expected_compact)
        if a.mode == 'old':
            hand_buf = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            own_buf = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            rv_buf = to_u8(np.zeros(n, dtype=np.uint8))
            rt_buf = to_i64(np.zeros(n, dtype=np.int64))
            hand_peer = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            own_peer = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            rv_peer = to_u8(np.zeros(n, dtype=np.uint8))
            rt_peer = to_i64(np.zeros(n, dtype=np.int64))
            nb = min(56, n)
            _C.ub_tn_dispatch_prep(int(x_d.data_ptr()), int(idx_d.data_ptr()), int(w_d.data_ptr()),
                                   int(hand_buf.data_ptr()), int(own_buf.data_ptr()),
                                   int(rv_buf.data_ptr()), int(rt_buf.data_ptr()),
                                   n, K, T, H, M, E, E_r, E_half, own_board, S, nb)
            _C.ub_tn_dispatch_prep(int(x_d.data_ptr()), int(idx_d.data_ptr()), int(w_d.data_ptr()),
                                   int(hand_peer.data_ptr()), int(own_peer.data_ptr()),
                                   int(rv_peer.data_ptr()), int(rt_peer.data_ptr()),
                                   n, K, T, H, M, E, E_r, E_half, peer_board, S, nb)
            torch.npu.synchronize()
            outb = dict(own=b(own_buf), hand=b(hand_peer), rem_valid=b(rv_buf), rem_tok=b(rt_buf), compact=expected_compact)
        else:
            cw = (T * H * 2 + n * 8 + n * 4) // 4
            compact = torch.zeros((cw,), dtype=torch.int32, device=torch.device('npu', a.device))
            hand_buf = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            own_buf = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            rv_buf = to_u8(np.zeros(n, dtype=np.uint8))
            rt_buf = to_i64(np.zeros(n, dtype=np.int64))
            nb = min(56, n)
            _C.ub_tn_dispatch_prep(int(x_d.data_ptr()), int(idx_d.data_ptr()), int(w_d.data_ptr()),
                                   int(compact.data_ptr()), int(own_buf.data_ptr()),
                                   int(rv_buf.data_ptr()), int(rt_buf.data_ptr()),
                                   n, K, T, H, M, E, E_r, E_half, own_board, S, nb)
            recv_hand = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            own_scratch = to_u8(np.zeros(n * ROW_BYTES, dtype=np.uint8))
            rv_scratch = to_u8(np.zeros(n, dtype=np.uint8))
            rt_scratch = to_i64(np.zeros(n, dtype=np.int64))
            base = int(compact.data_ptr())
            _C.ub_tn_dispatch_prep(base, base + payload_bytes, base + payload_bytes + n * 8,
                                   int(recv_hand.data_ptr()), int(own_scratch.data_ptr()),
                                   int(rv_scratch.data_ptr()), int(rt_scratch.data_ptr()),
                                   n, K, T, H, M, E, E_r, E_half, -(peer_board + 1), S, nb)
            torch.npu.synchronize()
            compact_bytes = compact.detach().cpu().contiguous().numpy().tobytes()
            outb = dict(own=b(own_buf), hand=b(recv_hand), rem_valid=b(rv_buf), rem_tok=b(rt_buf), compact=compact_bytes)
        write_case(name, dict(T=T, K=K, n=n, H=H, M=M, E=E, E_r=E_r, E_half=E_half, own_board=own_board, peer_board=peer_board, mode=mode),
                   ins, outb)
        del x_d, idx_d, w_d
    after = list_cache(cr); new = [e for e in after if e not in set(before)]
    pa = prod_snap(); pnew = [e for e in pa if e not in set(pb)]
    man.update(dict(ts_end=time.strftime('%Y-%m-%dT%H:%M:%S%z'), verdict='PASS', cache_new_entries=new, prod_dj_new=pnew))
    if pnew: fail('production ~/.dj changed', mp, man)
    if not any(e.startswith('ub_tn_dispatch_prep.') for e in new):
        fail('missing compiled prep cache entry: %r' % (new,), mp, man)
    json.dump(man, open(mp, 'w'), indent=2, ensure_ascii=False)
    print('COMPACT_PARITY_ARM label=%s mode=%s verdict=PASS cases=%d' % (a.label, a.mode, len(man['cases'])), flush=True)


if __name__ == '__main__':
    main()
