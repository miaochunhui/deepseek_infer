#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W1 direct dispatch-side kernel device test (run only inside the exclusive NPU window).

Executes the real _C kernels and compares device buffers with the host oracle in
w1_dispatch_model.py:
  * sender: old ub_tn_dispatch_prep(board>=0) + ub_tn_direct_dispatch_sender
  * expand: old ub_tn_dispatch_prep(board<0) + ub_tn_direct_dispatch_expand
  * back_meta: crafted recv_pad extensions + ub_direct_back_meta

--check-only performs no NPU/torch import (used by preflight).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w1_dispatch_model as model      # noqa: E402
import w1_dispatch_cases as cases      # noqa: E402

DEFAULT_FORK = '/home/mch/dev/bench-noub/perf-curve-20261215/p2-w1-direct/forks/DeepEP-direct-visfix2'
H, M, ROW_BYTES = cases.H, cases.M, cases.ROW_BYTES


def select_cases(quick=False, only=None):
    s = cases.sender_cases()
    e = cases.expand_cases()
    b = cases.back_meta_cases()
    out = []
    if quick:
        want = {'sender_T4_mixed_b0', 'expand_T4_mixed_real0', 'expand_T8_boundary_real1',
                'back_meta_small_shuffled', 'back_meta_all_invalid_neg',
                'back_meta_valid_bit_byte_packing', 'back_meta_bad_ext_rid_kind_neg',
                'back_meta_max_mrecv896'}
        out = [c for c in s + e + b if c['name'] in want]
    else:
        out = s + e + b
    if only:
        out = [c for c in out if only in c['name']]
    return out


def check_only():
    n = 0
    for c in select_cases(False, None):
        if c['kind'] == 'sender':
            rk, meta = model.expected_sender(c['topk_idx'], c['E'], c['E_r'], c['board'], c['S'], n=c['n'])
            assert len(rk) == c['n'] == len(c['topk_idx']) == c['T'] * c['K']
            assert all(x in (0, 1, 2) for x in rk)
        elif c['kind'] == 'expand':
            tw, meta = model.expected_expand(c['recv_idx'], c['E'], c['E_r'], c['board'], c['S'], n=c['n'])
            assert len(tw) == c['n'] == len(c['recv_idx']) == c['T'] * c['K']
            assert all(x in (0, 1) for x in tw)
            assert c['board'] == -(c['real_board'] + 1)
            errs = model.validate_twin_need_coverage(c['recv_idx'], tw, c['E'], c['E_r'], c['S'], c['real_board'], n=c['n'])
            assert errs == []
        else:
            rid, kind = model.expected_back_meta(c['ext_rows'], c['perm'], c['order_back'],
                                                 c['valid_bytes'], c['m_recv'], c['n'])
            assert len(rid) == len(kind) == c['m_recv']
        n += 1
    print('W1_DISPATCH_DEVICE_CHECK_ONLY cases=%d matrix=%r verdict=PASS' % (n, cases.matrix_counts()))
    return 0


def _npu_imports(fork):
    import torch
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:  # pragma: no cover - device-only path
        raise RuntimeError('torch_npu import failed: %s' % exc)
    if not torch.npu.is_available():
        raise RuntimeError('NPU is not available; run inside the authorized device window')
    if fork not in sys.path:
        sys.path.insert(0, fork)
    deep_ep_dir = os.path.join(fork, 'deep_ep')
    if not os.path.isdir(deep_ep_dir):
        raise RuntimeError('FORK does not contain deep_ep: ' + fork)
    from deep_ep import _C
    return torch, _C


def _sync(torch):
    torch.npu.synchronize()


def _alloc_old_prep_hand(torch, dev, T, n):
    payload = T * H * 2
    nbytes = payload + n * 8 + n * 4
    words = (nbytes + 3) // 4
    return torch.zeros(words, dtype=torch.int32, device=dev)


def run_sender(torch, _C, c):
    import numpy as np
    n, K, T = c['n'], c['K'], c['T']
    dev = torch.device('npu')
    N = max(1, n)
    x = torch.full((max(T, 1), H), 1.0, dtype=torch.bfloat16, device=dev)
    topk_idx = torch.tensor(c['topk_idx'], dtype=torch.int64, device=dev)
    topk_w = torch.ones(N, dtype=torch.float32, device=dev)
    # Extra sentinel rows after n verify no write past n.
    own = torch.full((N + 2, ROW_BYTES), 0xCC, dtype=torch.uint8, device=dev)
    hand_compact = _alloc_old_prep_hand(torch, dev, max(T, 1), N)
    rem_valid = torch.empty(N, dtype=torch.bool, device=dev)
    rem_tok = torch.empty(N, dtype=torch.int64, device=dev)
    _C.ub_tn_dispatch_prep(x.data_ptr(), topk_idx.data_ptr(), topk_w.data_ptr(),
                           hand_compact.data_ptr(), own.data_ptr(),
                           rem_valid.data_ptr(), rem_tok.data_ptr(),
                           n, K, T, H, M, c['E'], c['E_r'], c['E_half'], c['board'], c['S'],
                           min(56, N))
    _sync(torch)
    own_pre = own.clone()
    rk = torch.full((N + 4,), 0xAA, dtype=torch.uint8, device=dev)
    _C.ub_tn_direct_dispatch_sender(topk_idx.data_ptr(), own.data_ptr(), rk.data_ptr(),
                                    n, K, T, H, M, c['E'], c['E_r'], c['board'], c['S'],
                                    c['num_blocks'])
    _sync(torch)
    pre = own_pre.cpu().numpy().reshape(N + 2, ROW_BYTES)
    post = own.cpu().numpy().reshape(N + 2, ROW_BYTES)
    rkc = rk.cpu().numpy()
    exp_rk, exp_meta = model.expected_sender(c['topk_idx'], c['E'], c['E_r'], c['board'], c['S'], n=n)
    if not np.array_equal(rkc[:n], np.array(exp_rk, dtype=np.uint8)):
        raise AssertionError('route_kind mismatch')
    if not np.all(rkc[n:] == 0xAA):
        raise AssertionError('route_kind sentinel written past n')
    for r in range(n):
        if not np.array_equal(post[r, :model.EXT_ABS_OFF], pre[r, :model.EXT_ABS_OFF]):
            raise AssertionError('own row %d prefix/old tail modified' % r)
        if not np.array_equal(post[r, model.EXT_ABS_OFF + model.EXT_BYTES:],
                              pre[r, model.EXT_ABS_OFF + model.EXT_BYTES:]):
            raise AssertionError('own row %d suffix modified' % r)
        exp_ext = np.frombuffer(model.ext_bytes(r, exp_meta[r]['kind'], exp_meta[r]['need']),
                                dtype=np.uint8)
        if not np.array_equal(post[r, model.EXT_ABS_OFF:model.EXT_ABS_OFF + model.EXT_BYTES], exp_ext):
            print('DIAG sender case=%s row=%d topk=%r rk=%d' % (c['name'], r, c['topk_idx'][r], int(exp_rk[r])), flush=True)
            print('DIAG exp=%s' % exp_ext.tobytes().hex(), flush=True)
            print('DIAG got=%s' % post[r, model.EXT_ABS_OFF:model.EXT_ABS_OFF + model.EXT_BYTES].tobytes().hex(), flush=True)
            print('DIAG pre=%s' % pre[r, model.EXT_ABS_OFF:model.EXT_ABS_OFF + model.EXT_BYTES].tobytes().hex(), flush=True)
            raise AssertionError('own row %d ext mismatch' % r)
    for r in range(n, N + 2):
        if not np.array_equal(post[r], pre[r]):
            raise AssertionError('sentinel row %d modified' % r)
    return 'rows=%d route_kind=exact ext=exact old_tail=preserved' % n


def run_expand(torch, _C, c):
    import numpy as np
    n, K, T = c['n'], c['K'], c['T']
    dev = torch.device('npu')
    N = max(1, n)
    recv_x = torch.full((max(T, 1), H), 1.0, dtype=torch.bfloat16, device=dev)
    recv_idx = torch.tensor(c['recv_idx'], dtype=torch.int64, device=dev)
    recv_w = torch.ones(N, dtype=torch.float32, device=dev)
    recv_hand = torch.full((N + 2, ROW_BYTES), 0xCC, dtype=torch.uint8, device=dev)
    own_dummy = torch.empty((N + 2, ROW_BYTES), dtype=torch.uint8, device=dev)
    rem_valid = torch.empty(N, dtype=torch.bool, device=dev)
    rem_tok = torch.empty(N, dtype=torch.int64, device=dev)
    _C.ub_tn_dispatch_prep(recv_x.data_ptr(), recv_idx.data_ptr(), recv_w.data_ptr(),
                           recv_hand.data_ptr(), own_dummy.data_ptr(),
                           rem_valid.data_ptr(), rem_tok.data_ptr(),
                           n, K, T, H, M, c['E'], c['E_r'], c['E_half'], c['board'], c['S'],
                           min(56, N))
    _sync(torch)
    pre_hand = recv_hand.clone()
    tw = torch.full((N + 4,), 0xAA, dtype=torch.uint8, device=dev)
    _C.ub_tn_direct_dispatch_expand(recv_idx.data_ptr(), recv_hand.data_ptr(), tw.data_ptr(),
                                    n, K, T, H, M, c['E'], c['E_r'], c['board'], c['S'],
                                    c['num_blocks'])
    _sync(torch)
    pre = pre_hand.cpu().numpy().reshape(N + 2, ROW_BYTES)
    post = recv_hand.cpu().numpy().reshape(N + 2, ROW_BYTES)
    twc = tw.cpu().numpy()
    exp_tw, exp_meta = model.expected_expand(c['recv_idx'], c['E'], c['E_r'], c['board'], c['S'], n=n)
    if not np.array_equal(twc[:n], np.array(exp_tw, dtype=np.uint8)):
        raise AssertionError('twin_need mismatch')
    if not np.all(twc[n:] == 0xAA):
        raise AssertionError('twin_need sentinel written past n')
    for r in range(n):
        if not np.array_equal(post[r, :model.EXT_ABS_OFF], pre[r, :model.EXT_ABS_OFF]):
            raise AssertionError('recv_hand row %d prefix/old tail modified' % r)
        exp_ext = np.frombuffer(model.ext_bytes(r, exp_meta[r]['kind'], exp_meta[r]['need']),
                                dtype=np.uint8)
        if not np.array_equal(post[r, model.EXT_ABS_OFF:model.EXT_ABS_OFF + model.EXT_BYTES], exp_ext):
            raise AssertionError('recv_hand row %d ext mismatch' % r)
    for r in range(n, N + 2):
        if not np.array_equal(post[r], pre[r]):
            raise AssertionError('sentinel row %d modified' % r)
    errs = model.validate_twin_need_coverage(c['recv_idx'], twc[:n], c['E'], c['E_r'], c['S'],
                                             c['real_board'], n=n)
    if errs:
        raise AssertionError('twin_need coverage mismatch: %r' % errs[:3])
    return 'rows=%d twin_need=exact ext=exact coverage_gate=ok' % n


def run_back_meta(torch, _C, c):
    import numpy as np
    m, n = c['m_recv'], c['n']
    dev = torch.device('npu')
    rows = [bytearray([0xCC]) * ROW_BYTES for _ in range(m + 2)]
    for r in range(m):
        row = rows[r]
        # Decoy old tail; kernel must read only the 64 B extension.
        row[model.OLD_TAIL_ABS:model.OLD_TAIL_ABS + 16] =             bytearray(__import__('struct').pack('<iI', 0, 2)) + bytearray(8)
        erid, ekind = c['ext_rows'][r]
        model.write_ext(row, H, erid, ekind, 0)
    arr_cpu = np.frombuffer(b''.join(bytes(x) for x in rows), dtype=np.uint8).reshape(m + 2, ROW_BYTES).copy()
    recv_pad = torch.from_numpy(arr_cpu).to(dev)
    vb = c['valid_bytes']
    if len(vb) % 4:
        vb = vb + bytes(4 - (len(vb) % 4))
    perm = torch.tensor(c['perm'], dtype=torch.int64, device=dev)
    order_back = torch.tensor(c['order_back'], dtype=torch.int64, device=dev)
    valid_back = torch.tensor(list(vb), dtype=torch.uint8, device=dev)
    rid_back = torch.full((m + 3,), 0x55555555, dtype=torch.int32, device=dev)
    kind_back = torch.full((m + 3,), 0x55555555, dtype=torch.int32, device=dev)
    _C.ub_direct_back_meta(recv_pad.data_ptr(), perm.data_ptr(), order_back.data_ptr(),
                           valid_back.data_ptr(), rid_back.data_ptr(), kind_back.data_ptr(),
                           m, n, H, M)
    _sync(torch)
    got_rid = rid_back.cpu().numpy()
    got_kind = kind_back.cpu().numpy()
    exp_rid, exp_kind = model.expected_back_meta(c['ext_rows'], c['perm'], c['order_back'], vb, m, n)
    if not np.array_equal(got_rid[:m], np.array(exp_rid, dtype=np.int32)):
        raise AssertionError('rid_back mismatch')
    if not np.array_equal(got_kind[:m], np.array(exp_kind, dtype=np.int32)):
        raise AssertionError('kind_back mismatch')
    if not np.all(got_rid[m:] == 0x55555555) or not np.all(got_kind[m:] == 0x55555555):
        raise AssertionError('rid_back/kind_back sentinel written past m_recv')
    if not np.array_equal(recv_pad.cpu().numpy(), arr_cpu):
        raise AssertionError('back_meta modified recv_pad')
    return 'm_recv=%d n=%d fail_closed=%d sentinels=ok' % (m, n, sum(1 for x in exp_rid if x < 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--only', default=None)
    ap.add_argument('--fork', default=os.environ.get('W1_FORK', DEFAULT_FORK))
    args = ap.parse_args()
    if args.check_only:
        return check_only()
    cs = select_cases(bool(args.quick and not args.full), args.only)
    torch, _C = _npu_imports(args.fork)
    t0 = time.time()
    passed = 0
    for c in cs:
        kind = c['kind']
        if kind == 'sender':
            detail = run_sender(torch, _C, c)
        elif kind == 'expand':
            detail = run_expand(torch, _C, c)
        else:
            detail = run_back_meta(torch, _C, c)
        passed += 1
        print('PASS device:%s: %s' % (c['name'], detail), flush=True)
    print('W1_DISPATCH_DEVICE_TEST verdict=PASS cases=%d elapsed_s=%.2f fork=%s' % (
        passed, time.time() - t0, args.fork))
    return 0


if __name__ == '__main__':
    sys.exit(main())
