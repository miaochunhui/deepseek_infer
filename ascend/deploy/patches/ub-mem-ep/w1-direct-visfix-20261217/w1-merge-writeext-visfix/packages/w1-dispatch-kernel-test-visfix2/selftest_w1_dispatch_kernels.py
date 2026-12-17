#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only selftest for W1 direct dispatch-side kernels (no torch / no NPU).

Checks:
  1. ABI/layout pins: header signatures, layout constants, pybind arg lists/defaults,
     Python call arity and ABI_CONTRACT.json agree.
  2. Source gates: extension offset/zeroing/field offsets; old 32 B tail untouched;
     back_meta signed rid + unsigned kind validation; block-stride loop shape.
  3. Scalar/memory simulation parity against old ub_tn_dispatch_prep tail contract for
     sender and expand across T=4/8/16/32 tiers, boundaries, invalid routes, block counts.
  4. ub_direct_back_meta mapping including valid_back byte packing, shuffled perm/order,
     duplicate refs, OOB fail-closed, bad ext rid/kind fail-closed, m_recv=4 and 896.
  5. Capacity/sentinel checks: n<=192, m_recv<=896, no writes past logical arrays,
     sentinel rows/bytes untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w1_dispatch_model as model      # noqa: E402
import w1_dispatch_cases as cases      # noqa: E402

DEFAULT_SRC = '/home/mch/dev/bench-noub/perf-curve-20261215/p2-w1-direct/forks/DeepEP-direct-visfix2'
SRC = os.environ.get('W1_SRC', DEFAULT_SRC)
PKG = os.path.dirname(os.path.abspath(SRC))
HDR_DIR = os.path.join(SRC, 'deep_ep', 'include', 'deep_ep', 'impls', 'comm')
DIRECT_HDR = os.path.join(HDR_DIR, 'ub_ep_direct.hpp')
LAYOUT_HDR = os.path.join(HDR_DIR, 'ub_ep_direct_layout.hpp')
TN_HDR = os.path.join(HDR_DIR, 'ub_ep_tn.hpp')
SCATTER_HDR = os.path.join(HDR_DIR, 'ub_scatter.hpp')
PROBE_HDR = os.path.join(SRC, 'csrc', 'ub_ep_probe.hpp')
UB_EP_PY = os.path.join(SRC, 'deep_ep', 'buffers', 'ub_ep.py')
ABI_JSON = os.environ.get('W1_ABI_JSON') or (
    os.path.join(PKG, 'ABI_CONTRACT.json')
    if os.path.exists(os.path.join(PKG, 'ABI_CONTRACT.json'))
    else os.path.join(HERE, 'ABI_CONTRACT.json'))

EXPECTED_PINS = {
    'deep_ep/buffers/ub_ep.py': 'e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf',
    'deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp': '0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2',
    'deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp': '6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b',
    'deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp': 'd7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929',
    'deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp': 'e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0',
    'csrc/ub_ep_probe.hpp': '847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b',
}

RESULTS = []
INFO = []


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(name, cond, detail=''):
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(('PASS ' if ok else 'FAIL ') + name + (': ' + detail if detail else ''))
    return ok


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def read_text(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def kernel_param_names(src, symbol):
    needle = 'void %s_kernel(' % symbol
    i = src.find(needle)
    require(i >= 0, 'kernel symbol missing: ' + symbol)
    i += len(needle)
    depth = 1
    j = i
    while j < len(src) and depth:
        if src[j] == '(':
            depth += 1
        elif src[j] == ')':
            depth -= 1
        j += 1
    body = src[i:j - 1]
    parts = [p.strip() for p in body.split(',')]
    names = []
    for p in parts:
        m = re.search(r'([A-Za-z_][A-Za-z0-9_]*)s*$', p)
        require(m is not None, 'cannot parse kernel param: ' + p)
        names.append(m.group(1))
    return names


def pybind_arg_names(probe, name):
    needle = 'm.def("%s"' % name
    i = probe.find(needle)
    require(i >= 0, 'pybind def missing: ' + name)
    j = probe.find(');', i)
    require(j > i, 'pybind def unterminated: ' + name)
    chunk = probe[i:j]
    return re.findall(r'pybind11::arg\("([^"]+)"\)', chunk), chunk


def count_python_call_args(src, needle):
    i = src.find(needle)
    require(i >= 0, 'Python call missing: ' + needle)
    i += len(needle)
    depth = 1
    j = i
    ncommas = 0
    while j < len(src) and depth:
        ch = src[j]
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                break
        elif ch == ',' and depth == 1:
            ncommas += 1
        j += 1
    require(depth == 0, 'unbalanced call: ' + needle)
    body = src[i:j].strip()
    if not body:
        return 0
    return ncommas + 1


def static_and_abi_checks():
    for rel, want in EXPECTED_PINS.items():
        p = os.path.join(SRC, rel)
        if os.path.exists(p):
            got = sha256(p)
            INFO.append('pin %s %s match=%s' % (rel, got, got == want))
            if os.environ.get('W1_STRICT_PINS') == '1':
                check('pin:' + rel, got == want, 'got=%s want=%s' % (got, want))
        else:
            raise AssertionError('source file missing: ' + p)
    for label, p in (('direct_hdr', DIRECT_HDR), ('layout_hdr', LAYOUT_HDR), ('tn_hdr', TN_HDR),
                     ('probe_hdr', PROBE_HDR), ('ub_ep_py', UB_EP_PY), ('abi_json', ABI_JSON)):
        INFO.append('sha256 %s=%s' % (label, sha256(p)))

    direct = read_text(DIRECT_HDR)
    layout = read_text(LAYOUT_HDR)
    probe = read_text(PROBE_HDR)
    ubpy = read_text(UB_EP_PY)
    abi = json.loads(read_text(ABI_JSON))

    # Layout constants from header, cross-checked against JSON and model constants.
    def hdr_const(name):
        m = re.search(r'constexpr\s+int64_t\s+%s\s*=\s*(-?[0-9]+)\s*;' % re.escape(name), layout)
        require(m is not None, 'layout constant missing: ' + name)
        return int(m.group(1))

    ext_rel = hdr_const('kExtOff')
    ext_bytes = hdr_const('kExtBytes')
    meta_bytes = hdr_const('kMetaBytes')
    ext_rid = hdr_const('kExtRidOff')
    ext_kind = hdr_const('kExtKindOff')
    ext_need = hdr_const('kExtNeedOff')
    old_tail_end = 16
    check('layout:constants',
          ext_rel == model.EXT_REL_OFF and ext_bytes == model.EXT_BYTES and meta_bytes == 64
          and ext_rid == 0 and ext_kind == 4 and ext_need == 8 and ext_rel % 32 == 0
          and ext_rel >= old_tail_end and model.EXT_ABS_OFF + ext_bytes <= model.ROW_BYTES,
          'ext_rel=%d ext_abs=%d ext_bytes=%d meta=%d old_tail_end=%d row_bytes=%d' % (
              ext_rel, model.PAYLOAD_BYTES + ext_rel, ext_bytes, meta_bytes, old_tail_end,
              model.ROW_BYTES))
    pins = abi.get('layout_pins', {})
    check('layout:abi_pins',
          pins.get('H_prod') == 5120 and pins.get('M_prod') == 5376
          and pins.get('row_bytes_prod') == 10752 and pins.get('slot_stride_prod') == 10304
          and pins.get('ext_off') == model.EXT_ABS_OFF and pins.get('ext_bytes') == 64
          and pins.get('meta_bytes') == 64,
          'abi_ext_off=%r header_ext_abs=%d' % (pins.get('ext_off'), model.EXT_ABS_OFF))

    ifaces = abi.get('interfaces', {})
    expected = {
        'ub_tn_direct_dispatch_sender': 'ub_tn_direct_dispatch_sender_kernel',
        'ub_tn_direct_dispatch_expand': 'ub_tn_direct_dispatch_expand_kernel',
        'ub_direct_back_meta': 'ub_direct_back_meta_kernel',
    }
    for iface, kernel in expected.items():
        ent = ifaces.get(iface, {})
        # kernel_param_names appends _kernel; pass symbol without suffix.
        kargs = kernel_param_names(direct, kernel[:-len('_kernel')])
        pargs, chunk = pybind_arg_names(probe, iface)
        check('abi:kernel_args:' + iface, kargs == ent.get('kernel_args'),
              'header=%r json=%r' % (kargs, ent.get('kernel_args')))
        check('abi:pybind_args:' + iface, pargs == ent.get('pybind_args'),
              'probe=%r json=%r' % (pargs, ent.get('pybind_args')))
        defaults = ent.get('pybind_defaults', {})
        if 'num_blocks' in defaults:
            check('abi:pybind_default:' + iface,
                  'pybind11::arg("num_blocks") = %d' % defaults['num_blocks'] in chunk,
                  'want num_blocks=%d' % defaults['num_blocks'])
        arity = count_python_call_args(ubpy, '_C.' + iface + '(')
        check('abi:python_arity:' + iface,
              arity == ent.get('python_call_arity') and ent.get('python_method') == '_dispatch_static_tn',
              'python=%d json=%r method=%r' % (arity, ent.get('python_call_arity'), ent.get('python_method')))
        check('abi:status:' + iface, ent.get('status') == 'active_tn', repr(ent.get('status')))

    # Source gates: extension writers zero 64 B, use kExtOff, keep old tail; back_meta reads ext.
    for macro in ('UB_IMPL_TN_DIRECT_DISP_SENDER', 'UB_IMPL_TN_DIRECT_DISP_EXPAND', 'UB_IMPL_DIRECT_BACK_META'):
        check('source:macro:' + macro, ('#if defined(%s)' % macro) in direct)
    check('source:write_ext_ub_mte3', all(s in direct for s in (
        'row_base + H * 2 + kExtOff', 'for (int i = 0; i < 8; ++i)',
        'ub_wr64(ub + i * 8, 0ULL)',
        'ub_wr32(ub + kExtRidOff, static_cast<uint32_t>(rid))',
        'ub_wr32(ub + kExtKindOff, kind)', 'ub_wr32(ub + kExtNeedOff, need)',
        'asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);',
        'asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);',
        'asc_copy_ub2gm_align(row_base + H * 2 + kExtOff, ub, 1,',
        'asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);',
        'asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);')) and 'wr64(e + i * 8' not in direct
          and '__ubuf__ __align__(32) uint8_t ub_ext[kExtBytes];' in direct)
    check('source:sender_shape', all(s in direct for s in (
        'for (int64_t r = block_idx; r < n; r += num_blocks)',
        'const bool valid = (v >= 0) && (v < E);',
        'const uint32_t rk = is_own ? 1U : (valid ? 2U : 0U);',
        'write_ext(own + r * (M * 2), H, ub_ext, static_cast<int32_t>(r), rk, (rk == 2U) ? 1U : 0U);',
        'wr8(route_kind + r, static_cast<uint8_t>(rk));')))
    check('source:expand_shape', all(s in direct for s in (
        'const int64_t real_board = -board - 1;',
        'const bool is_rem = valid && (dest_board != real_board);',
        'write_ext(recv_hand + r * (M * 2), H, ub_ext, static_cast<int32_t>(r), is_rem ? 2U : 0U,',
        'wr8(twin_need + r, is_rem ? 1U : 0U);')))
    # visfix: SIMT reads only UB staged by MTE2; valid_back is read byte-wise; no SIMT GM asc_ldcg.
    check('source:back_meta_shape', all(s in direct for s in (
        'const uint8_t vb = ub->valid_back[j];',
        'const int64_t pos = ub->order_back[j];',
        'const int64_t r = ub->perm[pos];',
        '__ubuf__ uint8_t* e = ub->ext + r * kBackMetaExtStride;',
        'const int32_t erid = *reinterpret_cast<__ubuf__ int32_t*>(e + kExtRidOff);',
        'const uint32_t ekind = static_cast<uint32_t>(',
        'if (erid >= 0 && erid < n && (ekind == 1U || ekind == 2U))',
        'asc_stcg(rid_back + j, rid);', 'asc_stcg(kind_back + j, kind);')))
    simt_start = direct.index('void direct_back_meta_simt(')
    simt_end = direct.index('}  // namespace deep_ep_direct', simt_start)
    simt_src = direct[simt_start:simt_end]
    check('source:back_meta_simt_no_gm_ldcg', 'asc_ldcg' not in simt_src and 'vb_word' not in simt_src,
          'simt_src_len=%d' % len(simt_src))
    check('source:back_meta_mte2_staging', all(s in direct for s in (
        'asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->perm), perm, 1, perm_bytes,',
        'asc_copy_gm2ub_align(ub->ext, recv_pad + H * 2 + kExtOff,',
        'asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);',
        'struct alignas(32) DirectBackMetaUB',
        'static_assert(sizeof(DirectBackMetaUB) <= kUbBudget,')))
    # Old tail must stay outside the extension window (gap and tail untouched by write_ext).
    check('source:old_tail_non_overlap',
          model.OLD_TAIL_ABS + 16 <= model.EXT_ABS_OFF
          and model.EXT_ABS_OFF + model.EXT_BYTES <= model.ROW_BYTES,
          'old_tail=[%d,%d) ext=[%d,%d) row_bytes=%d' % (
              model.OLD_TAIL_ABS, model.OLD_TAIL_ABS + 16, model.EXT_ABS_OFF,
              model.EXT_ABS_OFF + model.EXT_BYTES, model.ROW_BYTES))
    # Old ub_tn_dispatch_prep still owns old tail only; direct header must not touch slot tail.
    tn = read_text(TN_HDR)
    check('source:old_prep_tail_layout',
          all(s in tn for s in ('wr32(orow + 0, tok);', 'wr32(orow + 4, is_own ? static_cast<int32_t>(safe % E_half) : -1);',
                                'wr32(orow + 12, 0);', 'wr32(hrow + 0, static_cast<int32_t>(r));',
                                'wr32(hrow + 4, is_rem ? static_cast<int32_t>(safe % E_half) : -1);',
                                'wr32(hrow + 12, 1);')))
    check('source:abi_flag_default_off',
          "_UB950_EP_COMBINE_DIRECT_ENV = 'UB950_EP_COMBINE_DIRECT'" in ubpy
          and 'return _env_flag_enabled(_UB950_EP_COMBINE_DIRECT_ENV, False)' in ubpy)


def run_sender_case(c):
    n, K, T, board, E, E_r, E_half, S = (c['n'], c['K'], c['T'], c['board'], c['E'],
                                          c['E_r'], c['E_half'], c['S'])
    topk = list(c['topk_idx'])
    require(len(topk) == n == T * K, 'bad geometry')
    rows = model.new_row_buffer(n + 3, model.SENTINEL)
    tails = model.apply_old_prep_sender(rows, topk, K, E, E_r, E_half, board, S)
    before = [bytes(row) for row in rows]
    rk_buf = bytearray([0xAA]) * (n + 4)
    exp_rk, exp_meta = model.expected_sender(topk, E, E_r, board, S, n=n)
    w = model.simulate_sender(rows, rk_buf, topk, n, K, T, model.H_PROD, model.M_PROD,
                              E, E_r, board, S, c['num_blocks'])
    require(w == n, 'block loop writes=%d want=%d' % (w, n))
    for r in range(n):
        exp_row = bytearray(before[r])
        model.write_ext(exp_row, model.H_PROD, r, exp_meta[r]['kind'], exp_meta[r]['need'])
        require(bytes(rows[r]) == bytes(exp_row), 'row %d mismatch' % r)
        require(bytes(rows[r][:model.EXT_ABS_OFF]) == before[r][:model.EXT_ABS_OFF],
                'row %d prefix/old-tail modified' % r)
        require(bytes(rows[r][model.EXT_ABS_OFF + model.EXT_BYTES:])
                == before[r][model.EXT_ABS_OFF + model.EXT_BYTES:], 'row %d suffix modified' % r)
        require(model.read_i32(rows[r], model.OLD_TAIL_ABS + 4) == tails[r]['lex'],
                'old lex changed row %d' % r)
        require(model.read_i32(rows[r], model.OLD_TAIL_ABS + 12) == 0, 'old origin changed')
        rk = exp_rk[r]
        t = tails[r]
        require((t['lex'] >= 0) == (rk == 1), 'old own lex vs direct kind row %d' % r)
        require(bool(t['is_rem']) == (rk == 2), 'old rem vs direct kind row %d' % r)
        require(bool(t['valid']) == (rk != 0), 'old valid vs direct kind row %d' % r)
        require(exp_meta[r]['need'] == (1 if rk == 2 else 0), 'need not tied to remote')
    for r in range(n, n + 3):
        require(bytes(rows[r]) == bytes([model.SENTINEL]) * model.ROW_BYTES, 'sentinel row %d changed' % r)
    require(bytes(rk_buf[:n]) == bytes(exp_rk), 'route_kind mismatch')
    require(bytes(rk_buf[n:]) == bytes([0xAA]) * 4, 'route_kind sentinel changed')
    return 'rows=%d unique_writes=%d old_tail_preserved=1 route_kind_exact=1 sentinels=ok' % (n, w)


def run_expand_case(c):
    n, K, T, board, real_board, E, E_r, E_half, S = (
        c['n'], c['K'], c['T'], c['board'], c['real_board'], c['E'], c['E_r'], c['E_half'], c['S'])
    recv_idx = list(c['recv_idx'])
    require(len(recv_idx) == n == T * K and board == -(real_board + 1), 'bad geometry')
    rows = model.new_row_buffer(n + 3, model.SENTINEL)
    tails = model.apply_old_prep_expand(rows, recv_idx, E, E_r, E_half, board, S)
    before = [bytes(row) for row in rows]
    tw_buf = bytearray([0xAA]) * (n + 4)
    exp_tw, exp_meta = model.expected_expand(recv_idx, E, E_r, board, S, n=n)
    w = model.simulate_expand(rows, tw_buf, recv_idx, n, K, T, model.H_PROD, model.M_PROD,
                              E, E_r, board, S, c['num_blocks'])
    require(w == n, 'block loop writes=%d want=%d' % (w, n))
    for r in range(n):
        exp_row = bytearray(before[r])
        model.write_ext(exp_row, model.H_PROD, r, exp_meta[r]['kind'], exp_meta[r]['need'])
        require(bytes(rows[r]) == bytes(exp_row), 'row %d mismatch' % r)
        require(bytes(rows[r][:model.EXT_ABS_OFF]) == before[r][:model.EXT_ABS_OFF],
                'row %d prefix/old-tail modified' % r)
        require(model.read_i32(rows[r], model.OLD_TAIL_ABS + 12) == 1, 'old origin not 1')
        t = tails[r]
        kind = exp_meta[r]['kind']
        need = exp_meta[r]['need']
        require((t['lex'] >= 0) == (kind == 2 and need == 1), 'old lex vs direct kind/need row %d' % r)
        require((kind == 2) == t['is_rem'], 'is_rem vs direct kind row %d' % r)
        require((kind == 0) == (not t['is_rem']), 'non-rem must kind=0 row %d' % r)
        require(need == (1 if t['is_rem'] else 0), 'twin_need row %d' % r)
        require(exp_tw[r] == need, 'oracle twin_need')
    for r in range(n, n + 3):
        require(bytes(rows[r]) == bytes([model.SENTINEL]) * model.ROW_BYTES, 'sentinel row changed')
    require(bytes(tw_buf[:n]) == bytes(exp_tw), 'twin_need mismatch')
    require(bytes(tw_buf[n:]) == bytes([0xAA]) * 4, 'twin_need sentinel changed')
    errs = model.validate_twin_need_coverage(recv_idx, tw_buf[:n], E, E_r, S, real_board, n=n)
    require(errs == [], 'coverage gate false positive: %r' % errs)
    mut = list(exp_tw)
    if 1 in mut:
        mut[mut.index(1)] = 0
    else:
        mut[0] = 1
    errs2 = model.validate_twin_need_coverage(recv_idx, mut, E, E_r, S, real_board, n=n)
    require(errs2, 'coverage gate did not fail loud on mutated twin_need')
    return 'rows=%d unique_writes=%d old_tail_preserved=1 twin_need_exact=1 coverage_gate=ok' % (n, w)


def run_back_meta_case(c):
    m, n = c['m_recv'], c['n']
    require(m % 4 == 0 and 1 <= m <= cases.M_RECV_MAX, 'bad m_recv')
    require(1 <= n <= cases.N_MAX, 'capacity out of contract')
    recv_rows = model.new_row_buffer(m + 2, model.SENTINEL)
    for r in range(m):
        row = recv_rows[r]
        # Decoy old-tail data that would look like a valid ext if read at the wrong offset.
        struct.pack_into('<i', row, model.OLD_TAIL_ABS + 0, 0)
        struct.pack_into('<I', row, model.OLD_TAIL_ABS + 4, 2)
        erid, ekind = c['ext_rows'][r]
        model.write_ext(row, model.H_PROD, erid, ekind, 0)
    row_snapshot = [bytes(row) for row in recv_rows]
    rid_buf = bytearray([0x55]) * ((m + 3) * 4)
    kind_buf = bytearray([0x55]) * ((m + 3) * 4)
    vb = c['valid_bytes']
    if len(vb) % 4:
        vb = vb + bytes(4 - (len(vb) % 4))
    exp_rid, exp_kind = model.expected_back_meta(c['ext_rows'], c['perm'], c['order_back'], vb, m, n)
    model.simulate_back_meta(recv_rows, c['perm'], c['order_back'], vb, rid_buf, kind_buf,
                             m, n, model.H_PROD, model.M_PROD)
    got_rid = [model.read_i32(rid_buf, j * 4) for j in range(m)]
    got_kind = [model.read_i32(kind_buf, j * 4) for j in range(m)]
    require(got_rid == exp_rid, 'rid_back mismatch')
    require(got_kind == exp_kind, 'kind_back mismatch')
    require(bytes(rid_buf[m * 4:]) == bytes([0x55]) * 12, 'rid_back sentinel changed')
    require(bytes(kind_buf[m * 4:]) == bytes([0x55]) * 12, 'kind_back sentinel changed')
    require([bytes(row) for row in recv_rows] == row_snapshot, 'back_meta modified recv_pad')
    tags = c['tags']
    if 'valid_back_zero' in tags:
        require(all(x == -1 for x in got_rid) and all(x == 0 for x in got_kind),
                'valid_back=0 must fail closed')
    if 'byte_packing' in tags:
        for j in range(m):
            if j % 4 not in (1, 3):
                require(got_rid[j] == -1 and got_kind[j] == 0, 'byte packing j=%d' % j)
    if 'bad_ext' in tags:
        for j in list(range(5)) + list(range(8, 13)):
            require(got_rid[j] == -1 and got_kind[j] == 0, 'bad ext must fail closed j=%d' % j)
    if 'order_back_oob' in tags:
        for j in range(4):
            require(got_rid[j] == -1 and got_kind[j] == 0, 'order_back oob j=%d' % j)
    if 'perm_oob' in tags:
        for pos in range(4):
            j = list(c['order_back']).index(pos)
            require(got_rid[j] == -1 and got_kind[j] == 0, 'perm oob j=%d' % j)
    valid_n = sum(1 for x in got_rid if x >= 0)
    return 'm_recv=%d n=%d mapped_valid=%d fail_closed=%d sentinels=ok' % (
        m, n, valid_n, m - valid_n)


def run_gate_tests():
    E, E_r, S, board = cases.E, cases.E_R, cases.S, 0
    # route classification edges: valid range and board boundary.
    probe = [
        (-1, False, 0), (0, True, 0), (cases.E - 1, True, 207), (cases.E, False, 0),
        (cases.E_HALF - 1, True, 0), (cases.E_HALF, True, 1), (cases.E_R - 1, True, 0),
    ]
    ok = True
    for v, exp_valid, _ in probe:
        valid, safe, dest_board = model.route_of_idx(v, board, E, E_r, S)
        ok = ok and (valid == exp_valid)
        if exp_valid:
            ok = ok and (0 <= safe < E)
        else:
            ok = ok and safe == 0
    check('edge:route_classification', ok, 'probe=%r' % probe)
    # Explicit twin_need fail-loud negatives.
    recv_idx = [208, 209, 210, 0, 1, 2]
    tw_ok = [1, 1, 1, 0, 0, 0]
    check('negative:twin_need_baseline_ok',
          model.validate_twin_need_coverage(recv_idx, tw_ok, E, E_r, S, 0, n=6) == [])
    cleared = [0, 1, 1, 0, 0, 0]
    errs = model.validate_twin_need_coverage(recv_idx, cleared, E, E_r, S, 0, n=6)
    check('negative:twin_need_cleared_detected', len(errs) == 1 and errs[0]['rid'] == 0, repr(errs))
    extra = [1, 1, 1, 1, 0, 0]
    errs = model.validate_twin_need_coverage(recv_idx, extra, E, E_r, S, 0, n=6)
    check('negative:twin_need_false_remote_detected', len(errs) == 1 and errs[0]['rid'] == 3, repr(errs))
    errs = model.validate_twin_need_coverage([-1, 209, 210, 0, 1, 2], [1, 1, 1, 0, 0, 0], E, E_r, S, 0, n=6)
    check('negative:invalid_idx_not_remote_detected', len(errs) == 1 and errs[0]['rid'] == 0, repr(errs))
    # Malformed ext/order must never produce a valid mapping.
    rid_back, kind_back = model.expected_back_meta([(-1, 1), (1, 3), (0, 0), (1, 2)],
                                                   [0, 1, 2, 3], [0, 1, 2, 3],
                                                   bytes([1, 1, 1, 1]), 4, 2)
    check('negative:bad_ext_fail_closed',
          rid_back == [-1, -1, -1, 1] and kind_back == [0, 0, 0, 2], repr((rid_back, kind_back)))


def window_cache_checks():
    win = read_text(os.path.join(HERE, 'run_w1_dispatch_device_window.sh'))
    check('window:fork_visfix2', 'forks/DeepEP-direct-visfix2}"' in win, 'FORK default visfix2')
    check('window:direct_pin_writeext', 'NEW_DIRECT="0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2"' in win)
    check('window:cache_isolated', all(s in win for s in (
        'JIT_CACHE_ROOT="${JIT_CACHE_ROOT:-$OUT/jit_cache}"',
        'EP_JIT_CACHE_DIR="$JIT_CACHE_ROOT/deep_ep"',
        'JIT_CACHE_DIR="$JIT_CACHE_ROOT/deep_ep"',
        'case "$JIT_CACHE_DIR" in */.dj|*/.dj/*)',
        'export EP_JIT_CACHE_DIR JIT_CACHE_DIR')), 'explicit isolated per-window cache, rejects ~/.dj')
    p = subprocess.run(['bash', '-n', os.path.join(HERE, 'run_w1_dispatch_device_window.sh')],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check('window:bash_n', p.returncode == 0, p.stdout.strip()[:200])


def main():
    print('W1_DISPATCH_HOST_SELFTEST source=%s pkg=%s' % (SRC, PKG))
    static_and_abi_checks()
    window_cache_checks()
    for c in cases.sender_cases():
        try:
            detail = run_sender_case(c)
            check('sender:' + c['name'], True, detail)
        except AssertionError as e:
            check('sender:' + c['name'], False, str(e))
    for c in cases.expand_cases():
        try:
            detail = run_expand_case(c)
            check('expand:' + c['name'], True, detail)
        except AssertionError as e:
            check('expand:' + c['name'], False, str(e))
    for c in cases.back_meta_cases():
        try:
            detail = run_back_meta_case(c)
            check('back_meta:' + c['name'], True, detail)
        except AssertionError as e:
            check('back_meta:' + c['name'], False, str(e))
    run_gate_tests()
    for line in INFO:
        print('INFO ' + line)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    counts = cases.matrix_counts()
    print('SUMMARY schema=%s checks=%d passed=%d failed=%d cases_sender=%d cases_expand=%d cases_back_meta=%d negative_back_meta=%d' % (
        cases.SCHEMA, len(RESULTS), passed, failed, counts['sender'], counts['expand'],
        counts['back_meta'], counts['negative']))
    if failed:
        print('W1_DISPATCH_HOST_SELFTEST verdict=FAIL failed=%d' % failed)
        for name, ok, detail in RESULTS:
            if not ok:
                print('  FAILED %s: %s' % (name, detail))
        return 1
    print('W1_DISPATCH_HOST_SELFTEST verdict=PASS checks=%d' % len(RESULTS))
    return 0


if __name__ == '__main__':
    sys.exit(main())
