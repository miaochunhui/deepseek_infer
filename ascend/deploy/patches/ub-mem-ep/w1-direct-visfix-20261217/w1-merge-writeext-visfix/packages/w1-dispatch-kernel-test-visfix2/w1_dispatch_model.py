#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host scalar oracle + memory simulator for the W1 direct dispatch-side kernels.

Mirrors ub_ep_direct.hpp (pinned b6f65946... in DeepEP-direct-visfix) for:
  * ub_tn_direct_dispatch_sender_kernel
  * ub_tn_direct_dispatch_expand_kernel
  * ub_direct_back_meta_kernel
and the old ub_tn_dispatch_prep tail contract (ub_ep_tn.hpp d7380ce8... in DeepEP-direct-visfix).
Pure Python; no torch/NPU imports.
"""
from __future__ import annotations

import struct

H_PROD = 5120
M_PROD = 5376
ROW_BYTES = M_PROD * 2
PAYLOAD_BYTES = H_PROD * 2
EXT_REL_OFF = 32                 # kExtOff in ub_ep_direct_layout.hpp
EXT_ABS_OFF = PAYLOAD_BYTES + EXT_REL_OFF   # 10272 for H=5120
EXT_BYTES = 64
EXT_RID_OFF = 0
EXT_KIND_OFF = 4
EXT_NEED_OFF = 8
OLD_TAIL_ABS = PAYLOAD_BYTES     # old slot tail [H*2, H*2+16)
OLD_TAIL_BYTES = 16
ROUTE_INVALID = 0
ROUTE_LOCAL = 1
ROUTE_REMOTE = 2
SENTINEL = 0xCC


def _u32(buf: bytearray, off: int, val: int) -> None:
    struct.pack_into('<I', buf, off, val & 0xFFFFFFFF)


def _i32(buf: bytearray, off: int, val: int) -> None:
    struct.pack_into('<i', buf, off, val)


def _i64(buf: bytearray, off: int, val: int) -> None:
    struct.pack_into('<q', buf, off, int(val))


def read_i32(buf: bytearray, off: int) -> int:
    return struct.unpack_from('<i', buf, off)[0]


def read_u32(buf: bytearray, off: int) -> int:
    return struct.unpack_from('<I', buf, off)[0]


def read_i64(buf: bytearray, off: int) -> int:
    return struct.unpack_from('<q', buf, off)[0]


def new_row_bytes(value: int = SENTINEL) -> bytearray:
    return bytearray([value & 0xFF]) * ROW_BYTES


def new_row_buffer(n_rows: int, fill: int = SENTINEL) -> list[bytearray]:
    return [new_row_bytes(fill) for _ in range(n_rows)]


def write_ext(row: bytearray, H: int, rid: int, kind: int, need: int) -> None:
    """Mirror deep_ep_direct::write_ext (zero 64 B then stamp rid/kind/need u32)."""
    e = H * 2 + EXT_REL_OFF
    for i in range(8):
        struct.pack_into('<Q', row, e + i * 8, 0)
    _u32(row, e + EXT_RID_OFF, rid)
    _u32(row, e + EXT_KIND_OFF, kind)
    _u32(row, e + EXT_NEED_OFF, need)


def ext_bytes(rid: int, kind: int, need: int) -> bytes:
    b = bytearray(EXT_BYTES)
    _u32(b, EXT_RID_OFF, rid)
    _u32(b, EXT_KIND_OFF, kind)
    _u32(b, EXT_NEED_OFF, need)
    return bytes(b)


def route_of_idx(v: int, board: int, E: int, E_r: int, S: int):
    """Shared scalar classification used by sender/expand and old-path references."""
    valid = (v >= 0) and (v < E)
    safe = v if valid else 0
    dest_rank = safe // E_r
    dest_board = dest_rank // S
    return valid, safe, dest_board


# --------------------------------------------------------------------------- old prep contract
def old_prep_sender_tail(topk_idx, K, E, E_r, E_half, board, S):
    """Old ub_tn_dispatch_prep sender mode (board >= 0) tail/rem metadata.

    Returns list of (tok, lex, origin, is_own, is_rem); payload and hand compact are not
    needed for the metadata parity check.
    """
    out = []
    for r, v in enumerate(topk_idx):
        valid, safe, dest_board = route_of_idx(v, board, E, E_r, S)
        is_own = valid and (dest_board == board)
        is_rem = valid and (dest_board != board)
        lex = (safe % E_half) if is_own else -1
        out.append(dict(tok=r // K, lex=lex, origin=0, is_own=is_own, is_rem=is_rem,
                        valid=valid))
    return out


def old_prep_expand_tail(recv_idx, E, E_r, E_half, board_negative, S):
    """Old ub_tn_dispatch_prep receiver mode (board < 0) tail metadata.

    Returns list of dict(tok=r, lex, origin=1, is_rem).
    """
    real_board = -board_negative - 1
    out = []
    for r, v in enumerate(recv_idx):
        valid, safe, dest_board = route_of_idx(v, real_board, E, E_r, S)
        is_rem = valid and (dest_board != real_board)
        lex = (safe % E_half) if is_rem else -1
        out.append(dict(tok=r, lex=lex, origin=1, is_rem=is_rem, valid=valid,
                        dest_board=dest_board))
    return out


def apply_old_prep_sender(rows, topk_idx, K, E, E_r, E_half, board, S):
    """Write old prep sender tail into simulated own rows (payload left as prefilled pattern)."""
    tails = old_prep_sender_tail(topk_idx, K, E, E_r, E_half, board, S)
    for r, t in enumerate(tails):
        row = rows[r]
        _i32(row, OLD_TAIL_ABS + 0, t['tok'])
        _i32(row, OLD_TAIL_ABS + 4, t['lex'])
        _u32(row, OLD_TAIL_ABS + 8, 0)  # weight irrelevant here
        _i32(row, OLD_TAIL_ABS + 12, t['origin'])
    return tails


def apply_old_prep_expand(rows, recv_idx, E, E_r, E_half, board_negative, S):
    tails = old_prep_expand_tail(recv_idx, E, E_r, E_half, board_negative, S)
    for r, t in enumerate(tails):
        row = rows[r]
        _i32(row, OLD_TAIL_ABS + 0, t['tok'])
        _i32(row, OLD_TAIL_ABS + 4, t['lex'])
        _u32(row, OLD_TAIL_ABS + 8, 0)
        _i32(row, OLD_TAIL_ABS + 12, t['origin'])
    return tails


# --------------------------------------------------------------------------- new kernels
def expected_sender(topk_idx, E, E_r, board, S, n=None):
    n = len(topk_idx) if n is None else int(n)
    meta = []
    route_kind = []
    for r in range(n):
        valid, safe, dest_board = route_of_idx(topk_idx[r], board, E, E_r, S)
        is_own = valid and (dest_board == board)
        rk = ROUTE_LOCAL if is_own else (ROUTE_REMOTE if valid else ROUTE_INVALID)
        need = 1 if rk == ROUTE_REMOTE else 0
        meta.append(dict(rid=r, kind=rk, need=need))
        route_kind.append(rk)
    return route_kind, meta


def expected_expand(recv_idx, E, E_r, board_negative, S, n=None):
    n = len(recv_idx) if n is None else int(n)
    real_board = -board_negative - 1
    meta = []
    twin_need = []
    for r in range(n):
        valid, safe, dest_board = route_of_idx(recv_idx[r], real_board, E, E_r, S)
        is_rem = valid and (dest_board != real_board)
        kind = ROUTE_REMOTE if is_rem else 0
        need = 1 if is_rem else 0
        meta.append(dict(rid=r, kind=kind, need=need))
        twin_need.append(need)
    return twin_need, meta


def simulate_sender(rows, route_kind_buf, topk_idx, n, K, T, H, M, E, E_r, board, S, num_blocks):
    """Byte-level simulation of ub_tn_direct_dispatch_sender_kernel block loop."""
    w = 0
    for block_idx in range(max(1, int(num_blocks))):
        for r in range(block_idx, n, max(1, int(num_blocks))):
            v = int(topk_idx[r])
            valid, safe, dest_board = route_of_idx(v, board, E, E_r, S)
            is_own = valid and (dest_board == board)
            rk = ROUTE_LOCAL if is_own else (ROUTE_REMOTE if valid else ROUTE_INVALID)
            write_ext(rows[r], H, r, rk, 1 if rk == ROUTE_REMOTE else 0)
            route_kind_buf[r] = rk
            w += 1
    return w


def simulate_expand(rows, twin_need_buf, recv_idx, n, K, T, H, M, E, E_r, board_negative, S, num_blocks):
    """Byte-level simulation of ub_tn_direct_dispatch_expand_kernel block loop."""
    real_board = -int(board_negative) - 1
    w = 0
    for block_idx in range(max(1, int(num_blocks))):
        for r in range(block_idx, n, max(1, int(num_blocks))):
            v = int(recv_idx[r])
            valid, safe, dest_board = route_of_idx(v, real_board, E, E_r, S)
            is_rem = valid and (dest_board != real_board)
            write_ext(rows[r], H, r, ROUTE_REMOTE if is_rem else 0, 1 if is_rem else 0)
            twin_need_buf[r] = 1 if is_rem else 0
            w += 1
    return w


def expected_back_meta(ext_rows, perm, order_back, valid_bytes, m_recv, n):
    """ext_rows[j] = (erid_int32, ekind_uint32) read at recv_pad row j's extension."""
    rid_back = []
    kind_back = []
    for j in range(m_recv):
        rid = -1
        kind = 0
        vb_word = struct.unpack_from('<i', valid_bytes, (j >> 2) * 4)[0]
        vb = (vb_word >> ((j & 3) * 8)) & 0xff
        if vb != 0:
            pos = int(order_back[j])
            if 0 <= pos < m_recv:
                r = int(perm[pos])
                if 0 <= r < m_recv:
                    erid, ekind = ext_rows[r]
                    if 0 <= erid < n and ekind in (ROUTE_LOCAL, ROUTE_REMOTE):
                        rid = erid
                        kind = int(ekind)
        rid_back.append(rid)
        kind_back.append(kind)
    return rid_back, kind_back


def simulate_back_meta(recv_pad_rows, perm, order_back, valid_bytes, rid_back_buf, kind_back_buf,
                       m_recv, n, H, M):
    """Byte-level simulation of ub_direct_back_meta_kernel SIMT loop."""
    ext_off = H * 2 + EXT_REL_OFF
    for j in range(m_recv):
        rid = -1
        kind = 0
        vb_word = struct.unpack_from('<i', valid_bytes, (j >> 2) * 4)[0]
        vb = (vb_word >> ((j & 3) * 8)) & 0xff
        if vb != 0:
            pos = int(order_back[j])
            if 0 <= pos < m_recv:
                r = int(perm[pos])
                if 0 <= r < m_recv:
                    e = recv_pad_rows[r]
                    off = ext_off
                    erid = struct.unpack_from('<i', e, off + EXT_RID_OFF)[0]
                    ekind = struct.unpack_from('<I', e, off + EXT_KIND_OFF)[0]
                    if 0 <= erid < n and ekind in (ROUTE_LOCAL, ROUTE_REMOTE):
                        rid = erid
                        kind = int(ekind)
        _i32(rid_back_buf, j * 4, rid)
        _i32(kind_back_buf, j * 4, kind)
    return rid_back_buf, kind_back_buf


def validate_twin_need_coverage(recv_idx, twin_need, E, E_r, S, origin_board, n=None):
    """Fail-loud consistency gate between twin_need and origin recv_idx (relay_reduce oracle)."""
    n = len(recv_idx) if n is None else int(n)
    errs = []
    for rid in range(n):
        valid, safe, dest_board = route_of_idx(recv_idx[rid], origin_board, E, E_r, S)
        exp_remote = valid and (dest_board != origin_board)
        need = bool(twin_need[rid])
        if exp_remote != need:
            errs.append(dict(rid=rid, recv_idx=int(recv_idx[rid]), expect_remote=exp_remote,
                             twin_need=int(twin_need[rid])))
    return errs
