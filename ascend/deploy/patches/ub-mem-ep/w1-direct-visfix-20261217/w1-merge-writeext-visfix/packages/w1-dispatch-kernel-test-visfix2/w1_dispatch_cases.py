#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic case matrix for W1 direct dispatch-side kernel tests (pure Python)."""

SCHEMA = 'w1-dispatch-kernel-test-v1'
H = 5120
M = 5376
ROW_BYTES = M * 2
E = 416
E_R = 52
E_HALF = 208
S = 4
K = 6
TIERS = {4: 24, 8: 48, 16: 96, 32: 192}
N_MAX = 192
M_RECV_MAX = 896


def _local_expert(r, board):
    return (board * E_HALF + (r * 37) % E_HALF) % E


def _remote_expert(r, board):
    return (((1 - board) * E_HALF) + (r * 41 + 5) % E_HALF) % E


def pattern(name, n, board):
    vals = []
    for r in range(n):
        if name == 'all_local':
            vals.append(_local_expert(r, board))
        elif name == 'all_remote':
            vals.append(_remote_expert(r, board))
        elif name == 'invalid':
            vals.append(-1 if r % 2 == 0 else E + r)
        elif name == 'boundary':
            cyc = [0, 1, E_R - 1, E_R, E_HALF - 1, E_HALF, E_HALF + E_R - 1,
                   E_HALF + E_R, E - 1, -1, E, 0, E_HALF, E_R - 1, E - 1]
            vals.append(cyc[r % len(cyc)])
        elif name == 'same_expert':
            vals.append(_local_expert(3, board) if r % 4 else _remote_expert(7, board))
        else:  # mixed
            if r % 17 == 0:
                vals.append(-1)
            elif r % 19 == 0:
                vals.append(E)
            elif r % 5 == 0:
                vals.append(E_HALF + (r * 13) % E_HALF)  # expert in board 1 range
            elif r % 7 == 0:
                vals.append((r * 29) % E_HALF)           # expert in board 0 range
            else:
                vals.append((r * 53 + 11) % E)           # arbitrary expert
    return vals


def sender_cases():
    cases = []
    for T, n in TIERS.items():
        cases.append(dict(name='sender_T%d_mixed_b0' % T, kind='sender', T=T, K=K, n=n,
                          board=0, num_blocks=min(56, n), E=E, E_r=E_R, E_half=E_HALF, S=S,
                          topk_idx=pattern('mixed', n, 0), tags=['tier', 'mixed']))
    for T, n in TIERS.items():
        cases.append(dict(name='sender_T%d_boundary_b1' % T, kind='sender', T=T, K=K, n=n,
                          board=1, num_blocks=min(56, n), E=E, E_r=E_R, E_half=E_HALF, S=S,
                          topk_idx=pattern('boundary', n, 1), tags=['tier', 'boundary']))
    mini_n = 24
    for name in ('all_local', 'all_remote', 'invalid', 'same_expert'):
        cases.append(dict(name='sender_T4_%s_b0' % name, kind='sender', T=4, K=K, n=mini_n,
                          board=0, num_blocks=7, E=E, E_r=E_R, E_half=E_HALF, S=S,
                          topk_idx=pattern(name, mini_n, 0), tags=[name]))
    for nb in (1, 2, 3, 7, 24, 56, 200):
        cases.append(dict(name='sender_T4_mixed_nb%d' % nb, kind='sender', T=4, K=K, n=mini_n,
                          board=0, num_blocks=nb, E=E, E_r=E_R, E_half=E_HALF, S=S,
                          topk_idx=pattern('mixed', mini_n, 0), tags=['num_blocks', 'block_loop']))
    # Max capacity: T=32, n=192, all 2*n rows would be worst-case; sender only scans n rows.
    cases.append(dict(name='sender_T32_maxn_blocks1', kind='sender', T=32, K=K, n=N_MAX,
                      board=0, num_blocks=1, E=E, E_r=E_R, E_half=E_HALF, S=S,
                      topk_idx=pattern('same_expert', N_MAX, 0), tags=['capacity', 'max_n']))
    return cases


def expand_cases():
    cases = []
    for T, n in TIERS.items():
        cases.append(dict(name='expand_T%d_mixed_real0' % T, kind='expand', T=T, K=K, n=n,
                          board=-1, real_board=0, num_blocks=min(56, n), E=E, E_r=E_R,
                          E_half=E_HALF, S=S, recv_idx=pattern('mixed', n, 0),
                          tags=['tier', 'mixed']))
        cases.append(dict(name='expand_T%d_boundary_real1' % T, kind='expand', T=T, K=K, n=n,
                          board=-2, real_board=1, num_blocks=min(56, n), E=E, E_r=E_R,
                          E_half=E_HALF, S=S, recv_idx=pattern('boundary', n, 1),
                          tags=['tier', 'boundary']))
    mini_n = 24
    for name, b, rb in (('all_local', -1, 0), ('all_remote', -1, 0),
                        ('all_local', -2, 1), ('all_remote', -2, 1), ('invalid', -2, 1),
                        ('same_expert', -1, 0)):
        cases.append(dict(name='expand_T4_%s_real%d' % (name, rb), kind='expand', T=4, K=K,
                          n=mini_n, board=b, real_board=rb, num_blocks=7, E=E, E_r=E_R,
                          E_half=E_HALF, S=S, recv_idx=pattern(name, mini_n, rb),
                          tags=[name]))
    for nb in (1, 2, 7, 56, 200):
        cases.append(dict(name='expand_T4_mixed_nb%d' % nb, kind='expand', T=4, K=K, n=mini_n,
                          board=-1, real_board=0, num_blocks=nb, E=E, E_r=E_R, E_half=E_HALF,
                          S=S, recv_idx=pattern('mixed', mini_n, 0),
                          tags=['num_blocks', 'block_loop']))
    cases.append(dict(name='expand_T32_maxn_blocks1', kind='expand', T=32, K=K, n=N_MAX,
                      board=-1, real_board=0, num_blocks=1, E=E, E_r=E_R, E_half=E_HALF,
                      S=S, recv_idx=pattern('same_expert', N_MAX, 0), tags=['capacity', 'max_n']))
    return cases


def _valid_bytes(m_recv, pred):
    b = bytearray(m_recv)
    for j in range(m_recv):
        b[j] = 1 if pred(j) else 0
    if len(b) % 4:
        b += bytes(4 - (len(b) % 4))
    return bytes(b)


def _perm_cycle(m, mul, add):
    return [(i * mul + add) % m for i in range(m)]


def back_meta_cases():
    cases = []
    # Small normal case with shuffled perm/order and mixed kinds.
    m, n = 48, 24
    ext = [((r * 7) % n if r % 6 != 5 else -1,
            1 if r % 3 == 0 else (2 if r % 3 == 1 else 0)) for r in range(m)]
    cases.append(dict(name='back_meta_small_shuffled', kind='back_meta', m_recv=m, n=n,
                      perm=_perm_cycle(m, 37, 11), order_back=_perm_cycle(m, 5, 3),
                      valid_bytes=_valid_bytes(m, lambda j: True), ext_rows=ext,
                      tags=['normal', 'shuffled']))
    # All valid zeros must fail closed (rid=-1/kind=0), regardless of ext rows.
    cases.append(dict(name='back_meta_all_invalid_neg', kind='back_meta', m_recv=m, n=n,
                      perm=_perm_cycle(m, 1, 0), order_back=_perm_cycle(m, 1, 0),
                      valid_bytes=_valid_bytes(m, lambda j: False), ext_rows=ext,
                      tags=['negative', 'valid_back_zero']))
    # Byte packing boundaries inside each 4-byte valid_back word.
    cases.append(dict(name='back_meta_valid_bit_byte_packing', kind='back_meta', m_recv=m, n=n,
                      perm=_perm_cycle(m, 1, 0), order_back=_perm_cycle(m, 1, 0),
                      valid_bytes=_valid_bytes(m, lambda j: j % 4 in (1, 3)),
                      ext_rows=ext, tags=['negative', 'byte_packing']))
    # Out-of-range order_back.
    ob = _perm_cycle(m, 5, 3)
    ob[0], ob[1], ob[2], ob[3] = -1, m, m + 9, -(2 ** 40)
    cases.append(dict(name='back_meta_order_back_oob_neg', kind='back_meta', m_recv=m, n=n,
                      perm=_perm_cycle(m, 37, 11), order_back=ob,
                      valid_bytes=_valid_bytes(m, lambda j: True), ext_rows=ext,
                      tags=['negative', 'order_back_oob']))
    # Out-of-range perm values for referenced positions.
    pm = _perm_cycle(m, 37, 11)
    pm[0], pm[1], pm[2], pm[3] = -1, m, m + 7, -(2 ** 40)
    cases.append(dict(name='back_meta_perm_oob_neg', kind='back_meta', m_recv=m, n=n,
                      perm=pm, order_back=_perm_cycle(m, 5, 3),
                      valid_bytes=_valid_bytes(m, lambda j: True), ext_rows=ext,
                      tags=['negative', 'perm_oob']))
    # Out-of-range rid in extension (signed and unsigned) and invalid kinds.
    ext_bad = list(ext)
    bad_rids = [-2, -1, n, n + 5, 2 ** 31 - 1]
    bad_kinds = [0, 3, 4, 0xFFFFFFFF, 0x80000001]
    for i in range(len(bad_rids)):
        ext_bad[i] = (bad_rids[i], 1)
    for i in range(len(bad_kinds)):
        ext_bad[8 + i] = (i % n, bad_kinds[i])
    cases.append(dict(name='back_meta_bad_ext_rid_kind_neg', kind='back_meta', m_recv=m, n=n,
                      perm=_perm_cycle(m, 1, 0), order_back=_perm_cycle(m, 1, 0),
                      valid_bytes=_valid_bytes(m, lambda j: True), ext_rows=ext_bad,
                      tags=['negative', 'bad_ext']))
    # Poison unreferenced rows and duplicate mapping; only referenced ext rows matter.
    ext_dup = [(i % n, 1 if i % 2 == 0 else 2) for i in range(m)]
    cases.append(dict(name='back_meta_duplicate_perm_refs', kind='back_meta', m_recv=m, n=n,
                      perm=[5] * m, order_back=[0] * m,
                      valid_bytes=_valid_bytes(m, lambda j: j % 2 == 0), ext_rows=ext_dup,
                      tags=['duplicate_refs']))
    # Max capacity boundary m_recv=896, n=192.
    m2, n2 = M_RECV_MAX, N_MAX
    ext2 = [((r * 11) % n2, 1 if r % 2 == 0 else (2 if r % 5 == 0 else 0)) for r in range(m2)]
    cases.append(dict(name='back_meta_max_mrecv896', kind='back_meta', m_recv=m2, n=n2,
                      perm=_perm_cycle(m2, 37, 11), order_back=_perm_cycle(m2, 5, 3),
                      valid_bytes=_valid_bytes(m2, lambda j: j % 3 != 2), ext_rows=ext2,
                      tags=['capacity', 'max_mrecv']))
    # Minimum multiple-of-4 m_recv.
    m3, n3 = 4, 6
    ext3 = [(0, 1), (5, 2), (-1, 1), (6, 2)]
    cases.append(dict(name='back_meta_min_mrecv4', kind='back_meta', m_recv=m3, n=n3,
                      perm=[3, 2, 1, 0], order_back=[0, 1, 2, 3],
                      valid_bytes=_valid_bytes(m3, lambda j: True), ext_rows=ext3,
                      tags=['boundary', 'min_mrecv']))
    return cases


def matrix_counts():
    s = sender_cases()
    e = expand_cases()
    b = back_meta_cases()
    return dict(sender=len(s), expand=len(e), back_meta=len(b), total=len(s) + len(e) + len(b),
                tiers=len(TIERS), negative=sum(1 for c in b if 'negative' in c['tags']))


if __name__ == '__main__':
    import json
    print(json.dumps(dict(schema=SCHEMA, counts=matrix_counts()), indent=2))
