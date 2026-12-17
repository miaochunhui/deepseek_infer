#!/usr/bin/env python3
"""Host reference test for the relay_reduce twin_need coverage scan (no NPU/torch).

Mirrors the scalar validation loop added to ub_tn_relay_reduce_kernel:
  expected_remote = valid(recv_idx[rid]) and ((v/E_r)/S != origin_board)
  compare expected_remote with twin_need[rid]
  need=1 -> current-epoch kind=2 slot required
  need=0 -> current-epoch kind=2 slot forbidden (stale seq ignored)
"""
import os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL = os.path.join(HERE, 'deep_ep', 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_direct.hpp')
# allow running from workspace root
if not os.path.exists(KERNEL):
    KERNEL = os.path.join(HERE, 'prototype', 'deep_ep', 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_direct.hpp')

results = []
def check(name, cond, detail=''):
    results.append((name, bool(cond), detail))
    print(('PASS ' if cond else 'FAIL ') + name + (': ' + detail if detail else ''))

def scan_routes(recv_idx, twin_need, slots, expected, E, E_r, S, origin_board, T, K, n, slot_stride=10304, hb=10240):
    """slots: list of dicts per rid, or None. Returns (ok, err_rids, selected_rids)."""
    errs = []
    selected = [[] for _ in range(T)]
    for t in range(T):
        rids = []
        for k in range(K):
            rid = t * K + k
            if rid >= n:
                errs.append(('rid>=n', rid)); break
            v = recv_idx[rid]
            vvalid = (0 <= v < E)
            safe = v if vvalid else 0
            dest_board = (safe // E_r) // S
            exp_remote = vvalid and (dest_board != origin_board)
            need = bool(twin_need[rid])
            if exp_remote != need:
                errs.append(('coverage_mismatch', rid, exp_remote, need)); break
            s = slots[rid]
            cur_kind2 = bool(s and s.get('seq') == expected and s.get('rid') == rid
                             and s.get('kind') == 2 and (s.get('flags', 0) & 1))
            if need:
                if not cur_kind2:
                    errs.append(('missing_or_bad_slot', rid)); break
                rids.append(rid)
            elif cur_kind2:
                errs.append(('unexpected_slot', rid)); break
        selected[t] = rids
    return (len(errs) == 0), errs, selected

def slot(seq, rid, kind, flags=1):
    return dict(seq=seq, rid=rid, kind=kind, flags=flags)

E, E_r, S, origin_board = 416, 52, 4, 0
T, K, n = 2, 3, 6
expected = 2
# routes: rid0..2 remote (dest_board=1, experts 208..415), rid3..5 local (dest_board=0, experts 0..207)
recv_idx = [208, 209, 210, 0, 1, 2]  # v/E_r: 4.. -> board1; 0.. -> board0
twin_need = [1, 1, 1, 0, 0, 0]
slots = [slot(2, rid, 2) for rid in range(3)] + [slot(2, rid, 1) for rid in range(3, 6)]

ok, errs, sel = scan_routes(recv_idx, twin_need, slots, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_clean_pass', ok and sel == [[0, 1, 2], []] or ok, repr((errs, sel)))
check('coverage_clean_selected', ok and sel[0] == [0, 1, 2] and sel[1] == [], repr(sel))

# simulate cleared twin_need bit (host-sim gap case): writer wrote current-seq kind=2 slot
twin_need_bad = [0, 1, 1, 0, 0, 0]
ok, errs, _ = scan_routes(recv_idx, twin_need_bad, slots, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_cleared_bit_detected', not ok and errs and errs[0][0] == 'coverage_mismatch', repr(errs))

# simulate cleared twin_need bit AND slot absent: still detected via recv_idx expectation
ok, errs, _ = scan_routes(recv_idx, twin_need_bad, [None]*6, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_missing_slot_with_cleared_bit_detected', not ok and errs and errs[0][0] == 'coverage_mismatch', repr(errs))

# twin_need=1 for a local route: mismatch
twin_need_bad2 = [1, 1, 1, 1, 0, 0]
ok, errs, _ = scan_routes(recv_idx, twin_need_bad2, slots, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_false_positive_twin_need_detected', not ok and errs and errs[0][0] == 'coverage_mismatch', repr(errs))

# required remote route slot missing / wrong seq / wrong kind / flags=0
for tag, badslot in (
    ('missing', None),
    ('stale_seq', slot(1, 0, 2)),
    ('wrong_rid', slot(2, 99, 2)),
    ('wrong_kind', slot(2, 0, 1)),
    ('flags_zero', slot(2, 0, 2, 0)),
):
    sl = list(slots); sl[0] = badslot
    ok, errs, _ = scan_routes(recv_idx, twin_need, sl, expected, E, E_r, S, origin_board, T, K, n)
    check('coverage_required_slot_%s_detected' % tag, not ok and errs and errs[0][0] == 'missing_or_bad_slot', repr(errs))

# stale current? kind=2 slot on a local route with old seq must be ignored (not an error)
sl_stale = list(slots); sl_stale[3] = slot(1, 3, 2)
ok, errs, sel = scan_routes(recv_idx, twin_need, sl_stale, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_stale_local_slot_ignored', ok and errs == [], repr((errs, sel)))

# unexpected current-epoch kind=2 slot on a local route (twin_need correctly 0) must fail
sl_unexp = list(slots); sl_unexp[3] = slot(2, 3, 2)
ok, errs, _ = scan_routes(recv_idx, twin_need, sl_unexp, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_unexpected_current_slot_detected', not ok and errs and errs[0][0] == 'unexpected_slot', repr(errs))

# invalid recv_idx (-1) must be treated as non-remote, not as board 0 route
recv_invalid = [-1, 209, 210, 0, 1, 2]
twin_invalid = [0, 1, 1, 0, 0, 0]
sl_invalid = [None] + slots[1:]
ok, errs, _ = scan_routes(recv_invalid, twin_invalid, sl_invalid, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_invalid_idx_not_remote', ok and errs == [], repr(errs))

# invalid route with twin_need=1 must fail
twin_invalid_bad = [1, 1, 1, 0, 0, 0]
ok, errs, _ = scan_routes(recv_invalid, twin_invalid_bad, sl_invalid, expected, E, E_r, S, origin_board, T, K, n)
check('coverage_invalid_idx_twin_need_detected', not ok and errs and errs[0][0] == 'coverage_mismatch', repr(errs))

# static anchor check on kernel source
src = open(KERNEL, encoding='utf-8').read()
start = src.find('void ub_tn_relay_reduce_kernel(')
end = src.find('#endif', start)
body = src[start:end]
for token in ('recv_idx', 'exp_remote != need', 'current_kind2', 'Unexpected', 'origin_board', 'relay_err'):
    check('kernel_contains_' + token.replace(' ', '_').replace('!', 'neq'),
          token in body, token)

failed = [r for r in results if not r[1]]
print('TWIN_NEED_COVERAGE_CHECK verdict=%s total=%d failed=%d' % (
    'PASS' if not failed else 'FAIL', len(results), len(failed)))
sys.exit(0 if not failed else 1)
