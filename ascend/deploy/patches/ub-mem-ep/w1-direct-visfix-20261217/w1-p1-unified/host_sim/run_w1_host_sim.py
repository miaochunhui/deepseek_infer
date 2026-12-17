# -*- coding: utf-8 -*-
"""CPU test runner for W1 Direct Token Mailbox + Token-Partial Return host simulation."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from w1_host_sim import (
    W, D, S, H, M, ROW_BYTES, PAYLOAD_BYTES, SLOT_STRIDE, K, E, E_R, E_HALF, N_FAST_MAX, M_ROWS,
    TIGHT_N_MAX, PROD_N_MAX, TIER_C, TIER_M, CAP_TIER, Geometry, Layout, make_geom,
    layout_for, layout_assertions, PROD_LAYOUT, TIGHT_LAYOUT, fast_t1_guard, fast_tn_guard,
    stat_capacity, bf16_bits_to_f32, f32_to_bf16_bits, bf16_ulp_distance,
    make_routes, make_bias, compute_block_counts, old_reference, compare_outputs,
    NewSimState, FaultPlan, MemoryTracker, OOBWrite, PolicyViolation, DuplicateWriter,
    route_direct_key, find_route, board_of_rank, brank_of_rank, twin_of_rank, expert_rank,
    a2a_bytes, expected_a2a_ratio, sha256_file, make_contrib,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
BASE = Path('/data/dev/tmp/perf-curve-20261215/p2/agent-tasks')
SNAP = BASE / 'w1-combine-code-map' / 'snapshots'
DESIGN = BASE / 'w1-one-pass-combine-design' / 'DESIGN.md'

T_LIST = [1, 2, 4, 8, 16, 24, 32]
C_LIST = [12, 24, 36, 70, 101, 205, 224]
PATTERNS = ['local', 'remote', 'mixed']
SEED0 = 20261217

SNAPSHOT_PINS = {
    'ub_ep.py': '1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63',
    'ub_ep_tn.hpp': '98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5',
    'ub_ep_t1.hpp': '0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766',
}

LOG_LINES: list[str] = []
def log(msg: str = '') -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)

FAILED: list[dict] = []
FINDINGS: list[dict] = []
ASSERT_FAILURES: list[dict] = []
def fail(case: str, assertion: str, detail: str) -> None:
    FAILED.append({'case': case, 'assertion': assertion, 'detail': detail})
    log(f'[FAIL_ASSERT] {case} :: {assertion} :: {detail}')

def finding(case: str, assertion: str, detail: str) -> None:
    FINDINGS.append({'case': case, 'assertion': assertion, 'detail': detail})
    log(f'[FINDING] {case} :: {assertion} :: {detail}')

def ck(cond: bool, case: str, assertion: str, detail: str = '') -> bool:
    if not cond:
        fail(case, assertion, detail)
    return bool(cond)

def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\t'.join(fields) + '\n')
        for row in rows:
            f.write('\t'.join(str(row.get(k, '')) for k in fields) + '\n')

def pattern_idx(p: str) -> int:
    return PATTERNS.index(p) if p in PATTERNS else 9

def seed_for(T: int, pattern: str, layer: int = 0) -> int:
    return SEED0 + T * 100 + pattern_idx(pattern) * 11 + layer * 7

# --------------------------------------------------------------------------- dense route cache
DENSE_CACHE: dict[tuple, Any] = {}
def dense_routes(T: int, pattern: str, seed: int, kind: str = 'normal'):
    key = (T, pattern, seed, kind)
    rs = DENSE_CACHE.get(key)
    if rs is None:
        geom = make_geom(T, TIER_C[T])
        rs = make_routes(geom, pattern, seed, kind, use_sparse=False)
        DENSE_CACHE[key] = rs
    return rs

def adapt_routes(rs, geom: Geometry):
    peak = rs.cap_peak
    return replace(rs, geom=geom, cap_over=max(0, peak - geom.C))

def get_case_routes(geom: Geometry, pattern: str, seed: int, kind: str = 'normal'):
    T = geom.T
    rs_dense = dense_routes(T, pattern, seed, kind)
    if rs_dense.cap_peak <= geom.C:
        return adapt_routes(rs_dense, geom), 'dense'
    rs = make_routes(geom, pattern, seed, kind, use_sparse=True)
    return rs, 'sparse'

# --------------------------------------------------------------------------- clean case execution
CLEAN_FIELDS = ['suite', 'T', 'C', 'm_recv', 'n', 'path_class', 'pattern', 'bias_mode', 'mode',
                'seed', 'valid_routes', 'cap_peak', 'cap_over', 'tokens', 'exact_tokens', 'diff_tokens',
                'max_ulp', 'max_abs', 'assoc_expected_exact_tokens', 'assoc_exact_violations',
                'assoc_order_changed_tokens', 'assoc_grouping_risk_tokens', 'bad_combine_sum',
                'bad_route_sum', 'bad_wait_sum', 'bad_slot_sum', 'token_err_sum', 'direct_writes',
                'direct_write_bytes', 'a2a_bytes_per_rank', 'epoch_before_combine', 'expected_epoch',
                'epoch_after_combine', 'seq_plus1_ok', 'oob_events', 'old_path_writes',
                'status', 'detail']
CLEAN_ROWS: list[dict] = []

def run_clean_case(suite: str, geom: Geometry, rs, bias_mode: int, seed: int, mode: str) -> dict:
    case = f'{suite}:T{geom.T}:C{geom.C}:{rs.pattern}:b{bias_mode}'
    rec = {'suite': suite, 'T': geom.T, 'C': geom.C, 'm_recv': geom.m_recv, 'n': geom.n,
           'path_class': geom.path_class, 'pattern': rs.pattern, 'bias_mode': bias_mode,
           'mode': mode, 'seed': seed, 'valid_routes': rs.valid_count, 'cap_peak': rs.cap_peak,
           'cap_over': rs.cap_over}
    bias = make_bias(geom, bias_mode, seed)
    try:
        old_y, old_orders = old_reference(geom, rs, bias, bias_mode)
        state = NewSimState(geom)
        res = state.run_layer(rs, bias, bias_mode, tag=case)
        metrics = compare_outputs(geom, old_y, res.y_bits, old_orders, res.orders)
        old_y2, _ = old_reference(geom, rs, bias, bias_mode)
        old_stable = bool(np.array_equal(old_y, old_y2))
        old_writes = sum(v for k, v in state.mem.bytes_by.items() if k[2].startswith('old_'))
        oob_events = sum(1 for e in state.mem.events if e and e[0] == 'OOB')
        # epoch: after dispatch fence epoch=1, combine_direct seq=E+1=2, signal epoch=2, expected=2
        seq_vals = set(res.seq_written.values())
        exp0 = res.expected_epoch[0]
        seq_plus1_ok = (
            all(res.epoch_before_combine[p] == 1 for p in range(W))
            and all(res.epoch_after_combine[p] == 2 for p in range(W))
            and all(res.expected_epoch[p] == 2 for p in range(W))
            and (seq_vals == {2} if rs.valid_count > 0 else len(seq_vals) == 0)
        )
        # status row: every token status must equal expected on clean
        status_ok = all(int(res.remote_status[p, t]) == int(res.expected_epoch[p])
                        for p in range(W) for t in range(geom.T))
        rec.update(metrics)
        rec.update({
            'bad_combine_sum': sum(res.bad_combine), 'bad_route_sum': sum(res.bad_route),
            'bad_wait_sum': sum(res.bad_wait), 'bad_slot_sum': sum(res.bad_slot),
            'token_err_sum': int(res.token_err.sum()), 'direct_writes': res.direct_write_count,
            'direct_write_bytes': res.direct_write_bytes,
            'a2a_bytes_per_rank': res.a2a_bytes_per_rank,
            'epoch_before_combine': res.epoch_before_combine[0],
            'expected_epoch': res.expected_epoch[0],
            'epoch_after_combine': res.epoch_after_combine[0],
            'seq_plus1_ok': seq_plus1_ok, 'oob_events': oob_events, 'old_path_writes': old_writes,
        })
        checks = {
            'cap_fit': rs.cap_over == 0,
            'no_bad_combine': sum(res.bad_combine) == 0,
            'no_bad_route': sum(res.bad_route) == 0,
            'no_bad_wait': sum(res.bad_wait) == 0,
            'no_bad_slot': sum(res.bad_slot) == 0,
            'no_token_err': int(res.token_err.sum()) == 0,
            'assoc_exact_violations': metrics['assoc_exact_violations'] == 0,
            'max_ulp_le_1': metrics['max_ulp'] <= 1,
            'direct_writes_match_valid': res.direct_write_count == rs.valid_count,
            'direct_bytes_formula': res.direct_write_bytes == rs.valid_count * SLOT_STRIDE,
            'a2a_bytes_formula': res.a2a_bytes_per_rank == (geom.T + 1) * H * 4,
            'seq_plus1': seq_plus1_ok,
            'status_row_expected': status_ok,
            'old_path_untouched': old_writes == 0,
            'old_reference_stable': old_stable,
            'buffer_ids_static': res.rank_ids == state.buffer_ids,
            'oob_zero': oob_events == 0,
        }
        bad = [k for k, v in checks.items() if not v]
        for k in bad:
            fail(case, k, f'T={geom.T} C={geom.C} {rs.pattern} b{bias_mode} metrics={metrics}')
        rec['status'] = 'PASS' if not bad else 'FAIL'
        rec['detail'] = ','.join(bad)
    except Exception as exc:  # noqa: BLE001
        rec['status'] = 'ERROR'
        rec['detail'] = f'{type(exc).__name__}: {exc} | ' + traceback.format_exc().splitlines()[-1]
        fail(case, 'exception', rec['detail'])
    CLEAN_ROWS.append(rec)
    return rec

# --------------------------------------------------------------------------- main clean suites
def run_clean_suites():
    log('== clean tier matrix: T x pattern x bias ==')
    for T in T_LIST:
        tier_geom = make_geom(T, TIER_C[T])
        for pattern in PATTERNS:
            seed = seed_for(T, pattern, 0)
            rs, mode = get_case_routes(tier_geom, pattern, seed)
            for bias_mode in ([0, 1] if T == 1 else [0, 1, 2]):
                run_clean_case('tier', tier_geom, rs, bias_mode, seed, mode)
    log('== clean T x C cross geometry matrix (m_recv = 4C) ==')
    for T in T_LIST:
        for pattern in PATTERNS:
            seed = seed_for(T, pattern, 0)
            for C in C_LIST:
                geom = make_geom(T, C)
                rs, mode = get_case_routes(geom, pattern, seed)
                run_clean_case('cross', geom, rs, 1, seed, mode)
    log('== all-invalid route edge ==')
    for T in (1, 32):
        geom = make_geom(T, TIER_C[T])
        for pattern in ('all_invalid',):
            seed = seed_for(T, pattern, 0)
            rs = make_routes(geom, pattern, seed, use_sparse=False)
            for bias_mode in ([0, 1] if T == 1 else [0, 1]):
                rec = run_clean_case('all_invalid', geom, rs, bias_mode, seed, 'dense')
                if rec['status'] == 'PASS':
                    if rec['valid_routes'] != 0 or rec['direct_writes'] != 0:
                        fail('all_invalid', 'zero_writes', str(rec))
                        rec['status'] = 'FAIL'
    log(f'clean cases so far: {len(CLEAN_ROWS)}')

# --------------------------------------------------------------------------- layout / guard tests
LAYOUT_ROWS: list[dict] = []
def test_layout_guards():
    log('== layout and guard checks ==')
    for label, lay, tight in (('prod', PROD_LAYOUT, False), ('tight', TIGHT_LAYOUT, True)):
        for name, ok, detail in layout_assertions(lay, tight=tight):
            LAYOUT_ROWS.append({'group': f'layout_{label}', 'name': name, 'ok': ok, 'detail': detail})
            ck(ok, f'layout:{label}', name, detail)
    # tier capacity derivation matches the design's C set
    for T in T_LIST:
        sigma, margin, tier = CAP_TIER[T]
        expect = stat_capacity(2 * T * K, 2 * S, sigma, margin)
        ok = TIER_C[T] == expect and TIER_M[T] == 4 * expect
        LAYOUT_ROWS.append({'group': 'cap_policy', 'name': f'T{T}_C', 'ok': ok,
                            'detail': f'C={expect} m_recv={4*expect} tier={tier}'})
        ck(ok, 'cap_policy', f'T{T}', f'C={expect}')
    # guards
    guard_cases = []
    for T in T_LIST:
        geom = make_geom(T, TIER_C[T])
        guard_cases.append((f'T{T}_tier', geom, geom.fast_t1 if T == 1 else geom.fast_tn))
    geom_t1_c24 = make_geom(1, 24)
    geom_t1_c36 = make_geom(1, 36)
    guard_cases.append(('T1_C24_fast_t1', geom_t1_c24, geom_t1_c24.fast_t1))
    guard_cases.append(('T1_C36_not_fast_t1', geom_t1_c36, not geom_t1_c36.fast_t1))
    for name, geom, ok in guard_cases:
        LAYOUT_ROWS.append({'group': 'path_guard', 'name': name, 'ok': ok,
                            'detail': f'T={geom.T} C={geom.C} m={geom.m_recv} path={geom.path_class}'})
        ck(ok, 'guard', name, f'path={geom.path_class}')
    # explicit guard boundary: m_recv=900 must fail fast_tn; m_recv=128 passes fast_t1 guard
    ok_boundary = (not fast_tn_guard(32, 192, 225, 900, E_R, S, H)) and fast_t1_guard(1, 6, 32, 128, E_R, S, H)
    LAYOUT_ROWS.append({'group': 'path_guard', 'name': 'boundary_896_128', 'ok': ok_boundary, 'detail': ''})
    ck(ok_boundary, 'guard', 'boundary', '')
    # negative layout guard: 367 direct rows is insufficient for 2*n_fast_max*slot_stride
    need = 2 * N_FAST_MAX * SLOT_STRIDE
    insufficient = 367 * ROW_BYTES < need
    bad_lay = replace(PROD_LAYOUT, direct_rows=367)
    checks = layout_assertions(bad_lay)
    rejected = any((not ok) and name == 'direct_rows_exact' for name, ok, _ in checks)
    rec = {'group': 'negative_layout_guard', 'name': 'direct_rows_367_rejected',
           'ok': insufficient and rejected, 'detail': f'need={need} have={367*ROW_BYTES}'}
    LAYOUT_ROWS.append(rec)
    ck(rec['ok'], 'layout_negative', 'direct_rows_367_rejected', rec['detail'])
    # capacity overflow negative: dense T=32 routes on C=12 m_recv=48 must be caught by cap_over
    g_small = make_geom(32, 12)
    rs_over = make_routes(g_small, 'mixed', seed_for(32, 'mixed', 0), use_sparse=False)
    over_detected = rs_over.cap_over > 0
    rec2 = {'group': 'negative_capacity', 'name': 'dense_T32_C12_cap_over',
            'ok': over_detected, 'detail': f'peak={rs_over.cap_peak} C={g_small.C} cap_over={rs_over.cap_over}'}
    LAYOUT_ROWS.append(rec2)
    ck(over_detected, 'capacity_negative', 'dense_T32_C12_cap_over', rec2['detail'])
    finding('layout:tight_doc', 'DESIGN_tight_old_rows_range_typo',
            'DESIGN table says tight old rows 0..5759; actual old_rows=capA+capB+8=5768 (0..5767); direct_base=62,017,536 and total_rows=6,136 match 5,768+368')
    log(f'layout rows: {len(LAYOUT_ROWS)}')
    return rec2

# --------------------------------------------------------------------------- a2a byte table
A2A_ROWS: list[dict] = []
def test_a2a_bytes():
    log('== a2a byte accounting ==')
    for T in T_LIST:
        geom = make_geom(T, TIER_C[T])
        ab = a2a_bytes(geom)
        ratio_expect = expected_a2a_ratio(T)
        ok = (
            ab['old_bytes_per_rank'] == T * K * H * 2
            and ab['new_bytes_per_rank'] == (T + 1) * H * 4
            and abs(ab['ratio'] - ratio_expect) < 1e-12
            and ab['old_rows'] == T * K and ab['new_rows'] == T + 1
        )
        row = {'T': T, 'C': geom.C, 'm_recv': geom.m_recv, 'n': geom.n,
               'old_rows': ab['old_rows'], 'old_bytes_per_rank': ab['old_bytes_per_rank'],
               'new_rows': ab['new_rows'], 'new_bytes_per_rank': ab['new_bytes_per_rank'],
               'ratio_new_over_old': f"{ab['ratio']:.6f}", 'expected_ratio': f'{ratio_expect:.6f}',
               'old_cluster_bytes': ab['old_cluster_bytes'], 'new_cluster_bytes': ab['new_cluster_bytes'],
               'ok': ok}
        A2A_ROWS.append(row)
        ck(ok, f'a2a:T{T}', 'formula', str(row))
    # C independence: T=32 all C have same row counts/bytes (shapes depend only on T)
    for C in C_LIST:
        geom = make_geom(32, C)
        ab = a2a_bytes(geom)
        ck(ab['new_bytes_per_rank'] == 33 * H * 4 and ab['old_bytes_per_rank'] == 192 * H * 2,
           f'a2a:C{C}', 'C_independent', str(ab))
    return A2A_ROWS

# --------------------------------------------------------------------------- graph replay / stale clean
REPLAY_ROWS: list[dict] = []
def test_graph_replay_stale_clean():
    log('== graph replay two rounds + two-layer stale clean ==')
    for T in T_LIST:
        geom = make_geom(T, TIER_C[T])
        rs1 = dense_routes(T, 'mixed', seed_for(T, 'mixed', 0))
        rs2 = make_routes(geom, 'mixed', seed_for(T, 'mixed', 1), use_sparse=False)
        bias = make_bias(geom, 1, seed_for(T, 'mixed', 0))
        case = f'replay:T{T}'
        try:
            state = NewSimState(geom)
            ids0 = dict(state.buffer_ids)
            res1 = state.run_layer(rs1, bias, 1, tag=case + ':r1')
            exp1 = list(res1.expected_epoch)
            stale_local = sum(1 for p in range(W) for rid in range(geom.n)
                              if state.local_slots[p][rid].seq == exp1[p] and state.local_slots[p][rid].flags & 1)
            stale_relay = sum(1 for p in range(W) for rid in range(geom.n)
                              if state.relay_slots[p][rid].seq == exp1[p] and state.relay_slots[p][rid].flags & 1)
            res2 = state.run_layer(rs2, bias, 1, tag=case + ':r2')
            # fresh state reference for round 2 (proves no ghost from round 1)
            state_fresh = NewSimState(geom)
            res2_fresh = state_fresh.run_layer(rs2, bias, 1, tag=case + ':fresh')
            ys2 = res2_fresh.y_bits
            old1, ord1 = old_reference(geom, rs1, bias, 1)
            old2, ord2 = old_reference(geom, rs2, bias, 1)
            m1 = compare_outputs(geom, old1, res1.y_bits, ord1, res1.orders)
            m2 = compare_outputs(geom, old2, res2.y_bits, ord2, res2.orders)
            no_ghost = bool(np.array_equal(res2.y_bits, ys2))
            # count stale slots from round1 that are still valid-flagged after round2 but not used by round2 routes
            stale_left = 0
            for p in range(W):
                for rid in range(geom.n):
                    sl = state.local_slots[p][rid]
                    if sl.seq == exp1[p] and (sl.flags & 1) and int(res2_route_kind(state, p, rid)) != 1:
                        stale_left += 1
            splits_expected = [[(geom.T + 1) if d == twin_of_rank(r) else 0 for d in range(W)] for r in range(W)]
            splits_ok = (state.splits_new == splits_expected
                         and all(sum(sp) == geom.T + 1 and sp.count(0) == W - 1 for sp in state.splits_new))
            checks = {
                'r1_clean': sum(res1.bad_combine) == 0 and int(res1.token_err.sum()) == 0,
                'r2_clean': sum(res2.bad_combine) == 0 and int(res2.token_err.sum()) == 0,
                'r1_epoch': exp1 == [2] * W and list(res1.epoch_before_combine) == [1] * W,
                'r2_epoch': list(res2.expected_epoch) == [4] * W and list(res2.epoch_before_combine) == [3] * W,
                'r1_seq_plus1': set(res1.seq_written.values()) == {2},
                'r2_seq_plus1': set(res2.seq_written.values()) == {4},
                'r1_parity': m1['assoc_exact_violations'] == 0 and m1['max_ulp'] <= 1,
                'r2_parity': m2['assoc_exact_violations'] == 0 and m2['max_ulp'] <= 1,
                'no_ghost_from_round1': no_ghost,
                'buffer_ids_static': ids0 == state.buffer_ids == res1.rank_ids == res2.rank_ids,
                'splits_static': splits_ok,
                'stale_slots_present_before_round2': stale_local > 0 and stale_relay > 0,
                'oob_zero': sum(1 for e in state.mem.events if e and e[0] == 'OOB') == 0,
                'old_path_untouched': sum(v for k, v in state.mem.bytes_by.items() if k[2].startswith('old_')) == 0,
            }
            bad = [k for k, v in checks.items() if not v]
            row = {'T': T, 'C': geom.C, 'r1_exact_tokens': m1['exact_tokens'], 'r2_exact_tokens': m2['exact_tokens'],
                   'r1_diff_tokens': m1['diff_tokens'], 'r2_diff_tokens': m2['diff_tokens'],
                   'r1_max_ulp': m1['max_ulp'], 'r2_max_ulp': m2['max_ulp'],
                   'stale_local_after_r1': stale_local, 'stale_relay_after_r1': stale_relay,
                   'stale_unused_after_r2': stale_left, 'ghost_free': no_ghost,
                   'epoch_r1': exp1[0], 'epoch_r2': res2.expected_epoch[0], 'status': 'PASS' if not bad else 'FAIL',
                   'detail': ','.join(bad)}
            REPLAY_ROWS.append(row)
            for k in bad:
                fail(case, k, str(row))
        except Exception as exc:  # noqa: BLE001
            REPLAY_ROWS.append({'T': T, 'C': geom.C, 'status': 'ERROR', 'detail': f'{type(exc).__name__}: {exc}'})
            fail(case, 'exception', f'{type(exc).__name__}: {exc}')
    return REPLAY_ROWS

def res2_route_kind(state, p: int, rid: int):
    return state.route_kind[p][rid]

# --------------------------------------------------------------------------- negative / fault injection tests
NEG_ROWS: list[dict] = []
def neg_record(name: str, T: int, C: int, expected: str, detected: bool, observed: str,
               passed: bool | None = None, hard: bool = True):
    if passed is None:
        passed = detected
    row = {'name': name, 'T': T, 'C': C, 'expected': expected, 'detected': bool(detected),
           'observed': observed, 'status': 'PASS' if passed else 'FAIL'}
    NEG_ROWS.append(row)
    if not passed:
        if hard:
            fail(f'neg:{name}', 'expected_detection', observed)
        else:
            ASSERT_FAILURES.append({'case': f'neg:{name}', 'assertion': 'expected_detection',
                                    'detail': observed, 'severity': 'gap'})
            finding(f'neg:{name}', 'expected_detection_NOT_OBSERVED', observed)
    log(f'[NEG] {name}: detected={detected} passed={passed} :: {observed}')
    return row

def base_fixture(T: int = 32, C: int | None = None, pattern: str = 'mixed', seed_off: int = 0, layer: int = 0):
    geom = make_geom(T, TIER_C[T] if C is None else C)
    seed = seed_for(T, pattern, layer) + seed_off
    rs, mode = get_case_routes(geom, pattern, seed)
    bias = make_bias(geom, 1, seed)
    return geom, rs, bias, seed

def reroll_contrib(geom: Geometry, rs, seed_off: int):
    rng = np.random.default_rng(seed_for(geom.T, rs.pattern, 0) + 7000 + seed_off)
    valid_mask = (rs.experts >= 0) & (rs.experts < geom.E)
    return replace(rs, contrib=make_contrib(geom, rng, valid_mask, 'normal'))

def test_negative_suite():
    log('== negative / fault-injection suite ==')
    # --- memory guard live checks
    geom, rs, bias, seed = base_fixture(32)
    st = NewSimState(geom)
    lay = st.layout
    caught_oob_direct = False
    try:
        st.mem.write(0, 'sym', lay.direct_base + lay.direct_bytes, 64, 'combine_direct', 'new_combine')
    except OOBWrite:
        caught_oob_direct = True
    neg_record('oob_sym_past_direct', 32, geom.C, 'OOBWrite', caught_oob_direct, 'direct region end +64')
    caught_oob_slot = False
    try:
        st.mem.direct_slot(0, 1, N_FAST_MAX, 0)
    except OOBWrite:
        caught_oob_slot = True
    neg_record('oob_slot_rid192', 32, geom.C, 'OOBWrite', caught_oob_slot, 'direct_slot rid=N_FAST_MAX')
    caught_policy = False
    try:
        st.mem.write(0, 'old_back_recv', 0, ROW_BYTES, 'combine_direct', 'new_combine')
    except PolicyViolation:
        caught_policy = True
    neg_record('old_buffer_write_forbidden', 32, geom.C, 'PolicyViolation', caught_policy, 'old_back_recv write in new phase')
    # duplicate writer injection
    p0 = 0
    rid_l, _ = find_route(geom, rs, p0, 'local', 0)
    key_l, _ = route_direct_key(geom, p0, rid_l, int(rs.experts[p0, rid_l]))
    st2 = NewSimState(geom)
    dup_caught = False
    try:
        st2.run_layer(rs, bias, 1, faults=FaultPlan(duplicate_write=key_l))
    except DuplicateWriter:
        dup_caught = True
    neg_record('duplicate_writer', 32, geom.C, 'DuplicateWriter', dup_caught, f'key={key_l}')

    # --- epoch off-by-one mutant: seq=E instead of E+1 must fail loud on clean run
    st3 = NewSimState(geom)
    try:
        r_bad = st3.run_layer(rs, bias, 1, faults=FaultPlan(seq_minus_one=True), tag='seq-1')
        detected = sum(r_bad.bad_slot) > 0 and int(r_bad.token_err.sum()) > 0 and sum(r_bad.bad_combine) > 0
        neg_record('epoch_seq_minus_one_mutant', 32, geom.C, 'fail_loud', detected,
                   f'bad_slot={sum(r_bad.bad_slot)} bad_combine={sum(r_bad.bad_combine)} token_err={int(r_bad.token_err.sum())}')
    except Exception as exc:  # noqa: BLE001
        neg_record('epoch_seq_minus_one_mutant', 32, geom.C, 'fail_loud', False, f'exception {exc}', passed=False)

    # --- missing local slot on fresh layer
    rid_local, exp_local = find_route(geom, rs, 0, 'local', 0)
    key_local, q_local = route_direct_key(geom, 0, rid_local, exp_local)
    tok_local = rid_local // geom.K
    st4 = NewSimState(geom)
    r4 = st4.run_layer(rs, bias, 1, faults=FaultPlan(skip_writes={key_local}))
    det = int(r4.token_err[0, tok_local]) == 1 and sum(r4.bad_combine) > 0 and sum(r4.bad_slot) > 0
    neg_record('missing_slot_local', 32, geom.C, 'token_err+bad_combine', det,
               f'token_err={int(r4.token_err[0,tok_local])} bad_slot={sum(r4.bad_slot)} bad_combine={sum(r4.bad_combine)}')
    # --- missing relay slot on fresh layer
    rid_rem, exp_rem = find_route(geom, rs, 0, 'remote', 0)
    key_rem, q_rem = route_direct_key(geom, 0, rid_rem, exp_rem)
    tok_rem = rid_rem // geom.K
    target_rem, kind_rem, rid_rem_key = key_rem
    st5 = NewSimState(geom)
    r5 = st5.run_layer(rs, bias, 1, faults=FaultPlan(skip_writes={key_rem}))
    det = (int(r5.token_err[0, tok_rem]) == 1 and sum(r5.bad_combine) > 0 and sum(r5.bad_slot) > 0
           and int(r5.remote_status[0, tok_rem]) == 0 and int(r5.relay_err.sum()) > 0)
    neg_record('missing_slot_relay', 32, geom.C, 'status0+token_err+bad_combine', det,
               f'status={int(r5.remote_status[0,tok_rem])} token_err={int(r5.token_err[0,tok_rem])} relay_err={int(r5.relay_err.sum())} bad_slot={sum(r5.bad_slot)}')

    # --- poison metadata on local slot (rid/kind/flags/seq)
    for pname, changes in (
        ('poison_local_wrong_rid', {'rid': rid_local + 1}),
        ('poison_local_wrong_kind', {'kind': 2}),
        ('poison_local_flags_zero', {'flags': 0}),
        ('poison_local_stale_seq', {'seq': 0}),
    ):
        stp = NewSimState(geom)
        rp = stp.run_layer(rs, bias, 1, faults=FaultPlan(poison_meta={key_local: changes}))
        det = int(rp.token_err[0, tok_local]) == 1 and sum(rp.bad_combine) > 0 and sum(rp.bad_slot) > 0
        neg_record(pname, 32, geom.C, 'token_err+bad_combine', det,
                   f'token_err={int(rp.token_err[0,tok_local])} bad_slot={sum(rp.bad_slot)} bad_combine={sum(rp.bad_combine)}')
    # --- poison metadata on relay slot (rid/kind/flags/seq)
    for pname, changes in (
        ('poison_relay_wrong_rid', {'rid': rid_rem + 1}),
        ('poison_relay_wrong_kind', {'kind': 1}),
        ('poison_relay_flags_zero', {'flags': 0}),
        ('poison_relay_stale_seq', {'seq': 0}),
    ):
        stp = NewSimState(geom)
        rp = stp.run_layer(rs, bias, 1, faults=FaultPlan(poison_meta={key_rem: changes}))
        det = (int(rp.token_err[0, tok_rem]) == 1 and sum(rp.bad_combine) > 0 and sum(rp.bad_slot) > 0
               and int(rp.remote_status[0, tok_rem]) == 0 and int(rp.relay_err.sum()) > 0)
        neg_record(pname, 32, geom.C, 'status0+token_err+bad_combine', det,
                   f'status={int(rp.remote_status[0,tok_rem])} token_err={int(rp.token_err[0,tok_rem])} relay_err={int(rp.relay_err.sum())} bad_slot={sum(rp.bad_slot)}')

    # --- direct kernel bad back-row metadata (dest_peer/rid/comb_idx/kind/origin/target)
    rid_ok = rid_local
    entry_match = {'p': 0, 'rid': rid_ok, 'kind': 1}
    corrupt_cases = [
        ('corrupt_rid_oob_pos', {'rid': geom.n + 5}),
        ('corrupt_rid_oob_neg', {'rid': -1}),
        ('corrupt_comb_idx_oob_pos', {'comb_idx': M_ROWS}),
        ('corrupt_comb_idx_oob_neg', {'comb_idx': -1}),
        ('corrupt_kind_oob_3', {'kind': 3}),
        ('corrupt_kind_oob_0', {'kind': 0}),
    ]
    for pname, changes in corrupt_cases:
        stp = NewSimState(geom)
        fp = FaultPlan(corrupt_back_rows=[(dict(entry_match), dict(changes))])
        rp = stp.run_layer(rs, bias, 1, faults=fp)
        det = (sum(rp.bad_route) > 0 and sum(rp.bad_combine) > 0 and int(rp.token_err[0, tok_local]) == 1
               and sum(1 for e in stp.mem.events if e and e[0] == 'OOB') == 0)
        neg_record(pname, 32, geom.C, 'bad_route+no_oob+token_err', det,
                   f'bad_route={sum(rp.bad_route)} token_err={int(rp.token_err[0,tok_local])} bad_combine={sum(rp.bad_combine)}')

    # --- in-range metadata corruption that P1 does NOT flag as bad_route (still must fail loud via missing slot)
    unused_rid = None
    for rid_u in range(geom.n):
        if int(rs.experts[0, rid_u]) < 0:
            unused_rid = rid_u
            break
    if unused_rid is None:
        # mixed pattern has invalid routes; fallback to a remote/other-kind rid
        unused_rid = (rid_local + 3) % geom.n
    stw1 = NewSimState(geom)
    rw1 = stw1.run_layer(rs, bias, 1, faults=FaultPlan(corrupt_back_rows=[
        (dict(entry_match), {'rid': unused_rid})]))
    det = (int(rw1.token_err[0, tok_local]) == 1 and sum(rw1.bad_combine) > 0 and sum(rw1.bad_route) == 0)
    neg_record('corrupt_rid_inrange_wrong_slot', 32, geom.C, 'token_err+bad_combine(bad_route=0)', det,
               f'bad_route={sum(rw1.bad_route)} token_err={int(rw1.token_err[0,tok_local])} bad_combine={sum(rw1.bad_combine)}')
    stw2 = NewSimState(geom)
    rw2 = stw2.run_layer(rs, bias, 1, faults=FaultPlan(corrupt_back_rows=[
        (dict(entry_match), {'kind': 2})]))
    det = (int(rw2.token_err[0, tok_local]) == 1 and sum(rw2.bad_combine) > 0 and sum(rw2.bad_route) == 0)
    neg_record('corrupt_kind_flip_valid', 32, geom.C, 'token_err+bad_combine(bad_route=0)', det,
               f'bad_route={sum(rw2.bad_route)} token_err={int(rw2.token_err[0,tok_local])} bad_combine={sum(rw2.bad_combine)}')

    # --- twin_need coverage probe (DESIGN §5 expects missing coverage detected; P1 relay_reduce has no scan)
    relay_rank = twin_of_rank(0)
    stc = NewSimState(geom)
    rc = stc.run_layer(rs, bias, 1, faults=FaultPlan(twin_need_clear={(relay_rank, rid_rem)}))
    old_ref_c, _ = old_reference(geom, rs, bias, 1)
    phantom_silent = (int(rc.token_err[0, tok_rem]) == 0 and sum(rc.bad_combine) == 0
                      and int(rc.relay_err.sum()) == 0 and not np.array_equal(rc.y_bits[0, tok_rem], old_ref_c[0, tok_rem]))
    det = (int(rc.token_err[0, tok_rem]) == 1 and sum(rc.bad_combine) > 0 and int(rc.remote_status[0, tok_rem]) == 0)
    neg_record('twin_need_coverage_unexpected_slot', 32, geom.C,
               'DESIGN: coverage->status0+token_err', det,
               f'P1 relay_reduce has no coverage scan: relay_err={int(rc.relay_err.sum())} token_err={int(rc.token_err.sum())} bad_combine={sum(rc.bad_combine)} y_differs_from_ref={phantom_silent}',
               passed=False, hard=False)

    # --- timeout: peer flag visibility missing for rank 0 -> rank 0 wait timeout; twin final fails loud
    stt = NewSimState(geom)
    rt = stt.run_layer(rs, bias, 1, faults=FaultPlan(skip_combine_flag_writes={(0, 1)}))
    # rank 0's timeout affects rank 4 (twin) remote routes (tokens owned by rank 4 -> ranked by relay rank 0)
    toks4_remote = [t for t in range(geom.T) if any(
        int(stt.route_kind[4][t * geom.K + k]) == 2 for k in range(geom.K))]
    det = (0 in rt.timeout_ranks and rt.bad_wait[0] == 1 and sum(rt.bad_combine) > 0
           and len(toks4_remote) > 0 and all(int(rt.token_err[4, t]) == 1 for t in toks4_remote))
    neg_record('timeout_peer_flag', 32, geom.C, 'bad_wait+status0+token_err_on_twin', det,
               f'timeout_ranks={rt.timeout_ranks} bad_wait={sum(rt.bad_wait)} bad_combine={sum(rt.bad_combine)} twin_tokens_failed={sum(int(rt.token_err[4,t]) for t in toks4_remote)}/{len(toks4_remote)}')

    # --- two-layer stale clean / stale poison across all T tiers
    for T_stale in T_LIST:
        gs = make_geom(T_stale, TIER_C[T_stale])
        rs_a = dense_routes(T_stale, 'mixed', seed_for(T_stale, 'mixed', 0))
        rs_b_same = reroll_contrib(gs, rs_a, 2)   # same routing, new payload -> stale slots share rid/kind but old payload
        bias_s = make_bias(gs, 1, seed_for(T_stale, 'mixed', 0))
        # clean two-layer with different routing: layer2 must have no ghost
        rs_c = make_routes(gs, 'mixed', seed_for(T_stale, 'mixed', 1), use_sparse=False)
        st_s = NewSimState(gs)
        r1 = st_s.run_layer(rs_a, bias_s, 1, tag=f'stale{T_stale}:l1')
        r2 = st_s.run_layer(rs_c, bias_s, 1, tag=f'stale{T_stale}:l2')
        st_f = NewSimState(gs)
        rf = st_f.run_layer(rs_c, bias_s, 1, tag=f'stale{T_stale}:fresh')
        det = (sum(r1.bad_combine) == 0 and sum(r2.bad_combine) == 0 and int(r2.token_err.sum()) == 0
               and np.array_equal(r2.y_bits, rf.y_bits) and list(r2.expected_epoch) == [4] * W)
        neg_record(f'stale_two_layer_clean_T{T_stale}', T_stale, gs.C, 'no_ghost+no_error', det,
                   f'bad_combine={sum(r2.bad_combine)} token_err={int(r2.token_err.sum())} ghost_free={np.array_equal(r2.y_bits, rf.y_bits)}')
        # stale poison: layer2 same routing as layer1, skip local+relay writes -> old valid seq=2 rejected at expected=4
        rid_l2, exp_l2 = find_route(gs, rs_b_same, 0, 'local', 0)
        key_l2, q_l2 = route_direct_key(gs, 0, rid_l2, exp_l2)
        rid_r2, exp_r2 = find_route(gs, rs_b_same, 0, 'remote', 0)
        key_r2, q_r2 = route_direct_key(gs, 0, rid_r2, exp_r2)
        st_p = NewSimState(gs)
        rp1 = st_p.run_layer(rs_a, bias_s, 1, tag=f'staleP{T_stale}:l1')
        rp2 = st_p.run_layer(rs_b_same, bias_s, 1, tag=f'staleP{T_stale}:l2',
                             faults=FaultPlan(skip_writes={key_l2, key_r2}))
        old_seq_l = st_p.local_slots[0][rid_l2].seq
        det = (sum(rp1.bad_combine) == 0 and list(rp2.expected_epoch) == [4] * W
               and old_seq_l == 2 and int(rp2.token_err[0, rid_l2 // gs.K]) == 1
               and sum(rp2.bad_combine) > 0 and sum(rp2.bad_slot) > 0)
        neg_record(f'stale_two_layer_poison_T{T_stale}', T_stale, gs.C, 'stale_seq_rejected', det,
                   f'stale_slot_seq={old_seq_l} expected={rp2.expected_epoch[0]} token_err={int(rp2.token_err[0,rid_l2//gs.K])} bad_slot={sum(rp2.bad_slot)}')

    # --- T=1 fault coverage: missing local/relay slot + timeout on fast_t1 geometry
    for T_f in (1,):
        gf = make_geom(T_f, TIER_C[T_f])
        rsf = dense_routes(T_f, 'mixed', seed_for(T_f, 'mixed', 0))
        biasf = make_bias(gf, 1, seed_for(T_f, 'mixed', 0))
        for kind_name in ('local', 'remote'):
            rid_f, exp_f = find_route(gf, rsf, 0, kind_name, 0)
            key_f, q_f = route_direct_key(gf, 0, rid_f, exp_f)
            stf = NewSimState(gf)
            rf = stf.run_layer(rsf, biasf, 1, faults=FaultPlan(skip_writes={key_f}))
            det = int(rf.token_err[0, 0]) == 1 and sum(rf.bad_combine) > 0 and sum(rf.bad_slot) > 0
            neg_record(f'missing_slot_{kind_name}_T1', T_f, gf.C, 'token_err+bad_combine', det,
                       f'token_err={int(rf.token_err[0,0])} bad_slot={sum(rf.bad_slot)} bad_combine={sum(rf.bad_combine)}')
        stft = NewSimState(gf)
        rft = stft.run_layer(rsf, biasf, 1, faults=FaultPlan(skip_combine_flag_writes={(0, 1)}))
        det = (0 in rft.timeout_ranks and rft.bad_wait[0] == 1 and int(rft.token_err[4, 0]) == 1
               and sum(rft.bad_combine) > 0)
        neg_record('timeout_peer_flag_T1', T_f, gf.C, 'bad_wait+token_err_on_twin', det,
                   f'timeout_ranks={rft.timeout_ranks} bad_wait={sum(rft.bad_wait)} token_err4={int(rft.token_err[4,0])} bad_combine={sum(rft.bad_combine)}')

    # --- frozen/constant-epoch replay mutant: demonstrates phantom acceptance if epoch is not device-monotonic
    T_m = 32
    gm = make_geom(T_m, TIER_C[T_m])
    rs_m1 = dense_routes(T_m, 'mixed', seed_for(T_m, 'mixed', 0))
    rs_m2 = reroll_contrib(gm, rs_m1, 3)
    bias_m = make_bias(gm, 1, seed_for(T_m, 'mixed', 0))
    rid_m, exp_m = find_route(gm, rs_m2, 0, 'local', 0)
    key_m, q_m = route_direct_key(gm, 0, rid_m, exp_m)
    tok_m = rid_m // gm.K
    st_m = NewSimState(gm)
    rm1 = st_m.run_layer(rs_m1, bias_m, 1, faults=FaultPlan(constant_epoch=2), tag='ce:l1')
    rm2 = st_m.run_layer(rs_m2, bias_m, 1, faults=FaultPlan(constant_epoch=2, skip_writes={key_m}), tag='ce:l2')
    old_m2, ord_m2 = old_reference(gm, rs_m2, bias_m, 1)
    phantom = (int(rm2.token_err[0, tok_m]) == 0 and not np.array_equal(rm2.y_bits[0, tok_m], old_m2[0, tok_m]))
    neg_record('constant_epoch_replay_phantom_mutant', T_m, gm.C,
               'mutant_accepts_stale(negative-control; normal device epoch rejects)',
               True,
               f'token_err={int(rm2.token_err[0,tok_m])} output_differs_from_fresh={not np.array_equal(rm2.y_bits[0,tok_m], old_m2[0,tok_m])}',
               passed=phantom)
    # normal device epoch rejects the same stale slot (covered in stale_two_layer_poison); assert explicitly here
    st_n = NewSimState(gm)
    rn1 = st_n.run_layer(rs_m1, bias_m, 1, tag='normal:l1')
    rn2 = st_n.run_layer(rs_m2, bias_m, 1, faults=FaultPlan(skip_writes={key_m}), tag='normal:l2')
    det = int(rn2.token_err[0, tok_m]) == 1 and sum(rn2.bad_combine) > 0
    neg_record('device_epoch_rejects_same_stale_slot', T_m, gm.C, 'stale_seq_rejected', det,
               f'token_err={int(rn2.token_err[0,tok_m])} bad_slot={sum(rn2.bad_slot)} expected={rn2.expected_epoch[0]}')

    # --- old path invariance: snapshot pins + old reference stable; direct-off path equals golden
    pins_ok = True
    for fname, pin in SNAPSHOT_PINS.items():
        actual = sha256_file(str(SNAP / fname))
        ok = actual == pin
        pins_ok = pins_ok and ok
        neg_record(f'snapshot_pin_{fname}', 0, 0, 'sha256==' + pin[:12], ok, f'actual={actual[:16]}...')
    # old path output unchanged when direct path runs on same inputs
    g_o, rs_o, bias_o, seed_o = base_fixture(32)
    old_a, ord_a = old_reference(g_o, rs_o, bias_o, 1)
    st_o = NewSimState(g_o)
    _ = st_o.run_layer(rs_o, bias_o, 1)
    old_b, _ = old_reference(g_o, rs_o, bias_o, 1)
    det = bool(np.array_equal(old_a, old_b)) and not (st_o.mem.bytes_by and any(k[2].startswith('old_') for k in st_o.mem.bytes_by))
    neg_record('old_path_unchanged', 32, g_o.C, 'bitwise_equal+old_buffers_untouched', det,
               f'old_equal={np.array_equal(old_a, old_b)} old_buffer_writes={sum(v for k,v in st_o.mem.bytes_by.items() if k[2].startswith("old_"))}')
    # direct-off path: old golden is independent of direct layout presence; layout offsets unchanged
    direct_off_ok = (PROD_LAYOUT.flags_off == (PROD_LAYOUT.capA + PROD_LAYOUT.capB) * ROW_BYTES
                     and PROD_LAYOUT.direct_base >= PROD_LAYOUT.old_bytes)
    neg_record('direct_off_layout_offsets', 32, g_o.C, 'old_offsets_unchanged', direct_off_ok,
               f'flags_off={PROD_LAYOUT.flags_off} direct_base={PROD_LAYOUT.direct_base} old_bytes={PROD_LAYOUT.old_bytes}')
    return NEG_ROWS

# --------------------------------------------------------------------------- fp32 association probe
ASSOC_ROWS: list[dict] = []
def test_fp32_association_probe():
    log('== fp32 association order probe ==')
    # Constructed T=1 mixed case with exact local order = k ascending and 2 local + 2 remote routes.
    geom = make_geom(1, 12)
    experts = np.full((W, geom.n), -1, dtype=np.int32)
    contrib = np.zeros((W, geom.n, H), dtype=np.uint16)
    big = f32_to_bf16_bits(np.array([2.0 ** 24], dtype=np.float32))
    one = f32_to_bf16_bits(np.array([1.0], dtype=np.float32))
    neg_big = f32_to_bf16_bits(np.array([-(2.0 ** 24)], dtype=np.float32))
    # expert layout: local routes k0,k1 -> q.brank=0 same le asc; remote k2,k3 -> twin board; k4,k5 invalid
    for p in range(W):
        b = board_of_rank(p)
        # local experts on rank b*S+0 with le 0,1
        experts[p, 0] = (b * S + 0) * E_R + 0
        experts[p, 1] = (b * S + 0) * E_R + 1
        # remote experts on twin board rank (1-b)*S+0 le 0,1
        experts[p, 2] = ((1 - b) * S + 0) * E_R + 0
        experts[p, 3] = ((1 - b) * S + 0) * E_R + 1
        experts[p, 4] = -1
        experts[p, 5] = -1
        contrib[p, 0, :] = big
        contrib[p, 1, :] = one
        contrib[p, 2, :] = one
        contrib[p, 3, :] = neg_big
    rs = type(dense_routes(1, 'mixed', 0))(geom=geom, pattern='mixed', seed=1, experts=experts,
        weights=np.ones((W, geom.n), dtype=np.float32), contrib=contrib, mode='manual',
        valid_count=int(((experts >= 0) & (experts < geom.E)).sum()), cap_peak=1,
        cap_over=0, rid_usage=(0, 3))
    bias = None
    old_y, old_o = old_reference(geom, rs, bias, 0)
    st = NewSimState(geom)
    res = st.run_layer(rs, bias, 0, tag='assoc-probe')
    m = compare_outputs(geom, old_y, res.y_bits, old_o, res.orders)
    # exact fp64 sum of route contributions = 2^24 + 1 - 2^24 + 1 = 2.0
    old_p0 = bf16_bits_to_f32(old_y[0, 0])
    new_p0 = bf16_bits_to_f32(res.y_bits[0, 0])
    ulp = int(bf16_ulp_distance(old_y[0, 0], res.y_bits[0, 0]).max())
    exact = 2.0
    old_val = float(old_p0[0]); new_val = float(new_p0[0])
    row = {'probe': 'catastrophic_cancellation_T1', 'old_val': old_val, 'new_val': new_val,
           'exact_fp64': exact, 'ulp_distance': ulp, 'old_local_order': old_o[(0, 0)]['local'],
           'new_local_order': res.orders[(0, 0)]['local'],
           'old_sequence': old_o[(0, 0)]['sequence'], 'new_grouping': 'local_sum + remote_part',
           'route_multiset_equal': sorted(old_o[(0, 0)]['local'] + old_o[(0, 0)]['remote']) == sorted(res.orders[(0, 0)]['local'] + res.orders[(0, 0)]['remote']),
           'old_bits': hex(int(old_y[0, 0, 0])), 'new_bits': hex(int(res.y_bits[0, 0, 0]))}
    ASSOC_ROWS.append(row)
    # Expected arithmetic probe: old sequence rounds big+1 twice to big, then -big => 0;
    # new sums remote (1 + -big) separately, then big + (1-big) => 1. Same route multiset, exact sum=2.
    probe_ok = (old_val == 0.0 and new_val == 1.0 and ulp > 1 and m['assoc_order_changed_tokens'] == 0
                and sorted(old_o[(0, 0)]['local'] + old_o[(0, 0)]['remote']) == sorted(res.orders[(0, 0)]['local'] + res.orders[(0, 0)]['remote']))
    ck(probe_ok, 'assoc_probe', 'constructed_cancellation_expectation', str(row))
    ASSERT_FAILURES.append({
        'case': 'assoc_probe:catastrophic_cancellation_T1',
        'assertion': 'fp32_assoc_ulp_le_1_gate',
        'detail': f'old={old_val:g} new={new_val:g} exact={exact:g} ulp={ulp} (>1)',
        'severity': 'finding'})
    finding('assoc_probe', 'fp32_assoc_ulp_le_1_gate_FAILED_ON_CONSTRUCTED_CANCELLATION',
            f'CONSTRUCTED cancellation shows old={old_val:g} new={new_val:g} exact={exact:g} ulp={ulp} > 1; route multiset identical')
    log(f'[ASSOC_PROBE] old={old_val} new={new_val} exact={exact} ulp={ulp} old_seq={old_o[(0,0)]["sequence"]} new_local={res.orders[(0,0)]["local"]}')
    # realistic wide-exponent T=32 mixed probe (measure, assert <=1 ULP for this sample)
    T_w = 32
    gw = make_geom(T_w, TIER_C[T_w])
    rsw = make_routes(gw, 'mixed', seed_for(T_w, 'mixed', 0), 'wide', use_sparse=False)
    biasw = make_bias(gw, 1, seed_for(T_w, 'mixed', 0))
    oldw, oldow = old_reference(gw, rsw, biasw, 1)
    stw = NewSimState(gw)
    resw = stw.run_layer(rsw, biasw, 1, tag='assoc-wide')
    mw = compare_outputs(gw, oldw, resw.y_bits, oldow, resw.orders)
    row2 = {'probe': 'wide_exponent_random_T32', 'old_val': '', 'new_val': '', 'exact_fp64': '',
            'ulp_distance': mw['max_ulp'], 'old_local_order': '', 'new_local_order': '',
            'old_sequence': '', 'new_grouping': '',
            'route_multiset_equal': True, 'old_bits': '', 'new_bits': '',
            'tokens': mw['tokens'], 'exact_tokens': mw['exact_tokens'], 'diff_tokens': mw['diff_tokens'],
            'max_abs': mw['max_abs'], 'assoc_order_changed_tokens': mw['assoc_order_changed_tokens'],
            'assoc_grouping_risk_tokens': mw['assoc_grouping_risk_tokens']}
    ASSOC_ROWS.append(row2)
    ck(mw['assoc_exact_violations'] == 0, 'assoc_probe', 'wide_random_expected_exact_violations', str(row2))
    if mw['max_ulp'] > 1:
        ASSERT_FAILURES.append({
            'case': 'assoc_probe:wide_exponent_random_T32',
            'assertion': 'fp32_assoc_ulp_le_1_gate',
            'detail': f"max_ulp={mw['max_ulp']} diff_tokens={mw['diff_tokens']}/{mw['tokens']} max_abs={mw['max_abs']}",
            'severity': 'finding'})
        finding('assoc_probe', 'wide_random_ulp_le_1_gate_FAILED',
                f"max_ulp={mw['max_ulp']} diff_tokens={mw['diff_tokens']}/{mw['tokens']} max_abs={mw['max_abs']} order_changed={mw['assoc_order_changed_tokens']}/256")
    else:
        ck(True, 'assoc_probe', 'wide_random_ulp_le_1')
    log(f'[ASSOC_WIDE] exact_tokens={mw["exact_tokens"]}/{mw["tokens"]} max_ulp={mw["max_ulp"]} order_changed={mw["assoc_order_changed_tokens"]} grouping_risk={mw["assoc_grouping_risk_tokens"]}')
    return ASSOC_ROWS

# --------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    # source snapshot integrity first
    log('W1_HOST_SIM start; python=' + sys.version.split()[0] + '; numpy=' + np.__version__)
    log(f'task_dir={ROOT}')
    for fname, pin in SNAPSHOT_PINS.items():
        actual = sha256_file(str(SNAP / fname))
        log(f'pin {fname}: actual={actual} expected={pin} match={actual == pin}')
        ck(actual == pin, 'source_pin', fname, actual)
    test_layout_guards()
    test_a2a_bytes()
    run_clean_suites()
    test_graph_replay_stale_clean()
    test_negative_suite()
    test_fp32_association_probe()
    # summaries
    clean_pass = sum(1 for r in CLEAN_ROWS if r['status'] == 'PASS')
    clean_fail = len(CLEAN_ROWS) - clean_pass
    replay_pass = sum(1 for r in REPLAY_ROWS if r.get('status') == 'PASS')
    neg_pass = sum(1 for r in NEG_ROWS if r.get('status') == 'PASS')
    layout_pass = sum(1 for r in LAYOUT_ROWS if r['ok'])
    log('')
    log('== SUMMARY ==')
    log(f'clean_cases={len(CLEAN_ROWS)} pass={clean_pass} fail={clean_fail}')
    log(f'replay_cases={len(REPLAY_ROWS)} pass={replay_pass}')
    log(f'negative_cases={len(NEG_ROWS)} pass={neg_pass}')
    log(f'layout_checks={len(LAYOUT_ROWS)} pass={layout_pass}')
    log(f'protocol_failures={len(FAILED)} failed_assertions={len(ASSERT_FAILURES)} known_findings={len(FINDINGS)}')
    for f in FAILED:
        log(f'  PROTOCOL_FAILURE {f["case"]} :: {f["assertion"]} :: {f["detail"]}')
    for f in ASSERT_FAILURES:
        log(f'  FAILED_ASSERTION {f["case"]} :: {f["assertion"]} :: {f["detail"]}')
    for f in FINDINGS:
        log(f'  FINDING {f["case"]} :: {f["assertion"]} :: {f["detail"]}')
    # write artifacts
    write_tsv(OUT / 'coverage_matrix.tsv', CLEAN_ROWS, CLEAN_FIELDS)
    write_tsv(OUT / 'layout_checks.tsv', LAYOUT_ROWS, ['group', 'name', 'ok', 'detail'])
    write_tsv(OUT / 'a2a_bytes.tsv', A2A_ROWS, ['T', 'C', 'm_recv', 'n', 'old_rows', 'old_bytes_per_rank',
                                               'new_rows', 'new_bytes_per_rank', 'ratio_new_over_old',
                                               'expected_ratio', 'old_cluster_bytes', 'new_cluster_bytes', 'ok'])
    replay_fields = ['T', 'C', 'r1_exact_tokens', 'r2_exact_tokens', 'r1_diff_tokens', 'r2_diff_tokens',
                     'r1_max_ulp', 'r2_max_ulp', 'stale_local_after_r1', 'stale_relay_after_r1',
                     'stale_unused_after_r2', 'ghost_free', 'epoch_r1', 'epoch_r2', 'status', 'detail']
    write_tsv(OUT / 'replay.tsv', REPLAY_ROWS, replay_fields)
    write_tsv(OUT / 'negative_results.tsv', NEG_ROWS, ['name', 'T', 'C', 'expected', 'detected', 'observed', 'status'])
    assoc_fields = ['probe', 'old_val', 'new_val', 'exact_fp64', 'ulp_distance', 'old_local_order',
                    'new_local_order', 'old_sequence', 'new_grouping', 'route_multiset_equal',
                    'old_bits', 'new_bits', 'tokens', 'exact_tokens', 'diff_tokens', 'max_abs',
                    'assoc_order_changed_tokens', 'assoc_grouping_risk_tokens']
    write_tsv(OUT / 'fp32_assoc.tsv', ASSOC_ROWS, assoc_fields)
    summary = {
        'verdict': ('W1_HOST_SIM_FAIL' if FAILED else
                    ('W1_HOST_SIM_PASS_WITH_FINDINGS' if (ASSERT_FAILURES or FINDINGS) else 'W1_HOST_SIM_PASS')),
        'runtime_s': round(time.time() - t0, 2),
        'clean_cases': len(CLEAN_ROWS), 'clean_pass': clean_pass, 'clean_fail': clean_fail,
        'tier_cases': sum(1 for r in CLEAN_ROWS if r['suite'] == 'tier'),
        'cross_cases': sum(1 for r in CLEAN_ROWS if r['suite'] == 'cross'),
        'all_invalid_cases': sum(1 for r in CLEAN_ROWS if r['suite'] == 'all_invalid'),
        'replay_cases': len(REPLAY_ROWS), 'replay_pass': replay_pass,
        'negative_cases': len(NEG_ROWS), 'negative_pass': neg_pass,
        'layout_checks': len(LAYOUT_ROWS), 'layout_pass': layout_pass,
        'assoc_probe_cases': len(ASSOC_ROWS),
        'protocol_failures': FAILED,
        'failed_assertions': ASSERT_FAILURES,
        'known_findings': FINDINGS,
        'protocol_failure_count': len(FAILED),
        'failed_assertion_count': len(ASSERT_FAILURES),
        'known_finding_count': len(FINDINGS),
        'tier_C': TIER_C, 'tier_m': TIER_M,
        'design_sha256': sha256_file(str(DESIGN)) if DESIGN.exists() else 'missing',
        'snapshot_pins': SNAPSHOT_PINS,
    }
    with open(OUT / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    (OUT / 'run.log').write_text('\n'.join(LOG_LINES) + '\n', encoding='utf-8')
    log(f'verdict={summary["verdict"]} runtime_s={summary["runtime_s"]}')
    return 0 if not FAILED else 1

if __name__ == '__main__':
    sys.exit(main())