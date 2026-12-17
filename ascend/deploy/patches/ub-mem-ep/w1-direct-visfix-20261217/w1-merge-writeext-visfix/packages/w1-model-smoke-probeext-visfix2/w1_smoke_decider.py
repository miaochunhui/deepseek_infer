#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-side validator for the W1 direct-path real-model smoke artifacts.

No torch/NPU imports. Validates:
  - pinned gate5 log: 8 ranks x 4 Ns (1,2,4,32), full capacity gate fields
    capacity/pad/bad_meta/bad_combine/bad_wait == 0, CAP_GATE_FINAL/METRICS_RESULT PASS
  - rank-0 gate5 JSON: ladder rows + capacity_overflow buffers
  - 8 rank probe JSONs: real mlp/deep_ep path counters and graph replay evidence
  - direct path kernels for T=2/4/32, T=1 old path, no static fallback
  - 8-rank symmetric direct sym layout, cached direct_ready/fast flags
  - T=32 exact shape n=192/m_recv=896/C=224/margin124
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import tempfile

SEQS = [1, 2, 4, 32]
T_GT1 = [2, 4, 32]
DIRECT_KERNELS = (
    "ub_tn_direct_dispatch_sender", "ub_tn_direct_dispatch_expand", "ub_direct_back_meta",
    "ub_tn_combine_direct", "ub_tn_relay_reduce", "ub_tn_combine_final_direct", "ub_direct_error_scan",
)
T1_KERNELS = (
    "ub_t1_dispatch_prep", "ub_t1_combine_pack", "ub_t1_combine_prep",
    "ub_t1_combine_twin", "ub_t1_combine_final",
)
ZERO_FIELDS = ("capacity", "pad", "bad_meta", "bad_combine", "bad_wait")
PROBE_EXT_SCHEMA = "w1-badcombine-probe-ext/v1"
VALID_MODES = ("eager", "capture", "replay")
EVENT_REQUIRED_FIELDS = (
    "seq", "call_index", "rank", "T", "N", "layer", "phase", "mode", "op",
    "reset", "bad_combine_before", "bad_combine_after", "bad_combine_delta",
    "bad_combine_observed", "bad_combine_gap_delta", "graph_replays_seen",
    "graph_replays_between", "bad_route_nonzero", "bad_route_len", "bad_route_indices",
    "token_err", "token_err_nonzero", "token_err_sum",
    "relay_err", "relay_err_nonzero", "relay_err_sum",
    "capacity_info", "sync_skipped", "breakdown_available",
    "unavailable", "tensor_sync_ops", "deferred_postprocess",
)
EVENT_BREAKDOWN_FIELDS = (
    "bad_route_nonzero", "bad_route_len", "bad_route_indices",
    "token_err", "token_err_nonzero", "token_err_sum",
    "relay_err", "relay_err_nonzero", "relay_err_sum",
)
COMBINE_READ_REQUIRED = (
    "seq", "call_index", "rank", "T", "N", "layer", "phase", "mode", "op",
    "bad_combine_before", "bad_combine_after", "bad_combine_delta",
    "bad_route_nonzero", "token_err", "relay_err", "sync_skipped",
)
RE_CAP_CHECK = re.compile(r"^CAP_GATE_CHECK rank=(\d+) N=(\d+) info=(\{.*\})$")
RE_CAP_FINAL = re.compile(r"^CAP_GATE_FINAL rank=(\d+) verdict=(\w+)")
RE_METRICS = re.compile(r"^METRICS_RESULT verdict=(\w+)")
RE_PROBE = re.compile(r"^W1_SMOKE_PROBE rank=(\d+) path=\S+ installed=(\d+) errors=(\d+)$")


def _as_dict(x):
    return x if isinstance(x, dict) else {}


def _count(mapping, key):
    return int(_as_dict(mapping).get(str(key), 0) or 0)


def _fields_zero(info):
    return all(int(info.get(f, -1)) == 0 for f in ZERO_FIELDS)


def _layout_sig(layout):
    keys = ("hidden", "capA", "capB", "sym_bytes", "direct_base", "direct_bytes",
            "direct_local_off", "direct_relay_off", "direct_slot_stride",
            "direct_n_max", "direct_ext_off")
    return tuple(layout.get(k) for k in keys)


def _known(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() not in ("", "unknown", "none", "null")
    return True


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _event_order(ev):
    try:
        return int(ev.get("call_index", ev.get("seq", 0)))
    except Exception:
        return 0


def _validate_probe_ext(rank, p, err, annotations):
    """Validate the w1-badcombine-probe-ext/v1 probe fields and bad_combine attribution."""
    if p.get("probe_schema") != PROBE_EXT_SCHEMA:
        err("probe_schema_rank%d=%r want=%s" % (rank, p.get("probe_schema"), PROBE_EXT_SCHEMA))
    mode = p.get("mode")
    if mode not in VALID_MODES:
        err("probe_mode_rank%d=%r" % (rank, mode))
    events = p.get("bad_combine_events")
    if not isinstance(events, list):
        err("probe_bad_combine_events_missing_rank%d=%r" % (rank, events))
        events = []
    combine_reads = p.get("combine_reads")
    if not isinstance(combine_reads, list) or not combine_reads:
        err("probe_combine_reads_missing_rank%d=%r" % (rank, combine_reads))
    else:
        for i, rec in enumerate(combine_reads):
            if not isinstance(rec, dict):
                err("combine_read_not_object_rank%d_idx%d" % (rank, i))
                continue
            missing = [k for k in COMBINE_READ_REQUIRED if k not in rec]
            if missing:
                err("combine_read_missing_fields_rank%d_idx%d=%s" % (rank, i, ",".join(missing)))
            rmode = rec.get("mode")
            if rmode not in VALID_MODES:
                err("combine_read_mode_rank%d_idx%d=%r" % (rank, i, rmode))
            elif rmode != "eager" and rec.get("sync_skipped") is not True:
                err("combine_read_graph_sync_skipped_false_rank%d_idx%d_mode=%s" % (rank, i, rmode))
    ms = p.get("max_seen")
    if not isinstance(ms, dict):
        err("probe_max_seen_missing_rank%d=%r" % (rank, ms))
        ms = {}
    for k in ("bad_combine", "bad_route_nonzero", "token_err_nonzero",
              "relay_err_nonzero", "trigger_geometry"):
        if k not in ms:
            err("probe_max_seen_missing_%s_rank%d" % (k, rank))
    tf = p.get("tensor_fields_found")
    if not isinstance(tf, dict):
        err("probe_tensor_fields_found_missing_rank%d=%r" % (rank, tf))
    else:
        for k in ("bad_route", "token_err", "relay_err", "bad_combine"):
            if k not in tf:
                err("probe_tensor_fields_missing_%s_rank%d" % (k, rank))
    if not isinstance(p.get("deferred_reads"), int):
        err("probe_deferred_reads_missing_rank%d=%r" % (rank, p.get("deferred_reads")))

    # Per-cache static cache channel breakdown (token_err/relay_err/bad_route).
    cc = p.get("cache_channels")
    cache_nz_sources = set()
    if not isinstance(cc, dict):
        err("probe_cache_channels_missing_rank%d=%r" % (rank, type(cc).__name__))
    else:
        caches_cc = cc.get("caches")
        mode_cc = cc.get("mode")
        if not isinstance(caches_cc, list) or not caches_cc:
            err("probe_cache_channels_empty_rank%d" % rank)
        else:
            direct_seen = False
            for c in caches_cc:
                if not isinstance(c, dict):
                    err("probe_cache_record_invalid_rank%d=%r" % (rank, type(c).__name__))
                    continue
                T_cc = c.get("T")
                fields_cc = _as_dict(c.get("fields"))
                if c.get("direct_ready") is True:
                    direct_seen = True
                    for f in ("token_err", "relay_err", "bad_route"):
                        fr = fields_cc.get(f)
                        if (not isinstance(fr, dict) or fr.get("present") is not True
                                or fr.get("available") is not True):
                            err("cache_channel_field_missing_rank%d_T%s_%s" % (rank, T_cc, f))
                            continue
                        nz = fr.get("nonzero")
                        idxs = fr.get("indices")
                        if not _is_int(nz) or not isinstance(idxs, list):
                            err("cache_channel_breakdown_missing_rank%d_T%s_%s" % (rank, T_cc, f))
                        elif nz <= 16 and len(idxs) != nz:
                            err("cache_channel_indices_mismatch_rank%d_T%s_%s nonzero=%s len=%s" % (
                                rank, T_cc, f, nz, len(idxs)))
                        if _is_int(nz) and nz > 0:
                            cache_nz_sources.add(f)
                if c.get("sync_skipped") is True and mode_cc == "eager":
                    err("cache_channels_sync_skipped_eager_rank%d" % rank)
                if mode_cc != "eager":
                    if c.get("sync_skipped") is not True:
                        err("cache_channel_graph_sync_forbidden_rank%d" % rank)
                    for f in ("token_err", "relay_err", "bad_route"):
                        fr = fields_cc.get(f)
                        if isinstance(fr, dict) and fr.get("present") and fr.get("sync_skipped") is not True:
                            err("cache_channel_graph_sync_forbidden_rank%d_%s" % (rank, f))
            if not direct_seen:
                err("probe_cache_channels_no_direct_cache_rank%d" % rank)

    ordered = sorted([e for e in events if isinstance(e, dict)], key=_event_order)
    baseline = 0
    prev_replays = 0
    source_notes = []
    has_delta_event = False
    has_breakdown_event = False
    for idx, ev in enumerate(ordered):
        missing = [k for k in EVENT_REQUIRED_FIELDS if k not in ev]
        if missing:
            err("bad_combine_event_missing_fields_rank%d_idx%d=%s" % (rank, idx, ",".join(missing)))
            continue
        emode = ev.get("mode")
        if emode not in VALID_MODES:
            err("bad_combine_event_mode_rank%d_idx%d=%r" % (rank, idx, emode))
            continue
        sync_skipped = ev.get("sync_skipped")
        if not isinstance(sync_skipped, bool):
            err("bad_combine_event_sync_skipped_not_bool_rank%d_idx%d" % (rank, idx))
        delta = ev.get("bad_combine_delta")
        before = ev.get("bad_combine_before")
        after = ev.get("bad_combine_after")
        reset_flag = bool(ev.get("reset", False))
        nonzero_event = bool((_is_int(delta) and delta > 0)
                             or any(_is_int(ev.get(k)) and ev.get(k) > 0 for k in
                                    ("bad_route_nonzero", "token_err_nonzero", "relay_err_nonzero")))
        if _is_int(delta) and delta > 0:
            has_delta_event = True
        if _is_int(ev.get("bad_combine_gap_delta")) and ev.get("bad_combine_gap_delta") > 0:
            has_delta_event = True
        if _is_int(before) and _is_int(after) and after > before:
            has_delta_event = True
        if any(_is_int(ev.get(k)) and ev.get(k) > 0 for k in
               ("bad_route_nonzero", "token_err_nonzero", "relay_err_nonzero")):
            has_breakdown_event = True
        geo_vals = {k: ev.get(k) for k in ("T", "N", "layer", "phase", "mode", "op")}
        if emode != "eager":
            if sync_skipped is not True:
                err("graph_sync_skipped_false_rank%d_idx%d_mode=%s" % (rank, idx, emode))
            if ev.get("tensor_sync_ops") or ev.get("used_tolist") is True or ev.get("sync_ops"):
                err("graph_tensor_sync_forbidden_rank%d_idx%d" % (rank, idx))
            if _is_int(delta) and delta > 0:
                err("graph_event_claims_delta_without_host_read_rank%d_idx%d" % (rank, idx))
            if nonzero_event:
                for k, v in geo_vals.items():
                    if not _known(v):
                        err("bad_combine_event_geometry_unknown_%s_rank%d_idx%d=%r" % (k, rank, idx, v))
            if _is_int(ev.get("graph_replays_seen")):
                prev_replays = int(ev["graph_replays_seen"])
            continue
        if sync_skipped is not False:
            err("eager_event_sync_skipped_rank%d_idx%d=%r" % (rank, idx, sync_skipped))
        if not _is_int(before) or not _is_int(after) or not _is_int(delta):
            err("bad_combine_event_missing_scalar_values_rank%d_idx%d before=%r after=%r delta=%r" % (
                rank, idx, before, after, delta))
            continue
        if reset_flag:
            expected = before - baseline
            if expected < 0:
                expected = before
            if delta != expected:
                err("bad_combine_delta_mismatch_reset_rank%d_idx%d before=%d after=%d delta=%s expected=%d" % (
                    rank, idx, before, after, delta, expected))
            if expected > 0 and delta == 0:
                err("reset_swallowed_increment_rank%d_idx%d before=%d baseline=%d" % (
                    rank, idx, before, baseline))
            if after != 0:
                err("reset_after_nonzero_rank%d_idx%d after=%d" % (rank, idx, after))
            baseline = after
        else:
            expected = after - before
            if delta != expected:
                err("bad_combine_delta_mismatch_rank%d_idx%d before=%d after=%d delta=%s expected=%d" % (
                    rank, idx, before, after, delta, expected))
            if after > before and delta == 0:
                err("bad_combine_increment_unattributed_rank%d_idx%d before=%d after=%d delta=0" % (
                    rank, idx, before, after))
            gap = before - baseline
            if gap > 0:
                cur_reps = ev.get("graph_replays_seen", 0)
                reps_between = ev.get("graph_replays_between", 0)
                replay_gap = ((_is_int(reps_between) and reps_between > 0)
                              or (_is_int(cur_reps) and cur_reps > prev_replays))
                if replay_gap:
                    note = ("badcombine_gap rank=%d seq=%s gap_delta=%d graph_replays_between=%s "
                            "before=%d baseline=%d") % (
                        rank, ev.get("seq"), gap, ev.get("graph_replays_between"), before, baseline)
                    if annotations is not None:
                        annotations.append(note)
                else:
                    err("bad_combine_increment_missed_between_events_rank%d_idx%d baseline=%d before=%d gap=%d" % (
                        rank, idx, baseline, before, gap))
            baseline = after
        if _is_int(ev.get("graph_replays_seen")):
            prev_replays = int(ev["graph_replays_seen"])
        if nonzero_event:
            for k, v in geo_vals.items():
                if not _known(v):
                    err("bad_combine_event_geometry_unknown_%s_rank%d_idx%d=%r" % (k, rank, idx, v))
        if nonzero_event or reset_flag:
            missing_br = [k for k in EVENT_BREAKDOWN_FIELDS if k not in ev]
            if missing_br:
                err("bad_combine_event_breakdown_missing_rank%d_idx%d=%s" % (
                    rank, idx, ",".join(missing_br)))
            else:
                te = ev.get("token_err")
                re_ = ev.get("relay_err")
                te_list = isinstance(te, list)
                re_list = isinstance(re_, list)
                if not te_list or not re_list:
                    err("bad_combine_event_breakdown_not_list_rank%d_idx%d token_err=%r relay_err=%r" % (
                        rank, idx, type(te).__name__, type(re_).__name__))
                else:
                    if int(ev.get("token_err_nonzero", -1)) != sum(1 for x in te if int(x) != 0):
                        err("token_err_nonzero_mismatch_rank%d_idx%d" % (rank, idx))
                    if int(ev.get("token_err_sum", 0)) != sum(int(x) for x in te):
                        err("token_err_sum_mismatch_rank%d_idx%d" % (rank, idx))
                    if int(ev.get("relay_err_nonzero", -1)) != sum(1 for x in re_ if int(x) != 0):
                        err("relay_err_nonzero_mismatch_rank%d_idx%d" % (rank, idx))
                    if int(ev.get("relay_err_sum", 0)) != sum(int(x) for x in re_):
                        err("relay_err_sum_mismatch_rank%d_idx%d" % (rank, idx))
                    t_val = ev.get("T")
                    bt = ev.get("breakdown_T")
                    t_len = bt if _is_int(bt) else t_val
                    if _is_int(t_len) and (len(te) != t_len or len(re_) != t_len):
                        err("event_err_len_mismatch_T_rank%d_idx%d T=%d token=%d relay=%d" % (
                            rank, idx, t_len, len(te), len(re_)))
                br_nz = ev.get("bad_route_nonzero")
                if not _is_int(br_nz) or not _is_int(ev.get("bad_route_len")):
                    err("bad_route_breakdown_missing_rank%d_idx%d" % (rank, idx))
                else:
                    idxs = ev.get("bad_route_indices")
                    if not isinstance(idxs, list):
                        err("bad_route_indices_missing_rank%d_idx%d" % (rank, idx))
                    elif br_nz <= 16 and len(idxs) != br_nz:
                        err("bad_route_indices_mismatch_rank%d_idx%d nonzero=%d len=%d" % (
                            rank, idx, br_nz, len(idxs)))
        if nonzero_event:
            br_nz = int(ev.get("bad_route_nonzero") or 0)
            te_nz = int(ev.get("token_err_nonzero") or 0)
            re_nz = int(ev.get("relay_err_nonzero") or 0)
            sources = []
            if br_nz > 0:
                sources.append("bad_route")
            if te_nz > 0:
                sources.append("token_err")
            if re_nz > 0:
                sources.append("relay_err")
            if not sources:
                err("badcombine_unattributed_rank%d_idx%d delta=%s" % (rank, idx, delta))
            else:
                if te_nz > 0:
                    primary = "token_err"
                elif re_nz > 0:
                    primary = "relay_err"
                else:
                    primary = "bad_route"
                note = ("badcombine_source rank=%d seq=%s sources=%s attributed_to=%s "
                        "bad_route=%d token_err=%d relay_err=%d delta=%s") % (
                    rank, ev.get("seq"), "+".join(sources), primary, br_nz, te_nz, re_nz, delta)
                source_notes.append(note)
                if annotations is not None:
                    annotations.append(note)

    cap_bad = 0
    for rec in p.get("capacity_reads") or []:
        info = _as_dict(rec.get("info") if isinstance(rec, dict) else rec)
        try:
            cap_bad = max(cap_bad, int(info.get("bad_combine", 0) or 0))
        except Exception:
            pass
    max_bad = 0
    if isinstance(ms, dict):
        try:
            max_bad = int(ms.get("bad_combine", 0) or 0)
        except Exception:
            max_bad = 0
    observed_bad = max(cap_bad, max_bad)
    if observed_bad > 0 or has_breakdown_event:
        if observed_bad > 0 and not has_delta_event:
            err("bad_combine_event_missing_rank%d observed_bad_combine=%d" % (rank, observed_bad))
        if observed_bad > 0 and not source_notes:
            err("badcombine_unattributed_rank%d observed_bad_combine=%d" % (rank, observed_bad))
    if cache_nz_sources and not has_breakdown_event:
        err("cache_channels_nonzero_unattributed_rank%d sources=%s" % (
            rank, "+".join(sorted(cache_nz_sources))))


def validate(identity, perf_json, perf_log, probes, rc_text, annotations=None):
    errors = []
    if annotations is None:
        annotations = []
    def err(msg):
        errors.append(msg)

    # Arm return code and rank-0 JSON.
    if str(rc_text).strip() != "0":
        err("arm_rc=%r want=0" % (rc_text,))
    if not isinstance(perf_json, dict):
        err("perf_json_missing_or_not_object")
        perf_json = {}
    ladder = perf_json.get("ladder") if isinstance(perf_json, dict) else None
    if not isinstance(ladder, list):
        ladder = []
    rows = {}
    for row in ladder:
        if isinstance(row, dict) and "N" in row:
            rows[int(row["N"])] = row
    if sorted(rows) != SEQS:
        err("perf_json_ladder_N=%s want=%s" % (sorted(rows), SEQS))
    cg = perf_json.get("capacity_gate") if isinstance(perf_json.get("capacity_gate"), dict) else {}
    if cg.get("verdict") != "PASS":
        err("perf_json_capacity_gate_verdict=%r" % (cg.get("verdict"),))
    for N in SEQS:
        row = rows.get(N)
        if not isinstance(row, dict):
            err("perf_json_missing_row_N%d" % N)
            continue
        co = row.get("capacity_overflow")
        if not isinstance(co, dict):
            err("perf_json_N%d_missing_capacity_overflow" % N)
            continue
        bufs = co.get("buffers")
        if not isinstance(bufs, list) or not bufs:
            err("perf_json_N%d_buffers_missing" % N)
        else:
            for i, info in enumerate(bufs):
                if not isinstance(info, dict) or not _fields_zero(info):
                    err("perf_json_N%d_buffer%d_nonzero_or_bad=%r" % (N, i, info))
        if co.get("gate") != "PASS":
            err("perf_json_N%d_cap_gate=%r" % (N, co.get("gate")))
        samples = row.get("samples") if isinstance(row.get("samples"), dict) else {}
        reps = samples.get("decode_steps_per_rep")
        if not isinstance(reps, list) or not reps or any(int(x) < 1 for x in reps):
            err("perf_json_N%d_decode_steps_per_rep=%r" % (N, reps))

    # Gate5 log: all 8 ranks x 4 Ns, full capacity fields including bad_combine/bad_wait.
    log_lines = str(perf_log).splitlines() if perf_log is not None else []
    cap_checks = {}
    cap_final = {}
    metrics = []
    probe_lines = {}
    for line in log_lines:
        m = RE_CAP_CHECK.match(line)
        if m:
            rank, N = int(m.group(1)), int(m.group(2))
            try:
                info = json.loads(m.group(3))
            except Exception as exc:
                err("cap_check_json_parse_rank%d_N%d=%r" % (rank, N, exc))
                continue
            cap_checks[(rank, N)] = info
        m = RE_CAP_FINAL.match(line)
        if m:
            cap_final[int(m.group(1))] = m.group(2)
        m = RE_METRICS.match(line)
        if m:
            metrics.append(m.group(1))
        m = RE_PROBE.match(line)
        if m:
            probe_lines[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    for rank in range(8):
        if cap_final.get(rank) != "PASS":
            err("cap_gate_final_rank%d=%r" % (rank, cap_final.get(rank)))
    # CAP_GATE_CHECK lines from 8 processes can be interleaved for >PIPE_BUF; the per-rank
    # probe JSONs (written separately) are the authoritative full-field capacity evidence.
    # Any CAP_GATE_CHECK line that did parse cleanly must still show all-zero fields.
    for (rank, N), info in cap_checks.items():
        if not isinstance(info, dict):
            continue
        if info.get("gate") != "PASS":
            err("CAP_GATE_CHECK_not_PASS_rank%d_N%d=%r" % (rank, N, info.get("gate")))
        bufs = info.get("buffers")
        if isinstance(bufs, list):
            for i, b in enumerate(bufs):
                if isinstance(b, dict) and not _fields_zero(b):
                    err("CAP_GATE_CHECK_nonzero_rank%d_N%d_buf%d=%r" % (rank, N, i, b))
        for f in ZERO_FIELDS:
            if f in info and int(info.get(f, -1)) != 0:
                err("CAP_GATE_CHECK_%s_nonzero_rank%d_N%d=%r" % (f, rank, N, info.get(f)))
    if len(metrics) != 8 or metrics.count("PASS") != 8:
        err("METRICS_RESULT_pass_count=%d/%d" % (metrics.count("PASS"), len(metrics)))
    if "main_exception" in perf_log or "AssertionError" in perf_log:
        # Only informational; real gate is rc + probe/probe exception below.
        pass

    # 8 rank probe JSONs.
    layout_sigs = {}
    if not isinstance(probes, dict) or sorted(probes) != list(range(8)):
        err("probe_rank_set=%s want=0..7" % (sorted(probes) if isinstance(probes, dict) else type(probes).__name__,))
    exp_real = os.path.realpath(identity.get("exp", "")) if identity.get("exp") else ""
    fork_real = os.path.realpath(identity.get("fork_b", "")) if identity.get("fork_b") else ""
    for rank in range(8):
        p = probes.get(rank) if isinstance(probes, dict) else None
        if not isinstance(p, dict):
            err("probe_missing_rank%d" % rank)
            continue
        if p.get("installed") is not True:
            err("probe_not_installed_rank%d" % rank)
        if p.get("rank") != rank:
            err("probe_rank_field_rank%d=%r" % (rank, p.get("rank")))
        if p.get("main_exception"):
            err("probe_main_exception_rank%d=%r" % (rank, p.get("main_exception")))
        if p.get("errors"):
            err("probe_errors_rank%d=%r" % (rank, p.get("errors")[:2]))
        if probe_lines and rank in probe_lines:
            installed, perr = probe_lines[rank]
            if installed != 1 or perr != 0:
                err("probe_log_rank%d installed=%d errors=%d" % (rank, installed, perr))

        env = _as_dict(p.get("env"))
        for k, want in (("UB950_EP_COMBINE_DIRECT", "1"), ("UB950_EP_FAST", "1"),
                        ("UB950_EP_FAST_TN", "1"), ("UB950_EP_CAP_POLICY", "tiered"),
                        ("DEEPINFER_UB_EP", "1"), ("DEEPINFER_ENFORCE_EAGER", "0"),
                        ("W1_BADCOMBINE_PROBE", "1")):
            if str(env.get(k)) != want:
                err("probe_env_rank%d_%s=%r want=%s" % (rank, k, env.get(k), want))

        origins = _as_dict(p.get("origins"))
        dep = origins.get("deep_ep")
        di = origins.get("deepinfer")
        cfg = origins.get("_config")
        if not dep or not fork_real or not os.path.realpath(dep).startswith(fork_real + os.sep):
            err("probe_origin_deep_ep_rank%d=%r fork=%r" % (rank, dep, fork_real))
        if not di or not exp_real or not os.path.realpath(di).startswith(exp_real + os.sep):
            err("probe_origin_deepinfer_rank%d=%r exp=%r" % (rank, di, exp_real))
        if not cfg or not exp_real or not os.path.realpath(cfg).startswith(exp_real + os.sep):
            err("probe_origin_config_rank%d=%r exp=%r" % (rank, cfg, exp_real))

        layouts = p.get("buffer_layouts")
        if not isinstance(layouts, list) or not layouts:
            err("probe_no_buffer_layout_rank%d" % rank)
        else:
            for li, lay in enumerate(layouts):
                if not isinstance(lay, dict):
                    err("probe_layout_not_object_rank%d_%d" % (rank, li))
                    continue
                if lay.get("direct_alloc") is not True:
                    err("layout_direct_alloc_false_rank%d" % rank)
                if str(lay.get("direct_guard_reason", "x")) != "":
                    err("layout_direct_guard_reason_rank%d=%r" % (rank, lay.get("direct_guard_reason")))
                if lay.get("bad_combine_alloc") is not True or lay.get("bad_wait_alloc") is not True:
                    err("layout_bad_error_tensors_missing_rank%d" % rank)
                if lay.get("has_capacity_report") is not True:
                    err("layout_no_capacity_report_rank%d" % rank)
                h = lay.get("hidden")
                db, dby = lay.get("direct_base"), lay.get("direct_bytes")
                ds = lay.get("direct_slot_stride")
                dnm = lay.get("direct_n_max")
                sb = lay.get("sym_bytes")
                lo, ro = lay.get("direct_local_off"), lay.get("direct_relay_off")
                doff = lay.get("direct_ext_off")
                if not isinstance(h, int) or h <= 0:
                    err("layout_hidden_bad_rank%d=%r" % (rank, h))
                    continue
                if not isinstance(db, int) or db <= 0 or db % 64 != 0:
                    err("layout_direct_base_bad_rank%d=%r" % (rank, db))
                if not isinstance(dby, int) or dby <= 0:
                    err("layout_direct_bytes_bad_rank%d=%r" % (rank, dby))
                if ds != h * 2 + 64:
                    err("layout_slot_stride_bad_rank%d=%r want=%d" % (rank, ds, h * 2 + 64))
                if dnm != 192:
                    err("layout_n_max_bad_rank%d=%r want=192" % (rank, dnm))
                if isinstance(db, int) and isinstance(dby, int) and isinstance(ds, int) and isinstance(dnm, int):
                    need = 2 * dnm * ds
                    if dby < need:
                        err("layout_direct_bytes_lt_raw_rank%d=%d<%d" % (rank, dby, need))
                    if isinstance(lo, int) and lo != db:
                        err("layout_local_off_bad_rank%d=%r want=%r" % (rank, lo, db))
                    if isinstance(ro, int) and isinstance(lo, int) and ro != lo + dnm * ds:
                        err("layout_relay_off_bad_rank%d=%r" % (rank, ro))
                    if isinstance(sb, int) and db is not None and dby is not None and sb != db + dby:
                        err("layout_sym_bytes_bad_rank%d=%r want=%r" % (rank, sb, db + dby))
                if not isinstance(doff, int) or doff <= h * 2 or doff % 32 != 0:
                    err("layout_ext_off_bad_rank%d=%r" % (rank, doff))
                layout_sigs.setdefault(rank, set()).add(_layout_sig(lay))
            if len(layout_sigs.get(rank, set())) != 1:
                err("layout_multiple_signatures_rank%d=%r" % (rank, layout_sigs.get(rank)))
    if layout_sigs:
        sigs = {rank: next(iter(v)) for rank, v in layout_sigs.items() if len(v) == 1}
        if len(set(sigs.values())) != 1:
            err("layout_asymmetry_across_ranks=%r" % (sigs,))

    # Per-rank static caches, real mlp/combine handshake, direct/T1 kernels, capacity reads, graphs.
    for rank in range(8):
        p = probes.get(rank) if isinstance(probes, dict) else None
        if not isinstance(p, dict):
            continue
        caches = _as_dict(p.get("static_caches"))
        for T in SEQS:
            c = caches.get(str(T))
            if not isinstance(c, dict):
                err("probe_missing_static_cache_rank%d_T%d" % (rank, T))
                continue
            if int(c.get("T", -1)) != T:
                err("cache_T_rank%d_T%d=%r" % (rank, T, c.get("T")))
            if int(c.get("K", -1)) != 6:
                err("cache_K_rank%d_T%d=%r want=6" % (rank, T, c.get("K")))
            if int(c.get("n", -1)) != T * 6:
                err("cache_n_rank%d_T%d=%r want=%d" % (rank, T, c.get("n"), T * 6))
            if not isinstance(c.get("m_recv"), int) or c["m_recv"] <= 0 or c["m_recv"] % 4 != 0:
                err("cache_m_recv_rank%d_T%d=%r" % (rank, T, c.get("m_recv")))
            if not isinstance(c.get("E_r"), int) or not (0 < c["E_r"] <= 128):
                err("cache_E_r_rank%d_T%d=%r" % (rank, T, c.get("E_r")))
            if not isinstance(c.get("S"), int) or not (0 < c["S"] <= 8):
                err("cache_S_rank%d_T%d=%r" % (rank, T, c.get("S")))
            if int(c.get("H", -1)) <= 0:
                err("cache_H_rank%d_T%d=%r" % (rank, T, c.get("H")))
            if T == 1:
                if c.get("fast_t1") is not True or c.get("fast_tn") is not False:
                    err("cache_T1_path_rank%d fast_t1=%r fast_tn=%r" % (rank, c.get("fast_t1"), c.get("fast_tn")))
                if c.get("direct_ready") is True:
                    err("cache_T1_direct_ready_true_rank%d" % rank)
            else:
                if c.get("fast_tn") is not True or c.get("direct_ready") is not True                         or str(c.get("direct_guard_reason", "x")) != "":
                    err("cache_T%d_direct_not_ready_rank%d=%r" % (T, rank, c))
                if c.get("direct_slot_stride") != int(c.get("H", 0)) * 2 + 64:
                    err("cache_slot_stride_rank%d_T%d=%r" % (rank, T, c.get("direct_slot_stride")))
                if int(c.get("m_recv", 0)) > 896:
                    err("cache_T%d_m_recv_gt_896_rank%d=%r" % (T, rank, c.get("m_recv")))
            if T == 32:
                if int(c.get("n", -1)) != 192 or int(c.get("m_recv", -1)) != 896 or int(c.get("C", -1)) != 224:
                    err("cache_T32_shape_rank%d n=%r m_recv=%r C=%r" % (rank, c.get("n"), c.get("m_recv"), c.get("C")))
                if c.get("cap_tier") != "margin124" or float(c.get("cap_sigma", -1)) != 8.0                         or int(c.get("cap_margin", -1)) != 124:
                    err("cache_T32_cap_rank%d tier=%r sigma=%r margin=%r" % (
                        rank, c.get("cap_tier"), c.get("cap_sigma"), c.get("cap_margin")))

            if T > 1:
                if _count(p.get("dispatch_static_tn"), T) <= 0:
                    err("no_dispatch_static_tn_rank%d_T%d" % (rank, T))
                if _count(p.get("dispatch_static_tn_direct_meta"), T) <= 0:
                    err("no_dispatch_direct_meta_rank%d_T%d" % (rank, T))
                if _count(p.get("dispatch_static_tn_no_direct_meta"), T) != 0:
                    err("dispatch_no_direct_meta_rank%d_T%d=%d" % (rank, T, _count(p.get("dispatch_static_tn_no_direct_meta"), T)))
                if _count(p.get("dispatch_static_fallback"), T) != 0:
                    err("dispatch_static_fallback_rank%d_T%d=%d" % (rank, T, _count(p.get("dispatch_static_fallback"), T)))
                if _count(p.get("combine_side_direct_tn"), T) <= 0 or _count(p.get("combine_final_direct_tn"), T) <= 0:
                    err("no_combine_direct_methods_rank%d_T%d" % (rank, T))
                if _count(p.get("combine_side_tn"), T) != 0 or _count(p.get("combine_final_tn"), T) != 0:
                    err("old_tn_path_used_rank%d_T%d side=%d final=%d" % (
                        rank, T, _count(p.get("combine_side_tn"), T), _count(p.get("combine_final_tn"), T)))
                if _count(p.get("combine_begin_direct"), T) <= 0 or _count(p.get("combine_end_direct"), T) <= 0:
                    err("combine_handshake_direct_missing_rank%d_T%d begin=%d end=%d" % (
                        rank, T, _count(p.get("combine_begin_direct"), T), _count(p.get("combine_end_direct"), T)))
                if _count(p.get("combine_begin_none_static"), T) != 0 or _count(p.get("combine_fallback_static"), T) != 0:
                    err("combine_static_fallback_rank%d_T%d none=%d fallback=%d" % (
                        rank, T, _count(p.get("combine_begin_none_static"), T), _count(p.get("combine_fallback_static"), T)))
                if _count(p.get("mlp_forward_decode"), T) <= 0:
                    err("no_mlp_decode_forward_rank%d_T%d" % (rank, T))
                for kn in DIRECT_KERNELS:
                    if _count(_as_dict(p.get("kernels")).get(kn), T) <= 0:
                        err("kernel_missing_rank%d_T%d_%s" % (rank, T, kn))
                if _count(_as_dict(p.get("kernels")).get("ub_tn_combine_prep"), T) != 0 or \
                        _count(_as_dict(p.get("kernels")).get("ub_tn_combine_final"), T) != 0:
                    err("old_tn_kernels_used_rank%d_T%d" % (rank, T))
            else:
                if _count(p.get("dispatch_static_t1"), 1) <= 0:
                    err("no_dispatch_static_t1_rank%d" % rank)
                if _count(p.get("combine_side_t1"), 1) <= 0 or _count(p.get("combine_final_t1"), 1) <= 0:
                    err("no_old_t1_combine_rank%d" % rank)
                if _count(p.get("combine_begin_kind_t1"), 1) <= 0 or _count(p.get("combine_end_kind_t1"), 1) <= 0:
                    err("no_combine_t1_handshake_rank%d" % rank)
                if _count(p.get("combine_begin_direct"), 1) != 0 or _count(p.get("combine_end_direct"), 1) != 0:
                    err("T1_direct_handshake_nonzero_rank%d" % rank)
                if _count(p.get("combine_begin_none_static"), 1) != 0 or _count(p.get("combine_fallback_static"), 1) != 0:
                    err("T1_static_fallback_rank%d" % rank)
                if _count(p.get("mlp_forward_decode"), 1) <= 0:
                    err("no_mlp_decode_forward_rank%d_T1" % rank)
                for kn in DIRECT_KERNELS:
                    if _count(_as_dict(p.get("kernels")).get(kn), 1) != 0:
                        err("T1_direct_kernel_nonzero_rank%d_%s=%d" % (rank, kn, _count(_as_dict(p.get("kernels")).get(kn), 1)))
                for kn in T1_KERNELS:
                    if _count(_as_dict(p.get("kernels")).get(kn), 1) <= 0:
                        err("T1_old_kernel_missing_rank%d_%s" % (rank, kn))

        # graph evidence and capacity reads.
        gcap = set(int(x) for x in (p.get("graph_capture_sizes") or []))
        greps = _as_dict(p.get("graph_replays"))
        for T in SEQS:
            if T not in gcap:
                err("graph_capture_missing_rank%d_T%d" % (rank, T))
            if _count(greps, T) <= 0:
                err("graph_replay_missing_rank%d_T%d" % (rank, T))
        reads = p.get("capacity_reads")
        if not isinstance(reads, list) or len(reads) < len(SEQS):
            err("capacity_reads_missing_rank%d=%r" % (rank, reads))
        else:
            for i, rec in enumerate(reads):
                info = _as_dict(rec.get("info") if isinstance(rec, dict) else rec)
                if not _fields_zero(info):
                    err("probe_capacity_read_nonzero_rank%d_idx%d=%r" % (rank, i, info))
                if isinstance(rec, dict):
                    rc = rec.get("cache_channels")
                    if not isinstance(rc, dict) or not isinstance(rc.get("caches"), list):
                        err("capacity_read_cache_channels_missing_rank%d_idx%d" % (rank, i))
        _validate_probe_ext(rank, p, err, annotations)

    return errors


def load_artifacts(window_dir, label="B"):
    arm_dir = os.path.join(window_dir, label)
    identity = {}
    ident_path = os.path.join(window_dir, "expected_identity.txt")
    if os.path.isfile(ident_path):
        for line in open(ident_path, encoding="utf-8"):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                identity[k.strip()] = v.strip()
    perf_json = None
    pj = os.path.join(arm_dir, "perf.json")
    if os.path.isfile(pj):
        try:
            perf_json = json.load(open(pj, encoding="utf-8"))
        except Exception:
            perf_json = None
    perf_log = None
    pl = os.path.join(arm_dir, "perf.log")
    if os.path.isfile(pl):
        perf_log = open(pl, encoding="utf-8", errors="replace").read()
    rc_text = ""
    rp = os.path.join(arm_dir, "rc.txt")
    if os.path.isfile(rp):
        rc_text = open(rp, encoding="utf-8").read().strip()
    probes = {}
    pdir = os.path.join(arm_dir, "probe")
    for rank in range(8):
        path = os.path.join(pdir, "rank-%d.json" % rank)
        if os.path.isfile(path):
            try:
                probes[rank] = json.load(open(path, encoding="utf-8"))
            except Exception:
                probes[rank] = None
    return identity, perf_json, perf_log, probes, rc_text


def check_arm_cli(window_dir, label="B", out_json=None):
    identity, perf_json, perf_log, probes, rc_text = load_artifacts(window_dir, label)
    annotations = []
    errors = validate(identity, perf_json, perf_log, probes, rc_text, annotations)
    verdict = "PASS" if not errors else "FAIL"
    result = {"label": label, "verdict": verdict, "errors": errors, "error_count": len(errors),
              "probe_ext_annotations": annotations}
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=1, sort_keys=True)
    for e in errors[:50]:
        print("W1_MODEL_SMOKE_ERROR label=%s %s" % (label, e))
    for note in annotations[:50]:
        print("W1_PROBE_EXT_ANNOTATION label=%s %s" % (label, note))
    print("W1_MODEL_SMOKE_ARM label=%s verdict=%s errors=%d" % (label, verdict, len(errors)))
    return 0 if not errors else 1


def selftest():
    def make_good():
        identity = {"exp": "/EXP/en-gram", "fork_b": "/FORK/DeepEP-direct", "model": "/MODEL", "win_id": "selftest"}
        h, ds, dnm = 5120, 5120 * 2 + 64, 192
        lay = {
            "rank_idx": 0, "num_ranks": 8, "board_size": 4, "num_boards": 2,
            "hidden": h, "num_topk": 6, "capA": 8 * 32 * 6, "capB": 2 * 32 * 6,
            "sym_bytes": 1024 + 2 * dnm * ds, "sym_base_bytes": 1024,
            "direct_alloc": True, "direct_guard_reason": "",
            "direct_base": 1024, "direct_bytes": 2 * dnm * ds, "direct_local_off": 1024,
            "direct_relay_off": 1024 + dnm * ds, "direct_slot_stride": ds,
            "direct_n_max": dnm, "direct_ext_off": h * 2 + 32,
            "bad_combine_alloc": True, "bad_wait_alloc": True, "has_capacity_report": True,
        }
        caches = {
            "1": {"T": 1, "K": 6, "E": 416, "E_r": 52, "S": 4, "H": h, "C": 100, "m_recv": 400,
                  "n": 6, "fast_t1": True, "fast_tn": False, "direct_ready": False,
                  "direct_guard_reason": "", "direct_slot_stride": ds, "cap_tier": "cap6"},
            "2": {"T": 2, "K": 6, "E": 416, "E_r": 52, "S": 4, "H": h, "C": 29, "m_recv": 116,
                  "n": 12, "fast_t1": False, "fast_tn": True, "direct_ready": True,
                  "direct_guard_reason": "", "direct_slot_stride": ds, "cap_tier": "cap6"},
            "4": {"T": 4, "K": 6, "E": 416, "E_r": 52, "S": 4, "H": h, "C": 36, "m_recv": 144,
                  "n": 24, "fast_t1": False, "fast_tn": True, "direct_ready": True,
                  "direct_guard_reason": "", "direct_slot_stride": ds, "cap_tier": "cap6"},
            "32": {"T": 32, "K": 6, "E": 416, "E_r": 52, "S": 4, "H": h, "C": 224, "m_recv": 896,
                   "n": 192, "fast_t1": False, "fast_tn": True, "direct_ready": True,
                   "direct_guard_reason": "", "direct_slot_stride": ds, "cap_tier": "margin124",
                   "cap_sigma": 8.0, "cap_margin": 124},
        }
        probes = {}
        for r in range(8):
            l = dict(lay, rank_idx=r)
            caches_r = {}
            for T, c in caches.items():
                c2 = copy.deepcopy(c)
                if T == "32":
                    c2["cap_sigma"], c2["cap_margin"] = 8.0, 124
                caches_r[T] = c2
            cc_caches = []
            for idx_cc, (T_cc, c_cc) in enumerate(caches_r.items()):
                direct_cc = bool(c_cc.get("direct_ready"))
                fields_cc = {}
                for f_cc in ("token_err", "relay_err", "bad_route"):
                    fr_cc = {"present": direct_cc, "available": direct_cc,
                             "unavailable": not direct_cc, "sync_skipped": False,
                             "nonzero": 0 if direct_cc else None,
                             "indices": [] if direct_cc else None}
                    if direct_cc:
                        fr_cc["sum"] = 0
                        fr_cc["len"] = int(c_cc.get("T", 0)) if f_cc != "bad_route" else int(c_cc.get("m_recv", 0))
                        if f_cc != "bad_route":
                            fr_cc["values"] = [0] * fr_cc["len"]
                    fields_cc[f_cc] = fr_cc
                cc_caches.append({
                    "cache_index": idx_cc, "label": "T%s" % T_cc, "T": c_cc.get("T"),
                    "K": c_cc.get("K"), "m_recv": c_cc.get("m_recv"), "n": c_cc.get("n"),
                    "direct_ready": direct_cc, "direct_guard_reason": c_cc.get("direct_guard_reason", ""),
                    "fields": fields_cc,
                    "unavailable": [] if direct_cc else ["token_err", "relay_err", "bad_route"],
                    "sync_skipped": False,
                })
            cc_r = {
                "mode": "eager", "cache_count": len(cc_caches), "caches": cc_caches,
                "breakdown_available": True, "unavailable_all": [], "sync_skipped": False,
                "summary": {
                    "cache_count": len(cc_caches), "mode": "eager", "unavailable_all": [],
                    "nonzero_by_field": {"token_err": 0, "relay_err": 0, "bad_route": 0},
                    "direct_caches": [c["label"] for c in cc_caches if c["direct_ready"]],
                    "sync_skipped": False,
                },
            }
            kernels = {}
            for T in T_GT1:
                for kn in DIRECT_KERNELS:
                    kernels.setdefault(kn, {})[str(T)] = 4
                kernels.setdefault("ub_tn_combine_prep", {})[str(T)] = 0
                kernels.setdefault("ub_tn_combine_final", {})[str(T)] = 0
            for kn in T1_KERNELS:
                kernels.setdefault(kn, {})["1"] = 4
            for kn in DIRECT_KERNELS:
                kernels.setdefault(kn, {})["1"] = 0
            p = {
                "installed": True, "rank": r, "pid": 1000 + r, "main_exception": None,
                "errors": [],
                "env": {"UB950_EP_COMBINE_DIRECT": "1", "UB950_EP_FAST": "1",
                        "UB950_EP_FAST_TN": "1", "UB950_EP_CAP_POLICY": "tiered",
                        "DEEPINFER_UB_EP": "1", "DEEPINFER_ENFORCE_EAGER": "0",
                        "W1_BADCOMBINE_PROBE": "1"},
                "origins": {"deep_ep": "/FORK/DeepEP-direct/deep_ep/__init__.py",
                            "deepinfer": "/EXP/en-gram/deepinfer/__init__.py",
                            "_config": "/EXP/en-gram/examples/_config.py"},
                "buffer_layouts": [l],
                "static_caches": caches_r,
                "cache_channels": copy.deepcopy(cc_r),
                "cache_channels_reads": [],
                "mlp_forward_decode": {"1": 2, "2": 4, "4": 6, "32": 8},
                "dispatch_static_tn": {"2": 2, "4": 2, "32": 2},
                "dispatch_static_tn_direct_meta": {"2": 2, "4": 2, "32": 2},
                "dispatch_static_tn_no_direct_meta": {},
                "dispatch_static_t1": {"1": 2},
                "dispatch_static_fallback": {},
                "combine_side_direct_tn": {"2": 2, "4": 2, "32": 2},
                "combine_final_direct_tn": {"2": 2, "4": 2, "32": 2},
                "combine_side_tn": {"2": 0, "4": 0, "32": 0},
                "combine_final_tn": {"2": 0, "4": 0, "32": 0},
                "combine_side_t1": {"1": 2},
                "combine_final_t1": {"1": 2},
                "combine_begin_direct": {"2": 2, "4": 2, "32": 2},
                "combine_end_direct": {"2": 2, "4": 2, "32": 2},
                "combine_begin_kind_tn": {"2": 2, "4": 2, "32": 2},
                "combine_end_kind_tn": {"2": 2, "4": 2, "32": 2},
                "combine_begin_kind_t1": {"1": 2},
                "combine_end_kind_t1": {"1": 2},
                "combine_begin_none_static": {},
                "combine_fallback_static": {},
                "kernels": kernels,
                "graph_capture_sizes": [1, 2, 4, 8, 16, 24, 32],
                "graph_replays": {"1": 2, "2": 2, "4": 2, "32": 2},
                "capacity_reads": [{"info": {"capacity": 0, "pad": 0, "bad_meta": 0,
                                             "bad_combine": 0, "bad_wait": 0},
                                    "mode": "eager", "cache_channels": copy.deepcopy(cc_r)}
                                   for _ in SEQS],
            }
            ext_reads = []
            ext_seq = 0
            for T in SEQS:
                for ph, op_name in (("combine_begin", "combine_begin"),
                                    ("combine_end", "combine_end"),
                                    ("capacity", "check_capacity_overflow")):
                    ext_seq += 1
                    ext_reads.append({
                        "seq": ext_seq, "call_index": ext_seq, "rank": r,
                        "T": T, "N": 8, "layer": 0, "phase": ph, "mode": "eager",
                        "op": op_name, "reset": False,
                        "bad_combine_before": 0, "bad_combine_after": 0,
                        "bad_combine_delta": 0, "bad_combine_observed": None,
                        "bad_route_nonzero": 0, "token_err": [0] * T,
                        "token_err_nonzero": 0, "relay_err": [0] * T,
                        "relay_err_nonzero": 0, "capacity_info": None,
                        "sync_skipped": False, "unavailable": [],
                    })
            p.update({
                "probe_schema": PROBE_EXT_SCHEMA,
                "probe_ext_enabled": True,
                "mode": "eager",
                "phase_stack": [],
                "current_phase": "unknown",
                "bad_combine_events": [],
                "bad_combine_events_stored": 0,
                "bad_combine_events_total": 0,
                "bad_combine_events_truncated": False,
                "combine_reads": ext_reads,
                "combine_reads_total": len(ext_reads),
                "combine_reads_truncated": False,
                "deferred_events_stored": 0,
                "deferred_events_omitted": 0,
                "deferred_reads": 0,
                "deferred_postprocess": [],
                "deferred_events_resolved": 0,
                "read_call_index": ext_seq,
                "max_seen": {
                    "bad_combine": 0, "bad_route_nonzero": 0,
                    "token_err_nonzero": 0, "relay_err_nonzero": 0,
                    "trigger_geometry": {},
                },
                "tensor_fields_found": {
                    "bad_route": "cache.bad_route",
                    "token_err": "cache.token_err",
                    "relay_err": "cache.relay_err",
                    "bad_combine": "buffer._bad_combine",
                },
                "last_geometry": {},
            })
            probes[r] = p
        perf_log_lines = []
        for r in range(8):
            for N in SEQS:
                info = {"rank": r, "N": N, "n_buffers": 1, "capacity": 0, "pad": 0, "bad_meta": 0,
                        "bad_combine": 0, "bad_wait": 0,
                        "buffers": [{"capacity": 0, "pad": 0, "bad_meta": 0, "bad_combine": 0, "bad_wait": 0}],
                        "gate": "PASS"}
                perf_log_lines.append("CAP_GATE_CHECK rank=%d N=%d info=%s" % (r, N, json.dumps(info)))
        for r in range(8):
            perf_log_lines.append("CAP_GATE_FINAL rank=%d verdict=PASS failures=[]" % r)
            perf_log_lines.append("METRICS_RESULT verdict=PASS mode=selftest rows=4")
        for r in range(8):
            perf_log_lines.append("W1_SMOKE_PROBE rank=%d path=/tmp/x installed=1 errors=0" % r)
        perf_json = {"capacity_gate": {"verdict": "PASS"},
                     "ladder": [{"N": N, "capacity_overflow": {
                         "gate": "PASS", "buffers": [{"capacity": 0, "pad": 0, "bad_meta": 0,
                                                      "bad_combine": 0, "bad_wait": 0}]},
                         "samples": {"decode_steps_per_rep": [4]}} for N in SEQS]}
        return identity, perf_json, "\n".join(perf_log_lines), probes, "0"

    cases = []
    good = make_good()
    cases.append(("clean", good, True, None, None))

    def mutate(name, fn, want_pass=False, want_ann=None, want_err=None):
        ident, pj, log, probes, rc = make_good()
        obj = {"identity": ident, "perf_json": pj, "perf_log": log, "probes": probes, "rc": rc}
        fn(obj)
        cases.append((name, (obj["identity"], obj["perf_json"], obj["perf_log"], obj["probes"], obj["rc"]),
                      want_pass, want_ann, want_err))

    def base_event(**over):
        T = 32
        ev = {
            "seq": 1, "call_index": 1, "rank": 0, "T": T, "N": 8, "layer": 0,
            "phase": "combine_end", "mode": "eager", "op": "combine_end",
            "reset": False, "bad_combine_before": 0, "bad_combine_after": 1,
            "bad_combine_delta": 1, "bad_combine_observed": None,
            "bad_combine_gap_delta": 0, "graph_replays_seen": 0,
            "graph_replays_between": 0,
            "bad_route_nonzero": 0, "bad_route_len": 0, "bad_route_indices": [],
            "token_err": [0] * T, "token_err_nonzero": 0, "token_err_sum": 0,
            "relay_err": [0] * T, "relay_err_nonzero": 0, "relay_err_sum": 0,
            "capacity_info": None, "sync_skipped": False, "breakdown_available": True,
            "unavailable": [], "tensor_sync_ops": [], "deferred_postprocess": False,
        }
        ev.update(over)
        return ev

    def add_ev(o, rank=0, ev=None, **over):
        if ev is None:
            ev = base_event(**over)
        o["probes"][rank]["bad_combine_events"].append(ev)
        return ev

    mutate("bad_combine_capacity_read", lambda o: o["probes"][3]["capacity_reads"][0]["info"].__setitem__("bad_combine", 1))
    mutate("bad_wait_capacity_read", lambda o: o["probes"][5]["capacity_reads"][1]["info"].__setitem__("bad_wait", 2))
    mutate("bad_combine_gate5_log", lambda o: o.__setitem__("perf_log", o["perf_log"].replace(
        '"bad_combine": 0', '"bad_combine": 1', 1)))
    mutate("missing_rank_probe", lambda o: o["probes"].pop(7))
    mutate("missing_direct_kernel", lambda o: o["probes"][2]["kernels"]["ub_direct_back_meta"].__setitem__("4", 0))
    mutate("missing_combine_direct_handshake", lambda o: o["probes"][1]["combine_begin_direct"].__setitem__("2", 0))
    mutate("t1_direct_kernel_nonzero", lambda o: o["probes"][0]["kernels"]["ub_tn_combine_direct"].__setitem__("1", 1))
    mutate("t1_old_path_missing", lambda o: o["probes"][4].__setitem__("combine_side_t1", {}))
    mutate("t32_shape_wrong", lambda o: o["probes"][6]["static_caches"]["32"].__setitem__("m_recv", 892))
    mutate("layout_asymmetry", lambda o: o["probes"][5]["buffer_layouts"][0].__setitem__("direct_bytes", 999999))
    mutate("graph_replay_missing_n32", lambda o: o["probes"][3]["graph_replays"].__setitem__("32", 0))
    mutate("direct_flag_off", lambda o: o["probes"][0]["env"].__setitem__("UB950_EP_COMBINE_DIRECT", "0"))
    mutate("old_tn_path_used", lambda o: o["probes"][2]["combine_side_tn"].__setitem__("4", 1))
    mutate("missing_cap_gate_rank", lambda o: o.__setitem__("perf_log", o["perf_log"].replace("CAP_GATE_FINAL rank=7 verdict=PASS failures=[]", "")))
    mutate("arm_rc_nonzero", lambda o: o.__setitem__("rc", "1"))
    mutate("probe_origin_prod", lambda o: o["probes"][7]["origins"].__setitem__("deep_ep", "/home/mch/dev/DeepInfer/deep_ep/__init__.py"))

    # --- per-cache channel breakdown (token_err/relay_err/bad_route) cases: 6 ---
    mutate("cache_channels_missing",
           lambda o: o["probes"][2].pop("cache_channels"),
           want_err="probe_cache_channels_missing")
    mutate("capacity_read_cache_channels_missing",
           lambda o: o["probes"][6]["capacity_reads"][0].pop("cache_channels"),
           want_err="capacity_read_cache_channels_missing")

    def _m_cache_field_missing(o):
        for c in o["probes"][1]["cache_channels"]["caches"]:
            if c.get("T") == 4:
                fr = c["fields"]["token_err"]
                fr["present"] = False
                fr["available"] = False
                fr["nonzero"] = None
                fr["indices"] = None
                if "token_err" not in c["unavailable"]:
                    c["unavailable"].append("token_err")
    mutate("cache_channel_field_missing", _m_cache_field_missing,
           want_err="cache_channel_field_missing")

    def _m_cache_idx_mismatch(o):
        for c in o["probes"][3]["cache_channels"]["caches"]:
            if c.get("T") == 32:
                c["fields"]["bad_route"]["nonzero"] = 2
                c["fields"]["bad_route"]["indices"] = [0]
    mutate("cache_channel_indices_mismatch", _m_cache_idx_mismatch,
           want_err="cache_channel_indices_mismatch")

    def _m_cache_nonzero_unattributed(o):
        for c in o["probes"][4]["cache_channels"]["caches"]:
            if c.get("T") == 32:
                fr = c["fields"]["token_err"]
                fr["nonzero"] = 1
                fr["indices"] = [0]
                fr["values"] = [1] + [0] * 31
                fr["sum"] = 1
    mutate("cache_channels_nonzero_unattributed", _m_cache_nonzero_unattributed,
           want_err="cache_channels_nonzero_unattributed")

    def _m_cache_graph_sync_forbidden(o):
        cc = o["probes"][5]["cache_channels"]
        cc["mode"] = "capture"
        cc["sync_skipped"] = False
        for c in cc["caches"]:
            c["sync_skipped"] = False
            for fr in c["fields"].values():
                fr["sync_skipped"] = False
    mutate("cache_channel_graph_sync_forbidden", _m_cache_graph_sync_forbidden,
           want_err="cache_channel_graph_sync_forbidden")

    # --- probe-ext (w1-badcombine-probe-ext/v1) host negative cases: 8 ---
    mutate("probe_ext_clean_empty_events", lambda o: None, want_pass=True)
    mutate("bad_combine_nonzero_no_event",
           lambda o: o["probes"][0]["max_seen"].__setitem__("bad_combine", 3),
           want_err="bad_combine_event_missing")

    def _m_missing_breakdown(o):
        ev = base_event(token_err=None, relay_err=None, bad_route_nonzero=None)
        add_ev(o, ev=ev)
    mutate("event_missing_breakdown", _m_missing_breakdown,
           want_err="bad_route_breakdown_missing")

    mutate("event_delta_zero_after_increment",
           lambda o: add_ev(o, ev=base_event(bad_combine_after=5, bad_combine_delta=0)),
           want_err="increment_unattributed")

    mutate("event_reset_swallowed_increment",
           lambda o: add_ev(o, ev=base_event(reset=True, bad_combine_before=3,
                                              bad_combine_after=0, bad_combine_delta=0)),
           want_err="reset_swallowed_increment")

    def _m_capture_sync_false(o):
        ev = base_event(mode="capture", sync_skipped=False,
                        bad_combine_before=None, bad_combine_after=None,
                        bad_combine_delta=None, bad_route_nonzero=None,
                        token_err=None, relay_err=None,
                        token_err_nonzero=None, relay_err_nonzero=None,
                        breakdown_available=False, tensor_sync_ops=["tolist"])
        add_ev(o, ev=ev)
    mutate("event_capture_sync_skipped_false", _m_capture_sync_false,
           want_err="graph_sync_skipped_false")

    def _m_geometry_unknown(o):
        T = 32
        ev = base_event(T="unknown", N="unknown", layer="unknown", phase="unknown",
                        relay_err=[2] + [0] * (T - 1),
                        relay_err_nonzero=1, relay_err_sum=2)
        add_ev(o, ev=ev)
    mutate("event_geometry_unknown", _m_geometry_unknown,
           want_err="geometry_unknown")

    def _m_relay_source(o):
        T = 32
        ev = base_event(T=T,
                        bad_route_nonzero=1, bad_route_len=2, bad_route_indices=[0],
                        token_err=[0] * T, token_err_nonzero=0, token_err_sum=0,
                        relay_err=[2] + [0] * (T - 1),
                        relay_err_nonzero=1, relay_err_sum=2)
        add_ev(o, ev=ev)
        o["probes"][0]["max_seen"]["bad_combine"] = 1
    mutate("event_badroute_relay_source_attributed", _m_relay_source,
           want_pass=True, want_ann=["attributed_to=relay_err"])

    def _m_replay_gap(o):
        T = 32
        ev = base_event(T=T,
                        bad_combine_before=5, bad_combine_after=5, bad_combine_delta=0,
                        bad_combine_gap_delta=5, graph_replays_seen=2,
                        graph_replays_between=2,
                        relay_err=[2] + [0] * (T - 1),
                        relay_err_nonzero=1, relay_err_sum=2)
        add_ev(o, ev=ev)
        o["probes"][0]["max_seen"]["bad_combine"] = 5
    mutate("event_replay_gap_attributed", _m_replay_gap,
           want_pass=True, want_ann=["badcombine_gap"])

    failed = 0
    for name, args, want_pass, want_ann, want_err in cases:
        anns = []
        errs = validate(*args, annotations=anns)
        got_pass = len(errs) == 0
        ann_ok = True
        if want_ann:
            ann_ok = all(any(sub in a for a in anns) for sub in want_ann)
        err_ok = True
        if want_err:
            err_ok = any(want_err in e for e in errs)
        ok = (got_pass == want_pass) and ann_ok and err_ok
        if not ok:
            failed += 1
        print("SELFTEST case=%s want=%s got=%s errors=%d ann_ok=%s err_ok=%s ok=%s" % (
            name, "PASS" if want_pass else "FAIL", "PASS" if got_pass else "FAIL",
            len(errs), ann_ok, err_ok, ok))
    print("SELFTEST_W1_MODEL_SMOKE cases=%d failed=%d" % (len(cases), failed))
    return 0 if failed == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-arm", default=None)
    ap.add_argument("--window-dir", default=".")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.check_arm:
        return check_arm_cli(args.window_dir, args.check_arm, args.out_json)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
