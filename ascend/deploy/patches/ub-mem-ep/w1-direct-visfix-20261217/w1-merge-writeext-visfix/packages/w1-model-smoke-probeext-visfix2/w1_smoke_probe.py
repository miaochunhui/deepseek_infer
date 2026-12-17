#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W1 direct-path real-model smoke probe (host-safe import; no torch at import time).

Injected into the pinned gate5 launcher via an instrumented _config.create_llm.
All instrumentation is read-only Python wrappers around the real model path:
  - DeepseekMoE.forward (real mlp call points)
  - UBMemEPBuffer dispatch/combine_begin/combine_end/combine and static/direct paths
  - deep_ep._C direct/T1 kernel launches (dispatch sender/expand/back_meta,
    combine_direct/relay_reduce/final_direct/error_scan and T=1 old kernels)
  - CudaGraphRunner.capture/select/replay
  - check_capacity_overflow full result (bad_combine/bad_wait included)
No tensor .item()/CPU sync is added inside capture paths; only Python-side counters.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import time
import traceback

PROBE_EXT_SCHEMA = "w1-badcombine-probe-ext/v1"
_CACHE_CHANNEL_FIELDS = ("token_err", "relay_err", "bad_route")
_PHASE_BY_OP = {
    "dispatch": "dispatch", "dispatch_tn": "dispatch", "dispatch_t1": "dispatch",
    "dispatch_static": "dispatch",
    "combine_begin": "combine_begin", "combine_end": "combine_end",
    "combine_side_direct_tn": "combine_side", "combine_side_tn": "combine_side",
    "combine_side_t1": "combine_side", "combine_side": "combine_side",
    "combine_final_direct_tn": "combine_final", "combine_final_tn": "combine_final",
    "combine_final_t1": "combine_final", "combine_final": "combine_final",
    "check_capacity_overflow": "capacity", "capacity": "capacity",
    "combine": "combine", "combine_fallback": "combine",
}
_MAX_PROBE_EVENTS = 1024
_MAX_DEFERRED_EVENTS = 128
_DEFERRED_EVENTS = []

STATE = {
    "installed": False,
    "rank": None,
    "pid": None,
    "started_at": None,
    "origins": {},
    "env": {},
    "mlp_forward_decode": {},
    "mlp_forward_prompt": {},
    "dispatch_static_tn": {},
    "dispatch_static_tn_direct_meta": {},
    "dispatch_static_tn_no_direct_meta": {},
    "dispatch_static_t1": {},
    "dispatch_static_fallback": {},
    "combine_begin_total": {},
    "combine_begin_none_static": {},
    "combine_begin_none_dyn": {},
    "combine_begin_direct": {},
    "combine_end_total": {},
    "combine_end_direct": {},
    "combine_fallback_static": {},
    "combine_fallback_dyn": {},
    "combine_side_direct_tn": {},
    "combine_final_direct_tn": {},
    "combine_side_tn": {},
    "combine_final_tn": {},
    "combine_side_t1": {},
    "combine_final_t1": {},
    "kernels": {},
    "static_caches": {},
    "buffer_layouts": [],
    "capacity_reads": [],
    "capacity_resets": [],
    "graph_capture_sizes": [],
    "graph_replays": {},
    "errors": [],
    "main_exception": None,
    "traceback": None,
    "probe_schema": PROBE_EXT_SCHEMA,
    "probe_ext_enabled": True,
    "mode": "eager",
    "phase_stack": [],
    "current_phase": "unknown",
    "bad_combine_events": [],
    "bad_combine_events_stored": 0,
    "bad_combine_events_total": 0,
    "bad_combine_events_truncated": False,
    "combine_reads": [],
    "combine_reads_total": 0,
    "combine_reads_truncated": False,
    "deferred_events_stored": 0,
    "deferred_events_omitted": 0,
    "deferred_reads": 0,
    "deferred_postprocess": [],
    "deferred_events_resolved": 0,
    "read_call_index": 0,
    "max_seen": {
        "bad_combine": 0, "bad_route_nonzero": 0,
        "token_err_nonzero": 0, "relay_err_nonzero": 0,
        "trigger_geometry": {},
    },
    "tensor_fields_found": {},
    "cache_channels": {},
    "cache_channels_reads": [],
    "last_geometry": {},
}

_CTX = []
_BUFFER_IDS = set()
_LAST_CACHE = {}
_LAST_BAD_COMBINE_SEEN = {}
_LAST_REPLAY_SEEN_BY_BUF = {}
_LAST_META = {}
_KERNEL_NAMES = (
    # W1 direct kernels
    "ub_tn_direct_dispatch_sender", "ub_tn_direct_dispatch_expand", "ub_direct_back_meta",
    "ub_tn_combine_direct", "ub_tn_relay_reduce", "ub_tn_combine_final_direct", "ub_direct_error_scan",
    # signals / old path kernels for contrast
    "ub_signal_auto", "ub_tn_combine_prep", "ub_tn_combine_final",
    "ub_t1_dispatch_prep", "ub_t1_combine_pack", "ub_t1_combine_prep",
    "ub_t1_combine_twin", "ub_t1_combine_final",
)
_ENV_KEYS = (
    "UB950_EP_COMBINE_DIRECT", "UB950_EP_FAST", "UB950_EP_FAST_TN", "UB950_EP_OVERLAP_TN",
    "UB950_EP_OVERLAP", "UB950_EP_CAP_POLICY", "UB950_EP_FAST", "DEEPINFER_UB_EP",
    "DEEPINFER_ENFORCE_EAGER", "DEEPINFER_PCIE_ENGRAM", "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE",
    "DEEPINFER_USE_NEXTN_DECODE", "DEEPINFER_JIT_CACHE_DIR", "EP_JIT_CACHE_DIR",
    "EXP", "FORK", "UB950_UB_FORK", "PYTHONPATH", "MASTER_PORT",
    "W1_BADCOMBINE_PROBE", "W1_PROBE_RING_MAX",
)


def _reset_state():
    STATE.clear()
    STATE.update({
        "installed": False, "rank": None, "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "origins": {}, "env": {},
        "mlp_forward_decode": {}, "mlp_forward_prompt": {},
        "dispatch_static_tn": {}, "dispatch_static_tn_direct_meta": {},
        "dispatch_static_tn_no_direct_meta": {}, "dispatch_static_t1": {},
        "dispatch_static_fallback": {},
        "combine_begin_total": {}, "combine_begin_none_static": {},
        "combine_begin_none_dyn": {}, "combine_begin_direct": {},
        "combine_end_total": {}, "combine_end_direct": {},
        "combine_fallback_static": {}, "combine_fallback_dyn": {},
        "combine_side_direct_tn": {}, "combine_final_direct_tn": {},
        "combine_side_tn": {}, "combine_final_tn": {},
        "combine_side_t1": {}, "combine_final_t1": {},
        "kernels": {}, "static_caches": {}, "buffer_layouts": [],
        "capacity_reads": [], "capacity_resets": [],
        "graph_capture_sizes": [], "graph_replays": {},
        "errors": [], "main_exception": None, "traceback": None,
        "probe_schema": PROBE_EXT_SCHEMA,
        "probe_ext_enabled": _probe_ext_enabled(),
        "mode": "eager",
        "phase_stack": [], "current_phase": "unknown",
        "bad_combine_events": [], "bad_combine_events_stored": 0,
        "bad_combine_events_total": 0, "bad_combine_events_truncated": False,
        "combine_reads": [], "combine_reads_total": 0, "combine_reads_truncated": False,
        "deferred_events_stored": 0, "deferred_events_omitted": 0,
        "deferred_reads": 0, "deferred_postprocess": [],
        "deferred_events_resolved": 0, "read_call_index": 0,
        "max_seen": {
            "bad_combine": 0, "bad_route_nonzero": 0,
            "token_err_nonzero": 0, "relay_err_nonzero": 0,
            "trigger_geometry": {},
        },
        "tensor_fields_found": {}, "cache_channels": {},
        "cache_channels_reads": [], "last_geometry": {},
    })
    _CTX.clear()
    _BUFFER_IDS.clear()
    _LAST_CACHE.clear()
    _LAST_BAD_COMBINE_SEEN.clear()
    _LAST_REPLAY_SEEN_BY_BUF.clear()
    _LAST_META.clear()
    _DEFERRED_EVENTS.clear()


def _bump(bucket, key, n=1):
    b = STATE.setdefault(bucket, {})
    k = str(key)
    b[k] = int(b.get(k, 0)) + int(n)


def _bump_kernel(name, T):
    kb = STATE.setdefault("kernels", {}).setdefault(name, {})
    k = str(T)
    kb[k] = int(kb.get(k, 0)) + 1


def _probe_ext_enabled():
    v = str(os.environ.get("W1_BADCOMBINE_PROBE", "1")).strip().lower()
    return v not in ("0", "false", "no", "off")


def _ring_max():
    try:
        n = int(os.environ.get("W1_PROBE_RING_MAX", "256"))
    except Exception:
        n = 256
    return max(16, min(10000, n))


def _is_known(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() not in ("", "unknown", "none", "null")
    return True


def _phase_for_op(op):
    return _PHASE_BY_OP.get(str(op), "unknown")


def _current_T():
    return _CTX[-1]["T"] if _CTX else "unknown"


def _current_N():
    for entry in reversed(_CTX):
        v = entry.get("N")
        if _is_known(v):
            return v
    return "unknown"


def _current_layer():
    for entry in reversed(_CTX):
        v = entry.get("layer")
        if _is_known(v):
            return v
    return "unknown"


def _refresh_current_phase():
    ps = STATE.get("phase_stack") or []
    for ph in reversed(ps):
        if _is_known(ph) and ph != "unknown":
            STATE["current_phase"] = ph
            return ph
    STATE["current_phase"] = "unknown"
    return "unknown"


class _ctx:
    def __init__(self, T, op, layer=None, N=None, phase=None):
        self.T = T
        self.op = op
        self.layer = layer if _is_known(layer) else _current_layer()
        self.N = N if _is_known(N) else _current_N()
        self.phase = phase or _phase_for_op(op)

    def __enter__(self):
        entry = {"T": self.T, "op": self.op, "layer": self.layer,
                 "N": self.N, "phase": self.phase}
        _CTX.append(entry)
        try:
            STATE.setdefault("phase_stack", []).append(self.phase)
            _refresh_current_phase()
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc, tb):
        _CTX.pop()
        try:
            ps = STATE.get("phase_stack")
            if ps:
                ps.pop()
            _refresh_current_phase()
        except Exception:
            pass
        return False


def _extract_T(meta=None, state=None):
    for container in (state, meta):
        if isinstance(container, dict):
            for k in ("T", "seq_len", "batch"):
                v = container.get(k)
                if _is_known(v):
                    try:
                        return int(v)
                    except Exception:
                        pass
    t = _current_T()
    if _is_known(t) and t != "unknown":
        try:
            return int(t)
        except Exception:
            pass
    last = (STATE.get("last_geometry") or {}).get("T")
    if _is_known(last) and last != "unknown":
        return last
    return "unknown"


def _extract_N(buf=None, meta=None):
    if isinstance(meta, dict):
        for k in ("N", "ep_size", "num_ranks"):
            v = meta.get(k)
            if _is_known(v):
                try:
                    return int(v)
                except Exception:
                    pass
    if buf is not None:
        for k in ("num_ranks", "ep_size", "world_size"):
            v = getattr(buf, k, None)
            if _is_known(v):
                try:
                    return int(v)
                except Exception:
                    pass
    n = _current_N()
    if _is_known(n):
        try:
            return int(n)
        except Exception:
            pass
    last = (STATE.get("last_geometry") or {}).get("N")
    if _is_known(last) and last != "unknown":
        return last
    return "unknown"


def _extract_layer(obj=None, meta=None, input_metadata=None):
    for container in (input_metadata, obj):
        if container is None:
            continue
        for k in ("layer_idx", "layer_index", "layer_id", "layer_number", "layer"):
            try:
                v = container.get(k) if isinstance(container, dict) else getattr(container, k, None)
            except Exception:
                v = None
            if _is_known(v) and not isinstance(v, (list, tuple, dict)):
                try:
                    return int(v)
                except Exception:
                    return v
    if isinstance(meta, dict):
        for k in ("layer_idx", "layer_index", "layer_id", "layer_number", "layer"):
            v = meta.get(k)
            if _is_known(v) and not isinstance(v, (list, tuple, dict)):
                try:
                    return int(v)
                except Exception:
                    return v
    l = _current_layer()
    if _is_known(l) and l != "unknown":
        return l
    last = (STATE.get("last_geometry") or {}).get("layer")
    if _is_known(last) and last != "unknown":
        return last
    return "unknown"


def _read_scalar_tensor(t, mode):
    """Host read of a scalar tensor. Never syncs unless mode == eager."""
    if t is None:
        return None, False, False
    if isinstance(t, (bool, int, float)):
        return int(t), False, True
    if mode != "eager":
        return None, True, True
    try:
        if hasattr(t, "item"):
            return int(t.item()), False, True
        return int(t), False, True
    except Exception:
        return None, True, True


def _read_vector_tensor(t, mode):
    """Host copy of a 1-D tensor. Never syncs unless mode == eager."""
    if t is None:
        return None, False, False
    if isinstance(t, (list, tuple)):
        try:
            return [int(x) for x in t], False, True
        except Exception:
            return None, True, True
    if mode != "eager":
        return None, True, True
    try:
        if hasattr(t, "detach"):
            t = t.detach()
        if hasattr(t, "cpu"):
            t = t.cpu()
        if hasattr(t, "tolist"):
            vals = t.tolist()
        else:
            vals = list(t)
        return [int(x) for x in vals], False, True
    except Exception:
        return None, True, True


def _static_cache_entries(buf):
    """Enumerate per-cache static cache dicts from the real fork attribute.

    The W1 fork stores per-T/K/E/align/H caches in UBMemEPBuffer._static_cache;
    accept a plain static_cache attribute as a compatibility fallback.
    """
    if buf is None:
        return []
    for attr in ("_static_cache", "static_cache"):
        try:
            sc = getattr(buf, attr, None)
        except Exception:
            sc = None
        if isinstance(sc, dict):
            out = []
            for k, v in sc.items():
                if isinstance(v, dict):
                    out.append((attr, k, v))
            return out
    return []


def _has_channel_fields(c):
    return isinstance(c, dict) and any(c.get(n) is not None for n in _CACHE_CHANNEL_FIELDS)


def _cache_label(key, idx):
    if isinstance(key, (tuple, list)) and len(key) >= 5:
        return "T%s_K%s_E%s_H%s" % (key[1], key[2], key[3], key[5] if len(key) > 5 else "?")
    return "cache%d" % idx


def _probe_cache(buf=None, meta=None, state=None, prefer_T=None):
    cache = None
    if isinstance(state, dict):
        cache = state.get("cache")
        if cache is None:
            m = state.get("meta")
            if isinstance(m, dict):
                cache = m.get("cache")
    if cache is None and isinstance(meta, dict):
        cache = meta.get("cache")
    if cache is None and buf is not None:
        entries = _static_cache_entries(buf)
        # 1) exact T cache that actually has direct error channels.
        if prefer_T is not None:
            for attr, k, c in entries:
                if c.get("T") == prefer_T and _has_channel_fields(c):
                    cache = c
                    break
        # 2) any direct_ready cache carrying token_err/relay_err/bad_route.
        if cache is None:
            for attr, k, c in reversed(entries):
                if c.get("direct_ready") is True and _has_channel_fields(c):
                    cache = c
                    break
        # 3) any cache carrying channel fields.
        if cache is None:
            for attr, k, c in reversed(entries):
                if _has_channel_fields(c):
                    cache = c
                    break
    if cache is None and buf is not None:
        last = _LAST_CACHE.get(id(buf))
        if isinstance(last, dict) and (_has_channel_fields(last) or not _static_cache_entries(buf)):
            cache = last
    if cache is None and buf is not None:
        entries = _static_cache_entries(buf)
        for attr, k, c in reversed(entries):
            if isinstance(c, dict):
                cache = c
                break
    if isinstance(cache, dict) and buf is not None:
        _LAST_CACHE[id(buf)] = cache
    return cache if isinstance(cache, dict) else None


def _tensor_meta(t):
    out = {"present": t is not None}
    if t is None:
        return out
    dt = getattr(t, "dtype", None)
    if dt is not None:
        out["dtype"] = str(dt)
    sh = getattr(t, "shape", None)
    if sh is not None:
        try:
            out["shape"] = [int(x) for x in sh]
        except Exception:
            out["shape"] = str(sh)
    return out


def _cache_field_tensor(buf, cache, field):
    for n in (field, "_" + field):
        if isinstance(cache, dict) and cache.get(n) is not None:
            return cache.get(n), "cache.%s" % n
    if buf is not None:
        for n in (field, "_" + field):
            try:
                t = getattr(buf, n, None)
            except Exception:
                t = None
            if t is not None:
                return t, "buffer.%s" % n
    return None, None


def _channel_tensor_read(t, field, mode):
    rec = _tensor_meta(t)
    rec["field"] = field
    rec["unavailable"] = t is None
    rec["sync_skipped"] = False
    rec["available"] = False
    if t is None:
        return rec
    if mode != "eager":
        # Graph capture/replay: metadata only, never touch tensor data.
        rec["sync_skipped"] = True
        rec["available"] = True
        rec["nonzero"] = None
        rec["indices"] = None
        rec["sum"] = None
        rec["values"] = None
        return rec
    vals, skip, found = _read_vector_tensor(t, "eager")
    if skip or not found or vals is None:
        rec["sync_skipped"] = True
        rec["unavailable"] = True
        return rec
    nz = [i for i, v in enumerate(vals) if v != 0]
    rec["available"] = True
    rec["nonzero"] = len(nz)
    rec["indices"] = nz[:16]
    rec["indices_truncated"] = len(nz) > 16
    rec["len"] = len(vals)
    rec["sum"] = int(sum(vals))
    if field in ("token_err", "relay_err"):
        rec["values"] = vals
    return rec


def _probe_cache_channels(buf, mode):
    """Per-cache channel breakdown from UBMemEPBuffer._static_cache.

    Records each cache's token_err/relay_err/bad_route tensor presence, shape,
    non-zero count and non-zero indices. In capture/replay mode only tensor
    metadata is read (sync_skipped=True); no .item()/.cpu()/.tolist() call.
    """
    entries = _static_cache_entries(buf)
    if not entries and buf is not None:
        last = _LAST_CACHE.get(id(buf))
        if isinstance(last, dict):
            entries = [("_last_cache", "last", last)]
    caches = []
    present_any = {f: False for f in _CACHE_CHANNEL_FIELDS}
    nonzero_any = {f: 0 for f in _CACHE_CHANNEL_FIELDS}
    sync_skipped = False
    for idx, (attr, key, c) in enumerate(entries):
        rec = {
            "cache_index": idx,
            "cache_attr": attr,
            "cache_key": [str(x) for x in key] if isinstance(key, (tuple, list)) else str(key),
            "label": _cache_label(key, idx),
            "T": c.get("T"), "K": c.get("K"), "E": c.get("E"),
            "H": c.get("H"), "m_recv": c.get("m_recv"), "n": c.get("n"),
            "direct_ready": bool(c.get("direct_ready", False)),
            "direct_guard_reason": str(c.get("direct_guard_reason", "") or ""),
            "fields": {}, "unavailable": [], "sync_skipped": False,
        }
        avail = 0
        for field in _CACHE_CHANNEL_FIELDS:
            t, src = _cache_field_tensor(buf, c, field)
            fr = _channel_tensor_read(t, field, mode)
            if src is not None and fr.get("present"):
                fr["source"] = src
                _mark_tensor_field(field, src)
            if fr.get("present"):
                present_any[field] = True
            else:
                rec["unavailable"].append(field)
            if fr.get("sync_skipped"):
                rec["sync_skipped"] = True
                sync_skipped = True
            if fr.get("available"):
                avail += 1
            if isinstance(fr.get("nonzero"), int):
                nonzero_any[field] = max(nonzero_any[field], int(fr["nonzero"]))
            rec["fields"][field] = fr
        rec["breakdown_available"] = (avail == len(_CACHE_CHANNEL_FIELDS)
                                      and not rec["unavailable"])
        caches.append(rec)
    summary = {
        "cache_count": len(caches),
        "mode": mode,
        "unavailable_all": [f for f in _CACHE_CHANNEL_FIELDS if not present_any[f]],
        "present_fields": {f: bool(present_any[f]) for f in _CACHE_CHANNEL_FIELDS},
        "nonzero_by_field": {f: int(nonzero_any[f]) for f in _CACHE_CHANNEL_FIELDS},
        "direct_caches": [c["label"] for c in caches if c.get("direct_ready")],
        "sync_skipped": bool(sync_skipped),
    }
    direct = [c for c in caches if c.get("direct_ready")]
    if direct:
        breakdown_available = all(c.get("breakdown_available") for c in direct)
    else:
        breakdown_available = any(c.get("breakdown_available") for c in caches)
    return {
        "mode": mode,
        "cache_count": len(caches),
        "caches": caches,
        "summary": summary,
        "breakdown_available": bool(breakdown_available),
        "unavailable_all": summary["unavailable_all"],
        "sync_skipped": bool(sync_skipped),
    }


def _find_field(buf, cache, buf_names, cache_names):
    if buf is not None:
        for n in buf_names:
            try:
                t = getattr(buf, n, None)
            except Exception:
                t = None
            if t is not None:
                return t, "buffer.%s" % n
    if isinstance(cache, dict):
        for n in cache_names:
            try:
                t = cache.get(n)
            except Exception:
                t = None
            if t is not None:
                return t, "cache.%s" % n
    return None, None


def _mark_tensor_field(field, source):
    tf = STATE.setdefault("tensor_fields_found", {})
    if source:
        tf[field] = source
    elif field not in tf:
        tf[field] = "unavailable"


def _probe_bad_combine_read(buf, cache, mode):
    t, src = _find_field(buf, cache, ("_bad_combine", "bad_combine"), ("bad_combine",))
    if t is None:
        _mark_tensor_field("bad_combine", None)
        return None, False, False
    _mark_tensor_field("bad_combine", src)
    val, skip, found = _read_scalar_tensor(t, mode)
    return val, skip, found


def _probe_breakdown_read(buf, cache, mode):
    out = {
        "bad_route_nonzero": None, "bad_route_len": None, "bad_route_indices": None,
        "token_err": None, "token_err_nonzero": None, "token_err_sum": None,
        "relay_err": None, "relay_err_nonzero": None, "relay_err_sum": None,
        "unavailable": [], "sync_skipped": False, "breakdown_available": False,
        "breakdown_T": None,
    }
    specs = (
        ("bad_route", ("_bad_route", "bad_route"), ("bad_route",)),
        ("token_err", ("_token_err", "token_err"), ("token_err",)),
        ("relay_err", ("_relay_err", "relay_err"), ("relay_err",)),
    )
    if mode != "eager":
        for field, bnames, cnames in specs:
            t, src = _find_field(buf, cache, bnames, cnames)
            if t is None and buf is not None:
                for attr, k, c in reversed(_static_cache_entries(buf)):
                    t, src = _find_field(None, c, bnames, cnames)
                    if t is not None:
                        break
            if t is None:
                out["unavailable"].append(field)
                _mark_tensor_field(field, None)
            else:
                _mark_tensor_field(field, src)
        out["sync_skipped"] = True
        return out
    avail = 0
    for field, bnames, cnames in specs:
        t, src = _find_field(buf, cache, bnames, cnames)
        found_cache = cache
        if t is None and buf is not None:
            # Per-cache enumeration fallback: pick any cache carrying this field
            # (e.g. the T=1 old-path cache legitimately has no direct error tensors).
            for attr, k, c in reversed(_static_cache_entries(buf)):
                t, src = _find_field(None, c, bnames, cnames)
                if t is not None:
                    found_cache = c
                    break
        if t is None:
            out["unavailable"].append(field)
            _mark_tensor_field(field, None)
            continue
        _mark_tensor_field(field, src)
        if out["breakdown_T"] is None and isinstance(found_cache, dict):
            try:
                out["breakdown_T"] = int(found_cache.get("T"))
            except Exception:
                out["breakdown_T"] = found_cache.get("T")
        vals, skip, found = _read_vector_tensor(t, mode)
        if skip or not found or vals is None:
            out["unavailable"].append(field)
            out["sync_skipped"] = True
            continue
        avail += 1
        if field == "bad_route":
            nz = [i for i, v in enumerate(vals) if v != 0]
            out["bad_route_nonzero"] = len(nz)
            out["bad_route_len"] = len(vals)
            out["bad_route_indices"] = nz[:16]
        else:
            out[field] = vals
            out[field + "_nonzero"] = sum(1 for v in vals if v != 0)
            out[field + "_sum"] = sum(vals)
    out["breakdown_available"] = (avail == len(specs))
    return out


def _probe_take_bad_combine(buf, cache, mode):
    val, skip, found = _probe_bad_combine_read(buf, cache, mode)
    return {"value": val, "sync_skipped": skip, "found": found}


def _graph_replays_seen():
    total = 0
    try:
        for v in (STATE.get("graph_replays") or {}).values():
            total += int(v)
    except Exception:
        return 0
    return total


def _record_probe_sample(buf, op, meta=None, state=None, before=None, after=None,
                         capacity_info=None, reset=False, phase=None, mode=None,
                         cache=None, cache_channels_summary=None):
    try:
        if not _probe_ext_enabled():
            return None
        mode = mode or STATE.get("mode", "eager") or "eager"
        T = _extract_T(meta, state)
        cache = cache if isinstance(cache, dict) else _probe_cache(
            buf, meta=meta, state=state, prefer_T=T if _is_known(T) and T != "unknown" else None)
        N = _extract_N(buf, meta if isinstance(meta, dict) else None)
        layer = _extract_layer(None, meta if isinstance(meta, dict) else None)
        last_geom = STATE.get("last_geometry") or {}
        if not _is_known(T) or T == "unknown":
            T = last_geom.get("T", T)
        if not _is_known(N) or N == "unknown":
            N = last_geom.get("N", N)
        if not _is_known(layer) or layer == "unknown":
            layer = last_geom.get("layer", layer)
        phase = phase or _phase_for_op(op)
        seq = int(STATE.get("read_call_index", 0)) + 1
        STATE["read_call_index"] = seq
        before = before or {"value": None, "sync_skipped": False, "found": False}
        after = after or {"value": None, "sync_skipped": False, "found": False}
        before_val = before.get("value")
        after_val = after.get("value")
        sync_skipped = bool(before.get("sync_skipped") or after.get("sync_skipped"))
        cap_info = copy.deepcopy(capacity_info) if isinstance(capacity_info, dict) else None
        observed = None
        if cap_info is not None and cap_info.get("bad_combine") is not None:
            try:
                observed = int(cap_info.get("bad_combine"))
            except Exception:
                observed = None
        reset_flag = bool(reset)
        delta = None
        gap_delta = None
        key = id(buf)
        reps_seen = _graph_replays_seen()
        prev_reps = _LAST_REPLAY_SEEN_BY_BUF.get(key, 0)
        reps_between = reps_seen - prev_reps if reps_seen >= prev_reps else reps_seen
        _LAST_REPLAY_SEEN_BY_BUF[key] = reps_seen
        if mode != "eager":
            sync_skipped = True
            before_val = None
            after_val = None
        else:
            if reset_flag and observed is not None:
                before_val = observed
            if not reset_flag:
                if before_val is None and observed is not None:
                    before_val = observed
                if after_val is None and observed is not None:
                    after_val = observed
            if before_val is not None and after_val is not None:
                prior = _LAST_BAD_COMBINE_SEEN.get(key, 0)
                if reset_flag:
                    actual_before = observed if observed is not None else before_val
                    before_val = actual_before
                    if actual_before >= prior:
                        delta = actual_before - prior
                        gap_delta = actual_before - prior
                    else:
                        delta = actual_before
                        gap_delta = actual_before
                    _LAST_BAD_COMBINE_SEEN[key] = after_val
                else:
                    delta = after_val - before_val
                    gap_delta = (before_val - prior) if before_val >= prior else before_val
                    _LAST_BAD_COMBINE_SEEN[key] = after_val
            else:
                sync_skipped = True
        br = _probe_breakdown_read(buf, cache, mode)
        if br.get("sync_skipped"):
            sync_skipped = True
        unavailable = list(br.get("unavailable") or [])
        if mode == "eager" and before_val is None and "bad_combine" not in unavailable:
            unavailable.append("bad_combine")
        breakdown_nonzero = any(int(br.get(k) or 0) > 0 for k in (
            "bad_route_nonzero", "token_err_nonzero", "relay_err_nonzero"))
        observed_nonzero = (observed is not None and observed > 0)
        delta_nonzero = (delta is not None and delta > 0)
        after_nonzero = (after_val is not None and after_val > 0)
        event_interesting = bool(reset_flag or breakdown_nonzero or observed_nonzero
                                 or delta_nonzero or after_nonzero)
        geometry = {"T": T, "N": N, "layer": layer, "phase": phase,
                    "mode": mode, "op": op, "seq": seq}
        STATE["last_geometry"] = geometry
        event = {
            "seq": seq, "call_index": seq,
            "rank": STATE.get("rank") if STATE.get("rank") is not None else getattr(buf, "rank_idx", None),
            "T": T, "N": N, "layer": layer, "phase": phase, "mode": mode, "op": op,
            "reset": reset_flag,
            "bad_combine_before": before_val,
            "bad_combine_after": after_val,
            "bad_combine_delta": delta,
            "bad_combine_observed": observed,
            "bad_combine_gap_delta": gap_delta,
            "graph_replays_seen": reps_seen,
            "graph_replays_between": reps_between,
            "bad_route_nonzero": br.get("bad_route_nonzero"),
            "bad_route_len": br.get("bad_route_len"),
            "bad_route_indices": br.get("bad_route_indices"),
            "breakdown_T": br.get("breakdown_T"),
            "token_err": br.get("token_err"),
            "token_err_nonzero": br.get("token_err_nonzero"),
            "token_err_sum": br.get("token_err_sum"),
            "relay_err": br.get("relay_err"),
            "relay_err_nonzero": br.get("relay_err_nonzero"),
            "relay_err_sum": br.get("relay_err_sum"),
            "capacity_info": cap_info,
            "sync_skipped": bool(sync_skipped),
            "breakdown_available": bool(br.get("breakdown_available")),
            "unavailable": unavailable,
            "cache_channels_summary": copy.deepcopy(cache_channels_summary) if isinstance(cache_channels_summary, dict) else None,
            "tensor_sync_ops": [],
            "deferred_postprocess": False,
            "reset_consumed": (before_val if reset_flag and mode == "eager" else None),
        }
        snap = {k: event[k] for k in (
            "seq", "call_index", "rank", "T", "N", "layer", "phase", "mode", "op",
            "reset", "bad_combine_before", "bad_combine_after", "bad_combine_delta",
            "bad_combine_observed", "bad_combine_gap_delta",
            "graph_replays_seen", "graph_replays_between",
            "bad_route_nonzero", "token_err",
            "token_err_nonzero", "relay_err", "relay_err_nonzero",
            "breakdown_T", "cache_channels_summary",
            "capacity_info", "sync_skipped", "unavailable")}
        reads = STATE.setdefault("combine_reads", [])
        reads.append(snap)
        STATE["combine_reads_total"] = int(STATE.get("combine_reads_total", 0)) + 1
        rmax = _ring_max()
        if len(reads) > rmax:
            del reads[:len(reads) - rmax]
            STATE["combine_reads_truncated"] = True
        append_event = False
        if event_interesting:
            append_event = True
        elif mode != "eager":
            if int(STATE.get("deferred_events_stored", 0)) < _MAX_DEFERRED_EVENTS:
                STATE["deferred_events_stored"] = int(STATE.get("deferred_events_stored", 0)) + 1
                append_event = True
                _DEFERRED_EVENTS.append(event)
            else:
                STATE["deferred_events_omitted"] = int(STATE.get("deferred_events_omitted", 0)) + 1
        if append_event:
            evs = STATE.setdefault("bad_combine_events", [])
            evs.append(event)
            STATE["bad_combine_events_stored"] = len(evs)
            STATE["bad_combine_events_total"] = int(STATE.get("bad_combine_events_total", 0)) + 1
            if len(evs) > _MAX_PROBE_EVENTS:
                del evs[:len(evs) - _MAX_PROBE_EVENTS]
                STATE["bad_combine_events_truncated"] = True
        ms = STATE.setdefault("max_seen", {})
        tg = ms.setdefault("trigger_geometry", {})
        candidates = {
            "bad_combine": max([v for v in (after_val, before_val, delta, observed)
                                if isinstance(v, int)] + [0]),
            "bad_route_nonzero": int(br.get("bad_route_nonzero") or 0),
            "token_err_nonzero": int(br.get("token_err_nonzero") or 0),
            "relay_err_nonzero": int(br.get("relay_err_nonzero") or 0),
        }
        for metric, val in candidates.items():
            if val > int(ms.get(metric, 0) or 0):
                ms[metric] = val
                tg[metric] = dict(geometry)
        if mode == "eager" and br.get("breakdown_available") and _DEFERRED_EVENTS:
            resolved = 0
            for dev in _DEFERRED_EVENTS:
                if dev.get("deferred_postprocess"):
                    continue
                dev["deferred_postprocess"] = True
                dev["postprocess"] = {
                    "resolved_at_seq": seq,
                    "bad_combine_observed": observed,
                    "bad_route_nonzero": br.get("bad_route_nonzero"),
                    "token_err_nonzero": br.get("token_err_nonzero"),
                    "relay_err_nonzero": br.get("relay_err_nonzero"),
                }
                resolved += 1
            if resolved:
                STATE["deferred_events_resolved"] = int(STATE.get("deferred_events_resolved", 0)) + resolved
                pp = STATE.setdefault("deferred_postprocess", [])
                pp.append({
                    "resolved_at_seq": seq, "resolved_events": resolved,
                    "bad_combine_observed": observed,
                    "bad_route_nonzero": br.get("bad_route_nonzero"),
                    "token_err_nonzero": br.get("token_err_nonzero"),
                    "relay_err_nonzero": br.get("relay_err_nonzero"),
                })
                if len(pp) > 64:
                    del pp[:len(pp) - 64]
                _DEFERRED_EVENTS.clear()
        if sync_skipped:
            STATE["deferred_reads"] = int(STATE.get("deferred_reads", 0)) + 1
        return event
    except Exception as exc:
        _record_error("record_probe_sample", exc)
        return None


def _record_error(where, exc):
    STATE.setdefault("errors", []).append({"where": where, "error": repr(exc)})


def _origins():
    out = {}
    for name in ("deepinfer", "deep_ep", "deepinfer.model_executor.models.v4_modules.mlp",
                 "deepinfer.worker.cuda_graph_runner"):
        mod = sys.modules.get(name)
        out[name] = getattr(mod, "__file__", None) if mod is not None else None
    try:
        spec = importlib.util.find_spec("_config")
        out["_config"] = spec.origin if spec else None
    except Exception as exc:
        out["_config"] = "ERROR:%r" % (exc,)
    return out


def _record_buffer(buf):
    try:
        bid = id(buf)
        rec = {
            "rank_idx": getattr(buf, "rank_idx", None),
            "num_ranks": getattr(buf, "num_ranks", None),
            "board_size": getattr(buf, "board_size", None),
            "num_boards": getattr(buf, "num_boards", None),
            "hidden": getattr(buf, "hidden", None),
            "num_topk": getattr(buf, "num_topk", None),
            "capA": getattr(buf, "_capA", None),
            "capB": getattr(buf, "_capB", None),
            "sym_bytes": getattr(buf, "_sym_bytes", None),
            "sym_base_bytes": getattr(buf, "_sym_base_bytes", None),
            "direct_alloc": bool(getattr(buf, "_direct_alloc", False)),
            "direct_guard_reason": getattr(buf, "_direct_guard_reason", ""),
            "direct_base": getattr(buf, "_direct_base", None),
            "direct_bytes": getattr(buf, "_direct_bytes", None),
            "direct_local_off": getattr(buf, "_direct_local_off", None),
            "direct_relay_off": getattr(buf, "_direct_relay_off", None),
            "direct_slot_stride": getattr(buf, "_direct_slot_stride", None),
            "direct_n_max": getattr(buf, "_direct_n_max", None),
            "direct_ext_off": getattr(buf, "_direct_ext_off", None),
            "bad_combine_alloc": getattr(buf, "_bad_combine", None) is not None,
            "bad_wait_alloc": getattr(buf, "_bad_wait", None) is not None,
            "has_capacity_report": hasattr(buf, "capacity_report"),
        }
        if bid not in _BUFFER_IDS:
            _BUFFER_IDS.add(bid)
            STATE["buffer_layouts"].append(rec)
        else:
            for i, old in enumerate(STATE["buffer_layouts"]):
                if old.get("rank_idx") == rec.get("rank_idx"):
                    STATE["buffer_layouts"][i] = rec
                    break
    except Exception as exc:
        _record_error("record_buffer", exc)


def _record_cache(c):
    try:
        T = int(c["T"])
        rec = {
            "T": T, "K": int(c.get("K", -1)), "E": int(c.get("E", -1)),
            "E_r": int(c.get("E_r", -1)), "E_half": int(c.get("E_half", -1)),
            "S": int(c.get("S", -1)), "H": int(c.get("H", -1)), "M": int(c.get("M", -1)),
            "C": int(c.get("C", -1)), "m_recv": int(c.get("m_recv", -1)),
            "n": int(c.get("n", -1)),
            "fast_tn": bool(c.get("fast_tn", False)), "fast_t1": bool(c.get("fast_t1", False)),
            "direct_ready": bool(c.get("direct_ready", False)),
            "direct_guard_reason": str(c.get("direct_guard_reason", "") or ""),
            "direct_ext_off": int(c.get("direct_ext_off", -1) or -1),
            "direct_slot_stride": int(c.get("direct_slot_stride", -1) or -1),
            "direct_local_off": int(c.get("direct_local_off", -1) or -1),
            "direct_relay_off": int(c.get("direct_relay_off", -1) or -1),
            "cap_tier": c.get("cap_tier"), "cap_sigma": c.get("cap_sigma"),
            "cap_margin": c.get("cap_margin"),
        }
        cur = STATE["static_caches"].get(str(T))
        # Prefer the direct-ready / fast_tn cache record if multiple caches share T.
        if cur is None or rec.get("direct_ready") or rec.get("fast_tn"):
            STATE["static_caches"][str(T)] = rec
    except Exception as exc:
        _record_error("record_cache", exc)


def _wrap_method(cls, name, make):
    orig = getattr(cls, name)
    if getattr(orig, "_w1_smoke_wrapped", False):
        return
    wrapped = make(orig)
    wrapped._w1_smoke_wrapped = True
    setattr(cls, name, wrapped)


def install_probe():
    if STATE.get("installed"):
        return
    prev_rank = STATE.get("rank")
    _reset_state()
    if prev_rank is not None:
        STATE["rank"] = prev_rank
    import deep_ep
    from deep_ep.buffers.ub_ep import UBMemEPBuffer
    from deepinfer.worker.cuda_graph_runner import CudaGraphRunner
    from deepinfer.model_executor.models.v4_modules.mlp import DeepseekMoE

    real_c = deep_ep._C

    class _CProxy:
        def __getattr__(self, name):
            attr = getattr(real_c, name)
            if name in _KERNEL_NAMES and callable(attr):
                def _kernel_wrapped(*args, **kwargs):
                    _bump_kernel(name, _current_T())
                    return attr(*args, **kwargs)
                _kernel_wrapped._w1_smoke_wrapped = True
                return _kernel_wrapped
            return attr

        def __dir__(self):
            return dir(real_c)

        def __repr__(self):
            return "<w1-smoke-probe _C proxy>"

    deep_ep._C = _CProxy()

    def wrap_attach(orig):
        def wrapped(self, dev, c):
            ret = orig(self, dev, c)
            _record_buffer(self)
            _record_cache(c)
            if isinstance(c, dict):
                _LAST_CACHE[id(self)] = c
            _LAST_META[id(self)] = c
            return ret
        return wrapped

    def wrap_dispatch_tn(orig):
        def wrapped(self, x, *a, **kw):
            try:
                T = int(x.shape[0])
            except Exception:
                T = "unknown"
            _bump("dispatch_static_tn", T)
            with _ctx(T, "dispatch_tn"):
                ret = orig(self, x, *a, **kw)
            try:
                handle = ret._result[-1]
                meta = getattr(handle, "meta", {}) or {}
                if meta.get("direct") is True:
                    _bump("dispatch_static_tn_direct_meta", T)
                else:
                    _bump("dispatch_static_tn_no_direct_meta", T)
            except Exception as exc:
                _record_error("dispatch_tn_meta", exc)
            return ret
        return wrapped

    def wrap_dispatch_t1(orig):
        def wrapped(self, x, *a, **kw):
            try:
                T = int(x.shape[0])
            except Exception:
                T = "unknown"
            _bump("dispatch_static_t1", T)
            with _ctx(T, "dispatch_t1"):
                return orig(self, x, *a, **kw)
        return wrapped

    def wrap_dispatch_static(orig):
        def wrapped(self, x, *a, **kw):
            try:
                T = int(x.shape[0])
            except Exception:
                T = "unknown"
            _bump("dispatch_static_fallback", T)
            with _ctx(T, "dispatch_static"):
                return orig(self, x, *a, **kw)
        return wrapped

    def make_combine_side(name):
        def wrap(orig):
            def wrapped(self, x, meta, *a, **kw):
                T = (meta or {}).get("T", "unknown")
                _bump(name, T)
                with _ctx(T, name):
                    return orig(self, x, meta, *a, **kw)
            return wrapped
        return wrap

    def make_combine_final(name):
        def wrap(orig):
            def wrapped(self, meta, *a, **kw):
                T = (meta or {}).get("T", "unknown")
                _bump(name, T)
                with _ctx(T, name):
                    return orig(self, meta, *a, **kw)
            return wrapped
        return wrap

    def make_combine_side_t1(orig):
        def wrapped(self, x, meta, *a, **kw):
            T = (meta or {}).get("T", 1)
            _bump("combine_side_t1", T)
            with _ctx(T, "combine_side_t1"):
                return orig(self, x, meta, *a, **kw)
        return wrapped

    def make_combine_final_t1(orig):
        def wrapped(self, meta, *a, **kw):
            T = (meta or {}).get("T", 1)
            _bump("combine_final_t1", T)
            with _ctx(T, "combine_final_t1"):
                return orig(self, meta, *a, **kw)
        return wrapped

    def wrap_combine_begin(orig):
        def wrapped(self, x, handle):
            meta = getattr(handle, "meta", {}) or {}
            cache0 = _probe_cache(self, meta=meta)
            mode = STATE.get("mode", "eager") or "eager"
            before = _probe_take_bad_combine(self, cache0, mode)
            st = orig(self, x, handle)
            try:
                T = meta.get("T", "unknown")
                static = bool(meta.get("static"))
                _bump("combine_begin_total", T)
                if st is None:
                    _bump("combine_begin_none_static" if static else "combine_begin_none_dyn", T)
                else:
                    kind = str(st.get("kind", "unknown"))
                    _bump("combine_begin_kind_%s" % kind, T)
                    if st.get("direct") is True:
                        _bump("combine_begin_direct", T)
            except Exception as exc:
                _record_error("combine_begin", exc)
            try:
                cache = _probe_cache(self, meta=meta, state=st)
                after = _probe_take_bad_combine(self, cache, mode)
                _record_probe_sample(self, "combine_begin", meta=meta, state=st,
                                     before=before, after=after,
                                     phase="combine_begin", mode=mode, cache=cache)
            except Exception as exc:
                _record_error("combine_begin_probe", exc)
            return st
        return wrapped

    def wrap_combine_end(orig):
        def wrapped(self, state, bias):
            meta = (state or {}).get("meta", {}) or {}
            cache = _probe_cache(self, meta=meta, state=state)
            mode = STATE.get("mode", "eager") or "eager"
            before = _probe_take_bad_combine(self, cache, mode)
            try:
                T = meta.get("T", "unknown")
                kind = str((state or {}).get("kind", "unknown"))
                _bump("combine_end_total", T)
                _bump("combine_end_kind_%s" % kind, T)
                if (state or {}).get("direct") is True:
                    _bump("combine_end_direct", T)
            except Exception as exc:
                _record_error("combine_end", exc)
            ret = orig(self, state, bias)
            try:
                cache2 = _probe_cache(self, meta=meta, state=state)
                after = _probe_take_bad_combine(self, cache2, mode)
                _record_probe_sample(self, "combine_end", meta=meta, state=state,
                                     before=before, after=after,
                                     phase="combine_end", mode=mode, cache=cache2)
            except Exception as exc:
                _record_error("combine_end_probe", exc)
            return ret
        return wrapped

    def wrap_combine_fallback(orig):
        def wrapped(self, x, handle, *a, **kw):
            try:
                meta = getattr(handle, "meta", {}) or {}
                T = meta.get("T", "unknown")
                _bump("combine_fallback_static" if bool(meta.get("static")) else "combine_fallback_dyn", T)
            except Exception as exc:
                _record_error("combine_fallback", exc)
            return orig(self, x, handle, *a, **kw)
        return wrapped

    def wrap_capacity(orig):
        def wrapped(self, raise_on_overflow=False, reset=False):
            mode = STATE.get("mode", "eager") or "eager"
            pref_T = (STATE.get("last_geometry") or {}).get("T")
            if not _is_known(pref_T) or pref_T == "unknown":
                pref_T = None
            cache = _probe_cache(self, prefer_T=pref_T)
            before = _probe_take_bad_combine(self, cache, mode)
            info = orig(self, raise_on_overflow=raise_on_overflow, reset=reset)
            try:
                info_copy = dict(info)
                channels = _probe_cache_channels(self, mode)
                rec = {"info": info_copy, "raise_on_overflow": bool(raise_on_overflow),
                       "reset": bool(reset), "mode": mode, "cache_channels": channels}
                if reset:
                    STATE["capacity_resets"].append(rec)
                else:
                    STATE["capacity_reads"].append(rec)
                STATE["cache_channels"] = channels
                hist = STATE.setdefault("cache_channels_reads", [])
                hist.append({"reset": bool(reset), "mode": mode, "info": info_copy,
                             "summary": copy.deepcopy(channels.get("summary") or {}),
                             "caches": copy.deepcopy(channels.get("caches") or [])})
                if len(hist) > 64:
                    del hist[:len(hist) - 64]
                # Per-cache nonzero totals also feed max_seen/trigger geometry.
                try:
                    ms = STATE.setdefault("max_seen", {})
                    tg = ms.setdefault("trigger_geometry", {})
                    geom = copy.deepcopy(STATE.get("last_geometry") or {})
                    for field, key in (("bad_route", "bad_route_nonzero"),
                                       ("token_err", "token_err_nonzero"),
                                       ("relay_err", "relay_err_nonzero")):
                        vals = []
                        for c in channels.get("caches") or []:
                            fr = (c.get("fields") or {}).get(field) or {}
                            if isinstance(fr.get("nonzero"), int):
                                vals.append(int(fr["nonzero"]))
                        mx = max(vals + [0])
                        if mx > int(ms.get(key, 0) or 0):
                            ms[key] = mx
                            tg[key] = geom
                except Exception as exc:
                    _record_error("cache_channels_max_seen", exc)
                cache2 = _probe_cache(self, prefer_T=pref_T) or cache
                after = _probe_take_bad_combine(self, cache2, mode)
                _record_probe_sample(self, "check_capacity_overflow", meta=None, state=None,
                                     before=before, after=after, capacity_info=info_copy,
                                     reset=bool(reset), phase="capacity", mode=mode, cache=cache2,
                                     cache_channels_summary=channels.get("summary"))
            except Exception as exc:
                _record_error("capacity_overflow", exc)
            return info
        return wrapped

    _wrap_method(UBMemEPBuffer, "_attach_direct_cache", wrap_attach)
    _wrap_method(UBMemEPBuffer, "_dispatch_static_tn", wrap_dispatch_tn)
    _wrap_method(UBMemEPBuffer, "_dispatch_static_t1", wrap_dispatch_t1)
    _wrap_method(UBMemEPBuffer, "_dispatch_static", wrap_dispatch_static)
    _wrap_method(UBMemEPBuffer, "_combine_side_direct_tn", make_combine_side("combine_side_direct_tn"))
    _wrap_method(UBMemEPBuffer, "_combine_final_direct_tn", make_combine_final("combine_final_direct_tn"))
    _wrap_method(UBMemEPBuffer, "_combine_side_tn", make_combine_side("combine_side_tn"))
    _wrap_method(UBMemEPBuffer, "_combine_final_tn", make_combine_final("combine_final_tn"))
    _wrap_method(UBMemEPBuffer, "_combine_side_t1", make_combine_side_t1)
    _wrap_method(UBMemEPBuffer, "_combine_final_t1", make_combine_final_t1)
    _wrap_method(UBMemEPBuffer, "combine_begin", wrap_combine_begin)
    _wrap_method(UBMemEPBuffer, "combine_end", wrap_combine_end)
    _wrap_method(UBMemEPBuffer, "combine", wrap_combine_fallback)
    _wrap_method(UBMemEPBuffer, "check_capacity_overflow", wrap_capacity)

    def wrap_capture(orig):
        def wrapped(self, *a, **kw):
            prev_mode = STATE.get("mode", "eager")
            STATE["mode"] = "capture"
            try:
                ret = orig(self, *a, **kw)
            finally:
                STATE["mode"] = prev_mode
            try:
                sizes = sorted({int(x) for x in (getattr(self, "batch_sizes", None) or [])})
                STATE["graph_capture_sizes"] = sorted(set(STATE.get("graph_capture_sizes", [])) | set(sizes))
            except Exception as exc:
                _record_error("graph_capture", exc)
            return ret
        return wrapped

    def wrap_select(orig):
        def wrapped(self, total_q, *a, **kw):
            bs, graph = orig(self, total_q, *a, **kw)
            try:
                self._w1_last_selected_bs = int(bs)
            except Exception as exc:
                _record_error("graph_select", exc)
            return bs, graph
        return wrapped

    def wrap_replay(orig):
        def wrapped(self, cuda_graph_data, *a, **kw):
            bs = getattr(self, "_w1_last_selected_bs", "unknown")
            _bump("graph_replays", bs)
            prev_mode = STATE.get("mode", "eager")
            STATE["mode"] = "replay"
            try:
                return orig(self, cuda_graph_data, *a, **kw)
            finally:
                STATE["mode"] = prev_mode
        return wrapped

    _wrap_method(CudaGraphRunner, "capture", wrap_capture)
    _wrap_method(CudaGraphRunner, "select", wrap_select)
    _wrap_method(CudaGraphRunner, "replay", wrap_replay)

    def wrap_moe_forward(orig):
        def wrapped(self, hidden_states, hidden_states_bf16, input_metadata):
            T = "unknown"
            layer = "unknown"
            try:
                T = int(hidden_states_bf16.shape[0])
                prompt = bool(getattr(input_metadata, "is_prompt", False))
                _bump("mlp_forward_prompt" if prompt else "mlp_forward_decode", T)
                layer = _extract_layer(self, None, input_metadata)
            except Exception as exc:
                _record_error("mlp_forward", exc)
            with _ctx(T, "mlp_forward", layer=layer, N=getattr(self, "ep_size", None), phase="unknown"):
                return orig(self, hidden_states, hidden_states_bf16, input_metadata)
        return wrapped

    _wrap_method(DeepseekMoE, "forward", wrap_moe_forward)

    STATE["origins"] = _origins()
    STATE["installed"] = True


def instrumented_create_llm(model_name, engine_rank, *, ep_size, cp_size=1, env=None,
                            profile_init=False, **llm_kwargs):
    """Same semantics as examples/_config.py create_llm, with probe installed before LLM build."""
    import _config
    from contextlib import nullcontext
    os.environ.update(env or {})
    model_path = _config.resolve_model_path(model_name)
    _config.setup_cuda_visible_devices(engine_rank, cp_size, _config.get_actual_num_gpus())
    import torch
    if os.environ.get("DEEPINFER_ACL_COMPAT", "0") == "1":
        from deepinfer.npu_torch_compat import install_acl_compat
        install_acl_compat()
    install_probe()
    from deepinfer.entrypoints.llm import LLM
    with torch.profiler.profile() if profile_init else nullcontext():
        return LLM(
            model=model_path,
            expert_parallel_size=ep_size,
            context_parallel_size=cp_size,
            engine_rank=engine_rank,
            **{
                "trust_remote_code": True,
                "chunked_prefill": True,
                "decode_sequence": False,
                "disable_log_stats": False,
                **llm_kwargs,
            },
        )


def finalize_probe(dp_rank=None):
    try:
        out_dir = os.environ.get("W1_SMOKE_PROBE_DIR")
        STATE["rank"] = dp_rank if dp_rank is not None else STATE.get("rank")
        STATE["env"] = {k: os.environ.get(k) for k in _ENV_KEYS}
        STATE["probe_schema"] = PROBE_EXT_SCHEMA
        STATE["probe_ext_enabled"] = _probe_ext_enabled()
        STATE["probe_ext_summary"] = {
            "schema": PROBE_EXT_SCHEMA,
            "events_stored": len(STATE.get("bad_combine_events") or []),
            "events_total": STATE.get("bad_combine_events_total", 0),
            "events_truncated": bool(STATE.get("bad_combine_events_truncated", False)),
            "combine_reads_stored": len(STATE.get("combine_reads") or []),
            "combine_reads_total": STATE.get("combine_reads_total", 0),
            "combine_reads_truncated": bool(STATE.get("combine_reads_truncated", False)),
            "deferred_reads": STATE.get("deferred_reads", 0),
            "deferred_events_resolved": STATE.get("deferred_events_resolved", 0),
            "deferred_events_omitted": STATE.get("deferred_events_omitted", 0),
            "max_seen": STATE.get("max_seen", {}),
            "tensor_fields_found": STATE.get("tensor_fields_found", {}),
            "cache_channels_summary": (STATE.get("cache_channels") or {}).get("summary", {}),
            "cache_channels_reads": len(STATE.get("cache_channels_reads") or []),
            "last_mode": STATE.get("mode", "eager"),
        }
        STATE["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, "rank-%s.json" % STATE["rank"])
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(STATE, fh, ensure_ascii=False, sort_keys=True, indent=1, default=str)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
            print("W1_SMOKE_PROBE rank=%s path=%s installed=%s errors=%d" % (
                STATE["rank"], path, int(bool(STATE.get("installed"))), len(STATE.get("errors") or [])), flush=True)
    except Exception as exc:
        print("W1_SMOKE_PROBE_WRITE_ERROR %r" % (exc,), flush=True)


def probe_entry(dp_size, dp_rank):
    taskdir = os.environ.get("W1_SMOKE_TASKDIR") or os.path.dirname(os.path.abspath(__file__))
    exp = os.environ.get("W1_SMOKE_EXP") or os.environ.get("EXP") or ""
    examples = os.path.join(exp, "examples") if exp else ""
    for p in (taskdir, examples):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    _reset_state()
    STATE["rank"] = dp_rank
    STATE["pid"] = os.getpid()
    try:
        import _config
        _config.create_llm = instrumented_create_llm
        gate5_path = os.environ.get("W1_GATE5_PATH") or os.environ.get("GATE5_EXP_PATH")             or os.path.join(examples, "experiments_pcie_metrics_gate5.py")
        argv = json.loads(os.environ.get("W1_GATE5_ARGV_JSON", "[]"))
        sys.argv = [gate5_path] + list(argv)
        spec = importlib.util.spec_from_file_location("w1_gate5_smoke", gate5_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main(dp_size, dp_rank)
    except BaseException as exc:
        STATE["main_exception"] = "%s: %s" % (type(exc).__name__, exc)
        STATE["traceback"] = traceback.format_exc()[-8000:]
        raise
    finally:
        finalize_probe(dp_rank)
