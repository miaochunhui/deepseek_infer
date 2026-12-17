#!/usr/bin/env python3
"""Real-model teacher-forced logprob parity worker v3-tiered (final engram combo adapter; base = p2-cap768c-parity).

Final combo adapter:
  * A arm = isolated DeepInfer-exp-base, B arm = isolated DeepInfer-exp-engram
    (both on the same p1b DeepEP fork, both fast_tn path).
  * --arm base|engram (legacy fast_tn/generic still parsed); both base/engram
    are gated as fast_tn dispatch/cache arms.
  * Records/pins isolated DeepInfer provenance: EXP path, deepinfer origin,
    pcie_engram.py sha256 (--expect-pcie-engram-sha256), gate5 injection path
    GATE5_EXP_PATH and sha256 (--expect-gate5-sha256), deepinfer _C.so sha256
    (--expect-deepinfer-c-so-sha256), and rejects production PYTHONPATH leaks.
  * Keeps the P1b adapter's t1 pin (--expect-t1-sha256) and all
    capacity/path/capture/cache/overflow gates unchanged.


One process = one arm. Run via launch_dp on 8 ranks from /home/mch/dev/DeepInfer
with the fork first on PYTHONPATH. The decode NPU graph captures the dispatch path
at create_llm() time, so fast_tn vs generic (and C1 vs capfix2 baseline) must be
different processes (env fixed before engine construction):
UB950_EP_FAST_TN=1 (fast_tn) or 0 (generic).

v3 fixes over v2 (see p2-c1-parity-fix/REPORT.md):
  * graph-mode path evidence: snapshot probes immediately after create_llm()
    (capture_counts); validate expected static route per batch size T=N from
    capture_evidence + per-buffer _static_cache geometry; timed generate delta
    only rejects wrong-path calls (no requirement that Python counters grow
    during CUDAGraph.replay, which never calls Python methods);
  * last_ok redefined as all-buffer static-cache geometry gate (C/m_recv/fast_tn
    for T=N,K=6) instead of replay-residual last_m_recv/last_capacity;
  * topk_ok / logprob_sane_ok: top-k rows must have exactly top_logprobs entries,
    finite plausible values, top_lps[0] >= lps[j]; zero/constant placeholder
    logprobs are rejected;
  * model hard pin via --expect-model-name (default 1214) + model_fingerprint;
  * provenance checks _C.so and ub_ep.py actually under fork; optional
    --expect-c-so-sha256 pin;
  * overflow readings require dict with capacity/pad/bad_meta and initialized
    _cap_over/watch_overflow (no silent zero fallback);
  * env re-snapshot after create_llm; schema bumped to real_model_tn_parity_v3_tiered,
    adds pid/started_at/finished_at, capture_counts, env_after_create;
  * tiered capacity policy (final C1+tier2 pair): T<=4 cap6 (6,16), T<=16 default
    (8,32), T<=8 default (8,32), T<=16 default40 (8,40), T<=32 margin124 (8,124); expected C/m_recv/tier/sigma/margin are checked
    per T against every static cache entry and capacity_report; UB950_EP_CAP_SIGMA
    and UB950_EP_CAP_MARGIN must be unset and UB950_EP_CAP_POLICY=tiered.

Outputs <out_dir>/<tag>_rank<rank>.json with teacher-forced token_logprobs/top-k
for N in --Ns and scenarios identical/diverse, plus capture/timed path counters,
cache geometry and overflow readings. Does not decide parity; compare_real_parity.py
aggregates ABBA arm files.
"""
import argparse
import copy
import gc
import hashlib
import importlib
import json
import math
import os
import sys
import time
import traceback

import w1_relative_channels as relch


def al32(v):
    return (int(v) + 31) // 32 * 32


def stat_capacity(num_rows, num_buckets, sigma, margin):
    if num_rows <= 0:
        return 1
    p = 1.0 / num_buckets
    mean = num_rows * p
    std = math.sqrt(num_rows * p * (1.0 - p))
    return int(min(num_rows, max(1, math.ceil(mean + sigma * std) + margin)))


# Mirror deep_ep/buffers/ub_ep.py::_CAP_POLICY_TIERS for the final C1+tier2 pair.
CAP_POLICY = 'tiered'
CAP_POLICY_TIERS = ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124'))
EXPECTED_CAP_TIERS = [[t_max, sigma, margin, tier] for t_max, sigma, margin, tier in CAP_POLICY_TIERS]


def cap_params_for_t(T):
    for t_max, sigma, margin, tier in CAP_POLICY_TIERS:
        if T <= t_max:
            return float(sigma), int(margin), tier
    return None, None, 'exact'


def expected_capacity(N, K=6, S=4):
    n = N * K
    sigma, margin, tier = cap_params_for_t(N)
    if sigma is None:
        C_bd = 2 * n
    else:
        C_bd = stat_capacity(2 * n, 2 * S, sigma, margin)
    return {'T': N, 'K': K, 'S': S, 'policy': CAP_POLICY, 'tier': tier,
            'sigma': sigma, 'margin': margin, 'C': C_bd, 'm_recv': S * C_bd}


def _to_int_list(v):
    if v is None:
        return []
    try:
        return [int(x) for x in v]
    except TypeError:
        return [int(v)]


def _to_float_list(v):
    if v is None:
        return []
    try:
        return [float(x) for x in v]
    except TypeError:
        return [float(v)]


def _finite_list(vals):
    return all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in vals)


def _sha256_file(path):
    if not path or not os.path.isfile(path):
        return ''
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _env_off(name):
    return os.environ.get(name, '').lower() in ('0', 'false', 'no', 'off')


def _under_fork(path, fork_real):
    if not path or not fork_real:
        return False
    real = os.path.realpath(path)
    root = fork_real.rstrip(os.sep)
    return real == root or real.startswith(root + os.sep)


def arm_uses_fast_tn(arm):
    """old/direct/base/engram/fast_tn all run the fast_tn dispatch path; only generic does not."""
    return arm in ('fast_tn', 'base', 'engram', 'old', 'direct')


def arm_is_direct(arm):
    return arm == 'direct'


def collect_provenance(deep_ep):
    """Capture the exact fork/header/Python/.so identity of this worker process."""
    dep_file = os.path.abspath(deep_ep.__file__) if getattr(deep_ep, '__file__', None) else ''
    pkg_dir = os.path.dirname(dep_file) if dep_file else ''
    hpp_path = os.path.join(pkg_dir, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_tn.hpp') if pkg_dir else ''
    t1_path = os.path.join(pkg_dir, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_t1.hpp') if pkg_dir else ''
    ub_ep_path = os.path.join(pkg_dir, 'buffers', 'ub_ep.py') if pkg_dir else ''
    try:
        ub_mod = importlib.import_module('deep_ep.buffers.ub_ep')
        if getattr(ub_mod, '__file__', None):
            ub_ep_path = os.path.abspath(ub_mod.__file__)
    except Exception:
        pass
    hpp_text = ''
    if hpp_path and os.path.isfile(hpp_path):
        with open(hpp_path, 'r', encoding='utf-8', errors='replace') as fh:
            hpp_text = fh.read()
    direct_path = os.path.join(pkg_dir, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_direct.hpp') if pkg_dir else ''
    layout_path = os.path.join(pkg_dir, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_direct_layout.hpp') if pkg_dir else ''
    scatter_path = os.path.join(pkg_dir, 'include', 'deep_ep', 'impls', 'comm', 'ub_scatter.hpp') if pkg_dir else ''
    direct_text = ''
    if direct_path and os.path.isfile(direct_path):
        with open(direct_path, 'r', encoding='utf-8', errors='replace') as fh:
            direct_text = fh.read()
    scatter_text = ''
    if scatter_path and os.path.isfile(scatter_path):
        with open(scatter_path, 'r', encoding='utf-8', errors='replace') as fh:
            scatter_text = fh.read()
    t1_text = ''
    if t1_path and os.path.isfile(t1_path):
        with open(t1_path, 'r', encoding='utf-8', errors='replace') as fh:
            t1_text = fh.read()
    ub_ep_text = ''
    if ub_ep_path and os.path.isfile(ub_ep_path):
        with open(ub_ep_path, 'r', encoding='utf-8', errors='replace') as fh:
            ub_ep_text = fh.read()
    c_so_path = ''
    try:
        c_mod = getattr(deep_ep, '_C', None)
        if c_mod is None or not getattr(c_mod, '__file__', None):
            c_mod = importlib.import_module('deep_ep._C')
        c_so_path = os.path.abspath(c_mod.__file__) if getattr(c_mod, '__file__', None) else ''
    except Exception:
        c_so_path = ''
    fork_env = os.environ.get('UB950_UB_FORK', '')
    fork_real = os.path.realpath(fork_env) if fork_env else ''
    dep_real = os.path.realpath(dep_file) if dep_file else ''
    fork_ok = bool(fork_real and dep_real and (dep_real == fork_real or dep_real.startswith(fork_real.rstrip(os.sep) + os.sep)))
    c_so_fork_ok = _under_fork(c_so_path, fork_real)
    ub_ep_fork_ok = _under_fork(ub_ep_path, fork_real)
    hpp_fork_ok = _under_fork(hpp_path, fork_real)
    t1_fork_ok = _under_fork(t1_path, fork_real)
    return {
        'deep_ep_file': dep_file,
        'fork_env': fork_env,
        'fork_ok': fork_ok,
        'hpp_path': hpp_path,
        'hpp_fork_ok': hpp_fork_ok,
        'hpp_sha256': _sha256_file(hpp_path),
        't1_path': t1_path,
        't1_fork_ok': t1_fork_ok,
        't1_sha256': _sha256_file(t1_path),
        't1_has_p1b_gather_skip': bool('if (src_row < 0)' in t1_text and 'continue;' in t1_text) if t1_text else None,
        'hpp_has_c1_marker': ('C1 valid-only rewrite' in hpp_text) if hpp_text else None,
        'hpp_has_kmaxrecv_720': ('constexpr int64_t kMaxRecv = 896' in hpp_text) if hpp_text else None,
        'hpp_has_outpack_constexpr': ('constexpr int64_t kRecvMetaOutPackBytes' in hpp_text) if hpp_text else None,
        'hpp_has_outpack_array': ('out_pack[kRecvMetaOutPackBytes]' in hpp_text) if hpp_text else None,
        'hpp_static_assert_count': hpp_text.count('static_assert(') if hpp_text else 0,
        'hpp_has_c1_scratch_asserts': bool(
            'tn_recv_meta scratch (vlist + chunk hist) must fit in ub->slots' in hpp_text and
            'tn_recv_meta Phase 4 aux (nb*kMaxS) must fit in ub->slots' in hpp_text) if hpp_text else None,
        'ub_ep_path': ub_ep_path,
        'ub_ep_fork_ok': ub_ep_fork_ok,
        'ub_ep_sha256': _sha256_file(ub_ep_path),
        'ub_ep_has_tier2_table': (
            "_CAP_POLICY_TIERS = ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124'))" in ub_ep_text
        ) if ub_ep_text else None,
        'ub_ep_has_cap_policy_env': ('UB950_EP_CAP_POLICY' in ub_ep_text) if ub_ep_text else None,
        'ub_ep_has_guard_720': ('m_recv <= 896' in ub_ep_text) if ub_ep_text else None,
        'c_so_path': c_so_path,
        'c_so_fork_ok': c_so_fork_ok,
        'c_so_sha256': _sha256_file(c_so_path),
        'direct_path': direct_path,
        'direct_fork_ok': _under_fork(direct_path, fork_real),
        'direct_sha256': _sha256_file(direct_path),
        'layout_path': layout_path,
        'layout_fork_ok': _under_fork(layout_path, fork_real),
        'layout_sha256': _sha256_file(layout_path),
        'scatter_path': scatter_path,
        'scatter_fork_ok': _under_fork(scatter_path, fork_real),
        'scatter_sha256': _sha256_file(scatter_path),
        'ub_ep_has_combine_direct_env': ('UB950_EP_COMBINE_DIRECT' in ub_ep_text) if ub_ep_text else None,
        'ub_ep_has_direct_error_tensors': bool('token_err' in ub_ep_text and 'relay_err' in ub_ep_text and 'bad_route' in ub_ep_text) if ub_ep_text else None,
        'direct_has_error_scan': ('ub_direct_error_scan' in direct_text) if direct_text else None,
        'direct_has_combine_direct': ('ub_tn_combine_direct' in direct_text) if direct_text else None,
        'direct_has_relay_reduce': ('ub_tn_relay_reduce' in direct_text) if direct_text else None,
        'direct_has_combine_final_direct': ('ub_tn_combine_final_direct' in direct_text) if direct_text else None,
        'scatter_has_signal_auto': ('ub_signal_auto' in scatter_text) if scatter_text else None,
    }


def collect_deepinfer_provenance(prod_di):
    """Capture isolated DeepInfer/EXP identity: origin, pcie_engram, gate5, _C.so, PYTHONPATH leaks."""
    exp_env = os.environ.get('EXP', '')
    exp_real = os.path.realpath(exp_env) if exp_env else ''
    prod_real = os.path.realpath(prod_di) if prod_di else ''
    deepinfer_path = ''
    try:
        deepinfer_mod = importlib.import_module('deepinfer')
        if getattr(deepinfer_mod, '__file__', None):
            deepinfer_path = os.path.abspath(deepinfer_mod.__file__)
    except Exception:
        deepinfer_path = ''
    pkg_dir = os.path.dirname(deepinfer_path) if deepinfer_path else ''
    exp_root_from_pkg = os.path.dirname(pkg_dir) if pkg_dir else ''
    pcie_path = os.path.join(pkg_dir, 'pcie_engram.py') if pkg_dir else ''

    def _spec_path(name, fallback=''):
        try:
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.origin:
                return os.path.abspath(spec.origin)
        except Exception:
            pass
        return fallback

    config_path = _spec_path('_config', os.path.join(exp_root_from_pkg, 'examples', '_config.py') if exp_root_from_pkg else '')
    launch_path = _spec_path('_launch', os.path.join(exp_root_from_pkg, 'examples', '_launch.py') if exp_root_from_pkg else '')
    gate5_env = os.environ.get('GATE5_EXP_PATH', '')
    gate5_default = os.path.join(exp_root_from_pkg, 'examples', 'experiments_pcie_metrics_gate5.py') if exp_root_from_pkg else ''
    gate5_path = os.path.abspath(gate5_env) if gate5_env else gate5_default
    c_so_link = ''
    c_so_real = ''
    so_candidates = []
    try:
        spec = importlib.util.find_spec('deepinfer._C')
        if spec is not None and spec.origin:
            so_candidates.append(spec.origin)
    except Exception:
        pass
    if pkg_dir:
        so_dir = os.path.join(pkg_dir, '_so', 'ascend-x86_64')
        if os.path.isdir(so_dir):
            for name in sorted(os.listdir(so_dir)):
                if name.startswith('_C') and name.endswith('.so'):
                    so_candidates.append(os.path.join(so_dir, name))
    for cand in so_candidates:
        if os.path.exists(cand):
            c_so_link = os.path.abspath(cand)
            c_so_real = os.path.realpath(cand)
            break

    def _has_prod(tokens):
        if not prod_real:
            return False
        for tok in tokens:
            if not tok:
                continue
            try:
                real = os.path.realpath(tok)
            except Exception:
                continue
            if real == prod_real or real.startswith(prod_real.rstrip(os.sep) + os.sep):
                return True
        return False

    py_entries = [tok for tok in os.environ.get('PYTHONPATH', '').split(':') if tok]
    return {
        'exp': exp_env,
        'exp_realpath': exp_real,
        'prod_di': prod_real,
        'deepinfer_file': deepinfer_path,
        'deepinfer_under_exp': bool(exp_real and _under_fork(deepinfer_path, exp_real)),
        'pcie_engram_path': pcie_path,
        'pcie_engram_sha256': _sha256_file(pcie_path),
        'pcie_engram_under_exp': bool(exp_real and _under_fork(pcie_path, exp_real)),
        'gate5_exp_path': gate5_env,
        'gate5_path': gate5_path,
        'gate5_sha256': _sha256_file(gate5_path),
        'gate5_under_exp': bool(exp_real and _under_fork(gate5_path, exp_real)),
        'config_path': config_path,
        'config_under_exp': bool(exp_real and _under_fork(config_path, exp_real)),
        'launch_path': launch_path,
        'launch_under_exp': bool(exp_real and _under_fork(launch_path, exp_real)),
        'deepinfer_c_so_path': c_so_link,
        'deepinfer_c_so_realpath': c_so_real,
        'deepinfer_c_so_sha256': _sha256_file(c_so_real),
        'deepinfer_c_so_under_exp': bool(exp_real and _under_fork(c_so_real, exp_real)),
        'pythonpath': os.environ.get('PYTHONPATH', ''),
        'pythonpath_no_prod': not _has_prod(py_entries),
        'sys_path_has_prod': _has_prod(sys.path),
    }


def _model_matches(model_name, expect_model_name):
    if not expect_model_name:
        return True
    if str(model_name) == str(expect_model_name):
        return True
    if os.path.isabs(str(expect_model_name)):
        return bool(model_name) and os.path.realpath(str(model_name)) == os.path.realpath(str(expect_model_name))
    return bool(model_name) and os.path.basename(str(model_name).rstrip('/')) == os.path.basename(str(expect_model_name).rstrip('/'))


def collect_model_fingerprint(model_name):
    """Record resolved model identity plus config/file-list hashes when a local dir exists."""
    out = {'model_name': model_name, 'model_dir': None, 'model_dir_exists': False,
           'config_sha256': '', 'files_list_sha256': '', 'top_level_files': []}
    if model_name and os.path.isdir(model_name):
        mdir = os.path.abspath(model_name)
        out['model_dir'] = mdir
        out['model_dir_exists'] = True
        out['config_sha256'] = _sha256_file(os.path.join(mdir, 'config.json'))
        try:
            names = sorted(os.listdir(mdir))
        except OSError:
            names = []
        items = []
        for name in names:
            p = os.path.join(mdir, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            items.append('%s:%d:%s' % (name, int(st.st_size), 'd' if os.path.isdir(p) else 'f'))
        out['top_level_files'] = items
        if items:
            out['files_list_sha256'] = hashlib.sha256('\n'.join(items).encode()).hexdigest()
    return out


def classify_capture_path(N, arm, capture_counts):
    """Validate capture-time graph-capture path: old=non-direct tn, direct=direct tn."""
    counts = {k: int(v) for k, v in (capture_counts or {}).items()
              if k.endswith('_T%d' % N)}
    cc = capture_counts or {}
    g = lambda k: int(cc.get(k, 0) or 0)
    ft = g('dispatch_fast_tn_T%d' % N)
    gn = g('dispatch_generic_T%d' % N)
    t1 = g('dispatch_fast_t1_T%d' % N)
    cbt = g('combine_begin_tn')
    cdt = g('combine_begin_direct')
    cft = g('combine_fast_tn_full')
    cside = g('combine_fast_tn_side')
    cfin = g('combine_fast_tn_final')
    cdside = g('combine_direct_side_tn')
    cdfin = g('combine_direct_final_tn')
    cgf = g('combine_generic_full')
    if arm_is_direct(arm):
        ok = (ft > 0 and gn == 0 and t1 == 0 and cbt > 0 and cdt > 0
              and cdside > 0 and cdfin > 0 and cside == 0 and cfin == 0 and cft == 0)
    elif arm_uses_fast_tn(arm):
        ok = (ft > 0 and gn == 0 and t1 == 0 and cbt > 0 and (cside > 0 or cft > 0)
              and cdside == 0 and cdfin == 0 and cdt == 0)
    else:
        ok = gn > 0 and ft == 0 and t1 == 0 and cgf > 0 and cdside == 0 and cdfin == 0
    evidence = {'T': N, 'counts': counts, 'arm_path': ('direct' if arm_is_direct(arm) else ('fast_tn' if arm_uses_fast_tn(arm) else 'generic')),
                'combine_begin_tn': cbt, 'combine_begin_direct': cdt,
                'combine_fast_tn_full': cft, 'combine_fast_tn_side': cside,
                'combine_fast_tn_final': cfin, 'combine_direct_side_tn': cdside,
                'combine_direct_final_tn': cdfin, 'combine_generic_full': cgf}
    return bool(ok), evidence


def classify_timed_delta(N, arm, delta):
    """Graph replay does not call Python methods; only reject wrong-path Python calls."""
    d = delta or {}
    g = lambda k: int(d.get(k, 0) or 0)
    ft = g('dispatch_fast_tn_T%d' % N)
    gn = g('dispatch_generic_T%d' % N)
    t1 = g('dispatch_fast_t1_T%d' % N)
    if arm_is_direct(arm):
        return (gn == 0 and t1 == 0 and g('combine_fast_tn_side') == 0
                and g('combine_fast_tn_final') == 0 and g('combine_fast_tn_full') == 0)
    if arm_uses_fast_tn(arm):
        return (gn == 0 and t1 == 0 and g('combine_direct_side_tn') == 0
                and g('combine_direct_final_tn') == 0)
    return ft == 0 and t1 == 0


def check_cache_geometry(per_buffer, expected, arm):
    """All discovered buffers must hold a T=N,K=6 static cache matching tiered geometry."""
    C_exp, m_exp = expected['C'], expected['m_recv']
    T_exp, K_exp = expected['T'], expected['K']
    detail = []
    all_ok = bool(per_buffer)
    for pb in per_buffer:
        entries = pb.get('entries') or []
        entries_ok = bool(entries)
        for c in entries:
            if c.get('T') != T_exp or c.get('K') != K_exp:
                entries_ok = False
            if c.get('C') != C_exp or c.get('m_recv') != m_exp:
                entries_ok = False
            if c.get('cap_tier') != expected['tier']:
                entries_ok = False
            if expected.get('sigma') is None:
                if c.get('cap_sigma') is not None:
                    entries_ok = False
            else:
                try:
                    if abs(float(c.get('cap_sigma')) - float(expected['sigma'])) > 1e-9:
                        entries_ok = False
                except (TypeError, ValueError):
                    entries_ok = False
            if c.get('cap_margin') != expected['margin']:
                entries_ok = False
            if arm_uses_fast_tn(arm) and not c.get('fast_tn'):
                entries_ok = False
            if arm_is_direct(arm) and not c.get('direct_ready'):
                entries_ok = False
            if arm_is_direct(arm) and c.get('direct_guard_reason'):
                entries_ok = False
        if not entries_ok:
            all_ok = False
        detail.append({'index': pb.get('index'), 'n_entries': len(entries),
                       'entries_ok': entries_ok})
    return all_ok, detail


def validate_sample_quality(M, top_logprobs, ids, goldens_i, lps, tids, tlps):
    """Worker-side strict top-k / logprob plausibility gates for one sample."""
    golden_ok = (len(ids) == M and list(ids) == list(goldens_i))
    length_ok = len(ids) == M
    finite_ok = True
    topk_ok = True
    logprob_sane_ok = True
    vals = []
    for v in lps:
        if v is None or isinstance(v, bool):
            finite_ok = False
            vals = []
            break
        try:
            fv = float(v)
        except (TypeError, ValueError):
            finite_ok = False
            vals = []
            break
        if not math.isfinite(fv):
            finite_ok = False
            vals = []
            break
        if fv > 1e-6:
            logprob_sane_ok = False
        vals.append(fv)
    if len(vals) != M:
        finite_ok = False
    else:
        if all(abs(v) < 1e-9 for v in vals):
            logprob_sane_ok = False
        elif max(vals) - min(vals) < 1e-9:
            logprob_sane_ok = False
    if len(tids) != M or len(tlps) != M:
        topk_ok = False
    for j in range(min(M, len(tids), len(tlps))):
        row_ids = tids[j]
        row_lps = tlps[j]
        if not isinstance(row_ids, list) or not isinstance(row_lps, list) or \
                len(row_ids) != top_logprobs or len(row_lps) != top_logprobs:
            topk_ok = False
            continue
        row_ok = True
        row_vals = []
        for v in row_lps:
            if v is None or isinstance(v, bool):
                row_ok = False
                break
            try:
                fv = float(v)
            except (TypeError, ValueError):
                row_ok = False
                break
            if not math.isfinite(fv) or fv > 1e-6:
                row_ok = False
                break
            row_vals.append(fv)
        if not row_ok:
            finite_ok = False
            topk_ok = False
            continue
        if all(abs(v) < 1e-9 for v in row_vals):
            topk_ok = False
        if len(vals) == M and row_vals[0] + 1e-3 < vals[j]:
            topk_ok = False
    return {'golden_ok': golden_ok, 'length_ok': length_ok, 'finite_ok': finite_ok,
            'topk_ok': topk_ok, 'logprob_sane_ok': logprob_sane_ok}


def validate_overflow_payload(infos, errors, n_buffers, arm=None):
    """Reject non-dict/incomplete overflow payloads; direct arm requires bad_combine/bad_wait."""
    return relch.validate_overflow_payload(infos, errors, n_buffers, arm or args.arm)


def read_cache_channels_merged():
    """Eager host read of all buffers' per-cache token_err/relay_err/bad_route tensors."""
    import torch
    bufs = buffers()
    merged_caches = []
    present = {f: False for f in relch.CACHE_CHANNEL_FIELDS}
    nonzero = {f: 0 for f in relch.CACHE_CHANNEL_FIELDS}
    direct_caches = []
    sync_skipped = False
    for bi, buf in enumerate(bufs):
        cc = relch.probe_cache_channels(buf, 'eager')
        sync_skipped = sync_skipped or bool(cc.get('sync_skipped'))
        sm = cc.get('summary') or {}
        for c in cc.get('caches') or []:
            c['buffer'] = bi
            merged_caches.append(c)
            if c.get('direct_ready'):
                direct_caches.append('%s@buf%d' % (c.get('label'), bi))
        for f in relch.CACHE_CHANNEL_FIELDS:
            present[f] = present[f] or bool((sm.get('present_fields') or {}).get(f))
            nonzero[f] = max(nonzero[f], int((sm.get('nonzero_by_field') or {}).get(f, 0) or 0))
    summary = {'cache_count': len(merged_caches), 'mode': 'eager',
               'unavailable_all': [f for f in relch.CACHE_CHANNEL_FIELDS if not present[f]],
               'present_fields': {f: bool(present[f]) for f in relch.CACHE_CHANNEL_FIELDS},
               'nonzero_by_field': {f: int(nonzero[f]) for f in relch.CACHE_CHANNEL_FIELDS},
               'direct_caches': direct_caches, 'sync_skipped': bool(sync_skipped)}
    direct = [c for c in merged_caches if c.get('direct_ready')]
    breakdown = all(c.get('breakdown_available') for c in direct) if direct else any(c.get('breakdown_available') for c in merged_caches)
    return {'mode': 'eager', 'cache_count': len(merged_caches), 'caches': merged_caches,
            'summary': summary, 'breakdown_available': bool(breakdown),
            'unavailable_all': summary['unavailable_all'], 'sync_skipped': bool(sync_skipped)}


def install_probes(cls):
    counters = {}

    def bump(key):
        counters[key] = counters.get(key, 0) + 1

    def wrap(name, label, with_t=False):
        orig = getattr(cls, name, None)
        if orig is None:
            return

        def wrapped(self, *args, **kwargs):
            if with_t:
                x = args[0] if args else kwargs.get('x')
                try:
                    bump('%s_T%d' % (label, int(x.shape[0])))
                except Exception:
                    bump(label)
            else:
                bump(label)
            return orig(self, *args, **kwargs)

        wrapped.__name__ = getattr(orig, '__name__', name)
        setattr(cls, name, wrapped)

    wrap('_dispatch_static_tn', 'dispatch_fast_tn', True)
    wrap('_dispatch_static', 'dispatch_generic', True)
    wrap('_dispatch_static_t1', 'dispatch_fast_t1', True)
    wrap('_dispatch_dynamic', 'dispatch_dynamic', True)
    wrap('_combine_static_tn', 'combine_fast_tn_full', False)
    wrap('_combine_side_tn', 'combine_fast_tn_side', False)
    wrap('_combine_final_tn', 'combine_fast_tn_final', False)
    wrap('_combine_side_direct_tn', 'combine_direct_side_tn', False)
    wrap('_combine_final_direct_tn', 'combine_direct_final_tn', False)
    wrap('_combine_static', 'combine_generic_full', False)
    wrap('_combine_static_t1', 'combine_fast_t1', False)
    orig_cb = getattr(cls, 'combine_begin', None)
    if orig_cb is not None:
        def cb(self, *args, **kwargs):
            res = orig_cb(self, *args, **kwargs)
            if res is None:
                bump('combine_begin_none')
            else:
                kind = res.get('kind') if isinstance(res, dict) else 'unknown'
                bump('combine_begin_%s' % kind)
                if isinstance(res, dict) and res.get('direct') is True:
                    bump('combine_begin_direct')
            return res
        setattr(cls, 'combine_begin', cb)
    return counters


def counter_delta(before, after):
    keys = set(before) | set(after)
    return {k: int(after.get(k, 0) - before.get(k, 0)) for k in sorted(keys)
            if after.get(k, 0) != before.get(k, 0)}


parser = argparse.ArgumentParser()
parser.add_argument('--arm', required=True, choices=['fast_tn', 'generic', 'base', 'engram', 'old', 'direct'])
parser.add_argument('--cap-policy', choices=['tiered'], default='tiered')
parser.add_argument('--tag', required=True)
parser.add_argument('--out-dir', required=True)
parser.add_argument('--Ns', default='4,8,16,32')
parser.add_argument('--scenarios', default='identical,diverse')
parser.add_argument('--golden-len', type=int, default=17)
parser.add_argument('--prompt-len', type=int, default=8)
parser.add_argument('--top-logprobs', type=int, default=3)
parser.add_argument('--seed-base', type=int, default=2026121500)
parser.add_argument('--ep', type=int, default=8)
parser.add_argument('--batch', type=int, default=2048)
parser.add_argument('--len', type=int, default=32768)
parser.add_argument('--gpu-mem', type=float, default=0.85)
parser.add_argument('--eplb', type=int, default=0)
parser.add_argument('--model-name', default=None)
parser.add_argument('--expect-model-name', default='/home/mch/dev/models/DeepSeek-V4.1-Flash-1214')
parser.add_argument('--expect-hpp-sha256', default='')
parser.add_argument('--expect-t1-sha256', default='')
parser.add_argument('--expect-ub-ep-sha256', default='')
parser.add_argument('--expect-c-so-sha256', default='')
parser.add_argument('--expect-fork', default='')
parser.add_argument('--expect-exp', default='')
parser.add_argument('--expect-pcie-engram-sha256', default='')
parser.add_argument('--expect-gate5-sha256', default='')
parser.add_argument('--expect-deepinfer-c-so-sha256', default='')
parser.add_argument('--prod-di', default='/home/mch/dev/DeepInfer')
parser.add_argument('--expect-c1-marker', choices=['', '1', '0'], default='')
parser.add_argument('--expect-combine-direct', choices=['', '0', '1'], default='')
parser.add_argument('--expect-direct-sha256', default='')
parser.add_argument('--expect-layout-sha256', default='')
parser.add_argument('--expect-scatter-sha256', default='')
args = parser.parse_args()
if args.arm in ('old', 'direct'):
    _want = '1' if args.arm == 'direct' else '0'
    if args.expect_combine_direct and args.expect_combine_direct != _want:
        parser.error('--expect-combine-direct=%r incompatible with arm=%r' % (args.expect_combine_direct, args.arm))
    args.expect_combine_direct = _want
if not args.model_name:
    parser.error('--model-name is required (explicit local DeepSeek-V4.1-Flash-1214 model directory)')
if os.path.basename(args.model_name.rstrip('/')) != 'DeepSeek-V4.1-Flash-1214':
    parser.error('--model-name must be DeepSeek-V4.1-Flash-1214 (got %r)' % args.model_name)
if os.path.basename(str(args.expect_model_name).rstrip('/')) != 'DeepSeek-V4.1-Flash-1214':
    parser.error('--expect-model-name must be DeepSeek-V4.1-Flash-1214 (got %r)' % args.expect_model_name)
EP = args.ep
DP = EP
NS = [int(x) for x in args.Ns.split(',') if x.strip()]
for _N in NS:
    if _N < 2 or _N > 32:
        parser.error('--Ns supports 2..32 tiered fast_tn only (got %r)' % _N)
SCENARIOS = [x for x in args.scenarios.split(',') if x.strip()]
M = args.golden_len
L = args.prompt_len

ENV_KEYS = [
    'UB950_UB_FORK', 'UB950_EP_FAST_TN', 'UB950_EP_FAST', 'UB950_EP_OVERLAP_TN',
    'UB950_EP_CAP_POLICY', 'UB950_EP_CAP_SIGMA', 'UB950_EP_CAP_MARGIN', 'DEEPINFER_ENFORCE_EAGER',
    'DEEPINFER_UB_EP', 'DEEPINFER_PCIE_EP', 'DEEPINFER_USE_NEXTN_DECODE',
    'DEEPINFER_PREFILL_ATTEMPT_INTERVAL', 'DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL',
    'DEEPINFER_ZERO_OVERHEAD_SCHEDULING', 'EP_JIT_CACHE_DIR', 'JIT_CACHE_DIR', 'PYTHONPATH',
    'EXP', 'EXP_ROOT', 'EXP_LABEL', 'GATE5_EXP_PATH', 'PROD_DI',
    'DEEPINFER_PCIE_ENGRAM', 'DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE',
    'DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD', 'DEEPINFER_PCIE_ENGRAM_DEBUG',
    'DEEPINFER_DP_GRAPH_CONSENSUS', 'UB950_EP_OVERFLOW_WATCH', 'UB950_EP_COMBINE_DIRECT',
    'PYTHONDONTWRITEBYTECODE', 'TILELANG_CACHE_DIR', 'DEEPINFER_JIT_CACHE_DIR',
    'DEEPINFER_TORCH_PROFILER_DIR', 'TMPDIR', 'XDG_CACHE_HOME',
]


def build_spec(tok, vocab_size):
    base = (('杭州是浙江省的省会城市，历史悠久，风景秀丽。' * 8))
    pool = [int(x) for x in tok.encode(base, add_special_tokens=False)]
    if len(pool) < 64:
        raise RuntimeError('tokenizer pool too small: %d' % len(pool))
    if max(pool) >= vocab_size:
        raise RuntimeError('pool token id >= vocab_size: %s >= %s' % (max(pool), vocab_size))
    specs = {}
    for scen in SCENARIOS:
        for N in NS:
            prompts, goldens, seeds = [], [], []
            for i in range(N):
                if scen == 'identical':
                    pids = [pool[j % len(pool)] for j in range(L)]
                    gids = [pool[(37 + 11 * i + 5 * j) % len(pool)] for j in range(M)]
                else:
                    pids = [pool[(7 * i + 3 * j) % len(pool)] for j in range(L)]
                    gids = [pool[(37 + 11 * i + 5 * j) % len(pool)] for j in range(M)]
                prompts.append(pids)
                goldens.append(gids)
                seed = (args.seed_base + N * 1000 + SCENARIOS.index(scen) * 100 + i) & 0xFFFFFFFFFFFFFFFF
                seeds.append(seed)
            payload = {'N': N, 'scenario': scen, 'prompts': prompts, 'goldens': goldens, 'seeds': seeds,
                       'golden_len': M, 'prompt_len': L, 'temperature': 1.0, 'top_p': 1.0, 'top_k': -1,
                       'top_logprobs': args.top_logprobs, 'ignore_eos': True}
            specs[(N, scen)] = (payload, hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest())
    top_hash = hashlib.sha256(json.dumps({f'{k[0]}:{k[1]}': v[1] for k, v in specs.items()},
                                          sort_keys=True).encode()).hexdigest()
    return specs, top_hash


def buffers():
    from deep_ep import UBMemEPBuffer
    return [o for o in gc.get_objects() if isinstance(o, UBMemEPBuffer)]


def reset_overflow():
    import torch
    bufs = buffers()
    with torch.inference_mode():
        for buf in bufs:
            buf.check_capacity_overflow(raise_on_overflow=False, reset=True)
        torch.npu.synchronize()
    return len(bufs)


def read_overflow():
    import torch
    bufs = buffers()
    infos = []
    errors = []
    with torch.inference_mode():
        for bi, buf in enumerate(bufs):
            if hasattr(buf, '_watch_overflow') and getattr(buf, '_watch_overflow') is False:
                errors.append('buffer%d watch_overflow is False' % bi)
            if hasattr(buf, '_cap_over') and getattr(buf, '_cap_over') is None:
                errors.append('buffer%d _cap_over is None (overflow not monitored)' % bi)
            try:
                rep = buf.capacity_report() if hasattr(buf, 'capacity_report') else None
                if isinstance(rep, dict):
                    if rep.get('watch_overflow') is False:
                        errors.append('buffer%d capacity_report watch_overflow False' % bi)
                    if int(rep.get('capA', 0) or 0) <= 0 or int(rep.get('capB', 0) or 0) <= 0:
                        errors.append('buffer%d capacity_report capA/capB unset: %r/%r' % (
                            bi, rep.get('capA'), rep.get('capB')))
                elif hasattr(buf, 'capacity_report'):
                    errors.append('buffer%d capacity_report not dict' % bi)
            except Exception as exc:
                errors.append('buffer%d capacity_report error: %r' % (bi, exc))
            try:
                info = buf.check_capacity_overflow(raise_on_overflow=False, reset=False)
            except Exception as exc:
                errors.append('buffer%d check_capacity_overflow error: %r' % (bi, exc))
                info = None
            infos.append(info if isinstance(info, dict) else {'raw': repr(info)})
        torch.npu.synchronize()
    out = validate_overflow_payload(infos, errors, len(bufs), args.arm)
    out['buffers'] = infos
    return out


def read_cache_and_buffers(N, K):
    bufs = buffers()
    caches = []
    per_buffer = []
    report = {'n_buffers': len(bufs)}
    for buf in bufs[:1]:
        for k in ('_cap_policy', '_cap_sigma', '_cap_margin', '_capA', '_capB', 'hidden',
                  'num_max_tokens_per_rank', 'num_topk', 'use_fp8_dispatch'):
            if hasattr(buf, k):
                report[k] = getattr(buf, k)
        try:
            cr = buf.capacity_report() if hasattr(buf, 'capacity_report') else None
            if isinstance(cr, dict):
                report['cap_policy'] = cr.get('cap_policy')
                report['cap_tiers'] = cr.get('cap_tiers')
                report['capacity_report_ok'] = True
            else:
                report['capacity_report_ok'] = False
        except Exception as exc:
            report['capacity_report_ok'] = False
            report['capacity_report_error'] = repr(exc)
    for bi, buf in enumerate(bufs):
        entries = []
        for key, c in (getattr(buf, '_static_cache', {}) or {}).items():
            if c.get('T') == N and c.get('K') == K:
                entry = {'key': str(key), 'T': c.get('T'), 'K': c.get('K'),
                         'C': c.get('C'), 'm_recv': c.get('m_recv'),
                         'cap_tier': c.get('cap_tier'), 'cap_sigma': c.get('cap_sigma'),
                         'cap_margin': c.get('cap_margin'),
                         'fast_tn': bool(c.get('fast_tn')), 'fast_t1': bool(c.get('fast_t1')),
                         'direct_ready': bool(c.get('direct_ready')),
                         'direct_guard_reason': str(c.get('direct_guard_reason', '') or '')}
                caches.append(entry)
                entries.append(entry)
        per_buffer.append({'index': bi, 'entries': entries})
    return caches, report, per_buffer


def main(dp_size, dp_rank):
    try:
        import torch
        from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
        model_name = args.model_name
        model_fingerprint = collect_model_fingerprint(model_name)
        model_expect_ok = (_model_matches(model_name, args.expect_model_name)
                           and model_fingerprint.get('model_dir_exists') is True
                           and bool(model_fingerprint.get('config_sha256')))
        started_at = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        os.environ.setdefault('DEEPINFER_PREFILL_ATTEMPT_INTERVAL', '1')
        os.environ.setdefault('DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL', '1')
        os.environ.setdefault('DEEPINFER_USE_NEXTN_DECODE', '0')
        os.environ.setdefault('DEEPINFER_LOGGING_INTERVAL_STEP', '1000000')
        os.environ.setdefault('DEEPINFER_ZERO_OVERHEAD_SCHEDULING', '1')
        cap_policy_env = (os.environ.get('UB950_EP_CAP_POLICY') or '').strip().lower()
        cap_sigma_env = os.environ.get('UB950_EP_CAP_SIGMA')
        cap_margin_env = os.environ.get('UB950_EP_CAP_MARGIN')
        fast_env = os.environ.get('UB950_EP_FAST_TN', '1').lower() not in ('0', 'false', 'no', 'off')
        env_snapshot = {k: os.environ.get(k) for k in ENV_KEYS}
        graph_ok = (os.environ.get('DEEPINFER_ENFORCE_EAGER', '').lower() in ('0', 'false', 'no', 'off'))
        fast_flag_ok = not _env_off('UB950_EP_FAST')
        overlap_ok = not _env_off('UB950_EP_OVERLAP_TN')
        arm_fast = arm_uses_fast_tn(args.arm)
        final_identity = bool(args.arm in ('base', 'engram', 'old', 'direct') or args.expect_exp
                              or args.expect_pcie_engram_sha256 or args.expect_gate5_sha256)
        want_direct = '1' if args.arm == 'direct' else '0'
        env_ok = ((fast_env is True if arm_fast else fast_env is False)
                  and env_snapshot.get('DEEPINFER_UB_EP') == '1'
                  and env_snapshot.get('DEEPINFER_PCIE_EP') == '0'
                  and args.cap_policy == CAP_POLICY and cap_policy_env == CAP_POLICY
                  and cap_sigma_env is None and cap_margin_env is None
                  and graph_ok and fast_flag_ok and overlap_ok)
        if args.arm in ('old', 'direct'):
            env_ok = env_ok and (str(env_snapshot.get('UB950_EP_COMBINE_DIRECT')) == want_direct)
            if args.expect_combine_direct:
                env_ok = env_ok and (args.expect_combine_direct == want_direct)
        if final_identity:
            g5_env_ok = bool(os.environ.get('GATE5_EXP_PATH'))
            if args.expect_exp:
                g5_env_ok = g5_env_ok and (
                    os.path.realpath(os.environ.get('GATE5_EXP_PATH', '')) ==
                    os.path.realpath(os.path.join(args.expect_exp, 'examples', 'experiments_pcie_metrics_gate5.py')))
            env_ok = env_ok and (
                os.environ.get('DEEPINFER_PCIE_ENGRAM') == '1'
                and os.environ.get('DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE') == '1'
                and (os.environ.get('DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD') or '').lower() not in ('1', 'true')
                and not os.environ.get('DEEPINFER_PCIE_ENGRAM_DEBUG')
                and (os.environ.get('DEEPINFER_DP_GRAPH_CONSENSUS') or '').lower() not in ('0', 'false', 'no', 'off')
                and os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'
                and not _env_off('UB950_EP_OVERFLOW_WATCH')
                and bool(os.environ.get('EXP'))
                and (not args.expect_exp or
                     os.path.realpath(os.environ.get('EXP', '')) == os.path.realpath(args.expect_exp))
                and g5_env_ok)
        setup_common_env(model_name=model_name, sampler_force_topk=0,
                         set_override_experts=True, enable_eplb=bool(args.eplb))
        import deep_ep
        provenance = collect_provenance(deep_ep)
        deepinfer_provenance = collect_deepinfer_provenance(args.prod_di)
        deepinfer_prov_ok = (
            deepinfer_provenance.get('deepinfer_under_exp') is True
            and deepinfer_provenance.get('pcie_engram_under_exp') is True
            and deepinfer_provenance.get('gate5_under_exp') is True
            and deepinfer_provenance.get('config_under_exp') is True
            and deepinfer_provenance.get('launch_under_exp') is True
            and deepinfer_provenance.get('deepinfer_c_so_under_exp') is True
            and deepinfer_provenance.get('pythonpath_no_prod') is True
            and deepinfer_provenance.get('sys_path_has_prod') is False)
        if args.expect_exp:
            deepinfer_prov_ok = deepinfer_prov_ok and bool(deepinfer_provenance.get('exp')) and (
                os.path.realpath(deepinfer_provenance['exp']) == os.path.realpath(args.expect_exp))
        if args.expect_pcie_engram_sha256:
            deepinfer_prov_ok = deepinfer_prov_ok and (
                str(deepinfer_provenance.get('pcie_engram_sha256', '')).lower() ==
                args.expect_pcie_engram_sha256.lower())
        if args.expect_gate5_sha256:
            deepinfer_prov_ok = deepinfer_prov_ok and (
                str(deepinfer_provenance.get('gate5_sha256', '')).lower() ==
                args.expect_gate5_sha256.lower())
        if args.expect_deepinfer_c_so_sha256:
            deepinfer_prov_ok = deepinfer_prov_ok and (
                str(deepinfer_provenance.get('deepinfer_c_so_sha256', '')).lower() ==
                args.expect_deepinfer_c_so_sha256.lower())
        provenance_ok = (provenance.get('fork_ok') is True
                         and provenance.get('hpp_fork_ok') is True
                         and provenance.get('t1_fork_ok') is True
                         and provenance.get('ub_ep_fork_ok') is True
                         and provenance.get('c_so_fork_ok') is True
                         and provenance.get('ub_ep_has_tier2_table') is True
                         and provenance.get('ub_ep_has_cap_policy_env') is True
                         and provenance.get('ub_ep_has_guard_720') is True
                         and provenance.get('hpp_has_kmaxrecv_720') is True
                         and provenance.get('hpp_has_outpack_constexpr') is True
                         and provenance.get('hpp_has_outpack_array') is True
                         and provenance.get('hpp_has_c1_marker') is True
                         and provenance.get('hpp_has_c1_scratch_asserts') is True
                         and int(provenance.get('hpp_static_assert_count') or 0) >= 11)
        if args.expect_fork:
            provenance_ok = provenance_ok and bool(provenance.get('fork_env')) and (
                os.path.realpath(provenance['fork_env']) == os.path.realpath(args.expect_fork))
        if args.expect_hpp_sha256:
            provenance_ok = provenance_ok and (
                provenance.get('hpp_sha256', '').lower() == args.expect_hpp_sha256.lower())
        if args.expect_t1_sha256:
            provenance_ok = provenance_ok and (
                provenance.get('t1_sha256', '').lower() == args.expect_t1_sha256.lower())
            provenance_ok = provenance_ok and (provenance.get('t1_has_p1b_gather_skip') is True)
        if args.expect_ub_ep_sha256:
            provenance_ok = provenance_ok and (
                provenance.get('ub_ep_sha256', '').lower() == args.expect_ub_ep_sha256.lower())
        if args.expect_c_so_sha256:
            provenance_ok = provenance_ok and (
                provenance.get('c_so_sha256', '').lower() == args.expect_c_so_sha256.lower())
        if args.expect_c1_marker:
            want_marker = (args.expect_c1_marker == '1')
            provenance_ok = provenance_ok and (provenance.get('hpp_has_c1_marker') is want_marker)
        if args.arm in ('old', 'direct'):
            if args.arm == 'direct':
                provenance_ok = provenance_ok and (
                    provenance.get('ub_ep_has_combine_direct_env') is True
                    and provenance.get('ub_ep_has_direct_error_tensors') is True
                    and provenance.get('direct_fork_ok') is True
                    and provenance.get('layout_fork_ok') is True
                    and provenance.get('scatter_fork_ok') is True
                    and provenance.get('direct_has_error_scan') is True
                    and provenance.get('direct_has_combine_direct') is True
                    and provenance.get('direct_has_relay_reduce') is True
                    and provenance.get('direct_has_combine_final_direct') is True
                    and provenance.get('scatter_has_signal_auto') is True)
                if args.expect_direct_sha256:
                    provenance_ok = provenance_ok and (str(provenance.get('direct_sha256', '')).lower() == args.expect_direct_sha256.lower())
                if args.expect_layout_sha256:
                    provenance_ok = provenance_ok and (str(provenance.get('layout_sha256', '')).lower() == args.expect_layout_sha256.lower())
                if args.expect_scatter_sha256:
                    provenance_ok = provenance_ok and (str(provenance.get('scatter_sha256', '')).lower() == args.expect_scatter_sha256.lower())
            else:
                provenance_ok = provenance_ok and (provenance.get('ub_ep_has_combine_direct_env') is not True)
        if final_identity:
            provenance_ok = provenance_ok and deepinfer_prov_ok
        from deep_ep import UBMemEPBuffer
        counters = install_probes(UBMemEPBuffer)
        llm = create_llm(
            model_name, dp_rank, ep_size=EP, cp_size=1,
            env={'DEEPINFER_LOGGING_INTERVAL_STEP': '1000000'},
            data_parallel_size=dp_size, max_num_batched_tokens=args.batch,
            max_model_len=args.len, max_num_seqs=max(NS), gpu_memory_utilization=args.gpu_mem,
            lookahead_tokens=0,
        )
        # Snapshot probes right after graph capture (inside create_llm) so path evidence
        # is taken from capture-time Python dispatch, not from CUDAGraph replay.
        capture_counts = dict(counters)
        env_after_create = {k: os.environ.get(k) for k in ENV_KEYS}
        env_changed = []
        for ek in ('UB950_EP_FAST_TN', 'UB950_EP_FAST', 'UB950_EP_OVERLAP_TN',
                   'UB950_EP_CAP_POLICY', 'UB950_EP_CAP_SIGMA', 'UB950_EP_CAP_MARGIN', 'DEEPINFER_ENFORCE_EAGER',
                   'DEEPINFER_UB_EP', 'DEEPINFER_PCIE_EP', 'UB950_UB_FORK', 'EP_JIT_CACHE_DIR',
                   'EXP', 'GATE5_EXP_PATH', 'UB950_EP_COMBINE_DIRECT'):
            before_v = env_snapshot.get(ek)
            after_v = env_after_create.get(ek)
            if ek == 'EP_JIT_CACHE_DIR' and before_v and after_v and after_v.startswith(before_v + ':'):
                # DeepEP warmup appends per-run cache subdirs to EP_JIT_CACHE_DIR; all remain under the arm cache.
                continue
            if after_v != before_v:
                env_changed.append(ek)
        if env_changed:
            env_ok = False
        from deepinfer.sampling_params import SamplingParams
        eng = llm.llm_engine
        tok = eng.tokenizer
        try:
            vocab_size = int(eng.model_config.get_vocab_size())
        except Exception:
            vocab_size = int(len(tok))
        specs, spec_hash = build_spec(tok, vocab_size)
        failures = []

        def add_fail(msg):
            failures.append(str(msg))
            print('PARITY_FAIL ' + str(msg), flush=True)

        if not env_ok:
            add_fail('env_ok false arm=%s fast_env=%s cap_policy=%r cap_sigma_env=%r cap_margin_env=%r graph_ok=%s fast_flag_ok=%s overlap_ok=%s env_changed=%s env=%s env_after=%s' % (
                args.arm, fast_env, cap_policy_env, cap_sigma_env, cap_margin_env,
                graph_ok, fast_flag_ok, overlap_ok, env_changed, env_snapshot, env_after_create))
        if not provenance_ok:
            add_fail('provenance_ok false expect_hpp=%s expect_ub_ep=%s expect_c_so=%s expect_fork=%s expect_marker=%s expect_exp=%s expect_pcie_engram=%s expect_gate5=%s expect_di_cso=%s deepinfer_prov_ok=%s provenance=%s deepinfer_provenance=%s' % (
                args.expect_hpp_sha256, args.expect_ub_ep_sha256, args.expect_c_so_sha256,
                args.expect_fork, args.expect_c1_marker, args.expect_exp, args.expect_pcie_engram_sha256,
                args.expect_gate5_sha256, args.expect_deepinfer_c_so_sha256, deepinfer_prov_ok,
                provenance, deepinfer_provenance))
        if not model_expect_ok:
            add_fail('model_expect_ok false model=%r expected=%r' % (
                model_name, args.expect_model_name))

        results = []
        t_all = time.perf_counter()
        for scen in SCENARIOS:
            for N in NS:
                payload, shash = specs[(N, scen)]
                prompts = payload['prompts']
                goldens = payload['goldens']
                seeds = payload['seeds']
                exp = expected_capacity(N)
                C_exp, m_exp = exp['C'], exp['m_recv']
                sps = []
                for i in range(N):
                    sps.append(SamplingParams(
                        temperature=1.0, top_p=1.0, top_k=-1, ignore_eos=True,
                        max_tokens=M, top_logprobs=args.top_logprobs,
                        golden_token_ids=list(goldens[i]), seq_seed=int(seeds[i]),
                    ))
                # warmup exact N shape (1 extra decode token), then reset overflow counters
                warm_sps = [SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, ignore_eos=True,
                                           max_tokens=2, top_logprobs=0, seq_seed=int(seeds[i]))
                            for i in range(N)]
                llm.generate(prompt_token_ids=prompts, sampling_params=warm_sps,
                             multi_modal_data=None, use_tqdm=False)
                torch.npu.synchronize()
                nb = reset_overflow()
                before = dict(counters)
                t0 = time.perf_counter()
                outputs = llm.generate(prompt_token_ids=prompts, sampling_params=sps,
                                       multi_modal_data=None, use_tqdm=False)
                wall = time.perf_counter() - t0
                torch.npu.synchronize()
                delta = counter_delta(before, counters)
                ovf = read_overflow()
                cc_raw = read_cache_channels_merged()
                channels_ok, channels_summary, channels_errors = relch.validate_channels(args.arm, cc_raw)
                caches, buf_report, cache_per_buffer = read_cache_and_buffers(N, 6)
                bufs_now = buffers()
                capture_path_ok, capture_evidence = classify_capture_path(N, args.arm, capture_counts)
                timed_delta_ok = classify_timed_delta(N, args.arm, delta)
                path_ok = bool(capture_path_ok and timed_delta_ok)
                cache_geometry_ok, cache_buffer_detail = check_cache_geometry(
                    cache_per_buffer, exp, args.arm)
                buf_report['cache_buffers'] = cache_buffer_detail
                buf_report['last'] = [
                    {'last_n': int(getattr(b, 'last_n', -1)),
                     'last_capacity': int(getattr(b, 'last_capacity', -1)),
                     'last_m_recv': int(getattr(b, 'last_m_recv', -1)),
                     'last_m_pad_max': int(getattr(b, 'last_m_pad_max', -1))}
                    for b in bufs_now[:4]]
                samples = []
                golden_ok = True
                length_ok = True
                finite_ok = True
                topk_ok = True
                logprob_sane_ok = True
                for i, out in enumerate(outputs):
                    ids, lps, tids, tlps = [], [], [], []
                    for x in out:
                        ids.append(int(x.token_id))
                        lps.append(float(x.token_logprobs) if x.token_logprobs is not None else None)
                        tids.append(_to_int_list(x.top_token_ids))
                        tlps.append(_to_float_list(x.top_logprobs))
                    gold_i = list(goldens[i]) if i < len(goldens) else []
                    q = validate_sample_quality(M, args.top_logprobs, ids, gold_i, lps, tids, tlps)
                    golden_ok = golden_ok and q['golden_ok']
                    length_ok = length_ok and q['length_ok']
                    finite_ok = finite_ok and q['finite_ok']
                    topk_ok = topk_ok and q['topk_ok']
                    logprob_sane_ok = logprob_sane_ok and q['logprob_sane_ok']
                    samples.append({'i': i, 'ids': ids, 'lps': lps, 'top_ids': tids, 'top_lps': tlps})
                if len(outputs) != N:
                    length_ok = False
                cache_ok = (cache_geometry_ok and len(caches) > 0
                            and buf_report.get('capacity_report_ok') is True
                            and buf_report.get('cap_policy') == CAP_POLICY
                            and buf_report.get('cap_tiers') == EXPECTED_CAP_TIERS
                            and buf_report.get('_cap_policy') == CAP_POLICY
                            and int(buf_report.get('num_max_tokens_per_rank', -1)) == 2048
                            and bool(buf_report.get('use_fp8_dispatch')) is True)
                # Graph-safe replacement for v2 last_ok: every discovered buffer must carry
                # a T=N,K=6 static cache with expected C/m_recv geometry (fast_tn flag for
                # the fast_tn arm). Do not read replay-residual last_m_recv/last_capacity.
                last_ok = bool(cache_geometry_ok and buf_report.get('n_buffers', 0) > 0)
                if arm_is_direct(args.arm):
                    overflow_ok = (ovf.get('n_buffers', 0) > 0 and ovf.get('errors') == []
                                   and ovf.get('capacity') == 0 and ovf.get('pad') == 0
                                   and ovf.get('bad_meta') == 0 and ovf.get('bad_combine') == 0
                                   and ovf.get('bad_wait') == 0)
                else:
                    overflow_ok = (ovf.get('n_buffers', 0) > 0 and ovf.get('errors') == []
                                   and ovf.get('capacity') == 0 and ovf.get('pad') == 0
                                   and ovf.get('bad_meta') == 0
                                   and ovf.get('bad_combine') in (None, 0)
                                   and ovf.get('bad_wait') in (None, 0))
                checks = {'golden_ok': golden_ok, 'length_ok': length_ok, 'finite_ok': finite_ok,
                          'overflow_ok': overflow_ok, 'path_ok': path_ok, 'cache_ok': cache_ok,
                          'env_ok': env_ok, 'provenance_ok': provenance_ok, 'last_ok': last_ok,
                          'capture_path_ok': capture_path_ok, 'topk_ok': topk_ok,
                          'logprob_sane_ok': logprob_sane_ok, 'channels_ok': bool(channels_ok)}
                row = {'N': N, 'scenario': scen, 'wall_s': round(wall, 6), 'spec_hash': shash,
                       'spec': payload, 'samples': samples, 'cache': caches,
                       'capture_evidence': capture_evidence,
                       'buffer_report': buf_report, 'path_counts': delta, 'overflow': ovf,
                       'channels': {'ok': bool(channels_ok), 'summary': channels_summary,
                                    'errors': channels_errors, 'caches': cc_raw.get('caches') or []},
                       'expected': exp,
                       'checks': checks}
                results.append(row)
                if not all(checks.values()):
                    add_fail('checks N=%d scenario=%s %s cache=%s overflow=%s channels=%s capture_evidence=%s path=%s' % (
                        N, scen, checks, caches, ovf, channels_errors, capture_evidence, delta))
                print('PARITY_RANK tag=%s arm=%s rank=%d N=%d scenario=%s wall_s=%.3f policy=%s tier=%s sigma=%s margin=%s C=%d m_recv=%d '
                      'golden_ok=%s finite_ok=%s topk_ok=%s logprob_sane_ok=%s path_ok=%s capture_path_ok=%s '
                      'cache_ok=%s overflow_ok=%s provenance_ok=%s last_ok=%s hpp_sha=%s '
                      'capture_fast_tn_T%d=%d capture_generic_T%d=%d timed_fast_tn_T%d=%d timed_generic_T%d=%d overflow=%s' % (
                          args.tag, args.arm, dp_rank, N, scen, wall, CAP_POLICY, exp['tier'], exp['sigma'], exp['margin'], C_exp, m_exp,
                          golden_ok, finite_ok, topk_ok, logprob_sane_ok, path_ok, capture_path_ok,
                          cache_ok, overflow_ok, provenance_ok, last_ok, provenance.get('hpp_sha256', '')[:12],
                          N, capture_evidence['counts'].get('dispatch_fast_tn_T%d' % N, 0),
                          N, capture_evidence['counts'].get('dispatch_generic_T%d' % N, 0),
                          N, delta.get('dispatch_fast_tn_T%d' % N, 0),
                          N, delta.get('dispatch_generic_T%d' % N, 0),
                          json.dumps(ovf, sort_keys=True)), flush=True)
        wall_all = time.perf_counter() - t_all
        worker_ok = not failures
        finished_at = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        payload = {
            'schema': 'real_model_tn_parity_w1_relative_v1', 'tag': args.tag, 'arm': args.arm,
            'adapter': 'p1b_old_vs_visfix2_direct',
            'arm_path': ('fast_tn_direct' if arm_is_direct(args.arm) else ('fast_tn_old' if arm_fast else 'generic')),
            'combine_direct_env': os.environ.get('UB950_EP_COMBINE_DIRECT'),
            'cap_policy': args.cap_policy,
            'rank': dp_rank, 'ranks': dp_size, 'model': model_name,
            'model_expect_name': args.expect_model_name,
            'model_expect_ok': model_expect_ok,
            'model_fingerprint': model_fingerprint,
            'pid': os.getpid(), 'started_at': started_at, 'finished_at': finished_at,
            'fork': os.environ.get('UB950_UB_FORK', ''),
            'deep_ep_file': os.path.abspath(deep_ep.__file__) if getattr(deep_ep, '__file__', None) else None,
            'provenance': provenance,
            'exp': deepinfer_provenance.get('exp') or os.environ.get('EXP', ''),
            'deepinfer_provenance': deepinfer_provenance,
            'expect': {'hpp_sha256': args.expect_hpp_sha256, 't1_sha256': args.expect_t1_sha256,
                       'ub_ep_sha256': args.expect_ub_ep_sha256,
                       'c_so_sha256': args.expect_c_so_sha256,
                       'fork': args.expect_fork, 'c1_marker': args.expect_c1_marker,
                       'cap_policy': args.cap_policy,
                       'exp': args.expect_exp,
                       'pcie_engram_sha256': args.expect_pcie_engram_sha256,
                       'gate5_sha256': args.expect_gate5_sha256,
                       'deepinfer_c_so_sha256': args.expect_deepinfer_c_so_sha256,
                       'combine_direct': args.expect_combine_direct,
                       'direct_sha256': args.expect_direct_sha256,
                       'layout_sha256': args.expect_layout_sha256,
                       'scatter_sha256': args.expect_scatter_sha256,
                       'prod_di': args.prod_di},
            'env': env_snapshot,
            'env_after_create': env_after_create,
            'capture_counts': capture_counts,
            'config': {'Ns': NS, 'scenarios': SCENARIOS, 'golden_len': M, 'prompt_len': L,
                       'top_logprobs': args.top_logprobs, 'seed_base': args.seed_base,
                       'batch': args.batch, 'len': args.len, 'max_seqs': max(NS),
                       'gpu_mem': args.gpu_mem, 'eplb': args.eplb, 'ep': EP,
                       'sampler_force_topk': 0},
            'spec_hash': spec_hash, 'results': results,
            'failures': failures, 'ok': worker_ok, 'wall_s': round(wall_all, 3),
        }
        os.makedirs(args.out_dir, exist_ok=True)
        path = os.path.join(args.out_dir, '%s_rank%d.json' % (args.tag, dp_rank))
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        print('PARITY_JSON tag=%s arm=%s rank=%d path=%s ok=%s failures=%d wall_s=%.3f' % (
            args.tag, args.arm, dp_rank, path, worker_ok, len(failures), wall_all), flush=True)
        llm.close()
        if failures:
            raise AssertionError('parity worker checks failed: %s' % '; '.join(failures[:10]))
    except Exception:
        traceback.print_exc()
        raise


if __name__ == '__main__':
    from _launch import launch_dp
    launch_dp(main, DP)
