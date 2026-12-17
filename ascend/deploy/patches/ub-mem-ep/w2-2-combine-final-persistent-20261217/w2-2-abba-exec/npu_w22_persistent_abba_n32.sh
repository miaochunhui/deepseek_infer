#!/bin/bash
# W2-2 combine_final persistent N=32 gate5 four-arm ABBA window script (task w2-2-abba-exec).
# Reuses the mature w1-visfix2-abba-sync window structure (lock/preflight/4 independent caches/gate5/decider/restore).
# A = DeepEP-direct-visfix2-persistent fork ($ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent)
#     + isolated DeepInfer exp-engram + UB950_EP_COMBINE_DIRECT=1 + UB950_EP_COMB_FINAL_PERSISTENT=0 (baseline direct).
# B = the SAME fork + the SAME isolated DeepInfer + UB950_EP_COMBINE_DIRECT=1 + UB950_EP_COMB_FINAL_PERSISTENT=1
#     (W2-2 token-persistent/metadata-preloaded combine_final candidate).
# Only UB950_EP_COMB_FINAL_PERSISTENT differs between A and B; both arms use the same fork/_C/header and engram DeepInfer.
# Prerequisite evidence: W22 device parity/microbench window w22parity-20261217-1950 PASS
#     (W22_DEVICE_PARITY_WINDOW verdict=PASS, 53/53 outputs byte-identical, persistent_layer_us=13.312 <= 45us gate);
#     preflight sha-pins window.log/compare.json/fork_identity.txt and requires the PASS verdict lines.
# gate5 --seqs 32 --max-seqs 32; arms A1 -> B1 -> B2 -> A2; four independent per-arm writable JIT caches,
# each copied from one immutable warm snapshot pinned by manifest; EP_JIT_CACHE_DIR and JIT_CACHE_DIR both pinned to
# the arm cache (DJ_JIT_CACHE_DIR unset), never production ~/.dj / ~/.tilelang; no shared writable cache.
# Internal window.lock, preflight pins (single fork incl. new header, engram, gate5, iso scripts, warm seed, parity
# evidence), CAP 8/8 + decode shape [16,16,16] + JSON checks, direct+persistent kernel-cache evidence,
# decision.json (N=32 pre-registered criteria, no 2x-drift extra term), sha256sums, restore/postcheck gate.
# Failure windows are preserved (no overwrite, no retry).
# Artifact only: execute on the NPU host in an exclusive window; SELFTEST=1 and PREFLIGHT_ONLY=1 are host-safe.
# Exit codes: 0 PASS (BENEFIT + all gates), 1 arm/cache/verify/JSON/sha failure (service restored),
# 2 fatal/setup, 3 preflight failed or aborted after stop (service restored if stopped), 4 window.lock held,
# 5 valid window but decision != BENEFIT, 98 restore failed.
set -uo pipefail

WIN_ID=${WIN_ID:-$(date +%Y%m%d-%H%M%S)}
ROOT=${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}
W22_ABBA_WORK_ROOT=${W22_ABBA_WORK_ROOT:-$ROOT/w2-2-abba-exec}
OUT_ROOT=${OUT_ROOT:-$W22_ABBA_WORK_ROOT/out}
OUT=${OUT:-$OUT_ROOT/$WIN_ID}
LOCK=${LOCK:-$ROOT/window.lock}
PROD_DI=${PROD_DI:-/home/mch/dev/DeepInfer}
FORK=${FORK:-$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent}
MODEL=${MODEL:-/home/mch/dev/models/DeepSeek-V4.1-Flash-1214}
ISO_ROOT=${ISO_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/p2-engram-impl/isolation}
EXP_ENGRAM=${EXP_ENGRAM:-$ISO_ROOT/DeepInfer-exp-engram}
META_ENGRAM=${META_ENGRAM:-$ISO_ROOT/meta-engram}
ISO_SCRIPTS=${ISO_SCRIPTS:-/home/mch/dev/bench-noub/perf-curve-20261215/p2-engram-impl/iso-scripts}
WARM_SEED_SRC=${WARM_SEED_SRC:-$ROOT/engram_abba/engram-20261216-232120/shared-cache/deepinfer}
WARM_SEED_FILES=896
EXPECT_WARM_SEED_MANIFEST=d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf
EXPECT_ENV_EXP_SHA=49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1
EXPECT_VERIFY_SHA=28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139
TEST_TIMEOUT=${TEST_TIMEOUT:-1800}
LOAD_MAX=${LOAD_MAX:-32}
LOAD_WAIT_MAX=${LOAD_WAIT_MAX:-60}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}
SELFTEST=${SELFTEST:-0}
PORT_A1=${PORT_A1:-30391}
PORT_B1=${PORT_B1:-30392}
PORT_B2=${PORT_B2:-30393}
PORT_A2=${PORT_A2:-30394}

# Frozen identities (do not silently drift):
#   A1/A2 = DeepEP-direct-visfix2-persistent fork + isolated engram DeepInfer,
#           UB950_EP_COMBINE_DIRECT=1, UB950_EP_COMB_FINAL_PERSISTENT=0 (baseline direct combine_final kernel).
#   B1/B2 = the SAME fork + the SAME isolated engram DeepInfer,
#           UB950_EP_COMBINE_DIRECT=1, UB950_EP_COMB_FINAL_PERSISTENT=1 (persistent candidate kernel).
#   Only UB950_EP_COMB_FINAL_PERSISTENT differs between A and B.
EXPECT_GATE5=28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe
EXPECT_ENGRAM_PENG=f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858
EXPECT_PROD_PENG=1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261
EXPECT_DI_C_SO=3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697
EXPECT_FORK_PY=e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf
EXPECT_FORK_TN=d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929
EXPECT_FORK_T1=0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
EXPECT_FORK_PROBE=8b0482bdd6b5bf3a712df3b905c692610f71835deee1341d0ffa3f2fe62b48ab
EXPECT_FORK_C_SO=f4d90952e2856ed96355acebcbf014bfc37918b6fd1c01fd39718a737c822e07
EXPECT_FORK_DIRECT=0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2
EXPECT_FORK_LAYOUT=6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b
EXPECT_FORK_SCATTER=e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0
EXPECT_FORK_HEADER=b035a77607ad9d6961e9dfd57ad5a74c8d503464ab91f1a7961ea35668bd5389
# W2-2 device parity/microbench window evidence (PASS, 2026-12-17 19:47-19:49 +08):
PARITY_WIN_ID=${PARITY_WIN_ID:-w22parity-20261217-1950}
PARITY_WINDOW_DIR=${PARITY_WINDOW_DIR:-$ROOT/p2_w2_2_device_parity/$PARITY_WIN_ID}
PARITY_WINDOW_LOG=${PARITY_WINDOW_LOG:-$PARITY_WINDOW_DIR/window.log}
PARITY_COMPARE_JSON=${PARITY_COMPARE_JSON:-$PARITY_WINDOW_DIR/compare.json}
PARITY_FORK_IDENTITY=${PARITY_FORK_IDENTITY:-$PARITY_WINDOW_DIR/fork_identity.txt}
EXPECT_PARITY_WINDOW_LOG=bba01099d60b029792cd2ed678fbcdab0815cc1ec4dec1af0521c8523cd21dfb
EXPECT_PARITY_COMPARE_JSON=ea225bc02bea47feda177d72781445f4d3e83307be8b1cb45dec4fa4144aec2f
EXPECT_PARITY_FORK_IDENTITY=c41a315eb70941a9ee89171afcd6e7bf2875a7f63814cb7672886b97003ee53b
DIRECT_FLAG=1
PERSIST_FLAG_A=0
PERSIST_FLAG_B=1

FORK_PY=$FORK/deep_ep/buffers/ub_ep.py
FORK_TN=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp
FORK_T1=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp
FORK_C_SO=$FORK/deep_ep/_C.cpython-312-x86_64-linux-gnu.so
FORK_PROBE=$FORK/csrc/ub_ep_probe.hpp
FORK_DIRECT=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp
FORK_LAYOUT=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp
FORK_SCATTER=$FORK/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp
FORK_HEADER=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp
ENGRAM_PENG=$EXP_ENGRAM/deepinfer/pcie_engram.py
ENGRAM_GATE5=$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py
ENGRAM_DI_SO=$EXP_ENGRAM/build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so
PROD_PENG=$PROD_DI/deepinfer/pcie_engram.py
ENV_EXP_SH=$ISO_SCRIPTS/env_exp.sh
VERIFY_ISO_PY=$ISO_SCRIPTS/verify_isolation.py
STRAY_PAT='experiments_pcie_metrics|experiments_pcie_engram_parity|compact_parity_runner|real_model_tn_parity|launch_dp|ub_tn_smoke|ub_m2|ub_m4|collect_routing_hist'

ENV_VARS=(
  PYTHONPATH UB950_UB_FORK
  DEEPINFER_PCIE_FALLBACK DEEPINFER_PCIE_ENGRAM DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE
  DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK
  DEEPINFER_PCIE_EP DEEPINFER_PCIE_EP_STATIC DEEPINFER_UB_EP DEEPINFER_ENFORCE_EAGER
  DEEPINFER_DISABLE_SYNC_GUARD DEEPINFER_USE_NEXTN_DECODE DEEPINFER_INDEX_ATTN_MEMORY_LIMIT
  DEEPINFER_ZERO_OVERHEAD_SCHEDULING DEEPINFER_PREFILL_ATTEMPT_INTERVAL
  DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL DEEPINFER_LOGGING_INTERVAL_STEP
  DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_CAP_GATE_REQUIRE_FAST_TN
  DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG
  DEEPINFER_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR
  UB950_EP_CAP_POLICY UB950_EP_FAST UB950_EP_FAST_TN UB950_EP_OVERFLOW_WATCH UB950_EP_COMBINE_DIRECT UB950_EP_COMB_FINAL_PERSISTENT
  UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN
  JIT_CACHE_DIR DJ_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR
  TMPDIR XDG_CACHE_HOME HOME WORLD_SIZE RANK MASTER_ADDR MASTER_PORT
  ASCEND_GLOBAL_LOG_LEVEL ASCEND_RT_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE
  EXP_ROOT EXP_LABEL EXP FORK OUT GATE5_EXP_PATH ENV_EXP_NO_MKDIR
)

emit_decider() {
  local dst=$1
  cat > "$dst" <<'PY_DECIDER'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2-2 combine_final persistent N=32 gate5 ABBA decider (generated by npu_w22_persistent_abba_n32.sh).

Window: A1/A2 and B1/B2 use the SAME DeepEP-direct-visfix2-persistent fork
($ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent) and the SAME isolated
DeepInfer exp-engram, with UB950_EP_COMBINE_DIRECT=1 on both. The ONLY arm
difference is UB950_EP_COMB_FINAL_PERSISTENT: 0 on A (baseline direct
combine_final kernel), 1 on B (persistent candidate kernel). Four arms
A1 -> B1 -> B2 -> A2; gate5 --seqs 32; each arm has its own writable JIT cache
copied from one immutable warm snapshot (pinned manifest).
Pre-registered N=32 criteria: driftA/B <= 0.5%, savings_ms >= max(0.5ms, 1%*A_mean),
savings_pct >= 1.0%, pair1/pair2 both positive; no 2x-drift extra condition.
Prerequisite: W22 device parity/microbench window w22parity-20261217-1950 PASS
(pinned by preflight; 53/53 outputs byte-identical, persistent_layer_us=13.312).

Modes:
  --window-dir DIR [--out-json FILE] [--win-id ID]
      Full read-only validation of the window artifacts + candidate decision.json.
  --check-arm ARM --window-dir DIR
      Validate one arm (env/isolation/manifests/JSON/log) right after the arm.
  --selftest
      Host-only fixture self-test; no NPU/systemctl/ssh calls.

Exit codes (full decision): 0 BENEFIT, 1 DRIFT_FAIL/REGRESSION, 2 CLI/IO error,
3 GATE_FAIL, 4 INCONCLUSIVE.  --check-arm: 0 PASS, 1 FAIL.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile

ARMS = ("A1", "B1", "B2", "A2")
PERSIST_FLAG_BY_ARM = {"A1": "0", "A2": "0", "B1": "1", "B2": "1"}
DIRECT_FLAG_BY_ARM = {"A1": "1", "A2": "1", "B1": "1", "B2": "1"}
PARITY_WIN_ID = "w22parity-20261217-1950"
CANDIDATE = "w2-2-combine-final-persistent"
N = 32
DRIFT_MAX_PCT = 0.5
FLOOR_ABS_MS = 0.5
FLOOR_REL_PCT = 1.0
MIN_SAVINGS_PCT = 1.0
LOAD_MAX_DEFAULT = 32.0
LOAD_RECOMMENDED = 16.0
GEOM_T32 = {
    "T": 32, "K": 6, "E": 416, "align": 64,
    "C": 224, "m_recv": 896, "n": 192,
    "fast_tn": True, "fast_t1": False,
}
CACHE_T32 = {
    "T": 32, "K": 6, "C": 224, "m_recv": 896, "n": 192,
    "fast_tn": True, "fast_t1": False,
    "cap_tier": "margin124", "cap_margin": 124, "cap_sigma": 8.0,
}
CAP_TIERS = [
    [4, 6.0, 16, "cap6"],
    [8, 8.0, 32, "default"],
    [16, 8.0, 40, "default40"],
    [32, 8.0, 124, "margin124"],
]
PIN_LABELS = (
    "gate5", "engram_peng", "engram_di_so", "prod_peng",
    "env_exp_sh", "verify_iso_py", "warm_seed_manifest",
    "parity_window_log", "parity_compare_json", "parity_fork_identity",
    "fork_py", "fork_tn", "fork_t1", "fork_probe", "fork_c_so",
    "fork_direct", "fork_layout", "fork_scatter", "fork_header",
)
IDENTITY_KEYS = ("exp", "fork", "gate5", "prod", "model", "out", "win_id", "load_max",
                 "warm_seed_src", "warm_seed_files", "direct_flag",
                 "persistent_flag_a", "persistent_flag_b", "parity_win_id")
KERNEL_DIR_DIRECT = "ub_tn_combine_final_direct.c19b5bcfe3dcea0c21c9cc480321c026"
KERNEL_DIR_PERSISTENT = "ub_tn_combine_final_direct_persistent.240e447f926dcdfb98eaff5f4aa279ff"
DIRECT_KERNELS = (
    "ub_tn_direct_dispatch_sender", "ub_tn_direct_dispatch_expand",
    "ub_t1_direct_dispatch_ext", "ub_t1_direct_twin_need", "ub_direct_back_meta",
    "ub_tn_combine_direct", "ub_tn_relay_reduce", "ub_tn_combine_final_direct",
    "ub_tn_combine_final_direct_persistent", "ub_direct_error_scan",
)
REQUIRED_ENV = {
    "DEEPINFER_PCIE_FALLBACK": "1",
    "DEEPINFER_PCIE_ENGRAM": "1",
    "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE": "1",
    "DEEPINFER_PCIE_EP": "0",
    "DEEPINFER_PCIE_EP_STATIC": "0",
    "DEEPINFER_UB_EP": "1",
    "DEEPINFER_ENFORCE_EAGER": "0",
    "DEEPINFER_DISABLE_SYNC_GUARD": "1",
    "DEEPINFER_USE_NEXTN_DECODE": "0",
    "DEEPINFER_INDEX_ATTN_MEMORY_LIMIT": "16777216",
    "DEEPINFER_ZERO_OVERHEAD_SCHEDULING": "1",
    "DEEPINFER_PREFILL_ATTEMPT_INTERVAL": "1",
    "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL": "1",
    "DEEPINFER_LOGGING_INTERVAL_STEP": "1000000",
    "UB950_EP_CAP_POLICY": "tiered",
    "UB950_EP_FAST": "1",
    "UB950_EP_FAST_TN": "1",
    "UB950_EP_OVERFLOW_WATCH": "1",
    "ASCEND_GLOBAL_LOG_LEVEL": "2",
    "HOME": "/home/mch",
    "WORLD_SIZE": "1",
    "RANK": "0",
    "MASTER_ADDR": "127.0.0.1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "DEEPINFER_DP_GRAPH_CONSENSUS": "auto",
    "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
}
UNSET_ENV = (
    "DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD",
    "DEEPINFER_PCIE_ENGRAM_DEBUG",
    "DEEPINFER_PCIE_ENGRAM_ZERO_HOOK",
    "UB950_EP_CAP_SIGMA",
    "UB950_EP_CAP_MARGIN",
    "DEEPINFER_CAP_GATE_REQUIRE_FAST_TN",
    "DEEPINFER_FUSE_MHC_TN",
    "DEEPINFER_FUSE_MHC_TN_MAX",
    "DEEPINFER_EP_P1B_AGG",
    "DJ_JIT_CACHE_DIR",
)

RE_SHA = re.compile(r"^SHA_OK (\S+) ([0-9a-f]{64})$")
RE_WIN_START = re.compile(r"^W22_GATE5_ABBA_WINDOW_START (\S+) win=(\S+) nproc=(\d+) load=(\S+ \S+ \S+) out=(\S+)$")
RE_IDENT = re.compile(r"^W22_GATE5_IDENTITY (.*)$")
RE_LOAD = re.compile(r"load=(\d+(?:\.\d+)?) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)")
RE_PERF_START = re.compile(r"^=== (A1|B1|B2|A2)_PERF\s+(\S+)\s+load=(\S+ \S+ \S+)\s+exp=(\S+)\s+fork=(\S+)$")
RE_PERF_END = re.compile(r"^=== (A1|B1|B2|A2)_PERF_END\s")
RE_PERF_RC = re.compile(r"^PERF_RC label=(A1|B1|B2|A2) rc=(\d+)")
RE_CAP_COUNTS = re.compile(r"^CAP_COUNTS label=(A1|B1|B2|A2) all=(\d+) pass=(\d+) fail=(\d+) metrics_fail=(\d+)$")
RE_MET_COUNTS = re.compile(r"^METRICS_COUNTS label=(A1|B1|B2|A2) pass=(\d+) fail=(\d+)$")
RE_ARM_VERDICT = re.compile(r"^ARM_VERDICT label=(A1|B1|B2|A2) verdict=(\S+) rc=(\d+) cap_pass=(\d+)/(\d+)$")
RE_ARM_JSON_CHECK = re.compile(r"^ARM_JSON_CHECK label=(A1|B1|B2|A2) verdict=(\S+) errors=(\d+)$")
RE_ARM_CACHE = re.compile(r"^ARM_CACHE label=(A1|B1|B2|A2) dir=(\S+) files=(\d+)$")
RE_EFF_CACHE = re.compile(r"^ARM_EFFECTIVE_CACHE label=(A1|B1|B2|A2) ok=(\d+) root=(\S+) lines=(\d+) distinct=(\d+)$")
RE_SEED_ID = re.compile(r"^ARM_SEED_IDENTICAL label=(A1|B1|B2|A2) identical=(\d+) files=(\d+)$")
RE_ARM_ENV = re.compile(r"^ARM_ENV label=(A1|B1|B2|A2) ([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
RE_PROD_CHK = re.compile(r"^PROD_CACHE_CHECK label=(A1|B1|B2|A2) prod_dj_new_total=(\d+)$")
RE_PROD_ARM = re.compile(r"^PROD_CACHE_ARM label=(A1|B1|B2|A2) prod_dj_new_total=(\d+) prod_dj_tmp_new_total=(\d+) prod_tilelang_new_total=(\d+)$")
RE_ISO_PRE = re.compile(r"^ISOLATION_VERIFY_PRE fork=(\d+)$")
RE_ISO_POST = re.compile(r"^ISOLATION_VERIFY fork=(\d+)$")
RE_CACHE_ISO = re.compile(r"^CACHE_ISOLATION (.*)$")
RE_POST_CACHE = re.compile(r"^POST_RESTORE_CACHE (.*)$")
RE_RESTORE_DONE = re.compile(r"^RESTORE_DONE (.*)$")
RE_POST_SHA = re.compile(r"^POST_RESTORE_SHA_OK labels=(\d+) mismatches=(\d+)$")
RE_STRAY_AFTER = re.compile(r"^STRAY_AFTER count=(\d+)$")
RE_WARM_SEED = re.compile(r"^WARM_SEED src=(\S+) files=(\d+) kb=(\d+)$")
RE_WARM_INTACT = re.compile(r"^WARM_SEED_INTACT ok=(\d+)$")
RE_ARMS_DONE = re.compile(r"^W22_GATE5_ABBA_ARMS_DONE \S+ rc=(\d+)/(\d+)/(\d+)/(\d+)$")
RE_WIN_DONE = re.compile(r"^W22_GATE5_ABBA_WINDOW_DONE \S+ arms_rc=(\d+)/(\d+)/(\d+)/(\d+) cache_ok=(\d+) verify=(\d+) restore_ok=(\d+) post_cache_ok=(\d+)$")
RE_CAP_CHK = re.compile(r"^CAP_GATE_CHECK rank=(\d+) N=(\d+) info=(.*)$")
RE_FIN = re.compile(r"^CAP_GATE_FINAL rank=(\d+) verdict=(\S+) failures=(.*)$")
RE_RES = re.compile(r"^METRICS_RESULT verdict=(\S+) mode=(\S+) rows=(\d+)$")
RE_CAP_REPORT = re.compile(r"^CAP_REPORT rank=(\d+) N=(\d+) idx=(\d+) report=(.*) cache=(.*)$")
RE_JIT = re.compile(r"jit_cache_root='([^']*)'")


def is_under(path, root):
    path = os.path.normpath(path)
    root = os.path.normpath(root)
    return path == root or path.startswith(root + os.sep)


def read_lines(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return [ln.rstrip("\n") for ln in fh]


def load_kv_file(path, errors, label):
    if not os.path.isfile(path):
        errors.append("missing %s: %s" % (label, path))
        return {}
    out = {}
    for lineno, ln in enumerate(read_lines(path), 1):
        ln = ln.strip()
        if not ln:
            continue
        if "=" not in ln:
            errors.append("%s:%d bad line (no '=')" % (label, lineno))
            continue
        key, val = ln.split("=", 1)
        key = key.strip()
        out[key] = val.strip()
    return out


def load_expected(window_dir, errors):
    pins = load_kv_file(os.path.join(window_dir, "expected_pins.txt"), errors, "expected_pins.txt")
    ident = load_kv_file(os.path.join(window_dir, "expected_identity.txt"), errors, "expected_identity.txt")
    for key in PIN_LABELS:
        val = pins.get(key)
        if not val:
            errors.append("expected_pins missing %s" % key)
        elif not re.fullmatch(r"[0-9a-f]{64}", val):
            errors.append("expected_pins %s not 64-hex: %r" % (key, val))
    extra = sorted(set(pins) - set(PIN_LABELS))
    if extra:
        errors.append("expected_pins unexpected keys: %r" % extra)
    for key in IDENTITY_KEYS:
        if not ident.get(key):
            errors.append("expected_identity missing %s" % key)
    if ident.get("warm_seed_files") and not str(ident.get("warm_seed_files")).isdigit():
        errors.append("expected_identity warm_seed_files not numeric: %r" % ident.get("warm_seed_files"))
    if ident.get("direct_flag") not in (None, "1"):
        errors.append("expected_identity direct_flag want 1")
    if ident.get("persistent_flag_a") not in (None, "0") or ident.get("persistent_flag_b") not in (None, "1"):
        errors.append("expected_identity persistent flags want a=0 b=1")
    if ident.get("parity_win_id") not in (None, PARITY_WIN_ID):
        errors.append("expected_identity parity_win_id=%r want %r" % (ident.get("parity_win_id"), PARITY_WIN_ID))
    if ident.get("gate5") and pins.get("gate5") and ident["gate5"] != pins.get("gate5"):
        errors.append("identity gate5 sha != gate5 pin")
    return pins, ident


def parse_env_txt(path, errors, arm):
    if not os.path.isfile(path):
        errors.append("%s: missing env.txt" % arm)
        return None
    lines = read_lines(path)
    meta = {}
    vals = {}
    if lines and lines[0].startswith("label="):
        meta = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", lines[0]))
        lines = lines[1:]
    for ln in lines:
        if "=" not in ln:
            continue
        key, val = ln.split("=", 1)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        vals[key] = val
    return meta, vals


def env_val(vals, key):
    val = vals.get(key)
    if val is None or val == "<unset>":
        return None
    return val


def expected_cache_paths(window_dir, arm):
    cache_parent = os.path.normpath(os.path.join(window_dir, arm, "cache"))
    cache_root = os.path.join(cache_parent, "deepinfer")
    return cache_parent, cache_root, {
        "DEEPINFER_JIT_CACHE_DIR": cache_root,
        "TILELANG_CACHE_DIR": os.path.join(cache_root, "tilelang"),
        "DG_JIT_CACHE_DIR": os.path.join(cache_root, "deep_gemm"),
        "EP_JIT_CACHE_DIR": os.path.join(cache_root, "deep_ep"),
        "JIT_CACHE_DIR": os.path.join(cache_root, "deep_ep"),
        "DEEPINFER_TORCH_PROFILER_DIR": os.path.join(cache_parent, "prof"),
        "TMPDIR": os.path.join(cache_parent, "tmp"),
        "XDG_CACHE_HOME": os.path.join(cache_parent, "xdg"),
    }


def validate_env(window_dir, arm, ident, errors):
    arm_dir = os.path.join(window_dir, arm)
    ok_path = os.path.join(arm_dir, "env_check_ok.txt")
    if not os.path.isfile(ok_path):
        errors.append("%s: missing env_check_ok.txt" % arm)
    else:
        txt = "\n".join(read_lines(ok_path))
        if ("ENV_CHECK_OK label=%s" % arm) not in txt:
            errors.append("%s: env_check_ok.txt lacks ENV_CHECK_OK label=%s" % (arm, arm))
    chk_path = os.path.join(arm_dir, "env_check.txt")
    if os.path.isfile(chk_path):
        chk_txt = "\n".join(read_lines(chk_path))
        if "ENV_CHECK_FAIL" in chk_txt:
            errors.append("%s: env_check.txt contains ENV_CHECK_FAIL" % arm)
    parsed = parse_env_txt(os.path.join(arm_dir, "env.txt"), errors, arm)
    if not parsed:
        return None
    meta, vals = parsed
    want_exp = ident.get("exp", "")
    want_fork = ident.get("fork", "")
    prod = ident.get("prod", "/home/mch/dev/DeepInfer")
    if os.path.normpath(meta.get("label", "")) != arm:
        errors.append("%s: env.txt label=%r want %s" % (arm, meta.get("label"), arm))
    if os.path.normpath(meta.get("exp", "")) != os.path.normpath(want_exp):
        errors.append("%s: env.txt exp=%r want %r" % (arm, meta.get("exp"), want_exp))
    if os.path.normpath(meta.get("fork", "")) != os.path.normpath(want_fork):
        errors.append("%s: env.txt fork=%r want %r" % (arm, meta.get("fork"), want_fork))
    if is_under(want_exp, prod):
        errors.append("%s: exp %s is under production %s" % (arm, want_exp, prod))
    pp = env_val(vals, "PYTHONPATH") or ""
    parts = pp.split(":") if pp else []
    want_prefix = [os.path.normpath(want_fork), os.path.normpath(os.path.join(want_exp, "vendor", "DeepSelect")), os.path.normpath(want_exp)]
    if len(parts) < 3 or [os.path.normpath(p) for p in parts[:3]] != want_prefix:
        errors.append("%s: PYTHONPATH prefix=%r want %r" % (arm, parts[:3], want_prefix))
    if prod and (prod in pp or any(p and is_under(p, prod) for p in parts)):
        errors.append("%s: production path leaked into PYTHONPATH" % arm)
    if env_val(vals, "UB950_UB_FORK") != want_fork:
        errors.append("%s: UB950_UB_FORK=%r want %r" % (arm, env_val(vals, "UB950_UB_FORK"), want_fork))
    if os.path.normpath(env_val(vals, "EXP") or "") != os.path.normpath(want_exp):
        errors.append("%s: env EXP=%r want %r" % (arm, env_val(vals, "EXP"), want_exp))
    if os.path.normpath(env_val(vals, "FORK") or "") != os.path.normpath(want_fork):
        errors.append("%s: env FORK=%r want %r" % (arm, env_val(vals, "FORK"), want_fork))
    for key, want in REQUIRED_ENV.items():
        got = env_val(vals, key)
        if got != want:
            errors.append("%s: env %s=%r want %r" % (arm, key, got, want))
    for key in UNSET_ENV:
        if env_val(vals, key) is not None:
            errors.append("%s: env %s=%r must be unset" % (arm, key, env_val(vals, key)))
    ub_keys = sorted(k for k in vals if k.startswith("UB950_EP_") and env_val(vals, k) is not None)
    want_ub = ["UB950_EP_CAP_POLICY", "UB950_EP_COMBINE_DIRECT", "UB950_EP_COMB_FINAL_PERSISTENT", "UB950_EP_FAST", "UB950_EP_FAST_TN", "UB950_EP_OVERFLOW_WATCH"]
    if ub_keys != want_ub:
        errors.append("%s: UB950_EP_* keys=%r want %r" % (arm, ub_keys, want_ub))
    want_direct = DIRECT_FLAG_BY_ARM[arm]
    if env_val(vals, "UB950_EP_COMBINE_DIRECT") != want_direct:
        errors.append("%s: env UB950_EP_COMBINE_DIRECT=%r want %r" % (
            arm, env_val(vals, "UB950_EP_COMBINE_DIRECT"), want_direct))
    want_persist = PERSIST_FLAG_BY_ARM[arm]
    if env_val(vals, "UB950_EP_COMB_FINAL_PERSISTENT") != want_persist:
        errors.append("%s: env UB950_EP_COMB_FINAL_PERSISTENT=%r want %r" % (
            arm, env_val(vals, "UB950_EP_COMB_FINAL_PERSISTENT"), want_persist))
    cache_parent, cache_root, want_caches = expected_cache_paths(window_dir, arm)
    for key, want in want_caches.items():
        raw = env_val(vals, key)
        if raw is None:
            errors.append("%s: env %s missing" % (arm, key))
            continue
        if ":" in raw:
            errors.append("%s: env %s=%r contains ':' fallback" % (arm, key, raw))
        if "/.dj" in raw or "/.tilelang" in raw:
            errors.append("%s: env %s=%r touches production cache" % (arm, key, raw))
        if is_under(raw, prod):
            errors.append("%s: env %s=%r is under production" % (arm, key, raw))
        if os.path.normpath(raw) != os.path.normpath(want):
            errors.append("%s: env %s=%r want %r" % (arm, key, raw, want))
    # No arm may point at the warm seed or another arm's cache.
    for key, raw in vals.items():
        if key in want_caches or key.endswith("CACHE_DIR") or key in ("TMPDIR", "XDG_CACHE_HOME", "DEEPINFER_TORCH_PROFILER_DIR"):
            if raw and raw != "<unset>" and not is_under(raw, cache_parent):
                errors.append("%s: cache var %s=%r escapes arm cache %r" % (arm, key, raw, cache_parent))
    return vals


def has_margin124(tiers):
    if not isinstance(tiers, list):
        return False
    for entry in tiers:
        if isinstance(entry, (list, tuple)) and len(entry) == 4:
            if entry[0] == 32 and entry[1] == 8.0 and entry[2] == 124 and entry[3] == "margin124":
                return True
    return False


def check_static_cache(cache, where, errors):
    if not isinstance(cache, list):
        errors.append("%s: static_cache_TN missing/not list" % where)
        return
    hit = None
    for entry in cache:
        if isinstance(entry, dict) and entry.get("T") == 32:
            hit = entry
            break
    if hit is None:
        errors.append("%s: static_cache_TN missing T=32" % where)
        return
    for key, want in GEOM_T32.items():
        if hit.get(key) != want:
            errors.append("%s: static_cache_TN[%s]=%r want %r" % (where, key, hit.get(key), want))


def check_buffers_errors(arm, where, bufs, errors):
    if arm in ("B1", "B2") and not bufs:
        errors.append("%s: buffers empty (direct arm needs buffer evidence)" % where)
    for i, buf in enumerate(bufs or []):
        if not isinstance(buf, dict):
            errors.append("%s: buffers[%d] not object" % (where, i))
            continue
        for key in ("capacity", "pad", "bad_meta"):
            if buf.get(key) != 0:
                errors.append("%s: buffers[%d].%s=%r want 0" % (where, i, key, buf.get(key)))
        for key in ("bad_combine", "bad_wait"):
            if arm in ("B1", "B2"):
                if key not in buf:
                    errors.append("%s: buffers[%d] missing %s (direct arm)" % (where, i, key))
                elif buf.get(key) != 0:
                    errors.append("%s: buffers[%d].%s=%r want 0" % (where, i, key, buf.get(key)))
            elif key in buf and buf.get(key) != 0:
                errors.append("%s: buffers[%d].%s=%r want 0" % (where, i, key, buf.get(key)))


def check_arm_json(path, arm, errors):
    if not os.path.isfile(path):
        errors.append("%s: missing JSON %s" % (arm, path))
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        errors.append("%s: cannot parse JSON: %r" % (arm, exc))
        return None
    if not isinstance(data, dict):
        errors.append("%s: JSON top level is not object" % arm)
        return None
    mode = data.get("mode")
    want_mode = "w22abba_%s_n32" % arm
    if mode != want_mode:
        errors.append("%s: JSON mode=%r want %r" % (arm, mode, want_mode))
    proto = data.get("protocol") or {}
    if proto.get("K") != 16 or proto.get("repeats") != 3:
        errors.append("%s: protocol K/repeats=%r/%r want 16/3" % (arm, proto.get("K"), proto.get("repeats")))
    if str(proto.get("nextn")) != "0":
        errors.append("%s: protocol nextn=%r want 0" % (arm, proto.get("nextn")))
    if proto.get("eplb") != 0:
        errors.append("%s: protocol eplb=%r want 0" % (arm, proto.get("eplb")))
    if proto.get("long_tokens_chars") != 200:
        errors.append("%s: protocol long_tokens_chars=%r want 200" % (arm, proto.get("long_tokens_chars")))
    if str(proto.get("zero_overhead_scheduling")) != "1":
        errors.append("%s: protocol zero_overhead_scheduling=%r want 1" % (arm, proto.get("zero_overhead_scheduling")))
    if str(proto.get("prefill_attempt_interval")) != "1":
        errors.append("%s: protocol prefill_attempt_interval=%r want 1" % (arm, proto.get("prefill_attempt_interval")))
    conf = data.get("config") or {}
    if conf.get("ep") != 8 or conf.get("dp_size") != 8:
        errors.append("%s: config ep/dp_size=%r/%r want 8/8" % (arm, conf.get("ep"), conf.get("dp_size")))
    if conf.get("batch") != 2048 or conf.get("max_model_len") != 32768 or conf.get("max_num_seqs") != 32:
        errors.append("%s: config batch/max_model_len/max_num_seqs=%r/%r/%r want 2048/32768/32" % (
            arm, conf.get("batch"), conf.get("max_model_len"), conf.get("max_num_seqs")))
    if str(conf.get("ub_ep")) != "1" or str(conf.get("pcie_ep")) != "0":
        errors.append("%s: config ub_ep/pcie_ep=%r/%r want 1/0" % (arm, conf.get("ub_ep"), conf.get("pcie_ep")))
    ladder = data.get("ladder")
    if not isinstance(ladder, list) or len(ladder) != 1:
        errors.append("%s: ladder must contain exactly 1 row (N=32), got %r" % (arm, len(ladder) if isinstance(ladder, list) else ladder))
        return None
    row = ladder[0]
    if not isinstance(row, dict):
        errors.append("%s: ladder[0] is not object" % arm)
        return None
    if row.get("N") != 32 or isinstance(row.get("N"), bool):
        errors.append("%s: ladder N=%r want 32" % (arm, row.get("N")))
        return None
    step = row.get("decode_step_ms")
    tok = row.get("decode_tok_s_whole_node")
    if not isinstance(step, (int, float)) or isinstance(step, bool) or not math.isfinite(step) or step <= 0:
        errors.append("%s: bad decode_step_ms=%r" % (arm, step))
        return None
    if not isinstance(tok, (int, float)) or isinstance(tok, bool) or not math.isfinite(tok) or tok <= 0:
        errors.append("%s: bad decode_tok_s_whole_node=%r" % (arm, tok))
    samples = row.get("samples") or {}
    if samples.get("decode_steps_per_rep") != [16, 16, 16]:
        errors.append("%s: decode_steps_per_rep=%r want [16,16,16]" % (arm, samples.get("decode_steps_per_rep")))
    walls = samples.get("decode_walls_all_ms") or []
    if not (isinstance(walls, list) and len(walls) == 3 and all(isinstance(w, list) and len(w) == 16 for w in walls)):
        errors.append("%s: decode_walls_all_ms shape=%r want 3x16" % (
            arm, [len(w) if isinstance(w, list) else None for w in walls]))
    else:
        flat = []
        bad = False
        for rep in walls:
            for x in rep:
                if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) or x <= 0:
                    bad = True
                else:
                    flat.append(float(x))
        if bad:
            errors.append("%s: decode_walls_all_ms has non-positive/non-numeric entries" % arm)
        else:
            pooled = statistics.median(flat)
            if abs(pooled - float(step)) > 0.01:
                errors.append("%s: decode_step_ms=%s != pooled median %.4f" % (arm, step, pooled))
    calc_tok = 32 * 1000.0 / float(step)
    if isinstance(tok, (int, float)) and not isinstance(tok, bool) and abs(float(tok) - calc_tok) > 0.06:
        errors.append("%s: decode_tok_s_whole_node=%s != %.2f" % (arm, tok, calc_tok))
    cg = data.get("capacity_gate") or {}
    if cg.get("verdict") != "PASS":
        errors.append("%s: capacity_gate.verdict=%r want PASS" % (arm, cg.get("verdict")))
    if cg.get("require_fast_tn") is True:
        errors.append("%s: capacity_gate.require_fast_tn=true (must be false/unset under tiered)" % arm)
    if cg.get("failures"):
        errors.append("%s: capacity_gate.failures=%r want []" % (arm, cg.get("failures")))
    co = row.get("capacity_overflow") or {}
    if co.get("gate") != "PASS":
        errors.append("%s: capacity_overflow.gate=%r want PASS" % (arm, co.get("gate")))
    for key in ("capacity", "pad", "bad_meta"):
        if co.get(key) != 0:
            errors.append("%s: capacity_overflow.%s=%r want 0" % (arm, key, co.get(key)))
    check_buffers_errors(arm, "%s: capacity_overflow" % arm, co.get("buffers") or [], errors)
    pinfo = co.get("path") or {}
    if pinfo.get("ok") is not True:
        errors.append("%s: capacity_overflow.path.ok=%r want true" % (arm, pinfo.get("ok")))
    rep = pinfo.get("report") or []
    if not rep or not isinstance(rep[0], dict) or rep[0].get("cap_policy") != "tiered":
        errors.append("%s: path.report[0].cap_policy=%r want tiered" % (arm, rep[0].get("cap_policy") if rep and isinstance(rep[0], dict) else None))
    if not rep or not isinstance(rep[0], dict) or not has_margin124(rep[0].get("cap_tiers")):
        errors.append("%s: path.report[0].cap_tiers missing [32,8.0,124,margin124]" % arm)
    check_static_cache(pinfo.get("static_cache_TN"), "%s: JSON capacity_overflow.path" % arm, errors)
    return {"step_ms": float(step), "tok_s": float(tok) if isinstance(tok, (int, float)) and not isinstance(tok, bool) else calc_tok, "mode": mode}


def check_arm_log(path, arm, row, window_dir, errors):
    if not os.path.isfile(path):
        errors.append("%s: missing log %s" % (arm, path))
        return
    lines = read_lines(path)
    for ln in lines:
        if "Traceback" in ln or "AssertionError" in ln:
            errors.append("%s: log contains %s" % (arm, "Traceback" if "Traceback" in ln else "AssertionError"))
            break
    for ln in lines:
        if "direct disabled:" in ln or ("direct cache T=" in ln and " disabled:" in ln):
            errors.append("%s: direct guard disabled line in log: %s" % (arm, ln[:160]))
            break
    _, want_root, _ = expected_cache_paths(window_dir, arm)
    roots = []
    for ln in lines:
        roots.extend(RE_JIT.findall(ln))
    if not roots:
        errors.append("%s: log missing jit_cache_root" % arm)
    else:
        norm_roots = {os.path.normpath(r) for r in roots}
        if norm_roots != {os.path.normpath(want_root)}:
            errors.append("%s: jit_cache_root=%r want only %r" % (arm, sorted(norm_roots), want_root))
    checks = []
    finals = {}
    results = []
    metric_rows = []
    cap_reports = {}
    for ln in lines:
        if ln.startswith("CAP_GATE_CHECK "):
            m = RE_CAP_CHK.match(ln)
            if not m:
                errors.append("%s: unparsable CAP_GATE_CHECK line" % arm)
                continue
            rank, n = int(m.group(1)), int(m.group(2))
            try:
                info = json.loads(m.group(3))
            except Exception as exc:
                errors.append("%s: CAP_GATE_CHECK rank=%d bad JSON: %r" % (arm, rank, exc))
                continue
            checks.append((rank, n, info))
        elif ln.startswith("CAP_GATE_FINAL "):
            m = RE_FIN.match(ln)
            if not m:
                errors.append("%s: unparsable CAP_GATE_FINAL line" % arm)
                continue
            finals[int(m.group(1))] = (m.group(2), m.group(3).strip())
        elif ln.startswith("METRICS_RESULT "):
            m = RE_RES.match(ln)
            if not m:
                errors.append("%s: unparsable METRICS_RESULT line" % arm)
                continue
            results.append((m.group(1), m.group(2), int(m.group(3))))
        elif ln.startswith("METRICS_ROW "):
            mode_m = re.search(r"mode=(\S+)", ln)
            n_m = re.search(r"\bN=(\d+)", ln)
            step_m = re.search(r"decode_step_ms=([0-9.]+)", ln)
            tok_m = re.search(r"decode_tok_s_whole_node=([0-9.]+)", ln)
            k_m = re.search(r"K_steps=\[([^\]]*)\]", ln)
            if not (mode_m and n_m and step_m and tok_m and k_m):
                errors.append("%s: unparsable METRICS_ROW line" % arm)
                continue
            try:
                ksteps = [int(x.strip()) for x in k_m.group(1).split(",") if x.strip()]
            except ValueError:
                errors.append("%s: bad K_steps in METRICS_ROW" % arm)
                continue
            metric_rows.append({
                "mode": mode_m.group(1), "N": int(n_m.group(1)),
                "step": float(step_m.group(1)), "tok": float(tok_m.group(1)),
                "ksteps": ksteps,
            })
        elif ln.startswith("CAP_REPORT "):
            m = RE_CAP_REPORT.match(ln)
            if not m:
                errors.append("%s: unparsable CAP_REPORT line" % arm)
                continue
            try:
                rep = json.loads(m.group(4))
                cache = json.loads(m.group(5))
            except Exception as exc:
                errors.append("%s: CAP_REPORT bad JSON: %r" % (arm, exc))
                continue
            cap_reports[(int(m.group(1)), int(m.group(2)), int(m.group(3)))] = (rep, cache)
    # CAP_GATE_CHECK: exactly ranks 0..7, N=32
    if len(checks) != 8:
        errors.append("%s: CAP_GATE_CHECK lines=%d want 8" % (arm, len(checks)))
    seen_ranks = set()
    for rank, n, info in checks:
        if n != 32:
            errors.append("%s: CAP_GATE_CHECK rank=%d N=%d want 32" % (arm, rank, n))
        if rank in seen_ranks:
            errors.append("%s: duplicate CAP_GATE_CHECK rank=%d" % (arm, rank))
        seen_ranks.add(rank)
        if info.get("rank") != rank:
            errors.append("%s: CAP_GATE_CHECK rank=%d info.rank=%r" % (arm, rank, info.get("rank")))
        if info.get("gate") != "PASS":
            errors.append("%s: CAP_GATE_CHECK rank=%d gate=%r want PASS" % (arm, rank, info.get("gate")))
        for key in ("capacity", "pad", "bad_meta"):
            if info.get(key) != 0:
                errors.append("%s: CAP_GATE_CHECK rank=%d %s=%r want 0" % (arm, rank, key, info.get(key)))
        check_buffers_errors(arm, "%s: CAP_GATE_CHECK rank=%d" % (arm, rank), info.get("buffers") or [], errors)
        pinfo = info.get("path") or {}
        if pinfo.get("ok") is not True:
            errors.append("%s: CAP_GATE_CHECK rank=%d path.ok=%r want true" % (arm, rank, pinfo.get("ok")))
        rep = pinfo.get("report") or []
        if not rep or not isinstance(rep[0], dict) or rep[0].get("cap_policy") != "tiered":
            errors.append("%s: CAP_GATE_CHECK rank=%d report cap_policy=%r want tiered" % (arm, rank, rep[0].get("cap_policy") if rep and isinstance(rep[0], dict) else None))
        if not rep or not isinstance(rep[0], dict) or not has_margin124(rep[0].get("cap_tiers")):
            errors.append("%s: CAP_GATE_CHECK rank=%d report cap_tiers missing margin124" % (arm, rank))
        check_static_cache(pinfo.get("static_cache_TN"), "%s: CAP_GATE_CHECK rank=%d" % (arm, rank), errors)
    if seen_ranks != set(range(8)):
        errors.append("%s: CAP_GATE_CHECK ranks=%r want 0..7" % (arm, sorted(seen_ranks)))
    if sorted(finals) != list(range(8)):
        errors.append("%s: CAP_GATE_FINAL ranks=%r want 0..7" % (arm, sorted(finals)))
    for rank, (verdict, failures) in sorted(finals.items()):
        if verdict != "PASS":
            errors.append("%s: CAP_GATE_FINAL rank=%d verdict=%s want PASS" % (arm, rank, verdict))
        try:
            fail_list = json.loads(failures)
        except Exception:
            fail_list = failures
        if fail_list != []:
            errors.append("%s: CAP_GATE_FINAL rank=%d failures=%r want []" % (arm, rank, failures))
    if len(cap_reports) != 8:
        errors.append("%s: CAP_REPORT lines=%d want 8" % (arm, len(cap_reports)))
    if {k[0] for k in cap_reports} != set(range(8)):
        errors.append("%s: CAP_REPORT ranks=%r want 0..7" % (arm, sorted(k[0] for k in cap_reports)))
    for (rank, n, idx), (rep, cache) in sorted(cap_reports.items()):
        where = "%s: CAP_REPORT rank=%d" % (arm, rank)
        if n != 32:
            errors.append("%s N=%d want 32" % (where, n))
        if idx != 0:
            errors.append("%s idx=%d want 0" % (where, idx))
        if not isinstance(rep, dict) or rep.get("cap_policy") != "tiered":
            errors.append("%s report cap_policy=%r want tiered" % (where, rep.get("cap_policy") if isinstance(rep, dict) else None))
        if not isinstance(rep, dict) or not has_margin124(rep.get("cap_tiers")):
            errors.append("%s report cap_tiers missing margin124" % where)
        hit = None
        if isinstance(cache, dict):
            for val in cache.values():
                if isinstance(val, dict) and val.get("T") == 32:
                    hit = val
                    break
        if hit is None:
            errors.append("%s cache missing T=32 entry" % where)
        else:
            for key, want in CACHE_T32.items():
                if hit.get(key) != want:
                    errors.append("%s cache[T=32][%s]=%r want %r" % (where, key, hit.get(key), want))
    if len(results) != 8:
        errors.append("%s: METRICS_RESULT count=%d want 8" % (arm, len(results)))
    for verdict, mode, nrows in results:
        if verdict != "PASS":
            errors.append("%s: METRICS_RESULT verdict=%s want PASS" % (arm, verdict))
        if mode != "w22abba_%s_n32" % arm:
            errors.append("%s: METRICS_RESULT mode=%r want w22abba_%s_n32" % (arm, mode, arm))
        if nrows != 1:
            errors.append("%s: METRICS_RESULT rows=%d want 1" % (arm, nrows))
    if len(metric_rows) != 1:
        errors.append("%s: METRICS_ROW count=%d want 1" % (arm, len(metric_rows)))
    if metric_rows:
        rec = metric_rows[0]
        if rec["N"] != 32:
            errors.append("%s: METRICS_ROW N=%d want 32" % (arm, rec["N"]))
        if rec["mode"] != "w22abba_%s_n32" % arm:
            errors.append("%s: METRICS_ROW mode=%r want w22abba_%s_n32" % (arm, rec["mode"], arm))
        if rec["ksteps"] != [16, 16, 16]:
            errors.append("%s: METRICS_ROW K_steps=%r want [16,16,16]" % (arm, rec["ksteps"]))
        if row is not None:
            if abs(rec["step"] - row["step_ms"]) > 0.0015:
                errors.append("%s: METRICS_ROW step=%.4f != JSON %.4f" % (arm, rec["step"], row["step_ms"]))
            if abs(rec["tok"] - row["tok_s"]) > 0.06:
                errors.append("%s: METRICS_ROW tok=%.2f != JSON %.2f" % (arm, rec["tok"], row["tok_s"]))


def check_arm_seed(window_dir, arm, errors):
    warm = os.path.join(window_dir, "warm-seed.sha256")
    seed = os.path.join(window_dir, arm, "seed_copy.sha256")
    if not os.path.isfile(warm):
        errors.append("%s: missing warm-seed.sha256" % arm)
        return
    if not os.path.isfile(seed):
        errors.append("%s: missing seed_copy.sha256" % arm)
        return
    try:
        with open(warm, "rb") as fh:
            wtxt = fh.read()
        with open(seed, "rb") as fh:
            stxt = fh.read()
    except Exception as exc:
        errors.append("%s: cannot read seed manifests: %r" % (arm, exc))
        return
    if not wtxt.strip():
        errors.append("%s: warm-seed.sha256 is empty" % arm)
        return
    if wtxt != stxt:
        errors.append("%s: seed_copy.sha256 differs from warm-seed.sha256" % arm)


def check_arm_cache_kernels(window_dir, arm, errors):
    cache_dir = os.path.join(window_dir, arm, "cache", "deepinfer", "deep_ep", "cache")
    if not os.path.isdir(cache_dir):
        errors.append("%s: missing deep_ep cache dir %s" % (arm, cache_dir))
        return
    present = set()
    for entry in os.listdir(cache_dir):
        if os.path.isdir(os.path.join(cache_dir, entry)):
            present.add(entry.split(".", 1)[0])
    for k in DIRECT_KERNELS:
        if k not in present:
            errors.append("%s: deep_ep cache missing kernel %s (direct=1 prewarm not effective)" % (arm, k))
    for exact in (KERNEL_DIR_DIRECT, KERNEL_DIR_PERSISTENT):
        if not os.path.isdir(os.path.join(cache_dir, exact)):
            errors.append("%s: deep_ep cache missing pinned kernel dir %s" % (arm, exact))


def check_arm_artifacts(window_dir, arm, ident, errors, include_env=True):
    if include_env:
        validate_env(window_dir, arm, ident, errors)
    check_arm_seed(window_dir, arm, errors)
    row = check_arm_json(os.path.join(window_dir, arm, "perf_n32.json"), arm, errors)
    check_arm_log(os.path.join(window_dir, arm, "perf_n32.log"), arm, row, window_dir, errors)
    check_arm_cache_kernels(window_dir, arm, errors)
    return row


def evaluate_numeric(steps):
    a1, b1, b2, a2 = steps["A1"], steps["B1"], steps["B2"], steps["A2"]
    a_mean = (a1 + a2) / 2.0
    b_mean = (b1 + b2) / 2.0
    savings_ms = a_mean - b_mean
    savings_pct = savings_ms / a_mean * 100.0
    drift_a = abs(a1 - a2) / min(a1, a2) * 100.0
    drift_b = abs(b1 - b2) / min(b1, b2) * 100.0
    drift_ms = max(abs(a1 - a2), abs(b1 - b2))
    pair1 = a1 - b1
    pair2 = a2 - b2
    tok_a = 32 * 1000.0 / a_mean
    tok_b = 32 * 1000.0 / b_mean
    tok_delta_pct = (tok_b / tok_a - 1.0) * 100.0
    floor_ms = max(FLOOR_ABS_MS, FLOOR_REL_PCT / 100.0 * a_mean)
    drift_ok = drift_a <= DRIFT_MAX_PCT and drift_b <= DRIFT_MAX_PCT
    same_pos = pair1 > 0 and pair2 > 0
    same_neg = pair1 < 0 and pair2 < 0
    meets = (savings_ms >= floor_ms and savings_pct >= MIN_SAVINGS_PCT and same_pos)
    if not drift_ok:
        verdict = "DRIFT_FAIL"
    elif meets:
        verdict = "BENEFIT"
    elif same_neg and -savings_ms >= floor_ms and -savings_pct >= MIN_SAVINGS_PCT:
        verdict = "REGRESSION"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "N": 32,
        "A1_ms": round(a1, 4), "A2_ms": round(a2, 4),
        "B1_ms": round(b1, 4), "B2_ms": round(b2, 4),
        "A_mean_ms": round(a_mean, 4), "B_mean_ms": round(b_mean, 4),
        "savings_ms": round(savings_ms, 4), "savings_pct": round(savings_pct, 3),
        "delta_ms": round(savings_ms, 4), "delta_pct": round(savings_pct, 3),
        "tok_s_A": round(tok_a, 2), "tok_s_B": round(tok_b, 2),
        "tok_delta_pct": round(tok_delta_pct, 3),
        "pair1_ms": round(pair1, 4), "pair2_ms": round(pair2, 4),
        "driftA_pct": round(drift_a, 3), "driftB_pct": round(drift_b, 3),
        "drift_max_pct": DRIFT_MAX_PCT, "drift_ms": round(drift_ms, 4),
        "floor_ms": round(floor_ms, 4), "required_savings_ms": round(floor_ms, 4),
        "drift_ok": drift_ok, "same_pos_pairs": same_pos, "same_neg_pairs": same_neg,
        "meets_benefit_criteria": meets,
        "verdict": verdict,
        "_raw": {
            "a1": a1, "a2": a2, "b1": b1, "b2": b2,
            "a_mean": a_mean, "b_mean": b_mean,
            "savings_ms": savings_ms, "savings_pct": savings_pct,
            "drift_a": drift_a, "drift_b": drift_b,
            "pair1": pair1, "pair2": pair2,
            "tok_delta_pct": tok_delta_pct, "floor_ms": floor_ms,
        },
    }


def evaluate_window(window_dir, out_json=None, win_id=None, quiet=False):
    errors = []
    warnings = []
    ctx = {"sha": {}, "restore": {}, "cache_iso": {}, "loads": [], "load_max_1m": None, "load_status": "UNKNOWN"}
    expected_pins, expected_ident = load_expected(window_dir, errors)
    wseed_manifest = os.path.join(window_dir, "warm-seed.sha256")
    if not os.path.isfile(wseed_manifest):
        errors.append("missing warm-seed.sha256")
    else:
        with open(wseed_manifest, "rb") as fh:
            h = hashlib.sha256(fh.read()).hexdigest()
        if expected_pins.get("warm_seed_manifest") and h != expected_pins["warm_seed_manifest"]:
            errors.append("warm-seed.sha256 sha=%s != warm_seed_manifest pin %s" % (
                h, expected_pins["warm_seed_manifest"]))
    wlog = os.path.join(window_dir, "window.log")
    if not os.path.isfile(wlog):
        errors.append("missing window.log")
        return finish_decision(window_dir, errors, warnings, ctx, None, out_json, win_id, quiet=quiet)
    lines = read_lines(wlog)
    if not any(ln.startswith("LOCK_OK ") for ln in lines):
        errors.append("window.log missing LOCK_OK")
    if not any(ln.startswith("W22_GATE5_ABBA_WINDOW_START ") for ln in lines):
        errors.append("window.log missing W22_GATE5_ABBA_WINDOW_START")
    if not any(ln.startswith("PREFLIGHT_OK ") for ln in lines):
        errors.append("window.log missing PREFLIGHT_OK")
    if not any(ln.startswith("SERVICE_STOPPED ") for ln in lines):
        errors.append("window.log missing SERVICE_STOPPED")
    for ln in lines:
        if ln.startswith("FATAL") or ln.startswith("PRE_FAIL") or ln.startswith("PREFLIGHT_FAIL"):
            errors.append("window.log has %s" % ln[:200])
        if "Traceback" in ln or "AssertionError" in ln:
            errors.append("window.log contains %s" % ("Traceback" if "Traceback" in ln else "AssertionError"))
            break
    # window start
    start_seen = False
    for ln in lines:
        m = RE_WIN_START.match(ln)
        if m:
            start_seen = True
            if win_id is not None and m.group(2) != win_id:
                errors.append("window start win=%r want %r" % (m.group(2), win_id))
            if expected_ident.get("win_id") and m.group(2) != expected_ident["win_id"]:
                errors.append("window start win=%r != expected win_id=%r" % (m.group(2), expected_ident["win_id"]))
    if not start_seen:
        errors.append("unparsable W22_GATE5_ABBA_WINDOW_START")
    # Pins
    sha_map = {}
    for ln in lines:
        m = RE_SHA.match(ln)
        if m:
            sha_map.setdefault(m.group(1), []).append(m.group(2))
    for label in PIN_LABELS:
        vals = sha_map.get(label, [])
        if len(vals) != 1:
            errors.append("SHA_OK %s count=%d want 1" % (label, len(vals)))
        elif expected_pins.get(label) and vals[0] != expected_pins[label]:
            errors.append("SHA_OK %s=%s want %s" % (label, vals[0], expected_pins[label]))
    extra = sorted(set(sha_map) - set(PIN_LABELS))
    if extra:
        errors.append("unexpected SHA_OK labels: %r" % extra)
    ctx["sha"] = {k: (v[0] if len(v) == 1 else v) for k, v in sha_map.items()}
    # Identity
    ident_line = None
    for ln in lines:
        m = RE_IDENT.match(ln)
        if m:
            ident_line = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", m.group(1)))
    if ident_line is None:
        errors.append("window.log missing W22_GATE5_IDENTITY")
    else:
        for key in ("exp", "fork", "gate5"):
            if expected_ident.get(key) and ident_line.get(key) != expected_ident.get(key):
                errors.append("W22_GATE5_IDENTITY %s=%r want %r" % (key, ident_line.get(key), expected_ident.get(key)))
        for key in ("engram_peng", "fork_py", "fork_header"):
            if expected_pins.get(key) and ident_line.get(key) and ident_line.get(key) != expected_pins.get(key):
                errors.append("W22_GATE5_IDENTITY %s=%r want pin %r" % (key, ident_line.get(key), expected_pins.get(key)))
        for key, want in (("persistent_flag_a", "0"), ("persistent_flag_b", "1"),
                          ("direct_flag", "1"), ("parity_win_id", PARITY_WIN_ID)):
            if ident_line.get(key) != want:
                errors.append("W22_GATE5_IDENTITY %s=%r want %r" % (key, ident_line.get(key), want))
    iso_pre = None
    iso_post = None
    cache_iso = None
    post_cache = None
    restore = None
    post_sha = None
    stray_after = None
    warm_seed = None
    warm_intact = None
    arms_done = None
    win_done = None
    restore_start = False
    order = []
    ends = []
    arm_rc = {}
    cap_counts = {}
    met_counts = {}
    arm_verdicts = {}
    arm_json_checks = {}
    arm_cache = {}
    eff_cache = {}
    seed_ident = {}
    arm_env_lines = {}
    prod_chk = {}
    prod_arm = {}
    for ln in lines:
        if ln.startswith("RESTORE_START "):
            restore_start = True
        m = RE_PERF_START.match(ln)
        if m:
            order.append(m.group(1))
            arm = m.group(1)
            want_exp = expected_ident.get("exp", "")
            want_fork = expected_ident.get("fork", "")
            if os.path.normpath(m.group(4)) != os.path.normpath(want_exp):
                errors.append("arm %s exp=%r want %r" % (arm, m.group(4), want_exp))
            if os.path.normpath(m.group(5)) != os.path.normpath(want_fork):
                errors.append("arm %s fork=%r want %r" % (arm, m.group(5), want_fork))
        if RE_PERF_END.match(ln):
            ends.append(ln.split("_PERF_END")[0].split("=== ")[-1])
        m = RE_PERF_RC.match(ln)
        if m:
            arm_rc.setdefault(m.group(1), []).append(int(m.group(2)))
        m = RE_CAP_COUNTS.match(ln)
        if m:
            cap_counts.setdefault(m.group(1), []).append(tuple(int(m.group(i)) for i in (2, 3, 4, 5)))
        m = RE_MET_COUNTS.match(ln)
        if m:
            met_counts.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
        m = RE_ARM_VERDICT.match(ln)
        if m:
            arm_verdicts.setdefault(m.group(1), []).append((m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))))
        if ln.startswith("ARM_VERDICT ") and "verdict=FAIL" in ln:
            errors.append("ARM_VERDICT FAIL present: %s" % ln[:200])
        m = RE_ARM_JSON_CHECK.match(ln)
        if m:
            arm_json_checks.setdefault(m.group(1), []).append((m.group(2), int(m.group(3))))
        m = RE_ARM_CACHE.match(ln)
        if m:
            arm_cache.setdefault(m.group(1), []).append((m.group(2), int(m.group(3))))
        m = RE_EFF_CACHE.match(ln)
        if m:
            eff_cache.setdefault(m.group(1), []).append((int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))))
        m = RE_SEED_ID.match(ln)
        if m:
            seed_ident.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
        m = RE_ARM_ENV.match(ln)
        if m:
            arm_env_lines.setdefault(m.group(1), {})[m.group(2)] = m.group(3)
        m = RE_PROD_CHK.match(ln)
        if m:
            prod_chk.setdefault(m.group(1), []).append(int(m.group(2)))
        m = RE_PROD_ARM.match(ln)
        if m:
            prod_arm.setdefault(m.group(1), []).append(tuple(int(m.group(i)) for i in (2, 3, 4)))
        m = RE_ISO_PRE.match(ln)
        if m:
            iso_pre = m.group(1)
        m = RE_ISO_POST.match(ln)
        if m:
            iso_post = m.group(1)
        m = RE_CACHE_ISO.match(ln)
        if m:
            cache_iso = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", m.group(1)))
        m = RE_POST_CACHE.match(ln)
        if m:
            post_cache = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", m.group(1)))
        m = RE_RESTORE_DONE.match(ln)
        if m:
            restore = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", m.group(1)))
        m = RE_POST_SHA.match(ln)
        if m:
            post_sha = (int(m.group(1)), int(m.group(2)))
        m = RE_STRAY_AFTER.match(ln)
        if m:
            stray_after = int(m.group(1))
        m = RE_WARM_SEED.match(ln)
        if m:
            warm_seed = (m.group(1), int(m.group(2)), int(m.group(3)))
        m = RE_WARM_INTACT.match(ln)
        if m:
            warm_intact = int(m.group(1))
        m = RE_ARMS_DONE.match(ln)
        if m:
            arms_done = tuple(int(m.group(i)) for i in (1, 2, 3, 4))
        m = RE_WIN_DONE.match(ln)
        if m:
            win_done = tuple(int(m.group(i)) for i in (1, 2, 3, 4, 5, 6, 7, 8))
    if order != list(ARMS):
        errors.append("arm execution order=%r want %r" % (order, list(ARMS)))
    if ends != list(ARMS):
        errors.append("PERF_END arm order=%r want %r" % (ends, list(ARMS)))
    if iso_pre != "1":
        errors.append("ISOLATION_VERIFY_PRE fork=%r want 1" % (iso_pre,))
    if iso_post != "1":
        errors.append("ISOLATION_VERIFY fork=%r want 1" % (iso_post,))
    if not cache_iso:
        errors.append("missing CACHE_ISOLATION line")
    else:
        ctx["cache_iso"] = cache_iso
        for key in ("prod_dj_new_total", "prod_dj_removed_total", "prod_dj_tmp_new_total",
                    "prod_dj_tmp_removed_total", "prod_tilelang_new_total", "prod_tilelang_removed_total"):
            if cache_iso.get(key) != "0":
                errors.append("CACHE_ISOLATION %s=%r want 0" % (key, cache_iso.get(key)))
        if "prod_dj_new_tn" in cache_iso and cache_iso.get("prod_dj_new_tn") != "0":
            errors.append("CACHE_ISOLATION prod_dj_new_tn=%r want 0" % cache_iso.get("prod_dj_new_tn"))
    if not post_cache:
        errors.append("missing POST_RESTORE_CACHE line")
    else:
        if post_cache.get("new_total") != "0" or post_cache.get("new_tn") != "0":
            errors.append("POST_RESTORE_CACHE new_total=%r new_tn=%r want 0/0" % (
                post_cache.get("new_total"), post_cache.get("new_tn")))
    if not restore_start:
        errors.append("missing RESTORE_START")
    if not restore:
        errors.append("missing RESTORE_DONE")
    else:
        ctx["restore"] = restore
        if restore.get("ok") != "1":
            errors.append("RESTORE_DONE ok=%r want 1" % restore.get("ok"))
        if restore.get("active") != "active":
            errors.append("RESTORE_DONE active=%r want active" % restore.get("active"))
        if restore.get("nrestarts") != "0":
            errors.append("RESTORE_DONE nrestarts=%r want 0" % restore.get("nrestarts"))
        if restore.get("npu_ok") != "8":
            errors.append("RESTORE_DONE npu_ok=%r want 8" % restore.get("npu_ok"))
        if not str(restore.get("mainpid", "")).isdigit():
            errors.append("RESTORE_DONE mainpid=%r not numeric" % restore.get("mainpid"))
    if post_sha != (len(PIN_LABELS), 0):
        errors.append("POST_RESTORE_SHA_OK labels/mismatches=%r want (%d,0)" % (post_sha, len(PIN_LABELS)))
    if stray_after != 0:
        errors.append("STRAY_AFTER count=%r want 0" % stray_after)
    if warm_seed is None:
        errors.append("missing WARM_SEED line")
    else:
        if expected_ident.get("warm_seed_src") and os.path.normpath(warm_seed[0]) != os.path.normpath(expected_ident["warm_seed_src"]):
            errors.append("WARM_SEED src=%r want %r" % (warm_seed[0], expected_ident["warm_seed_src"]))
        try:
            want_files = int(expected_ident.get("warm_seed_files", "0"))
        except ValueError:
            want_files = 0
        if want_files <= 0 or warm_seed[1] != want_files:
            errors.append("WARM_SEED files=%d want %d" % (warm_seed[1], want_files))
    if warm_intact != 1:
        errors.append("WARM_SEED_INTACT ok=%r want 1" % warm_intact)
    if arms_done != (0, 0, 0, 0):
        errors.append("W22_GATE5_ABBA_ARMS_DONE rc=%r want 0/0/0/0" % (arms_done,))
    if win_done is None:
        errors.append("missing W22_GATE5_ABBA_WINDOW_DONE")
    elif win_done != (0, 0, 0, 0, 1, 1, 1, 1):
        errors.append("W22_GATE5_ABBA_WINDOW_DONE fields=%r want arms 0/0/0/0 cache_ok=1 verify=1 restore_ok=1 post_cache_ok=1" % (win_done,))
    # per-arm window-level lines
    for arm in ARMS:
        if arm_rc.get(arm) != [0]:
            errors.append("PERF_RC %s=%r want [0]" % (arm, arm_rc.get(arm)))
        if cap_counts.get(arm) != [(8, 8, 0, 0)]:
            errors.append("CAP_COUNTS %s=%r want [(8,8,0,0)]" % (arm, cap_counts.get(arm)))
        if met_counts.get(arm) != [(8, 0)]:
            errors.append("METRICS_COUNTS %s=%r want [(8,0)]" % (arm, met_counts.get(arm)))
        if arm_verdicts.get(arm) != [("PASS", 0, 8, 8)]:
            errors.append("ARM_VERDICT %s=%r want PASS rc=0 cap_pass=8/8" % (arm, arm_verdicts.get(arm)))
        if arm_json_checks.get(arm) != [("PASS", 0)]:
            errors.append("ARM_JSON_CHECK %s=%r want PASS errors=0" % (arm, arm_json_checks.get(arm)))
        if prod_chk.get(arm) != [0]:
            errors.append("PROD_CACHE_CHECK %s=%r want [0]" % (arm, prod_chk.get(arm)))
        if prod_arm.get(arm) != [(0, 0, 0)]:
            errors.append("PROD_CACHE_ARM %s=%r want (0,0,0)" % (arm, prod_arm.get(arm)))
        want_cache_root = os.path.normpath(os.path.join(window_dir, arm, "cache", "deepinfer"))
        got_ac = arm_cache.get(arm) or []
        if len(got_ac) != 1 or os.path.normpath(got_ac[0][0]) != want_cache_root or got_ac[0][1] <= 0:
            errors.append("ARM_CACHE %s=%r want dir=%s files>0" % (arm, got_ac, want_cache_root))
        got_eff = eff_cache.get(arm) or []
        if len(got_eff) != 1:
            errors.append("ARM_EFFECTIVE_CACHE %s=%r want exactly 1" % (arm, got_eff))
        else:
            ok_flag, root, nlines, ndistinct = got_eff[0]
            if ok_flag != 1 or os.path.normpath(root) != want_cache_root or nlines < 1 or ndistinct != 1:
                errors.append("ARM_EFFECTIVE_CACHE %s=%r want ok=1 root=%s lines>=1 distinct=1" % (arm, got_eff[0], want_cache_root))
        got_seed = seed_ident.get(arm) or []
        if len(got_seed) != 1 or got_seed[0][0] != 1 or got_seed[0][1] <= 0:
            errors.append("ARM_SEED_IDENTICAL %s=%r want identical=1 files>0" % (arm, got_seed))
        aenv = arm_env_lines.get(arm) or {}
        want_exp = expected_ident.get("exp", "")
        want_fork = expected_ident.get("fork", "")
        pp = aenv.get("PYTHONPATH")
        if pp is None:
            errors.append("ARM_ENV %s missing PYTHONPATH" % arm)
        else:
            parts = pp.split(":")
            want_pp = [
                os.path.normpath(want_fork),
                os.path.normpath(os.path.join(want_exp, "vendor", "DeepSelect")),
                os.path.normpath(want_exp),
            ]
            if len(parts) < 3 or [os.path.normpath(p) for p in parts[:3]] != want_pp:
                errors.append("ARM_ENV %s PYTHONPATH prefix=%r want %r" % (arm, parts[:3], want_pp))
        checks_env = {
            "UB950_UB_FORK": lambda v: v == want_fork,
            "DEEPINFER_JIT_CACHE_DIR": lambda v: os.path.normpath(v) == want_cache_root,
            "DEEPINFER_PCIE_ENGRAM": lambda v: v == "1",
            "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE": lambda v: v == "1",
            "DEEPINFER_DP_GRAPH_CONSENSUS": lambda v: v == "auto",
        }
        for key, fn in checks_env.items():
            if key not in aenv:
                errors.append("ARM_ENV %s missing %s" % (arm, key))
            elif not fn(aenv[key]):
                errors.append("ARM_ENV %s %s=%r failed check" % (arm, key, aenv[key]))
        if "UB950_EP_COMBINE_DIRECT" not in aenv:
            errors.append("ARM_ENV %s missing UB950_EP_COMBINE_DIRECT" % arm)
        elif aenv["UB950_EP_COMBINE_DIRECT"] != DIRECT_FLAG_BY_ARM[arm]:
            errors.append("ARM_ENV %s UB950_EP_COMBINE_DIRECT=%r want %r" % (
                arm, aenv["UB950_EP_COMBINE_DIRECT"], DIRECT_FLAG_BY_ARM[arm]))
        if "UB950_EP_COMB_FINAL_PERSISTENT" not in aenv:
            errors.append("ARM_ENV %s missing UB950_EP_COMB_FINAL_PERSISTENT" % arm)
        elif aenv["UB950_EP_COMB_FINAL_PERSISTENT"] != PERSIST_FLAG_BY_ARM[arm]:
            errors.append("ARM_ENV %s UB950_EP_COMB_FINAL_PERSISTENT=%r want %r" % (
                arm, aenv["UB950_EP_COMB_FINAL_PERSISTENT"], PERSIST_FLAG_BY_ARM[arm]))
        if "DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD" not in aenv or aenv.get("DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD") != "<unset>":
            errors.append("ARM_ENV %s DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD=%r want <unset>" % (arm, aenv.get("DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD")))
    # verdicts/stray files
    vpath = os.path.join(window_dir, "verdicts.txt")
    expected_v = ["ARM_VERDICT label=%s verdict=PASS rc=0 cap_pass=8/8" % a for a in ARMS]
    if not os.path.isfile(vpath):
        errors.append("missing verdicts.txt")
    else:
        got_v = [ln.strip() for ln in read_lines(vpath) if ln.strip()]
        if sorted(got_v) != sorted(expected_v):
            errors.append("verdicts.txt lines=%r want %r" % (got_v, expected_v))
    spath = os.path.join(window_dir, "stray_before.txt")
    if not os.path.isfile(spath):
        errors.append("missing stray_before.txt")
    else:
        txt = open(spath, "r", encoding="utf-8", errors="replace").read().strip()
        if txt:
            errors.append("stray_before.txt non-empty: %r" % txt[:200])
    # loads
    loads = []
    for ln in lines:
        for m in RE_LOAD.finditer(ln):
            loads.append(float(m.group(1)))
    ctx["loads"] = loads
    if not loads:
        errors.append("window.log missing loadavg samples")
    else:
        mx = max(loads)
        ctx["load_max_1m"] = mx
        try:
            ceiling = float(expected_ident.get("load_max", LOAD_MAX_DEFAULT))
        except ValueError:
            ceiling = LOAD_MAX_DEFAULT
        if mx > ceiling:
            errors.append("loadavg_1m max %.2f exceeds ceiling %.1f" % (mx, ceiling))
            ctx["load_status"] = "FAIL"
        elif mx > LOAD_RECOMMENDED:
            warnings.append("loadavg_1m max %.2f exceeds recommended %.1f (ceiling %.1f)" % (mx, LOAD_RECOMMENDED, ceiling))
            ctx["load_status"] = "WARN"
        else:
            ctx["load_status"] = "OK"
    # arm artifacts
    rows = {}
    for arm in ARMS:
        row = None
        try:
            row = check_arm_artifacts(window_dir, arm, expected_ident, errors, include_env=True)
        except Exception as exc:
            errors.append("%s: artifact check crashed: %r" % (arm, exc))
        if row is not None:
            rows[arm] = row
    roots = []
    for arm in ARMS:
        roots.append(os.path.normpath(os.path.join(window_dir, arm, "cache", "deepinfer")))
    if len(set(roots)) != 4:
        errors.append("arm cache roots not distinct: %r" % roots)
    for arm, root in zip(ARMS, roots):
        if root == os.path.normpath(os.path.join(window_dir, "warm-seed")):
            errors.append("%s: cache root points at warm-seed" % arm)
    ctx["errors_before_numeric"] = list(errors)
    if len(rows) == 4:
        steps = {arm: rows[arm]["step_ms"] for arm in ARMS}
        rec = evaluate_numeric(steps)
        ctx["arms"] = {arm: rows[arm] for arm in ARMS}
        return finish_decision(window_dir, errors, warnings, ctx, rec, out_json, win_id, expected_pins, expected_ident, quiet=quiet)
    return finish_decision(window_dir, errors, warnings, ctx, None, out_json, win_id, expected_pins, expected_ident, quiet=quiet)


def finish_decision(window_dir, errors, warnings, ctx, rec, out_json=None, win_id=None, expected_pins=None, expected_ident=None, quiet=False):
    if rec is not None:
        verdict = "GATE_FAIL" if errors else rec["verdict"]
    else:
        verdict = "GATE_FAIL"
    overall = verdict
    window_verdict = "PASS" if verdict == "BENEFIT" else "FAIL"
    if verdict == "GATE_FAIL":
        rc = 3
    elif verdict == "BENEFIT":
        rc = 0
    elif verdict in ("DRIFT_FAIL", "REGRESSION"):
        rc = 1
    else:
        rc = 4
    raw = rec.get("_raw") if rec else None
    public_rec = None
    if rec:
        public_rec = {k: v for k, v in rec.items() if k != "_raw"}
        public_rec["window_verdict"] = "PASS" if (verdict == "BENEFIT") else "FAIL"
        if verdict == "GATE_FAIL":
            public_rec["numeric_verdict"] = rec["verdict"]
            public_rec["verdict"] = "GATE_FAIL"
    if raw:
        decision_line = (
            "W22_GATE5_ABBA verdict=%s A1=%.4f B1=%.4f B2=%.4f A2=%.4f A_mean=%.4f B_mean=%.4f "
            "savings_ms=%+.4f savings_pct=%+.3f driftA=%.3f%% driftB=%.3f%% floor_ms=%.4f "
            "pair1=%+.4f pair2=%+.4f tok_s_A=%.2f tok_s_B=%.2f errors=%d"
            % (verdict, raw["a1"], raw["b1"], raw["b2"], raw["a2"], raw["a_mean"], raw["b_mean"],
               raw["savings_ms"], raw["savings_pct"], raw["drift_a"], raw["drift_b"], raw["floor_ms"],
               raw["pair1"], raw["pair2"], rec["tok_s_A"], rec["tok_s_B"], len(errors)))
    else:
        decision_line = (
            "W22_GATE5_ABBA verdict=%s A1=NA B1=NA B2=NA A2=NA A_mean=NA B_mean=NA "
            "savings_ms=NA savings_pct=NA driftA=NA driftB=NA floor_ms=NA pair1=NA pair2=NA errors=%d"
            % (verdict, len(errors)))
    decision = {
        "schema": "w22_gate5_abba_decision_v1",
        "candidate": CANDIDATE,
        "candidate_only": True,
        "overall": overall,
        "verdict": verdict,
        "window_verdict": window_verdict,
        "N": 32,
        "win_id": (win_id or (expected_ident or {}).get("win_id") or ""),
        "window_dir": window_dir,
        "decision_line": decision_line,
        "verdict_line": decision_line,
        "thresholds": {
            "N": 32,
            "drift_max_pct": DRIFT_MAX_PCT,
            "floor_abs_ms": FLOOR_ABS_MS,
            "floor_rel_pct": FLOOR_REL_PCT,
            "min_savings_pct": MIN_SAVINGS_PCT,
            "require_same_positive_pairs": True,
            "no_2x_drift_condition": True,
            "direct_flag": "1",
            "persistent_flag_A": "0",
            "persistent_flag_B": "1",
            "sign_convention": "savings_ms = A_mean - B_mean (positive => B/persistent faster)",
        },
        "results": {"32": public_rec} if public_rec else {},
        "errors": list(errors),
        "warnings": list(warnings),
        "arms": ctx.get("arms", {}),
        "sha": ctx.get("sha", {}),
        "restore": ctx.get("restore", {}),
        "cache_iso": ctx.get("cache_iso", {}),
        "loads_1m": ctx.get("loads", []),
        "load_max_1m": ctx.get("load_max_1m"),
        "load_status": ctx.get("load_status"),
        "identity": {
            "exp": (expected_ident or {}).get("exp"),
            "fork": (expected_ident or {}).get("fork"),
            "model": (expected_ident or {}).get("model"),
            "gate5": (expected_ident or {}).get("gate5"),
            "warm_seed_src": (expected_ident or {}).get("warm_seed_src"),
            "warm_seed_files": (expected_ident or {}).get("warm_seed_files"),
            "direct_flag": (expected_ident or {}).get("direct_flag"),
            "persistent_flag_A": (expected_ident or {}).get("persistent_flag_a"),
            "persistent_flag_B": (expected_ident or {}).get("persistent_flag_b"),
            "parity_win_id": (expected_ident or {}).get("parity_win_id"),
        },
        "parity_evidence": {
            "win_id": (expected_ident or {}).get("parity_win_id"),
            "window_log_sha256": (expected_pins or {}).get("parity_window_log"),
            "compare_json_sha256": (expected_pins or {}).get("parity_compare_json"),
            "fork_identity_sha256": (expected_pins or {}).get("parity_fork_identity"),
        },
        "pins": expected_pins or {},
        "exit_code": rc,
    }
    if out_json:
        try:
            parent = os.path.dirname(os.path.abspath(out_json))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = out_json + ".tmp.%d" % os.getpid()
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(decision, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, out_json)
        except Exception as exc:
            print("W22_GATE5_ABBA_ERROR cannot write decision json: %r" % (exc,))
    if not quiet:
        for err in errors:
            print("W22_GATE5_ABBA_ERROR %s" % err)
        for warn in warnings:
            print("W22_GATE5_ABBA_WARNING %s" % warn)
        print(decision_line)
        print("W22_GATE5_ABBA_DECISION overall=%s verdict=%s window_verdict=%s errors=%d warnings=%d exit=%d" % (
            overall, verdict, window_verdict, len(errors), len(warnings), rc))
    return rc, decision


def run_check_arm(window_dir, arm, quiet=False):
    errors = []
    _, ident = load_expected(window_dir, errors)
    check_arm_artifacts(window_dir, arm, ident, errors, include_env=True)
    if not quiet:
        for err in errors:
            print("ARM_JSON_ERROR %s: %s" % (arm, err))
        verdict = "PASS" if not errors else "FAIL"
        print("ARM_JSON_CHECK label=%s verdict=%s errors=%d" % (arm, verdict, len(errors)))
    return (0 if not errors else 1), errors


# ------------------------------- selftest -------------------------------
def _sha(tag):
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _fixture_arm_json(arm, step):
    tok = round(32 * 1000.0 / step, 1)
    walls = [[step for _ in range(16)] for _ in range(3)]
    report = {
        "capA": 98304, "capB": 24576, "cap_margin": 32, "cap_policy": "tiered",
        "cap_sigma": 8.0, "cap_tiers": CAP_TIERS, "hidden": 5120,
        "last_cap_tier": "cap6", "last_capacity": 12, "last_fast_tn": False,
        "last_m_pad_max": 3328, "last_m_recv": 95, "last_n": 192,
        "num_max_tokens_per_rank": 2048, "num_topk": 6, "watch_overflow": True,
    }
    return {
        "generated_at": "2026-12-17 00:00:00 +0800",
        "host": "fixture",
        "script": "examples/experiments_pcie_metrics.py",
        "mode": "w22abba_%s_n32" % arm,
        "protocol": {
            "K": 16, "repeats": 3, "long_tokens_chars": 200,
            "cudagraph_batch_size_interval": None,
            "zero_overhead_scheduling": "1", "prefill_attempt_interval": "1",
            "nextn": "0", "eplb": 0,
        },
        "config": {
            "ep": 8, "dp_size": 8, "batch": 2048, "max_model_len": 32768,
            "max_num_seqs": 32, "gpu_mem": 0.85, "ub_ep": "1", "pcie_ep": "0",
            "prompt_tokens_short": 1, "prompt_tokens_long": 96,
        },
        "ladder": [{
            "N": 32,
            "prefill_step_ms_short": 254.2, "prefill_step_ms_long": 1826.5,
            "prefill_tok_s": 1933.37, "ttft_ms_direct": 1826.5,
            "decode_step_ms": step,
            "decode_tok_s_user": round(1000.0 / step, 3),
            "decode_tok_s_whole_node": tok,
            "samples": {
                "prefill_short_ms": [254.2, 254.2, 254.2],
                "prefill_long_ms": [1826.5, 1826.5, 1826.5],
                "prefill_long_step_counts": [3, 3, 3],
                "prefill_long_step_detail": [[], [], []],
                "decode_walls_median_ms": [step, step, step],
                "decode_walls_min_ms": [step, step, step],
                "decode_walls_max_ms": [step, step, step],
                "decode_walls_all_ms": walls,
                "decode_steps_per_rep": [16, 16, 16],
            },
            "capacity_overflow": {
                "rank": 0, "n_buffers": 1, "capacity": 0, "pad": 0, "bad_meta": 0,
                "buffers": [{"capacity": 0, "pad": 0, "bad_meta": 0, "bad_combine": 0, "bad_wait": 0}],
                "path": {
                    "required": False, "fast_tn_env_enabled": True, "fast_env_enabled": True,
                    "report": [report],
                    "static_cache_TN": [dict(GEOM_T32)],
                    "checks": [], "ok": True,
                },
                "gate": "PASS",
            },
        }],
        "updated_at": "2026-12-17 00:00:00 +0800",
        "capacity_gate": {
            "verdict": "PASS", "rank": 0, "require_fast_tn": False,
            "cap_sigma_env": None, "cap_margin_env": None,
            "fast_tn_env": "1", "fast_tn_enabled": True,
            "fast_env": "1", "fast_env_enabled": True, "failures": [],
        },
    }


def _fixture_arm_log(arm, step, window_dir):
    cache_root = os.path.normpath(os.path.join(window_dir, arm, "cache", "deepinfer"))
    tok = round(32 * 1000.0 / step, 1)
    report = {
        "capA": 98304, "capB": 24576, "cap_margin": 32, "cap_policy": "tiered",
        "cap_sigma": 8.0, "cap_tiers": CAP_TIERS, "hidden": 5120,
        "last_cap_tier": "cap6", "last_capacity": 12, "last_fast_tn": False,
        "last_m_pad_max": 3328, "last_m_recv": 95, "last_n": 192,
        "num_max_tokens_per_rank": 2048, "num_topk": 6, "watch_overflow": True,
    }
    cache_entry = {
        "C": 224, "K": 6, "T": 32, "cap_margin": 124, "cap_sigma": 8.0,
        "cap_tier": "margin124", "fast_t1": False, "fast_tn": True,
        "m_recv": 896, "n": 192,
    }
    cache_json = json.dumps({"('npu:0', 32, 6, 416, 64, 5120)": cache_entry}, sort_keys=True)
    report_json = json.dumps(report, sort_keys=True)
    lines = []
    for rank in range(8):
        lines.append("INFO jit_cache_root='%s' warmup_suffix=':%s/test_warmup:%s/history_warmup'" % (cache_root, cache_root, cache_root))
    for rank in range(8):
        info = {
            "rank": rank, "gate": "PASS", "n_buffers": 1, "capacity": 0, "pad": 0, "bad_meta": 0,
            "buffers": [{"capacity": 0, "pad": 0, "bad_meta": 0, "bad_combine": 0, "bad_wait": 0}],
            "path": {
                "checks": [], "fast_env_enabled": True, "fast_tn_env_enabled": True, "ok": True,
                "required": False, "report": [report], "static_cache_TN": [dict(GEOM_T32)],
            },
        }
        lines.append("CAP_GATE_CHECK rank=%d N=32 info=%s" % (rank, json.dumps(info, sort_keys=True)))
        lines.append("CAP_REPORT rank=%d N=32 idx=0 report=%s cache=%s" % (rank, report_json, cache_json))
        lines.append("CAP_GATE_FINAL rank=%d verdict=PASS failures=[]" % rank)
        lines.append("METRICS_RESULT verdict=PASS mode=w22abba_%s_n32 rows=1" % arm)
    lines.append("METRICS_ROW mode=w22abba_%s_n32 N=32 prefill_tok_s=1933.37 decode_step_ms=%.3f decode_tok_s_user=%.2f decode_tok_s_whole_node=%.1f ttft_ms=1826.6 K_steps=[16, 16, 16]" % (
        arm, step, 1000.0 / step, tok))
    return "\n".join(lines) + "\n"


def _fixture_env(arm, window_dir, ident, pins):
    exp = ident["exp"]
    fork = ident["fork"]
    cache_parent = os.path.normpath(os.path.join(window_dir, arm, "cache"))
    cache_root = os.path.join(cache_parent, "deepinfer")
    meta = "label=%s exp=%s fork=%s" % (arm, exp, fork)
    vals = {
        "PYTHONPATH": "%s:%s/vendor/DeepSelect:%s:/usr/local/lib" % (fork, exp, exp),
        "UB950_UB_FORK": fork,
        "EXP": exp, "FORK": fork, "EXP_ROOT": "/remote/iso", "EXP_LABEL": arm,
        "OUT": os.path.join(cache_parent, "noop"),
        "DEEPINFER_PCIE_FALLBACK": "1", "DEEPINFER_PCIE_ENGRAM": "1",
        "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE": "1", "DEEPINFER_PCIE_EP": "0",
        "DEEPINFER_PCIE_EP_STATIC": "0", "DEEPINFER_UB_EP": "1",
        "DEEPINFER_ENFORCE_EAGER": "0", "DEEPINFER_DISABLE_SYNC_GUARD": "1",
        "DEEPINFER_USE_NEXTN_DECODE": "0", "DEEPINFER_INDEX_ATTN_MEMORY_LIMIT": "16777216",
        "DEEPINFER_ZERO_OVERHEAD_SCHEDULING": "1", "DEEPINFER_PREFILL_ATTEMPT_INTERVAL": "1",
        "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL": "1", "DEEPINFER_LOGGING_INTERVAL_STEP": "1000000",
        "DEEPINFER_DP_GRAPH_CONSENSUS": "auto",
        "UB950_EP_CAP_POLICY": "tiered", "UB950_EP_FAST": "1", "UB950_EP_FAST_TN": "1",
        "UB950_EP_OVERFLOW_WATCH": "1", "UB950_EP_COMBINE_DIRECT": DIRECT_FLAG_BY_ARM[arm],
        "UB950_EP_COMB_FINAL_PERSISTENT": PERSIST_FLAG_BY_ARM[arm],
        "ASCEND_GLOBAL_LOG_LEVEL": "2", "HOME": "/home/mch", "WORLD_SIZE": "1", "RANK": "0",
        "MASTER_ADDR": "127.0.0.1", "PYTHONDONTWRITEBYTECODE": "1",
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "DEEPINFER_JIT_CACHE_DIR": cache_root,
        "TILELANG_CACHE_DIR": os.path.join(cache_root, "tilelang"),
        "DG_JIT_CACHE_DIR": os.path.join(cache_root, "deep_gemm"),
        "EP_JIT_CACHE_DIR": os.path.join(cache_root, "deep_ep"),
        "JIT_CACHE_DIR": os.path.join(cache_root, "deep_ep"),
        "DEEPINFER_TORCH_PROFILER_DIR": os.path.join(cache_parent, "prof"),
        "TMPDIR": os.path.join(cache_parent, "tmp"),
        "XDG_CACHE_HOME": os.path.join(cache_parent, "xdg"),
    }
    for key in UNSET_ENV:
        vals.setdefault(key, "<unset>")
    lines = [meta]
    for key in sorted(vals):
        lines.append("%s=%s" % (key, vals[key]))
    return "\n".join(lines) + "\n"


def make_fixture(root, steps, json_hook=None, log_hook=None, window_hook=None, env_hook=None, ident_hook=None, pins_hook=None, cache_hook=None):
    win_id = "20261217-000000"
    window_dir = os.path.join(root, win_id)
    os.makedirs(window_dir, exist_ok=True)
    warm = os.path.join(window_dir, "warm-seed")
    _write(os.path.join(warm, "dummy.txt"), "seed\n")
    h = hashlib.sha256(b"seed\n").hexdigest()
    manifest = "%s  ./dummy.txt\n" % h
    _write(os.path.join(window_dir, "warm-seed.sha256"), manifest)
    pins = {}
    for i, key in enumerate(PIN_LABELS):
        pins[key] = _sha("pin:%s" % key)
    pins["gate5"] = _sha("gate5")
    pins["warm_seed_manifest"] = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    ident = {
        "exp": "/remote/iso/DeepInfer-exp-engram",
        "fork": "/remote/fork/DeepEP-direct-visfix2-persistent",
        "gate5": pins["gate5"],
        "prod": "/home/mch/dev/DeepInfer",
        "model": "/remote/models/DeepSeek-V4.1-Flash-1214",
        "out": window_dir,
        "win_id": win_id,
        "load_max": "32",
        "warm_seed_src": "/remote/warm/seed",
        "warm_seed_files": "1",
        "direct_flag": "1",
        "persistent_flag_a": "0",
        "persistent_flag_b": "1",
        "parity_win_id": PARITY_WIN_ID,
    }
    if pins_hook:
        pins_hook(pins)
    if ident_hook:
        ident_hook(ident)
    _write(os.path.join(window_dir, "expected_pins.txt"), "".join("%s=%s\n" % (k, pins[k]) for k in sorted(pins)))
    _write(os.path.join(window_dir, "expected_identity.txt"), "".join("%s=%s\n" % (k, ident[k]) for k in sorted(ident)))
    lines = [
        "LOCK_OK 2026-12-17T00:00:00+08:00 lock=/remote/window.lock",
        "W22_GATE5_ABBA_WINDOW_START 2026-12-17T00:00:00+08:00 win=%s nproc=256 load=4.10 5.20 6.30 out=%s" % (win_id, window_dir),
        "W22_GATE5_IDENTITY exp=%s fork=%s gate5=%s engram_peng=%s fork_py=%s fork_header=%s warm_seed_manifest=%s persistent_flag_a=0 persistent_flag_b=1 direct_flag=1 parity_win_id=%s parity_window_log_sha=%s" % (
            ident["exp"], ident["fork"], ident["gate5"], pins["engram_peng"], pins["fork_py"],
            pins["fork_header"], pins["warm_seed_manifest"], PARITY_WIN_ID, pins["parity_window_log"]),
        "ISO_SCRIPTS env_exp_sha=%s verify_sha=%s" % (_sha("env"), _sha("verify")),
        "PROD_CACHE_SNAPSHOT dj_cache_dirs=100 dj_tmp_dirs=20 tilelang_files=50",
    ]
    for label in PIN_LABELS:
        lines.append("SHA_OK %s %s" % (label, pins[label]))
    lines += [
        "ISOLATION_VERIFY_PRE fork=1",
        "PREFLIGHT_OK 2026-12-17T00:00:01+08:00",
        "SERVICE_STOPPED 2026-12-17T00:00:01+08:00 state=inactive npu_ok=8",
        "WARM_SEED src=/remote/warm/seed files=1 kb=1",
        "WARM_SEED_INTACT ok=1",
    ]
    for arm in ARMS:
        arm_dir = os.path.join(window_dir, arm)
        os.makedirs(arm_dir, exist_ok=True)
        cache_ep = os.path.join(arm_dir, "cache", "deepinfer", "deep_ep", "cache")
        _write(os.path.join(cache_ep, "ub_signal_auto.dummy", "x"), "x\n")
        for kname in DIRECT_KERNELS:
            sub = kname + ".dummy"
            if kname == "ub_tn_combine_final_direct":
                sub = KERNEL_DIR_DIRECT
            elif kname == "ub_tn_combine_final_direct_persistent":
                sub = KERNEL_DIR_PERSISTENT
            _write(os.path.join(cache_ep, sub, "x"), "x\n")
        if cache_hook:
            cache_hook(arm, cache_ep)
        exp = ident["exp"]
        fork = ident["fork"]
        cache_root = os.path.normpath(os.path.join(window_dir, arm, "cache", "deepinfer"))
        step = steps[arm]
        jd = _fixture_arm_json(arm, step)
        if json_hook:
            json_hook(arm, jd)
        _write(os.path.join(arm_dir, "perf_n32.json"), json.dumps(jd, indent=2, sort_keys=True) + "\n")
        lg = _fixture_arm_log(arm, step, window_dir)
        if log_hook:
            lg = log_hook(arm, lg)
        _write(os.path.join(arm_dir, "perf_n32.log"), lg)
        envt = _fixture_env(arm, window_dir, ident, pins)
        if env_hook:
            envt = env_hook(arm, envt)
        _write(os.path.join(arm_dir, "env.txt"), envt)
        _write(os.path.join(arm_dir, "env_check.txt"), "ENV_CHECK_OK label=%s exp=%s fork=%s\n" % (arm, exp, fork))
        _write(os.path.join(arm_dir, "env_check_ok.txt"), "ENV_CHECK_OK label=%s exp=%s fork=%s\n" % (arm, exp, fork))
        _write(os.path.join(arm_dir, "seed_copy.sha256"), manifest)
        lines += [
            "ARM_CACHE label=%s dir=%s files=1" % (arm, cache_root),
            "ARM_SEED_IDENTICAL label=%s identical=1 files=1" % arm,
            "=== %s_PERF 2026-12-17T00:00:02+08:00 load=4.10 5.20 6.30 exp=%s fork=%s" % (arm, exp, fork),
            "ARM_ENV label=%s PYTHONPATH=%s:%s/vendor/DeepSelect:%s:/usr/local/lib" % (arm, fork, exp, exp),
            "ARM_ENV label=%s UB950_UB_FORK=%s" % (arm, fork),
            "ARM_ENV label=%s DEEPINFER_JIT_CACHE_DIR=%s" % (arm, cache_root),
            "ARM_ENV label=%s DEEPINFER_PCIE_ENGRAM=1" % arm,
            "ARM_ENV label=%s DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1" % arm,
            "ARM_ENV label=%s DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD=<unset>" % arm,
            "ARM_ENV label=%s UB950_EP_COMBINE_DIRECT=1" % arm,
            "ARM_ENV label=%s UB950_EP_COMB_FINAL_PERSISTENT=%s" % (arm, PERSIST_FLAG_BY_ARM[arm]),
            "ARM_ENV label=%s DEEPINFER_DP_GRAPH_CONSENSUS=auto" % arm,
            "PERF_RC label=%s rc=0 2026-12-17T00:00:03+08:00 load=4.10 5.20 6.30" % arm,
            "ARM_EFFECTIVE_CACHE label=%s ok=1 root=%s lines=8 distinct=1" % (arm, cache_root),
            "ARM_CACHE_NEW label=%s before=1 after=1 delta=0" % arm,
            "ARM_CACHE_TN label=%s entries=5" % arm,
            "CAP_COUNTS label=%s all=8 pass=8 fail=0 metrics_fail=0" % arm,
            "METRICS_COUNTS label=%s pass=8 fail=0" % arm,
            "PROD_CACHE_CHECK label=%s prod_dj_new_total=0" % arm,
            "PROD_CACHE_ARM label=%s prod_dj_new_total=0 prod_dj_tmp_new_total=0 prod_tilelang_new_total=0" % arm,
            "ARM_JSON_CHECK label=%s verdict=PASS errors=0" % arm,
            "ARM_VERDICT label=%s verdict=PASS rc=0 cap_pass=8/8" % arm,
            "=== %s_PERF_END 2026-12-17T00:00:03+08:00 load=4.10 5.20 6.30" % arm,
        ]
    lines += [
        "W22_GATE5_ABBA_ARMS_DONE 2026-12-17T00:00:04+08:00 rc=0/0/0/0",
        "RESTORE_START 2026-12-17T00:00:04+08:00",
        "SERVICE_READY 2026-12-17T00:00:05+08:00 {\"ok\":true,\"engine\":\"ready\"}",
        "RESTORE_DONE ok=1 active=active mainpid=12345 nrestarts=0 npu_ok=8 2026-12-17T00:00:05+08:00",
        "CACHE_ISOLATION prod_dj_new_total=0 prod_dj_removed_total=0 prod_dj_tmp_new_total=0 prod_dj_tmp_removed_total=0 prod_tilelang_new_total=0 prod_tilelang_removed_total=0 prod_dj_new_tn=0",
        "POST_RESTORE_CACHE new_total=0 new_tn=0 harness_removed=1 cache_post_ok=1",
        "STRAY_AFTER count=0",
        "ISOLATION_VERIFY fork=1",
        "POST_RESTORE_SHA_OK labels=%d mismatches=0" % len(PIN_LABELS),
        "W22_GATE5_ABBA_WINDOW_DONE 2026-12-17T00:00:06+08:00 arms_rc=0/0/0/0 cache_ok=1 verify=1 restore_ok=1 post_cache_ok=1",
    ]
    if window_hook:
        lines = window_hook(lines)
    _write(os.path.join(window_dir, "window.log"), "\n".join(lines) + "\n")
    _write(os.path.join(window_dir, "verdicts.txt"), "".join("ARM_VERDICT label=%s verdict=PASS rc=0 cap_pass=8/8\n" % a for a in ARMS))
    _write(os.path.join(window_dir, "stray_before.txt"), "")
    return window_dir


def run_selftest():
    cases = []

    def check(name, want_overall, want_rc, steps=None, **hooks):
        steps = steps or {"A1": 64.60, "B1": 62.40, "B2": 62.60, "A2": 64.70}
        with tempfile.TemporaryDirectory(prefix="w22-persistent-abba-selftest-") as tmp:
            wdir = make_fixture(tmp, steps, **hooks)
            rc, decision = evaluate_window(wdir, quiet=True)
            ok = (decision["overall"] == want_overall and rc == want_rc)
            if want_overall == "BENEFIT":
                r32 = decision.get("results", {}).get("32", {})
                ok = ok and decision["window_verdict"] == "PASS" and r32.get("verdict") == "BENEFIT"
                ok = ok and r32.get("required_savings_ms") == r32.get("floor_ms")
                ok = ok and decision.get("candidate") == "w2-2-combine-final-persistent" and decision.get("candidate_only") is True
            if not ok:
                print("  fixture errors: %r" % decision["errors"][:5])
            cases.append((name, ok, decision["overall"], rc, want_overall, want_rc))

    check("clean_benefit", "BENEFIT", 0)
    check("drift_fail", "DRIFT_FAIL", 1, steps={"A1": 64.60, "B1": 62.40, "B2": 62.60, "A2": 63.20})
    check("regression", "REGRESSION", 1, steps={"A1": 64.50, "B1": 66.00, "B2": 66.10, "A2": 64.60})
    check("inconclusive", "INCONCLUSIVE", 4, steps={"A1": 64.60, "B1": 64.40, "B2": 64.40, "A2": 64.62})
    check("benefit_boundary_drift", "BENEFIT", 0, steps={"A1": 64.80, "B1": 63.99, "B2": 64.00, "A2": 64.49})
    check("mixed_pair_dirs", "INCONCLUSIVE", 4, steps={"A1": 64.60, "B1": 64.50, "B2": 64.60, "A2": 64.40})
    check("savings_below_floor", "INCONCLUSIVE", 4, steps={"A1": 64.60, "B1": 63.98, "B2": 63.98, "A2": 64.62})

    def cap_hook(arm, data):
        if arm == "B2":
            data["capacity_gate"]["verdict"] = "FAIL"
            data["capacity_gate"]["failures"] = ["capacity_overflow"]
    check("capacity_fail", "GATE_FAIL", 3, json_hook=cap_hook)

    def shape_hook(arm, data):
        if arm == "A1":
            data["ladder"][0]["samples"]["decode_steps_per_rep"] = [15, 15, 15]
    check("shape_bad", "GATE_FAIL", 3, json_hook=shape_hook)

    def restore_hook(lines):
        return [ln.replace("RESTORE_DONE ok=1 ", "RESTORE_DONE ok=0 ") if ln.startswith("RESTORE_DONE ") else ln for ln in lines]
    check("restore_fail", "GATE_FAIL", 3, window_hook=restore_hook)

    def prod_hook(lines):
        out = []
        for ln in lines:
            if ln.startswith("PROD_CACHE_CHECK label=B1 "):
                ln = "PROD_CACHE_CHECK label=B1 prod_dj_new_total=1"
            if ln.startswith("PROD_CACHE_ARM label=B1 "):
                ln = "PROD_CACHE_ARM label=B1 prod_dj_new_total=1 prod_dj_tmp_new_total=0 prod_tilelang_new_total=0"
            out.append(ln)
        return out
    check("prod_cache_new", "GATE_FAIL", 3, window_hook=prod_hook)

    def env_hook(arm, text):
        if arm == "A2":
            text = re.sub(r"^DEEPINFER_JIT_CACHE_DIR=.*$", "DEEPINFER_JIT_CACHE_DIR=/home/mch/.dj/cache:/tmp/other", text, flags=re.M)
        return text
    check("wrong_cache_env", "GATE_FAIL", 3, env_hook=env_hook)

    def wrong_fork_env(arm, text):
        if arm == "B1":
            text = re.sub(r"^UB950_UB_FORK=.*$", "UB950_UB_FORK=/remote/fork/DeepEP-direct-visfix2", text, flags=re.M)
        return text
    check("wrong_fork_env", "GATE_FAIL", 3, env_hook=wrong_fork_env)

    def wrong_direct_b(arm, text):
        if arm == "B1":
            text = re.sub(r"^UB950_EP_COMBINE_DIRECT=.*$", "UB950_EP_COMBINE_DIRECT=0", text, flags=re.M)
        return text
    check("wrong_direct_flag_B", "GATE_FAIL", 3, env_hook=wrong_direct_b)

    def wrong_direct_a(arm, text):
        if arm == "A2":
            text = re.sub(r"^UB950_EP_COMBINE_DIRECT=.*$", "UB950_EP_COMBINE_DIRECT=0", text, flags=re.M)
        return text
    check("wrong_direct_flag_A", "GATE_FAIL", 3, env_hook=wrong_direct_a)

    def wrong_persist_b(arm, text):
        if arm == "B1":
            text = re.sub(r"^UB950_EP_COMB_FINAL_PERSISTENT=.*$", "UB950_EP_COMB_FINAL_PERSISTENT=0", text, flags=re.M)
        return text
    check("wrong_persistent_flag_B", "GATE_FAIL", 3, env_hook=wrong_persist_b)

    def wrong_persist_a(arm, text):
        if arm == "A2":
            text = re.sub(r"^UB950_EP_COMB_FINAL_PERSISTENT=.*$", "UB950_EP_COMB_FINAL_PERSISTENT=1", text, flags=re.M)
        return text
    check("wrong_persistent_flag_A", "GATE_FAIL", 3, env_hook=wrong_persist_a)

    def missing_persist_a(arm, text):
        if arm == "A1":
            text = re.sub(r"^UB950_EP_COMB_FINAL_PERSISTENT=.*\n?", "", text, flags=re.M)
        return text
    check("persistent_flag_missing_A", "GATE_FAIL", 3, env_hook=missing_persist_a)

    def drop_persistent_kernel(arm, cache_ep):
        if arm == "B2":
            shutil.rmtree(os.path.join(cache_ep, KERNEL_DIR_PERSISTENT), ignore_errors=True)
    check("persistent_kernel_missing_B", "GATE_FAIL", 3, cache_hook=drop_persistent_kernel)

    def drop_direct_kernel(arm, cache_ep):
        if arm == "A1":
            shutil.rmtree(os.path.join(cache_ep, KERNEL_DIR_DIRECT), ignore_errors=True)
    check("baseline_kernel_missing_A", "GATE_FAIL", 3, cache_hook=drop_direct_kernel)

    def ident_flag_hook(ident):
        ident["persistent_flag_b"] = "0"
    check("identity_persistent_flag_bad", "GATE_FAIL", 3, ident_hook=ident_flag_hook)

    def ident_parity_hook(ident):
        ident["parity_win_id"] = "w22parity-19990101-0000"
    check("identity_parity_win_id_bad", "GATE_FAIL", 3, ident_hook=ident_parity_hook)

    def warm_bad(lines):
        return [ln.replace("WARM_SEED src=/remote/warm/seed files=1 kb=1",
                           "WARM_SEED src=/remote/warm/seed files=2 kb=1") for ln in lines]
    check("warm_seed_files_bad", "GATE_FAIL", 3, window_hook=warm_bad)

    def jit_cache_prod(arm, text):
        if arm == "A2":
            text = re.sub(r"^JIT_CACHE_DIR=.*$", "JIT_CACHE_DIR=/home/mch/.dj", text, flags=re.M)
        return text
    check("jit_cache_prod", "GATE_FAIL", 3, env_hook=jit_cache_prod)

    def jit_cache_missing(arm, text):
        if arm == "B1":
            text = re.sub(r"^JIT_CACHE_DIR=.*\n?", "", text, flags=re.M)
        return text
    check("jit_cache_missing", "GATE_FAIL", 3, env_hook=jit_cache_missing)

    with tempfile.TemporaryDirectory(prefix="w22-persistent-abba-selftest-arm-") as tmp:
        wdir = make_fixture(tmp, {"A1": 64.60, "B1": 62.40, "B2": 62.60, "A2": 64.70})
        rc, errs = run_check_arm(wdir, "A1", quiet=True)
        cases.append(("arm_check_clean", rc == 0 and not errs, "rc=%d" % rc, rc, 0, 0))
        def arm_bad(arm, data):
            if arm == "B1":
                data["ladder"][0]["capacity_overflow"]["capacity"] = 2
        wdir2 = make_fixture(os.path.join(tmp, "bad"), {"A1": 64.60, "B1": 62.40, "B2": 62.60, "A2": 64.70}, json_hook=arm_bad)
        rc2, errs2 = run_check_arm(wdir2, "B1", quiet=True)
        cases.append(("arm_check_bad", rc2 != 0 and bool(errs2), "rc=%d" % rc2, rc2, "nonzero", "nonzero"))

    ok_all = True
    for name, ok, got, rc, want, want_rc in cases:
        ok_all = ok_all and ok
        print("SELFTEST case=%s ok=%s got=%s rc=%d want=%s/%s" % (name, ok, got, rc, want, want_rc))
    print("DECIDER_SELFTEST verdict=%s cases=%d npu_run=no" % ("PASS" if ok_all else "FAIL", len(cases)))
    return 0 if ok_all else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="W2-2 combine_final persistent N=32 gate5 ABBA decider")
    parser.add_argument("--window-dir", help="window directory")
    parser.add_argument("--out-json", help="write decision JSON to this path")
    parser.add_argument("--win-id", help="expected WIN_ID")
    parser.add_argument("--check-arm", help="validate one arm (A1/B1/B2/A2)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    if args.check_arm:
        if args.check_arm not in ARMS:
            print("DECIDER_ERROR --check-arm must be A1/B1/B2/A2", file=sys.stderr)
            return 2
        if not args.window_dir:
            print("DECIDER_ERROR --window-dir required", file=sys.stderr)
            return 2
        rc, _ = run_check_arm(args.window_dir, args.check_arm)
        return rc
    if not args.window_dir:
        print("DECIDER_ERROR --window-dir required", file=sys.stderr)
        return 2
    if not os.path.isdir(args.window_dir):
        print("DECIDER_ERROR missing window dir: %s" % args.window_dir, file=sys.stderr)
        return 2
    rc, _ = evaluate_window(args.window_dir, args.out_json, args.win_id)
    return rc


if __name__ == "__main__":
    sys.exit(main())
PY_DECIDER
}

if [ "$SELFTEST" = 1 ]; then
  command -v python3 >/dev/null 2>&1 || { echo "FATAL python3 missing"; exit 2; }
  _st=$(mktemp -d /tmp/w22-persistent-abba-selftest.XXXXXX) || { echo "FATAL mktemp failed"; exit 2; }
  emit_decider "$_st/decide_w22_gate5_abba.py" || { rm -rf "$_st"; exit 2; }
  python3 -B "$_st/decide_w22_gate5_abba.py" --selftest
  _st_rc=$?
  rm -rf "$_st"
  _stat_ok=1
  _pin_chk() {
    local label=$1 got=$2 want=$3
    if [ "$got" = "$want" ]; then
      echo "SELFTEST_PIN label=$label sha=$got ok=1"
    else
      echo "SELFTEST_PIN label=$label got=${got:-EMPTY} want=$want ok=0"
      _stat_ok=0
    fi
  }
  _pin_chk gate5 "$EXPECT_GATE5" 28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe
  _pin_chk engram_peng "$EXPECT_ENGRAM_PENG" f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858
  _pin_chk prod_peng "$EXPECT_PROD_PENG" 1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261
  _pin_chk engram_di_so "$EXPECT_DI_C_SO" 3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697
  _pin_chk env_exp_sh "$EXPECT_ENV_EXP_SHA" 49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1
  _pin_chk verify_iso_py "$EXPECT_VERIFY_SHA" 28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139
  _pin_chk warm_seed_manifest "$EXPECT_WARM_SEED_MANIFEST" d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf
  _pin_chk parity_window_log "$EXPECT_PARITY_WINDOW_LOG" bba01099d60b029792cd2ed678fbcdab0815cc1ec4dec1af0521c8523cd21dfb
  _pin_chk parity_compare_json "$EXPECT_PARITY_COMPARE_JSON" ea225bc02bea47feda177d72781445f4d3e83307be8b1cb45dec4fa4144aec2f
  _pin_chk parity_fork_identity "$EXPECT_PARITY_FORK_IDENTITY" c41a315eb70941a9ee89171afcd6e7bf2875a7f63814cb7672886b97003ee53b
  _pin_chk fork_py "$EXPECT_FORK_PY" e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf
  _pin_chk fork_tn "$EXPECT_FORK_TN" d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929
  _pin_chk fork_t1 "$EXPECT_FORK_T1" 0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
  _pin_chk fork_probe "$EXPECT_FORK_PROBE" 8b0482bdd6b5bf3a712df3b905c692610f71835deee1341d0ffa3f2fe62b48ab
  _pin_chk fork_c_so "$EXPECT_FORK_C_SO" f4d90952e2856ed96355acebcbf014bfc37918b6fd1c01fd39718a737c822e07
  _pin_chk fork_direct "$EXPECT_FORK_DIRECT" 0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2
  _pin_chk fork_layout "$EXPECT_FORK_LAYOUT" 6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b
  _pin_chk fork_scatter "$EXPECT_FORK_SCATTER" e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0
  _pin_chk fork_header "$EXPECT_FORK_HEADER" b035a77607ad9d6961e9dfd57ad5a74c8d503464ab91f1a7961ea35668bd5389
  if [ "${FORK##*/}" = "DeepEP-direct-visfix2-persistent" ]; then echo "SELFTEST_DEFAULT case=fork ok=1 path=$FORK"; else echo "SELFTEST_DEFAULT case=fork ok=0 path=$FORK"; _stat_ok=0; fi
  if [ "${W22_ABBA_WORK_ROOT##*/}" = "w2-2-abba-exec" ]; then echo "SELFTEST_DEFAULT case=work_root ok=1 path=$W22_ABBA_WORK_ROOT"; else echo "SELFTEST_DEFAULT case=work_root ok=0 path=$W22_ABBA_WORK_ROOT"; _stat_ok=0; fi
  if [ "$PARITY_WIN_ID" = "w22parity-20261217-1950" ]; then echo "SELFTEST_DEFAULT case=parity_win ok=1 win=$PARITY_WIN_ID"; else echo "SELFTEST_DEFAULT case=parity_win ok=0 win=$PARITY_WIN_ID"; _stat_ok=0; fi
  if grep -qF 'export EP_JIT_CACHE_DIR="$cdir/deepinfer/deep_ep"' "$0" && grep -qF 'export JIT_CACHE_DIR="$cdir/deepinfer/deep_ep"' "$0"; then echo "SELFTEST_CACHE case=arm_jit_exports ok=1"; else echo "SELFTEST_CACHE case=arm_jit_exports ok=0"; _stat_ok=0; fi
  if grep -qF 'export UB950_EP_COMB_FINAL_PERSISTENT="$persist_flag"' "$0" && grep -qF 'export UB950_EP_COMBINE_DIRECT="$direct_flag"' "$0"; then echo "SELFTEST_CACHE case=arm_flag_exports ok=1"; else echo "SELFTEST_CACHE case=arm_flag_exports ok=0"; _stat_ok=0; fi
  if [ "$_stat_ok" != 1 ]; then echo "W22_ABBA_SELFTEST verdict=FAIL reason=static_pin_check"; exit 1; fi
  if [ "$_st_rc" != 0 ]; then echo "W22_ABBA_SELFTEST verdict=FAIL reason=decider_selftest"; exit "$_st_rc"; fi
  echo "W22_ABBA_SELFTEST verdict=PASS pins=19 defaults=3 cache_exports=1 flag_exports=1 npu_run=no"
  exit 0
fi

fatal() { echo "FATAL $* $(date -Iseconds)"; exit 2; }

[[ "$WIN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fatal "invalid WIN_ID=$WIN_ID"
test -d "$ROOT" || fatal "missing ROOT=$ROOT"
test -d "$PROD_DI" || fatal "missing PROD_DI=$PROD_DI"
test -d "$FORK" || fatal "missing FORK=$FORK (build W2-2 fork first; see README)"
test -d "$MODEL" || fatal "missing MODEL=$MODEL"
test -d "$ISO_ROOT" || fatal "missing ISO_ROOT=$ISO_ROOT"
test -d "$EXP_ENGRAM" || fatal "missing EXP_ENGRAM=$EXP_ENGRAM"
test -d "$META_ENGRAM" || fatal "missing META_ENGRAM=$META_ENGRAM"
test -f "$ISO_SCRIPTS/env_exp.sh" || fatal "missing $ISO_SCRIPTS/env_exp.sh"
test -f "$ISO_SCRIPTS/verify_isolation.py" || fatal "missing $ISO_SCRIPTS/verify_isolation.py"
test -d "$WARM_SEED_SRC" || fatal "missing WARM_SEED_SRC=$WARM_SEED_SRC"
[ "$DIRECT_FLAG" = 1 ] && [ "$PERSIST_FLAG_A" = 0 ] && [ "$PERSIST_FLAG_B" = 1 ] || fatal "arm flag constants changed"
FORK=$(readlink -f "$FORK")
EXP_ENGRAM=$(readlink -f "$EXP_ENGRAM")
PROD_DI=$(readlink -f "$PROD_DI")
WARM_SEED_SRC=$(readlink -f "$WARM_SEED_SRC")
case "$FORK" in "$PROD_DI"/*) fatal "FORK under production: $FORK" ;; esac
FORK_PY=$FORK/deep_ep/buffers/ub_ep.py
FORK_TN=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp
FORK_T1=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp
FORK_C_SO=$FORK/deep_ep/_C.cpython-312-x86_64-linux-gnu.so
FORK_PROBE=$FORK/csrc/ub_ep_probe.hpp
FORK_DIRECT=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp
FORK_LAYOUT=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp
FORK_SCATTER=$FORK/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp
FORK_HEADER=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp
ENGRAM_PENG=$EXP_ENGRAM/deepinfer/pcie_engram.py
ENGRAM_GATE5=$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py
ENGRAM_DI_SO=$EXP_ENGRAM/build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so
PROD_PENG=$PROD_DI/deepinfer/pcie_engram.py
ENV_EXP_SH=$ISO_SCRIPTS/env_exp.sh
VERIFY_ISO_PY=$ISO_SCRIPTS/verify_isolation.py
test ! -e "$OUT" || { echo "FATAL OUT exists: $OUT"; exit 2; }
command -v flock >/dev/null 2>&1 || fatal "flock missing"
command -v python3 >/dev/null 2>&1 || fatal "python3 missing"
mkdir -p "$OUT_ROOT" 2>/dev/null || fatal "mkdir OUT_ROOT failed: $OUT_ROOT"
mkdir -p "$(dirname "$LOCK")" 2>/dev/null || fatal "mkdir LOCK dir failed"
exec 9>>"$LOCK" || fatal "cannot open lock $LOCK"
if ! flock -n 9; then echo "FATAL_LOCK_BUSY lock=$LOCK $(date -Iseconds)"; exit 4; fi
mkdir -p "$OUT" || fatal "mkdir OUT failed: $OUT"
exec > >(tee -a "$OUT/window.log") 2>&1
: > "$OUT/verdicts.txt"
: > "$OUT/stray_before.txt"
mkdir -p "$OUT/tools" || fatal "mkdir tools failed"
emit_decider "$OUT/tools/decide_w22_gate5_abba.py" || fatal "emit_decider failed"
chmod +x "$OUT/tools/decide_w22_gate5_abba.py" 2>/dev/null || true

echo "LOCK_OK $(date -Iseconds) lock=$LOCK"
echo "W22_GATE5_ABBA_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) out=$OUT"
echo "W22_GATE5_IDENTITY exp=$EXP_ENGRAM fork=$FORK gate5=$EXPECT_GATE5 engram_peng=$EXPECT_ENGRAM_PENG fork_py=$EXPECT_FORK_PY fork_header=$EXPECT_FORK_HEADER warm_seed_manifest=$EXPECT_WARM_SEED_MANIFEST persistent_flag_a=0 persistent_flag_b=1 direct_flag=1 parity_win_id=$PARITY_WIN_ID parity_window_log_sha=$EXPECT_PARITY_WINDOW_LOG"
echo "ISO_SCRIPTS env_exp_sha=$(sha256sum "$ISO_SCRIPTS/env_exp.sh" | awk '{print $1}') verify_sha=$(sha256sum "$ISO_SCRIPTS/verify_isolation.py" | awk '{print $1}')"

cat > "$OUT/expected_pins.txt" <<EOF
gate5=$EXPECT_GATE5
engram_peng=$EXPECT_ENGRAM_PENG
engram_di_so=$EXPECT_DI_C_SO
prod_peng=$EXPECT_PROD_PENG
env_exp_sh=$EXPECT_ENV_EXP_SHA
verify_iso_py=$EXPECT_VERIFY_SHA
warm_seed_manifest=$EXPECT_WARM_SEED_MANIFEST
parity_window_log=$EXPECT_PARITY_WINDOW_LOG
parity_compare_json=$EXPECT_PARITY_COMPARE_JSON
parity_fork_identity=$EXPECT_PARITY_FORK_IDENTITY
fork_py=$EXPECT_FORK_PY
fork_tn=$EXPECT_FORK_TN
fork_t1=$EXPECT_FORK_T1
fork_probe=$EXPECT_FORK_PROBE
fork_c_so=$EXPECT_FORK_C_SO
fork_direct=$EXPECT_FORK_DIRECT
fork_layout=$EXPECT_FORK_LAYOUT
fork_scatter=$EXPECT_FORK_SCATTER
fork_header=$EXPECT_FORK_HEADER
EOF
cat > "$OUT/expected_identity.txt" <<EOF
exp=$EXP_ENGRAM
fork=$FORK
gate5=$EXPECT_GATE5
prod=$PROD_DI
model=$MODEL
out=$OUT
win_id=$WIN_ID
load_max=$LOAD_MAX
warm_seed_src=$WARM_SEED_SRC
warm_seed_files=$WARM_SEED_FILES
direct_flag=1
persistent_flag_a=0
persistent_flag_b=1
parity_win_id=$PARITY_WIN_ID
EOF

snap_prod_dj() { find /home/mch/.dj/cache -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
snap_prod_dj_tmp() { find /home/mch/.dj/tmp -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
snap_prod_tilelang() { find /home/mch/.tilelang -type f 2>/dev/null | LC_ALL=C sort; }
snap_prod_dj > "$OUT/prod_dj_before.txt"
snap_prod_dj_tmp > "$OUT/prod_dj_tmp_before.txt"
snap_prod_tilelang > "$OUT/prod_tilelang_before.txt"
echo "PROD_CACHE_SNAPSHOT dj_cache_dirs=$(wc -l < "$OUT/prod_dj_before.txt" | tr -d ' ') dj_tmp_dirs=$(wc -l < "$OUT/prod_dj_tmp_before.txt" | tr -d ' ') tilelang_files=$(wc -l < "$OUT/prod_tilelang_before.txt" | tr -d ' ')"

PRE_OK=1
pre_fail() { echo "PRE_FAIL $*"; PRE_OK=0; }
sha_check() {
  local label=$1 file=$2 want=$3 got
  if [ ! -f "$file" ]; then pre_fail "sha_${label}_missing file=$file"; return; fi
  got=$(sha256sum "$file" 2>/dev/null | awk '{print $1}')
  if [ "$got" != "$want" ]; then pre_fail "sha_$label got=${got:-EMPTY} want=$want file=$file"; else echo "SHA_OK $label $got"; fi
}
run_verify() {
  local label=$1 fork=$2 out_log=$3 rc
  python3 "$VERIFY_ISO_PY" --exp-root "$ISO_ROOT" --exp-label engram --exp "$EXP_ENGRAM" --prod "$PROD_DI" --fork "$fork" --env-script "$ENV_EXP_SH" --meta "$META_ENGRAM" --gate5-sha "$EXPECT_GATE5" --check-service --require-service-active --check-caches > "$out_log" 2>&1
  rc=$?
  echo "VERIFY_ISOLATION label=$label fork=$fork rc=$rc log=$out_log"
  tail -3 "$out_log" || true
  return $rc
}

_so_count=$(find "$FORK/deep_ep" -maxdepth 1 -name '_C*.so' 2>/dev/null | wc -l | tr -d ' ')
[ "$_so_count" = 1 ] || pre_fail "fork_c_so_count=$_so_count"
sha_check gate5 "$ENGRAM_GATE5" "$EXPECT_GATE5"
sha_check engram_peng "$ENGRAM_PENG" "$EXPECT_ENGRAM_PENG"
sha_check engram_di_so "$ENGRAM_DI_SO" "$EXPECT_DI_C_SO"
sha_check prod_peng "$PROD_PENG" "$EXPECT_PROD_PENG"
sha_check env_exp_sh "$ENV_EXP_SH" "$EXPECT_ENV_EXP_SHA"
sha_check verify_iso_py "$VERIFY_ISO_PY" "$EXPECT_VERIFY_SHA"
sha_check parity_window_log "$PARITY_WINDOW_LOG" "$EXPECT_PARITY_WINDOW_LOG"
sha_check parity_compare_json "$PARITY_COMPARE_JSON" "$EXPECT_PARITY_COMPARE_JSON"
sha_check parity_fork_identity "$PARITY_FORK_IDENTITY" "$EXPECT_PARITY_FORK_IDENTITY"
sha_check fork_py "$FORK_PY" "$EXPECT_FORK_PY"
sha_check fork_tn "$FORK_TN" "$EXPECT_FORK_TN"
sha_check fork_t1 "$FORK_T1" "$EXPECT_FORK_T1"
sha_check fork_probe "$FORK_PROBE" "$EXPECT_FORK_PROBE"
sha_check fork_c_so "$FORK_C_SO" "$EXPECT_FORK_C_SO"
sha_check fork_direct "$FORK_DIRECT" "$EXPECT_FORK_DIRECT"
sha_check fork_layout "$FORK_LAYOUT" "$EXPECT_FORK_LAYOUT"
sha_check fork_scatter "$FORK_SCATTER" "$EXPECT_FORK_SCATTER"
sha_check fork_header "$FORK_HEADER" "$EXPECT_FORK_HEADER"
if [ -f "$PARITY_WINDOW_LOG" ]; then
  grep -qE "^W22_DEVICE_PARITY_WINDOW verdict=PASS win=$PARITY_WIN_ID " "$PARITY_WINDOW_LOG" || pre_fail "parity_window_verdict_not_PASS file=$PARITY_WINDOW_LOG"
  grep -qE '^W22_DEVICE_PARITY verdict=PASS cases=53 entries=53 errors=0 byte_diff=0 chunk64_diff=0' "$PARITY_WINDOW_LOG" || pre_fail "parity_compare_line_not_PASS"
  grep -qE '^CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0' "$PARITY_WINDOW_LOG" || pre_fail "parity_cache_isolation_not_PASS"
  grep -qE '^RESTORE_DONE ok=1 active=active .* nrestarts=0 .*npu_ok=8 restore_ok=1' "$PARITY_WINDOW_LOG" || pre_fail "parity_restore_line_not_ok"
fi
if [ -f "$PARITY_FORK_IDENTITY" ]; then
  grep -qF "probe=$EXPECT_FORK_PROBE header=$EXPECT_FORK_HEADER c_so=$EXPECT_FORK_C_SO" "$PARITY_FORK_IDENTITY" || pre_fail "parity_fork_identity_pins_mismatch"
fi

[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || pre_fail service_not_active
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || pre_fail healthz_not_ready
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || pre_fail nrestarts_nonzero
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || pre_fail npu_not_8
df -B1 "$OUT" | awk 'NR==2 {exit !($4 >= 10737418240)}' || pre_fail disk_lt_10GiB

if pgrep -af "$STRAY_PAT" > "$OUT/stray_before.txt" 2>&1; then pre_fail stray_process; cat "$OUT/stray_before.txt"; fi
if command -v ss >/dev/null 2>&1; then
  for _p in "$PORT_A1" "$PORT_B1" "$PORT_B2" "$PORT_A2"; do
    if ss -ltn 2>/dev/null | grep -Eq ":${_p}([^0-9]|$)"; then pre_fail "port_busy_${_p}"; fi
  done
fi

SEED_SRC=""
if [ -d "$WARM_SEED_SRC" ] && [ -n "$(find "$WARM_SEED_SRC" -type f -print -quit 2>/dev/null)" ]; then
  SEED_SRC="$WARM_SEED_SRC"
fi
if [ -z "$SEED_SRC" ]; then
  pre_fail warm_seed_missing
else
  case "$SEED_SRC" in
    /home/mch/.dj/*|/home/mch/.tilelang/*|"$PROD_DI"/*) pre_fail "warm_seed_forbidden=$SEED_SRC" ;;
  esac
  _sfiles=$(find "$SEED_SRC" -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "WARM_SEED_PRE src=$SEED_SRC files=$_sfiles want_files=$WARM_SEED_FILES"
  [ "$_sfiles" = "$WARM_SEED_FILES" ] || pre_fail "warm_seed_files got=$_sfiles want=$WARM_SEED_FILES"
  if ( cd "$SEED_SRC" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/seed_src_manifest.txt" 2>/dev/null; then
    sha_check warm_seed_manifest "$OUT/seed_src_manifest.txt" "$EXPECT_WARM_SEED_MANIFEST"
  else
    pre_fail warm_seed_manifest_failed
  fi
fi

for _i in $(seq 1 $((LOAD_WAIT_MAX / 2))); do
  _l1=$(cut -d' ' -f1 /proc/loadavg)
  if awk -v l="$_l1" -v m="$LOAD_MAX" 'BEGIN{exit !(l <= m)}'; then break; fi
  sleep 2
done
_l1=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$_l1" -v m="$LOAD_MAX" 'BEGIN{exit !(l <= m)}' || pre_fail "load1_gt_${LOAD_MAX} load=$_l1"
awk -v l="$_l1" 'BEGIN{exit !(l <= 16)}' || echo "LOAD_WARN load1=$_l1 recommended_max=16"

run_verify fork "$FORK" "$OUT/verify_fork_pre.log"; V_PRE=$?
VER_FORK_PRE=$([ "$V_PRE" = 0 ] && echo 1 || echo 0)
echo "ISOLATION_VERIFY_PRE fork=$VER_FORK_PRE"
[ "$VER_FORK_PRE" = 1 ] || pre_fail isolate_verify_pre_failed

if [ "$PRE_OK" != 1 ]; then echo "PREFLIGHT_FAIL $(date -Iseconds)"; exit 3; fi
echo "PREFLIGHT_OK $(date -Iseconds)"
if [ "$PREFLIGHT_ONLY" = 1 ]; then echo "PREFLIGHT_ONLY verdict=PASS win=$WIN_ID $(date -Iseconds)"; exit 0; fi

RESTORED=0
SERVICE_STOPPED=0
RESTORE_OK=0
POSTCHECKED=0
CACHE_POST_OK=0
CACHE_OK=0
VER_FORK=0
POST_SHA_MISMATCHES=99
STRAY_AFTER=-1
WARM_INTACT=0
RESTORE_ACTIVE=""
RESTORE_MAINPID=""
RESTORE_NRESTARTS=""
RESTORE_NPU=""
PROD_DJ_NEW=99
PROD_DJ_RM=99
PROD_DJT_NEW=99
PROD_DJT_RM=99
PROD_TL_NEW=99
PROD_TL_RM=99
PROD_DJ_TN_NEW=99

restore() {
  if [ "$RESTORED" = 1 ]; then return 0; fi
  RESTORED=1
  echo "RESTORE_START $(date -Iseconds)"
  if pgrep -af 'experiments_pcie_metrics_gate5\.py' > "$OUT/residual_at_restore.txt" 2>&1; then
    echo "RESIDUAL_AT_RESTORE count=$(wc -l < "$OUT/residual_at_restore.txt" | tr -d ' ')"
    cat "$OUT/residual_at_restore.txt"
    pkill -TERM -f 'experiments_pcie_metrics_gate5\.py' 2>/dev/null || true
    for _r in $(seq 1 10); do pgrep -f 'experiments_pcie_metrics_gate5\.py' >/dev/null 2>&1 || break; sleep 1; done
    pkill -KILL -f 'experiments_pcie_metrics_gate5\.py' 2>/dev/null || true
  else
    : > "$OUT/residual_at_restore.txt"
  fi
  if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ]; then systemctl start ub950-api.service || true; fi
  local _ok=0 _i _b
  for _i in $(seq 1 180); do
    _b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true)
    if echo "$_b" | grep -q '"engine":"ready"'; then _ok=1; echo "SERVICE_READY $(date -Iseconds) $_b"; break; fi
    sleep 2
  done
  RESTORE_ACTIVE=$(systemctl is-active ub950-api.service 2>/dev/null || true)
  RESTORE_MAINPID=$(systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true)
  RESTORE_NRESTARTS=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)
  RESTORE_NPU=$(npu-smi info 2>/dev/null | grep -c OK || true)
  if [ "$_ok" = 1 ] && [ "$RESTORE_ACTIVE" = active ] && [ "$RESTORE_NRESTARTS" = 0 ] && [ "$RESTORE_NPU" = 8 ] && [[ "$RESTORE_MAINPID" =~ ^[0-9]+$ ]]; then RESTORE_OK=1; fi
  echo "RESTORE_DONE ok=$RESTORE_OK active=$RESTORE_ACTIVE mainpid=$RESTORE_MAINPID nrestarts=$RESTORE_NRESTARTS npu_ok=$RESTORE_NPU $(date -Iseconds)"
}

post_restore_checks() {
  if [ "$POSTCHECKED" = 1 ]; then return 0; fi
  POSTCHECKED=1
  snap_prod_dj > "$OUT/prod_dj_after.txt"
  snap_prod_dj_tmp > "$OUT/prod_dj_tmp_after.txt"
  snap_prod_tilelang > "$OUT/prod_tilelang_after.txt"
  LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" > "$OUT/prod_dj_new_after_restore.txt"
  PROD_DJ_NEW=$(wc -l < "$OUT/prod_dj_new_after_restore.txt" | tr -d ' ')
  PROD_DJ_TN_NEW=$(grep -ac '^ub_tn_' "$OUT/prod_dj_new_after_restore.txt" || true)
  PROD_DJ_RM=$(LC_ALL=C comm -23 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | wc -l | tr -d ' ')
  PROD_DJT_NEW=$(LC_ALL=C comm -13 "$OUT/prod_dj_tmp_before.txt" "$OUT/prod_dj_tmp_after.txt" | wc -l | tr -d ' ')
  PROD_DJT_RM=$(LC_ALL=C comm -23 "$OUT/prod_dj_tmp_before.txt" "$OUT/prod_dj_tmp_after.txt" | wc -l | tr -d ' ')
  PROD_TL_NEW=$(LC_ALL=C comm -13 "$OUT/prod_tilelang_before.txt" "$OUT/prod_tilelang_after.txt" | wc -l | tr -d ' ')
  PROD_TL_RM=$(LC_ALL=C comm -23 "$OUT/prod_tilelang_before.txt" "$OUT/prod_tilelang_after.txt" | wc -l | tr -d ' ')
  echo "CACHE_ISOLATION prod_dj_new_total=$PROD_DJ_NEW prod_dj_removed_total=$PROD_DJ_RM prod_dj_tmp_new_total=$PROD_DJT_NEW prod_dj_tmp_removed_total=$PROD_DJT_RM prod_tilelang_new_total=$PROD_TL_NEW prod_tilelang_removed_total=$PROD_TL_RM prod_dj_new_tn=$PROD_DJ_TN_NEW"
  run_verify fork "$FORK" "$OUT/verify_fork_post.log"; VPOST=$?
  VER_FORK=$([ "$VPOST" = 0 ] && echo 1 || echo 0)
  echo "ISOLATION_VERIFY fork=$VER_FORK"
  if pgrep -af "$STRAY_PAT" > "$OUT/stray_after.txt" 2>&1; then
    STRAY_AFTER=$(wc -l < "$OUT/stray_after.txt" | tr -d ' ')
  else
    STRAY_AFTER=0
  fi
  echo "STRAY_AFTER count=$STRAY_AFTER"
  local mismatches=0 spec label rest file want got
  for spec in "gate5:$ENGRAM_GATE5:$EXPECT_GATE5" "engram_peng:$ENGRAM_PENG:$EXPECT_ENGRAM_PENG" "engram_di_so:$ENGRAM_DI_SO:$EXPECT_DI_C_SO" "prod_peng:$PROD_PENG:$EXPECT_PROD_PENG" "env_exp_sh:$ENV_EXP_SH:$EXPECT_ENV_EXP_SHA" "verify_iso_py:$VERIFY_ISO_PY:$EXPECT_VERIFY_SHA" "warm_seed_manifest:$OUT/warm-seed.sha256:$EXPECT_WARM_SEED_MANIFEST" "parity_window_log:$PARITY_WINDOW_LOG:$EXPECT_PARITY_WINDOW_LOG" "parity_compare_json:$PARITY_COMPARE_JSON:$EXPECT_PARITY_COMPARE_JSON" "parity_fork_identity:$PARITY_FORK_IDENTITY:$EXPECT_PARITY_FORK_IDENTITY" "fork_py:$FORK_PY:$EXPECT_FORK_PY" "fork_tn:$FORK_TN:$EXPECT_FORK_TN" "fork_t1:$FORK_T1:$EXPECT_FORK_T1" "fork_probe:$FORK_PROBE:$EXPECT_FORK_PROBE" "fork_c_so:$FORK_C_SO:$EXPECT_FORK_C_SO" "fork_direct:$FORK_DIRECT:$EXPECT_FORK_DIRECT" "fork_layout:$FORK_LAYOUT:$EXPECT_FORK_LAYOUT" "fork_scatter:$FORK_SCATTER:$EXPECT_FORK_SCATTER" "fork_header:$FORK_HEADER:$EXPECT_FORK_HEADER"; do
    label=${spec%%:*}; rest=${spec#*:}; file=${rest%:*}; want=${rest##*:}
    got=$(sha256sum "$file" 2>/dev/null | awk '{print $1}')
    if [ "$got" != "$want" ]; then echo "POST_SHA_MISMATCH label=$label got=${got:-EMPTY} want=$want"; mismatches=$((mismatches + 1)); fi
  done
  echo "POST_RESTORE_SHA_OK labels=19 mismatches=$mismatches"
  POST_SHA_MISMATCHES=$mismatches
  CACHE_POST_OK=1
  [ "$PROD_DJ_NEW" = 0 ] && [ "$PROD_DJ_RM" = 0 ] && [ "$PROD_DJT_NEW" = 0 ] && [ "$PROD_DJT_RM" = 0 ] && [ "$PROD_TL_NEW" = 0 ] && [ "$PROD_TL_RM" = 0 ] && [ "$PROD_DJ_TN_NEW" = 0 ] || CACHE_POST_OK=0
  [ "$STRAY_AFTER" = 0 ] || CACHE_POST_OK=0
  [ "$mismatches" = 0 ] || CACHE_POST_OK=0
  echo "POST_RESTORE_CACHE new_total=$PROD_DJ_NEW new_tn=$PROD_DJ_TN_NEW harness_removed=1 cache_post_ok=$CACHE_POST_OK"
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$RESTORED" != 1 ] && [ "$SERVICE_STOPPED" = 1 ]; then
    restore
    post_restore_checks
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM

systemctl stop ub950-api.service
for _i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] && break; sleep 1; done
SERVICE_STOPPED=1
echo "SERVICE_STOPPED $(date -Iseconds) state=$(systemctl show -p ActiveState --value ub950-api.service 2>/dev/null || true) npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)"
if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ]; then echo "FATAL_SERVICE_STOP $(date -Iseconds)"; exit 3; fi
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo "FATAL_NPU $(date -Iseconds)"; exit 3; }

prepare_warm_seed() {
  mkdir -p "$OUT/warm-seed" || return 1
  cp -a "$SEED_SRC/." "$OUT/warm-seed/" || return 1
  local n kb msha
  n=$(find "$OUT/warm-seed" -type f 2>/dev/null | wc -l | tr -d ' ')
  [ "$n" -gt 0 ] || return 1
  [ "$n" = "$WARM_SEED_FILES" ] || return 1
  ( cd "$OUT/warm-seed" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/warm-seed.sha256" || return 1
  msha=$(sha256sum "$OUT/warm-seed.sha256" | awk '{print $1}')
  [ "$msha" = "$EXPECT_WARM_SEED_MANIFEST" ] || return 1
  chmod -R a-w "$OUT/warm-seed" 2>/dev/null || true
  kb=$(du -sk "$OUT/warm-seed" 2>/dev/null | awk '{print $1}')
  echo "WARM_SEED src=$SEED_SRC files=$n kb=${kb:-0}"
  echo "WARM_SEED_MANIFEST_SHA sha=$msha want=$EXPECT_WARM_SEED_MANIFEST ok=1"
  return 0
}

verify_warm_seed_intact() {
  local cur="$OUT/warm-seed_check.sha256"
  ( cd "$OUT/warm-seed" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$cur" 2>/dev/null || return 1
  cmp -s "$OUT/warm-seed.sha256" "$cur"
}

prepare_arm_cache() {
  local label=$1 arm_dir="$OUT/$1" cdir="$OUT/$1/cache" n=0 seed_ident=0
  mkdir -p "$cdir/deepinfer" "$cdir/tmp" "$cdir/prof" "$cdir/xdg" || return 1
  cp -a "$OUT/warm-seed/." "$cdir/deepinfer/" || return 1
  chmod -R u+w "$cdir" 2>/dev/null || true
  mkdir -p "$cdir/deepinfer/tilelang" "$cdir/deepinfer/deep_gemm/tmp" "$cdir/deepinfer/deep_gemm/cache" "$cdir/deepinfer/deep_ep/tmp" "$cdir/deepinfer/deep_ep/cache" || return 1
  ( cd "$cdir/deepinfer" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$arm_dir/seed_copy.sha256" || return 1
  if cmp -s "$OUT/warm-seed.sha256" "$arm_dir/seed_copy.sha256"; then seed_ident=1; fi
  n=$(find "$cdir/deepinfer" -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "ARM_CACHE label=$label dir=$cdir/deepinfer files=$n"
  echo "ARM_SEED_IDENTICAL label=$label identical=$seed_ident files=$n"
  [ "$seed_ident" = 1 ] || return 1
  return 0
}

run_arm() {
  local label=$1 exp=$2 fork=$3 port=$4
  local arm_dir="$OUT/$label" cdir="$OUT/$label/cache"
  local direct_flag="$DIRECT_FLAG" persist_flag="$PERSIST_FLAG_A"
  case "$label" in B1|B2) persist_flag="$PERSIST_FLAG_B" ;; esac
  local rc=1 c_before=0 eff_lines=0 eff_roots="" nroots=0 eff_ok=0
  local cap_all=0 cap_pass=0 cap_fail=0 met_pass=0 met_fail=0
  local c_after=0 pnew=0 ptnew=0 ptlnew=0 jrc=0 jline="" jverdict=FAIL jerrors=0
  local tn_entries=0 arm_ok=1
  mkdir -p "$arm_dir" || return 1
  if ! prepare_arm_cache "$label"; then
    echo "ARM_VERDICT label=$label verdict=FAIL rc=99 cap_pass=0/0 cap_fail=0 metrics_fail=0 eff_cache_ok=0 prod_dj_new_total=-1" | tee -a "$OUT/verdicts.txt"
    return 1
  fi
  c_before=$(find "$cdir/deepinfer" -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "=== ${label}_PERF $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) exp=$exp fork=$fork"
  (
    export EXP_ROOT="$ISO_ROOT" EXP_LABEL="$label" EXP="$exp" FORK="$fork" OUT="$ISO_ROOT/out-guard-$WIN_ID-$label" EXP_SHAPE_GUARD=0 ENV_EXP_NO_MKDIR=1
    unset DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
    if ! source "$ISO_SCRIPTS/env_exp.sh"; then echo "ENV_SOURCE_FAIL exp=$exp" > "$arm_dir/env_check.txt"; exit 9; fi
    unset DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
    export DEEPINFER_DP_GRAPH_CONSENSUS="${DEEPINFER_DP_GRAPH_CONSENSUS:-auto}"
    export DEEPINFER_JIT_CACHE_DIR="$cdir/deepinfer"
    export TILELANG_CACHE_DIR="$cdir/deepinfer/tilelang"
    export DG_JIT_CACHE_DIR="$cdir/deepinfer/deep_gemm"
    export EP_JIT_CACHE_DIR="$cdir/deepinfer/deep_ep"
    export JIT_CACHE_DIR="$cdir/deepinfer/deep_ep"
    export DEEPINFER_TORCH_PROFILER_DIR="$cdir/prof"
    export TMPDIR="$cdir/tmp"
    export XDG_CACHE_HOME="$cdir/xdg"
    export UB950_EP_COMBINE_DIRECT="$direct_flag"
    export UB950_EP_COMB_FINAL_PERSISTENT="$persist_flag"
    export MASTER_PORT="$port"
    {
      echo "label=$label exp=$exp fork=$fork"
      for _v in "${ENV_VARS[@]}"; do
        if _val=$(printenv "$_v"); then echo "$_v=$_val"; else echo "$_v=<unset>"; fi
      done
    } > "$arm_dir/env.txt"
    check_env() {
      local ok=1 cur key want unset_var cvar val orig exp_real fork_real ub_vars want_exp_real want_fork_real kv
      exp_real=$(readlink -f "$exp")
      fork_real=$(readlink -f "$fork")
      want_exp_real=$(readlink -f "$EXP_ENGRAM")
      want_fork_real=$(readlink -f "$FORK")
      [ "$exp_real" = "$want_exp_real" ] || { echo "ENV_CHECK_FAIL exp_real=$exp_real want=$want_exp_real"; ok=0; }
      [ "$fork_real" = "$want_fork_real" ] || { echo "ENV_CHECK_FAIL fork_real=$fork_real want=$want_fork_real"; ok=0; }
      [ "$fork" = "$want_fork_real" ] || { echo "ENV_CHECK_FAIL fork=$fork want=$want_fork_real"; ok=0; }
      case "${PYTHONPATH:-}" in
        "$fork:$exp/vendor/DeepSelect:$exp"|"$fork:$exp/vendor/DeepSelect:$exp:"*) ;;
        *) echo "ENV_CHECK_FAIL pythonpath=${PYTHONPATH:-}"; ok=0 ;;
      esac
      case "${PYTHONPATH:-}" in *"$PROD_DI"*) echo "ENV_CHECK_FAIL pythonpath_prod=${PYTHONPATH:-}"; ok=0 ;; esac
      [ "${UB950_UB_FORK:-}" = "$fork" ] || { echo "ENV_CHECK_FAIL ub950_ub_fork=${UB950_UB_FORK:-}"; ok=0; }
      for kv in DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1 DEEPINFER_PCIE_EP=0 DEEPINFER_PCIE_EP_STATIC=0 DEEPINFER_UB_EP=1 DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_DISABLE_SYNC_GUARD=1 DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1 DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1 DEEPINFER_LOGGING_INTERVAL_STEP=1000000 UB950_EP_CAP_POLICY=tiered UB950_EP_FAST=1 UB950_EP_FAST_TN=1 UB950_EP_OVERFLOW_WATCH=1 ASCEND_GLOBAL_LOG_LEVEL=2 HOME=/home/mch WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 PYTHONDONTWRITEBYTECODE=1 DEEPINFER_DP_GRAPH_CONSENSUS=auto ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; do
        key=${kv%%=*}; want=${kv#*=}; cur=$(printenv "$key" 2>/dev/null || true)
        [ "$cur" = "$want" ] || { echo "ENV_CHECK_FAIL $key=$cur want=$want"; ok=0; }
      done
      for unset_var in DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN DEEPINFER_CAP_GATE_REQUIRE_FAST_TN DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG DJ_JIT_CACHE_DIR; do
        cur=$(printenv "$unset_var" 2>/dev/null || true)
        [ -z "$cur" ] || { echo "ENV_CHECK_FAIL $unset_var=$cur want=unset"; ok=0; }
      done
      cur=$(printenv UB950_EP_COMBINE_DIRECT 2>/dev/null || true)
      [ "$cur" = "$direct_flag" ] || { echo "ENV_CHECK_FAIL UB950_EP_COMBINE_DIRECT=$cur want=$direct_flag"; ok=0; }
      cur=$(printenv UB950_EP_COMB_FINAL_PERSISTENT 2>/dev/null || true)
      [ "$cur" = "$persist_flag" ] || { echo "ENV_CHECK_FAIL UB950_EP_COMB_FINAL_PERSISTENT=$cur want=$persist_flag"; ok=0; }
      ub_vars=$(compgen -v UB950_EP_ | LC_ALL=C sort | tr '\n' ',')
      [ "$ub_vars" = "UB950_EP_CAP_POLICY,UB950_EP_COMBINE_DIRECT,UB950_EP_COMB_FINAL_PERSISTENT,UB950_EP_FAST,UB950_EP_FAST_TN,UB950_EP_OVERFLOW_WATCH," ] || { echo "ENV_CHECK_FAIL ub950_ep_vars=$ub_vars"; ok=0; }
      for cvar in DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR TMPDIR XDG_CACHE_HOME; do
        val=$(printenv "$cvar" 2>/dev/null || true)
        case "$val" in "$cdir"/*) ;; *) echo "ENV_CHECK_FAIL $cvar=$val want_under=$cdir"; ok=0 ;; esac
        case "$val" in *:*|*"/.dj"*|*"/.tilelang"*|*"$PROD_DI"*) echo "ENV_CHECK_FAIL ${cvar}_bad=$val"; ok=0 ;; esac
      done
      [ "$(printenv DEEPINFER_JIT_CACHE_DIR 2>/dev/null || true)" = "$cdir/deepinfer" ] || { echo "ENV_CHECK_FAIL jit_dir_exact"; ok=0; }
      [ "$(printenv EP_JIT_CACHE_DIR 2>/dev/null || true)" = "$cdir/deepinfer/deep_ep" ] || { echo "ENV_CHECK_FAIL ep_jit_dir_exact"; ok=0; }
      [ "$(printenv JIT_CACHE_DIR 2>/dev/null || true)" = "$cdir/deepinfer/deep_ep" ] || { echo "ENV_CHECK_FAIL jit_cache_dir_exact"; ok=0; }
      orig=$(cd "$exp" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deepinfer"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$exp_real/deepinfer/__init__.py" ] || { echo "ENV_CHECK_FAIL deepinfer_origin=$orig"; ok=0; }
      orig=$(cd "$exp" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deep_select"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$exp_real/vendor/DeepSelect/deep_select/__init__.py" ] || { echo "ENV_CHECK_FAIL deep_select_origin=$orig"; ok=0; }
      orig=$(cd "$exp" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deep_ep"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$fork_real/deep_ep/__init__.py" ] || { echo "ENV_CHECK_FAIL deep_ep_origin=$orig"; ok=0; }
      return $((1 - ok))
    }
    if ! check_env > "$arm_dir/env_check.txt" 2>&1; then
      echo "ENV_CHECK_FAIL label=$label" >> "$arm_dir/env_check.txt"
      exit 9
    fi
    echo "ENV_CHECK_OK label=$label exp=$exp fork=$fork" >> "$arm_dir/env_check.txt"
    echo "ENV_CHECK_OK label=$label exp=$exp fork=$fork" > "$arm_dir/env_check_ok.txt"
    cd "$exp" || exit 9
    timeout --kill-after=30s "$TEST_TIMEOUT" env MASTER_PORT="$port" python3 -u "$exp/examples/experiments_pcie_metrics_gate5.py" \
      --model_name "$MODEL" --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 \
      --seqs 32 --max-seqs 32 --long_tokens 200 \
      --mode-label "w22abba_${label}_n32" --out_json "$arm_dir/perf_n32.json"
  ) > "$arm_dir/perf_n32.log" 2>&1
  rc=$?
  echo "PERF_RC label=$label rc=$rc $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  grep -E '^(PYTHONPATH|UB950_UB_FORK|UB950_EP_COMBINE_DIRECT|UB950_EP_COMB_FINAL_PERSISTENT|DEEPINFER_JIT_CACHE_DIR|JIT_CACHE_DIR|EP_JIT_CACHE_DIR|DEEPINFER_PCIE_ENGRAM|DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE|DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD|DEEPINFER_DP_GRAPH_CONSENSUS)=' "$arm_dir/env.txt" 2>/dev/null | sed "s/^/ARM_ENV label=$label /"
  if [ -s "$arm_dir/env_check.txt" ]; then sed "s/^/ARM_ENVCHECK label=$label /" "$arm_dir/env_check.txt"; fi
  eff_lines=$(grep -ac 'jit_cache_root=' "$arm_dir/perf_n32.log" 2>/dev/null || true)
  eff_roots=$(grep -a 'jit_cache_root=' "$arm_dir/perf_n32.log" 2>/dev/null | sed -E "s/.*jit_cache_root='([^']*)'.*/\1/" | sort -u)
  nroots=$(printf '%s\n' "$eff_roots" | grep -c . || true)
  eff_ok=1
  if [ "${eff_lines:-0}" -lt 1 ] || [ "$nroots" != 1 ] || [ "$eff_roots" != "$cdir/deepinfer" ]; then eff_ok=0; fi
  echo "ARM_EFFECTIVE_CACHE label=$label ok=$eff_ok root=$cdir/deepinfer lines=${eff_lines:-0} distinct=$nroots"
  c_after=$(find "$cdir/deepinfer" -type f 2>/dev/null | wc -l | tr -d ' ')
  tn_entries=$(find "$cdir/deepinfer" -maxdepth 1 -type d -name 'ub_tn_*' 2>/dev/null | wc -l | tr -d ' ')
  echo "ARM_CACHE_NEW label=$label before=$c_before after=$c_after delta=$((c_after - c_before))"
  echo "ARM_CACHE_TN label=$label entries=$tn_entries"
  cap_all=$(grep -ac '^CAP_GATE_FINAL rank=' "$arm_dir/perf_n32.log" 2>/dev/null || true)
  cap_pass=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=PASS' "$arm_dir/perf_n32.log" 2>/dev/null || true)
  cap_fail=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=FAIL' "$arm_dir/perf_n32.log" 2>/dev/null || true)
  met_pass=$(grep -ac '^METRICS_RESULT verdict=PASS' "$arm_dir/perf_n32.log" 2>/dev/null || true)
  met_fail=$(grep -ac '^METRICS_RESULT verdict=FAIL' "$arm_dir/perf_n32.log" 2>/dev/null || true)
  echo "CAP_COUNTS label=$label all=$cap_all pass=$cap_pass fail=$cap_fail metrics_fail=$met_fail"
  echo "METRICS_COUNTS label=$label pass=$met_pass fail=$met_fail"
  snap_prod_dj > "$OUT/prod_dj_${label}_after.txt"
  snap_prod_dj_tmp > "$OUT/prod_dj_tmp_${label}_after.txt"
  snap_prod_tilelang > "$OUT/prod_tilelang_${label}_after.txt"
  pnew=$(LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_${label}_after.txt" | wc -l | tr -d ' ')
  ptnew=$(LC_ALL=C comm -13 "$OUT/prod_dj_tmp_before.txt" "$OUT/prod_dj_tmp_${label}_after.txt" | wc -l | tr -d ' ')
  ptlnew=$(LC_ALL=C comm -13 "$OUT/prod_tilelang_before.txt" "$OUT/prod_tilelang_${label}_after.txt" | wc -l | tr -d ' ')
  echo "PROD_CACHE_CHECK label=$label prod_dj_new_total=$pnew"
  echo "PROD_CACHE_ARM label=$label prod_dj_new_total=$pnew prod_dj_tmp_new_total=$ptnew prod_tilelang_new_total=$ptlnew"
  python3 -B "$OUT/tools/decide_w22_gate5_abba.py" --check-arm "$label" --window-dir "$OUT" > "$arm_dir/json_check.txt" 2>&1
  jrc=$?
  jline=$(tail -1 "$arm_dir/json_check.txt" 2>/dev/null || true)
  jverdict=$(printf '%s\n' "$jline" | sed -n 's/.*verdict=\([A-Z]*\).*/\1/p')
  jerrors=$(printf '%s\n' "$jline" | sed -n 's/.*errors=\([0-9]*\).*/\1/p')
  [ -n "$jverdict" ] || jverdict=FAIL
  [ -n "$jerrors" ] || jerrors=$(grep -ac '^ARM_JSON_ERROR' "$arm_dir/json_check.txt" 2>/dev/null || true)
  if [ "$jrc" != 0 ]; then jverdict=FAIL; fi
  echo "ARM_JSON_CHECK label=$label verdict=$jverdict errors=$jerrors"
  arm_ok=1
  [ "$rc" = 0 ] || arm_ok=0
  [ "$cap_all" = 8 ] && [ "$cap_pass" = 8 ] && [ "$cap_fail" = 0 ] && [ "$met_pass" = 8 ] && [ "$met_fail" = 0 ] || arm_ok=0
  [ "$eff_ok" = 1 ] || arm_ok=0
  [ -f "$arm_dir/env_check_ok.txt" ] || arm_ok=0
  [ -f "$arm_dir/perf_n32.json" ] || arm_ok=0
  [ "$pnew" = 0 ] && [ "$ptnew" = 0 ] && [ "$ptlnew" = 0 ] || arm_ok=0
  [ "$jrc" = 0 ] && [ "$jverdict" = PASS ] || arm_ok=0
  if [ "$arm_ok" = 1 ]; then
    echo "ARM_VERDICT label=$label verdict=PASS rc=0 cap_pass=8/8" | tee -a "$OUT/verdicts.txt"
    echo "=== ${label}_PERF_END $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
    return 0
  fi
  echo "ARM_VERDICT label=$label verdict=FAIL rc=$rc cap_pass=$cap_pass/$cap_all cap_fail=$cap_fail metrics_fail=$met_fail eff_cache_ok=$eff_ok prod_dj_new_total=$pnew" | tee -a "$OUT/verdicts.txt"
  echo "=== ${label}_PERF_END $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  return 1
}

if ! prepare_warm_seed; then echo "FATAL_WARM_SEED $(date -Iseconds)"; exit 3; fi

RC_A1=99; RC_B1=99; RC_B2=99; RC_A2=99
run_arm A1 "$EXP_ENGRAM" "$FORK" "$PORT_A1"; RC_A1=$?
if [ "$RC_A1" = 0 ]; then run_arm B1 "$EXP_ENGRAM" "$FORK" "$PORT_B1"; RC_B1=$?; else echo "ABORT_ON_ARM_FAIL label=A1"; fi
if [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ]; then run_arm B2 "$EXP_ENGRAM" "$FORK" "$PORT_B2"; RC_B2=$?; else echo "ABORT_ON_ARM_FAIL label=B2"; fi
if [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ] && [ "$RC_B2" = 0 ]; then run_arm A2 "$EXP_ENGRAM" "$FORK" "$PORT_A2"; RC_A2=$?; else echo "ABORT_ON_ARM_FAIL label=A2"; fi
echo "W22_GATE5_ABBA_ARMS_DONE $(date -Iseconds) rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2"

restore
post_restore_checks
if verify_warm_seed_intact; then WARM_INTACT=1; else WARM_INTACT=0; fi
echo "WARM_SEED_INTACT ok=$WARM_INTACT"
CACHE_OK=$CACHE_POST_OK
[ "$WARM_INTACT" = 1 ] || CACHE_OK=0
echo "W22_GATE5_ABBA_WINDOW_DONE $(date -Iseconds) arms_rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 cache_ok=$CACHE_OK verify=$VER_FORK restore_ok=$RESTORE_OK post_cache_ok=$CACHE_POST_OK"

flush_log() {
  local mark _i
  mark="LOG_FLUSH_$$_$(date +%s%N)"
  echo "$mark"
  for _i in $(seq 1 50); do
    if grep -qF -- "$mark" "$OUT/window.log" 2>/dev/null; then return 0; fi
    sleep 0.1
  done
  return 1
}
flush_log || true

python3 -B "$OUT/tools/decide_w22_gate5_abba.py" --window-dir "$OUT" --out-json "$OUT/decision.json" --win-id "$WIN_ID" > "$OUT/decider.log" 2>&1
DEC_RC=$?
cat "$OUT/decider.log"
PERF_VERDICT=$(sed -n 's/^W22_GATE5_ABBA verdict=\([A-Za-z_]*\).*/\1/p' "$OUT/decider.log" | tail -1)
[ -n "$PERF_VERDICT" ] || PERF_VERDICT=GATE_FAIL

( cd "$OUT" && find . -type f ! -name 'window.log' ! -name 'sha256sums.txt' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/sha256sums.txt"
SHA_ENTRIES=$(wc -l < "$OUT/sha256sums.txt" | tr -d ' ')
if ( cd "$OUT" && sha256sum -c --quiet sha256sums.txt ); then SHA_VERIFY=PASS; else SHA_VERIFY=FAIL; fi
echo "SHA256SUMS file=$OUT/sha256sums.txt entries=$SHA_ENTRIES verify=$SHA_VERIFY note=window.log_excluded"

FINAL_PASS=0
if [ "$DEC_RC" = 0 ] && [ "$PERF_VERDICT" = BENEFIT ] && [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ] && [ "$RC_B2" = 0 ] && [ "$RC_A2" = 0 ] && [ "$CACHE_OK" = 1 ] && [ "$VER_FORK" = 1 ] && [ "$RESTORE_OK" = 1 ] && [ "$POST_SHA_MISMATCHES" = 0 ] && [ "$SHA_VERIFY" = PASS ] && [ -f "$OUT/decision.json" ]; then FINAL_PASS=1; fi
if [ "$RESTORE_OK" != 1 ]; then
  echo "W22_GATE5_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed arm_rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 decision=$PERF_VERDICT restore_ok=0 $(date -Iseconds)"
  exit 98
fi
if [ "$FINAL_PASS" = 1 ]; then
  echo "W22_GATE5_ABBA_WINDOW verdict=PASS win=$WIN_ID order=A1-B1-B2-A2 arm_rc=0/0/0/0 decision=BENEFIT prod_cache_unchanged=1 verify=1 restore_ok=1 sha256sums=$SHA_VERIFY $(date -Iseconds)"
  exit 0
fi
case "$PERF_VERDICT" in
  DRIFT_FAIL|REGRESSION|INCONCLUSIVE)
    echo "W22_GATE5_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=decision_$PERF_VERDICT arm_rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 decision=$PERF_VERDICT prod_cache_ok=$CACHE_POST_OK restore_ok=$RESTORE_OK $(date -Iseconds)"
    exit 5 ;;
  *)
    echo "W22_GATE5_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=gate_or_arm_failed arm_rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 cache_ok=$CACHE_OK verify=$VER_FORK restore_ok=$RESTORE_OK post_sha_mismatches=$POST_SHA_MISMATCHES sha256sums=$SHA_VERIFY decision=$PERF_VERDICT $(date -Iseconds)"
    exit 1 ;;
esac
