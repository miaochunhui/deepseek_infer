#!/bin/bash
# W2 error_scan v2 device parity/benchmark exclusive window.
# lock -> preflight (service stays active; never stop before PRE_OK=1) ->
# PREFLIGHT_ONLY=1 exits 0 untouched -> prod cache snapshots -> stop
# ub950-api.service and assert inactive/inactive/MainPID=0/NPU=8 -> E0(env=0)
# and E1(env=1) kernel parity/bench arms (fresh isolated EP_JIT_CACHE_DIR) ->
# byte comparator -> optional (default on) model-level benchmark: A(env=0) and
# B(env=1) pinned 8-rank N=32 trace driver + profiler analyzer -> model compare
# -> restore in EXIT/INT/TERM trap -> prod cache diff -> verdict line.
# Exit codes: 0 PASS; 1 arm/compare/model/cache-isolation failure (service restored);
# 2 setup/OUT exists/pins missing; 3 preflight failed (service not stopped);
# 4 lock busy; 5 stop-period guard failed; 98 restore failed; 130/143 INT/TERM.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}"
WIN_ID="${WIN_ID:-w2errscan-$(date +%Y%m%d-%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-$ROOT/p2-w2-error-scan/device}"
OUT="${OUT:-$OUT_ROOT/$WIN_ID}"
LOCK="${LOCK:-$ROOT/window.lock}"
EXTERNAL_LOCK="${EXTERNAL_LOCK:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
MODEL_BENCH="${MODEL_BENCH:-1}"
WARM_SEED="${WARM_SEED:-1}"
MCH_HOME="${MCH_HOME:-/home/mch}"
export HOME="$MCH_HOME"
PROD_DJ_ROOT="${PROD_DJ_ROOT:-$HOME/.dj}"
PROD_TL_ROOT="${PROD_TL_ROOT:-$HOME/.tilelang}"
FORK_DEFAULT="$ROOT/p2-w2-error-scan/forks/DeepEP-direct-visfix2-error-scan"
FORK="${FORK:-$FORK_DEFAULT}"
DI="${DI:-$ROOT/p2-engram-impl/isolation/DeepInfer-exp-engram}"
ISO_ROOT="${ISO_ROOT:-$ROOT/p2-engram-impl/isolation}"
META="${META:-$ISO_ROOT/meta-engram}"
ENV_SCRIPT="${ENV_SCRIPT:-$ROOT/p2-engram-impl/iso-scripts/env_exp.sh}"
ENV_SCRIPT_DEEPINFER="${ENV_SCRIPT_DEEPINFER:-/home/mch/dev/deepinfer-env-ub950.sh}"
PROD_DI="${PROD_DI:-/home/mch/dev/DeepInfer}"
MODEL="${MODEL:-/home/mch/dev/models/DeepSeek-V4.1-Flash-1214}"
WARM_SEED_SRC="${WARM_SEED_SRC:-$ROOT/engram_abba/engram-20261216-232120/shared-cache/deepinfer}"
PINS_FILE="${PINS_FILE:-$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json}"
RUNNER="${RUNNER:-$SCRIPT_DIR/w2_error_scan_device_runner.py}"
CASES="$SCRIPT_DIR/w2_error_scan_cases.py"
PROFILER="$SCRIPT_DIR/w2_error_scan_profiler.py"
COMPARE="${COMPARE:-$SCRIPT_DIR/compare_w2_error_scan_parity.py}"
TRACE_DRIVER="${TRACE_DRIVER:-$SCRIPT_DIR/w2_error_scan_trace_driver.py}"
MODEL_ANALYZER="${MODEL_ANALYZER:-$SCRIPT_DIR/analyze_w2_error_scan_model_trace.py}"
MODEL_COMPARE="${MODEL_COMPARE:-$SCRIPT_DIR/compare_w2_error_scan_model_bench.py}"
ARM_TIMEOUT="${ARM_TIMEOUT:-2400}"
MODEL_TIMEOUT="${MODEL_TIMEOUT:-1800}"

EXPECT_PY="f170747946e28cb0664b2ff155c0b83bedeb06765c5d40f8dfa6ca50757f0d8e"
EXPECT_TN="d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929"
EXPECT_T1="0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766"
EXPECT_DIRECT="5822cfb572c96df81e8ab315cc66caa321de4ccfcc34256736a0c9e1187b38e2"
EXPECT_LAYOUT="6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b"
EXPECT_SCATTER="e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0"
EXPECT_PROBE="a42b80f435c5a8614ee11e380c3b07c1626fbe93f08ffcc3cf754174af77b14d"
EXPECT_ENGRAM_PENG="f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858"
EXPECT_ENGRAM_GATE5="28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe"
EXPECT_ENGRAM_DI_SO="3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697"
EXPECT_PROD_PENG="1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261"
OBSERVED_ENV_SCRIPT_SHA="49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1"
EXPECT_WARM_SEED_MANIFEST="d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf"
WARM_SEED_FILES=896
EXPECT_RUNNER_SHA="${EXPECT_RUNNER_SHA:-a98fb9998af8c7ad8a27aed50d323ae0a3dd3e932fb94f53c51fd0e5b47f9e19}"
EXPECT_CASES_SHA="${EXPECT_CASES_SHA:-60265d94d78e40684e63a9dc4f9703298230f8889830ca5c3831ec8c74d1a837}"
EXPECT_PROFILER_SHA="${EXPECT_PROFILER_SHA:-2fed71f89ac7bd0c97dc2f6224d080f4dd6f4f1cdd0c7dd953f0e52d9b5098d3}"
EXPECT_COMPARE_SHA="${EXPECT_COMPARE_SHA:-28163963f619419c79471f035d09661e574b8d2db4b63e963e7c95a9a6ec17a1}"
EXPECT_TRACE_DRIVER_SHA="${EXPECT_TRACE_DRIVER_SHA:-3abf2a6f33aea56f8dbd33aaaa622f81f75425cedb732be07e3929232712a648}"
EXPECT_MODEL_ANALYZER_SHA="${EXPECT_MODEL_ANALYZER_SHA:-b0b6c505ba188426762dd21f19cf1e612613f9498959be25011ff84f670f3d81}"
EXPECT_MODEL_COMPARE_SHA="${EXPECT_MODEL_COMPARE_SHA:-f208c8aec591c80fae59a62cefa1ebfda1c2fc7e240ba8d48f7c38d5ae3e669f}"

RESTORED=0; STOP_ATTEMPTED=0; RESTORE_OK=1; RESTORE_READY=0; RESTORE_ACTIVE=unknown
RESTORE_NPU=0; RESTORE_IN_PROGRESS=0; FINAL_LINE_PRINTED=0; SIGNAL_RECEIVED=""
LOCK_MODE=unknown; PRE_OK=1; FORK_REAL=""; C_SO_FILE=""; C_SO_SHA=""
P_PY=""; P_TN=""; P_T1=""; P_DIRECT=""; P_LAYOUT=""; P_SCATTER=""; P_PROBE=""; P_C=""
WARM_SEED_SELECTED=""; WARM_SRC_FILES=0; WARM_SRC_SHA=NA; BASE_PYTHONPATH=""

sha_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
snap_prod_all() {
  {
    find "$PROD_DJ_ROOT/cache" -mindepth 1 -maxdepth 1 -printf 'djc/%f\n' 2>/dev/null
    find "$PROD_DJ_ROOT/tmp" -mindepth 1 -maxdepth 1 -printf 'djt/%f\n' 2>/dev/null
    find "$PROD_TL_ROOT" -mindepth 1 -maxdepth 2 -printf 'tl/%P\n' 2>/dev/null
  } | LC_ALL=C sort
}
warm_manifest() { (cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --) | sha256sum | cut -d' ' -f1; }
pre_fail() { echo "PRE_FAIL $*"; PRE_OK=0; }

lock_held_by_ancestor() {
  local lock="$1" ino pids pid hp
  [ -r /proc/locks ] || return 1
  ino=$(stat -c '%i' "$lock" 2>/dev/null) || return 1
  [ -n "$ino" ] || return 1
  pids=$(awk -v ino="$ino" '$2=="FLOCK" { n=split($6, a, ":"); if (a[n]==ino) print $5 }' /proc/locks 2>/dev/null)
  [ -n "$pids" ] || return 1
  pid=$$
  while [ -n "$pid" ] && [ "$pid" != 0 ]; do
    for hp in $pids; do if [ "$hp" = "$pid" ]; then return 0; fi; done
    [ "$pid" = 1 ] && break
    pid=$(awk '{print $4}' "/proc/$pid/stat" 2>/dev/null || true)
  done
  return 1
}

restore() {
  if [ "${RESTORED:-0}" = 1 ]; then return 0; fi
  RESTORED=1
  if [ "$STOP_ATTEMPTED" != 1 ]; then echo "RESTORE_SKIPPED service_not_stopped $(date -Iseconds)"; RESTORE_OK=1; return 0; fi
  RESTORE_IN_PROGRESS=1
  echo "RESTORE_START $(date -Iseconds)"
  if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ]; then systemctl start ub950-api.service || true; fi
  local ok=0 active mainpid nrestarts npu_ok b i
  for i in $(seq 1 120); do
    b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true)
    if echo "$b" | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"'; then ok=1; echo "SERVICE_READY $(date -Iseconds) $b"; break; fi
    sleep 2
  done
  active=$(systemctl is-active ub950-api.service 2>/dev/null || true)
  mainpid=$(systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true)
  nrestarts=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)
  npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)
  RESTORE_READY=$ok; RESTORE_ACTIVE=$active; RESTORE_NPU=$npu_ok; RESTORE_OK=0
  if [ "$ok" = 1 ] && [ "$active" = active ] && [ "$nrestarts" = 0 ] && [ "$npu_ok" = 8 ]; then RESTORE_OK=1; fi
  echo "RESTORE_DONE ok=$ok active=$active mainpid=$mainpid nrestarts=$nrestarts npu_ok=$npu_ok restore_ok=$RESTORE_OK $(date -Iseconds)"
  RESTORE_IN_PROGRESS=0; return 0
}

on_signal() {
  if [ "$RESTORE_IN_PROGRESS" = 1 ]; then echo "SIGNAL_DURING_RESTORE sig=$1 $(date -Iseconds)"; return 0; fi
  SIGNAL_RECEIVED="$1"; echo "SIGNAL_RECEIVED sig=$1 $(date -Iseconds) service_stopped=$STOP_ATTEMPTED"; exit "$2"
}

on_exit() {
  local rc=$?
  trap '' INT TERM; trap - EXIT
  if [ "$STOP_ATTEMPTED" = 1 ] && [ "$RESTORED" != 1 ]; then restore; fi
  if [ "$STOP_ATTEMPTED" = 1 ] && [ "$RESTORE_OK" != 1 ]; then
    echo "RESTORE_FAIL_AFTER_RC rc=$rc restore_ok=0"
    if [ "$FINAL_LINE_PRINTED" != 1 ]; then echo "W2_ERROR_SCAN_DEVICE_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed rc=$rc restore_ok=0 $(date -Iseconds)"; FINAL_LINE_PRINTED=1; fi
    exit 98
  fi
  if [ "$FINAL_LINE_PRINTED" != 1 ]; then
    if [ -n "$SIGNAL_RECEIVED" ]; then echo "W2_ERROR_SCAN_DEVICE_WINDOW verdict=FAIL win=$WIN_ID reason=signal_${SIGNAL_RECEIVED} rc=$rc restore_ok=$RESTORE_OK $(date -Iseconds)"; FINAL_LINE_PRINTED=1;
    elif [ "$STOP_ATTEMPTED" = 1 ]; then echo "W2_ERROR_SCAN_DEVICE_WINDOW verdict=FAIL win=$WIN_ID reason=aborted_after_stop rc=$rc restore_ok=$RESTORE_OK $(date -Iseconds)"; FINAL_LINE_PRINTED=1; fi
  fi
  exit "$rc"
}
trap on_exit EXIT; trap 'on_signal INT 130' INT; trap 'on_signal TERM 143' TERM

case "$PREFLIGHT_ONLY" in 0|1) ;; *) echo "FATAL bad PREFLIGHT_ONLY=$PREFLIGHT_ONLY"; exit 2;; esac
case "$EXTERNAL_LOCK" in 0|1) ;; *) echo "FATAL bad EXTERNAL_LOCK=$EXTERNAL_LOCK"; exit 2;; esac
case "$MODEL_BENCH" in 0|1) ;; *) echo "FATAL bad MODEL_BENCH=$MODEL_BENCH"; exit 2;; esac
case "$WARM_SEED" in 0|1) ;; *) echo "FATAL bad WARM_SEED=$WARM_SEED"; exit 2;; esac
[ -d "$ROOT" ] || { echo "FATAL missing ROOT=$ROOT"; exit 2; }
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT (refusing to overwrite prior evidence)"; exit 2; fi
OUT_REAL=$(readlink -m "$OUT"); PROD_DJ_REAL=$(readlink -m "$PROD_DJ_ROOT"); PROD_TL_REAL=$(readlink -m "$PROD_TL_ROOT")
case "$OUT_REAL" in "$PROD_DJ_REAL"|"$PROD_DJ_REAL"/*) echo "FATAL OUT under prod ~/.dj: $OUT_REAL"; exit 2 ;; esac
case "$OUT_REAL" in "$PROD_TL_REAL"|"$PROD_TL_REAL"/*) echo "FATAL OUT under prod ~/.tilelang: $OUT_REAL"; exit 2 ;; esac
for c in flock stat awk systemctl curl npu-smi pgrep df timeout sha256sum find sort comm readlink tee seq python3 xargs; do
  command -v "$c" >/dev/null 2>&1 || { echo "FATAL missing command $c"; exit 2; }
done
if [ ! -f "$PINS_FILE" ]; then echo "FATAL pins_file_missing=$PINS_FILE (run build_w2_error_scan_isolated.sh first)"; exit 2; fi
mkdir -p "$(dirname "$LOCK")" 2>/dev/null || { echo "FATAL lock_dir_missing=$(dirname "$LOCK")"; exit 2; }
exec 9>"$LOCK" || { echo "FATAL_LOCK_OPEN lock=$LOCK"; exit 2; }
if [ "$EXTERNAL_LOCK" = 1 ]; then
  if lock_held_by_ancestor "$LOCK"; then LOCK_MODE=external_inherited; echo "LOCK_OK $(date -Iseconds) mode=external_inherited lock=$LOCK";
  else echo "FATAL_EXTERNAL_LOCK_NOT_HELD lock=$LOCK $(date -Iseconds)"; exit 4; fi
elif flock -n 9; then LOCK_MODE=internal; echo "LOCK_OK $(date -Iseconds) mode=internal lock=$LOCK"
elif lock_held_by_ancestor "$LOCK"; then LOCK_MODE=inherited_from_outer_flock; echo "LOCK_OK $(date -Iseconds) mode=inherited_from_outer_flock lock=$LOCK"
else echo "WINDOW_BUSY lock=$LOCK $(date -Iseconds)"; exit 4; fi
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT (refusing to overwrite prior evidence)"; exit 2; fi
mkdir -p "$OUT" || { echo "FATAL mkdir OUT failed: $OUT"; exit 2; }
exec > >(tee -a "$OUT/window.log") 2>&1
echo "LOCK_OK $(date -Iseconds) mode=$LOCK_MODE lock=$LOCK"
echo "W2_ERROR_SCAN_DEVICE_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) lock_mode=$LOCK_MODE out=$OUT"

echo "=== PREFLIGHT $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
for pair in "runner:$RUNNER:$EXPECT_RUNNER_SHA" "cases:$CASES:$EXPECT_CASES_SHA" "profiler:$PROFILER:$EXPECT_PROFILER_SHA" "compare:$COMPARE:$EXPECT_COMPARE_SHA" "trace_driver:$TRACE_DRIVER:$EXPECT_TRACE_DRIVER_SHA" "model_analyzer:$MODEL_ANALYZER:$EXPECT_MODEL_ANALYZER_SHA" "model_compare:$MODEL_COMPARE:$EXPECT_MODEL_COMPARE_SHA"; do
  name=${pair%%:*}; rest=${pair#*:}; path=${rest%%:*}; want=${rest#*:}
  if [ ! -f "$path" ]; then pre_fail "${name}_missing=$path"; else got=$(sha_of "$path"); if [ "$got" = "$want" ]; then echo "SCRIPT_SHA file=$name got=$got want=$want ok=1"; else pre_fail "${name}_sha got=$got want=$want"; fi; fi
done
PIN_ENV=$(python3 - "$PINS_FILE" <<'PY'
import json, shlex, sys
try:
    p = json.load(open(sys.argv[1], 'r', encoding='utf-8'))
except Exception as e:
    print('echo "PRE_FAIL pins_parse_error=%s" >&2' % str(e).replace('"', ''))
    sys.exit(0)
keys = {
    'P_PY': 'py_sha256', 'P_TN': 'tn_sha256', 'P_T1': 't1_sha256',
    'P_DIRECT': 'direct_sha256', 'P_LAYOUT': 'layout_sha256',
    'P_SCATTER': 'scatter_sha256', 'P_PROBE': 'probe_sha256',
    'P_C': 'c_so_sha256', 'FORK_PIN': 'fork_path',
}
for envk, jk in keys.items():
    v = p.get(jk, '')
    print('%s=%s' % (envk, shlex.quote(str(v))))
PY
)
eval "$PIN_ENV"
if [ -n "${FORK_PIN:-}" ] && [ "$FORK" = "$FORK_DEFAULT" ]; then FORK="$FORK_PIN"; fi
[ -n "$P_PROBE" ] && [ -n "$P_DIRECT" ] && [ -n "$P_PY" ] && [ -n "$P_C" ] || pre_fail "pins_missing_keys file=$PINS_FILE"
[ "$P_PROBE" = "$EXPECT_PROBE" ] || pre_fail "pins_probe got=$P_PROBE want=$EXPECT_PROBE"
[ "$P_DIRECT" = "$EXPECT_DIRECT" ] || pre_fail "pins_direct got=$P_DIRECT want=$EXPECT_DIRECT"
[ "$P_PY" = "$EXPECT_PY" ] || pre_fail "pins_py got=$P_PY want=$EXPECT_PY"
FORK_REAL=$(readlink -f "$FORK" 2>/dev/null || true)
if [ -z "$FORK_REAL" ] || [ ! -d "$FORK_REAL" ]; then pre_fail "fork_missing=$FORK"; fi
[ -d "$DI" ] || pre_fail "di_missing=$DI"
check_file() {
  local arm=$1 tag=$2 rel=$3 want=$4 p got
  p="$FORK_REAL/$rel"
  if [ ! -f "$p" ]; then pre_fail "fork_${tag}_missing=$p"; return; fi
  got=$(sha_of "$p")
  if [ "$got" = "$want" ]; then echo "FORK_SHA arm=$arm file=$tag got=$got want=$want ok=1"; else pre_fail "fork_${arm}_${tag}_sha got=$got want=$want"; fi
}
if [ -n "$FORK_REAL" ] && [ -d "$FORK_REAL" ]; then
  check_file new py deep_ep/buffers/ub_ep.py "$P_PY"
  check_file new tn deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp "$P_TN"
  check_file new t1 deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp "$P_T1"
  check_file new direct deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp "$P_DIRECT"
  check_file new layout deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp "$P_LAYOUT"
  check_file new scatter deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp "$P_SCATTER"
  check_file new probe csrc/ub_ep_probe.hpp "$P_PROBE"
  mapfile -t c_files < <(find "$FORK_REAL/deep_ep" -maxdepth 1 \( -type f -o -type l \) -name '_C*.so' 2>/dev/null | LC_ALL=C sort)
  if [ "${#c_files[@]}" -ne 1 ] || [ ! -e "${c_files[0]}" ]; then pre_fail "fork_c_so_count=${#c_files[@]} fork=$FORK_REAL";
  else
    C_SO_FILE=${c_files[0]}; C_SO_REAL=$(readlink -f "$C_SO_FILE"); C_SO_SHA=$(sha_of "$C_SO_REAL")
    case "$C_SO_REAL" in "$FORK_REAL"/*) ;; *) pre_fail "c_so_outside real=$C_SO_REAL fork=$FORK_REAL" ;; esac
    echo "FORK_C_SO file=$C_SO_FILE real=$C_SO_REAL sha=$C_SO_SHA want=$P_C"
    if [ "$C_SO_SHA" != "$P_C" ]; then pre_fail "fork_c_so_sha got=$C_SO_SHA want=$P_C"; fi
  fi
fi

if [ "$MODEL_BENCH" = 1 ]; then
  for d in "$DI" "$ISO_ROOT" "$PROD_DI"; do [ -d "$d" ] || pre_fail "missing_dir:$d"; done
  [ -d "$MODEL" ] || pre_fail "model_missing:$MODEL"
  [ "$(basename "${MODEL%/}")" = "DeepSeek-V4.1-Flash-1214" ] || pre_fail "model_name_not_1214:$MODEL"
  [ -f "$MODEL/config.json" ] || pre_fail "model_config_missing:$MODEL/config.json"
  for f in "$ENV_SCRIPT" "$DI/deepinfer/__init__.py" "$DI/deepinfer/pcie_engram.py" "$DI/vendor/DeepSelect/deep_select/__init__.py" "$DI/examples/_config.py" "$DI/examples/_launch.py" "$DI/examples/experiments_pcie_metrics_gate5.py"; do
    [ -f "$f" ] || pre_fail "missing_model_file:$f"
  done
  [ -d "$PROD_DI" ] && [ -d "$FORK_REAL/deep_ep" ] || pre_fail "model_dirs_incomplete"
  if [ -e "$PROD_DI/examples/experiments_pcie_metrics_gate5.py" ]; then pre_fail "prod_gate5_path_exists"; fi
  if [ -f "$DI/deepinfer/pcie_engram.py" ]; then got=$(sha_of "$DI/deepinfer/pcie_engram.py"); [ "$got" = "$EXPECT_ENGRAM_PENG" ] || pre_fail "engram_peng_sha got=$got want=$EXPECT_ENGRAM_PENG"; echo "PIN_OK engram_peng $got"; fi
  if [ -f "$DI/examples/experiments_pcie_metrics_gate5.py" ]; then got=$(sha_of "$DI/examples/experiments_pcie_metrics_gate5.py"); [ "$got" = "$EXPECT_ENGRAM_GATE5" ] || pre_fail "engram_gate5_sha got=$got want=$EXPECT_ENGRAM_GATE5"; echo "PIN_OK engram_gate5 $got"; fi
  if [ -f "$PROD_DI/deepinfer/pcie_engram.py" ]; then got=$(sha_of "$PROD_DI/deepinfer/pcie_engram.py"); [ "$got" = "$EXPECT_PROD_PENG" ] || pre_fail "prod_peng_sha got=$got want=$EXPECT_PROD_PENG"; echo "PIN_OK prod_peng $got"; fi
  di_so_dir="$DI/deepinfer/_so/ascend-x86_64"
  mapfile -t di_so_files < <(find "$di_so_dir" -maxdepth 1 -name '_C*.so' 2>/dev/null | LC_ALL=C sort)
  if [ "${#di_so_files[@]}" -ne 1 ]; then pre_fail "engram_di_so_count=${#di_so_files[@]} dir=$di_so_dir"; else
    di_so_real=$(readlink -f "${di_so_files[0]}")
    case "$di_so_real" in "$DI"/build/*) ;; *) pre_fail "engram_di_so_outside_build:$di_so_real" ;; esac
    if [ -n "$di_so_real" ] && [ -f "$di_so_real" ]; then got=$(sha_of "$di_so_real"); [ "$got" = "$EXPECT_ENGRAM_DI_SO" ] || pre_fail "engram_di_so_sha got=$got want=$EXPECT_ENGRAM_DI_SO"; echo "PIN_OK engram_di_so $got"; else pre_fail "engram_di_so_missing:$di_so_real"; fi
  fi
  ENV_SCRIPT_SHA=$(sha_of "$ENV_SCRIPT")
  echo "ISO_SCRIPTS env_exp_sha=$ENV_SCRIPT_SHA observed=$OBSERVED_ENV_SCRIPT_SHA"
  if [ -n "$ENV_SCRIPT_SHA" ] && [ "$ENV_SCRIPT_SHA" != "$OBSERVED_ENV_SCRIPT_SHA" ]; then echo "ISO_SCRIPT_NOTE env_exp_sha_differs_observed=$OBSERVED_ENV_SCRIPT_SHA"; fi
  if [ "$WARM_SEED" = 1 ]; then
    if [ -n "$WARM_SEED_SRC" ] && [ -d "$WARM_SEED_SRC/deep_ep" ] && [ -d "$WARM_SEED_SRC/tilelang" ] && [ -d "$WARM_SEED_SRC/deep_gemm" ]; then
      cand_real=$(readlink -m "$WARM_SEED_SRC")
      case "$cand_real" in "$PROD_DJ_REAL"|"$PROD_DJ_REAL"/*|"$PROD_TL_REAL"|"$PROD_TL_REAL"/*|"$DI"|"$DI"/*|"$PROD_DI"|"$PROD_DI"/*) pre_fail "warm_seed_forbidden_path=$cand_real";; esac
      n=$(find "$cand_real" -type f 2>/dev/null | wc -l | tr -d ' ')
      sha=$(warm_manifest "$cand_real")
      if [ "$n" = "$WARM_SEED_FILES" ] && [ "$sha" = "$EXPECT_WARM_SEED_MANIFEST" ]; then WARM_SEED_SELECTED="$cand_real"; WARM_SRC_FILES=$n; WARM_SRC_SHA=$sha; echo "WARM_SEED_PRE src=$cand_real files=$n manifest_sha=$sha";
      else echo "PRE_FAIL warm_seed_pin_mismatch files=$n sha=$sha expect_files=$WARM_SEED_FILES expect_sha=$EXPECT_WARM_SEED_MANIFEST src=$cand_real"; PRE_OK=0; fi
    else pre_fail "warm_seed_unavailable:$WARM_SEED_SRC"; fi
  else echo "WARM_SEED_PRE disabled"; fi
fi

if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ]; then :; else pre_fail service_not_active; fi
if ! curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"'; then pre_fail healthz_not_ready; fi
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || pre_fail nrestarts_nonzero
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || pre_fail npu_not_8
if ! df -B1 "$OUT" | awk 'NR==2 {exit !($4 >= 10737418240)}'; then pre_fail disk_lt_10GiB; fi
if pgrep -af 'w2_error_scan_device_runner\.py|w2_error_scan_trace_driver\.py|n32_trace_driver\.py|launch_dp|experiments_pcie_metrics|w1_direct_parity_runner|real_model_tn_parity|ub_tn_smoke' > "$OUT/stray_before.txt" 2>&1; then pre_fail stray_process; cat "$OUT/stray_before.txt"; fi
if [ "$PRE_OK" != 1 ]; then echo "W2_ERROR_SCAN_DEVICE_WINDOW_PREFLIGHT verdict=FAIL win=$WIN_ID $(date -Iseconds)"; exit 3; fi
{
  echo "time=$(date -Iseconds) win=$WIN_ID host=$(hostname)"
  echo "fork=$FORK_REAL pins_file=$PINS_FILE"
  echo "base_py=$P_PY base_tn=$P_TN base_t1=$P_T1 direct=$P_DIRECT layout=$P_LAYOUT scatter=$P_SCATTER"
  echo "probe=$P_PROBE c_so=$P_C di=$DI model=$MODEL model_bench=$MODEL_BENCH warm_seed=$WARM_SEED warm_seed_src=$WARM_SEED_SELECTED"
  echo "runner=$RUNNER runner_sha=$EXPECT_RUNNER_SHA compare=$COMPARE compare_sha=$EXPECT_COMPARE_SHA cases_sha=$EXPECT_CASES_SHA"
} > "$OUT/fork_identity.txt" 2>&1
sha256sum "$RUNNER" "$COMPARE" "$CASES" "$PROFILER" "$TRACE_DRIVER" "$MODEL_ANALYZER" "$MODEL_COMPARE" "$SCRIPT_DIR/run_w2_error_scan_device_window.sh" > "$OUT/scripts.sha256" 2>&1 || true
if [ "$PREFLIGHT_ONLY" = 1 ]; then echo "W2_ERROR_SCAN_DEVICE_WINDOW_PREFLIGHT verdict=PASS_PREFLIGHT_ONLY win=$WIN_ID fork=$FORK_REAL c_so=$P_C probe=$P_PROBE direct=$P_DIRECT model_bench=$MODEL_BENCH $(date -Iseconds)"; exit 0; fi
echo "W2_ERROR_SCAN_DEVICE_WINDOW_PREFLIGHT verdict=PASS win=$WIN_ID fork=$FORK_REAL c_so=$P_C probe=$P_PROBE direct=$P_DIRECT model_bench=$MODEL_BENCH $(date -Iseconds)"

snap_prod_all > "$OUT/prod_cache_before.txt"
PROD_BEFORE_N=$(wc -l < "$OUT/prod_cache_before.txt" | tr -d ' ')
echo "PROD_CACHE_SNAPSHOT phase=before entries=$PROD_BEFORE_N roots=$PROD_DJ_ROOT/cache,$PROD_DJ_ROOT/tmp,$PROD_TL_ROOT $(date -Iseconds)"
echo "=== STOP_SERVICE $(date -Iseconds)"
STOP_ATTEMPTED=1; RESTORE_OK=0
systemctl stop ub950-api.service || true
STOP_STATE=unknown; STOP_ISACTIVE=unknown; STOP_MAINPID=unknown; STOP_NPU=0
for i in $(seq 1 30); do STOP_STATE=$(systemctl show -p ActiveState --value ub950-api.service 2>/dev/null || true); [ "$STOP_STATE" = inactive ] && break; sleep 1; done
STOP_ISACTIVE=$(systemctl is-active ub950-api.service 2>/dev/null || true)
STOP_MAINPID=$(systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true)
if [ "$STOP_STATE" != inactive ] || [ "$STOP_ISACTIVE" != inactive ] || [ "$STOP_MAINPID" != 0 ]; then
  echo "FATAL_SERVICE_NOT_INACTIVE state=$STOP_STATE is_active=$STOP_ISACTIVE mainpid=$STOP_MAINPID"; exit 5
fi
for i in $(seq 1 30); do STOP_NPU=$(npu-smi info 2>/dev/null | grep -c OK || true); [ "$STOP_NPU" = 8 ] && break; sleep 1; done
echo "SERVICE_STOPPED $(date -Iseconds) state=$STOP_STATE is_active=$STOP_ISACTIVE mainpid=$STOP_MAINPID npu_ok=$STOP_NPU inactive_assert=OK"
if [ "$STOP_NPU" != 8 ]; then echo "FATAL_NPU npu_ok=$STOP_NPU want=8"; exit 5; fi
if [ -f "$ENV_SCRIPT_DEEPINFER" ]; then source "$ENV_SCRIPT_DEEPINFER" >/dev/null 2>&1 || true; fi
export HOME="$MCH_HOME" MASTER_ADDR=127.0.0.1
unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR DEEPINFER_ENFORCE_EAGER 2>/dev/null || true
export PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_UB_EP=1 DEEPINFER_USE_NEXTN_DECODE=0 ASCEND_GLOBAL_LOG_LEVEL=2
BASE_PYTHONPATH=${PYTHONPATH:-}

run_kernel_arm() {
  local label=$1 env=$2 arm_out="$OUT/$1" cache="$OUT/jit-$1" log="$OUT/$1/runner.log" rc=0
  mkdir -p "$arm_out" "$cache" || { echo "ARM_SETUP_FAIL label=$label"; return 2; }
  if [ -n "$(find "$cache" -mindepth 1 -print -quit 2>/dev/null)" ]; then echo "ARM_CACHE_NOT_FRESH label=$label cache=$cache"; return 2; fi
  export EP_JIT_CACHE_DIR="$cache"
  unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR 2>/dev/null || true
  if [ -n "$BASE_PYTHONPATH" ]; then export PYTHONPATH="$FORK_REAL:$DI:$BASE_PYTHONPATH"; else export PYTHONPATH="$FORK_REAL:$DI"; fi
  export UB950_EP_COMBINE_DIRECT=1
  export UB950_EP_ERROR_SCAN_V2="$env"
  echo "=== ARM_START env=$env label=$label fork=$FORK_REAL jit_cache=$cache scan_v2=$UB950_EP_ERROR_SCAN_V2 $(date -Iseconds)"
  ( timeout "$ARM_TIMEOUT" python3 -u "$RUNNER" --env "$env" --label "$label" --fork "$FORK_REAL" --pins-file "$PINS_FILE" --out "$arm_out" ) > "$log" 2>&1
  rc=$?
  if [ "$rc" = 0 ]; then
    if ! grep -qE "^W2_ERROR_SCAN_CONTEXT_INIT device=0 method=torch\.npu\.set_device current_device=0 ok=1$" "$log"; then
      echo "ARM_CONTEXT_INIT_MISSING label=$label"; rc=1
    fi
    if ! grep -qE "^W2_ERROR_SCAN_ARM label=${label} env=${env} verdict=PASS cases=[0-9]+ steps=[0-9]+ outputs=[0-9]+" "$log"; then
      echo "ARM_VERDICT_LINE_MISSING label=$label expected=W2_ERROR_SCAN_ARM verdict=PASS"; rc=1
    fi
    local has_v2=0 has_old=0 has_any=0
    if [ -n "$(find "$cache" -iname '*ub_direct_error_scan_v2*' -print -quit 2>/dev/null)" ]; then has_v2=1; fi
    if [ -n "$(find "$cache" -iname '*ub_direct_error_scan_kernel*' -o -iname '*ub_direct_error_scan.*' -print -quit 2>/dev/null)" ]; then has_old=1; fi
    if [ -n "$(find "$cache" -mindepth 1 -print -quit 2>/dev/null)" ]; then has_any=1; fi
    echo "ARM_CACHE_EVIDENCE label=$label env=$env cache=$cache nonempty=$has_any old_scan_present=$has_old v2_scan_present=$has_v2"
    if [ "$has_any" != 1 ]; then echo "ARM_CACHE_EMPTY label=$label"; rc=1; fi
    if [ "$env" = 1 ] && [ "$has_v2" != 1 ]; then echo "ARM_CANDIDATE_CACHE_MISSING label=$label"; rc=1; fi
    if [ "$env" = 0 ] && [ "$has_v2" = 1 ]; then echo "ARM_BASELINE_CACHE_HAS_CANDIDATE label=$label"; rc=1; fi
  fi
  echo "ARM_RC label=$label env=$env rc=$rc $(date -Iseconds)"; tail -20 "$log" || true; return "$rc"
}
run_kernel_arm E0 0; R1=$?
run_kernel_arm E1 1; R2=$?

echo "=== COMPARE $(date -Iseconds)"
python3 -u "$COMPARE" --root "$OUT" --env0-dir "$OUT/E0" --env1-dir "$OUT/E1" --out-json "$OUT/compare.json" > "$OUT/compare.log" 2>&1
CMP_RC=$?
cat "$OUT/compare.log" || true
if [ "$CMP_RC" = 0 ]; then
  if ! grep -qE '^W2_ERROR_SCAN_PARITY verdict=PASS cases=[0-9]+ steps=[0-9]+ outputs=[0-9]+ errors=0 byte_diff=0 oracle_diff=0 coverage=PASS bench_gate=PASS' "$OUT/compare.log"; then
    echo "COMPARE_VERDICT_LINE_MISSING want=W2_ERROR_SCAN_PARITY_verdict_PASS"; CMP_RC=1
  fi
  if [ ! -s "$OUT/compare.json" ]; then echo "COMPARE_JSON_MISSING path=$OUT/compare.json"; CMP_RC=1; fi
fi

M_RC=0; MODEL_CMP_RC=0; MODEL_STATE=SKIPPED
if [ "$MODEL_BENCH" = 1 ]; then
  MODEL_STATE=RUN
  prepare_model_cache() {
    local label=$1 model_dir="$OUT/model/$1" cache_root="$OUT/model/$1/cache/deepinfer"
    mkdir -p "$cache_root/deep_ep" "$cache_root/tilelang" "$cache_root/deep_gemm" "$model_dir/prof" "$model_dir/tmp" "$model_dir/xdg" || return 1
    if [ "$WARM_SEED" = 1 ] && [ -n "$WARM_SEED_SELECTED" ]; then
      cp -a "$WARM_SEED_SELECTED/deep_ep/." "$cache_root/deep_ep/" || return 1
      cp -a "$WARM_SEED_SELECTED/tilelang/." "$cache_root/tilelang/" || return 1
      cp -a "$WARM_SEED_SELECTED/deep_gemm/." "$cache_root/deep_gemm/" || return 1
      local n sha
      n=$(find "$cache_root" -type f 2>/dev/null | wc -l | tr -d ' ')
      sha=$(warm_manifest "$cache_root")
      echo "MODEL_CACHE_SEED label=$label files=$n manifest_sha=$sha"
      if [ "$n" != "$WARM_SEED_FILES" ] || [ "$sha" != "$EXPECT_WARM_SEED_MANIFEST" ]; then echo "MODEL_CACHE_SEED_MISMATCH label=$label"; return 1; fi
    else
      echo "MODEL_CACHE_SEED label=$label cold=1"
    fi
    return 0
  }
  run_model_arm() {
    local label=$1 env=$2 model_dir="$OUT/model/$1" cache_root="$OUT/model/$1/cache/deepinfer" log="$OUT/model/$1/driver.log" rc=0
    mkdir -p "$model_dir" || return 2
    if ! prepare_model_cache "$label"; then echo "MODEL_CACHE_FAIL label=$label"; return 2; fi
    (
      unset PYTHONPATH DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK JIT_CACHE_DIR DJ_JIT_CACHE_DIR 2>/dev/null || true
      for v in $(compgen -v UB950_EP_ 2>/dev/null); do unset "$v"; done
      export EXP_ROOT="$OUT/model" EXP_LABEL=engram EXP="$DI" FORK="$FORK_REAL" OUT="$cache_root" PROD_DI="$PROD_DI" EXP_SHAPE_GUARD=0 ENV_EXP_NO_MKDIR=1
      if [ ! -f "$ENV_SCRIPT" ]; then echo "ENV_SCRIPT_MISSING $ENV_SCRIPT"; exit 9; fi
      if ! source "$ENV_SCRIPT" > "$model_dir/env_source.log" 2>&1; then echo "ENV_SOURCE_FAIL"; exit 9; fi
      unset DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
      export EXP_ROOT EXP_LABEL EXP FORK OUT PROD_DI EXP_SHAPE_GUARD
      export HOME="$MCH_HOME" WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
      export DEEPINFER_DP_GRAPH_CONSENSUS=auto
      export UB950_EP_COMBINE_DIRECT=1 UB950_EP_ERROR_SCAN_V2="$env" UB950_EP_OVERLAP_TN=1
      export DEEPINFER_JIT_CACHE_DIR="$cache_root" EP_JIT_CACHE_DIR="$cache_root/deep_ep" JIT_CACHE_DIR="$cache_root/deep_ep" TILELANG_CACHE_DIR="$cache_root/tilelang" DG_JIT_CACHE_DIR="$cache_root/deep_gemm" DEEPINFER_TORCH_PROFILER_DIR="$model_dir/prof" TMPDIR="$model_dir/tmp" XDG_CACHE_HOME="$model_dir/xdg"
      {
        echo "label=$label env=$env"
        for _v in PYTHONPATH UB950_UB_FORK UB950_EP_COMBINE_DIRECT UB950_EP_ERROR_SCAN_V2 UB950_EP_OVERLAP_TN DEEPINFER_UB_EP DEEPINFER_PCIE_ENGRAM DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE DEEPINFER_ENFORCE_EAGER DEEPINFER_USE_NEXTN_DECODE DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_JIT_CACHE_DIR EP_JIT_CACHE_DIR JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR TMPDIR XDG_CACHE_HOME HOME WORLD_SIZE RANK MASTER_ADDR ASCEND_RT_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
          echo "$_v=$(printenv "$_v" 2>/dev/null || true)"
        done
      } > "$model_dir/env.txt"
      case "${PYTHONPATH:-}" in "$FORK_REAL:$DI/vendor/DeepSelect:$DI"|"$FORK_REAL:$DI/vendor/DeepSelect:$DI":*) ;; *) echo "ENV_CHECK_FAIL pythonpath=${PYTHONPATH:-}"; exit 9;; esac
      case ":${PYTHONPATH:-}:" in *":$PROD_DI"*|*":$PROD_DI/"*) echo "ENV_CHECK_FAIL prod_pythonpath"; exit 9;; esac
      [ "${UB950_UB_FORK:-}" = "$FORK_REAL" ] || { echo "ENV_CHECK_FAIL UB950_UB_FORK=${UB950_UB_FORK:-}"; exit 9; }
      for kv in DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1 DEEPINFER_UB_EP=1 DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 UB950_EP_CAP_POLICY=tiered UB950_EP_FAST=1 UB950_EP_FAST_TN=1 UB950_EP_OVERFLOW_WATCH=1 UB950_EP_OVERLAP_TN=1 UB950_EP_COMBINE_DIRECT=1 UB950_EP_ERROR_SCAN_V2=$env PYTHONDONTWRITEBYTECODE=1; do
        key=${kv%%=*}; want=${kv#*=}; cur=$(printenv "$key" 2>/dev/null || true)
        [ "$cur" = "$want" ] || { echo "ENV_CHECK_FAIL $key=$cur want=$want"; exit 9; }
      done
      for uv in DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN DEEPINFER_CAP_GATE_REQUIRE_FAST_TN DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG DJ_JIT_CACHE_DIR; do
        cur=$(printenv "$uv" 2>/dev/null || true); [ -z "$cur" ] || { echo "ENV_CHECK_FAIL $uv=$cur want=unset"; exit 9; }
      done
      for cv in DEEPINFER_JIT_CACHE_DIR EP_JIT_CACHE_DIR JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR TMPDIR XDG_CACHE_HOME; do
        val=$(printenv "$cv" 2>/dev/null || true)
        case "$val" in "$cache_root"|"$cache_root"/*|"$model_dir"/*) ;; *) echo "ENV_CHECK_FAIL $cv=$val want_under=$model_dir/cache"; exit 9;; esac
        case "$val" in *":"*|"$PROD_DJ_ROOT"*|"$PROD_TL_ROOT"*|"$PROD_DI"*) echo "ENV_CHECK_FAIL ${cv}_bad=$val"; exit 9;; esac
      done
      [ "${DEEPINFER_JIT_CACHE_DIR:-}" = "$cache_root" ] || { echo "ENV_CHECK_FAIL jit_dir_exact"; exit 9; }
      [ "${EP_JIT_CACHE_DIR:-}" = "$cache_root/deep_ep" ] || { echo "ENV_CHECK_FAIL ep_jit_dir_exact"; exit 9; }
      orig=$(cd "$DI" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deepinfer"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$DI/deepinfer/__init__.py" ] || { echo "ENV_CHECK_FAIL deepinfer_origin=$orig"; exit 9; }
      orig=$(cd "$DI" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deep_select"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$DI/vendor/DeepSelect/deep_select/__init__.py" ] || { echo "ENV_CHECK_FAIL deep_select_origin=$orig"; exit 9; }
      orig=$(cd "$DI" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deep_ep"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$FORK_REAL/deep_ep/__init__.py" ] || { echo "ENV_CHECK_FAIL deep_ep_origin=$orig"; exit 9; }
      echo "ENV_CHECK_OK label=$label env=$env" > "$model_dir/env_check_ok.txt"
      cd "$DI" || exit 9
      timeout --kill-after=30s "$MODEL_TIMEOUT" python3 -u "$TRACE_DRIVER" --deepinfer-root "$DI" --ub-fork "$FORK_REAL" --n 32 --out "$model_dir/trace" --run-id "${WIN_ID}-${label}" --active-steps 2 --warm-decode 2 --settle-seconds 0.5 --max-seqs 32 --gpu-mem 0.85 --window-id "$WIN_ID"
    ) > "$log" 2>&1
    rc=$?
    echo "MODEL_ARM_RC label=$label env=$env rc=$rc $(date -Iseconds)"; grep -aE 'P1B_TRACE_DRIVER|P1B_TRACE_RANK_|ENV_CHECK_FAIL|ENV_SOURCE_FAIL|Traceback|Error' "$log" | tail -20 || true
    if [ "$rc" = 0 ]; then
      if ! grep -qE '^P1B_TRACE_DRIVER verdict=PASS N=32 ' "$log"; then echo "MODEL_DRIVER_LINE_MISSING label=$label"; rc=1; fi
      if [ ! -f "$model_dir/trace/capture_manifest.json" ]; then echo "MODEL_CAPTURE_MANIFEST_MISSING label=$label"; rc=1; fi
      if [ "$rc" = 0 ]; then
        local arm_name=old; [ "$env" = 1 ] && arm_name=v2
        python3 -u "$MODEL_ANALYZER" --run-dir "$model_dir/trace" --arm "$arm_name" --active-steps 2 --out-json "$model_dir/analysis.json" > "$model_dir/analysis.log" 2>&1
        local arc=$?
        cat "$model_dir/analysis.log" || true
        if [ "$arc" != 0 ] || ! grep -qE "^W2_ERROR_SCAN_MODEL_ANALYSIS arm=${arm_name} .* ok=1$" "$model_dir/analysis.log"; then echo "MODEL_ANALYSIS_FAIL label=$label rc=$arc"; rc=1; fi
      fi
      local cache_ep="$cache_root/deep_ep/cache" has_v2=0 has_old=0
      if [ -d "$cache_ep" ]; then
        if [ -n "$(find "$cache_ep" -maxdepth 1 -name 'ub_direct_error_scan_v2*' -print -quit 2>/dev/null)" ]; then has_v2=1; fi
        if [ -n "$(find "$cache_ep" -maxdepth 1 -name 'ub_direct_error_scan.*' -print -quit 2>/dev/null)" ]; then has_old=1; fi
      fi
      echo "MODEL_CACHE_EVIDENCE label=$label env=$env cache=$cache_ep old_scan_present=$has_old v2_scan_present=$has_v2"
      if [ "$env" = 1 ] && [ "$has_v2" != 1 ]; then echo "MODEL_CANDIDATE_CACHE_MISSING label=$label"; rc=1; fi
      if [ "$env" = 0 ] && [ "$has_v2" = 1 ]; then echo "MODEL_BASELINE_CACHE_HAS_CANDIDATE label=$label"; rc=1; fi
    fi
    return "$rc"
  }
  run_model_arm A 0; MR1=$?
  run_model_arm B 1; MR2=$?
  if [ "$MR1" = 0 ] && [ "$MR2" = 0 ]; then
    echo "=== MODEL_COMPARE $(date -Iseconds)"
    python3 -u "$MODEL_COMPARE" --old-json "$OUT/model/A/analysis.json" --new-json "$OUT/model/B/analysis.json" --out-json "$OUT/model_bench_compare.json" > "$OUT/model_bench_compare.log" 2>&1
    MODEL_CMP_RC=$?
    cat "$OUT/model_bench_compare.log" || true
    if [ "$MODEL_CMP_RC" = 0 ]; then MODEL_STATE=PASS; elif grep -qE '^W2_ERROR_SCAN_MODEL_BENCH verdict=FAIL' "$OUT/model_bench_compare.log"; then MODEL_STATE=NO_BENEFIT; else MODEL_STATE=FAIL; fi
  else
    M_RC=1; MODEL_CMP_RC=1; MODEL_STATE=FAIL
    echo "MODEL_ARM_FAIL a_rc=$MR1 b_rc=$MR2"
  fi
  if [ "$MR1" != 0 ] || [ "$MR2" != 0 ] || [ "$MODEL_CMP_RC" != 0 ]; then M_RC=1; fi
fi

echo "=== RESTORE $(date -Iseconds)"
restore
snap_prod_all > "$OUT/prod_cache_after.txt"
PROD_AFTER_N=$(wc -l < "$OUT/prod_cache_after.txt" | tr -d ' ')
PROD_NEW=$(LC_ALL=C comm -13 "$OUT/prod_cache_before.txt" "$OUT/prod_cache_after.txt" | tee "$OUT/prod_cache_new.txt" | wc -l | tr -d ' ')
PROD_REMOVED=$(LC_ALL=C comm -23 "$OUT/prod_cache_before.txt" "$OUT/prod_cache_after.txt" | tee "$OUT/prod_cache_removed.txt" | wc -l | tr -d ' ')
DJ_NEW=$(grep -c '^djc/' "$OUT/prod_cache_new.txt" || true)
DJ_RM=$(grep -c '^djc/' "$OUT/prod_cache_removed.txt" || true)
DTT_NEW=$(grep -c '^djt/' "$OUT/prod_cache_new.txt" || true)
DTT_RM=$(grep -c '^djt/' "$OUT/prod_cache_removed.txt" || true)
TL_NEW=$(grep -c '^tl/' "$OUT/prod_cache_new.txt" || true)
TL_RM=$(grep -c '^tl/' "$OUT/prod_cache_removed.txt" || true)
echo "PROD_CACHE_SNAPSHOT phase=after before_entries=$PROD_BEFORE_N after_entries=$PROD_AFTER_N new_total=$PROD_NEW removed_total=$PROD_REMOVED dj_new=$DJ_NEW dj_removed=$DJ_RM dj_tmp_new=$DTT_NEW tilelang_new=$TL_NEW $(date -Iseconds)"
if [ "$PROD_NEW" = 0 ] && [ "$PROD_REMOVED" = 0 ]; then echo "CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0 prod_dj_tmp_new_total=0 prod_tilelang_new_total=0"; else echo "CACHE_ISOLATION verdict=FAIL prod_dj_new_total=$DJ_NEW prod_dj_removed_total=$DJ_RM prod_dj_tmp_new_total=$DTT_NEW prod_tilelang_new_total=$TL_NEW"; fi
if [ "$RESTORE_OK" != 1 ]; then
  echo "W2_ERROR_SCAN_DEVICE_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed env0_rc=$R1 env1_rc=$R2 compare_rc=$CMP_RC model_bench_rc=$M_RC prod_dj_new_total=$PROD_NEW restore_ok=$RESTORE_OK restore_active=$RESTORE_ACTIVE restore_npu=$RESTORE_NPU $(date -Iseconds)"
  FINAL_LINE_PRINTED=1; exit 98
fi
if [ "$R1" = 0 ] && [ "$R2" = 0 ] && [ "$CMP_RC" = 0 ] && [ "$M_RC" = 0 ] && [ "$PROD_NEW" = 0 ] && [ "$PROD_REMOVED" = 0 ]; then
  read -r B_OLD B_NEW B_SPD < <(python3 - "$OUT/compare.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], 'r', encoding='utf-8'))
m = (((d.get('bench') or {}).get('geometries') or {}).get('model_T32_M896') or {})
print('%.3f %.3f %.3f' % (m.get('old_profiled_us') or 0.0, m.get('v2_profiled_us') or 0.0, m.get('speedup') or 0.0))
PY
)
  MO_OLD=NA; MO_NEW=NA; MO_RED=NA; MO_REDP=NA; MO_STEPD=NA
  if [ -f "$OUT/model_bench_compare.json" ]; then
    read -r MO_OLD MO_NEW MO_RED MO_REDP MO_STEPD < <(python3 - "$OUT/model_bench_compare.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], 'r', encoding='utf-8'))
def f(x):
    return ('%.4f' % x) if isinstance(x, (int, float)) else 'NA'
print('%s %s %s %s %s' % (f(d.get('old_error_scan_ms_per_step')), f(d.get('v2_error_scan_ms_per_step')), f(d.get('reduction_ms')), f(d.get('reduction_pct')), f(d.get('step_delta_ms'))))
PY
)
  fi
  echo "W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS win=$WIN_ID env0_rc=$R1 env1_rc=$R2 compare_rc=$CMP_RC parity=PASS bench_gate=PASS bench_model_old_us=$B_OLD bench_model_v2_us=$B_NEW bench_speedup=$B_SPD model_bench=$MODEL_STATE model_bench_rc=$MODEL_CMP_RC model_old_ms=$MO_OLD model_v2_ms=$MO_NEW model_reduction_ms=$MO_RED model_reduction_pct=$MO_REDP model_step_delta_ms=$MO_STEPD profiler=level1_text_profiled prod_dj_new_total=$PROD_NEW prod_dj_removed_total=$PROD_REMOVED prod_dj_tmp_new_total=$DTT_NEW prod_tilelang_new_total=$TL_NEW restore_ok=$RESTORE_OK restore_active=$RESTORE_ACTIVE restore_npu=$RESTORE_NPU $(date -Iseconds)"
  FINAL_LINE_PRINTED=1; exit 0
fi
echo "W2_ERROR_SCAN_DEVICE_WINDOW verdict=FAIL win=$WIN_ID reason=arm_or_compare_or_model_or_cache env0_rc=$R1 env1_rc=$R2 compare_rc=$CMP_RC model_bench=$MODEL_STATE model_bench_rc=$M_RC prod_dj_new_total=$PROD_NEW prod_dj_removed_total=$PROD_REMOVED restore_ok=$RESTORE_OK restore_active=$RESTORE_ACTIVE restore_npu=$RESTORE_NPU $(date -Iseconds)"
FINAL_LINE_PRINTED=1; exit 1
