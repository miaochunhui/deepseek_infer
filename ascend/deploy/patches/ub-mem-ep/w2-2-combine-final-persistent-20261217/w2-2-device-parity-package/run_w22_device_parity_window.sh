#!/bin/bash
# W2-2 combine_final persistent device parity/microbench exclusive window.
# lock -> preflight (service stays active; never stop before PRE_OK=1) ->
# PREFLIGHT_ONLY=1 exits 0 untouched -> prod ~/.dj snapshot -> stop ub950-api.service
# and assert inactive/inactive/MainPID=0 -> E0 (env=0 baseline) -> E1 (env=1 candidate),
# each with fresh EP_JIT_CACHE_DIR under OUT -> comparator (64B/data byte parity,
# <=45 us/layer microbench gate) -> restore in EXIT/INT/TERM trap -> snapshot -> verdict.
# Exit codes: 0 PASS; 1 arm/compare/cache-isolation failure (service restored);
# 2 setup/OUT exists/pins missing; 3 preflight failed (service not stopped);
# 4 lock busy; 5 stop-period guard failed; 98 restore failed; 130/143 INT/TERM.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}"
WIN_ID="${WIN_ID:-w22parity-$(date +%Y%m%d-%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-$ROOT/p2_w2_2_device_parity}"
OUT="${OUT:-$OUT_ROOT/$WIN_ID}"
LOCK="${LOCK:-$ROOT/window.lock}"
EXTERNAL_LOCK="${EXTERNAL_LOCK:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
MCH_HOME="${MCH_HOME:-/home/mch}"
export HOME="$MCH_HOME"
PROD_DJ_ROOT="${PROD_DJ_ROOT:-$HOME/.dj}"
FORK="${FORK:-$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent}"
DI="${DI:-/home/mch/dev/DeepInfer}"
PINS_FILE="${PINS_FILE:-$ROOT/p2-w2-2/build/w22_isolated_pins.json}"
RUNNER="${RUNNER:-$SCRIPT_DIR/w22_device_runner.py}"
COMPARE="${COMPARE:-$SCRIPT_DIR/compare_w22_parity.py}"
CASES="$SCRIPT_DIR/w22_device_cases.py"
ENV_SCRIPT="${ENV_SCRIPT:-/home/mch/dev/deepinfer-env-ub950.sh}"
ARM_TIMEOUT="${ARM_TIMEOUT:-2400}"
EXPECT_RUNNER_SHA="${EXPECT_RUNNER_SHA:-8d36bcbcf4bc154e0900dc87f0c5685511f4dab579ed236e3da66e5151c08b93}"
EXPECT_COMPARE_SHA="${EXPECT_COMPARE_SHA:-27a30cbe664d71c76b83bf15835a3f3e66965f7c67bc7b33ba5b3b82cbacc02b}"
EXPECT_CASES_SHA="${EXPECT_CASES_SHA:-b5315177ea92dd16dd97947e4f93c7ea52b6bfbbd577726b76c9cfe9a7ba8dad}"

RESTORED=0; STOP_ATTEMPTED=0; RESTORE_OK=1; RESTORE_READY=0; RESTORE_ACTIVE=unknown
RESTORE_NPU=0; RESTORE_IN_PROGRESS=0; FINAL_LINE_PRINTED=0; SIGNAL_RECEIVED=""
LOCK_MODE=unknown; PRE_OK=1; FORK_REAL=""; C_SO_FILE=""; C_SO_SHA=""
P_PY=""; P_TN=""; P_T1=""; P_DIRECT=""; P_LAYOUT=""; P_SCATTER=""; P_PROBE=""; P_HEADER=""; P_C=""

sha_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
snap_prod_dj() { find "$PROD_DJ_ROOT/cache" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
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
    if [ "$FINAL_LINE_PRINTED" != 1 ]; then echo "W22_DEVICE_PARITY_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed rc=$rc restore_ok=0 $(date -Iseconds)"; FINAL_LINE_PRINTED=1; fi
    exit 98
  fi
  if [ "$FINAL_LINE_PRINTED" != 1 ]; then
    if [ -n "$SIGNAL_RECEIVED" ]; then echo "W22_DEVICE_PARITY_WINDOW verdict=FAIL win=$WIN_ID reason=signal_${SIGNAL_RECEIVED} rc=$rc restore_ok=$RESTORE_OK $(date -Iseconds)"; FINAL_LINE_PRINTED=1;
    elif [ "$STOP_ATTEMPTED" = 1 ]; then echo "W22_DEVICE_PARITY_WINDOW verdict=FAIL win=$WIN_ID reason=aborted_after_stop rc=$rc restore_ok=$RESTORE_OK $(date -Iseconds)"; FINAL_LINE_PRINTED=1; fi
  fi
  exit "$rc"
}
trap on_exit EXIT; trap 'on_signal INT 130' INT; trap 'on_signal TERM 143' TERM

case "$PREFLIGHT_ONLY" in 0|1) ;; *) echo "FATAL bad PREFLIGHT_ONLY=$PREFLIGHT_ONLY"; exit 2;; esac
case "$EXTERNAL_LOCK" in 0|1) ;; *) echo "FATAL bad EXTERNAL_LOCK=$EXTERNAL_LOCK"; exit 2;; esac
[ -d "$ROOT" ] || { echo "FATAL missing ROOT=$ROOT"; exit 2; }
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT (refusing to overwrite prior evidence)"; exit 2; fi
OUT_REAL=$(readlink -m "$OUT"); PROD_DJ_REAL=$(readlink -m "$PROD_DJ_ROOT")
case "$OUT_REAL" in "$PROD_DJ_REAL"|"$PROD_DJ_REAL"/*) echo "FATAL OUT under prod ~/.dj: $OUT_REAL"; exit 2 ;; esac
for c in flock stat awk systemctl curl npu-smi pgrep df timeout sha256sum find sort readlink tee seq python3; do
  command -v "$c" >/dev/null 2>&1 || { echo "FATAL missing command $c"; exit 2; }
done
if [ ! -f "$PINS_FILE" ]; then echo "FATAL pins_file_missing=$PINS_FILE (run build_w22_isolated.sh first)"; exit 2; fi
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
echo "W22_DEVICE_PARITY_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) lock_mode=$LOCK_MODE out=$OUT"

echo "=== PREFLIGHT $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
for pair in "runner:$RUNNER:$EXPECT_RUNNER_SHA" "compare:$COMPARE:$EXPECT_COMPARE_SHA" "cases:$CASES:$EXPECT_CASES_SHA"; do
  name=${pair%%:*}; rest=${pair#*:}; path=${rest%%:*}; want=${rest#*:}
  if [ ! -f "$path" ]; then pre_fail "${name}_missing=$path"; else got=$(sha_of "$path"); if [ "$got" = "$want" ]; then echo "SCRIPT_SHA file=$name got=$got want=$want ok=1"; else pre_fail "${name}_sha got=$got want=$want"; fi; fi
done
# Load pins emitted by build_w22_isolated.sh (never inline NPU build here).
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
    'P_HEADER': 'header_sha256', 'P_C': 'c_so_sha256',
    'FORK_PIN': 'fork_path',
}
for envk, jk in keys.items():
    v = p.get(jk, '')
    print('%s=%s' % (envk, shlex.quote(str(v))))
PY
)
eval "$PIN_ENV"
if [ -n "${FORK_PIN:-}" ] && [ "$FORK" = "$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent" ]; then FORK="$FORK_PIN"; fi
[ -n "$P_PROBE" ] && [ -n "$P_HEADER" ] && [ -n "$P_C" ] || pre_fail "pins_missing_keys file=$PINS_FILE"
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
  check_file new header deep_ep/include/deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp "$P_HEADER"
  mapfile -t c_files < <(find "$FORK_REAL/deep_ep" -maxdepth 1 \( -type f -o -type l \) -name '_C*.so' 2>/dev/null | LC_ALL=C sort)
  if [ "${#c_files[@]}" -ne 1 ] || [ ! -e "${c_files[0]}" ]; then pre_fail "fork_c_so_count=${#c_files[@]} fork=$FORK_REAL";
  else
    C_SO_FILE=${c_files[0]}; C_SO_REAL=$(readlink -f "$C_SO_FILE"); C_SO_SHA=$(sha_of "$C_SO_REAL")
    case "$C_SO_REAL" in "$FORK_REAL"/*) ;; *) pre_fail "c_so_outside real=$C_SO_REAL fork=$FORK_REAL" ;; esac
    echo "FORK_C_SO file=$C_SO_FILE real=$C_SO_REAL sha=$C_SO_SHA want=$P_C"
    if [ "$C_SO_SHA" != "$P_C" ]; then pre_fail "fork_c_so_sha got=$C_SO_SHA want=$P_C"; fi
  fi
fi
if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ]; then :; else pre_fail service_not_active; fi
if ! curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"'; then pre_fail healthz_not_ready; fi
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || pre_fail nrestarts_nonzero
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || pre_fail npu_not_8
if ! df -B1 "$OUT" | awk 'NR==2 {exit !($4 >= 10737418240)}'; then pre_fail disk_lt_10GiB; fi
if pgrep -af 'w22_device_runner\.py|w1_direct_parity_runner\.py|c1a_parity_runner_ext\.py|compact_parity_runner\.py|experiments_pcie_metrics|real_model_tn_parity|launch_dp' > "$OUT/stray_before.txt" 2>&1; then pre_fail stray_process; cat "$OUT/stray_before.txt"; fi
if [ "$PRE_OK" != 1 ]; then echo "W22_DEVICE_PARITY_PREFLIGHT verdict=FAIL win=$WIN_ID $(date -Iseconds)"; exit 3; fi
{
  echo "time=$(date -Iseconds) win=$WIN_ID host=$(hostname)"
  echo "fork=$FORK_REAL pins_file=$PINS_FILE"
  echo "base_py=$P_PY base_tn=$P_TN base_t1=$P_T1 base_direct=$P_DIRECT base_layout=$P_LAYOUT base_scatter=$P_SCATTER"
  echo "probe=$P_PROBE header=$P_HEADER c_so=$P_C"
  echo "runner=$RUNNER runner_sha=$EXPECT_RUNNER_SHA compare=$COMPARE compare_sha=$EXPECT_COMPARE_SHA cases_sha=$EXPECT_CASES_SHA"
  echo "wrapper_sha=$(sha_of "$SCRIPT_DIR/run_w22_device_parity_window.sh")"
} > "$OUT/fork_identity.txt" 2>&1
sha256sum "$RUNNER" "$COMPARE" "$CASES" "$SCRIPT_DIR/run_w22_device_parity_window.sh" > "$OUT/scripts.sha256" 2>&1 || true
if [ "$PREFLIGHT_ONLY" = 1 ]; then echo "W22_DEVICE_PARITY_PREFLIGHT verdict=PASS_PREFLIGHT_ONLY win=$WIN_ID fork=$FORK_REAL c_so=$P_C probe=$P_PROBE header=$P_HEADER $(date -Iseconds)"; exit 0; fi
echo "W22_DEVICE_PARITY_PREFLIGHT verdict=PASS win=$WIN_ID fork=$FORK_REAL c_so=$P_C probe=$P_PROBE header=$P_HEADER $(date -Iseconds)"

snap_prod_dj > "$OUT/prod_dj_before.txt"
PROD_BEFORE_N=$(wc -l < "$OUT/prod_dj_before.txt" | tr -d ' ')
echo "PROD_DJ_SNAPSHOT phase=before dirs=$PROD_BEFORE_N root=$PROD_DJ_ROOT/cache $(date -Iseconds)"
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
if [ -f "$ENV_SCRIPT" ]; then source "$ENV_SCRIPT" >/dev/null 2>&1 || true; fi
export HOME="$MCH_HOME" MASTER_ADDR=127.0.0.1
unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR DEEPINFER_ENFORCE_EAGER 2>/dev/null || true
export PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_UB_EP=1 DEEPINFER_USE_NEXTN_DECODE=0 ASCEND_GLOBAL_LOG_LEVEL=2
BASE_PYTHONPATH=${PYTHONPATH:-}

run_arm() {
  local label=$1 env=$2 arm_out="$OUT/$1" cache="$OUT/jit-$1" log="$OUT/$1/runner.log" rc=0
  mkdir -p "$arm_out" "$cache" || { echo "ARM_SETUP_FAIL label=$label"; return 2; }
  if [ -n "$(find "$cache" -mindepth 1 -print -quit 2>/dev/null)" ]; then echo "ARM_CACHE_NOT_FRESH label=$label cache=$cache"; return 2; fi
  export EP_JIT_CACHE_DIR="$cache"
  export PYTHONPATH="$FORK_REAL:$DI:$BASE_PYTHONPATH"
  export UB950_EP_COMBINE_DIRECT=1
  if [ "$env" = 1 ]; then export UB950_EP_COMB_FINAL_PERSISTENT=1; else export UB950_EP_COMB_FINAL_PERSISTENT=0; fi
  echo "=== ARM_START env=$env label=$label fork=$FORK_REAL jit_cache=$cache persistent=$UB950_EP_COMB_FINAL_PERSISTENT $(date -Iseconds)"
  ( timeout "$ARM_TIMEOUT" python3 -u "$RUNNER" --env "$env" --label "$label" --fork "$FORK_REAL" --pins-file "$PINS_FILE" --out "$arm_out" ) > "$log" 2>&1
  rc=$?
  if [ "$rc" = 0 ]; then
    if ! grep -qE "^W22_DEVICE_ARM label=${label} env=${env} verdict=PASS cases=[0-9]+ outputs=[0-9]+" "$log"; then
      echo "ARM_VERDICT_LINE_MISSING label=$label expected=W22_DEVICE_ARM verdict=PASS"; rc=1
    fi
    local has_p=0
    if [ -n "$(find "$cache" -iname '*ub_tn_combine_final_direct_persistent*' -print -quit 2>/dev/null)" ]; then has_p=1; fi
    local has_any=0
    if [ -n "$(find "$cache" -mindepth 1 -print -quit 2>/dev/null)" ]; then has_any=1; fi
    echo "ARM_CACHE_EVIDENCE label=$label env=$env cache=$cache nonempty=$has_any persistent_compile_present=$has_p"
    if [ "$has_any" != 1 ]; then echo "ARM_CACHE_EMPTY label=$label"; rc=1; fi
    if [ "$env" = 1 ] && [ "$has_p" != 1 ]; then echo "ARM_CANDIDATE_CACHE_MISSING label=$label"; rc=1; fi
    if [ "$env" = 0 ] && [ "$has_p" = 1 ]; then echo "ARM_BASELINE_CACHE_HAS_CANDIDATE label=$label"; rc=1; fi
  fi
  echo "ARM_RC label=$label env=$env rc=$rc $(date -Iseconds)"; tail -20 "$log" || true; return "$rc"
}
run_arm E0 0; R1=$?
run_arm E1 1; R2=$?

echo "=== COMPARE $(date -Iseconds)"
python3 -u "$COMPARE" --root "$OUT" --env0-dir "$OUT/E0" --env1-dir "$OUT/E1" --out-json "$OUT/compare.json" > "$OUT/compare.log" 2>&1
CMP_RC=$?
cat "$OUT/compare.log" || true
if [ "$CMP_RC" = 0 ]; then
  if ! grep -qE '^W22_DEVICE_PARITY verdict=PASS cases=[0-9]+ entries=[0-9]+ errors=0 byte_diff=0 chunk64_diff=0 graph_pass=[0-9]+' "$OUT/compare.log"; then
    echo "COMPARE_VERDICT_LINE_MISSING want=W22_DEVICE_PARITY_verdict_PASS"; CMP_RC=1
  fi
  if [ ! -s "$OUT/compare.json" ]; then echo "COMPARE_JSON_MISSING path=$OUT/compare.json"; CMP_RC=1; fi
fi
echo "=== RESTORE $(date -Iseconds)"
restore
snap_prod_dj > "$OUT/prod_dj_after.txt"
PROD_AFTER_N=$(wc -l < "$OUT/prod_dj_after.txt" | tr -d ' ')
PROD_NEW=$(LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | tee "$OUT/prod_dj_new.txt" | wc -l | tr -d ' ')
PROD_REMOVED=$(LC_ALL=C comm -23 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | tee "$OUT/prod_dj_removed.txt" | wc -l | tr -d ' ')
echo "PROD_DJ_SNAPSHOT phase=after before_dirs=$PROD_BEFORE_N after_dirs=$PROD_AFTER_N new_total=$PROD_NEW removed_total=$PROD_REMOVED identical=$([ "$PROD_NEW" = 0 ] && [ "$PROD_REMOVED" = 0 ] && echo 1 || echo 0) $(date -Iseconds)"
if [ "$PROD_NEW" = 0 ] && [ "$PROD_REMOVED" = 0 ]; then echo "CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0"; else echo "CACHE_ISOLATION verdict=FAIL prod_dj_new_total=$PROD_NEW prod_dj_removed_total=$PROD_REMOVED"; fi
if [ "$RESTORE_OK" != 1 ]; then
  echo "W22_DEVICE_PARITY_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed env0_rc=$R1 env1_rc=$R2 compare_rc=$CMP_RC prod_dj_new_total=$PROD_NEW restore_ok=$RESTORE_OK restore_active=$RESTORE_ACTIVE restore_npu=$RESTORE_NPU $(date -Iseconds)"
  FINAL_LINE_PRINTED=1; exit 98
fi
if [ "$R1" = 0 ] && [ "$R2" = 0 ] && [ "$CMP_RC" = 0 ] && [ "$PROD_NEW" = 0 ] && [ "$PROD_REMOVED" = 0 ]; then
  P_US=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%.3f" % d.get("persistent_layer_us", 0))' "$OUT/compare.json" 2>/dev/null || echo NA)
  B_US=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%.3f" % d.get("baseline_layer_us", 0))' "$OUT/compare.json" 2>/dev/null || echo NA)
  echo "W22_DEVICE_PARITY_WINDOW verdict=PASS win=$WIN_ID env0_rc=$R1 env1_rc=$R2 compare_rc=$CMP_RC parity=PASS microbench_gate=PASS baseline_layer_us=$B_US persistent_layer_us=$P_US gate_us=45.0 prod_dj_new_total=$PROD_NEW restore_ok=$RESTORE_OK restore_active=$RESTORE_ACTIVE restore_npu=$RESTORE_NPU $(date -Iseconds)"
  FINAL_LINE_PRINTED=1; exit 0
fi
echo "W22_DEVICE_PARITY_WINDOW verdict=FAIL win=$WIN_ID reason=arm_or_compare_or_cache env0_rc=$R1 env1_rc=$R2 compare_rc=$CMP_RC prod_dj_new_total=$PROD_NEW prod_dj_removed_total=$PROD_REMOVED restore_ok=$RESTORE_OK restore_active=$RESTORE_ACTIVE restore_npu=$RESTORE_NPU $(date -Iseconds)"
FINAL_LINE_PRINTED=1; exit 1
