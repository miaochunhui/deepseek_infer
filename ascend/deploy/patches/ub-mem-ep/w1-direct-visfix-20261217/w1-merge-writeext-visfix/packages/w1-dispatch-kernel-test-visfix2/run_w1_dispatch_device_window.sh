#!/bin/bash
# W1 direct dispatch-side kernel device test exclusive window.
# Independent task package; does not modify old parity runners.
# visfix2 copy: pins/forks point at DeepEP-direct-visfix2 (visfix + write_ext UB/MTE3 fix) and a new OUT_ROOT.
# Per-window isolated JIT cache: EP_JIT_CACHE_DIR/JIT_CACHE_DIR point under $OUT (never production ~/.dj).
# Modes:
#   PREFLIGHT_ONLY=1 WIN_ID=... bash run_w1_dispatch_device_window.sh   # read-only preflight
#   RUN_WINDOW=1 WIN_ID=... bash run_w1_dispatch_device_window.sh       # exclusive NPU window
# Full mode: lock -> preflight -> stop ub950-api.service -> run runner -> restore via EXIT trap.
# Exit codes: 0 PASS; 1 runner/preflight/compare failure; 2 setup/OUT exists; 3 preflight failed
# (service not stopped); 4 lock busy; 5 stop guard failed; 98 restore failed; 130/143 signals.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}"
WIN_ID="${WIN_ID:-w1dispatch-$(date +%Y%m%d-%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-$ROOT/p2_w1_dispatch_kernel_test_visfix2}"
OUT="${OUT:-$OUT_ROOT/$WIN_ID}"
LOCK="${LOCK:-$ROOT/window.lock}"
EXTERNAL_LOCK="${EXTERNAL_LOCK:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
RUN_WINDOW="${RUN_WINDOW:-0}"
FORK="${FORK:-/home/mch/dev/bench-noub/perf-curve-20261215/p2-w1-direct/forks/DeepEP-direct-visfix2}"
ENV_SCRIPT="${ENV_SCRIPT:-/home/mch/dev/deepinfer-env-ub950.sh}"
RUNNER="${RUNNER:-$SCRIPT_DIR/w1_dispatch_device_runner.py}"
SELFTEST="${SELFTEST:-$SCRIPT_DIR/selftest_w1_dispatch_kernels.py}"
W1_ARGS="${W1_ARGS:---quick}"
SERVICE="ub950-api.service"
HEALTH_URL="${HEALTH_URL:-https://127.0.0.1:9500/healthz}"

NEW_PY="e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf"
NEW_DIRECT="0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2"
NEW_LAYOUT="6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b"
NEW_PROBE="847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b"
NEW_TN="d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929"
NEW_SCATTER="e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0"
NEW_C="${EXPECT_C_SHA:-}"

RESTORED=0; STOP_ATTEMPTED=0; RESTORE_OK=1; PRE_OK=1; FINAL_LINE=0; SIGNAL=""
LOCK_MODE=unknown

sha_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
pre_fail() { echo "PRE_FAIL $*"; PRE_OK=0; }

restore_service() {
  if [ "$RESTORED" = 1 ]; then return 0; fi
  RESTORED=1
  if [ "$STOP_ATTEMPTED" != 1 ]; then echo "RESTORE_SKIPPED service_not_stopped $(date -Iseconds)"; return 0; fi
  echo "RESTORE_START $(date -Iseconds)"
  local ok=0 active mainpid i body
  if [ "$(systemctl is-active "$SERVICE" 2>/dev/null || true)" != active ]; then
    systemctl start "$SERVICE" || true
  fi
  for i in $(seq 1 120); do
    body=$(curl -sk --max-time 3 "$HEALTH_URL" 2>/dev/null || true)
    if echo "$body" | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"'; then ok=1; echo "SERVICE_READY $(date -Iseconds) $body"; break; fi
    sleep 2
  done
  active=$(systemctl is-active "$SERVICE" 2>/dev/null || true)
  mainpid=$(systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || true)
  RESTORE_OK=0
  if [ "$ok" = 1 ] && [ "$active" = active ]; then RESTORE_OK=1; fi
  echo "RESTORE_DONE ok=$ok active=$active mainpid=$mainpid restore_ok=$RESTORE_OK $(date -Iseconds)"
  return 0
}

on_signal() { SIGNAL="$1"; echo "SIGNAL_RECEIVED sig=$1 $(date -Iseconds)"; exit "$2"; }
on_exit() {
  local rc=$?
  trap '' INT TERM; trap - EXIT
  if [ "$STOP_ATTEMPTED" = 1 ] && [ "$RESTORED" != 1 ]; then restore_service; fi
  if [ "$STOP_ATTEMPTED" = 1 ] && [ "$RESTORE_OK" != 1 ]; then
    echo "RESTORE_FAIL_AFTER_RC rc=$rc restore_ok=0"
    [ "$FINAL_LINE" = 1 ] || { echo "W1_DISPATCH_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed rc=$rc $(date -Iseconds)"; FINAL_LINE=1; }
    exit 98
  fi
  if [ "$FINAL_LINE" != 1 ] && [ -n "$SIGNAL" ]; then
    echo "W1_DISPATCH_WINDOW verdict=FAIL win=$WIN_ID reason=signal_$SIGNAL rc=$rc restore_ok=$RESTORE_OK $(date -Iseconds)"
    FINAL_LINE=1
  fi
  exit "$rc"
}
trap on_exit EXIT; trap 'on_signal INT 130' INT; trap 'on_signal TERM 143' TERM

if [ "$PREFLIGHT_ONLY" = 1 ] && [ "$RUN_WINDOW" = 1 ]; then echo "FATAL choose PREFLIGHT_ONLY=1 or RUN_WINDOW=1"; exit 2; fi
if [ "$PREFLIGHT_ONLY" != 1 ] && [ "$RUN_WINDOW" != 1 ]; then
  echo "USAGE: PREFLIGHT_ONLY=1 bash $0   # read-only preflight"; echo "       RUN_WINDOW=1 bash $0       # exclusive NPU window"; exit 2
fi
case "$EXTERNAL_LOCK" in 0|1) ;; *) echo "FATAL bad EXTERNAL_LOCK=$EXTERNAL_LOCK"; exit 2;; esac
if [ ! -d "$ROOT" ]; then echo "FATAL missing ROOT=$ROOT"; exit 2; fi
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT"; exit 2; fi
for c in flock stat awk systemctl curl npu-smi pgrep sha256sum find sort readlink tee seq python3; do
  command -v "$c" >/dev/null 2>&1 || { echo "FATAL missing command $c"; exit 2; }
done
mkdir -p "$(dirname "$LOCK")" "$OUT_ROOT" 2>/dev/null || { echo "FATAL mkdir failed"; exit 2; }
exec 9>"$LOCK" || { echo "FATAL_LOCK_OPEN lock=$LOCK"; exit 2; }
if [ "$EXTERNAL_LOCK" = 1 ]; then
  echo "LOCK_MODE=external_inherited"; LOCK_MODE=external_inherited
elif flock -n 9; then LOCK_MODE=internal; echo "LOCK_OK $(date -Iseconds) mode=internal lock=$LOCK"
else echo "WINDOW_BUSY lock=$LOCK $(date -Iseconds)"; exit 4; fi
mkdir -p "$OUT" || { echo "FATAL mkdir OUT failed: $OUT"; exit 2; }
# Isolated per-window JIT cache. deep_jit resolves JIT_CACHE_DIR and falls back to $HOME/.dj;
# keep both JIT_CACHE_DIR and EP_JIT_CACHE_DIR pinned under this window OUT, never ~/.dj.
JIT_CACHE_ROOT="${JIT_CACHE_ROOT:-$OUT/jit_cache}"
EP_JIT_CACHE_DIR="$JIT_CACHE_ROOT/deep_ep"
JIT_CACHE_DIR="$JIT_CACHE_ROOT/deep_ep"
case "$JIT_CACHE_DIR" in */.dj|*/.dj/*) echo "FATAL production cache path forbidden: $JIT_CACHE_DIR"; exit 2;; esac
export EP_JIT_CACHE_DIR JIT_CACHE_DIR
mkdir -p "$JIT_CACHE_DIR" || { echo "FATAL mkdir JIT cache failed: $JIT_CACHE_DIR"; exit 2; }
exec > >(tee -a "$OUT/window.log") 2>&1
echo "W1_DISPATCH_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) out=$OUT mode=$([ "$PREFLIGHT_ONLY" = 1 ] && echo preflight || echo full)"
echo "W1_DISPATCH_PINS fork=$FORK runner=$RUNNER selftest=$SELFTEST args=$W1_ARGS"
echo "W1_DISPATCH_JIT_CACHE EP_JIT_CACHE_DIR=$EP_JIT_CACHE_DIR JIT_CACHE_DIR=$JIT_CACHE_DIR isolated_under_out=1"

check_fork() {
  local got
  check_one() {
    local label=$1 rel=$2 want=$3 f="$FORK/$2"
    if [ ! -f "$f" ]; then pre_fail "fork_${label}_missing=$f"; return; fi
    got=$(sha_of "$f")
    if [ "$got" = "$want" ] && [ -n "$want" ]; then echo "FORK_SHA file=$rel got=$got want=$want ok=1";
    else echo "FORK_SHA file=$rel got=$got want=$want ok=0"; pre_fail "fork_${label}_sha got=$got want=$want"; fi
  }
  check_one py deep_ep/buffers/ub_ep.py "$NEW_PY"
  check_one tn deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp "$NEW_TN"
  check_one direct deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp "$NEW_DIRECT"
  check_one scatter deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp "$NEW_SCATTER"
  check_one layout deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp "$NEW_LAYOUT"
  check_one probe csrc/ub_ep_probe.hpp "$NEW_PROBE"
  local c_files=() n
  mapfile -t c_files < <(find "$FORK/deep_ep" -maxdepth 1 \( -type f -o -type l \) -name '_C*.so' 2>/dev/null | LC_ALL=C sort)
  n=${#c_files[@]}
  if [ "$n" -ne 1 ]; then pre_fail "fork_c_so_count=$n"; else
    got=$(sha_of "${c_files[0]}")
    if [ -n "$NEW_C" ] && [ "$got" != "$NEW_C" ]; then pre_fail "fork_c_sha got=$got want=$NEW_C"; else echo "FORK_SHA file=_C.so got=$got want=${NEW_C:-any} ok=1"; fi
  fi
}

run_preflight() {
  check_fork
  if [ ! -f "$RUNNER" ]; then pre_fail "runner_missing=$RUNNER"; fi
  if [ ! -f "$SELFTEST" ]; then pre_fail "selftest_missing=$SELFTEST"; fi
  if [ -f "$SELFTEST" ]; then python3 "$SELFTEST" > "$OUT/host_selftest.out" 2>&1 || pre_fail "host_selftest_failed rc=$?"; tail -2 "$OUT/host_selftest.out"; fi
  if [ -f "$RUNNER" ]; then python3 "$RUNNER" --check-only > "$OUT/check_only.out" 2>&1 || pre_fail "device_runner_check_only_failed rc=$?"; tail -1 "$OUT/check_only.out"; fi
  local active health npu_ok
  active=$(systemctl is-active "$SERVICE" 2>/dev/null || true)
  health=$(curl -sk --max-time 3 "$HEALTH_URL" 2>/dev/null || true)
  npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)
  echo "PRE_SERVICE active=$active npu_ok=$npu_ok health=$(echo "$health" | head -c 160)"
  [ "$active" = active ] || pre_fail "service_not_active=$active"
  echo "$health" | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"' || pre_fail "service_health_not_ready"
  [ "$npu_ok" -ge 1 ] || pre_fail "npu_not_ok count=$npu_ok"
  if [ "$PRE_OK" = 1 ]; then echo "PRE_OK win=$WIN_ID $(date -Iseconds)"; else echo "PRE_FAIL_SUMMARY win=$WIN_ID $(date -Iseconds)"; fi
}

run_preflight
if [ "$PREFLIGHT_ONLY" = 1 ]; then
  if [ "$PRE_OK" = 1 ]; then echo "W1_DISPATCH_WINDOW verdict=PREFLIGHT_PASS win=$WIN_ID $(date -Iseconds)"; exit 0; fi
  echo "W1_DISPATCH_WINDOW verdict=PREFLIGHT_FAIL win=$WIN_ID $(date -Iseconds)"; exit 3
fi
if [ "$PRE_OK" != 1 ]; then echo "W1_DISPATCH_WINDOW verdict=FAIL win=$WIN_ID reason=preflight rc=3 $(date -Iseconds)"; exit 3; fi

# Full exclusive window: stop service only after PRE_OK=1.
echo "WINDOW_STOP_SERVICE $(date -Iseconds) service=$SERVICE"
STOP_ATTEMPTED=1
systemctl stop "$SERVICE" || { echo "STOP_FAILED"; exit 5; }
active=$(systemctl is-active "$SERVICE" 2>/dev/null || true)
mainpid=$(systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || true)
echo "STOP_GUARD active=$active mainpid=$mainpid"
if [ "$active" = active ] || [ "$mainpid" != 0 ]; then echo "STOP_GUARD_FAIL active=$active mainpid=$mainpid"; exit 5; fi

set +e
if [ -r "$ENV_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SCRIPT" >/dev/null 2>&1 || echo "ENV_SCRIPT_WARN source_failed=$ENV_SCRIPT"
fi
export HOME="${MCH_HOME:-/home/mch}"
# Re-assert isolation after sourcing ENV_SCRIPT (env script must not redirect cache to ~/.dj).
EP_JIT_CACHE_DIR="$JIT_CACHE_ROOT/deep_ep"; JIT_CACHE_DIR="$JIT_CACHE_ROOT/deep_ep"
case "$JIT_CACHE_DIR" in */.dj|*/.dj/*) echo "FATAL production cache path forbidden: $JIT_CACHE_DIR"; exit 2;; esac
export EP_JIT_CACHE_DIR JIT_CACHE_DIR
mkdir -p "$JIT_CACHE_DIR" || { echo "FATAL mkdir JIT cache failed: $JIT_CACHE_DIR"; exit 2; }
echo "W1_DISPATCH_JIT_CACHE_AT_RUN EP_JIT_CACHE_DIR=$EP_JIT_CACHE_DIR JIT_CACHE_DIR=$JIT_CACHE_DIR"
W1_FORK="$FORK" timeout 1800 python3 "$RUNNER" $W1_ARGS --fork "$FORK" 2>&1 | tee "$OUT/device_runner.out"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" = 0 ]; then
  echo "W1_DISPATCH_DEVICE_RUNNER ok=1 win=$WIN_ID rc=0 $(date -Iseconds)"
else
  echo "W1_DISPATCH_DEVICE_RUNNER ok=0 win=$WIN_ID rc=$rc $(date -Iseconds)"
fi
restore_service
if [ "$RESTORE_OK" != 1 ]; then echo "W1_DISPATCH_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed rc=$rc $(date -Iseconds)"; FINAL_LINE=1; exit 98; fi
if [ "$rc" = 0 ]; then
  echo "W1_DISPATCH_WINDOW verdict=PASS win=$WIN_ID rc=0 restore_ok=1 $(date -Iseconds)"; FINAL_LINE=1; exit 0
fi
echo "W1_DISPATCH_WINDOW verdict=FAIL win=$WIN_ID reason=runner rc=$rc restore_ok=1 $(date -Iseconds)"; FINAL_LINE=1; exit 1
