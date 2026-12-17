#!/bin/bash
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WIN_ID="${WIN_ID:-p1handparity-$(date +%Y%m%d-%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/p1_hand_parity}"
OUT="$OUT_ROOT/$WIN_ID"
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT"; exit 2; fi
mkdir -p "$OUT" || exit 2
exec > >(tee -a "$OUT/window.log") 2>&1
echo "P1_HAND_PARITY_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
FORK_OLD="${FORK_OLD:-/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c}"
FORK_NEW="${FORK_NEW:-/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1hand}"
OLD_HPP="${OLD_HPP:-0ed29c94e90f3f0f1442d66bf76caeecf37bc1fbd94f1fa6c10edd3aa594777d}"
NEW_HPP="${NEW_HPP:-0d0e00159364c9105e56c54ad75c087acda296a04f962ec55c3029a18e84ca74}"
OLD_PY="8886fd8efc961b0d01d1afd933cd5c7b0f0b644cf4c261e50709e1119a7fb2a0"
NEW_PY="7e19fa435cc4da4af8fb25374e68c4e8b554010449105efca1d528fd255b2933"
DI=/home/mch/dev/DeepInfer
export HOME=/home/mch
snap_prod_dj() { find /home/mch/.dj/cache -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
restore() {
  if [ "${RESTORED:-0}" = 1 ]; then return 0; fi
  RESTORED=1
  echo "RESTORE_START $(date -Iseconds)"
  if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ]; then systemctl start ub950-api.service || true; fi
  ok=0
  for i in $(seq 1 120); do
    b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true)
    if echo "$b" | grep -q '"engine":"ready"'; then ok=1; echo "SERVICE_READY $(date -Iseconds) $b"; break; fi
    sleep 2
  done
  nr=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)
  npu=$(npu-smi info 2>/dev/null | grep -c OK || true)
  echo "RESTORE_DONE ok=$ok active=$(systemctl is-active ub950-api.service 2>/dev/null || true) mainpid=$(systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true) nrestarts=$nr npu_ok=$npu $(date -Iseconds)"
}
trap restore EXIT INT TERM
PRE_OK=1
[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || { echo PRE_FAIL service_not_active; PRE_OK=0; }
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || { echo PRE_FAIL healthz_not_ready; PRE_OK=0; }
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || { echo PRE_FAIL nrestarts_nonzero; PRE_OK=0; }
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo PRE_FAIL npu_not_8; PRE_OK=0; }
df -B1 / | awk 'NR==2 {exit !($4 >= 10737418240)}' || { echo PRE_FAIL disk_lt_10GiB; PRE_OK=0; }
for spec in "$FORK_OLD:$OLD_HPP:$OLD_PY" "$FORK_NEW:$NEW_HPP:$NEW_PY"; do
  IFS=: read -r fork hpp py <<< "$spec"
  got_h=$(sha256sum "$fork/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" 2>/dev/null | cut -d' ' -f1)
  got_p=$(sha256sum "$fork/deep_ep/buffers/ub_ep.py" 2>/dev/null | cut -d' ' -f1)
  [ "$got_h" = "$hpp" ] || { echo PRE_FAIL hpp_sha $fork got=$got_h want=$hpp; PRE_OK=0; }
  [ "$got_p" = "$py" ] || { echo PRE_FAIL py_sha $fork got=$got_p want=$py; PRE_OK=0; }
done
if pgrep -af 'experiments_pcie_metrics|ub_tn_smoke.py|compact_parity_runner.py|launch_dp' > "$OUT/stray_before.txt" 2>&1; then echo PRE_FAIL stray_process; cat "$OUT/stray_before.txt"; PRE_OK=0; fi
[ "$PRE_OK" = 1 ] || { echo "FATAL preflight_failed"; exit 3; }
sha256sum "$SCRIPT_DIR/compact_parity_runner.py" "$SCRIPT_DIR/compare_compact_parity.py" > "$OUT/scripts.sha256"
snap_prod_dj > "$OUT/prod_dj_before.txt"
systemctl stop ub950-api.service
for i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] && break; sleep 1; done
echo "SERVICE_STOPPED $(date -Iseconds) state=$(systemctl show -p ActiveState --value ub950-api.service 2>/dev/null || true) npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)"
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo FATAL_NPU; exit 3; }
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1 || true
export HOME=/home/mch MASTER_ADDR=127.0.0.1
unset JIT_CACHE_DIR DEEPINFER_ENFORCE_EAGER 2>/dev/null || true
export PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_UB_EP=1 DEEPINFER_USE_NEXTN_DECODE=0 ASCEND_GLOBAL_LOG_LEVEL=2
BASE_PYTHONPATH=${PYTHONPATH:-}
run_arm() {
  label=$1; mode=$2; fork=$3; hpp=$4; py=$5
  mkdir -p "$OUT/$label" "$OUT/jit-$label"
  export EP_JIT_CACHE_DIR="$OUT/jit-$label"
  export PYTHONPATH="$fork:$DI:$BASE_PYTHONPATH"
  export UB950_UB_FORK="$fork"
  echo "=== ARM_START label=$label mode=$mode $(date -Iseconds)"
  ( timeout 600 python3 -u "$SCRIPT_DIR/compact_parity_runner.py" --mode "$mode" --label "$label" --fork "$fork" --expect-hpp-sha "$hpp" --expect-py-sha "$py" --out "$OUT/$label" ) > "$OUT/$label/runner.log" 2>&1
  rc=$?; echo "ARM_RC label=$label rc=$rc $(date -Iseconds)"; tail -8 "$OUT/$label/runner.log" || true; return $rc
}
run_arm A1 old "$FORK_OLD" "$OLD_HPP" "$OLD_PY"; R1=$?
run_arm B1 new "$FORK_NEW" "$NEW_HPP" "$NEW_PY"; R2=$?
run_arm B2 new "$FORK_NEW" "$NEW_HPP" "$NEW_PY"; R3=$?
run_arm A2 old "$FORK_OLD" "$OLD_HPP" "$OLD_PY"; R4=$?
python3 -u "$SCRIPT_DIR/compare_compact_parity.py" --root "$OUT" --old-hpp "$OLD_HPP" --new-hpp "$NEW_HPP" --old-py "$OLD_PY" --new-py "$NEW_PY" --out-json "$OUT/compare.json" > "$OUT/compare.log" 2>&1
CMP_RC=$?; echo "COMPARE_RC rc=$CMP_RC $(date -Iseconds)"; cat "$OUT/compare.log"
restore
snap_prod_dj > "$OUT/prod_dj_after.txt"
PROD_NEW=$(LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | wc -l | tr -d ' ')
echo "CACHE_ISOLATION prod_dj_new_total=$PROD_NEW"
if [ "$R1" = 0 ] && [ "$R2" = 0 ] && [ "$R3" = 0 ] && [ "$R4" = 0 ] && [ "$CMP_RC" = 0 ] && [ "$PROD_NEW" = 0 ]; then
  echo "P1_HAND_PARITY_WINDOW verdict=PASS win=$WIN_ID $(date -Iseconds)"; exit 0
else
  echo "P1_HAND_PARITY_WINDOW verdict=FAIL win=$WIN_ID rc=$R1/$R2/$R3/$R4 compare_rc=$CMP_RC prod_dj_new_total=$PROD_NEW $(date -Iseconds)"; exit 1
fi
