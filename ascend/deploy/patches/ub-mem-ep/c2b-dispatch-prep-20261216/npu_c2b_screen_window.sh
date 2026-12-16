#!/bin/bash
# C2 screen window: A=final C1 fork, B=C2 fork; per arm: smoke + N=32 gate5 perf; restore service on exit.
set -uo pipefail
WIN_ID=${WIN_ID:-$(date +%Y%m%d-%H%M%S)}
OUT_ROOT=${OUT_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/c2b_screen}
OUT=$OUT_ROOT/$WIN_ID
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT"; exit 2; fi
mkdir -p "$OUT" || exit 2
exec > >(tee -a "$OUT/window.log") 2>&1
echo "C2_SCREEN_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
FINAL_FORK=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-final
C2_FORK=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2
C2B_FORK=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b
MODEL=/home/mch/dev/models/DeepSeek-V4.1-Flash-1214
DI=/home/mch/dev/DeepInfer
B=/home/mch/dev/bench-noub/n4opt-20261211
SMOKE=$B/ub_tn_smoke.py
GATE5=/home/mch/dev/bench-noub/perf-curve-20261215/p2/p2-c2-impl/experiments_pcie_metrics_gate5.py
HARNESS_REMOTE=$DI/examples/experiments_pcie_metrics_gate5.py
EXPECT_FINAL_PY=c8e3573b23f7a6d9aa18cc8a6e84796e9cf027afc74c571e360f3eca0941a7f1
EXPECT_FINAL_HPP=c88fdabaf3698be5a3124a24196aad7a1e3913ca9fd82f1fe44dfcf483ce584e
EXPECT_C2_HPP=de9f2238ca41e266977ca3f38d3e4f6a75f691915b02ea2f2f94dfae1e9c225c
EXPECT_C2B_HPP=e742bde05a79dcf2f8362de5157dbae72d6288e753df62872ac05d50ad295f34
EXPECT_C2_PY=$EXPECT_FINAL_PY
EXPECT_C2B_PY=$EXPECT_FINAL_PY
EXPECT_C2_HPP=de9f2238ca41e266977ca3f38d3e4f6a75f691915b02ea2f2f94dfae1e9c225c
EXPECT_GATE5_SHA="28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe"
RESTORE_OK=0
restore() {
  echo "RESTORE_START $(date -Iseconds)"
  rm -f "$HARNESS_REMOTE" || true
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
# preflight
PRE_OK=1
[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || { echo PRE_FAIL service_not_active; PRE_OK=0; }
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || { echo PRE_FAIL healthz_not_ready; PRE_OK=0; }
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || { echo PRE_FAIL nrestarts_nonzero; PRE_OK=0; }
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo PRE_FAIL npu_not_8; PRE_OK=0; }
df -B1 / | awk 'NR==2 {exit !($4 >= 10737418240)}' || { echo PRE_FAIL disk_lt_10GiB; PRE_OK=0; }
[ -f "$SMOKE" ] || { echo PRE_FAIL smoke_missing; PRE_OK=0; }
[ -f "$GATE5" ] || { echo PRE_FAIL gate5_missing; PRE_OK=0; }
sha_check() { local label=$1 file=$2 expect=$3 got; got=$(sha256sum "$file" 2>/dev/null | cut -d' ' -f1); if [ "$got" != "$expect" ]; then echo "PRE_FAIL sha_$label got=$got expect=$expect"; PRE_OK=0; else echo "SHA_OK $label $got"; fi; }
sha_check gate5 "$GATE5" "$EXPECT_GATE5_SHA"
sha_check final_py "$FINAL_FORK/deep_ep/buffers/ub_ep.py" "$EXPECT_FINAL_PY"
sha_check final_hpp "$FINAL_FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" "$EXPECT_FINAL_HPP"
sha_check c2_py "$C2_FORK/deep_ep/buffers/ub_ep.py" "$EXPECT_C2_PY"
sha_check c2hpp "$C2_FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" "$EXPECT_C2_HPP"
sha_check c2b_py "$C2B_FORK/deep_ep/buffers/ub_ep.py" "$EXPECT_C2B_PY"
sha_check c2b_hpp "$C2B_FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" "$EXPECT_C2B_HPP"
if pgrep -af 'experiments_pcie_metrics|ub_tn_smoke.py|launch_dp' > "$OUT/stray_before.txt" 2>&1; then echo PRE_FAIL stray_process; cat "$OUT/stray_before.txt"; PRE_OK=0; fi
[ -e "$HARNESS_REMOTE" ] && { echo PRE_FAIL harness_path_exists; PRE_OK=0; }
[ "$PRE_OK" = 1 ] || { echo "FATAL preflight_failed"; exit 3; }
install -m 0644 "$GATE5" "$HARNESS_REMOTE" || { echo FATAL install_harness_failed; exit 3; }
systemctl stop ub950-api.service
for i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] && break; sleep 1; done
echo "SERVICE_STOPPED $(date -Iseconds) state=$(systemctl show -p ActiveState --value ub950-api.service 2>/dev/null || true) npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)"
if [ "$(npu-smi info 2>/dev/null | grep -c OK || true)" != 8 ]; then echo FATAL_NPU; exit 3; fi
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1 || true
export HOME=/home/mch MASTER_ADDR=127.0.0.1
unset JIT_CACHE_DIR DEEPINFER_ENFORCE_EAGER 2>/dev/null || true
export PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
export DEEPINFER_PCIE_EP=0 DEEPINFER_PCIE_EP_STATIC=0 DEEPINFER_UB_EP=1
export DEEPINFER_ENFORCE_EAGER=0
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2 DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
export DEEPINFER_LOGGING_INTERVAL_STEP=1000000
export UB950_EP_CAP_POLICY=tiered UB950_EP_FAST=1 UB950_EP_FAST_TN=1 UB950_EP_OVERFLOW_WATCH=1
BASE_PYTHONPATH=${PYTHONPATH:-}
run_arm() {
  label=$1; fork=$2; port=$3
  mkdir -p "$OUT/$label"
  cache="$OUT/jit-cache-$label"; mkdir -p "$cache"
  export EP_JIT_CACHE_DIR="$cache"
  export PYTHONPATH="$fork:$DI:$BASE_PYTHONPATH"
  export UB950_UB_FORK="$fork"
  echo "=== ${label}_SMOKE $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) fork=$fork cache=$cache"
  ( cd "$B" && timeout --kill-after=30s 1500 env MASTER_PORT="$port" python3 -u "$SMOKE" ) > "$OUT/$label/smoke.log" 2>&1
  rc=$?; echo "SMOKE_RC label=$label rc=$rc $(date -Iseconds)"
  grep -aE 'UB_TN_SMOKE verdict|Traceback|Error|MISMATCH' "$OUT/$label/smoke.log" | tail -5 || true
  if ! grep -q 'UB_TN_SMOKE verdict=PASS' "$OUT/$label/smoke.log"; then echo "SMOKE_FAIL_SKIP_PERF label=$label"; return 1; fi
  echo "=== ${label}_PERF $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  ( cd "$DI" && timeout --kill-after=30s 1800 env MASTER_PORT=$((port+100)) python3 -u examples/experiments_pcie_metrics_gate5.py --model_name "$MODEL" --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 --seqs 32 --max-seqs 32 --long_tokens 200 --mode-label "c2b_screen_${label}_n32" --out_json "$OUT/$label/perf_n32.json" ) > "$OUT/$label/perf_n32.log" 2>&1
  rc=$?; echo "PERF_RC label=$label rc=$rc $(date -Iseconds)"
  grep -aE '^CAP_GATE_RESET |^CAP_GATE_CHECK |^CAP_GATE_FINAL |^METRICS_RESULT |Traceback' "$OUT/$label/perf_n32.log" | tail -12 || true
  return $rc
}
run_arm A_c2 "$C2_FORK" 30151; RC_A=$?
run_arm B_c2b "$C2B_FORK" 30153; RC_B=$?
echo "C2_SCREEN_WINDOW_DONE $(date -Iseconds) rc_A=$RC_A rc_B=$RC_B"
exit 0