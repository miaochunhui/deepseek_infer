#!/bin/bash
# C2b cap768 ABBA window (N=32): A=C2+cap768, B=C2b+cap768; order A1 B1 B2 A2; restore service on exit.
set -uo pipefail
WIN_ID=${WIN_ID:-$(date +%Y%m%d-%H%M%S)}
OUT_ROOT=${OUT_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/p1b_abba}
OUT=$OUT_ROOT/$WIN_ID
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT"; exit 2; fi
mkdir -p "$OUT" || exit 2
exec > >(tee -a "$OUT/window.log") 2>&1
echo "P1B_ABBA_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
FORK_A=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1hand
FORK_B=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b
MODEL=/home/mch/dev/models/DeepSeek-V4.1-Flash-1214
DI=/home/mch/dev/DeepInfer
GATE5=/home/mch/dev/bench-noub/perf-curve-20261215/p2/p2-c2-impl/experiments_pcie_metrics_gate5.py
HARNESS_REMOTE=$DI/examples/experiments_pcie_metrics_gate5.py
EXPECT_A_PY=7e19fa435cc4da4af8fb25374e68c4e8b554010449105efca1d528fd255b2933
EXPECT_B_PY=1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63
EXPECT_A_HPP=0d0e00159364c9105e56c54ad75c087acda296a04f962ec55c3029a18e84ca74
EXPECT_B_HPP=98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5
EXPECT_A_T1=5d592c43ec430f4e7c524184e35ea682a86a8a2350b54935af090d7dc104a281
EXPECT_B_T1=0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
EXPECT_GATE5_SHA=28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe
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
PRE_OK=1
[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || { echo PRE_FAIL service_not_active; PRE_OK=0; }
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || { echo PRE_FAIL healthz_not_ready; PRE_OK=0; }
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || { echo PRE_FAIL nrestarts_nonzero; PRE_OK=0; }
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo PRE_FAIL npu_not_8; PRE_OK=0; }
df -B1 / | awk 'NR==2 {exit !($4 >= 10737418240)}' || { echo PRE_FAIL disk_lt_10GiB; PRE_OK=0; }
[ -f "$GATE5" ] || { echo PRE_FAIL gate5_missing; PRE_OK=0; }
sha_check() { local label=$1 file=$2 expect=$3 got; got=$(sha256sum "$file" 2>/dev/null | cut -d' ' -f1); if [ "$got" != "$expect" ]; then echo "PRE_FAIL sha_$label got=$got expect=$expect"; PRE_OK=0; else echo "SHA_OK $label $got"; fi; }
sha_check gate5 "$GATE5" "$EXPECT_GATE5_SHA"
sha_check a_py "$FORK_A/deep_ep/buffers/ub_ep.py" "$EXPECT_A_PY"
sha_check a_hpp "$FORK_A/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" "$EXPECT_A_HPP"
sha_check b_py "$FORK_B/deep_ep/buffers/ub_ep.py" "$EXPECT_B_PY"
sha_check b_hpp "$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" "$EXPECT_B_HPP"
sha_check a_t1 "$FORK_A/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp" "$EXPECT_A_T1"
sha_check b_t1 "$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp" "$EXPECT_B_T1"
if pgrep -af 'experiments_pcie_metrics|ub_tn_smoke.py|launch_dp' > "$OUT/stray_before.txt" 2>&1; then echo PRE_FAIL stray_process; cat "$OUT/stray_before.txt"; PRE_OK=0; fi
[ -e "$HARNESS_REMOTE" ] && { echo PRE_FAIL harness_path_exists; PRE_OK=0; }
[ "$PRE_OK" = 1 ] || { echo "FATAL preflight_failed"; exit 3; }
install -m 0644 "$GATE5" "$HARNESS_REMOTE" || { echo FATAL install_harness_failed; exit 3; }
systemctl stop ub950-api.service
for i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] && break; sleep 1; done
echo "SERVICE_STOPPED $(date -Iseconds) state=$(systemctl show -p ActiveState --value ub950-api.service 2>/dev/null || true) npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)"
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo FATAL_NPU; exit 3; }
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
  label=$1; fork=$2; cache=$3; port=$4
  mkdir -p "$OUT/$label"
  export EP_JIT_CACHE_DIR="$cache"
  export PYTHONPATH="$fork:$DI:$BASE_PYTHONPATH"
  export UB950_UB_FORK="$fork"
  echo "=== ${label}_PERF $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) fork=$fork"
  ( cd "$DI" && timeout --kill-after=30s 1800 env MASTER_PORT=$port python3 -u examples/experiments_pcie_metrics_gate5.py --model_name "$MODEL" --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 --seqs 32 --max-seqs 32 --long_tokens 200 --mode-label "p1b_abba_${label}_n32" --out_json "$OUT/$label/perf_n32.json" ) > "$OUT/$label/perf_n32.log" 2>&1
  rc=$?; echo "PERF_RC label=$label rc=$rc $(date -Iseconds)"
  grep -aE '^CAP_GATE_FINAL |^METRICS_RESULT |Traceback' "$OUT/$label/perf_n32.log" | tail -5 || true
  cap_all=$(grep -ac '^CAP_GATE_FINAL rank=' "$OUT/$label/perf_n32.log" || true)
  cap_pass=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=PASS' "$OUT/$label/perf_n32.log" || true)
  cap_fail=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=FAIL' "$OUT/$label/perf_n32.log" || true)
  met_fail=$(grep -ac 'METRICS_RESULT verdict=FAIL' "$OUT/$label/perf_n32.log" || true)
  echo "CAP_COUNTS label=$label all=$cap_all pass=$cap_pass fail=$cap_fail metrics_fail=$met_fail"
  if [ "$rc" = 0 ] && [ "$cap_all" = 8 ] && [ "$cap_pass" = 8 ] && [ "$cap_fail" = 0 ] && [ "$met_fail" = 0 ]; then
    echo "ARM_VERDICT label=$label verdict=PASS rc=0 cap_pass=8/8" >> "$OUT/verdicts.txt"
    return 0
  else
    echo "ARM_VERDICT label=$label verdict=FAIL rc=$rc cap_pass=$cap_pass/$cap_all cap_fail=$cap_fail metrics_fail=$met_fail" >> "$OUT/verdicts.txt"
    return 1
  fi
}
mkdir -p "$OUT/jit-cache-A" "$OUT/jit-cache-B"
run_arm A1 "$FORK_A" "$OUT/jit-cache-A" 30161; RC_A1=$?
run_arm B1 "$FORK_B" "$OUT/jit-cache-B" 30163; RC_B1=$?
run_arm B2 "$FORK_B" "$OUT/jit-cache-B" 30165; RC_B2=$?
run_arm A2 "$FORK_A" "$OUT/jit-cache-A" 30167; RC_A2=$?
echo "P1B_ABBA_WINDOW_DONE $(date -Iseconds) rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2"
cat "$OUT/verdicts.txt" 2>/dev/null || true
exit 0
