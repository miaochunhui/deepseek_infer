#!/bin/bash
# DRAFT TEMPLATE ONLY - not executed by the analysis seat.
# Single-process official five-point baseline window with per-T tiered capacity policy
# (T<=8 CAP6, 9<=T<=16 default, 17<=T<=32 margin80, T>32 exact).
# Run on the NPU host by owner/Lead in an exclusive window after reading REPORT.md.
# Preconditions: exclusive window authorization; fork has the tpolicy patch + capfix2 C++ fixes;
# gate5 harness staged on host; no overlapping window; previous RESTORE_DONE ok=1 active=active.
set -uo pipefail

WIN_ID=${WIN_ID:?set a new timestamp WIN_ID}
FORK_LABEL=${FORK_LABEL:?set fork label e.g. capfix2-tpolicy or capfix3-c1-tpolicy}
FORK=${FORK:-/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix2}
DI=${DI:-/home/mch/dev/DeepInfer}
B=${B:-/home/mch/dev/bench-noub/n4opt-20261211}
SMOKE=${SMOKE:-/home/mch/dev/bench-noub/n4opt-20261211/ub_tn_smoke.py}
GATE5_SRC=${GATE5_SRC:?path to staged experiments_pcie_metrics_gate5.py}
EXPECT_GATE5_SHA=${EXPECT_GATE5_SHA:-a5e44d60eb42413263a5f66210b92bb1d720fce4076265ec4881afa403d33ada}
OUT_ROOT=${OUT_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/p2-5pt-tiered-runbook}
OUT=$OUT_ROOT/$WIN_ID
LOCK=/home/mch/dev/bench-noub/perf-curve-20261215/window.lock
HARNESS=$DI/examples/experiments_pcie_metrics_gate5.py
REPEAT_RUNS=${REPEAT_RUNS:-2}
PORT_BASE=${PORT_BASE:-29971}
LOAD_MAX=${LOAD_MAX:-32}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/window.log") 2>&1
echo "TIERED5_WINDOW_START $(date -Iseconds) nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) fork_label=$FORK_LABEL fork=$FORK"
exec 9>"$LOCK"
flock -n 9 || { echo "FATAL_LOCK_HELD"; exit 4; }
echo "LOCK_OK $(date -Iseconds)"

# ---------------- hard preflight: fork markers / harness sha (before stopping service) ----------------
UB_PY=$FORK/deep_ep/buffers/ub_ep.py
UB_HPP=$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp
FORK_OK=1
grep -q "UB950_EP_CAP_POLICY" "$UB_PY" 2>/dev/null || { echo "FORK_CHECK policy=FAIL $UB_PY"; FORK_OK=0; }
grep -q "_CAP_POLICY_TIERS" "$UB_PY" 2>/dev/null || { echo "FORK_CHECK tiers=FAIL $UB_PY"; FORK_OK=0; }
grep -Eq "m_recv <= 720" "$UB_PY" 2>/dev/null || { echo "FORK_CHECK guard720=FAIL $UB_PY"; FORK_OK=0; }
grep -Eq "kMaxRecv = 720" "$UB_HPP" 2>/dev/null || { echo "FORK_CHECK kmax720=FAIL $UB_HPP"; FORK_OK=0; }
grep -Eq "out_pack\[[[:space:]]*36[[:space:]]*\*[[:space:]]*1024[[:space:]]*\]" "$UB_HPP" 2>/dev/null || { echo "FORK_CHECK outpack36=FAIL $UB_HPP"; FORK_OK=0; }
test -f "$GATE5_SRC" || { echo "FATAL_GATE5_SRC_MISSING $GATE5_SRC"; FORK_OK=0; }
if [ "$FORK_OK" = 1 ]; then
  got=$(sha256sum "$GATE5_SRC" | awk '{print $1}')
  if [ "$got" != "$EXPECT_GATE5_SHA" ]; then echo "FATAL_GATE5_SHA got=$got expect=$EXPECT_GATE5_SHA"; FORK_OK=0; fi
  grep -aq "CAP_REPORT rank=" "$GATE5_SRC" || { echo "FATAL_GATE5_NO_CAP_REPORT"; FORK_OK=0; }
fi
if [ "$FORK_OK" != 1 ]; then echo "FATAL_PREFLIGHT_FORK_OR_HARNESS"; exit 2; fi
echo "FORK_CHECK policy=OK tiers=OK guard720=OK kmax720=OK outpack36=OK"
echo "FORK_SHA ub_ep.py=$(sha256sum "$UB_PY" | awk '{print $1}') ub_ep_tn.hpp=$(sha256sum "$UB_HPP" | awk '{print $1}')"
cp "$GATE5_SRC" "$OUT/experiments_pcie_metrics_gate5.py"
install -m 0644 "$GATE5_SRC" "$HARNESS"
echo "HARNESS_SHA $(sha256sum "$HARNESS")"

# ---------------- preflight (G0) ----------------
{
  echo "time=$(date -Iseconds)"; echo "nproc=$(nproc)"; echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "fork_label=$FORK_LABEL fork=$FORK"
  systemctl show -p ActiveState,SubState,MainPID,NRestarts ub950-api.service
  curl -sk --max-time 3 https://127.0.0.1:9500/healthz || true; echo
  curl -sk --max-time 3 https://127.0.0.1:9500/v1/models || true; echo
  echo "npu_ok=$(npu-smi info | grep -c OK)"; df -h / /home/mch
  sha256sum "$UB_PY" "$UB_HPP" "$HARNESS" "$SMOKE" 2>&1 || true
  echo "dj=$(find /home/mch/.dj/cache -mindepth 1 -maxdepth 1 -type d | wc -l)"
  echo "warm=$(find /home/mch/dev/jit-warmup-v1/deep_gemm/cache -mindepth 1 -maxdepth 1 -type d | wc -l)"
  echo "tile=$(find /home/mch/dev/jit-warmup-v1/tilelang -type f | wc -l)"
  echo "tlu=$(find /home/mch/.tilelang -type f | wc -l)"
  echo -n "warm_manifest="; (cd /home/mch/dev/jit-warmup-v1/tilelang && find . -type f | LC_ALL=C sort | xargs -r sha256sum -- | sha256sum)
} > "$OUT/preflight.txt" 2>&1
cat "$OUT/preflight.txt"
test "$(npu-smi info | grep -c OK)" = 8 || { echo FATAL_NPU_PRE; exit 3; }

# ---------------- environment pinning ----------------
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1 || true
export HOME=/home/mch
for v in $(compgen -v UB950_EP_ 2>/dev/null); do unset "$v"; done
unset DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG 2>/dev/null || true
unset DEEPINFER_CAP_GATE_REQUIRE_FAST_TN  # v2 path geometry assumes global sigma/margin; tiered path is checked by CAP_REPORT verifier
unset UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN UB950_EP_CAP_POLICY
unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR EP_JIT_CACHE_DIR 2>/dev/null || true
export UB950_UB_FORK="$FORK" PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
export DEEPINFER_PCIE_EP=0 DEEPINFER_PCIE_EP_STATIC=0 DEEPINFER_UB_EP=1
export PYTHONPATH="$FORK:$DI:${PYTHONPATH:-}"
export DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1
export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1 DEEPINFER_LOGGING_INTERVAL_STEP=1000000
# tiered policy: explicit policy=1, legacy sigma/margin MUST stay unset
export UB950_EP_CAP_POLICY=tiered UB950_EP_FAST=1 UB950_EP_FAST_TN=1 UB950_EP_OVERFLOW_WATCH=1
# DeepJIT ignores bare JIT_CACHE_DIR; EP_JIT_CACHE_DIR is the effective write root (fallback ~/.dj read-only)
export EP_JIT_CACHE_DIR="$OUT/jit-cache-ep:/home/mch/.dj"
mkdir -p "$OUT/jit-cache-ep"
cd "$DI"
env | LC_ALL=C sort | grep -E '^(UB950_|DEEPINFER_|HOME=|PYTHONPATH=|WORLD_SIZE=|RANK=|EP_JIT_CACHE_DIR=)' | grep -viE 'token|password|secret|cookie|key' > "$OUT/env_common.txt" || true

wait_load() {  # $1=label
  local label=$1 la
  for i in $(seq 1 60); do
    la=$(cut -d' ' -f1 /proc/loadavg)
    if awk -v a="$la" -v b="$LOAD_MAX" 'BEGIN{exit !(a+0 <= b+0)}'; then
      echo "LOAD_OK label=$label load=$(cut -d' ' -f1-3 /proc/loadavg)"; return 0
    fi
    sleep 2
  done
  echo "FATAL_LOAD label=$label load=$(cut -d' ' -f1-3 /proc/loadavg) max=$LOAD_MAX"; return 1
}

RESTORED=0
restore() {
  [ "$RESTORED" = 1 ] && return 0
  RESTORED=1
  trap - EXIT INT TERM
  echo "RESTORE_START $(date -Iseconds)"
  rm -f "$HARNESS" || true
  if [ "$(systemctl is-active ub950-api.service)" != "active" ]; then systemctl start ub950-api.service || true; fi
  ok=0
  for i in $(seq 1 180); do
    b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true)
    if echo "$b" | grep -q '"engine":"ready"'; then ok=1; echo "SERVICE_READY $(date -Iseconds) $b"; break; fi
    sleep 2
  done
  echo "RESTORE_DONE ok=$ok $(date -Iseconds) active=$(systemctl is-active ub950-api.service) mainpid=$(systemctl show -p MainPID --value ub950-api.service) nrestarts=$(systemctl show -p NRestarts --value ub950-api.service) npu_ok=$(npu-smi info | grep -c OK)"
  [ "$ok" = 1 ] || exit 98
}
on_exit() { rc=$?; restore; trap - EXIT INT TERM; [ "$rc" -eq 0 ] || exit "$rc"; }
trap on_exit EXIT INT TERM

wait_load pre_stop || exit 7
# ---------------- stop service ----------------
systemctl stop ub950-api.service
for i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service)" != "active" ] && break; sleep 1; done
echo "SERVICE_STATE $(systemctl show -p ActiveState --value ub950-api.service) npu_ok=$(npu-smi info | grep -c OK)"
test "$(npu-smi info | grep -c OK)" = 8 || { echo FATAL_NPU; exit 3; }
if pgrep -af 'experiments_pcie_metrics' >/dev/null; then echo FATAL_STRAY_HARNESS; pgrep -af 'experiments_pcie_metrics'; exit 6; fi

# ---------------- policy smoke (tiered env, no CAP_SIGMA/MARGIN) ----------------
run_policy_smoke() {
  echo "=== SMOKE_POLICY $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) smoke=$SMOKE"
  ( cd "$B" && timeout 1500 env MASTER_PORT=$((PORT_BASE)) python3 -u "$SMOKE" > "$OUT/smoke_tiered.log" 2>&1 )
  rc=$?
  echo "SMOKE_RC rc=$rc $(date -Iseconds)"
  grep -aE "cap_policy|UB_TN_SMOKE|FAIL|MISMATCH|Traceback|Error" "$OUT/smoke_tiered.log" | tail -12 || true
  [ "$rc" -eq 0 ] || return 1
  grep -aq "UB_TN_SMOKE verdict=PASS ok_ranks=8/8" "$OUT/smoke_tiered.log" || return 1
  grep -aq "'cap_policy': 'tiered'" "$OUT/smoke_tiered.log" || return 1
  return 0
}
run_policy_smoke || { echo FATAL_SMOKE_POLICY_FAIL; exit 5; }
wait_load post_smoke || exit 7

# ---------------- single-process official 5-point run ----------------
run_five_pt() {  # $1=label $2=port
  local label=$1 port=$2
  echo "=== FIVE_PT label=$label $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) port=$port"
  ( cd "$DI" && timeout 2400 env MASTER_PORT=$port python3 -u examples/experiments_pcie_metrics_gate5.py \
      --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 \
      --seqs 1,4,8,16,32 --max-seqs 32 --long_tokens 200 \
      --mode-label "graph_ubmem_direct_zos1_tiered5_${FORK_LABEL}_${label}" \
      --out_json "$OUT/${label}.json" > "$OUT/${label}.log" 2>&1 )
  rc=$?
  echo "RUN_RC label=$label rc=$rc $(date -Iseconds)"
  grep -aE '^CAP_GATE_RESET |^CAP_GATE_CHECK |^CAP_REPORT |^METRICS_ROW |^METRICS_RESULT |CAP_RESET_ERR|Traceback|Error' "$OUT/${label}.log" | tail -80 || true
  echo "LOAD_AFTER label=$label $(cut -d' ' -f1-3 /proc/loadavg)"
  [ "$rc" -eq 0 ] || { echo "FIVE_PT_FAIL label=$label rc=$rc"; return 1; }
  pass=$(grep -acE '^METRICS_RESULT verdict=PASS .*rows=5' "$OUT/${label}.log" || true)
  fail=$(grep -acE '^METRICS_RESULT verdict=FAIL' "$OUT/${label}.log" || true)
  gatepass=$(grep -ac '"gate": "PASS"' "$OUT/${label}.log" || true)
  gatefail=$(grep -ac '"gate": "FAIL"' "$OUT/${label}.log" || true)
  reset=$(grep -ac '^CAP_GATE_RESET ' "$OUT/${label}.log" || true)
  rep=$(grep -ac '^CAP_REPORT ' "$OUT/${label}.log" || true)
  bad=$(grep -acE 'CAP_RESET_ERR|Traceback|CAP_GATE_CHECK.*FAIL' "$OUT/${label}.log" || true)
  echo "RUN_LOG_CHECK label=$label pass=$pass fail=$fail gatepass=$gatepass gatefail=$gatefail reset=$reset report=$rep bad=$bad"
  [ "$pass" -eq 8 ] && [ "$fail" -eq 0 ] && [ "$gatefail" -eq 0 ] && [ "$reset" -ge 40 ] && [ "$gatepass" -ge 40 ] && [ "$rep" -ge 40 ] && [ "$bad" -eq 0 ] || { echo "FIVE_PT_GATE_FAIL label=$label"; return 1; }
  grep -aq '^METRICS_JSON ' "$OUT/${label}.log" || { echo "FIVE_PT_NO_FINAL_JSON label=$label"; return 1; }
  return 0
}

run_five_pt tiered5_r1 $((PORT_BASE + 1)) || exit 5
if [ "$REPEAT_RUNS" -ge 2 ]; then
  wait_load pre_r2 || exit 7
  run_five_pt tiered5_r2 $((PORT_BASE + 2)) || exit 5
fi

# ---------------- postcheck ----------------
{
  echo "time=$(date -Iseconds)"; echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "dj=$(find /home/mch/.dj/cache -mindepth 1 -maxdepth 1 -type d | wc -l)"
  echo "warm=$(find /home/mch/dev/jit-warmup-v1/deep_gemm/cache -mindepth 1 -maxdepth 1 -type d | wc -l)"
  echo "tile=$(find /home/mch/dev/jit-warmup-v1/tilelang -type f | wc -l)"
  echo "tlu=$(find /home/mch/.tilelang -type f | wc -l)"
  echo -n "warm_manifest="; (cd /home/mch/dev/jit-warmup-v1/tilelang && find . -type f | LC_ALL=C sort | xargs -r sha256sum -- | sha256sum)
  sha256sum "$UB_PY" "$UB_HPP" "$OUT/experiments_pcie_metrics_gate5.py" 2>&1 || true
  echo "jit_ep_root_files=$(find "$OUT/jit-cache-ep" -type f | wc -l)"
} > "$OUT/postcheck.txt" 2>&1
cat "$OUT/postcheck.txt"
(cd "$OUT" && sha256sum * > sha256sums.txt 2>/dev/null || true)
echo "TIERED5_WINDOW_DONE $(date -Iseconds)"
exit 0
