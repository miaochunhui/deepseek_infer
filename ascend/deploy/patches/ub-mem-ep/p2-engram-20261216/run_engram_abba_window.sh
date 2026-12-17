#!/bin/bash
set -uo pipefail
WIN_ID=${WIN_ID:-$(date +%Y%m%d-%H%M%S)}
OUT_ROOT=${OUT_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/engram_abba}
OUT=$OUT_ROOT/$WIN_ID
if [ -e "$OUT" ]; then echo "FATAL OUT exists: $OUT"; exit 2; fi
mkdir -p "$OUT" || exit 2
exec > >(tee -a "$OUT/window.log") 2>&1
echo "ENGRAM_ABBA_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
FORK=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b
ISO_ROOT=/home/mch/dev/bench-noub/perf-curve-20261215/p2-engram-impl/isolation
EXP_BASE=$ISO_ROOT/DeepInfer-exp-base
EXP_ENGRAM=$ISO_ROOT/DeepInfer-exp-engram
META_BASE=$ISO_ROOT/meta-base
META_ENGRAM=$ISO_ROOT/meta-engram
ISO_SCRIPTS=/home/mch/dev/bench-noub/perf-curve-20261215/p2-engram-impl/iso-scripts
MODEL=/home/mch/dev/models/DeepSeek-V4.1-Flash-1214
EXPECT_BASE_PY=1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261
EXPECT_ENGRAM_PY=f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858
EXPECT_GATE5=28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe
EXPECT_FORK_PY=1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63
EXPECT_FORK_TN=98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5
EXPECT_FORK_T1=0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
RESTORED=0
snap_prod_dj() { find /home/mch/.dj/cache -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
restore() {
  if [ "$RESTORED" = 1 ]; then return 0; fi
  RESTORED=1
  echo "RESTORE_START $(date -Iseconds)"
  if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ]; then systemctl start ub950-api.service || true; fi
  ok=0
  for i in $(seq 1 120); do
    b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true)
    if echo "$b" | grep -q '"engine":"ready"'; then ok=1; echo "SERVICE_READY $(date -Iseconds) $b"; break; fi
    sleep 2
  done
  echo "RESTORE_DONE ok=$ok active=$(systemctl is-active ub950-api.service 2>/dev/null || true) mainpid=$(systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true) nrestarts=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true) npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true) $(date -Iseconds)"
}
trap restore EXIT INT TERM
PRE_OK=1
[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || { echo PRE_FAIL service_not_active; PRE_OK=0; }
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || { echo PRE_FAIL healthz_not_ready; PRE_OK=0; }
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || { echo PRE_FAIL nrestarts_nonzero; PRE_OK=0; }
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo PRE_FAIL npu_not_8; PRE_OK=0; }
df -B1 / | awk 'NR==2 {exit !($4 >= 10737418240)}' || { echo PRE_FAIL disk_lt_10GiB; PRE_OK=0; }
sha_check() { local label=$1 file=$2 expect=$3 got; got=$(sha256sum "$file" 2>/dev/null | cut -d' ' -f1); if [ "$got" != "$expect" ]; then echo "PRE_FAIL sha_$label got=$got expect=$expect"; PRE_OK=0; else echo "SHA_OK $label $got"; fi; }
sha_check fork_py "$FORK/deep_ep/buffers/ub_ep.py" "$EXPECT_FORK_PY"
sha_check fork_tn "$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp" "$EXPECT_FORK_TN"
sha_check fork_t1 "$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp" "$EXPECT_FORK_T1"
sha_check base_peng "$EXP_BASE/deepinfer/pcie_engram.py" "$EXPECT_BASE_PY"
sha_check engram_peng "$EXP_ENGRAM/deepinfer/pcie_engram.py" "$EXPECT_ENGRAM_PY"
sha_check base_gate5 "$EXP_BASE/examples/experiments_pcie_metrics_gate5.py" "$EXPECT_GATE5"
sha_check engram_gate5 "$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py" "$EXPECT_GATE5"
[ -f "$EXP_ENGRAM/examples/experiments_pcie_engram_parity.py" ] || { echo PRE_FAIL parity_script_missing; PRE_OK=0; }
if pgrep -af 'experiments_pcie_metrics|experiments_pcie_engram_parity|launch_dp' > "$OUT/stray_before.txt" 2>&1; then echo PRE_FAIL stray_process; cat "$OUT/stray_before.txt"; PRE_OK=0; fi
[ "$PRE_OK" = 1 ] || { echo "FATAL preflight_failed"; exit 3; }
snap_prod_dj > "$OUT/prod_dj_before.txt"
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1 || true
export HOME=/home/mch
systemctl stop ub950-api.service
for i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] && break; sleep 1; done
echo "SERVICE_STOPPED $(date -Iseconds) state=$(systemctl show -p ActiveState --value ub950-api.service 2>/dev/null || true) npu_ok=$(npu-smi info 2>/dev/null | grep -c OK || true)"
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || { echo FATAL_NPU; exit 3; }
mkdir -p "$OUT/parity"
SHARED="$OUT/shared-cache"
mkdir -p "$SHARED/ep" "$SHARED/deepinfer" "$SHARED/tilelang" "$SHARED/prof" "$SHARED/tmp" "$SHARED/xdg"
if [ -d /home/mch/.tilelang/cache ]; then cp -a /home/mch/.tilelang/cache/. "$SHARED/tilelang/" 2>/dev/null || true; fi
for src in /home/mch/dev/bench-noub/perf-curve-20261215/engram_abba/engram-20261216-224410/A1/jit-cache-deepinfer /home/mch/dev/bench-noub/perf-curve-20261215/engram_abba/engram-20261216-230853/A1/jit-cache-deepinfer; do [ -d "$src" ] && cp -an "$src/." "$SHARED/deepinfer/" 2>/dev/null || true; done
echo "SHARED_CACHE $SHARED tilelang_files=$(find "$SHARED/tilelang" -type f 2>/dev/null | wc -l) deepinfer_files=$(find "$SHARED/deepinfer" -type f 2>/dev/null | wc -l)"
echo "=== PARITY_START $(date -Iseconds)"
( export EXP_ROOT="$ISO_ROOT" EXP_LABEL=engram EXP="$EXP_ENGRAM" FORK="$FORK" OUT="$OUT/parity"; source "$ISO_SCRIPTS/env_exp.sh"; cd "$EXP_ENGRAM"; timeout --kill-after=30s 600 python3 -u "$EXP_ENGRAM/examples/experiments_pcie_engram_parity.py" --mode npu --ranks 8 --check --out_json "$OUT/engram_parity.json" ) > "$OUT/parity/parity.log" 2>&1
PARITY_RC=$?
echo "ENGRAM_PARITY_RC rc=$PARITY_RC $(date -Iseconds)"
grep -aE '^ENGRAM_PARITY|^ENGRAM_PARITY_DRIVER|Traceback' "$OUT/parity/parity.log" | tail -20 || true
if [ "$PARITY_RC" != 0 ]; then echo "ENGRAM_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=parity_rc_$PARITY_RC $(date -Iseconds)"; restore; exit 1; fi
run_arm() {
  label=$1; exp=$2; mode=$3; port=$4
  mkdir -p "$OUT/$label"
  echo "=== ${label}_PERF $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) mode=$mode exp=$exp fork=$FORK"
  ( export EXP_ROOT="$ISO_ROOT" EXP_LABEL="$label" EXP="$exp" FORK="$FORK" OUT="$OUT/$label"; source "$ISO_SCRIPTS/env_exp.sh"; export EP_JIT_CACHE_DIR="$SHARED/ep"; export TILELANG_CACHE_DIR="$SHARED/tilelang"; export DEEPINFER_JIT_CACHE_DIR="$SHARED/deepinfer"; export DEEPINFER_TORCH_PROFILER_DIR="$SHARED/prof"; export TMPDIR="$SHARED/tmp"; export XDG_CACHE_HOME="$SHARED/xdg"; cd "$EXP"; timeout --kill-after=30s 1800 env MASTER_PORT=$port python3 -u "$EXP/examples/experiments_pcie_metrics_gate5.py" --model_name "$MODEL" --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 --seqs 32 --max-seqs 32 --long_tokens 200 --mode-label "engram_abba_${label}_n32" --out_json "$OUT/perf_n32.json" ) > "$OUT/$label/perf_n32.log" 2>&1
  rc=$?; echo "PERF_RC label=$label rc=$rc $(date -Iseconds)"
  grep -aE '^CAP_GATE_FINAL |^METRICS_RESULT |Traceback' "$OUT/$label/perf_n32.log" | tail -5 || true
  cap_all=$(grep -ac '^CAP_GATE_FINAL rank=' "$OUT/$label/perf_n32.log" || true)
  cap_pass=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=PASS' "$OUT/$label/perf_n32.log" || true)
  cap_fail=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=FAIL' "$OUT/$label/perf_n32.log" || true)
  met_fail=$(grep -ac 'METRICS_RESULT verdict=FAIL' "$OUT/$label/perf_n32.log" || true)
  echo "CAP_COUNTS label=$label all=$cap_all pass=$cap_pass fail=$cap_fail metrics_fail=$met_fail"
  if [ "$rc" = 0 ] && [ "$cap_all" = 8 ] && [ "$cap_pass" = 8 ] && [ "$cap_fail" = 0 ] && [ "$met_fail" = 0 ]; then
    echo "ARM_VERDICT label=$label verdict=PASS rc=0 cap_pass=8/8" >> "$OUT/verdicts.txt"; return 0
  else
    echo "ARM_VERDICT label=$label verdict=FAIL rc=$rc cap_pass=$cap_pass/$cap_all cap_fail=$cap_fail metrics_fail=$met_fail" >> "$OUT/verdicts.txt"; return 1
  fi
}
run_arm A1 "$EXP_BASE" base 30261; RC_A1=$?
run_arm B1 "$EXP_ENGRAM" engram 30263; RC_B1=$?
run_arm B2 "$EXP_ENGRAM" engram 30265; RC_B2=$?
run_arm A2 "$EXP_BASE" base 30267; RC_A2=$?
echo "ENGRAM_ABBA_ARMS_DONE $(date -Iseconds) rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2"
restore
snap_prod_dj > "$OUT/prod_dj_after.txt"
PROD_NEW=$(LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | wc -l | tr -d ' ')
echo "CACHE_ISOLATION prod_dj_new_total=$PROD_NEW"
VER_BASE=1; VER_ENGRAM=1
cd "$ISO_SCRIPTS" && python3 verify_isolation.py --exp-root "$ISO_ROOT" --exp-label base --exp "$EXP_BASE" --prod /home/mch/dev/DeepInfer --fork "$FORK" --env-script "$ISO_SCRIPTS/env_exp.sh" --meta "$META_BASE" --check-service --require-service-active --check-caches > "$OUT/verify_base.log" 2>&1 || VER_BASE=0
cd "$ISO_SCRIPTS" && python3 verify_isolation.py --exp-root "$ISO_ROOT" --exp-label engram --exp "$EXP_ENGRAM" --prod /home/mch/dev/DeepInfer --fork "$FORK" --env-script "$ISO_SCRIPTS/env_exp.sh" --meta "$META_ENGRAM" --check-service --require-service-active --check-caches > "$OUT/verify_engram.log" 2>&1 || VER_ENGRAM=0
echo "ISOLATION_VERIFY base=$VER_BASE engram=$VER_ENGRAM"; tail -3 "$OUT/verify_base.log"; tail -3 "$OUT/verify_engram.log"
if [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ] && [ "$RC_B2" = 0 ] && [ "$RC_A2" = 0 ] && [ "$PROD_NEW" = 0 ] && [ "$VER_BASE" = 1 ] && [ "$VER_ENGRAM" = 1 ]; then
  echo "ENGRAM_ABBA_WINDOW verdict=PASS win=$WIN_ID $(date -Iseconds)"; exit 0
else
  echo "ENGRAM_ABBA_WINDOW verdict=FAIL win=$WIN_ID rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 prod_dj_new_total=$PROD_NEW verify=$VER_BASE/$VER_ENGRAM $(date -Iseconds)"; exit 1
fi
