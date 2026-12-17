#!/bin/bash
# W1 real-model relative parity ABBA window (task w1-real-relative-parity).
# A = p1b fork old path + engram isolated DeepInfer + UB950_EP_COMBINE_DIRECT=0
# B = DeepEP-direct-visfix2 fork direct path + SAME engram DeepInfer + UB950_EP_COMBINE_DIRECT=1
# Artifact only: SELFTEST=1 and PREFLIGHT_ONLY=1 are host-safe. No NPU run in this task.
# Exit codes: 0 PASS_STRICT, 2 PASS_RELATIVE_ONLY, 1 FAIL, 3 FATAL/PREFLIGHT, 4 LOCK_BUSY, 98 RESTORE_FAIL.
set -uo pipefail
unset PYTHONPATH 2>/dev/null || true
unset DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG 2>/dev/null || true

WIN_ID=${WIN_ID:-$(date +%Y%m%d-%H%M%S)}
ROOT=${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}
W1_WORK_ROOT=${W1_WORK_ROOT:-$ROOT/w1-real-relative-parity}
OUT_ROOT=${OUT_ROOT:-$W1_WORK_ROOT/out}
OUT=${OUT:-$OUT_ROOT/$WIN_ID}
STAGE_SRC=$(cd "$(dirname "$0")" && pwd)
STAGE_RUN=$OUT/stage
PROD_DI=${PROD_DI:-/home/mch/dev/DeepInfer}
FORK_A=${FORK_A:-/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b}
FORK_B=${FORK_B:-$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2}
MODEL_NAME=${MODEL_NAME:-/home/mch/dev/models/DeepSeek-V4.1-Flash-1214}
ISO_ROOT=${ISO_ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215/p2-engram-impl/isolation}
EXP_ENGRAM=${EXP_ENGRAM:-$ISO_ROOT/DeepInfer-exp-engram}
META_ENGRAM=${META_ENGRAM:-$ISO_ROOT/meta-engram}
ISO_SCRIPTS=${ISO_SCRIPTS:-/home/mch/dev/bench-noub/perf-curve-20261215/p2-engram-impl/iso-scripts}
ENV_SCRIPT=${ENV_SCRIPT:-$ISO_SCRIPTS/env_exp.sh}
VERIFY_SCRIPT=${VERIFY_SCRIPT:-$ISO_SCRIPTS/verify_isolation.py}
WARM_SEED_SRC=${WARM_SEED_SRC:-$ROOT/engram_abba/engram-20261216-232120/shared-cache/deepinfer}
WARM_SEED_FILES=${WARM_SEED_FILES:-896}
LOCK=${LOCK:-$ROOT/window.lock}
MODEL_NAME=${MODEL_NAME:-/home/mch/dev/models/DeepSeek-V4.1-Flash-1214}
PARITY_NS=${PARITY_NS:-4,8,16,32}
PARITY_SCENARIOS=${PARITY_SCENARIOS:-diverse}
TEST_TIMEOUT=${TEST_TIMEOUT:-2400}
LOAD_MAX=${LOAD_MAX:-32}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}
SELFTEST=${SELFTEST:-0}
PORT_A1=${PORT_A1:-30481}
PORT_B1=${PORT_B1:-30482}
PORT_B2=${PORT_B2:-30483}
PORT_A2=${PORT_A2:-30484}

EXPECT_GATE5=28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe
EXPECT_ENGRAM_PENG=f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858
EXPECT_PROD_PENG=1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261
EXPECT_DI_C_SO=3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697
EXPECT_ENV_EXP=49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1
EXPECT_VERIFY=28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139
EXPECT_WARM_SEED_MANIFEST=d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf
EXPECT_FORK_A_PY=1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63
EXPECT_FORK_A_TN=98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5
EXPECT_FORK_A_T1=0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
EXPECT_FORK_A_PROBE=2d13fda7c9868fe4bd7c841f14de4fa6eab12bb25637fe6b2b30e7b2e340bb3e
EXPECT_FORK_A_C_SO=3faa3ec1ccc4dcb34fadbac2df3ba221728e2c57ac9e59e819b3098be7d4895b
EXPECT_FORK_B_PY=e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf
EXPECT_FORK_B_TN=d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929
EXPECT_FORK_B_T1=0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
EXPECT_FORK_B_PROBE=847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b
EXPECT_FORK_B_DIRECT=0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2
EXPECT_FORK_B_LAYOUT=6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b
EXPECT_FORK_B_SCATTER=e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0
EXPECT_FORK_B_C_SO=df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201
STRAY_PAT='experiments_pcie_metrics|real_model_tn_parity_w1_relative|real_model_tn_parity_final|launch_dp|ub_tn_smoke|ub_m2|ub_m4'
DIRECT_KERNELS='ub_tn_direct_dispatch_sender ub_tn_direct_dispatch_expand ub_direct_back_meta ub_tn_combine_direct ub_tn_relay_reduce ub_tn_combine_final_direct ub_direct_error_scan ub_t1_direct_dispatch_ext'
OLD_KERNELS='ub_tn_dispatch_prep ub_tn_dispatch_meta ub_tn_recv_meta ub_tn_combine_prep ub_tn_combine_final ub_t1_combine_pack ub_t1_gather_rows'
ENV_VARS=(PYTHONPATH UB950_UB_FORK UB950_EP_CAP_POLICY UB950_EP_FAST UB950_EP_FAST_TN UB950_EP_OVERFLOW_WATCH UB950_EP_COMBINE_DIRECT DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR TMPDIR XDG_CACHE_HOME DEEPINFER_PCIE_ENGRAM DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_UB_EP DEEPINFER_PCIE_EP DEEPINFER_ENFORCE_EAGER DEEPINFER_USE_NEXTN_DECODE DEEPINFER_ZERO_OVERHEAD_SCHEDULING UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN EXP EXP_ROOT EXP_LABEL FORK GATE5_EXP_PATH HOME WORLD_SIZE RANK MASTER_ADDR MASTER_PORT ASCEND_RT_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE)

if [ "$SELFTEST" = 1 ]; then
  command -v python3 >/dev/null 2>&1 || { echo 'FATAL python3 missing'; exit 3; }
  bash -n "$0" || exit 3
  python3 -B "$STAGE_SRC/selftest_w1_relative.py" --stage-src "$STAGE_SRC"
  exit $?
fi

fatal() { echo "FATAL $* $(date -Iseconds)"; exit 3; }
[[ "$WIN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fatal "invalid WIN_ID=$WIN_ID"
for d in "$ROOT" "$PROD_DI" "$FORK_A" "$FORK_B" "$MODEL_NAME" "$ISO_ROOT" "$EXP_ENGRAM" "$META_ENGRAM" "$WARM_SEED_SRC"; do test -d "$d" || fatal "missing_dir:$d"; done
for f in "$ENV_SCRIPT" "$VERIFY_SCRIPT"; do test -f "$f" || fatal "missing_file:$f"; done
for f in real_model_tn_parity_w1_relative.py compare_relative_parity_w1.py relative_gate_w1.py w1_relative_channels.py npu_w1_real_relative_parity.sh; do test -f "$STAGE_SRC/$f" || fatal "missing_stage:$f"; done
test ! -e "$OUT" || { echo "FATAL OUT exists: $OUT"; exit 3; }
FORK_A=$(readlink -f "$FORK_A"); FORK_B=$(readlink -f "$FORK_B"); EXP_ENGRAM=$(readlink -f "$EXP_ENGRAM"); PROD_DI=$(readlink -f "$PROD_DI"); WARM_SEED_SRC=$(readlink -f "$WARM_SEED_SRC"); ISO_ROOT=$(readlink -f "$ISO_ROOT")
[ "$FORK_A" != "$FORK_B" ] || fatal 'A=B zero-diff forbidden: fork_a == fork_b'
[ "$EXPECT_FORK_A_PY" != "$EXPECT_FORK_B_PY" ] || fatal 'A=B py pins forbidden'
[ "$EXPECT_FORK_A_C_SO" != "$EXPECT_FORK_B_C_SO" ] || fatal 'A=B c_so pins forbidden'
[ "$EXPECT_FORK_A_T1" = "$EXPECT_FORK_B_T1" ] || fatal 't1 pins must match'
mkdir -p "$OUT_ROOT" "$(dirname "$LOCK")" || fatal 'mkdir failed'
exec 9>"$LOCK" || fatal "cannot open lock $LOCK"
if ! flock -n 9; then echo "FATAL_LOCK_BUSY lock=$LOCK $(date -Iseconds)"; exit 4; fi
mkdir -p "$OUT/tools" "$OUT/stage" || fatal 'mkdir OUT failed'
exec > >(tee -a "$OUT/window.log") 2>&1
: > "$OUT/verdicts.txt"
echo "W1_REAL_RELATIVE_PARITY_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) out=$OUT"
echo "LOCK_OK $(date -Iseconds)"

cp "$STAGE_SRC/real_model_tn_parity_w1_relative.py" "$STAGE_SRC/compare_relative_parity_w1.py" "$STAGE_SRC/relative_gate_w1.py" "$STAGE_SRC/w1_relative_channels.py" "$STAGE_SRC/npu_w1_real_relative_parity.sh" "$STAGE_RUN/" || fatal stage_copy_failed
(cd "$STAGE_RUN" && sha256sum real_model_tn_parity_w1_relative.py compare_relative_parity_w1.py relative_gate_w1.py w1_relative_channels.py npu_w1_real_relative_parity.sh > "$OUT/stage_manifest.sha256") || fatal stage_sha_failed
(cd "$STAGE_RUN" && sha256sum -c "$OUT/stage_manifest.sha256") || fatal stage_manifest_mismatch
python3 -m py_compile "$STAGE_RUN/real_model_tn_parity_w1_relative.py" "$STAGE_RUN/compare_relative_parity_w1.py" "$STAGE_RUN/relative_gate_w1.py" "$STAGE_RUN/w1_relative_channels.py" || fatal stage_py_compile_failed

snap_dj() { find /home/mch/.dj/cache -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
snap_djt() { find /home/mch/.dj/tmp -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }
snap_tl() { find /home/mch/.tilelang -type f 2>/dev/null | LC_ALL=C sort; }
snap_dj > "$OUT/prod_dj_before.txt"; snap_djt > "$OUT/prod_djt_before.txt"; snap_tl > "$OUT/prod_tl_before.txt"
echo "PROD_CACHE_SNAPSHOT dj_cache_dirs=$(wc -l < "$OUT/prod_dj_before.txt" | tr -d ' ') dj_tmp_dirs=$(wc -l < "$OUT/prod_djt_before.txt" | tr -d ' ') tilelang_files=$(wc -l < "$OUT/prod_tl_before.txt" | tr -d ' ')"

FORK_A_PY=$FORK_A/deep_ep/buffers/ub_ep.py; FORK_A_TN=$FORK_A/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp; FORK_A_T1=$FORK_A/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp; FORK_A_PROBE=$FORK_A/csrc/ub_ep_probe.hpp; FORK_A_C_SO=$FORK_A/deep_ep/_C.cpython-312-x86_64-linux-gnu.so
FORK_B_PY=$FORK_B/deep_ep/buffers/ub_ep.py; FORK_B_TN=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp; FORK_B_T1=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp; FORK_B_PROBE=$FORK_B/csrc/ub_ep_probe.hpp; FORK_B_C_SO=$FORK_B/deep_ep/_C.cpython-312-x86_64-linux-gnu.so; FORK_B_DIRECT=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp; FORK_B_LAYOUT=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp; FORK_B_SCATTER=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp
ENGRAM_PENG=$EXP_ENGRAM/deepinfer/pcie_engram.py; ENGRAM_GATE5=$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py; ENGRAM_DI_SO=$EXP_ENGRAM/build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so; PROD_PENG=$PROD_DI/deepinfer/pcie_engram.py

PRE_OK=1; pre_fail() { echo "PRE_FAIL $*"; PRE_OK=0; }
sha_check() { local label=$1 file=$2 want=$3 got; if [ ! -f "$file" ]; then pre_fail "sha_${label}_missing file=$file"; return; fi; got=$(sha256sum "$file" 2>/dev/null | awk '{print $1}'); if [ "$got" != "$want" ]; then pre_fail "sha_$label got=${got:-EMPTY} want=$want"; else echo "SHA_OK $label $got"; fi; }
run_verify() { local label=$1 fork=$2 out_log=$3 rc; python3 "$VERIFY_SCRIPT" --exp-root "$ISO_ROOT" --exp-label engram --exp "$EXP_ENGRAM" --prod "$PROD_DI" --fork "$fork" --env-script "$ENV_SCRIPT" --meta "$META_ENGRAM" --gate5-sha "$EXPECT_GATE5" --check-service --require-service-active --check-caches > "$out_log" 2>&1; rc=$?; echo "VERIFY_ISOLATION label=$label fork=$fork rc=$rc"; tail -3 "$out_log" || true; return $rc; }

{ echo "time=$(date -Iseconds)"; echo "nproc=$(nproc)"; echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"; systemctl show -p ActiveState,SubState,MainPID,NRestarts ub950-api.service; echo -n 'healthz='; curl -sk --max-time 3 https://127.0.0.1:9500/healthz || true; echo; echo "npu_ok=$(npu-smi info | grep -c OK)"; df -h / /home/mch; } > "$OUT/preflight.txt" 2>&1
[ "$(find "$FORK_A/deep_ep" -maxdepth 1 -name '_C*.so' 2>/dev/null | wc -l | tr -d ' ')" = 1 ] || pre_fail fork_a_c_so_count
[ "$(find "$FORK_B/deep_ep" -maxdepth 1 -name '_C*.so' 2>/dev/null | wc -l | tr -d ' ')" = 1 ] || pre_fail fork_b_c_so_count
sha_check gate5 "$ENGRAM_GATE5" "$EXPECT_GATE5"; sha_check engram_peng "$ENGRAM_PENG" "$EXPECT_ENGRAM_PENG"; sha_check engram_di_so "$ENGRAM_DI_SO" "$EXPECT_DI_C_SO"; sha_check prod_peng "$PROD_PENG" "$EXPECT_PROD_PENG"; sha_check env_exp_sh "$ENV_SCRIPT" "$EXPECT_ENV_EXP"; sha_check verify_iso_py "$VERIFY_SCRIPT" "$EXPECT_VERIFY"
sha_check fork_a_py "$FORK_A_PY" "$EXPECT_FORK_A_PY"; sha_check fork_a_tn "$FORK_A_TN" "$EXPECT_FORK_A_TN"; sha_check fork_a_t1 "$FORK_A_T1" "$EXPECT_FORK_A_T1"; sha_check fork_a_probe "$FORK_A_PROBE" "$EXPECT_FORK_A_PROBE"; sha_check fork_a_c_so "$FORK_A_C_SO" "$EXPECT_FORK_A_C_SO"
sha_check fork_b_py "$FORK_B_PY" "$EXPECT_FORK_B_PY"; sha_check fork_b_tn "$FORK_B_TN" "$EXPECT_FORK_B_TN"; sha_check fork_b_t1 "$FORK_B_T1" "$EXPECT_FORK_B_T1"; sha_check fork_b_probe "$FORK_B_PROBE" "$EXPECT_FORK_B_PROBE"; sha_check fork_b_direct "$FORK_B_DIRECT" "$EXPECT_FORK_B_DIRECT"; sha_check fork_b_layout "$FORK_B_LAYOUT" "$EXPECT_FORK_B_LAYOUT"; sha_check fork_b_scatter "$FORK_B_SCATTER" "$EXPECT_FORK_B_SCATTER"; sha_check fork_b_c_so "$FORK_B_C_SO" "$EXPECT_FORK_B_C_SO"
grep -Fq "_CAP_POLICY_TIERS = ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124'))" "$FORK_A_PY" || pre_fail fork_a_tier_table_missing
grep -Fq "_CAP_POLICY_TIERS = ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124'))" "$FORK_B_PY" || pre_fail fork_b_tier_table_missing
grep -Fq 'UB950_EP_COMBINE_DIRECT' "$FORK_B_PY" || pre_fail fork_b_direct_env_missing
grep -Fq 'token_err' "$FORK_B_PY" && grep -Fq 'relay_err' "$FORK_B_PY" || pre_fail fork_b_error_tensors_missing
grep -Fq 'C1 valid-only rewrite' "$FORK_A_TN" && grep -Fq 'C1 valid-only rewrite' "$FORK_B_TN" || pre_fail c1_marker_missing
grep -Fq 'if (src_row < 0)' "$FORK_A_T1" && grep -Fq 'if (src_row < 0)' "$FORK_B_T1" || pre_fail p1b_t1_marker_missing
grep -Fq 'ub_direct_error_scan' "$FORK_B_DIRECT" || pre_fail direct_error_scan_missing
[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || pre_fail service_not_active
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || pre_fail healthz_not_ready
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || pre_fail nrestarts_nonzero
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || pre_fail npu_not_8
df -B1 "$OUT" | awk 'NR==2 {exit !($4 >= 10737418240)}' || pre_fail disk_lt_10GiB
if pgrep -af "$STRAY_PAT" > "$OUT/stray_before.txt" 2>&1; then pre_fail stray_process; cat "$OUT/stray_before.txt"; fi
if command -v ss >/dev/null 2>&1; then for p in "$PORT_A1" "$PORT_B1" "$PORT_B2" "$PORT_A2"; do if ss -ltn 2>/dev/null | grep -Eq ":${p}([^0-9]|$)"; then pre_fail "port_busy_${p}"; fi; done; fi
for p in "$PORT_A1" "$PORT_B1" "$PORT_B2" "$PORT_A2"; do :; done
[ "$(printf '%s\n' "$PORT_A1" "$PORT_B1" "$PORT_B2" "$PORT_A2" | LC_ALL=C sort -u | wc -l | tr -d ' ')" = 4 ] || pre_fail ports_not_distinct
_sfiles=$(find "$WARM_SEED_SRC" -type f 2>/dev/null | wc -l | tr -d ' ')
echo "WARM_SEED_PRE src=$WARM_SEED_SRC files=$_sfiles want_files=$WARM_SEED_FILES"
[ "$_sfiles" = "$WARM_SEED_FILES" ] || pre_fail warm_seed_files
( cd "$WARM_SEED_SRC" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/seed_src_manifest.txt" 2>/dev/null || pre_fail warm_seed_manifest_failed
sha_check warm_seed_manifest "$OUT/seed_src_manifest.txt" "$EXPECT_WARM_SEED_MANIFEST"
_l1=$(cut -d' ' -f1 /proc/loadavg); awk -v l="$_l1" -v m="$LOAD_MAX" 'BEGIN{exit !(l <= m)}' || pre_fail "load1_gt_${LOAD_MAX} load=$_l1"
run_verify fork_a "$FORK_A" "$OUT/verify_fork_a_pre.log"; VA=$?; VER_A_PRE=$([ "$VA" = 0 ] && echo 1 || echo 0)
run_verify fork_b "$FORK_B" "$OUT/verify_fork_b_pre.log"; VB=$?; VER_B_PRE=$([ "$VB" = 0 ] && echo 1 || echo 0)
echo "ISOLATION_VERIFY_PRE fork_a=$VER_A_PRE fork_b=$VER_B_PRE"
[ "$VER_A_PRE" = 1 ] && [ "$VER_B_PRE" = 1 ] || pre_fail isolate_verify_pre_failed
if [ "$PRE_OK" != 1 ]; then echo "PREFLIGHT_FAIL $(date -Iseconds)"; exit 3; fi
echo "PREFLIGHT_OK $(date -Iseconds)"
if [ "$PREFLIGHT_ONLY" = 1 ]; then echo "W1_REAL_RELATIVE_PARITY_PREFLIGHT verdict=PASS_PREFLIGHT_ONLY win=$WIN_ID fork_a=$FORK_A fork_b=$FORK_B $(date -Iseconds)"; exit 0; fi

RESTORED=0; RESTORE_OK=0; SERVICE_STOPPED=0; POSTCHECKED=0; CACHE_OK=0; VER_A_POST=0; VER_B_POST=0; SHA_MISMATCH=99; STRAY_AFTER=-1; WARM_INTACT=0; PROD_DJ_NEW=99; PROD_DJT_NEW=99; PROD_TL_NEW=99; PROD_DJ_RM=99; PROD_DJT_RM=99; PROD_TL_RM=99
restore() {
  [ "$RESTORED" = 1 ] && return 0; RESTORED=1
  echo "RESTORE_START $(date -Iseconds)"
  pkill -TERM -f 'real_model_tn_parity_w1_relative\.py' 2>/dev/null || true
  sleep 1
  pkill -KILL -f 'real_model_tn_parity_w1_relative\.py' 2>/dev/null || true
  pgrep -af 'real_model_tn_parity_w1_relative\.py' > "$OUT/residual_at_restore.txt" 2>&1 || true
  if [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ]; then systemctl start ub950-api.service || true; fi
  local ok=0 i b
  for i in $(seq 1 180); do b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true); if printf '%s' "$b" | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"'; then ok=1; echo "SERVICE_READY $(date -Iseconds) $b"; break; fi; sleep 2; done
  local active=$(systemctl is-active ub950-api.service 2>/dev/null || true); local mpid=$(systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true); local nr=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true); local npu=$(npu-smi info 2>/dev/null | grep -c OK || true)
  if [ "$ok" = 1 ] && [ "$active" = active ] && [ "$nr" = 0 ] && [ "$npu" = 8 ] && [ -n "$mpid" ] && [ "$mpid" != 0 ]; then RESTORE_OK=1; fi
  echo "RESTORE_DONE ok=$RESTORE_OK active=$active mainpid=$mpid nrestarts=$nr npu_ok=$npu $(date -Iseconds)"
}
post_restore() {
  [ "$POSTCHECKED" = 1 ] && return 0; POSTCHECKED=1
  snap_dj > "$OUT/prod_dj_after.txt"; snap_djt > "$OUT/prod_djt_after.txt"; snap_tl > "$OUT/prod_tl_after.txt"
  LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" > "$OUT/prod_dj_new.txt"; LC_ALL=C comm -23 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" > "$OUT/prod_dj_removed.txt"
  LC_ALL=C comm -13 "$OUT/prod_djt_before.txt" "$OUT/prod_djt_after.txt" > "$OUT/prod_djt_new.txt"; LC_ALL=C comm -23 "$OUT/prod_djt_before.txt" "$OUT/prod_djt_after.txt" > "$OUT/prod_djt_removed.txt"
  LC_ALL=C comm -13 "$OUT/prod_tl_before.txt" "$OUT/prod_tl_after.txt" > "$OUT/prod_tl_new.txt"; LC_ALL=C comm -23 "$OUT/prod_tl_before.txt" "$OUT/prod_tl_after.txt" > "$OUT/prod_tl_removed.txt"
  PROD_DJ_NEW=$(wc -l < "$OUT/prod_dj_new.txt" | tr -d ' '); PROD_DJ_RM=$(wc -l < "$OUT/prod_dj_removed.txt" | tr -d ' '); PROD_DJT_NEW=$(wc -l < "$OUT/prod_djt_new.txt" | tr -d ' '); PROD_DJT_RM=$(wc -l < "$OUT/prod_djt_removed.txt" | tr -d ' '); PROD_TL_NEW=$(wc -l < "$OUT/prod_tl_new.txt" | tr -d ' '); PROD_TL_RM=$(wc -l < "$OUT/prod_tl_removed.txt" | tr -d ' ')
  echo "CACHE_ISOLATION prod_dj_new_total=$PROD_DJ_NEW prod_dj_removed_total=$PROD_DJ_RM prod_dj_tmp_new_total=$PROD_DJT_NEW prod_dj_tmp_removed_total=$PROD_DJT_RM prod_tilelang_new_total=$PROD_TL_NEW prod_tilelang_removed_total=$PROD_TL_RM"
  run_verify fork_a "$FORK_A" "$OUT/verify_fork_a_post.log"; VA=$?; VER_A_POST=$([ "$VA" = 0 ] && echo 1 || echo 0)
  run_verify fork_b "$FORK_B" "$OUT/verify_fork_b_post.log"; VB=$?; VER_B_POST=$([ "$VB" = 0 ] && echo 1 || echo 0)
  echo "ISOLATION_VERIFY fork_a=$VER_A_POST fork_b=$VER_B_POST"
  if pgrep -af "$STRAY_PAT" > "$OUT/stray_after.txt" 2>&1; then STRAY_AFTER=$(wc -l < "$OUT/stray_after.txt" | tr -d ' '); else STRAY_AFTER=0; fi; echo "STRAY_AFTER count=$STRAY_AFTER"
  local mismatches=0 spec label rest file want got; for spec in "gate5:$ENGRAM_GATE5:$EXPECT_GATE5" "engram_peng:$ENGRAM_PENG:$EXPECT_ENGRAM_PENG" "engram_di_so:$ENGRAM_DI_SO:$EXPECT_DI_C_SO" "prod_peng:$PROD_PENG:$EXPECT_PROD_PENG" "env_exp_sh:$ENV_SCRIPT:$EXPECT_ENV_EXP" "verify_iso_py:$VERIFY_SCRIPT:$EXPECT_VERIFY" "warm_seed_manifest:$OUT/warm-seed.sha256:$EXPECT_WARM_SEED_MANIFEST" "fork_a_py:$FORK_A_PY:$EXPECT_FORK_A_PY" "fork_a_tn:$FORK_A_TN:$EXPECT_FORK_A_TN" "fork_a_t1:$FORK_A_T1:$EXPECT_FORK_A_T1" "fork_a_probe:$FORK_A_PROBE:$EXPECT_FORK_A_PROBE" "fork_a_c_so:$FORK_A_C_SO:$EXPECT_FORK_A_C_SO" "fork_b_py:$FORK_B_PY:$EXPECT_FORK_B_PY" "fork_b_tn:$FORK_B_TN:$EXPECT_FORK_B_TN" "fork_b_t1:$FORK_B_T1:$EXPECT_FORK_B_T1" "fork_b_probe:$FORK_B_PROBE:$EXPECT_FORK_B_PROBE" "fork_b_direct:$FORK_B_DIRECT:$EXPECT_FORK_B_DIRECT" "fork_b_layout:$FORK_B_LAYOUT:$EXPECT_FORK_B_LAYOUT" "fork_b_scatter:$FORK_B_SCATTER:$EXPECT_FORK_B_SCATTER" "fork_b_c_so:$FORK_B_C_SO:$EXPECT_FORK_B_C_SO"; do label=${spec%%:*}; rest=${spec#*:}; file=${rest%:*}; want=${rest##*:}; got=$(sha256sum "$file" 2>/dev/null | awk '{print $1}'); if [ "$got" != "$want" ]; then echo "POST_SHA_MISMATCH label=$label got=${got:-EMPTY}"; mismatches=$((mismatches+1)); fi; done
  echo "POST_RESTORE_SHA_OK labels=20 mismatches=$mismatches"; SHA_MISMATCH=$mismatches
  local active=$(systemctl is-active ub950-api.service 2>/dev/null || true); local nr=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true); local npu=$(npu-smi info 2>/dev/null | grep -c OK || true)
  { echo "time=$(date -Iseconds)"; echo "active=$active nrestarts=$nr npu_ok=$npu"; echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"; echo "dj_dirs_after=$(snap_dj | wc -l)"; echo "sha_mismatches=$mismatches"; } > "$OUT/postcheck.txt"
  cat "$OUT/postcheck.txt"
  CACHE_OK=1; [ "$PROD_DJ_NEW" = 0 ] && [ "$PROD_DJ_RM" = 0 ] && [ "$PROD_DJT_NEW" = 0 ] && [ "$PROD_DJT_RM" = 0 ] && [ "$PROD_TL_NEW" = 0 ] && [ "$PROD_TL_RM" = 0 ] || CACHE_OK=0; [ "$STRAY_AFTER" = 0 ] || CACHE_OK=0; [ "$mismatches" = 0 ] || CACHE_OK=0
}
on_exit() { local rc=$?; trap - EXIT INT TERM; if [ "$RESTORED" != 1 ] && [ "$SERVICE_STOPPED" = 1 ]; then restore; post_restore; fi; exit "$rc"; }
trap on_exit EXIT; trap 'exit 130' INT; trap 'exit 143' TERM

echo "=== STOP_SERVICE $(date -Iseconds)"; SERVICE_STOPPED=1; systemctl stop ub950-api.service || fatal stop_service_failed; for i in $(seq 1 30); do [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] && break; sleep 1; done; echo "SERVICE_STOPPED $(date -Iseconds) state=$(systemctl show -p ActiveState --value ub950-api.service) npu_ok=$(npu-smi info | grep -c OK)"; [ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" != active ] || fatal service_still_active; [ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || fatal npu_post_stop_not_8

prepare_warm_seed() { mkdir -p "$OUT/warm-seed" || return 1; cp -a "$WARM_SEED_SRC/." "$OUT/warm-seed/" || return 1; local n kb msha; n=$(find "$OUT/warm-seed" -type f 2>/dev/null | wc -l | tr -d ' '); [ "$n" = "$WARM_SEED_FILES" ] || return 1; ( cd "$OUT/warm-seed" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/warm-seed.sha256" || return 1; msha=$(sha256sum "$OUT/warm-seed.sha256" | awk '{print $1}'); [ "$msha" = "$EXPECT_WARM_SEED_MANIFEST" ] || return 1; chmod -R a-w "$OUT/warm-seed" 2>/dev/null || true; echo "WARM_SEED src=$WARM_SEED_SRC files=$n kb=$(du -sk "$OUT/warm-seed" | awk '{print $1}')"; return 0; }
verify_warm_seed_intact() { local cur="$OUT/warm-seed_check.sha256"; ( cd "$OUT/warm-seed" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$cur" 2>/dev/null || return 1; cmp -s "$OUT/warm-seed.sha256" "$cur"; }
prepare_arm_cache() { local label=$1 arm_dir="$OUT/$1" cdir="$OUT/$1/cache" n=0 seed_ident=0; mkdir -p "$cdir/deepinfer" "$cdir/tmp" "$cdir/prof" "$cdir/xdg" || return 1; cp -a "$OUT/warm-seed/." "$cdir/deepinfer/" || return 1; chmod -R u+w "$cdir" 2>/dev/null || true; mkdir -p "$cdir/deepinfer/tilelang" "$cdir/deepinfer/deep_gemm/tmp" "$cdir/deepinfer/deep_gemm/cache" "$cdir/deepinfer/deep_ep/tmp" "$cdir/deepinfer/deep_ep/cache" || return 1; ( cd "$cdir/deepinfer" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$arm_dir/seed_copy.sha256" || return 1; if cmp -s "$OUT/warm-seed.sha256" "$arm_dir/seed_copy.sha256"; then seed_ident=1; fi; n=$(find "$cdir/deepinfer" -type f 2>/dev/null | wc -l | tr -d ' '); echo "ARM_CACHE label=$label dir=$cdir/deepinfer files=$n"; echo "ARM_SEED_IDENTICAL label=$label identical=$seed_ident files=$n"; [ "$seed_ident" = 1 ] || return 1; return 0; }

check_cache_kernels() { local label=$1 tag=$2 cdir="$OUT/$1/cache/deepinfer/deep_ep/cache"; local present="" missing="" k; [ -d "$cdir" ] || { echo "ARM_CACHE_CHECK label=$label verdict=FAIL reason=missing_cache_dir"; return 1; }; present=$(for d in "$cdir"/*; do [ -d "$d" ] || continue; b=$(basename "$d"); echo "${b%%.*}"; done | sort -u); if [ "$tag" = B ]; then for k in $DIRECT_KERNELS; do printf '%s\n' "$present" | grep -qx "$k" || missing="$missing $k"; done; else for k in $DIRECT_KERNELS; do if printf '%s\n' "$present" | grep -qx "$k"; then echo "ARM_CACHE_CHECK label=$label verdict=FAIL reason=direct_kernel_on_A:$k"; return 1; fi; done; local m2=""; for k in $OLD_KERNELS; do printf '%s\n' "$present" | grep -qx "$k" || m2="$m2 $k"; done; missing="$m2"; fi; if [ -n "$missing" ]; then echo "ARM_CACHE_CHECK label=$label verdict=FAIL missing=$missing"; return 1; fi; echo "ARM_CACHE_CHECK label=$label verdict=PASS direct_entries=$(for k in $DIRECT_KERNELS; do printf '%s\n' "$present" | grep -qx "$k" && echo x; done | wc -l | tr -d ' ') old_entries=$(for k in $OLD_KERNELS; do printf '%s\n' "$present" | grep -qx "$k" && echo x; done | wc -l | tr -d ' ')"; return 0; }

run_arm() {
  local label=$1 arm_arg=$2 fork=$3 direct_flag=$4 port=$5 tag=$6
  local arm_dir="$OUT/$label" cdir="$OUT/$label/cache" rc=1
  mkdir -p "$arm_dir" || return 1
  if ! prepare_arm_cache "$label"; then echo "ARM_VERDICT label=$label verdict=FAIL rc=99 reason=cache_seed"; return 1; fi
  local hpp t1 ubep cso; if [ "$arm_arg" = old ]; then hpp=$EXPECT_FORK_A_TN; t1=$EXPECT_FORK_A_T1; ubep=$EXPECT_FORK_A_PY; cso=$EXPECT_FORK_A_C_SO; else hpp=$EXPECT_FORK_B_TN; t1=$EXPECT_FORK_B_T1; ubep=$EXPECT_FORK_B_PY; cso=$EXPECT_FORK_B_C_SO; fi
  echo "=== ARM $label arm=$arm_arg fork=$fork direct=$direct_flag port=$port $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  (
    export EXP_ROOT="$ISO_ROOT" EXP_LABEL=engram EXP="$EXP_ENGRAM" FORK="$fork" OUT="$ISO_ROOT/out-guard-$WIN_ID-$label" PROD_DI="$PROD_DI" EXP_SHAPE_GUARD=0 ENV_EXP_NO_MKDIR=1
    unset PYTHONPATH DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
    source "$ENV_SCRIPT" >/dev/null 2>&1 || { echo "ENV_FAIL source"; exit 91; }
    unset DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
    export DEEPINFER_DP_GRAPH_CONSENSUS=auto
    export DEEPINFER_JIT_CACHE_DIR="$cdir/deepinfer" TILELANG_CACHE_DIR="$cdir/deepinfer/tilelang" DG_JIT_CACHE_DIR="$cdir/deepinfer/deep_gemm" EP_JIT_CACHE_DIR="$cdir/deepinfer/deep_ep" DEEPINFER_TORCH_PROFILER_DIR="$cdir/prof" TMPDIR="$cdir/tmp" XDG_CACHE_HOME="$cdir/xdg"
    export UB950_EP_COMBINE_DIRECT="$direct_flag" MASTER_PORT="$port"
    export PYTHONPATH="$fork:$EXP_ENGRAM/vendor/DeepSelect:$EXP_ENGRAM:$EXP_ENGRAM/examples"
    export PYTHONDONTWRITEBYTECODE=1
    { echo "label=$label exp=$EXP_ENGRAM fork=$fork arm=$arm_arg"; for v in "${ENV_VARS[@]}"; do if _val=$(printenv "$v"); then echo "$v=$_val"; else echo "$v=<unset>"; fi; done; } > "$arm_dir/env.txt"
    chk() { [ "$(printenv "$1" 2>/dev/null || true)" = "$2" ] || { echo "ENV_CHECK_FAIL $1=$(printenv "$1" 2>/dev/null || true) want=$2"; return 1; }; }
    {
      chk UB950_UB_FORK "$fork" && chk UB950_EP_COMBINE_DIRECT "$direct_flag" && chk UB950_EP_FAST 1 && chk UB950_EP_FAST_TN 1 && chk UB950_EP_OVERFLOW_WATCH 1 && chk UB950_EP_CAP_POLICY tiered && chk DEEPINFER_UB_EP 1 && chk DEEPINFER_PCIE_EP 0 && chk DEEPINFER_PCIE_ENGRAM 1 && chk DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE 1 && chk DEEPINFER_ENFORCE_EAGER 0 && chk DEEPINFER_USE_NEXTN_DECODE 0 && chk PYTHONDONTWRITEBYTECODE 1 && chk DEEPINFER_JIT_CACHE_DIR "$cdir/deepinfer" && chk EP_JIT_CACHE_DIR "$cdir/deepinfer/deep_ep" && chk TILELANG_CACHE_DIR "$cdir/deepinfer/tilelang" && chk DG_JIT_CACHE_DIR "$cdir/deepinfer/deep_gemm" && chk GATE5_EXP_PATH "$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py" && chk PYTHONPATH "$fork:$EXP_ENGRAM/vendor/DeepSelect:$EXP_ENGRAM:$EXP_ENGRAM/examples" || exit 9
      [ -z "$(printenv UB950_EP_CAP_SIGMA 2>/dev/null || true)" ] && [ -z "$(printenv UB950_EP_CAP_MARGIN 2>/dev/null || true)" ] && [ -z "$(printenv DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD 2>/dev/null || true)" ] && [ -z "$(printenv DEEPINFER_PCIE_ENGRAM_DEBUG 2>/dev/null || true)" ] || { echo 'ENV_CHECK_FAIL forbidden env set'; exit 9; }
      ubv=$(compgen -v UB950_EP_ | LC_ALL=C sort | tr '\n' ','); [ "$ubv" = 'UB950_EP_CAP_POLICY,UB950_EP_COMBINE_DIRECT,UB950_EP_FAST,UB950_EP_FAST_TN,UB950_EP_OVERFLOW_WATCH,' ] || { echo "ENV_CHECK_FAIL ub_vars=$ubv"; exit 9; }
      case "$PYTHONPATH" in *"$PROD_DI"*) echo 'ENV_CHECK_FAIL prod_pythonpath'; exit 9;; esac
      for cv in DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR TMPDIR XDG_CACHE_HOME; do val=$(printenv "$cv" 2>/dev/null || true); case "$val" in "$cdir"/*) ;; *) echo "ENV_CHECK_FAIL $cv=$val want_under=$cdir"; exit 9;; esac; case "$val" in *:*|*/.dj*|*/.tilelang*|"$PROD_DI"/*) echo "ENV_CHECK_FAIL bad_$cv=$val"; exit 9;; esac; done
      echo ENV_CHECK_OK label=$label; } > "$arm_dir/env_check.txt" 2>&1 || { cat "$arm_dir/env_check.txt"; exit 9; }
    touch "$arm_dir/env_check_ok.txt"
    cd "$EXP_ENGRAM" || exit 92
    python3 -B -c 'import importlib.util as u
for n in ("deepinfer","deep_select","deep_ep","_config","_launch"):
 s=u.find_spec(n); print("%s=%s" % (n, s.origin if s else ""))' > "$arm_dir/import_origins.txt" 2>&1 || { cat "$arm_dir/import_origins.txt"; exit 93; }
    grep -Fxq "deepinfer=$EXP_ENGRAM/deepinfer/__init__.py" "$arm_dir/import_origins.txt" || { echo ENV_CHECK_FAIL deepinfer_origin; exit 93; }
    grep -Fxq "deep_ep=$fork/deep_ep/__init__.py" "$arm_dir/import_origins.txt" || { echo ENV_CHECK_FAIL deep_ep_origin; exit 93; }
    grep -Fxq "_config=$EXP_ENGRAM/examples/_config.py" "$arm_dir/import_origins.txt" || { echo ENV_CHECK_FAIL config_origin; exit 93; }
    EXTRA_ARGS=(); if [ "$arm_arg" = direct ]; then EXTRA_ARGS+=(--expect-direct-sha256 "$EXPECT_FORK_B_DIRECT" --expect-layout-sha256 "$EXPECT_FORK_B_LAYOUT" --expect-scatter-sha256 "$EXPECT_FORK_B_SCATTER"); fi
    timeout --kill-after=30s "$TEST_TIMEOUT" python3 -B -u "$STAGE_RUN/real_model_tn_parity_w1_relative.py" --arm "$arm_arg" --tag "$label" --out-dir "$arm_dir" --Ns "$PARITY_NS" --scenarios "$PARITY_SCENARIOS" --golden-len 65 --prompt-len 8 --top-logprobs 3 --cap-policy tiered --model-name "$MODEL_NAME" --expect-model-name "$MODEL_NAME" --expect-hpp-sha256 "$hpp" --expect-t1-sha256 "$t1" --expect-ub-ep-sha256 "$ubep" --expect-c-so-sha256 "$cso" --expect-fork "$fork" --expect-c1-marker 1 --expect-exp "$EXP_ENGRAM" --expect-pcie-engram-sha256 "$EXPECT_ENGRAM_PENG" --expect-gate5-sha256 "$EXPECT_GATE5" --expect-deepinfer-c-so-sha256 "$EXPECT_DI_C_SO" --prod-di "$PROD_DI" --expect-combine-direct "$direct_flag" "${EXTRA_ARGS[@]}"
  ) > "$arm_dir/${label}.log" 2>&1
  rc=$?
  echo "ARM_RC label=$label rc=$rc $(date -Iseconds)"
  grep -aE 'PARITY_RANK |PARITY_JSON|PARITY_FAIL|Traceback|AssertionError|ENV_CHECK_FAIL|ENV_FAIL' "$arm_dir/${label}.log" | tail -12 || true
  local ok=1; [ "$rc" = 0 ] || ok=0; [ -f "$arm_dir/env_check_ok.txt" ] || ok=0; for r in 0 1 2 3 4 5 6 7; do [ -f "$arm_dir/${label}_rank${r}.json" ] || ok=0; done; grep -q "PARITY_JSON tag=$label " "$arm_dir/${label}.log" || ok=0; grep -q 'PARITY_FAIL' "$arm_dir/${label}.log" && ok=0; [ "$(grep -ac '^PARITY_RANK ' "$arm_dir/${label}.log" || true)" -ge 32 ] || ok=0
  [ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || ok=0
  check_cache_kernels "$label" "$tag" || ok=0
  snap_dj > "$OUT/prod_dj_${label}_after.txt"; snap_djt > "$OUT/prod_djt_${label}_after.txt"; snap_tl > "$OUT/prod_tl_${label}_after.txt"; local pnew prm ptnew ptlnew; pnew=$(LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_${label}_after.txt" | wc -l | tr -d ' '); prm=$(LC_ALL=C comm -23 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_${label}_after.txt" | wc -l | tr -d ' '); ptnew=$(LC_ALL=C comm -13 "$OUT/prod_djt_before.txt" "$OUT/prod_djt_${label}_after.txt" | wc -l | tr -d ' '); ptlnew=$(LC_ALL=C comm -13 "$OUT/prod_tl_before.txt" "$OUT/prod_tl_${label}_after.txt" | wc -l | tr -d ' '); echo "PROD_CACHE_ARM label=$label prod_dj_new_total=$pnew prod_dj_removed=$prm prod_djt_new=$ptnew prod_tl_new=$ptlnew"; [ "$pnew" = 0 ] && [ "$prm" = 0 ] && [ "$ptnew" = 0 ] && [ "$ptlnew" = 0 ] || ok=0
  if pgrep -af 'real_model_tn_parity_w1_relative\.py' > "$arm_dir/stray_after.txt" 2>&1; then ok=0; fi
  if [ "$ok" = 1 ]; then echo "ARM_VERDICT label=$label verdict=PASS rc=0 arm=$arm_arg direct=$direct_flag" | tee -a "$OUT/verdicts.txt"; else echo "ARM_VERDICT label=$label verdict=FAIL rc=$rc arm=$arm_arg direct=$direct_flag" | tee -a "$OUT/verdicts.txt"; return 1; fi
}

if ! prepare_warm_seed; then echo "FATAL_WARM_SEED $(date -Iseconds)"; exit 3; fi
RC_A1=99; RC_B1=99; RC_B2=99; RC_A2=99
run_arm A1 old "$FORK_A" 0 "$PORT_A1" A; RC_A1=$?
if [ "$RC_A1" = 0 ]; then run_arm B1 direct "$FORK_B" 1 "$PORT_B1" B; RC_B1=$?; else echo ABORT_ON_ARM_FAIL label=A1; fi
if [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ]; then run_arm B2 direct "$FORK_B" 1 "$PORT_B2" B; RC_B2=$?; else echo ABORT_ON_ARM_FAIL label=B2; fi
if [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ] && [ "$RC_B2" = 0 ]; then run_arm A2 old "$FORK_A" 0 "$PORT_A2" A; RC_A2=$?; else echo ABORT_ON_ARM_FAIL label=A2; fi
echo "ARMS_DONE $(date -Iseconds) rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2"
(cd "$STAGE_RUN" && sha256sum -c "$OUT/stage_manifest.sha256") || fatal stage_manifest_mismatch_before_compare

FG_DIR=$OUT/p1b_vs_visfix2; mkdir -p "$FG_DIR"
for label in A1 B1 B2 A2; do for r in 0 1 2 3 4 5 6 7; do cp "$OUT/$label/${label}_rank${r}.json" "$FG_DIR/${label}_rank${r}.json" 2>/dev/null || true; done; done
python3 -u "$STAGE_RUN/compare_relative_parity_w1.py" --dir "$FG_DIR" --mode p1b_vs_visfix2_direct --cap-policy tiered --ns "$PARITY_NS" --scenarios "$PARITY_SCENARIOS" --expect-ranks 8 --strict-max 0.02 --strict-mean 0.005 --top1-drop-pp 1.0 --golden-len 65 --expect-model "$MODEL_NAME" --expect-a-fork "$FORK_A" --expect-b-fork "$FORK_B" --expect-a-hpp-sha "$EXPECT_FORK_A_TN" --expect-b-hpp-sha "$EXPECT_FORK_B_TN" --expect-a-t1-sha "$EXPECT_FORK_A_T1" --expect-b-t1-sha "$EXPECT_FORK_B_T1" --expect-a-ub-ep-sha "$EXPECT_FORK_A_PY" --expect-b-ub-ep-sha "$EXPECT_FORK_B_PY" --expect-a-c-so-sha "$EXPECT_FORK_A_C_SO" --expect-b-c-so-sha "$EXPECT_FORK_B_C_SO" --expect-a-exp "$EXP_ENGRAM" --expect-b-exp "$EXP_ENGRAM" --expect-a-pcie-engram-sha "$EXPECT_ENGRAM_PENG" --expect-b-pcie-engram-sha "$EXPECT_ENGRAM_PENG" --expect-a-gate5-sha "$EXPECT_GATE5" --expect-b-gate5-sha "$EXPECT_GATE5" --expect-a-deepinfer-c-so-sha "$EXPECT_DI_C_SO" --expect-b-deepinfer-c-so-sha "$EXPECT_DI_C_SO" --expect-prod-di "$PROD_DI" --expect-a-c1-marker 1 --expect-b-c1-marker 1 --expect-a-combine-direct 0 --expect-b-combine-direct 1 --expect-a-direct-sha '' --expect-b-direct-sha "$EXPECT_FORK_B_DIRECT" --expect-a-layout-sha '' --expect-b-layout-sha "$EXPECT_FORK_B_LAYOUT" --expect-a-scatter-sha '' --expect-b-scatter-sha "$EXPECT_FORK_B_SCATTER" --out "$FG_DIR/parity_compare.json" > "$FG_DIR/compare.log" 2>&1
cmp_rc=$?
echo "COMPARE_RC rc=$cmp_rc $(date -Iseconds)"; grep -aE 'PARITY_VERDICT|REAL_MODEL_PARITY|PARITY_PAIR|Traceback|Error' "$FG_DIR/compare.log" | tail -30 || true
python3 -u "$STAGE_RUN/relative_gate_w1.py" --compare-json "$FG_DIR/parity_compare.json" --window "$WIN_ID" --ns "$PARITY_NS" --scenarios "$PARITY_SCENARIOS" --expect-mode p1b_vs_visfix2_direct --out-json "$FG_DIR/relative_gate.json" > "$FG_DIR/relative_gate.log" 2>&1; rel_rc=$?
echo "RELATIVE_GATE_RC rc=$rel_rc $(date -Iseconds)"; grep -aE 'PARITY_RELATIVE_GATE' "$FG_DIR/relative_gate.log" | tail -10 || true

restore
post_restore
verify_warm_seed_intact && WARM_INTACT=1 || WARM_INTACT=0; echo "WARM_SEED_INTACT ok=$WARM_INTACT"
CACHE_OK=$((CACHE_OK * WARM_INTACT)); echo "POST_CACHE_OK=$CACHE_OK"
POST_OK=1; [ "$VER_A_POST" = 1 ] && [ "$VER_B_POST" = 1 ] && [ "$SHA_MISMATCH" = 0 ] || POST_OK=0; [ "$RESTORE_OK" = 1 ] || POST_OK=0

if [ "$RESTORE_OK" != 1 ]; then echo "W1_REAL_RELATIVE_PARITY_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed arm_rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 $(date -Iseconds)"; exit 98; fi
if [ "$RC_A1" = 0 ] && [ "$RC_B1" = 0 ] && [ "$RC_B2" = 0 ] && [ "$RC_A2" = 0 ] && [ "$CACHE_OK" = 1 ] && [ "$POST_OK" = 1 ] && [ "$rel_rc" = 0 ] && { [ "$cmp_rc" = 0 ] || [ "$cmp_rc" = 2 ]; }; then
  if [ "$cmp_rc" = 0 ]; then echo "W1_REAL_RELATIVE_PARITY_WINDOW verdict=PASS_STRICT win=$WIN_ID order=A1-B1-B2-A2 arms=0/0/0/0 compare_rc=$cmp_rc relgate=0 cache_ok=1 restore_ok=1 compare=$FG_DIR/parity_compare.json relative_gate=$FG_DIR/relative_gate.json $(date -Iseconds)"; exit 0; fi
  echo "W1_REAL_RELATIVE_PARITY_WINDOW verdict=PASS_RELATIVE_ONLY win=$WIN_ID order=A1-B1-B2-A2 arms=0/0/0/0 compare_rc=$cmp_rc relgate=0 cache_ok=1 restore_ok=1 compare=$FG_DIR/parity_compare.json relative_gate=$FG_DIR/relative_gate.json $(date -Iseconds)"; exit 2
fi
echo "W1_REAL_RELATIVE_PARITY_WINDOW verdict=FAIL win=$WIN_ID arm_rc=$RC_A1/$RC_B1/$RC_B2/$RC_A2 compare_rc=$cmp_rc relgate_rc=$rel_rc cache_ok=$CACHE_OK post_ok=$POST_OK restore_ok=$RESTORE_OK $(date -Iseconds)"; exit 1
