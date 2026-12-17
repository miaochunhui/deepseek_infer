#!/bin/bash
# W1 direct-path real-model 8-rank smoke window package (task: w1-probe-ext-impl; probe-ext copy).
# visfix2 copy: pin/source fork = DeepEP-direct-visfix2 (visfix + write_ext UB/MTE3 fix), new work root w1-model-smoke-probeext-visfix2.
# Single B arm: DeepEP-direct fork + new _C + engram-isolated DeepInfer + UB950_EP_COMBINE_DIRECT=1,
# running the pinned gate5 launcher with an instrumentation probe (w1_smoke_probe.py) injected through
# examples/_config.create_llm.  Covers real DeepseekMoE dispatch -> combine_begin/end, direct dispatch
# sender/expand/back_meta, combine_direct/relay_reduce/final_direct/error_scan, bad_combine/bad_wait,
# T>1 N=2/4/32 and T=1 old path, plus per-read bad_combine before/after/delta and
# bad_route/token_err/relay_err attribution (graph capture skips tensor sync; W1_BADCOMBINE_PROBE=1).
# Host-safe modes: SELFTEST=1, PREFLIGHT_ONLY=1.
# Exit codes: 0 PASS; 1 arm/gate/verify/cache/sha failure (service restored); 2 fatal/setup;
# 3 preflight/stop failure (service restored if stopped); 4 window.lock busy; 98 restore failed.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WIN_ID=${WIN_ID:-$(date +%Y%m%d-%H%M%S)}
ROOT=${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}
W1_SMOKE_WORK_ROOT=${W1_SMOKE_WORK_ROOT:-$ROOT/w1-model-smoke-probeext-visfix2}
OUT_ROOT=${OUT_ROOT:-$W1_SMOKE_WORK_ROOT/out}
OUT=${OUT:-$OUT_ROOT/$WIN_ID}
LOCK=${LOCK:-$ROOT/window.lock}
PROD_DI=${PROD_DI:-/home/mch/dev/DeepInfer}
FORK_B=${FORK_B:-$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2}
MODEL=${MODEL:-/home/mch/dev/models/DeepSeek-V4.1-Flash-1214}
ISO_ROOT=${ISO_ROOT:-$ROOT/p2-engram-impl/isolation}
EXP_ENGRAM=${EXP_ENGRAM:-$ISO_ROOT/DeepInfer-exp-engram}
META_ENGRAM=${META_ENGRAM:-$ISO_ROOT/meta-engram}
ISO_SCRIPTS=${ISO_SCRIPTS:-$ROOT/p2-engram-impl/iso-scripts}
WARM_SEED_SRC=${WARM_SEED_SRC:-$ROOT/engram_abba/engram-20261216-232120/shared-cache/deepinfer}
WARM_SEED_FILES=896
EXPECT_WARM_SEED_MANIFEST=d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf
EXPECT_ENV_EXP_SHA=49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1
EXPECT_VERIFY_SHA=28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139
TEST_TIMEOUT=${TEST_TIMEOUT:-2400}
LOAD_MAX=${LOAD_MAX:-32}
LOAD_WAIT_MAX=${LOAD_WAIT_MAX:-60}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}
SELFTEST=${SELFTEST:-0}
PORT=${PORT:-30481}
SEQS=1,2,4,32
OUT_TOKENS=4
REPEATS=1
MAX_SEQS=32
BATCH=2048
LEN=32768
LONG_TOKENS=200
STRAY_PAT='experiments_pcie_metrics_gate5|w1_model_smoke_launcher|w1_smoke_probe'

# Frozen external pins (current remote read-only sha256; verified in preflight and post-restore).
EXPECT_GATE5=28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe
EXPECT_ENGRAM_PENG=f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858
EXPECT_DI_C_SO=3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697
EXPECT_PROD_PENG=1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261
EXPECT_ENGRAM_CONFIG=acaf6b9f6d6cd8d7dd1dffc3a182f037a895ee0112f7c3115b6c3e5a9f073036
EXPECT_ENGRAM_LAUNCH=d19d14125140385acb62dd1bb4893569f21c99d55eb6e42add0068b713c09486
EXPECT_ENGRAM_MLP=861699c6d807a1d021fa319872e38d8f07186fbb022c0ae44a35108612d29a8a
EXPECT_ENGRAM_GRAPH=9f559e88d60d057d23243852616aa9cd7264a59841d580731bec1f8cb8bd57b0
EXPECT_FORK_B_PY=e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf
EXPECT_FORK_B_TN=d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929
EXPECT_FORK_B_T1=0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766
EXPECT_FORK_B_PROBE=847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b
EXPECT_FORK_B_DIRECT=0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2
EXPECT_FORK_B_LAYOUT=6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b
EXPECT_FORK_B_SCATTER=e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0
EXPECT_FORK_B_C_SO=df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201
# Local package pins (filled after files are finalized; checked in preflight/post).
EXPECT_SMOKE_PROBE=b4202fb9a65a6ada1abdc33eefa00748eaa628f6fd4af63fcea8bc7390e05302
EXPECT_SMOKE_LAUNCHER=fbad4c19f88e555980682ad2ee157cc0635f9bafd80618bd63706a9c3ae32b48
EXPECT_SMOKE_DECIDER=625cada937d0a0d37fe8767da90f88d7e8f467d584091ca5514f40dda66fbf17

FORK_B_PY=$FORK_B/deep_ep/buffers/ub_ep.py
FORK_B_TN=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp
FORK_B_T1=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp
FORK_B_C_SO=$FORK_B/deep_ep/_C.cpython-312-x86_64-linux-gnu.so
FORK_B_PROBE=$FORK_B/csrc/ub_ep_probe.hpp
FORK_B_DIRECT=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp
FORK_B_LAYOUT=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp
FORK_B_SCATTER=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp
ENGRAM_PENG=$EXP_ENGRAM/deepinfer/pcie_engram.py
ENGRAM_GATE5=$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py
ENGRAM_DI_SO=$EXP_ENGRAM/build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so
ENGRAM_CONFIG=$EXP_ENGRAM/examples/_config.py
ENGRAM_LAUNCH=$EXP_ENGRAM/examples/_launch.py
ENGRAM_MLP=$EXP_ENGRAM/deepinfer/model_executor/models/v4_modules/mlp.py
ENGRAM_GRAPH=$EXP_ENGRAM/deepinfer/worker/cuda_graph_runner.py
PROD_PENG=$PROD_DI/deepinfer/pcie_engram.py
ENV_EXP_SH=$ISO_SCRIPTS/env_exp.sh
VERIFY_ISO_PY=$ISO_SCRIPTS/verify_isolation.py
SMOKE_PROBE=$HERE/w1_smoke_probe.py
SMOKE_LAUNCHER=$HERE/w1_model_smoke_launcher.py
SMOKE_DECIDER=$HERE/w1_smoke_decider.py

if [ "$SELFTEST" = 1 ]; then
  if [ -f "$HERE/selftest_w1_model_smoke.py" ]; then
    python3 -B "$HERE/selftest_w1_model_smoke.py"
    exit $?
  fi
  python3 -B "$SMOKE_DECIDER" --selftest
  exit $?
fi

fatal() { echo "FATAL $* $(date -Iseconds)"; exit 2; }

[[ "$WIN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fatal "invalid WIN_ID=$WIN_ID"
test -d "$ROOT" || fatal "missing ROOT=$ROOT"
test -d "$PROD_DI" || fatal "missing PROD_DI=$PROD_DI"
test -d "$FORK_B" || fatal "missing FORK_B=$FORK_B"
test -d "$MODEL" || fatal "missing MODEL=$MODEL"
test -d "$ISO_ROOT" || fatal "missing ISO_ROOT=$ISO_ROOT"
test -d "$EXP_ENGRAM" || fatal "missing EXP_ENGRAM=$EXP_ENGRAM"
test -d "$META_ENGRAM" || fatal "missing META_ENGRAM=$META_ENGRAM"
test -f "$ENV_EXP_SH" || fatal "missing $ENV_EXP_SH"
test -f "$VERIFY_ISO_PY" || fatal "missing $VERIFY_ISO_PY"
test -d "$WARM_SEED_SRC" || fatal "missing WARM_SEED_SRC=$WARM_SEED_SRC"
test -f "$SMOKE_PROBE" || fatal "missing $SMOKE_PROBE"
test -f "$SMOKE_LAUNCHER" || fatal "missing $SMOKE_LAUNCHER"
test -f "$SMOKE_DECIDER" || fatal "missing $SMOKE_DECIDER"
FORK_B=$(readlink -f "$FORK_B")
EXP_ENGRAM=$(readlink -f "$EXP_ENGRAM")
PROD_DI=$(readlink -f "$PROD_DI")
WARM_SEED_SRC=$(readlink -f "$WARM_SEED_SRC")
case "$FORK_B" in "$PROD_DI"/*) fatal "FORK_B under production: $FORK_B" ;; esac
case "$EXP_ENGRAM" in "$PROD_DI"/*) fatal "EXP_ENGRAM under production: $EXP_ENGRAM" ;; esac
case "$WARM_SEED_SRC" in "$PROD_DI"/*|/home/mch/.dj/*|/home/mch/.tilelang/*) fatal "WARM_SEED forbidden: $WARM_SEED_SRC" ;; esac
FORK_B_PY=$FORK_B/deep_ep/buffers/ub_ep.py
FORK_B_TN=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp
FORK_B_T1=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp
FORK_B_C_SO=$FORK_B/deep_ep/_C.cpython-312-x86_64-linux-gnu.so
FORK_B_PROBE=$FORK_B/csrc/ub_ep_probe.hpp
FORK_B_DIRECT=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp
FORK_B_LAYOUT=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp
FORK_B_SCATTER=$FORK_B/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp
ENGRAM_PENG=$EXP_ENGRAM/deepinfer/pcie_engram.py
ENGRAM_GATE5=$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py
ENGRAM_DI_SO=$EXP_ENGRAM/build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so
ENGRAM_CONFIG=$EXP_ENGRAM/examples/_config.py
ENGRAM_LAUNCH=$EXP_ENGRAM/examples/_launch.py
ENGRAM_MLP=$EXP_ENGRAM/deepinfer/model_executor/models/v4_modules/mlp.py
ENGRAM_GRAPH=$EXP_ENGRAM/deepinfer/worker/cuda_graph_runner.py
PROD_PENG=$PROD_DI/deepinfer/pcie_engram.py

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

echo "LOCK_OK $(date -Iseconds) lock=$LOCK"
echo "W1_MODEL_SMOKE_WINDOW_START $(date -Iseconds) win=$WIN_ID nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) out=$OUT"
echo "W1_MODEL_SMOKE_IDENTITY exp=$EXP_ENGRAM fork_b=$FORK_B gate5=$EXPECT_GATE5 engram_peng=$EXPECT_ENGRAM_PENG fork_b_py=$EXPECT_FORK_B_PY fork_b_c_so=$EXPECT_FORK_B_C_SO direct=1 seqs=$SEQS out_tokens=$OUT_TOKENS repeats=$REPEATS"

cat > "$OUT/expected_pins.txt" <<EOF
gate5=$EXPECT_GATE5
engram_peng=$EXPECT_ENGRAM_PENG
engram_di_so=$EXPECT_DI_C_SO
prod_peng=$EXPECT_PROD_PENG
engram_config=$EXPECT_ENGRAM_CONFIG
engram_launch=$EXPECT_ENGRAM_LAUNCH
engram_mlp=$EXPECT_ENGRAM_MLP
engram_graph=$EXPECT_ENGRAM_GRAPH
env_exp_sh=$EXPECT_ENV_EXP_SHA
verify_iso_py=$EXPECT_VERIFY_SHA
warm_seed_manifest=$EXPECT_WARM_SEED_MANIFEST
fork_b_py=$EXPECT_FORK_B_PY
fork_b_tn=$EXPECT_FORK_B_TN
fork_b_t1=$EXPECT_FORK_B_T1
fork_b_probe=$EXPECT_FORK_B_PROBE
fork_b_direct=$EXPECT_FORK_B_DIRECT
fork_b_layout=$EXPECT_FORK_B_LAYOUT
fork_b_scatter=$EXPECT_FORK_B_SCATTER
fork_b_c_so=$EXPECT_FORK_B_C_SO
smoke_probe=$EXPECT_SMOKE_PROBE
smoke_launcher=$EXPECT_SMOKE_LAUNCHER
smoke_decider=$EXPECT_SMOKE_DECIDER
EOF
cat > "$OUT/expected_identity.txt" <<EOF
exp=$EXP_ENGRAM
fork_b=$FORK_B
gate5=$ENGRAM_GATE5
prod=$PROD_DI
model=$MODEL
out=$OUT
win_id=$WIN_ID
seqs=$SEQS
out_tokens=$OUT_TOKENS
repeats=$REPEATS
direct_flag=1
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
  if [ "$got" != "$want" ]; then pre_fail "sha_${label} got=${got:-EMPTY} want=$want file=$file"; else echo "SHA_OK $label $got"; fi
}
run_verify() {
  local label=$1 out_log=$2 rc
  python3 "$VERIFY_ISO_PY" --exp-root "$ISO_ROOT" --exp-label engram --exp "$EXP_ENGRAM" --prod "$PROD_DI" --fork "$FORK_B" --env-script "$ENV_EXP_SH" --meta "$META_ENGRAM" --gate5-sha "$EXPECT_GATE5" --check-service --require-service-active --check-caches > "$out_log" 2>&1
  rc=$?
  echo "VERIFY_ISOLATION label=$label fork=$FORK_B rc=$rc log=$out_log"
  tail -3 "$out_log" || true
  return $rc
}

PIN_SPECS=(
  "gate5|$ENGRAM_GATE5|$EXPECT_GATE5"
  "engram_peng|$ENGRAM_PENG|$EXPECT_ENGRAM_PENG"
  "engram_di_so|$ENGRAM_DI_SO|$EXPECT_DI_C_SO"
  "prod_peng|$PROD_PENG|$EXPECT_PROD_PENG"
  "engram_config|$ENGRAM_CONFIG|$EXPECT_ENGRAM_CONFIG"
  "engram_launch|$ENGRAM_LAUNCH|$EXPECT_ENGRAM_LAUNCH"
  "engram_mlp|$ENGRAM_MLP|$EXPECT_ENGRAM_MLP"
  "engram_graph|$ENGRAM_GRAPH|$EXPECT_ENGRAM_GRAPH"
  "env_exp_sh|$ENV_EXP_SH|$EXPECT_ENV_EXP_SHA"
  "verify_iso_py|$VERIFY_ISO_PY|$EXPECT_VERIFY_SHA"
  "fork_b_py|$FORK_B_PY|$EXPECT_FORK_B_PY"
  "fork_b_tn|$FORK_B_TN|$EXPECT_FORK_B_TN"
  "fork_b_t1|$FORK_B_T1|$EXPECT_FORK_B_T1"
  "fork_b_probe|$FORK_B_PROBE|$EXPECT_FORK_B_PROBE"
  "fork_b_direct|$FORK_B_DIRECT|$EXPECT_FORK_B_DIRECT"
  "fork_b_layout|$FORK_B_LAYOUT|$EXPECT_FORK_B_LAYOUT"
  "fork_b_scatter|$FORK_B_SCATTER|$EXPECT_FORK_B_SCATTER"
  "fork_b_c_so|$FORK_B_C_SO|$EXPECT_FORK_B_C_SO"
  "smoke_probe|$SMOKE_PROBE|$EXPECT_SMOKE_PROBE"
  "smoke_launcher|$SMOKE_LAUNCHER|$EXPECT_SMOKE_LAUNCHER"
  "smoke_decider|$SMOKE_DECIDER|$EXPECT_SMOKE_DECIDER"
)

_so_count_b=$(find "$FORK_B/deep_ep" -maxdepth 1 -name '_C*.so' 2>/dev/null | wc -l | tr -d ' ')
[ "$_so_count_b" = 1 ] || pre_fail "fork_b_c_so_count=$_so_count_b"
for spec in "${PIN_SPECS[@]}"; do
  IFS='|' read -r label file want <<< "$spec"
  sha_check "$label" "$file" "$want"
done

[ "$(systemctl is-active ub950-api.service 2>/dev/null || true)" = active ] || pre_fail service_not_active
curl -sk --max-time 5 https://127.0.0.1:9500/healthz 2>/dev/null | grep -q '"engine":"ready"' || pre_fail healthz_not_ready
[ "$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)" = 0 ] || pre_fail nrestarts_nonzero
[ "$(npu-smi info 2>/dev/null | grep -c OK || true)" = 8 ] || pre_fail npu_not_8
df -B1 "$OUT" | awk 'NR==2 {exit !($4 >= 10737418240)}' || pre_fail disk_lt_10GiB

if pgrep -af "$STRAY_PAT" > "$OUT/stray_before.txt" 2>&1; then pre_fail stray_process; cat "$OUT/stray_before.txt"; fi
if command -v ss >/dev/null 2>&1; then
  if ss -ltn 2>/dev/null | grep -Eq ":${PORT}([^0-9]|$)"; then pre_fail "port_busy_$PORT"; fi
fi

if [ -n "$(find "$WARM_SEED_SRC" -type f -print -quit 2>/dev/null)" ]; then
  _sfiles=$(find "$WARM_SEED_SRC" -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "WARM_SEED_PRE src=$WARM_SEED_SRC files=$_sfiles want_files=$WARM_SEED_FILES"
  [ "$_sfiles" = "$WARM_SEED_FILES" ] || pre_fail "warm_seed_files got=$_sfiles want=$WARM_SEED_FILES"
  if ( cd "$WARM_SEED_SRC" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/seed_src_manifest.txt" 2>/dev/null; then
    sha_check warm_seed_manifest "$OUT/seed_src_manifest.txt" "$EXPECT_WARM_SEED_MANIFEST"
  else
    pre_fail warm_seed_manifest_failed
  fi
else
  pre_fail warm_seed_missing
fi

for _i in $(seq 1 $((LOAD_WAIT_MAX / 2))); do
  _l1=$(cut -d' ' -f1 /proc/loadavg)
  if awk -v l="$_l1" -v m="$LOAD_MAX" 'BEGIN{exit !(l <= m)}'; then break; fi
  sleep 2
done
_l1=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$_l1" -v m="$LOAD_MAX" 'BEGIN{exit !(l <= m)}' || pre_fail "load1_gt_${LOAD_MAX} load=$_l1"
awk -v l="$_l1" 'BEGIN{exit !(l <= 16)}' || echo "LOAD_WARN load1=$_l1 recommended_max=16"

run_verify pre "$OUT/verify_pre.log"; V_PRE=$?
VER_PRE=$([ "$V_PRE" = 0 ] && echo 1 || echo 0)
echo "ISOLATION_VERIFY_PRE ok=$VER_PRE"
[ "$VER_PRE" = 1 ] || pre_fail isolate_verify_pre_failed

if [ "$PRE_OK" != 1 ]; then echo "PREFLIGHT_FAIL $(date -Iseconds)"; exit 3; fi
echo "PREFLIGHT_OK $(date -Iseconds)"
if [ "$PREFLIGHT_ONLY" = 1 ]; then echo "PREFLIGHT_ONLY verdict=PASS win=$WIN_ID $(date -Iseconds)"; exit 0; fi

RESTORED=0
SERVICE_STOPPED=0
RESTORE_OK=0
POSTCHECKED=0
CACHE_POST_OK=0
CACHE_OK=0
VER_POST=0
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
  if pgrep -af "$STRAY_PAT" > "$OUT/residual_at_restore.txt" 2>&1; then
    echo "RESIDUAL_AT_RESTORE count=$(wc -l < "$OUT/residual_at_restore.txt" | tr -d ' ')"
    cat "$OUT/residual_at_restore.txt"
    pkill -TERM -f "$STRAY_PAT" 2>/dev/null || true
    for _r in $(seq 1 10); do pgrep -f "$STRAY_PAT" >/dev/null 2>&1 || break; sleep 1; done
    pkill -KILL -f "$STRAY_PAT" 2>/dev/null || true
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
  run_verify post "$OUT/verify_post.log"; V_POST=$?
  VER_POST=$([ "$V_POST" = 0 ] && echo 1 || echo 0)
  echo "ISOLATION_VERIFY ok=$VER_POST"
  if pgrep -af "$STRAY_PAT" > "$OUT/stray_after.txt" 2>&1; then
    STRAY_AFTER=$(wc -l < "$OUT/stray_after.txt" | tr -d ' ')
  else
    STRAY_AFTER=0
  fi
  echo "STRAY_AFTER count=$STRAY_AFTER"
  local mismatches=0 spec label file want got
  for spec in "${PIN_SPECS[@]}"; do
    IFS='|' read -r label file want <<< "$spec"
    got=$(sha256sum "$file" 2>/dev/null | awk '{print $1}')
    if [ "$got" != "$want" ]; then echo "POST_SHA_MISMATCH label=$label got=${got:-EMPTY} want=$want"; mismatches=$((mismatches + 1)); fi
  done
  got=$(sha256sum "$OUT/warm-seed.sha256" 2>/dev/null | awk '{print $1}')
  if [ "$got" != "$EXPECT_WARM_SEED_MANIFEST" ]; then echo "POST_SHA_MISMATCH label=warm_seed_manifest got=${got:-EMPTY}"; mismatches=$((mismatches + 1)); fi
  echo "POST_RESTORE_SHA_OK labels=$((${#PIN_SPECS[@]} + 1)) mismatches=$mismatches"
  POST_SHA_MISMATCHES=$mismatches
  CACHE_POST_OK=1
  [ "$PROD_DJ_NEW" = 0 ] && [ "$PROD_DJ_RM" = 0 ] && [ "$PROD_DJT_NEW" = 0 ] && [ "$PROD_DJT_RM" = 0 ] && [ "$PROD_TL_NEW" = 0 ] && [ "$PROD_TL_RM" = 0 ] && [ "$PROD_DJ_TN_NEW" = 0 ] || CACHE_POST_OK=0
  [ "$STRAY_AFTER" = 0 ] || CACHE_POST_OK=0
  [ "$mismatches" = 0 ] || CACHE_POST_OK=0
  [ "$VER_POST" = 1 ] || CACHE_POST_OK=0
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
  cp -a "$WARM_SEED_SRC/." "$OUT/warm-seed/" || return 1
  local n kb msha
  n=$(find "$OUT/warm-seed" -type f 2>/dev/null | wc -l | tr -d ' ')
  [ "$n" = "$WARM_SEED_FILES" ] || return 1
  ( cd "$OUT/warm-seed" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/warm-seed.sha256" || return 1
  msha=$(sha256sum "$OUT/warm-seed.sha256" | awk '{print $1}')
  [ "$msha" = "$EXPECT_WARM_SEED_MANIFEST" ] || return 1
  chmod -R a-w "$OUT/warm-seed" 2>/dev/null || true
  kb=$(du -sk "$OUT/warm-seed" 2>/dev/null | awk '{print $1}')
  echo "WARM_SEED src=$WARM_SEED_SRC files=$n kb=${kb:-0}"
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
  local label=B arm_dir="$OUT/B" cdir="$OUT/B/cache"
  local direct_flag=1
  local rc=1 c_before=0 eff_lines=0 eff_roots="" nroots=0 eff_ok=0
  local cap_all=0 cap_pass=0 cap_fail=0 met_pass=0 met_fail=0
  local c_after=0 pnew=0 ptnew=0 ptlnew=0 jrc=0 jline="" jverdict=FAIL jerrors=0 arm_ok=1
  mkdir -p "$arm_dir" || return 1
  if ! prepare_arm_cache "$label"; then
    echo "ARM_VERDICT label=$label verdict=FAIL rc=99 cap_pass=0/0 cap_fail=0 metrics_fail=0 eff_cache_ok=0 prod_dj_new_total=-1" | tee -a "$OUT/verdicts.txt"
    return 1
  fi
  mkdir -p "$arm_dir/probe"
  c_before=$(find "$cdir/deepinfer" -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "=== ${label}_SMOKE $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) exp=$EXP_ENGRAM fork=$FORK_B seqs=$SEQS out_tokens=$OUT_TOKENS repeats=$REPEATS"
  (
    export EXP_ROOT="$ISO_ROOT" EXP_LABEL="$label" EXP="$EXP_ENGRAM" FORK="$FORK_B" OUT="$ISO_ROOT/out-guard-$WIN_ID-$label" EXP_SHAPE_GUARD=0 ENV_EXP_NO_MKDIR=1
    unset DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
    if ! source "$ISO_SCRIPTS/env_exp.sh"; then echo "ENV_SOURCE_FAIL exp=$EXP_ENGRAM" > "$arm_dir/env_check.txt"; exit 9; fi
    unset DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK 2>/dev/null || true
    export DEEPINFER_DP_GRAPH_CONSENSUS="${DEEPINFER_DP_GRAPH_CONSENSUS:-auto}"
    export DEEPINFER_JIT_CACHE_DIR="$cdir/deepinfer"
    export TILELANG_CACHE_DIR="$cdir/deepinfer/tilelang"
    export DG_JIT_CACHE_DIR="$cdir/deepinfer/deep_gemm"
    export EP_JIT_CACHE_DIR="$cdir/deepinfer/deep_ep"
    export DEEPINFER_TORCH_PROFILER_DIR="$cdir/prof"
    export TMPDIR="$cdir/tmp"
    export XDG_CACHE_HOME="$cdir/xdg"
    export UB950_EP_COMBINE_DIRECT="$direct_flag"
    export MASTER_PORT="$PORT"
    export GATE5_EXP_PATH="$ENGRAM_GATE5"
    export W1_SMOKE_EXP="$EXP_ENGRAM"
    export W1_SMOKE_EP="8"
    export W1_SMOKE_PROBE_DIR="$arm_dir/probe"
    export W1_SMOKE_TASKDIR="$HERE"
    export W1_BADCOMBINE_PROBE="${W1_BADCOMBINE_PROBE:-1}"
    export W1_PROBE_RING_MAX="${W1_PROBE_RING_MAX:-256}"
    {
      echo "label=$label exp=$EXP_ENGRAM fork=$FORK_B"
      for _v in PYTHONPATH UB950_UB_FORK DEEPINFER_PCIE_FALLBACK DEEPINFER_PCIE_ENGRAM DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK DEEPINFER_PCIE_EP DEEPINFER_PCIE_EP_STATIC DEEPINFER_UB_EP DEEPINFER_ENFORCE_EAGER DEEPINFER_DISABLE_SYNC_GUARD DEEPINFER_USE_NEXTN_DECODE DEEPINFER_INDEX_ATTN_MEMORY_LIMIT DEEPINFER_ZERO_OVERHEAD_SCHEDULING DEEPINFER_PREFILL_ATTEMPT_INTERVAL DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL DEEPINFER_LOGGING_INTERVAL_STEP DEEPINFER_DP_GRAPH_CONSENSUS DEEPINFER_CAP_GATE_REQUIRE_FAST_TN DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG DEEPINFER_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR UB950_EP_CAP_POLICY UB950_EP_FAST UB950_EP_FAST_TN UB950_EP_OVERFLOW_WATCH UB950_EP_COMBINE_DIRECT UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN JIT_CACHE_DIR DJ_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR TMPDIR XDG_CACHE_HOME HOME WORLD_SIZE RANK MASTER_ADDR MASTER_PORT ASCEND_GLOBAL_LOG_LEVEL ASCEND_RT_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE EXP_ROOT EXP_LABEL EXP FORK OUT GATE5_EXP_PATH W1_SMOKE_EXP W1_SMOKE_EP W1_SMOKE_PROBE_DIR W1_SMOKE_TASKDIR W1_BADCOMBINE_PROBE W1_PROBE_RING_MAX; do
        if _val=$(printenv "$_v"); then echo "$_v=$_val"; else echo "$_v=<unset>"; fi
      done
    } > "$arm_dir/env.txt"
    check_env() {
      local ok=1 cur key want unset_var cvar val orig exp_real fork_real want_exp_real want_fork_real ub_vars kv
      exp_real=$(readlink -f "$EXP_ENGRAM")
      fork_real=$(readlink -f "$FORK_B")
      want_exp_real="$exp_real"
      want_fork_real="$fork_real"
      [ "$exp_real" = "$want_exp_real" ] || { echo "ENV_CHECK_FAIL exp_real=$exp_real"; ok=0; }
      [ "$fork_real" = "$want_fork_real" ] || { echo "ENV_CHECK_FAIL fork_real=$fork_real"; ok=0; }
      case "${PYTHONPATH:-}" in
        "$FORK_B:$EXP_ENGRAM/vendor/DeepSelect:$EXP_ENGRAM"|"$FORK_B:$EXP_ENGRAM/vendor/DeepSelect:$EXP_ENGRAM:"*) ;;
        *) echo "ENV_CHECK_FAIL pythonpath=${PYTHONPATH:-}"; ok=0 ;;
      esac
      case "${PYTHONPATH:-}" in *"$PROD_DI"*) echo "ENV_CHECK_FAIL pythonpath_prod=${PYTHONPATH:-}"; ok=0 ;; esac
      [ "${UB950_UB_FORK:-}" = "$FORK_B" ] || { echo "ENV_CHECK_FAIL ub950_ub_fork=${UB950_UB_FORK:-}"; ok=0; }
      for kv in DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1 DEEPINFER_PCIE_EP=0 DEEPINFER_PCIE_EP_STATIC=0 DEEPINFER_UB_EP=1 DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_DISABLE_SYNC_GUARD=1 DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1 DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1 DEEPINFER_LOGGING_INTERVAL_STEP=1000000 UB950_EP_CAP_POLICY=tiered UB950_EP_FAST=1 UB950_EP_FAST_TN=1 UB950_EP_OVERFLOW_WATCH=1 ASCEND_GLOBAL_LOG_LEVEL=2 HOME=/home/mch WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 PYTHONDONTWRITEBYTECODE=1 DEEPINFER_DP_GRAPH_CONSENSUS=auto ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; do
        key=${kv%%=*}; want=${kv#*=}; cur=$(printenv "$key" 2>/dev/null || true)
        [ "$cur" = "$want" ] || { echo "ENV_CHECK_FAIL $key=$cur want=$want"; ok=0; }
      done
      for unset_var in DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD DEEPINFER_PCIE_ENGRAM_DEBUG DEEPINFER_PCIE_ENGRAM_ZERO_HOOK UB950_EP_CAP_SIGMA UB950_EP_CAP_MARGIN DEEPINFER_CAP_GATE_REQUIRE_FAST_TN DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG JIT_CACHE_DIR DJ_JIT_CACHE_DIR; do
        cur=$(printenv "$unset_var" 2>/dev/null || true)
        [ -z "$cur" ] || { echo "ENV_CHECK_FAIL $unset_var=$cur want=unset"; ok=0; }
      done
      cur=$(printenv UB950_EP_COMBINE_DIRECT 2>/dev/null || true)
      [ "$cur" = "$direct_flag" ] || { echo "ENV_CHECK_FAIL UB950_EP_COMBINE_DIRECT=$cur want=$direct_flag"; ok=0; }
      cur=$(printenv W1_BADCOMBINE_PROBE 2>/dev/null || true)
      [ "$cur" = "1" ] || { echo "ENV_CHECK_FAIL W1_BADCOMBINE_PROBE=$cur want=1"; ok=0; }
      ub_vars=$(compgen -v UB950_EP_ | LC_ALL=C sort | tr '\n' ',')
      [ "$ub_vars" = "UB950_EP_CAP_POLICY,UB950_EP_COMBINE_DIRECT,UB950_EP_FAST,UB950_EP_FAST_TN,UB950_EP_OVERFLOW_WATCH," ] || { echo "ENV_CHECK_FAIL ub950_ep_vars=$ub_vars"; ok=0; }
      for cvar in DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR DEEPINFER_TORCH_PROFILER_DIR TMPDIR XDG_CACHE_HOME; do
        val=$(printenv "$cvar" 2>/dev/null || true)
        case "$val" in "$cdir"/*) ;; *) echo "ENV_CHECK_FAIL $cvar=$val want_under=$cdir"; ok=0 ;; esac
        case "$val" in *:*|*"/.dj"*|*"/.tilelang"*|*"$PROD_DI"*) echo "ENV_CHECK_FAIL ${cvar}_bad=$val"; ok=0 ;; esac
      done
      [ "$(printenv DEEPINFER_JIT_CACHE_DIR 2>/dev/null || true)" = "$cdir/deepinfer" ] || { echo "ENV_CHECK_FAIL jit_dir_exact"; ok=0; }
      [ "$(printenv EP_JIT_CACHE_DIR 2>/dev/null || true)" = "$cdir/deepinfer/deep_ep" ] || { echo "ENV_CHECK_FAIL ep_jit_dir_exact"; ok=0; }
      orig=$(cd "$EXP_ENGRAM" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deepinfer"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$exp_real/deepinfer/__init__.py" ] || { echo "ENV_CHECK_FAIL deepinfer_origin=$orig"; ok=0; }
      orig=$(cd "$EXP_ENGRAM" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deep_select"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$exp_real/vendor/DeepSelect/deep_select/__init__.py" ] || { echo "ENV_CHECK_FAIL deep_select_origin=$orig"; ok=0; }
      orig=$(cd "$EXP_ENGRAM" && python3 -B -c 'import importlib.util as u; s=u.find_spec("deep_ep"); print(s.origin if s else "MISSING")' 2>/dev/null)
      [ "$orig" = "$fork_real/deep_ep/__init__.py" ] || { echo "ENV_CHECK_FAIL deep_ep_origin=$orig"; ok=0; }
      return $((1 - ok))
    }
    if ! check_env > "$arm_dir/env_check.txt" 2>&1; then
      echo "ENV_CHECK_FAIL label=$label" >> "$arm_dir/env_check.txt"
      exit 9
    fi
    echo "ENV_CHECK_OK label=$label exp=$EXP_ENGRAM fork=$FORK_B" >> "$arm_dir/env_check.txt"
    echo "ENV_CHECK_OK label=$label exp=$EXP_ENGRAM fork=$FORK_B" > "$arm_dir/env_check_ok.txt"
    cd "$EXP_ENGRAM" || exit 9
    timeout --kill-after=30s "$TEST_TIMEOUT" env MASTER_PORT="$PORT" python3 -u "$SMOKE_LAUNCHER"       --model_name "$MODEL" --ep 8 --batch "$BATCH" --len "$LEN" --eplb 0 --out_tokens "$OUT_TOKENS" --repeats "$REPEATS"       --seqs "$SEQS" --max-seqs "$MAX_SEQS" --long_tokens "$LONG_TOKENS"       --mode-label "w1_model_smoke_B_${WIN_ID}" --out_json "$arm_dir/perf.json"
  ) > "$arm_dir/perf.log" 2>&1
  rc=$?
  echo "$rc" > "$arm_dir/rc.txt"
  echo "PERF_RC label=$label rc=$rc $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  grep -E '^(PYTHONPATH|UB950_UB_FORK|UB950_EP_COMBINE_DIRECT|DEEPINFER_JIT_CACHE_DIR|DEEPINFER_PCIE_ENGRAM|DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE|DEEPINFER_DP_GRAPH_CONSENSUS)=' "$arm_dir/env.txt" 2>/dev/null | sed "s/^/ARM_ENV label=$label /"
  if [ -s "$arm_dir/env_check.txt" ]; then sed "s/^/ARM_ENVCHECK label=$label /" "$arm_dir/env_check.txt"; fi
  eff_lines=$(grep -ac 'jit_cache_root=' "$arm_dir/perf.log" 2>/dev/null || true)
  eff_roots=$(grep -a 'jit_cache_root=' "$arm_dir/perf.log" 2>/dev/null | sed -E "s/.*jit_cache_root='([^']*)'.*/\1/" | sort -u)
  nroots=$(printf '%s\n' "$eff_roots" | grep -c . || true)
  eff_ok=1
  if [ "${eff_lines:-0}" -lt 1 ] || [ "$nroots" != 1 ] || [ "$eff_roots" != "$cdir/deepinfer" ]; then eff_ok=0; fi
  echo "ARM_EFFECTIVE_CACHE label=$label ok=$eff_ok root=$cdir/deepinfer lines=${eff_lines:-0} distinct=$nroots"
  c_after=$(find "$cdir/deepinfer" -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "ARM_CACHE_NEW label=$label before=$c_before after=$c_after delta=$((c_after - c_before))"
  cap_all=$(grep -ac '^CAP_GATE_FINAL rank=' "$arm_dir/perf.log" 2>/dev/null || true)
  cap_pass=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=PASS' "$arm_dir/perf.log" 2>/dev/null || true)
  cap_fail=$(grep -ac '^CAP_GATE_FINAL rank=.*verdict=FAIL' "$arm_dir/perf.log" 2>/dev/null || true)
  met_pass=$(grep -ac '^METRICS_RESULT verdict=PASS' "$arm_dir/perf.log" 2>/dev/null || true)
  met_fail=$(grep -ac '^METRICS_RESULT verdict=FAIL' "$arm_dir/perf.log" 2>/dev/null || true)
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
  python3 -B "$SMOKE_DECIDER" --check-arm "$label" --window-dir "$OUT" --out-json "$arm_dir/arm_check.json" > "$arm_dir/json_check.txt" 2>&1
  jrc=$?
  jline=$(tail -1 "$arm_dir/json_check.txt" 2>/dev/null || true)
  jverdict=$(printf '%s\n' "$jline" | sed -n 's/.*verdict=\([A-Z]*\).*/\1/p')
  jerrors=$(printf '%s\n' "$jline" | sed -n 's/.*errors=\([0-9]*\).*/\1/p')
  [ -n "$jverdict" ] || jverdict=FAIL
  [ -n "$jerrors" ] || jerrors=$(grep -ac '^W1_MODEL_SMOKE_ERROR' "$arm_dir/json_check.txt" 2>/dev/null || true)
  if [ "$jrc" != 0 ]; then jverdict=FAIL; fi
  echo "ARM_JSON_CHECK label=$label verdict=$jverdict errors=$jerrors"
  arm_ok=1
  [ "$rc" = 0 ] || arm_ok=0
  [ "$cap_all" = 8 ] && [ "$cap_pass" = 8 ] && [ "$cap_fail" = 0 ] && [ "$met_pass" = 8 ] && [ "$met_fail" = 0 ] || arm_ok=0
  [ "$eff_ok" = 1 ] || arm_ok=0
  [ -f "$arm_dir/env_check_ok.txt" ] || arm_ok=0
  [ -f "$arm_dir/perf.json" ] || arm_ok=0
  [ "$pnew" = 0 ] && [ "$ptnew" = 0 ] && [ "$ptlnew" = 0 ] || arm_ok=0
  [ "$jrc" = 0 ] && [ "$jverdict" = PASS ] || arm_ok=0
  if [ "$arm_ok" = 1 ]; then
    echo "ARM_VERDICT label=$label verdict=PASS rc=0 cap_pass=8/8" | tee -a "$OUT/verdicts.txt"
    echo "=== ${label}_SMOKE_END $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
    return 0
  fi
  echo "ARM_VERDICT label=$label verdict=FAIL rc=$rc cap_pass=$cap_pass/$cap_all cap_fail=$cap_fail metrics_fail=$met_fail eff_cache_ok=$eff_ok prod_dj_new_total=$pnew" | tee -a "$OUT/verdicts.txt"
  echo "=== ${label}_SMOKE_END $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  return 1
}

if ! prepare_warm_seed; then echo "FATAL_WARM_SEED $(date -Iseconds)"; exit 3; fi

RC_B=99
run_arm; RC_B=$?
echo "W1_MODEL_SMOKE_ARMS_DONE $(date -Iseconds) rc=$RC_B"

restore
post_restore_checks
if verify_warm_seed_intact; then WARM_INTACT=1; else WARM_INTACT=0; fi
echo "WARM_SEED_INTACT ok=$WARM_INTACT"
CACHE_OK=$CACHE_POST_OK
[ "$WARM_INTACT" = 1 ] || CACHE_OK=0
echo "W1_MODEL_SMOKE_WINDOW_DONE $(date -Iseconds) arm_rc=$RC_B cache_ok=$CACHE_OK verify=$VER_POST restore_ok=$RESTORE_OK post_cache_ok=$CACHE_POST_OK"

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

( cd "$OUT" && find . -type f ! -name 'window.log' ! -name 'sha256sums.txt' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- ) > "$OUT/sha256sums.txt"
SHA_ENTRIES=$(wc -l < "$OUT/sha256sums.txt" | tr -d ' ')
if ( cd "$OUT" && sha256sum -c --quiet sha256sums.txt ); then SHA_VERIFY=PASS; else SHA_VERIFY=FAIL; fi
echo "SHA256SUMS file=$OUT/sha256sums.txt entries=$SHA_ENTRIES verify=$SHA_VERIFY note=window.log_excluded"

FINAL_PASS=0
if [ "$RC_B" = 0 ] && [ "$CACHE_OK" = 1 ] && [ "$VER_POST" = 1 ] && [ "$RESTORE_OK" = 1 ] && [ "$POST_SHA_MISMATCHES" = 0 ] && [ "$SHA_VERIFY" = PASS ] && [ -f "$OUT/B/arm_check.json" ]; then FINAL_PASS=1; fi
cat > "$OUT/decision.json" <<EOF
{
 "win_id": "$WIN_ID",
 "arm": "B",
 "direct_flag": 1,
 "seqs": "$SEQS",
 "out_tokens": $OUT_TOKENS,
 "repeats": $REPEATS,
 "arm_rc": $RC_B,
 "cache_ok": $CACHE_OK,
 "verify_post": $VER_POST,
 "restore_ok": $RESTORE_OK,
 "post_sha_mismatches": $POST_SHA_MISMATCHES,
 "sha256sums": "$SHA_VERIFY",
 "verdict": "$([ "$FINAL_PASS" = 1 ] && echo PASS || echo FAIL)"
}
EOF
if [ "$RESTORE_OK" != 1 ]; then
  echo "W1_MODEL_SMOKE_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed arm_rc=$RC_B cache_ok=$CACHE_OK verify=$VER_POST restore_ok=0 $(date -Iseconds)"
  exit 98
fi
if [ "$FINAL_PASS" = 1 ]; then
  echo "W1_MODEL_SMOKE_WINDOW verdict=PASS win=$WIN_ID arm=B arm_rc=0 direct=1 seqs=$SEQS out_tokens=$OUT_TOKENS repeats=$REPEATS prod_cache_unchanged=1 verify=1 restore_ok=1 sha256sums=$SHA_VERIFY $(date -Iseconds)"
  exit 0
fi
echo "W1_MODEL_SMOKE_WINDOW verdict=FAIL win=$WIN_ID reason=gate_or_arm_failed arm=B arm_rc=$RC_B cache_ok=$CACHE_OK verify=$VER_POST restore_ok=$RESTORE_OK post_sha_mismatches=$POST_SHA_MISMATCHES sha256sums=$SHA_VERIFY $(date -Iseconds)"
exit 1
