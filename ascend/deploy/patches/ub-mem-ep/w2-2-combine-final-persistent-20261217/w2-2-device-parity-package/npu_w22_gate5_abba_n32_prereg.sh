#!/bin/bash
# TEMPLATE / PRE-REGISTRATION ONLY — W2-2 combine_final persistent N=32 gate5 four-arm ABBA.
# MUST ONLY run after the W2-2 device parity/microbench window printed PASS
# (W22_DEVICE_PARITY_WINDOW verdict=PASS, <=45 us/layer gate + byte parity).
# Pre-registered protocol (frozen before any ABBA data):
#   arms A1(env0) -> B1(env1) -> B2(env1) -> A2(env0); N=32 (8 rank), gate5; 3 repeats/arm;
#   per-arm/per-repeat independent fresh JIT cache seeded from the same pinned warm seed;
#   A_mean=(A1+A2)/2, B_mean=(B1+B2)/2, floor_ms=max(0.5ms, 1.0%*A_mean),
#   driftA=|A1-A2|/min(A1,A2), driftB=|B1-B2|/min(B1,B2), BENEFIT iff all hard gates +
#   driftA<=0.5% + driftB<=0.5% + pair1>0 + pair2>0 + savings_ms>=floor_ms + savings_pct>=1.0%.
# Placeholders to supply when the time comes:
#   DEVICE_PARITY_VERDICT_FILE  file containing the W22_DEVICE_PARITY_WINDOW verdict=PASS line
#   GATE5_CMD                   shell command running one N=32 8-rank gate5 repeat; it reads
#                               W22_ABBA_ARM/W22_ABBA_ENV/W22_ABBA_REPEAT and must write
#                               $W22_ABBA_OUT/repeat-$W22_ABBA_REPEAT.json with keys
#                               decode_step_ms, gate5_pass, cap_pass(0..8), parity_pass, env.
#   WARM_SEED_DIR               pinned warm-seed JIT cache directory copied per repeat
#   RESTORE_CMD                 command to restore service readiness after the window
# This script is intentionally inert unless ALLOW_TEMPLATE_EXEC=1.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}"
WIN_ID="${WIN_ID:-w22abba-$(date +%Y%m%d-%H%M%S)}"
OUT="${OUT:-$ROOT/p2_w2_2_gate5_abba/$WIN_ID}"
LOCK="${LOCK:-$ROOT/window.lock}"
MCH_HOME="${MCH_HOME:-/home/mch}"
export HOME="$MCH_HOME"
PROD_DJ_ROOT="${PROD_DJ_ROOT:-$HOME/.dj}"
DEVICE_PARITY_VERDICT_FILE="${DEVICE_PARITY_VERDICT_FILE:-}"
GATE5_CMD="${GATE5_CMD:-}"
WARM_SEED_DIR="${WARM_SEED_DIR:-}"
RESTORE_CMD="${RESTORE_CMD:-}"
DECIDER="${DECIDER:-$SCRIPT_DIR/gate5_abba_decider.py}"
REPEATS="${REPEATS:-3}"
N_RANKS="${N_RANKS:-8}"
N_TOKENS="${N_TOKENS:-32}"
EXPECT_DRIFT_MAX="0.5"
EXPECT_FLOOR_MS="0.5"
EXPECT_FLOOR_PCT="1.0"

if [ "${ALLOW_TEMPLATE_EXEC:-0}" != 1 ]; then
  echo "W22_GATE5_ABBA_PREREG status=TEMPLATE_ONLY win=$WIN_ID arms=A1:B1:B2:A2 N=$N_TOKENS ranks=$N_RANKS repeats=$REPEATS driftA/B<=0.5% floor=max(0.5ms,1%) gate=device_parity_PASS_required ALLOW_TEMPLATE_EXEC=0 $(date -Iseconds)"
  exit 0
fi

die() { echo "W22_GATE5_ABBA tpl_fail reason=$*"; exit "${2:-1}"; }
sha_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
snap_dj() { find "$PROD_DJ_ROOT/cache" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }

[ "$N_TOKENS" = 32 ] && [ "$N_RANKS" = 8 ] && [ "$REPEATS" = 3 ] || die "prereg_constants_changed want_N32_ranks8_repeats3"
[ -n "$DEVICE_PARITY_VERDICT_FILE" ] && [ -f "$DEVICE_PARITY_VERDICT_FILE" ] || die "missing_DEVICE_PARITY_VERDICT_FILE" 9
if ! grep -qE '^W22_DEVICE_PARITY_WINDOW verdict=PASS ' "$DEVICE_PARITY_VERDICT_FILE"; then
  die "device_parity_not_passed_file=$DEVICE_PARITY_VERDICT_FILE" 9
fi
[ -n "$GATE5_CMD" ] || die "missing_GATE5_CMD" 2
[ -n "$WARM_SEED_DIR" ] && [ -d "$WARM_SEED_DIR" ] || die "missing_WARM_SEED_DIR" 2
RESTORE_CMD="${RESTORE_CMD:-systemctl start ub950-api.service}"
[ -e "$OUT" ] && die "out_exists=$OUT (refusing overwrite)" 2
[ -d "$ROOT" ] || die "root_missing=$ROOT" 2
case "$(readlink -m "$OUT")" in "$(readlink -m "$PROD_DJ_ROOT")"|"$(readlink -m "$PROD_DJ_ROOT")"/*) die "out_under_prod_dj=$OUT" 2;; esac

mkdir -p "$(dirname "$LOCK")" "$(dirname "$OUT")" || die "mkdir_parent_failed" 2
exec 9>"$LOCK" || die "lock_open_failed" 2
if flock -n 9; then echo "LOCK_OK $(date -Iseconds) mode=internal lock=$LOCK"; else echo "WINDOW_BUSY lock=$LOCK $(date -Iseconds)"; exit 4; fi
[ -e "$OUT" ] && die "out_exists=$OUT" 2
mkdir -p "$OUT" || die "mkdir_out_failed" 2
exec > >(tee -a "$OUT/window.log") 2>&1

RESTORE_NEEDED=0; RESTORE_OK=1; FINAL_PRINTED=0
restore() {
  if [ "$RESTORE_NEEDED" != 1 ]; then return 0; fi
  RESTORE_NEEDED=0
  echo "RESTORE_START $(date -Iseconds)"
  eval "$RESTORE_CMD" || true
  local ok=0 active nrestarts npu i b
  for i in $(seq 1 120); do
    b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true)
    if echo "$b" | grep -qE '"engine"[[:space:]]*:[[:space:]]*"ready"'; then ok=1; break; fi
    sleep 2
  done
  active=$(systemctl is-active ub950-api.service 2>/dev/null || true)
  nrestarts=$(systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true)
  npu=$(npu-smi info 2>/dev/null | grep -c OK || true)
  RESTORE_OK=0
  if [ "$ok" = 1 ] && [ "$active" = active ] && [ "$nrestarts" = 0 ] && [ "$npu" = 8 ]; then RESTORE_OK=1; fi
  echo "RESTORE_DONE ok=$ok active=$active nrestarts=$nrestarts npu_ok=$npu restore_ok=$RESTORE_OK $(date -Iseconds)"
}
on_exit() {
  local rc=$?
  trap '' INT TERM; trap - EXIT
  if [ "$RESTORE_NEEDED" = 1 ]; then restore; fi
  if [ "$RESTORE_OK" != 1 ] && [ "$FINAL_PRINTED" != 1 ]; then echo "W22_GATE5_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed rc=$rc $(date -Iseconds)"; FINAL_PRINTED=1; exit 98; fi
  exit "$rc"
}
trap on_exit EXIT; trap 'echo "SIGNAL_RECEIVED INT"; exit 130' INT; trap 'echo "SIGNAL_RECEIVED TERM"; exit 143' TERM

echo "W22_GATE5_ABBA_WINDOW_START $(date -Iseconds) win=$WIN_ID out=$OUT nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "W22_GATE5_PREREG arms=A1:B1:B2:A2 N=$N_TOKENS ranks=$N_RANKS repeats=$REPEATS drift_max=$EXPECT_DRIFT_MAX floor_ms=$EXPECT_FLOOR_MS floor_pct=$EXPECT_FLOOR_PCT device_verdict_file=$DEVICE_PARITY_VERDICT_FILE decider_sha=$(sha_of "$DECIDER")"
snap_dj > "$OUT/prod_dj_before.txt"
RESTORE_NEEDED=1

for arm in A1 B1 B2 A2; do
  case "$arm" in A1|A2) envv=0;; B1|B2) envv=1;; esac
  mkdir -p "$OUT/$arm"
  for r in $(seq 1 "$REPEATS"); do
    cache="$OUT/cache/$arm-r$r"
    mkdir -p "$cache"
    cp -a "$WARM_SEED_DIR/." "$cache/" || die "warm_seed_copy_failed arm=$arm r=$r"
    export EP_JIT_CACHE_DIR="$cache"
    unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR 2>/dev/null || true
    export UB950_EP_COMBINE_DIRECT=1
    export UB950_EP_COMB_FINAL_PERSISTENT="$envv"
    echo "=== ABBA_ARM arm=$arm env=$envv repeat=$r cache=$cache $(date -Iseconds)"
    ( export W22_ABBA_ARM="$arm" W22_ABBA_ENV="$envv" W22_ABBA_REPEAT="$r" W22_ABBA_OUT="$OUT/$arm"; bash -c "$GATE5_CMD" ) > "$OUT/$arm/repeat-$r.log" 2>&1 || die "gate5_cmd_failed arm=$arm repeat=$r see $OUT/$arm/repeat-$r.log" 1
    [ -s "$OUT/$arm/repeat-$r.json" ] || die "repeat_json_missing arm=$arm repeat=$r" 1
  done
  python3 - "$OUT/$arm" "$REPEATS" <<'PY'
import glob, json, os, sys
arm_dir, n = sys.argv[1], int(sys.argv[2])
recs = []
for i in range(1, n + 1):
    with open(os.path.join(arm_dir, 'repeat-%d.json' % i), 'r', encoding='utf-8') as f:
        recs.append(json.load(f))
with open(os.path.join(arm_dir, 'repeats.json'), 'w', encoding='utf-8') as f:
    json.dump(recs, f, indent=2)
print('REPEATS_OK arm=%s n=%d' % (os.path.basename(arm_dir), len(recs)))
PY
done

python3 -u "$DECIDER" --root "$OUT" --out-json "$OUT/gate5_abba_decision.json" > "$OUT/decider.log" 2>&1
DEC_RC=$?
cat "$OUT/decider.log" || true
restore
snap_dj > "$OUT/prod_dj_after.txt"
PROD_NEW=$(LC_ALL=C comm -13 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | wc -l | tr -d ' ')
PROD_REMOVED=$(LC_ALL=C comm -23 "$OUT/prod_dj_before.txt" "$OUT/prod_dj_after.txt" | wc -l | tr -d ' ')
echo "PROD_DJ_SNAPSHOT phase=after new_total=$PROD_NEW removed_total=$PROD_REMOVED $(date -Iseconds)"
if [ "$RESTORE_OK" != 1 ]; then echo "W22_GATE5_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=restore_failed $(date -Iseconds)"; FINAL_PRINTED=1; exit 98; fi
if [ "$DEC_RC" = 0 ] && [ "$PROD_NEW" = 0 ] && [ "$PROD_REMOVED" = 0 ]; then
  DEC_LINE=$(grep -E '^W22_GATE5_ABBA verdict=' "$OUT/decider.log" | tail -1)
  echo "$DEC_LINE"
  echo "W22_GATE5_ABBA_WINDOW verdict=BENEFIT win=$WIN_ID decider_rc=$DEC_RC prod_dj_new_total=$PROD_NEW restore_ok=$RESTORE_OK restore_active=active restore_npu=8 $(date -Iseconds)"
  FINAL_PRINTED=1; exit 0
fi
DEC_LINE=$(grep -E '^W22_GATE5_ABBA verdict=' "$OUT/decider.log" | tail -1 || true)
[ -n "$DEC_LINE" ] && echo "$DEC_LINE"
echo "W22_GATE5_ABBA_WINDOW verdict=FAIL win=$WIN_ID reason=decider_or_cache decider_rc=$DEC_RC prod_dj_new_total=$PROD_NEW prod_dj_removed_total=$PROD_REMOVED restore_ok=$RESTORE_OK $(date -Iseconds)"
FINAL_PRINTED=1; exit 1
