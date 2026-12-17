#!/bin/bash
# W2 error_scan v2 isolated fork + _C.so build (NPU host only; no NPU execution).
# Flow: verify visfix2 base pins -> copy to fresh isolated fork -> apply
# PATCH/w2-error-scan-opt.patch -> verify post-patch pins -> rebuild _C.so with
# --build-lib/--build-temp outside the fork -> install only rebuilt .so into the
# new fork -> emit w2_error_scan_isolated_pins.json.  Never touches base fork,
# shared production deploy, site-packages or prod ~/.dj cache.
# Usage: [BUILD_OUT=...] [FORK_NEW=...] bash build_w2_error_scan_isolated.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/home/mch/dev/bench-noub/perf-curve-20261215}"
BASE_FORK="${BASE_FORK:-$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2}"
FORK_NEW="${FORK_NEW:-$ROOT/p2-w2-error-scan/forks/DeepEP-direct-visfix2-error-scan}"
BUILD_OUT="${BUILD_OUT:-$ROOT/p2-w2-error-scan/build}"
PATCH_FILE="${PATCH_FILE:-$SCRIPT_DIR/PATCH/w2-error-scan-opt.patch}"
ENV_SCRIPT="${ENV_SCRIPT:-/home/mch/dev/deepinfer-env-ub950.sh}"
MCH_HOME="${MCH_HOME:-/home/mch}"
export HOME="$MCH_HOME"
PROD_DJ_ROOT="${PROD_DJ_ROOT:-$HOME/.dj}"
DI="${DI:-/home/mch/dev/DeepInfer}"

BASE_PY="e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf"
BASE_TN="d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929"
BASE_T1="0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766"
BASE_DIRECT="0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2"
BASE_LAYOUT="6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b"
BASE_SCATTER="e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0"
BASE_PROBE="847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b"
BASE_C_SO="df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201"
WANT_PATCH="06902a5fb4537be3bd43b969c888d98dce0e576e8aeef66049e6726a9c5763e4"
WANT_PROBE="a42b80f435c5a8614ee11e380c3b07c1626fbe93f08ffcc3cf754174af77b14d"
WANT_DIRECT="5822cfb572c96df81e8ab315cc66caa321de4ccfcc34256736a0c9e1187b38e2"
WANT_PY="f170747946e28cb0664b2ff155c0b83bedeb06765c5d40f8dfa6ca50757f0d8e"

die() { echo "W2_ERROR_SCAN_ISOLATED_BUILD_FAIL $*" >&2; exit 1; }
sha_of() { sha256sum "$1" | awk '{print $1}'; }
must_sha() { local tag=$1 want=$2 p=$3 got; [ -f "$p" ] || die "missing_$tag path=$p"; got=$(sha_of "$p"); [ "$got" = "$want" ] || die "$tag got=$got want=$want path=$p"; echo "PIN_OK $tag sha=$got"; }
snap_dj() { find "$PROD_DJ_ROOT/cache" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | LC_ALL=C sort; }

BASE_REAL=$(readlink -f "$BASE_FORK" 2>/dev/null || true)
[ -n "$BASE_REAL" ] && [ -d "$BASE_REAL" ] || die "base_fork_missing=$BASE_FORK"
case "$BASE_REAL" in /home/mch/dev/DeepInfer|/home/mch/dev/DeepInfer/*) die "refuse_prod_base=$BASE_REAL";; esac
[ -f "$PATCH_FILE" ] || die "patch_missing=$PATCH_FILE"
must_sha patch "$WANT_PATCH" "$PATCH_FILE"
BASE_REAL=$(readlink -f "$BASE_REAL")
FORK_NEW=$(readlink -m "$FORK_NEW")
BUILD_OUT=$(readlink -m "$BUILD_OUT")
if [ "$FORK_NEW" = "$BASE_REAL" ]; then die "fork_new_eq_base=$FORK_NEW"; fi
if [ -e "$FORK_NEW" ]; then die "fork_new_exists=$FORK_NEW (use a fresh isolated path; refusing overwrite)"; fi
case "$FORK_NEW" in /home/mch/dev/DeepInfer|/home/mch/dev/DeepInfer/*) die "refuse_prod_fork=$FORK_NEW";; esac
case "$BUILD_OUT" in /home/mch/dev/DeepInfer|/home/mch/dev/DeepInfer/*) die "refuse_prod_build=$BUILD_OUT";; esac
case "$FORK_NEW" in *site-packages*) die "refuse_site_packages=$FORK_NEW";; esac
[ -d "$DI" ] || die "di_missing=$DI"
for c in cp find sha256sum python3 readlink sort comm; do command -v "$c" >/dev/null 2>&1 || die "missing_command_$c"; done

echo "=== BASE_PINS $(date -Iseconds) base=$BASE_REAL"
must_sha py "$BASE_PY" "$BASE_REAL/deep_ep/buffers/ub_ep.py"
must_sha tn "$BASE_TN" "$BASE_REAL/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp"
must_sha t1 "$BASE_T1" "$BASE_REAL/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp"
must_sha direct "$BASE_DIRECT" "$BASE_REAL/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp"
must_sha layout "$BASE_LAYOUT" "$BASE_REAL/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp"
must_sha scatter "$BASE_SCATTER" "$BASE_REAL/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp"
must_sha probe_base "$BASE_PROBE" "$BASE_REAL/csrc/ub_ep_probe.hpp"
mapfile -t BASE_C_FILES < <(find "$BASE_REAL/deep_ep" -maxdepth 1 \( -type f -o -type l \) -name '_C*.so' | LC_ALL=C sort)
[ "${#BASE_C_FILES[@]}" -eq 1 ] || die "base_c_so_count=${#BASE_C_FILES[@]}"
BASE_C_REAL=$(readlink -f "${BASE_C_FILES[0]}")
case "$BASE_C_REAL" in "$BASE_REAL"/*) ;; *) die "base_c_so_outside=$BASE_C_REAL";; esac
must_sha c_so_base "$BASE_C_SO" "$BASE_C_REAL"

[ -f "$BASE_REAL/setup.py" ] || die "setup_py_missing=$BASE_REAL/setup.py"
mkdir -p "$BUILD_OUT"
snap_dj > "$BUILD_OUT/dj_before.txt" || true
echo "=== COPY_FORK $(date -Iseconds) src=$BASE_REAL dst=$FORK_NEW"
mkdir -p "$(dirname "$FORK_NEW")"
cp -a "$BASE_REAL" "$FORK_NEW"
echo "FORK_COPIED files=$(find "$FORK_NEW" -type f | wc -l) dst=$FORK_NEW"

echo "=== APPLY_OVERLAY $(date -Iseconds)"
OVERLAY_DIR="$(dirname "$PATCH_FILE")/../overlay"
[ -d "$OVERLAY_DIR" ] || die "overlay_missing=$OVERLAY_DIR"
cp -a "$OVERLAY_DIR/." "$FORK_NEW/" || die "overlay_copy_failed"
must_sha probe_post "$WANT_PROBE" "$FORK_NEW/csrc/ub_ep_probe.hpp"
must_sha direct_post "$WANT_DIRECT" "$FORK_NEW/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp"
must_sha py_post "$WANT_PY" "$FORK_NEW/deep_ep/buffers/ub_ep.py"
must_sha tn_post "$BASE_TN" "$FORK_NEW/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp"
must_sha t1_post "$BASE_T1" "$FORK_NEW/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp"
must_sha layout_post "$BASE_LAYOUT" "$FORK_NEW/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp"
must_sha scatter_post "$BASE_SCATTER" "$FORK_NEW/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp"

echo "=== BUILD_C_ISOLATED $(date -Iseconds)"
if [ -f "$ENV_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SCRIPT" >/dev/null 2>&1 || true
fi
: "${CXX:?CXX must point at the toolchain after sourcing $ENV_SCRIPT}"
: "${ASCEND_HOME_PATH:?ASCEND_HOME_PATH must point at CANN after sourcing $ENV_SCRIPT}"
PY="${PYTHON:-python3}"
C_BUILD="$BUILD_OUT/c-build"
rm -rf "$C_BUILD"
mkdir -p "$C_BUILD/lib" "$C_BUILD/temp" "$C_BUILD/jit-cache"
cp "$BASE_C_REAL" "$BUILD_OUT/_C.baseline.so"
export EP_JIT_CACHE_DIR="$C_BUILD/jit-cache"
unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR TILELANG_CACHE_DIR 2>/dev/null || true
echo "BUILD_HOST=$(hostname) CXX=$CXX ASCEND_HOME_PATH=$ASCEND_HOME_PATH PY=$PY PATCH_SHA=$WANT_PATCH"
( cd "$FORK_NEW" && "$PY" setup.py build_ext --build-lib "$C_BUILD/lib" --build-temp "$C_BUILD/temp" ) > "$BUILD_OUT/build_C.log" 2>&1 || die "build_C_failed see $BUILD_OUT/build_C.log"
mapfile -t BUILT_SO < <(find "$C_BUILD/lib" -name '_C*.so' -type f | LC_ALL=C sort)
[ "${#BUILT_SO[@]}" -eq 1 ] || die "built_c_so_count=${#BUILT_SO[@]}"
NEW_C_SHA=$(sha_of "${BUILT_SO[0]}")
[ "$NEW_C_SHA" != "$BASE_C_SO" ] || die "rebuilt_c_so_sha_unchanged=$NEW_C_SHA (probe patch not compiled?)"
[ "$(basename "${BUILT_SO[0]}")" = "$(basename "$BASE_C_REAL")" ] || die "built_c_so_name_mismatch built=$(basename "${BUILT_SO[0]}") base=$(basename "$BASE_C_REAL")"
cp "${BUILT_SO[0]}" "$FORK_NEW/deep_ep/$(basename "$BASE_C_REAL")"
must_sha c_so_post "$NEW_C_SHA" "$FORK_NEW/deep_ep/$(basename "$BASE_C_REAL")"
if command -v strings >/dev/null 2>&1; then
  if strings "$FORK_NEW/deep_ep/$(basename "$BASE_C_REAL")" | grep -q 'ub_direct_error_scan'; then
    echo "C_SO_SYMBOL_OK old_compile_name=present"
  else
    echo "C_SO_SYMBOL_NOTE error_scan_symbols_are_JIT_header_not_embedded"
  fi
fi

snap_dj > "$BUILD_OUT/dj_after.txt" || true
DJ_NEW=$(LC_ALL=C comm -13 "$BUILD_OUT/dj_before.txt" "$BUILD_OUT/dj_after.txt" | wc -l | tr -d ' ')
DJ_REMOVED=$(LC_ALL=C comm -23 "$BUILD_OUT/dj_before.txt" "$BUILD_OUT/dj_after.txt" | wc -l | tr -d ' ')
[ "$DJ_NEW" = 0 ] || die "prod_cache_changed_during_build new_total=$DJ_NEW"
[ "$DJ_REMOVED" = 0 ] || die "prod_cache_removed_during_build removed_total=$DJ_REMOVED"

PINS_OUT="${PINS_OUT:-$BUILD_OUT/w2_error_scan_isolated_pins.json}"
python3 - "$PINS_OUT" <<PY
import json, os, sys, time
out = sys.argv[1]
pins = {
    'schema': 'w2-error-scan-isolated-build-v1',
    'py_sha256': '$WANT_PY',
    'py_base_sha256': '$BASE_PY',
    'tn_sha256': '$BASE_TN',
    't1_sha256': '$BASE_T1',
    'direct_sha256': '$WANT_DIRECT',
    'direct_base_sha256': '$BASE_DIRECT',
    'layout_sha256': '$BASE_LAYOUT',
    'scatter_sha256': '$BASE_SCATTER',
    'probe_sha256': '$WANT_PROBE',
    'probe_base_sha256': '$BASE_PROBE',
    'c_so_sha256': '$NEW_C_SHA',
    'c_so_base_sha256': '$BASE_C_SO',
    'patch_sha256': '$WANT_PATCH',
    'fork_path': os.path.realpath('$FORK_NEW'),
    'base_fork_path': os.path.realpath('$BASE_REAL'),
    'build_out': os.path.realpath('$BUILD_OUT'),
    'built_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    'host': os.uname().nodename,
    'cxx': os.environ.get('CXX', ''),
    'ascend_home_path': os.environ.get('ASCEND_HOME_PATH', ''),
    'build_cmd': 'python3 setup.py build_ext --build-lib $C_BUILD/lib --build-temp $C_BUILD/temp',
    'base_pins_unchanged': True,
}
with open(out, 'w', encoding='utf-8') as f:
    json.dump(pins, f, indent=2)
print('PINS_WRITTEN ' + out)
PY
sha256sum "$PINS_OUT" > "$PINS_OUT.sha256"
echo "W2_ERROR_SCAN_ISOLATED_BUILD verdict=PASS fork=$FORK_NEW base=$BASE_REAL probe=$WANT_PROBE direct=$WANT_DIRECT py=$WANT_PY c_so_new=$NEW_C_SHA c_so_base=$BASE_C_SO base_unchanged=YES prod_dj_new_total=0 prod_dj_removed_total=0 pins=$PINS_OUT $(date -Iseconds)"
