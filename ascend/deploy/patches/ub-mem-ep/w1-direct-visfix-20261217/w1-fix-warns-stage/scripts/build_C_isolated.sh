#!/usr/bin/env bash
# Isolated host-only build of deep_ep._C for the W1 direct-combine binding prototype.
# Never touches the shared fork or any installed/site-packages/production _C.so.
# Usage: build_C_isolated.sh <isolated_fork_src> <out_dir>
set -euo pipefail

SRC=${1:?usage: build_C_isolated.sh <isolated_fork_src> <out_dir>}
OUT=${2:?usage: build_C_isolated.sh <isolated_fork_src> <out_dir>}
SRC_REAL=$(realpath -e "$SRC")
OUT_REAL=$(realpath -m "$OUT")

# Refuse production/shared paths (build must stay isolated).
case "$SRC_REAL" in
  /home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b|/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b/*)
    echo "REFUSE shared fork path: $SRC_REAL" >&2; exit 2;;
  *site-packages*) echo "REFUSE site-packages path: $SRC_REAL" >&2; exit 2;;
esac

if [ -f /home/mch/dev/deepinfer-env-ub950.sh ]; then
  # shellcheck disable=SC1091
  source /home/mch/dev/deepinfer-env-ub950.sh
fi
: "${CXX:?CXX must point at GCC 14 (source deepinfer-env-ub950.sh on the NPU host)}"
: "${ASCEND_HOME_PATH:?ASCEND_HOME_PATH must point at CANN}"
PY=${PYTHON:-python}

mkdir -p "$OUT_REAL/jit-cache"
export EP_JIT_CACHE_DIR="$OUT_REAL/jit-cache"
echo "BUILD_HOST=$(hostname) SRC=$SRC_REAL OUT=$OUT_REAL"
echo "CXX=$CXX ASCEND_HOME_PATH=$ASCEND_HOME_PATH PY=$PY"
"$CXX" --version | head -n 1
"$PY" - <<'PY'
import torch, torch_npu, setuptools, ninja
print('torch', torch.__version__, 'torch_npu', torch_npu.__version__,
      'setuptools', setuptools.__version__, 'ninja', ninja.__file__)
PY

cd "$SRC_REAL"
# --build-lib/--build-temp keep all outputs under OUT; no in-place mutation of the source tree.
"$PY" setup.py build_ext --build-lib "$OUT_REAL/lib" --build-temp "$OUT_REAL/temp"
SO=$(find "$OUT_REAL/lib" -name '_C*.so' -type f | head -n 1)
test -n "$SO" || { echo 'no _C.so produced' >&2; exit 3; }
echo "BUILT_SO=$SO"
sha256sum "$SO"
file "$SO"
nm -D --defined-only "$SO" | grep -E 'PyInit__C' || true
nm -C --defined-only "$SO" | grep -E 'launch_ub_(tn_combine_direct|tn_relay_reduce|tn_combine_final_direct|direct_back_meta|direct_error_scan|tn_direct_dispatch|t1_direct_dispatch|t1_direct_twin_need)|ub_ep_prewarm_direct' | head -n 30 || true
strings "$SO" | grep -E '^(ub_tn_combine_direct|ub_tn_relay_reduce|ub_tn_combine_final_direct|ub_direct_back_meta|ub_ep_prewarm_direct|ub_tn_direct_dispatch_sender|ub_tn_direct_dispatch_expand|ub_t1_direct_dispatch_ext|ub_t1_direct_twin_need|ub_direct_error_scan)$' | sort -u
