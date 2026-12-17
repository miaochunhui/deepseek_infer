#!/usr/bin/env bash
# Host-only Bisheng compile probe for the W1 visibility fix candidate.
# Compiles affected kernel units from an isolated header copy; never loads/runs anything on NPU.
# Usage: jit_compile_probe.sh <src_root> <out_dir>
set -uo pipefail
SRC=$(realpath -e "${1:?src}")
OUT=$(realpath -m "${2:?out}")
if [ -f /home/mch/dev/deepinfer-env-ub950.sh ]; then
  source /home/mch/dev/deepinfer-env-ub950.sh
fi
BISHENG="${ASCEND_HOME_PATH:?}/bin/bisheng"
LDLLD="${ASCEND_HOME_PATH:?}/bin/ld.lld"
ADV="$ASCEND_HOME_PATH/aarch64-linux/asc/include/adv_api"
mkdir -p "$OUT"
echo "BISHENG=$BISHENG ($($BISHENG --version 2>&1 | head -n1))"
echo "LDLLD=$LDLLD ($($LDLLD --version 2>&1 | head -n1))"
echo "ASC_ADV=$ADV"
echo "SRC=$SRC"

run_one() {
  local tag=$1 macro=$2 sym=$3 header=$4
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  printf '#define %s\n#include <%s>\nstatic void __instantiate_kernel() {\n    auto ptr = reinterpret_cast<void*>(&%s);\n}\n' "$macro" "$header" "$sym" > "$d/kernel.asc"
  "$BISHENG" -O2 --npu-arch=dav-3510 --cce-aicore-only \
    -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false \
    -I"$SRC/deep_ep/include" -I"$ADV" "$d/kernel.asc" -o "$d/kernel.rel.o" > "$d/bisheng.log" 2>&1
  local brc=$?
  local lrc=99
  if [ $brc -eq 0 ]; then
    "$LDLLD" -m aicorelinux -Ttext 0 --no-mmap-output-file "$d/kernel.rel.o" -o "$d/kernel.o" > "$d/ld.log" 2>&1
    lrc=$?
  fi
  local meta=NONE size=0
  if [ $lrc -eq 0 ] && [ -s "$d/kernel.o" ]; then
    meta=$(readelf -SW "$d/kernel.o" | grep -o '\.ascend\.meta\.[^ ]*' | paste -sd, -)
    size=$(stat -c%s "$d/kernel.o" 2>/dev/null || echo 0)
  fi
  echo "JIT_PROBE tag=$tag macro=$macro sym=$sym bisheng_rc=$brc ld_rc=$lrc meta=${meta:-NONE} size=$size"
  if [ $brc -ne 0 ]; then echo "--- bisheng.log ($tag) ---"; tail -n 30 "$d/bisheng.log"; fi
  if [ $lrc -ne 0 ] && [ $lrc -ne 99 ]; then echo "--- ld.log ($tag) ---"; tail -n 15 "$d/ld.log"; fi
  return 0
}

# Compile all TN units (ub_ep_tn.hpp changed) + all direct units (ub_ep_direct.hpp changed).
units=(
"ub_tn_dispatch_prep|UB_IMPL_TN_DISP_PREP|ub_tn_dispatch_prep_kernel|deep_ep/impls/comm/ub_ep_tn.hpp"
"ub_tn_dispatch_meta|UB_IMPL_TN_DISP_META|ub_tn_dispatch_meta_kernel|deep_ep/impls/comm/ub_ep_tn.hpp"
"ub_tn_recv_meta|UB_IMPL_TN_RECV_META|ub_tn_recv_meta_kernel|deep_ep/impls/comm/ub_ep_tn.hpp"
"ub_tn_combine_prep|UB_IMPL_TN_COMB_PREP|ub_tn_combine_prep_kernel|deep_ep/impls/comm/ub_ep_tn.hpp"
"ub_tn_combine_final|UB_IMPL_TN_COMB_FINAL|ub_tn_combine_final_kernel|deep_ep/impls/comm/ub_ep_tn.hpp"
"ub_tn_direct_dispatch_sender|UB_IMPL_TN_DIRECT_DISP_SENDER|ub_tn_direct_dispatch_sender_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_tn_direct_dispatch_expand|UB_IMPL_TN_DIRECT_DISP_EXPAND|ub_tn_direct_dispatch_expand_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_t1_direct_dispatch_ext|UB_IMPL_T1_DIRECT_DISP_EXT|ub_t1_direct_dispatch_ext_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_t1_direct_twin_need|UB_IMPL_T1_DIRECT_TWIN_NEED|ub_t1_direct_twin_need_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_direct_back_meta|UB_IMPL_DIRECT_BACK_META|ub_direct_back_meta_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_tn_combine_direct|UB_IMPL_TN_COMB_DIRECT|ub_tn_combine_direct_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_tn_relay_reduce|UB_IMPL_TN_RELAY_REDUCE|ub_tn_relay_reduce_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_tn_combine_final_direct|UB_IMPL_TN_COMB_FINAL_DIRECT|ub_tn_combine_final_direct_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_direct_error_scan|UB_IMPL_DIRECT_ERROR_SCAN|ub_direct_error_scan_kernel|deep_ep/impls/comm/ub_ep_direct.hpp"
"ub_signal_auto|UB_IMPL_SIGNAL_AUTO|ub_signal_auto_kernel|deep_ep/impls/comm/ub_scatter.hpp"
"ub_wait_auto|UB_IMPL_WAIT_AUTO|ub_wait_auto_kernel|deep_ep/impls/comm/ub_scatter.hpp"
)
total=0; passed=0
for u in "${units[@]}"; do
  IFS='|' read -r tag macro sym hdr <<< "$u"
  total=$((total+1))
  out=$(run_one "$tag" "$macro" "$sym" "$hdr")
  echo "$out"
  if echo "$out" | grep -q 'bisheng_rc=0 ld_rc=0'; then passed=$((passed+1)); fi
done
echo "W1_VISIBILITY_JIT_COMPILE verdict=$([ $passed -eq $total ] && echo PASS || echo FAIL) units=$passed/$total bisheng_rc=0=all ld_rc=0=all NPU_RUN=NO"
[ $passed -eq $total ]
