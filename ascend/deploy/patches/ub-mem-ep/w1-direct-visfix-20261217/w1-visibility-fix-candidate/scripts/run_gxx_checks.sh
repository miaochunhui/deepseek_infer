#!/usr/bin/env bash
# Host-only g++ syntax check for all W1 visibility candidate JIT units.
set -euo pipefail
TASK=$(cd "$(dirname "$0")/.." && pwd)
cd "$TASK"
mkdir -p results/generated logs
status=0
while read -r macro sym hdr; do
  tag=$(echo "$sym" | sed 's/_kernel$//')
  printf '#define %s\n#include <%s>\nstatic void __instantiate_kernel(){ auto p=reinterpret_cast<void*>(&%s); (void)p; }\n' "$macro" "$hdr" "$sym" > "results/generated/$tag.cpp"
  if g++ -std=gnu++17 -fsyntax-only -Wall -Wextra -Wno-unused-parameter -Ihost_stubs -Iprototype/deep_ep/include "results/generated/$tag.cpp" > "logs/gxx_$tag.log" 2>&1; then
    echo "SYNTAX_OK $tag macro=$macro"
  else
    echo "SYNTAX_FAIL $tag macro=$macro"; head -20 "logs/gxx_$tag.log"; status=1
  fi
done <<'EOF' | tee logs/gxx_all.log
UB_IMPL_TN_DIRECT_DISP_SENDER ub_tn_direct_dispatch_sender_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_TN_DIRECT_DISP_EXPAND ub_tn_direct_dispatch_expand_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_T1_DIRECT_DISP_EXT ub_t1_direct_dispatch_ext_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_T1_DIRECT_TWIN_NEED ub_t1_direct_twin_need_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_DIRECT_BACK_META ub_direct_back_meta_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_TN_COMB_DIRECT ub_tn_combine_direct_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_TN_RELAY_REDUCE ub_tn_relay_reduce_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_TN_COMB_FINAL_DIRECT ub_tn_combine_final_direct_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_DIRECT_ERROR_SCAN ub_direct_error_scan_kernel deep_ep/impls/comm/ub_ep_direct.hpp
UB_IMPL_TN_RECV_META ub_tn_recv_meta_kernel deep_ep/impls/comm/ub_ep_tn.hpp
UB_IMPL_TN_COMB_FINAL ub_tn_combine_final_kernel deep_ep/impls/comm/ub_ep_tn.hpp
UB_IMPL_SIGNAL_AUTO ub_signal_auto_kernel deep_ep/impls/comm/ub_scatter.hpp
EOF
units=$(grep -c SYNTAX_OK logs/gxx_all.log || true)
echo "GXX_ALL_SYNTAX verdict=$([ $status -eq 0 ] && echo PASS || echo FAIL) units=$units/12"
exit $status
