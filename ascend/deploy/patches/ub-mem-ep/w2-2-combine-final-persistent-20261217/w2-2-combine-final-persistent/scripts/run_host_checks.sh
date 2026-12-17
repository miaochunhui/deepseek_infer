#!/usr/bin/env bash
set -euo pipefail
TASK=$(cd "$(dirname "$0")/.." && pwd)
cd "$TASK"
mkdir -p results/generated logs
for spec in 'persistent|UB_IMPL_TN_COMB_FINAL_DIRECT_PERSISTENT|ub_tn_combine_final_direct_persistent_kernel|deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp' 'baseline|UB_IMPL_TN_COMB_FINAL_DIRECT|ub_tn_combine_final_direct_kernel|deep_ep/impls/comm/ub_ep_direct.hpp'; do
  IFS='|' read -r tag macro sym hdr <<< "$spec"
  printf '#define %s\n#include <%s>\nstatic void __instantiate(){ auto p=reinterpret_cast<void*>(&%s); (void)p; }\n' "$macro" "$hdr" "$sym" > "results/generated/$tag.cpp"
  g++ -std=gnu++17 -fsyntax-only -Wall -Wextra -Wno-unused-parameter -Ihost_stubs -Iwork-deepep-direct-visfix2/deep_ep/include "results/generated/$tag.cpp" > "logs/gxx_$tag.log" 2>&1
  echo "SYNTAX_OK $tag"
done
python3 selftest/oracle_persistent.py --json results/oracle_persistent.json | tee logs/oracle_persistent.log
python3 selftest/selftest_static.py | tee logs/static_selftest.log
