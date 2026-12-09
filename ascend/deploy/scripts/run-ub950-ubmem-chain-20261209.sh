#!/bin/bash
# run_ubmem_chain.sh -- 顺序执行 ubmem 形态的真模型冒烟与 5 点指标；冒烟 PASS 才继续指标。
# （落在 /home/mch/dev/deploy/scripts/，由 ssh 后台拉起；结果看本脚本最后一行的 *_DONE 标记。）
DL=/home/mch/dev/ub950-ubmem-chain.log
L1=/home/mch/dev/ub950-ubmem-smoke.log
L2=/home/mch/dev/ub950-ubmem-metrics.log
: > "$DL"
echo "CHAIN_START $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$DL"
env UB950_PROFILE=ubmem bash /home/mch/dev/deploy/scripts/run-ub950.sh smoke > "$L1" 2>&1
echo "SMOKE_DONE $(date '+%F %T') [$(grep -a -m1 'SMOKE_RESULT' "$L1" | cut -c1-160)] load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$DL"
if grep -a -q "SMOKE_RESULT verdict=PASS" "$L1"; then
  rm -f /home/mch/dev/ub950-ubmem-5pt.json
  env UB950_PROFILE=ubmem bash /home/mch/dev/deploy/scripts/run-ub950.sh metrics --seqs 1,4,8,16,32 \
      --mode-label eager_ubmem --out_json /home/mch/dev/ub950-ubmem-5pt.json > "$L2" 2>&1
  echo "METRICS_DONE $(date '+%F %T') [$(grep -a -m1 'METRICS_RESULT' "$L2" | cut -c1-200)] load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$DL"
else
  echo "CHAIN_ABORT smoke did not pass; metrics skipped $(date '+%F %T')" >> "$DL"
fi
echo "CHAIN_END $(date '+%F %T')" >> "$DL"
