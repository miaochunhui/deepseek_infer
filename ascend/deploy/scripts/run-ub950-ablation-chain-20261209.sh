#!/bin/bash
# ub950 P7 单因子消融链（2026-12-09）：顺序跑三臂，各自落 JSON 与日志；口径同基线
# （8 卡回退、--seqs 1,4,8,16,32、graph 模式、eplb=0、out_tokens=16、repeats=3；仅改动注明的那一个变量）。
#   Arm B: HCCL_OP_EXPANSION_MODE=AIV  （仅 AIV；graph-int 保持默认）
#   Arm C: CUDAGRAPH_BATCH_SIZE_INTERVAL=1（仅 graph-int1）
#   Arm D: --batch 4096（仅批宽；默认通信设置）
LOG=/home/mch/dev/ub950-ablation-chain-20261209.log
R=/home/mch/dev/deploy/scripts/run-ub950.sh
: > "$LOG"
wait_clean() {
  for _ in $(seq 1 60); do
    if ! pgrep -f "[e]xperiments_pcie_metrics.py" >/dev/null && ! ss -ltn 2>/dev/null | grep -q ":23283 "; then break; fi
    sleep 5
  done
  sleep 10
}
echo "CHAIN_START $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
echo "== ArmB aiv_only $(date '+%T')" >> "$LOG"
env HCCL_OP_EXPANSION_MODE=AIV bash "$R" metrics --seqs 1,4,8,16,32 --mode-label graph_aiv_g2 --out_json /home/mch/dev/ub950-armB-aiv-g2-5pt.json > /home/mch/dev/ub950-armB-20261209.log 2>&1
echo "ArmB rc=$? $(date '+%T') result_lines=$(grep -a -c METRICS_RESULT /home/mch/dev/ub950-armB-20261209.log) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
wait_clean
echo "== ArmC gint1_only $(date '+%T')" >> "$LOG"
env CUDAGRAPH_BATCH_SIZE_INTERVAL=1 bash "$R" metrics --seqs 1,4,8,16,32 --mode-label graph_g1 --out_json /home/mch/dev/ub950-armC-g1-5pt.json > /home/mch/dev/ub950-armC-20261209.log 2>&1
echo "ArmC rc=$? $(date '+%T') result_lines=$(grep -a -c METRICS_RESULT /home/mch/dev/ub950-armC-20261209.log) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
wait_clean
echo "== ArmD batch4096_only $(date '+%T')" >> "$LOG"
bash "$R" metrics --batch 4096 --seqs 1,4,8,16,32 --mode-label graph_b4096 --out_json /home/mch/dev/ub950-armD-b4096-5pt.json > /home/mch/dev/ub950-armD-20261209.log 2>&1
echo "ArmD rc=$? $(date '+%T') result_lines=$(grep -a -c METRICS_RESULT /home/mch/dev/ub950-armD-20261209.log) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
wait_clean
echo "CHAIN_DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
