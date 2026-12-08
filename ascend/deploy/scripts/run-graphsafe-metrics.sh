#!/bin/bash
# 远端启动器：设置 EP7 PCIe 回退 + graph-safe 环境后跑 examples/experiments_pcie_metrics.py（分离式后台，日志落 /tmp）。
# 用法: GRAPH_SAFE_ENGRAM=1|0 ENFORCE_EAGER_MODE=0|1 bash run_metrics.sh <mode-label> <seqs> <eplb 0|1> [extra args...]
set -uo pipefail
MODE=${1:?mode label}; SEQS=${2:?seqs list}; EPLB=${3:?eplb flag}
shift 3
LOG=/tmp/metrics_${MODE}.log
source /home/mch/dev/deepinfer-env.sh
cd /home/mch/dev/DeepInfer
export WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1
export DEEPINFER_PCIE_EP_STATIC=1
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
if [ "${ZERO_HOOK:-0}" = "1" ]; then
  export DEEPINFER_PCIE_ENGRAM_ZERO_HOOK=1
fi
if [ "${GRAPH_SAFE_ENGRAM:-1}" = "1" ]; then
  export DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
else
  unset DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE
fi
if [ "${ENFORCE_EAGER_MODE:-0}" = "1" ]; then
  export DEEPINFER_ENFORCE_EAGER=1
fi
echo "RUN_METRICS start $(date '+%F %T %z') mode=$MODE seqs=$SEQS eplb=$EPLB graph_safe=${GRAPH_SAFE_ENGRAM:-1} eager=${ENFORCE_EAGER_MODE:-0}"
exec python -u examples/experiments_pcie_metrics.py --seqs "$SEQS" --eplb "$EPLB" --mode-label "$MODE" --out_json "/home/mch/dev/bench-noub/metrics_${MODE}.json" "$@" > "$LOG" 2>&1