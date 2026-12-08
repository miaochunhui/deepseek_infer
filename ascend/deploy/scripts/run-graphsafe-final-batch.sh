#!/bin/bash
# Graph-safe v7 最终扫描批次（在 tmux 中跑）：graph_real / eager_static_real / eplb1 对照 / zero-hook 对照。
# 口径：同形状预热 + 差分计时、out_tokens=16、repeats=2、稳态（EPLB 周期重排默认关）。
set -uo pipefail
BENCH=/home/mch/dev/bench-noub
LOGD=$BENCH/final-batch
mkdir -p "$LOGD"
source /home/mch/dev/deepinfer-env.sh
cd /home/mch/dev/DeepInfer
export WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export DEEPINFER_HF_MODEL_DIR=/home/mch/dev/models/DeepSeek-V4.1-Flash-1017
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1 DEEPINFER_PCIE_EP_STATIC=1
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
unset DEEPINFER_ENFORCE_EAGER DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE DEEPINFER_PCIE_ENGRAM_ZERO_HOOK

cleanup() {
  pkill -9 -u mch -f 'deepinfer-env/bin/[p]ython' 2>/dev/null || true
  pkill -9 -u mch -f 'examples/experiments_pcie_[m]etrics' 2>/dev/null || true
  pkill -9 -u mch -f 'multiprocessing[.]spawn' 2>/dev/null || true
  sleep 10
  for _ in $(seq 1 60); do
    if ss -ltn 2>/dev/null | grep -q 23283; then sleep 2; else break; fi
  done
}

run_one() {
  local tag=$1; local seqs=$2; local eplb=$3; shift 3
  echo "=== START $tag $(date '+%F %T') ==="
  ( cd /home/mch/dev/DeepInfer && env "$@" python -u examples/experiments_pcie_metrics.py \
      --seqs "$seqs" --eplb "$eplb" --mode-label "$tag" --out_tokens 16 --repeats 3 \
      --out_json "$BENCH/metrics_$tag.json" > "$LOGD/$tag.log" 2>&1 )
  echo "$tag rc=$? end $(date '+%F %T')"
  grep -a "METRICS_RESULT" "$LOGD/$tag.log" | tail -2 || true
  cleanup
}

echo "lead-final-batch $(date '+%F %T')" > "$BENCH/GPU_OWNER"
cleanup
run_one graph_real "1,2,4,8,16,32,64" 0 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
run_one eager_static_real "1,2,4,8,16,32" 0 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1 DEEPINFER_ENFORCE_EAGER=1
run_one graph_eplb1_n16 "16" 1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
run_one graph_zerohook_n16 "16" 0 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1 DEEPINFER_PCIE_ENGRAM_ZERO_HOOK=1
echo free > "$BENCH/GPU_OWNER"
echo "=== FINAL_BATCH DONE $(date '+%F %T') ==="