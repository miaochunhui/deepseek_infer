#!/bin/bash
# Same-process host->device engram two-pass numeric check (eager, EP7, fixed sampling seeds).
# Detached: cd /home/mch/dev/bench-noub && setsid nohup bash run_engram_twopass.sh >/dev/null 2>&1 </dev/null &
set -uo pipefail
BENCH=/home/mch/dev/bench-noub
OUTD=$BENCH/engram_grapthsafe
LOGD=$OUTD/logs
mkdir -p "$OUTD" "$LOGD"
echo "engram-dev twopass $(date +%H:%M:%S)" > "$BENCH/GPU_OWNER"
source /home/mch/dev/deepinfer-env.sh
cd /home/mch/dev/DeepInfer
export WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export DEEPINFER_HF_MODEL_DIR=/home/mch/dev/models/DeepSeek-V4.1-Flash-1017
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1 DEEPINFER_PCIE_EP_STATIC=1
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
export DEEPINFER_USE_NEXTN_DECODE=0
export DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
export DEEPINFER_ENFORCE_EAGER=1
unset DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE DEEPINFER_PCIE_ENGRAM_ZERO_HOOK DEEPINFER_PCIE_ENGRAM_DEBUG
FILES="deepinfer/pcie_ep_static.py deepinfer/pcie_ep.py deepinfer/pcie_engram.py examples/experiments_pcie_engram_twopass.py"
snapshot_files() {
  local out=$1
  ( cd /home/mch/dev/DeepInfer && md5sum $FILES > "$out" 2>&1; sed 's/^/ENGRAM_FILE_MD5 /' "$out" )
}
snapshot_files "$LOGD/engram_twopass_files_md5_start.txt"
pkill -9 -u mch -f 'deepinfer-env/bin/[p]ython' 2>/dev/null || true
pkill -9 -u mch -f '[e]xperiments_pcie' 2>/dev/null || true
sleep 8
for _ in $(seq 1 45); do if ss -ltn 2>/dev/null | grep -q 23283; then sleep 2; else break; fi; done
echo "=== twopass start $(date +%H:%M:%S) ==="
python -u examples/experiments_pcie_engram_twopass.py --out_dir "$OUTD/twopass" > "$LOGD/twopass.log" 2>&1
echo "twopass rc=$? end $(date +%H:%M:%S)"
grep -aE "ENGRAM_TWOPASS" "$LOGD/twopass.log" | head -30 || true
snapshot_files "$LOGD/engram_twopass_files_md5_end.txt"
if diff -q "$LOGD/engram_twopass_files_md5_start.txt" "$LOGD/engram_twopass_files_md5_end.txt" >/dev/null 2>&1; then
  echo "FILES_STABLE yes (md5 start == end)"
else
  echo "FILES_STABLE NO -- code changed during the run"
fi
pkill -9 -u mch -f 'deepinfer-env/bin/[p]ython' 2>/dev/null || true
echo free > "$BENCH/GPU_OWNER"
echo "=== twopass done $(date +%H:%M:%S) ==="
