#!/bin/bash
# Post-static-opt e2e rerun: 3 arms (host / dev_eager / graph) with fixed sampling seeds.
# Detached: cd /home/mch/dev/bench-noub && setsid nohup bash run_engram_e2e_seeded.sh >/dev/null 2>&1 </dev/null &
set -uo pipefail
BENCH=/home/mch/dev/bench-noub
OUTD=$BENCH/engram_grapthsafe
LOGD=$OUTD/logs
mkdir -p "$OUTD" "$LOGD"
echo "engram-dev e2e-seeded $(date +%H:%M:%S)" > "$BENCH/GPU_OWNER"
source /home/mch/dev/deepinfer-env.sh
cd /home/mch/dev/DeepInfer
export WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export DEEPINFER_HF_MODEL_DIR=/home/mch/dev/models/DeepSeek-V4.1-Flash-1017
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1 DEEPINFER_PCIE_EP_STATIC=1
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
export DEEPINFER_USE_NEXTN_DECODE=0
export DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
unset DEEPINFER_ENFORCE_EAGER DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE DEEPINFER_PCIE_ENGRAM_ZERO_HOOK DEEPINFER_PCIE_ENGRAM_DEBUG

FILES="deepinfer/pcie_ep_static.py deepinfer/pcie_ep.py deepinfer/pcie_engram.py examples/experiments_pcie_engram_e2e.py examples/experiments_pcie_engram_twopass.py"
snapshot_files() {
  local out=$1
  ( cd /home/mch/dev/DeepInfer && md5sum $FILES > "$out" 2>&1; sed 's/^/ENGRAM_FILE_MD5 /' "$out" )
}
snapshot_files "$LOGD/engram_files_md5_start.txt"

cleanup() {
  pkill -9 -u mch -f 'deepinfer-env/bin/[p]ython' 2>/dev/null || true
  pkill -9 -u mch -f 'examples/experiments_pcie_engram_e2[e]' 2>/dev/null || true
  sleep 8
  for _ in $(seq 1 45); do if ss -ltn 2>/dev/null | grep -q 23283; then sleep 2; else break; fi; done
}

run_e2e() {
  local tag=$1; shift
  echo "=== e2e $tag start $(date +%H:%M:%S) ==="
  ( cd /home/mch/dev/DeepInfer && env "$@" python -u examples/experiments_pcie_engram_e2e.py \
      --tag "$tag" --out_dir "$OUTD/$tag" --out_tokens 8 --seqs 2 --batch 512 --len 32768 \
      > "$LOGD/e2e_$tag.log" 2>&1 )
  echo "e2e $tag rc=$? end $(date +%H:%M:%S)"
  grep -aE "E2E_RESULT" "$LOGD/e2e_$tag.log" | head -8 || true
  grep -a "All graph capturing finished" "$LOGD/e2e_$tag.log" | head -3 || true
  cleanup
}

cleanup
echo "=== seeded e2e start $(date +%H:%M:%S) ==="
run_e2e host DEEPINFER_ENFORCE_EAGER=1
run_e2e dev_eager DEEPINFER_ENFORCE_EAGER=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
run_e2e graph DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1

echo "=== capture verdict lines ==="
for tag in host dev_eager graph; do
  count=$(grep -ac "All graph capturing finished" "$LOGD/e2e_$tag.log" 2>/dev/null || true)
  first=$(grep -a "All graph capturing finished" "$LOGD/e2e_$tag.log" 2>/dev/null | head -1 || true)
  echo "CAPTURE tag=$tag lines=$count first=$first"
done

echo "=== compare host vs dev_eager ==="
python -u examples/experiments_pcie_engram_e2e.py --compare "$OUTD/host" "$OUTD/dev_eager" --ranks 7 \
  > "$LOGD/compare_host_dev.log" 2>&1
echo "compare host-dev rc=$?"
grep -a "ENGRAM_E2E_COMPARE" "$LOGD/compare_host_dev.log" || true

echo "=== compare dev_eager vs graph ==="
python -u examples/experiments_pcie_engram_e2e.py --compare "$OUTD/dev_eager" "$OUTD/graph" --ranks 7 \
  > "$LOGD/compare_dev_graph.log" 2>&1
echo "compare dev-graph rc=$?"
grep -a "ENGRAM_E2E_COMPARE" "$LOGD/compare_dev_graph.log" || true

echo "=== FINAL SUMMARY ==="
grep -aE "ENGRAM_E2E_COMPARE|CAPTURE tag=" "$LOGD/compare_host_dev.log" "$LOGD/compare_dev_graph.log" 2>/dev/null | head -10 || true
for tag in host dev_eager graph; do grep -a "CAPTURE tag=$tag" "$LOGD"/e2e_$tag.log 2>/dev/null | head -1 || true; done
snapshot_files "$LOGD/engram_files_md5_end.txt"
echo "=== file stability (engram/static-EP code changed mid-run?) ==="
if diff -q "$LOGD/engram_files_md5_start.txt" "$LOGD/engram_files_md5_end.txt" >/dev/null 2>&1; then
  echo "FILES_STABLE yes (md5 start == end)"
else
  echo "FILES_STABLE NO -- code changed during the run, treat compares as inconclusive"
  diff -u "$LOGD/engram_files_md5_start.txt" "$LOGD/engram_files_md5_end.txt" | head -20
fi
echo "=== seeded e2e done $(date +%H:%M:%S) ==="
cleanup
echo free > "$BENCH/GPU_OWNER"
echo "GPU_OWNER=free"
