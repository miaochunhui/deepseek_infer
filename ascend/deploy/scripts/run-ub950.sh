#!/bin/bash
# run-ub950.sh -- ub950 一键启动器：8×950PR（4P+4P Atlas A5 HDK）旧检出 + PCIe 回退 EP8 形态。
#
# 背景与判定行见 mch/deepseek_infer docs/PLAN-20261209-ascend-950pr-ub-deploy.md：
#   - 原生 DeepEP EP8 在本机不可用（跨板非 UB，DeepEP 断言 num_layers > 1）；
#   - 7 卡回退不可用（本机奇数卡 HCCL 建组失败）；可用形态 = 8 卡 PCIe 回退（--ep 8）；
#   - 依赖三件套：/home/mch/dev/deepinfer-env-ub950.sh（GCC14 bisheng 包装器进 PATH + 去 PORT_RANGE 变量）、
#     检出内两处 ub950 补丁（patches/ub950/：交错建组预热、去掉 HCCL_*_SOCKET_PORT_RANGE=auto）。
#
# 用法（root@ub950，脚本落在 /home/mch/dev/deploy/scripts/）：
#   bash run-ub950.sh smoke                       # 最小功能冒烟：r13 已验证 SMOKE_RESULT verdict=PASS ranks=8
#   bash run-ub950.sh metrics --seqs 1,4,8,16,32 --mode-label graph_real --out_json /home/mch/dev/ub950-metrics.json
set -uo pipefail
MODE=${1:-smoke}; shift || true
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1
export HOME=/home/mch PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1 DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
export DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2 DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
unset DEEPINFER_ENFORCE_EAGER
cd /home/mch/dev/DeepInfer
case "$MODE" in
  smoke)   exec python3 -u examples/experiments_pcie_smoke.py   --ep 8 --batch 2048 --len 16384 "$@" ;;
  metrics) exec python3 -u examples/experiments_pcie_metrics.py --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 "$@" ;;
  *) echo "usage: run-ub950.sh smoke|metrics [extra args...]" >&2; exit 2 ;;
esac
