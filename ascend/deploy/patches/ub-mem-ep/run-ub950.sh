#!/bin/bash
# run-ub950.sh -- ub950 一键启动器：8×950PR（4P+4P Atlas A5 HDK）旧检出 + 两种 EP8 形态。
#
# 背景与判定行见 mch/deepseek_infer docs/PLAN-20261209-ascend-950pr-ub-deploy.md：
#   - 原生 DeepEP jetty EP8 在本机不可用（公开版 HDK 25.7.0 建不起 HCOMM UB 通道，见 PLAN §4.6）；
#   - 形态 A（UB950_PROFILE=pcie，默认/回退）：8 卡 PCIe 回退（--ep 8，HCCL all_to_all，r13 已验证）；
#   - 形态 B（UB950_PROFILE=ubmem）：自研 UB_MEM 数据面 EP8（PLAN §4.7/§4.9）——板内 4 卡 token 行经 HCCL
#     UB_MEM 通道由 MTE 段拷贝内核直写进目标卡对称缓冲（设备端 epoch 栅栏），跨板走 8 卡 EP 组显式零 split
#     all_to_all_single 与孪生 rank（r<->r^4）交换；v2 起 decode 静态路径可被 NPU graph 捕获（默认开启），
#     prefill 走精确计数动态路径；v2.2（2026-12-10）起 T=1 decode 走融合 fast 路径（11 个设备端元数据/拷贝
#     kernel，`UB950_EP_FAST=0` 回退旧静态路径）并与 shared expert 多流重叠（`UB950_EP_OVERLAP=0` 回退）；
#     v2.4 C1（2026-12-12）：T>1 静态 decode 泛化同一套设备端融合（ub_ep_tn.hpp，T<=64/n<=192/m_recv<=576，默认开；
#     `UB950_EP_FAST_TN=0` 回退旧静态路径、`UB950_EP_OVERLAP_TN=0` 回退侧流重叠、`UB950_EP_FAST=0` 总管关闭）；
#     v2.4 C2（2026-12-12）：动态 prefill/TTFT 融合（每层 host sync 2→1、去 psum 同步与 zeros 分配、
#     broadcast-compare 计数、ones/zeros/arange 缓存、动态 combine 侧流与 shared expert 重叠，默认开；
#     `UB950_EP_DYN=0` 回退旧动态路径、`UB950_EP_OVERLAP_DYN=0` 关动态侧流重叠）；
#     同轮 DeepGEMM mk_alignment 256→64、m-grouped block_n 上限、DeepInfer mHC T=1 融合核
#     （`DEEPINFER_N1_FUSE_MHC=0` 回退）；实现在修改版 DeepEP-Ascend v1.1 fork
#     （/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950，PYTHONPATH 前置）。
#   - 依赖三件套：/home/mch/dev/deepinfer-env-ub950.sh（GCC14 bisheng 包装器进 PATH + 去 PORT_RANGE 变量）、
#     检出内两处 ub950 补丁（patches/ub950/：交错建组预热、去掉 HCCL_*_SOCKET_PORT_RANGE=auto）、
#     检出内 ub-ep 接入补丁（patches/ub-ep/：environ.py / userbuffer.py / mlp.py 的 DEEPINFER_UB_EP 分支）。
#
# 用法（root@ub950，脚本落在 /home/mch/dev/deploy/scripts/）：
#   bash run-ub950.sh smoke                       # 最小功能冒烟：PCIe 回退形态 SMOKE_RESULT verdict=PASS ranks=8
#   UB950_PROFILE=ubmem bash run-ub950.sh smoke   # 自研 UB_MEM 形态冒烟（默认 graph decode；UB950_UBMEM_EAGER=1 回退 eager）
#   UB950_PROFILE=ubmem bash run-ub950.sh metrics --seqs 1,4,8,16,32 --mode-label graph_ubmem --out_json /home/mch/dev/ub950-ubmem-5pt.json
set -uo pipefail
MODE=${1:-smoke}; shift || true
PROFILE=${UB950_PROFILE:-pcie}
UB_FORK=${UB950_UB_FORK:-/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950}
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1
export HOME=/home/mch PYTHONFAULTHANDLER=1 WORLD_SIZE=1 RANK=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
unset DEEPINFER_ENFORCE_EAGER
case "$PROFILE" in
  pcie)
    export DEEPINFER_PCIE_EP=1 DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_UB_EP=0
    export DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0
    ;;
  ubmem)
    # 自研 UB_MEM 数据面：EP 走 fork 的 UBMemEPBuffer（DEEPINFER_PCIE_EP 必须为 0），Engram 仍走 PCIeEngramBuffer。
    # v2 起 decode 静态路径为全 device-only、可被 NPU graph 捕获（UB950_UBMEM_EAGER=1 可回退到 eager 对照）。
    export DEEPINFER_PCIE_EP=0 DEEPINFER_PCIE_EP_STATIC=0 DEEPINFER_UB_EP=1
    export PYTHONPATH="$UB_FORK:$PYTHONPATH"
    export DEEPINFER_ENFORCE_EAGER=${UB950_UBMEM_EAGER:-0}
    ;;
  *) echo "run-ub950.sh: unknown UB950_PROFILE=$PROFILE (pcie|ubmem)" >&2; exit 2 ;;
esac
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2 DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
cd /home/mch/dev/DeepInfer
echo "[run-ub950] profile=$PROFILE mode=$MODE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)" >&2
case "$MODE" in
  smoke)   exec python3 -u examples/experiments_pcie_smoke.py   --ep 8 --batch 2048 --len 16384 "$@" ;;
  metrics) exec python3 -u examples/experiments_pcie_metrics.py --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 "$@" ;;
  greedy)  exec python3 -u examples/ub950_greedy_check.py       --ep 8 --batch 2048 --len 16384 "$@" ;;
  parity)  exec python3 -u examples/ub_logprob_parity.py        --ep 8 --batch 2048 --len 16384 "$@" ;;
  *) echo "usage: [UB950_PROFILE=pcie|ubmem] run-ub950.sh smoke|metrics|greedy|parity [extra args...]" >&2; exit 2 ;;
esac
