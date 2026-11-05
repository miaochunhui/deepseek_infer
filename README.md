> v13.5 已正式发布（2026-11-05）：AIV 通信展开 + graph-int1 为当前主表口径（可引用，精度同级/非 bitwise）；v13.4 为上一版主表；v13.1 为 batch512 历史；v13 数据仍为容量溢出态历史证据，不可引用。

> v13（2026-11-03 发布）数据已失效（decode 容量溢出），v13 数字改为历史证据、不可引用；v13.4（batch2048）为当前主表口径，v13.1（batch512）仅为历史对照。

# DeepSeek-V4.1-Flash × 7×昇腾950PR（PCIe，无 UB）· EP7 回退推理 · Graph-safe

本仓把 `deepseek-ai/DeepInfer` 在 **7 卡昇腾 950PR（PCIe 互联、无 UB）** 上跑 DeepSeek-V4.1-Flash
EP7 推理所需的**全部代码改动、部署脚本、配置模板与最终基准数据**打包到一处，目标：任何人可访问、可本地部署、可复现。

核心内容：
- **PCIe 回退层**：无 UB / 奇数 rank 下绕开原生 DeepEP（要求偶数 rank + UBMEM 对端访问），用 HCCL 实现
  EP dispatch/combine 回退（v3 动态版 + graph-safe 静态版）。
- **Graph-safe 推理**：dispatch/combine 与 engram fetch 全部 device-only、定长形状，decode 可被 NPU graph 捕获
  （真机 7/7 rank `All graph capturing finished`）。
- **真实 device-only engram fetch**：两轮定长 all_gather，无 host 同步；与 host fetch 7 卡 parity `maxdiff=0`。
- **round3 静态 EP（已采纳，Lead override）**：统计安全容量 C=mean+6σ+16 + 仅有效行 cast + v3 排序键修复；
  相对旧基线 decode N=16 **+8.7%**、N=32 +13.8%（min +15.2%），prefill **+225~228%**，TTFT **−47~−55%**。

## 快速开始（从零本地部署，约 10 条命令）

```bash
# 0) 前置：7×Ascend 950PR（PCIe，无 UB）+ CANN 9.2.1 + 950-ops + driver 25.7.rc1.12；python 3.12 venv
git clone https://gitlab.ai4everyone.top/mch/deepseek_v41f_ascend.git && cd deepseek_v41f_ascend
git clone https://github.com/deepseek-ai/DeepInfer.git DeepInfer
cd DeepInfer && git checkout $(cat ../BASE_COMMIT.txt)                    # 上游基线 commit
for p in pcie-fallback pcie-epbuffer-static pcie-engram-graphsafe model-runner-lazy-graph graphsafe-bench-scripts; do
  git apply -p1 ../deploy/patches/$p.patch; done                          # 5 件代码补丁（按序）
cd vendor/FlashMLA && git apply -p1 ../../../deploy/patches/flashmla.patch && cd ../..
cd vendor/DeepSelect && git apply -p1 ../../../deploy/patches/deepselect.patch && cd ../..
# 重建 CANN/950-ops/vendor wheel：按 deploy/docs/RUNBOOK_FIX_ASCEND_STACK.md（含 GRID_SHAPE=28、gcc toolchain）
source ../deploy/env/deepinfer-env.sh.template   # 按本机路径改 model dir / venv / CANN
python3 ../deploy/scripts/verify-env.py && python3 ../deploy/scripts/verify-model.py --model-dir $DEEPINFER_HF_MODEL_DIR
python3 examples/experiments_pcie_engram_parity.py --mode npu --ranks 7    # 正确性：ENGRAM_PARITY verdict=PASS
python3 examples/experiments_pcie_metrics.py --seqs 16 --out_tokens 16 --repeats 3 --eplb 0 --mode-label graph_real --out_json /tmp/m.json
```

> 模型权重 **不在本仓**（约 510GB）。按官方发布渠道获取到本地目录，用 `DEEPINFER_HF_MODEL_DIR` 指向；
> 也可用 `deploy/tools/download_model.py` 做断点续传（不发布权重）。

## 前置条件

| 项 | 要求 |
|---|---|
| 硬件 | 7×Ascend 950PR，PCIe 互联、**无 UB**（本仓为无 UB 回退实现；有 UB 的 8 卡机另行切换） |
| CANN | 9.2.1（含 950-ops → `libhccl.so`、原生 aclnn）；驱动 25.7.rc1.12 |
| DeepInfer | 上游 `github.com/deepseek-ai/DeepInfer` @ `BASE_COMMIT.txt` 的 commit |
| Python | 3.12 + torch/torch-npu + vendor 算子 wheel（重建步骤见 RUNBOOK） |
| 模型 | DeepSeek-V4.1-Flash HF 格式权重（本地路径，不随仓发布） |

## 环境变量（采纳口径见 `ADOPTED_ENV.md`）

```bash
export DEEPINFER_HF_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1
export DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
export DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
```

## 冒烟 / 正确性 / 性能

- 环境：`python3 deploy/scripts/verify-env.py`；HCCL：`python3 deploy/scripts/verify-hccl.py --ranks 7`
- 正确性：`examples/experiments_pcie_engram_parity.py --mode npu --ranks 7`（expect `ENGRAM_PARITY verdict=PASS`）
- 性能：`examples/experiments_pcie_metrics.py`（分形状预热 + 分相计时；口径见 `deploy/docs/GRAPHSAFE.md`）
- 终版数据与复现命令：`deploy/docs/RESULTS.md` / `deploy/docs/RESULTS_SUMMARY.md`

## v13.4：prefill batch 2048（当前主表口径）

- 配置：max_num_batched_tokens=2048（batch 512 为对照基线）；5 点典型工况 N=1,4,8,16,32，sweep_variant=5pt_bucket_aligned，partial=false。
- 5pt 主表（v13.4，batch2048）：

| N | prefill tok/s/rank | decode tok/s/GPU | tok/s/user | TTFT_est ms |
|---|---|---|---|---|
| 1 | 381.5 | 26.43 | 26.43 | 287 |
| 4 | 805.9 | 72.29 | 18.07 | 527 |
| 8 | 1431.5 | 114.28 | 14.29 | 601 |
| 16 | 1505.9 | 169.28 | 10.58 | 1104 |
| 32 | 1475.2 | 239.05 | 7.47 | 2195 |

- 同窗配对 delta vs batch512（N=16）：prefill **+31.9%**、TTFT_batch **-10.8%**、decode_step **+1.7%（略慢）**。
- guard evidence：batch2048 **overflow=0**、**graph capture 7/7**（窗口 batch_publish/guard）。
- 口径：**精度同级**（无量化；相同 dtype/ops，batch/chunk 顺序可能变化；引擎非确定性 -> 非 bitwise 可验证）。
- 历史口径：v13.1 = batch512（仅历史对照）；v13.3 = dispatch-only NOZERO（配对 delta）；v13 invalid 历史与 CORRECTION 状态不变。
- 数据源：benchmarks/v134_batch2048.json（sha256 43bd0f6ee23f10adae84cfca9b09e9d73441647b9b1bd73b0bceac41438636db，页面同源）。

## v13.3 优化（dispatch-only NOZERO，配对 A/B）

- 优化：dispatch-only NOZERO（staged patch pcie_ep_static.nzdo.py md5 8683b36f310d843eea9cfa58310fb1b3）；dispatch rx_pad 走 empty、combine zeros 语义不变；cap_mode=legacy(C=n)。
- 配对 delta 表（同窗同配置 5 点，正=prefill 提升、负=decode/TTFT 下降）：

| N | prefill 变化 | decode_step 变化 | TTFT_batch 变化 |
|---|---|---|---|
| 1 | +19.6% | -13.0% | -17.7% |
| 4 | +10.3% | -8.5% | -15.9% |
| 8 | +7.5% | -6.0% | -14.8% |
| 16 | +1.1% | -4.9% | -10.8% |
| 32 | +1.5% | -3.2% | -8.3% |

- 主表绝对数仍为 v13.1（N16 TTFT_est 1247 ms / prefill 1288.0 / per_user 15.00 / decode 240.0；N32 1290.0 / 300.4）；v13.3 本窗为慢档（probe 135 tok/s；快档曾 230+），**delta 可引用、绝对数待快档重测**。
- 门证据：component dispatch parity bitwise-equal；guard_overflow=0；graph_capture=7/7；同窗配对 5pt（慢档窗口（probe 135 tok/s；快档曾 230+）；refbench/HCCL 正常；只发布配对 delta，绝对数待快档重测）。
- 数据源：benchmarks/v133_nzdo_paired.json（sha256 bc0e822d3c8a1a09359afc2c83f4f5f6becb34bb7a4ef0d2018c76345699273a，页面同源）。
- v13 invalid 历史与既有 CORRECTION 状态不变（v13 仍仅历史证据）。

## v13.5：AIV 通信展开 + graph-int1（当前主表）

- 配置：batch 2048 + NOZERO dispatch-only + cap legacy(C=n) + **HCCL_OP_EXPANSION_MODE=AIV** + **CUDAGRAPH_BATCH_SIZE_INTERVAL=1**；5 点典型工况。
- 同窗配对 delta（base = 安装态 33aa04d8 + NOZERO + graph-int2 + 默认 HCCL；candidate 追加 AIV + graph-int1；base 测两次取均值，refbench gemm4096 0.378-0.379ms / hbm_copy 0.183ms）：

| N | prefill 变化 | decode_step 变化 | TTFT_batch 变化 |
|---|---|---|---|
| 1 | +6.22% | -3.14% | -3.25% |
| 4 | +1.91% | -3.17% | -1.10% |
| 8 | +12.05% | -3.16% | -4.68% |
| 16 | +10.12% | -1.65% | -5.24% |
| 32 | +8.94% | -0.07% | -5.90% |

- N=16 候选绝对数：prefill **1674.5 tok/s/rank**、decode_step **91.53 ms**（**174.8 tok/s/GPU**、**10.925 tok/s/user**）、TTFT_batch **2526.1 ms**（原始批墙钟，含 harness 固定开销；推导 TTFT_est 999 ms）。
- 设计上限：AIV all_to_all 31.5MB **25.92 GB/s** = host 中继模型 31.5 GB/s 的 **82.3%**；HBM copy 734 GB/s；GEMM roof **363.6 TFLOPS**；prefill MFU **~10-11% of GEMM roof (compute-bound by grouped MoE/kernels, not bandwidth)**、decode MFU **~1.2-1.6% of GEMM roof (kernel/launch floors dominate)**；batch 3072/4096 已测无收益（瓶颈在 kernel/engine，不在带宽/峰值）。
- 精度与 guard：无量化（AIV 仅是传输实现，all_to_all 输出 sha256 与默认一致）；DEEPINFER_PCIE_EP_STATIC_SAFETY=1 -> overflow=**0**、graph **7/7**、GUARD_EXIT=0。
- 部署 env：DEEPINFER_PCIE_EP_STATIC_SAFETY=1、HCCL_OP_EXPANSION_MODE=AIV、CUDAGRAPH_BATCH_SIZE_INTERVAL=1、max_num_batched_tokens=2048、dispatch-only NOZERO、decode cap legacy(C=n)。
- 页面：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-vers13-5.html（opensource 200；infra 版本页 vers13-5）。
- 历史：v13.4=batch2048（上一版主表）；v13.3=NOZERO 配对；v13.1=batch512 历史；v13 invalid 历史与 CORRECTION 状态不变。
- 数据源：benchmarks/v135_aiv_g1.json（sha256 67ab5c6de498b6b0a3577a637fddfb07a2c9f69bdefea380a27184f5979a0ffe）。

## 版本化页面（版本族）

- 版本页（vers13-4 / vers13-3 / vers13-1）现含结构化「详细分析」（数据驱动：版本定位/核心改动/数据解读/适用场景与部署建议/限制与未决 共 5 节，含窗口/refbench/配对 delta）；opensource 索引只保留《面向用户》《面向开发者》两个入口，版本切换在页内版本菜单。
- 当前 = **v13.4**（batch2048 主表）页面：https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f-vers13-4.html
- v13.3（dispatch-only NOZERO 配对）页面：https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f-vers13-3.html
- v13.1（batch512，历史对照）页面：https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f-vers13-1.html
- 页面均需 infra 鉴权（401）；各页图表已标版本 + 固定坐标 + 窗口/refbench 标注；不同窗口的绝对值不可混比（只可各自引用或按同窗配对 delta 比较）。
- 版本真源：benchmarks/versions.json（family=ascend-950pr-dsv41f-versions，order=['v134', 'v133', 'v131']，latest=v134；页面口径称“当前”而非“当前”）。
- 数据文件：benchmarks/v134_batch2048.json / v133_nzdo_paired.json / v131_5pt.json（sha256 见 versions.json）。

## 已知限制

1. **N=64 decode graph capture 会触发 HCCL 250s 超时**，当前扫描止于 N=32（N=64 取消）。
2. **e2e seeded token 级对比 inconclusive**：同码重跑 token 也不同（EP 非确定性），正确性以 engram parity `maxdiff=0` 为准。
3. 本仓面向 **7 卡 PCIe 无 UB** 特定机型；8 卡 UB 机需按 `deploy/docs/DEPLOY.md` 切换原生路径。
4. round3 静态 EP 的 decode 增益 N=16 +8.7%、N=32 +13.8%（median；min 口径 +15.2%），仍低于严格 +15% median 门槛（Lead override 采纳，见 RESULTS）。
5. zero-hook（`DEEPINFER_PCIE_ENGRAM_ZERO_HOOK`）仅链路验证，数值错误，不可用于结果。

## 目录

```
README.md  MANIFEST.json  BASE_COMMIT.txt  ADOPTED_ENV.md  LICENSE-NOTES.md
deploy/
  patches/   # 5 件代码补丁 + vendor 补丁/包装器/回滚参考
  scripts/   # verify-*、benchmark、run-*、render_results、restore_verify
  env/       # deepinfer-env.sh.template
  tools/     # download_model.py
  docs/      # GRAPHSAFE.md / DEPLOY.md / RUNBOOK_FIX_ASCEND_STACK.md / RESULTS*.md
benchmarks/  # 小而可复现的最终 JSON/报告（大日志在 3FS，见 benchmarks/NOTES.md）
```

## 在线页面

- 开源项目索引：https://docs.ai4everyone.top/projects/opensource/
- 生产部署口径 v13：静态 EP 安全版 pcie_ep_static.py md5 33aa04d8（补丁 deploy/patches/v13-static-ep-safe.patch；默认 prefill_dyn=1、decode cap mode=stat、loud 溢出检查；安装/回滚见 deploy/docs/V13_STATIC_EP_SAFE.md）。
- 在线页 v13.5（AIV + graph-int1，当前主表；同源 sha 67ab5c6de498b6b0a3577a637fddfb07a2c9f69bdefea380a27184f5979a0ffe；opensource 页 https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-vers13-5.html）：N=16 prefill **1674.5 tok/s/rank**、decode **174.8 tok/s/GPU**（10.925 tok/s/user）、TTFT_batch **2526.1 ms**；5 点典型工况；精度同级（AIV 仅传输实现，all_to_all 输出 sha256 一致）见 deploy/docs/RESULTS.md。
- 昇腾 950PR · DeepSeek-V4.1-Flash 推理部署（面向用户）：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f.html
- 面向开发者版：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-v1.html

## 许可

上游 DeepInfer / 昇腾算子仓库的许可与再分发边界见 `LICENSE-NOTES.md`；本仓**不包含模型权重**。
