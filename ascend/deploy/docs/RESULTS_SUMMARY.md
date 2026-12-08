> v13.5 已正式发布（2026-11-05）：AIV 通信展开 + graph-int1 为当前主表口径（可引用，精度同级/非 bitwise）；v13.4 为上一版主表；v13.1 为 batch512 历史；v13 数据仍为容量溢出态历史证据，不可引用。

> v13（2026-11-03 发布）数据已失效（decode 容量溢出），v13 数字改为历史证据、不可引用；v13.4（batch2048）为当前主表口径，v13.1（batch512）仅为历史对照。

# RESULTS SUMMARY（一页）

- **平台**：7×Ascend 950PR，PCIe 互联无 UB；DeepInfer 上游 `BASE_COMMIT.txt` + 本仓 5 件补丁。
- **Graph-safe 可用**：decode NPU graph capture 7/7 rank PASS；engram 真实 device-only fetch 与 host 逐 case maxdiff=0。
- **round3 静态 EP（adopted）**：decode N16 **+8.7%**、N32 **+13.8%**（min +15.2%）；prefill **+225~228%**；
  TTFT 批墙钟 **−47~−55%**；相对旧基线（v8/round2 前）整体提升显著。
- **严格门槛**：median≥+15% 差 1.22pp → `AB3_DECISION=REJECT`；Lead `ADOPT(override)` 采纳为 v9 口径（如实标注）。
- **已知限制**：N=64 capture HCCL 250s 超时；e2e token 对比 inconclusive；7 卡 PCIe 特定机型。
- **复现**：`deploy/docs/RESULTS.md` + `deploy/scripts/`；原始日志/证据在内部 3FS（指针见 `benchmarks/NOTES.md`）。
- **在线页面**：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f.html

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

- 当前 = **v13.4**（batch2048 主表）页面：https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f-vers13-4.html
- v13.3（dispatch-only NOZERO 配对）页面：https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f-vers13-3.html
- v13.1（batch512，历史对照）页面：https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f-vers13-1.html
- 页面均需 infra 鉴权（401）；各页图表已标版本 + 固定坐标 + 窗口/refbench 标注；不同窗口的绝对值不可混比（只可各自引用或按同窗配对 delta 比较）。
- 版本真源：benchmarks/versions.json（family=ascend-950pr-dsv41f-versions，order=['v134', 'v133', 'v131']，latest=v134；页面口径称“当前”而非“当前”）。
- 数据文件：benchmarks/v134_batch2048.json / v133_nzdo_paired.json / v131_5pt.json（sha256 见 versions.json）。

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

## v13.1（正式发布，安全容量 C=n，当前口径）

- 数据：benchmarks/metrics_graph_sweep.json（v13.1；sha256 3a99aab6bb0549a185d6c532653f0ebdac4d6d6c5c2af0ea943cefc6069ae3ef；5 点典型工况，variant=5pt_bucket_aligned；partial=false）。
- N=16 prefill 1288.0 tok/s/rank、decode 240.0 tok/s/GPU（15.00 tok/s/user）、TTFT_est 1247 ms；缓存 N/A。
- N=32 prefill 1290.0 tok/s/rank、decode 300.4 tok/s/GPU。
- 口径：安全容量 decode C=n（legacy 容量模式）+ prefill 动态 per-peer + 变长 a2a + invalid 行修复 + loud guard （zero overflow）+ 环境档 refbench fast + 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。

## v13（已失效，仅历史证据，数字不可引用）

- 数据：benchmarks/metrics_graph_sweep.json（v13；sha256 a7914273fa6a3cc0d8b8f1cf728b7c6cf5597ae49c0273997f3c071e6a810e6e；5 点典型工况，variant=5pt_bucket_aligned；partial=false）。
- N=16 prefill 1287.9 tok/s/rank、decode 290.7 tok/s/GPU（18.17 tok/s/user）、TTFT_est 1235 ms；缓存 N/A。
- N=32 prefill 1294.2 tok/s/rank、decode 435.8 tok/s/GPU。
- 口径：prefill 动态 per-peer count + invalid 行均衡；decode stat 容量 6σ+16；loud 安全网；环境档 refbench；5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。与 v11 差异：v11 为容量溢出态（prefill 99.8%/decode 1.2% dispatch 溢出），其数字仅历史/不可引用；v13 为修复后安全容量数据，可引用。

## v11 sweep（17 点，与在线页同一份 JSON）——⚠️ 已作废，数字不可引用（容量溢出态）

- 数据：\`benchmarks/metrics_graph_sweep.json\`（sha256 \`92909aa02147154d667e77309219885a3f94284302c0def756a6d6c886acb7bd\`；N=1..32 步进 2 共 17 点；N=12/26 已重测修正；repeats=3，out_tokens=16，eplb=0）。
- **N=16 现算值**：prefill **1584.1 tok/s/rank**（agg7 11088.5）；decode **283.4 tok/s/GPU**（agg7 1983.7）、decode 吐字 **17.71 tok/s/user**；TTFT_est（推导）**1016 ms**；缓存命中率 N/A。
- 口径与在线页 v11 一致（页面 user 版 17 点；dev 版无性能数字）。
