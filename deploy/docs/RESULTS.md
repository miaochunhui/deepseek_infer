> v13.4 已正式发布（2026-11-04）：prefill batch 2048 为当前主表口径（可引用，精度同级/非 bitwise）；v13.1 为 batch512 历史对照；v13 数据仍为容量溢出态历史证据，不可引用。

# RESULTS —— round3（v9 数据口径）实测结果

> 来源：`benchmarks/` 下 JSON（sha256 见根 `MANIFEST.json`）；口径与已知限制见 `GRAPHSAFE.md`。
> 本仓数字经 Lead `LEAD_DECISION = ADOPT (override)` 采纳为 v9 数据口径（对外 v10 页面引用）。

## A/B（历史：v11 前口径，仅证据、数字不可引用）

## 原 A/B（round3：旧静态 EP → 采纳版，graph 模式，seqs=16/32，repeats=5，丢首样本，eplb=0）

| N | decode 前 ms/步 | decode 后 ms/步 | 增益(median) | 增益(min) | 前 tok/s/GPU | 后 tok/s/GPU | prefill 变化 | TTFT 批墙钟 |
|---|---|---|---|---|---|---|---|---|
| 16 | 60.500 | 55.228 | **+8.7%** | +9.2% | 264.5 | 289.7 | **+227.7%** | 5969.6→3157.4 ms（−47.1%） |
| 32 | 95.672 | 82.491 | **+13.8%** | +15.2% | 334.5 | 387.9 | **+224.9%** | 9085.9→4117.7 ms（−54.7%） |

- 严格规则 `AB3_DECISION = REJECT`（median ≥+15% 差 1.22pp）；**LEAD_DECISION = ADOPT(override)**，依据：
  decode 回归消除（round2 N16 −9.4% → +8.7%）、N32 接近/达线、prefill 3.2x、TTFT 减半、parity/capture 全 PASS。
- 正确性：`STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7`；溢出 loud drill PASS；capture 7/0。

## 版本化页面（版本族）

- 版本页（vers13-4 / vers13-3 / vers13-1）现含结构化「详细分析」（数据驱动：版本定位/核心改动/数据解读/适用场景与部署建议/限制与未决 共 5 节，含窗口/refbench/配对 delta）；opensource 索引只保留《面向用户》《面向开发者》两个入口，版本切换在页内版本菜单。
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

## Graph sweep（v13.1 正式发布：安全容量 C=n，5 点典型工况）

| N | decode tok/s/GPU | decode tok/s/user | prefill tok/s/rank | TTFT_est ms |
|---|---|---|---|---|
| 1 | 78.2 | 78.22 | 1822.9 | 65 |
| 4 | 132.3 | 33.07 | 2662.0 | 173 |
| 8 | 183.2 | 22.89 | 1579.8 | 525 |
| 16 | 240.0 | 15.00 | 1288.0 | 1247 |
| 32 | 300.4 | 9.39 | 1290.0 | 2463 |

源：benchmarks/metrics_graph_sweep.json（v13.1；sha256 3a99aab6bb0549a185d6c532653f0ebdac4d6d6c5c2af0ea943cefc6069ae3ef；variant=5pt_bucket_aligned；partial=false；mode=v131_safe_5pt）。

口径：安全容量 decode C=n（legacy 容量模式）+ prefill 动态 per-peer + 变长 a2a + invalid 行修复 + loud guard （zero overflow）+ 环境档 refbench fast + 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。

v13 数据（decode 容量溢出态）已标为 invalid 历史证据（benchmarks/metrics_graph_sweep_v13_invalid_evidence.json），不可引用。


## eplb=1 对照（N=16 单点，非稳态）

见 `benchmarks/metrics_graph_eplb1_n16.json`（稳态 eplb=0 为发布口径；eplb=1 仅对照）。

## 大件证据（不进 git）

完整 raw evidence / 日志 / handoff 在内部 3FS：`/hf3fs-jd/data/tmp/ascend-950pr-graphsafe-20261103/raw/`
（按 `raw/manifest.json` + `SHA256SUMS` 追溯）。本仓只保留小而可复现的最终数据。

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
