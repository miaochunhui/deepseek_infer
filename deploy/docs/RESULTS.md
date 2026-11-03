# RESULTS —— round3（v9 数据口径）实测结果

> 来源：`benchmarks/` 下 JSON（sha256 见根 `MANIFEST.json`）；口径与已知限制见 `GRAPHSAFE.md`。
> 本仓数字经 Lead `LEAD_DECISION = ADOPT (override)` 采纳为 v9 数据口径（对外 v10 页面引用）。

## A/B（round3：旧静态 EP → 采纳版，graph 模式，seqs=16/32，repeats=5，丢首样本，eplb=0）

| N | decode 前 ms/步 | decode 后 ms/步 | 增益(median) | 增益(min) | 前 tok/s/GPU | 后 tok/s/GPU | prefill 变化 | TTFT 批墙钟 |
|---|---|---|---|---|---|---|---|---|
| 16 | 60.500 | 55.228 | **+8.7%** | +9.2% | 264.5 | 289.7 | **+227.7%** | 5969.6→3157.4 ms（−47.1%） |
| 32 | 95.672 | 82.491 | **+13.8%** | +15.2% | 334.5 | 387.9 | **+224.9%** | 9085.9→4117.7 ms（−54.7%） |

- 严格规则 `AB3_DECISION = REJECT`（median ≥+15% 差 1.22pp）；**LEAD_DECISION = ADOPT(override)**，依据：
  decode 回归消除（round2 N16 −9.4% → +8.7%）、N32 接近/达线、prefill 3.2x、TTFT 减半、parity/capture 全 PASS。
- 正确性：`STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7`；溢出 loud drill PASS；capture 7/0。

## Graph sweep（round3 采纳后，v11 口径：N=1..32 步进 2 共 17 点，repeats=3，out_tokens=16）

| N | decode tok/s/GPU | decode tok/s/user | prefill tok/s/rank | TTFT_est ms |
|---|---|---|---|---|
| 1 | 77.9 | 77.93 | 29515 | 16.1 |
| 2 | 102.7 | 51.34 | 7081 | 46.3 |
| 4 | 141.1 | 35.26 | 3106 | 150.7 |
| 6 | 158.1 | 26.35 | 1770 | 360.0 |
| 8 | 192.8 | 24.11 | 1978 | 425.7 |
| 10 | 217.5 | 21.75 | 1987 | 524.0 |
| 12 | 240.6 | 20.05 | 1772 | 693.4 |
| 14 | 273.8 | 19.56 | 1803 | 788.9 |
| 16 | 283.4 | 17.71 | 1584 | 1016.0 |
| 18 | 306.6 | 17.03 | 1713 | 1056.7 |
| 20 | 320.1 | 16.00 | 1741 | 1153.8 |
| 22 | 328.9 | 14.95 | 1623 | 1354.5 |
| 24 | 341.3 | 14.22 | 1692 | 1417.5 |
| 26 | 355.0 | 13.65 | 1713 | 1515.5 |
| 28 | 374.7 | 13.38 | 1645 | 1691.8 |
| 30 | 377.4 | 12.58 | 1672 | 1784.4 |
| 32 | 379.1 | 11.85 | 1578 | 2011.5 |

源：\`benchmarks/metrics_graph_sweep.json\`（sha256 92909aa02147154d667e77309219885a3f94284302c0def756a6d6c886acb7bd；mode=graph_sweep；generated_at=2026-11-03 14:06:45 +0800；repeats=3；N=[1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32] 共 17 点；与 v11 在线页同一份 JSON）
## eplb=1 对照（N=16 单点，非稳态）

见 `benchmarks/metrics_graph_eplb1_n16.json`（稳态 eplb=0 为发布口径；eplb=1 仅对照）。

## 大件证据（不进 git）

完整 raw evidence / 日志 / handoff 在内部 3FS：`/hf3fs-jd/data/tmp/ascend-950pr-graphsafe-20261103/raw/`
（按 `raw/manifest.json` + `SHA256SUMS` 追溯）。本仓只保留小而可复现的最终数据。
