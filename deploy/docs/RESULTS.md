> WARNING 更正（2026-11-04）：v13 数据不可引用（decode 容量溢出态），以 v13.1 重测为准。
> 详见根目录 CORRECTION-20261104-v13-capacity-overflow.md。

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

## Graph sweep（v13 正式发布：5 点典型工况 N=1,4,8,16,32）

| N | decode tok/s/GPU | decode tok/s/user | prefill tok/s/rank | TTFT_est ms |
|---|---|---|---|---|
| 1 | 77.3 | 77.29 | 1651.9 | 70 |
| 4 | 137.7 | 34.41 | 2656.7 | 172 |
| 8 | 195.1 | 24.38 | 1591.1 | 519 |
| 16 | 290.7 | 18.17 | 1287.9 | 1235 |
| 32 | 435.8 | 13.62 | 1294.2 | 2422 |

源：benchmarks/metrics_graph_sweep.json（v13；sha256 a7914273fa6a3cc0d8b8f1cf728b7c6cf5597ae49c0273997f3c071e6a810e6e；variant=5pt_bucket_aligned；partial=false；repeats=3，out_tokens=16，eplb=0）。

口径：prefill 动态 per-peer count + invalid 行均衡；decode stat 容量 6σ+16；loud 安全网；环境档 refbench；5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。与 v11 差异：v11 为容量溢出态（prefill 99.8%/decode 1.2% dispatch 溢出），其数字仅历史/不可引用；v13 为修复后安全容量数据，可引用。


## eplb=1 对照（N=16 单点，非稳态）

见 `benchmarks/metrics_graph_eplb1_n16.json`（稳态 eplb=0 为发布口径；eplb=1 仅对照）。

## 大件证据（不进 git）

完整 raw evidence / 日志 / handoff 在内部 3FS：`/hf3fs-jd/data/tmp/ascend-950pr-graphsafe-20261103/raw/`
（按 `raw/manifest.json` + `SHA256SUMS` 追溯）。本仓只保留小而可复现的最终数据。
