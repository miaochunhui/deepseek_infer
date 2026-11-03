# benchmarks/ —— 小而可复现的最终数据

本目录只放最终版、体量小、可随 git 分发的 JSON/报告；大日志与完整 raw evidence **不进 git**。

| 文件 | 说明 |
|---|---|
| `metrics_graph_real.json` | graph 模式（静态 EP + 真实 engram + NPU graph）N=1..32 阶梯 |
| `metrics_eager_static_real.json` | eager-static 对照（仅 N=4/16 decode；prefill/TTFT 未测） |
| `metrics_graph_eplb1_n16.json` | eplb=1 的 N=16 单点对照（非稳态口径） |
| `metrics_graph_sweep.json` | round3 采纳后 graph sweep（10 点：N=1,2,4,6,8,10,12,14,16,18） |
| `parity/` | engram host-vs-device parity 摘要（7 卡 PASS、maxdiff=0） |
| `static-opt/` | round3 安装态、A/B 决策 JSON、round3 结果报告、LEAD_DECISION 记录 |

口径与已知限制见 `deploy/docs/GRAPHSAFE.md` 与 `deploy/docs/RESULTS.md`。

大件（119MB raw evidence、完整日志、handoff 备份）在内部 3FS：
`/hf3fs-jd/data/tmp/ascend-950pr-graphsafe-20261103/raw/`（manifest.json + SHA256SUMS 可追溯）；
需要时按 `raw/manifest.json` 的条目核对 sha256 后取用。
