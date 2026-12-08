
## 数据有效性（2026-11-03 更正）

> ⚠️ 本目录 v11 数据（`metrics_graph_sweep.json` 等）是在**容量溢出态**测得的证据，**不可对外宣称性能**；详见根目录 `CORRECTION-20261103-capacity-overflow.md`。

- prefill：CAP_IMPACT 发现 99.8% dispatch 溢出（`tokens=512/topk=6, n=3072, C=572, cnt_max=747`），prefill 吞吐 / TTFT / 缓存率数字无效。
- decode：1.2% dispatch 溢出，decode 数字需重测后发布。
- 保留原因：作为缺陷证据与修复前基线；修复后（v12）将替换为重新测得的数据。
# benchmarks/ —— 小而可复现的最终数据

本目录只放最终版、体量小、可随 git 分发的 JSON/报告；大日志与完整 raw evidence **不进 git**。

| 文件 | 说明 |
|---|---|
| `metrics_graph_real.json` | graph 模式（静态 EP + 真实 engram + NPU graph）N=1..32 阶梯 |
| `metrics_eager_static_real.json` | eager-static 对照（仅 N=4/16 decode；prefill/TTFT 未测） |
| `metrics_graph_eplb1_n16.json` | eplb=1 的 N=16 单点对照（非稳态口径） |
| \`metrics_graph_sweep.json\` | **v11 口径 17 点 sweep**（N=1..32 步进 2，N=12/26 重测修正），sha256 \`92909aa02147154d667e77309219885a3f94284302c0def756a6d6c886acb7bd\`，与在线页 v11 同一份 JSON |
| `parity/` | engram host-vs-device parity 摘要（7 卡 PASS、maxdiff=0） |
| `static-opt/` | round3 安装态、A/B 决策 JSON、round3 结果报告、LEAD_DECISION 记录 |

口径与已知限制见 `deploy/docs/GRAPHSAFE.md` 与 `deploy/docs/RESULTS.md`。

大件（119MB raw evidence、完整日志、handoff 备份）在内部 3FS：
`/hf3fs-jd/data/tmp/ascend-950pr-graphsafe-20261103/raw/`（manifest.json + SHA256SUMS 可追溯）；
需要时按 `raw/manifest.json` 的条目核对 sha256 后取用。

## v13 正式发布（2026-11-03）

- metrics_graph_sweep.json = v13 正式发布 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned，sha256 a7914273fa6a3cc0d8b8f1cf728b7c6cf5597ae49c0273997f3c071e6a810e6e，partial=false）——安全容量正确数据，可引用。
- metrics_graph_sweep_v11_17pt_evidence.json = v11 17 点历史扫描（仅证据，不可引用；容量溢出态）。

## v13 数据失效（2026-11-04 更正）

- metrics_graph_sweep.json（v13 5 点）与全部 v13 性能数字：INVALID / 不可引用（decode 容量溢出态；见根目录 CORRECTION-20261104-v13-capacity-overflow.md）。
- 保留为证据，不删除；v13.1 安全容量 C=n 重测数据到件后替换。

## v13.1 正式发布（2026-11-04）

- metrics_graph_sweep.json = v13.1 正式发布 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned，sha256 3a99aab6bb0549a185d6c532653f0ebdac4d6d6c5c2af0ea943cefc6069ae3ef，partial=false；capacity_mode=legacy C=n，guard zero overflow）——可引用。
- metrics_graph_sweep_v13_invalid_evidence.json = v13 容量溢出态历史数据（仅证据，不可引用）。
