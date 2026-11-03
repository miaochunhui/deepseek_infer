> v13.1 已正式发布（2026-11-04）：v13.1 为安全容量 C=n + guard zero overflow 的正确数据，可引用；v13 数字为容量溢出态历史证据，不可引用。

> ✅ v13 已正式发布（2026-11-03）：v13 为安全容量正确数据，可引用；v11 数字为容量溢出态历史数据，不可引用。

# RESULTS SUMMARY（一页）

- **平台**：7×Ascend 950PR，PCIe 互联无 UB；DeepInfer 上游 `BASE_COMMIT.txt` + 本仓 5 件补丁。
- **Graph-safe 可用**：decode NPU graph capture 7/7 rank PASS；engram 真实 device-only fetch 与 host 逐 case maxdiff=0。
- **round3 静态 EP（adopted）**：decode N16 **+8.7%**、N32 **+13.8%**（min +15.2%）；prefill **+225~228%**；
  TTFT 批墙钟 **−47~−55%**；相对旧基线（v8/round2 前）整体提升显著。
- **严格门槛**：median≥+15% 差 1.22pp → `AB3_DECISION=REJECT`；Lead `ADOPT(override)` 采纳为 v9 口径（如实标注）。
- **已知限制**：N=64 capture HCCL 250s 超时；e2e token 对比 inconclusive；7 卡 PCIe 特定机型。
- **复现**：`deploy/docs/RESULTS.md` + `deploy/scripts/`；原始日志/证据在内部 3FS（指针见 `benchmarks/NOTES.md`）。
- **在线页面**：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f.html

## v13.1（正式发布，安全容量 C=n，当前口径）

- 数据：benchmarks/metrics_graph_sweep.json（v13.1；sha256 3a99aab6bb0549a185d6c532653f0ebdac4d6d6c5c2af0ea943cefc6069ae3ef；5 点典型工况，variant=5pt_bucket_aligned；partial=false）。
- N=16 prefill 1288.0 tok/s/rank、decode 240.0 tok/s/GPU（15.00 tok/s/user）、TTFT_est 1247 ms；缓存 N/A。
- N=32 prefill 1290.0 tok/s/rank、decode 300.4 tok/s/GPU。
- 口径：安全容量 decode C=n（legacy 容量模式）+ prefill 动态 per-peer + 变长 a2a + invalid 行修复 + loud guard （zero overflow）+ 环境档 refbench fast + 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。

## v13（已失效，仅历史证据），安全容量正确数据，当前口径）

- 数据：benchmarks/metrics_graph_sweep.json（v13；sha256 a7914273fa6a3cc0d8b8f1cf728b7c6cf5597ae49c0273997f3c071e6a810e6e；5 点典型工况，variant=5pt_bucket_aligned；partial=false）。
- N=16 prefill 1287.9 tok/s/rank、decode 290.7 tok/s/GPU（18.17 tok/s/user）、TTFT_est 1235 ms；缓存 N/A。
- N=32 prefill 1294.2 tok/s/rank、decode 435.8 tok/s/GPU。
- 口径：prefill 动态 per-peer count + invalid 行均衡；decode stat 容量 6σ+16；loud 安全网；环境档 refbench；5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。与 v11 差异：v11 为容量溢出态（prefill 99.8%/decode 1.2% dispatch 溢出），其数字仅历史/不可引用；v13 为修复后安全容量数据，可引用。

## v11 sweep（17 点，与在线页同一份 JSON）——⚠️ 已作废，数字不可引用（容量溢出态）

- 数据：\`benchmarks/metrics_graph_sweep.json\`（sha256 \`92909aa02147154d667e77309219885a3f94284302c0def756a6d6c886acb7bd\`；N=1..32 步进 2 共 17 点；N=12/26 已重测修正；repeats=3，out_tokens=16，eplb=0）。
- **N=16 现算值**：prefill **1584.1 tok/s/rank**（agg7 11088.5）；decode **283.4 tok/s/GPU**（agg7 1983.7）、decode 吐字 **17.71 tok/s/user**；TTFT_est（推导）**1016 ms**；缓存命中率 N/A。
- 口径与在线页 v11 一致（页面 user 版 17 点；dev 版无性能数字）。
