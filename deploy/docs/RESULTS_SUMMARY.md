# RESULTS SUMMARY（一页）

- **平台**：7×Ascend 950PR，PCIe 互联无 UB；DeepInfer 上游 `BASE_COMMIT.txt` + 本仓 5 件补丁。
- **Graph-safe 可用**：decode NPU graph capture 7/7 rank PASS；engram 真实 device-only fetch 与 host 逐 case maxdiff=0。
- **round3 静态 EP（adopted）**：decode N16 **+8.7%**、N32 **+13.8%**（min +15.2%）；prefill **+225~228%**；
  TTFT 批墙钟 **−47~−55%**；相对旧基线（v8/round2 前）整体提升显著。
- **严格门槛**：median≥+15% 差 1.22pp → `AB3_DECISION=REJECT`；Lead `ADOPT(override)` 采纳为 v9 口径（如实标注）。
- **已知限制**：N=64 capture HCCL 250s 超时；e2e token 对比 inconclusive；7 卡 PCIe 特定机型。
- **复现**：`deploy/docs/RESULTS.md` + `deploy/scripts/`；原始日志/证据在内部 3FS（指针见 `benchmarks/NOTES.md`）。
- **在线页面**：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f.html
