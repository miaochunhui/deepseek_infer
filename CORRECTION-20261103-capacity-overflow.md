# CORRECTION 2026-11-03：v11 基准数字因容量溢出失效

<!-- CORRECTION-STATUS-BEGIN -->
---
correction_id: 2026-11-03-capacity-overflow
status: SUPERSEDED
superseded_by: CORRECTION-20261104-v13-capacity-overflow.md
safe_to_cite: none (v13 invalid; see 2026-11-04 correction)
v13_update_status: applied
auto_update: deploy/scripts/update_v13_benchmarks.py --repo . --sweep <v13_sweep.json> --apply
checklist: deploy/docs/V13_UPDATE_CHECKLIST.md
---
CORRECTION_STATUS: superseded-by-20261104
<!-- CORRECTION-STATUS-END -->



> 状态：**SUPERSEDED（v13 已发布；v11 数字仅历史/不可引用）。原记录：**已确认（无 GPU 复核 + 运行时 loud 报错 + CAP_IMPACT 分析）**。本仓 v11 相关性能数字（含
> `metrics_graph_sweep.json` / `RESULTS.md` / `RESULTS_SUMMARY.md` / README 中的 prefill、decode、TTFT 数字）
> **不可引用**；对外以修复后重测（v12 更正页）为准。

## 1. 事件

- 2026-11-03 18:2x，在 7×950PR 上用 `examples/p4_capimpact_strict.py`（7 rank）做容量影响诊断。
- 运行中出现 **loud 容量溢出**（未被静默截断，代码按设计抛错）：
  ```
  RuntimeError: MegaMoEPCIeBuffer 容量/位置溢出（不允许静默截断）:
    capacity_overflow=80..175 pad_overflow=0 cap_mode=stat cap_override=0 world=7
    last_capacity=572 last_n=3072 last_m_rows=15361 last_tokens=512 last_topk=6
    last_num_experts=420 last_is_decode=False cnt_max=652..747 last_cnt=[710, 424, 365, 376, 387, 402, 408] ...
  ```
  （`deepinfer/mega_moe_pcie.py:243 check_capacity_overflow(raise_on_overflow=True)`；
  证据：`/home/mch/dev/bench-noub/megamoe-pcie/p4/g2f/strict.log`、`strict_static.log`、
  `ev_mega/`、`ev_static/` 事件 dump、`capimpact_*.log`。）
- 关键量：prefill 长序列 `tokens=512, topk=6 → n=3072`，`world=7`，统计容量 `C=min(n, ceil(mean+6σ)+16)=572`
  （mean = n/world ≈ **438.9** 行/peer）；实测 **cnt_max 最高 747**（超容量 175 行，约 +30.6%），
  单事件 capacity_overflow 80–175。

## 2. CAP_IMPACT 分析结论（Lead 提供，2026-11-03）

- **`CAP_IMPACT verdict=OVERFLOW_FOUND`，22/22 配置命中**（不是个别形状/偶然事件）。
- **prefill：99.8% 的 dispatch 溢出**（长 prefill/大 batch 下 `C=572` 明显不足；per-dest 计数右尾远超标称 margin）。
- **decode：1.2% 的 dispatch 溢出**（低概率但真实存在；decode 数字受轻微影响）。
- `static` 与 `mega` 两条路径均有 `per_dest_mean` 超容量证据；本次统计为 **超容量计数**，
  不是静默丢行（代码 loud 报错），但**已测性能数字的语义不再成立**。

## 3. 影响

- **v11 页面与本仓 v11 数字不可引用**：prefill 吞吐/缓存率/TTFT/decode 各档均可能在"溢出态"下测得；
  其中 prefill 相关数字（99.8% 溢出）**无效**，decode 数字（1.2% 溢出）也需重测。
- 在线页将发布 **v12-correction 更正版**（由 page-v7 执行）；本仓保留 v11 数据文件作为**证据**，
  但不得作为性能宣称。README/RESULTS_SUMMARY 顶部与 `benchmarks/NOTES.md` 已加警示。

## 4. 修复计划（按优先级）

1. **prefill：动态 per-peer count + 变长 all_to_all**（A2A-V），不再用单一 `C` 兜住最坏形状；
   把每 peer 实际行数在 device 侧统计后切片发送，去掉 `C` 对 prefill 长尾的约束。
2. **decode：容量安全 + loud 检测**（保持 counters/断言；按 decode 实际分布重算 C 与 margin，
   目标 overflow=0；溢出时 loud 失败而不是继续计时）。
3. **alignment/布局优化**（P5A 探针：align 256→64/32 让单层 cast L1 时间 0.4725→0.0890 ms，**5.31x**，
   待静态 EP 全链路验证后再合入）。
4. 修复后重跑 7 卡 parity + graph capture + 10/17 点 sweep，发布 v12 数字。

## 5. 复现与数据位置（内部）

- 诊断日志/事件：`/home/mch/dev/bench-noub/megamoe-pcie/p4/g2f/`（`strict*.log`、`ev_*/`、`capimpact_*.log`）
- 触发代码：`examples/p4_capimpact_strict.py`（7 rank）；运行时检查：`deepinfer/mega_moe_pcie.py:243`
- 本仓 v11 数据：`benchmarks/metrics_graph_sweep.json` 等——**仅证据，不作发布**。

## v13 取代记录（2026-11-03 正式发布）

- v13 sweep：benchmarks/metrics_graph_sweep.json，sha256 a7914273fa6a3cc0d8b8f1cf728b7c6cf5597ae49c0273997f3c071e6a810e6e（5 点典型工况，variant=5pt_bucket_aligned，partial=false）。
- N=16 prefill 1287.9 tok/s/rank、decode 290.7 tok/s/GPU（18.17 tok/s/user）、TTFT_est 1235 ms；N=32 prefill 1294.2 tok/s/rank、decode 435.8 tok/s/GPU。
- 口径：prefill 动态 per-peer count + invalid 行均衡；decode stat 容量 6σ+16；loud 安全网；环境档 refbench；5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。与 v11 差异：v11 为容量溢出态（prefill 99.8%/decode 1.2% dispatch 溢出），其数字仅历史/不可引用；v13 为修复后安全容量数据，可引用。
