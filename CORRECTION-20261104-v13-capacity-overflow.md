# CORRECTION 2026-11-04：v13 数据失效（decode 容量溢出）

---
correction_id: 2026-11-04-v13-capacity-overflow
status: ACTIVE
safe_to_cite: none (v6 historical only; v13 invalid)
v131_update_status: pending (waiting device recovery)
auto_update: deploy/scripts/update_v131_benchmarks.py
supersedes: CORRECTION-20261103-capacity-overflow
---
CORRECTION_STATUS: active

## 1. 事件

v13 生产配置（静态 EP 安全版）在 decode 阶段存在**真实容量溢出**，guard 已证实；v13 页面与仓内全部 v13 数字
是在**静默截断态**测得的，不可引用。v13.1（安全容量 C=n）重测因设备 FlashMLA 图捕获故障暂缓。

## 2. 证据（2026-11-04 现读，路径 = bench-noub/megamoe-pcie/p4/）

- cap_diag（cap_diag/diag.log）：
  STATIC_CAP_NONCAP n=192 C=73 slack=21/22/23 tokens=32 decode=True layer=-1
  （decode n=192 时 per-peer 计数贴着容量 C=73，slack 最低 21；NONCAP 表示计数不落在容量内）
- guard_prod（guard_prod/guard.log，00:16:46）：
  STATIC_EP_OVERFLOW detected in decode replay: [{'capacity': 29, ...}] / capacity 28 多条；
  随后 model_runner.py:364 抛 RuntimeError("STATIC_EP_OVERFLOW loud abort (no silent truncation)")。
  即生产 guard 捕获到 decode 累计溢出 29。
- v13.1 重测暂缓（v131_measure2/v131b.log，01:35:58）：
  ACLRT error (vendor/FlashMLA/csrc/ascend_kernels/prefill/sparse/.../kernel_body.h:1697): (null) (code 107027)
  NPUGraph ERROR — capture failed；V131_GRAPH=0（无成功图，未产生可发布数据）。

## 3. 影响

- v13 全部数字不可引用：页面 v13、仓内 README v13 行、RESULTS/RESULTS_SUMMARY v13 段、benchmarks/metrics_graph_sweep.json（v13 5 点）。
- 数据保留为证据并标记 invalid（不删除）；v13 之前的 v11 亦不可引用（本仓已有 2026-11-03 更正记录）。
- 当前可引用历史数据仅 v6 口径（更早）；v13.1 重测前不发布新数字。

## 4. 状态

- 本更正状态：ACTIVE（safe_to_cite: none；仅 v6 历史）。
- v13.1 重测：pending（等待设备 FlashMLA 图捕获故障恢复；恢复后按安全容量 C=n 重跑 5 点）。
- 取代关系：本更正取代 CORRECTION-20261103（v11 容量溢出）；v13.1 发布后再由新记录取代本文件。

## 5. 后续

1. 设备恢复后先 smoke（graph capture 7/7 且 overflow=0），再按安全容量 C=n 重跑 5 点典型工况。
2. 发布 v13.1：更新 README/RESULTS/RESULTS_SUMMARY/sweep JSON/MANIFEST，将本更正标记 SUPERSEDED。
3. 同步在线页面 v13.1 更正版（page-v7）；仓内数字与页面同源 sha 必须一致。
