# static-opt task-9 第三轮 GPU 窗口结果（2026-11-03，7 卡已复位后）

## 0. 结论（最终裁决：LEAD_DECISION = ADOPT，round3 作为 v9 数据口径）
- **parity 新判据：PASS**（7/7 rank；overflow loud drill PASS）
- **graph capture：PASS**（A/B before/after 均 All graph capturing finished ×7，capture failed=0）
- **A/B（seqs=16,32、repeats=5、丢首样本、eplb=0、graph）：**
  - N=16 decode_step 60.500ms -> **55.228ms（+8.7%，min 口径 +9.2%）**，tok/s/GPU 264.5->289.7
  - N=32 decode_step 95.672ms -> **82.491ms（+13.8%，min 口径 +15.2%）**，tok/s/GPU 334.5->387.9
  - prefill_tok/s/rank N16 489.0 -> **1602.5（+227.7%）**；N32 490.9 -> **1594.8（+224.9%）**
  - TTFT 批墙钟 N16 5969.6->3157.4ms（-47.1%）；N32 9085.9->4117.7ms（-54.7%）
- 按"decode median 增益 >= +15%（N16 或 N32）"严格规则：N16=8.71%、N32=13.78% -> **AB3_DECISION=REJECT（差 1.22pp）**；
  但 **min 口径 N32=+15.2% 已过线**，且 N=16 从第二轮 -9.4% 修复为 +8.7%（回归已消除）。
- **建议：作为 v9 数据口径 adopt**（decode 回归已修复、N32 接近/达线、prefill 3.2x、TTFT 减半、两个 correctness 修复保留）；
  报告需标注"N32 decode +13.8%（median）/+15.2%（min-based），N16 +8.7%"。最终由 Lead 决定。
- **LEAD_DECISION = ADOPT（override，2026-11-03，Lead 裁决）**：
  reasons = decode 回归消除（N16 **+8.7%**、N32 **+13.8%(median)/+15.2%(min)**）、prefill **+225~228%（3.2x）**、
  TTFT **-47~-55%**、parity/capture 全 PASS、GPU 窗口 6 次健康快照全 7/7 OK；
  严格规则 median≥+15% 差 **1.22pp** 记入报告口径，**不算阻塞**。
  => round3 作为 **v9 数据口径**；安装态保持不变（static 5058d409… / v3 3a200487…）；a5 同步由 a5-pack 执行。

## 1. 窗口执行记录（健康门逐阶段快照，全程 0 Alarm）
| 阶段 | 内容 | 判定行 |
|---|---|---|
| #0 | GPU_OWNER acquire + health | 7/7 OK, alarm=0 |
| #1 | revert 旧基线 + A/B before | REVERT PASS sha_diff=0（67caf51a/bea7e88d）；AB3_RUN PASS；capture 7/0 |
| #2 | install round3（--with-v3-fix） | INSTALL PASS ts=20261103-123805；static 5058d409 / v3 3a200487 |
| #3 | A/B after（A3: CAP=stat 6σ+16, LEAN=1, NOZERO=0） | AB3_RUN PASS；capture 7/0 |
| #4 | 7 卡 parity + 溢出 drill | **STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7**；drill 全 PASS |
| #5 | AB3 report | AB3_DECISION=REJECT(median>=15% 未达)；N16 +8.71% / N32 +13.78%（min +15.2%） |
| #6 | final health + GPU_OWNER=free | 7/7 OK, alarm=0；GPU_OWNER=free |

## 2. 判定行（原文）
```
AB3_ROW N=16 before_med=60.500ms after_med=55.228ms gain_med=+8.7% before_min=59.812ms after_min=54.288ms gain_min=+9.2% tok/s/GPU 264.5->289.7 prefill 489.0->1602.5 (+227.7%)
AB3_ROW N=32 before_med=95.672ms after_med=82.491ms gain_med=+13.8% before_min=95.038ms after_min=80.600ms gain_min=+15.2% tok/s/GPU 334.5->387.9 prefill 490.9->1594.8 (+224.9%)
AB3_DECISION verdict=REJECT parity_pass=1 decode_gain_ok=False(>=15%) prefill_ok=True(>=-5%) N16_recovery_vs_round2=-9.4%->8.71%
STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7
PARITY_DRIVER verdict=PASS log=/home/mch/dev/bench-noub/static-opt/parity_20261103-124223.log
STATIC_OVERFLOW_DRILL check_after / strict_in_dispatch 全部 PASS（capacity_overflow=10 loud 捕获）
AB3_CAPTURE finished_lines=7 failed_lines=0（before 与 after 各一次）
```
- 原始样本（ms，repeats=5；首样本为进程级一次性开销，报告丢弃首样本后取 median/min）：
  - N16 before raw=[158.6, 60.3, 60.7, 59.8, 61.6] kept=[60.269,60.731,59.812,61.55] -> med 60.500 / min 59.812
  - N16 after  raw=[137.9, 55.2, 57.0, 54.3, 55.3] kept=[55.15,56.956,54.288,55.306] -> med 55.228 / min 54.288
  - N32 before raw=[177.4, 95.7, 95.6, 95.0, 96.4] kept=[95.719,95.625,95.038,96.381] -> med 95.672 / min 95.038
  - N32 after  raw=[145.5, 82.7, 84.8, 80.6, 82.3] kept=[82.719,84.806,80.6,82.262] -> med 82.491 / min 80.600

## 3. 最终安装态（保留 round3 新版；供 v9 口径）
- static: /home/mch/dev/DeepInfer/deepinfer/pcie_ep_static.py
  sha256=5058d409ea52688c636963de5ea99f604c184a91fff4cac2d306bdd9dcaf5c1f  md5=af6d57234fba4f72a3e3e06e29bf89e5
- v3: /home/mch/dev/DeepInfer/deepinfer/pcie_ep.py
  sha256=3a2004874fefe5c7f889bc54788583e5d9e301cd0bf64dd3e9e565059b9b678b  md5=bba2d14f3213c6ae10518aff72d8c670（含排序键 stride 修复）
- 备份（回滚点，manifest.20261103-123805.json）：
  old static sha256=67caf51a6ce7a03a91d51bbf3c1d74bf45e28260dc943f529b238a24e719486a -> handoff-patches/pcie_ep_static.py.orig.20261103-123805
  old v3     sha256=bea7e88d5498b9c0bb47c5a4c3934dbb6daf942f33ce1718b55419e4c0f2ae66 -> handoff-patches/pcie_ep.py.orig.20261103-123805
- 安装/回滚：install_pcie_ep_static.sh --install --with-v3-fix / --revert manifest.20261103-123805.json
- 运行 env（A3）: DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0
  （默认 CAP_SIGMA=6 CAP_MARGIN=16 OVERFLOW_WATCH=1 ARGSORT_FLOAT=0）
- verify：VERIFY verdict=PASS（4 文件 sha256 与 manifest 一致）；GPU_OWNER=free；无进程/端口空。

## 4. 本轮代码变更（第三轮）
1) 容量默认 8σ+32 -> 6σ+16：N16 C 74->51、N32 99->73、prefill T512 627->572；二项尾概率 worst=1.58e-11。
2) overflow-watch 8 kernel/层 -> accumulated-max ~4 kernel/层（cap=max(cnt-C)、pad=max(psum[-1])；host 对比 m_pad 上界）。
3) combine rev 用 empty（perm 置换必写满；NOZERO=0 时保留旧语义）。
4) A/B 驱动 repeats=5 + 丢首样本（run_ab_round3.sh / ab_report_round3.py）；graph-safe AST 检查；NPU 健康门。

## 5. GPU 窗口健康快照（保留，6 次，全部 7/7 Health=OK、Alarm=0）
- /home/mch/dev/bench-noub/static-opt/round3_window/health_00_20261103-123237.txt（窗口开始，npu-smi info；首条 -t health 命令用法提示）
- health_01_20261103-123243.txt（revert 旧基线前）
- health_02_before_install_20261103-123803.txt（install round3 前）
- health_03_before_after_20261103-123803.txt（A/B after 前）
- health_04_before_parity_20261103-124221.txt（parity 前）
- health_05_final_20261103-124315.txt（窗口结束，GPU_OWNER=free）
- 拷贝：/home/mch/dev/bench-noub/static-opt/evidence-round3/window/health_*.txt

## 6. 证据路径
- /home/mch/dev/bench-noub/static-opt/round3_window/（每阶段日志 + 6 次 health 快照）
- /home/mch/dev/bench-noub/static-opt/evidence-round3/window/（同上拷贝 + ab3_before/after/report JSON）
- parity：/home/mch/dev/bench-noub/static-opt/parity_20261103-124223.log
- 本报告 + 安装态清单：/home/mch/dev/bench-noub/static-opt/20261103-static-opt-round3-results.md