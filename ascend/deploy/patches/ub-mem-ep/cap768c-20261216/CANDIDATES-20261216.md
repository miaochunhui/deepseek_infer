# N=32 优化候选评估与排序（2026-12-16，cap768c 口径）

口径：8×950PR 单 EP8（4P+4P）、DeepSeek-V4.1-Flash-1214、nextn=0、tiered 静态缓存、gate5 graph direct wall、整节点 Decode tok/s = N×1000/decode_step_ms；非 SLA。所有候选都要求每 rank 容量门（capacity=0/pad=0/bad_meta=0）与服务恢复门；失败证据保留。

## 表 1：候选/基线对照与排序

| 序 | 候选/变更 | 可测假设 | N=32 同窗实测（A vs B；ABBA） | 容量/UB/正确性门 | 决策/边界 | 证据 |
|---:|---|---|---|---|---|---|
| 0 | 原始基线 `capfix-final`（C1+tier2，C=180/m=720，margin80） | — | `base5pt` A 均值 77.2055ms/414.48 tok/s；直接 N32 窗 A1 77.1334、A2 76.9315（drift 0.262%）；C1 自身有容量风险 | 不可作干净基线：直接 N32 窗 A1 rank4 N=32 `capacity=3`（CAP 7/8） | 基线容量档保留作失败证据；后续基线用同容量安全布局（row 5） | `p2/p2-cap768c-impl/REPORT-baseN32-20261216-170507.md`、`REPORT-base5pt-20261216-164739.md` |
| 1 | C1（recv_meta 有效行重写 + tiered 静态缓存） | 减少无效行搬运/枚举，固定静态几何 | C1 作为前序基线：C1→C2 窗 A_mean 77.22085ms/414.396 tok/s；C1 自身 screen/ABBA 见报告 | 容量在旧 C=180 档有统计风险；M2/M4 旧几何通过 | 已采纳为基线内核；需叠加容量安全档 | `p2/p2-c2-impl/REPORT.md`、`p2/p2-c1-impl/` |
| 2 | C2（`dispatch_meta` 单 block SIMT，160 线程） | 把 2n 次 GM 读+串行扫描并行分类/直方图/稳定散布，降低每步元数据开销 | C1→C2（N=32 ABBA `abba-20261216-104557`）：A_mean 77.22085→B_mean 71.92580ms，Δ −5.29505ms（−6.857% step），整节点 414.396→444.903 tok/s（+7.362%）；driftA 0.5355ms(0.696%)、driftB 0.2738ms(0.38%)（按严格相对 drift≤0.5% 需披露 driftA 超带） | 四臂 CAP 8/8 PASS；M2/M4 cap768c 窗 PASS（C2 部分在 hpp 内）；真实模型 parity diverse 相对门通过 | 保留为核心优化（+7.36% tok/s）；严格预注册 drift 需与最终 cap768c 直接窗联合解读 | `p2/p2-c2-impl/REPORT.md`、`abba-20261216-104557/` |
| 3 | C2b（`dispatch_prep` 并行化） | 并行准备/填充派发表，减少调度阶段串行 | C2→C2b 在 cap768c 几何 ABBA `cap768cabba-20261216-163133`：A_mean 72.52335→B_mean 69.99675ms，Δ −2.52660ms（−3.4838% step），整节点 441.237→457.164 tok/s（+3.6096%）；driftA 0.1791ms(0.247%)、driftB 0.1215ms(0.174%)（≤0.5% 带内） | 四臂 CAP 8/8 PASS；cap768c M2/M4 PASS（UB_M2 worst_err 0.02240，UB_M4 8/8；capacity=0）；parity diverse N=4/8/16/32 capacity=0（相对门 POSTHOC_RELATIVE_PASS） | 保留为最终内核增量（+3.61% tok/s，drift 达标） | `p2/p2-cap768c-impl/REPORT.md`、`cap768cabba-20261216-163133/` |
| 4 | C3（combine_prep chunk 稳定分组） | 用固化 chunk 分组减少 combine_prep 重排 | A=C2b 69.3864ms/461.19 vs B=C3 69.2720ms/461.95，Δ0.1144ms（0.165%） | 两臂 CAP 8/8 PASS | 噪声级，不保留 | `DISK-FULL-AND-ABBA-STATE-20261215.md` 13:18 条 |
| 5 | C4（combine_final persistent grid-stride，py 传块数 min(T×ntiles,56)） | 减少 combine_final 尾部启动/扫描开销 | A=C2b 69.7481ms/458.79 vs B=C4 69.2944ms/461.80，Δ0.4537ms（+0.65% tok/s） | 两臂 CAP 8/8 PASS；未做完整 M2/M4/parity 门 | 收益小、未完成门禁；不合并到最终候选 | `DISK-FULL-AND-ABBA-STATE-20261215.md` 13:30 条 |
| 6 | 容量安全修复 cap768c（T≤4 cap6、T≤8 default、T≤16 default40、17≤T≤32 margin124；kMaxRecv=896/out_pack=45,056B/预算160KiB） | 真实路由相关性使固定桶 C 溢出；上调 T=16/32 余量并扩容接收缓冲 | 与容量安全 C1 基线直接 N=32 ABBA `c1vsfin-20261216-172042`：A_mean 77.44840→B_mean 70.23200ms，Δ −7.2164ms（−9.3177% step），整节点 413.178→455.633 tok/s（+10.275%）；driftA 0.213%、driftB 0.259%（≤0.5%） | 四臂 CAP 8/8 PASS、形状 [16,16,16]；M2/M4 PASS；parity diverse 四 N capacity=0、相对门通过；静态布局 149,472B ≤160KiB（余 14,368B）、pack_ub 12,576B；host verify PASS | **最终采用**（强制容量安全 + 性能提升）；原始 C=180 基线不可用（capacity=3） | `p2/p2-cap768c-impl/REPORT.md`、`p2/p2-c1-cap768c-impl/REPORT-c1vsfin-20261216-172042.md` |
| 7 | MTP/verify 与 UB_MEM 流式化（未实施） | 推测可从更大并发/验证吞吐获收益；UB 流式化降低静态占用 | 无实测（nextn=0；当前只验证 C1/C2/C2b/cap768c） | 未做容量/UB/正确性门 | 暂缓：需要 draft 模型/verify 容量与 UB 预算重做，且当前已取得 N=32 可复核提升；不纳入本轮最终候选 | `p2/p2-mtp-experiment/`、`p2/p2-capacity-remediation-plan/REPORT.md` |

## 结论（排序）
1. 最终候选：`capfix-c2b-cap768c`（C1+C2+C2b+容量安全档），相对容量安全 C1 基线 N=32 步耗 −9.32%、整节点 +10.28%（同窗 ABBA，四臂容量全过、drift 带内）；相对旧 C1 基线（分窗）C2 +7.36% tok/s、C2b 再 +3.61% tok/s。
2. 中间候选：C2、C2b 均保留在最终候选中；C3 噪声级弃用；C4 +0.65% 未过完整门禁，不合并；MTP/verify 与流式化未实测，暂缓。
3. 容量档 cap768c 是最终候选的必要组成部分（原基线 C=180/m=720 在直接 N=32 窗出现 rank4 capacity=3；T=16 C=93 在真实 parity 出现 capacity=1）。

## 未闭合
- N≤16 回归窗口 `c1nle16-20261216-173624` 已完成：N=1 哨兵 OK、N=8/16 BENEFIT（+4.12%/+7.10% tok/s）、N=4 双 pair B 更快但 driftB 1.837% 超带（DRIFT_FAIL，非 REGRESSION）；详细见 `p2/p2-c1-cap768c-impl/REPORT-c1nle16-20261216-173624.md`。设备逐字节 parity 已关闭：`dispatchparity-20261216-175730` PASS（11 cases/50 outputs/4 arms，逐字节一致，prod cache 0；报告 `p2/p2-cap768c-device-parity/REPORT-dispatch-parity-20261216-175730.md`）。N=32 新 trace 已关闭：`cap768ctrace-20261216-182400` PASS（dispatch_prep 0.604、dispatch_meta 0.400、recv_meta 1.897、combine_final 2.710 ms/step；main stream 55.01→42.86ms，span/2 83.08→71.34ms；报告 `p2/p2-cap768c-trace/REPORT-trace-20261216-182400.md`）。仍未闭合：N=4 干净复跑（可选）、最终服务验收与页面新数据正式发布（需授权/门）。
