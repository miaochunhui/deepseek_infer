# C2b（dispatch_prep 槽写并行化）N=32 decode 优化（2026-12-16）

- 目标：8×950PR 单 EP8 / DeepSeek-V4.1-Flash-1214 的 N=32 decode 速度；候选基于 C1+C2 头（`de9f2238…`）仅改 `UB_IMPL_TN_DISP_PREP` 块（+22/−30 行；见 `dispatch-prep-parallel-20261216.patch`）。
- 改动：`ub_tn_dispatch_prep_kernel` 原由 block0 串行写全部 n 条 route 的 slot tail/rem 数组、其余 56 个 block 只复制 payload；现改为各 block 按 `r=block_idx; r<n; r+=num_blocks` 自己完成所属 route 的 slot/rem 写入 + payload 复制（每 route 恰好一次、无跨 block 依赖、slot 语义逐字段相同）。
- 本地验证：host 等价仿真 `sim_c2b_equiv.py`（200 runs × 13 个 n 配置=2600 cases，含 n=1/6/12/24/48/55/56/57/96/112/168/191/192、随机 lex/权重、board 0..3）0 mismatch；mock g++ `-fsyntax-only` rc=0；候选头 sha256 `e742bde05a79dcf2f8362de5157dbae72d6288e753df62872ac05d50ad295f34`。

判定行：`C2B_SCREEN verdict=PASS_SCREEN_N32; A_c2=72.0537ms/444.11tok_s; B_c2b=69.2957ms/461.79tok_s; delta=-2.7580ms(-3.828%step)/+3.981%tok; ABBA_WINDOW1=FAIL_CAPACITY(A2 rank5 capacity=3); ABBA_WINDOW2=FAIL_CAPACITY(B1 rank7 capacity=1); PERF_CONSISTENT_ACROSS_ARMS=YES; FORMAL_ABBA=NOT_PASS; CAPACITY_ISSUE=PREEXISTING(margin80/C=180/m=720 idential-prompt workload); SERVICE_RESTORED=ok(active/ready/mainpid=3767285,nrestarts=0,npu_ok=8); COMMIT_PUSH=PENDING`

## 1. 屏筛（窗口 20261216-113808，A=C2 基线 → B=C2+C2b，顺序；N=32）

| 臂 | hpp | decode_step_ms | 整节点 tok/s | smoke | CAP_GATE_FINAL（per-rank） |
|---|---|---:|---:|---|---|
| A_c2 | de9f2238… | 72.0537 | 444.11 | PASS 8/8（worst_err 0.26758） | PASS 8/8 |
| B_c2b | e742bde0… | 69.2957 | 461.79 | PASS 8/8（worst_err 0.26758） | PASS 8/8 |
| 差 | — | **−2.7580 ms（−3.828%）** | **+17.68（+3.981%）** | — | — |

- 负载：A perf 起始 103.66/32.67/12.83；B perf 起始 100.14/47.39/21.98。
- 服务恢复：RESTORE ok active/ready mainpid=3705274 nrestarts=0 npu_ok=8（11:49:01）。
- 证据：本地 `p2/p2-c2b-impl/screen-20261216-113808/`；远端 `/home/mch/dev/bench-noub/perf-curve-20261215/c2b_screen/20261216-113808/`。

## 2. ABBA 尝试（N=32，A=C2 基线，B=C2+C2b，顺序 A1→B1→B2→A2；两窗均被容量门卡住）

表 1：两轮 ABBA 原始臂值与失败点（口径：8×950PR 单 EP8、1214、tiered margin80/C=180/m=720、nextn=0、gate5、N=32、K=16、repeats=3）

| 窗口 | A1 ms | B1 ms | B2 ms | A2 ms | 失败臂/rank | 容量溢出值 |
|---|---:|---:|---:|---:|---|---:|
| 20261216-114918 | 72.1279 | 69.5233 | 69.1381 | 71.8864 | A2 / rank5 | 3（A 臂） |
| 20261216-120414 | 72.1163 | 69.5703 | 69.5390 | 71.9534 | B1 / rank7 | 1（B 臂） |

- 窗口 1：A_mean 72.00715 ms，B_mean 69.33070 ms（B−A −2.67645 ms/−3.717%，+3.860% tok/s）；窗口 2：A_mean 72.03485 ms，B_mean 69.55465 ms（−2.48020 ms/−3.443%，+3.567% tok/s）。
- 两窗的失败原因均为 `capacity gate failed`：窗口 1 为 A2 的 rank5 `capacity=3`（A 臂即 C2 基线）；窗口 2 为 B1 的 rank7 `capacity=1`（B 臂）。`pad=0,bad_meta=0`；gate5 的 rank0 JSON 仍显示 `capacity_gate PASS`（JSON 只含 rank0），失败只出现在进程日志/窗口日志，**不能只看 JSON 判通过**。
- 这是 C1+C2+tier margin80/C=180/m=720 的已知统计容量风险（identical 短/长 prompt 使路由高度相关，偶发超出 1–3 行；容量补救方案 O1–O5 仍 OPEN），不是 C2b 引入（失败分别落在 A 臂与 B 臂两个不同 fork/窗）。
- 性能表现跨臂一致：每个窗口 B 两臂均约 69.1–69.6 ms，A 两臂约 71.9–72.1 ms；屏筛 A 72.05 / B 69.30。**但按预注册硬门两窗 ABBA 都不能判 PASS**，正式收益需修容量安全或提供不溢出配置后再同窗验证。
- 服务恢复：窗口 1 `RESTORE_DONE ok=1 active=active mainpid=3736069 nrestarts=0 npu_ok=8`（12:03:55）；窗口 2 `mainpid=3767285 nrestarts=0 npu_ok=8`（12:19:01）；healthz engine=ready。
- 证据：本地 `p2/p2-c2b-impl/abba-20261216-114918/`、`abba-20261216-120414/`；远端 `c2b_abba/20261216-114918/`、`c2b_abba/20261216-120414/`（含 A2/B1 perf log 失败堆栈）。

## 3. 结论与下一步

- C2b 代码改动本身：本地 2600 例等价、mock syntax PASS；上机 smoke 8/8 PASS、screen 同窗 B 比 A 快 2.758 ms/step（+3.98% tok/s）；两个 ABBA 窗口的性能差一致（+3.57%–3.86% tok/s），但两窗各有一臂因既有容量统计门失败，故 **formal ABBA NOT PASS**，需要保留失败事实、不得宣称已验证。
- 下一步优先级：先处理 N=32 容量安全（margin80/C=180/m=720 的偶发 `capacity=1–3`；影响同配置所有臂），再重跑干净 ABBA；同时 N=32 优化仍未闭合设备逐字节 parity、真实模型 parity、M2/M4、N≤16 回归。
- 未改生产/页面；C2b 候选与证据随后提交推送（见提交 hash）。