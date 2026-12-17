# 分档策略单进程官方五点基线窗口设计（p2-5pt-tiered-runbook）

- 席位：p2-5pt-tiered-runbook（只读分析席，Round-2 补席）；时间：2026-12-15 14:19–14:35 +08。
- 边界：仅本地只读 + 写本目录 `/data/dev/tmp/perf-curve-20261215/p2/p2-5pt-tiered-runbook/`；未 ssh、未跑 NPU、未停/启服务、未改生产/页面、未 commit、未派生 agent。
- 口径：8×950PR 单 EP8、v2.5 UB_MEM、1214 权重、直接 `engine.step()` 墙钟；K=16、repeats=3、`max_num_seqs=32`；模型 H=5120/E=416/K(topk)=6/S=4/W=8/E_r=52/align=64。
- 标记：**[实测]**=既有 NPU 日志/JSON 或本席 CPU 实跑；**[静态]**=源码/算术；**[估算]**=未测性能/时长；**[假设/未证]**=需目标机/真实模型门。

判定行：`TIERED5_BASELINE_DESIGN verdict=DESIGN_READY_NOT_EXECUTED; SINGLE_PROCESS=FEASIBLE_IF_TPOLICY_STAGED_IN_FORK; HARNESS_GATE5_PIPELINE_MATCH(a5e44d60)+VERIFIER_SELFTEST_PASS; C1_SCREEN_PRESENT_AT_14:31(413.35 tok/s provisional); GAIN_CLAIM=NONE`

## 0. 结论（先看这 8 条）

1. **单进程五点可行，但前提是代码，不是 env**：`--seqs 1,4,8,16,32 --max-seqs 32` 一次官方启动即可在同一个 buffer/engine 内逐 N 触发 `_get_static_cache(T)`；只有 `ub_ep.py` 里已合入 T 分档策略（`UB950_EP_CAP_POLICY=tiered`）时才会按 `T<=8 cap6 / 9<=T<=16 default / 17<=T<=32 margin80` 选 C/m（`p2-tdep-margin-policy/ub_ep.py.patched:103,134-138,474-504`）。仅设全局 `UB950_EP_CAP_SIGMA/MARGIN` 会进入 legacy 全局档（同文件 `:134-138`），不能得到分档五点。
2. **当前 fork 需要先合策略补丁**：`ub_ep_tpolicy.diff`（sha256 `d651ea06…`）对 `capfix2-src/deep_ep/buffers/ub_ep.py`（sha256 `3a760a0e…b27af2`）本地 clean apply，py_compile 通过，打后副本 sha256 `44c553b8…debe`，guard 仍是 `m_recv <= 720`（本目录 `patchtest/ub_ep.py:591`）；C1 只改 hpp，若 `capfix3-c1` 的 `ub_ep.py` 与 capfix2 相同，打后 sha 也应一致，窗口 preflight 会自动校验 marker（`window_tiered5_baseline_template.sh:32-49`）。
3. **必须锁定单一 fork 跑完整条五点**：capfix2 路线=`capfix2 + tpolicy`（把策略收益与 C1 收益隔离）；C1 路线=`capfix3-c1 + tpolicy`。不得 N=1/4/8/16 取 capfix2、N=32 取 c1 拼表。C1 筛查刚出（14:31）：capfix2 86.1469 ms/371.46 tok/s、c1 77.4158 ms/413.35 tok/s，同窗 sequential、repeats=3、8/8 capacity=0、两份 smoke 8/8 PASS，但 perf 起始 loadavg 分别 119.28/137.15 且无真实模型 parity，C1 仍属 provisional（`c1_screen/c1_screen_window.log:5-10,25-35`；`c1_screen/capfix2_perf.json:42,44`；`c1_screen/c1_perf.json:42,44`）。
4. **每 N 期望值（K=6,S=4）**：N=1 cap6 C12/m48→fast_t1；N=4 cap6 C36/m144→fast_tn；N=8 cap6 C48/m192→fast_tn；N=16 default C93/m372→fast_tn；N=32 margin80 C180/m720→fast_tn（需要 capfix2 三处：kMaxRecv=720、out_pack[36*1024]、guard<=720；否则 T=32 落 generic）。图桶 T=24 还会在 `max_num_seqs=32` 捕获时被建缓存：margin80 C161/m644→fast_tn，但不在五点 ladder 中，必须用 CAP_REPORT 记录并单列为未计时的残余门（引擎图桶 1/2/4/8/16/24/32，`p2-margin-tradeoff/REPORT.md` 相关证据与 `p2-baseline-r3/BASELINE_V3.md:54`）。
5. **容量门用 fail-loud 的 gate harness，不用 pern 只打印版**：本目录已生成 `experiments_pcie_metrics_gate5.py`（sha256 `a5e44d60…`）= 官方脚本（sha `d7393b48…`）+ `p2-harness-gate-integration` v2 容量门（v2 源 sha `bfead350…`，官方补丁应用后与 v2 逐字节一致）+ 本席 `CAP_REPORT` 探针（patch sha `7fc121bc…`）；本地完整补丁流水线 `FULL_PIPELINE_MATCH_GATE5` 且 py_compile 通过。v2 自带 `CAP_GATE_FINAL`、reset 异常记录、延迟断言（close 后抛错避免其它 rank 挂死）；本席 `verify_tiered5_evidence.py --selftest` 覆盖 PASS/容量 FAIL/错档 FAIL 三场景均正确。
6. **v2 的 strict path 检查不适用于 tiered**：`DEEPINFER_CAP_GATE_REQUIRE_FAST_TN=1` 时 v2 用 `capacity_report()` 的全局 `cap_sigma/cap_margin` 反算期望 C（`experiments_pcie_metrics.v2.py:204,208-278`），而该报告字段在策略补丁下仍是全局 8/32，不是实际档（`p2-tier-policy-review/REVIEW.md:17,58`），会对 N=4/8/32 假 FAIL。本窗口**不设**该变量，路径正确性由 `CAP_REPORT` + verifier 按 T 档校验（缓存条目里的 `cap_tier/cap_sigma/cap_margin/C/m_recv/fast_t1/fast_tn`）。
7. **窗口编排**：一次独占停服窗内：preflight（含 fork marker/sha、harness sha、loadavg）→ 停服 → 策略版 `ub_tn_smoke.py`（tiered env，必须 PASS 且日志出现 `'cap_policy': 'tiered'`）→ 等负载 ≤32 → 单进程 r1（`--seqs 1,4,8,16,32 --max-seqs 32 --repeats 3 --out_tokens 16`）→ 等负载 → 同配置 r2（新进程/新端口）→ postcheck → trap restore。估算 15–20 min（smoke 约 1–1.7 min，每 run 约 3 min，加启动/图捕获/恢复；[估算]，未执行）。
8. **无策略代码的兜底**：可退化为逐 N 独立进程（每个 `--seqs N --max-seqs 32`，按 N 设 env：1/4/8 用 6/16，16 用 8/32，32 用 8/80）；有效容量/路径与分档一致，但失去官方单进程五点同引擎口径，只能标独立协议；逐 N ABBA 方案见 §6。

## 1. 代码、环境与产物前置（表 1）

表 1：单进程 tiered 五点必需项与判定门（[静态] 除注明外）
| 项 | 要求 | 证据/门 |
|---|---|---|
| 运行时 fork | capfix2 或 capfix3-c1 的隔离 fork；不得用生产 fork（guard 576 → T=32 generic） | `capfix2-src/deep_ep/buffers/ub_ep.py:555` guard720；`.../ub_ep_tn.hpp:28` kMaxRecv720、`:431` out_pack36K；sha `3a760a0e…`/`728eed71…`（capfix3-c1 的 hpp sha 会因 C1 改变） |
| T 分档策略 | 对 fork 的 `ub_ep.py` 应用 `p2-tdep-margin-policy/ub_ep_tpolicy.diff`（cache key/guard 不动）；apply 后必须存在 `UB950_EP_CAP_POLICY`、`_CAP_POLICY_TIERS`、`m_recv <= 720` | 本席本地实测：dry-run/apply clean、py_compile OK、结果 sha `44c553b8…debe`（`patchtest/ub_ep.py:103,134,591`）；策略审查确认不绕 guard（`p2-tier-policy-review/REVIEW.md:7-10`） |
| 引擎 env | `UB950_EP_CAP_POLICY=tiered`、`UB950_EP_FAST=1`、`UB950_EP_FAST_TN=1`、`UB950_EP_OVERFLOW_WATCH=1`、`DEEPINFER_UB_EP=1`；`UB950_EP_CAP_SIGMA/MARGIN` 必须未设（存在会 legacy） | 策略读取逻辑 `ub_ep.py.patched:134-140`；窗口脚本显式 unset 全部 `UB950_EP_*` 后再设（`window_tiered5_baseline_template.sh:72-93`） |
| 其他 env | 按 capfix2 窗口协议：`HOME=/home/mch`、`PYTHONPATH=$FORK:/home/mch/dev/DeepInfer`、`UB950_UB_FORK=$FORK`、`DEEPINFER_PCIE_*=...`、`DEEPINFER_ENFORCE_EAGER=0`、`DEEPINFER_USE_NEXTN_DECODE=0`、`DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`；unset `DEEPINFER_EP_P1B_AGG`/FUSE_MHC_TN*/旧 JIT cache 变量 | 参照 `npu_capfix2_window.sh:24-43`、`p2-next-window/PLAN.md:55`；c1_screen 的 smoke/perf 也是 `UB950_EP_CAP_SIGMA=8 UB950_EP_CAP_MARGIN=80`（`npu_c1_screen_window.sh:43,49`、`c1_screen/capfix2_smoke.log:1`） |
| JIT 缓存 | 用 `EP_JIT_CACHE_DIR="$OUT/jit-cache-ep:/home/mch/.dj"`（第一根写新 key，`~/.dj` 只读回退）；**不要用裸 `JIT_CACHE_DIR`**（DeepJIT 忽略它，是空操作） | `p2-next-window/PLAN.md:19,89,92`；DeepEP README:255-265；窗口脚本 `:91-93` |
| 门禁 harness | 本目录 `experiments_pcie_metrics_gate5.py`（sha `a5e44d60…`），暂存到 `/home/mch/dev/DeepInfer/examples/experiments_pcie_metrics_gate5.py`（不覆盖官方文件）；v2 的 `DEEPINFER_CAP_GATE_REQUIRE_FAST_TN` 必须未设 | 本地：官方 `d7393b48…` + `official_metrics_capacity_gate_v2.patch` + `cap_report_probe.patch` = gate5，逐字节一致、py_compile OK；窗口 preflight 校验 sha 与 `CAP_REPORT rank=` 存在 |
| 策略 smoke | tiered env 下跑 `ub_tn_smoke.py`；要求 `UB_TN_SMOKE verdict=PASS ok_ranks=8/8` 且日志含 `'cap_policy': 'tiered'`；现有 capfix2/c1 smoke 是全局 margin80 legacy，不能代替 | `ub_tn_smoke.py:103-106` 打印 report；`c1_screen/c1_screen_window.log:3-5,25-27` 为 8/80 legacy（`npu_c1_screen_window.sh:43`）；`p2-tier-policy-review/REVIEW.md:12` |
| 官方参数 | `--ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 --seqs 1,4,8,16,32 --max-seqs 32 --long_tokens 200` | 官方脚本默认 `--seqs 1,4,8,16,32`、`max_seqs=max(SEQS)`（`experiments_pcie_metrics.baseline.py:37,44,48,60`）；显式 `--max-seqs 32` 防偏离历史口径 |

**`--max-seqs 32` 是硬要求**：历史五点以 `max_num_seqs=32` 跑（`p2-baseline-r3/BASELINE_V3.md:51`）；若漏掉，`max_seqs=max(seqs)=32` 在五点命令里刚好也是 32，但逐 N 命令下会变成 N，改变图桶集合。两个协议都必须显式写 `--max-seqs 32`。

**为什么必须显式 `UB950_EP_CAP_POLICY=tiered`**：无任何 CAP env 时策略默认 tiered，会改变现有无-env 门/基准的 T=4/8（变小）与 T=17..32（变大）；只要系统里残留 `UB950_EP_CAP_SIGMA` 或 `UB950_EP_CAP_MARGIN`（哪怕空值）就会静默切回 legacy（`p2-tier-policy-review/REVIEW.md:57-59`；`ub_ep.py.patched:134-140`）。窗口 env 文件须记录这两个变量为 unset。

## 2. 每 N 期望配置、路径与参考性能（表 2）

表 2：tiered 单进程五点的期望 C/m、路径与参考值（公式 `stat_capacity(2n,2S,sigma,margin)`，`ub_ep.py:87-96,499-504`；[静态] 复算，参考性能为 [实测历史] 非本窗保证）
| N/T | 档（sigma/margin） | n=T*K | C_bd | m_recv | 期望路径 | 参考历史性能（status） | 容量状态 |
|---:|---|---:|---:|---:|---|---|---|
| 1 | cap6（6/16，clamp 2n） | 6 | 12 | 48 | fast_t1（`fast_tn=False`） | 约 51.25–51.41 tok/s（1214 base/CAP6 两档 C/m 相同；19.51 ms） | 历史 8/8 0；策略 T=1 与旧值相同 |
| 4 | cap6（6/16） | 24 | 36 | 144 | fast_tn | 140.13 tok/s（CAP6 ABBA 两 run；28.5447 ms） | 历史 CAP6 8/8 0 |
| 8 | cap6（6/16） | 48 | 48 | 192 | fast_tn | 213.41 tok/s（CAP6 ABBA；37.4875 ms） | 历史 CAP6 8/8 0 |
| 16 | default（8/32） | 96 | 93 | 372 | fast_tn | 299.26 tok/s（默认两 run；53.4656 ms） | 历史默认 8/8 0；观测峰 88，仅 5 行余量 |
| 32 | margin80（8/80） | 192 | 180 | 720 | fast_tn（需 capfix2 guard720/out_pack36K/kMaxRecv720；否则 generic） | capfix2：370.72 tok/s（86.3178 ms, r3）/ c1_screen 同窗 capfix2 371.46（86.1469）；c1 fork：413.35（77.4158，C1 provisional）；generic：354.44（90.2837，保守） | 历史 margin80 两窗 8/8 0；C=180 仅比观测峰 179 高 1 行 |
| 24（graph bucket，不在五点） | margin80（8/80） | 144 | 161 | 644 | fast_tn（capfix2） | 无实测；未计时 | 未测（最大残余 bucket） |

参考值来源：N=1/4/8/16 默认与 CAP6 见 `p2-baseline-r3/BASELINE_V3.md:14-22`（对应 `full-results/base_r*.json:42,44,201,203,360,362,519,521`、`cap6_r*.json` 同行）；N=32 capfix2 见 `capfix2/n32_m80_outpack36.json:15,42,44`、`capfix2/capfix2_window.log:8-32`；generic 见 `capfix/n32_m80_r3.json:42,44`；C1 见 `c1_screen/c1_perf.json:15,42,44`；峰值/余量见 `p2-margin-tradeoff/REPORT.md:11-17,19-37`。

**注意 1（报告字段陷阱）**：`capacity_report()` 的 `cap_sigma/cap_margin` 在策略补丁后仍返回全局/env 值（默认 8.0/32），不是当前 T 实际使用的档；生效值只能从 `_static_cache[T]` 里的 `cap_tier/cap_sigma/cap_margin/C/m_recv/fast_tn` 或 `last_cap_tier/last_capacity/last_m_recv` 读取（`p2-tier-policy-review/REVIEW.md:17,58`；`ub_ep.py.patched:311-316,526`）。本席 verifier 已按这个口径实现。**注意 2**：`last_fast_tn` 只在 dispatch 路径置位，combine 因 bias/shape 不满足回退 generic 时仍可能为 True（`p2-tier-policy-review/REVIEW.md:17`）；本窗口的 CAP_REPORT 证明的是 dispatch/cache 配置，真实模型 parity/trace 仍是冻结前置。**注意 3**：N=1 走 `_dispatch_static_t1`（`ub_ep.py.patched:531-533,972-973`），CAP_REPORT 的 `last_fast_tn=False` 是预期，cache 中 `T=1.fast_t1=True` 才是路径证据。

## 3. 容量门设计（gate5 + verifier，节点级 8 rank）

门禁层次（按执行顺序）：

1. **G0 前置 marker/sha 门（停服前，fail-fast）**：fork 的 py/hpp 必须含 `UB950_EP_CAP_POLICY`、`_CAP_POLICY_TIERS`、`m_recv <= 720`、`kMaxRecv = 720`、`out_pack[36 * 1024]`；staged gate5 sha 必须等于 `a5e44d60…` 且含 `CAP_REPORT rank=`；任一缺失直接 NO-GO、不停服（模板 `:32-49`）。
2. **G1 策略 smoke 门**：停服后 tiered env 跑 `ub_tn_smoke.py`（T=2/4/8/16/32、bf16/fp8、bias、overlap、graph），必须 rc=0、8/8 PASS、日志含 `'cap_policy': 'tiered'`。这补齐了 `p2-tier-policy-review/REVIEW.md:12,72-76` 指出的策略档未上机缺口；但在所有 T 上仍不覆盖 T=24（需另补）。
3. **G2 每 N 容量 fail-loud 门**：gate5 在每个 N 的 3 次 warmup（短 prefill、长 prefill、decode）之后 `check_capacity_overflow(reset=True)` 并同步，等 repeats 的 prefill+decode 全部结束再读 `capacity/pad/bad_meta`；任一非 0 标 FAIL 并写入 `capacity_failures` 与 JSON `capacity_gate`，`METRICS_RESULT` 打 FAIL，且 AssertionError 延迟到全部 N 结束、JSON 落盘、`llm.close()` 之后抛出（避免某 rank 提前退出使其它 rank 挂死）。证据：`experiments_pcie_metrics.v2.py:288-345,389-414`；`p2-harness-gate/findings.md:130-134`。
4. **G3 路径/档位门（CAP_REPORT）**：每 N 每 rank 输出 `CAP_REPORT ... report=<capacity_report> cache=<all T entries>`；verifier 断言 `report.cap_policy=='tiered'`、`last_cap_tier/last_capacity/last_m_recv/last_fast_tn` 与表 2 一致，且 cache 中出现的每个图桶 T∈{1,2,4,8,16,24,32} 的 `C/m_recv/cap_tier/cap_sigma/cap_margin/fast_t1/fast_tn` 都符合公式（T=24 若存在必须是 margin80/C161/m644/fast_tn，否则提示/报错）。T=24 缺失时记 warning（不同引擎可能未捕获该桶），不伪 PASS。
5. **G4 采样与 JSON 门**：JSON ladder 必须恰为 N=[1,4,8,16,32]，每行 `decode_steps_per_rep` 长度 3 且每项 ≥16（K=16），`prefill_short_ms` 长度 3；日志 8 条 `METRICS_RESULT verdict=PASS ... rows=5`、8 条 `CAP_GATE_FINAL ... verdict=PASS`、无 `Traceback`/`CAP_RESET_ERR`/`CAP_GATE_RESET ... error=`/`CAP_GATE_CHECK ... FAIL`/`CAP_GATE_FINAL verdict=FAIL`。JSON 只落 rank0 且 `partial:true` 是 harness 不清旧键的已知缺陷（`p2-baseline-audit/RESULTS.md:61`、`capfix2-audit/REPORT.md:76-77`），不作为完整性判据；节点级结论以 8 rank 日志 + 进程 rc 为准。
6. **G5 重复性/聚合门**：同窗两个 fresh 进程 r1/r2（同 env/fork/缓存，端口不同）；每 N 两次 run 的 `decode_step_ms` 相对差 ≤2%，否则标 noisy/FAIL 并在新预注册窗口重测；canonical step = 两 run 中位（两个值即均值），`tok/s = N*1000/step`；单 run 只能标 PROVISIONAL。漂移阈值沿用 `p2-5pt-runbook/RUNBOOK.md:171`。

**节点级判据**：窗口 rc=0、8 rank 全 PASS、每 N 8 条 `CAP_GATE_CHECK` 全 `capacity=pad=bad_meta=0` 且 `gate=PASS`、8 条 `CAP_GATE_FINAL PASS`、8 条 `CAP_REPORT` 档位/路径全部符合期望、无 FAIL/错误；本地 verifier 跑 `TIERED5_VERIFY verdict=PASS`（见 §4 命令）。任一 fail 即 FAIL，禁止同窗重试凑 PASS，保留首轮日志并 restore。

**v2 集成注意**：`p2-harness-gate-integration` 的 `verify_gate_log.py` 和 v2 path check 都按全局 sigma/margin 反算期望几何（`verify_gate_log.py:1-20`；v2 `:208-278`），在 tiered 下会假 FAIL；因此本窗口不启用 `DEEPINFER_CAP_GATE_REQUIRE_FAST_TN`，路径门由本席 verifier 的 CAP_REPORT 规则承担。若后续把 v2 的 path 几何改为按 T 分档，可再启用 strict path。

## 4. 单进程窗口编排与命令（表 3）

表 3：窗口阶段、时长与产物（时长为 [估算]；smoke 参考实测 66.9–99.5 s、五分点历史每 run 约 3 min）
| 阶段 | 时长（估） | 内容/判定 | 产物 |
|---|---:|---|---|
| W0 离线准备 | 5–10 min | 选定 fork（capfix2 或 capfix3-c1）+ 合 tpolicy 补丁 + py_compile + marker/sha 记录；gate5 与 smoke 脚本暂存到目标机 | fork 备份、`ub_ep_tpolicy.diff`、打后 sha、gate5 sha `a5e44d60…`、smoke sha |
| W1 独占停服窗 | 15–20 min | 锁 → preflight(marker/sha/load/npu/服务/模型/cache) → stop service → G1 策略 smoke → 等 load≤32 → r1 五点 → 等 load → r2 五点 → postcheck | `window.log`、`preflight.txt`、`env_common.txt`、`smoke_tiered.log`、`tiered5_r1/r2.{json,log}`、`postcheck.txt`、`sha256sums.txt` |
| W2 离线验收 | 5–10 min | 拉回证据运行 verifier；检查 drift、5 行 JSON、8 rank 门；写基线状态（PROVISIONAL/FROZEN 规则见 §5） | `verifier_report.json`、基线 JSON/MD |

窗口关键命令（完整脚本含锁、preflight、trap restore：`window_tiered5_baseline_template.sh`，本席未执行）：

```bash
# 0) 目标机准备：把策略补丁打进隔离 fork 的 ub_ep.py（先备份）
UB=/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix2   # 或 ...-capfix3-c1
cp "$UB/deep_ep/buffers/ub_ep.py" "$UB/deep_ep/buffers/ub_ep.py.bak-$(date +%Y%m%d-%H%M%S)"
patch "$UB/deep_ep/buffers/ub_ep.py" < /path/staged/ub_ep_tpolicy.diff
python3 -m py_compile "$UB/deep_ep/buffers/ub_ep.py"
sha256sum "$UB/deep_ep/buffers/ub_ep.py"   # capfix2 基线应为 44c553b862cce4c97e68d67711944a787e679869361f630ef402ea7dec96debe
grep -nE 'UB950_EP_CAP_POLICY|_CAP_POLICY_TIERS|m_recv <= 720' "$UB/deep_ep/buffers/ub_ep.py"
grep -nE 'kMaxRecv = 720|out_pack\[[[:space:]]*36[[:space:]]*\*[[:space:]]*1024[[:space:]]*\]' "$UB/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp"
# 1) 窗口（环境 pin）
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1 || true
export HOME=/home/mch
for v in $(compgen -v UB950_EP_ 2>/dev/null); do unset "$v"; done
unset DEEPINFER_FUSE_MHC_TN DEEPINFER_FUSE_MHC_TN_MAX DEEPINFER_EP_P1B_AGG DEEPINFER_CAP_GATE_REQUIRE_FAST_TN
unset JIT_CACHE_DIR DJ_JIT_CACHE_DIR TILELANG_CACHE_DIR DG_JIT_CACHE_DIR DEEPINFER_JIT_CACHE_DIR EP_JIT_CACHE_DIR
export UB950_UB_FORK="$UB" PYTHONPATH="$UB:/home/mch/dev/DeepInfer:${PYTHONPATH:-}"
export WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
export DEEPINFER_PCIE_EP=0 DEEPINFER_PCIE_EP_STATIC=0 DEEPINFER_UB_EP=1
export DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1
export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1 DEEPINFER_LOGGING_INTERVAL_STEP=1000000
export UB950_EP_CAP_POLICY=tiered UB950_EP_FAST=1 UB950_EP_FAST_TN=1 UB950_EP_OVERFLOW_WATCH=1
export EP_JIT_CACHE_DIR="$OUT/jit-cache-ep:/home/mch/.dj"; mkdir -p "$OUT/jit-cache-ep"
# 2) 停服后：策略 smoke（tiered）
( cd /home/mch/dev/bench-noub/n4opt-20261211 && MASTER_PORT=29971 timeout 1500 python3 -u ub_tn_smoke.py > "$OUT/smoke_tiered.log" 2>&1 )
grep -aE "UB_TN_SMOKE verdict|cap_policy" "$OUT/smoke_tiered.log"  # 需 PASS + 'cap_policy': 'tiered'
# 3) 单进程官方五点（r1，r2 同命令、换 MASTER_PORT=29973、换 out_json）
( cd /home/mch/dev/DeepInfer && MASTER_PORT=29972 timeout 2400 python3 -u examples/experiments_pcie_metrics_gate5.py \
    --ep 8 --batch 2048 --len 32768 --eplb 0 --out_tokens 16 --repeats 3 \
    --seqs 1,4,8,16,32 --max-seqs 32 --long_tokens 200 \
    --mode-label graph_ubmem_direct_zos1_tiered5_capfix2_r1 \
    --out_json "$OUT/tiered5_r1.json" > "$OUT/tiered5_r1.log" 2>&1 )
```

说明：官方启动器 `launch_dp(main, EP)` 会 spawn 8 个 rank 子进程（`experiments_pcie_metrics.baseline.py:30,52,232-233`）；「单进程五点」指**一次 harness 启动、每 rank 一个 engine/buffer 覆盖 5 个 N**，不是单个 OS 进程。窗口脚本启动前必须确认上一窗口 `RESTORE_DONE ok=1 active=active` 且 healthz `engine:ready`，并持排他 `flock`（模板 `:28-29`）。

本地验收命令（证据拉回后，由 Lead/操作席执行）：

```bash
python3 verify_tiered5_evidence.py --window-dir <evidence_dir> --out <evidence_dir>/verifier_report.json
# 期望：TIERED5_VERIFY verdict=PASS runs=2 errors=0
# 口径差异：若 fork 是 capfix2/3 且 guard720/out_pack36K 完整，默认 --expect-fast-tn-n32 true；
# 若故意跑旧 guard 576 fork（T=32 generic），加 --expect-fast-tn-n32 false。
```

证据目录至少包含：`window.log`、`preflight.txt`、`env_common.txt`、`experiments_pcie_metrics_gate5.py`（与 gate5 sha）、`smoke_tiered.log`、`tiered5_r1.json/.log`、`tiered5_r2.json/.log`、`postcheck.txt`、`sha256sums.txt`、`verifier_report.json`；`window.log` 尾部必须有 `RESTORE_START`/`SERVICE_READY ... engine:ready`/`RESTORE_DONE ok=1 active=active`。

## 5. 验收门与基线状态（表 4）

表 4：W1/W2 验收清单
| 门 | 判定（全部 8 rank/全文件） | 证据 |
|---|---|---|
| 前置/独占 | 锁成功、loadavg 在阈值（模板默认 32，启动/每 run 前等待并记录）、服务初始 ready、模型 1214、npu_ok=8、无残留 harness、fork marker/sha 正确、gate5 sha 正确 | `preflight.txt`、`window.log`、`env_common.txt` |
| 策略 smoke | `UB_TN_SMOKE verdict=PASS ok_ranks=8/8` 且日志含 `'cap_policy': 'tiered'`；graph/eager 无 MISMATCH/FAIL | `smoke_tiered.log` |
| 容量门 | 每 N 8 rank `CAP_GATE_RESET`、`CAP_GATE_CHECK gate=PASS capacity=pad=bad_meta=0`、`CAP_GATE_FINAL verdict=PASS`；无 reset error/FAIL/Traceback；rc=0 | `tiered5_r*.log`；v2 行 `CAP_GATE_*` |
| 路径/档位门 | 每 N 8 rank `CAP_REPORT`：cap_policy=tiered、last_cap_tier∈{cap6,default,margin80}、C/m/fast_tn 与表 2 一致；cache 各 T 的 C/m/tier/sigma/margin/fast 标志全部符合公式；T=24 若出现必须 margin80/161/644/fast_tn | `CAP_REPORT` 行；`verifier_report.json` |
| 采样/JSON | ladder Ns=[1,4,8,16,32]；每 N repeats=3、decode_steps_per_rep 每项≥16；8 条 `METRICS_RESULT verdict=PASS ... rows=5`；`METRICS_JSON` 出现；忽略 `partial` 键 | `tiered5_r*.json`、`tiered5_r*.log` |
| 漂移/聚合 | r1/r2 同 N 的 decode_step_ms 相对差 ≤2%；canonical step=两 run 中位；tok/s=N*1000/step | `verifier_report.json` |
| 正确性/冻结前置 | 策略版 smoke 之外，仍需：T=24 eager+graph parity、T=32 graph fp8、M1/M2/M4/M5（策略/legacy 双档）、真实模型 N=1/4/8/16/24/32 logprob parity、C1 决策与 diff review | 独立门日志；`p2-tier-policy-review/REVIEW.md:12-15,72-79`；`c1_screen` |
| 副作用/恢复 | 前后 `~/.dj`/warm/tilelang 计数与 manifest 记录（不把 delta 当 PASS）、生产树 sha 不变、无临时 harness 残留、trap restore healthz ready、npu_ok=8 | `preflight.txt`/`postcheck.txt`/`window.log` |

**状态标签**：W1 计时 + 容量门 + 路径门全过但正确性/策略 smoke 之外的 M 系/真实 parity 未闭合 → 写 `PROVISIONAL_TIERED5_ANCHOR`（必须注明 fork label、gate5 sha、是否含 C1、loadavg）；只有表 4 全部（含正确性门与 C1 决策）通过后才写 `FROZEN_TIERED5_1214`。旧 N=32 395.40/404.16 保持 RETIRED；旧 kMaxRecv768+out_pack32K 的 370.56/371.1 保持 SUPERSEDED（`p2-baseline-r3/BASELINE_V3.md:33-45`）。

## 6. 备选：逐 N ABBA / 无策略代码方案

### 6.1 逐 N 独立进程（无 tpolicy 代码时的等效兜底，不推荐作正式五点）

逐 N 启 5 个 fresh 进程，每进程 `--seqs N --max-seqs 32`，env 按 N 对应档位：

```bash
# N=1/4/8：cap6；N=16：default；N=32：margin80（需要 capfix2 guard720/out_pack36K/kMaxRecv720）
env -u UB950_EP_CAP_POLICY UB950_EP_CAP_SIGMA=6 UB950_EP_CAP_MARGIN=16 MASTER_PORT=$PORT \
  python3 -u examples/experiments_pcie_metrics_gate5.py --seqs N --max-seqs 32 --out_tokens 16 --repeats 3 ...
# 每个 N 跑 2 个 fresh 进程（或对 N=4/8 做 A=6/16 vs B=8/32 的 ABBA：A1→B1→B2→A2）
```

要点：`--max-seqs 32` 必须显式；N=1/4/8 用 6/16，16 用 8/32（或不设 CAP env 但显式 policy=legacy + 8/32 以免默认 tiered 改档）；32 用 8/80；此方案的 C/m/fast 路径与表 2 相同，但每次换 N 重新初始化 engine/图捕获/静态缓存，失去官方单进程五点的同引擎 warm 状态与历史口径，应标 `PER_N_PROCESS_PROTOCOL`，且本席 5 行 verifier 需改为单 N/`--seqs N` 校验（或仅用 v2 的 `verify_gate_log.py --seqs N` + 手工核对 CAP_REPORT）。

### 6.2 逐 N ABBA（归因/对照用）

1. **CAP6 收益（N=4/8）**：同 fork（capfix2/3-c1 + C++ fixes）下 A=tiered cap6（env 6/16 或 policy=tiered 的对应 N），B=legacy default（`UB950_EP_CAP_POLICY=legacy` + 8/32）；每 N 4 个 fresh 进程按 A1→B1→B2→A2，端口/输出独立；判据看 A vs B 中位差是否超过同臂漂移，历史参考 +3.28%/+5.10%（`p2-baseline-r3/BASELINE_V3.md:20-22,31`）。
2. **N=16**：tiered 与 legacy default 的 C/m 相同（93/372），ABBA 只测漂移/等价性，不用于收益。
3. **N=32**：tiered 与 legacy 8/80 的 C/m 相同（180/720，capfix2 下都 fast_tn）；AF 对照可用 `UB950_EP_FAST_TN=0` 做 fast_tn vs generic（同 fork/capfix2 下 generic 预期约 354 tok/s，历史跨窗口值，需同窗复测），4 进程 ABBA。
4. **C1 vs capfix2**：两个 fork 均需打 tpolicy 补丁；N=32 为主（4 进程 ABBA）+ N=4/8/16 回归（每 N 可 2 进程 drift 或 4 进程 ABBA）；N=1 只走 fast_t1，不受 C1 影响，可省略或只跑 1 次 sanity。耗时估算：N=32 每进程约 3 min，4 进程约 12–15 min；加 N=4/8/16 每 N 2 进程约 10–15 min；总 25–35 min + 编译/恢复 [估算]。所有臂都必须带同款 gate5 容量/路径门与 `--max-seqs 32`，并记录 loadavg；跨窗口对照不能当因果。

## 7. 残余风险与未闭合项

1. **策略版本身未上机**：现有 smoke/perf 都是全局 margin80（`c1_screen` 也是 8/80），tiered 档 T=4/8/16 的较小 C/m 尚未经过 smoke/真实模型；本窗口第一步 G1 必须补上。
2. **T=24 / 中间 T 未测**：graph 有 24 桶，策略给 margin80 C=161/m=644，capfix2 下进入 fast_tn；smoke 无 T=24（`p2-tier-policy-review/REVIEW.md:14`），p2 的 `smoke` 只覆盖 2/4/8/16/32；T=3/5/6/7、17..23、25..31 也无实机证据。本窗口 CAP_REPORT 只能证明图捕获/缓存配置，不等于 T=24 真实步容量/parity。
3. **C=180 仅比 N=32 同文观测峰 179 高 1 行**；T=16 默认 C=93 比 CAP6 外显峰 88 高 5 行；固定桶统计假设已被同 prompt 路由相关性打穿（`p2-margin-tradeoff/REPORT.md:11-17,32`；`p2-tier-policy-review/REVIEW.md:13-15`）。每窗容量门非 0 即 FAIL；压力 prompt 变体/多窗口仍是冻结前置。
4. **capacity_report/last_fast_tn 语义局限**：见 §2 注意 1/2；本门已用 cache 字段补，但 combine fast 路径与真实模型 token/logprob parity 仍需独立门（`p2-tier-policy-review/REVIEW.md:17,58,76`）；真实模型贪心 token 本身有 bf16 抖动，README 口径以固定轨迹 logprob parity 为准（`p2-tier-policy-review/REVIEW.md:74` 引 `README.md:642-643`）。
5. **C1 筛查结果 provisional**：14:31 出结果，c1 413.35 tok/s vs capfix2 371.46（同窗 sequential，repeats=3，capacity 8/8 0，smoke 8/8 PASS，但 perf 起始 loadavg 119/137 且无真实模型 parity/差异审查未闭合）；若把 c1 纳入基线需整体用 capfix3-c1 fork 重跑 5pt，不能用 c1 的 N=32 替换 capfix2 的其它 N。
6. **默认 tiered 改变无 env 门**：现有 M2/M4/benchmark 无 env 调用会换档（T=4/8 变小，T=17..32 变大）；所有门/基准必须显式 pin `UB950_EP_CAP_POLICY`（`p2-tier-policy-review/REVIEW.md:57`）；部署服务 T=1 路径 C/m 不变（同 `:9`）。
7. **JIT/cache 与源码门**：改 hpp 使 5 个 T>1 kernel include-hash 变化、T=1 保持命中；生产 warm cache 前后及 `~/.dj` 不能因旧窗口 `JIT_CACHE_DIR` 空操作而被污染（`p2-next-window/PLAN.md:19,92`）；capfix2 的 36K out_pack 仍硬编码、无 constexpr/static_assert/launcher assert、Python/C++ 常量双份（`p2-capfix2-audit/REPORT.md:38-43`），不阻塞本窗口计时但阻塞正式发布。
8. **负载/跨窗口噪声**：capfix2 窗口 perf 起始 load 99.55（`capfix2/capfix2_window.log:6`），c1_screen 119.28/137.15（`c1_screen/c1_screen_window.log:6,28`）；跨窗口绝对值不可相减，模板只做同窗 r1/r2 与每 run 前 load 门（≤32，可配置）。

## 8. 本席产物与关键证据索引

本目录产物（全部经本地 CPU/静态验证，非 NPU）：

- `REPORT.md`：本设计。
- `window_tiered5_baseline_template.sh`（sha256 `ab782078…`）：单进程窗口模板（未执行；`bash -n` PASS）；含 fork marker 门、gate5 sha 门、tiered env pin、策略 smoke、r1/r2 五点、load 门、trap restore、证据目录。
- `experiments_pcie_metrics_gate5.py`（sha256 `a5e44d60…`）：官方 baseline（`d7393b48…`）+ v2 容量门（v2 源 `bfead350…`）+ CAP_REPORT 探针；本地 `FULL_PIPELINE_MATCH_GATE5`、py_compile OK。
- `cap_report_probe.patch`（sha256 `7fc121bc…`）：仅新增 CAP_REPORT 探针的 diff；`verify_tiered5_evidence.py`（sha256 `f7605536…`）：逐 N/8 rank 校验日志+JSON+CAP_REPORT+cache+漂移；`--selftest` PASS（pass/fail/tier 三场景）。
- `expected_capacity.json`：T=1/2/4/8/16/24/32 的期望档/C/m/fast 标志（由 verifier 公式生成）。
- `patchtest/ub_ep.py`（sha256 `44c553b8…`）：capfix2 `ub_ep.py` + tpolicy 补丁的本地副本，py_compile OK，guard=720。

证据索引（均相对于 `/data/dev/tmp/perf-curve-20261215/`）：

- 分档策略与表：`p2/p2-tdep-margin-policy/REPORT.md:9-13,24-45,70-95,109-145`；`p2/p2-tdep-margin-policy/ub_ep_tpolicy.diff:1-127`；`p2/p2-tdep-margin-policy/ub_ep.py.patched:103,134-138,311-316,474-504,531-533,972-973,1091-1092`。
- 独立策略审查（缺口/默认值/报告字段/T24）：`p2/p2-tier-policy-review/REVIEW.md:7-17,29-41,49-58,65-79`；全表 `p2/p2-tier-policy-review/policy_table_T1_64.json`。
- capfix2 修复与实测：`capfix2-src/deep_ep/buffers/ub_ep.py:555`；`capfix2-src/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp:28,431`；`capfix2/n32_m80_outpack36.json:15,42,44,221`；`capfix2/capfix2_window.log:1-36`；`capfix2/tn_smoke_m80.log:1,250`；`p2/p2-capfix2-audit/REPORT.md:3,27-43,64-81`。
- C1 最新筛查（14:31）：`c1_screen/c1_screen_window.log:1-10,25-35,47-50`；`c1_screen/capfix2_perf.json:15,42,44`；`c1_screen/c1_perf.json:15,42,44`；`npu_c1_screen_window.sh`。
- 官方 harness / 门禁：`p2/p2-harness-gate/experiments_pcie_metrics.baseline.py:37-67,168-229`；`p2/p2-harness-gate/experiments_pcie_metrics.patched.py:168-284`；`p2/p2-harness-gate/findings.md:16-111,130-149,162-169`；`p2/p2-harness-gate-integration/experiments_pcie_metrics.v2.py:204,208-345,389-414`；`.../official_metrics_capacity_gate_v2.patch`；`.../verify_gate_log.py:1-20`。
- 基线状态/历史性能：`p2/p2-baseline-r3/BASELINE_V3.md:8-45,57-61`；`p2/p2-margin-tradeoff/REPORT.md:5-37,73-94`；`p2/p2-baseline-audit/RESULTS.md:7-15,61-69`；`PARETO_CONTEXT_R2.md:5-21,25-46`。
- JIT/环境：`p2/p2-next-window/PLAN.md:19,55,89,92`；`npu_capfix2_window.sh:24-43`；`pc-harness/findings.md:94-95`。
