# W1 P1 Unified — fp32 结合序差异记录

- 来源：`host_sim/results/fp32_assoc.tsv`、`host_sim/results/coverage_matrix.tsv`、`host_sim/results/replay.tsv`、`host_sim/results/negative_results.tsv`（现有 host-sim 在统一包内副本运行，rc=0，日志 `logs/host_sim_run.log`）。
- 判定脚本：`host_checks/analyze_fp32_assoc.py`；日志 `logs/fp32_assoc_analysis.log`。
- 判定行：`FP32_ASSOC_ANALYSIS verdict=CLASSIFIED rows=2 acceptable=2 real_errors=0 gate_relaxed=NO`

## 1. 协议/主覆盖口径（clean）

现有 host-sim 的 211 clean case、21,384 token 全部与旧路径逐位相同（max_ulp=0）；其中 10,265 token 的 local 累加顺序与旧 own 顺序不同、5,672 token 触发「local>0 且 remote≥2」分组差异，但随机 bf16 数据下未被 bf16 舍入观察到。replay 7/7 逐位相等，stale poison 全部被 epoch 拒绝，protocol_failures=0。

## 2. 结合序差异分类（不静默放宽门）

| 探针 | old | new | exact fp64 | ULP 距离 | route_multiset_equal | 数值门 | 分类 |
|---|---:|---:|---:|---:|---|---|---|
| catastrophic_cancellation_T1 | 0.0 | 1.0 | 2.0 | 16256 | True | 严格 ≤1 bf16 ULP：**FAIL（未放宽）** | 可接受结合序差异 |
| wide_exponent_random_T32 | - | - | - | max 7（30/256 token, max_abs 2048） | True | 严格 ≤1 bf16 ULP：**FAIL（未放宽）** | 可接受结合序差异 |

- 归因：新路径按 `local_sum(k asc) + remote_part(relay_reduce 内 k asc) + bias` 做 fp32 累加，与旧路径「own 行序 + twin 行序」结合顺序/分组不同；两份探针均保持路由贡献多重集完全一致，协议错误计数为 0。
- 真实错误的判据（与上述区分）：route_multiset_equal=False、缺槽/重复写、stale seq 被接受、token_err/relay_err/bad_combine 非 0、或重复运行不稳定。当前 host-sim 中此类 clean/negative 用例均按预期 fail-loud（除旧 P1 模型已知 twin_need 覆盖缺口，已在统一包 kernel 中补上）。
- 结论：上述 2 项是**可接受结合序差异**，但严格 ≤1 ULP 门在宽动态/抵消数据上不成立这一事实保留记录，设备 parity 不得静默放宽；必须采用「重复运行逐位稳定 + 贡献多重集/错误计数 + 与旧臂数值界（按真实分布定口径或保留旧归约顺序）」的门。
