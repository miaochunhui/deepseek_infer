# W1 Direct Combine — fp32 结合序 parity 预注册判据

状态：预注册（device parity 运行前冻结）。本文件不放宽既有数值门，不改变任何既有 host-sim / 独立探针的 FAIL 记录。

适用范围：W1 direct combine 设备 parity（T>1 direct 臂 vs p1b 旧路径臂；T=1 仅旧路径回归）。
- old 臂：p1b fork `/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b`，`UB950_EP_COMBINE_DIRECT` 未设置或 0，旧 combine 路径。
- new 臂：DeepEP-direct fork，`_C.so` 为本次重建的隔离产物，`UB950_EP_COMBINE_DIRECT=1`，T>1 direct 路径。
- 输入：同一预注册 fixture（同 seed、同张量字节、同 T/K/H/M/布局、同 bias 模式、同 rank 拓扑）；两臂仅 fork/开关不同。

## 1. 既有数值门（不放松）

1. T=1 回归：两臂必须走同一旧路径，输出逐位相同（max_ulp=0，逐字节相等）。
2. 既有固定顺序/确定性夹具：保持既有 `≤1 bf16 ULP` 与逐位等价门；其中逐位等价要求仍为 `max_ulp=0`。
3. 既有严格探针（`results/fp32_strict_probes.json` 与统一包 `results/fp32_assoc_analysis.md`）：
   - `constructed_cancellation`：ULP=16256，严格门维持 **FAIL（NOT RELAXED）**；
   - `wide_exponent_random`：max ULP=14912，严格门维持 **FAIL（NOT RELAXED）**；
   - `random_gaussian_bf16`：本样本 max ULP=0，仅作本样本结论，不外推。
4. 上述 FAIL 不得在 parity 报告中被改写为 PASS；不得用均值、平均误差、max_abs 或“协议一致”替代 ULP 门。

## 2. 重复逐位稳定（replication determinism）

1. 每个臂至少 2 次独立重复（沿用四臂 A1-B1-B2-A2：old=A1/A2，new=B1/B2；每次独立 8-rank 进程且隔离 cache/JIT 目录）。
2. 同一臂重复之间：所有输出元素必须逐位相同（`repeat_max_ulp = 0`，逐字节相等；含 y_out/状态行/错误计数缓冲）。
3. 任一臂重复出现任何非零 ULP 或字节差异 ⇒ 该窗判定 `REPEAT_UNSTABLE=FAIL`；不得用跨臂容差或平均覆盖，也不得挑选“较好”的一次重复。
4. 重复逐位稳定是跨臂比较的前置条件：先判同臂重复一致，再判双臂一致/ULP 界。

## 3. 与旧臂的最大 ULP 口径

1. **ULP 定义（bf16，16-bit）**：按 sign-magnitude 位型映射到单调整数键：
   - sign=0: `key = bits`；sign=1: `key = -(bits & 0x7fff)`（+0 与 -0 键均为 0）。
   - `ulp = abs(key_a - key_b)`。
   - 任一 NaN 与另一值不逐位相同（含 NaN 位型不同）⇒ 直接判 `NUMERIC_FAIL`；±Inf 仅同号相等通过，异号判 `NUMERIC_FAIL`。
2. **最大 ULP**：对每个 rank、输出张量（combine 输出 `y_out`，以及参与判定的状态/错误缓冲按字节或 int 精确比较）逐元素计算 `ulp`，取全量最大值 `max_ulp`；同时记录 `diff_elements`、`diff_tokens`、`max_abs`、`>1 ULP 元素数`。不得只抽样 rank 或只报平均。
3. **门控**：
   - 既有数值门保持 `max_ulp ≤ 1`（固定顺序/确定性夹具）；`max_ulp = 0` 为逐位等价。
   - 真实模型 parity 语料同样报告 `max_ulp`；**`max_ulp > 1` 即记为 `NUMERIC_GATE_FAIL`**，不得静默放宽；如后续需新的分布相关阈值，须由 owner 另行书面批准并保留原 FAIL 证据，本文件不预授权任何放宽。
   - 双门同时成立才算通过：`protocol=PASS`（贡献多重集一致、无缺槽/重复/陈旧槽被接受、clean 用例 token_err=relay_err=bad_combine=0）且 `numeric=PASS`（重复稳定 + `max_ulp ≤ 1`）。
4. 判定行格式（每窗）：
   `FP32_PARITY_REPEAT max_ulp_repeat_old=%d max_ulp_repeat_new=%d bitwise_repeat=%s`
   `FP32_PARITY_VS_OLD max_ulp=%d diff_elements=%d diff_tokens=%d overl_gt1=%d numeric_gate=%s gate_relaxed=NO`
   `FP32_PARITY_VERDICT verdict=PASS|FAIL reason=...`

## 4. 与独立测试现状的衔接

- 本次 W1 direct 实现按 `local k 升序 fp32 和 + remote fp32 和 + bias` 结合；旧路径按旧 own 行序 + twin 行序结合，贡献多重集相同但结合序不同。
- 既有严格 ≤1 ULP 探针的 FAIL 是已记录事实；本预注册不将其洗白。设备 parity 若遇到宽动态/强抵消输入，应按第 1 节维持 FAIL 并回报，不得以“结合序差异可接受”为名通过数值门。
- 结论：protocol 一致性与数值门分开报告；数值门保持原阈值，最大 ULP 必须按第 3 节逐元素全量报告。
