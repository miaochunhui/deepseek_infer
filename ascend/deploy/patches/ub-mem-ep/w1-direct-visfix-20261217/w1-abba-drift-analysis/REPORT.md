# REPORT：W1 N=32 ABBA 窗 w1dv2-20261217-1715 DRIFT_FAIL 归因与确认窗建议

- 席位：scheduled worker `agent-250`；parent `lead`；root task `w1-abba-drift-analysis`。
- 对象：远端窗 `/home/mch/dev/bench-noub/perf-curve-20261215/w1-direct-abba-visfix2/out/w1dv2-20261217-1715`。只读 SSH 取回 `decision.json`、`window.log`、`A1/B1/B2/A2` 的 `perf_n32.json`、`perf_n32.log`、`env*`，存于本目录 `evidence/`；远端 `sha256sums.txt verify=PASS`（`window.log:158`）。
- 边界：只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-abba-drift-analysis/`；**未运行 NPU、未停/启服务、未改远端文件/配置/缓存**。
- 复算：`recompute.py` → `recompute.json`（全部数值由本地证据现读复算）。

**原窗判定（保留，不覆盖、不重判）**：
```text
W1_DIRECT_N32_ABBA verdict=DRIFT_FAIL a_mean_ms=62.3794 b_mean_ms=58.1835 savings_ms=+4.1959 savings_pct=+6.726 driftA_pct=0.368 driftB_pct=0.627 pair1_ms=+4.2633 pair2_ms=+4.1284 tok_s_A=512.99 tok_s_B=549.98 tok_delta_pct=+7.211 floor_ms=0.6238 errors=0
W1_DIRECT_N32_ABBA_DECISION overall=DRIFT_FAIL verdict=DRIFT_FAIL window_verdict=FAIL errors=0 warnings=0 exit=1
W1_DIRECT_N32_ABBA_WINDOW verdict=FAIL win=w1dv2-20261217-1715 reason=decision_DRIFT_FAIL arm_rc=0/0/0/0 decision=DRIFT_FAIL prod_cache_ok=1 restore_ok=1
```

## 结论摘要

1. 原窗唯一失败项是 **driftB=0.6272% > 0.5%**（对应 |B1−B2|=0.3638ms，允许 0.2900ms，超限 0.0738ms）；driftA=0.3676% 通过。所有硬门均 PASS：四臂 rc=0/0/0/0、CAP 8/8、metrics 8/8、K_steps=[16,16,16]、独立 cache/seed 校验通过、prod cache 新增/删除 0、restore active/NR0/NPU 8。收益信号很强：savings=+4.1959ms/+6.7263%，pair1=+4.2633ms、pair2=+4.1284ms，savings 为 floor 的 6.73 倍，且全部 12 个 `A-B` repeat 配对差最小也有 3.6178ms。
2. driftB 不是 B1/B2 离散型差异：B1/B2 的三个 repeat 中位分布重叠，B2 只在 2/3 个 repeat 比 B1 慢（重复差 `+0.8020/-0.0640/+0.2544ms`）；B1/B2 重复内极差分别为 0.910%/0.586%（B1 0.910% > 臂间 driftB 0.627% > B2 0.586%，同量级）。且 A 臂同样出现“第二次 occurrence 更慢”（A2−A1=+0.2289ms；B2−B1=+0.3638ms），pair 收益之差仅 0.1349ms → 主要是重复噪声加共模时间/顺序漂移，不是 B 臂特有的不稳定。
3. 负载/缓存均无足以解释该 drift 的偏差证据：负载 1m 边界值 7.53–10.36（256 核；max 10.36，status OK），且方向不与 B1/B2 对齐；B1/B2 `prefill_long` 均值仅差 0.068ms（0.004%）；两 B 臂均从同一 896 文件 warm seed 各自编译同一组 16 个 deep_ep direct kernels，prod cache delta=0。B1 额外编译 4 个 deep_gemm metadata kernels（B2 为 0），属 warmup/形状相关 JIT 差异，未见 decode 冷启动特征。
4. **建议：适合做一个新的独立-cache 确认窗，但只能做一次，且必须在窗口前冻结预注册。** 理由：效应大且在所有 repeat 配对下稳定；唯一失败门槛是边际 drift（0.0738ms 超限），且来源与噪声一致；同阈值下不挑 run 的独立复验是唯一合规路径。风险：本窗重复内极差 0.586%–1.808%，0.5% drift 门低于观测噪声底；诊断性重采样显示同协议重跑时仅约 11.6% 概率 A/B 两臂 drift 同时 ≤0.5%（A 臂≈81%、B 臂≈38% 概率单臂超门）。因此若再次仅因 drift 失败，应停并交 owner 决定协议/门槛治理，禁止连续重跑到 PASS。

## 1. 臂级实测数据

### 表 1：四臂 decode 与 per-repeat 实测（N=32，gate5，8-rank direct）

| 臂 | 角色/flag | decode_step_ms（48-wall 中位） | tok/s（whole-node） | 3 个 repeat 中位 [r1,r2,r3] (ms) | repeat 极差 (ms / %) | prefill_tok_s | K_steps | 硬门 |
|---|---:|---:|---:|---|---:|---:|---|---|
| A1 | A / 0 | 62.2649 | 513.93 | [62.6105, 62.5771, 61.9596] | 0.6509 / 1.051% | 1931.62 | [16,16,16] | PASS（rc=0, CAP 8/8, metrics 8/8） |
| B1 | B / 1 | 58.0016 | 551.71 | [57.6961, 58.2211, 58.0874] | 0.5250 / 0.910% | 1950.90 | [16,16,16] | PASS（rc=0, CAP 8/8, metrics 8/8） |
| B2 | B / 1 | 58.3654 | 548.27 | [58.4981, 58.1571, 58.3418] | 0.3410 / 0.586% | 1925.44 | [16,16,16] | PASS（rc=0, CAP 8/8, metrics 8/8） |
| A2 | A / 0 | 62.4938 | 512.05 | [62.2382, 62.0376, 63.1592] | 1.1216 / 1.808% | 1942.03 | [16,16,16] | PASS（rc=0, CAP 8/8, metrics 8/8） |

口径：N=32；每臂独立 8-rank gate5 进程；`decode_step_ms` 为 3 repeats×16 步 = 48 个 `decode_wall` 的合并中位；`tok/s = N×1000/decode_step_ms`。本表不是 CPU/GPU 利用率口径；该窗未记录 NPU 利用率/频率/温度。
证据：`evidence/A1/perf_n32.json:42,44,141,212`（各臂同构）；各臂 `perf_n32.log` 的 `METRICS_ROW`：A1:1003、B1:1003、B2:1015、A2:1007；硬门见 `evidence/window.log:56-57,81-82,106-107,131-132`；`evidence/verdicts.txt`。

### 表 2：pair 差、drift 与预注册判定

| 指标 | 数值 | 预注册门/口径 | 判定 |
|---|---:|---|---|
| A_mean = (A1+A2)/2 | 62.3794 ms | — | — |
| B_mean = (B1+B2)/2 | 58.1835 ms | — | — |
| savings = A_mean−B_mean | +4.1959 ms（+6.7263%） | ≥ floor_ms 且 ≥1.0% | PASS |
| floor_ms = max(0.5, 1.0%×A_mean) | 0.6238 ms | — | savings/floor=6.73× |
| pair1 = A1−B1 | +4.2633 ms | > 0 | PASS |
| pair2 = A2−B2 | +4.1284 ms | > 0 | PASS |
| pair1−pair2 | 0.1349 ms | 诊断量 | 两 pair 同正，差仅 3.2% savings |
| driftA = abs(A1−A2)/min(A1,A2)×100% | 0.3676%（差 0.2289ms，允许 0.3113ms） | ≤0.5% | PASS |
| driftB = abs(B1−B2)/min(B1,B2)×100% | 0.6272%（差 0.3638ms，允许 0.2900ms，超限 0.0738ms） | ≤0.5% | **FAIL** |
| 预注册最终判定 | DRIFT_FAIL / window FAIL | 全门通过才 BENEFIT | 原判保留 |

注：`decision.json` 的 `meets_benefit_criteria=true` 只覆盖收益/配对子条件；`drift_ok=false` 触发最终 `DRIFT_FAIL`（`evidence/decision.json:36,108-126,164,169`；`evidence/window.log:156-159`）。阈值与公式来源：`w1-visfix2-abba-sync/PREREG-DECISION.md`；该窗没有 2×drift 附加条件，阈值不得放宽。

## 2. drift 归因：B1/B2 离散、负载还是缓存偏差

### 表 3：重复内离散 vs 臂间 drift 的证据

| 观察 | A1 vs A2 | B1 vs B2 / 相关证据 | 含义 |
|---|---:|---|---|
| 臂间差（drift 分子） | +0.2289 ms（0.3676%） | +0.3638 ms（0.6272%） | 第二 occurrence 均变慢；B 超门 0.0738ms |
| 重复内中位极差 | A1 0.6509ms（1.051%）；A2 1.1216ms（1.808%） | B1 0.5250ms（0.910%）；B2 0.3410ms（0.586%） | 四臂重复内极差均大于 0.5% 门（0.586%–1.808%）；B 臂间 drift 与重复内极差同量级（B1 0.910% > 0.627% > B2 0.586%） |
| 逐 repeat 中位比较 | A1 [62.6105,62.5771,61.9596]；A2 [62.2382,62.0376,63.1592] | B1 [57.6961,58.2211,58.0874]；B2 [58.4981,58.1571,58.3418]；B2−B1=[+0.8020,−0.0640,+0.2544] | B2 仅 2/3 repeat 较慢；A2 仅 1/3 repeat 较慢，drift 由离散 repeat 驱动 |
| 重复配对差 A−B | A1−B1=[4.9144,4.3560,3.8722]；A2−B2=[3.7401,3.8805,4.8174] | 另两交叉配对 A1−B2、A2−B1 也全正；全部 12 对最小 3.6178ms | 收益在任意 repeat 配对下都存在，远大于 floor 0.6238ms |
| 置换检验（repeat 中位均值） | 观测 0.0959ms，p=0.8（精确 20 种分配） | 观测 0.3308ms，p=0.2（精确 20 种分配） | 诊断性：两臂的重复中位差异均不显著，B 略强但仍与噪声相容 |
| 第一 decode step 中位 | A1 50.58 / A2 50.23 | B1 46.77 / B2 46.73 | B2 无冷 cache/JIT 慢启动特征 |
| prefill_long 三次均值 | A1 1830.065 / A2 1831.196（+0.062%） | B1 1834.401 / B2 1834.333（−0.004%） | B1/B2 prefill 阶段几乎一致，未见 B2 主机整体变慢 |

### 表 4：负载、缓存与 prefill 对照

| 臂 | 1m load 开始→结束 | 新增 cache 文件数 | 新编译 deep_ep direct kernels | 额外 deep_gemm metadata kernels | prefill_long 均值 (ms) | prefill_short 均值 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 9.98 → 8.23 | 0 | 0 | 0 | 1830.065 | 256.482 |
| B1 | 8.23 → 7.53 | 80 | 16 | 4（sparse_mqa_logits_metadata） | 1834.401 | 273.532 |
| B2 | 7.53 → 10.36 | 64 | 16 | 0 | 1834.333 | 255.434 |
| A2 | 10.36 → 9.09 | 8 | 0 | 2（sparse_mqa_logits_metadata） | 1831.196 | 267.917 |

口径与证据：`load=1m 5m 15m`，表中只取 1m；`nproc=256`（`window.log:2`）；`decision.json` 的 `load_max_1m=10.36`、`load_status=OK`（`decision.json:50-51`）；单臂边界负载见 `window.log:40-41,65-66,90-91,115-116`。cache delta 见 `window.log:54,79,104,129`；新编译 kernel 名称清点见 `evidence/cache_new_files.txt`（远端只读对比 warm-seed 896 文件）。`prefill_long/short` 由各臂 `perf_n32.json` 的 3 次采样取均值。

**归因结论**：
- **不是 B1/B2 离散型不稳定**：两臂 repeat 中位分布重叠，B2 仅 2/3 repeat 更慢，臂间 driftB（0.627%）小于 B1 自身重复内极差（0.910%），与 B2 重复内极差（0.586%）同量级；B 臂两个值都落在常规 repeat 散布内。
- **不是负载饱和**：256 核负载 7.53–10.36（<5% 占用）且方向不一致——B2 比 B1 慢，但 B2 起始负载更低；A2 比 A1 慢，起始负载略高。B1/B2 的 `prefill_long` 均值几乎相同，不支持 B2 期间存在主机级系统性变慢。
- **不是明显的 direct-cache 偏差**：四臂 cache 根独立、warm seed 均为同一 896 文件清单且逐字节一致；B1/B2 都新编译同一组 16 个 deep_ep direct kernels；prod cache 新增/删除均为 0（`window.log:142`）。B1 额外编译 4 个 deep_gemm metadata kernels、A2 额外 2 个，只发生在 warmup/prefill 阶段；对应 `prefill_short` 偏高但 `prefill_long` 不变、decode 首步也无冷启动特征，无法据此把 driftB 归因于缓存。
- **主要来源判定**：重复级噪声 + 共模时间/顺序漂移。A2−A1 与 B2−B1 同为正（+0.2289/+0.3638ms），pair 收益差仅 0.1349ms，说明两个臂的第二次 occurrence 受同向慢漂移影响；但本窗未采集 NPU 频率/温度/利用率，无法进一步区分热/时钟/共享主机背景噪声与随机重复噪声。此限制不改变原窗 FAIL 判定。

## 3. 新独立-cache 确认窗建议

### 3.1 判断与理由

**适合启动一个、且仅一个**新的独立-cache 确认窗（保留原 FAIL 窗、不挑 run、阈值不变）。理由：
1. 收益信号在所有 pair 与所有 repeat 配对下都稳定为正且远超 floor（最小 repeat 配对差 3.6178ms ≈5.8× floor；savings 6.73× floor），不是靠挑选某个 run 得出的边际收益。
2. 唯一失败项 driftB 仅超门 0.0738ms（0.127 个百分点），且归因证据显示它是重复离散/共模时间漂移，而非 B1/B2 离散、负载饱和或 direct-cache 异常；这正属于“需要独立窗口复验是否噪声”的情形。
3. 所有硬门与隔离/恢复门均已 PASS，说明确认窗可以只针对 drift 门做同名同协议复验，无需改候选代码或 cache 协议。

### 3.2 风险与前置约束

- **drift 门紧于噪声底**：本窗四臂 repeat 中位极差 0.586%–1.808%，均大于 0.5%；诊断性重采样（非预注册判定）显示同协议再跑时 A 臂约 81.1%、B 臂约 38.3% 概率 drift>0.5%，A/B 两臂同时 ≤0.5% 的概率约 11.6%。因此新窗很可能再次仅因 drift 噪声失败；这不是效应倒退的证据。
- **多重检验/选择性重跑风险**：在看到 FAIL 后再开窗，若没有“只做一次、无论结果都报告”的预先承诺，会被视为 optional stopping。必须冻结新窗预注册、规定最多一次确认、两窗都完整报告，禁止挑 run 或只报新窗。
- **协议改动风险**：增加 repeats/ABBA blocks、预编译 B 臂 direct cache、或改用基于 repeat 方差的 drift 统计，都属于协议变更，必须在运行前另立预注册并由 owner 批准；不能在确认窗中同时改协议，否则失去与本 FAIL 窗的直接可比性。
- **缓存 warmup 非完全确定**：每臂独立 cache 且从同一 seed 复制保证了隔离，但 B 臂每次都会新编译 direct kernels，且本次出现 B1 额外 4 个 deep_gemm metadata kernels、B2 0 个的差异。重开窗时这种差异可能复现；不建议在确认窗内临时改 cache 流程，但建议保留现有 cache 新增文件清单和 prefill_long 作为诊断证据。
- **缺少 NPU 遥测**：本窗未记录 NPU 频率/温度/利用率，无法完全排除共模热/时钟漂移。新窗可预先声明采集边界负载与可见的 NPU 读数作为非门诊断，但不得让采集改变定时协议。
- **接受政策需先定**：原窗 FAIL 保留。即使确认窗 PASS，也只能证明在第二个独立预注册窗复现 BENEFIT；候选是否接受取决于 owner 在运行前声明的政策。若政策要求所有预注册窗均 PASS，则原窗 FAIL 已使候选保持未接受，新窗仅提供复现证据；若政策允许“预注册一次性确认窗 PASS 即复现”，则须在窗口前明文写出。

### 3.3 新窗预注册措辞（建议，窗口运行前冻结）

```text
# PREREG：W1 direct combine N=32 独立-cache 确认窗（一次性复验）

- 窗口 ID：<NEW_WIN_ID>（新目录，不覆盖 w1dv2-20261217-1715）；日期：<RUN_DATE>；运行前冻结。
- 原窗状态：w1dv2-20261217-1715 判定 DRIFT_FAIL / window FAIL；原文件与判定完整保留，不追溯改判、不挑选 run。
- 复验对象（与 W1 visfix2 完全相同）：候选 combine-w1-direct；A = P1b fork + engram 隔离 DeepInfer + UB950_EP_COMBINE_DIRECT=0；B = DeepEP-direct-visfix2 fork + 同一 engram 隔离 DeepInfer + UB950_EP_COMBINE_DIRECT=1。完整 20 项 pin/路径/环境以原窗 expected_pins.txt/expected_identity.txt 为准（fork_a_py=1cfafbd9…、fork_b_tn=d7380ce8…、fork_b_direct=0cd33bcd…、fork_b_scatter=e17a23d8…、fork_b_c_so=df3b8490…、gate5=28234031…、warm_seed_manifest=d0072233…）。任何代码、pin、warm seed 或环境变化都不属于本确认窗，另立预注册。
- 协议：A1→B1→B2→A2；N=32；每臂 fresh 8-rank gate5 进程；每臂独立可写 JIT cache，从同一 pin 的 896 文件 warm seed 逐字节复制；cache 根互异、DJ_JIT_CACHE_DIR 未设置、prod cache 新增/删除=0；decode_step_ms = 3 repeats×16 步 = 48 个 decode wall 的合并中位；证据目录与文件命名沿用原窗。
- 阈值与判定公式（完全不变）：floor_ms=max(0.5ms, 1.0%×A_mean)；A_mean=(A1+A2)/2，B_mean=(B1+B2)/2，savings_ms=A_mean−B_mean；BENEFIT 当且仅当全部硬门通过 ∧ driftA≤0.5% ∧ driftB≤0.5% ∧ pair1>0 ∧ pair2>0 ∧ savings_ms≥floor_ms ∧ savings_pct≥1.0%；driftA=|A1−A2|/min(A1,A2)×100%，driftB=|B1−B2|/min(B1,B2)×100%；无 2×drift 附加条件，不改阈值、不改公式。
- 硬门（不变）：四臂 rc=0；CAP 8/8；decode K_steps=[16,16,16]；metrics 8/8；cache/seed/env/JSON 完整；prod cache 新增/删除 0；restore active/ready/NRestarts=0/NPU 8；20 项 pin 前后一致；warm seed manifest 未变。
- 次数与停止规则：本确认窗只执行一次；无论 PASS、DRIFT_FAIL、GATE_FAIL 或 REGRESSION，均不自动追加下一次确认窗，不得以重复开窗直到 PASS 替代协议/阈值决策。
- 结果解释（运行前冻结）：
  * 新窗按同一 decider 独立 PASS/BENEFIT：记录为 W1 direct 收益在第二个独立预注册窗复现（REPLICATED）；原 FAIL 窗保留。候选接受由 owner 按运行前声明的政策裁定；若政策要求原窗也 PASS，则候选仍保持未接受，本窗仅作复现证据。
  * 新窗 DRIFT_FAIL 且 savings/pair 仍满足：记录为 INCONCLUSIVE_DRIFT；不自动接受、不再自动重跑，交由 owner 决定是否另立协议预注册。
  * 新窗 REGRESSION 或 GATE_FAIL：按对应失败处理并停止。
- 报告义务：同时报告原窗 w1dv2-20261217-1715 与新窗全部原始证据/sha256；禁止只报新窗、禁止合并两窗或挑选 run 改判。
```

## 4. 复算与证据索引

- `evidence/decision.json`：原窗 decision（`verdict`/`window_verdict` 在 164/169 行；`decision_line` 在 36 行；`results.32` 在 108–126 行；`load_max_1m/load_status` 在 50–51 行）。
- `evidence/window.log`：窗口时间线、四臂 perf/rc/CAP/cache、restore、隔离校验、最终 FAIL（关键行：2, 40–41, 56–57, 65–66, 79, 81–82, 90–91, 104, 106–107, 115–116, 129, 131–132, 138, 141–142, 154, 156–159）。
- `evidence/A1|B1|B2|A2/perf_n32.json` 与 `perf_n32.log`：臂级 ladder、48 个 decode wall、prefill samples、capacity gate、`METRICS_ROW`/`METRICS_RESULT`。
- `evidence/cache_new_files.txt`：四臂新增 cache kernel 清单（只读远端对比 warm-seed；B1/B2 direct 16 个 kernel 相同；B1 多 4 个 deep_gemm metadata，A2 多 2 个，A1 0 个）。
- `recompute.py` / `recompute.json`：本报告所有汇总数、重复极差、全部 12 个 repeat 配对差、置换检验和诊断重采样的可复现产物。

**未做**：未跑 NPU；未改远端窗口/脚本/缓存/服务；未对原窗做任何重判或覆盖。
