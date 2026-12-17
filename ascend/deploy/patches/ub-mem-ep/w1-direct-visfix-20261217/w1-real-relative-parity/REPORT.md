# REPORT：w1-real-relative-parity（W1 真实模型 relative parity 窗口包）

- 席位：scheduled worker `agent-249`；parent `lead`；root task `w1-real-relative-parity`。
- 时间：2026-12-17 17:00–17:09 +08（Asia/Shanghai）。
- 边界：只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-real-relative-parity/`；**未运行 NPU、未停/启服务、未 staging、未写远端/生产源码/cache**；远端只做只读 sha256sum / grep / systemctl 状态读取（2026-12-17 17:03 前后）。
- 判定行：`W1_REAL_RELATIVE_PARITY_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; REMOTE_PINS_VERIFIED=YES; SELFTEST=PASS; HOST_CASES=9; A=P1b_old_path+engram_direct0; B=visfix2_direct1+same_engram; WINDOW_SCRIPT=npu_w1_real_relative_parity.sh`

## 1. 结论与交付物

本包在现有 `real_model_tn_parity_final.py` / `compare_real_parity_final.py` / `relative_gate_final.py` / `window_final_real_parity.sh` 与 `w1-direct-abba-gate5` 窗口协议、`w1-model-smoke-harness` 缓存通道读取基础上，构造 A/B 真实模型 relative parity 窗口：A1/A2 走当前 P1b fork 旧路径（`UB950_EP_COMBINE_DIRECT=0`），B1/B2 走 `DeepEP-direct-visfix2` fork（`UB950_EP_COMBINE_DIRECT=1`），两侧共用同一 `DeepInfer-exp-engram` 隔离副本与同一组 teacher-forced 输入；8 rank 独占窗口四臂 `A1→B1→B2→A2`。

表 1：本 task 目录产物（口径：本机现读；sha256 见 `MANIFEST.sha256`）

| 文件 | 用途 |
|---|---|
| `npu_w1_real_relative_parity.sh` | 主窗口脚本：lock→preflight(pin/服务/磁盘/端口/warm seed/隔离 verify)→停服→四臂→compare→relative_gate→trap restore→prod cache/postcheck；`PREFLIGHT_ONLY=1` 只读预检；`SELFTEST=1` host 自检 |
| `real_model_tn_parity_w1_relative.py` | 真实模型 worker：old/direct 两臂、8-rank `launch_dp`、teacher-forced token logprob/top-3、缓存几何/容量、overflow、`bad_combine/bad_wait`、`token_err/relay_err/bad_route`、capture/timed 路径证据、fork/engram pin 强校验 |
| `compare_relative_parity_w1.py` | 四臂比较器：schema/pin/env/8 rank/输入 spec 一致性/容量/overflow/错误通道/路径证据硬门 + ABBA logprob 输出差异与 strict/relative 判定 |
| `relative_gate_w1.py` | 同窗 AA 噪声统计相对门（mean≤1.25×AA、p99≤1.25×AA、top1 z≤1.96；仅描述性） |
| `w1_relative_channels.py` | host-safe 通道与 overflow 校验共享模块（`_static_cache` 枚举、eager 读数、direct 必需字段/零值门） |
| `pins.json` | 全部冻结 pin（A/B fork、engram、prod pcie_engram、iso 脚本、warm seed manifest、几何、NS/scenario） |
| `selftest_w1_relative.py` / `selftest.sh` / `selftest.out` / `selftest_window.out` | 纯 host 自检与实跑输出（9 host cases） |
| `README.md` / `REPORT.md` / `MANIFEST.sha256` | 快速使用 / 本报告 / 产物校验和 |

## 2. A/B 对比口径

表 2：A/B 身份与仅允许的差异（pin 均于 2026-12-17 远端只读 `sha256sum` 现读一致）

| 项 | A1/A2（old 臂） | B1/B2（direct 臂） | 口径/门 |
|---|---|---|---|
| DeepEP fork | `/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b` | `/home/mch/dev/bench-noub/perf-curve-20261215/p2-w1-direct/forks/DeepEP-direct-visfix2` | 两 fork realpath 不同；`_C.so`/`ub_ep.py`/`ub_ep_tn.hpp` 必须不同；不允许 A=B |
| `deep_ep/buffers/ub_ep.py` | `1cfafbd9…`（无 direct env） | `e70aff8a…`（含 `UB950_EP_COMBINE_DIRECT`、`token_err/relay_err/bad_route`） | worker + comparator pin |
| `ub_ep_tn.hpp` | `98fc93ee…` | `d7380ce8…`（visfix `DataSyncBarrier<DDR>`） | pin；均含 C1 marker/`kMaxRecv=896`/outpack/static_assert≥11 |
| `ub_ep_t1.hpp` | `0d357933…` | `0d357933…`（未改） | pin + `if (src_row < 0)` p1b marker |
| `csrc/ub_ep_probe.hpp` | `2d13fda7…` | `847c84e7…` | pin |
| `ub_ep_direct.hpp` | 无 | `0cd33bcd…`（visfix2 write_ext UB/MTE3 修复） | B 必需 pin + direct kernel markers；A 要求无 direct header sha |
| `ub_ep_direct_layout.hpp` / `ub_scatter.hpp` | 无 | `6f5d7855…` / `e17a23d8…` | B 必需 pin |
| `deep_ep/_C*.so` | `3faa3ec1…`（10,496,784B 级旧 _C） | `df3b8490…`（header-only JIT 新 _C） | 每 fork 恰 1 个、realpath 在 fork 内、pin |
| `UB950_EP_COMBINE_DIRECT` | `0` | `1` | 窗口每臂显式 export；worker env + comparator 双重校验 |
| 隔离 DeepInfer / engram | `DeepInfer-exp-engram`（`pcie_engram.py f3dab1a7…`、gate5 `28234031…`、DI `_C.so 3f729146…`） | **同一副本** | A/B 共享 exp；不得泄漏 prod `/home/mch/dev/DeepInfer` |
| prod 对照 | `/home/mch/dev/DeepInfer/deepinfer/pcie_engram.py 1f9a47a1…` | 同左 | 窗口只读 pin；不写 prod |
| 模型/输入 | `DeepSeek-V4.1-Flash-1214`；`PARITY_NS=4,8,16,32`；`PARITY_SCENARIOS=diverse`；`golden_len=65`；`prompt_len=8`；`top_logprobs=3`；`seed_base=2026121500`；`batch=2048`、`len=32768`、`eplb=0` | 同左 | 每臂同一 `spec_hash`、同一 prompts/goldens/seeds；`golden_token_ids` teacher-forcing |
| 输出/令牌口径 | `samples[].ids/lps/top_ids/top_lps`：65 步 teacher-forced token logprob + top-3 token/logprob；`ids` 必须全等 golden | 同左 | 跨臂比较：`max_abs`/`mean_abs`/`p95`/`p99`/decode/prefill、top-1 一致率、top-3 重叠；每 N/rank 样本数完整 |
| 容量口径 | tiered 表：N=4 `C=36,m_recv=144,cap6`；N=8 `C=70,m_recv=280,default`；N=16 `C=101,m_recv=404,default40`；N=32 `C=224,m_recv=896,margin124` | 同左 | 每个 buffer 的 `_static_cache` T=N,K=6 几何必须逐项相等；`capacity/pad/bad_meta` 全零；B 缓存 `direct_ready=True`、guard_reason 为空；A 不得出现 direct cache |
| 错误通道口径 | `bad_combine`/`bad_wait` 若存在必须=0（P1b 无 direct 张量，允许 absent/None）；`token_err/relay_err/bad_route` 允许 unavailable，若存在必须全零 | `check_capacity_overflow` 必须含 `bad_combine=0,bad_wait=0`；每个 direct_ready cache 必须 present+available 且 `token_err=relay_err=bad_route` nonzero=0，eager 读取不得 `sync_skipped` | worker `channels_ok` + comparator 硬门；eager 读在 `torch.npu.synchronize()` 之后，capture 路径不读 tensor 值 |
| 路径证据口径 | capture：`dispatch_fast_tn_TN>0`、`combine_begin_tn>0`、`combine_fast_tn_side/final>0`，direct counts=0；timed replay 不得出现 direct/generic/t1 错路径 | capture：`dispatch_fast_tn_TN>0`、`combine_begin_tn>0`、`combine_begin_direct>0`、`combine_direct_side_tn>0`、`combine_direct_final_tn>0`，old tn side/final/full=0；timed replay 不得出现 old tn/generic/t1 错路径 | comparator 逐 rank 硬门 |
| JIT cache | 每臂独立 `$OUT/<arm>/cache/deepinfer`（从 896-file `warm_seed_manifest=d0072233…` 复制并逐字节比对 manifest）；`EP_JIT_CACHE_DIR=$cdir/deepinfer/deep_ep` 单根，无 `:`/prod 回退 | 同左 | warm seed 前后完整性；A 缓存含 7 个旧 kernel、不得含 9 个 direct kernel；B 缓存必须含 9 个 direct kernel；prod `~/.dj`/`~/.tilelang` 窗口前后/每臂后 new/removed=0 |

参考脚本口径：`real_model_tn_parity_final.py` 的 `create_llm` + `launch_dp` + teacher-forcing/缓存几何实现；`window_final_real_parity.sh` 的锁/停服/trap restore/ISOLATION_VERIFY/postcheck 结构；`w1-direct-abba-gate5` 的 A/B fork pin、`UB950_EP_COMBINE_DIRECT`、direct kernel cache 证据与 prod cache 快照；`w1-model-smoke-harness` 的 `_static_cache` 分项读取。

## 3. 窗口脚本协议与判定条件

1. **独占与预检**：`flock -n $ROOT/window.lock`；`PREFLIGHT_ONLY=1` 在不停服、不跑 NPU 下执行 lock/OUT 创建、stage sha、A/B fork/engram/prod/env/verify 脚本/warm seed manifest pin、两 fork `isolate_verify`（`--check-service --check-caches --gate5-sha`）、服务 active+healthz ready+`NRestarts=0`、`npu-smi OK=8`、磁盘 ≥10GiB、端口 30481–30484 空闲、无残留进程、load1≤32。任一失败 exit 3 且服务未停。
2. **四臂执行**：停 `ub950-api.service` 并断言 inactive/NPU 8；`prepare_warm_seed`（896 files，manifest 校验，只读）后按 `A1(old,direct=0)→B1(direct,direct=1)→B2(direct,direct=1)→A2(old,direct=0)` 运行；每臂独立缓存根、独立端口、独立 `timeout 2400s` 8-rank worker 进程，`PYTHONPATH` 首三段为 `$fork:$EXP/vendor/DeepSelect:$EXP` 加 `$EXP/examples`，无 prod 泄漏。
3. **每臂门**：rc=0；8 个 `${tag}_rank{0..7}.json` 均存在；`env_check_ok`；日志无 `PARITY_FAIL` 且 `PARITY_RANK` ≥32 行（8 rank×4 N×1 scenario）；`check_cache_kernels` 通过；prod dj/djt/tilelang 每臂 new/removed=0；无残留 worker；NPU OK=8。
4. **恢复与后检**：`trap EXIT/INT/TERM` 无论正常/异常均 `restore` 服务并等待 `/healthz engine:ready`、`active`、`NRestarts=0`、NPU OK=8；`post_restore` 校验 prod `~/.dj/cache`、`~/.dj/tmp`、`~/.tilelang` new/removed=0，两 fork `isolate_verify` PASS，20 项 pin 前后一致，warm seed intact，stray=0；restore 失败 exit 98。
5. **模型 parity 判定**：comparator 逐 N/rank 硬门（schema/arm/adapter/env/pin/provenance/EXP 隔离/模型指纹/8 rank/相同 `spec_hash` 和 `spec`/每个 sample 长度 65、golden 全等、有限、top-3 完备非占位/overflow/capacity 几何/direct cache/通道/路径证据）全部通过后，按同窗 AA 噪声（`A1_vs_A2`、`B1_vs_B2`）与 AB 四对（A1/A2 vs B1/B2）计算：
   - 严格：`ab_max≤0.02 ∧ ab_mean≤0.005 ∧ noise_max≤0.02 ∧ noise_mean≤0.005` → `PASS_STRICT`；
   - 相对：`ab_max≤1.25*noise_max+0.02 ∧ ab_mean≤1.25*noise_mean+0.005 ∧ top1_min≥noise_top1−1.0pp` → `PASS_RELATIVE`；否则 `FAIL_PARITY`；缺文件/硬门失败 `FAIL_HARD`。
6. **统计相对门**：`relative_gate_w1.py` 对每个 N/diverse 要求 comparator verdict ∈ {`PASS_RELATIVE`,`PASS_STRICT`} 且 `mean_ab≤1.25*mean_noise`、`p99_ab≤1.25*p99_noise`、`top1_z≤1.95996`，输出 `POSTHOC_RELATIVE_PASS/FAIL`。
7. **窗口最终判定**：四臂 rc=0 ∧ 每臂缓存/通道/容量门通过 ∧ prod cache 前后一致 ∧ warm seed intact ∧ 20 pin post 一致 ∧ 两 fork isolate post PASS ∧ restore_ok=1 ∧ comparator rc ∈ {0,2} ∧ relative_gate rc=0；comparator rc=0 且全部 `PASS_STRICT` → exit 0 `PASS_STRICT`；comparator rc=2 → exit 2 `PASS_RELATIVE_ONLY`；否则 exit 1 `FAIL`（或 98 restore 失败）。**输出中必须保留 `PASS_RELATIVE_ONLY` 不是模型级等价的披露说明（沿用 0230 窗结论）。**

## 4. 命令

本机 host-only（已执行，无 NPU/ssh）：

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-real-relative-parity
bash -n npu_w1_real_relative_parity.sh
bash selftest.sh              # 等价 SELFTEST=1 bash npu_w1_real_relative_parity.sh
python3 -B -m py_compile real_model_tn_parity_w1_relative.py compare_relative_parity_w1.py relative_gate_w1.py w1_relative_channels.py
```

远端 staging（本任务未执行；只上传，不运行）：

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215; STAGE=$ROOT/w1-real-relative-parity
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 real_model_tn_parity_w1_relative.py compare_relative_parity_w1.py relative_gate_w1.py w1_relative_channels.py npu_w1_real_relative_parity.sh pins.json root@123.207.203.54:$STAGE/
```

只读预检（由 Lead 在 NPU 主机执行；不停服、不跑 NPU）：

```bash
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-real-relative-parity && PREFLIGHT_ONLY=1 WIN_ID=w1relpre-$(date +%Y%m%d-%H%M%S) bash npu_w1_real_relative_parity.sh'
```

正式 8-rank 独占窗（由 Lead 在独占窗口执行；tmux 建议；不要外层重复持同一 `window.lock`）：

```bash
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-real-relative-parity && WIN_ID=w1rel-$(date +%Y%m%d-%H%M%S) bash npu_w1_real_relative_parity.sh'
```

期望判定行模板（实际以设备输出为准）：

```text
W1_REAL_RELATIVE_PARITY_WINDOW verdict=PASS_STRICT win=<WIN> order=A1-B1-B2-A2 arms=0/0/0/0 compare_rc=0 relgate=0 cache_ok=1 restore_ok=1 compare=<...>/p1b_vs_visfix2/parity_compare.json relative_gate=<...>/p1b_vs_visfix2/relative_gate.json <ts>
W1_REAL_RELATIVE_PARITY_WINDOW verdict=PASS_RELATIVE_ONLY win=<WIN> order=A1-B1-B2-A2 arms=0/0/0/0 compare_rc=2 relgate=0 cache_ok=1 restore_ok=1 ...
PARITY_RELATIVE_GATE verdict=POSTHOC_RELATIVE_PASS window=<WIN> gate=mean<=1.25xAA_p99<=1.25xAA_top1_z<=1.96 ns=4,8,16,32 scenarios=diverse original_overall=PASS_RELATIVE_ONLY comparator_all_relative=1
```

## 5. 本机 selftest 实测与 pin 证据

`bash selftest.sh` 实测末行（`selftest.out`）：

```text
SELFTEST_CHANNELS verdict=PASS
SELFTEST_OVERFLOW verdict=PASS
SELFTEST_COMPARATOR_CLEAN verdict=PASS
SELFTEST_COMPARATOR_NEGATIVES verdict=PASS cases=7
SELFTEST_W1_RELATIVE_ALL verdict=PASS
```

覆盖：旧路径 cache 无 direct 通道允许、direct cache 三通道零值、`token_err` 非零/缺 `relay_err`/graph `sync_skipped` 负例；old overflow 无 `bad_combine` 允许、direct 缺 `bad_combine`/非零负例；合成 A1/B1/B2/A2×8 rank×N=4/8/16/32 四臂夹具经 comparator 得 `PASS_RELATIVE_ONLY` 且 relative_gate 得 `POSTHOC_RELATIVE_PASS`；7 个负例（env direct flag 错、`bad_combine=5`、`token_err` 非零、容量 C 错、direct 路径证据缺失、pin 篡改、AB logprob 回归 `FAIL_PARITY`）均按预期失败；窗口/worker 中 pins.json 全部 sha 常量静态一致检查。

远端只读 pin 核对（2026-12-17 17:03 前后，无 NPU/无写入）：A 5 文件、B 8 文件、engram 3 文件、prod `pcie_engram.py`、env_exp.sh、verify_isolation.py 全部与 `pins.json` 一致；warm seed 896 files、manifest `d0072233…` 一致；远端 `ub950-api.service active`、`NRestarts=0`、`npu-smi OK=8`。

## 6. 限制与未验证项

1. **未运行 NPU**：四臂 8-rank 真实模型推理、direct 9 个 kernel JIT 编译、CAP/通道真实数值、restore/服务恢复、prod cache 隔离均待 Lead 在独占窗口执行；本包仅完成脚本、pins、host selftest。
2. **严格 parity 预计不可达**：沿用 0230 窗实测同臂 AA logprob 噪声约 0.2–0.5，远高于 strict 0.02/0.005；窗口很可能以 `PASS_RELATIVE_ONLY`（exit 2）收口，必须同时披露 comparator 原始 verdict 与 relative gate 结果，不得写成模型级等价。
3. **diverse 单场景**：沿用现有稳定 real parity 口径 `PARITY_SCENARIOS=diverse`，未纳入 identical（历史 capacity overflow 边界）；如需要 identical 需另立预注册窗口。
4. **未做 gate5 性能测量**：本包只复用 gate5 的 cache/pin/env/restore 协议与 fork 身份，不运行 gate5 性能窗；性能 benefit 仍由 `w1-direct-abba-gate5` 单独证明。
5. **脚本未 staging**：远端尚无本包文件；Lead 按 §4 上传并先跑 `PREFLIGHT_ONLY=1`。失败窗保留完整 `$OUT`，不覆盖、不改阈值。
