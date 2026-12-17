# REPORT：w2-error-scan-device-package（`ub_direct_error_scan_v2` 设备 parity/基准窗口包）

- 席位：scheduled workers `agent-259`（初版包）/`agent-260`（prewarm context 修复）；parent `lead`；root task `w2-error-scan-device-package` / `w2-error-scan-parity-fix`。
- 时间：2026-12-17 19:38–20:1x +08（Asia/Shanghai）。
- 边界：只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-device-package/`；**未运行 NPU、未在远端构建、未停/启服务、未改共享 fork/生产缓存**；仅只读 SSH 拉取首轮失败日志副本到本目录；未 commit/push。
- 判定行：`W2_ERROR_SCAN_DEVICE_PACKAGE verdict=PACKAGE_READY_NOT_EXECUTED; NPU_RUN=NO; BUILD_ON_NPU_RUN=NO; SHARED_FORK_TOUCHED=NO; PROD_CACHE_TOUCHED=NO; CASES=56; STEPS=68; MATRIX_OUTPUTS=136; HOST_SELFTEST=PASS(162/162); FIRST_DEVICE_WINDOW=FAIL_PREWARM_ACL_CONTEXT(win=w2errscan-20261217-1955); PARITY_RERUN=PENDING; ABBA_TEMPLATE=PREREG_N32_4ARM`（实测行见 `selftest.out`）。
- 口径：**[本机实测]** 本机 Python/bash/sha256；**[静态]** 脚本/源码走读；**[待设备]** 需 Lead 在授权 NPU 主机独占窗口执行。

## 1. 交付物与身份

表 1：包内产物（用途；sha256 见 `MANIFEST.sha256`）

| 文件 | 用途 |
|---|---|
| `build_w2_error_scan_isolated.sh` | NPU host 隔离构建：校验 visfix2 基线 8 项 pin → `cp -a` 新 fork → 从 `OVERLAY_DIR` 覆盖并校验 `W2_ERROR_SCAN_OPT` post-pin → 校验新 probe/direct/py pin 与 4 个未改 header → 以 `setup.py build_ext --build-lib/--build-temp` 隔离重建 `_C.so` → 仅替换新 fork 的 `.so` → `strings` 校验 old/v2 编译名 → 写 `w2_error_scan_isolated_pins.json`；拒绝共享/prod/site-packages 路径；构建前后 `~/.dj/cache` 目录集合一致 |
| `run_w2_error_scan_device_window.sh` | 主独占窗口：`window.lock` 互斥 → 只读 preflight（服务保持 active，`PREFLIGHT_ONLY=1` 退出 0）→ prod cache 快照 → 停 `ub950-api.service` 并断言 inactive/inactive/MainPID=0/NPU=8 → E0(env=0)/E1(env=1) kernel parity+bench → parity comparator → 模型级 bench A(env=0)/B(env=1) trace driver + analyzer + compare → `trap on_exit EXIT`/INT/TERM 恢复服务并验证 ready/active/NRestarts=0/NPU=8 → prod cache 快照比对 → 判定行 |
| `w2_error_scan_device_runner.py` | 设备 runner：校验 env `UB950_EP_ERROR_SCAN_V2=0/1`、fork 7 文件 pin、`pins.json` 与 `_C.so` pin、`_C` 来自 fork、`ub_ep._error_scan_v2_env_enabled()` 实际门控；逐 case/step 调用 `_C.ub_direct_error_scan` 或 `_C.ub_direct_error_scan_v2`；保存 bad_combine 8B 与带哨兵 area 原始字节；内建 oracle/monotonic/canary/输入未改检查；kernel 级 profiler+wall bench；`--check-only` 纯 host |
| `w2_error_scan_cases.py` | 56 root case / 68 step / 136 输出文件矩阵与 CPU oracle：T=0,1,127/128/129,2047/2048/2049,4096/4097,5000,8193；m_recv=0,1,17,127/128/129,2047/2048/2049,4099,9217；token/relay/route 各单独非零；全零/全非零/负值/非法非 0/1 计数；初始值 0/7/1<<40/13/-5/1<<50；3 个连续多步；负 T/m_recv；多 chunk |
| `w2_error_scan_profiler.py` | `torch_npu.profiler` Text 导出 `kernel_details.csv` 解析：按 kernel 名匹配（old `ub_direct_error_scan_kernel` 与 v2 `ub_direct_error_scan_v2_kernel` 不混淆）、`Duration(us)` 中位/min/max/count、CSV sha |
| `compare_w2_error_scan_parity.py` | env0 vs env1 比较器：全 case/step 的 bad_combine 与 area 逐字节 0 差异、独立 oracle 复算、逐项 monotonic/canary/输入 sha、覆盖度门、kernel bench 门（profiler 中位，primary model geometry v2≤old） |
| `w2_error_scan_trace_driver.py` | 复制的 pin 8-rank N=32 trace driver（sha `3abf2a6f…`，与 w1v2-postdirect-trace 相同）；`active_steps=2`，导出 `kernel_details.csv`/`task_time.csv`/markers |
| `analyze_w2_error_scan_model_trace.py` | host-only 模型 trace 分析：8 rank 中位 `error_scan_ms_per_step`（old 或 v2）、`final_direct_ms_per_step`、`step_cycle_ms`（anchor 40 层/step，起点差）、share%；校验 kernel 数量与互斥、legacy=0、capture sha |
| `compare_w2_error_scan_model_bench.py` | 模型级 old/v2 比较：门 = v2 error_scan ms/step ≤ old；step_cycle delta 仅报告（单 AB 对不用于模型收益签核） |
| `w2_error_scan_abba_decider.py` | N=32 gate5 四臂 ABBA 判定器（A1→B1→B2→A2，3 repeats/arm，drift≤0.5%，floor=max(0.5ms,1%)，pair1/pair2>0） |
| `npu_w2_error_scan_abba_n32_prereg.sh` | 设备窗通过后才可执行的 N=32 四臂 ABBA 预注册模板（默认 `TEMPLATE_ONLY`；需 `ALLOW_TEMPLATE_EXEC=1` 与 `W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS` 文件） |
| `PREREG_GATE5_ABBA.md` | ABBA 阈值/硬门/公式/失败政策预注册正文 |
| `selftest_w2_error_scan_package.py` / `selftest.out` | 纯 host 自检：矩阵/oracle、pin、比较器正/负例、profiler 解析、模型分析/比较、ABBA decider、静态脚本门、`py_compile`/`bash -n`、runner `--check-only`、REPORT 静态门 |
| `PATCH/w2-error-scan-opt.patch` | 候选补丁副本（sha `06902a5f…`，自 w2-error-scan-opt 复制，未改原目录） |
| `reference/ub_ep.py`、`reference/ub_ep_direct.hpp`、`reference/ub_ep_probe.hpp` | 补丁后 3 文件 pin 参照副本（自包含 selftest 校验） |
| `REPORT.md` / `README.md` / `MANIFEST.sha256` | 本报告 / 快速命令 / 校验和 |

表 2：候选身份（[本机实测] 文件 sha256）

| 项 | 值 |
|---|---|
| 基线 fork | `DeepEP-direct-visfix2`（`$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`） |
| 基线 pins | py `e70aff8a…`、tn `d7380ce8…`、t1 `0d357933…`、direct `0cd33bcd…`、layout `6f5d7855…`、scatter `e17a23d8…`、probe_base `847c84e7…`、c_so_base `df3b8490…` |
| W2 probe patch | `PATCH/w2-error-scan-opt.patch` = `06902a5fb4537be3bd43b969c888d98dce0e576e8aeef66049e6726a9c5763e4` |
| 新 probe | `csrc/ub_ep_probe.hpp` = `a42b80f435c5a8614ee11e380c3b07c1626fbe93f08ffcc3cf754174af77b14d` |
| 新 direct header | `deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp` = `5822cfb572c96df81e8ab315cc66caa321de4ccfcc34256736a0c9e1187b38e2` |
| 新 py | `deep_ep/buffers/ub_ep.py` = `f170747946e28cb0664b2ff155c0b83bedeb06765c5d40f8dfa6ca50757f0d8e` |
| 未改 4 header | tn `d7380ce8…`、t1 `0d357933…`、layout `6f5d7855…`、scatter `e17a23d8…` 保持不变 |
| 新 `_C.so` | **未构建**；由 `build_w2_error_scan_isolated.sh` 在 NPU host 重建后写入 `w2_error_scan_isolated_pins.json` 的 `c_so_sha256`（要求 ≠ `df3b8490…` 且二进制 `strings` 含 `ub_direct_error_scan_v2` 与 `ub_direct_error_scan`） |
| 隔离新 fork | 默认 `$ROOT/p2-w2-error-scan/forks/DeepEP-direct-visfix2-error-scan`（必须不存在；拒绝覆盖 base/prod/site-packages） |

## 2. 隔离构建步骤（[待设备]，本轮未执行）

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/p2-w2-error-scan/pkg
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-device-package/\
  {build_w2_error_scan_isolated.sh,w2_error_scan_cases.py,w2_error_scan_profiler.py,w2_error_scan_device_runner.py,\
   compare_w2_error_scan_parity.py,w2_error_scan_trace_driver.py,analyze_w2_error_scan_model_trace.py,\
   compare_w2_error_scan_model_bench.py,run_w2_error_scan_device_window.sh,w2_error_scan_abba_decider.py,\
   npu_w2_error_scan_abba_n32_prereg.sh,PREREG_GATE5_ABBA.md,selftest_w2_error_scan_package.py,REPORT.md,README.md} root@123.207.203.54:$STAGE/

# 1) 隔离构建（host-only；不跑 NPU、不停服务）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && bash build_w2_error_scan_isolated.sh"
# 期望: W2_ERROR_SCAN_ISOLATED_BUILD verdict=PASS fork=... probe=a42b80f4... direct=5822cfb5... py=f1707479... \
#       c_so_new=<sha> c_so_base=df3b8490... base_unchanged=YES prod_dj_new_total=0 pins=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json
```

构建脚本硬门：base 8 项 pin 先校验；patch `--dry-run` 后 apply；应用后 probe/direct/py 等于上述新 pin 且 tn/t1/layout/scatter 不变；构建产物只在 `$BUILD_OUT/c-build/lib`；只把同名 `_C*.so` 放入新 fork 的 `deep_ep/`，旧 `.so` 备份为 `$BUILD_OUT/_C.baseline.so`；构建前后 `~/.dj/cache` 一级目录集合 new/removed 均为 0；`PINS_OUT` 写全部 pin、fork/base/build 信息与 `base_pins_unchanged=true`。

## 3. 设备 parity / kernel bench 门（[静态+host 已验证]）

表 3：臂与矩阵口径

| 项 | 口径 |
|---|---|
| env 臂 | E0: `UB950_EP_COMBINE_DIRECT=1 UB950_EP_ERROR_SCAN_V2=0`（旧标量 `ub_direct_error_scan`）；E1: 同 direct + `UB950_EP_ERROR_SCAN_V2=1`（v2 `ub_direct_error_scan_v2`） |
| 矩阵 | 56 root case / 68 step / 136 二进制输出；覆盖 T/m_recv 边界、三通道各自非零、全零/全非零、负值/非法非 0/1 计数、多初始值、3 个连续多步、负 T/m_recv、多 chunk |
| 逐字节 parity | 每 step 的 `bad_combine` 8B int64 与带前后哨兵的 48B area 在 env0/env1 完全相同；`byte_diff=0` |
| 初始值/单调累加 | 初始值 0/7/1<<40/13/-5/1<<50；连续多步逐步 `actual == prev + add == init + cumulative` 且 `actual >= prev`；`monotonic_ok` 逐 step 断言 |
| 为零不写 | 全零输入 + 非零初始值的 case/step 输出保持初始值（`zero_no_write`）；源码 `if (add > 0)` 写保护由构建后 pin 的 header 固定 |
| 越界/尾巴 | token/relay/bad_route 两侧各 8 个 int32 哨兵；bad_combine 前后 int64 哨兵；每 step 断言 canary 未改且输入未被改写；T/m_recv 非 128/2048 整数倍和负值时由 T/m_recv 边界与非法计数 case 覆盖 |
| oracle | host 独立计算 `count(x!=0)`（负值/非 0/1 均计入），比较器按 case 重算；`oracle_diff=0`；输入 fixture sha 与 runner 生成一致 |
| kernel bench | 同窗口同 fork 下直接调用两 kernel，用 `torch_npu.profiler` Text 导出 `kernel_details.csv` 的 `Duration(us)` 作为唯一主指标（设备 kernel 时间，不含 host launch）；同步批次墙钟 `us_median` 为次指标并明示含 launch+sync 开销；几何 `model_T32_M896`、`chunk_T2049_M2049`、`large_T5000_M4099`；门 = primary 几何 v2 中位 ≤ old 中位，且每次 bench 的 bad_combine 结果等于 oracle |
| cache 隔离 | E0/E1 各自 fresh `EP_JIT_CACHE_DIR=$OUT/jit-<label>`；E0 cache 不得出现 `*ub_direct_error_scan_v2*`，E1 必须出现；全部输出在 `$OUT`；prod `~/.dj/cache`、`~/.dj/tmp`、`~/.tilelang` 前后快照 new/removed 全 0 |

判定行模板（实际以设备输出为准）：

- 预检：`W2_ERROR_SCAN_DEVICE_WINDOW_PREFLIGHT verdict=PASS_PREFLIGHT_ONLY win=<WIN_ID> fork=<fork> c_so=<NEW_C_SHA> probe=a42b80f4… direct=5822cfb5… model_bench=1`（exit 0，服务未停）
- arm：`W2_ERROR_SCAN_ARM label=E0 env=0 verdict=PASS cases=56 steps=68 outputs=136 selected=ub_direct_error_scan prewarm_s=<..> kernel_bench=PASS bench_model_prof_us=<old_us> ...`；E1 对应 `selected=ub_direct_error_scan_v2`
- 比较器：`W2_ERROR_SCAN_PARITY verdict=PASS cases=56 steps=68 outputs=136 errors=0 byte_diff=0 oracle_diff=0 coverage=PASS bench_gate=PASS bench_model_old_us=<..> bench_model_v2_us=<..> bench_speedup=<..>`
- 模型臂：`W2_ERROR_SCAN_MODEL_ANALYSIS arm=old kernel=ub_direct_error_scan_kernel ranks=8 active_steps=2 n=32 error_scan_ms_per_step=<..> final_direct_ms_per_step=<..> step_cycle_ms=<..> share_pct=<..> ok=1`；`arm=v2` 对应 `ub_direct_error_scan_v2_kernel`
- 模型比较：`W2_ERROR_SCAN_MODEL_BENCH verdict=PASS old_error_scan_ms_per_step=<..> v2_error_scan_ms_per_step=<..> reduction_ms=<..> reduction_pct=<..> speedup=<..> old_step_cycle_ms=<..> v2_step_cycle_ms=<..> step_delta_ms=<..> profiler=level1_text_profiled`
- 窗口：`W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS win=<WIN_ID> env0_rc=0 env1_rc=0 compare_rc=0 parity=PASS bench_gate=PASS bench_model_old_us=<..> bench_model_v2_us=<..> bench_speedup=<..> model_bench=PASS model_bench_rc=0 model_old_ms=<..> model_v2_ms=<..> model_reduction_ms=<..> model_reduction_pct=<..> model_step_delta_ms=<..> profiler=level1_text_profiled prod_dj_new_total=0 prod_dj_removed_total=0 prod_dj_tmp_new_total=0 prod_tilelang_new_total=0 restore_ok=1 restore_active=active restore_npu=8 <ts>`
- 失败：arm/比较/模型/cache 失败 exit 1；setup/OUT/pin exit 2；preflight exit 3；锁忙 exit 4；停服断言 exit 5；恢复失败 exit 98；信号 130/143；证据保留不覆盖。

## 4. 模型级 bench（[静态] 脚本；[待设备] 执行）

- 目的：在真实 8-rank N=32 模型 trace 中测量 `ub_direct_error_scan`（A/env0）与 `ub_direct_error_scan_v2`（B/env1）的设备时间；与 kernel 级独立测量互为印证，**不把估算当实测**。
- 运行条件：同一隔离 fork、同一 `_C.so`、`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_OVERLAP_TN=1`、`UB950_EP_ERROR_SCAN_V2=0/1`；隔离 `DeepInfer-exp-engram`、`env_exp.sh`、gate5 pin、engram pin、warm seed（896 files，manifest `d0072233…`）；每臂独立 cache（从同一 warm seed 复制）且 prof cache 在臂目录；禁止共享可写 cache 与生产 cache。
- 测量口径：驱动 pinned `w2_error_scan_trace_driver.py`（sha `3abf2a6f…`）跑 `active_steps=2`、`warm_decode=2`、`layers_per_step=40`；`torch_npu.profiler` Text（Level1/AiCoreNone，fallback PipeUtilization）。`error_scan_ms_per_step` = 8 rank 各自 `sum(Duration(us) of target kernel)/1000/active_steps` 的 8-rank 中位；`step_cycle_ms` = 相邻 step 第 0 层 `ub_tn_combine_final_direct_kernel` 起点差（profiled）；`share_pct` = error_scan/step_cycle。**profiled trace 口径不等于无 profiler gate5 墙钟**。
- 门：模型臂必须测到且只测到本臂 kernel（old 臂 v2 数=0、v2 臂 old 数=0；每 rank 80 个 anchor、80 个 error_scan 行；legacy combine kernel=0）；模型比较门 `v2 error_scan ms/step ≤ old`；step_cycle delta 仅报告，**模型级收益的正式判定留给后续 N=32 ABBA 预注册窗**。
- 历史参照（非门、非本包实测）：既有 N=32 trace 文档记录 `ub_direct_error_scan` 约 `3.1155 ms/step`、`step_cycle_ms` 约 `61.7022 ms`（见 `w1v2-postdirect-trace` 与 `perf-curve` 记录）；本包不将其当门槛，也不预填收益。

## 5. 窗口命令与判读（[待设备]）

```bash
# 2) 只读预检（持 window.lock；不停服、不跑 NPU）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json PREFLIGHT_ONLY=1 WIN_ID=w2errscan-pre-\$(date +%Y%m%d-%H%M%S) bash run_w2_error_scan_device_window.sh"
# 3) 正式独占窗（停 ub950-api.service；E0/E1 -> compare -> model A/B -> restore）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json WIN_ID=w2errscan-\$(date +%Y%m%d-%H%M%S) bash run_w2_error_scan_device_window.sh"
# 仅 parity+kernel bench（跳过模型级；显式）：MODEL_BENCH=0 ...
# 若外层已持 window.lock：EXTERNAL_LOCK=1 flock -n $ROOT/window.lock bash run_w2_error_scan_device_window.sh
```

窗口协议：`window.lock` 互斥（`flock -n`，兼容外层继承/`EXTERNAL_LOCK=1`）；preflight 只读并可在服务 active 时退出；停服后断言 `ActiveState=inactive`、`is-active=inactive`、`MainPID=0`、`npu-smi OK=8`；`trap on_exit EXIT` + INT/TERM 恢复服务并轮询 `/healthz engine=ready`，校验 active/NRestarts=0/NPU=8；失败不覆盖旧 `WIN_ID`。

## 6. 后续 N=32 ABBA 预注册（设备窗 PASS 后）

- 正文：`PREREG_GATE5_ABBA.md`；模板：`npu_w2_error_scan_abba_n32_prereg.sh`（默认 `TEMPLATE_ONLY`；`ALLOW_TEMPLATE_EXEC=1` 且 `DEVICE_PARITY_VERDICT_FILE` 含 `W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS` 才执行）；判定器：`w2_error_scan_abba_decider.py`。
- 协议：N=32（8 rank，gate5）四臂 `A1(env0) → B1(env1) → B2(env1) → A2(env0)`，每臂 3 repeats，独立 fresh cache（从同一 pinned warm seed 复制），prod cache 前后快照不变。
- 门槛：driftA/driftB ≤0.5%；`floor=max(0.5ms,1%×A_mean)`；`pair1>0` 且 `pair2>0`；`savings_ms≥floor` 且 `savings_pct≥1.0%`；每 repeat `gate5_pass=true`、`parity_pass=true`、`cap_pass=8`、env 与臂一致；任一失败保留证据、不放宽。

## 7. Host selftest 证据（[本机实测]，无 NPU）

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-device-package
python3 -m py_compile w2_error_scan_cases.py w2_error_scan_profiler.py w2_error_scan_device_runner.py \
  compare_w2_error_scan_parity.py analyze_w2_error_scan_model_trace.py compare_w2_error_scan_model_bench.py \
  w2_error_scan_abba_decider.py selftest_w2_error_scan_package.py
bash -n run_w2_error_scan_device_window.sh build_w2_error_scan_isolated.sh npu_w2_error_scan_abba_n32_prereg.sh
python3 w2_error_scan_device_runner.py --check-only
python3 selftest_w2_error_scan_package.py | tee selftest.out
```

实测输出：`SELFTEST_W2_ERROR_SCAN_PACKAGE verdict=PASS checks=162 failed=0`（见 `selftest.out`）。覆盖：56/68/136 矩阵与覆盖度、oracle 算术/负值/大初始值/多步单调、pin 与 reference 副本、**context 初始化定义/先于 `_C` import/先于 prewarm/`torch.npu.set_device(0)` 静态序与 E0/E1 stub 调用检查（含 `set_device(0)`、`current_device=0`）**、比较器阳性+9 类阴性（字节差、expected、缺 case、bench 回归、env/臂、缺 profiled、canary、env 字段、counts）、profiler CSV 解析（old/v2 不混淆、错误 count 抛错）、模型 trace 分析（old 3.1155ms、v2 0.16ms、step cycle、跨臂/计数/legacy 阴性）、模型比较、ABBA decider BENEFIT/NO_BENEFIT/HARD_FAIL/缺 repeat、`py_compile`/`bash -n`/runner `--check-only`、窗口与构建静态门、REPORT 静态门。

## 8. 限制与未验证项

1. **未运行 NPU、未在远端构建 `_C.so`**：所有设备 kernel 行为、实际 profiler 设备时间、模型级 trace、服务停/恢复、远端 fork/pin 校验均 [待设备]；`c_so_sha256` 在构建后才存在，不得伪造。
2. **模型级 bench 依赖既有隔离资产**：`DeepInfer-exp-engram`、`env_exp.sh`、gate5、`_C.so`、warm seed 与本包无复制，其 pin 沿用 w1v2-postdirect-trace 记录；若远端资产漂移，preflight 会失败（不静默放宽）。`env_exp.sh` sha 仅提示差异（与 trace 窗口径一致），环境值另有逐项断言。
3. **模型级单 AB 对不是最终收益签核**：模型比较门只要求 `v2 error_scan ms/step ≤ old`；模型步周期收益/无收益以 `PREREG_GATE5_ABBA.md` 的四臂 ABBA 结果为准，当前模板未执行。
4. **未 staging/未 commit**：包内证据为 host selftest；任何设备失败保留 `$OUT` 与日志，不放宽阈值、不覆盖旧窗。

## 9. 首轮设备窗失败与 prewarm context 修复（[静态+host]，设备重跑待 Lead）

- 首轮失败窗（**保留，不覆盖/不删除**）：远端 `/home/mch/dev/bench-noub/perf-curve-20261215/p2-w2-error-scan/device/w2errscan-20261217-1955`，判定行 `W2_ERROR_SCAN_DEVICE_WINDOW verdict=FAIL win=w2errscan-20261217-1955 reason=arm_or_compare_or_model_or_cache env0_rc=2 env1_rc=2 compare_rc=1 ... restore_ok=1 restore_active=active restore_npu=8`；本地证据副本 `failure-evidence-w2errscan-20261217-1955/{window.log,E0.runner.log,E1.runner.log,compare.log}`（sha256：window `0fb8abac…`、E0 `fce8af16…`、E1 `54d39d3e…`、compare `bd1d6969…`）。
- 失败点：E0/E1 均在 `_C.ub_ep_prewarm_direct()` → `compile_ub_direct_kernel` → `deep_jit::ascend::driver::lazy_aclrtGetDevice` 抛 `ACL error 107002 Invalid_Argument_API_Call_Sequence(EE1018): Context validation failed. Reason: No valid context is bound to the current thread. Call aclrtSetDevice or aclrtSetCurrentContext ...`；两臂 `verdict=FAIL reason=prewarm:RuntimeError...`，parity 未进入 case 矩阵（`missing runner.json`）。该窗 model A/B 与 restore 虽成功，**不构成设备 parity PASS**。
- 根因：runner 仅 `import torch, torch_npu`，未在首次 `_C`/prewarm 调用前绑定 ACL context（未调用 `torch.npu.set_device(0)`）。
- 修复（脚本层，不改 kernel/阈值/cases）：`w2_error_scan_device_runner.py` 新增 `init_npu_context()`：`torch.npu.set_device(DEVICE_INDEX=0)` 并校验 `current_device()==0`，在 `from deep_ep import _C` 与 prewarm **之前**调用，E0/E1 共用同一初始化路径；打印 `W2_ERROR_SCAN_CONTEXT_INIT device=0 method=torch.npu.set_device current_device=0 ok=1`，并在 `runner.json` 记录 `context_init`；初始化失败映射 `context_init:<Exception>` rc=2。`run_w2_error_scan_device_window.sh` 更新 `EXPECT_RUNNER_SHA=a98fb9998af8c7ad8a27aed50d323ae0a3dd3e932fb94f53c51fd0e5b47f9e19`，并对 E0/E1 日志强制断言 `W2_ERROR_SCAN_CONTEXT_INIT ... ok=1`（缺失则 `ARM_CONTEXT_INIT_MISSING`）。`PATCH/w2-error-scan-context-init.patch` 为本次脚本修复补丁说明；内核补丁 `PATCH/w2-error-scan-opt.patch` 未改（sha `06902a5f…`）。
- 需要重建的 pins：**无**。未改 kernel/overlay/`_C.so`/fork，无需重跑 `build_w2_error_scan_isolated.sh`；`w2_error_scan_isolated_pins.json` 继续沿用（首轮 `c_so=fb8ad961…`）。仅需把更新后的 `w2_error_scan_device_runner.py`、`run_w2_error_scan_device_window.sh`、`selftest_w2_error_scan_package.py`、`selftest.out`、`REPORT.md`、`README.md`、`MANIFEST.sha256`、`PATCH/w2-error-scan-context-init.patch`、`failure-evidence-w2errscan-20261217-1955/*` 上传到远端 `$STAGE`（旧 runner sha 会让 preflight SCRIPT_SHA 失败）。
- 设备重跑命令（新 `WIN_ID`，保留旧失败窗；先预检再正式窗）：

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/p2-w2-error-scan/pkg
PKG=/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-device-package
# 上传更新后的包文件（至少 runner + window + report/manifest；其余用于审计）
scp -P 6020 $PKG/{w2_error_scan_device_runner.py,run_w2_error_scan_device_window.sh,selftest_w2_error_scan_package.py,selftest.out,REPORT.md,README.md,MANIFEST.sha256} root@123.207.203.54:$STAGE/
scp -P 6020 $PKG/PATCH/w2-error-scan-context-init.patch root@123.207.203.54:$STAGE/PATCH/
# 只读预检（服务保持 active，不跑 NPU）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json PREFLIGHT_ONLY=1 WIN_ID=w2errscan-pre-\$(date +%Y%m%d-%H%M%S) bash run_w2_error_scan_device_window.sh"
# 正式重跑（新 WIN_ID；旧 w2errscan-20261217-1955 保留）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json WIN_ID=w2errscan-\$(date +%Y%m%d-%H%M%S) bash run_w2_error_scan_device_window.sh"
```

- 当前判定：**HOST_FIX_READY; DEVICE_PARITY=PENDING**（本机未跑 NPU，未声称设备已通过；需新窗输出 `W2_ERROR_SCAN_ARM ... verdict=PASS` 与 `W2_ERROR_SCAN_PARITY verdict=PASS` 才可更新设备结论）。
