# REPORT：W2-2 combine_final persistent 设备 parity / 微基准窗口包

- 席位：scheduled worker `agent-257`；parent `lead`；root task `w2-2-device-parity-package`。
- 时间：2026-12-17 19:28–19:5x +08（Asia/Shanghai）。
- 边界：只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-device-parity-package/`；**未运行 NPU、未在远端构建、未停/启服务、未改共享 fork/生产缓存**；未 commit/push。
- 判定行：`W22_2_DEVICE_PARITY_PACKAGE verdict=PACKAGE_READY_NOT_EXECUTED; NPU_RUN=NO; BUILD_ON_NPU_RUN=NO; SHARED_FORK_TOUCHED=NO; PROD_CACHE_TOUCHED=NO; MATRIX_ROOT=45; MATRIX_OUTPUTS=53; LAYER_US_GATE=45.0; PARITY=BYTE_EXACT+64B_CHUNK; ABBA_TEMPLATE=PREREG_N32_4ARM; HOST_SELFTEST=PASS(190/190); SELFTEST_LINE=SELFTEST_W22_PACKAGE_verdict_PASS_checks_190_failed_0`

## 1. 交付物与用途

表 1：包内产物（口径：本机文件；sha 见 `MANIFEST.sha256`）

| 文件 | 用途 |
|---|---|
| `build_w22_isolated.sh` | NPU host 侧隔离构建：校验基线 pin → `cp -a` 新 fork → `patch -p1` 应用 W2-2 补丁 → 校验新 probe/header sha → 以 `setup.py build_ext --build-lib/--build-temp` 隔离重建 `_C.so` → 仅替换新 fork 的 `.so` → 写 `w22_isolated_pins.json`；拒绝共享/prod/site-packages 路径，检查 `~/.dj` 无新增 |
| `run_w22_device_parity_window.sh` | 独占窗口脚本：`window.lock` 互斥（`flock -n`/继承检测）→ 只读预检（服务保持 active，`PREFLIGHT_ONLY=1` 可退出 0）→ prod cache 快照 → 停 `ub950-api.service` 并断言 inactive/inactive/MainPID=0/NPU=8 → 顺序跑 E0(env=0) 与 E1(env=1)（各自 fresh `EP_JIT_CACHE_DIR`）→ 比较器 → `trap on_exit EXIT` + INT/TERM 恢复服务并验证 ready/active/NRestarts=0/NPU=8 → prod cache 快照 → 判定行 |
| `w22_device_runner.py` | 设备 runner：校验 env 开关、fork 各 header/probe/new header/`_C.so` pin、`_C` 必须来自 fork；逐 case 调用 `_C.ub_tn_combine_final_direct` + `_C.ub_direct_error_scan`，保存 y_out/token_err/bad_combine 原始字节；同步做 CPU oracle、graph capture/replay、3-epoch multi-step 与微基准 |
| `w22_device_cases.py` | 纯 host 矩阵与 oracle：45 个 root case / 53 个输出项（multi-step 展开 3 epoch）；T=4/8/16/32、bias mode 0/1/2、route_kind 0/1/2/invalid、错误 token（stale seq/rid/kind/flags、bad remote status、n<K*T rid≥n）、graph、multi-step；`chunk64_equal`、`oracle_output`、`gate5_abba_verdict` |
| `compare_w22_parity.py` | env=0 vs env=1 比较器：全 53 输出项 y_out/token_err/bad_combine **逐字节 0 差异** + y_out/token_err 每个 64B stripe sha 相同；oracle 一致；负例 token_err≥1 且 `bad_combine==token_err.sum()`；graph 必须 PASS；覆盖度门（T/bias/injection）；微基准门 `persistent final_only ≤ 45.0 us/层` |
| `gate5_abba_decider.py` | N=32 gate5 四臂 ABBA 判定器（A1/B1/B2/A2 ×3 repeats 中位、driftA/B≤0.5%、floor=max(0.5ms,1%)、双 pair>0） |
| `npu_w22_gate5_abba_n32_prereg.sh` | 设备通过后才可执行的 N=32 四臂 gate5 ABBA 预注册模板；默认 `TEMPLATE_ONLY` 不动作；强制检查 `W22_DEVICE_PARITY_WINDOW verdict=PASS`；fresh cache + warm seed + prod cache 快照 + restore + 判定行 |
| `PREREG_GATE5_ABBA.md` | ABBA 阈值/硬门/公式/失败政策预注册正文 |
| `selftest_w22_package.py` | host-only 自检：矩阵/4/8/16/32/bias/错误 token/graph/多步、pin（含 sibling 候选文件 sha）、bf16 RNE/oracle、64B parity、微基准门、比较器阳性与 6 类阴性、ABBA 阳性与阴性、bash -n/py_compile、窗口/build/模板静态门、REPORT 静态门 |
| `PATCH/w2-2-combine-final-persistent.patch` | 候选补丁副本（sha `ed1a8662…`，自 w2-2-combine-final-persistent 复制，未改原目录） |
| `REPORT.md` / `README.md` / `MANIFEST.sha256` | 本报告 / 快速命令 / 校验和 |

## 2. Pin 与隔离构建步骤（[待设备]，本轮未执行）

表 2：候选身份（[本机实测] 文件 sha）

| 项 | 值 |
|---|---|
| 基线 fork | `DeepEP-direct-visfix2`（`$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`） |
| 基线 pins | py `e70aff8a…`、tn `d7380ce8…`、t1 `0d357933…`、direct `0cd33bcd…`、layout `6f5d7855…`、scatter `e17a23d8…`、probe_base `847c84e7…`、c_so_base `df3b8490…` |
| W2-2 补丁 | `PATCH/w2-2-combine-final-persistent.patch` = `ed1a86629b46b75a6752d51278dfa6b64ad615b765d43a9dd79c5f38ea85d8af` |
| 新 header | `ub_ep_combine_final_persistent.hpp` = `b035a77607ad9d6961e9dfd57ad5a74c8d503464ab91f1a7961ea35668bd5389` |
| 新 probe | `csrc/ub_ep_probe.hpp` = `8b0482bdd6b5bf3a712df3b905c692610f71835deee1341d0ffa3f2fe62b48ab` |
| 新 `_C.so` | **未构建**；由 `build_w22_isolated.sh` 在 NPU host 重建后写入 `w22_isolated_pins.json` 的 `c_so_sha256`（要求 ≠ `df3b8490…` 且二进制含 `ub_tn_combine_final_direct_persistent` 字符串） |
| 隔离新 fork | 默认 `$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent`（必须不存在；拒绝覆盖 base/prod/site-packages） |

构建/隔离流程（全部在 NPU host 执行，不跑 NPU kernel、不停服务）：

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/w2-2-device-parity-package
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-device-parity-package/\
  {build_w22_isolated.sh,w22_device_cases.py,w22_device_runner.py,compare_w22_parity.py,\
   selftest_w22_package.py,run_w22_device_parity_window.sh,gate5_abba_decider.py,\
   npu_w22_gate5_abba_n32_prereg.sh,PREREG_GATE5_ABBA.md,REPORT.md,README.md} root@123.207.203.54:$STAGE/
mkdir -p $STAGE/PATCH && scp -P 6020 /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-device-parity-package/PATCH/w2-2-combine-final-persistent.patch root@123.207.203.54:$STAGE/PATCH/

# 1) 只做 host 构建（校验 base pin → 新 fork → 补丁 → 重建 _C.so → pins JSON）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && bash build_w22_isolated.sh"
# 期望: W22_ISOLATED_BUILD verdict=PASS fork=$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent \
#       base=.../DeepEP-direct-visfix2 probe=8b0482bd... header=b035a776... c_so_new=<sha> c_so_base=df3b8490... \
#       base_unchanged=YES prod_dj_new_total=0 pins=$ROOT/p2-w2-2/build/w22_isolated_pins.json
```

构建脚本硬性约束：base fork 8 项 pin 先校验；补丁必须 `--dry-run` 后 apply；应用后 probe/header 必须等于上述 sha 且 py/tn/t1/direct/layout/scatter 不变；构建产物只在 `$BUILD_OUT/c-build/lib`；只把同名 `_C*.so` 放进新 fork 的 `deep_ep/`，旧 `.so` 备份为 `$BUILD_OUT/_C.baseline.so`；构建前后 `~/.dj/cache` 目录集合必须完全一致；`PINS_OUT` 写 `probe_sha256/header_sha256/c_so_sha256/patch_sha256/fork_path/base_pins_unchanged`。

## 3. 设备窗口命令与判读（[待设备]，本轮未执行）

```bash
# 2) 只读预检（持 window.lock；不停服、不跑 NPU）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-2/build/w22_isolated_pins.json \
  PREFLIGHT_ONLY=1 WIN_ID=w22parity-pre-\$(date +%Y%m%d-%H%M%S) bash run_w22_device_parity_window.sh"
# 期望: W22_DEVICE_PARITY_PREFLIGHT verdict=PASS_PREFLIGHT_ONLY win=... fork=... c_so=<sha> probe=8b0482bd... header=b035a776...

# 3) 正式独占窗（停 ub950-api.service；E0→E1→比较→trap 恢复）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-2/build/w22_isolated_pins.json \
  WIN_ID=w22parity-\$(date +%Y%m%d-%H%M%S) bash run_w22_device_parity_window.sh"
# 若外层已持 window.lock: EXTERNAL_LOCK=1 flock -n $ROOT/window.lock bash run_w22_device_parity_window.sh
```

表 3：窗口判定行（模板；实际以设备输出为准）

| 阶段 | 判定行/期望 |
|---|---|
| 只读预检通过 | `W22_DEVICE_PARITY_PREFLIGHT verdict=PASS_PREFLIGHT_ONLY win=<WIN_ID> fork=<fork> c_so=<NEW_C_SHA> probe=8b0482bd… header=b035a776… <ts>`（exit 0，服务未停） |
| 预检失败 | `W22_DEVICE_PARITY_PREFLIGHT verdict=FAIL win=<WIN_ID> <ts>`（exit 3；服务未停） |
| E0 臂 | `W22_DEVICE_ARM label=E0 env=0 verdict=PASS cases=53 outputs=<bytes> graph_pass=4 graph_fail=0 microbench_final_us=<base_us> microbench_plus_scan_us=<base_plus>`；cache 非空且不含 `*ub_tn_combine_final_direct_persistent*` |
| E1 臂 | `W22_DEVICE_ARM label=E1 env=1 verdict=PASS cases=53 outputs=<bytes> graph_pass=4 graph_fail=0 microbench_final_us=<pers_us≤45.0> microbench_plus_scan_us=<pers_plus>`；cache 含 `*ub_tn_combine_final_direct_persistent*` |
| 比较器 | `W22_DEVICE_PARITY verdict=PASS cases=53 entries=53 errors=0 byte_diff=0 chunk64_diff=0 graph_pass=4 baseline_layer_us=<base> persistent_layer_us=<≤45.0> gate_us=45.0 persistent_plus_scan_us=<…>` |
| 窗末 | `CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0`；`RESTORE_DONE ok=1 active=active nrestarts=0 npu_ok=8 restore_ok=1`；`W22_DEVICE_PARITY_WINDOW verdict=PASS win=<WIN_ID> env0_rc=0 env1_rc=0 compare_rc=0 parity=PASS microbench_gate=PASS baseline_layer_us=<…> persistent_layer_us=<≤45.0> gate_us=45.0 prod_dj_new_total=0 restore_ok=1 restore_active=active restore_npu=8 <ts>` |
| 失败 | `W22_DEVICE_PARITY_WINDOW verdict=FAIL win=<WIN_ID> reason=<...> ...`（exit 1 臂/比较/cache；2 设置/pin；3 预检；4 锁忙；5 停服断言；98 恢复失败；130/143 信号）；`W22_DEVICE_PARITY_ERROR <err>` 逐条；失败证据保留不覆盖 |

## 4. 设备 parity / 微基准门（[本机静态+oracle已验证]）

表 4：设备门清单（预注册口径）

| 门 | 内容 | 判定 |
|---|---|---|
| 配置 | env=0: `UB950_EP_COMBINE_DIRECT=1` + `UB950_EP_COMB_FINAL_PERSISTENT=0/unset`；env=1: 同 direct + persistent=1 | runner 启动与比较器 double-check |
| 数据/64B parity | T=4、T=8、T=16、T=32（K=6,H=5120,n=T*K，另 T4 n=20）全 53 输出项：`y_out` bf16 全字节、`token_err` int32 全字节、`bad_combine` int64 字节 env=0/1 完全相同；y_out/token_err 每 64B stripe sha 相同 | `byte_diff=0`、`chunk64_diff=0`；任一字节差异 FAIL |
| bias | mode 0（无 bias）、1（`[1,H]` 行）、2（`[T,H]` 行），每 T 各一例 | 与 CPU oracle 位级一致 + env0==env1 |
| 错误 token（bad token） | stale seq / rid mismatch / kind mismatch / flags=0（route_kind=1 本地槽）与 bad remote status（route_kind=2）、invalid route_kind=3、n<rid 短 n 例 | 错误 token 的 y_out 全零、`token_err[t]=1`、`token_err` 与 `bad_combine` 字节与 oracle 一致 |
| graph | 每 T 一例 `torch.npu.NPUGraph` capture + replay；replay 输出必须等于 eager 与 oracle | `graph_status=PASS` 且 `graph_fail=0`；捕获异常记 FAIL（不把 SKIP 当 PASS） |
| 多步 | 每 T 一例 3 个单调 epoch（e, e+1, e+2）独立重造槽元数据/状态，展开为 12 个输出项 | 每步与 oracle 位级一致且 env0==env1 |
| 微基准 | 同窗同 fork 几何 T=32,K=6,n=192,H=5120,bias=2；20 warmup + 5×(200 launches) 同步批次中位；`final_only` 为 `ub_tn_combine_final_direct` 单层耗时；另报 `final_plus_scan`；微基准输出同时过 oracle | env=1 `final_only us_median ≤ 45.0 us/层`（目标 12.5–30 us/层仅信息，不作已得）；否则 FAIL/HOLD 并保留 trace |
| cache 隔离 | E0/E1 各自 fresh `EP_JIT_CACHE_DIR=$OUT/jit-<label>`；全部输出在 OUT；prod `~/.dj/cache` 前后目录集合 new/removed=0 | `prod_dj_new_total=0`、`prod_dj_removed_total=0` |
| 恢复 | 停服前断言 inactive/inactive/MainPID=0/NPU=8；窗末 trap 恢复服务 active/ready、NRestarts=0、NPU=8 | `restore_ok=1 restore_active=active restore_npu=8`；否则 exit 98 |
| 锁 | 全程 `window.lock`（`flock -n`，支持外层继承/EXTERNAL_LOCK=1 校验） | 忙时 exit 4，不触碰服务 |

## 5. N=32 gate5 四臂 ABBA 预注册模板（设备通过后）

- 正文：`PREREG_GATE5_ABBA.md`；模板：`npu_w22_gate5_abba_n32_prereg.sh`（默认 `TEMPLATE_ONLY`；`ALLOW_TEMPLATE_EXEC=1` 且 `DEVICE_PARITY_VERDICT_FILE` 含 `W22_DEVICE_PARITY_WINDOW verdict=PASS` 才执行）；判定器：`gate5_abba_decider.py`。
- 协议：N=32（8 rank，gate5）四臂 `A1(env0) → B1(env1) → B2(env1) → A2(env0)`，每臂 3 repeats，独立 fresh 可写 JIT cache（从同一 pinned `WARM_SEED_DIR` 复制），生产 cache 前后快照不变。
- 门槛：driftA/driftB ≤0.5%；`floor_ms=max(0.5ms, 1.0%×A_mean)`；`pair1>0` 且 `pair2>0`；`savings_ms≥floor_ms` 且 `savings_pct≥1.0%`；每 repeat `gate5_pass=true`、`parity_pass=true`、`cap_pass=8`。任一失败保留证据、不覆盖/不重跑/不放宽。
- 预期判定行：`W22_GATE5_ABBA verdict=BENEFIT A1=… B1=… B2=… A2=… A_mean=… B_mean=… savings_ms=… savings_pct=… driftA=…% driftB=…% floor_ms=… pair1=… pair2=…`；`W22_GATE5_ABBA_WINDOW verdict=BENEFIT win=… restore_ok=1 restore_active=active restore_npu=8`。

## 6. Host 自检与限制

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-device-parity-package
python3 -m py_compile w22_device_cases.py w22_device_runner.py compare_w22_parity.py gate5_abba_decider.py selftest_w22_package.py
bash -n run_w22_device_parity_window.sh build_w22_isolated.sh npu_w22_gate5_abba_n32_prereg.sh
python3 selftest_w22_package.py | tee selftest.out
```

实测（[本机实测]，无 NPU）：

```text
SELFTEST_W22_PACKAGE verdict=PASS checks=190 failed=0
```

覆盖：45 root / 53 输出项矩阵（T=4/8/16/32、bias 0/1/2、错误 token 6 类、graph×4、多步×4）、sibling 候选 patch/probe/header sha、bf16 RNE/oracle 位级（含 token0 手工算术、short_n）、64B stripe parity 阳性/阴性、微基准 45.0 门边界、比较器阳性 + 6 类阴性（字节差、微基准超门、graph SKIP、缺 case、env 开关、期望错误计数）、ABBA BENEFIT/NO_BENEFIT/HARD_FAIL + decider 阴性（gate5_pass/cap8/env/repeats）、`py_compile` 5 文件、`bash -n` 3 脚本、窗口/build/ABBA/REPORT 静态门。完整输出见 `selftest.out`。

本机自检仅覆盖纯 Python oracle/比较器/判定器/静态门与 `bash -n`，不证明设备 kernel 行为。

限制与未验证项：
1. 未运行 NPU、未在远端构建 `_C.so`：设备 kernel 调用、`NPUGraph` capture/replay、实际微基准 us、远端 fork/pin 校验均待 Lead 独占窗口验证；`c_so_sha256` 在构建后才存在（不得伪造）。
2. 未 staging：远端无本包副本；需按 §3 上传并先 `PREFLIGHT_ONLY=1` 再正式窗。
3. 微基准计时为同步批次中位（含 launch 开销，同法比较 env0/env1）；目标区间 12.5–30 us/层仅为信息项，硬门是 ≤45.0 us/层。`final_plus_scan` 一并记录，便于后续按 step 口径复核。
4. 任何设备失败都保留本窗口 OUT 与日志；不合并主线、不宣称收益，直到 env=0/1 parity + graph/multi-step + 微基准门 + 后续 N=32 ABBA 全过。
