# REPORT：w2-error-scan-abba-exec（W2 error_scan v2 N=32 四臂 gate5 ABBA 可执行预注册包）

- 席位：scheduled worker `agent-262`；parent `lead`；root task `w2-error-scan-abba-exec`。
- 时间：2026-12-17 20:12–20:20 +08（Asia/Shanghai）。
- 边界：只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-abba-exec/`；**未运行 NPU、未 staging、未停/启服务、未修改共享 fork/生产缓存/w1 旧包**；未 commit/push。
- 判定行：`W2_ERROR_SCAN_ABBA_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; STAGED=NO; SAME_FORK_AB=YES; A_SCAN_V2=0; B_SCAN_V2=1; ARMS=A1-B1-B2-A2; N=32; REPEATS=3x16; CACHE=4_independent_from_pinned_warm_seed; BASH_N=PASS; SHELLCHECK=PASS; SELFTEST=PASS(29/29); PINS=15; SCRIPT_SHA256=4b83864aff483750fcbbcb775fd7ec5bdfd9cb9cae942d7edabf9df38189f0c7`
- 口径：**[本机实测]** 本机 Python/bash/sha256；**[静态]** 脚本/源码走读；**[待设备]** 需 Lead 在授权 NPU 主机独占窗口执行。

## 1. 交付物与身份

表 1：包内产物（用途；sha256 见 `MANIFEST.sha256`）

| 文件 | 用途 | sha256 |
|---|---|---|
| `npu_w2_error_scan_abba_n32.sh` | 可执行主脚本（自包含内嵌 decider；`SELFTEST=1`/`PREFLIGHT_ONLY=1`/正式窗；四臂 ABBA；lock/trap restore/prod cache/prod sha 门） | `4b83864aff483750fcbbcb775fd7ec5bdfd9cb9cae942d7edabf9df38189f0c7` |
| `selftest.sh` | host-only 自检包装（`SELFTEST=1 bash npu_w2_error_scan_abba_n32.sh`） | `3352ba02ce14c037330434b570934eed308be40824c0bc8cab75a3abfa147d26` |
| `selftest.out` | 本机 `bash selftest.sh` 完整输出（29 例 decider + 15 pins + 静态门） | `d2acbd66a282e7493f20179a8f9d7710c92d3d9a77c43e4c761f19588f03cea4` |
| `PREREG-DECISION.md` | 预注册判定口径（pin/阈值/硬门/失败政策） | `07b85f5ddbfd9a4e23930e2464fdb8a31fb3e3596ebc16edf904ccf1eabfd630` |
| `README.md` | 快速命令与 preflight/正式窗入口 | `21c1b8ae4c124c5668b57b60db099201b971afe3596e62ce3d09bf36d2c9e622` |
| `REPORT.md` / `MANIFEST.sha256` | 本报告 / 产物校验和 | — |

表 2：候选身份与冻结 pin（脚本常量；2026-12-17 来源：`w2-error-scan-device-package` 设备窗 FAIL/PASS 日志与构建脚本）

| 项 | 值 |
|---|---|
| 候选 | `ub_direct_error_scan_v2`（旧标量 `ub_direct_error_scan` 保留回退） |
| 单一 fork（A/B 共用） | `$ROOT/p2-w2-error-scan/forks/DeepEP-direct-visfix2-error-scan` |
| `fork_c_so` | `fb8ad961dd9de679e34b08a02ab73e4b44d9b70be81028f6c93b8a84981df3ff` |
| `fork_probe` | `a42b80f435c5a8614ee11e380c3b07c1626fbe93f08ffcc3cf754174af77b14d` |
| `fork_direct` | `5822cfb572c96df81e8ab315cc66caa321de4ccfcc34256736a0c9e1187b38e2` |
| `fork_py` | `f170747946e28cb0664b2ff155c0b83bedeb06765c5d40f8dfa6ca50757f0d8e` |
| `fork_tn` | `d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929` |
| `fork_t1` | `0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766` |
| `fork_layout` | `6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b` |
| `fork_scatter` | `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0` |
| `gate5` | `28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe` |
| `engram_peng` / `engram_di_so` | `f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858` / `3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697` |
| `prod_peng` / `env_exp_sh` / `verify_iso_py` | `1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261` / `49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1` / `28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139` |
| `warm_seed_manifest`（896 文件） | `d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf` |

## 2. 相对 w1 基线的适配

1. 以 `w1-visfix2-abba-sync` 的 `npu_w1_direct_abba_n32.sh`（主脚本 + 内嵌 decider + selftest）为基线，保留 lock/preflight/4 独立 cache/gate5/decider/restore/prod-cache 门结构。
2. A/B 改为**同一**新 fork `$ROOT/p2-w2-error-scan/forks/DeepEP-direct-visfix2-error-scan`；删除双 fork 与 A≠B pin 约束；改为同一 fork pin 集（8 项）+ 环境门。
3. 处理变量改为 `UB950_EP_ERROR_SCAN_V2`：A1/A2=0、B1/B2=1；两臂均 `UB950_EP_COMBINE_DIRECT=1`（否则 error_scan v2 路径不触发）。脚本、env dump、`ARM_ENV`、decider 的 `validate_env`/`evaluate_window` 全链逐臂校验。
4. cache 证据升级：四臂均要求 9 个 direct kernel（含旧 `ub_direct_error_scan`）；B 臂必须含 `ub_direct_error_scan_v2`，A 臂必须不含；所有直连臂的 `capacity_overflow` 必须报 `bad_combine`/`bad_wait` 且为 0；日志出现 `direct disabled` 即失败。
5. decider 输出与判定行统一改名 `W2_ERROR_SCAN_ABBA*` / `W2_ERROR_SCAN_IDENTITY`；判定公式与阈值沿用 w1 预注册（N=32、driftA/B≤0.5%、floor=max(0.5ms,1%×A_mean)、savings_pct≥1.0%、双 pair 同正、无 2×drift 附加项；退出码 0/1/3/4/5/98 不变）。
6. selftest 阴性例扩充到 29 例：新增 wrong_scan_flag_A/B、missing_scan_flag_env、identity_flag_bad、pin_mismatch、wrong_pythonpath_fork、wrong_combine_flag、direct_kernel_missing_A、scan_v2_kernel_missing_B、scan_v2_kernel_on_A、old_scan_kernel_missing_B、bad_combine_nonzero 等；静态断言 15 个 pin、fork/work-root 默认值、JIT 导出、error-scan/combine 开关导出与窗口判定行 token。
7. 保留：A1→B1→B2→A2；每臂 fresh 8-rank gate5（`--seqs 32 --max-seqs 32 --repeats 3 --out_tokens 16`，3 repeats×16 步、decode 形状 `[16,16,16]`）；4 个独立 JIT cache 从同一 pin 的 896 文件 warm seed 复制；prod cache 快照；`window.lock`；trap restore；CAP 8/8；失败保留 `$OUT`。

## 3. 窗口行为（可执行）

表 3：模式与门

| 模式/阶段 | 行为与门 |
|---|---|
| `SELFTEST=1`（host-only） | 生成临时 decider 跑 29 例；核对 15 pins/默认值/cache 导出/开关导出/窗口 token；不触 NPU/服务。 |
| `PREFLIGHT_ONLY=1` | 取得 `window.lock`（`flock -n`，失败退出 4）→ 创建新 `$OUT`（已存在退出 2）→ 逐项 sha256 pin、fork 单 `_C.so` 计数、隔离校验（`verify_isolation.py`）、服务 active/ready/NRestarts=0/NPU=8/磁盘≥10GiB/无 stray/端口空闲/warm seed 896 文件清单/loadavg≤32 → `PREFLIGHT_OK` + `PREFLIGHT_ONLY verdict=PASS` 退出 0；**不停服、不跑 NPU**。 |
| 正式窗 | 预检通过后停 `ub950-api.service` 并断言 inactive/NPU=8 → 复制 warm seed 并冻结清单 → A1/B1/B2/A2 各 fresh gate5 + 独立 cache（`EP_JIT_CACHE_DIR`/`JIT_CACHE_DIR` 精确钉到本臂 `cache/deepinfer/deep_ep`，`DJ_JIT_CACHE_DIR` 未设置；拒绝冒号多根/`~/.dj`/`~/.tilelang`/生产路径）→ 每臂后 `decider --check-arm`、prod cache 快照、CAP/日志/JSON 校验 → `trap on_exit EXIT/INT/TERM` 恢复服务并验证 ready/active/NRestarts=0/NPU=8 → 15 pin 前后核对 + prod cache `CACHE_ISOLATION`/`POST_RESTORE_CACHE` + warm seed 复核 + `sha256sums` → `decision.json` 与判定行。 |
| 失败/异常 | 任一臂/门失败：保留完整 `$OUT` 与日志，不覆盖、不挑 run、不放宽阈值；改 `WIN_ID` 重跑；restore 失败退出 98；决策非 BENEFIT 退出 5；gate/arm 失败退出 1/3。 |

## 4. 命令

本机静态检查（已执行）：

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-abba-exec
bash -n npu_w2_error_scan_abba_n32.sh
shellcheck -S warning npu_w2_error_scan_abba_n32.sh
bash selftest.sh
```

远端 staging（由 Lead 执行；本轮未 staging）：

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/p2-w2-error-scan/abba
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-abba-exec/npu_w2_error_scan_abba_n32.sh \
  root@123.207.203.54:$STAGE/npu_w2_error_scan_abba_n32.sh
```

只读预检（不停服、不跑 NPU）：

```bash
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/p2-w2-error-scan/abba && PREFLIGHT_ONLY=1 WIN_ID=w2errscanabba-pre-$(date +%Y%m%d-%H%M%S) bash npu_w2_error_scan_abba_n32.sh'
```

正式独占窗（不要外层再套同一 window.lock；建议 tmux）：

```bash
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/p2-w2-error-scan/abba && WIN_ID=w2errscanabba-$(date +%Y%m%d-%H%M%S) bash npu_w2_error_scan_abba_n32.sh'
```

可选覆盖：`ROOT`、`FORK`、`OUT_ROOT`、`LOCK`、`TEST_TIMEOUT`（默认 1800）、`LOAD_MAX`（默认 32）、端口 `PORT_A1..A2`（30381–30384）。默认证据目录 `$ROOT/p2-w2-error-scan/abba/out/<WIN_ID>/`。

## 5. 判定行（模板；实际以设备输出为准）

```text
PREFLIGHT_OK <iso>
PREFLIGHT_ONLY verdict=PASS win=<WIN_ID> <iso>
W2_ERROR_SCAN_ABBA verdict=BENEFIT a_mean_ms=<..> b_mean_ms=<..> savings_ms=<+..> savings_pct=<+..> driftA_pct=<..> driftB_pct=<..> pair1_ms=<+..> pair2_ms=<+..> tok_s_A=<..> tok_s_B=<..> tok_delta_pct=<+..> floor_ms=<..> errors=0
W2_ERROR_SCAN_ABBA_DECISION overall=BENEFIT verdict=BENEFIT window_verdict=PASS errors=0 warnings=<n> exit=0
W2_ERROR_SCAN_ABBA_WINDOW verdict=PASS win=<WIN_ID> order=A1-B1-B2-A2 arm_rc=0/0/0/0 decision=BENEFIT prod_cache_unchanged=1 verify=1 restore_ok=1 sha256sums=PASS <iso>
```

失败示例：`W2_ERROR_SCAN_ABBA verdict=DRIFT_FAIL ...`；`W2_ERROR_SCAN_ABBA_WINDOW verdict=FAIL win=<WIN_ID> reason=decision_DRIFT_FAIL arm_rc=0/0/0/0 decision=DRIFT_FAIL prod_cache_ok=1 restore_ok=1 <iso>`（退出 5）。

## 6. 本机验证（无 NPU）

- `bash -n npu_w2_error_scan_abba_n32.sh` = PASS。
- `shellcheck -S warning npu_w2_error_scan_abba_n32.sh` = 无告警（exit 0）。
- `bash selftest.sh`：`DECIDER_SELFTEST verdict=PASS cases=29 npu_run=no`；15 个 `SELFTEST_PIN` 全 `ok=1`；`SELFTEST_DEFAULT` fork/work_root 全 `ok=1`；`SELFTEST_CACHE`/`SELFTEST_FLAGS`/`SELFTEST_WINDOW` 全 `ok=1`；末行 `W2_ERROR_SCAN_ABBA_SELFTEST verdict=PASS pins=15 defaults=2 cache_exports=1 flags=2 npu_run=no`。完整输出见 `selftest.out`。
- 覆盖的阴性例：`drift_fail`、`regression`、`inconclusive`、`mixed_pair_dirs`、`capacity_fail`、`shape_bad`、`restore_fail`、`prod_cache_new`、`wrong_cache_env`、`wrong_fork_env`、`wrong_pythonpath_fork`、`identity_flag_bad`、`pin_mismatch`、`wrong_scan_flag_A`、`wrong_scan_flag_B`、`missing_scan_flag_env`、`wrong_combine_flag`、`warm_seed_files_bad`、`direct_kernel_missing_A`、`scan_v2_kernel_missing_B`、`scan_v2_kernel_on_A`、`old_scan_kernel_missing_B`、`bad_combine_nonzero`、`jit_cache_prod`、`jit_cache_missing`、`arm_check_bad`；阳性例 `clean_benefit`、`benefit_boundary_drift`、`arm_check_clean`。

## 7. 前置与限制

1. **前置设备 parity**：parent state log（`/data/dev/tmp/perf-curve-20261215/DISK-FULL-AND-ABBA-STATE-20261215.md`，2026-12-17 20:12 条）记录 `w2errparity-20261217-2010` 已 PASS（`W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS parity=PASS bench_gate=PASS bench_model_old_us=91.909 bench_model_v2_us=6.899 bench_speedup=13.321 ... prod_dj_new_total=0 restore_ok=1 restore_active=active restore_npu=8`）。本包不重跑 parity，也未在本地复核该远端窗日志。
2. **未运行 NPU、未 staging**：四臂 gate5、8-rank 进程、direct/v2 JIT cache 生成、prod cache 隔离、服务停/恢复均 [待设备]；需 Lead 在独占窗口先 `PREFLIGHT_ONLY=1` 再正式窗。
3. **每臂 3 repeats 的实现口径**：沿用 w1 基线，一个 fresh 8-rank gate5 进程内 `--repeats 3`，产出 `decode_steps_per_rep=[16,16,16]` 与 3×16 walls，decider 以 48 wall 合并中位为臂指标；4 臂各一份独立 cache（非每 repeat 一份 cache）。
4. **未提交/未发布**：仅在 task 目录落盘；未改 w1 旧包、旧窗、共享 fork 或生产缓存；未 commit/push。
