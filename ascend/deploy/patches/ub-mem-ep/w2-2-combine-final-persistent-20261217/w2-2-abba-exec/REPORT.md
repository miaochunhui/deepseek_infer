# REPORT：W2-2 combine_final persistent N=32 gate5 四臂 ABBA 可执行预注册包

- 席位：scheduled worker `agent-263`；parent `lead`；root task `w2-2-abba-exec`。
- 时间：2026-12-17 20:12–20:2x +08（Asia/Shanghai）。
- 边界：只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-abba-exec/`；仅对 NPU 主机做只读 ssh（sha256/pin/证据核对）；**未运行 NPU、未 staging、未停/启服务、未改共享 fork/生产缓存/基线包**；未 commit/push。
- 判定行：`W22_ABBA_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; PARITY_EVIDENCE_WIN=w22parity-20261217-1950(PASS); FORK=p2-w2-2/forks/DeepEP-direct-visfix2-persistent; A_ENV_PERSISTENT=0; B_ENV_PERSISTENT=1; DIRECT_FLAG=1_BOTH; ARMS=A1-B1-B2-A2; N=32; REPEATS=3; CACHE=4_independent_from_pinned_warm_seed; GATES=CAP8/8+decode[16,16,16]+drift<=0.5%+floor=max(0.5ms,1%)+pairs>0; BASH_N=PASS; SHELLCHECK=PASS; SELFTEST=PASS(27/27)+PIN19; SCRIPT_SHA256=afbd195a60d0830bd372e86decd8623142559d81d795109350e2496602fc8aae`

## 1. 交付物

表 1：包内产物（口径：本机文件 sha256；完整清单见 `MANIFEST.sha256`）

| 文件 | 用途 | sha256 |
|---|---|---|
| `npu_w22_persistent_abba_n32.sh` | 独立可执行窗口脚本：自包含 decider（`--window-dir`/`--check-arm`/`--selftest`）；`SELFTEST=1`、`PREFLIGHT_ONLY=1`、正式窗；lock/preflight/4 臂/cache/restore/判定 | `afbd195a60d0830bd372e86decd8623142559d81d795109350e2496602fc8aae` |
| `PREREG.md` | 预注册协议、臂定义、阈值/公式、硬门、失败政策、判定行、退出码 | `4dca60a4d3fa7bbc9254fe35e638eadac6578f074de5be05b6be5985be46064c` |
| `selftest.out` | `SELFTEST=1 bash npu_w22_persistent_abba_n32.sh` 完整输出 | `22a23feb9e16cea283fa77f822aaab1bfe9af467729c2d3c3f216a7797ece20b` |
| `EVIDENCE/w22parity-20261217-1950/` | 已 PASS 的 W22 设备 parity 窗证据副本（window.log/compare.json/fork_identity.txt/prod_dj 前后快照） | 见表 3 |
| `README.md` / `REPORT.md` / `MANIFEST.sha256` | 快速命令 / 本报告 / 校验和 | — |

脚本来源：在 `w1-visfix2-abba-sync/npu_w1_direct_abba_n32.sh`（已成熟运行过 4 个窗口）结构上做 W2-2 适配：单 fork、仅 `UB950_EP_COMB_FINAL_PERSISTENT` 区分 A/B、新增 header pin 与 parity 证据 pin/门、kernel cache 改为全臂要求 direct+persistent 两个 pinned kernel（因为 `ub_ep_prewarm_direct()` 在 `UB950_EP_COMBINE_DIRECT=1` 时无条件预编译两者；arm 区分由 env pin + `check_env` + decider 强制）。未修改 W1 包与 W2-2 parity 包。

## 2. Pins（脚本常量；2026-12-17 远端只读 sha256 现读全部一致）

表 2：冻结 pin（路径相对 `$ROOT=/home/mch/dev/bench-noub/perf-curve-20261215`）

| 标签 | 路径 | sha256 |
|---|---|---|
| `fork_c_so` | `$FORK/deep_ep/_C.cpython-312-x86_64-linux-gnu.so` | `f4d90952e2856ed96355acebcbf014bfc37918b6fd1c01fd39718a737c822e07` |
| `fork_probe` | `$FORK/csrc/ub_ep_probe.hpp` | `8b0482bdd6b5bf3a712df3b905c692610f71835deee1341d0ffa3f2fe62b48ab` |
| `fork_header` | `$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp` | `b035a77607ad9d6961e9dfd57ad5a74c8d503464ab91f1a7961ea35668bd5389` |
| `fork_direct` | `$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp` | `0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2` |
| `fork_tn` | `$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp` | `d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929` |
| `fork_py` | `$FORK/deep_ep/buffers/ub_ep.py` | `e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf` |
| `fork_t1` | `$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp` | `0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766` |
| `fork_layout` | `$FORK/deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp` | `6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b` |
| `fork_scatter` | `$FORK/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp` | `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0` |
| `gate5` | `$EXP_ENGRAM/examples/experiments_pcie_metrics_gate5.py` | `28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe` |
| `engram_peng` | `$EXP_ENGRAM/deepinfer/pcie_engram.py` | `f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858` |
| `engram_di_so` | `$EXP_ENGRAM/build/ascend-x86_64/lib.linux-x86_64-cpython-312/deepinfer/_C.cpython-312-x86_64-linux-gnu.so` | `3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697` |
| `prod_peng` | `/home/mch/dev/DeepInfer/deepinfer/pcie_engram.py` | `1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261` |
| `env_exp_sh` | `$ISO_SCRIPTS/env_exp.sh` | `49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1` |
| `verify_iso_py` | `$ISO_SCRIPTS/verify_isolation.py` | `28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139` |
| `warm_seed_manifest` | `$WARM_SEED_SRC`（896 files）manifest 文本 sha256 | `d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf` |
| `parity_window_log` | `$ROOT/p2_w2_2_device_parity/w22parity-20261217-1950/window.log` | `bba01099d60b029792cd2ed678fbcdab0815cc1ec4dec1af0521c8523cd21dfb` |
| `parity_compare_json` | `.../w22parity-20261217-1950/compare.json` | `ea225bc02bea47feda177d72781445f4d3e83307be8b1cb45dec4fa4144aec2f` |
| `parity_fork_identity` | `.../w22parity-20261217-1950/fork_identity.txt` | `c41a315eb70941a9ee89171afcd6e7bf2875a7f63814cb7672886b97003ee53b` |

路径：`FORK=$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent`；`EXP_ENGRAM=$ROOT/p2-engram-impl/isolation/DeepInfer-exp-engram`；`ISO_SCRIPTS=$ROOT/p2-engram-impl/iso-scripts`；`WARM_SEED_SRC=$ROOT/engram_abba/engram-20261216-232120/shared-cache/deepinfer`；`PARITY_WINDOW_DIR=$ROOT/p2_w2_2_device_parity/w22parity-20261217-1950`；`MODEL=/home/mch/dev/models/DeepSeek-V4.1-Flash-1214`；`LOCK=$ROOT/window.lock`；`W22_ABBA_WORK_ROOT=$ROOT/w2-2-abba-exec`；`OUT_ROOT=$W22_ABBA_WORK_ROOT/out`；端口 30391–30394。

## 3. 前置设备 parity 证据（已 PASS，本包 preflight 硬门引用）

表 3：`w22parity-20261217-1950` 证据（本地副本 `EVIDENCE/w22parity-20261217-1950/`，sha256 与远端一致）

| 文件 | sha256 |
|---|---|
| `window.log` | `bba01099d60b029792cd2ed678fbcdab0815cc1ec4dec1af0521c8523cd21dfb` |
| `compare.json` | `ea225bc02bea47feda177d72781445f4d3e83307be8b1cb45dec4fa4144aec2f` |
| `fork_identity.txt` | `c41a315eb70941a9ee89171afcd6e7bf2875a7f63814cb7672886b97003ee53b` |
| `prod_dj_before.txt` | `682f0ba0d6e5435aece083d45a494722da1d8802c484988804191dd2c36396bc` |
| `prod_dj_after.txt` | `682f0ba0d6e5435aece083d45a494722da1d8802c484988804191dd2c36396bc`（与 before 完全一致） |

设备原窗关键判定行（2026-12-17 19:47–19:49 +08）：

```text
W22_DEVICE_ARM label=E0 env=0 verdict=PASS cases=53 outputs=8031720 graph_pass=4 graph_fail=0 microbench_final_us=99.866 microbench_plus_scan_us=106.368
W22_DEVICE_ARM label=E1 env=1 verdict=PASS cases=53 outputs=8031720 graph_pass=4 graph_fail=0 microbench_final_us=13.312 microbench_plus_scan_us=19.795
W22_DEVICE_PARITY verdict=PASS cases=53 entries=53 errors=0 byte_diff=0 chunk64_diff=0 graph_pass=4 baseline_layer_us=99.866 persistent_layer_us=13.312 gate_us=45.0 persistent_plus_scan_us=19.795
CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0
RESTORE_DONE ok=1 active=active mainpid=2011927 nrestarts=0 npu_ok=8 restore_ok=1 2026-12-17T19:49:52+08:00
W22_DEVICE_PARITY_WINDOW verdict=PASS win=w22parity-20261217-1950 env0_rc=0 env1_rc=0 compare_rc=0 parity=PASS microbench_gate=PASS baseline_layer_us=99.866 persistent_layer_us=13.312 gate_us=45.0 prod_dj_new_total=0 restore_ok=1 restore_active=active restore_npu=8 2026-12-17T19:49:52+08:00
```

本包 preflight 要求：三个证据文件 sha256 精确匹配；window.log 必须含上述 `W22_DEVICE_PARITY_WINDOW verdict=PASS win=w22parity-20261217-1950 `、`W22_DEVICE_PARITY verdict=PASS cases=53 entries=53 errors=0 byte_diff=0 chunk64_diff=0`、`CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0` 与 restore ok 行；fork_identity 必须含 `probe=8b0482bd… header=b035a776… c_so=f4d90952…`。任一不符 → `PRE_FAIL`，exit 3。

## 4. 臂定义与协议

- A1/A2：同 fork + 同 `_C` + 同 header + 同 engram DeepInfer，`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_COMB_FINAL_PERSISTENT=0`（基线 `ub_tn_combine_final_direct_kernel`）。
- B1/B2：同 fork + 同 `_C` + 同 header + 同 engram DeepInfer，`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_COMB_FINAL_PERSISTENT=1`（`ub_tn_combine_final_direct_persistent_kernel`）。
- 顺序 A1 → B1 → B2 → A2；每臂独立 fresh 8-rank gate5 进程（`--seqs 32 --max-seqs 32 --repeats 3 --out_tokens 16 --long_tokens 200 --mode-label w22abba_<ARM>_n32`）；每臂独立可写 cache（`$OUT/<arm>/cache`）由同一 immutable 896 文件 `warm-seed` 复制；`EP_JIT_CACHE_DIR=JIT_CACHE_DIR=<arm>/cache/deepinfer/deep_ep`，`DJ_JIT_CACHE_DIR` 未设置；禁生产 `~/.dj`/`~/.tilelang`。
- 判定：3 repeats×16 步=48 decode wall 合并中位；`savings_ms=A_mean−B_mean`；`floor_ms=max(0.5ms, 1.0%×A_mean)`；`driftA/B≤0.5%`；`pair1>0` 且 `pair2>0`；`savings_ms≥floor_ms` 且 `savings_pct≥1.0%`；CAP 8/8；decode 形状 [16,16,16]；任一失败保留证据不放宽。
- 臂区分门：`check_env` 断言 `UB950_EP_COMB_FINAL_PERSISTENT` 精确等于 0/1、`UB950_EP_COMBINE_DIRECT=1`、UB950_EP_* 变量集合恰为 6 项；decider 校验 `env.txt`、`ARM_ENV` 行、`expected_identity` 标志与 `window.log` identity 行；每臂 cache 必须含 pinned direct+persistent kernel 目录（`ub_tn_combine_final_direct.c19b5bcfe3dcea0c21c9cc480321c026` 与 `ub_tn_combine_final_direct_persistent.240e447f926dcdfb98eaff5f4aa279ff`；后者来自 parity 窗 E1 cache 实证）。因 `ub_ep_prewarm_direct()` 在 direct=1 时无条件预编译两者，kernel 目录存在性只证明编译/prewarm，不单独区分臂；臂由 env 与 decider 强制。

## 5. 命令（本机 host-only 与 NPU 主机；本轮只执行 host-only）

本机静态检查（已执行）：

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-abba-exec
bash -n npu_w22_persistent_abba_n32.sh
shellcheck -S warning npu_w22_persistent_abba_n32.sh
SELFTEST=1 bash npu_w22_persistent_abba_n32.sh | tee selftest.out
```

NPU staging（由 Lead 执行；本轮未 staging）：

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/w2-2-abba-exec
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-abba-exec/npu_w22_persistent_abba_n32.sh \
  root@123.207.203.54:$STAGE/npu_w22_persistent_abba_n32.sh
```

只读预检（不停服、不跑 NPU；持 `window.lock` 短暂建 `OUT`）：

```bash
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w2-2-abba-exec && \
  PREFLIGHT_ONLY=1 WIN_ID=w22perspre-$(date +%Y%m%d-%H%M%S) bash npu_w22_persistent_abba_n32.sh'
```

期望：`W22_GATE5_ABBA_WINDOW_START …`、`W22_GATE5_IDENTITY … persistent_flag_a=0 persistent_flag_b=1 direct_flag=1 parity_win_id=w22parity-20261217-1950 …`、19 条 `SHA_OK`、`ISOLATION_VERIFY_PRE fork=1`、`PREFLIGHT_OK …`、`PREFLIGHT_ONLY verdict=PASS win=<WIN_ID> …`（exit 0，服务未停；失败 exit 3 且 `PREFLIGHT_FAIL`）。

正式独占窗（停 `ub950-api.service`；trap 恢复；建议 tmux；不要外层再套同一 `window.lock`）：

```bash
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w2-2-abba-exec && \
  WIN_ID=w22pers-$(date +%Y%m%d-%H%M%S) bash npu_w22_persistent_abba_n32.sh'
```

默认证据目录：`$ROOT/w2-2-abba-exec/out/<WIN_ID>/`（window.log、decision.json、decider.log、verdicts.txt、expected_pins.txt、expected_identity.txt、每臂 perf_n32.json/perf_n32.log/env.txt/cache、prod cache 快照、sha256sums.txt）。失败勿覆盖，改 `WIN_ID` 重跑。

## 6. 判定行（模板；实际以设备输出为准）

```text
W22_GATE5_ABBA verdict=BENEFIT A1=<ms> B1=<ms> B2=<ms> A2=<ms> A_mean=<ms> B_mean=<ms> savings_ms=<+ms> savings_pct=<+%> driftA=<%> driftB=<%> floor_ms=<ms> pair1=<+ms> pair2=<+ms> tok_s_A=<..> tok_s_B=<..> errors=0
W22_GATE5_ABBA_DECISION overall=BENEFIT verdict=BENEFIT window_verdict=PASS errors=0 warnings=<n> exit=0
W22_GATE5_ABBA_WINDOW_DONE <ts> arms_rc=0/0/0/0 cache_ok=1 verify=1 restore_ok=1 post_cache_ok=1
W22_GATE5_ABBA_WINDOW verdict=PASS win=<WIN_ID> order=A1-B1-B2-A2 arm_rc=0/0/0/0 decision=BENEFIT prod_cache_unchanged=1 verify=1 restore_ok=1 sha256sums=PASS <ts>
```

失败模板：`W22_GATE5_ABBA_WINDOW verdict=FAIL win=<WIN_ID> reason=decision_DRIFT_FAIL|decision_REGRESSION|decision_INCONCLUSIVE arm_rc=... prod_cache_ok=... restore_ok=...`（exit 5）；`reason=gate_or_arm_failed`（exit 1）；`reason=restore_failed`（exit 98）；预检失败 `PREFLIGHT_FAIL`（exit 3）；锁忙 `FATAL_LOCK_BUSY`（exit 4）。`W22_GATE5_ABBA verdict=DRIFT_FAIL|REGRESSION|INCONCLUSIVE` 对应 decider 退出 1；`GATE_FAIL` 退出 3；`BENEFIT` 退出 0。

## 7. Host 自检（无 NPU）

```text
SELFTEST case=clean_benefit ok=True got=BENEFIT rc=0 want=BENEFIT/0
... (27/27 ok=True; 完整输出见 selftest.out)
DECIDER_SELFTEST verdict=PASS cases=27 npu_run=no
SELFTEST_PIN label=gate5 sha=28234031... ok=1 ... (19 项全 ok=1)
SELFTEST_DEFAULT case=fork ok=1 path=/home/mch/dev/bench-noub/perf-curve-20261215/p2-w2-2/forks/DeepEP-direct-visfix2-persistent
SELFTEST_DEFAULT case=work_root ok=1 path=/home/mch/dev/bench-noub/perf-curve-20261215/w2-2-abba-exec
SELFTEST_DEFAULT case=parity_win ok=1 win=w22parity-20261217-1950
SELFTEST_CACHE case=arm_jit_exports ok=1
SELFTEST_CACHE case=arm_flag_exports ok=1
W22_ABBA_SELFTEST verdict=PASS pins=19 defaults=3 cache_exports=1 flag_exports=1 npu_run=no
```

`bash -n` PASS；`shellcheck -S warning` 无告警。`selftest.out` 中 27 个 decider 例含阴性例：`drift_fail`、`regression`、`inconclusive`、`mixed_pair_dirs`、`savings_below_floor`、`capacity_fail`、`shape_bad`、`restore_fail`、`prod_cache_new`、`wrong_cache_env`、`wrong_fork_env`、`wrong_direct_flag_A/B`、`wrong_persistent_flag_A/B`、`persistent_flag_missing_A`、`persistent_kernel_missing_B`、`baseline_kernel_missing_A`、`identity_persistent_flag_bad`、`identity_parity_win_id_bad`、`warm_seed_files_bad`、`jit_cache_prod`、`jit_cache_missing`、`arm_check_bad`（均按预期 GATE_FAIL/非零 rc）；阳性例 `clean_benefit`、`benefit_boundary_drift`、`arm_check_clean`。

本机自检仅覆盖纯 Python 判定器/夹具与 `bash -n`/`shellcheck` 静态门；不证明设备 kernel 行为。

## 8. 边界与未验证项

1. **未运行 NPU、未 staging**：gate5 四臂执行、8-rank 进程、env flag 实际切 kernel、direct+persistent JIT 实际编译、cache 隔离、lock/trap restore 待 Lead 在独占窗口验证；脚本已做只读远端 pin/证据核对（19 项与给定 pin 逐字节一致）。
2. **parity 证据文件仅在 NPU 主机上被 preflight 直接读取**；本包保存只读副本（sha256 已 pin）。
3. **kernel 使用证据**：env=0/1 选择在 C++ `ub_tn_combine_final_direct` 绑定内按 `UB950_EP_COMB_FINAL_PERSISTENT` 运行期决定；两 kernel 都会被 prewarm 编译，故 cache 目录不能区分臂，臂由 `check_env`/decider 的 env 断言与 identity 固定值强制。gate5 运行日志不打印所选 kernel 名（未改共享 fork）。
4. 任何失败窗保留完整 `$OUT`，改 `WIN_ID` 重跑；不合并主线、不宣称收益，直到本 ABBA 与后续最终组合重冻结/真实模型 parity 收口。
