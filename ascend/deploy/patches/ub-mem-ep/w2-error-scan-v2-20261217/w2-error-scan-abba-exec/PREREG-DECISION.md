# W2 error_scan v2 N=32 四臂 gate5 ABBA 预注册判定口径

- 日期：2026-12-17；窗口运行前冻结；阈值沿用 w1-visfix2-abba-sync 与 w2-error-scan-device-package 预注册模板，不改阈值。
- 候选：`ub_direct_error_scan_v2`（`DeepEP-direct-visfix2-error-scan` 隔离 fork，由 `w2-error-scan-device-package` 构建脚本重建 `_C`）。
- 臂：A1/A2 = 同一 fork + 同一隔离 DeepInfer，`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_ERROR_SCAN_V2=0`（旧标量 `ub_direct_error_scan`）；B1/B2 = 同一 fork + 同一隔离 DeepInfer，`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_ERROR_SCAN_V2=1`（`ub_direct_error_scan_v2`）。A/B 仅环境开关不同，fork 路径完全相同。
- 顺序：A1 → B1 → B2 → A2；N=32（8 rank，gate5）；每臂一个 fresh 8-rank gate5 进程（`--seqs 32 --max-seqs 32 --repeats 3 --out_tokens 16`），因此每臂 3 repeats × 16 decode 步，`decode_steps_per_rep=[16,16,16]`；每臂独立可写 JIT cache（从同一 pin 的 896 文件 warm seed 复制）。
- 前置：`w2-error-scan-device-package` 设备 parity 窗已 PASS（parent state log 记录 `w2errparity-20261217-2010`：`W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS parity=PASS bench_gate=PASS bench_model_old_us=91.909 bench_model_v2_us=6.899 bench_speedup=13.321 ... restore_ok=1`；本包不重跑 parity，未在本地复核远端窗）。

表 1：冻结 pin（脚本常量；selftest 静态核对）

| 标签 | 路径（相对 fork/iso） | sha256 |
|---|---|---|
| `fork_py` | `deep_ep/buffers/ub_ep.py` | `f170747946e28cb0664b2ff155c0b83bedeb06765c5d40f8dfa6ca50757f0d8e` |
| `fork_tn` | `deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp` | `d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929` |
| `fork_t1` | `deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp` | `0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766` |
| `fork_probe` | `csrc/ub_ep_probe.hpp` | `a42b80f435c5a8614ee11e380c3b07c1626fbe93f08ffcc3cf754174af77b14d` |
| `fork_direct` | `deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp` | `5822cfb572c96df81e8ab315cc66caa321de4ccfcc34256736a0c9e1187b38e2` |
| `fork_layout` | `deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp` | `6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b` |
| `fork_scatter` | `deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp` | `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0` |
| `fork_c_so` | `deep_ep/_C.cpython-312-x86_64-linux-gnu.so` | `fb8ad961dd9de679e34b08a02ab73e4b44d9b70be81028f6c93b8a84981df3ff` |
| `gate5` | `experiments_pcie_metrics_gate5.py` | `28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe` |
| `engram_peng` | `deepinfer/pcie_engram.py` | `f3dab1a77384bccb059e5e7100a80d54f06d3119a888d67d833f12337390b858` |
| `engram_di_so` | `deepinfer/_C.cpython-312-x86_64-linux-gnu.so` | `3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697` |
| `prod_peng` | 生产 `deepinfer/pcie_engram.py` | `1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261` |
| `env_exp_sh` | `iso-scripts/env_exp.sh` | `49e06ebd65561f1c8843eb82632f768673efbfe6ddb5d642bff7834d1710dea1` |
| `verify_iso_py` | `iso-scripts/verify_isolation.py` | `28c8cef62761693912c66e17cf5afd498bdcede2c3d98900cc2bec418c14e139` |
| `warm_seed_manifest` | 896 文件 warm seed 清单文本 sha256 | `d0072233b42b39b1093876b8cb627548b6c49d8017780419877634cfcae329bf` |

默认路径：`ROOT=/home/mch/dev/bench-noub/perf-curve-20261215`；`FORK=$ROOT/p2-w2-error-scan/forks/DeepEP-direct-visfix2-error-scan`；`EXP_ENGRAM=$ROOT/p2-engram-impl/isolation/DeepInfer-exp-engram`；`ISO_SCRIPTS=$ROOT/p2-engram-impl/iso-scripts`；`PROD_DI=/home/mch/dev/DeepInfer`；`MODEL=/home/mch/dev/models/DeepSeek-V4.1-Flash-1214`；`WARM_SEED_SRC=$ROOT/engram_abba/engram-20261216-232120/shared-cache/deepinfer`；`LOCK=$ROOT/window.lock`；`OUT_ROOT=$ROOT/p2-w2-error-scan/abba/out`。

表 2：预注册阈值与判定公式（窗口前冻结，不中途放宽）

| 项 | 口径 |
|---|---|
| 每臂指标 | gate5 JSON `decode_step_ms`（3 repeats × 16 步 = 48 wall 合并中位；decider 从 `decode_walls_all_ms` 复算，差 >0.01ms 判 GATE_FAIL） |
| A_mean / B_mean | `(A1+A2)/2`、`(B1+B2)/2` |
| savings | `savings_ms=A_mean−B_mean`；`savings_pct=savings_ms/A_mean×100%` |
| pair | `pair1=A1−B1`、`pair2=A2−B2`，必须同时 >0 |
| drift | `driftA=|A1−A2|/min(A1,A2)×100%`、`driftB=|B1−B2|/min(B1,B2)×100%`，均 ≤0.5% |
| floor | `max(0.5 ms, 1.0%×A_mean)`；要求 `savings_ms≥floor_ms` 且 `savings_pct≥1.0%` |
| BENEFIT | 硬门全过 ∧ driftA≤0.5% ∧ driftB≤0.5% ∧ pair1>0 ∧ pair2>0 ∧ savings_ms≥floor ∧ savings_pct≥1.0% |
| 其他 | DRIFT_FAIL / REGRESSION / INCONCLUSIVE（退出 5）；GATE_FAIL（退出 3）；均非通过 |

表 3：硬门（任一失败 → 本窗 FAIL，保留证据，不放宽阈值）

| 硬门 | 要求 |
|---|---|
| 4 臂完整性 | 严格按 A1→B1→B2→A2 执行；各臂 gate5 rc=0；每臂 JSON/log 完整 |
| CAP/形状 | 每臂 `CAP_GATE_FINAL` 8/8 PASS（8 rank；capacity/pad/bad_meta/bad_combine/bad_wait=0）；`decode_steps_per_rep=[16,16,16]`；JSON `decode_step_ms` 与 48-wall 合并中位一致 |
| 执行环境 | 同 fork/pin/exp；`UB950_EP_COMBINE_DIRECT=1`；A `UB950_EP_ERROR_SCAN_V2=0`、B `=1`；cache 根互异且全部位于本臂 `$OUT/<arm>/cache`；`EP_JIT_CACHE_DIR` 与 `JIT_CACHE_DIR` 精确指向本臂 `cache/deepinfer/deep_ep`；`DJ_JIT_CACHE_DIR` 未设置；无冒号多根/`~/.dj`/`~/.tilelang`/生产路径 |
| direct/v2 cache 证据 | 四臂 deep_ep cache 均含 9 个 direct kernel（含旧 `ub_direct_error_scan`）；B1/B2 必须含 `ub_direct_error_scan_v2`；A1/A2 必须不含 `ub_direct_error_scan_v2`；日志无 direct guard disabled 行 |
| warm seed/cache 隔离 | 四臂 cache 从同一 896 文件 warm seed 复制且逐字节一致；warm seed 清单未变；prod cache（`~/.dj/cache`、`~/.dj/tmp`、`~/.tilelang`）窗前后与 restore 后新增/删除全 0 |
| pin 前后一致 | 15 项 pin 窗前后一致（`POST_RESTORE_SHA_OK labels=15 mismatches=0`）；隔离校验 pre/post 均通过 |
| 恢复/锁/残留 | `window.lock` 互斥；trap restore；窗末服务 active/ready、`NRestarts=0`、`npu-smi info` OK=8；无残留 gate5/direct 进程；loadavg 1m ≤32（>16 WARN） |
| 失败政策 | 任何 FAIL/DRIFT/INCONCLUSIVE/异常完整保留 `$OUT`，不覆盖旧窗、不挑 run、不连续重跑；治理交 owner |

- 模板输入不再需要外部 `GATE5_CMD`/`ALLOW_TEMPLATE_EXEC`：本脚本直接执行 pinned gate5；`PREFLIGHT_ONLY=1` 只做只读预检并退出 0，不跑 NPU、不停服务。
- 证据落点：`OUT_ROOT/<WIN_ID>/`（window.log、decision.json、verdicts.txt、sha256sums.txt、每臂 JSON/log/env/cache、expected_pins.txt、expected_identity.txt、preflight/post restore 日志）。
