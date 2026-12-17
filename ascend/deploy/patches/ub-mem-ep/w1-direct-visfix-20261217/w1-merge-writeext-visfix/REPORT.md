# REPORT：w1-merge-writeext-visfix（visfix + dispatch write_ext UB/MTE3 修复合并到新隔离 fork）

- 席位：scheduled worker `agent-245`；parent `lead`；root task `w1-merge-writeext-visfix`。
- 时间：2026-12-17 16:41–16:55 +08（Asia/Shanghai）。
- 远端 ROOT：`/home/mch/dev/bench-noub/perf-curve-20261215`（root@123.207.203.54:6020）。
- 边界：只写本地 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-merge-writeext-visfix/`、远端新 fork `DeepEP-direct-visfix2` 与远端新 staging 副本/目录；**未运行 NPU**、未停/启服务、未改旧 fork、旧包、旧窗口输出、生产 `/home/mch/dev/DeepInfer` 或生产 `~/.dj`。
- 判定行：`W1_MERGE_WRITEEXT_VISFIX verdict=PASS; NEW_FORK=DeepEP-direct-visfix2; NEW_DIRECT_SHA=0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2; TN_UNCHANGED=YES; SCATTER_UNCHANGED=YES; OLD_FORK_UNCHANGED=YES; OLD_PACKAGES_UNCHANGED=YES; NPU_RUN=NO; GXX=PASS(12/12); BISHENG=PASS(16/16); HOST_WRITE_EXT=PASS; DISPATCH_SELFTEST=PASS(93/93); PROBE_SELFTEST=PASS; CACHE_ISOLATED=YES`

## 1. 新隔离 fork revision 与 pins

- 来源：`$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix`（含 ub_ep_tn.hpp/ub_scatter.hpp/ub_ep_direct.hpp 可见性修复）。
- 新 fork：`$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`（`cp -a` 复制；旧 fork 全部保留）。
- 对 visfix 的差异：仅 `ub_ep_direct.hpp` 一个文件改变（由 `w1-dispatch-write-ext-mte3.patch` 应用）；旧 fork `DeepEP-direct`/`DeepEP-direct-visfix` 均未改。

| 文件（相对 fork 根） | pin sha256 | 状态 |
|---|---|---|
| `deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp` | `0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2` | **新 pin**：在 visfix `b6f65946…` 上应用 write_ext UB+MTE3 patch |
| `deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp` | `d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929` | 与现有 visibility 修复 pin 一致，未改 |
| `deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp` | `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0` | 与现有 visibility 修复 pin 一致，未改 |
| `deep_ep/buffers/ub_ep.py` | `e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf` | 未变（无 Python/ABI 改动） |
| `deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp` | `0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766` | 未变 |
| `deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp` | `6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b` | 未变 |
| `csrc/ub_ep_probe.hpp` | `847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b` | 未变 |
| `deep_ep/_C.cpython-312-x86_64-linux-gnu.so` | `df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201` | 未变（header-only JIT 改动，未重建 _C.so） |

- 旧 fork pin 保留：`DeepEP-direct-visfix` direct=`b6f65946…`；`DeepEP-direct` direct=`708903a3…`。

## 2. 补丁应用（本地应用后上传覆盖，记录 diff）

- 补丁：`w1-dispatch-flake-audit/PATCH/w1-dispatch-write-ext-mte3.patch`，本地复制到 `patches/w1-dispatch-write-ext-mte3.patch`。
- 远端无 `patch`/`git`/`g++`，因此从远端 visfix 拉取 `ub_ep_direct.hpp`，在本地 `work/tree/` 用 `patch -p1`：dry-run rc=0、apply rc=0；随后 scp 覆盖远端 `DeepEP-direct-visfix2` 的 `ub_ep_direct.hpp`。
- 应用内容：`write_ext` 改为 UB 内组装 64 B + `PIPE_S→PIPE_MTE3` notify/wait + 单次 `asc_copy_ub2gm_align(row_base + H*2 + kExtOff, ub, 1, kExtBytes, 0,0,0)` + `PIPE_MTE3→PIPE_S` notify/wait；sender/expand/t1 ext 各声明 `__ubuf__ __align__(32) uint8_t ub_ext[kExtBytes]` 并传参；保留 kernel 末尾 `DataSyncBarrier<DDR>`。
- diff 证据：`logs/writeext_vs_visfix.diff`；新 header 副本 `pin_snapshot/ub_ep_direct.writeext.hpp`。

## 3. 更新后的测试包副本与缓存隔离

| 用途 | 远端新路径（下轮开窗用） | 本地镜像 | 关键变更 |
|---|---|---|---|
| dispatch 测试包 | `$ROOT/w1-dispatch-kernel-test-visfix2` | `packages/w1-dispatch-kernel-test-visfix2/` | FORK/DEFAULT_FORK→`DeepEP-direct-visfix2`；`NEW_DIRECT=0cd33bcd…`；selftest `EXPECTED_PINS` 与 write_ext UB+MTE3 源码门更新；新增 window fork/pin/cache/bash-n 检查；OUT_ROOT→`$ROOT/p2_w1_dispatch_kernel_test_visfix2`；MANIFEST 已重算 |
| probe-ext smoke 测试包 | `$ROOT/w1-model-smoke-probeext-visfix2` | `packages/w1-model-smoke-probeext-visfix2/` | `FORK_B`→`DeepEP-direct-visfix2`；`EXPECT_FORK_B_DIRECT=0cd33bcd…`；工作根→`$ROOT/w1-model-smoke-probeext-visfix2`；selftest 增加 visfix2 fork/direct pin/工作根检查；MANIFEST 已重算 |

- **缓存隔离**：`run_w1_dispatch_device_window.sh` 为每个窗口强制设置 `JIT_CACHE_ROOT=${JIT_CACHE_ROOT:-$OUT/jit_cache}`、`EP_JIT_CACHE_DIR=$JIT_CACHE_ROOT/deep_ep`、`JIT_CACHE_DIR=$JIT_CACHE_ROOT/deep_ep`，并拒绝任何 `*/.dj` / `*/.dj/*` 路径；在 source `ENV_SCRIPT` 之后再次重设并校验，再启动 runner。说明：此 fork 的 `deep_jit/cache/disk.hpp` 实际读取 `JIT_CACHE_DIR`，未设时回落到 `$HOME/.dj`；因此同时固定两者，保证不会写生产 `~/.dj`。
- 旧包保留未改：远端 `$ROOT/w1-dispatch-kernel-test-visfix` 与 `$ROOT/w1-model-smoke-probeext-visfix` 的 `MANIFEST.sha256` 校验均 OK。

## 4. Host 检查（未运行 NPU）

| 检查 | 判定 | 证据 |
|---|---|---|
| g++ 语法检查（12 units：使用 visfix2 headers + host stubs） | `GXX_ALL_SYNTAX verdict=PASS units=12/12` | `logs/gxx_all.log`、`logs/gxx_*.log` |
| write_ext host 功能检查（64 B 清零、rid/kind/need、route_kind、sentinel 行） | `HOST_WRITE_EXT_CHECK verdict=PASS rows=3` | `logs/host_write_ext_check.log` |
| 远端 Bisheng host-only 编译（16 units，SRC=visfix2） | `W1_VISIBILITY_JIT_COMPILE verdict=PASS units=16/16 bisheng_rc=0=all ld_rc=0=all` | `logs/jit_compile_probe_visfix2.log` |
| dispatch selftest（严格 pins；本地 + 远端各一次） | `W1_DISPATCH_HOST_SELFTEST verdict=PASS checks=93`；check-only 49 cases PASS；bash -n OK | `packages/w1-dispatch-kernel-test-visfix2/selftest.out`、`logs/remote_verify.log` |
| probe-ext selftest（本地 + 远端各一次） | `SELFTEST_W1_MODEL_SMOKE_HOST verdict=PASS checks_failed=0` | `packages/w1-model-smoke-probeext-visfix2/selftest.out`、`logs/remote_verify.log` |
| 远端包 MANIFEST 校验 | dispatch/probe 全部文件 OK | `logs/remote_verify.log` |

## 5. Staging 与下轮开窗（本轮未执行窗口）

- 远端 staging/证据根：`$ROOT/w1-merge-writeext-visfix/`（含本 REPORT、patch、logs、pin snapshot、jit-probe 编译产物）。
- 远端新 fork：`$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`。
- 远端新包：`$ROOT/w1-dispatch-kernel-test-visfix2`、`$ROOT/w1-model-smoke-probeext-visfix2`。

```bash
# dispatch（窗口脚本会自动为本次 OUT 创建独立 jit_cache/deep_ep）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-dispatch-kernel-test-visfix2 && PREFLIGHT_ONLY=1 WIN_ID=w1dispatch2-pre-$(date +%Y%m%d-%H%M%S) bash run_w1_dispatch_device_window.sh'
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-dispatch-kernel-test-visfix2 && RUN_WINDOW=1 WIN_ID=w1dispatch2-$(date +%Y%m%d-%H%M%S) W1_ARGS="--full" bash run_w1_dispatch_device_window.sh'
# probe-ext smoke
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-model-smoke-probeext-visfix2 && PREFLIGHT_ONLY=1 WIN_ID=w1probeext2-pre-$(date +%Y%m%d-%H%M%S) bash npu_w1_model_smoke.sh'
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-model-smoke-probeext-visfix2 && WIN_ID=w1probeext2-$(date +%Y%m%d-%H%M%S) bash npu_w1_model_smoke.sh'
```

## 6. 回退

- 回退到上一版隔离 fork/包：继续使用 `DeepEP-direct-visfix` + `w1-dispatch-kernel-test-visfix` / `w1-model-smoke-probeext-visfix`；新 fork/新包保留不删。
- 或在 `DeepEP-direct-visfix2` 内恢复 `ub_ep_direct.hpp` 为 `b6f65946…`，无 ABI/布局/Python/_C.so 变更。

## 7. 产物清单（本地 task 目录）

- `REPORT.md`、`STAGING_PIN_MANIFEST.md`
- `patches/w1-dispatch-write-ext-mte3.patch`、`logs/writeext_vs_visfix.diff`
- `pin_snapshot/`、`logs/`（gxx、host write_ext、remote_verify、jit_compile_probe_visfix2、fork diff/old checks）
- `packages/w1-dispatch-kernel-test-visfix2/`、`packages/w1-model-smoke-probeext-visfix2/`
