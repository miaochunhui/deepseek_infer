# STAGING / PIN 清单（w1-merge-writeext-visfix）

ROOT=/home/mch/dev/bench-noub/perf-curve-20261215（root@123.207.203.54:6020）

## 新 fork（保留旧 fork）
- `$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`
- `ub_ep_direct.hpp` = `0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2`（write_ext UB+MTE3 修复）
- `ub_ep_tn.hpp` = `d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929`（未变）
- `ub_scatter.hpp` = `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0`（未变）
- 其他不变：`ub_ep.py=e70aff8a…`、`ub_ep_t1.hpp=0d357933…`、`ub_ep_direct_layout.hpp=6f5d7855…`、`csrc/ub_ep_probe.hpp=847c84e7…`、`_C.so=df3b8490…`
- 旧 fork 未动：`DeepEP-direct` direct=`708903a3…`；`DeepEP-direct-visfix` direct=`b6f65946…`。

## 新测试包副本（远端，供下轮开窗）
- dispatch：`$ROOT/w1-dispatch-kernel-test-visfix2`；FORK=`DeepEP-direct-visfix2`；OUT_ROOT=`$ROOT/p2_w1_dispatch_kernel_test_visfix2`；每窗口 cache=`$OUT/jit_cache/deep_ep`（`EP_JIT_CACHE_DIR` 与 `JIT_CACHE_DIR` 均固定，拒绝 `*/.dj`）。
- probe-ext smoke：`$ROOT/w1-model-smoke-probeext-visfix2`；FORK_B=`DeepEP-direct-visfix2`；工作根=`$ROOT/w1-model-smoke-probeext-visfix2`。
- 本地镜像：`/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-merge-writeext-visfix/packages/`。
- 旧包未动：`w1-dispatch-kernel-test-visfix`、`w1-model-smoke-probeext-visfix`、`w1-dispatch-kernel-test`、`w1-model-smoke-probeext`。

## 证据
- `REPORT.md`；`logs/remote_verify.log`、`logs/jit_compile_probe_visfix2.log`、`logs/gxx_all.log`、`logs/host_write_ext_check.log`、`logs/fork_diff_and_old_checks.log`。
- NPU_RUN=NO；未停服；未改生产/旧窗口/生产 `~/.dj`。
