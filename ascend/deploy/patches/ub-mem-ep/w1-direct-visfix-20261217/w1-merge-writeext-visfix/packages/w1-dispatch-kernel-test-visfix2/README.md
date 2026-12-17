# w1-dispatch-kernel-test（visfix 副本）

W1 direct dispatch 侧 kernel（`ub_tn_direct_dispatch_sender`、`ub_tn_direct_dispatch_expand`、`ub_direct_back_meta`）的设备级测试/parity 扩展；独立 task 包，不覆盖 `w1-device-parity-harness`。

visfix 副本（2026-12-17）：默认 fork 改为 `DeepEP-direct-visfix2`，pin 更新为 `ub_ep_tn.hpp=d7380ce8…`、`ub_ep_direct.hpp=b6f65946…`、`ub_scatter.hpp=e17a23d8…`（其余 py/layout/probe/T1/_C 不变）；`OUT_ROOT` 默认改为 `$ROOT/p2_w1_dispatch_kernel_test_visfix`。旧包 `w1-dispatch-kernel-test` 未改。

## 快速自检（无 NPU）

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-deploy-visfix-fork/packages/w1-dispatch-kernel-test-visfix2
python3 -m py_compile w1_dispatch_model.py w1_dispatch_cases.py selftest_w1_dispatch_kernels.py w1_dispatch_device_runner.py
bash -n run_w1_dispatch_device_window.sh
W1_STRICT_PINS=1 W1_SRC=<fork-or-snapshot> python3 selftest_w1_dispatch_kernels.py
python3 w1_dispatch_device_runner.py --check-only
```

当前结果：`W1_DISPATCH_HOST_SELFTEST verdict=PASS checks=81`；`W1_DISPATCH_DEVICE_CHECK_ONLY cases=49 ... verdict=PASS`。

## 设备窗口（需授权）

```bash
PREFLIGHT_ONLY=1 WIN_ID=w1dispatch-pre-$(date +%Y%m%d-%H%M%S) bash run_w1_dispatch_device_window.sh
RUN_WINDOW=1 WIN_ID=w1dispatch-$(date +%Y%m%d-%H%M%S) W1_ARGS="--full" bash run_w1_dispatch_device_window.sh
```

接口、输入、期望、阴性例与 host selftest 全表见 `REPORT.md`（表 1–表 5）。设备 runner 未在本单元执行，实际通过需在授权窗口回收 `device_runner.out`。
