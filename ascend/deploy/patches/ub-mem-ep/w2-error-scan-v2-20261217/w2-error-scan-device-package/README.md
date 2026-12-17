# w2-error-scan-device-package

`ub_direct_error_scan_v2` 设备 parity/基准窗口包（基于 `w2-error-scan-opt` patch 与 `DeepEP-direct-visfix2` 基线）；只交付脚本与 host 自检，**不运行 NPU**。

## 关键入口

- 隔离构建（NPU host）：`bash build_w2_error_scan_isolated.sh`（新 fork + patch + 校验 pin + 重建 `_C.so` + `w2_error_scan_isolated_pins.json`）
- 主设备窗：`run_w2_error_scan_device_window.sh`（先 `PREFLIGHT_ONLY=1`；正式窗停 ub950-api.service，trap 恢复；`MODEL_BENCH=1` 默认同时跑模型级 bench）
- 设备 runner：`w2_error_scan_device_runner.py --env 0|1`（首次 `_C`/prewarm 前调用 `init_npu_context()`：`torch.npu.set_device(0)`；打印 `W2_ERROR_SCAN_CONTEXT_INIT ... ok=1`；缺失/失配由窗口脚本 `ARM_CONTEXT_INIT_MISSING` 拦下）
- 比较器：`compare_w2_error_scan_parity.py --root <WIN_OUT>`；模型分析/比较：`analyze_w2_error_scan_model_trace.py`、`compare_w2_error_scan_model_bench.py`
- host 自检：`python3 selftest_w2_error_scan_package.py`（或 `selftest.out`，当前 162/162 PASS）
- 首轮失败证据（保留）：`failure-evidence-w2errscan-20261217-1955/`（E0/E1 prewarm ACL context 失败日志与窗口日志）
- 后续 ABBA：`PREREG_GATE5_ABBA.md` + `npu_w2_error_scan_abba_n32_prereg.sh` + `w2_error_scan_abba_decider.py`

## 设备窗口命令（待 Lead 授权执行）

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/p2-w2-error-scan/pkg
# 1) 上传本目录内容到 $STAGE，然后隔离构建
ssh -p 6020 root@123.207.203.54 "cd $STAGE && bash build_w2_error_scan_isolated.sh"
# 2) 只读预检（持 window.lock；不停服）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json PREFLIGHT_ONLY=1 WIN_ID=w2errscan-pre-\$(date +%Y%m%d-%H%M%S) bash run_w2_error_scan_device_window.sh"
# 3) 正式独占窗（停服/E0/E1/compare/模型级 A,B/restore）
ssh -p 6020 root@123.207.203.54 "cd $STAGE && PINS_FILE=$ROOT/p2-w2-error-scan/build/w2_error_scan_isolated_pins.json WIN_ID=w2errscan-\$(date +%Y%m%d-%H%M%S) bash run_w2_error_scan_device_window.sh"
```

## host 自检

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-device-package
python3 selftest_w2_error_scan_package.py | tee selftest.out
```

判定行模板与完整门见 `REPORT.md`；脚本/unittest 证据见 `selftest.out`。
