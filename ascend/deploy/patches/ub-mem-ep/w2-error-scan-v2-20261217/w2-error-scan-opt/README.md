# w2-error-scan-opt

W2 `ub_direct_error_scan` 优化候选：基于 `DeepEP-direct-visfix2` 隔离副本，新增 `ub_direct_error_scan_v2`（MTE2 chunk 载入 UB + SIMT 归约），保留旧标量 kernel 与 6 参数 ABI；Python 环境开关 `UB950_EP_ERROR_SCAN_V2` 默认关闭。仅 host 检查与 CPU 语义自检，未运行 NPU。

## 复现
```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-opt
python3 selftest/selftest_w2.py
```

判定：`W2_ERROR_SCAN_SELFTEST verdict=PASS checks=25 failed=0 NPU_RUN=NO`。详见 `REPORT.md`。