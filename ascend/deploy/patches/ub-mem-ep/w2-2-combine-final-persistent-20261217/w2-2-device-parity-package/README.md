# w2-2-device-parity-package

W2-2 combine_final persistent（token 元数据预载 / token-persistent）的设备 parity 与微基准窗口包；只交付脚本与 host 自检，**不运行 NPU**。

## 关键入口

- 设备窗口：`run_w22_device_parity_window.sh`（先 `PREFLIGHT_ONLY=1`，正式窗停 ub950-api.service，trap 恢复）
- 隔离构建（NPU host）：`build_w22_isolated.sh`（新 fork + 补丁 + 重建 `_C.so` + pins JSON）
- 设备 runner：`w22_device_runner.py --env 0|1`
- 比较器：`compare_w22_parity.py --root <OUT>`
- host 自检：`python3 selftest_w22_package.py`
- 设备通过后 ABBA 模板：`npu_w22_gate5_abba_n32_prereg.sh` + `gate5_abba_decider.py` + `PREREG_GATE5_ABBA.md`

详细 pin、构建/窗口命令、门槛与判定行见 `REPORT.md`。
