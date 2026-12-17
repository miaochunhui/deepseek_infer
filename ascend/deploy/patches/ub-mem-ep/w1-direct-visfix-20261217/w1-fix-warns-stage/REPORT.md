# REPORT：w1-fix-warns-stage（关闭剩余 WARN + 隔离 DeepEP-direct fork）

- 席位：agent-228（scheduled worker for root `w1-fix-warns-stage`）。
- 边界：本地只写本 task 目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-fix-warns-stage/`；远端只写新建的 `$ROOT/p2-w1-direct/`（含新 fork `forks/DeepEP-direct`、scripts/logs/build-out/jit-probe）；未覆盖旧 p1b fork、生产 site-packages、DeepInfer；未运行 NPU（未起设备 kernel、未停服务、未跑 parity 窗口），只做 host g++/Bisheng 编译、`_C.so` 构建与模块 import。
- 判定行：`W1_FIX_WARNS_STAGE verdict=WARN_CLOSED_HOST_LEVEL+NEW_FORK_DEPLOYED; BAD_ROUTE=int32_WRITE+ERROR_SCAN_CONSUMED; EXT_OFF=10272_SINGLE_PIN; HOST_CHECKS=PASS(86/86); KERNEL_HOST_CHECKS=PASS(9/9); ABI_CHECK=PASS(0_fail); PY_COMPILE=PASS; BISHENG=PASS(10/10); C_SO_BUILD=PASS(rc=0,sha=df3b8490...); MODULE_IMPORT=PASS; PATCH_APPLY=PASS; OLD_PINS_UNCHANGED=YES; OLD_PATHS_TOUCHED=NO; NPU_RUN=NO; FLAG=UB950_EP_COMBINE_DIRECT(default off, T=1 deferred)`
- 远端新 fork：`/home/mch/dev/bench-noub/perf-curve-20261215/p2-w1-direct/forks/DeepEP-direct`（从 `DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b` 复制 + w1-p1-unified.patch + w1-fix-warns.patch + 新 `deep_ep/_C.cpython-312-x86_64-linux-gnu.so` 普通文件，非 symlink）。
- 新 `_C.so` sha256：`df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201`（10,496,784 B）。

## 1. WARN 关闭明细（全部关闭，无未关闭 WARN）

表 1：独立测试报告 WARN 到修复与验证

| WARN | 修复 | 验证/判定 |
|---|---|---|
| bad_route 契约/Python 声明 `int32[m_recv]`，内核 `wr8(bad_route+r)` 按字节写，类型/写宽不一致 | `ub_tn_combine_direct_kernel` 改为 3 处 `wr32(bad_route + r*4, 0/1)`；Python 保持 `torch.int32[m_recv]`；ABI 契约更新 | ABI log：`bad_route_no_byte_writes` PASS、`bad_route_int32_writes` PASS；kernel g++/bisheng 通过 |
| bad_route 只写不读（错误通道未闭合，死信号） | `ub_direct_error_scan_kernel` 新增 `bad_route, m_recv` 参数并逐行 `rd32(bad_route + r*4)`，非零计入 `bad_combine`；pybind 与 Python 调用同步为 6 参 | ABI log：`bad_route_consumed_by_error_scan` PASS、`bad_route_python_consumed` PASS、`ub_direct_error_scan python call arity=6` PASS；host_checks `error_scan_args` PASS |
| ext_off pin：内核实际 `H*2+kExtOff=H*2+32=10272`，Python/契约 `10304` | Python 新增 `_DIRECT_EXT_REL_OFF=32 / _DIRECT_EXT_BYTES=64`，layout 与 guard 统一 `ext_off = H*2+_DIRECT_EXT_REL_OFF`；guard 改 32B 对齐；契约 `layout_pins.ext_off=10272, ext_bytes=64`；ABI_CONTRACT.md 重新生成 | ABI log：`ext_off_contract_matches_kernel`/`ext_bytes_contract_matches_kernel`/`ext_off_python_constants_match_kernel`/`ext_off_python_formula_single_source`/`ext_off_guard_32b_aligned`/`ext_off_pin_value` 全 PASS；host_checks `ext_offset_layout: (10272, 10336)` PASS |

未新增/未遗留 WARN。既有 `ub_direct_error_scan` 的 ABI 从 4 参升级为 6 参：`(token_err, relay_err, T, bad_combine, bad_route, m_recv)`；`ub_tn_combine_direct` 仍为 19 参（不变）。

## 2. fp32 结合序 parity 预注册判据

- 新增文档：`FP32_PARITY_PREREG.md`（本 task 目录）。
- 不放宽既有数值门：T=1 逐位相同；既有固定顺序/确定性夹具保持 `≤1 bf16 ULP`（逐位等价 = max_ulp=0）；既有严格探针 `constructed_cancellation`（ULP=16256）与 `wide_exponent_random`（max ULP=14912）维持 **FAIL（NOT RELAXED）**。
- 明确重复逐位稳定：每臂至少 2 次独立重复（A1-B1-B2-A2：old=A1/A2，new=B1/B2），同臂重复必须逐位一致（`repeat_max_ulp=0`，含字节级比较）；任一差异判 `REPEAT_UNSTABLE=FAIL`。
- 明确与旧臂最大 ULP 口径：bf16 sign-magnitude 位型映射单调整数键后逐元素 `abs(key_a-key_b)`，全量元素取 `max_ulp`，NaN/±Inf 特殊处理；`>1 ULP` 记 `NUMERIC_GATE_FAIL`，需 owner 另行审批才可谈新阈值；protocol 与 numeric 双门分开报告。

## 3. 构建、审计与 pin 证据

表 2：检查与日志路径

| 检查 | 结果 | 本地日志 |
|---|---|---|
| Python 编译 | `PY_COMPILE verdict=PASS rc=0` | `logs/py_compile.log` |
| ABI 契约审计（含本次 WARN 闭包检查） | `ABI_CONTRACT_CHECK verdict=PASS checks_failed=0` | `logs/abi_contract_check.log` |
| Python host checks | `HOST_CHECKS verdict=PASS total=86 failed=0` | `logs/host_checks.log` |
| Kernel layout/g++ host checks（9 单元） | `KERNEL_HOST_CHECKS_PASS units=9`；`OLD_HEADERS_SHA_PIN OK ub_ep_tn.hpp=98fc93ee ub_ep_t1.hpp=0d357933`；`BISHENG_3LINE_FIX_OK` | `logs/kernel_host_checks.log` |
| 隔离 `_C.so` 构建（远端 host-only） | `BUILD_RC=0`；`_C.so sha=df3b8490...` | `logs/build_C_isolated.log`、`logs/remote_build_C.log` |
| Bisheng JIT 编译探针 | `10/10 bisheng_rc=0 ld_rc=0`，各 kernel `.ascend.meta.<kernel>` 唯一 | `logs/jit_compile_probe.log` |
| 模块导入 | `IMPORT_RC=0`；`IMPORT_OK` 列出全部 direct/prewarm 绑定（11 个名字）；ABI 审计确认 `ub_direct_error_scan` 6 参 | `logs/module_import_check.log`、`logs/remote_install_jit_import.log` |
| 补丁应用 | 两个补丁 5+16+2 个 hunk/新文件全部应用；`PATCHED_OK` | `logs/remote_fork_create_patch.log` |

表 3：pin（本地 fixed prototype = 远端新 fork 源文件）

| 文件 | sha256 |
|---|---|
| `deep_ep/buffers/ub_ep.py` | `e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf` |
| `csrc/ub_ep_probe.hpp` | `847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b` |
| `deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp` | `708903a338f5400a5970a48592ddd78169166a3c94b322c8e40613595530a335` |
| `deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp` | `6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b` |
| `deep_ep/_C.cpython-312-x86_64-linux-gnu.so` | `df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201` |
| 旧 kernel pin `ub_ep_tn.hpp` | `98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5`（未改） |
| 旧 kernel pin `ub_ep_t1.hpp` | `0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766`（未改） |

表 4：旧路径未改证据（部署前后 sha 相同）

| 路径 | 部署前/后 sha256 | 结论 |
|---|---|---|
| 旧 p1b fork `_C.so` | `3faa3ec1ccc4dcb34fadbac2df3ba221728e2c57ac9e59e819b3098be7d4895b` | 未变 |
| 旧 p1b fork `ub_ep.py` | `1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63` | 未变 |
| 旧 p1b `ub_ep_tn.hpp`/`ub_ep_t1.hpp` | `98fc93ee...` / `0d357933...` | 未变 |
| 生产 site-packages `_C.so` | `8f8b6db49a466186df372b7f2b661214de7237b4ecdffb0c0cfb5a453e838b1c` | 未变 |
| DeepInfer `_C.so` | `3f72914613291ad2918293549b84a900f369071b62cb32b3fbcc91c1fb07c697` | 未变 |

快照日志：`logs/remote_pre_snapshot.log`、`logs/remote_post_pins.log`；新 fork 创建补丁日志：`logs/remote_fork_create_patch.log`。

## 4. 交付物与残余

- 交付：本目录 `prototype/`（fixed 源）、`ABI_CONTRACT.json/.md`（ext_off=10272；error_scan 6 参）、`PATCH/w1-p1-unified.patch` + `PATCH/w1-fix-warns.patch` + `PATCH/w1-p1-unified-fixpins.patch`、`scripts/check_abi_contract.py`（含 WARN 闭包检查）、`FP32_PARITY_PREREG.md`、`logs/`、`REPORT.md`。
- 残余（书面）：① **未运行 NPU/设备 parity**：本次仅 host 编译、Bisheng 编译、模块 import；设备上 bad_route→error_scan 读时序与 fp32 结合序仍需 parity 窗口验证。② **fp32 严格数值门仍为 NOT RELAXED**：既有 adversarial 探针继续 FAIL，详见 `FP32_PARITY_PREREG.md`；真实模型分布 parity 需按预注册执行。③ 统一包遗留 `bad_wait` 占位、T=1 direct deferred 未在本任务改变。④ 既有 `w1-p1-unified.patch` 未重写（保留原样）；本任务以 `w1-fix-warns.patch` 叠加，远端新 fork 已验证最终文件与 fixed prototype 逐文件 sha 相同。
