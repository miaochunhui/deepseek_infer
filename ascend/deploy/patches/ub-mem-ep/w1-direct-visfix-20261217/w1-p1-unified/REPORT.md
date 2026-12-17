# REPORT：w1-p1-unified（W1 P1 统一隔离包）

- 席位：agent-226（scheduled worker for root `w1-unify-p1-package`）。
- 边界：只写 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-p1-unified/`；未改共享 fork/生产 `_C.so`/site-packages；未运行 NPU。远端仅用 `/tmp/w1-p1-unified` 做 host-only 构建/编译，已删除。
- 判定行：`W1_P1_UNIFIED verdict=BUILD_PASS+ABI_CONSISTENT+P0_BUFFER_COVERAGE_CLOSED; PY_COMPILE=PASS; HOST_GXX=PASS(9/9); BISHENG=PASS(10/10); C_SO_BUILD=PASS(sha=42ced9c0...); MODULE_IMPORT=PASS(10 names); OLD_PATH_TRACE_IDENTICAL=YES; HOST_CHECKS=PASS(86/86); ABI_CHECK=PASS(0 fail); TWIN_NEED_COVERAGE=PASS(20/20); HOST_SIM=EXISTING_RC0_WITH_FINDINGS; NPU_RUN=NO; SHARED_FORK_TOUCHED=NO; PROD_C_SO_TOUCHED=NO; FLAG=UB950_EP_COMBINE_DIRECT(default off, T=1 deferred)`
- 基座 pin：`ub_ep.py=1cfafbd9...`、`ub_ep_tn.hpp=98fc93ee...`、`ub_ep_t1.hpp=0d357933...`、`ub_ep_probe.hpp=2d13fda7...`。旧 kernel 头与 T=1 路径未改。

## 1. 交付物

| 产物 | 路径 | 说明 |
|---|---|---|
| 统一补丁 | `PATCH/w1-p1-unified.patch` | 相对基座 fork 的 unified diff：改 `csrc/ub_ep_probe.hpp`、`deep_ep/buffers/ub_ep.py`，新增 `ub_ep_direct.hpp`、`ub_ep_direct_layout.hpp`；`patch -p1` dry-run/apply 均 4/4 字节一致 |
| 3 行 bisheng 修复 | `PATCH/bisheng_3line_fix.patch` | 已合入统一 `ub_ep_direct.hpp`（3 处 `slot_stride(H)` → `H*2+kMetaBytes`） |
| 单一 ABI 契约表 | `ABI_CONTRACT.json` + `ABI_CONTRACT.md` | JSON 为唯一真源；MD 由 `scripts/render_abi_contract.py` 生成；覆盖 dispatch ext / recv_meta(back_meta) / combine_direct / relay_reduce / combine_final_direct / error_scan |
| ABI 校验器 | `scripts/check_abi_contract.py` | 同时校验 kernel 签名、pybind 参数名/默认值、Python 调用方法/实参个数与缓冲 dtype；`checks_failed=0` |
| 统一原型树 | `prototype/` | 已应用全部修复，可直接用于隔离构建；`baseline/` 为只读基座副本 |
| 隔离构建/编译脚本 | `scripts/build_C_isolated.sh`、`scripts/jit_compile_probe.sh`、`scripts/import_check.py` | 复用 w1-p1-bind-build；拒绝共享 fork/site-packages 路径 |
| Host 检查 | `host_checks/` | Python 静态/桩运行时（86 项）、kernel layout/g++（9 单元）、twin_need 覆盖参考测试（20 项）、fp32 结合序分类器 |
| 现有 host-sim 副本 | `host_sim/` + `host_sim/results/` | 在原脚本只读输入（snapshots/DESIGN）上运行，输出落统一包内；`logs/host_sim_run.log` |
| 日志 | `logs/` | py_compile、ABI、host checks、kernel g++、bisheng、build、import、patch apply、prod untouched、host_sim、fp32 分析 |
| fp32 结合序记录 | `results/fp32_assoc_analysis.md` | 区分可接受结合序差异与真实错误；未放宽 ≤1 ULP 门 |

## 2. 统一 ABI 与两侧修复

### 表 1：统一后 active TN 接口（详表见 `ABI_CONTRACT.md`）

| 接口 | kernel / pybind / Python 调用 | 统一结论 |
|---|---|---|
| dispatch ext | `ub_tn_direct_dispatch_sender`(13 参) / `ub_tn_direct_dispatch_expand`(13 参) | 旧 `ub_tn_dispatch_prep` 保持 18 参；旧 prep 后分别调用新 ext kernel，不再向旧 prep 追加伪参数 |
| recv_meta_direct | `ub_direct_back_meta`(10 参) | 删除不存在的 `ub_tn_recv_meta_direct`；统一为「旧 `ub_tn_recv_meta` 后调用 back_meta」；`_DIRECT_TN_KERNELS` 同步为 7 个真实符号 |
| combine_direct | `ub_tn_combine_direct`(19 参) | Python 补齐 `C/m_rows/my_brank/S/bad_route/epoch_ptr/num_blocks` 顺序对齐 kernel |
| relay_reduce | `ub_tn_relay_reduce`(16 参) | `relay_err`、`recv_idx`、`E/E_r/origin_board` 加入两侧；grid=T；不再误传 `status_row/bad_combine/stride` |
| combine_final_direct | `ub_tn_combine_final_direct`(13 参) | 按 kernel 契约传 13 参；`num_blocks=T*(H//128)`（旧 Python 默认 56 会丢 tile） |
| error_scan | `ub_direct_error_scan`(4 参) | final 后同流调用，把 `token_err/relay_err` 汇总进 `bad_combine` |
| T=1 direct | `ub_t1_direct_dispatch_ext` / `ub_t1_direct_twin_need` | 绑定保留为 reserved；Python guard 仍返回 `t1_deferred`，T=1 走旧路径 |

### 表 2：P0 缓冲/覆盖问题关闭

| 问题 | 修复 | 验证 |
|---|---|---|
| `kind_back` 类型错配 | Python 改为 `int32[m_recv]`，与 back_meta `asc_stcg int32` 和 combine_direct `rd32` 一致 | ABI 缓冲正则检查 + host_checks `direct_meta_buffers` |
| `bad_route` 越界 | 分配 `int32[m_recv]`（896），覆盖 combine_direct 的 `wr8(bad_route+r)` 写范围 | host_checks `direct_token_bad_buffers`（shape/dtype） |
| `relay_err` 未分配 | 新增 `int32[T]`，传入 relay_reduce 与 error_scan | ABI 检查 + host_checks `final/error_scan` 参数断言 |
| `twin_need` 覆盖缺口 | `ub_tn_relay_reduce_kernel` 新增强制扫描：由 `recv_idx/E/E_r/S/origin_board` 独立计算 expected_remote 并与 `twin_need` 比对；need=1 要求当前 epoch 合法 kind=2 槽；need=0 禁止当前 epoch kind=2 槽（stale seq 忽略）；不一致/缺槽/意外槽写 status=0 + `relay_err=1` → `bad_combine` | `TWIN_NEED_COVERAGE_CHECK PASS 20/20`；host-sim 原缺口用例 `neg:twin_need_coverage_unexpected_slot` 的旧模型 FAIL 保留为旧 P1 证据，统一 kernel 由参考测试覆盖 |
| bisheng 3 行修复 | `slot_stride(H)` 3 处改为 `H*2+kMetaBytes` | `JIT_PROBE` 10/10 `bisheng_rc=0 ld_rc=0`（含旧 TN final 控制组与新 relay_reduce size 42656） |
| 默认关 / 旧路径不变 | `UB950_EP_COMBINE_DIRECT` 默认 False；T=1 `t1_deferred`；旧方法 byte-identical + 旧调用 trace 一致 | `HOST_CHECKS PASS 86/86`（含 env unset/0/fallback trace identical、AST audit 17 个重型方法逐字一致） |

## 3. 构建与验证证据

| 检查 | 命令/日志 | 判定行 |
|---|---|---|
| Python 编译 | `python3 -m py_compile ...` → `logs/py_compile.log` | `PY_COMPILE verdict=PASS rc=0` |
| ABI 契约 | `python3 scripts/check_abi_contract.py` → `logs/abi_contract_check.log` | `ABI_CONTRACT_CHECK verdict=PASS checks_failed=0` |
| Python host checks | `python3 host_checks/host_checks.py` → `logs/host_checks.log` | `HOST_CHECKS verdict=PASS total=86 failed=0` |
| twin_need 覆盖参考 | `python3 host_checks/check_twin_need_coverage.py` → `logs/twin_need_coverage_check.log` | `TWIN_NEED_COVERAGE_CHECK verdict=PASS total=20 failed=0` |
| kernel host g++/layout | `python3 host_checks/run_host_checks.py` → `logs/kernel_host_checks.log` | `KERNEL_HOST_CHECKS_PASS units=9` + verdict line（layout/hash/default-off/fix/coverage anchors） |
| 隔离构建 `_C.so` | `scripts/build_C_isolated.sh prototype out`（远端 host-only）→ `logs/build_C_isolated.log` | `W1_UNIFIED_BUILD verdict=PASS rc=0`；`_C.so sha256=42ced9c0dd76a237a22230b3f6da85ff08c7f43858fc2a433a91630838f71b88`；10 个新 pybind 字符串/符号 |
| Bisheng kernel 编译 | `scripts/jit_compile_probe.sh prototype jit-probe` → `logs/jit_compile_probe.log` | `W1_UNIFIED_JIT_COMPILE verdict=PASS units=10/10`；全部 `.ascend.meta.<kernel>` 唯一 |
| 模块导入 | `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python scripts/import_check.py _C.so` → `logs/module_import_check.log` | `W1_UNIFIED_MODULE_IMPORT verdict=PASS` |
| 统一补丁 apply | `patch -p1 --dry-run/apply` → `logs/patch_apply_test.log` | `PATCH_APPLY verdict=PASS dry_run=OK apply=OK byte_match=4/4` |
| 现有 host-sim | `cd host_sim && python3 run_w1_host_sim.py` → `logs/host_sim_run.log` | rc=0；clean 211/211、replay 7/7、neg 48/49（旧 P1 twin_need 缺口）、layout 43/43、assoc findings 2 |
| fp32 结合序 | `python3 host_checks/analyze_fp32_assoc.py` → `logs/fp32_assoc_analysis.log` + `results/fp32_assoc_analysis.md` | `FP32_ASSOC_ANALYSIS verdict=CLASSIFIED rows=2 acceptable=2 real_errors=0 gate_relaxed=NO` |
| 生产未触碰 | `logs/prod_untouched.log` | 共享 fork `_C.so=3faa3ec1...`、site-packages `8f8b6db4...`、DeepInfer `3f729146...`、共享 probe/ub_ep.py pin 不变；远端 scratch 已删除 |

## 4. 未运行 / 剩余风险

1. **未运行 NPU**：本包只完成 host-only 构建、Bisheng 编译、模块导入与 host 仿真；真实设备上 MTE3 直写、flag/epoch 可见性、HCCL `[T+1,H] fp32` 状态行位型往返、graph capture/replay 与性能回收（≥9 ms/step）均未验证。
2. **twin_need 覆盖扫描新增了 `recv_idx` 读取与标量比较**：host 参考测试与 Bisheng 编译通过，但仍需 device negative/stale poison 用例确认与真实 epoch/flag 时序兼容。
3. **fp32 结合序差异未放宽门**：宽动态/抵消探针严格 ≤1 ULP 不成立；设备 parity 需按 `results/fp32_assoc_analysis.md` 的口径决策（重复运行逐位稳定 + 错误计数 + 数值界/保留旧顺序），不得静默放宽。
4. **`bad_wait` 仍为占位**：等待超时当前通过 `relay_err` → `error_scan` → `bad_combine` fail-loud，`_bad_wait` 恒 0；若需区分 wait 错误需另立 ABI。
5. **T=1 direct / P2-P4 性能阶段**仍后置；`UB950_EP_COMBINE_DIRECT` 默认关，8 rank 开关一致性仍需外部 preflight 强制。
