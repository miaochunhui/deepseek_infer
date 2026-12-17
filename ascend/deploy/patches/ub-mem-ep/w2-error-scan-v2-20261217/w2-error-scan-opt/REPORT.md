# w2-error-scan-opt — `ub_direct_error_scan` 优化候选

判定：`W2_ERROR_SCAN_SELFTEST verdict=PASS checks=25 failed=0 NPU_RUN=NO`（见 `selftest/selftest.out`）。

## 1. 实现

- 新增独立符号/内核 `ub_direct_error_scan_v2` / `ub_direct_error_scan_v2_kernel`，不修改旧 `ub_direct_error_scan_kernel`（逐字节保留为默认回退）。
- 新内核将 `token_err[T]`、`relay_err[T]`、`bad_route[m_recv]` 以 `kErrScanChunk=2048` 个 int32 为块，用 `asc_copy_gm2ub_align` (MTE2) 批量载入 UB，再由 128 线程 SIMT 内核 `direct_error_scan_count_simt` 每线程统计 stride 覆盖的非零元素并写入各自 `partial[tid]`；标量在 `PIPE_V->PIPE_S` 同步后累加 `partial`，避免逐元素 bypass-DCache 标量 GM 读。
- probe/launcher 新增 `compile_ub_direct_error_scan_v2`、`launch_ub_direct_error_scan_v2`、pybind `ub_direct_error_scan_v2`；prewarm 仅在环境开关开启时编译 v2。
- Python 环境开关 `UB950_EP_ERROR_SCAN_V2`（默认关闭）：开启走 `_C.ub_direct_error_scan_v2`，关闭保持旧 `_C.ub_direct_error_scan`，其余调用时序不变。
- 交付 patch：`PATCH/w2-error-scan-opt.patch`（3 文件：`ub_ep_direct.hpp`、`csrc/ub_ep_probe.hpp`、`deep_ep/buffers/ub_ep.py`）。

## 2. 语义保持

- 6 参数 ABI 与顺序与旧内核一致：`(token_err, relay_err, T, bad_combine, bad_route, m_recv)`；Python 绑定同名参数列表一致。
- 计数公式保持：`bad_combine += count(token_err!=0) + count(relay_err!=0) + count(bad_route!=0)`；非零判定按 int32 值 `!= 0`（负值也计数），每块只统计 `n` 个已载入元素，不把 UB 32B 对齐尾零误计入。
- 单调累加语义保持：仍为单 block、`GetBlockIdx()!=0` 直接返回；仅当 `add > 0` 时执行 `old=rd64(bad_combine); wr64(bad_combine, old+add)`；不引入设备 atomic，因此无多 block atomic 争用与顺序问题。
- DDR 可见性保持：所有 MTE2/V/S 同步后执行单次 `AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>()`，位于最终 `wr64` 之后；与原内核末尾屏障一致。
- 边界：`T<=0`、`m_recv<=0` 时循环跳过、`add==0` 不写 `bad_combine`；`T/m_recv` 非 128 或非 2048 整数倍时，SIMT 线程按 `i<n` 截断、尾部只统计有效元素；连续多次调用按 `old+add` 累计。

## 3. 资源、grid、ABI 与争用/边界分析

- ABI：Python `ub_direct_error_scan_v2` 6 参数（两处 launcher 均 `num_blocks=1`）。
- Grid：`num_blocks=1`，单 AIV block，单 writer 更新 `bad_combine`；不使用跨 block barrier/atomic。
- UB：`DirectErrorScanUB = 3 * 2048 * 4B + 128 * 4B = 25,088 B`，`static_assert <= kUbBudget (64 KiB)`；该内核编译单元独立，不与旧 kernel 同单元叠加 UB。
- 争用分析：`bad_combine` 每轮只有一个 block 做读改写，无跨 block 竞争；旧内核与 v2 不同时调用（env 二选一），保持 monotonic。选择单 block 而不做多 block atomic+分片，是为了避免 GM int64 atomic 竞争/原子语义依赖以及多 block 汇合屏障开销；代价是仍只占用 1 个 AIV block，收益来自批量 MTE2 传输与 SIMT 并行比较，不宣称多核加速。
- 边界与风险：每 chunk 的 `partial` 由单次 VF 写入、随后 `V->S` 同步再读，下一 chunk 复用同一 UB 缓冲区前已完成 V->S 等待且 MTE2 由标量顺序发射；总元素数大于 chunk 时循环多轮，开销 O(ceil(T/2048)+ceil(m_recv/2048)) 次同步，大 `T/m_recv` 时同步次数远少于旧路径逐元素标量读。

## 4. host 检查与证据

- 命令：`python3 selftest/selftest_w2.py`；判定行 `W2_ERROR_SCAN_SELFTEST verdict=PASS checks=25 failed=0 NPU_RUN=NO`。
- 静态检查覆盖：旧标量 kernel 对 pinned 基线未变；v2 ABI 6 参数顺序；单 block 守卫；3 次 MTE2 载入；SIMT 归约；`MTE2->V` 与 `V->S` 同步；`rd64/wr64` monotonic 写；末尾 DDR barrier；chunk 循环；UB `static_assert`；probe compile/launch/bind/prewarm 门控；Python 默认关闭与旧回退调用保留。
- Host 编译：`g++ -std=c++20 -fsyntax-only` 编译生成 JIT 单元 `selftest/build/gen_v2.cpp` 通过；`g++ -std=c++20 -O2 -Wall -Wextra` 编译 host CPU harness 通过；`py_compile` `ub_ep.py` 通过。
- 数值/负例 selftest：`selftest/host_kernel_harness.cpp` 在 host stub 上直接调用 `ub_direct_error_scan_v2_kernel`，覆盖 `T∈{0,1,7,127,128,129,2047,2048,2049,5000}` × `m_recv∈{0,1,17,2048,4099}` × 4 种（全零、全非零、负值/部分非零、伪随机）模式；另测 `bad_combine` 初值非零的连续 3 次 monotonic累加、负值计数、零计数不写；结果 `HOST_KERNEL_SELFTEST PASS cases_checked`。
- 说明：host stub 的 MTE2/VF/barrier 是 CPU 语义模型，只能证明 C++ 语法、ABI 与计数/累加语义；不能替代真实 Ascend C 设备编译与 NPU 执行。

## 5. 设备 parity / benchmark 窗口计划（本轮不运行 NPU）

1. 构建窗口：在 NPU host 上将本 patch 应用到隔离 `DeepEP-direct-visfix2`，按现有 JIT/`_C.so` 构建流程编译，先验证 `ub_direct_error_scan_v2` JIT 能编译通过（记录 bisheng/JIT 日志与 kernel hash）。
2. 正确性 parity（同进程、同输入种子，env 0/1 切换）：构造 `T`、`m_recv` 覆盖 0、1、127、128、129、2048、2049、5000 及大于 2048 的边界；覆盖全零、全非零、负值、仅 token_err、仅 relay_err、仅 bad_route、多种错误组合；检查每次调用后 `bad_combine` 与标量参考实现完全相等，并覆盖初值非零与连续多次调用，验证单调累加。
3. 负例 parity：`T=0`、`m_recv=0`、零错误时确认 `bad_combine` 不变化；`T/m_recv` 恰好为 chunk 边界与边界+1 时确认尾元素不重不漏。
4. 可见性检查：在 `_combine_final_direct_tn` 返回后由 host 读取 `bad_combine`（`bad_combine.item()`）确认与 kernel 内计数一致，验证 DDR barrier 后值可见。
5. 微基准窗口：固定输入与设备空载条件，A/B/A/B 交替运行 env=0（旧标量）与 env=1（v2），各至少 5 次重复，记录 kernel wall time/设备耗时分布与 `bad_combine` 结果；分别测代表性的小/中/大 `T` 与 `m_recv`，并对 v2 与旧实现结果逐次比对。
6. 判定门槛：所有 parity/负例 0 mismatch，设备编译 0 error，A/B 结果一致；性能仅在实测数据上报告，当前不预估具体加速倍数。若设备编译或 parity 失败，保持 `UB950_EP_ERROR_SCAN_V2` 默认关闭并回退旧路径。

## 6. 文件清单

- `PATCH/w2-error-scan-opt.patch`：3 文件统一 diff。
- `DeepEP-direct-visfix2/`：已应用候选的隔离副本；`DeepEP-direct-visfix2.pinned/`：visfix2 冻结基线。
- `selftest/selftest_w2.py`、`selftest/host_kernel_harness.cpp`、`selftest/selftest.out`、`selftest/build/`。
- `README.md`、`REPORT.md`、`MANIFEST.sha256`。