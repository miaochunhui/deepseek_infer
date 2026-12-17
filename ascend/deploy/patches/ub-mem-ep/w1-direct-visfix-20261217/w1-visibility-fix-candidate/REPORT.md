# REPORT：w1-visibility-fix-candidate（W1 direct metadata 可见性修复候选）

- 席位：scheduled worker `agent-242`；parent `lead`；root task `w1-visibility-fix-candidate`。
- 时间：2026-12-17 16:13–16:23 +08（Asia/Shanghai）。
- 边界：只写本 task 目录；未运行 NPU/未停服务/未 SSH 写共享 fork；远端 Bisheng 仅在临时目录编译并在 EXIT trap 清理。未改生产/共享 fork/缓存。
- 判定行：`W1_VISIBILITY_FIX_CANDIDATE verdict=PATCH_READY_NOT_DEVICE_RUN; GXX=PASS(12/12); BISHENG=PASS(16/16); HOST_SELFTEST=PASS(5/5); STATIC_SELFTEST=PASS(25/25); PATCH_APPLY=PASS; NPU_RUN=NO; SHARED_FORK_TOUCHED=NO`

## 1. 结论

静态审计排名第一的候选（direct metadata 跨引擎可见性）已实现为隔离候选 patch：

1. `ub_tn_recv_meta_kernel` 在 MTE3 写出 `meta_out` 并完成 `MTE3→S` 等待后，新增 `AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>()`，发布 `perm/order_back/valid_back`；
2. `ub_direct_back_meta_simt` 不再用 SIMT `asc_ldcg` 直接读 GM 上的 `valid_back/order_back/perm` 与 `recv_pad` extension，而是由 `ub_direct_back_meta_kernel` 先用 MTE2 将 `perm/order_back/valid_back` 和每行 extension 前 32 B（覆盖 rid/kind/need）搬入 UB，SIMT 只读 UB；`valid_back` 改为逐字节读取，不再假设 4 B 打包字读取；
3. 检查 `ub_signal_auto`：当前 fork 的 `ub_signal_auto_kernel` 确实缺少 `DDR` barrier 且先写 epoch 后写 flags；已提供独立可选 patch，与 `w1-graph-replay-fix-candidate` 的 `patched/ub_scatter.hpp`（sha `e17a23d8…`）逐字节一致，不改 ABI。

核心 patch（必需）**不包含** `ub_signal_auto`，以免与 graph replay 修复重复/冲突；staging 时可按需叠加第二个 patch。未运行 NPU，不宣称设备验证通过。

## 2. 源码变更与选择理由

### 2.1 `ub_tn_recv_meta` 末尾 barrier
文件：`prototype/deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp`（patch hunk 1）

在 `ub_tn_recv_meta_kernel` 的 `asc_copy_ub2gm_align(meta_out, ...)` 与 `MTE3→S` 同步之后添加：
```cpp
AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
```
该 kernel 的 MTE3 写出后原本只有 pipe 同步，没有跨引擎 DDR 发布屏障；下游 `ub_direct_back_meta` 紧随其后读取刚写入的 `meta_pack`。加屏障与同文件 `ub_tn_dispatch_prep_kernel`（`ub_ep_tn.hpp:176`）的发布模式一致。ABI 与输出布局未变；旧 T>1 非 direct 路径也会经过该 kernel，只多一次同步，语义不变。

### 2.2 `ub_direct_back_meta_kernel`：MTE2→UB（最小可验证方案）
文件：`prototype/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp`

- 新增 `DirectBackMetaUB`：`perm[896]` int64 + `order_back[896]` int64 + `valid_back[896]` uint8（32B 对齐）+ `ext[896 * 32]` uint8；`sizeof=43,904 B <= kUbBudget(64 KiB)`，并加 `static_assert` 防止超预算。
- kernel 入口先用 `asc_copy_gm2ub_align` 搬 4 段：
  1. `perm`：`align32(m_recv*8)` 字节；
  2. `order_back`：`align32(m_recv*8)` 字节；
  3. `valid_back`：`((m_recv+31)/32)*32` 字节（Python 侧 `vb_pad` 分配，满足 32B 写入粒度）；
  4. `recv_pad` extension：`burst_num=m_recv`、`burst_len=32`、`src_stride=M*2`、`dst_stride=32`，源地址 `recv_pad + H*2 + kExtOff`。
- 之后 `PIPE_MTE2→PIPE_V` 同步，再调用 SIMT；SIMT 内只读 UB：`ub->valid_back[j]` 逐字节、`ub->order_back[j]`、`ub->perm[pos]`、`ub->ext[r*32 + kExtRidOff/kExtKindOff]`。
- SIMT 对 `rid_back/kind_back` 的 `asc_stcg` 写出、`asc_threadfence()` 与 kernel 末尾 `V→S` 等待 + `DataSyncBarrier<DDR>` 保持不变。
- **为何选 MTE2→UB 而非在 SIMT 内改用 bypass-DCache**：`ReadGmBypassDCache` 是 scalar API（`__aicore__`），在 `__simt_vf__` 内直接调用存在地址空间/编译与微架构语义风险；MTE2→UB 是现有 `ub_tn_recv_meta`/`ub_tn_dispatch_meta` 已验证的读法，且 host 可对 ABI/offset/oracle 做可执行自检。UB 增量在 64 KiB 预算内。
- 额外开销（未测）：无论 valid 与否均搬运 extension 前 32 B（896 行时约 28 KiB）；未做设备性能测量。

### 2.3 `ub_signal_auto` 检查
文件：`prototype/deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp`

- 当前 pin（`81ff25b2…`）的 `ub_signal_auto_kernel` 顺序为：读 epoch → 写 `epoch_ptr` → 写各 peer `flag`，末尾无 barrier。
- 独立 patch `PATCH/w1-signal-auto-barrier.patch`：先写全部 flags，`DataSyncBarrier<DDR>`，再写 `epoch_ptr`，再 `DataSyncBarrier<DDR>`。该结果与 `w1-graph-replay-fix-candidate/patched/ub_scatter.hpp` sha `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0` 完全一致；ABI（参数列表）未变。
- 若 graph replay 候选已在 staging 中应用，则无需重复应用此 patch（两处修改相同）。

## 3. 编译与静态检查证据

全部 pin/日志位于本 task 目录，未改共享 fork。

| 检查 | 判定 | 证据 |
|---|---|---|
| g++（12 个 units：9 direct + 2 TN + signal_auto） | `GXX_ALL_SYNTAX verdict=PASS units=12/12` | `logs/gxx_all.log`、`logs/gxx_*.log` |
| Bisheng host-only（16 units：5 TN + 9 direct + signal_auto + wait_auto） | `W1_VISIBILITY_JIT_COMPILE verdict=PASS units=16/16`，全部 `bisheng_rc=0 ld_rc=0`，`.ascend.meta.*` 存在 | `logs/jit_compile_probe.log`（远端临时目录编译，退出即清理；BISHENG=/home/mch/dev/cann-x86/bin/bisheng） |
| C++ host selftest（直接调用 patched kernel；5 个几何/边界 case） | `BACK_META_HOST_SELFTEST cases=5 failed=0` | `selftest/test_back_meta.cpp`、`logs/host_selftest.log` |
| 静态 selftest（barrier 位置、SIMT 无 `asc_ldcg`、MTE2 4 段、ABI 未变、旧文件 pin、signal_auto 顺序） | `W1_VISIBILITY_STATIC_SELFTEST verdict=PASS checks=25 failed=0` | `selftest/selftest_static.py`、`logs/static_selftest.log` |
| patch 应用（dry-run + 实际应用于 baseline 副本，再比对 sha） | 两类 patch 均 clean apply；应用后 `ub_ep_tn.hpp=d7380ce8…`、`ub_ep_direct.hpp=b6f65946…`、`ub_scatter.hpp=e17a23d8…`，与 `prototype/` 一致 | `logs/patch_apply_test.log` |

Host selftest 覆盖：
- `small_4`（m_recv=4, n=8, H=128, M=256）、`typical_144_H5120`（T=4 典型 m_recv=144）、`full_896_H5120`（T=32 上限 m_recv=896, n=192）、`mid_160_H5120`（m_recv=160）、`small_32_H256`。
- 每例与独立 oracle 逐 j 比对 `rid_back/kind_back`；输入包含 invalid `valid_back=0/2`、负/越界 `order_back`/`perm`、malformed `erid`/`ekind`（0/3/负数/`>=n`）、valid extension（1/2）；同时断言 SIMT `asc_ldcg` 调用次数为 0、DDR barrier 次数为 1、MTE2 调用为 4 段且 strided burst 数等于 `m_recv`。
- 首轮静态 selftest 因 checker 自身把 `@@` 子串计数当作 hunk 数（应为 2 而非 1）报 1 项 FAIL；已改为统计以 `@@` 开头的 hunk header 行并复跑 25/25 PASS。此为工具缺陷，不涉及被检源码改动。

**未执行/未声明的验证**：未运行 NPU，未实测 barrier 可见性、MTE2 与 SIMT 的真实时序、性能与 `bad_combine` 是否下降。以上只证明源码补丁可编译、host 语义等价、ABI/旧路径未变。

## 4. 影响的 fork pin 与重建要求

### 4.1 文件 sha（baseline → 候选）
| 文件 | 当前 fork（1515/ABBA 身份） | 本候选 | 备注 |
|---|---|---|---|
| `ub_ep_tn.hpp` | `98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5` | `d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929` | 核心 patch 01 |
| `ub_ep_direct.hpp` | `708903a338f5400a5970a48592ddd78169166a3c94b322c8e40613595530a335` | `b6f6594643f9a12354a80bad239d4f467066b2eae3d98deaeb7017839ae25ca8` | 核心 patch 01 |
| `ub_scatter.hpp` | `81ff25b260f794a2b6126fc28f438f0695b55f7b9ee5ecbaa617a4c032ecd691` | `e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0` | 可选 patch 02，对齐 graph replay 候选 |
| `ub_ep.py` | `e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf` | 不变 | 无 Python/ABI 改动 |
| `ub_ep_t1.hpp` | `0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766` | 不变 | 旧 T=1 路径未改 |
| `ub_ep_direct_layout.hpp` | `6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b` | 不变 | 布局/UB 常量未改 |
| `ub_ep_probe.hpp` | `847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b` | 不变 | pybind 参数/启动器签名未改 |
| `_C*.so` | `df3b849022a36d0139e6e26d26147a0f855f9eb9b3ebb5ffc19bbe23da878201` | 可保持 | 仅 JIT kernel header 改动，ABI/绑定无变化 |

### 4.2 需要更新的 pin 位置
staging 新 fork 时必须更新下列文件里的旧 sha（不要把候选 header 塞进仍 pin 旧值的窗直接跑）：
- `w1-model-smoke-harness/npu_w1_model_smoke.sh`：`EXPECT_FORK_B_TN`、`EXPECT_FORK_B_DIRECT`、可选 `EXPECT_FORK_B_SCATTER`；以及同目录 `REPORT.md` pin 表。
- `w1-direct-abba-gate5/npu_w1_direct_abba_n32.sh`（`EXPECT_FORK_B_TN/DIRECT/SCATTER`）、`REPORT.md`、`README.md`；`w1-integration-gate-fixes/isolated/abba/` 下同名副本及 `w1_integration` 的 `isolated/parity_docs/` 文档。
- `w1-integration-gate-fixes/scripts/w1_direct_symmetry_preflight.py`（及其 `PATCH/03b` 副本）里的 `direct_hpp_sha256`；若 preflight 要覆盖 TN/SCATTER，同样加字段同步。
- `w1-device-parity-harness/w1_direct_parity_cases.py` 的 `PIN_NEW`（`tn/direct`，若加 02 则 scatter）与 `run_w1_direct_parity_window.sh` 的 `NEW_TN`/`NEW_DIRECT`。
- `w1-dispatch-kernel-test/selftest_w1_dispatch_kernels.py` 与 `run_w1_dispatch_device_window.sh` 的 `NEW_DIRECT`/`NEW_TN`；以及 `w1-badcombine-static-audit/REPORT.md` 仅作为历史审计 pin 不应改写（应在新证据中注明旧 pin 已过期）。

### 4.3 重建与缓存
- **只需部署 header 到新隔离 fork**（复制 `prototype/` 或精确覆盖上述 2–3 个 header），不需要改 Python/绑定。若组织要求 fork 产物单 hash 同步重建 `_C.so`，可按 `w1-fix-warns-stage/scripts/build_C_isolated.sh` 隔离重建，并把新 `_C` sha 同步更新到所有 pin；不重建时保持 `df3b8490…`。
- **JIT cache**：DeepJIT 对 `#include <deep_ep/...>` 递归 hash，header 改动会自动使所有包含它的 kernel key 变化：
  - `ub_ep_tn.hpp` 改动 → `ub_tn_dispatch_prep/dispatch_meta/recv_meta/combine_prep/combine_final`（5 个 TN kernel）重新编译；
  - `ub_ep_direct.hpp` 改动 → 9 个 direct kernel 重新编译；
  - 若应用 02，`ub_scatter.hpp` → `ub_signal_auto` 与 `ub_wait_auto` 重新编译。
  因此 warm seed/JIT cache 中这些旧条目不可视为新候选的有效缓存；窗口须用独立 fresh `EP_JIT_CACHE_DIR`，旧 fork/旧 cache 保持不动以便回滚对照。
- 不修改共享生产 fork；建议新建候选 fork 目录（例如 `.../forks/DeepEP-visibility-candidate`）做 staging，避免覆盖 1515/ABBA 使用的 `DeepEP-direct`。

## 5. 回退说明

- 候选只包含 3 个 header 变更，无 ABI、布局、Python、_C 绑定变化；回退无需数据迁移。
- 核心回退：`patch -R -p1 < PATCH/w1-visibility-fix.patch`（在 fork 根目录），或从 `baseline_headers/` 恢复 `ub_ep_tn.hpp`、`ub_ep_direct.hpp`。可选 02 同理：`patch -R -p1 < PATCH/w1-signal-auto-barrier.patch`，或恢复 `ub_scatter.hpp`。
- staging 若新建候选 fork，回退只需继续使用旧 fork（旧 `_C.so`/`ub_ep.py` 等 pin 未改）；若已切换，恢复旧 fork 路径并沿用旧 JIT cache 即可。
- 回退后旧路径/T=1 行为与当前版本一致；核心 patch 回退后 `ub_ep_direct.hpp` 回到 `708903a3…`，`ub_ep_tn.hpp` 回到 `98fc93ee…`。

## 6. 设备侧未验证项与建议门

以下仅列为后续独占窗口检查，不属于本候选已证明范围：
1. 在设备上确认新 `DDR` barrier + MTE2 staging 是否消除/降低真实模型 N=4/N=32 的 `bad_combine` 三通道（`token_err/relay_err/bad_route`）计数；当前无设备证据。
2. 验证 `ub_direct_back_meta` MTE2 32B extension prefix 读取与 `H/M/row_bytes` 实际几何一致（几何 guard 要求 `M=row_len(H)`、`H%128==0`；host 已覆盖 H=128/256/5120）。
3. 验证性能开销（每次 `m_recv` 行 32 B strided MTE2 + 43,904 B UB 是否影响时延/占用）；未测。
4. 应用 02 时验证 graph capture/replay 下 signal_auto flags→epoch 顺序与两次 barrier 的设备可见性；该语义来自 `w1-graph-replay-fix-candidate`，本候选只做了源码编译与静态检查。
5. 真实设备前先按 4.2 更新所有 pin，使用候选 fork + fresh JIT cache；不放宽现有 parity/ULP/`bad_combine==0` 门。

## 7. 交付物清单

- 报告：本文件 `REPORT.md`
- 核心 patch：`PATCH/w1-visibility-fix.patch`（sha256 `c1fabaabffd673ec97792ed7596f76c0261d4a154a5a78069953788eccbde93f`）
- 可选 signal_auto patch：`PATCH/w1-signal-auto-barrier.patch`（sha256 `9362d2dd9c281ce565f4e6a841c740d9111af72b1f9fc5ccca11f1ed4da86235`）
- 合并三文件 patch：`PATCH/w1-visibility-fix-with-signal-auto.patch`（sha256 `0c7247bef75fbb3c8c6d641dbebaf00c12e1521b0ea432cd21262349c7e8fc23`）
- 隔离源码：`prototype/`（完整副本；修改 `ub_ep_tn.hpp`、`ub_ep_direct.hpp`，可选 `ub_scatter.hpp`）
- baseline：`baseline_headers/`、`orig_prototype/`
- Host selftest：`selftest/test_back_meta.cpp`、`selftest/selftest_static.py`、`logs/host_selftest.log`、`logs/static_selftest.log`
- 检查脚本：`scripts/jit_compile_probe.sh`、`scripts/make_patches.py`、`scripts/run_gxx_checks.sh`（如存在）
- 日志：`logs/gxx_all.log`、`logs/jit_compile_probe.log`、`logs/patch_apply_test.log`
