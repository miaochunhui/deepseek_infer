# REPORT：w1-dispatch-flake-audit（T32 sender row36 ext mismatch 审计）

- 席位：scheduled worker `agent-244`；parent `lead`；root task `w1-dispatch-flake-audit`。
- 时间：2026-12-17 16:24–16:40 +08（Asia/Shanghai）。
- 边界：只写本 task 目录；未运行 NPU/未停服务/未 SSH 写入共享 fork；未修改 `/home/mch/dev/.../DeepEP-direct`；只做 host g++ 编译与 CPU 功能检查。
- 判定行：`W1_DISPATCH_FLAKE_AUDIT verdict=ROOT_CAUSE_HYPOTHESIS_AND_PATCH_READY; GXX=PASS(3/3); HOST_CHECK=PASS; NPU_RUN=NO; SHARED_FORK_TOUCHED=NO`

## 1. 结论

失败集中在 `ub_tn_direct_dispatch_sender` 的 64 B row-padding extension 写入：

- 失败事实（由 lead 提供）：full 窗 `w1dispatch-20261217-1615` 在 `row36 ext mismatch` 失败；单例窗 `w1dispatchdiag-20261217-1620` 同一 case 通过。单例通过证明 kernel 逻辑/oracle 本身正确，问题是非确定性可见性或写入完整性问题。
- 源码事实：`write_ext` 不是“缺 bypass-DCache”——`wr64`/`wr_u32` 内部已经调用 `AscendC::WriteGmBypassDCache`（`baseline_headers/ub_ep_direct.hpp:42-59`）。但它用 8 次 64-bit 标量 store 清 64 B，再用 3 次 32-bit 标量 store 写 `rid/kind/need`，共 11 次标量 bypass 写落在同一个 64 B 区域；该区域起点 `H*2+kExtOff = 10240+32 = 10272`，不按 64 B 对齐、跨 64 B 边界，且没有任何 UB/MTE3 批量提交或行内 pipe 同步，只有 kernel 末尾一个 `DataSyncBarrier<MemDsbT::DDR>()`（`ub_ep_direct.hpp:77-89`、`:105-117`）。
- 根因假设（主）：多 block 标量 bypass 写同一 cache line 的 11 次非原子 store 在设备写合并/顺序上与随后读取之间存在窗口，`0xCC` 预置或前序 case 复用内存的残值可覆盖/混入 64 B extension，表现为部分字节不匹配；full 窗连续 49 例触发分配复用和更密集的 block 调度，单例窗冷启动无竞争因此通过。
- 根因假设（次）：`DataSyncBarrier<DDR>` 只保证 kernel 结束时的 DDR 可见性/顺序，无法把写同一 64 B 区域的标量 store 变成一次完整 DMA 写；`route_kind` 用同一 `wr8`（`WriteGmBypassDCache`）却通过断言（runner 在 ext 检查前先检查 route_kind，`w1_dispatch_device_runner.py:127-140`），说明不是整块 barrier 失效，而是 64 B 多 store 区域的特有风险。
- 最小修复：把 `write_ext` 改为在 UB 内组装完整 64 B，再通过一次 `asc_copy_ub2gm_align(..., 1, 64, ...)`（MTE3）提交；`S->MTE3` 等待后发出，`MTE3->S` 等待后复用 UB，保留 kernel 末尾 `DataSyncBarrier<DDR>`。该方式与旧 `ub_tn_dispatch_prep` 对 payload 的 MTE3 发布路径一致（`baseline_headers/ub_ep_tn.hpp:160-176`）。

## 2. 源码证据（行号基于 baseline sha `708903a3…`）

| 位置 | 证据 | 含义 |
|---|---|---|
| `baseline_headers/ub_ep_direct.hpp:33-44` | `wr8`/`wr32`/`wr_u32`/`wr64` 均转调 `AscendC::WriteGmBypassDCache` | 已走 bypass-DCache；不是完全缺 flush/bypass |
| `baseline_headers/ub_ep_direct.hpp:52-61` | `write_ext`：`for i<8 wr64(e+i*8,0)` 后 `wr_u32(rid/kind/need)` | 64 B 由 11 次独立标量 store 构成；无 UB/MTE3、无 S-MTE3 同步 |
| `baseline_headers/ub_ep_direct.hpp:68-89` | sender：`r = block_idx; r<n; r+=num_blocks`，每行 `write_ext` + `wr8(route_kind)`，末尾 `DataSyncBarrier<DDR>` | 多 block 各写自己的行；行内 ext 是纯标量多 store |
| `baseline_headers/ub_ep_direct.hpp:95-117` | expand 同样 `write_ext` + `wr8(twin_need)` + 末尾 barrier | expand 有同源风险 |
| `baseline_headers/ub_ep_direct.hpp:124-161` | T=1 ext 同样调用 `write_ext` 三次循环 | 一并改为新签名，避免其它路径回归 |
| `baseline_headers/ub_ep_direct_layout.hpp:32-37` | `kExtOff=32, kExtBytes=64, kExtRidOff=0, kExtKindOff=4, kExtNeedOff=8` | ext 绝对偏移 = row+10272；64 B 跨 64 B 对齐边界 |
| `baseline_headers/ub_ep_tn.hpp:149-176` | 旧 `dispatch_prep`：payload 用 `asc_copy_gm2ub_align`/`asc_copy_ub2gm_align`（MTE2/MTE3），末尾 `MTE3->S` 等待 + `DataSyncBarrier<DDR>` | 旧路径的可验证发布模式；direct ext 未采用 |
| `w1_dispatch_device_runner.py:107-124` | `own = torch.full(..., 0xCC)`；prep 后 `_sync`；sender 后 `_sync`；再 `.cpu()` | 0xCC 预置与 kernel 间同步存在；失败在 sync 之后仍发生 |
| `w1_dispatch_device_runner.py:127-140` | 先断言 `route_kind`，再逐行断言 ext | 失败时 route_kind 已通过；问题限定在 64 B ext 区域 |
| `w1_dispatch_cases.py:56-78` | sender 20 例顺序：T4/T8/T16/T32 mixed+boundary，再 T4 mini/num_blocks，最后 T32 maxn | full 窗跨多例分配复用；T32 例 `num_blocks=56` |

注：本 task 目录内没有设备端 `device_runner.out` 原始输出，row36 的 `got/pre/exp` 十六进制值未落本地（`make_dispatch_diag.py` 已生成 diag runner 但 diag 输出不在本地树中）。因此假设 A/B 暂不能按字节指纹二选一；两者都由同一 UB+MTE3 修复覆盖。

## 3. 为什么是 T32/full 窗间歇失败

1. T32 例 `n=192`、`num_blocks=56`，每个 block 处理 3–4 行，block 并发远高于 T4/T8 小例；`write_ext` 的 11 次标量 store 与其它 block 的 MTE3/标量写穿插，更容易暴露 store 合并/缓存行竞争窗口。
2. full 窗在一个进程内跑 49 个 case；`own` 张量由 NPU caching allocator 复用，前序 case 的 MTE3 payload/旧值可能残留在同一物理页；`0xCC` 预置只覆盖张量逻辑值，不能排除缓存行级残值。单例窗新分配且只跑一个 case，缺少复用与前序写，故同 case 通过。
3. `0xCC` 预置与 `own` 行内旧 tail 的存在使任何“部分写入被丢弃/被旧值覆盖”的字节都表现为 ext mismatch，而不是整行未写；row36 只是首个被断言命中的行（断言按 `r=0..n-1` 顺序），不代表只有 block 36 有问题。

## 4. 最小修复候选

文件：`prototype/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp`；patch：`PATCH/w1-dispatch-write-ext-mte3.patch`。

- `write_ext(row_base, H, ub, rid, kind, need)`：先在 UB 清零 64 B 并写三个 u32 字段；`PIPE_S -> PIPE_MTE3` notify/wait；一次 `asc_copy_ub2gm_align(e, ub, 1, kExtBytes, 0, 0, 0)`；`PIPE_MTE3 -> PIPE_S` notify/wait。
- sender/expand/t1 ext 各声明 `__ubuf__ __align__(32) uint8_t ub_ext[kExtBytes];` 并传入；`route_kind`/`twin_need` 仍走原 `wr8`（失败窗中已证明可见），不扩大改动面。
- 保留各 kernel 末尾 `DataSyncBarrier<MemDsbT::DDR>()`；每个 `write_ext` 的 MTE3->S 等待保证下一次循环复用 UB 前 DMA 已读完。
- 为何不选 `WriteGmByPassDCache`：源码已经用了（`ub_ep_direct.hpp:42-44`），继续用标量 store 无法把 11 次写合并成单次 64 B 事务，也不能消除跨 64 B 边界/同 cache line 的合并风险。UB+MTE3 是与旧 prep 一致的已验证模式，且 64 B 对齐/长度满足 MTE3 32 B 粒度。
- 备选（未采用）：仅在 `write_ext` 内加 `DataSyncBarrier<DDR>` 或 `dcci`；这会把每行 barrier 化，且不改变“11 次标量 store 写同一 64 B 区域”的本质，不能作为最小可靠修复。

## 5. Host 检查（已执行）

命令与本 task 目录内结果：

```text
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-dispatch-flake-audit
g++ -std=gnu++17 -fsyntax-only -Wall -Wextra -Wno-unused-parameter -Ihost_stubs -Iprototype/deep_ep/include results/sender.cpp
g++ -std=gnu++17 -fsyntax-only -Wall -Wextra -Wno-unused-parameter -Ihost_stubs -Iprototype/deep_ep/include results/expand.cpp
g++ -std=gnu++17 -fsyntax-only -Wall -Wextra -Wno-unused-parameter -Ihost_stubs -Iprototype/deep_ep/include results/t1ext.cpp
g++ -std=gnu++17 -O0 -Wall -Wextra -Wno-unused-parameter -Ihost_stubs -Iprototype/deep_ep/include results/host_write_ext_check.cpp -o results/host_write_ext_check
./results/host_write_ext_check
```

- 结果：`SYNTAX_OK sender / expand / t1ext`（3/3）；`HOST_WRITE_EXT_CHECK verdict=PASS rows=3`（`logs/host_write_ext_check.log`）；host functional 检查验证 64 B 清零、rid/kind/need 字段、route_kind、sentinel 行不被改写。
- baseline sha256：`708903a338f5400a5970a48592ddd78169166a3c94b322c8e40613595530a335`（与 fork pin 一致）；候选 sha256：`fbce613f28d13d3f7fdcacbd0a0850d981095b713b0b7aed58b945426ffe51f9`。
- 未执行：NPU 设备运行、真实 950pr 窗口回归、JIT cache 重建；以上仅为 host 编译/功能检查与静态证据。

## 6. 后续验证建议（供 lead 排窗）

1. 在隔离候选 fork 应用 `PATCH/w1-dispatch-write-ext-mte3.patch`（只改 `ub_ep_direct.hpp`），更新前后 pin；不要覆盖共享 `DeepEP-direct`。
2. 保留原 runner 的 `0xCC` 预置、`--full` 49 例顺序、同 `num_blocks`；先复跑原来失败 T32 case 与 `--full` 至少 3 次独立窗口，使用 fresh `EP_JIT_CACHE_DIR`。
3. 若仍失败，启用 `w1_dispatch_device_runner_diag.py` 的 `DIAG exp/got/pre` 行，比较 row36 的 64 B 中哪些字节/字段错误（全 0xCC = 写丢失；仅 rid/kind/need = 字段被覆盖；全 0 = 清零覆盖字段），以区分假设 A/B。
4. 通过后同步 expand 与 T=1 路径回归；本 patch 已同步修改它们避免签名不一致。

## 7. 交付物

- 本报告：`REPORT.md`
- 补丁：`PATCH/w1-dispatch-write-ext-mte3.patch`
- baseline：`baseline_headers/ub_ep_direct.hpp`、`baseline_headers/ub_ep_direct_layout.hpp`
- 候选：`prototype/deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp`
- host 检查：`results/host_write_ext_check.cpp`、`results/host_write_ext_check`、`logs/*.log`
