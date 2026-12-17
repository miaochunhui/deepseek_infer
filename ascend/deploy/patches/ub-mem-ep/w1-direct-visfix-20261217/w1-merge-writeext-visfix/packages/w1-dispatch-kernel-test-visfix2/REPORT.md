# W1 dispatch-side kernel 设备级测试/parity 扩展

单元：`w1-dispatch-kernel-test`（独立 task 目录；本单元只做 host selftest 与设备窗口脚本，**未执行 NPU**）。
visfix 副本：fork 切到 `DeepEP-direct-visfix2`；pin 更新 `ub_ep_tn.hpp=d7380ce8…`、`ub_ep_direct.hpp=b6f65946…`、`ub_scatter.hpp=e17a23d8…`；`ub_ep.py=e70aff8a…`、`ub_ep_t1.hpp=0d357933…`、`ub_ep_direct_layout.hpp=6f5d7855…`、`csrc/ub_ep_probe.hpp=847c84e7…`、`_C.so=df3b8490…` 不变。selftest 增加 visfix back_meta 源码门（SIMT 无 GM `asc_ldcg`、valid_back 逐字节、MTE2 staging）。visfix 副本 host selftest：`W1_DISPATCH_HOST_SELFTEST verdict=PASS checks=89`、`W1_DISPATCH_DEVICE_CHECK_ONLY cases=49 verdict=PASS`（见 `selftest.out`）。
对象：`ub_tn_direct_dispatch_sender`、`ub_tn_direct_dispatch_expand`、`ub_direct_back_meta`。
基线：`w1-device-parity-harness` 的 ABI/layout pins；源包取 `w1-fix-warns-stage/prototype`（与 harness NEW_* pins 一致）。

## 结论

- Host selftest：`81/81 PASS`，覆盖 49 个 case（sender 20 / expand 20 / back_meta 9，其中 back_meta 阴性例 5 个）+ ABI/layout 静态门 + coverage 阴性门。
- 接口/输入/期望/阴性例见 表 1–表 3；host selftest 与设备窗口运行方式见 表 4–表 5。
- 设备 runner 已落盘但未在本单元运行；`--check-only` 仅验证 case/oracle 选择，不导入 torch/NPU。

## 表 1：三个 kernel 的接口、输入与期望输出（H=5120, M=5376, E=416, E_r=52, E_half=208, S=4, row_bytes=10752）

| kernel | 输入/调用 ABI | 写入位置与期望 | 与旧路径契约 |
|---|---|---|---|
| `ub_tn_direct_dispatch_sender` | kernel: topk_idx, own, route_kind, n,K,T,H,M,E,E_r,board,S；pybind 追加 num_blocks=56 | 对每个 `r<n`：读 `topk_idx[r]`(int64)，`valid=0<=v<E`，`dest_board=(safe/E_r)/S`；`route_kind[r]=1` 当 `valid && dest_board==board`，`2` 当 `valid && dest_board!=board`，否则 `0`。在 `own + r*(M*2) + H*2 + 32` 写 64 B：先清零 8×u64，再写 u32 `rid=r`、`kind=route_kind`、`need=(kind==2)`，其余字节 0 | 旧 `ub_tn_dispatch_prep(board>=0)` 的 own tail `[H*2,H*2+16)` 保持 `[tok=r/K, lex=own?expert%E_half:-1, w, origin=0]`；`kind==1 <=> old lex>=0`，`kind==2 <=> old rem_valid=1`，invalid => `kind=0` |
| `ub_tn_direct_dispatch_expand` | kernel: recv_idx, recv_hand, twin_need, n,K,T,H,M,E,E_r,board,S；pybind 追加 num_blocks=56；`board=-(real_board+1)` | 对每个 `r<n`：读 `recv_idx[r]`；`is_rem=valid && dest_board!=real_board`；`recv_hand + r*(M*2) + H*2+32` 写 64 B：rid=r、kind=`is_rem?2:0`、need=`is_rem?1:0`；`twin_need[r]=` need | 旧 `ub_tn_dispatch_prep(board<0)` 的 recv_hand tail origin=1、`lex=is_rem?expert%E_half:-1`；`twin_need==1 <=> old lex>=0 <=> kind==2`；local/invalid => kind=0/need=0 |
| `ub_direct_back_meta` | kernel/pybind: recv_pad, perm, order_back, valid_back, rid_back, kind_back, m_recv,n,H,M（无 num_blocks） | 基线对每个 `j<m_recv`：从 valid_back 的 4 B word 取 `vb=(word>>((j&3)*8))&0xff`；visfix 改为 kernel 先用 4 段 MTE2 将 perm/order_back/valid_back 及每行 extension 前 32 B 搬入 UB，SIMT 只读 UB 且 `vb=ub->valid_back[j]` 逐字节；仅当 `vb!=0` 才查 `pos=order_back[j]`、`r=perm[pos]`（均须在 `[0,m_recv)`），再读 extension 的 int32 rid 与 uint32 kind；仅当 `0<=erid<n && kind∈{1,2}` 时写入 `rid_back[j]=erid,kind_back[j]=kind`，否则 `-1/0`；对所有 `j<m_recv` 都写两个输出 | 扩展位于 `recv_pad` 行 padding（绝对偏移 10272）；旧 tail `[10240,10256)` 只作干扰，绝不读取；非法/越界/旧值一律 fail-closed 为 `-1/0` |

布局硬约束（host selftest 已断言）：`kExtOff=32`、`EXT_ABS_OFF=10272`、`kExtBytes=64`、`kMetaBytes=64`，与 `ABI_CONTRACT.json` 的 `ext_off=10272` 一致；`old_tail=[10240,10256)` 与 `ext=[10272,10336)` 不重叠且在 `row_bytes=10752` 内。

## 表 2：case 矩阵（49 例）与期望

| 类别 | case 数 | 输入 | 期望/断言 |
|---|---:|---|---|
| sender tiers/边界 | 20 | T=4/8/16/32（n=24/48/96/192），mixed/boundary/all_local/all_remote/invalid/same_expert；board=0/1；num_blocks=1,2,3,7,24,56,200 | 每行写一次（block loop 覆盖 `r=0..n-1` 恰一次）；`route_kind` 和 64 B ext 与 oracle 逐字节一致；`n` 之后 sentinel 行/字节不变；旧 tail 与 payload/gap 不变；old lex/rem_valid 与新 kind/need 等价 |
| expand tiers/边界 | 20 | 同上 tiers + patterns；board=-1/-2（real_board=0/1）；blocks 变体；max n=192 | ext/twin_need 与 oracle 一致；`twin_need` 与 `recv_idx` 的 remote 覆盖门（`validate_twin_need_coverage`）为 0 error；sentinel 不变；旧 tail origin=1/lex 契约一致 |
| back_meta 正常/边界 | 9 | m_recv=48 shuffled perm/order；valid_back 全 0/byte packing；order_back/perm 越界；ext rid/kind 非法值；duplicate refs；m_recv=4；m_recv=896（max，n=192） | 输出逐 j 与 oracle 一致；越界/非法 fail-closed 为 `-1/0`；`m_recv` 之后 sentinel 不变；recv_pad 不被修改；无 OOB |
| back_meta 阴性例 | 5 | 全 0 valid_back；byte packing；order_back OOB；perm OOB；bad ext rid/kind | 见 表 3；全部 fail-closed，不允许残值/越界映射 |

## 表 3：阴性例与 fail-loud 判据

| 阴性输入/变异 | 期望行为（host selftest 已断言） |
|---|---|
| sender topk_idx=-1 或 `>=E`（含 E+r），expand recv_idx 同理 | sender：`kind=0,need=0,route_kind=0`；expand：`kind=0,need=0,twin_need=0`；不当作 local/remote |
| `twin_need` 清掉 remote 位 / 给 local 位误置 1 / invalid 路由置 1 | `validate_twin_need_coverage` 返回非空 mismatch（fail-loud；3 个独立负例 + 每 expand case 的变异门） |
| `valid_back` 全 0 | 所有 `j` 输出 `rid_back=-1, kind_back=0` |
| `valid_back` 仅特定 byte（`j&3`）非 0 | 只有对应 byte 非 0 的 j 可能映射；其余 j 必须 `-1/0`（4 B word 打包语义） |
| `order_back[j]` 为 -1 / `m_recv` / `m_recv+9` / `-2**40` | 该 j 输出 `-1/0` |
| `perm[pos]` 为 -1 / `m_recv` / `m_recv+7` / `-2**40` | 引用该 pos 的 j 输出 `-1/0` |
| ext rid = -2,-1,n,n+5,INT32_MAX | 输出 `-1/0`（signed int32 范围检查 `0<=erid<n`） |
| ext kind = 0,3,4,0xFFFFFFFF,0x80000001 | 输出 `-1/0`（kind 按 uint32 读取，仅 1/2 合法） |
| 旧 tail `[10240,10256)` 预置合法 rid/kind 干扰，ext 在 10272 | back_meta 只读 ext 偏移，不受旧 tail 干扰（host 模拟与 device runner 均预置 decoy） |
| 行/数组尾部 sentinel（row n..n+2、route_kind/twin_need 的 n..n+3、rid/kind_back 的 m..m+2） | 不得被写；block 数大于 n 时也不得越界/重复写 |
| 容量边界 | n=192（T=32,K=6）与 m_recv=896 均通过；m_recv=4 最小 multiple-of-4 通过 |

## 表 4：Host selftest 证据

命令（无 torch/NPU）：

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-dispatch-kernel-test
python3 -m py_compile w1_dispatch_model.py w1_dispatch_cases.py selftest_w1_dispatch_kernels.py w1_dispatch_device_runner.py
bash -n run_w1_dispatch_device_window.sh
python3 selftest_w1_dispatch_kernels.py | tee selftest.out
python3 w1_dispatch_device_runner.py --check-only
```

结果（本机实测，2026-12-17）：
- `W1_DISPATCH_HOST_SELFTEST verdict=PASS checks=81`（`passed=81 failed=0`；sender=20, expand=20, back_meta=9，negative_back_meta=5）。
- `W1_DISPATCH_DEVICE_CHECK_ONLY cases=49 ... verdict=PASS`。
- `BASH_N_PASS`；`py_compile` 全部通过；`w1_dispatch_device_runner.py` 的 `--check-only` 不导入 torch。
- 源 pin 核对：`ub_ep.py=e70aff8a…`、`ub_ep_direct.hpp=708903a3…`、`ub_ep_direct_layout.hpp=6f5d7855…`、`ub_ep_tn.hpp=98fc93ee…`、`ub_ep_probe.hpp=847c84e7…`（与 harness NEW_* pins 一致）；`ABI_CONTRACT.json` sha256 `0990fc32…`。
- 详细断言输出见 `selftest.out`；源文件 SHA 清单见 `MANIFEST.sha256`。

## 表 5：设备窗口运行方式（需授权；本单元未执行）

默认 `FORK=/home/mch/dev/bench-noub/perf-curve-20261215/p2-w1-direct/forks/DeepEP-direct`；窗口脚本复用 `w1-device-parity-harness` 的 lock/preflight/stop/restore-trap/verdict-line 模式，但独立 task 目录、独立 OUT_ROOT。脚本默认需要显式模式，不会误触 NPU：

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-dispatch-kernel-test

# 1) 只读预检（不停止服务）：核对源 pin、_C.so、host selftest、runner --check-only、service/healthz/npu-smi
PREFLIGHT_ONLY=1 OUT_ROOT=/data/dev/tmp/perf-curve-20261215/p2/w1_dispatch_kernel_test \
  WIN_ID=w1dispatch-pre-$(date +%Y%m%d-%H%M%S) bash run_w1_dispatch_device_window.sh

# 2) 独占窗口（仅 PRE_OK=1 后停止 ub950-api.service；EXIT/INT/TERM trap 恢复并等 engine=ready）
RUN_WINDOW=1 OUT_ROOT=/data/dev/tmp/perf-curve-20261215/p2/w1_dispatch_kernel_test \
  WIN_ID=w1dispatch-$(date +%Y%m%d-%H%M%S) W1_ARGS="--full" bash run_w1_dispatch_device_window.sh
```

- 快速窗口：默认 `W1_ARGS="--quick"`（8 个代表 case：sender/expand 正常/边界、back_meta shuffled/全 0/byte packing/bad ext/max896）。`W1_ARGS="--full"` 跑全部 49 例；`W1_ARGS="--only sender_T32"` 可按名筛选。
- 可覆盖 `FORK=/path/to/fork`；如需额外固定 `_C.so`，设置 `EXPECT_C_SHA=<sha256>`（默认只打印不强制）。
- 机器环境需先可 source `/home/mch/dev/deepinfer-env-ub950.sh` 或已在环境中设置好 torch_npu/DeepEP fork；脚本在停机后 source 环境并以 `W1_FORK=$FORK timeout 1800 python3 w1_dispatch_device_runner.py ...` 运行。
- 产物：`$OUT/window.log`、`host_selftest.out`、`check_only.out`、`device_runner.out`。判定行：`W1_DISPATCH_DEVICE_TEST verdict=PASS cases=...` 与 `W1_DISPATCH_WINDOW verdict=PASS ... restore_ok=1`；任何 preflight/runner/restore 失败分别以退出码 3/1/98 留证。
- 恢复判据：`systemctl is-active ub950-api.service == active` 且 `healthz` 返回 `"engine":"ready"`；不满足即 `verdict=FAIL reason=restore_failed` 并退出 98。

## 风险与边界

- 本单元**没有执行**任何 NPU kernel、没有停止/启动 `ub950-api.service`；设备 runner 的实际通过需在授权独占窗口按 表 5 运行后回收 `device_runner.out`。
- 设备 runner 的 `import deep_ep._C` 依赖 fork 目录布局与 `UB950_EP_COMBINE_DIRECT` 路径；若 fork 路径/环境脚本变更，通过 `FORK=...` 覆盖并在 preflight 检查 pins（scripts 不修改任何旧 runner/共享文件）。
- 历史提示：较早 `w1-p1-unified` 包的 `ABI_CONTRACT.json` 曾记录 `ext_off=10304`，与 kernel 实际 `H*2+kExtOff=10272` 不一致；当前 `w1-fix-warns-stage` 已修正为 10272，selftest 的 `layout:abi_pins` 会对此不一致 fail-loud（用 `W1_SRC=<old prototype>` 可复现旧包失败）。
