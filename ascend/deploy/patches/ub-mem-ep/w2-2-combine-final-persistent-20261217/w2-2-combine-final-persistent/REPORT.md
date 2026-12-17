# REPORT：W2-2 combine_final_direct token-persistent / 元数据预载候选（host 侧）

- 任务：`w2-2-combine-final-persistent`；只写本 task 目录；**未运行 NPU、未改共享 fork、未改生产缓存**。
- 基准：`DeepEP-direct-visfix2` 隔离副本（`direct=0cd33bcd…`, `tn=d7380ce8…`, `scatter=e17a23d8…`, `layout=6f5d7855…`, `py=e70aff8a…`, `t1=0d357933…`；见 `baseline_headers/` 与 pin 校验日志）。
- 判定行：`W2-2_COMBINE_FINAL_PERSISTENT verdict=HOST_CANDIDATE_READY; DEVICE_GATE=HOLD_UNTIL_MICROBENCH_AND_PARITY; NPU_RUN=NO; SHARED_FORK_TOUCHED=NO; GXX=PASS(2/2); ORACLE=PASS(10/10,RNE_10); STATIC=PASS(35/35); UB=33792B_LE_65536B; GRID=min(56,T*ntiles); CLAIMED_PERF=NO`

## 1. 结论与边界

已在隔离副本中实现 `ub_tn_combine_final_direct_persistent_kernel`（新头文件 + launcher/probe 环境开关），保持原 `_C.ub_tn_combine_final_direct` 参数列表、输出 `y_out` 与 `token_err` 布局不变，保持 local slot（own）→ `remote_part`（twin fp32）→ bias 的 fp32 加入顺序与单次 RNE；不引入跨层 deferred/CombinePending，不改 combine side-chain、事件 ring 或 peer 协议。

静态与 host 数值证据表明该方向**不是静态 no-go**：主 fixture 上每层元数据读从 1280 个 block 各读一次降为 56 个 block 按 token 段预载一次，route_kind 标量读 7680→480（−93.75%），元数据字节 76,160→4,680（−93.86%），且逐位输出一致。但本轮没有设备数据，**不能宣称已达到 0.5–1.2 ms/step 或 ≤45 us/层门槛**；设备微基准与逐位 parity 未过之前，本候选保持 HOLD，不合并主线、不报告收益。

## 2. 接口与实现

### 2.1 接口（ABI 不变）
- Python 侧保持原调用：`_C.ub_tn_combine_final_direct(local_slot, route_kind, remote_part, bias, y_out, epoch_ptr, token_err, T, K, n, H, bias_mode, num_blocks)`（`ub_ep.py` 未改，sha `e70aff8a…`）。
- kernel 参数列表与基线 `ub_tn_combine_final_direct_kernel` 完全一致（12 个参数，静态 selftest `abi_param_types_equal` PASS）；新符号名 `ub_tn_combine_final_direct_persistent_kernel` 仅用于独立 JIT 编译单元与 trace 识别。
- 新增环境开关 `UB950_EP_COMB_FINAL_PERSISTENT`（默认关；`0/false/no/off` 为关）。launcher 仅在开关打开时选新 kernel，并将 block 数上限压到 56；关闭时完全走原 `ub_tn_combine_final_direct_kernel`，无状态迁移。
- 影响 JIT key / 重建：新增头文件 `ub_ep_combine_final_persistent.hpp`；`csrc/ub_ep_probe.hpp` 新增 compile 函数、prewarm 调用与 launcher 分支，因此需要同步重建隔离 fork 的 `_C.so` 并更新 probe/c_so pin。原 direct/TN/scatter/layout/py pin 均未改。

### 2.2 数据流与数值语义
1. 每 block 处理连续 task 区间 `[bid*total/nb, (bid+1)*total/nb)`，`total=T*(H/128)`，`nb=min(56,total)`；一个 token 的 40 个 tile 若被 block 边界分开，每个 block 独立预载该 token 元数据（只读校验，无跨 block 依赖）。
2. 每个 token 段只读一次：`route_kind[t*K+k]`；`route_kind==1` 校验 `local_slot` 的 `seq==epoch`、`rid`、`kind==1`、`flags&1`，并按 k 升序收进 `local_rids`；`route_kind==2` 记 `has_remote` 并校验 `remote_part` 状态行 `status[t]==epoch`；`0` 跳过，其他值置 `err`。
3. 校验失败时 `cnt=0, has_remote=false`，所有 tile 输出 bf16 零（与基线 `direct_final_tile_vf` 的 error 分支相同）；只有覆盖 tile 0 的 block 写 `token_err[t]=1`，避免多 block 写竞争。
4. 每个 tile 内：按 `local_rids` 顺序搬 local slot 的 128-bf16 列 tile →搬 `remote_part[t]` fp32 tile → 可选搬运 bias（mode 0/1/2）；VF 按 `local i=0..cnt-1` 逐行 fp32 加、再加 remote、再加 bias，最后 `asc_float2bfloat16_rn` 对两个 64-float 半区各一次转换并以 `asc_deintlv` 合并写出。
5. 结尾保留 `DataSyncBarrier<MemDsbT::DDR>()`；无 host sync、无动态分配、无跨层状态。

### 2.3 源码补丁
- 补丁：`PATCH/w2-2-combine-final-persistent.patch`（新头文件 186 行 + `ub_ep_probe.hpp` 3 处改动）。
- 隔离工作树：`work-deepep-direct-visfix2/`（仅新增头文件与改 `csrc/ub_ep_probe.hpp`；其余 pin 不变）。
- 回退：`UB950_EP_COMB_FINAL_PERSISTENT=0`（默认）继续走原 direct kernel；源码回退直接 `patch -R` 或恢复原 probe/删除新头文件。注意已做 graph capture 的进程需重新 capture 才能切换 kernel。

## 3. Host 检查结果

表 1：host 侧检查（2026-12-17，本 task 目录；无 NPU）
| 检查 | 结果 | 证据 |
|---|---|---|
| g++ 17 语法检查（新 persistent kernel） | `SYNTAX_OK persistent` | `logs/gxx_persistent.log`（空日志） |
| g++ 17 语法检查（基线 direct final） | `SYNTAX_OK baseline` | `logs/gxx_baseline.log`（空日志） |
| 数值 oracle（基线与 persistent 双模型） | `PERSISTENT_ORACLE fixtures=10 failed=0 verdict=PASS`；RNE 10 例通过 | `logs/oracle_persistent.log`, `results/oracle_persistent.json` |
| 静态/ABI/预算/接线 selftest | `STATIC_SELFTEST checks=35 failed=0 verdict=PASS` | `logs/static_selftest.log` |
| UB 预算 | 33,792 B（rows 32,768 + remote 512 + bias 256 + out 256）≤ 64 KiB budget | 静态 selftest 输出 |
| 复现入口 | `bash scripts/run_host_checks.sh` | `scripts/run_host_checks.sh` |

数值 oracle 覆盖：主 shape `T=32,K=6,H=5120`（bias none/[1,H]/[T,H]、own/twin/混合/空路由、错误 token），以及 `T=4,K=4,H=256`、`T=16,K=6,H=512`、`T=2,K=3,H=128`、`T=8,K=6,H=128,n< T*K` 等边界；含 bf16 tie-to-even、负数、-0、subnormal、inf 传播。所有 fixture `y_bit_exact=True`、`token_err_exact=True`、任务分区覆盖 `True`。首轮 static selftest 的 3 项 FAIL 是 checker 自身断言（参数数写 11 而非 12、把注释中的函数名计入 RNE 次数、循环写法匹配 `while`），修正 checker 后 35/35 PASS；首次失败记录保留在操作记录中。

表 2：主 fixture 元数据读削减（RNE 口径：基线与 persistent 均按同一 fp32 顺序累加 + 单次 RNE）
| 指标（T=32,K=6,H=5120,bias [T,H]） | 基线 block 逐 tile 重读 | persistent token 分段预载 | 变化 |
|---|---:|---:|---:|
| route_kind 标量读 | 7,680 | 480 | −93.75% |
| slot+status 元数据字节 | 76,160 | 4,680 | −93.86% |
| block 数 | 1,280 | 56 | −95.6% |
| 每 block 连续 task 数 | 1 | 22–23 | — |
| y_out / token_err 位级差异 | 0 / 0 | 0 / 0 | PASS |

## 4. UB / grid / 资源预算

表 3：资源与捕获约束（静态口径；UB950PR NBLOCKS=56，直接路径 layout 预算 64 KiB）
| 项 | 数值/约束 | 说明 |
|---|---|---|
| UB 静态数组 | 33,792 B = 33 KiB | `kMaxK*kTile*2` 32,768 + `kTile*4` 512 + `kTile*2` 256 + `kTile*2` 256；≤64 KiB ≤ 248 KiB 设备核上限 |
| grid | `min(56, T*(H/128))`；T=32,H=5120 时 56 | 静态形状，`T,H` 为快照参数；无 host sync |
| tasks/block | 22–23（T=32,H=5120） | 连续 token 段；整数分区覆盖全部 1280 task 各一次 |
| 动态分配 | 无 | 所有 UB 为静态数组；无 malloc/host 调用 |
| 捕获安全 | 参数/地址/形状静态；block 数由 T,H 决定 | env 开关在 capture 时决定节点，切换需重 capture；建议独立 fresh cache |
| 并发/竞争 | token_err 仅 tile0 block 写；无跨 block 写同地址 | local_slot/remote_part 只读；y_out 每 tile 唯一写者 |

## 5. 静态性能分析与 HOLD 判定

- 实测基线（可用的 trace 口径）：旧路径 `ub_tn_combine_final_kernel` 2.7458 ms/step（68.09 us/层，1280 blocks，8-rank median，N=32/40 层/step）；direct 路径的 `ub_tn_combine_final_direct_kernel` 目前只有 80 次/rank 的锚点计数与 trace 窗口包，**尚无已完成的 direct 单核耗时结果**。因此 W2-2 基线与目标门槛必须先由 direct 微基准现量，不能直接套旧 68.09 us。
- 历史 C4（2026-12-16，旧 combine_final 仅做 grid-stride，每 tile 仍重读元数据，56 blocks）实测 Δ0.4537 ms/step（+0.65% tok/s，未完整门禁）。说明“只减 block 数、不预载元数据”的收益远不足以承诺 W2-2 目标；本候选的增量是把 token 元数据从每 tile 重读降为每 token 段预载一次（表 2）。
- 瓶颈与风险：每 block 22–23 个 tile 串行，每 tile 仍有 MTE2→V→MTE3→S 串行同步与 5–8 条小 MTE 搬运；若设备上单 tile 延迟/同步开销主导，预载元数据未必能把 direct kernel 压到 ≤45 us/层或 12.5–30 us/层（对应 0.5–1.2 ms/step）。反之若旧 C4 的 56 us 中大部分是元数据重读，本候选有机会接近门槛；这是待设备判定的假设，不是已证收益。
- **HOLD 结论**：静态分析没有证明“绝对到不了目标”，因此不判 no-go；但静态分析也不能证明达到目标，且当前无设备实测，故**保持 HOLD：禁止合并主线/禁止对外宣称 0.5–1.2 ms/step**。设备 microbench 是下一个唯一放行门；不达 ≤45 us/层则停止该方向并保留失败证据，不继续叠加改动。

## 6. 设备 parity 窗口计划（本轮未执行）

1. **隔离 staging**：在独立 fork 目录应用 `PATCH/w2-2-combine-final-persistent.patch`，复制原 visfix2 头文件；重建隔离 `_C.so`（因 `ub_ep_probe.hpp` 改动）；记录新 probe/c_so pin。Python 不变。
2. **JIT/预热门**：独立 fresh `EP_JIT_CACHE_DIR`/`JIT_CACHE_DIR`；确认 prewarm 同时编译 baseline 与 persistent 两个 kernel，无生产 cache 写入，warm seed 不替代新 key。
3. **D0 启动/回退**：`UB950_EP_COMBINE_DIRECT=1`，先 `UB950_EP_COMB_FINAL_PERSISTENT=0` 跑基线，再 `=1` 跑候选；profiler 确认候选窗口出现 `ub_tn_combine_final_direct_persistent_kernel`（40/层/rank），且基线符号计数为 0；flag=0 时反向确认原 kernel 正常。
4. **D1 kernel 级逐字节 parity**：用隔离 loopback/合成 harness 覆盖 `T=2/4/8/16/32`、`K=3/6`、`H=128/256/5120`、bias mode 0/1/2、`route_kind` 0/1/2/invalid、bad seq/rid/kind/flags/status、`rid>=n`；同输入跑旧/新 direct kernel，要求 `y_out` 0 字节差异、`token_err` 相同、`ub_direct_error_scan` 汇总 `bad_combine` 一致；`capacity=pad=bad_meta=0`（valid 用例）。
5. **D2 graph capture/replay**：flag=0/1 各做 capture+多次 replay（含不同 epoch/valid 输入、错误 token），确认 y/token_err/bad_combine 跨 replay 稳定、无 host sync、节点分别为 baseline/persistent；切换 flag 需重 capture。
6. **D3 真实模型 parity**：N=32（8 rank）+ N≤16 同窗 A/B，比较 logits/采样 token/日志（沿用现有 real parity 判据），bad_combine==0；overlap on/off 两路覆盖。
7. **D4 microbench 放行门**：同窗测单层 `ub_tn_combine_final_direct_persistent_kernel` 与旧 direct kernel（N=32/8rank，固定输入、同负载、≥3 repeats）。必须：① y parity 0 差异；② candidate 单层耗时 ≤45 us 才继续做 ABBA（目标 0.5–1.2 ms/step 对应 12.5–30 us/层，仅作目标，不作已得）；若 >45 us/层，判 HOLD/关闭本方向并保留 trace。
8. **D5 N=32 ABBA**：A=`UB950_EP_COMB_FINAL_PERSISTENT=0`，B=`=1`，同 fork/同窗/独立 fresh cache，至少 3 repeats，预注册漂移带；记录 step ms、tok/s、`combine_final_ms_per_step`、loadavg/环境；parity/容量/服务 recovery/cache 隔离门全过后才允许评估收益。
9. **恢复门**：窗口结束服务 active/ready、nrestarts=0、npu_ok=8、生产 cache diff=0；保留首轮失败证据，不回滚共享 fork（只改隔离 fork）。

## 7. 交付物清单
- `REPORT.md`（本文件）、`MANIFEST.sha256`
- `PATCH/w2-2-combine-final-persistent.patch`
- `work-deepep-direct-visfix2/`（隔离源码；新增 `ub_ep_combine_final_persistent.hpp`，改 `csrc/ub_ep_probe.hpp`）
- `selftest/oracle_persistent.py`、`selftest/selftest_static.py`、`scripts/run_host_checks.sh`
- `logs/gxx_persistent.log`、`logs/gxx_baseline.log`、`logs/oracle_persistent.log`、`logs/static_selftest.log`、`results/oracle_persistent.json`
