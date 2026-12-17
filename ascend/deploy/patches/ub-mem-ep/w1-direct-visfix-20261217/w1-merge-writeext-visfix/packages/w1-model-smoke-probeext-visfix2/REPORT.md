# REPORT：w1-model-smoke-harness（probe-ext 副本，W1 smoke 分项采集）

- 席位：scheduled worker `agent-241`；parent `lead`；root task `w1-probe-ext-impl`。
- 边界：只写本 task 目录；**未运行 NPU、未停/启服务、未改共享 fork/生产**。
- 判定行：`W1_PROBE_EXT_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; SCHEMA=w1-badcombine-probe-ext/v1; HOST_SELFTEST=PASS; DECIDER_CASES=26`
- 口径：**[本机实测]** host python/bash/sha/selftest；**[静态]** fork 源码走读；**[待设备]** 需 Lead 在独占窗口执行。

## 0. visfix 副本变更（2026-12-17）

- 来源包 `w1-probe-ext-impl/w1-model-smoke-harness`（sha 见 MANIFEST）；本副本仅更新 fork pin 与默认工作根：`FORK_B=$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`、`W1_SMOKE_WORK_ROOT=$ROOT/w1-model-smoke-probeext-visfix2`。
- fork pins：`EXPECT_FORK_B_TN=d7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929`、`EXPECT_FORK_B_DIRECT=0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2`、`EXPECT_FORK_B_SCATTER=e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0`；`PY/T1/PROBE/LAYOUT/C_SO` pin 保持不变。
- 旧包 `w1-model-smoke-probeext`、旧窗口输出、生产与旧 fork 均未改；本副本未运行 NPU。
- 本副本文件 sha：`npu_w1_model_smoke.sh=44753b7012dacc8fc7de560b287a90c83477f0a780abf2c85a4d17f4b03acf98`、`README.md=c91cea6cccee3d12c9bfa6301047a9ebd74baf8b724cecf686752779fc74c5ce`、`REPORT.md` 以 MANIFEST 为准；probe/launcher/decider/selftest 文件未改（pin 与 `selftest.out` 一致）。

## 1. 变更摘要（相对 `w1-badcombine-probe-ext` 副本）

| 文件 | 变更 | sha256 |
|---|---|---|
| `w1_smoke_probe.py` | 新增 probe-ext STATE 字段、`_ctx` phase/layer/N 栈、三处采样 wrap（combine_begin/end/capacity）、eager 分项读取、graph 零同步、reset/delta/gap、deferred postprocess、ring/max_seen、finalize summary | `6239cf6c875cdf51d4d087fe96e828e51c768ba37ffa107d3f84279cc854c4e1` |
| `w1_smoke_decider.py` | 新 schema 校验、combine_reads/event/breakdown 一致性、reset/delta/gap/replay 归因、graph sync_skipped 门、8 条 probe-ext 负例/归因例 + 1 条 replay gap 例；共 26 例 | `f54b4e1664505d90e6de82bac4d6f8ac76ee438a5ae6adc8b4de8cdfa0ae0725` |
| `selftest_w1_model_smoke.py` | decider 26 例门、probe-ext eager/reset/capture 零同步/deferred postprocess 测试、schema/helper/pin 锚点 | `cef60457c892ae14508f6cb2ad0e4a2e04af86bf97e92e14338ea7fc08e3f6cd` |
| `npu_w1_model_smoke.sh` | 新默认工作根 `$ROOT/w1-model-smoke-probeext`；导出/校验 `W1_BADCOMBINE_PROBE=1`、`W1_PROBE_RING_MAX=256`；更新 probe/decider pin | `85cd14c9275c008ff41e969db5e7bc977d5698b2303ccc9c63186b529d758f83` |
| `w1_model_smoke_launcher.py` | 未改（保持 pin） | `fbad4c19f88e555980682ad2ee157cc0635f9bafd80618bd63706a9c3ae32b48` |
| `selftest.sh` | 未改 | `4cd01cb2b51c1a180a2901bbf68246081087f786052ed0b9b13986226f8851d1` |

## 2. 探针字段与采样语义（[静态] 对照 fork `ub_ep.py`）

- `probe_schema="w1-badcombine-probe-ext/v1"`；`mode=eager|capture|replay`；`phase_stack/current_phase`；`last_geometry`。
- 每个采样点记录：`T/N/layer/phase/mode/op`、`bad_combine_before/after/delta/observed/gap_delta`、`graph_replays_seen/between`、`bad_route_nonzero/bad_route_len/bad_route_indices`、`token_err[]/token_err_nonzero/token_err_sum`、`relay_err[]/relay_err_nonzero/relay_err_sum`、`capacity_info`、`sync_skipped`、`breakdown_available`、`unavailable`。
- fork 实际字段来源：`_bad_combine` / `_bad_wait` 在 buffer；`token_err/relay_err/bad_route` 在 direct static cache dict（`meta["cache"]` / `state["cache"]`），由 `getattr`/cache 探测并写入 `tensor_fields_found`；T=1 旧 cache 无 direct 字段时标 `unavailable` 而不报错。
- `combine_begin`：orig 前读 before、orig 后（含 `_combine_side_direct_tn`）读 after；`combine_end`：orig 前 before、orig 后（含 `_combine_final_direct_tn`/`ub_direct_error_scan`）after；`check_capacity_overflow`：orig 前后各读一次并把 `info` 拷入 `capacity_info`，`reset=True` 用 `observed - prior` 记 delta，after=0 不吞增量。
- **graph 同步安全**：`CudaGraphRunner.capture/replay` wrap 设置 `STATE["mode"]`；`_read_scalar_tensor/_read_vector_tensor` 在 `mode != eager` 时直接返回 `(None, True, ...)`，绝不调用 `.item()/.tolist()/.detach()/.cpu()`；事件写 `sync_skipped=true`、`tensor_sync_ops=[]`，下一次 eager 读取带完整分项时在 `deferred_postprocess[]` 中回填 `postprocess{resolved_at_seq,...}`。
- 环形 `combine_reads` K 默认 256（`W1_PROBE_RING_MAX`）；`bad_combine_events` eager 异常/重置必存，capture/replay 有界存样本；`max_seen` 记录四项最大值及 `trigger_geometry`。
- replay 期间 bad_combine 可能递增但无 Python 采样：探针记 `bad_combine_gap_delta` 与 `graph_replays_between`，decider 在存在 replay gap 时允许并标注 `badcombine_gap`，不误判为漏记。

## 3. Decider 校验（[本机实测] 26 例全过）

- 保留原 17 例（clean + 16 反证）并强制新 schema、`bad_combine_events` 列表、`combine_reads` 非空且字段齐全、`max_seen`/`tensor_fields_found`/`deferred_reads` 存在、`W1_BADCOMBINE_PROBE=1`。
- 新增 8 条（按规格 §4）：clean 空事件 PASS；bad_combine 非零无事件 FAIL；event 缺 token_err/bad_route 分项 FAIL；delta=0 但 after 递增 FAIL；reset 吞增量 FAIL；capture 事件 `sync_skipped=false`/含 `tolist` 标记 FAIL；bad_combine>0 时 T/N/layer/phase unknown FAIL；bad_route 非零 + token_err 全零 + relay_err 非零 → PASS 且 `attributed_to=relay_err`。
- 另加 1 条 replay gap 归因 PASS（`badcombine_gap`），并用 `want_err` 子串断言确认是新规则而非旧门误杀。

## 4. 本机 host selftest（[本机实测]）

命令：`python3 -B selftest_w1_model_smoke.py`（或 `bash selftest.sh`），完整输出见 `selftest.out`。

末行：`SELFTEST_W1_MODEL_SMOKE_HOST verdict=PASS checks_failed=0`。
关键行：
- `HOST_CHECK name=decider_selftest ok=True SELFTEST_W1_MODEL_SMOKE cases=26 failed=0`
- `HOST_CHECK name=probe_ext_eager_fields ok=True delta=2 te_nz=1 re_nz=1 br_nz=1`
- `HOST_CHECK name=probe_ext_reset_delta ok=True before=3 after=0 delta=3`
- `HOST_CHECK name=probe_ext_graph_no_sync ok=True trap_calls=0 sync_skipped=True`
- `HOST_CHECK name=probe_ext_deferred_postprocess ok=True capture event resolved at eager read`
- `pin_EXPECT_SMOKE_PROBE` / `pin_EXPECT_SMOKE_DECIDER` / `pin_EXPECT_SMOKE_LAUNCHER` 全 ok。

## 5. 设备窗口命令（[待设备]）

见 `README.md`（visfix 副本 stage `$ROOT/w1-model-smoke-probeext-visfix2`，preflight 与正式独占窗口命令、预期判定行）。要点：
```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215; STAGE=$ROOT/w1-model-smoke-probeext-visfix2
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 npu_w1_model_smoke.sh w1_smoke_probe.py w1_model_smoke_launcher.py w1_smoke_decider.py selftest_w1_model_smoke.py selftest.sh root@123.207.203.54:$STAGE/
ssh -p 6020 root@123.207.203.54 `cd $STAGE && PREFLIGHT_ONLY=1 WIN_ID=w1probeextpre-$(date +%Y%m%d-%H%M%S) bash npu_w1_model_smoke.sh`
ssh -p 6020 root@123.207.203.54 `cd $STAGE && WIN_ID=w1probeext-$(date +%Y%m%d-%H%M%S) bash npu_w1_model_smoke.sh`
```

## 6. 限制与未验证项

1. 未运行 NPU：设备端 kernel、8-rank 真实 graph capture/replay、服务停/恢复均 [待设备]。
2. `layer` 取 `input_metadata.layer_idx/layer_id/...` 或 DeepseekMoE 实例属性；真实隔离 DeepInfer 若两者都无，则记录 `unknown`，一旦 bad_combine>0 decider 会报 `bad_combine_event_geometry_unknown`（按规格）。设备运行后看 `tensor_fields_found` 与 event geometry 再确认实际字段名。
3. 归因主来源优先级：`token_err > relay_err > bad_route`（token_err 非零优先；test 8 的 relay_err 场景归因到 relay_err）。
4. 正常零错误 smoke 的 `bad_combine_events` 仍会含有限条 capture/replay 延迟样本（`sync_skipped=true`），decider 明确允许；eager 下 `sync_skipped=true` 才 FAIL。
5. 原包其余限制（单 B 臂、`_bad_wait` 恒 0 占位、ABI WARN、wait spins 超时兜底）不变。
