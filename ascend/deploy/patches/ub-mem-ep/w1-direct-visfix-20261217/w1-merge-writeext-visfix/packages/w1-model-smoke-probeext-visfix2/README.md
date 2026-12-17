# w1-model-smoke-harness（W1 probe-ext 真实 DeepInfer 模型 8-rank smoke 窗口包，visfix 副本）

visfix 副本（2026-12-17）：`FORK_B` 默认指向 `$ROOT/p2-w1-direct/forks/DeepEP-direct-visfix2`；工作根改为 `$ROOT/w1-model-smoke-probeext-visfix2`；pin 更新为 `EXPECT_FORK_B_TN=d7380ce8…`、`EXPECT_FORK_B_DIRECT=b6f65946…`、`EXPECT_FORK_B_SCATTER=e17a23d8…`（`ub_ep.py/t1/layout/probe/_C.so` 不变，仍为 `e70aff8a/0d357933/6f5d7855/847c84e7/df3b8490`）。旧包 `w1-model-smoke-probeext` 未改。

判定行：`W1_PROBE_EXT_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; SCHEMA=w1-badcombine-probe-ext/v1; PROBE_SYNC_EAGER_ONLY=1; HOST_SELFTEST=PASS; DECIDER_CASES=26; CASES=26/26`

- 来源：克隆自 `../w1-badcombine-probe-ext/w1-model-smoke-harness`（原包 `w1-model-smoke-badcombine`）。
- 边界：只写 `w1-probe-ext-impl` task 目录；未运行 NPU、未停/启服务、未改共享 fork/生产缓存。
- 单 B 臂：DeepEP-direct-visfix2 fork + engram 隔离 DeepInfer + `UB950_EP_COMBINE_DIRECT=1`，用 gate5 launcher 经 `examples/_config.create_llm` 注入只读探针。
- 新增探针分项采集：每次 `combine_begin` / `combine_end` / `check_capacity_overflow` 读取记录 `bad_combine before/after/delta`、`T/N/layer/phase/mode/op`、`bad_route_nonzero`、`token_err[]`、`relay_err[]`；graph `capture/replay` 期间禁止 `.item()/.tolist()/.cpu()`，用 `sync_skipped` + 后续 eager 读取后处理（`deferred_postprocess`）；ring `combine_reads` 默认 256 条（`W1_PROBE_RING_MAX`）；reset 时用 prior/delta 记录被清掉的增量，避免单调累加误判。
- 探针默认启用：`W1_BADCOMBINE_PROBE=1`（设为 0/false/off 关闭扩展采集；窗口脚本强制导出 1 并由 decider 校验）。

## 探针字段（probe JSON，schema=w1-badcombine-probe-ext/v1）

| 字段 | 含义 |
|---|---|
| `probe_schema` | 固定 `w1-badcombine-probe-ext/v1` |
| `mode` | 当前 `eager|capture|replay`（CudaGraphRunner.capture/replay wrap 维护） |
| `phase_stack` / `current_phase` | 逐层 phase 栈（dispatch/combine_begin/combine_side/combine_final/combine_end/capacity） |
| `bad_combine_events[]` | 异常/重置/延迟事件：`seq/call_index/rank/T/N/layer/phase/mode/op/reset`、`bad_combine_before/after/delta/observed/gap_delta`、`graph_replays_seen/between`、`bad_route_nonzero/len/indices[0:16]`、`token_err[]/nonzero/sum`、`relay_err[]/nonzero/sum`、`capacity_info`、`sync_skipped`、`breakdown_available`、`unavailable[]`、`tensor_sync_ops[]`、`deferred_postprocess` |
| `combine_reads[]` | 每次读取点的轻量快照（环形 K=256，`combine_reads_total`/`combine_reads_truncated`） |
| `max_seen` | `bad_combine`/`bad_route_nonzero`/`token_err_nonzero`/`relay_err_nonzero` 及 `trigger_geometry` |
| `tensor_fields_found` | 运行时探测到的 tensor 来源（如 `cache.token_err` / `buffer._bad_combine` / `unavailable`） |
| `deferred_reads` / `deferred_postprocess[]` / `deferred_events_resolved` | capture/replay 跳过的同步读取计数与下一次 eager 读取后的后处理记录 |

采样点：`combine_begin`（含 side direct 前）、`combine_end`（含 final direct / error_scan 后）、`check_capacity_overflow`（含 `reset=True`）。eager 路径读取 `cache.token_err/relay_err/bad_route` 与 `buffer._bad_combine`；graph capture/replay 路径零 tensor 同步。

## 本机 host-only 自检（不访问 NPU）

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-probe-ext-impl/w1-model-smoke-harness
bash -n npu_w1_model_smoke.sh
python3 -B w1_smoke_decider.py --selftest
python3 -B selftest_w1_model_smoke.py
bash selftest.sh
```

预期末行：`SELFTEST_W1_MODEL_SMOKE_HOST verdict=PASS checks_failed=0`；内部 decider：`SELFTEST_W1_MODEL_SMOKE cases=26 failed=0`（原 17 例 + 8 条 probe-ext 负例/归因例 + 1 条 replay gap 归因例）。本机实测见 `selftest.out`。

## 上传到 NPU 主机（只上传，不运行）

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/w1-model-smoke-probeext-visfix2
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 npu_w1_model_smoke.sh w1_smoke_probe.py w1_model_smoke_launcher.py w1_smoke_decider.py selftest_w1_model_smoke.py selftest.sh root@123.207.203.54:$STAGE/
```

## 只读预检（持窗口锁、建 OUT；不停服、不跑 NPU）

```bash
ssh -p 6020 root@123.207.203.54 \
  'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-model-smoke-probeext-visfix2 && \
   PREFLIGHT_ONLY=1 WIN_ID=w1probeextpre-$(date +%Y%m%d-%H%M%S) bash npu_w1_model_smoke.sh'
```

预期：`PREFLIGHT_ONLY verdict=PASS win=<WIN_ID> <ts>`。

## 正式独占窗口（会停 `ub950-api.service`，trap 恢复）

```bash
ssh -p 6020 root@123.207.203.54 \
  'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-model-smoke-probeext-visfix2 && \
   WIN_ID=w1probeext-$(date +%Y%m%d-%H%M%S) bash npu_w1_model_smoke.sh'
```

证据目录：`$ROOT/w1-model-smoke-probeext-visfix2/out/<WIN_ID>/`（旧 `w1-model-smoke` 与 `w1-model-smoke-probeext` 工作根不被覆盖；`B/probe/rank-{0..7}.json` 含 probe-ext 字段；`B/arm_check.json` 含 `probe_ext_annotations`）。

## 设备判定行模板

```text
W1_PROBE_EXT_ANNOTATION label=B badcombine_source rank=<r> seq=<n> sources=<src> attributed_to=<src> bad_route=<n> token_err=<n> relay_err=<n> delta=<n>
W1_MODEL_SMOKE_ARM label=B verdict=PASS errors=0
ARM_VERDICT label=B verdict=PASS rc=0 cap_pass=8/8
SERVICE_STOPPED <ts> state=inactive npu_ok=8
RESTORE_DONE ok=1 active=active mainpid=<pid> nrestarts=0 npu_ok=8
CACHE_ISOLATION prod_dj_new_total=0 prod_dj_removed_total=0 prod_dj_tmp_new_total=0 prod_dj_tmp_removed_total=0 prod_tilelang_new_total=0 prod_tilelang_removed_total=0 prod_dj_new_tn=0
ISOLATION_VERIFY ok=1
POST_RESTORE_SHA_OK labels=22 mismatches=0
W1_MODEL_SMOKE_WINDOW verdict=PASS win=<WIN_ID> arm=B arm_rc=0 direct=1 seqs=1,2,4,32 out_tokens=4 repeats=1 prod_cache_unchanged=1 verify=1 restore_ok=1 sha256sums=PASS <ts>
```

说明：正常零错误 smoke 不会输出 `W1_PROBE_EXT_ANNOTATION`（仅当 bad_combine/bad_route/token_err/relay_err 非零或 replay gap 时输出）；出现 bad_combine 非零仍按原容量门 FAIL，同时输出分项归因用于定位。详见 `REPORT.md`。
