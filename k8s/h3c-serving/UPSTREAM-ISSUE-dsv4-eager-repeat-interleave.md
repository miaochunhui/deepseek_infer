# [Bug] DSV4 eager prefill: `repeat_interleave` assertion when `num_tokens` is padded to `attn_tp_size` but `extend_seq_lens` is not

## Environment

- **SGLang build**: preview image `lmsysorg/sglang:dev-dsv41`, pinned by digest
  `sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860`
  (pulled through the registry mirror `m.daocloud.io/docker.io/...`).
  The `dev-dsv41` tag floats, so the digest is what identifies the build. All `file:line`
  references below are relative to this digest; line numbers were checked to match the
  in-container files for every frame that appears in the tracebacks below.
- **Hardware**: 4 nodes x 8x RTX PRO 4500 (sm_120 / compute capability 12.0, 32623 MiB per
  card, no NVLink). The failing deployment used 4 pods x 6 GPUs = **24 ranks**.
- **Model**: DeepSeek-V4.1-Flash checkpoint (MoE), loaded with `--load-format auto`.
- **Parallelism**: `--tp-size 24 --ep-size 24 --nnodes 4 --enable-dp-attention --dp-size 3`,
  i.e. experts at EP=24 and `attn_tp_size = tp_size / dp_size = 8`
  (`python/sglang/srt/runtime_context.py:134-144`).
- **Other launch arguments**: `--chunked-prefill-size 6144`, `--cuda-graph-max-bs-decode 64`,
  `--context-length 131072`, `--mem-fraction-static 0.80`, `--trust-remote-code`.
  No prefill-CUDA-graph arguments were passed.
- **Container env of note**: `SGLANG_SM120_FLASHMLA_BACKEND=triton`,
  `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0`, `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`.
- **Deployment**: one LeaderWorkerSet gang of 4 pods (rank 0 = leader + 3 workers), OpenAI
  server on port 30000.

## Summary

On the **first real prefill/extend forward** after startup, the 24-rank group died with a CUDA
device-side assert inside `torch.repeat_interleave`:

> In `repeat_interleave`, the `output_size` argument (200) must be the same as the sum of the
> elements in the `repeats` tensor (193).

The two numbers are:

- **200** = `positions.shape[0]` after the MLP-sync padding — this is the `num_tokens` that
  `forward_low_ratio_sources` hands to `token_req_indices`
  (`deepseek_v4_backend.py:2752` -> `dsv41_sparse.py:75-77`);
- **193** = `sum(forward_batch.extend_seq_lens)` — the rank's real live token count.

`token_req_indices` documents the invariant it relies on: *"req_pool_indices repeated once per
token of the batch"* (`dsv41_sparse.py:64`), i.e. `sum(extend_seq_lens) == positions.shape[0]`.
The padding path breaks that invariant: `positions` is padded up to `num_tokens`
(`forward_batch_info.py:1550`) while `extend_seq_lens` is padded only up to `bs` with a zero
fill value (`forward_batch_info.py:1574-1585`), so its sum stays at the real token count. The
slice back to the real length happens only **after** the forward
(`forward_batch_info.py:1666-1667`).

The BCG (breakable-CUDA-graph) wrapper slices the inputs to the real length before calling the
backend (`deepseek_v4.py:721-734`, slice at `:730-732`), but the **eager** call site
(`deepseek_v4.py:1841-1847`) does not. On this build, DSV4 prefill runs eager unconditionally
(see "Why it always triggers on this path"), so this is the always-taken path, not a rare
fallback.

## Reproduction

Shape (launch command skeleton, one process per rank):

```bash
python3 -m sglang.launch_server \
  --model-path <DeepSeek-V4.1-Flash checkpoint> \
  --served-model-name deepseek-v4.1-flash \
  --trust-remote-code \
  --tp-size 24 --ep-size 24 --nnodes 4 --node-rank <0..3> \
  --dist-init-addr <leader-host>:20000 \
  --mem-fraction-static 0.80 \
  --context-length 131072 \
  --cuda-graph-max-bs-decode 64 \
  --reasoning-parser auto --tool-call-parser auto \
  --load-format auto \
  --enable-dp-attention --dp-size 3 \
  --chunked-prefill-size 6144 \
  --host 0.0.0.0 --port 30000
```

Observations from our run:

- Startup completed normally: weight load took about 72 s, and **decode** CUDA graph capture
  succeeded on all 24 ranks (`Capture target decode CUDA graph end. elapsed=70.9 s ...`).
- About 4 s after capture ended, the **first real prefill/extend forward** hit the assert.
- In that forward, the per-rank live token count was 193 (`sum(extend_seq_lens)`) while the
  padded `num_tokens` was 200. 193 is not a multiple of 8, and our `attn_tp_size` is 8.
- Positive control: re-running the same deployment with `CUDA_LAUNCH_BLOCKING=1` added to the
  server container env moved the innermost traceback frame from the asynchronous reporting point
  to the actual `repeat_interleave` call site (see Evidence §4). The same `(200, 193)` values
  were reported.

Note for reproducers: the gang restarts/reaps failed pods, so the traceback can disappear with
the pod; in our cluster we recovered it from Loki (`query_range` with LogQL line filters) rather
than `kubectl logs`.

## Evidence

### 1. Assertion text (verbatim, first run)

```
[CUDA_KERNEL_ASSERT] /__w/pytorch/pytorch/aten/src/ATen/native/cuda/Repeat.cu:20: compute_cuda_kernel: block: [0,0,0], thread: [416,0,0]: Assertion failed: `result_size == cumsum_ptr[size - 1]`: Invalid input! In `repeat_interleave`, the `output_size` argument (200) must be the same as the sum of the elements in the `repeats` tensor (193).
```

The same block printed one such line per thread (`thread: [416,0,0]` ... `[511,0,0]`), and the
assert repeated across ranks. A short form without the numbers also appears:
``Assertion failed: `result_size == cumsum_ptr[size - 1]` failed.``

### 2. Timeline (first run; container log time = UTC, node time = UTC+8)

| time (UTC) | event |
|---|---|
| 16:24:58 | `Capture target decode CUDA graph end. elapsed=70.93 s, mem usage=0.91 GB, avail mem=4.70 GB.` on all 24 ranks |
| 16:25:02 | first `[CUDA_KERNEL_ASSERT] ... Repeat.cu:20 ... (200) ... (193).` and `Scheduler hit an exception: Traceback ...` |
| 16:25:02 | `ProcessGroupNCCL ... Process group watchdog thread terminated with exception: CUDA error: device-side assert triggered` |
| 16:25:07 | `Fatal Python error: Aborted` |

Representative capture-end lines (verbatim):

```
[2026-09-14 16:24:58 DP0 TP0 EP0] Capture target decode CUDA graph end. elapsed=70.93 s, mem usage=0.91 GB, avail mem=4.70 GB.
[2026-09-14 16:24:58 DP0 TP1 EP1] Capture target decode CUDA graph end. elapsed=70.91 s, mem usage=0.97 GB, avail mem=4.71 GB.
```

### 3. Traceback, first run (default asynchronous error reporting)

Outer frames (verbatim, abridged to the ones that matter):

```
  File ".../sglang/srt/managers/scheduler.py", line 1937, in event_loop_overlap
    batch_result = self.run_batch(batch)
  File ".../sglang/srt/model_executor/model_runner.py", line 1832, in _forward_raw
    ret = self.eager_runner.execute(
  File ".../sglang/srt/model_executor/runner/eager_runner.py", line 227, in execute
    return self._execute_extend(forward_batch, pp_proxy_tensors)
  File ".../sglang/srt/models/deepseek_v4.py", line 1977, in forward
    q, kv = self._forward_prepare(
```

Innermost frames (verbatim):

```
  File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py", line 1841, in _forward_prepare
    attn_backend.forward_low_ratio_sources(
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py", line 2770, in forward_low_ratio_sources
    self._low_ratio_compress(layer, x, req, pos, forward_batch)
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py", line 2829, in _low_ratio_compress
    self._low_ratio_compress_torch(
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py", line 2996, in _low_ratio_compress_torch
    partner_kv, partner_score = self._low_ratio_pair_partners(
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py", line 3037, in _low_ratio_pair_partners
    (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & ~pad[1:] & ~pad[:-1]
    ~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~
torch.AcceleratorError: CUDA error: device-side assert triggered
Search for `cudaErrorAssert' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
```

`deepseek_v4_backend.py:3037` contains no `repeat_interleave`, and no host synchronization
(`==` / `&` / `~` are elementwise kernels plus one slice assignment), so it is only the point at
which the sticky CUDA error surfaced on the host — not the failing call.

### 4. Traceback with `CUDA_LAUNCH_BLOCKING=1` (positive control, second run)

Adding `CUDA_LAUNCH_BLOCKING=1` to the server container env made every kernel launch synchronous.
The innermost frame moved to the real call site (verbatim):

```
[2026-09-14 16:59:48 DP0 TP0 EP0] Scheduler hit an exception: Traceback (most recent call last):
...
  File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py", line 1841, in _forward_prepare
    attn_backend.forward_low_ratio_sources(
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py", line 2752, in forward_low_ratio_sources
    req = token_req_indices(forward_batch, num_tokens=positions.shape[0])
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py", line 75, in token_req_indices
    return torch.repeat_interleave(
           ^^^^^^^^^^^^^^^^^^^^^^^^
"Search for `cudaErrorAssert' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information."
```

The previously innermost frame `_low_ratio_pair_partners` (`deepseek_v4_backend.py:3037`)
**disappeared**: a LogQL search for `_low_ratio_pair_partners` over the whole crash window
returned `total lines = 0`. The error text changed from `torch.AcceleratorError` to
`cudaErrorAssert` / `device-side assert triggered` because the error is now raised at the
offending launch instead of at the next CUDA API call. No new fault class appeared: no OOM, no
illegal memory access, no new NCCL error. The only other messages were secondary
(`AttributeError: 'NoneType' object has no attribute 'server_args'` after the scheduler died).

### 5. Scope and counts (second run, whole run)

- The assert text appeared **36,547** times, and there was exactly **one** distinct value pair:

  ```
  36547  200 193
  ```

  i.e. no rank ever reported a different `(output_size, sum(repeats))` pair.
- `Scheduler hit an exception` was logged on exactly **8 ranks, tagged DP0 TP0 ... DP0 TP7** —
  which matches `attn_tp_size = 8`. The group as a whole did not survive the event (watchdog
  errors and `Fatal Python error: Aborted`), so the fault took down the full 24-rank group.

### 6. OOM excluded

All four nodes' `dmesg` showed zero "Memory cgroup out of memory" entries after the run started,
and `kubectl get events` contained no `OOMKilling`. The failure mode is an application-level
`Fatal Python error: Aborted`, not an OOM kill. (The container `lastState.exitCode` was **not
observed** — the pods were already deleted — so we do not report a number for it.)

## Root cause

1. **Where the two numbers come from.** For an extend batch, `_pad_inputs_to_size` pads
   `positions` to `num_tokens` (`forward_batch_info.py:1550`) but pads `extend_seq_lens` only to
   `bs`, with `value=dummy_extend_len` where `dummy_extend_len == 0` for a non-draft-extend batch
   (`forward_batch_info.py:1574-1585`). So after padding,
   `positions.shape[0] == num_tokens > sum(extend_seq_lens) == real token count`. The slice back
   to the real length happens after the forward (`forward_batch_info.py:1666-1667`).
   In our run: `positions.shape[0] = 200`, `sum(extend_seq_lens) = 193`.
2. **Where `200` comes from.** `num_tokens` is the padded per-rank token count produced by the
   MLP-sync padding in `prepare_mlp_sync_batch`. In the source there are two paths that can make
   it exceed the real count:
   - `global_num_tokens[i] = ceil_align(global_num_tokens[i], attn_tp_size)`
     (`forward_batch_info.py:1318`, `ceil_align` defined at `utils/common.py:4141-4142`); with
     `attn_tp_size = 8`, `ceil_align(193, 8) == 200`;
   - DP `MAX_LEN` padding forced by the prefill CUDA graph
     (`forward_batch_info.py:1352-1359` -> `:1367-1368` -> `:1374`).

   We could not distinguish these two from our logs (see Open questions). Both are consistent
   with the observed `193 -> 200`.
3. **Where the mismatch is consumed.** `forward_low_ratio_sources` passes
   `num_tokens=positions.shape[0]` into `token_req_indices`
   (`deepseek_v4_backend.py:2752`), which then calls

   ```python
   # python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:75-77
   return torch.repeat_interleave(
       req, forward_batch.extend_seq_lens.to(torch.int64), output_size=num_tokens
   )
   ```

   with `output_size = 200` and `repeats` summing to `193`; `Repeat.cu:20` asserts
   `result_size == cumsum_ptr[size - 1]` and the device-side assert fires.
   The hoisted-metadata branch immediately above (`deepseek_v4_backend.py:2740-2753`) is not
   taken in an eager extend because `low_ratio_req_indices` / `low_ratio_pos_i64` are only
   populated on the prefill-graph path (`deepseek_v4_backend.py:1459-1474`) and refreshed during
   decode (`:2107-2113`).
4. **Why the eager call site is inconsistent with the rest of the code base.** The BCG wrapper
   already does the slice:

   ```python
   # python/sglang/srt/models/deepseek_v4.py:721-734 (excerpt)
   real_num_tokens = forward_batch.num_token_non_padded_cpu
   if real_num_tokens == 0:
       return
   get_attn_backend().forward_low_ratio_sources(
       layer=layer,
       x=x[:real_num_tokens],
       q_lora=q_lora[:real_num_tokens],
       positions=positions[:real_num_tokens],
       forward_batch=forward_batch,
   )
   ```

   while the eager branch passes the padded tensors unchanged:

   ```python
   # python/sglang/srt/models/deepseek_v4.py:1841-1847
   attn_backend.forward_low_ratio_sources(
       layer=self,
       x=x,
       q_lora=q_lora,
       positions=positions,
       forward_batch=forward_batch,
   )
   ```

   The real (unpadded) count is available at both sites as
   `forward_batch.num_token_non_padded_cpu`, which is recorded before padding
   (`forward_batch_info.py:862-869`).
5. **This class of mismatch is handled explicitly elsewhere.**
   `models/kimi_k3.py:2525-2539` documents it verbatim: *"mlp-sync (DP attention OR MoE a2a/EP
   — require_mlp_sync) pads extend batches to a multiple of attn_tp_size
   (prepare_mlp_sync_batch ceil_align), but the attention metadata (qo_indptr / query_start_loc)
   covers only the real tokens ..."* and then trims with
   `num_real = min(int(sum(extend_lens)), num_padded)`.
   `layers/attention/flashattention_backend.py:1008-1025` computes the difference explicitly
   (`padded_extend = int(forward_batch.extend_num_tokens)`,
   `real_extend = int(sum(forward_batch.extend_seq_lens_cpu))`,
   `pad_delta = padded_extend - real_extend`) and compensates for it.
   `forward_batch.extend_num_tokens` is itself assigned the padded
   `num_tokens` on the extend branch (`forward_batch_info.py:1491-1492`), which is exactly the
   `padded` vs `real` split seen here.
6. **Same pattern, second site.** `_low_ratio_index_topk_dense` has the same
   `output_size=num_tokens` construction at `deepseek_v4_backend.py:3193-3197`; it is the same
   root cause and would fire on the same padded batch if reached first. It was not the observed
   failure point in our runs.

## Why it always triggers on this path

- DSV4's prefill CUDA graph is **automatically disabled** on this build:
  `arg_groups/cuda_graph_hook.py:286-289` registers a DSV4 rule, and the resulting log line is
  *"Breakable CUDA graph is incompatible with DeepSeek-V4 ... disabling prefill CUDA graph."*
  (`cuda_graph_hook.py:329-330`). Consequently every real prefill/extend forward runs through
  `EagerRunner._execute_extend` — which is exactly what the captured traceback shows
  (`model_runner.py:1832` -> `eager_runner.py:227`). The eager call site at
  `deepseek_v4.py:1841-1847` is therefore the **only** path taken for real prefill here, not an
  uncommon fallback that happens to be missing the slice.
- The failing condition is arithmetic, not architecture-specific: any extend forward that
  satisfies all three of
  1. eager execution (so the hoisted metadata branch at `deepseek_v4_backend.py:2740-2753` is not
     taken),
  2. `num_tokens > sum(extend_seq_lens)` (padding factor larger than 1: DP `MAX_LEN`, or
     `ceil_align(..., attn_tp_size)` with `attn_tp_size > 1`),
  3. `spec_info is None` (a real prefill rather than draft-extend, so the `extend_seq_lens`
     fill value is 0),

  hits the assert. Requirement (1) is unconditional on DSV4 here, so any real prefill whose
  per-rank live token count is not already a multiple of the padding factor fails — in our case,
  on the very first request.
- For completeness: passing `--disable-prefill-cuda-graph` does not avoid the eager path, since
  the prefill graph is already disabled for this model.

## Suggested fix

Primary (matches the existing BCG wrapper): trim the inputs at the **eager** call site, so that
`positions.shape[0]` and `sum(extend_seq_lens)` agree again:

```python
# python/sglang/srt/models/deepseek_v4.py, in _forward_prepare (currently :1841-1847)
else:
    real_num_tokens = forward_batch.num_token_non_padded_cpu
    if real_num_tokens:
        attn_backend.forward_low_ratio_sources(
            layer=self,
            x=x[:real_num_tokens],
            q_lora=q_lora[:real_num_tokens],
            positions=positions[:real_num_tokens],
            forward_batch=forward_batch,
        )
```

This mirrors `deepseek_v4.py:721-734` and uses the same `num_token_non_padded_cpu` convention
that the file already relies on (recorded at `forward_batch_info.py:862-869`).

Alternative / complementary: restore the invariant at the consumer instead of the call site, by
trimming inside `forward_low_ratio_sources` before `:2752` and making the indexer path
(`deepseek_v4_backend.py:3193-3197`) consistent as well. Changing `token_req_indices` alone
(e.g. deriving `output_size` from `sum(extend_seq_lens)`) would also silence this assert, but the
target-verify branch uses the same `output_size` argument, so it should be reviewed against that
caller before being changed.

Any fix should be checked against the `pad` mask used by the compressor
(`deepseek_v4_backend.py:3002`, `core.raw_out_loc[:num_tokens] == 0`) so that trimming the rows
and the padding bookkeeping stay consistent.

## Workaround

**None found.**

- There is no server flag for this path: `server_args.py` has no `low_ratio` / `low-ratio` /
  `index_topk` / `C4` entry. The only related flags are indirect:
  `--dsv4-prefill-backend` (`server_args.py:1787-1798`), `--cuda-graph-max-bs-prefill`
  (`:1890`), `--cuda-graph-bs-prefill` (`:1906`), `--disable-prefill-cuda-graph` (`:1916`).
- `SGLANG_DSV41_TORCH_PREFILL_INDEXER` (`environ.py:1405`) only gates the ratio-1/2 prefill
  indexer path (`deepseek_v4_backend.py:3120`); it does not reach the compressor call at
  `deepseek_v4_backend.py:2752`, so it is not a workaround.
- Disabling the prefill CUDA graph is not a workaround either: it is already disabled for DSV4
  (`cuda_graph_hook.py:286-289`), and the failure occurs in the eager path.
- The remaining theoretical lever would be the padding mode itself: if `200` comes from the
  prefill-graph-forced DP `MAX_LEN` (`forward_batch_info.py:1352-1359`), removing that
  precondition would fall back to `DpPaddingMode.SUM_LEN`; but if `200` comes from
  `ceil_align(global_num_tokens, attn_tp_size)` (`forward_batch_info.py:1318`), that lever is
  ineffective unless `attn_tp_size == 1`. Since we could not confirm which path produced `200`,
  and our `attn_tp_size` is 8, we did not find a configuration that avoids the crash.

## Open questions

1. **Which padding path produced `200`** — the DP `MAX_LEN` max
   (`forward_batch_info.py:1352-1359`, `:1367-1368`) or
   `ceil_align(global_num_tokens, attn_tp_size)` (`forward_batch_info.py:1318`)? **Unconfirmed.**
   We did not log `attn_tp_size`, `global_num_tokens_cpu`, `len(extend_seq_lens)`,
   `sum(extend_seq_lens)`, `positions.shape[0]` or `num_token_non_padded_cpu` in the failing
   forward. `ceil_align(193, 8) == 200` is consistent with the alignment path, but we have no
   direct measurement that separates the two.
2. **Per-rank values.** We only know that every assert line in the run carried the same
   `(200, 193)` pair, and that the traceback was captured on the 8 ranks DP0 TP0–TP7. Whether the
   other DP groups hit the identical values in the same forward, or only died as a consequence
   (watchdog/abort), is **not confirmed** — we do not have per-rank tensor values.
3. **Minimal reproducer.** The exact request that produced a per-rank live token count of 193 was
   not recorded, and we only ever observed this single value pair. Whether *any* extend whose
   per-rank live count is not a multiple of the padding factor triggers it (as the code suggests)
   is **not measured**.
4. **`page_block_size=64`.** This parameter appears in a separate, unrelated failure of the same
   model on sm_120, and its origin is **unconfirmed** in our notes: the wrapping code lives in the
   `sglang/kernels` package, which is not present in our copy of the tree. Candidate sources we
   found but could not attribute: `mem_cache/deepseek_v4_memory_pool.py:278`
   (`DSV41_INDEX_PAGE_SIZE = 64`), `mem_cache/deepseek_v4_memory_pool.py:1242` (`page_size // 4`),
   and `layers/attention/deepseek_v4_backend.py:132` (`PAGE_INDEX_ALIGNED_SIZE = 64`). It is not
   needed for the root cause above; we list it only as an unresolved environment detail.
5. **Build identification.** `lmsysorg/sglang:dev-dsv41` is a floating tag; we pin the digest
   `sha256:4a5d132a...`. Which upstream commit that digest corresponds to is **unconfirmed** from
   our side. The `file:line` references were verified to match the files inside this digest for
   every frame in the tracebacks (and for the source excerpts quoted above), but we cannot
   confirm they still match current `main`.
6. **Container exit code.** The container's `lastState.exitCode` was never observed (pods were
   already deleted), so the crash is characterized only by `Fatal Python error: Aborted`.

---

## 中文摘要（内部转述用）

- **环境**：`lmsysorg/sglang:dev-dsv41`（digest `4a5d132a…`），4 节点 × RTX PRO 4500（sm120），
  4 pod × 6 卡 = 24 rank，TP 24 + `--enable-dp-attention --dp-size 3`（`attn_tp_size = 8`），
  DeepSeek-V4.1-Flash。
- **症状**：第一次真实 prefill/extend 前向即崩，24 rank 组整体挂掉；
  `repeat_interleave` 断言 `output_size=200` 与 `repeats` 之和 `193` 不符。
- **根因**：MLP-sync padding 把 `positions` 补到 `num_tokens`（200），但 `extend_seq_lens`
  只补到 `bs`、填 0（和仍是 193）；切回真实长度发生在前向之后。BCG 包装
  `deepseek_v4.py:721-734` 切了 `positions[:real_num_tokens]`，**eager** 调用点
  `deepseek_v4.py:1841-1847` 没切，于是 `deepseek_v4_backend.py:2752` 把
  `num_tokens=200` 传给 `dsv41_sparse.py:75` 去 `repeat_interleave` 一个和为 193 的 repeats。
- **阳性对照**：加 `CUDA_LAUNCH_BLOCKING=1` 后，最内层帧从 `:3037`（异步上报点，整 run 0 行命中）
  前移到 `dsv41_sparse.py:75`，证明是形状不一致，不是 kernel/内存问题。
- **必然性**：DSV4 的 prefill CUDA graph 被自动关闭（`cuda_graph_hook.py:286-289`），真实
  prefill 只能走 eager，所以只要有 padding 差值就必炸，不是罕见路径。
- **workaround**：无。没有 `low_ratio`/`index_topk`/`C4` 开关；
  `SGLANG_DSV41_TORCH_PREFILL_INDEXER` 够不到 `:2752`。
- **未确认（已在 Open questions 标注）**：200 究竟来自 DP `MAX_LEN` 还是
  `ceil_align(·, attn_tp_size)`；其他 16 个 rank 的逐 rank 数值；最小复现请求；
  `page_block_size=64` 的来源；digest 对应的上游 commit。
