# DP-attention rehearsal — the TP=24 geometry wall is not a wall

**Run:** 2026-09-13 22:4x–22:5x, `manifests/14-dummy-rehearsal-lws.yaml` (3 nodes × 8 GPUs,
`LOAD_FORMAT=dummy`) plus `ATTN_DP_SIZE=3`.

## What changed vs the previous rehearsal

The previous run died during model construction on every rank:

```
deepseek_v4.py:865  self.wq_b = ColumnParallelLinear(...)
linear.py:365       divide(self.output_size, tp_size)
AssertionError: 32768 is not divisible by 24
```

Adding `--enable-dp-attention --dp-size 3` (with `--tp-size 24`, which in this build is the **world**
size) makes `attn_tp_size = tp_size / dp_size = 8`, and `32768 % 8 == 0`, so the construction-time
division that killed the previous run should no longer fire.

**What is actually measured, and what is not** (this distinction is the whole point of this file):

* MEASURED: without dp-attention, construction dies with `AssertionError: 32768 is not divisible by 24`
  (saved log: `../dummy-rehearsal-20260913/leader-failure.log`).
* MEASURED: **with** dp-attention the run dies *earlier*, in `check_server_args`, on a different
  assertion (`chunked_prefill_size must be divisible by page_size`). `check_server_args` runs inside
  `entrypoints/engine.py:1076 _launch_subprocesses`, i.e. **before** model construction — so this run
  never reached construction either.
* NOT MEASURED: that construction passes at `attn_tp=8`. It is a source-level expectation:
  `attn_tp_size = tp_size // dp_size` (`runtime_context.py:143-144`) and `wq_b` is built with
  `attn_tp_size` (`deepseek_v4.py:871-872`), so `32768 % 8 == 0`. **A run that gets past
  `check_server_args` is still owed** — that is the next rehearsal, and it is cheap (~2 min to the
  point where the previous failure appeared).

So the earlier conclusion "constraint C means TP ≤ 8 and therefore this cluster cannot serve it"
is, at minimum, imprecise: constraint C constrains the *attention* parallelism, and attention
parallelism is `tp_size / dp_size`, not `tp_size`. The engram table, by contrast, shards over the
**world** `tp_size` (7.88 GiB/card at 24 ranks), which is what makes 24 ranks attractive at all.
Whether 24 ranks then *works* is exactly what the next rehearsal decides.

## The next assertion, and the exact fix (from the pinned source)

```
arg_groups/validation_hook.py:105
AssertionError: chunked_prefill_size must be divisible by page_size
```

Two facts from the pinned image decide it (both confirmed by two independent read-only passes over
the image source):

1. **`page_size` is forced to 256 for this model.** `arg_groups/model_overrides/deepseek_v4.py`
   registers for `DeepseekV4ForCausalLM` and declares `{"attention_backend": "dsv4", "page_size": 256}`
   (`:48`, `:58`). Model-override *declarations* take precedence over the caller's value, so passing
   `--page-size` on the command line is dead input. The GPU default (`_page_size_default` → 1) and the
   MLA snap table (flashmla 64 / cutlass 128 / trtllm 16-128 / hpc_ops 64) never apply here.
2. **`chunked_prefill_size` is divided by `dp_size` before validation.**
   So the value passed on the command line must be a multiple of `dp_size × page_size = 3 × 256 = 768`.
   That is why the first attempt with `--chunked-prefill-size 8192` still failed:
   8192 / 3 = 2730, and 2730 % 256 = 170. Valid values: 6144 (→2048/rank), 12288 (→4096), 24576 (→8192).
   The *unpinned* default is also invalid on these cards: the <35 GiB tier's 2048 resolves to 682.

Expected confirming log lines after a launch with `--chunked-prefill-size 6144`:

```
Use dsv4 attention backend for DeepseekV4ForCausalLM, setting page_size to 256.
DP attention is enabled. chunked prefill size is adjusted from 6144 to 2048.
```

## Where the retry stands

The retry with `CHUNKED_PREFILL=6144` was **not observed**, because the gang never scheduled:

```
Warning FailedScheduling volcano Pod vllm-v41-serving/v41f-flash-dummy-0 can possibly be assigned to
h3c3, once minAvailable is satisfied
```

`threefs-smoke/gpu-fe-worker-56c7b897d9-77rn6` (a 1-replica Deployment of another line, RollingUpdate)
was holding one GPU on **h3c1** during the attempt, leaving 7 of 8 free there. The 3×8 gang is
all-or-nothing, so it stays Pending. h3c0 and h3c3 were fully free.

⇒ The rehearsal (and therefore the real deployment) needs **h3c0, h3c1 and h3c3 to each have 8 free
GPUs at the same moment**. `tools/preflight_v41f.sh` reports exactly this; today the blocker is another
line's worker pod, not our configuration.

## What is still unverified

* The run has never reached KV-cache allocation, CUDA-graph capture, HTTP or a token — with
  `LOAD_FORMAT=dummy` or otherwise. Construction passing is **not** serving.
* The HBM budget of the hybrid is tight: engram in HBM at 24 ranks is ≈19.8 GiB/card of weights
  against a `mem-fraction-static 0.80` static budget of ≈25.5 GiB/card, i.e. ≈5.7 GiB/card for KV.
  Moving engram to host RAM (`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, layout `private`) would free
  ~7.9 GiB/card but needs ~63 GiB/node of pinned host memory and a pod memory limit above the current
  64Gi.
* `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` defaults to **off** (`0` in the entrypoint), and the
  `shared` layout is unusable across 3 nodes (it passes a memfd through
  `/proc/<rank0_pid>/fd`, requiring one PID namespace), so any host-table branch must pin
  `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=private`.

---

## Addendum (2026-09-13 23:5x): why the 2-node test was invalid, and what is now settled

A 2-node attempt (`manifests/15-dummy-rehearsal-2node.yaml`, 16 ranks) was run to answer the
construction question on the two nodes that were free.  It failed twice, and **both failures were the
variant's fault, not the platform's**:

1. First attempt left the entrypoint's default `TP_SIZE=24` while starting only 16 ranks.  In this build
   `tp_size_per_node = tp_size // nnodes` (`engine.py:1851`, and the DP controller does the same at
   `data_parallel_controller.py:627`), so the launcher enumerated ranks 12..23 for the second pod, whose
   `gpu_id = tp_rank % 12` reached 8..11 inside a pod that exposes 8 devices →
   `torch.AcceleratorError: CUDA error: invalid device ordinal`.  The rank→device mapping itself is
   correct in **both** the plain and the DP-attention launcher (`gpu_id = base_gpu_id +
   (tp_rank % tp_size_per_node) * gpu_id_step`, `engine.py:875-879` and
   `data_parallel_controller.py:674`), so this is not a platform defect.
2. Second attempt set `--tp-size 16 --ep-size 8` and died in construction on
   `ValueError: Weight output_partition_size = 144 is not divisible by weight quantization block_n = 32`.
   That is **constraint B, and it binds `tp_size`, not `ep_size`**: `output_partition_size =
   moe_inter_dim / tp_size = 2304 / 16 = 144`.  Since 16 does not divide 72, **no 16-rank shape can
   satisfy B** (the valid tp values are the divisors of 72: 1,2,3,4,6,8,9,12,18,24,36,72).

So the 2-node route was dead before it started, and the remaining unknowns can only be exercised by the
real shape.  What the three constraints now say about it:

| constraint | binds | 3-node shape (`--tp-size 24 --dp-size 3 --ep-size 24`) |
|---|---|---|
| A vocab 129280 | TP | satisfied for every power-of-two TP; patch makes it moot |
| B FP8 block_n=32 | **`tp_size`** (`moe_inter_dim / tp_size`) | 2304/24 = 96, 96 % 32 = 0 ✓ |
| C attention 32768 | **`attn_tp_size = tp_size / dp_size`** | 24/3 = 8, 32768 % 8 = 0 ✓ |
| engram shard | world `tp_size` | 189.13/24 = 7.88 GiB/card ✓ |
| rank→device map | `tp_size // nnodes` | 24/3 = 8 → local devices 0..7 per pod ✓ |

⇒ The production shape is consistent on paper, and **the decisive rehearsal is the 3-node one**
(`manifests/14-dummy-rehearsal-lws.yaml`, now with `ATTN_DP_SIZE=3` and `CHUNKED_PREFILL=6144`), which
needs h3c0/h3c1/h3c3 to each have 8 free GPUs.  It has not run yet: h3c1 is short one GPU because
`threefs-smoke/gpu-fe-worker` (another line's Deployment) holds it.
