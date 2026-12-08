# Dummy-weights rehearsal at TP=24 — it fails, and the failure is not about weights

**Run:** 2026-09-13 21:36–21:47, `manifests/14-dummy-rehearsal-lws.yaml` (3 nodes × 8 GPUs,
`LOAD_FORMAT=dummy`), while the real checkpoint was still downloading.
**Purpose:** exercise the serving path (24-rank dist init, memory footprint of the real tensor
shapes, CUDA-graph capture, HTTP, token loop) without needing the 475 GiB checkpoint.
**Outcome:** it never got that far. **Model construction fails on every rank**, deterministically,
about 2 minutes into each attempt; the container crash-loops (`restartCount` climbing 1→5).

## The failure

`results/dummy-rehearsal-20260913/leader-failure.log` (leader pod, verbatim):

```
  File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py", line 865, in __init__
    self.wq_b = ColumnParallelLinear(
  File "/sgl-workspace/sglang/python/sglang/srt/layers/linear.py", line 365, in __init__
    self.output_size_per_partition = divide(self.output_size, tp_size)
  File "/sgl-workspace/sglang/python/sglang/srt/distributed/utils.py", line 55, in ensure_divisibility
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
AssertionError: 32768 is not divisible by 24
```

`LOAD_FORMAT=dummy` is irrelevant to this path: the assertion is raised while *building* the
attention layer, before any weight is read. The real run would hit exactly the same wall.

## Why 32768 (this is a third constraint, not in the handoff)

From the checkpoint's own `config.json`:

| key | value |
|---|---|
| `num_attention_heads` | 64 |
| `head_dim` | 512 |

`wq_b` output = `num_attention_heads × head_dim` = **64 × 512 = 32768 = 2^15** ⇒ **TP must divide
32768**, i.e. TP must be a power of two.

## Corrected feasible-TP set — and it is the set the original analysis had

| | allowed TP |
|---|---|
| A vocab divisibility (129280) — *patchable, see below* | powers of 2 up to 256, plus 5·2^k, 101·… |
| **B** FP8 block_n=32 on `moe_inter_dim` 2304 | 1,2,3,4,6,8,9,12,18,24,36,72 |
| **C** attention `wq_b` = 32768 = 2^15 | **1,2,4,8,16,32,64,128** |
| **B ∩ C** | **1, 2, 4, 8** |

⇒ max TP = **8** ⇒ 475.24 GiB / 8 = **59.41 GiB of weights per card**, against **31.86 GiB** on
this hardware. **This cluster cannot serve the model.** The original conclusion was right.

## The vocab-pad patch does not change feasibility (corollary)

For every TP that constraint C allows (powers of two ≤ 256), `129280 % TP == 0` holds
(129280 = 2^8 × 5 × 101 — measured for TP = 1,2,4,8,16,32,64,128,256: all true).
So constraint A **never binds on any feasible TP**, and the patch that lifts A is a no-op for
feasibility. It is a correct patch; it is simply not load-bearing here.

## Probe forensics — how "TP=24 construction passes" got into the handoff

The handoff (§2.3) and the published dev doc both say TP=24 model construction was measured to
pass, citing `manifests/13-vocab-pad-probe.yaml` and `grep -c 'is not divisible by' = 0`.
What that probe actually did (read from the manifest):

* ran `--tp-size 24 --ep-size 24 --nnodes 3 …` under `timeout 600`, logging to `/tmp/probe.log`
  **inside a pod that no longer exists** — the log was never copied out, so the claim has no
  durable evidence anywhere in the repo (`grep -rl VOCAB_ASSERT` finds only the manifest);
* its verdict was a single grep for `"is not divisible by"`; the two log lines the handoff quotes
  (`Auto-detected DSV4 routed-expert layout…`, `Hybrid SWA model detected…`) are printed *before*
  the transformer layers are built, so seeing them does not imply construction finished;
* the same probe prints an "--- other errors ---" section that would have shown this assertion.

The likeliest reading: the probe was killed during its 600 s budget before the attention layers
were built, the grep found nothing, and "nothing found yet" was read as "the blocker is gone".
The conclusion needed the one thing the probe never had: **a saved log**.

## What is still open

1. **Hybrid parallelism on this cluster** — attention at TP=8 with experts at EP=24 (and engram
   offloaded to host memory, `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`) is the only shape that could
   fit 24 cards: with engram in host RAM the per-card HBM is ≈13 GiB. It is *unverified*, and the
   repo already records that the `shared` host-table layout needs one PID namespace, so a
   multi-node per-rank layout would have to exist and work. Not attempted.
2. **Other hardware** — 8×80 GB at TP=8 (59.41 GiB/card) is the shape the numbers support; the
   475 GiB download stays useful for that machine.
3. The handoff §2.3 / §6.1 and the published dev doc's correction block are **superseded by this
   file** and were corrected again on 2026-09-13.
