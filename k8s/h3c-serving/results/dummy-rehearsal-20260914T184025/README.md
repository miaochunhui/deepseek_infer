# Rehearsal 2026-09-14 17:48 / 18:40 — the engram host table does not fit the 64Gi pod limit

Two consecutive 4-pod x 6-GPU dummy rehearsals (`tools/rehearse_v41f_dummy.sh`) after the
checkpoint finished downloading. Both were expected to reach `REHEARSAL_ALL_READY`; neither did.
This is the first time the **host-table link** of the chain was exercised with all 48 shards
present, and it is where the chain stops.

## Run 1 — `dummy-rehearsal-20260914T174802` (stock config, `PIN=1` default)

`NO_VERDICT_IN_WINDOW` after the full ~51 min window, then a clean LWS teardown.

* `leader.log` last line, all 6 ranks, 30+ minutes before the window closed:
  `engram host table: dropped the page cache of 48 checkpoint files (475 GiB) before pre-faulting the private shard`
* the three **worker** pods stopped even earlier — their last line is
  `Tokenizer for /3fs/.../weights is still TokenizersBackend after retries with --trust-remote-code`,
  i.e. they never reached `Load weight begin`. Leader and workers are in different phases.
* **not** I/O and **not** compute: `/proc/<pid>/io` `read_bytes` = 36 MB after 25 min, zero open
  checkpoint fds, page-cache atimes of `model-00047/00048` unchanged (13:13 / 16:23), and a
  102-thread wchan census of 83 `futex_do_wait` + 12 `ep_poll` + 6 `poll_schedule_timeout` +
  1 `ib_uverbs_event_read` — every thread asleep, in a lock/collective wait.
* CPU time did advance, but at ~0.2 core, i.e. not the strided pre-fault write
  (`engram.py:_HostTable.__init__` does `np.frombuffer(mm)[::PAGESIZE] = 0`), which is CPU-bound.
* no error, no restart, no OOM message.

## Run 2 — `dummy-rehearsal-20260914T184025` (same shape, `SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=0`)

`PIN=0` was injected into `manifests/17-dummy-rehearsal-4x6.yaml` for this run only and the file was
restored byte-for-byte (`git diff` clean) immediately after the manifest was rendered.

The silent stall turned into a **loud crash loop**, which is what identified the cause:

```
lastReason=OOMKilled exit=137   (restartCount 2 within 3m42s, all four pods)
[10:43:38 DP0 TP0..TP5 EP0..EP5] multimem all-gather disabled because the TP group spans across nodes.
```

## Root cause

The leader container's limit is `memory: 64Gi`, while this shape's engram host table needs
**47.3 GiB per pod** (6 ranks x 7.88 GiB, layout `private`) — and the pod additionally reserves a
**32Gi memory-backed `dshm` EmptyDir**, which is charged to the same cgroup:

* with the default `PIN=1`, `_HostTable.__init__` calls `cudaHostRegister` on 7.88 GiB per rank.
  Locked pages cannot be reclaimed, so when the cgroup reaches its limit the kernel stalls in
  direct reclaim instead of killing the container — the silent hang of run 1;
* with `PIN=0` the pages stay reclaimable, so the same pressure becomes an OOM kill — run 2.

The `model-00047/00048`-missing explanation recorded in `results/4x6-rehearsal-20260914/README.md`
was correct for *that* run but is not the whole story: the shard gate now passes
(`shard precondition ok: 48/48 present`, verbatim in both leader logs) and the host table still
cannot be built. `preflight_v41f.sh` passed with 0 blocking problems on the same weights.

## What is and is not established

| claim | status |
|---|---|
| checkpoint complete: 48/48 shards, 89 files, sha256 == hub manifest | verified by an independent `sha256sum` of `model-00048` |
| shard gate runs and passes with all shards present | verbatim in both leader logs |
| the chain stops at the engram host table, not at config/attention/weights | measured (both runs) |
| the immediate cause is memory: `OOMKilled exit=137` under a 64Gi limit | measured (run 2) |
| KV cache -> CUDA graph -> HTTP -> token | **still unverified** — never reached |

## Next step (not done here)

The shape needs a resource decision: raise the pod memory limit (the node has 125 GiB; ~81 GiB was
in use with the table resident) and/or shrink the memory-backed `dshm`. Both are changes to
`manifests/03-serving-lws.yaml` / `manifests/17-dummy-rehearsal-4x6.yaml`, i.e. to the production
shape, so they were left for an explicit decision rather than applied.

Evidence for the two runs is in this directory and `../dummy-rehearsal-20260914T174802/`.

---

## Addendum (2026-09-14 20:05-20:14): raising the limit does not help -- it is a moving target

Following the user's decision to raise the pod memory limit, five more rehearsals were run. They
refute the "more memory will fix it" hypothesis:

| pod memory limit | outcome | per-rank anon-rss at the kill (kernel OOM report) |
|---|---|---|
| 64Gi | OOMKilled exit=137 | 11.8 GiB x 6 = 70.8 GiB |
| 70Gi | OOMKilled exit=137 | 11.2 GiB x 6 = 67.2 GiB |
| 88Gi | OOMKilled exit=137 | 14.25 GiB x 6 = 85.5 GiB |
| 100Gi (near the node ceiling) | OOMKilled exit=137 | 16.2 GiB x 6 = 97.2 GiB |

Per-rank usage is ~ (limit/6) x 0.97 every time -- linear across four independent points
(11.2/11.67, 14.25/14.67, 16.2/16.67) -- and every run dies at the *same* startup stage
(`multimem all-gather disabled` / `server_args`), with **no python-level error at all**: a pure
cgroup OOM (`constraint=CONSTRAINT_MEMCG`).

=> The engram host-table path allocates host memory *adaptively from the cgroup limit*, not from a
fixed requirement. Whatever the limit is, the ranks consume ~97% of it and are then killed. Tuning
the pod memory limit is a moving target and cannot converge. The physical ceiling is also close:
each node has 117.5 GiB allocatable, and `manifests/00-namespace.yaml` already warned that the host
RAM path "pins 94.42 GiB per node out of 117.50 GiB allocatable -- too tight to be a baseline".

Also run (all OOMKilled, none reaching KV cache / CUDA graph / HTTP / token):
`PIN=1` and `PIN=0` at 70Gi, `PIN=0` at 88Gi and at 100Gi. `SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=0`
only converts the `PIN=1` silent stall into a loud OOM; it does not fix it.

Two corrections to earlier notes in this directory and in HANDOFF section D:
* the `v41f-capacity` quota is **not** a cluster-level object outside this repo -- it is defined in
  `manifests/00-namespace.yaml:58-74`, and its comment still describes the older 3-nodes-x-8-GPUs
  shape; it was never re-sized when the shape became 4 pods x 6.
* "70Gi + PIN=1 no longer OOMKills" was wrong: that run had merely stalled before the allocation peak.

---

## Second addendum (2026-09-14 20:3x): the "adaptive allocation" reading above is WRONG

The table above reads per-rank RSS *measured at the moment the cgroup killed the process*, and
concludes the allocation scales with the limit. That is a tautology: a process killed for filling
its cgroup necessarily has RSS ~= the limit, whatever its real requirement is. The four points
could not have come out any other way.

Checked against the image source (`/tmp/dsv41-img/srt/layers/engram.py`):
`grep -n "MemAvailable|virtual_memory|psutil|mem_get_info|available|sysconf|SC_PHYS|/proc/meminfo"`
has **zero hits**, and the host table size is `n = num_embeddings if shared else self.rows` times
the row width -- a **fixed 7.88 GiB per rank**, independent of available memory. There is no
adaptive sizing to fix.

What the runs do show is the opposite: **higher limits got further.** At 70Gi the tail sat at
`multimem all-gather disabled`; at 88Gi/100Gi it reached `server_args={...}` and
`No chat template found, defaulting to 'string' content format`.

Correct statement of the blocker:

* real host demand per pod is **> 100 GiB**, of which the engram table is only 47.3 GiB
  => ~53 GiB/pod (~8.8 GiB/rank) of non-engram host footprint, not located yet;
* each node has only **117.5 GiB allocatable**, so ~17 GiB above 100Gi is all that is left to try;
* the shape is therefore at the node's capacity edge -- exactly what `manifests/00-namespace.yaml`
  already warned about ("pins 94.42 GiB per node out of 117.50 GiB allocatable -- too tight to be a
  baseline");
* next step is either to profile and cut that ~53 GiB/pod, or to change the shape so each pod needs
  under ~100 GiB. Switching the host-table layout does **not** help: `private` and `shared` hold the
  same total.

---

## Final addendum (2026-09-14 20:2x): the shape does not fit these nodes

Tested the largest limit the nodes will still schedule -- **104Gi** (each node has only 117.5 GiB
allocatable, so anything higher does not fit). Result: **`OOMKilled exit=137` again.**

Every limit tried, with no exception: **64 / 70 / 88 / 100 / 104 GiB -> OOMKilled exit=137**, and
every run died *before the host table finished loading*: the `finish_load` line that reports the real
resident size and huge-page ratio (`engram host table <label>: layout=..., X MiB resident, Y MiB in
huge pages (Z%)`) **never appears in any run** -- `grep -h "engram host table" results/ /tmp/v41f-rehearse-*.log`
finds only the "dropped the page cache" line.

=> host demand for 24 ranks in this shape is **> 104 GiB per pod** against a 117.5 GiB per-node
allocatable, and the cluster has only these four nodes (32 GPUs total), so no more can be added.
This lands back on the first session's conclusion -- **this cluster cannot serve this model**.
dp-attention opened the compute-side constraint C; the host-memory wall was never opened: engram in
HBM OOMs at 24 ranks (`Tried to allocate 7.63 GiB`, 6.59 GiB free), and engram on the host needs
> 104 GiB/pod.

Two hypotheses from earlier in this investigation are refuted here so the next session does not
retry them:

1. "The host table allocates adaptively from the cgroup limit" -- there is no available-memory
   query anywhere in `engram.py` (`grep MemAvailable|virtual_memory|psutil|mem_get_info|sysconf|
   /proc/meminfo` = zero hits) and the table size is fixed by the model's row count; the apparent
   linearity was the tautology "RSS at cgroup-OOM == limit".
2. "MADV_COLLAPSE folding base pages into huge pages doubles memory transiently" -- `_collapse()`
   is called only from `finish_load`, and no run ever reached it (its log line never appears).
   THP policy on all four nodes is `enabled=[madvise] shmem_enabled=[never] defrag=[madvise]`,
   i.e. as the design expects; not a misconfiguration.

---

## Third addendum (2026-09-14 21:5x): the blocker was a `LOAD_FORMAT=dummy` artifact -- D2/D3/D4 withdrawn

cgroup `memory.stat` sampled every 2 s from the rehearsal pod decided it:

* `file` (page cache) stayed at **0.2-2.6 GiB** -- not page cache;
* `anon` dominated, and `anon_thp = 47.2 GiB`, i.e. **the designed engram table (47.3 GiB/pod) to 0.011%**,
  allocated in huge pages exactly as intended;
* the spike takes `anon` from **7.1 GiB to 71.3 GiB in under 20 s**, then the container restarts;
* per-mapping attribution: each rank carries one extra **7.630 GiB non-THP anon VMA** beyond the two
  huge-page table VMAs -- exactly one 16000257x256 tensor's worth at fp16.

Source (`/tmp/dsv41-img/srt/model_loader/weight_utils.py:1675-1680`): for any parameter narrower than
16 bits, `initialize_dummy_weights` does `tmp_param = param.data.to(torch.float16)` and copies back.
`initialize_dummy_weights` is called **only** from the dummy path (`loader.py:1604`).

`manifests/03-serving-lws.yaml` -- the **production** manifest -- has **no `LOAD_FORMAT` env at all**
(`grep -n LOAD_FORMAT` = zero hits), so it uses the entrypoint's real-loading default. Only
`17-dummy-rehearsal-4x6.yaml` sets `LOAD_FORMAT: dummy`.

=> the ~46 GiB/pod (6 ranks x 7.63 GiB) that pushed every rehearsal past 104 GiB **is an artifact of the
rehearsal's own dummy path and does not exist in production**. The "this shape does not fit these nodes"
conclusion is withdrawn.

Reconciling with the domain expert (v41f is 280GB; 3 nodes have 384GB): the tables are 188.8 GiB over
24 ranks (47.2 GiB/node), and the measured plateau after removing the dummy-only temporary is about
**57 GiB/pod** (~228 GiB cluster-wide) -- the same order as 280GB, and it fits. The binding constraint is
per-node/per-pod, not the aggregate. The expert did not miscompute; the host-side table simply was not in
the budget.

Next: the dummy rehearsal existed only because the weights were still downloading. They are now complete
(89/89), so either rehearse with real loading, or go straight to `deploy_v41f.sh --go` (production loads
for real anyway), using the documented `ALLOW_STALE_REHEARSAL=1` escape hatch at gate 2.5 since a dummy
rehearsal can no longer produce an ALL_READY verdict. Pod memory stays at the committed 70Gi
(4x70 = 280 = the whole v41f-capacity quota), which leaves ~13 GiB of headroom against the ~57 GiB
measured demand. Not yet measured: the real loading path itself, including the
`enable_multithread_load` peak noted at `weight_utils.py:1235`.
