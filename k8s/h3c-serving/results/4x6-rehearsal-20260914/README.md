# 4x6 rehearsal (24 ranks = 4 pods x 6 GPUs), 2026-09-14 00:43:23 — evidence snapshot while it is still starting up

## why this shape
3x8 needs three nodes with 8 free GPUs; this cluster normally has only two (another line's worker + rotating smoke pods).
24 ranks on 4x6 needs only 6 free per node and every node has >=6.  Rank math: tp_size_per_node = 24//4 = 6
so each pod uses local devices 0..5; attn_tp = 24/3 = 8 (32768 % 8 == 0); 2304/24 = 96 (96 % 32 == 0).

## measured so far
* the 4-pod gang scheduled immediately (leader h3c3, workers h3c0/h3c1/h3c2), 0 restarts;
  the entrypoint rank contract had to be generalised first (it was hard-coded to 0|1|2).
* config validation passes: 'Use dsv4 attention backend ... setting page_size to 256',
  'DP attention is enabled. chunked prefill size is adjusted from 6144 to 2048';
* NO 'not divisible by 24' anywhere -> the attention wall is gone at attn_tp=8;
* with the engram table in HBM the run OOMs on the engram shard itself:
    torch.OutOfMemoryError: Tried to allocate 7.63 GiB. GPU 5 has 31.37 GiB of which 6.59 GiB is free;
    24.78 GiB already in use  =>  engram must go to host RAM for 24 ranks to fit;
* with ENGRAM_HOST_TABLE=1 (layout private, 6 ranks x 7.88 GiB = 47.3 GiB per pod, inside the 64Gi limit):
    'engram host table: dropped the page cache of 35 checkpoint files (229 GiB) before pre-faulting the private shard'
  host memory on h3c0/h3c1/h3c2 grew to ~81 GiB used (44-45 GiB still available), h3c3 ~52 GiB;
  four GPUs on h3c0 then reached 17.3 GiB each (dummy weights loading), no errors, no restarts.

## still unknown at this snapshot
* whether it reaches KV-cache allocation, CUDA-graph capture, HTTP and a token — it is still starting up.
* the real (non-dummy) weight read from 3FS, which is slower and is the actual production path.

---

## Outcome (2026-09-14 00:47): it stops after "Load weight begin", and why that is expected

The run reached `Load weight begin. avail mem=30.75 GB` on all six ranks of the leader pod, then
`engram host table: dropped the page cache of 35 checkpoint files (229 GiB) before pre-faulting the
private shard`, and **then produced no further log line for 28 minutes**:

* leader-node host memory flat at ~54 GiB used over a 90 s sample (not filling);
* scheduler processes alive at ~4 % CPU each, no threads in D state, ~0.2 load average;
* no rank has any checkpoint file open (/proc/<pid>/fd), and each rank had read < 1 GB;
* no error, no restart.

**Root cause (measured, not guessed): the engram host table is built from the REAL checkpoint**, even
under `LOAD_FORMAT=dummy`, and the two engram shards (`model-00047/00048`, 94.6 GiB each) were not on
3FS yet -- they are the last two items of the download. `ls model-00045..48-of-00048.safetensors`
-> No such file. So this rehearsal could not have completed, and it did not fail loudly either.

That also exposed a hole in the entrypoint's precondition, now fixed: it skipped the "all shards
present" check whenever `LOAD_FORMAT != auto`, which is wrong when the host table is on, because that
path reads real shards regardless of the load format. The condition is now
`LOAD_FORMAT = auto OR ENGRAM_HOST_TABLE = 1`.

**What this rehearsal did establish**, all measured:

| claim | status |
|---|---|
| 24 ranks can run as 4 pods x 6 GPUs (needs only 6 free per node) | scheduled on the first try |
| `tp_size_per_node = tp_size // nnodes = 6` -> local devices 0..5 per pod | 6 GPUs per node in use, 2 idle |
| rank contract accepts a 4-pod group | yes (after generalising it from a hard-coded 0|1|2) |
| config validation passes (page_size 256, chunked prefill 6144 -> 2048) | log lines verbatim |
| attention construction no longer fails at attn_tp=8 | **no `not divisible by 24` anywhere** |
| engram in HBM does **not** fit at 24 ranks | OOM: `Tried to allocate 7.63 GiB`, 24.78 GiB in use, 6.59 GiB free |
| host-table path starts and fills host RAM | 47.3 GiB/pod, ~81 GiB node used, no error |
| weight load -> KV -> CUDA graph -> HTTP -> token | **unverified** -- needs the engram shards |

=> The next rehearsal must run **after the download finishes**. Until then, the 4x6 shape is the
production candidate: it removes the "three nodes with 8 free GPUs" requirement that this shared
cluster cannot reliably satisfy.
