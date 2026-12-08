# S1 Resident V4.1 Recovery

This directory implements a controlled restoration candidate, not a successful
production deployment. Never create resources while the chair has not explicitly
closed the S4 cleanup window. Historical W4A16 retirement is not authorization to
cancel resident inference. V4.1 was intentionally stopped for resource release;
the current restoration request is new authorization subject to chair release.

## Scope And Evidence Semantics

- Restore the same V4.1 weights and pinned SGLang image, four Pods x six GPU,
  128 CPU and 320Gi host RAM total. No new model, old W4A16 or 32-GPU revival.
- Create only LWS and PodGroup `vllm-v41-serving/v41f-flash-serving`, plus immutable
  ConfigMap `vllm-v41-serving/v41f-repair-python-launcher`. The latter replaces
  the historical shell/inline-Python launch with a reviewed Python file. Its
  runtime has not been tested; the chair must explicitly approve this target.
- Preserve existing Service, original entrypoint ConfigMap, PV/PVC, quota and
  weights. No Service/NodePort/DB changes, deletion of old Pods or shared ledger.
- `STRUCTURAL_CHECKSUM_CACHE_UNCHANGED` means 48 shard headers/offsets/file sizes
  match the index; size/mtime match historical SHA256 cache; small config/tokenizer
  files match historical checksums. It does not mean current full-byte hash PASS.
  `current_full_sha256=NOT_RUN` requires explicit chair acknowledgment. An optional
  full-byte scan exists but is not part of the default preflight.
- `entrypoint.bytes_match=true` means all retained ConfigMap payload hashes equal
  repository payload hashes. `runtime_execution=NOT_RUN` remains until startup
  and response acceptance. Approval must never claim unmeasured runtime PASS.
- Each node must have complete/unpacked pinned image, 3FS FUSE weight mount,
  matching index hash and active RDMA. The candidate uses imagePullPolicy Never.

## Preparation And Release

Run these from the S1 worktree as infra. Each output directory must be new;
existing evidence is never overwritten. Test fixtures use CPU and fake API only.

```bash
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/test_serving_repair.py
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/preflight_assets.py --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/assets-release-01
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/serving_repair.py prepare --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/prepare-release-01
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/ha_assessment.py --capture /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/prepare-release-01/report.json --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/ha-release-01
```

`prepare` produces plan.json with exact objects, cluster UID, retained identities,
content hashes/specs, Service preimage and budget. report.json exposes canonical
plan/object digest and launcher source SHA256. It makes no production changes.

The chair-issued approval JSON must bind `plan_sha256` and `assets_sha256` using
the canonical JSON digest in `serving_repair.digest`, not the pretty file SHA256.
Required fields: captured_at with timezone, approved_by, reference, action=apply,
cluster_uid, namespace=vllm-v41-serving, name=v41f-flash-serving,
cleanup_window_closed=true, ack_current_fullhash_not_run=true when applicable,
ack_python_launcher_runtime_not_run=true. `asset_verification` requires
weights_index_sha256, weights_integrity=STRUCTURAL_CHECKSUM_CACHE_UNCHANGED,
entrypoint_bytes_match=true, node_images_complete mapping each h3c0..3 to IMAGE,
node_3fs_rdma mapping each h3c0..3 to PASS, and evidence_reference. Reports and
approval must be <=300 seconds old; re-capture and re-approve stale evidence.
Approval files are an operational check, not authentication or a security sandbox.
S1 must not fabricate chair approval. The plan digest covers the new launcher.

After explicit chair release only, apply with the exact approved file:

```bash
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/serving_repair.py apply --plan /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/prepare-release-01/plan.json --assets /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/assets-release-01/assets.json --approval /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/chair-apply-01.json --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/apply-release-01
```

The tool checks fresh cluster capacity, competing pending GPU requests, namespace
emptiness, retained drift, quota/PVC/CM, then server dry-run before three creates.
Any error stops with first cause, exit code, journal and partial mutation marker.
Receipt persists before/after each create with returned UIDs. Ambiguous response
retains inflight and blocks blind rollback; reconcile exact created UID first.
No automatic retry. CREATED_NOT_ACCEPTED is not serving success.

## Acceptance And Rollback

After the group has loaded, and only after chair release for synthetic HTTP:

```bash
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/accept_serving.py --chair-released-http --receipt /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/apply-release-01/receipt.json --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/http-release-01
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/accept_serving.py --chair-released-http --receipt /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/apply-release-01/receipt.json --previous /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/http-release-01/acceptance.json --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/http-release-02
```

Run the second capture 600..900 seconds after the first, not immediately. Requires
actual LWS receipt UID, four Running/Ready Pods on distinct nodes, zero restarts,
six GPU/Pod, Service endpoint actual leader UID, health/model HTTP and a bounded
real completion with correct model, nonempty answer and positive token usage.
The same Pod UID/placement/restart set must persist between both captures.
This checks only two instants, not continuous monitoring; no resident sentinel
has been installed. Longer prompts, context limits and concurrency remain untested.

`observe_startup.py --receipt <creation-receipt> --out <new-S1-dir> --watch`
persists bounded log tails, Pod states and UID sets every10 seconds, stopping on
restarts/termination/UID replacement or a600-second observation budget. It never
restarts or retries deployment. Configuration bodies are omitted from sanitized
logs. `capture_runtime.py` with the same receipt/output arguments captures real
Pod-scoped cgroup memory.current/peak/max/events/stat and CPU counters plus the
assigned GPU memory/utilization. A near-limit peak is not by itself an OOM;
inspect oom_kill and anon/file/shmem before attributing failure.

`check_patch_assembly.py --out <new-S1-dir>` executes actual retained loader/trim
payloads in a separate CPU fixture process, verifies install and padded-row trim,
and rejects an unknown-shape mutation. Vocab source replacement/readback is also
executed against an explicit fixture. This is patch assembly evidence, not real
SGLang/CUDA runtime validation. `verify_sources.py --out <new-S1-dir>` compiles
all Python sources without bytecode and uses the existing secret shape scanner
and existing admin credential bytes only in memory; output never reveals values.

Rollback needs a separate fresh chair approval with action=revert, same plan
digest/cluster/target and cleanup_window_closed. Resolve every created UID before
any DELETE; UID/resourceVersion preconditions reject replacement/race. Delete the
whole LWS first, then PodGroup, then only this new launcher ConfigMap. Never delete
individual Pods or original retained ConfigMap. Partial rollback failure leaves
journal; do not retry by name or force. A lost inflight response is a manual
reconciliation blocker, not license to delete an untracked resource.

```bash
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/serving_repair.py revert --plan /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/prepare-release-01/plan.json --receipt /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/apply-release-01/receipt.json --approval /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/chair-revert-01.json --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/revert-release-01
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/serving_repair.py verify-revert --plan /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/prepare-release-01/plan.json --receipt /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/apply-release-01/receipt.json --out /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/revert-verify-01
```

Deletion requested is not rollback acceptance. verify-revert requires namespace
workloads, created LWS/PG/launcher and serving endpoints absent; original Service,
CM/PVC/quota/limits UID/spec/content unchanged; weight index and inventory intact.
It does not claim full weight bytes were hashed. Real production create, response
and revert are NOT_RUN before authorization; unit roundtrip is fixture evidence.

## Chair Tool Delivery

`evidence_report.py --startup <S1-startup-dir> --runtime <runtime.json> --http
<acceptance.json> --out <new-S1-dir>` integrates sanitized stage excerpts,
UID history and Pod-scoped cgroup counters. Missing metrics are not zero.
`build_delivery.py --out <new-S1-dir>` emits delivery.json containing native
apply_patch text, its SHA256, per-file SHA256 keyed by main-relative paths,
target=/data/dev/infra, target_absent and target_before_sha256 preconditions.
It never writes the main tree or changes production. The chair must verify
preconditions and replay through native apply_patch, then verify all file hashes.

## Independent HA Gap

Four-by-six is one four-node distributed group; losing any node breaks service.
Do not label four Pod count as HA. Two pinned TP24 groups need at least48GPU, and
disjoint failure-domain placement plus other budgets. Three-by-eight with spare
is a cold-recovery proposal, not continuous availability. The historical96Gi
trial budget is not a measured minimum. The HA report also reads weight header
bytes to assess a same-model dual-hot TP12/DP3 two-node-pair proposal; lower bounds
are not runtime validation. Any changed shape/ports/budget requires a new reviewed
plan, actual memory/response evidence and single-node failure acceptance. No HA
candidate is deployed by this tool, and the requirement is not waived.
