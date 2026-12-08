# Coordinated Kubernetes Repair

All commands use the existing `sudo -n -u infra` identity. Evidence belongs in
`/hf3fs-jd/data/tmp/k8s-repair-20261010/`; existing evidence is never replaced.
Flash execution workers remain disabled.

`coordinator.py --out <new-file>` collects a sanitized live snapshot of nodes,
Pods, workloads, Services, EndpointSlices, CronJobs, Jobs, API readiness and
etcd endpoint health. `CAPTURED` is not a health PASS. The embedded `captured_at`
is authoritative, not the human-chosen filename.

`test_coordinator.py` exercises the real atomic writer, canonical 3FS path,
legitimate empty backends and malformed-input refusal. Existing evidence is
preserved even if another writer appears after the initial existence check.

`release_cleanup.py` writes a principal approval for one already-reviewed S4
plan digest. It requires explicit acknowledgment of the no-submission window
and the non-restorable Pod history. It never deletes or restarts anything.
The executor separately checks live identity, age, owner, new admissions and
UID/resourceVersion preconditions. Receipt creation is not cleanup completion.

Business recovery requires independent evidence, not suspended CronJobs,
deleted failure records, empty endpoint lists or relaxed documented targets.
Retired workloads require an explicit lifecycle decision. NodePort existence
alone proves neither public exposure nor permission to break client contracts.

`release_serving.py` binds the chairman's serving decision to one exact S1
candidate, fresh asset preflight and explicit cleanup closure. It refuses while
a cleanup executor is present. It writes a receipt, never creates resources.
Structural/history checksum proof and an unrun Python launcher are explicitly
acknowledged, not relabeled as full-byte or runtime acceptance. S1 must still
recheck live capacity and perform real HTTP/stability acceptance after create.
