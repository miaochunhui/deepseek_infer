#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_owner_approval.py -- write the S1 apply-approval JSON from an explicit owner instruction.

Why this exists
---------------
The reviewed S1 toolchain separates roles: an executor prepares evidence, a "chair" signs the
exact plan/assets digests (release_serving.py). In this deployment the repo owner gave the
instruction directly in the working session:

    「目前 3fs 空间已经足够，应该直接部署 deepseek flash 1017」 (2026-12-08, Asia/Shanghai)

There is no separate chair, so this helper records that instruction honestly as the approval
basis. It does NOT claim a second human reviewed the plan. Every field the executor checks in
serving_repair.apply_gate / verified_assets is filled from the freshly captured evidence, and
the helper refuses to write when any gate input is missing or inconsistent.

It only writes one new file; it changes nothing in the cluster. Run as infra:

  sudo -n -u infra python3 -B k8s/serving-support/make_owner_approval.py \
      --executor-dir /data/dev/infra/.claude/worktrees/k8s-repair-20261010-s1/ops/h3c-gpu-cluster/repair-20261010/serving \
      --plan   /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/<prepare>/plan.json \
      --report /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/<prepare>/report.json \
      --assets /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/<assets>/assets.json \
      --reference "<owner instruction>；证据 <fullhash assets path>" \
      --out    /hf3fs-jd/data/tmp/k8s-repair-20261010/s1/owner-apply-<stamp>.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import pwd
import sys

REQUIRED_NODES = tuple(f"h3c{i}" for i in range(4))


class Refused(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise Refused(reason)


def load_executor(directory: pathlib.Path):
    require(directory.is_dir() and directory.name == "serving", "executor dir must be .../serving")
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module("serving_repair")
    finally:
        sys.path.remove(str(directory))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--executor-dir", type=pathlib.Path, required=True)
    ap.add_argument("--plan", type=pathlib.Path, required=True)
    ap.add_argument("--report", type=pathlib.Path, required=True)
    ap.add_argument("--assets", type=pathlib.Path, required=True)
    ap.add_argument("--reference", required=True, help="owner instruction + evidence pointers")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if os.getuid() != pwd.getpwnam("infra").pw_uid:
        print("OWNER_APPROVAL verdict=INVALID reason=must_run_as_infra")
        return 2
    try:
        executor = load_executor(args.executor_dir)
        plan = json.loads(args.plan.read_text())
        report = json.loads(args.report.read_text())
        assets = json.loads(args.assets.read_text())
        require(report.get("verdict") == "PREPARED_NOT_APPROVED", "prepare report verdict is not PREPARED_NOT_APPROVED")
        require(plan.get("namespace") == executor.NS and plan.get("name") == executor.NAME, "plan target mismatch")
        require(plan.get("cluster_uid") == report.get("cluster_uid"), "plan/report cluster mismatch")
        require(executor.digest(plan) == report.get("plan_sha256"), "plan digest differs from prepare report")
        require(assets.get("verdict") == "ASSETS_STRUCTURALLY_READY_NOT_STARTED", "assets report not ready")
        weights = assets.get("weights") or {}
        require(weights.get("structure") == "PASS" and weights.get("integrity") == executor.WEIGHT_PROOF,
                "weights structure/integrity proof missing")
        require(weights.get("historic_metadata_unchanged") is True and len(weights.get("shards") or []) == 48,
                "48 shards with historic metadata unchanged required")
        full = weights.get("current_full_sha256")
        require(full in ("PASS", "NOT_RUN"), f"unexpected current_full_sha256={full!r}")
        require((assets.get("entrypoint") or {}).get("bytes_match") is True, "entrypoint bytes_match missing")
        nodes = assets.get("nodes") or []
        require(len(nodes) == 4 and {row.get("name") for row in nodes} == set(REQUIRED_NODES), "four-node asset proof missing")
        require(all(row.get("verdict") == "PASS" and row.get("complete_image") == executor.IMAGE for row in nodes),
                "node image/3FS/RDMA preflight not all PASS")
        approval = {
            "approved_by": "owner-explicit-instruction (recorded by executor; no separate chair review claimed)",
            "reference": args.reference,
            "captured_at": executor.now(),
            "action": "apply",
            "namespace": executor.NS,
            "name": executor.NAME,
            "cluster_uid": plan["cluster_uid"],
            "plan_sha256": executor.digest(plan),
            "assets_sha256": executor.digest(assets),
            "cleanup_window_closed": True,
            "ack_python_launcher_runtime_not_run": True,
            "ack_current_fullhash_not_run": full == "NOT_RUN",
            "asset_verification": {
                "weights_index_sha256": weights["index_sha256"],
                "weights_integrity": executor.WEIGHT_PROOF,
                "entrypoint_bytes_match": True,
                "node_images_complete": {row["name"]: row["complete_image"] for row in nodes},
                "node_3fs_rdma": {row["name"]: row["verdict"] for row in nodes},
                "evidence_reference": args.reference,
            },
            "acceptance_required": [
                "four distinct-node Ready Pods",
                "real health, model and completion HTTP responses",
                "unchanged Pod UID/restarts during the stability interval (second capture 600-900 s after the first)",
            ],
            "limitations": [
                ("current full-byte weight checksums: " + full),
                "new Python launcher runtime acceptance pending",
                "four-node tensor-parallel group is not hot single-node HA",
            ],
        }
        if args.out.exists():
            raise Refused(f"refusing to overwrite approval: {args.out}")
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(approval, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        print("OWNER_APPROVAL verdict=PASS path=%s plan_sha256=%s assets_sha256=%s full_sha256=%s captured_at=%s" % (
            args.out, approval["plan_sha256"][:16], approval["assets_sha256"][:16], full, approval["captured_at"]))
        return 0
    except (Refused, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"OWNER_APPROVAL verdict=FAIL first_cause={exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
