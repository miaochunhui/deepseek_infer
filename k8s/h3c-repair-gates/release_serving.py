#!/usr/bin/env python3
"""Issue the chairman's exact, reviewed resident-serving recovery receipt.

This writes evidence only. The S1 executor still rechecks live resources before
creating the approved group. Structural/history checks are not full-byte or
runtime acceptance. Existing Service, PVC, weights and entrypoint are preserved.
"""

import argparse
import datetime as dt
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

from coordinator import EVIDENCE_ROOT, atomic_write


def load(path):
    return json.loads(Path(path).read_bytes())


def load_executor(directory):
    directory = Path(directory).resolve()
    source = directory / "serving_repair.py"
    if not source.is_file() or directory.name != "serving":
        raise ValueError("explicit S1 executor directory required")
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module("serving_repair")
    finally:
        sys.path.remove(str(directory))


def cleanup_idle(window):
    stamp = dt.datetime.fromisoformat(window["at"])
    if stamp.tzinfo is None:
        raise ValueError("cleanup closure timestamp lacks timezone")
    age = (dt.datetime.now(dt.timezone.utc) - stamp).total_seconds()
    if not 0 <= age <= 900:
        raise ValueError("cleanup closure is stale or future")
    if (window.get("verdict") != "NO_CLEANUP_IN_FLIGHT"
            or window.get("cleanup_window") != "CLOSED_BY_CHAIRMAN"
            or window.get("cleanup_pids") != []
            or window.get("new_apply_allowed") is not False):
        raise ValueError("cleanup window is not explicitly closed")
    check = subprocess.run(
        ["pgrep", "-f", r"^.*python3.*residue\.py --apply"],
        capture_output=True, text=True, check=False,
    )
    if check.returncode != 1:
        raise ValueError("cleanup process present or process check failed")


def approval_for(executor, plan, report, assets, reference):
    proof = {
        "approved_by": "chairman",
        "reference": reference,
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "action": "apply",
        "namespace": executor.NS,
        "name": executor.NAME,
        "cluster_uid": plan["cluster_uid"],
        "plan_sha256": executor.digest(plan),
        "assets_sha256": executor.digest(assets),
        "cleanup_window_closed": True,
        "ack_python_launcher_runtime_not_run": True,
        "ack_current_fullhash_not_run": True,
        "asset_verification": {
            "weights_index_sha256": assets["weights"]["index_sha256"],
            "weights_integrity": executor.WEIGHT_PROOF,
            "entrypoint_bytes_match": assets["entrypoint"]["bytes_match"],
            "node_images_complete": {
                row["name"]: row["complete_image"] for row in assets["nodes"]
            },
            "node_3fs_rdma": {
                row["name"]: row["verdict"] for row in assets["nodes"]
            },
            "evidence_reference": reference,
        },
        "acceptance_required": [
            "four distinct-node Ready Pods",
            "real health, model and completion HTTP responses",
            "unchanged Pod UID/restarts during the stability interval",
        ],
        "limitations": [
            "current full-byte weight checksums not rerun",
            "new Python launcher not yet runtime-accepted",
            "four-node tensor-parallel group is not hot single-node HA",
        ],
    }
    executor.fresh(plan)
    executor.verified_assets(assets, report, proof)
    executor.apply_gate(report, plan, proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor-dir", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--cleanup-closure", required=True, type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ack-structural-not-fullhash", action="store_true")
    parser.add_argument("--ack-runtime-validation-required", action="store_true")
    args = parser.parse_args()
    if not args.ack_structural_not_fullhash or not args.ack_runtime_validation_required:
        parser.error("chairman must explicitly acknowledge both unrun validations")
    target = args.out.resolve()
    if not target.is_relative_to(EVIDENCE_ROOT / "coordinator") or target.exists():
        parser.error("output must be a new coordinator evidence file")
    for path in (args.plan, args.report, args.assets, args.cleanup_closure):
        if not path.resolve().is_relative_to(EVIDENCE_ROOT):
            parser.error("inputs must be existing repair evidence on 3FS")
    raw = args.plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.expected_plan_sha256:
        raise ValueError("reviewed plan bytes changed")
    executor = load_executor(args.executor_dir)
    plan, report, assets = json.loads(raw), load(args.report), load(args.assets)
    if plan["objects"] != executor.candidate(args.repo):
        raise ValueError("reviewed candidate differs from executor/repository")
    cleanup_idle(load(args.cleanup_closure))
    proof = approval_for(executor, plan, report, assets, str(args.assets.resolve()))
    proof["cleanup_closure"] = str(args.cleanup_closure.resolve())
    proof["reviewed_plan_file_sha256"] = args.expected_plan_sha256
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, (json.dumps(proof, sort_keys=True, indent=2) + "\n").encode())
    print(f"SERVING_RELEASE verdict=AUTHORIZED_NOT_EXECUTED "
          f"at={proof['captured_at']} path={target}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"SERVING_RELEASE verdict=FAIL cause={error}", file=sys.stderr)
        sys.exit(2)
