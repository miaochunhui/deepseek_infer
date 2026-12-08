#!/usr/bin/env python3
"""Bind the principal's reviewed exact cleanup decision to archived evidence.

This entry writes an authorization receipt only when both operational
acknowledgments are supplied. It does not delete cluster objects or infer
authorization from a successful test. Run only after the principal's review.
"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

from coordinator import EVIDENCE_ROOT, atomic_write


def reviewed_plan(plan_dir, expected_sha256):
    plan_dir = Path(plan_dir).resolve()
    if not plan_dir.is_relative_to(EVIDENCE_ROOT / "s4") or not plan_dir.is_dir():
        raise ValueError("plan outside S4 evidence boundary")
    source = plan_dir / "plan.json"
    if not source.resolve().is_relative_to(plan_dir):
        raise ValueError("plan file escaped evidence directory")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("reviewed plan digest changed")
    plan = json.loads(raw)
    if plan.get("schema") != 1 or not plan.get("delete") or not plan.get("protected_count"):
        raise ValueError("empty targets or protection whitelist")
    for name, expected in plan["files"].items():
        source = plan_dir / name
        if Path(name).name != name or not source.resolve().is_relative_to(plan_dir):
            raise ValueError("unsafe archive filename")
        content = source.read_bytes()
        if not content or hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"archive drift: {name}")
    targets = plan["delete"]
    uids = [row["uid"] for row in targets]
    if len(uids) != len(set(uids)):
        raise ValueError("duplicate deletion UID")
    if any(row["name"].startswith("gpu-fe-retention") or not row["eligible"]
           for row in targets):
        raise ValueError("retention or unreviewed target")
    protected = json.loads((plan_dir / "protected-pods.json").read_bytes())
    if len(protected) != plan["protected_count"] or set(uids) & {r["uid"] for r in protected}:
        raise ValueError("protection whitelist mismatch or overlap")
    return plan, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--confirm-no-submissions", action="store_true")
    parser.add_argument("--ack-nonrestorable-history", action="store_true")
    args = parser.parse_args()
    if not args.confirm_no_submissions or not args.ack_nonrestorable_history:
        parser.error("both principal acknowledgments are required")
    plan_dir = args.plan_dir.resolve()
    target = args.out.resolve()
    if not plan_dir.is_relative_to(EVIDENCE_ROOT / "s4"):
        parser.error("plan outside S4 evidence boundary")
    if not target.is_relative_to(EVIDENCE_ROOT / "coordinator") or target.exists():
        parser.error("authorization must be a new file under coordinator evidence")
    plan, digest = reviewed_plan(plan_dir, args.expected_sha256)
    now = dt.datetime.now(dt.timezone.utc)
    receipt = {
        "approved_by": "chairman",
        "authorization_basis": "user requested all four repairs with parallel agents",
        "plan_sha256": digest,
        "cluster_uid": plan["cluster_uid"],
        "issued": now.isoformat(),
        "expires": (now + dt.timedelta(minutes=12)).isoformat(),
        "idle_seats": ["S1", "S3", "S8"],
        "no_new_submissions": True,
        "ack_nonrestorable_history": True,
        "targets": [
            {k: row[k] for k in ("namespace", "name", "uid")}
            for row in plan["delete"]
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    print(f"CLEANUP_RELEASE verdict=AUTHORIZED_NOT_EXECUTED at={now.isoformat()} "
          f"targets={len(receipt['targets'])} plan_sha256={digest} path={target}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"CLEANUP_RELEASE verdict=FAIL cause={error}", file=sys.stderr)
        sys.exit(2)
