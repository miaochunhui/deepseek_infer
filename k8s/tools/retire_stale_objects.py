#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""retire_stale_objects.py -- retire the two October leftovers that block the S1 apply gate.

Scope (namespace vllm-v41-serving, NOTHING else is touched):
  * podgroup.scheduling.volcano.sh/v41f-flash-serving
      - created 2026-10-10T07:21:13Z by an apply that never completed (no receipt),
        no ownerReferences, phase Inqueue with stale 1 Succeeded / 3 Failed conditions.
  * configmap/v41f-repair-python-launcher (immutable)
      - same creation timestamp; bytes are byte-identical to k8s/serving/runtime_launcher.py
        and are archived by this tool before deletion.

Never touched: Service v41f-flash-openai, EndpointSlice, PV/PVC, ConfigMap v41f-entrypoint,
ResourceQuota, LimitRange, any pod/LWS. No --force, no label selectors, no cascading deletes.

Modes
  --check       (default) read-only: fresh GET of both objects, validate expectations,
                print the plan. rc=0 when the state is ACTIONABLE or already CLEAN.
  --i-confirm   backup live JSON -> server dry-run delete -> delete by -f <backup> (kubectl
                sends the object's UID + resourceVersion as DeleteOptions preconditions)
                -> GET must be NotFound -> final listing. Stops at the first failure.

Evidence: a NEW directory under --evidence-root (default: the S1 evidence root), never
overwritten. Rollback: the backup JSON + its sha256 (objects can be re-created byte-identically;
their UIDs cannot be restored).

Must run as infra: `sudo -n -u infra python3 -B k8s/tools/retire_stale_objects.py ...`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import pwd
import subprocess
import sys

KUBECONFIG = "/home/infra/.kube/h3c-gpu-admin.conf"
NS = "vllm-v41-serving"
PODGROUP = ("podgroup.scheduling.volcano.sh", "v41f-flash-serving")
CONFIGMAP = ("configmap", "v41f-repair-python-launcher")
EXPECTED_CREATED = "2026-10-10T07:21:13Z"
EVIDENCE_ROOT = pathlib.Path("/hf3fs-jd/data/tmp/k8s-repair-20261010/s1")
LAUNCHER_DEFAULT = pathlib.Path(__file__).resolve().parents[1] / "serving" / "runtime_launcher.py"


class Refused(RuntimeError):
    pass


def now() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def kubectl(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    command = ["kubectl", "--kubeconfig=" + KUBECONFIG, "--request-timeout=20s", *args]
    return subprocess.run(command, input=stdin, text=True, capture_output=True, check=False, timeout=180)


def get_obj(resource: str, name: str) -> dict | None:
    cp = kubectl("-n", NS, "get", resource, name, "-o", "json")
    if cp.returncode == 0:
        return json.loads(cp.stdout)
    if "NotFound" in cp.stderr or "not found" in cp.stderr:
        return None
    raise Refused(f"kubectl get {resource}/{name} failed rc={cp.returncode}: {cp.stderr.strip()[:300]}")


def brief(obj: dict) -> dict:
    meta = obj.get("metadata", {})
    out = {"uid": meta.get("uid"), "resourceVersion": meta.get("resourceVersion"),
           "creationTimestamp": meta.get("creationTimestamp"),
           "ownerReferences": len(meta.get("ownerReferences") or []),
           "finalizers": len(meta.get("finalizers") or [])}
    if obj.get("kind") == "PodGroup":
        conds = (obj.get("status") or {}).get("conditions") or []
        out.update(phase=(obj.get("status") or {}).get("phase"),
                   conditions=[f"{c.get('type')}={c.get('status')} reason={c.get('reason')}" for c in conds])
    if obj.get("kind") == "ConfigMap":
        data = obj.get("data") or {}
        out.update(immutable=bool(obj.get("immutable")), data_keys=sorted(data),
                   data_sha256={k: sha(v) for k, v in sorted(data.items())})
    return out


def validate(obj: dict, kind: str, launcher_sha: str) -> None:
    meta = obj.get("metadata", {})
    if meta.get("namespace") != NS:
        raise Refused(f"{kind}: unexpected namespace {meta.get('namespace')!r}")
    if meta.get("creationTimestamp") != EXPECTED_CREATED:
        raise Refused(f"{kind}: creationTimestamp {meta.get('creationTimestamp')!r} != {EXPECTED_CREATED}")
    if meta.get("ownerReferences"):
        raise Refused(f"{kind}: has ownerReferences; refusing to delete an owned object")
    if kind == "PodGroup":
        if obj.get("spec", {}).get("minMember") != 4:
            raise Refused("PodGroup: minMember != 4; not the known leftover shape")
    if kind == "ConfigMap":
        data = obj.get("data") or {}
        if obj.get("immutable") is not True or sorted(data) != ["runtime_launcher.py"]:
            raise Refused("ConfigMap: not the immutable single-key launcher ConfigMap")
        if sha(data["runtime_launcher.py"]) != launcher_sha:
            raise Refused("ConfigMap: runtime_launcher.py differs from k8s/serving/runtime_launcher.py")
        if sorted((obj.get("binaryData") or {})):
            raise Refused("ConfigMap: unexpected binaryData keys")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="read-only plan (default)")
    ap.add_argument("--i-confirm", action="store_true", help="actually delete the two leftovers")
    ap.add_argument("--evidence-root", type=pathlib.Path, default=EVIDENCE_ROOT)
    ap.add_argument("--launcher", type=pathlib.Path, default=LAUNCHER_DEFAULT)
    args = ap.parse_args()
    if os.getuid() != pwd.getpwnam("infra").pw_uid:
        print("RETIRE_STALE_OBJECTS verdict=INVALID reason=must_run_as_infra (sudo -n -u infra)")
        return 2
    if args.check and args.i_confirm:
        print("RETIRE_STALE_OBJECTS verdict=INVALID reason=choose_one_mode")
        return 2
    dry = not args.i_confirm
    launcher_sha = hashlib.sha256(args.launcher.read_bytes()).hexdigest()
    try:
        pg = get_obj(*PODGROUP)
        cm = get_obj(*CONFIGMAP)
        if pg is not None:
            validate(pg, "PodGroup", launcher_sha)
        if cm is not None:
            validate(cm, "ConfigMap", launcher_sha)
        plan = {"at": now(), "mode": "check" if dry else "i-confirm", "namespace": NS,
                "launcher_sha256": launcher_sha,
                "targets": {"PodGroup": brief(pg) if pg else None, "ConfigMap": brief(cm) if cm else None}}
        if dry:
            verdict = "ACTIONABLE" if (pg or cm) else "CLEAN"
            print("LEFTOVER_RETIRE_CHECK verdict=%s podgroup=%s configmap=%s uid_pg=%s rv_pg=%s uid_cm=%s rv_cm=%s launcher_sha256=%s" % (
                verdict,
                "present" if pg else "absent", "present" if cm else "absent",
                (plan["targets"]["PodGroup"] or {}).get("uid"), (plan["targets"]["PodGroup"] or {}).get("resourceVersion"),
                (plan["targets"]["ConfigMap"] or {}).get("uid"), (plan["targets"]["ConfigMap"] or {}).get("resourceVersion"),
                launcher_sha[:16]))
            return 0
        out = args.evidence_root / ("leftovers-retire-" + stamp())
        if out.exists():
            raise Refused(f"evidence dir exists: {out}")
        out.mkdir(parents=True, mode=0o755)
        (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
        retired, already = [], []
        for kind, obj, resource in (("PodGroup", pg, PODGROUP), ("ConfigMap", cm, CONFIGMAP)):
            if obj is None:
                already.append(kind)
                continue
            raw = kubectl("-n", NS, "get", resource[0], resource[1], "-o", "json")
            if raw.returncode != 0:
                raise Refused(f"{kind}: fresh GET failed rc={raw.returncode}")
            body = raw.stdout
            meta = json.loads(body)["metadata"]
            backup = out / (kind.lower() + "-backup.json")
            backup.write_text(body)
            backup.chmod(0o600)
            try:
                dr = kubectl("-n", NS, "delete", "-f", str(backup), "--dry-run=server", "-o", "name")
                if dr.returncode != 0:
                    raise Refused(f"{kind}: server dry-run delete failed: {dr.stderr.strip()[:300]}")
                real = kubectl("-n", NS, "delete", "-f", str(backup), "--wait=true", "--timeout=90s", "-o", "name")
                if real.returncode != 0:
                    raise Refused(f"{kind}: delete failed: {real.stderr.strip()[:300]}")
                after = get_obj(*resource)
                if after is not None:
                    raise Refused(f"{kind}: still present after delete")
            except Exception as exc:  # stop at the first failure, keep journal
                (out / "summary.json").write_text(json.dumps(
                    {"at": now(), "verdict": "FAIL", "retired": retired, "already_absent": already,
                     "failed": kind, "first_cause": str(exc), "uid": meta.get("uid"),
                     "resourceVersion": meta.get("resourceVersion")}, ensure_ascii=False, indent=1) + "\n")
                raise
            retired.append({"kind": kind, "name": resource[1], "uid": meta.get("uid"),
                            "resourceVersion": meta.get("resourceVersion"),
                            "backup": backup.name, "backup_sha256": hashlib.sha256(body.encode()).hexdigest()})
        listing = kubectl("-n", NS, "get", "podgroups,configmaps", "-o",
                          "custom-columns=KIND:.kind,NAME:.metadata.name,UID:.metadata.uid")
        (out / "remaining.txt").write_text(listing.stdout)
        summary = {"at": now(), "verdict": "PASS", "retired": retired, "already_absent": already,
                   "remaining_in_scope": [ln for ln in listing.stdout.splitlines()[1:] if ln.strip()],
                   "evidence": str(out)}
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
        print("LEFTOVER_RETIRE verdict=PASS retired=%d already_absent=%d evidence=%s" % (
            len(retired), len(already), out))
        for row in retired:
            print("LEFTOVER_RETIRED kind=%s name=%s uid=%s rv=%s backup_sha256=%s" % (
                row["kind"], row["name"], row["uid"], row["resourceVersion"], row["backup_sha256"][:16]))
        return 0
    except Refused as exc:
        print(f"RETIRE_STALE_OBJECTS verdict=FAIL first_cause={exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
