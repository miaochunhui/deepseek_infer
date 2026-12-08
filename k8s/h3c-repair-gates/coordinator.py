#!/usr/bin/env python3
"""Collect a sanitized live baseline for the coordinated Kubernetes repair.

Run as infra. This entry only reads Kubernetes objects and etcd endpoint health;
it never creates, updates, or deletes cluster resources. Evidence belongs on 3FS.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ADMIN = "/home/infra/.kube/h3c-gpu-admin.conf"
EVIDENCE_ROOT = Path("/hf3fs-jd/data/tmp/k8s-repair-20261010").resolve()
NODES = ("h3c0", "h3c1", "h3c2", "h3c3")
ETCD_ENDPOINTS = tuple(f"https://192.168.1.{n}:2379" for n in (190, 191, 193))


def kubectl(*args: str) -> str:
    command = ["kubectl", f"--kubeconfig={ADMIN}", "--request-timeout=20s", *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(
            f"kubectl {' '.join(args[:4])}: rc={result.returncode}: "
            f"{result.stderr.strip()[:1000]}"
        )
    if not result.stdout.strip():
        raise RuntimeError(f"kubectl {' '.join(args[:4])}: empty output")
    return result.stdout


def objects(kind: str) -> list[dict]:
    result = json.loads(kubectl("get", kind, "-A", "-o", "json"))
    if not isinstance(result.get("items"), list):
        raise ValueError(f"{kind}: missing items array")
    return result["items"]


def identity(obj: dict) -> dict:
    meta = obj["metadata"]
    labels = meta.get("labels", {})
    return {
        "namespace": meta.get("namespace", ""),
        "name": meta["name"],
        "uid": meta["uid"],
        "resource_version": meta["resourceVersion"],
        "created_at": meta.get("creationTimestamp"),
        "deleting_at": meta.get("deletionTimestamp"),
        "labels": {k: labels[k] for k in ("app", "owner", "repo", "purpose") if k in labels},
        "owners": [
            {k: owner[k] for k in ("kind", "name", "uid") if k in owner}
            for owner in meta.get("ownerReferences", [])
        ],
    }


def endpoints(obj: dict) -> list[dict]:
    if "endpoints" not in obj:
        raise ValueError("EndpointSlice endpoints field was not collected")
    values = obj["endpoints"]
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("EndpointSlice endpoints is neither an array nor null")
    return [
        {"addresses": e.get("addresses", []), "ready": e.get("conditions", {}).get("ready")}
        for e in values
    ]


def collect() -> dict:
    snapshot = {
        "schema": 1,
        "captured_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        "uid": os.getuid(),
        "host": os.uname().nodename,
    }
    nodes = []
    for obj in objects("nodes"):
        conditions = {c["type"]: c for c in obj["status"]["conditions"]}
        alloc = obj["status"].get("allocatable", {})
        nodes.append({
            **identity(obj),
            "ready": conditions.get("Ready", {}).get("status"),
            "heartbeat": conditions.get("Ready", {}).get("lastHeartbeatTime"),
            "unschedulable": obj["spec"].get("unschedulable", False),
            "gpu": alloc.get("nvidia.com/gpu"),
            "rdma": alloc.get("rdma/hca_shared_devices"),
            "kernel": obj["status"]["nodeInfo"]["kernelVersion"],
            "pressure": {
                k: conditions.get(k, {}).get("status")
                for k in ("MemoryPressure", "DiskPressure", "PIDPressure", "NetworkUnavailable")
            },
        })
    if {n["name"] for n in nodes} != set(NODES):
        raise ValueError("node roster does not match the expected four nodes")
    snapshot["nodes"] = nodes

    pods = []
    for obj in objects("pods"):
        status = obj.get("status", {})
        containers = []
        for c in status.get("containerStatuses", []):
            state = c.get("state", {})
            terminated = state.get("terminated", {})
            waiting = state.get("waiting", {})
            containers.append({
                "name": c["name"], "ready": c.get("ready"),
                "restarts": c.get("restartCount"),
                "reason": terminated.get("reason", waiting.get("reason")),
                "exit_code": terminated.get("exitCode"),
                "finished_at": terminated.get("finishedAt"),
            })
        pods.append({
            **identity(obj), "node": obj["spec"].get("nodeName"),
            "phase": status.get("phase"), "reason": status.get("reason"),
            "containers": containers,
        })
    snapshot["pods"] = pods
    snapshot["pod_counts"] = {
        phase: sum(p["phase"] == phase for p in pods)
        for phase in ("Running", "Succeeded", "Failed", "Pending", "Unknown")
    }
    snapshot["terminating"] = sum(bool(p["deleting_at"]) for p in pods)

    workloads = []
    for obj in objects("deployments,statefulsets,daemonsets"):
        status, spec = obj.get("status", {}), obj["spec"]
        daemon = obj["kind"] == "DaemonSet"
        workloads.append({
            **identity(obj), "kind": obj["kind"],
            "desired": status.get("desiredNumberScheduled") if daemon else spec.get("replicas", 1),
            "ready": status.get("numberReady", 0) if daemon else status.get("readyReplicas", 0),
        })
    snapshot["workloads"] = workloads
    snapshot["services"] = [{
        **identity(o), "type": o["spec"].get("type"),
        "selector": o["spec"].get("selector", {}),
        "ports": [{k: p[k] for k in ("name", "port", "targetPort", "nodePort") if k in p}
                  for p in o["spec"].get("ports", [])],
    } for o in objects("services")]
    snapshot["endpoint_slices"] = [{
        **identity(o),
        "service": o["metadata"].get("labels", {}).get("kubernetes.io/service-name"),
        "endpoints": endpoints(o),
    } for o in objects("endpointslices")]
    snapshot["cronjobs"] = [{
        **identity(o), "suspend": o["spec"].get("suspend", False),
        "schedule": o["spec"]["schedule"],
        "last_schedule": o.get("status", {}).get("lastScheduleTime"),
        "last_success": o.get("status", {}).get("lastSuccessfulTime"),
        "active": [a["name"] for a in o.get("status", {}).get("active", [])],
    } for o in objects("cronjobs")]
    snapshot["jobs"] = [{
        **identity(o), "active": o.get("status", {}).get("active", 0),
        "failed": o.get("status", {}).get("failed", 0),
        "succeeded": o.get("status", {}).get("succeeded", 0),
        "conditions": [
            {k: c[k] for k in ("type", "status", "reason", "lastTransitionTime") if k in c}
            for c in o.get("status", {}).get("conditions", [])
        ],
    } for o in objects("jobs")]
    snapshot["api_ready"] = kubectl("get", "--raw", "/readyz").strip()
    etcd = json.loads(kubectl(
        "-n", "kube-system", "exec", "etcd-h3c0", "--", "etcdctl",
        "--endpoints=" + ",".join(ETCD_ENDPOINTS),
        "--cacert=/etc/kubernetes/pki/etcd/ca.crt",
        "--cert=/etc/kubernetes/pki/etcd/server.crt",
        "--key=/etc/kubernetes/pki/etcd/server.key",
        "endpoint", "health", "-w", "json",
    ))
    if not isinstance(etcd, list) or {e.get("endpoint") for e in etcd} != set(ETCD_ENDPOINTS):
        raise ValueError("etcd health result is incomplete")
    snapshot["etcd_health"] = etcd
    return snapshot


def atomic_write(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        # Linking is atomic and refuses to replace an existing evidence file.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    target = args.out.resolve()
    if not target.is_relative_to(EVIDENCE_ROOT) or target == EVIDENCE_ROOT:
        parser.error("output must be a file under the designated 3FS evidence root")
    if target.exists():
        parser.error("refusing to overwrite an existing evidence snapshot")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=target.parent) as probe:
            probe.write(b"write-probe")
            probe.flush()
        snapshot = collect()
        content = (json.dumps(snapshot, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode()
        atomic_write(target, content)
        if target.read_bytes() != content:
            raise RuntimeError("snapshot readback differs")
        ready = sum(n["ready"] == "True" for n in snapshot["nodes"])
        failed = snapshot["pod_counts"]["Failed"]
        pending = snapshot["pod_counts"]["Pending"]
        ports = sum(s["type"] == "NodePort" for s in snapshot["services"])
        print(
            f"REPAIR_SNAPSHOT verdict=CAPTURED ts={snapshot['captured_at']} "
            f"ready={ready}/4 failed={failed} pending={pending} nodeport={ports} "
            f"sha256={hashlib.sha256(content).hexdigest()} path={target}"
        )
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        print(f"REPAIR_SNAPSHOT verdict=FAIL cause={error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
