#!/usr/bin/env python3
"""Read Pod-scoped cgroup counters and GPU memory/utilization for the S1 group.

No process environment, credentials, container creation or workload mutation.
Exec only existing containers with fixed read-only cat/nvidia-smi commands.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import serving_repair as repair


def pod_metrics(pod):
    journal = []
    client = repair.Client(journal)
    row = {**repair.meta(pod), "node": pod["spec"].get("nodeName"), "status": pod["status"], "verdict": "INVALID"}
    try:
        name = pod["metadata"]["name"]
        repair.require(pod["metadata"].get("labels", {}).get("leaderworkerset.sigs.k8s.io/name") == repair.NAME, "foreign Pod metric target")
        metrics = {}
        for key in ("memory.current", "memory.peak", "memory.max", "memory.events", "memory.stat", "cpu.stat"):
            metrics[key] = client.run(["exec", "-n", repair.NS, name, "--", "cat", "/sys/fs/cgroup/" + key]).strip()
        row["cgroup"] = metrics
        row["gpu_csv"] = client.run(["exec", "-n", repair.NS, name, "--", "nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"])
        row["verdict"] = "OBSERVED"
    except (repair.Invalid, OSError, ValueError, KeyError) as exc:
        row["first_cause"] = str(exc)
    row["journal"] = journal
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output required")
    args.out.mkdir(parents=True)
    report = {"captured_at": repair.now(), "owner": "S1", "production_changed": False, "verdict": "INVALID"}
    journal = []
    try:
        receipt = json.loads(args.receipt.read_text())
        client = repair.Client(journal)
        lws = client.get("leaderworkersets", repair.NS)
        expected = [obj for obj in receipt["created"] if obj["kind"] == "LeaderWorkerSet"]
        repair.require(len(lws) == len(expected) == 1 and lws[0]["metadata"]["uid"] == expected[0]["uid"], "metrics LWS receipt mismatch")
        pods = client.get("pods", repair.NS)
        repair.require(len(pods) == 4, "four Pods required")
        with ThreadPoolExecutor(max_workers=4) as pool:
            report["pods"] = list(pool.map(pod_metrics, pods))
        repair.require(all(row["verdict"] == "OBSERVED" for row in report["pods"]), "metric capture incomplete; inspect first cause")
        report["verdict"] = "RUNTIME_OBSERVED_NOT_HTTP_ACCEPTANCE"
        rc = 0
    except (repair.Invalid, OSError, ValueError, KeyError) as exc:
        report["first_cause"] = str(exc)
        rc = 2
    report["journal"] = journal
    repair.local_write(args.out / "runtime.json", report)
    line = "SERVING_RUNTIME verdict={} captured_at={} rc={} report={}".format(report["verdict"], report["captured_at"], rc, args.out / "runtime.json")
    (args.out / "run.log").write_text(line + "\n")
    print(line)
    return rc


if __name__ == "__main__":
    sys.exit(main())
