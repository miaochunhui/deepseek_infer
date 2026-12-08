#!/usr/bin/env python3
"""Bounded read-only startup evidence, never creates/restarts/deletes resources.

Each capture persists status, log tails and exact UID. Startup failure stops
observation; waiting for readiness is not an automatic deployment retry.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time

import serving_repair as repair


def logs_safe(text):
    lines = []
    for line in text.splitlines():
        if "server_args=" in line:
            lines.append("[server_args body omitted: configuration may contain credentials]")
        else:
            lines.append(re.sub(r"(?i)(password|token|authorization|api_key)(\s*[:=]\s*)\S+", r"\1\2[REDACTED]", line))
    return "\n".join(lines) + "\n"


def snapshot(client, receipt, out, index):
    owned = [obj for obj in receipt["created"] if obj["kind"] == "LeaderWorkerSet"]
    repair.require(len(owned) == 1 and receipt.get("complete") is True, "complete LWS creation receipt required")
    groups = client.get("leaderworkersets", repair.NS)
    repair.require(len(groups) == 1 and groups[0]["metadata"]["uid"] == owned[0]["uid"], "observed LWS replaced/missing")
    pods = client.get("pods", repair.NS)
    rows = []
    for pod in pods:
        name = pod["metadata"]["name"]
        repair.require(name == repair.NAME + "-0" or name.startswith(repair.NAME + "-0-"), "foreign workload in serving namespace")
        row = {**repair.meta(pod), "node": pod["spec"].get("nodeName"), "labels": pod["metadata"].get("labels", {}), "status": pod.get("status", {}), "requests": {key: str(value) for key, value in repair.requests(pod["spec"]).items()}}
        statuses = row["status"].get("containerStatuses") or []
        if any(status.get("state", {}).get("running") for status in statuses):
            log = client.run(["logs", "-n", repair.NS, name, "--tail=160"])
            logpath = out / (str(index) + "-" + name + ".log")
            logpath.write_text(logs_safe(log))
            row["log_path"] = str(logpath)
        rows.append(row)
    failed = any(row["status"].get("phase") == "Failed" or any(status.get("restartCount", 0) > 0 or status.get("state", {}).get("terminated") or status.get("lastState", {}).get("terminated") for status in row["status"].get("containerStatuses", [])) for row in rows)
    ready = len(rows) == 4 and all(any(condition.get("type") == "Ready" and condition.get("status") == "True" for condition in row["status"].get("conditions", [])) for row in rows) and groups[0].get("status", {}).get("readyReplicas") == 1
    return {"captured_at": repair.now(), "owner": "S1", "lws": repair.meta(groups[0]), "lws_status": groups[0].get("status", {}), "pods": rows, "verdict": "STARTUP_FAILED" if failed else ("READY_FOR_HTTP_NOT_ACCEPTED" if ready else "LOADING_NOT_ACCEPTED"), "production_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output required")
    args.out.mkdir(parents=True)
    receipt = json.loads(args.receipt.read_text())
    journal = []
    client = repair.Client(journal)
    start = time.monotonic()
    index = 0
    first_pod_uids = None
    rc = 1
    try:
        while True:
            report = snapshot(client, receipt, args.out, index)
            identities = {pod["name"]: pod["uid"] for pod in report["pods"]}
            if first_pod_uids is None and len(identities) == 4:
                first_pod_uids = identities
            if first_pod_uids is not None and identities != first_pod_uids:
                report["verdict"] = "STARTUP_FAILED"
                report["first_cause"] = "Pod UID set changed during load; inspect controller replacement and prior logs"
                report["initial_pod_uids"] = first_pod_uids
            repair.local_write(args.out / ("snapshot-" + str(index) + ".json"), report)
            line = "SERVING_STARTUP verdict={} captured_at={} snapshots={}".format(report["verdict"], report["captured_at"], index + 1)
            with (args.out / "run.log").open("a") as stream:
                stream.write(line + "\n")
            print(line, flush=True)
            if report["verdict"] != "LOADING_NOT_ACCEPTED" or not args.watch:
                rc = 0 if report["verdict"] == "READY_FOR_HTTP_NOT_ACCEPTED" else 1
                break
            if time.monotonic() - start >= 600:
                report["verdict"] = "STARTUP_BUDGET_EXCEEDED_DIAGNOSIS_REQUIRED"
                with (args.out / "run.log").open("a") as stream:
                    stream.write("SERVING_STARTUP verdict=STARTUP_BUDGET_EXCEEDED_DIAGNOSIS_REQUIRED\n")
                break
            time.sleep(10)
            index += 1
    except (repair.Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        report = {"captured_at": repair.now(), "verdict": "OBSERVATION_INVALID", "first_cause": str(exc)}
        rc = 2
    report["journal"] = journal
    repair.local_write(args.out / "startup.json", report)
    return rc


if __name__ == "__main__":
    sys.exit(main())
