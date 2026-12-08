#!/usr/bin/env python3
"""Watch the authorized serving window and run its second HTTP capture once.

No resource creation/deletion/restart, no deployment or HTTP retry. Every poll
retains sanitized logs and Pod state. Failure stops the second capture.
"""

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import observe_startup
import serving_repair as repair


def identity_gate(previous, snapshot):
    repair.require(snapshot["verdict"] == "READY_FOR_HTTP_NOT_ACCEPTED", "serving no longer Ready")
    expected = {(row["name"], row["uid"], row["node"]) for row in previous["pods"]}
    actual = {(row["name"], row["uid"], row["node"]) for row in snapshot["pods"]}
    repair.require(actual == expected and len(actual) == 4, "Pod UID/placement changed")
    for row in snapshot["pods"]:
        statuses = row["status"].get("containerStatuses")
        repair.require(isinstance(statuses, list) and len(statuses) == 1, "container status missing")
        state = statuses[0]
        repair.require(state.get("restartCount") == 0 and state.get("ready") is True
                       and not state.get("lastState", {}).get("terminated"), "Pod restarted/unready/terminated")


def selftest():
    previous = {"pods": [{"name": str(i), "uid": str(i), "node": "h3c" + str(i)} for i in range(4)]}
    current = {"verdict": "READY_FOR_HTTP_NOT_ACCEPTED", "pods": [
        {**row, "status": {"containerStatuses": [{"ready": True, "restartCount": 0}]}}
        for row in previous["pods"]]}
    identity_gate(previous, current)
    for mutation in ("uid", "node", "restart", "unready", "missing"):
        bad = copy.deepcopy(current)
        if mutation in ("uid", "node"):
            bad["pods"][0][mutation] = "replaced"
        elif mutation == "restart":
            bad["pods"][0]["status"]["containerStatuses"][0]["restartCount"] = 1
        elif mutation == "unready":
            bad["verdict"] = "LOADING_NOT_ACCEPTED"
        else:
            bad["pods"].pop()
        try:
            identity_gate(previous, bad)
        except repair.Invalid:
            continue
        raise repair.Invalid("stability fixture accepted mutation: " + mutation)
    print("STABILITY_WATCH_SELFTEST verdict=PASS cases=6 production_mutations=0")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--chair-released-http", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    repair.require(args.previous and args.receipt and args.out and args.chair_released_http, "explicit paths/HTTP release required")
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output required")
    args.out.mkdir(parents=True)
    previous = json.loads(args.previous.read_text())
    repair.require(previous["verdict"] == "HTTP_ACCEPTED_STABILITY_PENDING", "first HTTP capture not accepted")
    first = datetime.fromisoformat(previous["captured_at"])
    repair.require(first.tzinfo is not None, "first HTTP timestamp lacks timezone")
    receipt = json.loads(args.receipt.read_text())
    journal = []
    client = repair.Client(journal)
    result = {"owner": "S1", "production_changed": False, "verdict": "STABILITY_PENDING"}
    rc = 2
    index = 0
    try:
        while True:
            current = observe_startup.snapshot(client, receipt, args.out, index)
            repair.local_write(args.out / ("snapshot-" + str(index) + ".json"), current)
            identity_gate(previous, current)
            elapsed = (datetime.fromisoformat(repair.now()) - first).total_seconds()
            repair.require(0 <= elapsed <= 870, "HTTP window missed/future timestamp; do not retry")
            line = "SERVING_STABILITY verdict=WATCHING captured_at={} seconds={:.1f} snapshots={}".format(current["captured_at"], elapsed, index + 1)
            with (args.out / "run.log").open("a") as stream:
                stream.write(line + "\n")
            print(line, flush=True)
            if elapsed >= 600:
                output = args.out / "http-second"
                command = [sys.executable, "-B", str(Path(__file__).parent / "accept_serving.py"),
                           "--chair-released-http", "--previous", str(args.previous), "--receipt",
                           str(args.receipt), "--out", str(output)]
                child = subprocess.run(command, capture_output=True, text=True, check=False)
                (args.out / "http-child.log").write_text(observe_startup.logs_safe(child.stdout + child.stderr))
                result["http"] = json.loads((output / "acceptance.json").read_text())
                result["http_child_rc"] = child.returncode
                repair.require(child.returncode == 0 and result["http"]["verdict"] == "RESIDENT_ACCEPTED_HA_UNMET",
                               "second HTTP capture failed; see exact acceptance first cause")
                result["verdict"] = "RESIDENT_ACCEPTED_HA_UNMET"
                rc = 0
                break
            time.sleep(10)
            index += 1
    except (repair.Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        result["verdict"] = "STABILITY_FAILED_DIAGNOSIS_REQUIRED"
        result["first_cause"] = str(exc)
    result.update(captured_at=repair.now(), snapshots=index + 1, journal=journal)
    repair.local_write(args.out / "stability.json", result)
    line = "SERVING_STABILITY verdict={} captured_at={} rc={} report={}".format(result["verdict"], result["captured_at"], rc, args.out / "stability.json")
    with (args.out / "run.log").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
