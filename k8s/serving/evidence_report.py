#!/usr/bin/env python3
"""Summarize sanitized startup/HTTP/cgroup evidence without changing workloads."""

import argparse
import json
from pathlib import Path
import sys

import observe_startup
import serving_repair as repair


def counters(text):
    result = {}
    for line in text.splitlines():
        key, value = line.split()
        repair.require(key not in result, "duplicate cgroup counter")
        result[key] = int(value)
    return result


def summarize(startup, runtime=None, http=None):
    paths = sorted(startup.glob("snapshot-*.json"), key=lambda path: int(path.stem.split("-")[-1]))
    repair.require(paths, "startup snapshots absent")
    snapshots = [json.loads(path.read_text()) for path in paths]
    first = next((item for item in snapshots if len(item.get("pods", [])) == 4), None)
    repair.require(first is not None, "no complete initial Pod set")
    expected = {pod["name"]: pod["uid"] for pod in first["pods"]}
    changed = [item["captured_at"] for item in snapshots
               if {pod["name"]: pod["uid"] for pod in item["pods"]} != expected]
    latest = snapshots[-1]
    rows = []
    for pod in latest["pods"]:
        statuses = pod["status"].get("containerStatuses") or []
        row = {"name": pod["name"], "uid": pod["uid"], "node": pod["node"],
               "phase": pod["status"].get("phase"),
               "ready": any(item.get("type") == "Ready" and item.get("status") == "True"
                            for item in pod["status"].get("conditions", [])),
               "restarts": [item.get("restartCount") for item in statuses],
               "terminated": [item.get("lastState", {}).get("terminated") or item.get("state", {}).get("terminated")
                              for item in statuses]}
        excerpts = []
        for item in snapshots:
            original = next((entry for entry in item["pods"] if entry["name"] == pod["name"]), None)
            if original and original.get("log_path"):
                log = Path(original["log_path"])
                repair.require(log.resolve().is_relative_to(repair.ROOT.resolve()), "foreign log path")
                for line in observe_startup.logs_safe(log.read_text()).splitlines():
                    if any(marker in line for marker in ("Load weight begin", "Load weight end", "autotune completed",
                           "CUDA graph begin", "CUDA graph end", "fully up", "Application startup", "Traceback",
                           "RuntimeError", "CUDA error", "No HuggingFace chat template", "No chat template")):
                        excerpt = {"line": line[:400], "source": str(log)}
                        if not any(old["line"] == excerpt["line"] for old in excerpts):
                            excerpts.append(excerpt)
        row["stage_excerpts"] = excerpts[-30:]
        rows.append(row)
    result = {"startup_captured_at": latest["captured_at"], "startup_verdict": latest["verdict"],
              "snapshots": len(snapshots), "uid_change_at": changed, "pods": rows,
              "verdict": "NOT_HTTP_ACCEPTED", "single_node_ha": "UNMET"}
    if runtime:
        metrics = json.loads(runtime.read_text())
        repair.require(metrics["verdict"] == "RUNTIME_OBSERVED_NOT_HTTP_ACCEPTANCE", "runtime incomplete")
        result["runtime_captured_at"] = metrics["captured_at"]
        result["runtime"] = []
        for pod in metrics["pods"]:
            repair.require(expected.get(pod["name"]) == pod["uid"], "runtime Pod identity mismatch")
            data = pod["cgroup"]
            stat = counters(data["memory.stat"])
            events = counters(data["memory.events"])
            result["runtime"].append({"name": pod["name"], "uid": pod["uid"], "node": pod["node"],
                "memory_current_bytes": int(data["memory.current"]), "memory_peak_bytes": int(data["memory.peak"]),
                "memory_max_bytes": int(data["memory.max"]),
                "memory_stat": {key: stat[key] for key in ("anon", "file", "shmem", "anon_thp", "pgscan_direct", "pgmajfault")},
                "memory_events": events, "cpu_stat": counters(data["cpu.stat"]), "gpu_csv": pod["gpu_csv"]})
    if http:
        accepted = json.loads(http.read_text())
        result["http"] = accepted
        result["verdict"] = accepted["verdict"]
    if changed:
        result["verdict"] = "POD_UID_CHANGED_DIAGNOSIS_REQUIRED"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup", required=True, type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--http", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output required")
    args.out.mkdir(parents=True)
    result = summarize(args.startup, args.runtime, args.http)
    result.update(captured_at=repair.now(), owner="S1", production_changed=False)
    repair.local_write(args.out / "evidence.json", result)
    line = "SERVING_EVIDENCE verdict={} startup_at={} snapshots={} uid_changes={} report={}".format(
        result["verdict"], result["startup_captured_at"], result["snapshots"], len(result["uid_change_at"]), args.out / "evidence.json")
    (args.out / "run.log").write_text(line + "\n")
    print(line)
    return 0 if not result["uid_change_at"] else 1


if __name__ == "__main__":
    sys.exit(main())
