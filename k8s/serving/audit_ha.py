#!/usr/bin/env python3
"""Read-only HA/resource audit and a small byte-bound patch, never apply it.

Run as infra: python3 -B audit_ha.py --receipt <apply-receipt> --accepted
<second-acceptance.json> --out <new-S1-directory>. Reads existing Pod cgroups
twice, five seconds apart, plus nvidia-smi. No synthetic HTTP, profiling,
model/load changes, create/delete/restart or main-tree writes. CPU is a short
counter-rate window; GPU utilization is instantaneous, not throughput capacity.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import difflib
import hashlib
import json
from pathlib import Path
import sys
import time

import build_delivery
import capture_runtime
import evidence_report
import ha_assessment
import serving_repair as repair


FILES = ("ha_assessment.py", "test_serving_repair.py", "audit_ha.py")
RELATIVE = Path("ops/h3c-gpu-cluster/repair-20261010/serving")


def identities(rows, runtime=False):
    result = {}
    for row in rows:
        status = row.get("status", {})
        containers = status.get("containerStatuses") if runtime else None
        if runtime:
            repair.require(status.get("phase") == "Running"
                           and isinstance(containers, list) and len(containers) == 1
                           and containers[0].get("ready") is True
                           and containers[0].get("restartCount") == 0
                           and not containers[0].get("lastState", {}).get("terminated"),
                           "runtime Pod not unchanged Ready/zero-restart")
        else:
            repair.require(row["restarts"] == 0, "accepted Pod had restart")
        repair.require(row["name"] not in result and not row.get("deletionTimestamp"),
                       "duplicate/deleting Pod")
        result[row["name"]] = (row["uid"], row["node"])
    repair.require(len(result) == 4 and {value[1] for value in result.values()} == set(repair.NODES),
                   "four distinct serving nodes required")
    return result


def sample(client, receipt, expected):
    groups = client.get("leaderworkersets", repair.NS)
    owned = [obj for obj in receipt["created"] if obj["kind"] == "LeaderWorkerSet"]
    repair.require(receipt.get("complete") is True and not receipt.get("inflight")
                   and len(groups) == len(owned) == 1
                   and groups[0]["metadata"]["uid"] == owned[0]["uid"],
                   "complete receipt/live LWS mismatch")
    pods = client.get("pods", repair.NS)
    repair.require(len(pods) == 4, "four serving Pods required")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(capture_runtime.pod_metrics, pods))
    report = {"captured_at": repair.now(), "pods": rows,
              "verdict": "RUNTIME_OBSERVED_NOT_HTTP_ACCEPTANCE"}
    repair.require(all(row["verdict"] == "OBSERVED" for row in rows),
                   "incomplete metrics: inspect each Pod first_cause")
    repair.require(identities(rows, True) == expected, "runtime Pod UID/placement changed")
    return report


def cpu_time(row):
    stamps = [datetime.fromisoformat(event["at"]) for event in row["journal"]
              if event["args"][-1] == "/sys/fs/cgroup/cpu.stat" and event["rc"] == 0]
    repair.require(len(stamps) == 1 and stamps[0].tzinfo is not None, "CPU counter sample timestamp missing")
    return stamps[0]


def gpu_rows(text):
    rows = []
    for line in text.splitlines():
        parts = [value.strip() for value in line.split(",")]
        repair.require(len(parts) == 5 and parts[1].startswith("GPU-"), "invalid GPU CSV")
        index, total, used, utilization = (int(parts[i]) for i in (0, 2, 3, 4))
        repair.require(index >= 0 and total > 0 and 0 <= used <= total
                       and 0 <= utilization <= 100, "invalid GPU telemetry range")
        rows.append({"index": index, "uuid": parts[1], "total_mib": total,
                     "used_mib": used, "memory_percent": 100 * used / total,
                     "utilization_percent": utilization})
    repair.require(len(rows) == 6 and len({row["uuid"] for row in rows}) == 6
                   and len({row["index"] for row in rows}) == 6, "six unique assigned GPU samples required")
    return rows


def utilization(before, after, accepted, budgets):
    expected = identities(accepted["pods"])
    repair.require(accepted["verdict"] == "RESIDENT_ACCEPTED_HA_UNMET", "accepted serving anchor required")
    repair.require(identities(before["pods"], True) == identities(after["pods"], True) == expected,
                   "metrics identity/placement drift")
    previous = {row["name"]: row for row in before["pods"]}
    result = []
    for row in after["pods"]:
        old = previous[row["name"]]
        elapsed = (cpu_time(row) - cpu_time(old)).total_seconds()
        repair.require(0 < elapsed <= 60, "CPU rate requires a bounded positive sample window")
        cpu = evidence_report.counters(row["cgroup"]["cpu.stat"])
        old_cpu = evidence_report.counters(old["cgroup"]["cpu.stat"])
        repair.require(all(key in cpu and key in old_cpu and cpu[key] >= old_cpu[key]
                           for key in ("usage_usec", "throttled_usec", "nr_throttled")),
                       "CPU counter absent/reset")
        cores = (cpu["usage_usec"] - old_cpu["usage_usec"]) / 1e6 / elapsed
        memory = row["cgroup"]
        current, maximum = int(memory["memory.current"]), int(memory["memory.max"])
        repair.require(0 <= current <= maximum and maximum > 0, "memory counter/limit invalid")
        stat = evidence_report.counters(memory["memory.stat"])
        events = evidence_report.counters(memory["memory.events"])
        repair.require(all(key in events for key in ("oom", "oom_kill"))
                       and all(key in stat for key in ("anon", "file", "shmem")), "memory metric missing")
        gpu = gpu_rows(row["gpu_csv"])
        old_gpu = gpu_rows(old["gpu_csv"])
        repair.require({item["uuid"] for item in gpu} == {item["uuid"] for item in old_gpu},
                       "assigned GPU UUID set changed")
        request = float(repair.quantity(budgets[row["name"]]["cpu"]))
        repair.require(request > 0, "CPU reservation denominator missing")
        result.append({
            "name": row["name"], "uid": row["uid"], "node": row["node"],
            "cpu_window_seconds": elapsed, "cpu_average_cores": cores,
            "cpu_requested_cores": request, "cpu_request_percent": 100 * cores / request,
            "cpu_throttled_usec_delta": cpu["throttled_usec"] - old_cpu["throttled_usec"],
            "cpu_nr_throttled_delta": cpu["nr_throttled"] - old_cpu["nr_throttled"],
            "host_memory_current_bytes": current, "host_memory_max_bytes": maximum,
            "host_memory_percent": 100 * current / maximum, "host_memory_headroom_bytes": maximum - current,
            "host_memory_peak_bytes": int(memory["memory.peak"]),
            "host_memory_stat": {key: stat[key] for key in ("anon", "file", "shmem")},
            "memory_events": events, "gpu_samples": gpu,
            "hbm_used_mib": sum(item["used_mib"] for item in gpu),
            "hbm_total_mib": sum(item["total_mib"] for item in gpu),
            "gpu_compute_percent_mean": sum(item["utilization_percent"] for item in gpu) / len(gpu),
        })
    return {
        "captured_at": after["captured_at"], "owner": "S1", "production_changed": False,
        "verdict": "LOW_COST_TELEMETRY_OBSERVED_NOT_CAPACITY_BENCHMARK",
        "same_uid_placement_zero_restart": True, "pods": sorted(result, key=lambda row: row["name"]),
        "meaning": [
            "CPU percentage denominator is requested cores, not a CPU limit or node-global load",
            "memory.current/max is Pod-cgroup occupancy, not node memory or a workload minimum",
            "shmem is included in file; do not add anon+file+shmem as disjoint categories",
            "HBM occupancy includes model/runtime/cache allocation; not active compute utilization",
            "GPU utilization is two instantaneous samples without induced workload, not saturation/throughput evidence",
            "no profile was run; low utilization alone cannot attribute a kernel bottleneck or declare HA unreachable",
        ],
    }


def small_delivery(source, target):
    chunks = ["*** Begin Patch\n"]
    hashes, before, absent = {}, {}, []
    for name in FILES:
        path = source / name
        raw = path.read_bytes()
        repair.require(raw and raw.endswith(b"\n") and not path.is_symlink(), "invalid source")
        relative = str(RELATIVE / name)
        destination = target / relative
        repair.require(not destination.is_symlink(), "target symlink")
        text = raw.decode()
        hashes[relative] = build_delivery.sha(raw)
        if destination.exists():
            old = destination.read_bytes()
            repair.require(old.endswith(b"\n"), "target lacks newline")
            before[relative] = build_delivery.sha(old)
            if old == raw:
                continue
            diff = list(difflib.unified_diff(old.decode().splitlines(True), text.splitlines(True), n=3))
            chunks.append("*** Update File: " + relative + "\n")
            for line in diff[2:]:
                chunks.append("@@\n" if line.startswith("@@ ") else line)
        else:
            absent.append(relative)
            chunks.append("*** Add File: " + relative + "\n")
            chunks.extend("+" + line for line in text.splitlines(True))
    chunks.append("*** End Patch\n")
    patch = "".join(chunks)
    return {"target": str(target), "patch": patch, "patch_sha256": build_delivery.sha(patch.encode()),
            "file_sha256": hashes, "target_absent": absent, "target_before_sha256": before,
            "verdict": "PATCH_READY_NOT_APPLIED", "production_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(),
                   "new S1 output required")
    args.out.mkdir(parents=True)
    journal = []
    result = {"captured_at": repair.now(), "owner": "S1", "production_changed": False, "verdict": "INVALID"}
    rc = 2
    try:
        accepted = json.loads(args.accepted.read_text())
        receipt = json.loads(args.receipt.read_text())
        expected = identities(accepted["pods"])
        client = repair.Client(journal)
        nodes, pods = client.get("nodes"), client.get("pods")
        capture = {"captured_at": repair.now(), "capacity": repair.capacity(nodes, pods)}
        repair.local_write(args.out / "capacity.json", capture)
        config = json.loads(Path("/hf3fs-jd/data/deepseek-v41-flash-serving/weights/config.json").read_text())
        ha = ha_assessment.assess(capture, config)
        repair.local_write(args.out / "ha.json", ha)
        budgets = {pod["metadata"]["name"]: {key: str(value) for key, value in repair.requests(pod["spec"]).items()}
                   for pod in pods if pod["metadata"].get("namespace") == repair.NS}
        before = sample(client, receipt, expected)
        repair.local_write(args.out / "runtime-before.json", before)
        time.sleep(5)
        after = sample(client, receipt, expected)
        repair.local_write(args.out / "runtime-after.json", after)
        measured = utilization(before, after, accepted, budgets)
        measured["sources"] = {"before": str(args.out / "runtime-before.json"),
                               "after": str(args.out / "runtime-after.json"),
                               "accepted": str(args.accepted), "capacity": str(args.out / "capacity.json")}
        repair.local_write(args.out / "utilization.json", measured)
        delivery = small_delivery(Path(__file__).parent, Path("/data/dev/infra"))
        delivery.update(captured_at=repair.now(), owner="S1")
        repair.local_write(args.out / "delivery.json", delivery)
        result.update(verdict="HA_ACCOUNTS_SEPARATED_TELEMETRY_OBSERVED_HA_UNMET",
                      ha=str(args.out / "ha.json"), telemetry=str(args.out / "utilization.json"),
                      delivery=str(args.out / "delivery.json"), patch_sha256=delivery["patch_sha256"])
        rc = 0
    except (repair.Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        result["first_cause"] = str(exc)
    result.update(captured_at=repair.now(), journal=journal)
    repair.local_write(args.out / "report.json", result)
    line = "SERVING_HA_AUDIT verdict={} captured_at={} rc={} report={}".format(
        result["verdict"], result["captured_at"], rc, args.out / "report.json")
    (args.out / "run.log").write_text(line + "\n")
    print(line)
    return rc


if __name__ == "__main__":
    sys.exit(main())
