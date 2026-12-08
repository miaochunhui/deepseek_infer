#!/usr/bin/env python3
"""One live serving/HTTP acceptance capture; no Pod/Job/LWS creation.

HTTP generates one bounded synthetic completion. Run only after chair release.
Two accepted captures >=600 seconds apart with unchanged Pod UIDs/restarts
provide a stability window, not continuous monitoring or single-node HA.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import serving_repair as repair
from preflight_assets import ssh


MODEL = "deepseek-v4.1-flash"


def workload_gate(pods, lws, slices):
    repair.require(len(lws) == 1 and lws[0]["metadata"]["name"] == repair.NAME, "expected one serving LWS")
    repair.require(lws[0]["status"].get("readyReplicas") == 1, "LWS readyReplicas not 1")
    selected = [pod for pod in pods if pod["metadata"].get("labels", {}).get("leaderworkerset.sigs.k8s.io/name") == repair.NAME]
    repair.require(len(selected) == 4, "expected exactly four serving Pods")
    repair.require({pod["spec"].get("nodeName") for pod in selected} == set(repair.NODES), "Pods do not occupy all four nodes")
    result = []
    for pod in selected:
        status = pod["status"]
        repair.require(status.get("phase") == "Running" and not pod["metadata"].get("deletionTimestamp"), "serving Pod not Running or deleting")
        repair.require(any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions", [])), "serving Pod not Ready")
        containers = status.get("containerStatuses")
        repair.require(isinstance(containers, list) and len(containers) == 1 and containers[0].get("ready") is True and containers[0].get("restartCount") == 0, "container unready/restarted or status absent")
        repair.require(repair.requests(pod["spec"])["nvidia.com/gpu"] == 6, "serving GPU budget differs")
        result.append({**repair.meta(pod), "node": pod["spec"]["nodeName"], "restarts": containers[0]["restartCount"], "role": pod["metadata"]["labels"].get("app.kubernetes.io/component")})
    leaders = [pod for pod in selected if pod["metadata"]["labels"].get("app.kubernetes.io/component") == "leader"]
    repair.require(len(leaders) == 1, "expected one leader")
    ready = [ep for obj in slices if obj["metadata"].get("labels", {}).get("kubernetes.io/service-name") == "v41f-flash-openai" for ep in repair.endpoints(obj) if ep.get("conditions", {}).get("ready") is True and ep.get("conditions", {}).get("terminating") is not True]
    repair.require(len(ready) == 1 and ready[0].get("targetRef", {}).get("uid") == leaders[0]["metadata"]["uid"], "ready endpoint is not the actual leader UID")
    return sorted(result, key=lambda pod: pod["name"])


def response_gate(models, completion):
    repair.require(isinstance(models.get("data"), list) and any(row.get("id") == MODEL for row in models["data"]), "requested model absent from live /v1/models")
    repair.require(completion.get("model") == MODEL and not completion.get("error"), "completion model/error mismatch")
    choices = completion.get("choices")
    repair.require(isinstance(choices, list) and len(choices) == 1, "completion choices absent")
    content = choices[0].get("message", {}).get("content")
    repair.require(isinstance(content, str) and content.strip() == "4", "synthetic 2+2 response absent or not the requested digit 4")
    tokens = completion.get("usage", {}).get("completion_tokens")
    repair.require(type(tokens) is int and tokens > 0, "completion usage missing/non-positive; no event-count substitute")
    return {"model": completion["model"], "completion_tokens": tokens, "content": content, "finish_reason": choices[0].get("finish_reason")}


def stable(previous, current):
    repair.require(previous.get("verdict") in ("HTTP_ACCEPTED_STABILITY_PENDING", "RESIDENT_ACCEPTED_HA_UNMET"), "previous HTTP capture not accepted")
    gap = (datetime.fromisoformat(current["captured_at"]) - datetime.fromisoformat(previous["captured_at"])).total_seconds()
    repair.require(600 <= gap <= 900, "stability captures must be 600..900 seconds apart")
    fields = ("name", "uid", "node", "restarts", "role")
    before = [{key: pod[key] for key in fields} for pod in previous["pods"]]
    after = [{key: pod[key] for key in fields} for pod in current["pods"]]
    repair.require(before == after, "Pod UID/placement/restarts changed during stability window")
    return gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--chair-released-http", action="store_true")
    args = parser.parse_args()
    repair.require(args.chair_released_http, "explicit chair release required for synthetic HTTP request")
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output directory required")
    args.out.mkdir(parents=True)
    report = {"captured_at": repair.now(), "owner": "S1", "verdict": "FAIL", "production_created": False, "single_node_ha": "UNMET"}
    journal = []
    rc = 1
    try:
        client = repair.Client(journal)
        receipt = json.loads(args.receipt.read_text())
        repair.require(receipt.get("complete") is True and not receipt.get("inflight"), "complete creation receipt required")
        created_lws = [obj for obj in receipt["created"] if obj["kind"] == "LeaderWorkerSet"]
        repair.require(len(created_lws) == 1, "receipt LWS identity absent")
        current_lws = client.get("leaderworkersets", repair.NS)
        repair.require(len(current_lws) == 1 and current_lws[0]["metadata"]["uid"] == created_lws[0]["uid"], "live LWS is not the receipt UID")
        report["pods"] = workload_gate(client.get("pods", repair.NS), current_lws, client.get("endpointslices", repair.NS))
        services = [obj for obj in client.get("services", repair.NS) if obj["metadata"]["name"] == "v41f-flash-openai"]
        repair.require(len(services) == 1 and services[0]["spec"]["type"] == "ClusterIP", "serving Service absent/type changed")
        ip = services[0]["spec"]["clusterIP"]
        repair.require(isinstance(ip, str) and ip.startswith("10.") and services[0]["spec"].get("selector", {}).get("leaderworkerset.sigs.k8s.io/name") == repair.NAME, "Service target/cluster address unexpected")
        base = "http://" + ip + ":8082"
        curl = ["curl", "--silent", "--show-error", "--fail-with-body", "--max-time", "60", "--noproxy", "*"]
        ssh("h3c0", [*curl, base + "/health"])
        report["health_http_success"] = True
        models = json.loads(ssh("h3c0", [*curl, base + "/v1/models"]))
        payload = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "What is 2+2? Reply with the single digit only."}], "temperature": 0, "max_tokens": 256, "stream": False})
        response = json.loads(ssh("h3c0", [*curl, "-H", "Content-Type:application/json", "--data-binary", "@-", base + "/v1/chat/completions"], payload))
        report["response"] = response_gate(models, response)
        report["captured_at"] = repair.now()
        report["verdict"] = "HTTP_ACCEPTED_STABILITY_PENDING"
        if args.previous:
            report["stability_seconds"] = stable(json.loads(args.previous.read_text()), report)
            report["verdict"] = "RESIDENT_ACCEPTED_HA_UNMET"
        rc = 0
    except (repair.Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        report["first_cause"] = str(exc)
    finally:
        report["journal"] = journal
        repair.local_write(args.out / "acceptance.json", report)
        line = "SERVING_ACCEPTANCE verdict={} captured_at={} rc={} report={}".format(report["verdict"], report["captured_at"], rc, args.out / "acceptance.json")
        (args.out / "run.log").write_text(line + "\n")
        print(line)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except repair.Invalid as exc:
        print(f"SERVING_ACCEPTANCE verdict=INVALID cause={exc}", file=sys.stderr)
        sys.exit(2)
