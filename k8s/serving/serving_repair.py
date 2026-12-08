#!/usr/bin/env python3
"""Read-only serving evidence and an approval-bound V4.1 create/revert transaction.

No automatic recovery, scaling, retries, downloads, credential changes or cleanup.
Runtime dependencies: Python standard library, existing PyYAML and kubectl.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys
import tempfile

import yaml


NS = "vllm-v41-serving"
NAME = "v41f-flash-serving"
LAUNCHER = "v41f-repair-python-launcher"
WEIGHT_PROOF = "STRUCTURAL_CHECKSUM_CACHE_UNCHANGED"
IMAGE = "m.daocloud.io/docker.io/lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860"
NODES = tuple(f"h3c{i}" for i in range(4))
ROOT = Path("/hf3fs-jd/data/tmp/k8s-repair-20261010/s1")
CONFIG = Path("/home/infra/.kube/h3c-gpu-admin.conf")
MANIFEST = "ops/deepseek-v41-flash-serving/manifests/03-serving-lws.yaml"
RESOURCES = ("cpu", "memory", "nvidia.com/gpu", "rdma/hca_shared_devices")
URI = {
    "LeaderWorkerSet": "/apis/leaderworkerset.x-k8s.io/v1/namespaces/" + NS + "/leaderworkersets/" + NAME,
    "PodGroup": "/apis/scheduling.volcano.sh/v1beta1/namespaces/" + NS + "/podgroups/" + NAME,
    "ConfigMap": "/api/v1/namespaces/" + NS + "/configmaps/" + LAUNCHER,
}


class Invalid(RuntimeError):
    """Missing evidence, unsafe inputs or an external failure."""


def now():
    return datetime.now(timezone.utc).astimezone().isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def quantity(value):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(Ki|Mi|Gi|Ti|Pi|Ei|n|u|m|k|K|M|G|T|P|E)?", str(value))
    require(match is not None, "unsupported Kubernetes quantity")
    suffix = match.group(2) or ""
    powers = {"": 0, "n": -9, "u": -6, "m": -3, "k": 3, "K": 3, "M": 6, "G": 9, "T": 12, "P": 15, "E": 18}
    if suffix.endswith("i"):
        return Decimal(match.group(1)) * (Decimal(1024) ** ("KMGTPE".index(suffix[0]) + 1))
    return Decimal(match.group(1)) * (Decimal(10) ** powers[suffix])


def requests(spec):
    total = {key: Decimal(0) for key in RESOURCES}
    def container_requests(container):
        resource = container.get("resources", {})
        request = resource.get("requests", {})
        limit = resource.get("limits", {})
        return {key: quantity(request.get(key, limit.get(key, "0"))) for key in RESOURCES}
    for container in spec.get("containers", []):
        amount = container_requests(container)
        total = {key: total[key] + amount[key] for key in RESOURCES}
    sidecars = {key: Decimal(0) for key in RESOURCES}
    peak = {key: Decimal(0) for key in RESOURCES}
    for container in spec.get("initContainers", []):
        amount = container_requests(container)
        if container.get("restartPolicy") == "Always":
            sidecars = {key: sidecars[key] + amount[key] for key in RESOURCES}
            amount = sidecars
        else:
            amount = {key: amount[key] + sidecars[key] for key in RESOURCES}
        peak = {key: max(peak[key], amount[key]) for key in RESOURCES}
    result = {key: max(total[key] + sidecars[key], peak[key]) + quantity(spec.get("overhead", {}).get(key, "0")) for key in RESOURCES}
    # Pod-level requests may increase the scheduler's reservation.
    pod_resources = spec.get("resources", {}).get("requests", {})
    return {key: max(result[key], quantity(pod_resources.get(key, "0"))) for key in RESOURCES}


def meta(obj):
    data = obj["metadata"]
    return {key: data.get(key) for key in ("name", "namespace", "uid", "resourceVersion", "deletionTimestamp")}


def list_items(data, coordinate):
    require(isinstance(data, dict) and isinstance(data.get("items"), list), f"missing List at {coordinate}")
    require(not data.get("metadata", {}).get("continue"), f"incomplete List at {coordinate}")
    return data["items"]


def endpoints(obj):
    require("endpoints" in obj, "EndpointSlice endpoints field missing")
    data = obj["endpoints"]
    require(data is None or isinstance(data, list), "invalid EndpointSlice endpoints")
    return [] if data is None else data


def image_names(image):
    require("names" in image, "node image names field missing")
    names = image["names"]
    require(names is None or (isinstance(names, list) and all(isinstance(name, str) for name in names)), "invalid node image names")
    return [] if names is None else names


class Client:
    def __init__(self, journal):
        self.journal = journal

    def run(self, args, payload=None):
        command = ["kubectl", "--kubeconfig=" + str(CONFIG), "--request-timeout=20s", *args]
        result = subprocess.run(command, input=payload, text=True, capture_output=True, check=False)
        event = {"at": now(), "args": args, "rc": result.returncode}
        if result.returncode:
            # Kubernetes Status messages carry the first cause, never dump object bodies.
            safe = re.sub(r"(?i)(token|password|authorization)(\s*[:=]\s*)\S+", r"\1\2[REDACTED]", result.stderr)
            event["stderr"] = safe[:3000]
        self.journal.append(event)
        require(result.returncode == 0, f"kubectl failed rc={result.returncode} at {args}; see journal")
        return result.stdout

    def get(self, resource, namespace=None):
        args = ["get", resource, "-o", "json"]
        args += ["-n", namespace] if namespace else ["-A"]
        try:
            return list_items(json.loads(self.run(args)), resource + ":" + str(namespace))
        except json.JSONDecodeError as exc:
            raise Invalid(f"invalid JSON at {resource}") from exc


def history(repo):
    sources = [
        ("w4a16", "ops/h3c-gpu-cluster/runbooks/data-disk-removal.md", "停止不再保留的 W4A16", "W4A16 LeaderWorkerSet 和旧模型软链接不存在", "RETIRED_DEPLOYMENT"),
        ("v41f", "ops/deepseek-v41-flash-serving/HANDOFF.md", "### D17.", "### E. 不要重复做的", "STOPPED_BY_USER"),
    ]
    result = {}
    for key, relative, start, end, state in sources:
        content = (repo / relative).read_text()
        begin = content.find(start)
        finish = content.find(end, begin)
        require(begin >= 0 and finish > begin, f"missing lifecycle original: {relative}")
        section = content[begin:finish + len(end)]
        if key == "v41f":
            require("2026-09-15 07:12" in section and "用户要求关闭 v41f" in section and "特意保留、便于快速恢复" in section, "V4.1 stop record is not a retirement decision")
        else:
            require("按业务授权不迁移" in section and "/data1/models" in section, "W4A16 asset retirement not proven")
        result[key] = {"historical_state": state, "source": str(repo / relative), "source_sha256": hashlib.sha256(content.encode()).hexdigest(), "section_sha256": hashlib.sha256(section.encode()).hexdigest(), "line": content[:begin].count("\n") + 1, "current_requirement_cancelled": False}
    return result


def capacity(nodes, pods):
    require({n["metadata"]["name"] for n in nodes} >= set(NODES), "missing H3C nodes")
    used = {name: {key: Decimal(0) for key in RESOURCES} for name in NODES}
    pending_gpu = Decimal(0)
    for pod in pods:
        require("spec" in pod and "phase" in pod.get("status", {}), "pod spec/phase missing")
        if pod["status"]["phase"] in ("Failed", "Succeeded"):
            continue
        amount = requests(pod["spec"])
        name = pod["spec"].get("nodeName")
        if name in used:
            used[name] = {key: used[name][key] + amount[key] for key in RESOURCES}
        elif not name:
            pending_gpu += amount["nvidia.com/gpu"]
    rows = []
    for node in nodes:
        name = node["metadata"]["name"]
        if name not in used:
            continue
        alloc = node["status"].get("allocatable", {})
        require(all(key in alloc for key in RESOURCES), f"allocatable resource missing at {name}")
        free = {key: quantity(alloc[key]) - used[name][key] for key in RESOURCES}
        ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in node["status"].get("conditions", []))
        labels = node["metadata"].get("labels", {})
        selectors = {"gpu.h3c.io/pool": "general", "nvidia.com/gpu.count": "8", "rdma.h3c.io/network": "ib"}
        selectors_ok = all(labels.get(key) == value for key, value in selectors.items())
        taints_ok = all(t.get("effect") not in ("NoSchedule", "NoExecute") or (t.get("key") == "nvidia.com/gpu" and t.get("effect") == "NoSchedule") for t in node.get("spec", {}).get("taints", []))
        need = {"cpu": Decimal(32), "memory": quantity("80Gi"), "nvidia.com/gpu": Decimal(6), "rdma/hca_shared_devices": Decimal(1)}
        rows.append({"name": name, "ready": ready, "cordoned": bool(node.get("spec", {}).get("unschedulable")), "selectors_ok": selectors_ok, "taints_ok": taints_ok, "free": {key: str(value) for key, value in free.items()}, "used": {key: str(value) for key, value in used[name].items()}, "fits": ready and not node.get("spec", {}).get("unschedulable") and selectors_ok and taints_ok and all(free[key] >= need[key] for key in RESOURCES), "image_digest_listed": any(IMAGE.split("@", 1)[1] in image_name for image in node["status"].get("images", []) for image_name in image_names(image))})
    return {"nodes": sorted(rows, key=lambda row: row["name"]), "unscheduled_gpu_requests": str(pending_gpu), "budget_fits": all(row["fits"] for row in rows) and pending_gpu == 0, "meaning": "scheduler requests, not measured GPU utilization; image list does not prove layer completeness"}


def capture(client, repo):
    identities = [obj for obj in client.get("namespaces") if obj["metadata"]["name"] == "kube-system"]
    require(len(identities) == 1 and identities[0]["metadata"].get("uid"), "cluster identity unavailable")
    namespaces = {}
    for namespace, service in (("gpu-serving", "vllm-openai"), (NS, "v41f-flash-openai")):
        workloads = client.get("pods,deployments,statefulsets,leaderworkersets,daemonsets,jobs", namespace)
        services = client.get("services", namespace)
        slices = client.get("endpointslices", namespace)
        selected = [obj for obj in services if obj["metadata"]["name"] == service]
        require(len(selected) == 1, f"service missing/duplicated: {namespace}/{service}")
        selected_slices = [obj for obj in slices if obj["metadata"].get("labels", {}).get("kubernetes.io/service-name") == service]
        require(selected_slices, f"EndpointSlice not observed: {namespace}/{service}")
        ready = sum(1 for obj in selected_slices for endpoint in endpoints(obj) if endpoint.get("conditions", {}).get("ready") is True and endpoint.get("addresses") and endpoint.get("conditions", {}).get("terminating") is not True)
        namespaces[namespace] = {"workloads": [{**meta(obj), "kind": obj["kind"]} for obj in workloads], "service": {**meta(selected[0]), "spec": selected[0]["spec"]}, "endpoint_slices": [{**meta(obj), "endpoint_count": len(endpoints(obj))} for obj in selected_slices], "ready_endpoints": ready, "online": ready > 0}
    retained = []
    for resource in ("configmaps", "persistentvolumeclaims", "resourcequotas", "limitranges", "podgroups"):
        for obj in client.get(resource, NS):
            item = {**meta(obj), "kind": obj["kind"]}
            if obj["kind"] == "ConfigMap":
                item["key_sha256"] = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in obj.get("data", {}).items()}
            else:
                item["spec"] = obj.get("spec", {})
                item["status"] = obj.get("status", {})
            retained.append(item)
    retained.sort(key=lambda item: (item["kind"], item["name"]))
    cm = [obj for obj in retained if obj["kind"] == "ConfigMap" and obj["name"] == "v41f-entrypoint"]
    require(len(cm) == 1, "entrypoint ConfigMap missing")
    weights = repo / MANIFEST
    weights_root = Path("/hf3fs-jd/data/deepseek-v41-flash-serving/weights")
    index = weights_root / "model.safetensors.index.json"
    asset = {"path": str(weights_root), "directory_present": weights_root.is_dir(), "index_present": index.is_file(), "integrity": "NOT_VERIFIED"}
    if index.is_file():
        data = json.loads(index.read_text())
        require(isinstance(data.get("weight_map"), dict) and data["weight_map"], "empty weight index")
        files = sorted(set(data["weight_map"].values()))
        require(all(Path(name).name == name and name.endswith(".safetensors") for name in files), "unsafe weight index path")
        asset.update({"index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(), "shards": len(files), "missing_or_empty": [name for name in files if not (weights_root / name).is_file() or (weights_root / name).stat().st_size == 0]})
    nodes = client.get("nodes")
    pods = client.get("pods")
    lifecycle = history(repo)
    historical_consistency = not any(value["workloads"] or value["ready_endpoints"] for value in namespaces.values())
    return {"schema": 1, "captured_at": now(), "owner": "S1", "cluster_uid": identities[0]["metadata"]["uid"], "requirement": "resident OpenAI inference, not cancelled", "production_changed": False, "namespaces": namespaces, "retained": retained, "capacity": capacity(nodes, pods), "lifecycle": lifecycle, "historical_stop_consistency": "CONSISTENT" if historical_consistency else "DRIFT", "resident_requirement": "UNMET" if not any(value["online"] for value in namespaces.values()) else "HTTP_ACCEPTANCE_REQUIRED", "assets": asset, "manifest_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}


def candidate(repo):
    objects = list(yaml.safe_load_all((repo / MANIFEST).read_text()))
    result = []
    for obj in objects:
        require(obj and obj.get("metadata", {}).get("namespace") == NS, "manifest contains an unexpected namespace")
        if obj["kind"] == "Service":
            require(obj["metadata"]["name"] == "v41f-flash-openai" and obj["spec"]["type"] == "ClusterIP", "unexpected Service")
            continue
        require(obj["kind"] in ("LeaderWorkerSet", "PodGroup") and obj["metadata"]["name"] == NAME, "unexpected production target")
        result.append(copy.deepcopy(obj))
    require({obj["kind"] for obj in result} == {"LeaderWorkerSet", "PodGroup"} and len(result) == 2, "expected exactly LWS and PodGroup")
    group = next(obj for obj in result if obj["kind"] == "PodGroup")
    lws = next(obj for obj in result if obj["kind"] == "LeaderWorkerSet")
    require(group["spec"]["minMember"] == 4 and lws["spec"]["replicas"] == 1, "unexpected replica/gang size")
    template = lws["spec"]["leaderWorkerTemplate"]
    require(template["size"] == 4 and template["restartPolicy"] == "RecreateGroupOnPodRestart", "unexpected LWS group contract")
    for role in ("leaderTemplate", "workerTemplate"):
        spec = template[role]["spec"]
        require(len(spec["containers"]) == 1 and spec["containers"][0]["image"] == IMAGE, "unexpected container/image")
        amount = requests(spec)
        require(amount == {"cpu": Decimal(32), "memory": quantity("80Gi"), "nvidia.com/gpu": Decimal(6), "rdma/hca_shared_devices": Decimal(1)}, "unexpected budget: never restore old 32-GPU deployment")
        # Prevent an unbounded external image pull during recovery.
        spec["containers"][0]["imagePullPolicy"] = "Never"
        container = spec["containers"][0]
        container["command"] = ["python3", "-B", "/opt/v41f-repair/runtime_launcher.py"]
        container.pop("args", None)
        container["volumeMounts"].append({"name": "repair-launcher", "mountPath": "/opt/v41f-repair", "readOnly": True})
        spec["volumes"].append({"name": "repair-launcher", "configMap": {"name": LAUNCHER}})
    launcher = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": LAUNCHER, "namespace": NS}, "immutable": True, "data": {"runtime_launcher.py": (Path(__file__).parent / "runtime_launcher.py").read_text()}}
    return [launcher, *result]


def local_write(path, value):
    require(not path.exists(), f"refusing overwrite: {path}")
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def atomic_receipt(path, value):
    descriptor, temporary = tempfile.mkstemp(prefix="receipt-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def fresh(value, max_age=300):
    stamp = datetime.fromisoformat(value["captured_at"])
    require(stamp.tzinfo is not None, "timestamp lacks timezone")
    age = (datetime.now(timezone.utc) - stamp).total_seconds()
    require(0 <= age <= max_age, "evidence stale/future; capture afresh")


def authorize(approval, action, plan):
    require(isinstance(approval, dict), "approval must be an object")
    fresh(approval)
    require(approval.get("approved_by") and approval.get("reference"), "chair approval identity/reference missing")
    require(approval.get("action") == action and approval.get("plan_sha256") == digest(plan), "approval action/plan mismatch")
    require(approval.get("namespace") == NS and approval.get("name") == NAME, "approval target mismatch")
    require(approval.get("cleanup_window_closed") is True, "chair must confirm cleanup window closed")


def apply_gate(report, plan, approval):
    authorize(approval, "apply", plan)
    fresh(report)
    require(report["cluster_uid"] == plan["cluster_uid"] == approval.get("cluster_uid"), "cluster identity mismatch")
    require(report["capacity"]["budget_fits"], "four-node budget unavailable or pending GPU competition")
    require(not report["namespaces"][NS]["workloads"], "namespace has concurrent workloads")
    require(not any(obj["kind"] == "PodGroup" and obj["name"] == NAME for obj in report["retained"]), "PodGroup already exists")
    require(not any(obj["kind"] == "ConfigMap" and obj["name"] == LAUNCHER for obj in report["retained"]), "repair launcher ConfigMap already exists")
    require(approval.get("ack_python_launcher_runtime_not_run") is True, "new file-based launcher requires explicit chair acknowledgment of untested runtime")
    require(report["manifest_sha256"] == plan["manifest_sha256"], "manifest drift")
    require(digest(report["retained"]) == plan["retained_sha256"], "retained asset drift since prepare")
    require(report["namespaces"][NS]["service"] == plan["service_before"], "Service drift since prepare")
    claims = [obj for obj in report["retained"] if obj["kind"] == "PersistentVolumeClaim" and obj["name"] == "v41f-weights-3fs"]
    require(len(claims) == 1 and claims[0]["status"].get("phase") == "Bound", "3FS PVC not Bound")
    maps = [obj for obj in report["retained"] if obj["kind"] == "ConfigMap" and obj["name"] == "v41f-entrypoint"]
    require(len(maps) == 1 and set(maps[0].get("key_sha256", {})) == {"v41f-entrypoint.sh", "sitecustomize.py", "dsv41_eager_trim_patch.py"}, "entrypoint patch key set mismatch")
    quotas = [obj for obj in report["retained"] if obj["kind"] == "ResourceQuota" and obj["name"] == "v41f-capacity"]
    require(len(quotas) == 1, "capacity quota missing")
    status = quotas[0]["status"]
    for key, amount in {"requests.cpu": "128", "requests.memory": "320Gi", "requests.nvidia.com/gpu": "24", "pods": "4"}.items():
        require(key in status.get("hard", {}) and key in status.get("used", {}), f"quota evidence absent: {key}")
        require(quantity(status["hard"][key]) - quantity(status["used"][key]) >= quantity(amount), f"quota budget unavailable: {key}")
    asset = report["assets"]
    require(asset.get("shards") == 48 and asset.get("missing_or_empty") == [], "weight inventory incomplete")
    checks = approval.get("asset_verification", {})
    require(checks.get("weights_index_sha256") == asset.get("index_sha256") and checks.get("weights_integrity") == WEIGHT_PROOF, "structural/history checksum approval missing; runtime/fullhash not implied")
    require(checks.get("entrypoint_bytes_match") is True, "entrypoint byte equality acknowledgment missing; runtime is untested")
    require(checks.get("node_images_complete") == {name: IMAGE for name in NODES}, "per-node complete image verification missing")
    require(checks.get("node_3fs_rdma") == {name: "PASS" for name in NODES}, "node 3FS/RDMA verification missing")
    require(checks.get("evidence_reference"), "asset verification evidence reference missing")


def verified_assets(assets, report, approval):
    fresh(assets)
    require(approval.get("assets_sha256") == digest(assets), "approval asset-report digest mismatch")
    require(assets.get("verdict") == "ASSETS_STRUCTURALLY_READY_NOT_STARTED", "asset report not ready")
    weights = assets["weights"]
    require(weights["index_sha256"] == report["assets"]["index_sha256"] and weights["structure"] == "PASS", "weight structure/index proof mismatch")
    require(weights["historic_metadata_unchanged"] is True and len(weights["shards"]) == 48, "historical verified weight metadata changed")
    require(weights.get("integrity") == WEIGHT_PROOF, "structural/history proof classification missing")
    require(weights["current_full_sha256"] == "PASS" or (weights["current_full_sha256"] == "NOT_RUN" and approval.get("ack_current_fullhash_not_run") is True), "full checksum absent without explicit chair acknowledgment")
    require(assets["entrypoint"]["bytes_match"] is True, "entrypoint byte equality proof absent")
    live = next(obj for obj in report["retained"] if obj["kind"] == "ConfigMap" and obj["name"] == "v41f-entrypoint")
    require(live["key_sha256"] == assets["entrypoint"]["live_key_sha256"], "live entrypoint drift since asset preflight")
    require(len(assets["nodes"]) == 4 and {row["name"] for row in assets["nodes"]} == set(NODES), "four-node asset proof missing")
    require(all(row["verdict"] == "PASS" and row["complete_image"] == IMAGE for row in assets["nodes"]), "image/node preflight not passed")


def delete_options(uid, resource_version):
    require(isinstance(uid, str) and uid and isinstance(resource_version, str) and resource_version, "rollback identity absent")
    return {"apiVersion": "v1", "kind": "DeleteOptions", "propagationPolicy": "Foreground", "preconditions": {"uid": uid, "resourceVersion": resource_version}}


def transaction(client, plan, out):
    receipt = {"schema": 1, "captured_at": now(), "plan_sha256": digest(plan), "created": [], "complete": False}
    # Journal is persisted after every mutation, including partial-create failures.
    receipt_path = out / "receipt.json"
    local_write(receipt_path, receipt)
    for obj in plan["objects"]:
        receipt["inflight"] = {"kind": obj["kind"], "name": obj["metadata"]["name"], "namespace": NS}
        atomic_receipt(receipt_path, receipt)
        response = json.loads(client.run(["create", "-f", "-", "-o", "json"], json.dumps(obj)))
        require(response.get("kind") == obj["kind"], "create response kind mismatch")
        require(response["metadata"].get("uid") and response["metadata"].get("resourceVersion"), "create response identity absent; reconcile inflight before rollback")
        receipt["created"].append({"kind": response["kind"], **meta(response)})
        receipt["inflight"] = None
        atomic_receipt(receipt_path, receipt)
    receipt["complete"] = True
    atomic_receipt(receipt_path, receipt)
    return receipt


def revert(client, plan, receipt, approval):
    authorize(approval, "revert", plan)
    require(receipt.get("plan_sha256") == digest(plan) and receipt.get("created"), "receipt does not bind this plan or contains no created objects")
    require(not receipt.get("inflight"), "ambiguous create must be reconciled; never delete by name")
    identity = [obj for obj in client.get("namespaces") if obj["metadata"]["name"] == "kube-system"]
    require(len(identity) == 1 and identity[0]["metadata"]["uid"] == plan["cluster_uid"] == approval.get("cluster_uid"), "rollback cluster identity mismatch")
    targets = receipt["created"]
    require(len(targets) <= 3 and len({item["kind"] for item in targets}) == len(targets), "invalid rollback target set")
    for obj in targets:
        require(obj.get("kind") in URI and obj.get("name") == (LAUNCHER if obj["kind"] == "ConfigMap" else NAME) and obj.get("namespace") == NS, "rollback target outside S1 scope")
    resolved = []
    for obj in sorted(targets, key=lambda item: ("LeaderWorkerSet", "PodGroup", "ConfigMap").index(item["kind"])):
        current = json.loads(client.run(["get", "--raw", URI[obj["kind"]]]))
        require(current["metadata"]["uid"] == obj["uid"], "rollback UID mismatch: resource replaced, stop")
        options = delete_options(obj["uid"], current["metadata"]["resourceVersion"])
        resolved.append((obj, options))
    for obj, options in resolved:
        client.run(["delete", "--raw", URI[obj["kind"]], "-f", "-"], json.dumps(options))
    return {"captured_at": now(), "deletion_requested": [obj["kind"] for obj in targets], "uid_preconditions": [{"kind": obj["kind"], "name": obj["name"], "uid": options["preconditions"]["uid"], "resourceVersion": options["preconditions"]["resourceVersion"]} for obj, options in resolved], "acceptance": "WAIT_FOR_GROUP_AND_OWNED_PODS_ABSENT", "preserved": ["Service", "retained ConfigMap", "PV", "PVC", "weights"]}


def retained_signature(items):
    result = []
    for item in items:
        if item["kind"] == "PodGroup" or (item["kind"] == "ConfigMap" and item["name"] == LAUNCHER):
            continue
        row = {key: item.get(key) for key in ("kind", "name", "namespace", "uid")}
        if item["kind"] == "ConfigMap":
            row["key_sha256"] = item["key_sha256"]
        else:
            row["spec"] = item["spec"]
        result.append(row)
    return sorted(result, key=lambda item: (item["kind"], item["name"]))


def verify_revert(report, plan, receipt):
    require(receipt.get("plan_sha256") == digest(plan) and receipt.get("created"), "rollback verification receipt/plan mismatch")
    require(not receipt.get("inflight"), "ambiguous create cannot be verified")
    require(report["cluster_uid"] == plan["cluster_uid"], "rollback verification cluster mismatch")
    require(not report["namespaces"][NS]["workloads"], "serving workload/owned Pod still present")
    require(not any(item["kind"] == "PodGroup" and item["name"] == NAME for item in report["retained"]), "serving PodGroup still present")
    require(not any(item["kind"] == "ConfigMap" and item["name"] == LAUNCHER for item in report["retained"]), "repair launcher ConfigMap still present")
    before_service = {key: value for key, value in plan["service_before"].items() if key != "resourceVersion"}
    after_service = {key: value for key, value in report["namespaces"][NS]["service"].items() if key != "resourceVersion"}
    require(after_service == before_service, "preserved Service identity/spec changed")
    require(retained_signature(report["retained"]) == retained_signature(plan["retained_before"]), "preserved CM/PVC/quota/limits identity or content changed")
    require(report["assets"]["index_sha256"] == plan["weights_index_sha256"] and report["assets"]["missing_or_empty"] == [], "preserved weight inventory/index changed")
    require(report["namespaces"][NS]["ready_endpoints"] == 0, "serving endpoint still present")
    return {"captured_at": now(), "verdict": "REVERT_VERIFIED", "production_changed": False, "weights_full_bytes": "NOT_VERIFIED", "meaning": "owned namespace workloads absent; retained identity/spec/CM hashes and weight inventory/index unchanged"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "prepare", "apply", "revert", "verify-revert"))
    parser.add_argument("--repo", type=Path, default=Path("/data/dev/infra"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args(argv)
    require(os.getuid() == pwd.getpwnam("infra").pw_uid, "must run via sudo -n -u infra")
    require(args.out.resolve().is_relative_to(ROOT.resolve()) and args.out.resolve() != ROOT.resolve(), "output outside exclusive S1 evidence root")
    require(not args.out.exists(), "output directory already exists; preserve prior evidence")
    args.out.mkdir(parents=True)
    journal = []
    client = Client(journal)
    report = {"captured_at": now(), "owner": "S1", "verdict": "INVALID"}
    rc = 2
    try:
        if args.mode in ("check", "prepare", "apply", "verify-revert"):
            report = capture(client, args.repo)
        if args.mode == "check":
            report["verdict"] = "FAIL" if report["resident_requirement"] == "UNMET" else "UNVERIFIED"
            rc = 1
        elif args.mode == "prepare":
            plan = {"schema": 1, "captured_at": now(), "namespace": NS, "name": NAME, "cluster_uid": report["cluster_uid"], "objects": candidate(args.repo), "manifest_sha256": report["manifest_sha256"], "retained_sha256": digest(report["retained"]), "retained_before": report["retained"], "weights_index_sha256": report["assets"].get("index_sha256"), "service_before": report["namespaces"][NS]["service"], "production_changed": False, "approval_required": True, "budget": {"pods": 4, "gpu": 24, "cpu": 128, "memory": "320Gi"}, "backup": "retained hashes/service spec in report; no retained objects modified", "rollback": "UID/resourceVersion-precondition whole LWS then PodGroup; preserve all retained assets"}
            local_write(args.out / "plan.json", plan)
            report["plan_sha256"] = digest(plan)
            report["candidate_sha256"] = digest(plan["objects"])
            report["launcher_sha256"] = hashlib.sha256((Path(__file__).parent / "runtime_launcher.py").read_bytes()).hexdigest()
            report["verdict"] = "PREPARED_NOT_APPROVED"
            rc = 0
        else:
            require(args.plan, "plan required")
            plan = json.loads(args.plan.read_text())
            require(plan["objects"] == candidate(args.repo), "candidate drift or edited plan")
            if args.mode == "verify-revert":
                require(args.receipt, "rollback receipt required")
                report["revert"] = verify_revert(report, plan, json.loads(args.receipt.read_text()))
                report["verdict"] = report["revert"]["verdict"]
                rc = 0
                return rc
            require(args.approval, "production mutation requires chair approval file")
            approval = json.loads(args.approval.read_text())
            if args.mode == "apply":
                require(args.assets, "fresh machine-readable asset preflight required")
                verified_assets(json.loads(args.assets.read_text()), report, approval)
                apply_gate(report, plan, approval)
                for obj in plan["objects"]:
                    client.run(["create", "--dry-run=server", "-f", "-", "-o", "name"], json.dumps(obj))
                report["receipt"] = transaction(client, plan, args.out)
                report["production_changed"] = True
                report["verdict"] = "CREATED_NOT_ACCEPTED"
            else:
                require(args.receipt, "rollback receipt required")
                report["revert"] = revert(client, plan, json.loads(args.receipt.read_text()), approval)
                report["production_changed"] = True
                report["verdict"] = "DELETION_REQUESTED_NOT_ACCEPTED"
            rc = 0
    except (Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        report["verdict"] = "INVALID"
        report["first_cause"] = str(exc)
        report["partial_mutation_possible"] = args.mode in ("apply", "revert") and any(event["args"][0] in ("create", "delete") and "--dry-run=server" not in event["args"] for event in journal)
        rc = 2
    finally:
        report["journal"] = journal
        local_write(args.out / "report.json", report)
        line = f"SERVING_REPAIR verdict={report['verdict']} captured_at={report['captured_at']} owner=S1 mode={args.mode} rc={rc} report={args.out / 'report.json'}"
        (args.out / "run.log").write_text(line + "\n")
        print(line)
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Invalid as exc:
        print(f"SERVING_REPAIR verdict=INVALID first_cause={exc}", file=sys.stderr)
        raise SystemExit(2)
