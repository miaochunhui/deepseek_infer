#!/usr/bin/env python3
"""CPU-only tests; fixture API never creates any production resources."""

import copy
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import serving_repair as repair
import accept_serving
import ha_assessment
import preflight_assets
import runtime_launcher
import build_delivery
import evidence_report
import audit_ha


def metadata(name, namespace=None, uid="fixture-uid", version="1"):
    return {"name": name, "namespace": namespace, "uid": uid, "resourceVersion": version}


def node(name):
    return {"metadata": {**metadata(name), "labels": {"gpu.h3c.io/pool": "general", "nvidia.com/gpu.count": "8", "rdma.h3c.io/network": "ib"}}, "spec": {}, "status": {"allocatable": {"cpu": "232", "memory": "103Gi", "nvidia.com/gpu": "8", "rdma/hca_shared_devices": "1000"}, "conditions": [{"type": "Ready", "status": "True"}], "images": []}}


def pod(phase="Running", gpu="1", name="h3c0"):
    return {"metadata": metadata("fixture-pod", "other-tenant"), "spec": {"nodeName": name, "containers": [{"resources": {"requests": {"nvidia.com/gpu": gpu, "memory": "1Gi", "cpu": "1"}}}]}, "status": {"phase": phase}}


class FakeClient:
    def __init__(self, fail_second=False, replace_uid=False):
        self.calls = []
        self.fail_second = fail_second
        self.replace_uid = replace_uid

    def get(self, resource, namespace=None):
        return [{"metadata": metadata("kube-system", uid="fixture-cluster")}]

    def run(self, args, payload=None):
        self.calls.append((args, payload))
        if args[0] == "create":
            if self.fail_second and len(self.calls) == 2:
                raise repair.Invalid("fixture API rejected second create")
            obj = json.loads(payload)
            obj["metadata"].update(uid="created-" + obj["kind"], resourceVersion="12")
            return json.dumps(obj)
        if args[0] == "get":
            kind = "LeaderWorkerSet" if "leaderworkersets" in args[-1] else ("ConfigMap" if "configmaps" in args[-1] else "PodGroup")
            return json.dumps({"metadata": metadata(repair.LAUNCHER if kind == "ConfigMap" else repair.NAME, repair.NS, "foreign-uid" if self.replace_uid else "created-" + kind, "13")})
        return json.dumps({"kind": "Status", "status": "Success"})


class ServingTests(unittest.TestCase):
    def test_delivery_binds_patch_and_destination_preimages(self):
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as temporary:
            root = Path(temporary)
            source = root / "source"
            target = root / "target"
            source.mkdir()
            (source / "a.py").write_text("new_line\n")
            value = build_delivery.bundle(source, target)
            name = "ops/h3c-gpu-cluster/repair-20261010/serving/a.py"
            self.assertEqual(value["target_absent"], [name])
            self.assertEqual(value["patch_sha256"], build_delivery.sha(value["patch"].encode()))
            self.assertEqual(value["file_sha256"][name], build_delivery.sha(b"new_line\n"))
            destination = target / name
            destination.parent.mkdir(parents=True)
            destination.write_text("old_line\n")
            value = build_delivery.bundle(source, target)
            self.assertEqual(value["target_absent"], [])
            self.assertEqual(value["target_before_sha256"][name], build_delivery.sha(b"old_line\n"))
            self.assertIn("-old_line\n+new_line\n", value["patch"])

    def test_evidence_counter_missing_is_not_silent_zero(self):
        self.assertEqual(evidence_report.counters("oom 0\noom_kill 2"), {"oom": 0, "oom_kill": 2})
        with self.assertRaises(repair.Invalid):
            evidence_report.counters("oom 0\noom 1")

    def setUp(self):
        self.nodes = [node(name) for name in repair.NODES]
        self.plan = {"cluster_uid": "fixture-cluster", "objects": [{"kind": kind, "metadata": metadata(repair.NAME, repair.NS)} for kind in ("PodGroup", "LeaderWorkerSet")], "manifest_sha256": "fixture-manifest", "service_before": {"name": "v41f-flash-openai"}}
        retained = [
            {"kind": "PersistentVolumeClaim", "name": "v41f-weights-3fs", "spec": {}, "status": {"phase": "Bound"}},
            {"kind": "ConfigMap", "name": "v41f-entrypoint", "key_sha256": {key: "fixture-hash" for key in ("v41f-entrypoint.sh", "sitecustomize.py", "dsv41_eager_trim_patch.py")}},
            {"kind": "ResourceQuota", "name": "v41f-capacity", "spec": {}, "status": {"hard": {"requests.cpu": "256", "requests.memory": "320Gi", "requests.nvidia.com/gpu": "24", "pods": "24"}, "used": {"requests.cpu": "0", "requests.memory": "0", "requests.nvidia.com/gpu": "0", "pods": "0"}}},
        ]
        self.plan["retained_sha256"] = repair.digest(retained)
        self.report = {"captured_at": repair.now(), "cluster_uid": "fixture-cluster", "capacity": {"budget_fits": True}, "manifest_sha256": "fixture-manifest", "retained": retained, "namespaces": {repair.NS: {"workloads": [], "service": self.plan["service_before"]}}, "assets": {"shards": 48, "missing_or_empty": [], "index_sha256": "fixture-index"}}
        self.approval = {"captured_at": repair.now(), "cluster_uid": "fixture-cluster", "approved_by": "fixture-chair", "reference": "fixture-only-no-production", "action": "apply", "namespace": repair.NS, "name": repair.NAME, "plan_sha256": repair.digest(self.plan), "cleanup_window_closed": True, "asset_verification": {"weights_index_sha256": "fixture-index", "weights_integrity": repair.WEIGHT_PROOF, "entrypoint_bytes_match": True, "node_images_complete": {name: repair.IMAGE for name in repair.NODES}, "node_3fs_rdma": {name: "PASS" for name in repair.NODES}, "evidence_reference": "fixture-assets"}}
        self.approval["ack_python_launcher_runtime_not_run"] = True

    def test_fixture_is_pure_and_not_production_client(self):
        client = FakeClient()
        self.assertEqual(client.calls, [])
        self.assertNotIsInstance(client, repair.Client)

    def test_null_endpoint_is_observed_zero(self):
        self.assertEqual(repair.endpoints({"endpoints": None}), [])

    def test_missing_endpoint_is_invalid_not_zero(self):
        with self.assertRaises(repair.Invalid):
            repair.endpoints({})

    def test_null_image_names_are_not_target_digest(self):
        self.nodes[0]["status"]["images"] = [{"names": None}, {"names": [repair.IMAGE]}]
        self.assertTrue(repair.capacity(self.nodes, [])["nodes"][0]["image_digest_listed"])
        with self.assertRaises(repair.Invalid):
            repair.image_names({"names": "not-an-array"})

    def test_empty_input_not_success(self):
        for value in (None, {}, "", {"items": None}):
            with self.subTest(value=value), self.assertRaises(repair.Invalid):
                repair.list_items(value, "fixture")

    def test_paginated_list_not_success(self):
        with self.assertRaises(repair.Invalid):
            repair.list_items({"items": [], "metadata": {"continue": "next-page"}}, "fixture")

    def test_forbidden_preserves_first_cause(self):
        journal = []
        response = subprocess.CompletedProcess([], 1, "", "Forbidden: cannot list endpointslices")
        with patch.object(repair.subprocess, "run", return_value=response):
            with self.assertRaises(repair.Invalid):
                repair.Client(journal).get("endpointslices", repair.NS)
        self.assertEqual(journal[0]["rc"], 1)
        self.assertIn("Forbidden", journal[0]["stderr"])

    def test_quantity(self):
        self.assertEqual(repair.quantity("100m"), Decimal("0.1"))
        self.assertEqual(repair.quantity("1Gi"), Decimal(1073741824))
        with self.assertRaises(repair.Invalid):
            repair.quantity("unknown")

    def test_terminal_pods_do_not_reserve_gpu(self):
        result = repair.capacity(self.nodes, [pod("Failed", "8"), pod("Succeeded", "8")])
        self.assertEqual(result["nodes"][0]["free"]["nvidia.com/gpu"], "8")
        self.assertTrue(result["budget_fits"])

    def test_deleting_running_pods_still_reserve_gpu(self):
        value = pod("Running", "3")
        value["metadata"]["deletionTimestamp"] = repair.now()
        self.assertFalse(repair.capacity(self.nodes, [value])["budget_fits"])

    def test_pending_gpu_competition_blocks(self):
        self.assertFalse(repair.capacity(self.nodes, [pod("Pending", "1", None)])["budget_fits"])

    def test_missing_node_blocks(self):
        with self.assertRaises(repair.Invalid):
            repair.capacity(self.nodes[:-1], [])

    def test_missing_allocatable_is_not_zero(self):
        del self.nodes[0]["status"]["allocatable"]["nvidia.com/gpu"]
        with self.assertRaises(repair.Invalid):
            repair.capacity(self.nodes, [])

    def test_cordon_and_taints_block(self):
        for spec in ({"unschedulable": True}, {"taints": [{"key": "other-tenant", "effect": "NoSchedule"}]}):
            self.nodes[0]["spec"] = spec
            self.assertFalse(repair.capacity(self.nodes, [])["budget_fits"])

    def test_init_sidecar_overhead_accounting(self):
        spec = {"containers": [{"resources": {"requests": {"cpu": "4"}}}], "initContainers": [{"restartPolicy": "Always", "resources": {"requests": {"cpu": "2"}}}, {"resources": {"requests": {"cpu": "8"}}}], "overhead": {"cpu": "1"}}
        self.assertEqual(repair.requests(spec)["cpu"], Decimal(11))

    def test_apply_gate_positive_fixture(self):
        repair.apply_gate(self.report, self.plan, self.approval)

    def test_no_cleanup_ack_blocks(self):
        self.approval["cleanup_window_closed"] = False
        with self.assertRaises(repair.Invalid):
            repair.apply_gate(self.report, self.plan, self.approval)

    def test_plan_target_or_digest_tamper_blocks(self):
        for key, value in (("namespace", "gpu-serving"), ("plan_sha256", "wrong"), ("action", "revert"), ("cluster_uid", "other-cluster")):
            approval = {**self.approval, key: value}
            with self.subTest(key=key), self.assertRaises(repair.Invalid):
                repair.apply_gate(self.report, self.plan, approval)

    def test_stale_approval_blocks(self):
        self.approval["captured_at"] = "2026-09-15T07:12:00+08:00"
        with self.assertRaises(repair.Invalid):
            repair.apply_gate(self.report, self.plan, self.approval)

    def test_asset_verification_is_required(self):
        for key in self.approval["asset_verification"]:
            approval = copy.deepcopy(self.approval)
            del approval["asset_verification"][key]
            with self.subTest(key=key), self.assertRaises(repair.Invalid):
                repair.apply_gate(self.report, self.plan, approval)

    def test_concurrent_workload_blocks(self):
        self.report["namespaces"][repair.NS]["workloads"] = [{"kind": "Job"}]
        with self.assertRaises(repair.Invalid):
            repair.apply_gate(self.report, self.plan, self.approval)

    def test_retained_asset_drift_blocks(self):
        self.report["retained"][0]["status"]["phase"] = "Pending"
        with self.assertRaises(repair.Invalid):
            repair.apply_gate(self.report, self.plan, self.approval)

    def test_quota_budget_blocks(self):
        self.report["retained"][2]["status"]["used"]["requests.memory"] = "1Gi"
        self.plan["retained_sha256"] = repair.digest(self.report["retained"])
        self.approval["plan_sha256"] = repair.digest(self.plan)
        with self.assertRaises(repair.Invalid):
            repair.apply_gate(self.report, self.plan, self.approval)

    def test_partial_create_keeps_receipt(self):
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            out = Path(directory)
            with self.assertRaises(repair.Invalid):
                repair.transaction(FakeClient(fail_second=True), self.plan, out)
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertEqual(len(receipt["created"]), 1)
            self.assertEqual(receipt["inflight"]["kind"], "LeaderWorkerSet")
            self.assertFalse(receipt["complete"])

    def test_create_and_revert_fixture_uses_uid_and_version(self):
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            receipt = repair.transaction(FakeClient(), self.plan, Path(directory))
        client = FakeClient()
        approval = {**self.approval, "action": "revert"}
        result = repair.revert(client, self.plan, receipt, approval)
        deletes = [(args, json.loads(body)) for args, body in client.calls if args[0] == "delete"]
        self.assertEqual(len(deletes), 2)
        self.assertIn("leaderworkersets", deletes[0][0][2])
        self.assertEqual(deletes[0][1]["preconditions"], {"uid": "created-LeaderWorkerSet", "resourceVersion": "13"})
        self.assertIn("PVC", result["preserved"])

    def test_replaced_uid_refuses_revert_without_delete(self):
        receipt = {"plan_sha256": repair.digest(self.plan), "created": [{"kind": "LeaderWorkerSet", "name": repair.NAME, "namespace": repair.NS, "uid": "created-LeaderWorkerSet"}]}
        client = FakeClient(replace_uid=True)
        with self.assertRaises(repair.Invalid):
            repair.revert(client, self.plan, receipt, {**self.approval, "action": "revert"})
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0][0][0], "get")

    def test_ambiguous_create_refuses_revert(self):
        receipt = {"plan_sha256": repair.digest(self.plan), "created": [{"kind": "PodGroup"}], "inflight": {"kind": "LeaderWorkerSet"}}
        with self.assertRaises(repair.Invalid):
            repair.revert(FakeClient(), self.plan, receipt, {**self.approval, "action": "revert"})

    def test_actual_history_does_not_cancel_resident_requirement(self):
        result = repair.history(Path("/data/dev/infra"))
        self.assertEqual(result["v41f"]["historical_state"], "STOPPED_BY_USER")
        self.assertFalse(result["w4a16"]["current_requirement_cancelled"])

    def test_actual_candidate_has_no_service_and_no_32_gpu(self):
        result = repair.candidate(Path("/data/dev/infra"))
        self.assertEqual({obj["kind"] for obj in result}, {"LeaderWorkerSet", "PodGroup", "ConfigMap"})
        template = next(obj for obj in result if obj["kind"] == "LeaderWorkerSet")["spec"]["leaderWorkerTemplate"]
        for role in ("leaderTemplate", "workerTemplate"):
            self.assertEqual(repair.requests(template[role]["spec"])["nvidia.com/gpu"], Decimal(6))
            self.assertEqual(template[role]["spec"]["containers"][0]["imagePullPolicy"], "Never")
            self.assertEqual(template[role]["spec"]["containers"][0]["command"], ["python3", "-B", "/opt/v41f-repair/runtime_launcher.py"])

    def test_machine_asset_proof_requires_hash_ack(self):
        assets = {"captured_at": repair.now(), "verdict": "ASSETS_STRUCTURALLY_READY_NOT_STARTED", "weights": {"index_sha256": "fixture-index", "structure": "PASS", "integrity": repair.WEIGHT_PROOF, "historic_metadata_unchanged": True, "shards": [{}] * 48, "current_full_sha256": "NOT_RUN"}, "entrypoint": {"bytes_match": True, "live_key_sha256": self.report["retained"][1]["key_sha256"]}, "nodes": [{"name": name, "verdict": "PASS", "complete_image": repair.IMAGE} for name in repair.NODES]}
        approval = {**self.approval, "assets_sha256": repair.digest(assets)}
        with self.assertRaises(repair.Invalid):
            repair.verified_assets(assets, self.report, approval)
        approval["ack_current_fullhash_not_run"] = True
        repair.verified_assets(assets, self.report, approval)
        assets["nodes"][0]["verdict"] = "FAIL"
        approval["assets_sha256"] = repair.digest(assets)
        with self.assertRaises(repair.Invalid):
            repair.verified_assets(assets, self.report, approval)

    def test_safetensors_structure_mutants(self):
        import struct
        header = {"tensor": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            path = Path(directory) / "fixture.safetensors"
            raw = json.dumps(header).encode()
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"1234")
            result = preflight_assets.safetensors_structure(path, {"tensor"})
            self.assertEqual(result["tensors"], 1)
            with self.assertRaises(repair.Invalid):
                preflight_assets.safetensors_structure(path, {"wrong-tensor"})
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"123")
            with self.assertRaises(repair.Invalid):
                preflight_assets.safetensors_structure(path, {"tensor"})

    def test_remote_argument_quotes_do_not_expand_glob(self):
        response = subprocess.CompletedProcess([], 0, "fixture", "")
        with patch.object(preflight_assets.subprocess, "run", return_value=response) as run:
            self.assertEqual(preflight_assets.ssh("h3c0", ["curl", "--noproxy", "*", "http://10.0.0.1"]), "fixture")
            self.assertIn("\u0027*\u0027", run.call_args.args[0][-1])

    def test_response_acceptance_requires_real_positive_tokens(self):
        models = {"data": [{"id": accept_serving.MODEL}]}
        completion = {"model": accept_serving.MODEL, "choices": [{"message": {"content": "4"}}], "usage": {"completion_tokens": 1}}
        self.assertEqual(accept_serving.response_gate(models, completion)["completion_tokens"], 1)
        for mutant in ({**completion, "usage": {}}, {**completion, "model": "wrong-model"}, {**completion, "choices": []}, {**completion, "choices": [{"message": {"content": "14"}}]}, {**completion, "usage": {"completion_tokens": True}}):
            with self.subTest(mutant=mutant), self.assertRaises(repair.Invalid):
                accept_serving.response_gate(models, mutant)

    def test_ha_assessment_does_not_claim_four_pod_ha(self):
        capture = {"captured_at": repair.now(), "capacity": repair.capacity(self.nodes, [])}
        config = {"text_config": {"moe_intermediate_size": 2304}, "quantization_config": {"weight_block_size": [32, 32]}}
        result = ha_assessment.assess(capture, config)
        self.assertEqual(result["dual_hot_groups"]["hardware_shortfall"], 16)
        self.assertEqual(result["dual_hot_groups"]["pool_gpu_total"], 32)
        self.assertEqual(result["dual_hot_groups"]["required_total_capacity"], 48)
        self.assertNotIn("gpu_shortfall", result["dual_hot_groups"])
        self.assertEqual(result["global_ha_reachability"], "NOT_DETERMINED")
        self.assertEqual(result["current_4x6"]["node_loss_service_continuity"], "NOT_PROVIDED")
        self.assertEqual(result["cold_3x8_plus_spare"]["status"], "DESIGN_ONLY_NOT_AUTHORIZED_NOT_TESTED")

    def test_ha_hardware_and_overlap_shortfalls_are_separate(self):
        reserved = [pod(gpu="6", name=name) for name in repair.NODES]
        rows = repair.capacity(self.nodes, reserved)["nodes"]
        accounts = ha_assessment.gpu_accounts(rows, 48)
        self.assertEqual(accounts["pool_gpu_total"], 32)
        self.assertEqual(accounts["current_reserved_gpu"], 24)
        self.assertEqual(accounts["current_free_gpu"], 8)
        self.assertEqual(accounts["hardware_shortfall"], 16)
        self.assertEqual(accounts["additional_free_for_unmodified_current"], 40)
        self.assertEqual(accounts["overlap_required_total_capacity"], 72)
        vacant = ha_assessment.gpu_accounts(repair.capacity(self.nodes, [])["nodes"], 48)
        self.assertEqual(vacant["hardware_shortfall"], accounts["hardware_shortfall"])
        self.assertEqual(vacant["additional_free_for_unmodified_current"], 16)

    def test_ha_missing_or_fractional_gpu_is_not_zero(self):
        rows = repair.capacity(self.nodes, [])["nodes"]
        for value in ("-1", "0.5"):
            broken = copy.deepcopy(rows)
            broken[0]["free"]["nvidia.com/gpu"] = value
            with self.assertRaises(repair.Invalid):
                ha_assessment.gpu_accounts(broken, 48)
        del rows[0]["used"]["nvidia.com/gpu"]
        with self.assertRaises(KeyError):
            ha_assessment.gpu_accounts(rows, 48)

    def test_low_cost_telemetry_preserves_scope_and_counter_denominators(self):
        accepted = {"verdict": "RESIDENT_ACCEPTED_HA_UNMET", "pods": [
            {"name": name, "uid": name, "node": name, "restarts": 0} for name in repair.NODES]}
        gpu = "\n".join(f"{i}, GPU-{i}, 100, 90, 0" for i in range(6))
        def row(name, usage, stamp):
            return {"name": name, "uid": name, "node": name,
                    "status": {"phase": "Running", "containerStatuses": [{"ready": True, "restartCount": 0}]},
                    "cgroup": {"cpu.stat": f"usage_usec {usage}\nthrottled_usec 0\nnr_throttled 0",
                               "memory.current": "80", "memory.max": "100", "memory.peak": "99",
                               "memory.stat": "anon 60\nfile 20\nshmem 10", "memory.events": "oom 0\noom_kill 0"},
                    "journal": [{"at": stamp, "args": ["exec", "/sys/fs/cgroup/cpu.stat"], "rc": 0}],
                    "gpu_csv": gpu}
        before = {"pods": [row(name, 0, "2026-10-10T15:00:00+08:00") for name in repair.NODES]}
        after = {"captured_at": "2026-10-10T15:00:05+08:00", "pods": [
            row(name, 5_000_000, "2026-10-10T15:00:05+08:00") for name in repair.NODES]}
        budgets = {name: {"cpu": "32"} for name in repair.NODES}
        result = audit_ha.utilization(before, after, accepted, budgets)
        self.assertEqual(result["pods"][0]["cpu_average_cores"], 1)
        self.assertEqual(result["pods"][0]["cpu_request_percent"], 3.125)
        self.assertEqual(result["pods"][0]["host_memory_percent"], 80)
        self.assertEqual(result["pods"][0]["hbm_used_mib"], 540)
        self.assertEqual(result["pods"][0]["gpu_compute_percent_mean"], 0)
        self.assertIn("NOT_CAPACITY_BENCHMARK", result["verdict"])
        for mutation in ("cpu-reset", "uid", "gpu-na", "memory-missing"):
            bad = copy.deepcopy(after)
            if mutation == "cpu-reset":
                bad["pods"][0]["cgroup"]["cpu.stat"] = "usage_usec -1\nthrottled_usec 0\nnr_throttled 0"
            elif mutation == "uid":
                bad["pods"][0]["uid"] = "new"
            elif mutation == "gpu-na":
                bad["pods"][0]["gpu_csv"] = gpu.replace("90", "N/A")
            else:
                bad["pods"][0]["cgroup"]["memory.events"] = "oom 0"
            with self.subTest(mutation=mutation), self.assertRaises((repair.Invalid, ValueError)):
                audit_ha.utilization(before, bad, accepted, budgets)

    def test_legacy_unmeasured_pass_approval_is_rejected(self):
        self.approval["asset_verification"]["weights_integrity"] = "PASS"
        self.approval["asset_verification"]["entrypoint_runtime_patch"] = "PASS"
        with self.assertRaises(repair.Invalid):
            repair.apply_gate(self.report, self.plan, self.approval)

    def test_verify_revert_requires_absence_and_preserved_assets(self):
        self.plan["retained_before"] = copy.deepcopy(self.report["retained"])
        self.plan["weights_index_sha256"] = "fixture-index"
        self.report["namespaces"][repair.NS]["ready_endpoints"] = 0
        receipt = {"plan_sha256": repair.digest(self.plan), "created": [{"kind": "LeaderWorkerSet"}]}
        self.assertEqual(repair.verify_revert(self.report, self.plan, receipt)["verdict"], "REVERT_VERIFIED")
        self.report["namespaces"][repair.NS]["workloads"] = [{"kind": "Pod", "uid": "owned"}]
        with self.assertRaises(repair.Invalid):
            repair.verify_revert(self.report, self.plan, receipt)
        self.report["namespaces"][repair.NS]["workloads"] = []
        self.report["retained"][1]["key_sha256"]["sitecustomize.py"] = "changed"
        with self.assertRaises(repair.Invalid):
            repair.verify_revert(self.report, self.plan, receipt)

    def test_stability_requires_same_uid_and_real_time_window(self):
        previous = {"captured_at": "2026-10-10T15:00:00+08:00", "verdict": "HTTP_ACCEPTED_STABILITY_PENDING", "pods": [{"name": "leader", "uid": "uid1", "node": "h3c0", "restarts": 0, "role": "leader"}]}
        current = copy.deepcopy(previous)
        current["captured_at"] = "2026-10-10T15:10:00+08:00"
        self.assertEqual(accept_serving.stable(previous, current), 600)
        current["pods"][0]["uid"] = "uid2"
        with self.assertRaises(repair.Invalid):
            accept_serving.stable(previous, current)
        current["pods"] = previous["pods"]
        current["captured_at"] = "2026-10-10T15:01:00+08:00"
        with self.assertRaises(repair.Invalid):
            accept_serving.stable(previous, current)

    def test_file_launcher_preserves_shape_and_rejects_dummy(self):
        env = {"LWS_GROUP_SIZE": "4", "V41F_GROUP_SIZE": "4", "LWS_WORKER_INDEX": "0", "LWS_LEADER_ADDRESS": "10.0.0.1", "V41F_ROLE": "leader", "MODEL_PATH": runtime_launcher.MODEL_PATH, "ENGRAM_HOST_TABLE": "1", "ATTN_DP_SIZE": "3", "CHUNKED_PREFILL": "6144", "FAIL_LINGER": "0", "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH": "0", "SGLANG_SM120_FLASHMLA_BACKEND": "triton", "DIST_PORT": "20000", "HTTP_PORT": "30000"}
        self.assertEqual(runtime_launcher.rank_contract(env), 0)
        args = runtime_launcher.launch_args(env, 0)
        self.assertNotIn("-c", args)
        self.assertEqual(args[args.index("--load-format") + 1], "auto")
        for key, value in (("LOAD_FORMAT", "dummy"), ("LWS_WORKER_INDEX", "4"), ("V41F_GROUP_SIZE", "3"), ("V41F_TRIM_PATCH", "0")):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                runtime_launcher.rank_contract({**env, key: value})

    def test_file_launcher_patch_refuses_unknown_source(self):
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            source = Path(directory) / "vocab.py"
            source.write_text("prefix\n" + runtime_launcher.VOCAB_OLD + "\nsuffix\n")
            runtime_launcher.vocab_patch(source)
            self.assertIn(runtime_launcher.VOCAB_NEW, source.read_text())
            with self.assertRaises(RuntimeError):
                runtime_launcher.vocab_patch(source)

    def test_launcher_revert_is_uid_bound_and_last(self):
        plan = copy.deepcopy(self.plan)
        plan["objects"].insert(0, {"kind": "ConfigMap", "metadata": metadata(repair.LAUNCHER, repair.NS)})
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            receipt = repair.transaction(FakeClient(), plan, Path(directory))
        client = FakeClient()
        approval = {**self.approval, "action": "revert", "plan_sha256": repair.digest(plan)}
        repair.revert(client, plan, receipt, approval)
        deletes = [(args, json.loads(body)) for args, body in client.calls if args[0] == "delete"]
        self.assertEqual(len(deletes), 3)
        self.assertIn("configmaps/" + repair.LAUNCHER, deletes[-1][0][2])
        self.assertEqual(deletes[-1][1]["preconditions"]["uid"], "created-ConfigMap")

    def test_second_rollback_uid_mismatch_prevents_all_deletes(self):
        class SecondMismatch(FakeClient):
            def run(self, args, payload=None):
                result = super().run(args, payload)
                if args[0] == "get" and "podgroups" in args[-1]:
                    value = json.loads(result)
                    value["metadata"]["uid"] = "foreign-pg"
                    return json.dumps(value)
                return result
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            receipt = repair.transaction(FakeClient(), self.plan, Path(directory))
        client = SecondMismatch()
        with self.assertRaises(repair.Invalid):
            repair.revert(client, self.plan, receipt, {**self.approval, "action": "revert"})
        self.assertFalse(any(args[0] == "delete" for args, _ in client.calls))

    def test_actual_ibs_netdev_with_ibp_hca_fixture(self):
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            root = Path(directory)
            interface = root / "ibs3"
            (interface / "device/infiniband/ibp23s0").mkdir(parents=True)
            (interface / "operstate").write_text("up\n")
            self.assertEqual(runtime_launcher.ib_device(root), ("ibs3", "ibp23s0"))
            (interface / "operstate").write_text("down\n")
            with self.assertRaises(RuntimeError):
                runtime_launcher.ib_device(root)

    def test_ibp_primary_only_is_not_current_supported_netdev(self):
        with tempfile.TemporaryDirectory(dir=repair.ROOT) as directory:
            root = Path(directory)
            (root / "ibp23s0/device/infiniband/ibp23s0").mkdir(parents=True)
            (root / "ibp23s0/operstate").write_text("up\n")
            with self.assertRaises(RuntimeError):
                runtime_launcher.ib_device(root)

    def test_all_serving_sources_compile_without_writing_bytecode(self):
        files = sorted(Path(__file__).parent.glob("*.py"))
        self.assertGreaterEqual(len(files), 8)
        for path in files:
            with self.subTest(path=path.name):
                compile(path.read_text(), str(path), "exec")

    def test_workload_acceptance_requires_actual_leader_endpoint_uid(self):
        pods = []
        for index, name in enumerate(repair.NODES):
            value = pod(gpu="6", name=name)
            value["metadata"] = metadata("group-" + str(index), repair.NS, "pod-" + str(index))
            value["metadata"]["labels"] = {"leaderworkerset.sigs.k8s.io/name": repair.NAME, "app.kubernetes.io/component": "leader" if index == 0 else "worker"}
            value["status"].update(conditions=[{"type": "Ready", "status": "True"}], containerStatuses=[{"ready": True, "restartCount": 0}])
            pods.append(value)
        group = {"metadata": metadata(repair.NAME, repair.NS), "status": {"readyReplicas": 1}}
        slices = [{"metadata": {"labels": {"kubernetes.io/service-name": "v41f-flash-openai"}}, "endpoints": [{"conditions": {"ready": True}, "targetRef": {"uid": "pod-0"}}]}]
        self.assertEqual(len(accept_serving.workload_gate(pods, [group], slices)), 4)
        slices[0]["endpoints"][0]["targetRef"]["uid"] = "foreign-leader"
        with self.assertRaises(repair.Invalid):
            accept_serving.workload_gate(pods, [group], slices)


if __name__ == "__main__":
    repair.ROOT.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ServingTests))
    text = buffer.getvalue()
    line = f"SERVING_SELFTEST verdict={'PASS' if result.wasSuccessful() else 'FAIL'} captured_at={repair.now()} tests={result.testsRun} failures={len(result.failures)} errors={len(result.errors)} fixture_production_mutations=0"
    output = repair.ROOT / ("tests-" + str(os.getpid()) + ".log")
    with output.open("x") as stream:
        stream.write(text + line + "\n")
    print(text + line + f" log={output}")
    raise SystemExit(0 if result.wasSuccessful() else 1)
