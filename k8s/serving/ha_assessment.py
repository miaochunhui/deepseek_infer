#!/usr/bin/env python3
"""Compute necessary HA resource conditions, not a tested failover claim.

Uses a fresh S1 capture and the current model config. Never changes the cluster.
96Gi is an explicit, unvalidated 3x8 trial budget, not a measured requirement.
"""

import argparse
import json
import struct
from pathlib import Path
import sys

import serving_repair as repair


def tensor_bytes(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    total = 0
    host_table = 0
    for name in sorted(set(index["weight_map"].values())):
        repair.require(Path(name).name == name, "unsafe tensor shard path")
        with (root / name).open("rb") as stream:
            raw = stream.read(8)
            repair.require(len(raw) == 8, "tensor shard length absent")
            size = struct.unpack("<Q", raw)[0]
            repair.require(2 <= size <= 64 * 1024 * 1024, "tensor header length invalid")
            header = json.loads(stream.read(size))
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            begin, end = tensor["data_offsets"]
            amount = end - begin
            total += amount
            if ".engram.embed." in key:
                host_table += amount
    repair.require(total == index["metadata"]["total_size"] and host_table > 0, "model tensor byte accounting mismatch")
    return {"total_bytes": total, "engram_embed_bytes": host_table, "remaining_checkpoint_bytes": total - host_table, "meaning": "header offsets only; no weight payload read, tensor runtime allocation/expansion not measured"}


def gpu_accounts(rows, required):
    """Separate total-pool capacity from starting two new groups alongside it."""
    free = used = 0
    for row in rows:
        available = repair.quantity(row["free"]["nvidia.com/gpu"])
        reserved = repair.quantity(row["used"]["nvidia.com/gpu"])
        repair.require(available >= 0 and reserved >= 0
                       and available == int(available) and reserved == int(reserved),
                       "GPU accounting must be nonnegative integer reservations")
        free += int(available)
        used += int(reserved)
    total = free + used
    repair.require(total > 0 and type(required) is int and required > 0, "empty GPU capacity/requirement")
    return {
        "pool_gpu_total": total,
        "pool_gpu_total_source": "sum(node scheduler free + used) = allocatable GPU; not utilization",
        "required_total_capacity": required,
        "hardware_shortfall": max(0, required - total),
        "hardware_capacity_condition": total >= required,
        "current_reserved_gpu": used,
        "current_free_gpu": free,
        "additional_free_needed_for_two_new_groups": required,
        "additional_free_for_unmodified_current": max(0, required - free),
        "additional_free_meaning": "extra free GPU needed to start TWO NEW TP24 groups while retaining all current reservations; not hardware shortfall for a replacement dual-group design",
        "overlap_required_total_capacity": used + required,
        "necessary_condition_only": True,
    }


def assess(report, config):
    repair.fresh(report)
    rows = report["capacity"]["nodes"]
    repair.require(len(rows) == 4 and {row["name"] for row in rows} == set(repair.NODES), "four-node capture required")
    text = config["text_config"]
    block = config["quantization_config"]["weight_block_size"][1]
    moe = text["moe_intermediate_size"]
    tp = 24
    dp = 3
    repair.require(moe % tp == 0 and (moe // tp) % block == 0, "pinned TP24 geometry does not match model")
    accounts = gpu_accounts(rows, 2 * tp)
    dual = {
        "assumption": "same pinned TP24 model/runtime, independent groups",
        **accounts,
        "other_requirements": [
            "failure-domain placement keeps one whole group intact after any node loss",
            "two unchanged four-node groups both span all four nodes: GPU capacity alone cannot provide single-node HA",
            "independent rendezvous ports for hostNetwork",
            "leader-only health routing and overload isolation",
            "independent host-memory/CPU budgets",
            "real failure-injection response acceptance",
        ],
        "verdict": "PINNED_DUAL_TP24_TOTAL_CAPACITY_UNMET"
                   if not accounts["hardware_capacity_condition"] else "UNVALIDATED",
        "scope": "this pinned dual-TP24 design only; no conclusion about all same-model HA shapes",
    }
    cold_rows = [{"name": row["name"], "free_memory_bytes": row["free"]["memory"], "has_eight_free_gpu": int(row["free"]["nvidia.com/gpu"]) >= 8, "fits_trial_96Gi": repair.quantity(row["free"]["memory"]) >= repair.quantity("96Gi")} for row in rows]
    return {"captured_at": repair.now(), "source_captured_at": report["captured_at"], "owner": "S1", "production_changed": False, "current_4x6": {"node_loss_service_continuity": "NOT_PROVIDED", "reason": "one fixed four-member distributed group spans all four nodes; losing a rank breaks the group", "required_gpu": tp, "group_size": 4}, "dual_hot_groups": dual, "cold_3x8_plus_spare": {"gpu_per_group": 24, "group_size": 3, "gpu_per_node": 8, "attention_dp": dp, "attention_tp": tp // dp, "moe_shard_intermediate": moe // tp, "trial_memory_per_node": "96Gi", "trial_memory_meaning": "historical design estimate only, must be measured; host tables grow from six to eight ranks per pod", "node_budgets": cold_rows, "all_nodes_fit_trial_budget": all(row["fits_trial_96Gi"] and row["has_eight_free_gpu"] for row in cold_rows), "service_continuity": "NO: failed distributed group must reload/reinitialize before serving", "status": "DESIGN_ONLY_NOT_AUTHORIZED_NOT_TESTED", "necessary_validation": ["exact 3x8 rank layout passes real load, prefill, decode and memory peak", "each possible survivor triple has eight free GPU/node and measured host-memory headroom", "UID-bound whole-group transition and routing restored only after health/real response", "measure RTO; do not claim zero interruption", "chair approves changed shape and reservations"]}, "smaller_model": {"status": "REQUIRES_EXPLICIT_MODEL_CHANGE_APPROVAL", "reason": "not equivalent to automatically changing the requested model/function"}, "global_ha_reachability": "NOT_DETERMINED", "verdict": "RESIDENT_RECOVERY_CANDIDATE_EXISTS_HA_UNMET"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output directory required")
    args.out.mkdir(parents=True)
    report = assess(json.loads(args.capture.read_text()), json.loads(Path("/hf3fs-jd/data/deepseek-v41-flash-serving/weights/config.json").read_text()))
    size = tensor_bytes(Path("/hf3fs-jd/data/deepseek-v41-flash-serving/weights"))
    capture = json.loads(args.capture.read_text())
    report["tensor_byte_evidence"] = size
    report["dual_hot_tp12_candidate"] = {
        "shape": "two independent groups, each TP12/DP3 on two nodes x six GPU; four total Pods",
        "function": "same V4.1 weights; untested changed parallel shape, not a smaller model",
        "necessary_gpu": 24,
        "expert_block_n": "2304/12=192, divisible by32; attention TP=12/3=4 divides32768",
        "host_table_checkpoint_bytes_per_node_lower_bound": size["engram_embed_bytes"] // 2,
        "remaining_checkpoint_bytes_per_gpu_lower_bound": size["remaining_checkpoint_bytes"] // 12,
        "all_nodes_meet_host_table_alone": all(repair.quantity(row["free"]["memory"]) >= size["engram_embed_bytes"] / 2 for row in capture["capacity"]["nodes"]),
        "extra_budget_not_in_lower_bound": ["table expansion/scales/staging", "Python/runtime and six rank processes", "shared memory, pinned buffers, CUDA graph and KV cache"],
        "status": "DESIGN_ONLY_NOT_AUTHORIZED_NOT_TESTED",
        "necessary_validation": ["real per-node host/HBM peak fits after table expansion and KV allocation", "two disjoint node pairs with unique rendezvous/HTTP ports", "leader-only routing reaches the surviving group after each single-node failure", "real prefill/decode and measured failure continuity"],
    }
    repair.local_write(args.out / "ha.json", report)
    line = "SERVING_HA verdict={} captured_at={} production_changed=false report={}".format(report["verdict"], report["captured_at"], args.out / "ha.json")
    (args.out / "run.log").write_text(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (repair.Invalid, OSError, ValueError, KeyError) as exc:
        print(f"SERVING_HA verdict=INVALID cause={exc}", file=sys.stderr)
        sys.exit(2)
