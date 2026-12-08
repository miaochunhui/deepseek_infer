#!/usr/bin/env python3
"""Read-only four-node image/3FS/RDMA and safetensors structure verification.

Does not import, pull, unpack, launch containers, repair mounts or change keys.
--full-sha256 additionally reads every weight byte against the historical cache;
without it the report never claims current full-byte checksum verification.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import time

import yaml

import serving_repair as repair


WEIGHTS = Path("/hf3fs-jd/data/deepseek-v41-flash-serving/weights")
REMOTE_WEIGHTS = "/3fs/research3fs/data/deepseek-v41-flash-serving/weights"


def ssh(node, command, payload=None):
    repair.require(node in repair.NODES, "SSH node outside scope")
    args = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-i", "/home/infra/.ssh/id_ed25519", "infra@" + node, shlex.join(command)]
    result = subprocess.run(args, input=payload, capture_output=True, text=True, check=False)
    repair.require(result.returncode == 0, f"SSH read-only query failed node={node} command={command[0]} rc={result.returncode} cause={result.stderr[:1500]}")
    return result.stdout


def node_check(node, index_hash):
    start = time.monotonic()
    result = {"name": node, "captured_at": repair.now(), "verdict": "INVALID"}
    try:
        refs = ssh(node, ["sudo", "-n", "/usr/bin/ctr", "-n", "k8s.io", "images", "check", "--quiet", "name==" + repair.IMAGE]).splitlines()
        repair.require(refs == [repair.IMAGE], f"complete unpacked image absent at {node}")
        result["complete_image"] = repair.IMAGE
        mounts = json.loads(ssh(node, ["findmnt", "-J", "-T", REMOTE_WEIGHTS, "-o", "FSTYPE,SOURCE,TARGET"]))
        result["mounts"] = mounts.get("filesystems")
        repair.require(isinstance(result["mounts"], list) and len(result["mounts"]) == 1 and result["mounts"][0].get("fstype") == "fuse.hf3fs", f"weight path not 3FS at {node}")
        index_line = ssh(node, ["sha256sum", REMOTE_WEIGHTS + "/model.safetensors.index.json"]).strip()
        result["weight_index_sha256"] = index_line.split()[0]
        repair.require(result["weight_index_sha256"] == index_hash, f"weight index differs at {node}")
        links = json.loads(ssh(node, ["rdma", "-j", "link", "show"]))
        repair.require(isinstance(links, list) and links, f"RDMA link list empty at {node}")
        result["rdma_links"] = links
        repair.require(any(link.get("state") == "ACTIVE" and link.get("physical_state") == "LINK_UP" for link in links), f"RDMA not active at {node}")
        netdevs = json.loads(ssh(node, ["ip", "-j", "link", "show"]))
        repair.require(isinstance(netdevs, list), "netdev list invalid")
        mapped = []
        for dev in netdevs:
            if dev.get("link_type") != "infiniband":
                continue
            name = dev["ifname"]
            repair.require(name.isascii() and name.replace("_", "").replace("-", "").isalnum(), "unsafe netdev name")
            state = ssh(node, ["cat", "/sys/class/net/" + name + "/operstate"]).strip()
            hcas = ssh(node, ["ls", "-1", "/sys/class/net/" + name + "/device/infiniband"]).splitlines()
            active = [link for link in links if link.get("ifname") in hcas and link.get("state") == "ACTIVE" and link.get("physical_state") == "LINK_UP"]
            mapped.append({"netdev": name, "altnames": dev.get("altnames", []), "operstate": state, "hcas": hcas, "active_links": active})
        result["netdev_hca_mapping"] = mapped
        selected = sorted((row for row in mapped if row["netdev"].startswith("ibs") and row["operstate"] == "up" and row["active_links"]), key=lambda row: row["netdev"])
        repair.require(selected, "retained ibs selector has no verified up netdev/HCA")
        result["launcher_ib_selection"] = {"netdev": selected[0]["netdev"], "hca": sorted(selected[0]["hcas"])[0], "verdict": "PASS", "meaning": "live sysfs association; RDMA ifname is HCA not primary netdev"}
        result["verdict"] = "PASS"
    except (repair.Invalid, ValueError, OSError, IndexError) as exc:
        result["first_cause"] = str(exc)
    result["wall_s"] = time.monotonic() - start
    return result


def safetensors_structure(path, expected_tensors):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        raw = stream.read(8)
        repair.require(len(raw) == 8, f"truncated safetensors length: {path.name}")
        header_size = struct.unpack("<Q", raw)[0]
        repair.require(2 <= header_size <= 64 * 1024 * 1024 and header_size + 8 <= size, f"invalid safetensors header length: {path.name}")
        header_raw = stream.read(header_size)
        header = json.loads(header_raw)
    repair.require(isinstance(header, dict), f"invalid safetensors header object: {path.name}")
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    repair.require(set(tensors) == expected_tensors, f"weight index/header tensor mismatch: {path.name}")
    offsets = []
    for key, tensor in tensors.items():
        repair.require(isinstance(tensor, dict), f"invalid tensor descriptor: {path.name}/{key}")
        offset = tensor.get("data_offsets")
        shape = tensor.get("shape")
        repair.require(isinstance(offset, list) and len(offset) == 2 and all(isinstance(v, int) and v >= 0 for v in offset) and offset[1] >= offset[0], f"invalid tensor offsets: {path.name}/{key}")
        repair.require(isinstance(shape, list) and all(isinstance(v, int) and v >= 0 for v in shape) and isinstance(tensor.get("dtype"), str), f"invalid tensor type/shape: {path.name}/{key}")
        offsets.append(tuple(offset))
    end = 0
    for begin, finish in sorted(offsets):
        repair.require(begin == end, f"tensor gap/overlap: {path.name}")
        end = finish
    repair.require(end + header_size + 8 == size, f"tensor data length mismatch: {path.name}")
    return {"name": path.name, "size": size, "header_sha256": hashlib.sha256(header_raw).hexdigest(), "tensors": len(tensors)}


def weight_check(root, full_sha256=False):
    index_raw = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_raw)
    repair.require(isinstance(index.get("weight_map"), dict) and index["weight_map"], "empty weight index")
    grouped = {}
    for tensor, name in index["weight_map"].items():
        repair.require(isinstance(name, str) and Path(name).name == name and name.endswith(".safetensors"), "unsafe weight index path")
        grouped.setdefault(name, set()).add(tensor)
    repair.require(len(grouped) == 48, "V4.1 expects 48 shards")
    cache_raw = (root / ".verify-cache.json").read_bytes()
    cache = json.loads(cache_raw)
    rows = []
    for name, tensors in sorted(grouped.items()):
        path = root / name
        row = safetensors_structure(path, tensors)
        observed = path.stat()
        previous = cache.get(name)
        repair.require(isinstance(previous, dict), f"historical verification absent: {name}")
        row["historic_checksum"] = previous.get("sha256")
        row["historic_metadata_unchanged"] = previous.get("size") == observed.st_size and previous.get("mtime_ns") == observed.st_mtime_ns and previous.get("sha256") == previous.get("manifest_sha")
        if full_sha256:
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(8 * 1024 * 1024):
                    checksum.update(block)
            row["current_sha256"] = checksum.hexdigest()
            repair.require(row["current_sha256"] == row["historic_checksum"], f"full-byte weight checksum mismatch: {name}")
        rows.append(row)
    small = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        raw = (root / name).read_bytes()
        repair.require(raw and isinstance(json.loads(raw), dict), f"config/tokenizer invalid: {name}")
        small[name] = hashlib.sha256(raw).hexdigest()
        repair.require(small[name] == cache[name]["manifest_sha"], f"config/tokenizer checksum mismatch: {name}")
    unchanged = all(row["historic_metadata_unchanged"] for row in rows)
    repair.require(unchanged, "historical weight metadata/checksum cache changed")
    return {"captured_at": repair.now(), "index_sha256": hashlib.sha256(index_raw).hexdigest(), "historic_cache_sha256": hashlib.sha256(cache_raw).hexdigest(), "structure": "PASS", "integrity": repair.WEIGHT_PROOF, "current_full_sha256": "PASS" if full_sha256 else "NOT_RUN", "historic_metadata_unchanged": unchanged, "small_files": small, "shards": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("/data/dev/infra"))
    parser.add_argument("--full-sha256", action="store_true")
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output directory required")
    args.out.mkdir(parents=True)
    report = {"captured_at": repair.now(), "owner": "S1", "verdict": "INVALID", "production_changed": False}
    rc = 2
    try:
        report["weights"] = weight_check(WEIGHTS, args.full_sha256)
        cm_manifest = yaml.safe_load((args.repo / "ops/deepseek-v41-flash-serving/manifests/04-entrypoint-cm.yaml").read_text())
        expected = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in cm_manifest["data"].items()}
        report["journal"] = []
        client = repair.Client(report["journal"])
        live = [obj for obj in client.get("configmaps", repair.NS) if obj["metadata"]["name"] == "v41f-entrypoint"]
        repair.require(len(live) == 1, "entrypoint ConfigMap absent")
        actual = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in live[0]["data"].items()}
        report["entrypoint"] = {"repo_key_sha256": expected, "live_key_sha256": actual, "bytes_match": actual == expected, "runtime_execution": "NOT_RUN"}
        repair.require(actual == expected, "entrypoint ConfigMap differs from repository")
        with ThreadPoolExecutor(max_workers=4) as pool:
            report["nodes"] = list(pool.map(lambda name: node_check(name, report["weights"]["index_sha256"]), repair.NODES))
        repair.require(all(row["verdict"] == "PASS" for row in report["nodes"]), "node asset preflight failed; see per-node first causes")
        report["verdict"] = "ASSETS_STRUCTURALLY_READY_NOT_STARTED"
        rc = 0
    except (repair.Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        report["first_cause"] = str(exc)
    finally:
        repair.local_write(args.out / "assets.json", report)
        line = "SERVING_ASSETS verdict={} captured_at={} rc={} production_changed=false report={}".format(report["verdict"], report["captured_at"], rc, args.out / "assets.json")
        (args.out / "run.log").write_text(line + "\n")
        print(line)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except repair.Invalid as exc:
        print(f"SERVING_ASSETS verdict=INVALID cause={exc}", file=sys.stderr)
        sys.exit(2)
