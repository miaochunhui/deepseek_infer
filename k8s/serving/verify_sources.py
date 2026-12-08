#!/usr/bin/env python3
"""Scan exact S1 source files using the existing primary secret scanner.

Checks credential shapes plus existing kubeconfig credential bytes in memory.
Never emits credential values, samples, tails or raw kubeconfig contents.
"""

import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import yaml

import serving_repair as repair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output required")
    args.out.mkdir(parents=True)
    source = Path("/data/dev/infra/ops/h3c-gpu-cluster/tools/scan_final_delivery_secrets.py")
    spec = importlib.util.spec_from_file_location("s1_existing_secret_scanner", source)
    scanner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scanner
    spec.loader.exec_module(scanner)
    config = yaml.safe_load(repair.CONFIG.read_text())
    needles = []
    for user in config.get("users", []):
        for key in ("token", "client-key-data", "password"):
            value = user.get("user", {}).get(key)
            if value:
                needles.append(value.encode())
                if key == "client-key-data":
                    needles.append(base64.b64decode(value))
    repair.require(needles, "existing credential literal probe absent")
    rows = []
    findings = []
    files = sorted(path for path in Path(__file__).parent.iterdir() if path.suffix in (".py", ".md"))
    repair.require(len(files) >= 8, "empty/incomplete source scan")
    for path in files:
        raw = path.read_bytes()
        if path.suffix == ".py":
            compile(raw, str(path), "exec")
        found = scanner.scan_source(scanner.Source(str(path), str(path), raw), include_high_entropy=False)
        findings.extend(item.metadata() for item in found)
        literal_hits = sum(raw.count(needle) for needle in needles)
        rows.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "literal_hits": literal_hits})
    report = {"captured_at": repair.now(), "owner": "S1", "files": rows, "findings": findings, "source_scanner_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "credential_sources": ["existing admin kubeconfig (memory only)"], "verdict": "PASS" if not findings and not any(row["literal_hits"] for row in rows) else "FAIL"}
    repair.local_write(args.out / "source-scan.json", report)
    line = "SERVING_SOURCE_SCAN verdict={} files={} findings={} literal_hits={} report={}".format(report["verdict"], len(rows), len(findings), sum(row["literal_hits"] for row in rows), args.out / "source-scan.json")
    (args.out / "run.log").write_text(line + "\n")
    print(line)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
