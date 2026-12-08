#!/usr/bin/env python3
"""Build a byte-bound native apply_patch delivery for chair replay, never apply it."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import serving_repair as repair


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bundle(source, target):
    relative = Path("ops/h3c-gpu-cluster/repair-20261010/serving")
    files = sorted(path for path in source.iterdir() if path.suffix in (".py", ".md"))
    repair.require(files and all(path.is_file() and not path.is_symlink() for path in files), "invalid source files")
    chunks = ["*** Begin Patch\n"]
    hashes, before, absent = {}, {}, []
    for path in files:
        name = str(relative / path.name)
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        repair.require(text and text.endswith("\n"), "source must be nonempty with final newline")
        hashes[name] = sha(raw)
        destination = target / name
        repair.require(not destination.is_symlink(), "target symlink forbidden")
        if destination.exists():
            previous = destination.read_bytes()
            before[name] = sha(previous)
            repair.require(previous.endswith(b"\n"), "existing target missing final newline")
            chunks.append("*** Update File: " + name + "\n@@\n")
            chunks.extend("-" + line + "\n" for line in previous.decode("utf-8").splitlines())
        else:
            absent.append(name)
            chunks.append("*** Add File: " + name + "\n")
        chunks.extend("+" + line + "\n" for line in text.splitlines())
    chunks.append("*** End Patch\n")
    patch = "".join(chunks)
    return {"target": str(target), "patch": patch, "patch_sha256": sha(patch.encode()),
            "file_sha256": hashes, "target_absent": absent, "target_before_sha256": before}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()) and not args.out.exists(), "new S1 output required")
    args.out.mkdir(parents=True)
    report = bundle(Path(__file__).parent, Path("/data/dev/infra"))
    report.update(captured_at=repair.now(), owner="S1", verdict="PATCH_READY_NOT_APPLIED", production_changed=False)
    repair.local_write(args.out / "delivery.json", report)
    (args.out / "delivery.patch").write_text(report["patch"])
    print("SERVING_DELIVERY verdict={} files={} patch_sha256={} report={}".format(
        report["verdict"], len(report["file_sha256"]), report["patch_sha256"], args.out / "delivery.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
