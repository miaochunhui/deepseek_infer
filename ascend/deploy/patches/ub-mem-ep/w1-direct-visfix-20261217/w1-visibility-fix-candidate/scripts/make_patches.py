#!/usr/bin/env python3
"""Generate unified patches for the isolated W1 visibility fix candidate."""
import difflib
import pathlib

TASK = pathlib.Path(__file__).resolve().parents[1]
BASE = TASK / "baseline_headers"
NEW = TASK / "prototype" / "deep_ep" / "include" / "deep_ep" / "impls" / "comm"
REL = "deep_ep/include/deep_ep/impls/comm"
OUT = TASK / "PATCH"


def diff_one(name):
    a = (BASE / name).read_text(encoding="utf-8").splitlines(keepends=True)
    b = (NEW / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return list(difflib.unified_diff(
        a, b,
        fromfile=f"a/{REL}/{name}",
        tofile=f"b/{REL}/{name}",
        n=3,
    ))


def write_patch(path, names):
    text = "".join(part for n in names for part in diff_one(n))
    path.write_text(text, encoding="utf-8")
    print(f"{path.name}: files={','.join(names)} lines={text.count(chr(10))} sha256_pending")


def main():
    OUT.mkdir(exist_ok=True)
    write_patch(OUT / "w1-visibility-fix.patch", ["ub_ep_tn.hpp", "ub_ep_direct.hpp"])
    write_patch(OUT / "w1-signal-auto-barrier.patch", ["ub_scatter.hpp"])
    write_patch(OUT / "w1-visibility-fix-with-signal-auto.patch",
                ["ub_ep_tn.hpp", "ub_ep_direct.hpp", "ub_scatter.hpp"])


if __name__ == "__main__":
    main()
