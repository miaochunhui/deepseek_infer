#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无损恢复验收：从 GitLab 重新 clone a5 -> 用快照/补丁重建 DeepInfer 工作树 -> 逐字节比对。

流程：
  1. 全新 clone a5（GitLab）→ 校验 main / snapshots/deepinfer 分支
  2. Tree A：DeepInfer 基线 HEAD + a5 main patches（12 关键文件）→ 与当前 DeepInfer 逐文件 sha256
  3. Tree B：DeepInfer 基线 HEAD + 快照（tracked.patch + untracked.tar.gz）→ 12 关键文件 + 全部
     tracked 修改/untracked 文件逐字节比对
  4. 子模块：按 submodules.txt 的 diff 在基线子模块 worktree 里 apply，diff sha 与 MANIFEST 对照
  5. 输出 RESTORE_VERIFY verdict=PASS/FAIL 判定行 + JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

A5_REMOTE = "https://gitlab.ai4everyone.top/mch/a5.git"
BRANCH = "snapshots/deepinfer"
SNAP_REL = "deepinfer-deploy/snapshots/20261103-deepinfer-worktree"
PATCH_BASELINE = ["pcie-fallback.patch", "pcie-epbuffer.patch"]


def run(args, cwd=None, check=True):
    proc = subprocess.run(args, cwd=cwd, check=False,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and proc.returncode != 0:
        raise RuntimeError("cmd failed rc=%d: %r\nstdout:%s\nstderr:%s" % (
            proc.returncode, args,
            proc.stdout.decode("utf-8", "replace")[-1500:],
            proc.stderr.decode("utf-8", "replace")[-1500:]))
    return proc


def git(repo, *args, check=True):
    return run(["git", "-C", repo] + list(args), check=check)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same(a, b):
    return os.path.isfile(a) and os.path.isfile(b) and sha256(a) == sha256(b)


def extract_tar(tar_path, dest, members=None):
    with tarfile.open(tar_path, "r:gz") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # py<3.12
            tf.extractall(dest)


def parse_submodule_diffs(text):
    """从 submodules.txt 解析 {path: (head, diff_text)}。"""
    out = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("## ") and " (head " in line and ", diff_sha256 " in line:
            name = line[3:].split(" (head ")[0]
            head = line.split("(head ")[1].split(",")[0].strip()
            j = i + 1
            while j < len(lines) and not lines[j].startswith("### diff HEAD"):
                j += 1
            while j < len(lines) and not lines[j].startswith("~~~diff"):
                j += 1
            j += 1
            diff_lines = []
            while j < len(lines) and lines[j].strip() != "~~~":
                diff_lines.append(lines[j])
                j += 1
            text_diff = "\n".join(diff_lines).strip("\n") + "\n"
            out[name] = (head, text_diff)
            i = j
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/tmp/a5-restore-verify")
    ap.add_argument("--deepinfer", default="/home/mch/dev/DeepInfer")
    ap.add_argument("--out-json", default="/tmp/a5-restore-verify/RESTORE_VERIFY.json")
    args = ap.parse_args()
    wd = os.path.abspath(args.workdir)
    if os.path.isdir(wd):
        shutil.rmtree(wd)
    os.makedirs(wd)
    problems = []
    checks = {"treea_key_files": 0, "treea_key_diff": 0,
              "treeb_key_files": 0, "treeb_key_diff": 0,
              "tracked_files": 0, "tracked_diff": 0, "untracked_files": 0,
              "untracked_diff": 0, "submodules": 0, "submodules_diff": 0}
    treea_drift = []

    # ---------- 1) 全新 clone a5 ----------
    a5 = os.path.join(wd, "a5")
    run(["git", "clone", "-q", A5_REMOTE, a5])
    main_head = git(a5, "rev-parse", "origin/main").stdout.decode().strip()
    git(a5, "checkout", "-q", BRANCH)
    snap_head = git(a5, "rev-parse", "HEAD").stdout.decode().strip()
    sdir = os.path.join(a5, SNAP_REL)
    man_path = os.path.join(sdir, "MANIFEST.json")
    if not os.path.isfile(man_path):
        problems.append("snapshot MANIFEST 缺失: " + man_path)
        print("RESTORE_VERIFY verdict=FAIL problems=%d" % len(problems))
        return 4
    with open(man_path, "r", encoding="utf-8") as fh:
        man = json.load(fh)
    for name, finfo in man["files"].items():
        if not os.path.isfile(os.path.join(sdir, name)) or \
                sha256(os.path.join(sdir, name)) != finfo["sha256"]:
            problems.append("快照文件 sha 不符: " + name)
    base_head = man["deepinfer"]["head"]

    # ---------- 2) Tree A：基线 + a5 main patches ----------
    ps_man_path = os.path.join(a5, "deepinfer-deploy/patches/MANIFEST.json")
    with open(ps_man_path, "r", encoding="utf-8") as fh:
        ps_man = json.load(fh)
    patch_dir = os.path.join(a5, "deepinfer-deploy/patches")
    order = [p["name"] for p in ps_man["baseline"]["patches"]] + list(ps_man["apply_order"])
    key_files = [f["path"] for p in ps_man["patches"] for f in p["files"]]
    ta = os.path.join(wd, "di-patches")
    git(args.deepinfer, "worktree", "add", "-q", "--detach", ta, base_head)
    for name in order:
        git(ta, "apply", "-p1", os.path.join(patch_dir, name))
    # TreeA（a5 main patches）是"已发布代码"口径；若工作树在发布后又被在制会话改动，
    # 这里会如实出现 drift（不判 FAIL，只看 snapshot 口径 TreeB）。
    for rel in key_files:
        checks["treea_key_files"] += 1
        if not same(os.path.join(ta, rel), os.path.join(args.deepinfer, rel)):
            checks["treea_key_diff"] += 1
            treea_drift.append(rel)

    # ---------- 3) Tree B：基线 + 快照 ----------
    tb = os.path.join(wd, "di-snapshot")
    git(args.deepinfer, "worktree", "add", "-q", "--detach", tb, base_head)
    git(tb, "apply", "-p1", "--exclude=vendor/*", os.path.join(sdir, "tracked.patch"))
    extract_tar(os.path.join(sdir, "untracked.tar.gz"), tb)
    for rel in key_files:
        checks["treeb_key_files"] += 1
        if not same(os.path.join(tb, rel), os.path.join(args.deepinfer, rel)):
            checks["treeb_key_diff"] += 1
            problems.append("TreeB key file diff: " + rel)

    # tracked 修改文件（manifest.deepinfer.status 中 M 且非 vendor）
    tracked_mod = []
    for line in (man["deepinfer"].get("status") or "").splitlines():
        if line[:2].strip() == "M" and not line[3:].startswith("vendor/"):
            tracked_mod.append(line[3:])
    for rel in tracked_mod:
        checks["tracked_files"] += 1
        if not same(os.path.join(tb, rel), os.path.join(args.deepinfer, rel)):
            checks["tracked_diff"] += 1
            problems.append("TreeB tracked diff: " + rel)
    # untracked 文件
    for u in man["untracked"]:
        checks["untracked_files"] += 1
        if not same(os.path.join(tb, u["path"]), os.path.join(args.deepinfer, u["path"])):
            checks["untracked_diff"] += 1
            problems.append("TreeB untracked diff: " + u["path"])

    # ---------- 4) 子模块 diff 应用验证 ----------
    sub_text = open(os.path.join(sdir, "submodules.txt"), "r", encoding="utf-8").read()
    sub_diffs = parse_submodule_diffs(sub_text)
    for sub in man["submodules"]:
        if not sub.get("dirty"):
            continue
        checks["submodules"] += 1
        rel = sub["path"]
        head = sub["head"]
        current_sub = os.path.join(args.deepinfer, rel)
        wt = os.path.join(wd, "sub", os.path.basename(rel))
        os.makedirs(os.path.dirname(wt), exist_ok=True)
        git(current_sub, "worktree", "add", "-q", "--detach", wt, head)
        diff_text = sub_diffs.get(rel, (None, ""))[1]
        diff_path = os.path.join(wd, "sub", os.path.basename(rel) + ".diff")
        with open(diff_path, "w", encoding="utf-8") as fh:
            fh.write(diff_text)
        git(wt, "apply", "-p1", diff_path)
        got = hashlib.sha256(git(wt, "diff", "HEAD", "--binary").stdout).hexdigest()
        if got != sub["diff_sha256"]:
            checks["submodules_diff"] += 1
            problems.append("submodule diff sha mismatch: " + rel)
        for line in sub["status"].splitlines():
            if len(line) > 3:
                frel = line[3:]
                if not same(os.path.join(wt, frel), os.path.join(current_sub, frel)):
                    checks["submodules_diff"] += 1
                    problems.append("submodule file diff: " + rel + "/" + frel)

    # ---------- 5) 清理 worktree ----------
    for wt in [ta, tb]:
        git(args.deepinfer, "worktree", "remove", "--force", wt, check=False)
    for sub in man["submodules"]:
        if not sub.get("dirty"):
            continue
        rel = sub["path"]
        wt = os.path.join(wd, "sub", os.path.basename(rel))
        git(os.path.join(args.deepinfer, rel), "worktree", "remove", "--force", wt, check=False)
    git(args.deepinfer, "worktree", "prune", check=False)

    ok = (not problems and checks["treeb_key_diff"] == 0
          and checks["tracked_diff"] == 0 and checks["untracked_diff"] == 0
          and checks["submodules_diff"] == 0)
    result = {
        "verdict": "PASS" if ok else "FAIL",
        "treea_patch_drift": treea_drift,
        "note": ("TreeA=已发布 a5 main patches，若工作树发布后有在制改动会出现 drift（预期，不影响 snapshot 恢复）；"
                 "判定以 TreeB=snapshots/deepinfer 快照恢复为准。"),
        "a5_main_head": main_head,
        "snapshot_branch_head": snap_head,
        "snapshot_generated_at": man.get("generated_at"),
        "deepinfer_base_head": base_head,
        "deepinfer_head": man["deepinfer"]["head"],
        "checks": checks,
        "problems": problems,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print("RESTORE_VERIFY detail treeB_key=%d treeB_key_diff=%d tracked=%d tracked_diff=%d untracked=%d untracked_diff=%d submodules=%d sub_diff=%d treeA_patch_drift=%d"
          % (checks["treeb_key_files"], checks["treeb_key_diff"], checks["tracked_files"],
             checks["tracked_diff"], checks["untracked_files"], checks["untracked_diff"],
             checks["submodules"], checks["submodules_diff"], checks["treea_key_diff"]))
    if treea_drift:
        print("RESTORE_VERIFY note treeA_patch_drift(预期，工作树在发布后有别处改动): " + ", ".join(treea_drift))
    print("RESTORE_VERIFY verdict=%s main=%s snapshot=%s base=%s generated_at=%s json=%s"
          % (result["verdict"], main_head[:12], snap_head[:12], base_head[:12],
             man.get("generated_at"), args.out_json))
    for p in problems[:10]:
        print("  PROBLEM " + p)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
