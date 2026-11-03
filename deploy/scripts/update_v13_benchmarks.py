#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v13 数据到件后更新公开仓（5 点典型工况口径；默认 dry-run；--apply 才写）。PRE-V13 预置工具。

做：替换 benchmarks 数据 → 重生成 RESULTS sweep 表/RESULTS_SUMMARY v13 段/README v13 数字行 →
CORRECTION 状态 ACTIVE→SUPERSEDED → MEGAMOE 状态 PRE-V13→V13 → 重生成 root MANIFEST。
校验：N=16 现算值打印；--apply 后可用 deploy/docs/V13_UPDATE_CHECKLIST.md 的匿名 clone 步骤复核。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import time


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sweep_table(d, sweep_sha):
    rows = ["| N | decode tok/s/GPU | decode tok/s/user | prefill tok/s/rank | TTFT_est ms |",
            "|---|---|---|---|---|"]
    for r in d.get("ladder", []):
        rows.append("| %s | %.1f | %.2f | %.0f | %.1f |" % (
            r["N"], r["decode_tok_s_per_gpu"], r["decode_tok_s_per_user"],
            r["prefill_tok_s_per_rank"], r.get("ttft_est_ms") or 0.0))
    rows += ["", "源：`benchmarks/metrics_graph_sweep.json`（v13，sha256 `%s`，%d 点，generated_at=%s）"
             % (sweep_sha, len(d.get("ladder", [])), d.get("generated_at"))]
    return "\n".join(rows)


def rebuild_manifest(repo, sweep_sha, applied):
    p = os.path.join(repo, "MANIFEST.json")
    man = json.load(open(p, encoding="utf-8"))
    entries = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in sorted(files):
            fp = os.path.join(root, name)
            rel = os.path.relpath(fp, repo)
            if rel == "MANIFEST.json":
                continue
            entries.append({"path": rel, "sha256": sha(fp), "bytes": os.path.getsize(fp)})
    man["files"] = entries
    man["file_count"] = len(entries)
    man["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    man["v13_update"] = {"status": "applied" if applied else "pending",
                         "sweep_sha256": sweep_sha,
                         "correction_status": "SUPERSEDED" if applied else "ACTIVE"}
    open(p, "w", encoding="utf-8").write(json.dumps(man, ensure_ascii=False, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    sweep = os.path.abspath(args.sweep)
    d = json.load(open(sweep, encoding="utf-8"))
    rows = d.get("ladder", [])
    assert rows, "sweep ladder 为空"
    variant = str(d.get("variant") or "5pt_bucket_aligned")
    assert len(rows) == 5, "v13 要求 5 点典型工况（N=1,4,8,16,32），实际 %d 点" % len(rows)
    assert sorted(r["N"] for r in rows) == [1, 4, 8, 16, 32], "v13 点集必须为 N=1,4,8,16,32"
    assert variant == "5pt_bucket_aligned", "v13 variant 必须为 5pt_bucket_aligned，实际 %r" % variant
    r16 = [r for r in rows if r.get("N") == 16][0]
    ssha = sha(sweep)
    print("V13_PLAN sweep=%s points=%d variant=%s sha256=%s" % (sweep, len(rows), variant, ssha))
    print("V13_N16 prefill=%.1f decode_gpu=%.1f decode_user=%.2f ttft_est_ms=%.0f cache=N/A"
          % (r16["prefill_tok_s_per_rank"], r16["decode_tok_s_per_gpu"],
             r16["decode_tok_s_per_user"], r16["ttft_est_ms"]))
    targets = ["benchmarks/metrics_graph_sweep.json",
               "deploy/docs/RESULTS.md（sweep 表）",
               "deploy/docs/RESULTS_SUMMARY.md（v13 段）",
               "README.md（在线页 v13 数字行）",
               "CORRECTION-20261103-capacity-overflow.md（ACTIVE→SUPERSEDED）",
               "deploy/docs/MEGAMOE_PCIE_STATUS.md（PRE-V13→V13）",
               "MANIFEST.json（重生成 + v13_update 段）"]
    print("V13_TARGETS " + " | ".join(targets))
    if not args.apply:
        print("V13_UPDATE verdict=DRY_RUN points=%d variant=%s sweep_sha256=%s apply=0" % (len(rows), variant, ssha))
        return 0
    # ---- apply ----
    shutil.copy2(sweep, os.path.join(repo, "benchmarks/metrics_graph_sweep.json"))
    res = os.path.join(repo, "deploy/docs/RESULTS.md")
    text = open(res, encoding="utf-8").read()
    text = re.sub(r"## Graph sweep[^\n]*\n\n\| N \|.*?(?=\n## )",
                  "## Graph sweep（v13 修复后重测，5 点典型工况 N=1,4,8,16,32）\n\n%s\n\n" % (len(rows), sweep_table(d, ssha)),
                  text, flags=re.S)
    open(res, "w", encoding="utf-8").write(text)
    rsum = os.path.join(repo, "deploy/docs/RESULTS_SUMMARY.md")
    stext = open(rsum, encoding="utf-8").read()
    v13 = ("\n## v13（修复后重测，当前口径）\n\n"
           "- 数据：`benchmarks/metrics_graph_sweep.json`（sha256 `%s`，%d 点）。\n"
           "- **N=16**：prefill **%.1f tok/s/rank**、decode **%.1f tok/s/GPU**、decode 吐字 **%.2f tok/s/user**、"
           "TTFT_est **%.0f ms**、缓存 N/A。\n" % (ssha, r16["prefill_tok_s_per_rank"] * 0 + r16["prefill_tok_s_per_rank"],
                                                  r16["decode_tok_s_per_gpu"], r16["decode_tok_s_per_user"],
                                                  r16["ttft_est_ms"]))
    if "## v13" not in stext:
        stext = stext.replace("\n## v11 sweep", v13 + "\n## v11 sweep")
    open(rsum, "w", encoding="utf-8").write(stext)
    readme = os.path.join(repo, "README.md")
    rtext = open(readme, encoding="utf-8").read()
    newline = ("- 在线页 v13（5 点典型工况 N=1,4,8,16,32 迭代口径，与仓内 `benchmarks/metrics_graph_sweep.json` 同源 sha `%s`）："
               "N=16 prefill **%.1f tok/s/rank**、decode **%.1f tok/s/GPU**（%.2f tok/s/user）、TTFT_est **%.0f ms**、缓存 N/A。"
               % (ssha, r16["prefill_tok_s_per_rank"], r16["decode_tok_s_per_gpu"],
                  r16["decode_tok_s_per_user"], r16["ttft_est_ms"]))
    rtext = re.sub(r"- 在线页 v11[^\n]*", newline, rtext)
    rtext = rtext.replace("v11 基准数字在容量溢出态测得，不可引用；以修复后重测（v12）为准",
                          "v13 修复后 5 点典型工况数据已到件；v11/v12 的旧警示仅作历史记录")
    open(readme, "w", encoding="utf-8").write(rtext)
    corr = os.path.join(repo, "CORRECTION-20261103-capacity-overflow.md")
    ctext = open(corr, encoding="utf-8").read()
    ctext = ctext.replace("status: ACTIVE", "status: SUPERSEDED")
    ctext = ctext.replace("CORRECTION_STATUS: active", "CORRECTION_STATUS: superseded (v13)")
    ctext = ctext.replace("v13_update_status: pending", "v13_update_status: applied")
    ctext = ctext.replace("> 状态：**已确认", "> 状态：**已确认（v13 已修复/取代，见 RESULTS_SUMMARY v13 段）")
    open(corr, "w", encoding="utf-8").write(ctext)
    mstat = os.path.join(repo, "deploy/docs/MEGAMOE_PCIE_STATUS.md")
    mtext = open(mstat, encoding="utf-8").read().replace("STATUS: PRE-V13 / 待数据", "STATUS: V13 / 已重测")
    open(mstat, "w", encoding="utf-8").write(mtext)
    rebuild_manifest(repo, ssha, True)
    print("V13_UPDATE verdict=PASS points=%d variant=%s sweep_sha256=%s N16_decode_gpu=%.1f N16_prefill=%.1f"
          % (len(rows), variant, ssha, r16["decode_tok_s_per_gpu"], r16["prefill_tok_s_per_rank"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
