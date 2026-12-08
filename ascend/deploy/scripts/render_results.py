#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph-safe 结果表渲染器：只从最终 metrics JSON 现算，禁止手写数字。

输入（默认 3FS 证据目录）：
  metrics_graph_real.json         graph（静态 EP + 真实 engram + decode NPU graph）
  metrics_eager_static_real.json  eager-static（同静态 EP + 真实 engram，eager 对照）
  metrics_graph_eplb1_n16.json    eplb=1 的 N=16 单点对照

产物：
  - 更新 --docs 文件里 <!-- RESULTS-BEGIN --> ... <!-- RESULTS-END --> 之间的表格
  - --bench-out/GRAPHSAFE_RESULTS.md（完整表 + 重复离散度 + eplb 对照 + 证据 sha256）
  - --bench-out/RESULTS_MANIFEST.json（收录文件清单与 sha256，供 a5 证据包用）

用法：
  python3 render_results.py --raw-dir <3FS>/raw --docs <staging>/GRAPHSAFE.md \
      --bench-out <staging>/benchmarks-graphsafe
  python3 render_results.py ... --check   # 只校验数据齐备/口径正确，不写文件（缺数据 exit 4）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time

# 各 mode 文件与"必须成立"的 env 口径（防止把 zero-hook / sim 数据当最终数字）
MODES = [
    {
        "file": "metrics_graph_real.json",
        "mode": "graph_real",
        "require": {"engram_graph_safe_env": "1", "enforce_eager_env": "0", "ep_static_env": "1"},
        "title": "graph（静态 EP + 真实 device-only engram + decode NPU graph）",
        "min_repeats": 3,
        "required_fields": ["N", "prefill_tok_s_per_rank", "decode_step_ms", "decode_tok_s_per_gpu",
                            "decode_tok_s_agg7", "decode_tok_s_per_user", "ttft_est_ms"],
    },
    {
        "file": "metrics_eager_static_real.json",
        "mode": "eager_static_real",
        "require": {"engram_graph_safe_env": "1", "enforce_eager_env": "1", "ep_static_env": "1"},
        "title": "eager-static（同静态 EP + 真实 engram，关图作对照，仅 decode 档）",
        "min_repeats": 2,
        # eager 的 prefill/TTFT 本轮明确未测（protocol.prefill_tok_s = NOT MEASURED），允许 null、不渲染
        "required_fields": ["N", "decode_step_ms", "decode_tok_s_per_gpu",
                            "decode_tok_s_agg7", "decode_tok_s_per_user"],
    },
]
EPLB_FILE = "metrics_graph_eplb1_n16.json"
# 可选对照：engram 零 hook（数值不可发布），收录时统一标 zerohook_control
ZEROHOOK_CANDIDATES = ["metrics_graph_zerohook_n16.json", "graph_zerohook_n16.json"]
ZEROHOOK_LABEL = "zerohook_control"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mode(raw_dir, spec, problems):
    path = os.path.join(raw_dir, spec["file"])
    if not os.path.isfile(path):
        problems.append("缺文件 %s" % path)
        return None
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    for key, want in spec["require"].items():
        got = str(data.get(key))
        if got != want:
            problems.append("%s: %s=%r，要求 %r（口径不符，拒绝渲染）"
                            % (spec["file"], key, got, want))
    if data.get("mode") != spec["mode"]:
        problems.append("%s: mode=%r，要求 %r" % (spec["file"], data.get("mode"), spec["mode"]))
    ladder = data.get("ladder") or []
    if not ladder:
        problems.append("%s: ladder 为空" % spec["file"])
    for row in ladder:
        for field in spec["required_fields"]:
            val = row.get(field)
            if val is None or (isinstance(val, float) and val != val):
                problems.append("%s: N=%r 缺/非法字段 %s" % (spec["file"], row.get("N"), field))
            elif field != "N" and not isinstance(val, (int, float)):
                problems.append("%s: N=%r 字段 %s 非数值 %r" % (spec["file"], row.get("N"), field, val))
        if row.get("prefill_measured") is False and row.get("prefill_tok_s_per_rank") is not None:
            problems.append("%s: N=%r prefill_measured=false 但 prefill 有值" % (spec["file"], row.get("N")))
    proto = data.get("protocol") or {}
    repeats = proto.get("repeats")
    min_repeats = spec.get("min_repeats", 3)
    if not isinstance(repeats, int) or repeats < min_repeats:
        problems.append("%s: protocol.repeats=%r，要求 >=%d" % (spec["file"], repeats, min_repeats))
    if str(proto.get("eplb", "")).lower().startswith("enabled"):
        problems.append("%s: protocol.eplb 显示已开启，稳态表要求关闭（--eplb 0）" % spec["file"])
    return {"path": path, "sha256": sha256_file(path), "data": data}


def load_eplb(raw_dir, problems):
    path = os.path.join(raw_dir, EPLB_FILE)
    if not os.path.isfile(path):
        problems.append("缺文件 %s（eplb=1 N=16 对照）" % path)
        return None
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ladder = data.get("ladder") or []
    rows = [r for r in ladder if r.get("N") == 16]
    if not rows:
        problems.append("%s: 无 N=16 行" % EPLB_FILE)
    return {"path": path, "sha256": sha256_file(path), "data": data}


def load_zerohook(raw_dir, problems):
    """可选：zerohook 对照。缺省不算问题（由 --zerohook-control 显式开启）。"""
    for name in ZEROHOOK_CANDIDATES:
        path = os.path.join(raw_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "zerohook" not in str(data.get("mode", "")).lower() and "zero_hook" not in str(
                data.get("mode", "")).lower():
            problems.append("%s: mode=%r 不含 zerohook，拒绝当 zerohook_control 收录"
                            % (name, data.get("mode")))
        rows = [r for r in data.get("ladder") or [] if r.get("N") == 16]
        if not rows:
            problems.append("%s: 无 N=16 行" % name)
        return {"path": path, "sha256": sha256_file(path), "data": data, "label": ZEROHOOK_LABEL}
    problems.append("找不到 zerohook 对照文件（试过 %s）" % ", ".join(ZEROHOOK_CANDIDATES))
    return None


def row_by_n(mode_info):
    if not mode_info:
        return {}
    return {int(r["N"]): r for r in mode_info["data"].get("ladder") or []}


def dispersion(row, k):
    """由 raw samples 现算重复离散度：每重复的 decode 每步墙钟 = (outK-short1)/K。"""
    samples = row.get("samples") or {}
    short, outk = samples.get("short_out1_s") or [], samples.get("short_out1plusK_s") or []
    steps = []
    for i in range(min(len(short), len(outk))):
        steps.append((outk[i] - short[i]) / float(k))
    steps = [s for s in steps if s > 0]
    if len(steps) < 2:
        return None
    med = statistics.median(steps)
    return {"repeats": len(steps), "median_step_ms": med * 1000.0,
            "min_step_ms": min(steps) * 1000.0, "max_step_ms": max(steps) * 1000.0,
            "spread_pct": (max(steps) - min(steps)) / med * 100.0 if med else None}


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and v != v):
        return "待填"
    return ("%%.%df" % nd) % v


def build_tables(graph, eager):
    """主表：graph 全部 N（1..32）为行，eager 只有 N=4/16（其余标未测，不渲染数字）。"""
    g = row_by_n(graph)
    e = row_by_n(eager)
    ns = sorted(set(g) | set(e))
    miss = "未测"
    lines = []
    lines.append("| N seqs/rank | graph prefill tok/s/GPU | graph decode tok/s/GPU | graph decode tok/s/user | graph TTFT_est ms | eager-static decode tok/s/GPU | graph/eager 加速 |")
    lines.append("|---|---|---|---|---|---|---|")
    for n in ns:
        gr, er = g.get(n), e.get(n)
        if gr:
            g_cells = [fmt(gr.get("prefill_tok_s_per_rank")), fmt(gr.get("decode_tok_s_per_gpu")),
                       fmt(gr.get("decode_tok_s_per_user"), 3), fmt(gr.get("ttft_est_ms"), 1)]
        else:
            g_cells = [miss, miss, miss, miss]
        e_cell = fmt(er.get("decode_tok_s_per_gpu")) if er else miss
        speed = None
        if gr and er and er.get("decode_tok_s_per_gpu") and gr.get("decode_tok_s_per_gpu"):
            speed = gr["decode_tok_s_per_gpu"] / er["decode_tok_s_per_gpu"]
        lines.append("| %d | %s | %s | %s | %s | %s | %s |" % (
            n, g_cells[0], g_cells[1], g_cells[2], g_cells[3], e_cell,
            fmt(speed, 2) + "x" if speed else "—"))
    lines.append("")
    lines.append("> 注：eager-static 仅测 decode（N=4/16，K=64，repeats=2）；其 prefill/TTFT **未测**，不渲染数字。")
    lines.append("> 注：graph N=64 已取消——max_num_seqs=64 时 decode graph capture 会触发 HCCL 250s 超时；本表 N≤32。")
    return "\n".join(lines), ns


def render_results_md(graph, eager, eplb, zerohook, allow_missing_eplb, table, ns, k):
    now = time.strftime("%Y-%m-%d %H:%M:%S %z")
    out = []
    out.append("# Graph-safe 结果（7×950PR PCIe 无 UB，2026-11-03）")
    out.append("")
    out.append("> 本文件由 `deepinfer-deploy/scripts/render_results.py` 从最终 metrics JSON **现算**，"
               "数字禁止手写；口径与原始 JSON 一一对应。")
    out.append("> 生成时间：%s" % now)
    out.append("")
    out.append("## 主表")
    out.append("")
    out.append(table)
    out.append("")
    for label, info in (("graph", graph), ("eager_static", eager)):
        if not info:
            continue
        proto = info["data"].get("protocol") or {}
        cfg = info["data"].get("config") or {}
        out.append("## 口径：%s" % label)
        out.append("")
        out.append("- 源文件：`%s`（sha256 `%s`）" % (os.path.basename(info["path"]), info["sha256"]))
        out.append("- generated_at：%s；host：%s" % (
            info["data"].get("generated_at"), info["data"].get("host")))
        out.append("- 方法：%s；预热：%s" % (proto.get("method"), proto.get("warmup")))
        out.append("- decode 每步：%s；prefill：%s" % (proto.get("decode_step"), proto.get("prefill_tok_s")))
        out.append("- TTFT：`ttft_est_ms`（推导）；原始 ttft_batch 含引擎固定开销，不发布")
        out.append("- repeats=%s，K=%s，long_tokens=%s，eplb=%s" % (
            proto.get("repeats"), proto.get("K"), proto.get("long_tokens"), proto.get("eplb")))
        row0 = (info["data"].get("ladder") or [{}])[0]
        if "prefill_measured" in row0 or "ttft_measured" in row0:
            out.append("- 测量标记：prefill_measured=%r，ttft_measured=%r（false 表示本轮未测，不渲染）"
                       % (row0.get("prefill_measured"), row0.get("ttft_measured")))
        out.append("- 配置：%s" % json.dumps(cfg, ensure_ascii=False))
        out.append("")
    out.append("## 重复离散度（由 raw samples 现算：decode 每步 = (t_out=1+K − t_out=1)/K）")
    out.append("")
    rows = [r for info in (graph, eager) if info for r in info["data"].get("ladder") or []]
    if rows:
        out.append("| mode | N | 重复数 | median ms/step | min | max | 离散% |")
        out.append("|---|---|---|---|---|---|---|")
        for label, info in (("graph", graph), ("eager_static", eager)):
            if not info:
                continue
            mode_k = int((info["data"].get("protocol") or {}).get("K", 16))
            for r in info["data"].get("ladder") or []:
                d = dispersion(r, mode_k)
                if d:
                    out.append("| %s | %s | %d | %s | %s | %s | %s |" % (
                        label, r["N"], d["repeats"], fmt(d["median_step_ms"], 3),
                        fmt(d["min_step_ms"], 3), fmt(d["max_step_ms"], 3), fmt(d["spread_pct"], 2)))
    else:
        out.append("待填")
    out.append("")
    out.append("## eplb=1 对照（N=16 单点，非稳态口径）")
    out.append("")
    if eplb:
        rows = [r for r in eplb["data"].get("ladder") or [] if r.get("N") == 16]
        out.append("- 源文件：`%s`（sha256 `%s`，mode=%s）" % (
            EPLB_FILE, eplb["sha256"], eplb["data"].get("mode")))
        for r in rows:
            out.append("- N=16：decode %.2f tok/s/GPU（%.3f tok/s/user，%.3f ms/step），prefill %s tok/s/GPU" % (
                r["decode_tok_s_per_gpu"], r["decode_tok_s_per_user"],
                r["decode_step_ms"], fmt(r.get("prefill_tok_s_per_rank"))))
    else:
        out.append("（未提供：%s）" % ("允许缺省" if allow_missing_eplb else "缺失"))
    out.append("")
    out.append("## 对照：graph zerohook（标签 `zerohook_control`，数值不可作为发布性能）")
    out.append("")
    if zerohook:
        rows = [r for r in zerohook["data"].get("ladder") or [] if r.get("N") == 16]
        out.append("- 源文件：`%s`（sha256 `%s`，mode=%s）" % (
            os.path.basename(zerohook["path"]), zerohook["sha256"], zerohook["data"].get("mode")))
        out.append("- 说明：engram 走零 embedding hook，只验证 capture/链路；**不得引用其吞吐作为性能结果**。")
        for r in rows:
            out.append("- N=16：decode %.2f tok/s/GPU（%.3f tok/s/user），prefill %.1f tok/s/GPU；"
                       "buffer 级 graph capture 子项在 parity 脚本里 SKIP，真实 capture/replay 由 e2e graph 臂 7 卡验证。" % (
                           r["decode_tok_s_per_gpu"], r["decode_tok_s_per_user"],
                           r["prefill_tok_s_per_rank"]))
    else:
        out.append("（未收录；如收录须标 `zerohook_control` 且不进主表）")
    out.append("")
    out.append("## 证据")
    out.append("")
    out.append("| 文件 | sha256 | 说明 |")
    out.append("|---|---|---|")
    for label, info in (("graph", graph), ("eager_static", eager), ("eplb1", eplb),
                        (ZEROHOOK_LABEL, zerohook)):
        if not info:
            continue
        out.append("| %s | `%s` | mode=%s, generated_at=%s |" % (
            os.path.basename(info["path"]), info["sha256"],
            info["data"].get("mode"), info["data"].get("generated_at")))
    out.append("")
    return "\n".join(out) + "\n"


def update_docs(docs_path, table):
    text = open(docs_path, "r", encoding="utf-8").read()
    begin, end = "<!-- RESULTS-BEGIN -->", "<!-- RESULTS-END -->"
    if begin not in text or end not in text:
        raise SystemExit("%s 缺少 RESULTS 标记" % docs_path)
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    new_text = head + begin + "\n" + table + "\n" + end + tail
    tmp = docs_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(new_text)
    os.replace(tmp, docs_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/hf3fs-jd/data/tmp/ascend-950pr-graphsafe-20261103/raw")
    ap.add_argument("--docs", default="/home/mch/dev/a5-pack-work/GRAPHSAFE.md")
    ap.add_argument("--bench-out", default="/home/mch/dev/a5-pack-work/benchmarks-graphsafe",
                    help="GRAPHSAFE_RESULTS.md 与 RESULTS_MANIFEST.json 的输出目录（不写 a5）")
    ap.add_argument("--check", action="store_true", help="只校验，不写文件")
    ap.add_argument("--allow-missing-eplb", action="store_true")
    ap.add_argument("--zerohook-control", action="store_true",
                    help="可选收录 graph zerohook N=16 对照（标 zerohook_control，不进主表）")
    args = ap.parse_args()

    problems = []
    graph = eager = None
    for spec in MODES:
        info = load_mode(args.raw_dir, spec, problems)
        if spec["mode"] == "graph_real":
            graph = info
        else:
            eager = info
    eplb = None if args.allow_missing_eplb else load_eplb(args.raw_dir, problems)
    zerohook = load_zerohook(args.raw_dir, problems) if args.zerohook_control else None
    if problems:
        print("RENDER_RESULT verdict=FAIL problems=%d" % len(problems))
        for p in problems:
            print("  PROBLEM " + p)
        return 4

    table, ns = build_tables(graph, eager)
    k = int(graph["data"]["protocol"].get("K", 16))
    results_md = render_results_md(graph, eager, eplb, zerohook, args.allow_missing_eplb, table, ns, k)
    print("RENDER_TABLE")
    print(table)
    print("RENDER_NS %s" % ns)
    if args.check:
        print("RENDER_RESULT verdict=PASS check=1 files=%d rows=%d" % (3 + (1 if zerohook else 0), len(ns)))
        return 0

    os.makedirs(args.bench_out, exist_ok=True)
    results_path = os.path.join(args.bench_out, "GRAPHSAFE_RESULTS.md")
    with open(results_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(results_md)
    if args.docs:
        update_docs(args.docs, table)
    manifest = {
        "schema": "a5-graphsafe-results/1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "generator": os.path.abspath(__file__),
        "raw_dir": os.path.abspath(args.raw_dir),
        "files": [
            {"name": os.path.basename(info["path"]), "sha256": info["sha256"],
             "mode": info["data"].get("mode"), "generated_at": info["data"].get("generated_at")}
            for info in (graph, eager, eplb, zerohook) if info
        ],
        "rows": len(ns),
        "n_values": ns,
    }
    with open(os.path.join(args.bench_out, "RESULTS_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print("RENDER_WRITE", results_path, "| docs updated:", args.docs)
    print("RENDER_RESULT verdict=PASS files=%d rows=%d zerohook_control=%d"
          % (3 + (1 if zerohook else 0), len(ns), 1 if zerohook else 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
