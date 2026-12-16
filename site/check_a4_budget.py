#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_a4_budget.py -- 「≤2 页 A4」可机器复跑的预算门（2026-12-10 owner「压缩到 2 页 A4 以内」）。

计量口径（硬判据）：
  1. 主三页（llm/index.html → llm/deepseek/index.html → llm/deepseek/deepseek-flash/index.html，按阅读顺序）的 <body> 内容
     内联拼成一份连续文档，用无头 Chromium 打印成 A4 PDF（A4 210×297mm，9mm 页边距，打印背景，优先用页面自带 @page），
     `pdfinfo` 读出的 Pages 即「本组三页合计页数」，必须 ≤ MAX_PAGES（默认 2）。
  2. 每一页单独打印成 A4 PDF 的页数也必须 ≤ MAX_PAGES，且 flash 主页面单独 ≤ MAX_PAGES（缺省同为 2）。
  3. 任意一页单独都不能超过合并后的总页数上限（3 页各 1 页 = 3 的情况会被判据 1 直接拒绝）。
  渲染用 Playwright Chromium（~/.cache/ms-playwright；版本 1.62 / chromium-1234），不联网、不依赖站点服务器。

用法：
  python3 -B site/check_a4_budget.py [--site site] [--evidence DIR] [--json-out FILE]
判定行：SITE_A4_BUDGET verdict=PASS|FAIL cluster_pages=N max_pages=2 cluster_pdf_bytes=B per_page=llm:a,deepseek:b,flash:c
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ORDER = ["llm/index.html", "llm/deepseek/index.html", "llm/deepseek/deepseek-flash/index.html"]
SUBPAGES = [
    "llm/deepseek/deepseek-flash/950pr/index.html",
    "llm/deepseek/deepseek-flash/rtx-pro-4500/index.html",
    "llm/deepseek/deepseek-flash/openrouter/index.html",
]
STYLE_RE = re.compile(r"<style>(.*?)</style>", re.S)
BODY_RE = re.compile(r"<body>(.*?)</body>", re.S)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)
CRUMB_RE = re.compile(r'<nav class="crumbs">.*?</nav>\s*', re.S)


def split_page(html_text: str) -> tuple[str, str, str]:
    style = "\n".join(STYLE_RE.findall(html_text))
    body = "\n".join(BODY_RE.findall(html_text))
    title = "\n".join(TITLE_RE.findall(html_text))
    return style, body, title


def build_cluster_html(site: pathlib.Path) -> str:
    """把三页按阅读顺序内联成一份连续文档；每页前保留其面包屑，末尾页脚合并到最后一页，段间允许自然分页。"""
    styles, parts = [], []
    footer = ""
    for rel in ORDER:
        text = (site / "out" / rel).read_text(encoding="utf-8")
        style, body, _title = split_page(text)
        if style not in styles:
            styles.append(style)
        m = re.search(r"<footer>(.*?)</footer>", body, re.S)
        if m:
            footer = m.group(1)
        parts.append(f'<section class="a4-doc">{body}</section>')
    merged_css = "\n".join(styles) + "\n.a4-doc + .a4-doc{margin-top:10pt;border-top:2px dashed #c9d2e0;padding-top:8pt}\n"
    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>A4 cluster</title>"
            f"<style>{merged_css}</style></head><body><div class=\"wrap\">{''.join(parts)}</div></body></html>\n")


def pdf_pages(pdf: pathlib.Path) -> tuple[int, str]:
    cp = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=False)
    m = re.search(r"^Pages:\s+(\d+)", cp.stdout, re.M)
    size = re.search(r"^Page size:\s+(.+)$", cp.stdout, re.M)
    return (int(m.group(1)) if m else -1), (size.group(1).strip() if size else "unknown")


def render_pdfs(jobs: list[tuple[str, pathlib.Path, pathlib.Path]]) -> None:
    """jobs = [(name, html_path, pdf_path)]；用 Playwright 同步 API 在一个浏览器里顺序打印。"""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        try:
            ctx = browser.new_context()
            for _name, html_path, pdf_path in jobs:
                page = ctx.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="load")
                page.emulate_media(media="print")
                page.pdf(path=str(pdf_path), format="A4", print_background=True, prefer_css_page_size=True,
                         margin={"top": "9mm", "bottom": "9mm", "left": "9mm", "right": "9mm"})
                page.close()
        finally:
            browser.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--evidence", type=pathlib.Path, default=None, help="keep the rendered A4 PDFs + cluster HTML here (e.g. tmp evidence dir)")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    ap.add_argument("--max-pages", type=int, default=2)
    args = ap.parse_args()
    site = args.site.resolve()
    missing = [rel for rel in (ORDER + SUBPAGES) if not (site / "out" / rel).is_file()]
    if missing:
        print("SITE_A4_BUDGET verdict=FAIL reason=missing_pages:%s" % ",".join(missing))
        return 2
    if not shutil.which("pdfinfo"):
        print("SITE_A4_BUDGET verdict=FAIL reason=pdfinfo_not_found")
        return 2

    workdir = (args.evidence.resolve() if args.evidence else pathlib.Path(tempfile.mkdtemp(prefix="a4-budget-")))
    workdir.mkdir(parents=True, exist_ok=True)
    cluster_html = workdir / "cluster.html"
    cluster_html.write_text(build_cluster_html(site), encoding="utf-8")
    jobs: list[tuple[str, pathlib.Path, pathlib.Path]] = [("cluster", cluster_html, workdir / "cluster.pdf")]
    per_names = {
        "llm/index.html": "llm",
        "llm/deepseek/index.html": "deepseek",
        "llm/deepseek/deepseek-flash/index.html": "flash",
        "llm/deepseek/deepseek-flash/950pr/index.html": "950pr",
        "llm/deepseek/deepseek-flash/rtx-pro-4500/index.html": "rtx",
        "llm/deepseek/deepseek-flash/openrouter/index.html": "openrouter",
    }
    for rel in (ORDER + SUBPAGES):
        jobs.append((per_names[rel], site / "out" / rel, workdir / (per_names[rel] + ".pdf")))
    try:
        render_pdfs(jobs)
    except Exception as exc:  # Playwright/Chromium 不可用等
        print("SITE_A4_BUDGET verdict=FAIL reason=render_error:%s: %s" % (type(exc).__name__, str(exc)[:160].replace("\n", " ")))
        return 2

    result: dict[str, object] = {"pdfs": {}}
    pages: dict[str, int] = {}
    for name, _html, pdf in jobs:
        n, size = pdf_pages(pdf)
        pages[name] = n
        result["pdfs"][name] = {"pages": n, "page_size": size, "bytes": pdf.stat().st_size}
    cluster = pages.get("cluster", -1)
    per_ok = all(1 <= pages[n] <= args.max_pages for n in ("llm", "deepseek", "flash", "950pr", "rtx", "openrouter"))
    ok = cluster != -1 and per_ok and cluster <= args.max_pages
    verdict = "PASS" if ok else "FAIL"
    line = "SITE_A4_BUDGET verdict=%s cluster_pages=%d max_pages=%d per_page=llm:%d,deepseek:%d,flash:%d subpages=950pr:%d,rtx:%d,openrouter:%d cluster_pdf_bytes=%d page_size=%s evidence=%s" % (
        verdict, cluster, args.max_pages, pages.get("llm", -1), pages.get("deepseek", -1), pages.get("flash", -1),
        pages.get("950pr", -1), pages.get("rtx", -1), pages.get("openrouter", -1),
        result["pdfs"]["cluster"]["bytes"], result["pdfs"]["cluster"]["page_size"], workdir)
    print(line)
    result.update({"verdict": verdict, "line": line, "cluster_pages": cluster, "max_pages": args.max_pages,
                   "per_page": {k: pages.get(k) for k in ("llm", "deepseek", "flash", "950pr", "rtx", "openrouter")}})
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
