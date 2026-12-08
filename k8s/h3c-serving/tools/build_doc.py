#!/usr/bin/env python3
"""Assemble a subsystem/guide page from an existing page's <head> (its CSS).

Reusing the extracted head of an existing page keeps the styling identical
without copy-pasting a stylesheet that would then drift from the site's.

usage: build_doc.py HEAD_SRC OUT TITLE BODY_SRC
"""
import sys

head_src, out, title, body_src = sys.argv[1:5]

head = open(head_src, encoding="utf-8").read()
old = "<title>K8s GPU 算力池 · infra 分系统配置档案</title>"
if old not in head:
    raise SystemExit("unexpected head: <title> not found, refusing to emit a mislabelled page")
head = head.replace(old, "<title>%s · infra</title>" % title)

# The slice stops *before* <body>, so put it back; without this the page renders
# but fails every structural check for a body tag.
if "<body" not in head:
    head = head + "<body>\n"

body = open(body_src, encoding="utf-8").read()
open(out, "w", encoding="utf-8").write(head + body + "</body>\n</html>\n")
print("wrote %s (%d bytes)" % (out, len(head) + len(body)))
