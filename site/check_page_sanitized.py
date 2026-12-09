#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_page_sanitized.py -- 公开页脱敏门（2026-12-09 owner：「页面内容必须脱敏，并且需要精简」）。

扫描“会被发布出去的字节”与它们的数据源：
  · site/out/**/*.html                                 （module_release 直接发布的页面字节；out/MANIFEST.json 不上线、不在扫描面）
  · site/portal-module/module.json                     （首页卡片 fragment：name/subtitle/summary/tagline/highlights…）
  · site/page-data.json                                （机读真源；渲染字段与 note 都会被审）
规则（任一命中即 FAIL，逐条给出 文件:行 与命中的规则名）：
  ipv4            任何 IPv4 字面量
  token:<name>    内网/集群/设施/对象/工艺术语（见 TOKENS；大小写不敏感）
  path            内部绝对路径前缀（/opt/ /etc/ /hf3fs /3fs /data/ /home/ /root/ /var/ /tmp/）
  longhex         16 位及以上的十六进制串（哈希 / UID 残片）
允许出现的域名：api.ai4everyone.top、docs.ai4everyone.top、gitlab.ai4everyone.top（仓库 / 页面链接），
它们由文字直接书写，不含 IP，因此无需白名单逻辑。

用法：
  python3 -B site/check_page_sanitized.py [--site site] [--json-out FILE]
  python3 -B site/check_page_sanitized.py --selftest          # 阴性反证：脏样本必须被抓到
判定行：PAGE_SANITIZED verdict=PASS|FAIL files=N findings=M rules_fired=K
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
LONGHEX = re.compile(r"\b[0-9a-fA-F]{16,}\b")
PATH = re.compile(r"(?:/opt/|/etc/|/hf3fs|/3fs/|/data/|/home/|/root/|/var/|/tmp/)", re.I)
# Lower-case; matched case-insensitively with ASCII word-ish boundaries where the token is short.
TOKENS = [
    # cluster / site / node names
    "h3c", "r640", "hadoop", "coldlake", "h800", "hs300",
    # edge / tunnel / dns / cert machinery
    "frp", "caddy", "gitlab-edge", "dnspod", "recordid", "acme", "sni", "隧道", "站点块", "边缘节点", "frpc", "frps",
    "let’s encrypt", "let's encrypt", "证书",
    # cluster objects / operators / tools
    "clusterip", "nodeport", "ingress", "kubectl", "kubeconfig", "namespace", "configmap", "podgroup", "pod ",
    "endpointslice", "resourcequota", "leaderworkerset", "volcano", "hydrator", "hostpath", "statefulset",
    # ticket-style verdict codes / internal identifiers
    "serving_", "verdict=", "leftover_", "module_release", "compose-index", "openrouter_public_verify",
    "recreateusergroup", "recreategroup", "minmember",
    # image / runtime internals
    "sha256", "digest", "sglang@", "sm120", "sglang_", "deepinfer_", "dp-attention", "mem-fraction", "engram",
    "chunked prefill", "eplb", "deepep", "lora", "rdma", "hca_shared",
    # storage / backup internals
    "3fs", "冷备快照", "final-verified", "restore-all", "rsync",
]
# "pod " and short tokens: use plain substring match on lower-cased text (pages are Chinese + code; false hits reviewed in selftest).


def rules_for_line(line: str) -> list[str]:
    hits = []
    if IPV4.search(line):
        hits.append("ipv4")
    if PATH.search(line):
        hits.append("path")
    if LONGHEX.search(line):
        hits.append("longhex")
    low = line.lower()
    for tok in TOKENS:
        if tok in low:
            hits.append("token:" + tok.strip())
    return hits


def scan_text(name: str, text: str) -> list[tuple[str, int, str, str]]:
    findings = []
    for no, line in enumerate(text.splitlines(), 1):
        for rule in rules_for_line(line):
            findings.append((name, no, rule, line.strip()[:120]))
    return findings


def targets(site: pathlib.Path) -> list[pathlib.Path]:
    files = sorted(p for p in (site / "out").rglob("*.html") if p.is_file())
    for extra in (site / "portal-module" / "module.json", site / "page-data.json"):
        if extra.is_file():
            files.append(extra)
    return files


def selftest() -> int:
    dirty = "\n".join([
        "<p>入口 192.168.1.192:30080 转发</p>",
        "<p>部署在 h3c0–h3c3 四个节点</p>",
        "<p>参数在 /opt/llm-gateway/config.json</p>",
        "<p>sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860</p>",
        "<p>SERVING_REPAIR verdict=CREATED_NOT_ACCEPTED …</p>",
        "<p>DNSPod A 记录 + SNI 站点块 + Caddy 终止</p>",
        "<p>镜像 4a5d132a06a77c83</p>",
        "<p>干净的句子：昇腾 950PR、K8s GPU 池、SGLang、api.ai4everyone.top。</p>",
    ])
    want = {"ipv4", "token:h3c", "path", "longhex", "token:serving_", "token:dnspod", "token:sni", "token:caddy"}
    got = {rule for _n, _no, rule, _l in scan_text("selftest", dirty)}
    clean = scan_text("clean", "<p>昇腾 950PR 上 7 卡 EP7；K8s GPU 池 4 节点 × 6 卡；入口 https://api.ai4everyone.top/v1 。</p>")
    ok = want <= got and not clean
    print("PAGE_SANITIZED_SELFTEST verdict=%s want=%d caught=%d clean_sample_findings=%d missing=%s" % (
        "PASS" if ok else "FAIL", len(want), len(want & got), len(clean), ",".join(sorted(want - got)) or "-"))
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    files = targets(args.site)
    if not files:
        print("PAGE_SANITIZED verdict=FAIL files=0 findings=0 reason=no_targets（空集不许假绿）")
        return 2
    findings = []
    for f in files:
        findings.extend(scan_text(str(f.relative_to(args.site)), f.read_text(encoding="utf-8", errors="replace")))
    fired = sorted({rule for _n, _no, rule, _l in findings})
    for name, no, rule, snippet in findings[:40]:
        print(f"  HIT {name}:{no} [{rule}] {snippet}")
    if len(findings) > 40:
        print(f"  … 另有 {len(findings) - 40} 条")
    verdict = "PASS" if not findings else "FAIL"
    print(f"PAGE_SANITIZED verdict={verdict} files={len(files)} findings={len(findings)} rules_fired={len(fired)}")
    if args.json_out:
        args.json_out.write_text(json.dumps({"verdict": verdict, "files": [str(f.relative_to(args.site)) for f in files],
                                             "findings": [{"file": n, "line": l, "rule": r, "text": s} for n, l, r, s in findings]},
                                            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0 if not findings else 2


if __name__ == "__main__":
    sys.exit(main())
