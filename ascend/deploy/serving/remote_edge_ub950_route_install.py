#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""remote_edge_ub950_route_install.py -- 在 edge（r640-63/64）上以 root 运行：给 api.ai4everyone.top 站点块原地加一条
`handle_path /ascend-950pr/*` 子路由，把 950PR 售卖 API 挂到现有公网域名/证书下。

改动范围（最小）：只在 /etc/gitlab-edge/Caddyfile 的 api.ai4everyone.top 站点块闭合 `}` 前插入 11 行（带 BEGIN/END 标记），
原有四网关 reverse_proxy（h3c 线）逐字节保留；其余站点块不动。
流程：备份(0600) → 插入 → 缩水闸（站点块数不变、reverse_proxy +1、旧上游串仍在）→ caddy-edge validate
      → restart gitlab-edge → 等 active → 共存站点 canary + 新路由探针；任一失败自动还原备份并重启复验。
子命令：默认安装/幂等检查（已装则 ALREADY）；--rollback [BACKUP] 还原最近/指定备份。
判定行：UB950_EDGE_ROUTE host=<host> verdict=PASS|ALREADY|ROLLED_BACK|FAIL action=... unit=... probes=... backup=...
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import pathlib
import re
import socket
import subprocess
import sys
import time

CONF = pathlib.Path("/etc/gitlab-edge/Caddyfile")
ENVFILE = "/opt/docs-site/runtime/caddy.env"
CADDY = "/usr/local/bin/caddy-edge"
UNIT = "gitlab-edge"
MARK_B = "# >>> ub950-api BEGIN"
MARK_E = "# <<< ub950-api END"
UPSTREAM_HOST = "123.207.203.54"
UPSTREAM_PORT = 6028
LEGACY_UPSTREAMS = "192.168.1.190:30080 192.168.1.191:30080 192.168.1.192:30080 192.168.1.193:30080"

SNIPPET = """\t# >>> ub950-api BEGIN (2026-12-10; rollback: restore Caddyfile.bak-preub950-* or run with --rollback) >>>
\t# 950PR 售卖 API 子路由：剥离 /ascend-950pr 前缀后回源到 frp 公网端口；回源段用自签 TLS（源站是自签证书），
\t# 客户端→edge 仍是 api.ai4everyone.top 的 Let's Encrypt 证书。整站原有回源（h3c 线）保持原样。
\thandle_path /ascend-950pr/* {
\t\treverse_proxy https://%s:%d {
\t\t\ttransport http {
\t\t\t\ttls_insecure_skip_verify
\t\t\t}
\t\t\tflush_interval -1
\t\t}
\t}
\t# <<< ub950-api END <<<
""" % (UPSTREAM_HOST, UPSTREAM_PORT)

SITE_RE = re.compile(r"^[a-z0-9*.-]+\.ai4everyone\.top(?::\S+)?\s*\{", re.M)
API_RE = re.compile(r"^api\.ai4everyone\.top(?::\S+)?\s*\{\s*$")

# (host, path, 可接受状态码, 说明)。api 根路径的旧 h3c 上游可能停机，502/503/504 视为"路由仍指向旧上游"。
PROBES = [
    ("docs.ai4everyone.top", "/", {200, 301, 302, 401, 403}),
    ("gitlab.ai4everyone.top", "/users/sign_in", {200, 301, 302}),
    ("dsh-alpha-mch.ai4everyone.top", "/", {401}),
    ("api.ai4everyone.top", "/healthz", {200, 502, 503, 504}),
]
NEW_PROBES = [
    ("api.ai4everyone.top", "/ascend-950pr/healthz", {200}, '"ok":true'),
    ("api.ai4everyone.top", "/ascend-950pr/v1/models", {200}, "deepseek-v4.1-flash"),
]


def run(cmd, timeout=120):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def validate():
    cp = run([CADDY, "validate", "--config", str(CONF), "--envfile", ENVFILE], timeout=120)
    return cp.returncode == 0, (cp.stderr or cp.stdout).strip()[-160:]


def restart():
    run(["systemctl", "restart", UNIT], timeout=120)
    state = ""
    for _ in range(10):
        time.sleep(0.7)
        state = run(["systemctl", "is-active", UNIT], timeout=20).stdout.strip()
        if state == "active":
            break
    time.sleep(0.8)
    return state


def probe(host, path, ok, needle=None):
    cp = run(["curl", "-sk", "--resolve", "%s:18445:127.0.0.1" % host, "-m", "8", "-w", "\n%{http_code}",
              "https://%s:18445%s" % (host, path)], timeout=20)
    out = cp.stdout
    code = out.rsplit("\n", 1)[-1].strip() if "\n" in out else "000"
    body_ok = True if needle is None else (needle in out)
    return (code or "000"), (code.isdigit() and int(code) in ok and body_ok)


def run_probes():
    return [(h, p, c, g) for h, p, ok in PROBES for c, g in [probe(h, p, ok)]]


def run_new_probes():
    return [(h, p, c, g) for h, p, ok, needle in NEW_PROBES for c, g in [probe(h, p, ok, needle)]]


def fmt(pr):
    return ",".join("%s%s=%s%s" % (h.split(".")[0], p.replace("/ascend-950pr", "@950") if "/ascend-950pr" in p else "", c, "" if g else "!FAIL")
                    for h, p, c, g in pr)


def restore(backup: pathlib.Path) -> None:
    tmp = CONF.with_name(".Caddyfile.tmp-restore-ub950")
    tmp.write_bytes(backup.read_bytes())
    os.chmod(tmp, 0o644)
    os.replace(tmp, CONF)


def insert_route(orig: str) -> str | None:
    lines = orig.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if API_RE.match(ln.rstrip("\n"))), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].rstrip() == "}"), None)
    if end is None:
        return None
    return "".join(lines[:end]) + SNIPPET + "".join(lines[end:])


def api_block(text: str) -> str:
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if API_RE.match(ln)), None)
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(lines)) if lines[i].rstrip() == "}"), None)
    return "\n".join(lines[start:(end + 1) if end is not None else start + 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default=dt.datetime.now().strftime("%Y%m%dT%H%M%S"))
    ap.add_argument("--rollback", nargs="?", const="", default=None)
    args = ap.parse_args()
    host = socket.gethostname()
    if os.geteuid() != 0:
        print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=must_run_as_root" % host)
        return 2

    if args.rollback is not None:
        cands = sorted(CONF.parent.glob("Caddyfile.bak-preub950-*"))
        backup = pathlib.Path(args.rollback) if args.rollback else (cands[-1] if cands else None)
        if backup is None or not backup.is_file():
            print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=no_backup action=rollback" % host)
            return 2
        restore(backup)
        ok, msg = validate()
        state = restart()
        pr = run_probes()
        good = ok and state == "active" and all(g for *_x, g in pr)
        print("UB950_EDGE_ROUTE host=%s verdict=%s action=rollback backup=%s validate=%s unit=%s probes=%s has_route=%d" % (
            host, "ROLLED_BACK" if good else "FAIL", backup.name, "ok" if ok else "FAIL:" + msg, state, fmt(pr), int(MARK_B in CONF.read_text())))
        return 0 if good else 2

    orig = CONF.read_text(encoding="utf-8")
    if MARK_B in orig:
        ok, msg = validate()
        state = run(["systemctl", "is-active", UNIT], timeout=20).stdout.strip()
        pr = run_probes()
        np_ = run_new_probes()
        base_ok = ok and state == "active" and all(g for *_x, g in pr)
        new_ok = all(g for *_x, g in np_)
        verdict = "ALREADY" if (base_ok and new_ok) else ("ALREADY_ASCEND_DOWN" if base_ok else "FAIL")
        print("UB950_EDGE_ROUTE host=%s verdict=%s action=none validate=%s unit=%s probes=%s route_probes=%s" % (
            host, verdict, "ok" if ok else "FAIL:" + msg, state, fmt(pr), fmt(np_)))
        return 0 if verdict == "ALREADY" else (3 if verdict == "ALREADY_ASCEND_DOWN" else 2)

    blocks_before = len(SITE_RE.findall(orig))
    new = insert_route(orig)
    if new is None:
        print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=api_site_block_not_found" % host)
        return 2
    problems = []
    if len(SITE_RE.findall(new)) != blocks_before:
        problems.append("site_blocks_%d_to_%d" % (blocks_before, len(SITE_RE.findall(new))))
    if new.count("reverse_proxy") != orig.count("reverse_proxy") + 1:
        problems.append("reverse_proxy_%d_to_%d" % (orig.count("reverse_proxy"), new.count("reverse_proxy")))
    old_block, new_block = api_block(orig), api_block(new)
    if LEGACY_UPSTREAMS not in old_block or LEGACY_UPSTREAMS not in new_block:
        problems.append("legacy_upstreams_missing")
    if new.count("\n") != orig.count("\n") + SNIPPET.count("\n"):
        problems.append("line_delta_%d_vs_%d" % (new.count("\n") - orig.count("\n"), SNIPPET.count("\n")))
    # 去掉插入片段后应与原文逐字节相同
    if new.replace(SNIPPET, "", 1) != orig:
        problems.append("residual_diff")
    if problems:
        print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=shrink_gate:%s" % (host, "+".join(problems)))
        return 2

    backup = CONF.with_name("Caddyfile.bak-preub950-" + args.stamp)
    backup.write_bytes(CONF.read_bytes())
    os.chmod(backup, 0o600)
    tmp = CONF.with_name(".Caddyfile.tmp-ub950")
    tmp.write_text(new, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, CONF)
    ok, msg = validate()
    if not ok:
        restore(backup)
        print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=validate_not_restarted detail=%s backup=%s restored=1" % (
            host, msg.replace(" ", "_"), backup.name))
        return 2
    state = restart()
    if state != "active":
        restore(backup)
        state2 = restart()
        print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=unit_%s restored=1 unit_after_restore=%s backup=%s" % (
            host, state.replace("-", "_"), state2, backup.name))
        return 2
    pr, np_ = run_probes(), run_new_probes()
    bad = [h for h, p, c, g in pr + np_ if not g]
    if bad:
        restore(backup)
        state2 = restart()
        pr2 = run_probes()
        print("UB950_EDGE_ROUTE host=%s verdict=FAIL reason=canary restored=1 unit_after_restore=%s probes_after_restore=%s new_probes_before_restore=%s backup=%s" % (
            host, state2, fmt(pr2), fmt(np_), backup.name))
        return 2
    print("UB950_EDGE_ROUTE host=%s verdict=PASS action=inserted into=api.ai4everyone.top blocks=%d->%d unit=%s probes=%s route_probes=%s backup=%s" % (
        host, blocks_before, blocks_before, state, fmt(pr), fmt(np_), backup.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
