#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""edge_ub950_route_apply.py -- 从 hadoop6 驱动两台 edge（先 .183 后 .184；后者失败自动回滚前者）。

用法（mch2 / 有 infra key 的身份）：
  python3 -B edge_ub950_route_apply.py            # 安装或幂等检查
  python3 -B edge_ub950_route_apply.py --rollback # 两台 edge 各自还原最近一次 Caddyfile.bak-preub950-* 并重启
判定行：EDGE_UB950_APPLY verdict=PASS|FAIL edges=2 ...
"""
import argparse
import datetime as dt
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REMOTE = HERE / "remote_edge_ub950_route_install.py"
EDGES = ("192.168.1.183", "192.168.1.184")
REMOTE_PATH = "/tmp/remote_edge_ub950_route_install.py"
INFRA_KEY = "/home/infra/.ssh/id_ed25519"


def is_infra() -> bool:
    import pwd
    return pwd.getpwuid(__import__("os").geteuid()).pw_name == "infra"


def sh(host: str, cmd: str, stdin: str | None = None, timeout: int = 240):
    base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-i", INFRA_KEY, "infra@" + host, cmd]
    if not is_infra():
        base = ["sudo", "-n", "-u", "infra"] + base
    cp = subprocess.run(base, input=stdin, text=True, capture_output=True, timeout=timeout, check=False)
    return cp.returncode, (cp.stdout or "").strip(), (cp.stderr or "").strip()[-200:]


def line_of(out: str) -> str:
    return next((l for l in out.splitlines() if l.startswith("UB950_EDGE_ROUTE")), "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollback", action="store_true")
    args = ap.parse_args()
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    code = REMOTE.read_text(encoding="utf-8")
    for idx, host in enumerate(EDGES):
        rc, out, err = sh(host, "cat > %s" % REMOTE_PATH, stdin=code)
        if rc != 0:
            print("EDGE_UB950_APPLY verdict=FAIL stage=copy host=%s err=%s" % (host, err))
            return 1
        cmd = "sudo -n python3 %s %s" % (REMOTE_PATH, "--rollback" if args.rollback else ("--stamp " + stamp))
        rc, out, err = sh(host, cmd)
        line = line_of(out)
        print(line or "UB950_EDGE_ROUTE host=%s verdict=FAIL(no_line) rc=%d err=%s out_tail=%s" % (host, rc, err, out[-160:]))
        ok = rc == 0 and any(("verdict=" + v) in line for v in (("ROLLED_BACK",) if args.rollback else ("PASS", "ALREADY")))
        if not ok:
            if idx > 0 and not args.rollback:
                rc0, out0, err0 = sh(EDGES[0], "sudo -n python3 %s --rollback" % REMOTE_PATH)
                print(line_of(out0) or "UB950_EDGE_ROUTE host=%s rollback_rc=%d err=%s" % (EDGES[0], rc0, err0))
            print("EDGE_UB950_APPLY verdict=FAIL failed_host=%s rc=%d stamp=%s" % (host, rc, stamp))
            return 1
    print("EDGE_UB950_APPLY verdict=PASS edges=2 action=%s stamp=%s" % ("rollback" if args.rollback else "apply", stamp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
