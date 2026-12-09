#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""edge_openrouter_block_apply.py -- drive remote_edge_block_install.py on both edges (.183 then .184) as infra.

Order: edge1 insert/verify -> edge2 insert/verify. If edge2 fails, edge1 is rolled back to its backup so both
edges stay identical. Prints one EDGE_APPLY verdict line plus each edge's OPENROUTER_EDGE_BLOCK line.
"""
import datetime as dt
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REMOTE = HERE / "remote_edge_block_install.py"
EDGES = ("192.168.1.183", "192.168.1.184")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-i", "/home/infra/.ssh/id_ed25519"]
REMOTE_PATH = "/tmp/openrouter_edge_block_install.py"


def sh(host, cmd, stdin=None, timeout=240):
    cp = subprocess.run(SSH + ["infra@" + host, cmd], input=stdin, text=True, capture_output=True, timeout=timeout, check=False)
    return cp.returncode, (cp.stdout or "").strip(), (cp.stderr or "").strip()[-200:]


def verdict_line(out):
    return next((l for l in out.splitlines() if l.startswith("OPENROUTER_EDGE_BLOCK")), "")


def main():
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    code = REMOTE.read_text(encoding="utf-8")
    for idx, host in enumerate(EDGES):
        rc, out, err = sh(host, "cat > %s" % REMOTE_PATH, stdin=code)
        if rc != 0:
            print("EDGE_APPLY verdict=FAIL stage=copy host=%s err=%s" % (host, err))
            return 1
        rc, out, err = sh(host, "sudo -n python3 %s --stamp %s" % (REMOTE_PATH, stamp))
        line = verdict_line(out)
        print(line or "OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL(no_line) rc=%d err=%s out_tail=%s" % (host, rc, err, out[-160:]))
        ok = rc == 0 and ("verdict=PASS" in line or "verdict=ALREADY" in line)
        if not ok:
            if idx > 0:
                rc0, out0, err0 = sh(EDGES[0], "sudo -n python3 %s --rollback" % REMOTE_PATH)
                print(verdict_line(out0) or "OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL(no_line) rc=%d err=%s" % (EDGES[0], rc0, err0))
            print("EDGE_APPLY verdict=FAIL failed_host=%s stamp=%s" % (host, stamp))
            return 1
    print("EDGE_APPLY verdict=PASS edges=2 stamp=%s" % stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
