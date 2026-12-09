#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""remote_edge_block_install.py -- run ON an edge (as root) to add/rollback the api.ai4everyone.top site block
in the live /etc/gitlab-edge/Caddyfile, in place (the live file has drifted from the repo copy, so the repo-copy
installer must not be used). One-off for the OpenRouter path test (2026-12-09).

Modes:
  (default)            backup -> insert block -> shrink gate -> caddy-edge validate -> restart gitlab-edge ->
                       canary + own-site probes; ANY failure restores the backup (and restarts again)
  --rollback [PATH]    restore a backup (given path or the newest Caddyfile.bak-preopenrouter-*), validate, restart, probe
Prints exactly one verdict line:  OPENROUTER_EDGE_BLOCK host=<h> verdict=PASS|ALREADY|FAIL|ROLLED_BACK ...
"""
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
MARK_B = "# >>> openrouter-api BEGIN"
MARK_E = "# <<< openrouter-api END"
BLOCK = """
# >>> openrouter-api BEGIN (one-off 2026-12-09; rollback: restore Caddyfile.bak-preopenrouter-*; record: /hf3fs-jd/data/tmp/deepseek-infer-20261209/openrouter/) >>>
api.ai4everyone.top:{$EDGE_PORT:18445} {
\tbind 127.0.0.1
\ttls /opt/docs-site/runtime/tls/api.crt /opt/docs-site/runtime/tls/api.key
\tencode zstd gzip
\trequest_body {
\t\tmax_size 1MB
\t}
\treverse_proxy 192.168.1.190:30080 192.168.1.191:30080 192.168.1.192:30080 192.168.1.193:30080 {
\t\tlb_policy first
\t\tlb_try_duration 3s
\t\tlb_try_interval 300ms
\t\thealth_uri /healthz
\t\thealth_interval 10s
\t\thealth_timeout 3s
\t\tfail_duration 15s
\t\tmax_fails 1
\t\tunhealthy_status 502 503 504
\t\tflush_interval -1
\t}
}
# <<< openrouter-api END <<<
"""
SITE_RE = re.compile(r"^[a-z0-9*.-]+\.ai4everyone\.top(?::\S+)?\s*\{", re.M)
PROBES = [("docs.ai4everyone.top", "/", {200, 301, 302, 401, 403}),
          ("gitlab.ai4everyone.top", "/users/sign_in", {200, 301, 302}),
          ("dsh-alpha-mch.ai4everyone.top", "/", {401}),
          ("api.ai4everyone.top", "/healthz", {200})]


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
    for _ in range(10):  # wait up to ~7 s for 'active' before judging (avoid a false negative -> needless second restart)
        time.sleep(0.7)
        state = run(["systemctl", "is-active", UNIT], timeout=20).stdout.strip()
        if state == "active":
            break
    time.sleep(0.8)
    return state


def probe(host, path, ok):
    cp = run(["curl", "-sk", "--resolve", "%s:18445:127.0.0.1" % host, "-m", "8", "-o", "/dev/null",
              "-w", "%{http_code}", "https://%s:18445%s" % (host, path)], timeout=20)
    code = cp.stdout.strip() or "000"
    return code, (code.isdigit() and int(code) in ok)


def run_probes():
    out = []
    for h, p, ok in PROBES:
        code, good = probe(h, p, ok)
        out.append((h, p, code, good))
    return out


def fmt_probes(pr):
    return ",".join("%s=%s%s" % (h.split(".")[0], c, "" if g else "!FAIL") for h, p, c, g in pr)


def restore(backup):
    tmp = CONF.with_name(".Caddyfile.tmp-restore")
    tmp.write_bytes(backup.read_bytes())
    os.chmod(tmp, 0o644)
    os.replace(tmp, CONF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default=dt.datetime.now().strftime("%Y%m%dT%H%M%S"))
    ap.add_argument("--rollback", nargs="?", const="", default=None)
    args = ap.parse_args()
    host = socket.gethostname()
    if os.geteuid() != 0:
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL reason=must_run_as_root" % host)
        return 2
    if args.rollback is not None:
        cands = sorted(CONF.parent.glob("Caddyfile.bak-preopenrouter-*"))
        backup = pathlib.Path(args.rollback) if args.rollback else (cands[-1] if cands else None)
        if backup is None or not backup.is_file():
            print("OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL reason=no_backup action=rollback" % host)
            return 2
        restore(backup)
        ok, msg = validate()
        state = restart()
        pr = run_probes()
        good = state == "active" and all(g for *_x, g in pr)
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=%s action=rollback backup=%s validate=%s unit=%s probes=%s blocks_now=%d" % (
            host, "ROLLED_BACK" if good else "FAIL", backup.name, "ok" if ok else "FAIL:" + msg, state, fmt_probes(pr),
            len(SITE_RE.findall(CONF.read_text()))))
        return 0 if good else 2

    orig = CONF.read_text(encoding="utf-8")
    if MARK_B in orig:
        ok, msg = validate()
        state = run(["systemctl", "is-active", UNIT], timeout=20).stdout.strip()
        pr = run_probes()
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=%s action=none validate=%s unit=%s probes=%s blocks=%d" % (
            host, "ALREADY" if (ok and state == "active" and all(g for *_x, g in pr)) else "FAIL",
            "ok" if ok else "FAIL:" + msg, state, fmt_probes(pr), len(SITE_RE.findall(orig))))
        return 0 if (ok and state == "active") else 2
    blocks_before = len(SITE_RE.findall(orig))
    new = orig.rstrip("\n") + "\n" + BLOCK
    blocks_after = len(SITE_RE.findall(new))
    if blocks_after != blocks_before + 1:
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL reason=shrink_gate blocks_before=%d blocks_after=%d" % (host, blocks_before, blocks_after))
        return 2
    backup = CONF.with_name("Caddyfile.bak-preopenrouter-" + args.stamp)
    backup.write_bytes(CONF.read_bytes())
    os.chmod(backup, 0o600)
    tmp = CONF.with_name(".Caddyfile.tmp-openrouter")
    tmp.write_text(new, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, CONF)
    ok, msg = validate()
    if not ok:
        restore(backup)
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL reason=validate_not_restarted detail=%s backup=%s restored=1" % (host, msg.replace(" ", "_"), backup.name))
        return 2
    state = restart()
    if state != "active":
        restore(backup)
        state2 = restart()
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL reason=unit_%s restored=1 unit_after_restore=%s backup=%s" % (host, state.replace("-", "_"), state2, backup.name))
        return 2
    pr = run_probes()
    bad = [h for h, p, c, g in pr if not g]
    if bad:
        restore(backup)
        state2 = restart()
        pr2 = run_probes()
        print("OPENROUTER_EDGE_BLOCK host=%s verdict=FAIL reason=canary_%s restored=1 unit_after_restore=%s probes_after_restore=%s backup=%s" % (
            host, "+".join(b.split(".")[0] for b in bad), state2, fmt_probes(pr2), backup.name))
        return 2
    print("OPENROUTER_EDGE_BLOCK host=%s verdict=PASS action=inserted blocks_before=%d blocks_after=%d unit=%s probes=%s backup=%s" % (
        host, blocks_before, blocks_after, state, fmt_probes(pr), backup.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
