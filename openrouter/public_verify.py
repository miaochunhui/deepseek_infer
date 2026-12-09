#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""public_verify.py -- step E for the OpenRouter path test (run on hadoop6 as the key owner).

Public probes over the real internet path (43.135.70.136:443 -> frps2 -> edge Caddy -> gateway -> SGLang).
HTTPS probes pin the A record value with `curl --resolve HOST:443:43.135.70.136` (the value every public resolver
returns; see the dns_* items). Pinning only skips hadoop6's own recursive cache, whose negative entry for the new
name expires lazily -- that cache is reported as INFO and never decides the verdict. Rounds 1-2 (11:48:59 and
11:50:50, before pinning) failed exactly and only on that local cache; their outputs are kept next to this file.

Exactly TWO model requests are sent (non-stream + stream), each clamped to 8 output tokens. Functional smoke, not a
benchmark (perf freeze in force; owner: minimal tests only, strict GPU power control).

Prints one verdict line:  OPENROUTER_PUBLIC_VERIFY verdict=PASS|FAIL items=N failed=M info=K
The bearer key is read from a 0600 file into a transient 0600 curl header file that is deleted on exit; never printed.
"""
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

HOST = "api.ai4everyone.top"
PUBLIC_IP = "43.135.70.136"
BASE = "https://" + HOST
RESOLVERS = ("114.114.114.114", "8.8.8.8", "223.5.5.5")
DOH = (("alidns", "https://dns.alidns.com/resolve?name=%s&type=A" % HOST),
       ("cloudflare", "https://cloudflare-dns.com/dns-query?name=%s&type=A" % HOST),
       ("dnspod", "https://doh.pub/dns-query?name=%s&type=A" % HOST))
PIN = ["--resolve", "%s:443:%s" % (HOST, PUBLIC_IP)]
KEY_FILE = pathlib.Path(os.environ.get("OPENROUTER_KEY_FILE", "/home/mch2/.passwd_openrouter_provider_key"))
HERE = pathlib.Path(__file__).resolve().parent
HDR = HERE / ".hdr.public_verify.tmp"          # 0600, removed in finally
BODY = HERE / ".verify.body.tmp"
CANARY = [("https://docs.ai4everyone.top/", {200, 301, 302, 401, 403}),
          ("https://gitlab.ai4everyone.top/users/sign_in", {200, 301, 302}),
          ("https://dsh-alpha-mch.ai4everyone.top/", {401})]


def curl(args, timeout=60):
    cp = subprocess.run(["curl", "-sS", "-m", str(timeout)] + args, capture_output=True, text=True, timeout=timeout + 15, check=False)
    return cp.returncode, cp.stdout, cp.stderr.strip()[-160:]


def request(url, method="GET", body_path=None, auth=False, stream=False, timeout=60, pin=True):
    args = ["-o", str(BODY), "-w", "%{http_code} %{time_total} %{size_download}", "-X", method]
    if pin:
        args = PIN + args
    if auth:
        args += ["-H", "@" + str(HDR)]
    if body_path:
        args += ["-H", "Content-Type: application/json", "--data-binary", "@" + str(body_path)]
    args.append(url)
    if stream:
        args = ["-N"] + args
    rc, so, se = curl(args, timeout=timeout)
    parts = so.strip().split()
    code = parts[0] if parts and parts[0].isdigit() else "000"
    tt = parts[1] if len(parts) > 1 else "-"
    data = BODY.read_bytes() if BODY.exists() else b""
    BODY.unlink(missing_ok=True)
    return code, tt, data, (se or ("" if rc == 0 else "curl_rc=%d" % rc))


def dig_a(server):
    """A-record set for HOST as seen by one resolver; None if dig is unavailable."""
    try:
        cp = subprocess.run(["dig", "+short", "+time=3", "+tries=2", "@" + server, HOST, "A"],
                            capture_output=True, text=True, check=False, timeout=20)
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired:
        return set()
    return {ln.strip() for ln in cp.stdout.splitlines() if ln.strip() and not ln.startswith(";")}


def doh_a(name, url):
    rc, so, se = curl(["--resolve", "dns.alidns.com:443:223.5.5.5", "--resolve", "doh.pub:443:1.12.12.12",
                       "--resolve", "cloudflare-dns.com:443:1.1.1.1", "-H", "accept: application/dns-json", url], timeout=15)
    try:
        doc = json.loads(so)
        return {a.get("data") for a in doc.get("Answer", []) if a.get("type") in (1, "1")}
    except Exception:  # noqa: BLE001
        return set()


def main():
    items, info = [], []

    def add(name, ok, detail):
        items.append((name, ok, detail))
        print("  [%s] %-26s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)

    def note(name, detail):
        info.append((name, detail))
        print("  [INFO] %-26s %s" % (name, detail), flush=True)

    # 0. DNS as seen by public resolvers: classic resolvers (dig) + DoH (alidns / cloudflare / dnspod)
    classic = {r: dig_a(r) for r in RESOLVERS}
    classic_txt = " ".join("%s=%s" % (r, "ok" if v == {PUBLIC_IP} else (",".join(sorted(v)) if v else ("nodig" if v is None else "none")))
                           for r, v in classic.items())
    doh_res = {name: doh_a(name, url) for name, url in DOH}
    doh_txt = " ".join("%s=%s" % (name, "ok" if v == {PUBLIC_IP} else (",".join(sorted(v)) if v else "none")) for name, v in doh_res.items())
    dig_ok = all(v == {PUBLIC_IP} for v in classic.values() if v is not None) and any(v is not None for v in classic.values())
    doh_ok = any(v == {PUBLIC_IP} for v in doh_res.values())
    add("dns_public_resolvers", dig_ok, classic_txt)
    add("dns_public_doh", doh_ok, doh_txt)

    # hadoop6-local recursive cache: INFO only (lazy negative entry; not part of the public path)
    try:
        sys_a = sorted({ai[4][0] for ai in socket.getaddrinfo(HOST, 443, socket.AF_INET, socket.SOCK_STREAM)})
    except OSError:
        sys_a = []
    note("hadoop6_sysresolver", "A=%s (internal recursive pool caching is eventually consistent; not decisive)" % (",".join(sys_a) or "none_yet"))
    code, tt, data, err = request(BASE + "/v1/models", timeout=15, pin=False)
    note("hadoop6_plain_curl", "http=%s via system resolver (%s)" % (code, err or "no error"))

    dns_ok = dig_ok and doh_ok

    # 1. TLS chain + name verification through the public IP (SNI = HOST; verify_return_error makes a bad chain fatal)
    cp = subprocess.run("openssl s_client -connect %s:443 -servername %s -verify_return_error </dev/null 2>&1" % (PUBLIC_IP, HOST),
                        shell=True, capture_output=True, text=True, check=False, timeout=40)
    so = cp.stdout
    v_ok = "Verify return code: 0 (ok)" in so
    subj = next((ln.strip() for ln in so.splitlines() if ln.startswith("subject=")), "subject=?")
    issuer = next((ln.strip() for ln in so.splitlines() if ln.startswith("issuer=")), "")
    add("tls_verify", v_ok, "%s %s %s" % (subj[:60], issuer[:50], "verify=0" if v_ok else "VERIFY_FAIL"))

    # 2. Models API URL (anonymous, what OpenRouter polls)
    code, tt, data, err = request(BASE + "/v1/models")
    try:
        doc = json.loads(data.decode("utf-8"))
        ids = [m.get("id") for m in doc.get("data", [])]
        ctx = [m.get("max_model_len") for m in doc.get("data", [])]
    except Exception:  # noqa: BLE001
        ids, ctx = [], []
    add("models_public", code == "200" and ids == ["deepseek-v4.1-flash"], "http=%s t=%ss ids=%s ctx=%s%s" % (code, tt, ids, ctx, (" err=" + err) if err else ""))

    # 3. Internal / upstream-only endpoints stay dark
    for path in ("/get_server_info", "/metrics", "/server_info", "/health"):
        code, tt, data, err = request(BASE + path, timeout=15)
        add("blocked" + path.replace("/", "_"), code == "404", "http=%s" % code)

    # 4. Chat without key -> 401
    code, tt, data, err = request(BASE + "/v1/chat/completions", method="POST", body_path=HERE / "body1-chat.json", timeout=30)
    add("chat_no_key_401", code == "401" and b"authentication_error" in data, "http=%s %s" % (code, data[:80].decode("utf-8", "replace")))

    # 5. The two (and only two) model requests of this test
    if not KEY_FILE.is_file():
        add("key_file", False, "missing %s" % KEY_FILE)
    elif not dns_ok:
        add("chat_key_200", False, "skipped_dns_not_public")
        add("stream_key_200", False, "skipped_dns_not_public")
    else:
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        fd = os.open(HDR, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.write(fd, ("Authorization: Bearer %s\n" % key).encode())
        os.close(fd)
        try:
            code, tt, data, err = request(BASE + "/v1/chat/completions", method="POST", body_path=HERE / "body1-chat.json", auth=True, timeout=90)
            try:
                j = json.loads(data.decode("utf-8"))
                msg, usage = j["choices"][0]["message"]["content"], j.get("usage", {})
            except Exception:  # noqa: BLE001
                msg, usage = data[:120].decode("utf-8", "replace"), {}
            add("chat_key_200", code == "200" and msg.strip() == "4", "http=%s t=%ss content=%r completion_tokens=%s%s" % (code, tt, msg[:20], usage.get("completion_tokens"), (" err=" + err) if err else ""))
            code, tt, data, err = request(BASE + "/v1/chat/completions", method="POST", body_path=HERE / "body2-stream.json", auth=True, stream=True, timeout=90)
            text = data.decode("utf-8", "replace")
            add("stream_key_200", code == "200" and "data: [DONE]" in text and '"content":"4"' in text, "http=%s t=%ss bytes=%d done=%d" % (code, tt, len(data), text.count("data: [DONE]")))
        finally:
            HDR.unlink(missing_ok=True)

    # 6. Co-tenant canaries (the Caddy restart must not have hurt the other 202 site blocks)
    for url, ok_set in CANARY:
        code, tt, data, err = request(url, timeout=20, pin=False)
        add("canary_" + url.split("//")[1].split(".")[0], code.isdigit() and int(code) in ok_set, "http=%s" % code)

    failed = sum(1 for *_x, ok, _d in items if not ok)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print("OPENROUTER_PUBLIC_VERIFY ts=%s host=%s pinned_ip=%s verdict=%s items=%d failed=%d info=%d" % (
        stamp, HOST, PUBLIC_IP, "PASS" if failed == 0 else "FAIL", len(items), failed, len(info)))
    (HERE / ("public_verify.result-%s.json" % time.strftime("%Y%m%dT%H%M%S"))).write_text(json.dumps({
        "ts": stamp, "host": HOST, "pinned_ip": PUBLIC_IP, "verdict": "PASS" if failed == 0 else "FAIL",
        "items": [{"name": n, "ok": ok, "detail": d} for n, ok, d in items],
        "info": [{"name": n, "detail": d} for n, d in info]}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
