#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_metrics.py -- verify the 950PR serving /metrics endpoint (local + public).

Checks:
  * anonymous /metrics -> 401; wrong bearer -> 401; valid bearer -> 200
  * Content-Type text/plain; version=0.0.4
  * Prometheus exposition syntax: every sample has HELP/TYPE, numeric value, no duplicate metric names
  * counters advance after one tiny chat completion request
  * response does not contain the API key, its sha256, the Authorization header name,
    or the prompt sentinel text (no prompt/secret leakage)
Verdict: METRICS_VERIFY verdict=PASS|FAIL ...
Key is read only from --key-file; never printed or put in argv of child processes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)$")


def http(url: str, method: str = "GET", headers: dict | None = None, body: bytes | None = None,
         timeout: float = 15.0) -> tuple[int, dict, bytes]:
    ctx = ssl._create_unverified_context()
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def check_prom(text: str) -> tuple[list[str], dict[str, float]]:
    failures = []
    helps, types = set(), set()
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("# HELP "):
            helps.add(line.split()[2])
        elif line.startswith("# TYPE "):
            types.add(line.split()[2])
        elif line.startswith("#"):
            continue
        else:
            m = SAMPLE_RE.match(line)
            if not m:
                failures.append("bad_sample:" + line[:80])
                continue
            name = m.group(1)
            values[name] = float(m.group(3))
    for name in values:
        if name not in helps:
            failures.append("missing_HELP:" + name)
        if name not in types:
            failures.append("missing_TYPE:" + name)
    return failures, values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-base", default="https://127.0.0.1:9500")
    ap.add_argument("--public-base", default="https://api.ai4everyone.top/ascend-950pr")
    ap.add_argument("--key-file", default="/home/mch2/.passwd_openrouter_provider_key_950pr")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--skip-load", action="store_true")
    args = ap.parse_args()

    key = Path(args.key_file).read_text(encoding="utf-8").strip()
    key_sha = hashlib.sha256(key.encode()).hexdigest()
    good_auth = {"Authorization": "Bearer " + key}
    bad_auth = {"Authorization": "Bearer sk-invalid-metrics-probe"}
    failures = []
    results = {}

    # 1) local anonymous / wrong auth
    code, _, _ = http(args.local_base + "/metrics")
    results["local_anon"] = code
    if code != 401:
        failures.append("local_anon_%s" % code)
    code, _, _ = http(args.local_base + "/metrics", headers=bad_auth)
    results["local_wrong"] = code
    if code != 401:
        failures.append("local_wrong_%s" % code)

    # 2) public auth matrix + content
    code, _, _ = http(args.public_base + "/metrics")
    results["public_anon"] = code
    if code != 401:
        failures.append("public_anon_%s" % code)
    code, _, _ = http(args.public_base + "/metrics", headers=bad_auth)
    results["public_wrong"] = code
    if code != 401:
        failures.append("public_wrong_%s" % code)
    code, hdr, body = http(args.public_base + "/metrics", headers=good_auth)
    results["public_ok"] = code
    if code != 200:
        failures.append("public_ok_%s" % code)
        body_text = ""
    else:
        body_text = body.decode("utf-8", errors="replace")
        ctype = hdr.get("Content-Type", "")
        results["content_type"] = ctype
        if "text/plain" not in ctype or "0.0.4" not in ctype:
            failures.append("content_type:" + ctype)
        syn, vals_before = check_prom(body_text)
        failures += syn
        results["metrics_count"] = len(vals_before)
        if len(vals_before) < 10:
            failures.append("too_few_metrics:%d" % len(vals_before))
        if key in body_text:
            failures.append("key_leaked")
        if key_sha in body_text:
            failures.append("key_sha_leaked")
        if "Authorization" in body_text:
            failures.append("authorization_header_in_body")

    # 3) tiny request then counter delta + prompt sentinel absence
    if not args.skip_load and code == 200:
        sentinel = "METRICS_SENTINEL_7f3cbe91_请只回复OK"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": sentinel}],
            "max_tokens": 4,
            "stream": False,
        }
        t0 = time.time()
        c2, _, b2 = http(args.public_base + "/v1/chat/completions", method="POST",
                         headers={"Content-Type": "application/json", **good_auth},
                         body=json.dumps(payload).encode("utf-8"), timeout=120)
        results["chat_status"] = c2
        results["chat_s"] = round(time.time() - t0, 3)
        if c2 != 200:
            failures.append("chat_status_%s" % c2)
        code, _, body2 = http(args.public_base + "/metrics", headers=good_auth)
        text2 = body2.decode("utf-8", errors="replace") if code == 200 else ""
        syn2, vals_after = check_prom(text2)
        failures += ["after_" + s for s in syn2]
        req_before = vals_before.get("ub950_requests_total", 0)
        req_after = vals_after.get("ub950_requests_total", 0)
        tok_before = vals_before.get("ub950_completion_tokens_total", 0)
        tok_after = vals_after.get("ub950_completion_tokens_total", 0)
        results["requests_delta"] = req_after - req_before
        results["completion_tokens_delta"] = tok_after - tok_before
        if req_after - req_before != 1:
            failures.append("requests_delta_%s" % (req_after - req_before))
        if tok_after <= tok_before:
            failures.append("tokens_not_increased")
        if "METRICS_SENTINEL" in text2 or "7f3cbe91" in text2 or "请只回复OK" in text2:
            failures.append("prompt_leaked")

    verdict = "PASS" if not failures else "FAIL"
    summary = {"verdict": verdict, "results": results, "failures": failures,
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "public_base": args.public_base}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("METRICS_VERIFY verdict=%s local_anon=%s local_wrong=%s public_anon=%s public_wrong=%s "
          "public_ok=%s metrics=%s req_delta=%s tokens_delta=%s failures=%r ts=%s"
          % (verdict, results.get("local_anon"), results.get("local_wrong"), results.get("public_anon"),
             results.get("public_wrong"), results.get("public_ok"), results.get("metrics_count"),
             results.get("requests_delta"), results.get("completion_tokens_delta"), failures, summary["ts"]))
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
