#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""api_latency_probe.py -- 950PR 售卖 API 的有界流式端到端延迟/吞吐探针。

只发极小有界请求（默认 3 次，每次 max_tokens=64），从客户端视角测量：
  · ttft_ms        请求发出 → 首个 content delta 到达
  · decode_ms_tok  相邻 content token 到达间隔均值 = (t_last - t_first) / (n_tokens - 1)
  · decode_tok_s   客户端流式接收的单路 decode 吞吐 = 1000 / decode_ms_tok
  · total_ms       请求发出 → SSE [DONE]/连接结束
  · e2e_tok_s      n_tokens / (total_ms - ttft_ms)（流式 decode 段端到端吞吐）

凭据只从 --key-file 读取（文件路径可在 0600 凭据目录），不进 argv/env/日志/结果 JSON。
结果 JSON 由 --out 落盘（默认落 3FS 证据目录）。判定行：
  API_LATENCY verdict=PASS|FAIL runs=N ttft_median_ms=.. decode_ms_tok_median=.. decode_tok_s_median=..

用法：
  python3 -B ascend/deploy/serving/api_latency_probe.py \
    --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
    --key-file /home/mch2/.passwd_openrouter_provider_key_950pr \
    --runs 3 --max-tokens 64 \
    --out /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/api-latency-n1opt.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import ssl
import statistics
import time
import urllib.error
import urllib.request


def stream_once(url: str, key: str, model: str, prompt: str, max_tokens: int, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions" if not url.rstrip("/").endswith("/chat/completions") else url,
        data=data,
        method="POST",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    ctx = ssl.create_default_context()
    t0 = time.perf_counter()
    ttft = None
    tok_times: list[float] = []
    done_seen = False
    usage_completion = None
    err = None
    status = None
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done_seen = True
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_completion = int(usage["completion_tokens"])
                for ch in obj.get("choices", []) or []:
                    delta = ch.get("delta") or {}
                    text = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    if text:
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = now - t0
                        tok_times.append(now)
                    elif reasoning and ttft is None:
                        ttft = time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        status = exc.code
        err = "HTTPError %d: %s" % (exc.code, exc.read()[:200].decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, exc)
    total = time.perf_counter() - t0
    n_events = len(tok_times)
    n_tok = usage_completion if usage_completion is not None else n_events
    decode_ms_tok = None
    decode_tok_s = None
    e2e_tok_s = None
    if n_tok >= 2 and n_events >= 2:
        span = tok_times[-1] - tok_times[0]
        if span > 0:
            decode_ms_tok = span * 1000.0 / (n_tok - 1)
            decode_tok_s = 1000.0 / decode_ms_tok
    if ttft is not None and total > ttft and n_tok > 0:
        e2e_tok_s = n_tok / (total - ttft)
    ok = err is None and status == 200 and ttft is not None and n_tok >= 2 and done_seen
    return {
        "ok": ok,
        "status": status,
        "error": err,
        "done_seen": done_seen,
        "n_tokens": n_tok,
        "n_delta_events": n_events,
        "ttft_ms": round(ttft * 1000.0, 2) if ttft is not None else None,
        "decode_ms_tok": round(decode_ms_tok, 3) if decode_ms_tok is not None else None,
        "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s is not None else None,
        "total_ms": round(total * 1000.0, 2),
        "e2e_tok_s": round(e2e_tok_s, 2) if e2e_tok_s is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="https://api.ai4everyone.top/ascend-950pr/v1")
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--prompt", default="用一句话介绍杭州。")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", default="/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/api-latency.json")
    args = ap.parse_args()

    key = pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
    if not key:
        print("API_LATENCY verdict=FAIL reason=empty_key_file")
        return 2
    samples = []
    for _ in range(args.runs):
        samples.append(stream_once(args.base_url, key, args.model, args.prompt, args.max_tokens, args.timeout))
    ok_all = all(s["ok"] for s in samples)
    def _med(field: str) -> float | None:
        xs = [s[field] for s in samples if s.get(field) is not None]
        return round(statistics.median(xs), 3) if xs else None
    result = {
        "schema": "ub950-api-latency/1",
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "runs": args.runs,
        "samples": samples,
        "median": {
            "ttft_ms": _med("ttft_ms"),
            "decode_ms_tok": _med("decode_ms_tok"),
            "decode_tok_s": _med("decode_tok_s"),
            "total_ms": _med("total_ms"),
            "e2e_tok_s": _med("e2e_tok_s"),
        },
        "verdict": "PASS" if ok_all else "FAIL",
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    m = result["median"]
    line = ("API_LATENCY verdict=%s runs=%d ok=%d ttft_median_ms=%s decode_ms_tok_median=%s "
            "decode_tok_s_median=%s e2e_tok_s_median=%s max_tokens=%d out=%s ts=%s" % (
                result["verdict"], args.runs, sum(1 for s in samples if s["ok"]),
                m["ttft_ms"], m["decode_ms_tok"], m["decode_tok_s"], m["e2e_tok_s"],
                args.max_tokens, args.out, result["ts"]))
    print(line)
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
