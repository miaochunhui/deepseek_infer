#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""provider_verify.py -- 以 OpenRouter 供应商视角验证 ub950 OpenAI 兼容入口（极小请求、严格有界）。

凭据纪律：API key 只从 --key-file 读取后放进请求头，不进 argv、不进日志、不进结果 JSON。
判定口径：模型请求全部是极小有界请求（默认 --mode smoke 共 3 个：非流式 / 流式 / 工具调用；--mode full 再加
多轮工具回填、thinking 模式与 1 轮并发闸探测）；不做压测、不做长输出。
判定行：UB950_PROVIDER_VERIFY verdict=PASS|FAIL items=N failed=K ok=M model_requests=R max_tokens_sum=S dur_s=T
"""
from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import re
import ssl
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

MODEL = "deepseek-v4.1-flash"
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市指定日期的天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名，例如 杭州"},
                "days": {"type": "integer", "description": "查询未来几天的天气，1 到 7"},
            },
            "required": ["city", "days"],
        },
    },
}


class Http:
    def __init__(self, base_url: str, timeout: float):
        self.base = base_url.rstrip("/")
        u = urlsplit(self.base)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise SystemExit("bad --base-url: %r" % base_url)
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port
        self.prefix = u.path.rstrip("/")
        self.timeout = timeout
        self.ctx = ssl.create_default_context() if u.scheme == "https" else None

    def conn(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port or 443, timeout=self.timeout, context=self.ctx)
        return http.client.HTTPConnection(self.host, self.port or 80, timeout=self.timeout)

    def root_path(self, path: str) -> str:
        root = self.prefix[:-3] if self.prefix.endswith("/v1") else self.prefix
        return root + path

    def request(self, method: str, path: str, headers: dict[str, str] | None = None, body: bytes | None = None,
                timeout: float | None = None) -> tuple[int, dict[str, str], bytes, float]:
        c = self.conn()
        if timeout is not None:
            c.timeout = timeout
        t0 = time.time()
        try:
            c.request(method, self.root_path(path), body=body, headers=headers or {})
            r = c.getresponse()
            data = r.read()
            hdrs = {k.lower(): v for k, v in r.getheaders()}
            return r.status, hdrs, data, time.time() - t0
        finally:
            c.close()


def parse_sse(resp: http.client.HTTPResponse, t0: float) -> list[tuple[float, str]]:
    """读 SSE 流，返回 [(到达时刻, data 负载字符串)]，直到 [DONE] 或连接结束。"""
    out: list[tuple[float, str]] = []
    while True:
        line = resp.readline()
        if not line:
            break
        text = line.decode("utf-8", "replace").rstrip("\r\n")
        if not text.startswith("data:"):
            continue
        payload = text[5:].strip()
        out.append((time.time() - t0, payload))
        if payload == "[DONE]":
            break
    return out


def stream_chat(http_: Http, key: str, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    """发一次流式 chat 请求并解析 OpenAI SSE 分片。"""
    c = http_.conn()
    c.timeout = timeout
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    try:
        c.request("POST", http_.root_path("/v1/chat/completions"), body=raw,
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "text/event-stream"})
        r = c.getresponse()
        hdrs = {k.lower(): v for k, v in r.getheaders()}
        if r.status != 200:
            return {"status": r.status, "json": json.loads(r.read().decode("utf-8", "replace")), "dur_s": time.time() - t0}
        events = parse_sse(r, t0)
        dur = time.time() - t0
    finally:
        c.close()
    chunks: list[dict[str, Any]] = []
    done = False
    for _t, payload in events:
        if payload == "[DONE]":
            done = True
            continue
        chunks.append(json.loads(payload))
    role = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason = None
    usage = None
    ttft = None
    content_times: list[float] = []
    for t_rel, ch in zip([t for t, p in events if p != "[DONE]"], chunks):
        if ch.get("usage"):
            usage = ch["usage"]
        for choice in ch.get("choices") or []:
            d = choice.get("delta") or {}
            if d.get("role"):
                role = d["role"]
            if d.get("reasoning_content"):
                reasoning_parts.append(d["reasoning_content"])
                if ttft is None:
                    ttft = t_rel
            if d.get("content"):
                content_parts.append(d["content"])
                content_times.append(t_rel)
                if ttft is None:
                    ttft = t_rel
            for tc in d.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tool_calls.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
                if ttft is None:
                    ttft = t_rel
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
    return {
        "status": 200, "headers": {"content_type": hdrs.get("content-type"), "transfer_encoding": hdrs.get("transfer-encoding")},
        "done": done, "chunks": len(chunks), "role": role, "content": "".join(content_parts), "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)], "finish_reason": finish_reason, "usage": usage,
        "ttft_ms": int(ttft * 1000) if ttft is not None else None,
        "content_span_ms": int((content_times[-1] - content_times[0]) * 1000) if len(content_times) >= 2 else None,
        "content_chunks": len(content_times), "dur_ms": int(dur * 1000),
    }


def chat_body(content: Any, max_tokens: int, **extra: Any) -> dict[str, Any]:
    b: dict[str, Any] = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}
    b.update(extra)
    return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base URL，例如 https://api.ai4everyone.top/ascend-950pr/v1")
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--mode", choices=("limits", "smoke", "full"), default="smoke",
                    help="limits=仅匿名/鉴权/并发闸（6 个 8-token 并发请求）；smoke/full=再加极小模型请求")
    ap.add_argument("--out", required=True, help="结果 JSON 输出路径")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--timeout", type=float, default=240.0, help="单请求总超时（秒）")
    args = ap.parse_args()

    key = pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit("empty --key-file")
    wrong_key = "sk-invalid-" + "0" * 32
    http_ = Http(args.base_url, args.timeout)
    items: list[dict[str, Any]] = []
    model_requests = 0
    max_tokens_sum = 0
    t_start = time.time()

    def add(name: str, ok: bool, **detail: Any) -> bool:
        items.append({"name": name, "ok": bool(ok), **detail})
        print("ITEM %-22s %s %s" % (name, "PASS" if ok else "FAIL", json.dumps(detail, ensure_ascii=False)[:320]), flush=True)
        return ok

    def post_chat(body: dict[str, Any], k: str | None, timeout: float | None = None) -> tuple[int, Any, float]:
        headers = {"Content-Type": "application/json"}
        if k is not None:
            headers["Authorization"] = "Bearer " + k
        st, _h, data, dur = http_.request("POST", "/v1/chat/completions", headers, json.dumps(body, ensure_ascii=False).encode("utf-8"), timeout)
        try:
            return st, json.loads(data.decode("utf-8", "replace")), dur
        except Exception:
            return st, {"_raw": data.decode("utf-8", "replace")[:400]}, dur

    # 1) 匿名探针（不占 GPU）
    try:
        st, hdrs, data, dur = http_.request("GET", "/healthz")
        j = json.loads(data.decode("utf-8", "replace"))
        add("healthz_anon", st == 200 and j.get("ok") is True and j.get("engine") == "ready",
            status=st, engine=j.get("engine"), version=j.get("version"), busy=j.get("busy"), dur_ms=int(dur * 1000))
    except Exception as e:
        add("healthz_anon", False, error=type(e).__name__ + ": " + str(e)[:120])

    try:
        st, hdrs, data, dur = http_.request("GET", "/v1/models")
        j = json.loads(data.decode("utf-8", "replace"))
        ids = [m.get("id") for m in j.get("data", [])]
        add("models_anon", st == 200 and args.model in ids, status=st, ids=ids, object=j.get("object"))
    except Exception as e:
        add("models_anon", False, error=type(e).__name__ + ": " + str(e)[:120])

    # 2) 鉴权与校验（不占 GPU）
    try:
        st, j, dur = post_chat(chat_body("你好", 8), None)
        add("auth_missing_401", st == 401 and (j.get("error") or {}).get("code") == "invalid_api_key", status=st, code=(j.get("error") or {}).get("code"))
        st, j, dur = post_chat(chat_body("你好", 8), wrong_key)
        add("auth_wrong_401", st == 401, status=st, code=(j.get("error") or {}).get("code"))
        st, j, dur = post_chat({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, key)
        add("bad_model_404", st == 404 and (j.get("error") or {}).get("code") == "model_not_found", status=st, code=(j.get("error") or {}).get("code"))
        st, j, dur = post_chat(chat_body("你好", 8, stop=["\n\n"]), key)
        add("bad_param_400", st == 400 and (j.get("error") or {}).get("code") == "unsupported_parameter", status=st, code=(j.get("error") or {}).get("code"))
    except Exception as e:
        add("auth_and_validation", False, error=type(e).__name__ + ": " + str(e)[:120])

    try:
        st, _h, data, dur = http_.request("GET", "/v1/unknown")
        add("unknown_path_404", st == 404, status=st)
    except Exception as e:
        add("unknown_path_404", False, error=type(e).__name__ + ": " + str(e)[:120])

    def run_concurrency_probe() -> None:
        """同时发 6 个 8-token 极小请求：期望 4 个 200（1 路执行 + 3 路排队，逐个跑完）、2 个 429 concurrency_cap。"""
        nonlocal model_requests, max_tokens_sum
        try:
            results: list[tuple[int, Any, float]] = []
            errors: list[str] = []
            lock = threading.Lock()

            def one(i: int) -> None:
                try:
                    r = post_chat(chat_body("只回复数字 %d" % i, 8, temperature=0.0), key, args.timeout)
                    with lock:
                        results.append(r)
                except Exception as e:  # 连接被重置等：记为异常，避免线程静默死掉
                    with lock:
                        errors.append(type(e).__name__ + ": " + str(e)[:80])

            threads = [threading.Thread(target=one, args=(i,)) for i in range(6)]
            t0 = time.time()
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            dur = time.time() - t0
            model_requests += sum(1 for r in results if r[0] == 200)
            max_tokens_sum += sum(8 for r in results if r[0] == 200)
            codes = sorted(r[0] for r in results)
            n429_conc = sum(1 for r in results if r[0] == 429 and (r[1].get("error") or {}).get("code") == "concurrency_cap")
            ok = codes.count(200) == 4 and n429_conc == 2 and not errors
            add("concurrency_cap", ok, codes=codes, concurrency_429=n429_conc, errors=errors, dur_ms=int(dur * 1000))
        except Exception as e:
            add("concurrency_cap", False, error=type(e).__name__ + ": " + str(e)[:160])

    if args.mode == "limits":
        run_concurrency_probe()
        failed = [it["name"] for it in items if not it["ok"]]
        verdict = "PASS" if not failed else "FAIL"
        line = "UB950_PROVIDER_VERIFY verdict=%s mode=%s base=%s items=%d ok=%d failed=%d failed_items=%s model_requests=%d max_tokens_sum=%d dur_s=%.1f ts=%s" % (
            verdict, args.mode, args.base_url, len(items), len(items) - len(failed), len(failed), ",".join(failed) or "-",
            model_requests, max_tokens_sum, time.time() - t_start, time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        out = {"verdict": verdict, "line": line, "base_url": args.base_url, "mode": args.mode, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "model_requests": model_requests, "max_tokens_sum": max_tokens_sum, "items": items}
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(line, flush=True)
        return 0 if verdict == "PASS" else 1

    # 3) 非流式 chat（约 24 token）
    try:
        body = chat_body("你好，请用一句话介绍杭州。", 24, temperature=0.7)
        st, j, dur = post_chat(body, key)
        model_requests += 1
        max_tokens_sum += 24
        if st == 200:
            ch0 = (j.get("choices") or [{}])[0]
            msg = ch0.get("message") or {}
            usage = j.get("usage") or {}
            ok = (bool(msg.get("content")) and ch0.get("finish_reason") in ("stop", "length")
                  and usage.get("completion_tokens", 0) > 0 and usage.get("prompt_tokens", 0) > 0
                  and usage.get("total_tokens") == usage.get("completion_tokens", 0) + usage.get("prompt_tokens", 0))
            add("chat_nonstream", ok, status=st, content=str(msg.get("content"))[:120], finish_reason=ch0.get("finish_reason"),
                usage=usage, id_prefix=str(j.get("id", ""))[:13], dur_ms=int(dur * 1000))
        else:
            add("chat_nonstream", False, status=st, body=str(j)[:240], dur_ms=int(dur * 1000))
    except Exception as e:
        add("chat_nonstream", False, error=type(e).__name__ + ": " + str(e)[:160])

    # 4) 流式 chat（约 24 token，include_usage）
    try:
        res = stream_chat(http_, key, chat_body("你好，请用一句话介绍杭州。", 24, temperature=0.7, stream=True,
                                                 stream_options={"include_usage": True}), args.timeout)
        model_requests += 1
        max_tokens_sum += 24
        usage = res.get("usage") or {}
        ok = (res.get("status") == 200 and res.get("done") and res.get("role") == "assistant" and len(res.get("content") or "") > 0
              and res.get("content_chunks", 0) >= 2 and res.get("finish_reason") in ("stop", "length")
              and usage.get("completion_tokens", 0) > 0)
        add("chat_stream", ok, status=res.get("status"), content=str(res.get("content"))[:120], chunks=res.get("chunks"),
            content_chunks=res.get("content_chunks"), finish_reason=res.get("finish_reason"), usage=usage,
            ttft_ms=res.get("ttft_ms"), dur_ms=res.get("dur_ms"),
            ctype=(res.get("headers") or {}).get("content_type"), te=(res.get("headers") or {}).get("transfer_encoding"))
    except Exception as e:
        add("chat_stream", False, error=type(e).__name__ + ": " + str(e)[:160])

    # 5) 工具调用（非流式，约 96 token 上限）
    try:
        body = chat_body("请帮我查询杭州未来 2 天的天气。", 96, tools=[WEATHER_TOOL], tool_choice="auto", temperature=0.3)
        st, j, dur = post_chat(body, key)
        model_requests += 1
        max_tokens_sum += 96
        ch0 = (j.get("choices") or [{}])[0] if isinstance(j, dict) else {}
        msg = ch0.get("message") or {}
        tcs = msg.get("tool_calls") or []
        args_ok = False
        parsed_args: Any = None
        if tcs:
            try:
                parsed_args = json.loads(tcs[0]["function"]["arguments"])
                args_ok = isinstance(parsed_args, dict) and "city" in parsed_args
            except Exception:
                args_ok = False
        ok = st == 200 and len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather" and args_ok
        add("tool_call_nonstream", ok, status=st, finish_reason=ch0.get("finish_reason"),
            tool=tcs[0]["function"] if tcs else None, args_parsed=parsed_args, content=str(msg.get("content"))[:80],
            usage=j.get("usage") if isinstance(j, dict) else None, dur_ms=int(dur * 1000))
    except Exception as e:
        add("tool_call_nonstream", False, error=type(e).__name__ + ": " + str(e)[:160])

    if args.mode == "full":
        # 6) 流式工具调用（同上限）
        try:
            res = stream_chat(http_, key, chat_body("请帮我查询杭州未来 2 天的天气。", 96, tools=[WEATHER_TOOL], tool_choice="auto",
                                                     temperature=0.3, stream=True, stream_options={"include_usage": True}), args.timeout)
            model_requests += 1
            max_tokens_sum += 96
            tcs = res.get("tool_calls") or []
            args_ok = False
            if tcs:
                try:
                    parsed = json.loads(tcs[0]["function"]["arguments"])
                    args_ok = isinstance(parsed, dict) and "city" in parsed
                except Exception:
                    args_ok = False
            ok = (res.get("status") == 200 and res.get("done") and len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather"
                  and args_ok and res.get("finish_reason") == "tool_calls")
            add("tool_call_stream", ok, status=res.get("status"), finish_reason=res.get("finish_reason"),
                tool=tcs[0]["function"] if tcs else None, chunks=res.get("chunks"), usage=res.get("usage"), ttft_ms=res.get("ttft_ms"),
                dur_ms=res.get("dur_ms"))
        except Exception as e:
            add("tool_call_stream", False, error=type(e).__name__ + ": " + str(e)[:160])

        # 7) 多轮工具回填（assistant.tool_calls + tool 结果 → 最终自然语言回答）
        try:
            body = {
                "model": args.model, "max_tokens": 64, "temperature": 0.3, "tools": [WEATHER_TOOL],
                "messages": [
                    {"role": "user", "content": "请帮我查询杭州未来 2 天的天气。"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_demo_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{\"city\": \"杭州\", \"days\": 2}"}}]},
                    {"role": "tool", "tool_call_id": "call_demo_1", "content": "{\"forecast\": [{\"day\": \"明天\", \"weather\": \"晴\", \"temp_c\": 12}, {\"day\": \"后天\", \"weather\": \"小雨\", \"temp_c\": 9}]}"},
                ],
            }
            st, j, dur = post_chat(body, key)
            model_requests += 1
            max_tokens_sum += 64
            ch0 = (j.get("choices") or [{}])[0] if isinstance(j, dict) else {}
            msg = ch0.get("message") or {}
            text = str(msg.get("content") or "")
            ok = st == 200 and len(text) > 0 and ("晴" in text or "雨" in text or "12" in text or "9" in text)
            add("tool_multiturn", ok, status=st, content=text[:160], finish_reason=ch0.get("finish_reason"),
                usage=j.get("usage") if isinstance(j, dict) else None, dur_ms=int(dur * 1000))
        except Exception as e:
            add("tool_multiturn", False, error=type(e).__name__ + ": " + str(e)[:160])

        # 8) thinking 模式（reasoning.effort=low；推理+答案共约 100 token，上限放到 160 以免答案被截断）
        try:
            body = chat_body("一个笼子里有鸡和兔共 8 只，脚共 22 只。鸡和兔各有几只？只给答案。", 160,
                             reasoning={"effort": "low", "exclude": False}, temperature=0.6)
            st, j, dur = post_chat(body, key)
            model_requests += 1
            max_tokens_sum += 160
            ch0 = (j.get("choices") or [{}])[0] if isinstance(j, dict) else {}
            msg = ch0.get("message") or {}
            text = str(msg.get("content") or "")
            rc = str(msg.get("reasoning_content") or "")
            ok = st == 200 and len(rc) > 0 and ("5" in text and "3" in text)
            add("reasoning_thinking", ok, status=st, content=text[:120], reasoning_head=rc[:80], reasoning_len=len(rc),
                finish_reason=ch0.get("finish_reason"), usage=j.get("usage") if isinstance(j, dict) else None, dur_ms=int(dur * 1000))
        except Exception as e:
            add("reasoning_thinking", False, error=type(e).__name__ + ": " + str(e)[:160])

        # 9) 并发闸（同 --mode limits）
        run_concurrency_probe()

    failed = [it["name"] for it in items if not it["ok"]]
    verdict = "PASS" if not failed else "FAIL"
    line = "UB950_PROVIDER_VERIFY verdict=%s mode=%s base=%s items=%d ok=%d failed=%d failed_items=%s model_requests=%d max_tokens_sum=%d dur_s=%.1f ts=%s" % (
        verdict, args.mode, args.base_url, len(items), len(items) - len(failed), len(failed), ",".join(failed) or "-",
        model_requests, max_tokens_sum, time.time() - t_start, time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    out = {"verdict": verdict, "line": line, "base_url": args.base_url, "mode": args.mode, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "model_requests": model_requests, "max_tokens_sum": max_tokens_sum, "items": items}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(line, flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
