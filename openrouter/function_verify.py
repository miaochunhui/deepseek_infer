#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""function_verify.py -- functional verification of tool calling + JSON constrained decoding through the public gateway.

Why: the service has `--tool-call-parser auto` / `--reasoning-parser auto` and grammar backend xgrammar live, but
until now no request with `tools` / `response_format` had ever been sent (declared config != end-to-end behaviour).
OpenRouter needs to know whether the provider supports tools / structured outputs; declaring without evidence is
not allowed, so this script produces the evidence. It is a FUNCTIONAL check, not a benchmark: no timing or
throughput number is published; the only outputs are pass/fail per case, response shapes and token counts.

Matrix (6 model requests, each clamped to a small max_tokens; sent through https://api.ai4everyone.top, i.e. the
same public path OpenRouter will use, so gateway pass-through of tools / response_format / SSE tool deltas is
exercised too):
  T1 non-stream tool call        tool_choice=auto      -> structured tool_calls, finish_reason=tool_calls
  T2 stream tool call            same question         -> deltas assemble to the same call, [DONE] present
  T3 tool result follow-up       2nd turn role=tool    -> final answer, no further tool_calls
  T4 forced tool_choice (object) unrelated question    -> exactly the forced function is called
  J1 non-stream json_schema      strict small object   -> content parses and validates against the schema
  J2 stream json_schema          same question         -> assembled content validates, [DONE] present

Power discipline: requests are strictly sequential (the gateway allows 1 in flight) and paced by a local mirror of
the gateway's duty-cycle rule (busy time inside any trailing 300 s window must stay below 20%): before each request
the script waits until the sliding-window fraction would admit it, so the gateway never has to answer 429.

Usage:
  python3 -B openrouter/function_verify.py --selftest [--evidence-dir DIR]     # offline, no network
  python3 -B openrouter/function_verify.py --evidence-dir /hf3fs-jd/data/tmp/deepseek-infer-20261209/openrouter
Verdict line: OPENROUTER_FUNCTION_VERIFY ts=<iso> host=<host> verdict=PASS|FAIL items=6 failed=<n> model_requests=<n> duty_waits=<n>
The bearer key is read from a 0600 file into a transient 0600 curl header file that is deleted on exit; never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

DEFAULT_HOST = "api.ai4everyone.top"
DEFAULT_IP = "43.135.70.136"                      # same pin as public_verify.py: skips only the local recursive cache
KEY_FILE = pathlib.Path(os.environ.get("OPENROUTER_KEY_FILE", "/home/mch2/.passwd_openrouter_provider_key"))
WINDOW = float(os.environ.get("GW_DUTY_WINDOW_SECONDS", "300"))
DUTY_MAX = float(os.environ.get("GW_DUTY_CYCLE_MAX", "0.2"))

TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string", "description": "City name, e.g. Beijing"},
                                  "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}]
WEATHER_SCHEMA = {"type": "object",
                  "properties": {"city": {"type": "string"},
                                 "condition": {"type": "string", "enum": ["sunny", "cloudy", "rain", "snow"]},
                                 "temp_c": {"type": "integer", "minimum": -60, "maximum": 60}},
                  "required": ["city", "condition", "temp_c"], "additionalProperties": False}
Q_TOOL = "What's the weather in Beijing right now? Use the provided tool."
Q_FORCE = "Hello! Tell me how you are doing today."
Q_JSON = ("Give a one-line weather report for Beijing as JSON that follows the schema. "
          "Facts to use: Beijing, sunny, -2 degrees Celsius.")


def body_tool(stream: bool, tool_choice: object = "auto", model: str = "deepseek-v4.1-flash") -> dict:
    return {"model": model, "messages": [{"role": "user", "content": Q_TOOL}], "tools": TOOLS,
            "tool_choice": tool_choice, "temperature": 0, "max_tokens": 160, "stream": stream}


def body_force() -> dict:
    return {"model": "deepseek/deepseek-v4.1-flash", "messages": [{"role": "user", "content": Q_FORCE}], "tools": TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "temperature": 0, "max_tokens": 160, "stream": False}


def body_json(stream: bool) -> dict:
    return {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": Q_JSON}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "weather_report", "strict": True, "schema": WEATHER_SCHEMA}},
            "temperature": 0, "max_tokens": 96, "stream": stream}


# ----------------------------------------------------------------------------- evaluators (pure)
def _tool_calls_of_message(msg: dict) -> list:
    return [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]


def _args_ok(tc: dict, want_city: str | None = "beijing") -> tuple[bool, str]:
    fn = tc.get("function") or {}
    if fn.get("name") != "get_weather":
        return False, "name=%r" % fn.get("name")
    try:
        args = json.loads(fn.get("arguments") or "")
    except Exception:  # noqa: BLE001
        return False, "arguments_not_json=%r" % (fn.get("arguments") or "")[:60]
    if not isinstance(args, dict) or "city" not in args:
        return False, "args_missing_city=%s" % json.dumps(args, ensure_ascii=False)[:60]
    if want_city and want_city not in str(args["city"]).lower():
        return False, "city=%r" % args.get("city")
    return True, "args=%s" % json.dumps(args, ensure_ascii=False)[:70]


def eval_tool_nonstream(resp: dict, expect_forced: bool = False) -> tuple[bool, str]:
    try:
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
    except Exception:  # noqa: BLE001
        return False, "no_choices: %s" % json.dumps(resp, ensure_ascii=False)[:80]
    calls = _tool_calls_of_message(msg)
    if not calls:
        return False, "no_tool_calls (finish=%s content=%r)" % (choice.get("finish_reason"), str(msg.get("content"))[:40])
    ok, detail = _args_ok(calls[0], want_city=None if expect_forced else "beijing")
    finish = choice.get("finish_reason")
    if not ok:
        return False, detail
    if finish != "tool_calls":
        return False, "finish_reason=%r (tool_calls present) %s" % (finish, detail)
    return True, "n_calls=%d finish=tool_calls %s" % (len(calls), detail)


def assemble_sse(text: str) -> dict:
    out = {"content": "", "reasoning": "", "tool_calls": {}, "finish": None, "usage": None, "done": False,
           "chunks": 0, "bad_lines": 0}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            out["done"] = True
            continue
        try:
            j = json.loads(data)
        except Exception:  # noqa: BLE001
            out["bad_lines"] += 1
            continue
        out["chunks"] += 1
        if j.get("usage"):
            out["usage"] = j["usage"]
        for ch in j.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                out["content"] += d["content"]
            if d.get("reasoning_content"):
                out["reasoning"] += d["reasoning_content"]
            for tc in d.get("tool_calls") or []:
                slot = out["tool_calls"].setdefault(int(tc.get("index", 0)), {"name": "", "arguments": "", "id": ""})
                fn = tc.get("function") or {}
                if tc.get("id"):
                    slot["id"] = tc["id"]
                nm = fn.get("name")
                if nm and not slot["name"].endswith(nm):
                    slot["name"] += nm
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
            if ch.get("finish_reason"):
                out["finish"] = ch["finish_reason"]
    return out


def eval_tool_stream(text: str) -> tuple[bool, str]:
    a = assemble_sse(text)
    if not a["done"]:
        return False, "no_[DONE] chunks=%d" % a["chunks"]
    if not a["tool_calls"]:
        return False, "no_tool_call_deltas (finish=%s)" % a["finish"]
    tc = a["tool_calls"][sorted(a["tool_calls"])[0]]
    # assembled stream deltas are flat ({name, arguments, id}); _args_ok() judges the non-stream nested shape
    ok, detail = _args_ok({"function": {"name": tc["name"], "arguments": tc["arguments"]}})
    if not ok:
        return False, detail
    if a["finish"] != "tool_calls":
        return False, "finish_reason=%r chunks=%d" % (a["finish"], a["chunks"])
    return True, "chunks=%d assembled_name=%s %s" % (a["chunks"], tc["name"], detail)


def eval_followup(resp: dict) -> tuple[bool, str]:
    try:
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
    except Exception:  # noqa: BLE001
        return False, "no_choices: %s" % json.dumps(resp, ensure_ascii=False)[:80]
    if _tool_calls_of_message(msg):
        return False, "still_tool_calling (finish=%s)" % choice.get("finish_reason")
    content = str(msg.get("content") or "")
    low = content.lower()
    if not content.strip():
        return False, "empty_content (finish=%s)" % choice.get("finish_reason")
    if not ("-2" in content or "snow" in low or "雪" in content or "below freezing" in low or "freezing" in low or "零下" in content or "零下二" in content):
        return False, "answer_does_not_use_tool_result: %r" % content[:80]
    return True, "finish=%s content=%r" % (choice.get("finish_reason"), content[:70])


def check_weather_schema(obj: object) -> str | None:
    if not isinstance(obj, dict):
        return "not_object"
    extra = set(obj) - set(WEATHER_SCHEMA["required"])
    if extra:
        return "extra_keys:" + ",".join(sorted(extra))
    for k in WEATHER_SCHEMA["required"]:
        if k not in obj:
            return "missing:" + k
    if not isinstance(obj["city"], str) or not obj["city"].strip():
        return "city_not_string"
    if obj["condition"] not in WEATHER_SCHEMA["properties"]["condition"]["enum"]:
        return "condition_not_in_enum:%r" % (obj["condition"],)
    t = obj["temp_c"]
    if isinstance(t, bool) or not isinstance(t, int) or not (-60 <= t <= 60):
        return "temp_c_not_int_in_range:%r" % (t,)
    return None


def eval_json_nonstream(resp: dict) -> tuple[bool, str]:
    try:
        choice = resp["choices"][0]
        content = str((choice.get("message") or {}).get("content") or "")
    except Exception:  # noqa: BLE001
        return False, "no_choices: %s" % json.dumps(resp, ensure_ascii=False)[:80]
    try:
        obj = json.loads(content)
    except Exception:  # noqa: BLE001
        return False, "content_not_json: %r" % content[:80]
    err = check_weather_schema(obj)
    if err:
        return False, "%s obj=%s" % (err, json.dumps(obj, ensure_ascii=False)[:80])
    return True, "finish=%s obj=%s" % (choice.get("finish_reason"), json.dumps(obj, ensure_ascii=False)[:90])


def eval_json_stream(text: str) -> tuple[bool, str]:
    a = assemble_sse(text)
    if not a["done"]:
        return False, "no_[DONE] chunks=%d" % a["chunks"]
    try:
        obj = json.loads(a["content"])
    except Exception:  # noqa: BLE001
        return False, "assembled_content_not_json: %r" % a["content"][:80]
    err = check_weather_schema(obj)
    if err:
        return False, "%s obj=%s" % (err, json.dumps(obj, ensure_ascii=False)[:80])
    return True, "chunks=%d finish=%s obj=%s" % (a["chunks"], a["finish"], json.dumps(obj, ensure_ascii=False)[:90])


# ----------------------------------------------------------------------------- selftest (offline)
def selftest() -> int:
    good_call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Beijing\",\"unit\":\"celsius\"}"}}
    ok_resp = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [good_call]}, "finish_reason": "tool_calls"}]}
    sse_ok = "\n".join([
        'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"city\\":\\"Bei"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"jing\\"}"}}]},"finish_reason":"tool_calls"}]}',
        "data: [DONE]", ""])
    sse_json_ok = "\n".join([
        'data: {"choices":[{"delta":{"reasoning_content":"r"}}]}',
        'data: {"choices":[{"delta":{"content":"{\\"city\\": \\"Beijing\\", \\"condition\\": \\"sunny\\","}}]}',
        'data: {"choices":[{"delta":{"content":" \\"temp_c\\": -2}"},"finish_reason":"stop"}]}',
        "data: [DONE]", ""])
    follow_ok = {"choices": [{"message": {"role": "assistant", "content": "It is -2°C and snowing lightly in Beijing."}, "finish_reason": "stop"}]}
    json_ok = {"choices": [{"message": {"content": "{\"city\": \"Beijing\", \"condition\": \"sunny\", \"temp_c\": -2}"}, "finish_reason": "stop"}]}
    checks = {
        "t1_good": eval_tool_nonstream(ok_resp)[0] is True,
        "t1_no_calls": eval_tool_nonstream({"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}]})[0] is False,
        "t1_bad_args": eval_tool_nonstream({"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": "not-json"}}]}, "finish_reason": "tool_calls"}]})[0] is False,
        "t1_bad_finish": eval_tool_nonstream({"choices": [{"message": {"tool_calls": [good_call]}, "finish_reason": "stop"}]})[0] is False,
        "t2_good": eval_tool_stream(sse_ok)[0] is True,
        "t2_no_done": eval_tool_stream(sse_ok.replace("data: [DONE]", ""))[0] is False,
        "t3_good": eval_followup(follow_ok)[0] is True,
        "t3_ignores_result": eval_followup({"choices": [{"message": {"content": "I cannot check the weather."}, "finish_reason": "stop"}]})[0] is False,
        "j1_good": eval_json_nonstream(json_ok)[0] is True,
        "j1_enum": eval_json_nonstream({"choices": [{"message": {"content": "{\"city\": \"Beijing\", \"condition\": \"foggy\", \"temp_c\": -2}"}, "finish_reason": "stop"}]})[0] is False,
        "j1_not_json": eval_json_nonstream({"choices": [{"message": {"content": "Beijing is sunny."}, "finish_reason": "stop"}]})[0] is False,
        "j2_good": eval_json_stream(sse_json_ok)[0] is True,
        "schema_extra_key": check_weather_schema({"city": "a", "condition": "sunny", "temp_c": 1, "note": "x"}) is not None,
    }
    bad = [k for k, v in checks.items() if not v]
    print("OPENROUTER_FUNCTION_VERIFY_SELFTEST verdict=%s cases=%d failed=%d%s" % (
        "PASS" if not bad else "FAIL", len(checks), len(bad), "" if not bad else " failing=" + ",".join(bad)))
    return 0 if not bad else 2


# ----------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, host: str, pin_ip: str, evidence: pathlib.Path):
        self.host, self.pin_ip, self.ed = host, pin_ip, evidence
        self.ts = time.strftime("%Y%m%dT%H%M%S")
        self.hdr = evidence / (".hdr.function_verify.%d.tmp" % os.getpid())
        self.intervals: list[list[float]] = []
        self.items: list[dict] = []
        self.requests = 0
        self.duty_waits = 0

    # -- duty mirror (same rule as the gateway's Limits.busy_fraction)
    def duty_fraction(self, now: float) -> float:
        lo, busy = now - WINDOW, 0.0
        for a, b in self.intervals:
            aa, bb = max(a, lo), min(b, now)
            if bb > aa:
                busy += bb - aa
        return busy / WINDOW

    def wait_for_duty(self) -> None:
        waited = 0.0
        while self.duty_fraction(time.time()) >= DUTY_MAX:
            time.sleep(10)
            waited += 10
        if waited:
            self.duty_waits += 1
            print("  [DUTY] waited %.0fs for the sliding-window fraction to drop below %.0f%%" % (waited, DUTY_MAX * 100), flush=True)

    def post(self, case: str, body: dict, stream: bool, timeout: int = 180) -> tuple[int, str]:
        req = self.ed / ("%s-%s.req.json" % (self.ts, case))
        out = self.ed / ("%s-%s.out" % (self.ts, case))
        hdrs = self.ed / ("%s-%s.headers" % (self.ts, case))
        req.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        args = ["curl", "-sS", "-m", str(timeout), "-o", str(out), "-w", "%{http_code}", "-D", str(hdrs),
                "--resolve", "%s:443:%s" % (self.host, self.pin_ip),
                "-H", "@" + str(self.hdr), "-H", "Content-Type: application/json", "-H", "Accept: " + ("text/event-stream" if stream else "application/json"),
                "--data-binary", "@" + str(req), "https://%s/v1/chat/completions" % self.host]
        if stream:
            args.insert(1, "-N")
        self.wait_for_duty()
        self.requests += 1
        t0 = time.time()
        cp = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 20, check=False)
        t1 = time.time()
        self.intervals.append([t0, t1])
        code = int(cp.stdout.strip()) if cp.stdout.strip().isdigit() else 0
        text = out.read_text(encoding="utf-8", errors="replace") if out.exists() else ""
        if code == 429:
            ra = 30
            for ln in (hdrs.read_text(encoding="utf-8", errors="replace").splitlines() if hdrs.exists() else []):
                if ln.lower().startswith("retry-after:"):
                    try:
                        ra = int(ln.split(":", 1)[1].strip())
                    except ValueError:
                        pass
            print("  [429] gateway back-pressure on %s; sleeping %ds then one retry (pacing estimate was off)" % (case, ra + 2), flush=True)
            time.sleep(ra + 2)
            self.wait_for_duty()
            self.requests += 1
            t0 = time.time()
            cp = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 20, check=False)
            t1 = time.time()
            self.intervals.append([t0, t1])
            code = int(cp.stdout.strip()) if cp.stdout.strip().isdigit() else 0
            text = out.read_text(encoding="utf-8", errors="replace") if out.exists() else ""
        return code, text

    def record(self, case: str, ok: bool, detail: str, extra=None) -> None:
        self.items.append({"case": case, "ok": bool(ok), "detail": detail, "extra": extra or {}})
        print("  [%s] %-4s %s" % ("PASS" if ok else "FAIL", case, detail), flush=True)

    def run(self) -> int:
        ed = self.ed
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        fd = os.open(self.hdr, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.write(fd, ("Authorization: Bearer %s\n" % key).encode())
        os.close(fd)
        try:
            # T1 non-stream tool call
            code, text = self.post("T1", body_tool(stream=False, model="deepseek/deepseek-v4.1-flash"), stream=False)
            if code != 200:
                self.record("T1", False, "http=%d body=%r" % (code, text[:120]))
            else:
                try:
                    resp = json.loads(text)
                    ok, detail = eval_tool_nonstream(resp)
                    self.record("T1", ok, "http=200 " + detail, {"finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"),
                                                             "usage": resp.get("usage")})
                    t1_call = ((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
                except Exception as exc:  # noqa: BLE001
                    self.record("T1", False, "unparseable http=200: %s %r" % (type(exc).__name__, text[:100]))
                    t1_call = []
            # T2 stream tool call
            code, text = self.post("T2", body_tool(stream=True), stream=True)
            if code != 200:
                self.record("T2", False, "http=%d body=%r" % (code, text[:120]))
            else:
                ok, detail = eval_tool_stream(text)
                self.record("T2", ok, "http=200 " + detail)
            # T3 follow-up with the tool result
            call_id = (t1_call[0].get("id") if t1_call else "") or "call_1"
            assistant_msg = {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
                             "function": {"name": "get_weather", "arguments": "{\"city\": \"Beijing\"}"}}]}
            body = {"model": "deepseek-v4.1-flash",
                    "messages": [{"role": "user", "content": Q_TOOL}, assistant_msg,
                                 {"role": "tool", "tool_call_id": call_id, "content": "{\"temperature_c\": -2, \"condition\": \"light snow\", \"city\": \"Beijing\"}"}],
                    "tools": TOOLS, "temperature": 0, "max_tokens": 128, "stream": False}
            code, text = self.post("T3", body, stream=False)
            if code != 200:
                self.record("T3", False, "http=%d body=%r" % (code, text[:160]))
            else:
                try:
                    ok, detail = eval_followup(json.loads(text))
                    self.record("T3", ok, "http=200 " + detail)
                except Exception as exc:  # noqa: BLE001
                    self.record("T3", False, "unparseable http=200: %s %r" % (type(exc).__name__, text[:100]))
            # T4 forced tool_choice
            code, text = self.post("T4", body_force(), stream=False)
            if code != 200:
                self.record("T4", False, "http=%d body=%r" % (code, text[:120]))
            else:
                try:
                    ok, detail = eval_tool_nonstream(json.loads(text), expect_forced=True)
                    self.record("T4", ok, "http=200 " + detail)
                except Exception as exc:  # noqa: BLE001
                    self.record("T4", False, "unparseable http=200: %s %r" % (type(exc).__name__, text[:100]))
            # J1 / J2 constrained decoding
            code, text = self.post("J1", body_json(stream=False), stream=False)
            if code != 200:
                self.record("J1", False, "http=%d body=%r" % (code, text[:120]))
            else:
                try:
                    ok, detail = eval_json_nonstream(json.loads(text))
                    self.record("J1", ok, "http=200 " + detail)
                except Exception as exc:  # noqa: BLE001
                    self.record("J1", False, "unparseable http=200: %s %r" % (type(exc).__name__, text[:100]))
            code, text = self.post("J2", body_json(stream=True), stream=True)
            if code != 200:
                self.record("J2", False, "http=%d body=%r" % (code, text[:120]))
            else:
                ok, detail = eval_json_stream(text)
                self.record("J2", ok, "http=200 " + detail)
        finally:
            self.hdr.unlink(missing_ok=True)

        failed = sum(1 for it in self.items if not it["ok"])
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        result = {"ts": stamp, "host": self.host, "verdict": "PASS" if failed == 0 and len(self.items) == 6 else "FAIL",
                  "items": self.items, "model_requests": self.requests, "duty_waits": self.duty_waits,
                  "busy_seconds_total": round(sum(b - a for a, b in self.intervals), 2),
                  "note": "functional verification only; no performance number is derived from this run"}
        (ed / ("function_verify.result-%s.json" % self.ts)).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        total_busy = sum(b - a for a, b in self.intervals)
        print("OPENROUTER_FUNCTION_VERIFY ts=%s host=%s verdict=%s items=%d failed=%d model_requests=%d duty_waits=%d busy_seconds_total=%.1f%s" % (
            stamp, self.host, result["verdict"], len(self.items), failed, self.requests, self.duty_waits, total_busy,
            "" if len(self.items) == 6 else " aborted_early=1"))
        return 0 if result["verdict"] == "PASS" else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--pin-ip", default=DEFAULT_IP)
    ap.add_argument("--evidence-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not KEY_FILE.is_file():
        print("OPENROUTER_FUNCTION_VERIFY verdict=FAIL reason=key_file_missing path=%s" % KEY_FILE)
        return 2
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    return Runner(args.host, args.pin_ip, args.evidence_dir).run()


if __name__ == "__main__":
    sys.exit(main())
