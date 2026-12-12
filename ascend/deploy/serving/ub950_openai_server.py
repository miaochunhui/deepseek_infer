#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub950_openai_server.py -- 8x Ascend 950PR（UB_MEM EP v2.2）的 OpenAI 兼容售卖前端（供 OpenRouter 供应商接入）。

跑在哪：950PR 一体机（root），由 `run-ub950-api.sh` 包装环境后启动；8 个 rank 进程（每进程 1 张 NPU，EP8 成组）
各建一份离线 LLM 引擎（DeepInfer v13.8 + ub-ep 接入补丁 + 自研 UB_MEM 数据面），rank 0 额外起 HTTP 服务并广播
同型批给其余 7 个 rank 同步执行（EP8 前向是集合通信，必须全组同批同步）。

为什么不是简单包一层 `LLM.generate()`：
  · NORMAL 引擎默认每 `DEEPINFER_PREFILL_ATTEMPT_INTERVAL=70` 个 decode step 才尝试一次 prefill，空闲后每次
    generate 先空转 ~70 个占位 decode step（实测 ~2.7 s 固定延迟，见 examples/experiments_engine_overhead_probe.py）。
    本服务把两个尝试间隔设为 1，并且只在有待处理请求时才调用 `step()`：请求到达后下一步就做 prefill；
    空闲时一步都不跑（不空转占位 decode，不白烧 8 卡的电）。
  · 直接驱动 `llm_engine.add_request/step/has_unfinished_requests/flush_inflight_reqs`，逐步拿 RequestOutput，
    因此流式 SSE 是逐 token 真流式（不是整段生成后切片）。

路由（其余一律 404 JSON）：
  GET  /healthz              匿名  -> 200 引擎已就绪；启动期间端口不监听
  GET  /v1/models            匿名  -> 模型清单（OpenRouter Models API URL）
  POST /v1/chat/completions  Bearer -> 非流式 / 流式（SSE），支持工具调用（DSML 解析成 OpenAI tool_calls）与
                               `reasoning` / `reasoning_effort` 切换到 thinking 模式（默认 chat 模式，直接作答）

执行形态（串行单路，2026-12-10 实测定稿）：
  · 引擎按 max_num_seqs=1 建（只捕获 batch=1 的 decode 图）；一次只把 1 个请求交给 8 卡 EP8 组执行，其余已接纳的
    请求在 HTTP 层排队，前一个结束后立刻接着跑。UB_MEM EP v2.2（fast T=1 + align64 + 多流重叠 + mHC 融合）逐步
    直接计时实测 N=1 decode 18.72 ms/token（≈53.4 tok/s，引擎口径；见 PLAN §4.11 表 K）；旧发布值 12.99 ms/token
    是 margin 差分受调度占位步污染的伪影（PLAN §4.11 首轮失败/反证清单）。
  · 不把多个请求放进同一批：full 验证首轮在"4 路并发同批 prefill"时两次触发设备侧 AIVEC 内核异常
    （ScatterElementsV2_high_performance，error code 334，分别落在两张不同的卡上，详见 README 首轮失败记录）；
    单路形态当天几十次请求零复现。后端若恢复要开批，须先在 950PR 上单独定位该内核问题并重跑 full 验证。

限电与保护（"严格限制耗电"的机械落地，配置见 config.example.json）：
  max_concurrent 已接纳上限（执行中 + 排队中，默认 4；第 5 路起 429 concurrency_cap）
  max_output_tokens 单请求输出钳制；max_body_bytes 请求体上限；duty_cycle_max/duty_window_seconds 滑窗占空比
  （按"有请求在执行"的墙钟区间计）→ 超出 429 duty_cycle_cap；两者都带 Retry-After
  访问日志只记元数据（rid/key/method/path/status/tokens/耗时），不记提示词、正文与 Authorization。

不支持（显式 400 `unsupported_parameter`，不静默忽略）：n>1、非空 stop、logprobs、presence/frequency_penalty 非 0、
response_format 非 text、图片/音频内容块、tool_choice=required 或指定函数（支持 auto / none）。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import os
import queue
import re
import signal
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

VERSION = "ub950api/1"
TLS_HANDSHAKE_TIMEOUT_SECONDS = 15.0
CANONICAL_MODEL = "deepseek-v4.1-flash"
MODEL_RE = re.compile(r"^(?:[A-Za-z0-9_.-]+/)?deepseek-v4\.1-flash(?:-1017)?$", re.IGNORECASE)

DSML_TOKEN = "｜DSML｜"
TOOL_BLOCK_START = "<" + DSML_TOKEN + " calls>"
TOOL_BLOCK_END = "</" + DSML_TOKEN + " calls>"
TOOL_INVOKE_RE = re.compile(
    r"<" + re.escape(DSML_TOKEN) + r" invoke name=\"([^\"]+)\">\n?(.*?)\n?</" + re.escape(DSML_TOKEN) + r" invoke>", re.S
)
TOOL_PARAM_RE = re.compile(
    r"<" + re.escape(DSML_TOKEN) + r" parameter name=\"([^\"]+)\" string=\"(true|false)\">(.*?)</" + re.escape(DSML_TOKEN) + r" parameter>",
    re.S,
)
THINK_END = "</think>"
EOT_MARK = "<|EOT|>"

CONFIG_EXAMPLE: dict[str, Any] = {
    "listen_host": "127.0.0.1",
    "listen_port": 9500,
    "model_id": CANONICAL_MODEL,
    "deepinfer_dir": "/home/mch/dev/DeepInfer",
    "ub_fork": "/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950",
    "ep": 8,
    "max_num_batched_tokens": 2048,
    "max_model_len": 32768,
    "max_num_seqs": 1,
    "max_concurrent": 4,
    "gpu_memory_utilization": 0.85,
    "max_output_tokens": 1024,
    "default_max_output_tokens": 512,
    "max_body_bytes": 262144,
    "duty_cycle_max": 0.5,
    "duty_window_seconds": 300.0,
    "retry_after_seconds": 30,
    "tls_cert": "",
    "tls_key": "",
    # 可选：DeepGEMM/TileLang 预热缓存根（生产设为 /home/mch/dev/jit-warmup-v1；空=既有默认缓存）
    "jit_warmup_root": "",
    "keys": [{"id": "openrouter-950pr", "sha256": "<sha256 hex of the bearer key>"}],
}

EFFORT_MAP = {"minimal": 10, "low": 25, "medium": 50, "high": 75, "xhigh": 90, "max": 100}


class ApiError(Exception):
    def __init__(self, status: int, message: str, err_type: str = "invalid_request_error", code: str | None = None, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.err_type = err_type
        self.code = code
        self.param = param

    def payload(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.err_type, "param": self.param, "code": self.code}}


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    cfg = dict(CONFIG_EXAMPLE)
    cfg.update(raw)
    keys = cfg.get("keys")
    if not isinstance(keys, list) or not keys:
        raise SystemExit("config: keys[] must contain at least one {id, sha256}")
    for k in keys:
        if not isinstance(k, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(k.get("sha256", ""))):
            raise SystemExit("config: each keys[].sha256 must be 64 lowercase hex chars")
    for name in ("ep", "max_num_batched_tokens", "max_model_len", "max_num_seqs", "max_concurrent", "max_output_tokens",
                 "default_max_output_tokens", "max_body_bytes", "listen_port"):
        cfg[name] = int(cfg[name])
    for name in ("gpu_memory_utilization", "duty_cycle_max", "duty_window_seconds", "retry_after_seconds"):
        cfg[name] = float(cfg[name])
    cfg.pop("batch_window_ms", None)  # 旧键：串行单路后不再需要攒批窗口
    if cfg["max_num_seqs"] != 1:
        raise SystemExit("config: max_num_seqs is fixed to 1 (serial single-request execution; multi-request prefill batches are disabled)")
    if cfg["max_concurrent"] < 1:
        raise SystemExit("config: max_concurrent must be >= 1")
    if cfg["default_max_output_tokens"] > cfg["max_output_tokens"]:
        raise SystemExit("config: default_max_output_tokens must be <= max_output_tokens")
    if not (0.0 < cfg["duty_cycle_max"] <= 1.0):
        raise SystemExit("config: duty_cycle_max must be in (0, 1]")
    if cfg["model_id"] != CANONICAL_MODEL:
        raise SystemExit("config: model_id is fixed to %s" % CANONICAL_MODEL)
    warm = cfg.get("jit_warmup_root")
    if warm is None:
        cfg["jit_warmup_root"] = ""
    elif not isinstance(warm, str):
        raise SystemExit("config: jit_warmup_root must be a string")
    elif warm and not os.path.isdir(warm):
        raise SystemExit("config: jit_warmup_root does not exist: %s" % warm)
    return cfg


def jit_warmup_env(cfg: dict[str, Any]) -> dict[str, str]:
    """从 jit_warmup_root 推导 JIT 缓存环境变量（纯函数，便于 selftest）。

    - DeepGEMM (DeepJIT) 支持冒号多根：先读默认 ~/.dj（也是 miss 的可写落点），
      再读只读预热根，避免未覆盖形状写入预热根；
    - TileLang 仅支持单根，预热根需是 ~/.tilelang/cache 的自包含副本（可写，
      以保持未覆盖桶 fail-soft 按需编译）。
    """
    root = str(cfg.get("jit_warmup_root") or "")
    if not root:
        return {}
    base = os.path.join(root, "deep_gemm")
    tile = os.path.join(root, "tilelang")
    env: dict[str, str] = {}
    if os.path.isdir(base):
        env["DG_JIT_CACHE_DIR"] = "/home/mch/.dj:" + base
    if os.path.isdir(tile):
        env["TILELANG_CACHE_DIR"] = tile
    return env


# --------------------------------------------------------------------------- #
# 输出解析：思考段 / 工具调用块 / 结束标记（纯函数 + 组装器；--selftest 离线可测）
# --------------------------------------------------------------------------- #

def parse_tool_block(block: str) -> list[dict[str, Any]]:
    """把 `<｜DSML｜ calls>...</｜DSML｜ calls>` 块解析成 OpenAI tool_calls 列表；解析不出返回 []。"""
    calls: list[dict[str, Any]] = []
    for m in TOOL_INVOKE_RE.finditer(block):
        name = m.group(1).strip()
        if not name:
            continue
        args: dict[str, Any] = {}
        for pm in TOOL_PARAM_RE.finditer(m.group(2)):
            key, is_str, raw = pm.group(1), pm.group(2) == "true", pm.group(3)
            if is_str:
                args[key] = raw
            else:
                try:
                    args[key] = json.loads(raw)
                except Exception:
                    args[key] = raw
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return calls


class OutputAssembler:
    """把逐 token 还原出的文本流切成 reasoning_content / content / tool_calls。

    emit(delta: dict, tool_calls: list | None)：每产生一个增量回调一次（流式写 SSE；非流式传 no-op）。
    """

    def __init__(self, thinking: bool, exclude_reasoning: bool, emit: Callable[[dict[str, Any], list[dict[str, Any]] | None], None]):
        self.state = "reasoning" if thinking else "answer"
        self.exclude_reasoning = exclude_reasoning
        self.emit = emit
        self.pending = ""
        self.in_tool = False
        self.tool_buf = ""
        self.turn_ended = False
        self.reasoning_text = ""
        self.content_text = ""
        self.tool_calls: list[dict[str, Any]] = []

    def _emit_text(self, channel: str, text: str) -> None:
        if not text:
            return
        if channel == "reasoning":
            self.reasoning_text += text
            if not self.exclude_reasoning:
                self.emit({"reasoning_content": text}, None)
        else:
            self.content_text += text
            self.emit({"content": text}, None)

    def _emit_tool_calls(self, calls: list[dict[str, Any]]) -> None:
        start = len(self.tool_calls)
        out = []
        for i, c in enumerate(calls):
            self.tool_calls.append(c)
            out.append(dict(c, index=start + i))
        if out:
            self.emit({}, out)

    def feed(self, text: str) -> None:
        if not text:
            return
        if self.in_tool:
            self.tool_buf += text
        else:
            self.pending += text
        self._process(final=False)

    def finish(self) -> None:
        self._process(final=True)
        if self.in_tool or self.tool_buf:
            buf = self.tool_buf
            self.tool_buf = ""
            self.in_tool = False
            calls = parse_tool_block(buf)
            if calls:
                self._emit_tool_calls(calls)
            elif not self.turn_ended:
                self._emit_text("answer", buf)
        if self.pending:
            tail = self.pending
            self.pending = ""
            if not self.turn_ended:
                self._emit_text("reasoning" if self.state == "reasoning" else "answer", tail)

    def _process(self, final: bool) -> None:
        while True:
            if self.in_tool:
                idx = self.tool_buf.find(TOOL_BLOCK_END)
                if idx == -1:
                    return
                end = idx + len(TOOL_BLOCK_END)
                block = self.tool_buf[:end]
                self.tool_buf = self.tool_buf[end:]
                calls = parse_tool_block(block)
                if calls:
                    self._emit_tool_calls(calls)
                self.in_tool = False
                self.pending = self.tool_buf + self.pending
                self.tool_buf = ""
                continue
            if self.turn_ended:
                self.pending = ""
                return
            if self.state == "reasoning":
                idx = self.pending.find(THINK_END)
                if idx != -1:
                    self._emit_text("reasoning", self.pending[:idx])
                    self.pending = self.pending[idx + len(THINK_END):]
                    self.state = "answer"
                    continue
                if final:
                    tail = self.pending
                    self.pending = ""
                    self._emit_text("reasoning", tail)
                    self.state = "answer"
                    return
                keep = len(THINK_END) - 1
                if len(self.pending) > keep:
                    cut = len(self.pending) - keep
                    e = self.pending.find(EOT_MARK)
                    if e != -1 and e < cut:
                        self._emit_text("reasoning", self.pending[:e])
                        self.pending = ""
                        self.turn_ended = True
                        return
                    self._emit_text("reasoning", self.pending[:cut])
                    self.pending = self.pending[cut:]
                return
            # answer 状态：留意 <|EOT|> 结束标记与工具调用块起始标记
            e = self.pending.find(EOT_MARK)
            t = self.pending.find(TOOL_BLOCK_START)
            if t != -1 and (e == -1 or t < e):
                self._emit_text("answer", self.pending[:t])
                self.tool_buf = self.pending[t:]
                self.pending = ""
                self.in_tool = True
                continue
            if e != -1:
                self._emit_text("answer", self.pending[:e])
                self.pending = ""
                self.turn_ended = True
                return
            if final:
                tail = self.pending
                self.pending = ""
                self._emit_text("answer", tail)
                return
            keep = len(TOOL_BLOCK_START) - 1
            if len(self.pending) > keep:
                cut = len(self.pending) - keep
                self._emit_text("answer", self.pending[:cut])
                self.pending = self.pending[cut:]
            return


# --------------------------------------------------------------------------- #
# 请求校验（纯函数）
# --------------------------------------------------------------------------- #

def _unsupported(param: str, detail: str) -> ApiError:
    return ApiError(400, "%s is not supported by this endpoint: %s" % (param, detail), "invalid_request_error", "unsupported_parameter", param)


def _flatten_content(content: Any, param: str, allow_null: bool) -> str:
    if content is None:
        if allow_null:
            return ""
        raise ApiError(400, "%s must not be null" % param, "invalid_request_error", "invalid_messages", param)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(p.get("text", "")))
            else:
                ptype = p.get("type") if isinstance(p, dict) else type(p).__name__
                raise _unsupported(param, "content part type %r (text only)" % (ptype,))
        return "".join(parts)
    raise ApiError(400, "%s must be a string or an array of text parts" % param, "invalid_request_error", "invalid_messages", param)


def normalize_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ApiError(400, "messages must be a non-empty array", "invalid_request_error", "invalid_messages", "messages")
    if len(raw) > 200:
        raise ApiError(400, "too many messages (max 200)", "invalid_request_error", "invalid_messages", "messages")
    out: list[dict[str, Any]] = []
    for i, m in enumerate(raw):
        param = "messages[%d]" % i
        if not isinstance(m, dict):
            raise ApiError(400, "%s must be an object" % param, "invalid_request_error", "invalid_messages", param)
        role = m.get("role")
        if role in ("system", "user", "developer"):
            out.append({"role": role, "content": _flatten_content(m.get("content"), param + ".content", False)})
        elif role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": _flatten_content(m.get("content"), param + ".content", True)}
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc:
                msg["reasoning_content"] = rc
            tcs = m.get("tool_calls")
            if tcs:
                if not isinstance(tcs, list) or len(tcs) > 64:
                    raise ApiError(400, "%s.tool_calls must be an array (max 64)" % param, "invalid_request_error", "invalid_messages", param)
                norm_tcs = []
                for j, tc in enumerate(tcs):
                    tp = "%s.tool_calls[%d]" % (param, j)
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn.get("name"):
                        raise ApiError(400, "%s.function.name is required" % tp, "invalid_request_error", "invalid_messages", tp)
                    args = fn.get("arguments", "{}")
                    if isinstance(args, dict):
                        args = json.dumps(args, ensure_ascii=False)
                    if not isinstance(args, str):
                        raise ApiError(400, "%s.function.arguments must be a JSON string" % tp, "invalid_request_error", "invalid_messages", tp)
                    norm_tcs.append({"id": str(tc.get("id") or ("call_" + uuid.uuid4().hex[:24])), "type": "function",
                                     "function": {"name": fn["name"], "arguments": args}})
                msg["tool_calls"] = norm_tcs
            out.append(msg)
        elif role == "tool":
            msg = {"role": "tool", "content": _flatten_content(m.get("content"), param + ".content", False),
                   "tool_call_id": str(m.get("tool_call_id") or "")}
            out.append(msg)
        else:
            raise ApiError(400, "%s.role %r is not supported" % (param, role), "invalid_request_error", "invalid_messages", param)
    return out


def validate_tools(raw: Any) -> list[dict[str, Any]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) > 64:
        raise ApiError(400, "tools must be an array (max 64)", "invalid_request_error", "invalid_tools", "tools")
    out = []
    for i, t in enumerate(raw):
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn.get("name"):
            raise ApiError(400, "tools[%d].function.name is required" % i, "invalid_request_error", "invalid_tools", "tools")
        out.append({"type": "function", "function": fn})
    return out or None


def attach_tools(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """把工具清单挂到首条 system/developer 消息；没有就在最前面补一条空 system 消息（编码器只在该处渲染工具段）。"""
    if not tools:
        return messages
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") in ("system", "developer"):
        msgs[0]["tools"] = tools
    else:
        msgs.insert(0, {"role": "system", "content": "", "tools": tools})
    return msgs


def _map_effort(value: Any, param: str) -> int:
    if isinstance(value, bool):
        raise ApiError(400, "%s must be a string effort or an integer in [1, 100]" % param, "invalid_request_error", "invalid_reasoning", param)
    if isinstance(value, int):
        if 1 <= value <= 100:
            return value
        raise ApiError(400, "%s integer must be in [1, 100]" % param, "invalid_request_error", "invalid_reasoning", param)
    if isinstance(value, str) and value.lower() in EFFORT_MAP:
        return EFFORT_MAP[value.lower()]
    raise ApiError(400, "%s must be one of %s or an integer in [1, 100]" % (param, sorted(EFFORT_MAP)), "invalid_request_error", "invalid_reasoning", param)


def resolve_reasoning(body: dict[str, Any]) -> dict[str, Any]:
    thinking = False
    effort: int | None = None
    exclude = False
    r = body.get("reasoning")
    if isinstance(r, bool):
        thinking = r
    elif isinstance(r, dict):
        if r.get("exclude") is True:
            exclude = True
        enabled = r.get("enabled")
        eff = r.get("effort")
        if enabled is False:
            thinking = False
            eff = None
        elif enabled is True or eff is not None:
            thinking = True
        if thinking and eff is not None:
            effort = _map_effort(eff, "reasoning.effort")
    elif r is not None:
        raise ApiError(400, "reasoning must be an object or boolean", "invalid_request_error", "invalid_reasoning", "reasoning")
    re_ = body.get("reasoning_effort")
    if re_ is not None:
        if re_ in ("none", "off"):
            thinking = False
            effort = None
        else:
            thinking = True
            effort = _map_effort(re_, "reasoning_effort")
    th = body.get("thinking")
    if isinstance(th, bool):
        thinking = th
        if not thinking:
            effort = None
    return {"thinking": thinking, "effort": effort, "exclude": exclude}


def validate_chat_request(body: Any, cfg: dict[str, Any], tokenizer_fn: Callable[[list[dict[str, Any]], bool, int | None], list[int]]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError(400, "request body must be a JSON object", "invalid_request_error", "invalid_body")
    model = body.get("model")
    if not isinstance(model, str) or not MODEL_RE.match(model):
        raise ApiError(404, "model %r is not served here; available: %s" % (model, CANONICAL_MODEL), "invalid_request_error", "model_not_found", "model")
    messages = normalize_messages(body.get("messages"))

    n = body.get("n")
    if n is not None and n != 1:
        raise _unsupported("n", "only n=1")
    stop = body.get("stop")
    if stop not in (None, "", []):
        raise _unsupported("stop", "custom stop sequences (the model stops on its end-of-turn token)")
    if body.get("logprobs"):
        raise _unsupported("logprobs", "logprobs are not returned")
    if body.get("top_logprobs"):
        raise _unsupported("top_logprobs", "logprobs are not returned")
    for name in ("presence_penalty", "frequency_penalty"):
        v = body.get(name)
        if v not in (None, 0, 0.0):
            raise _unsupported(name, "penalties are not implemented by the sampler")
    if body.get("best_of") not in (None, 1):
        raise _unsupported("best_of", "only best_of=1")
    rf = body.get("response_format")
    if rf is not None:
        rft = rf.get("type") if isinstance(rf, dict) else None
        if rft != "text":
            raise _unsupported("response_format", "only {'type':'text'} (no json_object / json_schema constraint yet)")
    for name in ("modalities", "audio"):
        if body.get(name) is not None:
            raise _unsupported(name, "text-only endpoint")
    if body.get("function_call") is not None:
        raise _unsupported("function_call", "legacy function_call; use tools/tool_choice=auto")

    tools = validate_tools(body.get("tools"))
    tc = body.get("tool_choice")
    if tools is None:
        tools = None
    elif tc is None or tc == "auto":
        pass
    elif tc == "none":
        tools = None
    else:
        raise _unsupported("tool_choice", "only 'auto' (default) or 'none'")

    reasoning = resolve_reasoning(body)

    temperature = body.get("temperature")
    if temperature is None:
        temperature = 1.0
    elif isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not (0.0 <= float(temperature) <= 2.0):
        raise ApiError(400, "temperature must be a number in [0, 2]", "invalid_request_error", "invalid_sampling", "temperature")
    temperature = float(temperature)
    top_p = body.get("top_p")
    if top_p is None:
        top_p = 1.0
    elif isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0):
        raise ApiError(400, "top_p must be a number in (0, 1]", "invalid_request_error", "invalid_sampling", "top_p")
    top_p = float(top_p)
    top_k = body.get("top_k", -1)
    if top_k is None:
        top_k = -1
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k == 0 or top_k < -1:
        raise ApiError(400, "top_k must be -1 or a positive integer", "invalid_request_error", "invalid_sampling", "top_k")
    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ApiError(400, "seed must be an integer", "invalid_request_error", "invalid_sampling", "seed")

    max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = cfg["default_max_output_tokens"]
    elif isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ApiError(400, "max_tokens must be a positive integer", "invalid_request_error", "invalid_sampling", "max_tokens")

    stream = bool(body.get("stream", False))
    so = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
    usage_opt = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    include_usage = bool(so.get("include_usage")) or bool(usage_opt.get("include"))

    msgs = attach_tools(messages, tools)
    thinking_mode = "thinking" if reasoning["thinking"] else "chat"
    prompt_ids = tokenizer_fn(msgs, reasoning["thinking"], reasoning["effort"])
    if not prompt_ids:
        raise ApiError(400, "encoded prompt is empty", "invalid_request_error", "invalid_messages", "messages")
    if len(prompt_ids) >= cfg["max_model_len"]:
        raise ApiError(400, "prompt is %d tokens, exceeding max_model_len %d" % (len(prompt_ids), cfg["max_model_len"]),
                       "invalid_request_error", "context_length_exceeded", "messages")
    effective_max = min(max_tokens, cfg["max_output_tokens"], cfg["max_model_len"] - len(prompt_ids))
    return {
        "model": model,
        "messages": msgs,
        "thinking": reasoning["thinking"],
        "thinking_mode": thinking_mode,
        "reasoning_effort": reasoning["effort"],
        "exclude_reasoning": reasoning["exclude"],
        "prompt_token_ids": prompt_ids,
        "max_tokens": effective_max,
        "max_tokens_requested": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "stream": stream,
        "include_usage": include_usage,
        "has_tools": bool(tools),
    }


# --------------------------------------------------------------------------- #
# 引擎状态（rank 0 进程内；HTTP 线程与引擎线程共享）
# --------------------------------------------------------------------------- #

class Job:
    __slots__ = ("rid", "prompt_ids", "params", "events", "created", "key_id", "stream")

    def __init__(self, rid: str, prompt_ids: list[int], params: dict[str, Any], key_id: str, stream: bool):
        self.rid = rid
        self.prompt_ids = prompt_ids
        self.params = params
        self.events: "queue.Queue[tuple[Any, ...]]" = queue.Queue()
        self.created = time.time()
        self.key_id = key_id
        self.stream = stream


class EngineState:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.cond = threading.Condition()
        self.pending: deque[Job] = deque()
        self.active = 0
        self.stop = False
        self.busy_since: float | None = None
        self.busy_intervals: deque[tuple[float, float]] = deque()
        self.max_model_len = int(cfg["max_model_len"])
        self.max_concurrent = int(cfg["max_concurrent"])
        self.max_output_tokens = int(cfg["max_output_tokens"])
        self.started_at = int(time.time())
        self.ready = False
        self.tokenizer: Any = None
        self.tok_lock = threading.Lock()
        self.encoder: Any = None
        self.eos_id = 1
        self.stats = {"requests": 0, "ok": 0, "errors": 0, "batches": 0, "completion_tokens": 0, "busy_seconds": 0.0}
        self.role_models = [{
            "id": CANONICAL_MODEL, "object": "model", "created": self.started_at, "owned_by": "ai4everyone",
            "root": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "context_length": self.max_model_len,
            "max_output_tokens": self.max_output_tokens,
        }]

    def duty_locked(self, now: float) -> float:
        window = float(self.cfg["duty_window_seconds"])
        lo = now - window
        total = 0.0
        while self.busy_intervals and self.busy_intervals[0][1] < lo:
            self.busy_intervals.popleft()
        for s, e in self.busy_intervals:
            total += max(0.0, min(e, now) - max(s, lo))
        if self.busy_since is not None:
            total += max(0.0, now - max(self.busy_since, lo))
        return max(0.0, total / window)

    def admit(self, job: Job) -> tuple[str, float]:
        with self.cond:
            now = time.time()
            if self.active >= self.max_concurrent:
                return "concurrency_cap", 0.0
            duty = self.duty_locked(now)
            if duty >= float(self.cfg["duty_cycle_max"]):
                return "duty_cycle_cap", duty
            self.active += 1
            self.pending.append(job)
            self.cond.notify_all()
            return "ok", duty

    def release(self) -> None:
        with self.cond:
            self.active = max(0, self.active - 1)
            self.cond.notify_all()


PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _prom_escape(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")


def render_metrics(st: EngineState, now: float | None = None) -> str:
    """Render Prometheus text exposition 0.0.4 for the serving process (read-only snapshot)."""
    now = time.time() if now is None else now
    with st.cond:
        stats = dict(st.stats)
        active = st.active
        pending = len(st.pending)
        executing = 1 if st.busy_since is not None else 0
        duty = st.duty_locked(now)
        ready = 1 if st.ready else 0
        uptime = max(0.0, now - float(st.started_at))
    model = st.role_models[0] if st.role_models else {}
    duty_cap = float(st.cfg["duty_cycle_max"])
    duty_window = float(st.cfg["duty_window_seconds"])
    lines = [
        "# HELP ub950_ready Whether the engine/HTTP serving loop is ready (1) or not (0).",
        "# TYPE ub950_ready gauge",
        "ub950_ready %d" % ready,
        "# HELP ub950_uptime_seconds Process uptime in seconds.",
        "# TYPE ub950_uptime_seconds gauge",
        "ub950_uptime_seconds %.3f" % uptime,
        "# HELP ub950_requests_total Admitted chat completion requests.",
        "# TYPE ub950_requests_total counter",
        "ub950_requests_total %d" % int(stats.get("requests", 0)),
        "# HELP ub950_requests_ok_total Completed successful chat requests.",
        "# TYPE ub950_requests_ok_total counter",
        "ub950_requests_ok_total %d" % int(stats.get("ok", 0)),
        "# HELP ub950_errors_total Rate-limit and engine failures.",
        "# TYPE ub950_errors_total counter",
        "ub950_errors_total %d" % int(stats.get("errors", 0)),
        "# HELP ub950_batches_total Finished engine batches.",
        "# TYPE ub950_batches_total counter",
        "ub950_batches_total %d" % int(stats.get("batches", 0)),
        "# HELP ub950_completion_tokens_total Generated completion tokens.",
        "# TYPE ub950_completion_tokens_total counter",
        "ub950_completion_tokens_total %d" % int(stats.get("completion_tokens", 0)),
        "# HELP ub950_busy_seconds_total Completed batch execution wall seconds.",
        "# TYPE ub950_busy_seconds_total counter",
        "ub950_busy_seconds_total %.3f" % float(stats.get("busy_seconds", 0.0)),
        "# HELP ub950_active_requests Admitted in-flight requests (executing + pending).",
        "# TYPE ub950_active_requests gauge",
        "ub950_active_requests %d" % active,
        "# HELP ub950_pending_requests Queued requests waiting for the engine.",
        "# TYPE ub950_pending_requests gauge",
        "ub950_pending_requests %d" % pending,
        "# HELP ub950_executing_requests Requests currently executing in the engine (serial: 0/1).",
        "# TYPE ub950_executing_requests gauge",
        "ub950_executing_requests %d" % executing,
        "# HELP ub950_duty_cycle_ratio Sliding-window busy ratio used by the duty-cycle admission gate.",
        "# TYPE ub950_duty_cycle_ratio gauge",
        "ub950_duty_cycle_ratio %.6f" % duty,
        "# HELP ub950_duty_cycle_max_ratio Configured duty-cycle cap.",
        "# TYPE ub950_duty_cycle_max_ratio gauge",
        "ub950_duty_cycle_max_ratio %.6f" % duty_cap,
        "# HELP ub950_duty_window_seconds Configured duty-cycle sliding window seconds.",
        "# TYPE ub950_duty_window_seconds gauge",
        "ub950_duty_window_seconds %.3f" % duty_window,
        "# HELP ub950_max_concurrent Configured max admitted concurrent requests.",
        "# TYPE ub950_max_concurrent gauge",
        "ub950_max_concurrent %d" % int(st.max_concurrent),
        "# HELP ub950_max_output_tokens Configured max output tokens.",
        "# TYPE ub950_max_output_tokens gauge",
        "ub950_max_output_tokens %d" % int(st.max_output_tokens),
        "# HELP ub950_model_info Model metadata (labels are already public via /v1/models).",
        "# TYPE ub950_model_info gauge",
        'ub950_model_info{model="%s",root="%s",context_length="%d",max_output_tokens="%d"} 1' % (
            _prom_escape(model.get("id", CANONICAL_MODEL)), _prom_escape(model.get("root", "")),
            int(model.get("context_length", st.max_model_len)), int(model.get("max_output_tokens", st.max_output_tokens))),
        "# HELP ub950_build_info Serving build version.",
        "# TYPE ub950_build_info gauge",
        'ub950_build_info{version="%s"} 1' % _prom_escape(VERSION),
    ]
    return "\n".join(lines) + "\n"


def auth_key_id(state: EngineState, header: str | None) -> str | None:
    if not header:
        return None
    parts = header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return None
    digest = hashlib.sha256(parts[1].strip().encode("utf-8")).hexdigest()
    for k in state.cfg["keys"]:
        if hmac.compare_digest(digest, str(k["sha256"])):
            return str(k.get("id", "key"))
    return None


# --------------------------------------------------------------------------- #
# HTTP 层
# --------------------------------------------------------------------------- #

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ub950api/" + VERSION.split("/")[-1]
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:  # 关掉默认访问日志，统一走 _log
        return

    @property
    def state(self) -> EngineState:
        return self.server.state  # type: ignore[attr-defined]

    def _log(self, **fields: Any) -> None:
        parts = ["ts=" + time.strftime("%Y-%m-%dT%H:%M:%S%z")]
        for k, v in fields.items():
            if v is None:
                continue
            s = str(v).replace(" ", "_").replace("\n", "_")
            parts.append("%s=%s" % (k, s))
        sys.stderr.write("UB950_API " + " ".join(parts) + "\n")
        sys.stderr.flush()

    def _send_json(self, status: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _send_error(self, err: ApiError, extra_headers: dict[str, str] | None = None) -> None:
        self._send_json(err.status, err.payload(), extra_headers)

    def _read_body(self) -> bytes:
        length = self.headers.get("Content-Length")
        if length is None:
            raise ApiError(411, "Content-Length is required", "invalid_request_error", "length_required")
        try:
            n = int(length)
        except ValueError:
            raise ApiError(400, "invalid Content-Length", "invalid_request_error", "invalid_body")
        if n < 0 or n > int(self.state.cfg["max_body_bytes"]):
            raise ApiError(413, "request body too large (max %d bytes)" % int(self.state.cfg["max_body_bytes"]), "invalid_request_error", "body_too_large")
        return self.rfile.read(n)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        st = self.state
        if path == "/healthz":
            with st.cond:
                busy = st.active
                pending = len(st.pending)
                stats = dict(st.stats)
            self._send_json(200, {"ok": True, "model": CANONICAL_MODEL, "version": VERSION, "engine": "ready", "busy": busy,
                                  "pending": pending, "batches": stats["batches"], "completion_tokens": stats["completion_tokens"]})
            return
        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": st.role_models})
            return
        if path == "/metrics":
            if auth_key_id(st, self.headers.get("Authorization")) is None:
                self._send_error(ApiError(401, "Invalid or missing API key (Authorization: Bearer ...)", "invalid_request_error", "invalid_api_key"),
                                 {"WWW-Authenticate": "Bearer"})
                return
            data = render_metrics(st).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", PROM_CONTENT_TYPE)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return
        self._send_error(ApiError(404, "unknown path %s" % path, "invalid_request_error", "not_found"))

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            try:
                self._read_body()
            except ApiError as e:
                self._send_error(e)
                return
            self._send_error(ApiError(404, "unknown path %s" % path, "invalid_request_error", "not_found"))
            return
        self._chat()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json(405, ApiError(405, "method not allowed", "invalid_request_error", "method_not_allowed").payload(), {"Allow": "GET, POST"})

    def _chat(self) -> None:
        st = self.state
        t0 = time.time()
        key_id = auth_key_id(st, self.headers.get("Authorization"))
        if key_id is None:
            try:
                self._read_body()
            except ApiError:
                pass
            self._send_error(ApiError(401, "Invalid or missing API key (Authorization: Bearer ...)", "invalid_request_error", "invalid_api_key"),
                             {"WWW-Authenticate": "Bearer"})
            self._log(method="POST", path="/v1/chat/completions", status=401, key="-")
            return
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        try:
            raw = self._read_body()
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                raise ApiError(400, "request body is not valid JSON", "invalid_request_error", "invalid_json")
            stream = bool(body.get("stream", False)) if isinstance(body, dict) else False
            req = validate_chat_request(body, st.cfg, self._encode_prompt)
        except ApiError as e:
            self._send_error(e)
            self._log(rid=rid, method="POST", path="/v1/chat/completions", status=e.status, code=e.code, key=key_id, dur_ms=int((time.time() - t0) * 1000))
            return

        params = {"temperature": req["temperature"], "top_p": req["top_p"], "top_k": req["top_k"],
                  "max_tokens": req["max_tokens"], "seed": req["seed"]}
        job = Job(rid, req["prompt_token_ids"], params, key_id, stream)
        verdict, duty = st.admit(job)
        if verdict != "ok":
            retry_after = str(int(st.cfg["retry_after_seconds"]))
            msg = "too many requests in flight (max_concurrent=%d: 1 executing + %d queued, serial execution)" % (
                st.max_concurrent, st.max_concurrent - 1) if verdict == "concurrency_cap" else \
                "duty-cycle power cap reached (%.2f busy in the last %ds window, cap %.2f)" % (duty, int(st.cfg["duty_window_seconds"]), float(st.cfg["duty_cycle_max"]))
            err = ApiError(429, msg, "rate_limit_error", verdict)
            self._send_error(err, {"Retry-After": retry_after})
            with st.cond:
                st.stats["errors"] += 1
            self._log(rid=rid, method="POST", path="/v1/chat/completions", status=429, code=verdict, key=key_id, stream=int(stream),
                      prompt_tokens=len(job.prompt_ids), dur_ms=int((time.time() - t0) * 1000))
            return

        with st.cond:
            st.stats["requests"] += 1
        created = int(t0)
        model_out = CANONICAL_MODEL
        include_usage = req["include_usage"]
        client_gone = False
        chunked = False
        role_sent = False
        first_delta_at: list[float] = []

        def write_chunk(payload: bytes) -> None:
            nonlocal client_gone
            if client_gone:
                return
            try:
                if chunked:
                    self.wfile.write(("%x\r\n" % len(payload)).encode("ascii") + payload + b"\r\n")
                else:
                    self.wfile.write(payload)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                client_gone = True

        def sse(obj: Any) -> None:
            write_chunk(b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n")

        def emit(delta: dict[str, Any], tool_calls: list[dict[str, Any]] | None) -> None:
            if not first_delta_at:
                first_delta_at.append(time.time())
            if not stream:
                return
            d = dict(delta)
            if tool_calls:
                d["tool_calls"] = [{"index": tc["index"], "id": tc["id"], "type": tc["type"], "function": tc["function"]} for tc in tool_calls]
            sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_out,
                 "choices": [{"index": 0, "delta": d, "finish_reason": None}]})

        asm = OutputAssembler(req["thinking"], req["exclude_reasoning"], emit)
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunked = True
            role_sent = True
            sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_out,
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})

        token_ids: list[int] = []
        emitted_text = ""
        completion_tokens = 0
        engine_finish: str | None = None
        engine_error: str | None = None
        try:
            while True:
                try:
                    evt = job.events.get(timeout=float(st.cfg["duty_window_seconds"]) + 120.0)
                except Exception:
                    engine_error = "engine_timeout"
                    break
                kind = evt[0]
                if kind == "tok":
                    _, tok_id, _finished, reason, _num_out = evt
                    completion_tokens += 1
                    token_ids.append(int(tok_id))
                    with st.tok_lock:
                        full = st.tokenizer.decode(token_ids, skip_special_tokens=True)
                    if full.startswith(emitted_text):
                        delta = full[len(emitted_text):]
                    else:  # 极少见的解码不稳定：取公共前缀后的差
                        common = 0
                        for a, b in zip(full, emitted_text):
                            if a != b:
                                break
                            common += 1
                        delta = full[common:]
                        emitted_text = emitted_text[:common]
                    cut = len(delta)
                    while cut > 0 and delta[cut - 1] == "\ufffd":
                        cut -= 1
                    if cut > 0:
                        emitted_text += delta[:cut]
                        asm.feed(delta[:cut])
                    if reason:
                        engine_finish = str(reason)
                elif kind == "__end__":
                    break
                elif kind == "__error__":
                    engine_error = str(evt[1])
                    break
        finally:
            st.release()

        if engine_error is None:
            with st.tok_lock:
                full = st.tokenizer.decode(token_ids, skip_special_tokens=True)
            if full.startswith(emitted_text) and len(full) > len(emitted_text):
                rest = full[len(emitted_text):].rstrip("\ufffd")
                if rest:
                    asm.feed(rest)
            asm.finish()

        with st.cond:
            st.stats["completion_tokens"] += completion_tokens
        now = time.time()
        if asm.tool_calls:
            finish_reason = "tool_calls"
        elif engine_error is not None:
            finish_reason = "error"
        elif asm.turn_ended:
            finish_reason = "stop"
        elif engine_finish == "length":
            finish_reason = "length"
        else:
            finish_reason = "stop"
        usage = {"prompt_tokens": len(job.prompt_ids), "completion_tokens": completion_tokens,
                 "total_tokens": len(job.prompt_ids) + completion_tokens}

        if engine_error is not None:
            err_obj = {"error": {"message": "generation failed (%s)" % engine_error, "type": "server_error", "param": None, "code": engine_error}}
            if stream and role_sent:
                sse(err_obj)
                write_chunk(b"data: [DONE]\n\n")
                if chunked and not client_gone:
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        client_gone = True
            elif not stream:
                self._send_json(500, err_obj)
            with st.cond:
                st.stats["errors"] += 1
        elif stream:
            sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_out,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
            if include_usage:
                sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_out, "choices": [], "usage": usage})
            write_chunk(b"data: [DONE]\n\n")
            if chunked and not client_gone:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    client_gone = True
            with st.cond:
                st.stats["ok"] += 1
        else:
            message: dict[str, Any] = {"role": "assistant", "content": asm.content_text if asm.content_text else (None if asm.tool_calls else "")}
            if asm.reasoning_text and not req["exclude_reasoning"]:
                message["reasoning_content"] = asm.reasoning_text
            if asm.tool_calls:
                message["tool_calls"] = asm.tool_calls
            self._send_json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model_out,
                                  "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}], "usage": usage})
            with st.cond:
                st.stats["ok"] += 1

        ttft_ms = int((first_delta_at[0] - t0) * 1000) if first_delta_at else None
        self._log(rid=rid, method="POST", path="/v1/chat/completions", status=500 if engine_error else 200, key=key_id,
                  stream=int(stream), thinking=int(req["thinking"]), tools=int(req["has_tools"]), prompt_tokens=len(job.prompt_ids),
                  max_tokens=req["max_tokens"], completion_tokens=completion_tokens, tool_calls=len(asm.tool_calls),
                  finish=finish_reason, ttft_ms=ttft_ms, dur_ms=int((time.time() - t0) * 1000), disconnected=int(client_gone))

    def _encode_prompt(self, msgs: list[dict[str, Any]], thinking: bool, effort: int | None) -> list[int]:
        st = self.state
        with st.tok_lock:
            text = st.encoder.encode_messages(msgs, thinking_mode="thinking" if thinking else "chat",
                                              drop_thinking=True, add_default_bos_token=True,
                                              reasoning_effort=effort if thinking else None)
            return list(st.tokenizer.encode(text, add_special_tokens=False))


class ApiServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, addr: tuple[str, int], state: EngineState):
        self.state = state
        self.ssl_context: Any = None
        super().__init__(addr, Handler)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        """TLS handshake per connection thread, not in the single accept loop.

        2026-12-12: wrapping the listening socket with SSLContext.wrap_socket made SSLSocket.accept()
        run each client TLS handshake synchronously in serve_forever's thread (~0.25-0.3 s per
        concurrent public connection through the relay), so a burst of N>1 connects reached admit()
        one-by-one after earlier tiny requests had already finished (concurrency_cap probe flaked to
        6x200). Handshake now runs here with a bounded timeout; protocol/cert/limits unchanged.
        """
        if self.ssl_context is not None:
            try:
                request.settimeout(TLS_HANDSHAKE_TIMEOUT_SECONDS)
                request = self.ssl_context.wrap_socket(request, server_side=True)
                request.settimeout(None)
            except Exception:
                try:
                    request.close()
                except OSError:
                    pass
                return
        super().process_request_thread(request, client_address)


# --------------------------------------------------------------------------- #
# 引擎（rank 进程）
# --------------------------------------------------------------------------- #

def _prepare_rank_env(cfg: dict[str, Any]) -> None:
    """与 run-ub950.sh 的 ubmem 形态（v2.2 graph_ubmem）一致，另把 prefill 尝试间隔设为 1、关掉逐步统计日志。"""
    env = {
        "HOME": "/home/mch",
        "PYTHONFAULTHANDLER": "1",
        "WORLD_SIZE": "1",
        "RANK": "0",
        "DEEPINFER_PCIE_FALLBACK": "1",
        "DEEPINFER_PCIE_ENGRAM": "1",
        "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE": "1",
        "DEEPINFER_PCIE_EP": "0",
        "DEEPINFER_PCIE_EP_STATIC": "0",
        "DEEPINFER_UB_EP": "1",
        "DEEPINFER_ENFORCE_EAGER": "0",
        "DEEPINFER_DISABLE_SYNC_GUARD": "1",
        "ASCEND_GLOBAL_LOG_LEVEL": "2",
        "DEEPINFER_USE_NEXTN_DECODE": "0",
        "DEEPINFER_INDEX_ATTN_MEMORY_LIMIT": "16777216",
        "DEEPINFER_PREFILL_ATTEMPT_INTERVAL": "1",
        "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL": "1",
        "DEEPINFER_LOGGING_INTERVAL_STEP": "1000000",
    }
    env.update(jit_warmup_env(cfg))
    os.environ.update(env)
    fork = str(cfg["ub_fork"])
    os.environ["PYTHONPATH"] = fork + os.pathsep + os.environ.get("PYTHONPATH", "")


def _add_request(llm: Any, rid: str, params: dict[str, Any], prompt_ids: list[int]) -> None:
    import numpy as np
    from deepinfer.sampling_params import SamplingParams

    sp = SamplingParams(temperature=float(params["temperature"]), top_p=float(params["top_p"]), top_k=int(params["top_k"]),
                        ignore_eos=False, max_tokens=int(params["max_tokens"]), seq_seed=params.get("seed"))
    mmd = None
    if llm.llm_engine.multi_modal_processor is not None:
        mmd = dict(image_bytes=[], image_sizes=[])
    llm.llm_engine.add_request(user_id="0", request_id=rid, sampling_params=copy.deepcopy(sp),
                               prompt_token_ids=np.asarray(prompt_ids, dtype=np.int32), multi_modal_data=mmd)


def _run_batch_local(llm: Any, payload: list[tuple[str, list[int], dict[str, Any]]],
                     emit: Callable[[str, int, bool, str, int], None] | None) -> None:
    from deepinfer._C.engine import RequestOutput

    engine = llm.llm_engine
    for rid, prompt_ids, params in payload:
        _add_request(llm, rid, params, prompt_ids)
    while True:
        unfinished = engine.has_unfinished_requests()
        step_outputs = engine.step() if unfinished else engine.flush_inflight_reqs()
        if emit is not None:
            for raw in step_outputs:
                out = RequestOutput.clone(raw)
                emit(str(out.request_id), int(out.token_id), bool(out.finished), str(out.finish_reason), int(out.num_output_tokens))
        if not unfinished:
            break


def rank_main(dp_rank: int, ep: int, cfg: dict[str, Any], conn: Any, peer_conns: list[Any] | None) -> None:
    # 父进程（launcher）一旦退出/被杀，内核立刻给本 rank 发 SIGKILL，避免留下占着 8 张卡的孤儿进程
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass
    _prepare_rank_env(cfg)
    deepinfer_dir = str(cfg["deepinfer_dir"])
    examples_dir = os.path.join(deepinfer_dir, "examples")
    # 自研 DeepEP fork 必须排在 sys.path 最前（覆盖环境里 site-packages 的旧 deep_ep）；PYTHONPATH 只对子进程有效
    for p in (os.path.dirname(os.path.abspath(__file__)), deepinfer_dir, examples_dir, str(cfg["ub_fork"])):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    os.chdir(deepinfer_dir)

    from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env  # type: ignore

    setup_common_env(model_name=DEFAULT_MODEL_NAME, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    llm = create_llm(
        DEFAULT_MODEL_NAME, dp_rank, ep_size=ep, cp_size=1, data_parallel_size=ep,
        max_num_batched_tokens=int(cfg["max_num_batched_tokens"]), max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(cfg["max_num_seqs"]), gpu_memory_utilization=float(cfg["gpu_memory_utilization"]),
        lookahead_tokens=0,
    )

    if dp_rank != 0:
        assert conn is not None
        conn.send(("READY", dp_rank))
        while True:
            msg = conn.recv()
            if msg[0] == "JOB":
                try:
                    _run_batch_local(llm, msg[1], None)
                    conn.send(("DONE", True, ""))
                except Exception as exc:  # 引擎异常无法局部恢复：上报后退出，由 launcher/systemd 整体重启
                    traceback.print_exc()
                    conn.send(("DONE", False, repr(exc)))
                    os._exit(4)
            elif msg[0] == "STOP":
                break
        return

    # ---- rank 0：收集其余 rank 就绪信号 → 起 HTTP → 跑引擎循环 ----
    assert peer_conns is not None
    for c in peer_conns:
        hello = c.recv()
        if hello[0] != "READY":
            raise RuntimeError("unexpected handshake %r" % (hello,))

    import dsv41_encoding as encoder  # type: ignore

    state = EngineState(cfg)
    state.encoder = encoder
    state.tokenizer = llm.get_tokenizer()
    state.eos_id = int(getattr(llm.llm_engine, "eos_id", 1))
    state.ready = True

    httpd = ApiServer((str(cfg["listen_host"]), int(cfg["listen_port"])), state)
    scheme = "http"
    if cfg.get("tls_cert"):
        # 公网 frp 端口到本机之间走自签 TLS（edge Caddy 以 https:// 回源 + tls_insecure_skip_verify），
        # 避免 Bearer key / 提示词在 edge→隧道的公网明文链路上裸奔；TLS 只在边缘与源站之间，客户端看到的仍是正常证书。
        import ssl
        sslctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        sslctx.minimum_version = ssl.TLSVersion.TLSv1_2
        sslctx.load_cert_chain(str(cfg["tls_cert"]), str(cfg.get("tls_key") or "") or None)
        httpd.ssl_context = sslctx  # handshake runs in ApiServer.process_request_thread (not accept loop)
        scheme = "https"
    http_thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.2}, name="ub950-http", daemon=True)
    http_thread.start()
    sys.stderr.write("UB950_API_READY %s scheme=%s listen=%s:%d model=%s ep=%d max_num_seqs=%d max_concurrent=%d max_model_len=%d max_output=%d duty=%s/%ss\n" % (
        time.strftime("%Y-%m-%dT%H:%M:%S%z"), scheme, cfg["listen_host"], cfg["listen_port"], CANONICAL_MODEL, ep, int(cfg["max_num_seqs"]),
        state.max_concurrent, state.max_model_len, state.max_output_tokens, cfg["duty_cycle_max"], int(cfg["duty_window_seconds"])))
    sys.stderr.flush()

    cond = state.cond
    while True:
        with cond:
            while not state.pending and not state.stop:
                cond.wait()
            if state.stop and not state.pending:
                break
            # 串行单路：一次只把一个请求交给 EP8 组（其余留在 pending 里排队；见文件头"执行形态"）
            batch: list[Job] = [state.pending.popleft()]
            state.busy_since = time.time()

        payload = [(j.rid, j.prompt_ids, j.params) for j in batch]
        by_rid = {j.rid: j for j in batch}

        def emit(rid: str, token_id: int, finished: bool, reason: str, num_out: int) -> None:
            job = by_rid.get(rid)
            if job is not None:
                job.events.put(("tok", token_id, finished, reason, num_out))

        try:
            for c in peer_conns:
                c.send(("JOB", payload))
            _run_batch_local(llm, payload, emit)
            for c in peer_conns:
                rep = c.recv()
                if not rep or rep[0] != "DONE" or not rep[1]:
                    raise RuntimeError("peer rank failed: %r" % (rep,))
            for j in batch:
                j.events.put(("__end__",))
        except Exception as exc:
            traceback.print_exc()
            for j in batch:
                j.events.put(("__error__", "engine_failure:" + type(exc).__name__))
            sys.stderr.write("UB950_API_FATAL %s\n" % traceback.format_exc().strip().replace("\n", " | "))
            sys.stderr.flush()
            time.sleep(0.2)
            os._exit(3)
        finished_at = time.time()
        with cond:
            state.busy_intervals.append((state.busy_since or finished_at, finished_at))
            state.busy_since = None
            state.stats["batches"] += 1
            state.stats["busy_seconds"] += max(0.0, finished_at - (state.busy_intervals[-1][0]))

    httpd.shutdown()
    for c in peer_conns:
        try:
            c.send(("STOP",))
        except Exception:
            pass
    try:
        llm.close()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# 进程管理
# --------------------------------------------------------------------------- #

def launch(config_path: str) -> int:
    import multiprocessing as mp

    cfg = load_config(config_path)
    ep = int(cfg["ep"])
    ctx = mp.get_context("spawn")
    # 先把 8 根双向管道都建好，再起进程：rank 0 需要拿到其余 7 个 rank 的对端，顺序反了会拿到空列表。
    pipes = [ctx.Pipe(duplex=True) for _ in range(ep)]
    peer_ends = [pipes[k][0] for k in range(1, ep)]
    procs: list[Any] = []
    for r in range(ep):
        child_end = pipes[r][1]
        args = (r, ep, cfg, child_end, peer_ends if r == 0 else None)
        p = ctx.Process(target=rank_main, args=args, name="ub950-rank%d" % r, daemon=False)
        p.start()
        child_end.close()
        procs.append(p)
    for c in pipes[0]:  # rank 0 自己的管道两端 launcher 都用不到
        c.close()
    for c in peer_ends:  # 已随 spawn 序列化进 rank 0；launcher 侧关掉，避免 EOF 语义被拖住
        c.close()

    def shutdown(*_: Any) -> None:
        # 不走 sys.exit / multiprocessing 的 atexit（它会无限等子进程退出；卡在驱动的 rank 会让 stop 挂到 SIGKILL）
        for p in procs:
            if p.is_alive():
                p.kill()
        os._exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    while True:
        time.sleep(1.0)
        dead = [(i, p.exitcode) for i, p in enumerate(procs) if not p.is_alive()]
        if dead:
            sys.stderr.write("UB950_API_LAUNCHER rank process exited: %r; killing the rest for a clean restart\n" % (dead,))
            sys.stderr.flush()
            for p in procs:
                if p.is_alive():
                    p.kill()
            time.sleep(0.5)
            os._exit(1)  # 立刻退出让 systemd（Restart=always）整组重启；不 join，避免卡死的 rank 拖住退出


# --------------------------------------------------------------------------- #
# 离线自检（不导入 deepinfer / torch，任何机器可跑）
# --------------------------------------------------------------------------- #

def selftest() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            failures.append("%s %s" % (name, detail))

    # 1) 工具块解析
    block = (TOOL_BLOCK_START + "\n"
             + "<" + DSML_TOKEN + " invoke name=\"get_weather\">\n"
             + "<" + DSML_TOKEN + " parameter name=\"city\" string=\"true\">杭州</" + DSML_TOKEN + " parameter>\n"
             + "<" + DSML_TOKEN + " parameter name=\"days\" string=\"false\">2</" + DSML_TOKEN + " parameter>\n"
             + "<" + DSML_TOKEN + " parameter name=\"detail\" string=\"false\">{\"a\": 1}</" + DSML_TOKEN + " parameter>\n"
             + "</" + DSML_TOKEN + " invoke>\n"
             + "<" + DSML_TOKEN + " invoke name=\"noop\">\n</" + DSML_TOKEN + " invoke>\n"
             + TOOL_BLOCK_END)
    calls = parse_tool_block(block)
    check("tool.count", len(calls) == 2, str(len(calls)))
    if calls:
        args = json.loads(calls[0]["function"]["arguments"])
        check("tool.name", calls[0]["function"]["name"] == "get_weather")
        check("tool.args", args == {"city": "杭州", "days": 2, "detail": {"a": 1}}, str(args))
        check("tool.noid", calls[0]["id"].startswith("call_") and calls[1]["function"]["arguments"] == "{}")

    def run_asm(thinking: bool, chunks: list[str], exclude: bool = False) -> tuple[OutputAssembler, list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []

        def emit(delta: dict[str, Any], tcs: list[dict[str, Any]] | None) -> None:
            if delta:
                events.append(dict(delta))
            if tcs:
                events.append({"tool_calls": tcs})

        a = OutputAssembler(thinking, exclude, emit)
        for ch in chunks:
            a.feed(ch)
        a.finish()
        return a, events

    # 2) 纯文本：任意切块都还原同一 content
    a, ev = run_asm(False, ["你", "好，世", "界！"])
    check("plain.content", a.content_text == "你好，世界！", repr(a.content_text))
    check("plain.events", "".join(e.get("content", "") for e in ev) == "你好，世界！")

    # 3) thinking 模式：</think> 跨块切分；exclude 时不泄漏 reasoning_content
    a, ev = run_asm(True, ["先想一", "想</th", "ink>最终", "答案"])
    check("think.reasoning", a.reasoning_text == "先想一想", repr(a.reasoning_text))
    check("think.content", a.content_text == "最终答案", repr(a.content_text))
    a, ev = run_asm(True, ["内部推理</think>公开答案"], exclude=True)
    check("think.exclude.content", a.content_text == "公开答案" and a.reasoning_text == "内部推理")
    check("think.exclude.events", all("reasoning_content" not in e for e in ev))

    # 4) chat 模式直接吐工具块（跨块切分 + 前有无工具块）
    text = "我查一下。" + block
    pieces = [text[i:i + 7] for i in range(0, len(text), 7)]
    a, ev = run_asm(False, pieces)
    check("toolstream.content", a.content_text == "我查一下。", repr(a.content_text))
    check("toolstream.calls", len(a.tool_calls) == 2, str(len(a.tool_calls)))
    tc_events = [e["tool_calls"] for e in ev if "tool_calls" in e]
    check("toolstream.events", len(tc_events) == 1 and [t["index"] for t in tc_events[0]] == [0, 1], str(tc_events)[:120])
    check("toolstream.noleak", all("DSML" not in e.get("content", "") and "DSML" not in e.get("reasoning_content", "") for e in ev))

    # 5) 工具块一直没闭合：finish 时能解析就解析，不能解析就原样回 content
    a, ev = run_asm(False, [block])
    check("toolonly.content", a.content_text == "" and len(a.tool_calls) == 2, repr(a.content_text))
    a, ev = run_asm(False, [TOOL_BLOCK_START + "\n<" + DSML_TOKEN + " invoke name=\"x\">\n truncated"])
    check("tooltrunc.fallback", a.tool_calls == [] and "truncated" in a.content_text, repr(a.content_text))

    # 5b) 工具块后还有正文 + 连续两个工具块
    a, ev = run_asm(False, [block[:30], block[30:] + "收尾。" + block])
    check("tooltrail.rest", a.content_text == "收尾。" and len(a.tool_calls) == 4, "%r %d" % (a.content_text, len(a.tool_calls)))
    check("tooltrail.indices", [e["tool_calls"][0]["index"] for e in ev if "tool_calls" in e] == [0, 2], str(ev)[:160])

    # 6) <|EOT|> 结束标记截断
    a, ev = run_asm(False, ["答案正文<|EOT|>后面的废话"])
    check("eot.cut", a.content_text == "答案正文" and a.turn_ended, repr(a.content_text))

    # 7) thinking 后接工具块
    a, ev = run_asm(True, ["想一想</think>" + "查表" + block[:20], block[20:]])
    check("thinktool.split", a.reasoning_text == "想一想" and a.content_text == "查表" and len(a.tool_calls) == 2,
          "%r %r %d" % (a.reasoning_text, a.content_text, len(a.tool_calls)))

    # 8) 模型名与推理参数
    for ok in ("deepseek-v4.1-flash", "deepseek-v4.1-flash-1017", "deepseek/DeepSeek-V4.1-Flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017"):
        check("model.accept." + ok, bool(MODEL_RE.match(ok)))
    for bad in ("gpt-4o", "deepseek-v4.1", "deepseek-v4.1-flash-x", ""):
        check("model.reject." + bad, not MODEL_RE.match(bad))
    r = resolve_reasoning({})
    check("reason.default", r == {"thinking": False, "effort": None, "exclude": False}, str(r))
    r = resolve_reasoning({"reasoning": {"effort": "low", "exclude": True}})
    check("reason.or", r == {"thinking": True, "effort": 25, "exclude": True}, str(r))
    r = resolve_reasoning({"reasoning": {"enabled": False}, "reasoning_effort": "high"})
    check("reason.override", r["thinking"] is True and r["effort"] == 75, str(r))
    r = resolve_reasoning({"reasoning_effort": 37})
    check("reason.int", r == {"thinking": True, "effort": 37, "exclude": False}, str(r))
    try:
        resolve_reasoning({"reasoning_effort": "extreme"})
        check("reason.bad", False, "no error")
    except ApiError as e:
        check("reason.bad", e.status == 400 and e.code == "invalid_reasoning")

    # 9) 请求校验
    cfg = dict(CONFIG_EXAMPLE, ep=8, max_num_batched_tokens=2048, max_model_len=32768, max_num_seqs=1, max_concurrent=4,
               max_output_tokens=1024, default_max_output_tokens=512, max_body_bytes=262144, listen_port=9500,
               gpu_memory_utilization=0.85, duty_cycle_max=0.5, duty_window_seconds=300.0, retry_after_seconds=30.0)
    tok = lambda msgs, thinking, effort: [0] + [7] * 10  # noqa: E731
    base = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": [{"type": "text", "text": "你好"}]}]}
    req = validate_chat_request(base, cfg, tok)
    check("req.defaults", req["max_tokens"] == 512 and req["temperature"] == 1.0 and req["thinking"] is False and req["stream"] is False)
    box: dict[str, Any] = {}
    req = validate_chat_request(dict(base, max_completion_tokens=5000, stream=True, stream_options={"include_usage": True},
                                     tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                                     reasoning={"effort": "medium"}),
                                cfg, lambda m, t, e: (box.update(seen=(m, t, e)) or [0] + [7] * 10))
    check("req.clamp", req["max_tokens"] == 1024 and req["max_tokens_requested"] == 5000 and req["include_usage"] and req["has_tools"])
    check("req.tools.inject", box["seen"][0][0]["role"] == "system" and "tools" in box["seen"][0][0] and box["seen"][1] is True and box["seen"][2] == 50)
    for name, patch, code in (
        ("stop", {"stop": ["x"]}, "unsupported_parameter"),
        ("n2", {"n": 2}, "unsupported_parameter"),
        ("logprobs", {"logprobs": True}, "unsupported_parameter"),
        ("penalty", {"frequency_penalty": 0.5}, "unsupported_parameter"),
        ("rf", {"response_format": {"type": "json_object"}}, "unsupported_parameter"),
        ("image", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "unsupported_parameter"),
        ("tc_required", {"tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "required"}, "unsupported_parameter"),
        ("bad_role", {"messages": [{"role": "wizard", "content": "x"}]}, "invalid_messages"),
        ("bad_temp", {"temperature": 3}, "invalid_sampling"),
        ("bad_max", {"max_tokens": 0}, "invalid_sampling"),
    ):
        try:
            validate_chat_request(dict(base, **patch), cfg, lambda m, t, e: [0, 7])
            check("req.reject." + name, False, "no error")
        except ApiError as e:
            check("req.reject." + name, e.status in (400, 404) and e.code == code, "%s %s" % (e.status, e.code))
    try:
        validate_chat_request(dict(base, model="gpt-4o"), cfg, lambda m, t, e: [0, 7])
        check("req.reject.model", False, "no error")
    except ApiError as e:
        check("req.reject.model", e.status == 404 and e.code == "model_not_found")
    try:
        validate_chat_request(dict(base, max_tokens=100), cfg, lambda m, t, e: [0] * 32800)
        check("req.reject.ctx", False, "no error")
    except ApiError as e:
        check("req.reject.ctx", e.status == 400 and e.code == "context_length_exceeded")

    # 10) 鉴权
    key = "sk-test-0123456789"
    st = EngineState(dict(cfg, keys=[{"id": "unit", "sha256": hashlib.sha256(key.encode()).hexdigest()}]))
    check("auth.ok", auth_key_id(st, "Bearer " + key) == "unit")
    check("auth.case", auth_key_id(st, "bearer " + key) == "unit")
    check("auth.bad", auth_key_id(st, "Bearer wrong") is None)
    check("auth.missing", auth_key_id(st, None) is None and auth_key_id(st, "Basic abc") is None)

    # 11) 占用比 / 并发闸（离线构造状态）
    st = EngineState(dict(cfg, max_concurrent=1, duty_cycle_max=0.2, duty_window_seconds=300.0, max_num_seqs=1))
    j1 = Job("a", [0], {}, "unit", False)
    check("admit.first", st.admit(j1)[0] == "ok")
    check("admit.conc", st.admit(Job("b", [0], {}, "unit", False))[0] == "concurrency_cap")
    st.release()
    now = time.time()
    st.busy_intervals.append((now - 70.0, now - 1.0))  # 70/300 = 0.233 >= 0.2
    check("admit.duty", st.admit(Job("c", [0], {}, "unit", False))[0] == "duty_cycle_cap")
    st.busy_intervals.clear()
    st.busy_intervals.append((now - 290.0, now - 250.0))  # 只剩 10 s 在窗内 → 0.033
    check("admit.duty_window", st.admit(Job("d", [0], {}, "unit", False))[0] == "ok")

    # 12) /metrics Prometheus 文本（离线、鉴权与口径）
    key_m = "sk-metrics-test-9876543210"
    st = EngineState(dict(cfg, keys=[{"id": "unit", "sha256": hashlib.sha256(key_m.encode()).hexdigest()}]))
    st.ready = True
    st.stats.update({"requests": 5, "ok": 4, "errors": 1, "batches": 3, "completion_tokens": 123, "busy_seconds": 12.5})
    now_m = float(st.started_at) + 42.0
    st.active = 2
    st.pending.append(Job("p", [0], {}, "unit", False))
    st.pending.append(Job("q", [0], {}, "unit", False))
    st.busy_since = now_m - 10.0
    text = render_metrics(st, now=now_m)
    lines = text.splitlines()
    check("metrics.newline", text.endswith("\n"))
    check("metrics.types", all(any(l.startswith("# TYPE ") for l in lines) for _ in [0]))
    check("metrics.ready", "ub950_ready 1" in lines)
    check("metrics.uptime", "ub950_uptime_seconds 42.000" in lines)
    check("metrics.requests", "ub950_requests_total 5" in lines and "ub950_requests_ok_total 4" in lines and "ub950_errors_total 1" in lines)
    check("metrics.tokens", "ub950_batches_total 3" in lines and "ub950_completion_tokens_total 123" in lines and "ub950_busy_seconds_total 12.500" in lines)
    check("metrics.gauge", "ub950_active_requests 2" in lines and "ub950_pending_requests 2" in lines and "ub950_executing_requests 1" in lines)
    check("metrics.model", any(l.startswith('ub950_model_info{model="deepseek-v4.1-flash",root="deepseek-ai/DeepSeek-V4.1-Flash-1017",') for l in lines))
    check("metrics.build", any(l.startswith('ub950_build_info{version="') for l in lines))
    check("metrics.duty_eq", ("ub950_duty_cycle_ratio %.6f" % st.duty_locked(now_m)) in lines)
    check("metrics.content_type", "text/plain" in PROM_CONTENT_TYPE and "0.0.4" in PROM_CONTENT_TYPE)
    check("metrics.auth", auth_key_id(st, "Bearer " + key_m) == "unit" and auth_key_id(st, "Bearer wrong") is None and auth_key_id(st, None) is None)
    check("metrics.secret", key_m not in text and hashlib.sha256(key_m.encode()).hexdigest() not in text and "Authorization" not in text)

    # 13) JIT 预热缓存根环境推导（多根只读回退 + TileLang 单根）
    import tempfile
    with tempfile.TemporaryDirectory(prefix="ub950-warm-") as td:
        dg_dir = os.path.join(td, "deep_gemm")
        tl_dir = os.path.join(td, "tilelang")
        os.makedirs(dg_dir)
        os.makedirs(tl_dir)
        env_w = jit_warmup_env({"jit_warmup_root": td})
        check("warm.env.dg", env_w.get("DG_JIT_CACHE_DIR") == "/home/mch/.dj:" + dg_dir, repr(env_w))
        check("warm.env.tl", env_w.get("TILELANG_CACHE_DIR") == tl_dir, repr(env_w))
        check("warm.env.off", jit_warmup_env({"jit_warmup_root": ""}) == {})
        os.rmdir(tl_dir)
        env_dg = jit_warmup_env({"jit_warmup_root": td})
        check("warm.env.dg_only", "DG_JIT_CACHE_DIR" in env_dg and "TILELANG_CACHE_DIR" not in env_dg, repr(env_dg))
        check("warm.env.ep_untouched", "EP_JIT_CACHE_DIR" not in env_w)

    if failures:
        for f in failures:
            print("SELFTEST_FAIL " + f)
        print("UB950_API_SELFTEST verdict=FAIL failures=%d" % len(failures))
        return 1
    print("UB950_API_SELFTEST verdict=PASS cases=13")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to config JSON (see --print-example)")
    ap.add_argument("--print-example", action="store_true", help="print CONFIG_EXAMPLE and exit")
    ap.add_argument("--check-config", action="store_true", help="validate --config and exit")
    ap.add_argument("--selftest", action="store_true", help="run offline unit checks (no NPU / deepinfer import)")
    args = ap.parse_args()
    if args.print_example:
        print(json.dumps(CONFIG_EXAMPLE, ensure_ascii=False, indent=1))
        return 0
    if args.selftest:
        return selftest()
    if not args.config:
        ap.error("--config is required (or use --selftest / --print-example)")
    if args.check_config:
        cfg = load_config(args.config)
        print("UB950_API_CONFIG verdict=PASS ep=%d keys=%d listen=%s:%d tls=%s model=%s max_num_seqs=%d max_concurrent=%d max_model_len=%d max_output=%d duty=%s/%ss" % (
            cfg["ep"], len(cfg["keys"]), cfg["listen_host"], cfg["listen_port"], "on" if cfg.get("tls_cert") else "off", cfg["model_id"],
            cfg["max_num_seqs"], cfg["max_concurrent"], cfg["max_model_len"], cfg["max_output_tokens"], cfg["duty_cycle_max"],
            int(cfg["duty_window_seconds"])))
        return 0
    return launch(args.config)


if __name__ == "__main__":
    sys.exit(main())
