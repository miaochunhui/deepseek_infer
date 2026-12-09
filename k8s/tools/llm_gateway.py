#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""llm_gateway.py -- public front door for the h3c v41f OpenAI-compatible service (stdlib only, Python >= 3.8).

Why this exists
---------------
OpenRouter's provider form asks for (a) a public OpenAI-compatible base URL (root of the chat
completions endpoint), (b) a public "Models API URL" that they poll for the model list, and an API
key. The h3c service itself is a ClusterIP-only SGLang server with no authentication and with
diagnostic endpoints (/get_server_info, /metrics, ...) that must never be public. This gateway is the
only thing exposed; it authenticates buyers, proxies exactly three routes, bounds external traffic
(so outside demand cannot run the shared GPU pool / rack power without limit) and logs access
metadata only (never bodies, prompts or Authorization).

Routes (everything else -> 404 JSON):
  GET  /healthz               anonymous  -> 200 {"ok":true} if upstream /health answers within 2 s, else 503
  GET  /v1/models             anonymous  -> proxied upstream verbatim (OpenRouter Models API URL)
  POST /v1/chat/completions   Bearer key -> model alias rewritten to the upstream model, output clamp,
                              concurrency cap, optional sliding-window duty-cycle cap, streaming relayed
                              unbuffered (SSE re-chunked).

Config (JSON, see CONFIG_EXAMPLE below / --print-example): keys are stored as sha256 only.

Run:  python3 llm_gateway.py --config /opt/llm-gateway/config.json
Test: python3 llm_gateway.py --config ... --listen 127.0.0.1:18080     (override listen address)
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import re
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

VERSION = "llmgw/1"
# OpenRouter-internal request fields that are consumed by OpenRouter and must not reach a provider.
STRIP_FIELDS = ("provider", "transforms", "models", "route", "plugins")
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
               "transfer-encoding", "upgrade", "content-length", "host", "authorization", "accept-encoding"}

CONFIG_EXAMPLE = {
    "listen_host": "0.0.0.0",
    "listen_port": 30080,
    "upstream": "http://10.107.53.18:8082",
    "upstream_model": "deepseek-v4.1-flash",
    "model_regex": r"^(?:[A-Za-z0-9_.-]+/)?deepseek-v4\.1-flash(?:-1017)?$",
    "keys": [{"id": "openrouter", "sha256": "<sha256 hex of the bearer key>"}],
    "advertised_max_model_len": None,
    "max_concurrent": 8,
    "max_output_tokens": 8192,
    "max_body_bytes": 4 * 1024 * 1024,
    "duty_cycle_max": None,
    "duty_window_seconds": 300.0,
    "retry_after_seconds": 10,
    "upstream_connect_timeout": 10.0,
    "upstream_read_timeout": 900.0,
}


def now_ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)


def oai_error(message: str, err_type: str, code: str) -> bytes:
    return json.dumps({"error": {"message": message, "type": err_type, "param": None, "code": code}},
                      ensure_ascii=False).encode("utf-8")


class Limits:
    """Concurrency + optional sliding-window duty-cycle admission control (process-wide)."""

    def __init__(self, cfg: dict):
        self.max_concurrent = int(cfg["max_concurrent"])
        self.duty_max = cfg.get("duty_cycle_max")
        self.window = float(cfg.get("duty_window_seconds") or 300.0)
        self.lock = threading.Lock()
        self.active = 0
        self.intervals: list[list] = []  # [start, end_or_None]

    def busy_fraction(self, now: float) -> float:
        lo = now - self.window
        busy = 0.0
        for start, end in self.intervals:
            e = now if end is None else end
            a, b = max(start, lo), min(e, now)
            if b > a:
                busy += b - a
        return busy / self.window

    def acquire(self, now: float):
        with self.lock:
            self.intervals = [iv for iv in self.intervals if iv[1] is None or iv[1] >= now - self.window]
            if self.active >= self.max_concurrent:
                return None, "concurrency_cap"
            if self.duty_max is not None and self.busy_fraction(now) >= float(self.duty_max):
                return None, "duty_cycle_cap"
            self.active += 1
            iv = [now, None]
            self.intervals.append(iv)
            return iv, "ok"

    def release(self, iv, now: float) -> None:
        with self.lock:
            if iv is not None and iv[1] is None:
                iv[1] = now
            self.active = max(0, self.active - 1)


class Gateway:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        up = urlsplit(cfg["upstream"])
        if up.scheme != "http":
            raise SystemExit("FATAL upstream must be http://host:port")
        self.up_host, self.up_port = up.hostname, up.port or 80
        self.up_prefix = up.path.rstrip("/")
        self.model_re = re.compile(cfg["model_regex"])
        self.keys = {}
        for k in cfg["keys"]:
            kid, digest = str(k.get("id") or "key"), str(k.get("sha256") or "").lower()
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise SystemExit("FATAL key %r: sha256 hex (64) required" % kid)
            self.keys[digest] = kid
        self.limits = Limits(cfg)
        self.t0 = time.time()

    def authenticate(self, header: str | None) -> str | None:
        if not header or not header.startswith("Bearer "):
            return None
        token = header[7:].strip()
        if not token:
            return None
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        # constant-time compare against every configured digest (do not leak which key matched early)
        matched = None
        for known, kid in self.keys.items():
            if hmac.compare_digest(digest, known):
                matched = kid
        return matched


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = VERSION
    gateway: Gateway = None  # set by make_server
    quiet_paths = ("/healthz",)

    # ---- low level helpers -------------------------------------------------------------------
    def log_message(self, fmt, *args):  # silence default stderr access log; we emit our own line
        return

    def emit(self, t0, status, outcome, extra=""):
        line = "LLM_GW ts=%.3f client=%s method=%s path=%s status=%s outcome=%s dur_ms=%d%s" % (
            time.time(), self._client(), self.command, self.path.split("?", 1)[0][:120], status, outcome, now_ms(t0), extra)
        print(line, flush=True)

    def _client(self):
        try:
            return self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For", "").split(",")[-1].strip() or self.client_address[0]
        except Exception:  # noqa: BLE001
            return self.client_address[0] if self.client_address else "-"

    def _send_json(self, status, body: bytes, extra_headers=None, rid=""):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Request-Id", rid or uuid.uuid4().hex)
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def _up_conn(self, timeout):
        g = self.gateway
        conn = http.client.HTTPConnection(g.up_host, g.up_port, timeout=float(g.cfg["upstream_connect_timeout"]))
        conn.connect()
        conn.sock.settimeout(float(timeout))
        return conn

    # ---- routes ------------------------------------------------------------------------------
    def do_GET(self):
        t0 = time.time()
        path = self.path.split("?", 1)[0]
        g = self.gateway
        if path == "/healthz":
            ok = self._upstream_health()
            body = json.dumps({"ok": ok, "gateway": VERSION, "upstream": g.up_prefix or "/", "ts": round(time.time(), 3)}).encode()
            self._send_json(200 if ok else 503, body)
            self.emit(t0, 200 if ok else 503, "health", " upstream_ok=%d" % int(ok))
            return
        if path == "/v1/models":
            try:
                conn = self._up_conn(15.0)
                conn.request("GET", g.up_prefix + "/v1/models", headers={"Accept": "application/json", "User-Agent": VERSION})
                resp = conn.getresponse()
                data = resp.read(1024 * 1024 + 1)
                conn.close()
                if resp.status != 200 or len(data) > 1024 * 1024:
                    raise RuntimeError("upstream status %s" % resp.status)
                adv = g.cfg.get("advertised_max_model_len")
                if adv:
                    doc = json.loads(data.decode("utf-8"))
                    for item in doc.get("data", []):
                        if isinstance(item, dict) and "max_model_len" in item:
                            item["max_model_len"] = int(adv)
                    data = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self._send_json(200, data)
                self.emit(t0, 200, "models_public", " bytes=%d" % len(data))
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, oai_error("models endpoint unavailable", "api_error", "upstream_unavailable"))
                self.emit(t0, 502, "models_public", " err=%s" % type(exc).__name__)
            return
        if path in ("/v1/chat/completions", "/v1/models/"):
            self._send_json(405, oai_error("method not allowed", "invalid_request_error", "method_not_allowed"))
            self.emit(t0, 405, "method_not_allowed")
            return
        self._send_json(404, oai_error("not found", "invalid_request_error", "not_found"))
        self.emit(t0, 404, "not_found")

    def do_PUT(self):
        self._not_supported()

    do_DELETE = do_PATCH = do_PUT

    def _not_supported(self):
        t0 = time.time()
        self._send_json(405, oai_error("method not allowed", "invalid_request_error", "method_not_allowed"))
        self.emit(t0, 405, "method_not_allowed")

    def _upstream_health(self) -> bool:
        try:
            conn = self._up_conn(2.0)
            conn.request("GET", self.gateway.up_prefix + "/health", headers={"User-Agent": VERSION})
            resp = conn.getresponse()
            resp.read(1024)
            conn.close()
            return resp.status == 200
        except Exception:  # noqa: BLE001
            return False

    def do_POST(self):
        t0 = time.time()
        g = self.gateway
        path = self.path.split("?", 1)[0]
        rid = uuid.uuid4().hex
        if path != "/v1/chat/completions":
            self._send_json(404, oai_error("not found", "invalid_request_error", "not_found"), rid=rid)
            self.emit(t0, 404, "not_found")
            return
        key_id = g.authenticate(self.headers.get("Authorization"))
        if not key_id:
            self._send_json(401, oai_error("missing or invalid API key", "authentication_error", "invalid_api_key"),
                            {"WWW-Authenticate": 'Bearer realm="ai4everyone-llm"'}, rid=rid)
            self.emit(t0, 401, "auth_failed")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(411, oai_error("Content-Length required", "invalid_request_error", "length_required"), rid=rid)
            self.emit(t0, 411, "length_required", " key=%s" % key_id)
            return
        if length < 0 or length > int(g.cfg["max_body_bytes"]):
            self._send_json(413, oai_error("request body too large", "invalid_request_error", "request_too_large"), rid=rid)
            self.emit(t0, 413, "too_large", " key=%s bytes=%d" % (key_id, length))
            return
        raw = self.rfile.read(length)
        extra = " key=%s in_bytes=%d rid=%s" % (key_id, length, rid[:8])
        try:
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("not an object")
        except Exception:  # noqa: BLE001
            self._send_json(400, oai_error("request body must be a JSON object", "invalid_request_error", "invalid_json"), rid=rid)
            self.emit(t0, 400, "bad_json", extra)
            return
        model = body.get("model", "")
        if not isinstance(model, str) or not g.model_re.match(model):
            self._send_json(404, oai_error("model %r is not served here" % (model,), "invalid_request_error", "model_not_found"), rid=rid)
            self.emit(t0, 404, "bad_model", extra + " model=%s" % str(model)[:80])
            return
        stream = bool(body.get("stream", False))
        cap = int(g.cfg["max_output_tokens"])
        for field in ("max_tokens", "max_completion_tokens"):
            val = body.get(field)
            if field == "max_tokens" or field in body:
                if val is None:
                    body[field] = cap
                elif not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    self._send_json(400, oai_error("%s must be a positive integer" % field, "invalid_request_error", "invalid_max_tokens"), rid=rid)
                    self.emit(t0, 400, "bad_max_tokens", extra)
                    return
                elif val > cap:
                    body[field] = cap
        if "max_tokens" not in body and "max_completion_tokens" not in body:
            body["max_tokens"] = cap
        for field in STRIP_FIELDS:
            body.pop(field, None)
        out_model = g.cfg["upstream_model"]
        body["model"] = out_model
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        extra += " model_in=%s out=%s stream=%d max_tokens=%s" % (model[:60], out_model, int(stream), body.get("max_tokens", body.get("max_completion_tokens")))

        iv, why = g.limits.acquire(time.time())
        if iv is None:
            ra = str(int(g.cfg.get("retry_after_seconds") or 10))
            self._send_json(429, oai_error("gateway is at capacity (%s); retry later" % why, "rate_limit_error", why),
                            {"Retry-After": ra}, rid=rid)
            self.emit(t0, 429, why, extra + " active=%d" % g.limits.active)
            return
        conn = None
        upstream_started = False
        try:
            try:
                conn = self._up_conn(g.cfg["upstream_read_timeout"])
                hdrs = {"Content-Type": "application/json", "User-Agent": VERSION, "X-Request-Id": rid,
                        "Accept": "text/event-stream" if stream else "application/json"}
                conn.request("POST", g.up_prefix + "/v1/chat/completions", body=payload, headers=hdrs)
                resp = conn.getresponse()
            except (socket.timeout, TimeoutError):
                self._send_json(504, oai_error("upstream timeout", "api_error", "upstream_timeout"), rid=rid)
                self.emit(t0, 504, "upstream_timeout", extra)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, oai_error("upstream unavailable", "api_error", "upstream_unavailable"), rid=rid)
                self.emit(t0, 502, "upstream_unavailable", extra + " err=%s" % type(exc).__name__)
                return
            upstream_started = True
            self._relay(resp, rid)
            self.emit(t0, resp.status, "ok" if resp.status == 200 else "upstream_status_%s" % resp.status, extra)
        except (BrokenPipeError, ConnectionResetError, socket.timeout) as exc:
            self.emit(t0, 499, "client_gone_or_timeout", extra + " err=%s" % type(exc).__name__)
            self.close_connection = True
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
            g.limits.release(iv, time.time())

    def _relay(self, resp: http.client.HTTPResponse, rid: str):
        """Relay the upstream response unbuffered. Chunked upstream bodies are re-chunked to the client."""
        ctype = resp.getheader("Content-Type", "application/json")
        clen = resp.getheader("Content-Length")
        cache = resp.getheader("Cache-Control")
        self.send_response(resp.status)
        self.send_header("Content-Type", ctype)
        if cache:
            self.send_header("Cache-Control", cache)
        self.send_header("X-Request-Id", rid)
        if clen is not None and not resp.getheader("Transfer-Encoding"):
            self.send_header("Content-Length", clen)
            self.end_headers()
            remaining = int(clen)
            while remaining > 0:
                chunk = resp.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                remaining -= len(chunk)
            return
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(1024)
            if not chunk:
                break
            self.wfile.write(b"%X\r\n" % len(chunk) + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def make_server(cfg: dict) -> ThreadingHTTPServer:
    Handler.gateway = Gateway(cfg)
    srv = ThreadingHTTPServer((cfg["listen_host"], int(cfg["listen_port"])), Handler)
    srv.daemon_threads = True
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=False, help="gateway JSON config")
    ap.add_argument("--listen", default="", help="override listen_host:listen_port (e.g. 127.0.0.1:18080)")
    ap.add_argument("--print-example", action="store_true", help="print an example config and exit")
    ap.add_argument("--selftest", action="store_true", help="config/limits self-test without network")
    args = ap.parse_args(argv)
    if args.print_example:
        print(json.dumps(CONFIG_EXAMPLE, ensure_ascii=False, indent=1))
        return 0
    if args.selftest:
        lim = Limits({"max_concurrent": 2, "duty_cycle_max": 0.2, "duty_window_seconds": 10.0})
        a, w1 = lim.acquire(0.0)
        b, w2 = lim.acquire(0.1)
        c, w3 = lim.acquire(0.2)
        lim.release(a, 0.3)
        lim.release(b, 0.4)
        ok1 = (a is not None and b is not None and c is None and w3 == "concurrency_cap")
        lim2 = Limits({"max_concurrent": 8, "duty_cycle_max": 0.2, "duty_window_seconds": 10.0})
        x, _ = lim2.acquire(100.0)
        lim2.release(x, 103.0)          # 3 busy seconds inside a 10 s window = 30% > 20%
        y, wy = lim2.acquire(104.0)
        z, _ = lim2.acquire(113.5)      # window [103.5,113.5] no longer contains the busy interval
        ok2 = (x is not None and y is None and wy == "duty_cycle_cap" and z is not None)
        kw = Limits({"max_concurrent": 4})
        k1, _ = kw.acquire(0.0)
        release_ok = True
        kw.release(k1, 300.0)
        k2, _ = kw.acquire(301.0)
        ok3 = (k1 is not None and k2 is not None and len(kw.intervals) == 2)
        print("LLM_GATEWAY_SELFTEST verdict=%s checks=3 failed=%d" % ("PASS" if (ok1 and ok2 and ok3) else "FAIL", [ok1, ok2, ok3].count(False)))
        return 0 if (ok1 and ok2 and ok3) else 1
    if not args.config:
        ap.error("--config required")
    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    if args.listen and ":" in args.listen:
        host, port = args.listen.rsplit(":", 1)
        cfg["listen_host"], cfg["listen_port"] = host, int(port)
    srv = make_server(cfg)
    stop = threading.Event()

    def _term(*_):
        stop.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    print("LLM_GW_START %s listen=%s:%s upstream=%s model=%s keys=%d max_concurrent=%s max_output_tokens=%s duty_cycle_max=%s" % (
        VERSION, cfg["listen_host"], cfg["listen_port"], cfg["upstream"], cfg["upstream_model"],
        len(srv.RequestHandlerClass.gateway.keys), cfg["max_concurrent"], cfg["max_output_tokens"], cfg.get("duty_cycle_max")), flush=True)
    try:
        srv.serve_forever(poll_interval=0.25)
    finally:
        srv.server_close()
        print("LLM_GW_STOP ts=%.3f" % time.time(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
