#!/usr/bin/env python3
"""Offline self-test for the `--direct` half of orchestrate_v41f_download.py.

Why this exists
---------------
`--direct` is the mode that fetched the last 37 GiB of the checkpoint, and its
risky parts -- resume markers, dropped unmarked tails, a SHA256 mismatch after
30+ minutes of transfer -- are exactly the parts that are expensive to reach
against the real hub.  Measuring them "for real" costs the external line budget
that the operator capped at 80 Mbps, and the interesting failures are the rare
ones: a killed process, a corrupted tail, a resume that silently restarts.

So this serves a *synthetic* checkpoint from 127.0.0.1 -- manifest and objects,
both through the same URL shape ModelScope uses -- and runs the real
orchestrator against it with `--direct --direct-base-url`.  Nothing here touches
the production destination, the astrill staging dir, or the network; it is the
same discipline as tools/segtest_v41f_download.sh, which does this for the
staged protocol.

Cases
-----
  T1  plain multi-chunk file + nested paths publish, and match byte for byte
  T2  a pre-seeded `.incoming` + marker resumes instead of re-fetching
  T3  SIGKILL mid-file: the unmarked tail is dropped, the re-run still verifies
  T4  corrupted bytes are never published; `fails` escalates and then resets base
  T5  a `.incoming` longer than its marker is truncated back to the marker
  T6  an oversized `.incoming` is discarded (no marker) or trimmed to the
      vouched prefix (marker), in the *production* call order where the reuse
      pass reads the file before direct_fetch() does
  T7  a zero-length blob publishes instead of crashing the failure path

Verdict line: `SELFTEST_DIRECT: PASS` / `... FAIL ...`.
"""
import argparse
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ORCH = os.path.join(HERE, "orchestrate_v41f_download.py")
SCRATCH = "/tmp/v41f-direct-selftest"
VERDICT = "SELFTEST_DIRECT"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def blob(seed, n):
    """Deterministic pseudo-random bytes, so a mismatch is always detectable."""
    out = bytearray()
    h = hashlib.sha256(seed.encode()).digest()
    while len(out) < n:
        h = hashlib.sha256(h).digest()
        out += h
    return bytes(out[:n])


class Hub(http.server.BaseHTTPRequestHandler):
    """A tiny ModelScope-shaped hub: /files plus Range-capable object GETs."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # keep the test output readable
        pass

    def _send(self, code, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Expected whenever the test SIGKILLs a client mid-transfer.
            pass

    def do_GET(self):
        st = self.server.state
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)

        if u.path.endswith("/files"):
            st["manifest_hits"] += 1
            self._send(200, json.dumps({"Data": {"Files": st["files"]}}).encode())
            return

        rel = (q.get("FilePath") or [""])[0]
        if rel not in st["objects"]:
            self._send(404, b"no such blob")
            return

        with st["lock"]:
            st["requests"] += 1
            idx = st["requests"]
            stall_at = st.get("stall_at")
        if stall_at and idx == stall_at:
            st["stalled"].set()
            st["release"].wait(30)

        data = st["objects"][rel]
        if rel in st.get("corrupt", ()):
            # Flip a byte in the *middle*, so a fetch that only checks length
            # still looks fine and only the whole-file SHA256 can catch it.
            d = bytearray(data)
            d[len(d) // 2] ^= 0xFF
            data = bytes(d)

        rng = self.headers.get("Range")
        if not rng:
            with st["lock"]:
                st["served"] += len(data)
            st["per_file"][rel] = st["per_file"].get(rel, 0) + len(data)
            self._send(200, data)
            return
        m = re.match(r"bytes=(\d+)-(\d*)$", rng.strip())
        if not m:
            self._send(416, b"bad range")
            return
        s = int(m.group(1))
        e = int(m.group(2)) if m.group(2) else len(data) - 1
        e = min(e, len(data) - 1)
        if s > e:
            self._send(416, b"bad range")
            return
        body = data[s:e + 1]
        with st["lock"]:
            st["served"] += len(body)
        st["per_file"][rel] = st["per_file"].get(rel, 0) + len(body)
        self._send(206, body, {"Content-Range": "bytes %d-%d/%d" % (s, e, len(data))})


class HubServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_hub(files, objects):
    st = {"files": files, "objects": objects, "served": 0, "requests": 0,
          "manifest_hits": 0, "per_file": {}, "lock": threading.Lock(),
          "stalled": threading.Event(), "release": threading.Event()}
    srv = HubServer(("127.0.0.1", 0), Hub)
    srv.state = st
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = "http://127.0.0.1:%d/api/v1/models/test/repo" % srv.server_address[1]
    return srv, st, base


def entry(path, data, served=None, sha256=None):
    return {"Name": os.path.basename(path), "Path": path, "Type": "blob",
            "Size": len(data if served is None else served),
            "Sha256": sha256 if sha256 is not None else sha(data)}


def run_orch(base, dest, extra=(), reuse_astrill=False):
    # reuse_astrill=True is the *production* shape: orchestrator_supervisor.sh
    # passes no --no-reuse-astrill, so reuse_astrill_prefix() reads (and may
    # rewrite) `.incoming` before direct_fetch() ever looks at it.  Testing only
    # the --no-reuse-astrill order is what let an order-dependent oversize bug
    # through the first version of this harness.
    cmd = [sys.executable, ORCH, "--direct"]
    if not reuse_astrill:
        cmd.append("--no-reuse-astrill")
    cmd += ["--direct-base-url", base, "--dest", dest,
            "--direct-parallel", "1", "--rate-mbps", "0",
            "--max-hours", "0.05"] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180)


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the scratch dir")
    args = ap.parse_args()

    failures = []

    def check(name, cond, detail=""):
        print("%-4s %s%s" % ("ok" if cond else "FAIL", name,
                             ("  -- " + detail) if detail else ""), flush=True)
        if not cond:
            failures.append(name)

    if os.path.exists(SCRATCH):
        shutil.rmtree(SCRATCH)
    os.makedirs(SCRATCH)

    # ---- objects: a multi-chunk file, a nested file, a tiny file -----------
    big = blob("big", 5 * 1024 * 1024 + 12345)     # not a chunk multiple
    nested = blob("nested", 4096)
    small = blob("small", 17)
    files = [entry("model-00001-of-00001.safetensors", big),
             entry("inference/model.py", nested),
             entry("config.json", small)]
    objects = {"model-00001-of-00001.safetensors": big,
               "inference/model.py": nested, "config.json": small}
    srv, st, base = start_hub(files, objects)

    # ---- T1: plain fetch ---------------------------------------------------
    d1 = os.path.join(SCRATCH, "t1")
    r = run_orch(base, d1, ["--chunk-bytes", str(1024 * 1024)])
    check("T1 verdict PASS", "V41F_DOWNLOAD PASS files=3/3" in r.stdout,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    check("T1 bytes identical",
          os.path.exists(os.path.join(d1, "model-00001-of-00001.safetensors"))
          and read(os.path.join(d1, "model-00001-of-00001.safetensors")) == big)
    check("T1 nested path written",
          read(os.path.join(d1, "inference/model.py")) == nested)
    check("T1 resume marker cleaned",
          not os.path.exists(os.path.join(d1, "model-00001-of-00001.safetensors.direct-resume")))
    check("T1 manifest came from the hub", st["manifest_hits"] >= 1)

    # ---- T2: a staged prefix + marker must resume, not re-fetch ------------
    d2 = os.path.join(SCRATCH, "t2")
    os.makedirs(d2)
    prefix = 2 * 1024 * 1024 + 777
    with open(os.path.join(d2, "model-00001-of-00001.safetensors.incoming"), "wb") as fh:
        fh.write(big[:prefix])
    with open(os.path.join(d2, "model-00001-of-00001.safetensors.direct-resume"), "w") as fh:
        json.dump({"base": prefix, "mark": prefix, "fails": 0}, fh)
    st["served"] = 0
    st["per_file"] = {}
    r = run_orch(base, d2, ["--chunk-bytes", str(1024 * 1024)])
    got = st["per_file"].get("model-00001-of-00001.safetensors", 0)
    check("T2 verdict PASS", "V41F_DOWNLOAD PASS files=3/3" in r.stdout,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    check("T2 did not re-fetch the prefix", got == len(big) - prefix,
          "served %d, expected %d" % (got, len(big) - prefix))
    check("T2 bytes identical",
          read(os.path.join(d2, "model-00001-of-00001.safetensors")) == big)

    # ---- T3: SIGKILL mid-file; the unmarked tail must not be trusted -------
    d3 = os.path.join(SCRATCH, "t3")
    os.makedirs(d3)
    st["stalled"].clear()
    st["release"].clear()
    st["requests"] = 0
    st["stall_at"] = 4          # 4th Range request blocks; parallel=1
    cmd = [sys.executable, ORCH, "--direct", "--no-reuse-astrill",
           "--direct-base-url", base, "--dest", d3, "--only", "safetensors",
           "--direct-parallel", "1", "--rate-mbps", "0",
           "--chunk-bytes", str(1024 * 1024), "--max-hours", "0.05"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stalled = st["stalled"].wait(30)
    check("T3 fetch reached the stall point", stalled)
    time.sleep(0.4)
    p.send_signal(signal.SIGKILL)
    p.wait(timeout=30)
    st["release"].set()
    st["stall_at"] = None
    inc = os.path.join(d3, "model-00001-of-00001.safetensors.incoming")
    have = os.path.getsize(inc) if os.path.exists(inc) else 0
    check("T3 partial file left behind", 0 < have < len(big), "have=%d" % have)
    r = run_orch(base, d3, ["--chunk-bytes", str(1024 * 1024)])
    check("T3 verdict PASS after resume", "V41F_DOWNLOAD PASS files=3/3" in r.stdout,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    check("T3 bytes identical after resume",
          read(os.path.join(d3, "model-00001-of-00001.safetensors")) == big)

    # ---- T4: corrupted bytes are never published, and fails escalates ------
    d4 = os.path.join(SCRATCH, "t4")
    st["corrupt"] = {"model-00001-of-00001.safetensors"}
    r1 = run_orch(base, d4, ["--chunk-bytes", str(1024 * 1024),
                             "--only", "safetensors"])
    final = os.path.join(d4, "model-00001-of-00001.safetensors")
    mk = final + ".direct-resume"
    check("T4 corrupt file not published", not os.path.exists(final))
    check("T4 verdict FAIL", "V41F_DOWNLOAD FAIL" in r1.stdout,
          r1.stdout.strip().splitlines()[-1] if r1.stdout else r1.stderr[-300:])
    m1 = json.load(open(mk))
    check("T4 first failure keeps base and escalates", m1["fails"] == 1 and m1["base"] == 0,
          json.dumps(m1))
    r2 = run_orch(base, d4, ["--chunk-bytes", str(1024 * 1024),
                             "--only", "safetensors"])
    m2 = json.load(open(mk))
    check("T4 second failure resets to zero", m2["fails"] == 2 and m2["base"] == 0,
          json.dumps(m2))
    check("T4 still not published", not os.path.exists(final))
    st["corrupt"] = set()
    r3 = run_orch(base, d4, ["--chunk-bytes", str(1024 * 1024),
                             "--only", "safetensors"])
    check("T4 recovers once the bytes are good", "V41F_DOWNLOAD PASS" in r3.stdout
          and read(final) == big)

    # ---- T5: a tail past the marker is dropped, not trusted ----------------
    d5 = os.path.join(SCRATCH, "t5")
    os.makedirs(d5)
    with open(os.path.join(d5, "model-00001-of-00001.safetensors.incoming"), "wb") as fh:
        fh.write(big[:prefix] + b"\x00" * 4096)     # 4 KiB nothing vouches for
    with open(os.path.join(d5, "model-00001-of-00001.safetensors.direct-resume"), "w") as fh:
        json.dump({"base": prefix, "mark": prefix, "fails": 0}, fh)
    r = run_orch(base, d5, ["--chunk-bytes", str(1024 * 1024), "--only", "safetensors"])
    check("T5 verdict PASS", "V41F_DOWNLOAD PASS" in r.stdout,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    check("T5 unmarked tail dropped", "dropping 4096 unmarked bytes" in r.stdout)
    check("T5 bytes identical", read(os.path.join(d5, "model-00001-of-00001.safetensors")) == big)

    # ---- T6: an oversized `.incoming` must not be trusted ------------------
    # Nothing the pipeline writes is longer than the file it assembles, so this
    # state is foreign.  Without a marker none of it is vouched for -> discard;
    # with a marker, only the vouched prefix survives.
    d6 = os.path.join(SCRATCH, "t6")
    os.makedirs(d6)
    with open(os.path.join(d6, "model-00001-of-00001.safetensors.incoming"), "wb") as fh:
        fh.write(b"\x00" * (len(big) + 4096))
    st["per_file"] = {}
    r = run_orch(base, d6, ["--chunk-bytes", str(1024 * 1024), "--only", "safetensors"],
                 reuse_astrill=True)
    got = st["per_file"].get("model-00001-of-00001.safetensors", 0)
    check("T6 oversize without marker discarded, whole file re-fetched", got == len(big),
          "served %d, expected %d" % (got, len(big)))
    check("T6 verdict PASS", "V41F_DOWNLOAD PASS" in r.stdout,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    check("T6 bytes identical",
          os.path.exists(os.path.join(d6, "model-00001-of-00001.safetensors"))
          and read(os.path.join(d6, "model-00001-of-00001.safetensors")) == big)

    d6b = os.path.join(SCRATCH, "t6b")
    os.makedirs(d6b)
    with open(os.path.join(d6b, "model-00001-of-00001.safetensors.incoming"), "wb") as fh:
        fh.write(big[:prefix] + b"\x00" * (len(big) + 4096 - prefix))
    with open(os.path.join(d6b, "model-00001-of-00001.safetensors.direct-resume"), "w") as fh:
        json.dump({"base": prefix, "mark": prefix, "fails": 0}, fh)
    st["per_file"] = {}
    r = run_orch(base, d6b, ["--chunk-bytes", str(1024 * 1024), "--only", "safetensors"],
                 reuse_astrill=True)
    got = st["per_file"].get("model-00001-of-00001.safetensors", 0)
    check("T6b oversize with marker keeps only the vouched prefix",
          got == len(big) - prefix, "served %d, expected %d" % (got, len(big) - prefix))
    check("T6b verdict PASS", "V41F_DOWNLOAD PASS" in r.stdout,
          r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    check("T6b bytes identical",
          os.path.exists(os.path.join(d6b, "model-00001-of-00001.safetensors"))
          and read(os.path.join(d6b, "model-00001-of-00001.safetensors")) == big)

    # ---- T7: a zero-length blob must publish, not crash the failure path ----
    # A 0-byte entry never creates an `.incoming`; before the fix the failure
    # branch then opened a path that did not exist, and -- because the
    # supervisor restarts a non-zero exit forever -- that file never finished.
    d7 = os.path.join(SCRATCH, "t7")
    empty = entry("empty.bin", b"")
    st["files"] = files + [empty]
    st["objects"]["empty.bin"] = b""
    try:
        r = run_orch(base, d7, ["--only", "empty"], reuse_astrill=True)
        check("T7 verdict PASS", "V41F_DOWNLOAD PASS files=1/1" in r.stdout,
              r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
        check("T7 zero-length file published",
              os.path.exists(os.path.join(d7, "empty.bin"))
              and os.path.getsize(os.path.join(d7, "empty.bin")) == 0)
        check("T7 no crash traceback", "Traceback" not in r.stderr, r.stderr[-300:])
    finally:
        st["files"] = files
        st["objects"].pop("empty.bin", None)

    srv.shutdown()
    if not args.keep:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    if failures:
        print("%s: FAIL (%d) %s" % (VERDICT, len(failures), ", ".join(failures)), flush=True)
        return 1
    print("%s: PASS (T1..T7)" % VERDICT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
