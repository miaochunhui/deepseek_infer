#!/usr/bin/env python3
"""Drive the V4.1-Flash weight download: stage on astrill, pull to hadoop6.

Topology, and why it is shaped this way
---------------------------------------
**2026-09-14 correction**: the premise this file opened with -- "hadoop6 cannot
reach ModelScope (the shell egress policy proxy 403s it)" -- was measured
false.  From hadoop6 with no proxy: the hub answers 302 in 0.23 s, the file
listing comes back 200 with the same 89 files, and a real Range request is
served 206 by the domestic CDN `cdn-lfs-cn-1.modelscope.cn` at 4.98 MB/s on one
connection and 6.69 MB/s on eight.  The astrill route, meanwhile, is a *detour
out of the country* in front of a domestic source: `0.0.0.0/1` + `128.0.0.0/1
via tun0` put a 217 ms VPN in the way and cap it at 12-30 Mbps.  Hence two modes:

  * **default (staged)**: fetch on astrill, drain finished pieces across the
    LAN to 3FS.  This is the original design and is what the
    `.drained` / `.seg<i>of<k>` protocol below implements;
  * **`--direct`**: fetch from hadoop6 itself, with astrill out of the byte
    path entirely.  Chosen by the operator 2026-09-14 for the tail of this
    download; it still recovers bytes astrill already staged, over the LAN.

The relative numbers that motivated the original shape still hold, which is why
the staged mode is kept rather than deleted:

  * relaying the HTTP fetch through `ssh -L` measured ~3.7 Mbps;
  * fetching natively on astrill measured ~80 Mbps;
  * astrill -> hadoop6 bulk `ssh` measured 112 MB/s.

astrill's volume is 98 GB total and ~79 GB free at its very best, hence the
stage-and-drain loop: astrill fills up, this side empties it, the stager blocks
on free space rather than failing.

Segments, and who decides what
------------------------------
The two engram shards are 101.5 GB (94.6 GiB) *each* -- larger than astrill's
whole filesystem, so "stage then drain" cannot work for them and the first
version of this pipeline would have stalled forever on them, silently, hours
in.  The stager therefore cuts any oversized file into pieces of at most
`--segment-bytes` and announces each as `<path>.seg<i>of<k>.ready` (k == 1 for
files that fit, so both cases run the same code here).  This side appends the
pieces in order into `<dest>/<path>.incoming`, tells the stager how many pieces
it has taken (`<path>.drained`, so a restarted stager resumes instead of
refetching 94 GiB), and only after the last piece verifies size + SHA256 of the
whole assembled file does it rename into place and answer `<path>.done`.

Every shard is SHA256-verified twice (on astrill after fetch -- for k == 1
only, a piece in isolation has no manifest hash -- and here after assembly), so
a truncated or interleaved transfer cannot be mistaken for a complete weight
file.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

SSH = ["sudo", "-n", "-u", "infra", "ssh", "-o", "StrictHostKeyChecking=no",
       "-o", "BatchMode=yes", "infra@astrill"]
REMOTE_DIR = "/var/tmp/v41f-stage"
SEG_BYTES = 20 * 1024**3

# ---- direct mode (hadoop6 fetches from ModelScope itself) -----------------
MS_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
MS_BASE = "https://www.modelscope.cn/api/v1/models/" + MS_REPO + "/repo"
MS_UA = {"User-Agent": "infra-agent"}
# 64 MiB per Range request, 8 in flight: the shape the 2026-09-14 probe
# actually measured (8 x 16 MiB sustained 6.69 MB/s = 53.5 Mbps).  Do not raise
# `--direct-parallel` without a fresh measurement -- the external line is
# budgeted at 80 Mbps and this box's egress is shared with the whole session.
DIRECT_CHUNK_BYTES = 64 * 1024**2
# How much in-order data may sit in RAM before it is forced to disk *and* the
# resume marker advanced.  Bounds what a crash can cost: with the marker written
# only at the end of a 37 GiB file, every restart would re-fetch all of it.
DIRECT_FSYNC_BYTES = 256 * 1024**2
# The weights live on 3FS, which is what the serving pods mount.  The old
# default (/data/k8s/v41f-weights) is the 30 GB frozen rollback anchor owned by
# another account: pointing a full run at it fails on the first write and then
# spins until --max-hours, so the 3FS tree is the default and main() refuses a
# destination this account cannot write.
DEFAULT_DEST = "/3fs/research3fs/data/deepseek-v41-flash-serving/weights"

# How many times this driver will restart a dead stager before giving up.  Each
# restart re-computes the worklist from what is actually on the destination, so
# retries resume rather than restart; the cap only exists so a permanently
# broken file cannot spin forever.
MAX_STAGER_RESTARTS = 6


def sh(cmd, timeout=None, check=False):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" % (p.returncode, " ".join(cmd), p.stderr[-2000:]))
    return p


def remote(cmd, timeout=None, check=False):
    return sh(SSH + [cmd], timeout=timeout, check=check)


def sha256_of(path, block=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(block), b""):
            h.update(b)
    return h.hexdigest()


def fetch_manifest():
    """Ask astrill for the hub file list (the staged path's manifest source)."""
    script = r'''
import json, urllib.request
u = "https://www.modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4.1-Flash/repo/files?Revision=master&Recursive=true"
raw = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "infra-agent"}), timeout=120).read()
print(json.dumps(json.loads(raw)))
'''
    p = remote("python3 - <<'PYEOF'\n" + script + "\nPYEOF", timeout=240, check=True)
    return parse_manifest(json.loads(p.stdout.strip().splitlines()[-1]))


_VERIFIED = set()
# Persistent verification cache, keyed by manifest path.  Hashing the whole
# checkpoint on every orchestrator start costs ~38 minutes for 280 GiB (measured
# 2026-09-14) and a restart is exactly when the operator is already waiting; the
# only thing that makes the hash necessary is not knowing whether the file on disk
# is still the one that was verified.  A file is only ever created here by
# os.replace() from a fully verified `.incoming`, so (size, mtime_ns) plus the
# manifest sha it was verified against is enough to re-establish that.
_VERIFY_CACHE = {}
_VERIFY_CACHE_DEST = None


def load_verify_cache(dest):
    global _VERIFY_CACHE, _VERIFY_CACHE_DEST
    _VERIFY_CACHE_DEST = dest
    try:
        with open(os.path.join(dest, ".verify-cache.json")) as fh:
            _VERIFY_CACHE = json.load(fh)
    except Exception:
        _VERIFY_CACHE = {}
    return _VERIFY_CACHE


def save_verify_cache():
    if not _VERIFY_CACHE_DEST:
        return
    p = os.path.join(_VERIFY_CACHE_DEST, ".verify-cache.json")
    tmp = p + ".tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump(_VERIFY_CACHE, fh)
        os.replace(tmp, p)
    except Exception:
        pass  # a cache that cannot be written only costs time, never correctness


def remember_verified(dest, rel, expected_sha):
    """Record a file we just verified (by hashing, or by having assembled it)."""
    p = os.path.join(dest, rel)
    try:
        st = os.stat(p)
    except OSError:
        return
    _VERIFY_CACHE[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                          "sha256": expected_sha, "manifest_sha": expected_sha}
    save_verify_cache()


def local_status(entry, dest):
    """Status of one file, hashing at most once per run (or per machine, via the cache).

    Hashing every file on every poll would re-read the whole 475 GiB checkpoint
    every few seconds -- enough disk traffic to starve the transfer it is
    supposed to be watching.  A path that has been verified once is cached in
    memory; across runs the on-disk cache above avoids re-hashing at all.
    """
    p = os.path.join(dest, entry["path"])
    if entry["path"] in _VERIFIED:
        return "ok"
    if not os.path.exists(p):
        return "missing"
    st = os.stat(p)
    if st.st_size != entry["size"]:
        return "size"
    rec = _VERIFY_CACHE.get(entry["path"])
    if (rec and rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns
            and rec.get("manifest_sha") == entry["sha256"]
            and rec.get("sha256") == entry["sha256"]):
        _VERIFIED.add(entry["path"])
        return "ok"
    if entry["sha256"]:
        h = sha256_of(p)
        if h != entry["sha256"]:
            return "sha"
        remember_verified(dest, entry["path"], h)
    _VERIFIED.add(entry["path"])
    return "ok"


def push_file(local, remote_path):
    with open(local, "rb") as fh:
        p = subprocess.run(SSH + ["cat > " + remote_path], stdin=fh,
                           capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("push failed: %s" % p.stderr[-500:])


def stager_running(remote_dir):
    """True/False, or None when the probe itself could not be trusted.

    None must never be read as "not running": ensure_stager would then start a
    second stager against the same staging dir, and two stagers sharing one
    `.part` file corrupt each other's chunk journals.  The `[y]` keeps pgrep
    from matching its own command line, and --dest anchors the pattern so a
    scratch test in another directory cannot be mistaken for production.
    """
    pat = "astrill_stage.p[y] .*--dest %s" % remote_dir
    p = sh(SSH + ["pgrep -f %s >/dev/null && echo RUNNING || echo IDLE"
                  % shlex.quote(pat)], timeout=60)
    if "RUNNING" in p.stdout:
        return True
    if "IDLE" in p.stdout:
        return False
    return None


def ensure_stager(args, manifest):
    """Start a stager if none is running, with the *current* remaining worklist.

    The worklist must be recomputed here, not reused: the stager only knows the
    snapshot it was launched with, so a relaunch after it died has to be told
    what the pull side is still missing -- otherwise it would refetch shards
    that are already verified on the destination.
    """
    running = stager_running(args.remote_dir)
    if running is None:
        print("cannot tell whether a stager is running (probe failed); "
              "refusing to start a second one", flush=True)
        return False
    if running:
        print("stager already running on astrill; attaching to it", flush=True)
        return False
    todo = [f for f in manifest if local_status(f, args.dest) != "ok"]
    if not todo:
        return False

    remote("mkdir -p %s" % args.remote_dir, timeout=120)
    # Clear verdict markers left by an earlier incarnation for the files we are
    # about to ask for.  `.done` for a file the destination does not actually
    # have would make the fresh stager skip it entirely, and a stale `.failed`
    # would be read as this attempt's verdict.  `.drained` is deliberately NOT
    # touched: it is the resume counter, and clearing it would throw away every
    # piece already appended on this side.
    stale = []
    for f in todo:
        for suffix in (".done", ".failed"):
            stale.append(shlex.quote(os.path.join(args.remote_dir, f["path"]) + suffix))
    if stale:
        remote("rm -f " + " ".join(stale), timeout=120)

    this_dir = os.path.dirname(os.path.abspath(__file__))
    push_file(os.path.join(this_dir, "astrill_stage.py"), args.remote_dir + "/astrill_stage.py")
    p = subprocess.run(SSH + ["cat > " + args.remote_dir + "/worklist.json"], input=json.dumps(todo),
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("worklist push failed: %s" % p.stderr[-500:])

    # Launch detached.  A bare `cmd &` over ssh keeps the channel open until the
    # background process exits, so stdin, stdout and stderr must all be
    # redirected and the shell told to leave; and ssh's exit status across that
    # detach is not trustworthy (it reports 255 for a detach that plainly
    # worked), so liveness comes from a separate pgrep, never from the launch's
    # return code.
    launch = (
        "cd {d} && setsid nohup python3 astrill_stage.py --worklist worklist.json "
        "--dest {d} --parallel {p} --rate-mbps {r:g} --segment-bytes {s} "
        "</dev/null > {d}/stage.log 2>&1 & "
        "sleep 2; echo LAUNCH_DONE"
    ).format(d=args.remote_dir, p=args.parallel, r=args.rate_mbps, s=args.segment_bytes)
    try:
        remote(launch, timeout=45)
    except subprocess.TimeoutExpired:
        pass
    for _ in range(12):
        if stager_running(args.remote_dir) is True:
            print("stager started on astrill", flush=True)
            return True
        time.sleep(5)
    raise RuntimeError("stager did not start on astrill")


def parse_marker(rel_marker, manifest):
    """`model-x.safetensors.seg2of5` -> (entry, 2, 5); None if unrecognised."""
    m = re.match(r"^(?P<path>.+)\.seg(?P<i>\d+)of(?P<k>\d+)$", rel_marker)
    if not m:
        return None
    entry = next((f for f in manifest if f["path"] == m.group("path")), None)
    if entry is None:
        return None
    i, k = int(m.group("i")), int(m.group("k"))
    if not (1 <= i <= k):
        return None
    return entry, i, k


def acquire_lock(dest):
    """One puller per destination, enforced in code rather than by convention.

    Two pullers sharing a destination interleave appends into the same
    `<path>.incoming`, and nothing in the piece protocol can tell them apart:
    each truncates the other's work and the whole-file SHA256 fails only at the
    very end of a 94 GiB file.  The supervisor can be started twice by mistake
    (it was, while testing this), so the guard belongs here.
    """
    path = os.path.join(tempfile.gettempdir(), "v41f-orchestrate-%s.lock"
                        % hashlib.sha1(dest.encode()).hexdigest()[:12])
    fh = open(path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    fh.write("%d\n" % os.getpid())
    fh.flush()
    return fh


def seg_len_of(size, k):
    return -(-size // k)


def pull_segment(entry, i, k, args, counters):
    """Append piece i (of k) of one file; verify + publish it when it is last.

    Returns "done" (file completed), "progress" (piece appended), "wait"
    (nothing to do yet) or "fail" (this piece/assembly was rejected).
    """
    rel, size = entry["path"], entry["size"]
    seg_len = seg_len_of(size, k)
    off = (i - 1) * seg_len
    length = min(seg_len, size - off)
    want_len = off + length
    segfile = "%s/%s.seg%dof%d" % (args.remote_dir, rel, i, k)
    marker = segfile + ".ready"
    final = "%s/%s" % (args.remote_dir, rel)
    dest_path = os.path.join(args.dest, rel)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp = dest_path + ".incoming"

    cur = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if local_status(entry, args.dest) == "ok":
        # The file is already fully assembled.  A marker can survive a crash in
        # the window between the rename and the cleanup, and without this guard
        # that stale marker would send us re-pulling 94 GiB into a fresh
        # `.incoming` for a file we already have.
        remote("rm -f %s.drained; touch %s.done; rm -f %s %s"
               % (shlex.quote(final), shlex.quote(final),
                  shlex.quote(marker), shlex.quote(segfile)), timeout=60)
        print("[already] %s (destination verified)" % rel, flush=True)
        return "wait"
    if cur == want_len:
        # Appended before a crash, between the append and the cleanup.  A
        # zero-length blob has no bytes to append and so no file to append them
        # to; create it, or the verification below would stat a missing path.
        if not os.path.exists(tmp):
            open(tmp, "ab").close()
    elif cur >= off:
        if cur != off:
            with open(tmp, "r+b") as fh:
                fh.truncate(off)  # drop a half-written piece
        try:
            with open(tmp, "ab") as out:
                proc = subprocess.run(SSH + ["cat " + shlex.quote(segfile)],
                                      stdout=out, stderr=subprocess.PIPE,
                                      timeout=args.segment_timeout)
                # Flush to disk *before* the drained count is published: that
                # count is what lets a restarted stager skip pieces, so bytes
                # that only exist in this host's page cache must not be counted.
                out.flush()
                os.fsync(out.fileno())
        except subprocess.TimeoutExpired:
            print("  timeout after %ds pulling %s piece %d/%d (will retry)"
                  % (args.segment_timeout, rel, i, k), flush=True)
            with open(tmp, "r+b") as fh:
                fh.truncate(off)
            return "wait"
        except Exception as exc:  # noqa: BLE001
            print("  pull error for %s piece %d/%d: %r" % (rel, i, k, exc), flush=True)
            with open(tmp, "r+b") as fh:
                fh.truncate(off)
            return "wait"
        if proc.returncode != 0:
            print("  pull failed for %s piece %d/%d" % (rel, i, k), flush=True)
            with open(tmp, "r+b") as fh:
                fh.truncate(off)
            return "wait"
        got = os.path.getsize(tmp) - off
        if got != length:
            # Leave the piece in place: the stager's flow control is "the piece
            # file is gone", so deleting it here would let the stager move on to
            # piece i+1 while piece i is still missing from the assembly, and the
            # order check would then wait on it forever.
            print("  size mismatch for %s piece %d/%d: %d != %d (will retry)"
                  % (rel, i, k, got, length), flush=True)
            with open(tmp, "r+b") as fh:
                fh.truncate(off)
            return "wait"
    else:
        # A marker for a piece that starts beyond what is appended here means
        # appended bytes were lost -- the stager only publishes piece i+1 after
        # piece i's file is gone, and that only happens after its bytes were
        # appended and fsynced.  Waiting for the missing pieces would stall
        # forever, so reset the file and make the stager refetch it.
        print("  assembly for %s is short (%d < %d): resetting and refetching"
              % (rel, cur, off), flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        remote("rm -f %s.drained; touch %s.failed; rm -f %s %s"
               % (shlex.quote(final), shlex.quote(final),
                  shlex.quote(marker), shlex.quote(segfile)), timeout=60)
        return "fail"

    if i < k:
        remote("echo %d > %s.drained; rm -f %s %s"
               % (i, shlex.quote(final), shlex.quote(marker), shlex.quote(segfile)),
               timeout=60)
        counters["pieces"] += 1
        return "progress"

    # Last piece: the assembled file is only a weight file if it verifies.
    ok = (os.path.getsize(tmp) if os.path.exists(tmp) else 0) == size
    if ok and entry["sha256"]:
        ok = sha256_of(tmp) == entry["sha256"]
    if not ok:
        print("  assembled %s failed verification (discarding, refetch)" % rel, flush=True)
        os.remove(tmp)
        remote("rm -f %s.drained; touch %s.failed; rm -f %s %s"
               % (shlex.quote(final), shlex.quote(final),
                  shlex.quote(marker), shlex.quote(segfile)), timeout=60)
        return "fail"

    os.replace(tmp, dest_path)
    _VERIFIED.add(rel)
    remember_verified(args.dest, rel, entry["sha256"])
    remote("rm -f %s.drained; touch %s.done; rm -f %s %s"
           % (shlex.quote(final), shlex.quote(final),
              shlex.quote(marker), shlex.quote(segfile)), timeout=120)
    counters["pulled"] += 1
    counters["pulled_bytes"] += size
    counters["pieces"] += 1
    print("[pulled] %s (%.2f GiB) total %d files"
          % (rel, size / 1024**3, counters["pulled"]), flush=True)
    return "done"


# --------------------------------------------------------------------------
# direct mode: hadoop6 fetches from ModelScope itself, astrill out of the path
# --------------------------------------------------------------------------
# See the module docstring: the "hadoop6 cannot reach ModelScope" premise this
# file opened with was measured false on 2026-09-14, and the astrill route
# turned out to be a detour out of the country in front of a domestic source.


def seg_plan(size, seg_bytes):
    """How many pieces a file of `size` bytes is cut into, and how long each is.

    Kept byte-identical in meaning to astrill_stage.seg_plan: the two ends
    derive the piece boundaries from (size, k) alone, which is what lets this
    side read a piece the stager wrote without anything but k crossing the wire.
    """
    k = max(1, -(-size // seg_bytes))
    return k, -(-size // k)


def parse_manifest(doc):
    out = []
    for f in doc["Data"]["Files"]:
        if f.get("Type") != "blob":
            continue
        out.append({"name": f["Name"], "path": f.get("Path") or f["Name"],
                    "size": int(f["Size"]), "sha256": f.get("Sha256") or None})
    return out


def direct_url(args, rel):
    return "%s?Revision=%s&FilePath=%s" % (args.direct_base_url, args.revision,
                                           urllib.parse.quote(rel))


_TLS = threading.local()


def direct_opener():
    """An opener that ignores every proxy environment variable.

    The box's *shell* egress is policy-gated and answers 403 for ModelScope;
    the host itself is not blocked.  urllib honours http_proxy/https_proxy by
    default, so inheriting the environment would reproduce exactly the 403 that
    the old comment mistook for "hadoop6 cannot reach ModelScope".
    """
    op = getattr(_TLS, "opener", None)
    if op is None:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        _TLS.opener = op
    return op


def fetch_manifest_direct(args):
    """Ask the hub for its file list from this host, no proxy."""
    u = "%s/files?Revision=%s&Recursive=true" % (args.direct_base_url, args.revision)
    raw = direct_opener().open(
        urllib.request.Request(u, headers=dict(MS_UA)), timeout=120).read()
    return parse_manifest(json.loads(raw))


class Limiter:
    """Shared token bucket. `acquire` is called *before* the read, always.

    Same lesson astrill_stage.py learned the hard way: a limiter can only pace
    its callers, so charging after the payload is already in hand lets every
    worker hold a whole chunk in flight and burst at line rate after each idle
    gap -- whatever `--rate-mbps` says.  The rate is a *payload* rate; the
    80 Mbps budget is on the external line, which carries a few percent more in
    TCP/TLS framing, hence the 68 default on a measured ~53 Mbps path.
    """

    def __init__(self, bytes_per_sec):
        self.rate = float(bytes_per_sec)
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def acquire(self, n):
        if self.rate <= 0:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + n / self.rate
        d = start - now
        if d > 0:
            time.sleep(d)


def direct_marker(entry, args):
    return os.path.join(args.dest, entry["path"]) + ".direct-resume"


def _read_direct_marker(entry, args):
    try:
        with open(direct_marker(entry, args)) as fh:
            d = json.load(fh)
        return int(d.get("base", 0)), int(d.get("mark", 0)), int(d.get("fails", 0))
    except Exception:
        return None


def _write_direct_marker(entry, args, base, mark, fails):
    p = direct_marker(entry, args)
    tmp = p + ".tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump({"base": base, "mark": mark, "fails": fails}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except Exception:
        pass  # a marker that cannot be written costs time, never correctness


def direct_resume_point(entry, args):
    """(base, mark, fails) for one file, truncating any unaccounted-for tail.

    `mark` is where a direct fetch may resume.  It is not simply the file size:
    chunks are pwritten at offsets, so a run that dies mid-file leaves bytes
    past the last fsync that nothing vouches for.  With a marker on disk, `base`
    is the prefix that existed before --direct ever touched the file -- the
    staged pipeline only ever appends a piece after checking its length, so
    those bytes are a valid prefix in their entirety; keeping them separate is
    what lets a failed whole-file SHA256 drop only the part this mode fetched
    (`fails` bounds how many times that is worth trying).

    Without a marker, `base = have` is an *assumption*, not provenance: if the
    marker was ever lost, the leading bytes may include bytes --direct wrote.
    That is still safe -- the whole-file SHA256 is the only thing that publishes
    a file -- but it is not free: the first failed verification keeps the
    assumed base, the second discards it.  The marker-less case is the
    staged->direct handoff (60,922,755,984 B for model-00048 on 2026-09-14),
    whose prefix is real and expensive to re-fetch, so assuming it is right is
    the cheaper error.
    """
    tmp = os.path.join(args.dest, entry["path"]) + ".incoming"
    size = entry["size"]
    if not os.path.exists(tmp):
        _write_direct_marker(entry, args, 0, 0, 0)
        return 0, 0, 0
    have = os.path.getsize(tmp)
    rec = _read_direct_marker(entry, args)
    if have > size:
        # Nothing this pipeline writes is ever longer than the file it is
        # assembling, so bytes past `size` are foreign.  Keep only what a marker
        # vouches for, and nothing at all without one -- unmarked leading bytes
        # are assumed, not proven.  This lives here rather than in direct_fetch()
        # because reuse_astrill_prefix() reads the file first in the production
        # call order, so a check after it could never fire; and when it did fire
        # (with --no-reuse-astrill) it deleted the vouched prefix along with the
        # junk, which on model-00048 would have thrown away 60.9 GB.
        keep = max(0, min(int(rec[0]), size)) if rec is not None else 0
        print("  %s: .incoming is %d B, past the manifest size %d B; keeping %d B"
              % (entry["path"], have, size, keep), flush=True)
        with open(tmp, "r+b") as fh:
            fh.truncate(keep)
        _write_direct_marker(entry, args, keep, keep, rec[2] if rec is not None else 0)
        return keep, keep, (rec[2] if rec is not None else 0)
    if rec is None:
        # No marker: *assume* these bytes predate --direct, i.e. the staged
        # pipeline appended them piece by piece.  The SHA256 at publish is the
        # backstop if that assumption is wrong (see the docstring).
        base = mark = min(have, size)
        fails = 0
    else:
        base, mark, fails = rec
        base = max(0, min(base, have, size))
        mark = max(base, min(mark, have, size))
    if mark < have:
        print("  %s: dropping %d unmarked bytes left by an interrupted direct run"
              % (entry["path"], have - mark), flush=True)
        with open(tmp, "r+b") as fh:
            fh.truncate(mark)
    _write_direct_marker(entry, args, base, mark, fails)
    return base, mark, fails


def _astrill_prefix_slice(entry, args, cur):
    """(part_path, skip, count) of an already-staged piece, or None.

    The stager writes chunks at piece-local offsets and journals completion,
    but the journal is a *set*: a piece fetched by N workers can have holes
    (measured 2026-09-14 on model-00048 piece 4: 140 chunks = 8.75 GiB but only
    125 chunks = 7.8125 GiB with no gap).  Only the gap-free run from the piece
    start can be
    appended, so compute exactly that instead of trusting a chunk count.
    """
    rel, size = entry["path"], entry["size"]
    k, seg_len = seg_plan(size, args.segment_bytes)
    if k < 2:
        return None  # whole-file staging: nothing partial to recover
    i = min(k, cur // seg_len + 1)
    off = (i - 1) * seg_len
    if not (off <= cur < min(off + seg_len, size)):
        return None
    final = os.path.join(args.remote_dir, rel)
    part = "%s.seg%d.part" % (final, i)
    journal = "%s.seg%d.chunks" % (final, i)
    script = (
        "import json, os\n"
        "p = %s\n"
        "j = %s\n"
        "try:\n"
        "    done = sorted(tuple(x) for x in json.load(open(j))[\"done\"])\n"
        "except Exception:\n"
        "    print(json.dumps({\"ok\": False})); raise SystemExit\n"
        "cur = 0\n"
        "for s, e in done:\n"
        "    if s > cur: break\n"
        "    if e + 1 > cur: cur = e + 1\n"
        "print(json.dumps({\"ok\": True, \"prefix\": cur,\n"
        "                  \"part\": os.path.getsize(p) if os.path.exists(p) else -1}))\n"
    ) % (json.dumps(part), json.dumps(journal))
    p = remote("python3 - <<'PYEOF'\n" + script + "PYEOF", timeout=180)
    try:
        d = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    if not d.get("ok") or d.get("part", -1) < 0:
        return None
    prefix = int(d["prefix"])
    skip = cur - off
    if prefix <= skip:
        return None
    return part, skip, prefix - skip


def reuse_astrill_prefix(entry, args):
    """Top `.incoming` up with bytes astrill already holds -- over the LAN only.

    Those bytes were paid for before the pause, so recovering them costs one
    local `ssh` read (astrill -> hadoop6 measured 112 MB/s) instead of the same
    time again on the external line.  Measured 2026-09-14: model-00048 piece 4
    held 8,388,608,000 contiguous bytes = 7.8125 GiB, about 21 minutes of a
    ~6.7 MB/s direct fetch.  Nothing here is trusted for correctness: the
    whole-file SHA256 still has to pass before the file is renamed into place.
    """
    rel = entry["path"]
    tmp = os.path.join(args.dest, rel) + ".incoming"
    base, cur, fails = direct_resume_point(entry, args)
    if cur >= entry["size"]:
        return cur
    sl = _astrill_prefix_slice(entry, args, cur)
    if sl is None:
        return cur
    part, skip, count = sl
    print("[reuse] %s: recovering %.4f GiB already staged on astrill (LAN only)"
          % (rel, count / 1024**3), flush=True)
    with open(tmp, "ab") as out:
        proc = subprocess.run(
            SSH + ["dd if=%s bs=1M iflag=skip_bytes,count_bytes skip=%d count=%d status=none"
                   % (shlex.quote(part), skip, count)],
            stdout=out, stderr=subprocess.PIPE, timeout=args.segment_timeout)
        out.flush()
        os.fsync(out.fileno())
    got = os.path.getsize(tmp) - cur
    if proc.returncode != 0 or got != count:
        print("  reuse failed (%d of %d bytes, rc=%d): re-fetching that span"
              % (got, count, proc.returncode), flush=True)
        with open(tmp, "r+b") as fh:
            fh.truncate(cur)
        return cur
    _write_direct_marker(entry, args, base, cur + count, fails)
    return cur + count


def direct_chunk(entry, args, limiter, base, idx, chunk):
    """Fetch one Range chunk; its bytes, or None after `--retries` attempts."""
    rel, size = entry["path"], entry["size"]
    s = base + idx * chunk
    e = min(s + chunk, size) - 1
    want = e - s + 1
    for attempt in range(1, args.retries + 1):
        try:
            limiter.acquire(want)  # before the read; see Limiter
            req = urllib.request.Request(
                direct_url(args, rel),
                headers=dict(MS_UA, Range="bytes=%d-%d" % (s, e)))
            resp = direct_opener().open(req, timeout=args.direct_timeout)
            payload = resp.read()
            if len(payload) != want:
                raise IOError("short read %d != %d (http %s)"
                              % (len(payload), want, getattr(resp, "status", "?")))
            return payload
        except Exception as exc:  # noqa: BLE001
            if attempt >= args.retries:
                print("[chunk-fail] %s %d-%d: %r" % (rel, s, e, exc), flush=True)
                return None
            time.sleep(min(30, 2 ** attempt))
    return None


def direct_publish(entry, args, counters):
    """Verify size + SHA256 of the assembled `.incoming`, then rename it in."""
    rel, size = entry["path"], entry["size"]
    dest_path = os.path.join(args.dest, rel)
    tmp = dest_path + ".incoming"
    if size == 0 and not os.path.exists(tmp):
        # A zero-length blob has no bytes to fetch, so no `.incoming` is ever
        # created; the size check below would then fail and the failure path
        # would open a path that does not exist (measured 2026-09-14: a 0-byte
        # manifest entry made --direct die in direct_publish's failure branch,
        # and the supervisor restarts rc!=0 forever, so that file could never
        # finish).  The staged path carries the same guard -- "a zero-length
        # blob has no bytes to append and so no file to append them to" -- and
        # the two modes should not disagree about a state the hub can serve.
        open(tmp, "ab").close()
    ok = os.path.exists(tmp) and os.path.getsize(tmp) == size
    if ok and entry.get("sha256"):
        print("  verifying sha256 of %s (%.2f GiB) ..." % (rel, size / 1024**3), flush=True)
        ok = sha256_of(tmp) == entry["sha256"]
    if ok:
        os.replace(tmp, dest_path)
        for suffix in (".direct-resume", ".direct-resume.tmp"):
            try:
                os.remove(dest_path + suffix)
            except OSError:
                pass
        _VERIFIED.add(rel)
        remember_verified(args.dest, rel, entry["sha256"])
        counters["pulled"] += 1
        counters["pulled_bytes"] += size
        print("[pulled] %s (%.2f GiB)" % (rel, size / 1024**3), flush=True)
        return "done"

    base, _mark, fails = direct_resume_point(entry, args)
    fails += 1
    if fails >= 2:
        # Twice wrong: stop trusting the inherited prefix too.  Bounded, not
        # infinite: the alternative is re-fetching 37 GiB forever.
        print("  %s failed verification twice; discarding everything" % rel, flush=True)
        base = 0
    else:
        print("  %s failed verification; keeping the %d staged bytes at the head "
              "and re-fetching only what --direct added" % (rel, base), flush=True)
    with open(tmp, "r+b") as fh:
        fh.truncate(base)
    _write_direct_marker(entry, args, base, base, fails)
    return "fail"


def direct_fetch(entry, args, counters):
    """Fetch one file with a sliding window of Range requests.

    Chunks are fetched out of order but *written* in order, so `.incoming` is
    always a contiguous prefix and its length alone is a resume point.  The
    window is `--direct-parallel`, which also bounds how much finished-but-
    unwritten payload can sit in RAM.
    """
    rel, size = entry["path"], entry["size"]
    dest_path = os.path.join(args.dest, rel)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp = dest_path + ".incoming"

    if local_status(entry, args.dest) == "ok":
        print("[already] %s (destination verified)" % rel, flush=True)
        return "wait"
    # An oversized `.incoming` is dealt with inside direct_resume_point(), the
    # one place both this function and reuse_astrill_prefix() read the file's
    # state; a second check here could only re-create the order-dependent split
    # it was moved out of.
    base, cur, fails = direct_resume_point(entry, args)
    if cur >= size:
        return direct_publish(entry, args, counters)

    limiter = Limiter(args.rate_mbps * 1e6 / 8.0)
    chunk = args.chunk_bytes
    nchunks = -(-(size - cur) // chunk)
    print("[direct] %s: %.4f GiB to fetch in %d chunks of %.0f MiB, resuming at %d"
          % (rel, (size - cur) / 1024**3, nchunks, chunk / 1024**2, cur), flush=True)
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    written = synced = 0
    t0 = time.time()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.direct_parallel) as ex:
            pending = {}
            nxt_sub = nxt_write = 0
            while nxt_write < nchunks:
                while nxt_sub < nchunks and (nxt_sub - nxt_write) < args.direct_parallel:
                    pending[nxt_sub] = ex.submit(direct_chunk, entry, args,
                                                 limiter, cur, nxt_sub, chunk)
                    nxt_sub += 1
                data = pending.pop(nxt_write).result()
                if data is None:
                    raise IOError("chunk %d/%d failed" % (nxt_write, nchunks))
                off = cur + nxt_write * chunk
                if os.pwrite(fd, data, off) != len(data):
                    raise IOError("short pwrite at %d" % off)
                written += len(data)
                nxt_write += 1
                if written - synced >= DIRECT_FSYNC_BYTES:
                    os.fsync(fd)
                    synced = written
                    _write_direct_marker(entry, args, base, cur + written, fails)
                    el = max(0.001, time.time() - t0)
                    rate = written / el
                    print("  %s: %.2f/%.2f GiB  %.2f MB/s (%.1f Mbps)  eta %.1f min"
                          % (rel, (cur + written) / 1024**3, size / 1024**3,
                             rate / 1e6, rate * 8 / 1e6,
                             (size - cur - written) / max(1.0, rate) / 60), flush=True)
    except Exception as exc:  # noqa: BLE001
        try:
            os.fsync(fd)
        except OSError:
            pass
        os.close(fd)
        if os.path.getsize(tmp) != cur + written:
            with open(tmp, "r+b") as fh:
                fh.truncate(cur + written)
        _write_direct_marker(entry, args, base, cur + written, fails)
        print("  %s: interrupted after %.2f GiB: %r (resumes at %d)"
              % (rel, written / 1024**3, exc, cur + written), flush=True)
        return "wait"
    os.fsync(fd)
    os.close(fd)
    if os.path.getsize(tmp) != cur + written:
        with open(tmp, "r+b") as fh:
            fh.truncate(cur + written)
    _write_direct_marker(entry, args, base, cur + written, fails)
    return direct_publish(entry, args, counters)


def direct_main(args, manifest):
    """The `--direct` driver: no astrill, no stager, no piece protocol."""
    todo = [f for f in manifest if local_status(f, args.dest) != "ok"]
    print("direct mode: %s (proxy ignored; astrill is not in the byte path)"
          % args.direct_base_url, flush=True)
    if not args.no_reuse_astrill:
        for f in todo:
            try:
                got = reuse_astrill_prefix(f, args)
                if got:
                    print("  %s: resume offset %d (%.4f GiB)"
                          % (f["path"], got, got / 1024**3), flush=True)
            except Exception as exc:  # noqa: BLE001
                print("  prefix reuse skipped for %s: %r" % (f["path"], exc), flush=True)
    # Smallest first: the 19 nested text files land in seconds and exercise the
    # whole path (Range -> fsync -> SHA256 -> rename -> verify-cache) before the
    # 37 GiB shard commits hours to it.
    todo.sort(key=lambda f: f["size"])
    counters = {"pulled": 0, "pulled_bytes": 0.0}
    t0 = time.time()
    for f in todo:
        if (time.time() - t0) / 3600 > args.max_hours:
            print("V41F_DOWNLOAD FAIL exceeded --max-hours", flush=True)
            return 1
        direct_fetch(f, args, counters)
    bad = [f["path"] for f in manifest if local_status(f, args.dest) != "ok"]
    ok = not bad
    print("V41F_DOWNLOAD %s files=%d/%d bad=%s"
          % ("PASS" if ok else "FAIL", len(manifest) - len(bad), len(manifest), bad[:5]),
          flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=DEFAULT_DEST)
    ap.add_argument("--parallel", type=int, default=8)
    # 68, not 80: --rate-mbps caps the *payload* while the operator's budget is
    # on the external line, which carries a few percent more in framing (x1.14
    # through the VPN tunnel; the direct path has no tunnel but still has
    # TCP/TLS).  68 was measured to hold the line at ~70-77 Mbps (section 0.8).
    ap.add_argument("--rate-mbps", type=float, default=68.0)
    ap.add_argument("--poll", type=int, default=15)
    ap.add_argument("--max-hours", type=float, default=48.0)
    ap.add_argument("--segment-bytes", type=int, default=SEG_BYTES,
                    help="max size of one staged piece, passed through to the stager")
    ap.add_argument("--segment-timeout", type=int, default=3600,
                    help="give up on one piece transfer after this many seconds")
    ap.add_argument("--remote-dir", default=REMOTE_DIR,
                    help="staging directory on astrill (override to test in isolation)")
    ap.add_argument("--liveness-seconds", type=int, default=120,
                    help="how often to check that the stager is still alive")
    ap.add_argument("--only", default="",
                    help="regex; restrict the worklist to matching manifest paths")
    ap.add_argument("--direct", action="store_true",
                    help="fetch from this host (no astrill, no stager); resumes "
                         "from <dest>/<path>.incoming via a .direct-resume marker")
    ap.add_argument("--direct-parallel", type=int, default=8,
                    help="concurrent Range requests in --direct mode (8 is the "
                         "measured shape; raising it needs a fresh measurement)")
    ap.add_argument("--chunk-bytes", type=int, default=DIRECT_CHUNK_BYTES,
                    help="Range request size in --direct mode")
    ap.add_argument("--direct-timeout", type=int, default=300,
                    help="per-request timeout in --direct mode")
    ap.add_argument("--retries", type=int, default=4,
                    help="per-chunk retries in --direct mode")
    ap.add_argument("--revision", default="master",
                    help="hub revision, --direct mode only")
    # Overriding the hub base URL is what makes the --direct path testable
    # without spending the external line budget: tools/selftest_direct_v41f.py
    # serves a synthetic manifest + a Range-capable object from 127.0.0.1 and
    # runs this same code against it, including the interrupt/resume and
    # SHA256-mismatch paths that are expensively rare against the real hub.
    ap.add_argument("--direct-base-url", default=MS_BASE,
                    help="override the hub base URL (offline self-test only)")
    ap.add_argument("--no-reuse-astrill", action="store_true",
                    help="do not recover bytes astrill already staged (they are "
                         "free: recovering them is a LAN read, not a re-fetch)")
    args = ap.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    if not os.access(args.dest, os.W_OK):
        # Fail loudly instead of spinning: an unwritable destination used to show
        # up only as per-piece "pull error" lines until --max-hours expired.
        print("V41F_DOWNLOAD FAIL destination is not writable by this account: %s"
              % args.dest, flush=True)
        return 1
    # Data-path invariant (stated by the operator 2026-09-14): astrill is the only
    # place bytes are staged, and everything else -- the assembled file AND its
    # `.incoming` half-product -- is written to 3FS, which is what the K8s nodes
    # mount read-only.  No weight byte may land on a cluster node's local disk.
    # A destination elsewhere is not forbidden (a dev box may want a copy), but it
    # must be deliberate, so say so loudly rather than drifting into it.
    if not os.path.abspath(args.dest).startswith("/3fs/"):
        print("WARNING: --dest %s is NOT under /3fs. The pipeline's contract is that "
              "everything except astrill's staging window is written to 3FS, because the "
              "serving pods read the weights from there and must not depend on any node's "
              "local disk." % args.dest, flush=True)

    load_verify_cache(args.dest)
    lock = acquire_lock(args.dest)
    if lock is None:
        print("V41F_DOWNLOAD FAIL another puller already holds the lock for %s"
              % args.dest, flush=True)
        return 3
    manifest = fetch_manifest_direct(args) if args.direct else fetch_manifest()
    if args.only:
        rx = re.compile(args.only)
        manifest = [f for f in manifest if rx.search(f["path"])]
        if not manifest:
            print("V41F_DOWNLOAD FAIL --only %r matched nothing" % args.only, flush=True)
            return 1
    total = sum(f["size"] for f in manifest)
    print("manifest: %d files, %.2f GiB" % (len(manifest), total / 1024**3), flush=True)

    todo = [f for f in manifest if local_status(f, args.dest) != "ok"]
    done_bytes = total - sum(f["size"] for f in todo)
    print("already verified: %d files (%.2f GiB); todo: %d (%.2f GiB)"
          % (len(manifest) - len(todo), done_bytes / 1024**3,
             len(todo), sum(f["size"] for f in todo) / 1024**3), flush=True)
    if not todo:
        print("V41F_DOWNLOAD PASS nothing to do", flush=True)
        return 0

    if args.direct:
        # astrill stays out of the byte path; the stager is deliberately NOT
        # started, and the staging dir is only *read* (reuse_astrill_prefix).
        return direct_main(args, manifest)

    ensure_stager(args, manifest)

    t0 = time.time()
    counters = {"pulled": 0, "pulled_bytes": 0.0, "pieces": 0}
    restarts = 0
    last_report = 0.0
    last_liveness = time.time()
    while True:
        if (time.time() - t0) / 3600 > args.max_hours:
            print("V41F_DOWNLOAD FAIL exceeded --max-hours", flush=True)
            return 1

        # find, not a shell glob: 32 of the 89 manifest paths are nested
        # (inference/model.py, encoding/tests/...), and `<dir>/*.ready` never
        # matches their markers -- the run would end up pulling every top-level
        # shard and then spin out on --max-hours with nested files still missing.
        find_cmd = ("find " + shlex.quote(args.remote_dir) +
                    " -name '*.ready' -printf '%p\\n' 2>/dev/null | head -100")
        p = remote(find_cmd, timeout=120)
        ready = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]

        for marker in ready:
            # Strip the `.ready` suffix here: parse_marker() matches the marker
            # *base* name (`<path>.seg<i>of<k>`), and a stray suffix makes every
            # marker unparseable, which deletes it and stalls the stager.
            rel_marker = os.path.relpath(marker, args.remote_dir)[:-len(".ready")]
            parsed = parse_marker(rel_marker, manifest)
            if parsed is None:
                # A marker written by the pre-segment stager (bare `<path>.ready`),
                # or a leftover for a file that is no longer in the hub listing.
                # Drop the marker (never the payload: for the legacy name the
                # staged file is still good, and the stager re-announces it).
                remote("rm -f %s" % shlex.quote(marker), timeout=60)
                continue
            entry, i, k = parsed
            res = pull_segment(entry, i, k, args, counters)
            if res == "fail":
                break  # let the stager see the verdict before pulling more

        now = time.time()
        if now - last_report >= 60:
            last_report = now
            rl = remote("tail -2 %s/stage.log 2>/dev/null" % args.remote_dir, timeout=120).stdout.strip().replace("\n", " | ")
            el = now - t0
            print("poll: pulled=%d pieces=%d (%.1f GiB/%.1f GiB) elapsed=%.1f min | remote: %s"
                  % (counters["pulled"], counters["pieces"], counters["pulled_bytes"] / 1024**3,
                     total / 1024**3, el / 60, rl[-220:]), flush=True)

        if now - last_liveness >= args.liveness_seconds:
            # A dead stager is a silent stall, not a loud failure: it holds the
            # only path to ModelScope, and the puller would happily poll an empty
            # staging dir forever.  So keep it alive from here.
            last_liveness = now
            if stager_running(args.remote_dir) is False:
                restarts += 1
                if restarts > MAX_STAGER_RESTARTS:
                    print("V41F_DOWNLOAD FAIL stager died and restart cap reached", flush=True)
                    return 1
                print("stager is gone; restarting it (attempt %d/%d)"
                      % (restarts, MAX_STAGER_RESTARTS), flush=True)
                ensure_stager(args, manifest)

        remaining = [f for f in manifest if local_status(f, args.dest) != "ok"]
        if not remaining:
            break
        time.sleep(args.poll)

    bad = [f["path"] for f in manifest if local_status(f, args.dest) != "ok"]
    ok = not bad
    print("V41F_DOWNLOAD %s files=%d/%d bad=%s" %
          ("PASS" if ok else "FAIL", len(manifest) - len(bad), len(manifest), bad[:5]), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
