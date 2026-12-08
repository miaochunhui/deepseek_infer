#!/usr/bin/env python3
"""Runs ON the astrill jump host: download V4.1-Flash shards to a staging dir.

Why here rather than on hadoop6
-------------------------------
hadoop6's shell egress is policy-gated, so the download has to leave the box
either way.  Relaying it through `ssh -L` topped out at ~3.7 Mbps, while the
same fetch executed natively on astrill sustains ~80 Mbps.  astrill's root
filesystem is only 98 GB (45 GB used, so ~79 GB free at its very best, after the
puller has drained everything), and the whole point of staging is that astrill
cannot hold the 475 GiB checkpoint -- it holds a window and the puller on
hadoop6 drains it (that path measures 112 MB/s, so staging is never the
bottleneck).

Why segments (2026-09-13, second session)
-----------------------------------------
"Hold a window" is not enough for the two giant engram shards: model-00047 and
model-00048 are 101.5 GB (94.6 GiB) EACH -- more than astrill's entire volume
free.  The first version of this script asked `wait_space(size)` and therefore
blocked *forever* on them without failing, i.e. a silent stall hours into the
run.  So any file that cannot fit is now fetched as a sequence of <=
`--segment-bytes` pieces, and each piece is drained before the next one is
fetched.  Nothing about the byte path changes: same Range requests, same chunk
journal, same SHA256.

Contract with the puller
------------------------
For every drained piece a `<path>.seg<i>of<k>.ready` marker is written next to
it (k == 1 for files that fit, so every file takes the same path through the
code -- the segmented route is exercised on ordinary 7 GB shards long before it
matters for a 94 GiB one).  The puller streams the piece to hadoop6, appends it
to `<dest>/<path>.incoming`, and only deletes the piece once the bytes are
durably appended; after the last piece it verifies size + SHA256 of the
assembled file, renames it into place, and writes `<path>.done`.  Both ends
derive the same piece boundaries from (size, k) alone -- the only thing that has
to cross the wire is k and the drain count.

This script blocks on free space rather than failing, so it is safe to leave
running; and because it waits for each piece to be drained, a dead puller shows
up as a stall in `[drain-timeout]`/`[space]` lines rather than as disk pressure.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "infra-agent"}

# Default piece size for files too large for the staging volume.  20 GiB leaves
# ~3x headroom against the ~79 GiB best-case free space on astrill, so a piece
# always fits even while a few ordinary shards are still sitting here.
SEG_BYTES = 20 * 1024**3


def sha256_of(path, block=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(block), b""):
            h.update(b)
    return h.hexdigest()


def free_bytes(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def seg_plan(size, seg_bytes):
    """How many pieces a file of `size` bytes is cut into, and how long each is.

    Both ends compute this from (size, k), so the puller needs nothing but the
    k embedded in the marker name.  Pieces are equal length except the last.
    """
    k = max(1, -(-size // seg_bytes))
    return k, -(-size // k)


def seg_bounds(size, k, i):
    """Absolute [start, end] of the i-th (1-based) piece of a size-byte file."""
    seg_len = -(-size // k)
    start = (i - 1) * seg_len
    return start, min(start + seg_len, size) - 1


def url_for(repo, revision, rel):
    return ("https://www.modelscope.cn/api/v1/models/%s/repo?Revision=%s&FilePath=%s"
            % (repo, revision, urllib.parse.quote(rel)))


class Limiter:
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


class Stage:
    def __init__(self, args):
        self.args = args
        self.limiter = Limiter(args.rate_mbps * 1e6 / 8.0)
        self.bytes = 0
        self.lock = threading.Lock()

    def wait_space(self, need):
        """Block until `need` bytes plus a margin are free, or the space frees up."""
        while True:
            f = free_bytes(self.args.dest)
            if f > need + self.args.reserve_bytes:
                return True
            print("[space] free=%.2f GiB need=%.2f GiB, waiting for puller"
                  % (f / 1024**3, need / 1024**3), flush=True)
            time.sleep(20)

    def drained(self, final):
        """How many pieces of `final` the puller has confirmed taking.

        Published by the puller as `<final>.drained`.  It is the piece counter
        the stager resumes from: without it, a restarted stager would refetch
        every piece already appended on the pull side (up to 94 GiB of waste).
        """
        try:
            with open(final + ".drained") as fh:
                return int(fh.read().strip())
        except Exception:
            return 0

    def clear_hints(self, final):
        for suffix in (".drained", ".done", ".failed"):
            try:
                os.remove(final + suffix)
            except OSError:
                pass

    def fetch(self, entry):
        rel, size, want = entry["path"], entry["size"], entry.get("sha256")
        final = os.path.join(self.args.dest, rel)
        os.makedirs(os.path.dirname(final) or self.args.dest, exist_ok=True)
        k, _ = seg_plan(size, self.args.segment_bytes)

        if os.path.exists(final + ".done"):
            # The puller writes this only after it has renamed a size+SHA256
            # verified file into place, so the pull side already has this file
            # and there is nothing to fetch.  Only reachable through a stale
            # worklist -- and the orchestrator clears stale verdicts for the
            # files it is about to ask for, so this cannot mask a bad copy.
            print("[already] %s (pull side confirmed)" % rel, flush=True)
            self.clear_hints(final)
            return True

        served = self.drained(final)
        if served == 0:
            # No piece is outstanding, so any verdict still lying around is from
            # an earlier incarnation of this file (e.g. the puller rejected a
            # bad assembly and the stager died before consuming it).  Drop it,
            # otherwise the fresh attempt would read a stale `.failed` as its
            # own verdict and livelock the whole file.
            self.clear_hints(final)

        for i in range(served + 1, k + 1):
            off, end = seg_bounds(size, k, i)
            length = end - off + 1
            segfile = "%s.seg%dof%d" % (final, i, k)
            if k == 1:
                part, journal = final + ".part", final + ".chunks"
            else:
                part = "%s.seg%d.part" % (final, i)
                journal = "%s.seg%d.chunks" % (final, i)

            if k == 1 and os.path.exists(final) and os.path.getsize(final) == size:
                # A whole shard already staged by the pre-segment version.
                # Re-announce it under the unified name instead of refetching.
                if not want or sha256_of(final) == want:
                    os.replace(final, segfile)
                    self.publish(segfile, size, rel, i, k)
                    if not self.await_drain(segfile, rel, i, k):
                        return False
                    continue

            self.wait_space(length)
            if not self._fetch_range(rel, part, journal, off, length):
                return False
            if os.path.getsize(part) != length:
                print("[fail] %s: piece %d/%d size" % (rel, i, k), flush=True)
                return False
            if k == 1 and want:
                actual = sha256_of(part)
                if actual != want:
                    print("[fail] %s: sha256 %s != %s" % (rel, actual, want), flush=True)
                    os.remove(part)
                    if os.path.exists(journal):
                        os.remove(journal)
                    return False
            os.replace(part, segfile)
            if os.path.exists(journal):
                os.remove(journal)
            self.publish(segfile, length, rel, i, k)
            if not self.await_drain(segfile, rel, i, k):
                return False

        return self.await_verdict(final, rel)

    def publish(self, segfile, length, rel, i, k):
        open(segfile + ".ready", "w").write(str(length))
        print("[staged] %s piece %d/%d (%.2f GiB)" % (rel, i, k, length / 1024**3), flush=True)

    def await_drain(self, segfile, rel, i, k):
        """Block until the puller has taken piece i off this disk.

        The puller deletes the piece only after the bytes are appended on its
        side, so "file gone" is the flow-control signal that keeps the staging
        window inside astrill's disk budget.
        """
        t0 = time.time()
        while os.path.exists(segfile) or os.path.exists(segfile + ".ready"):
            if time.time() - t0 > self.args.drain_timeout:
                print("[drain-timeout] %s piece %d/%d after %ds -- puller stalled?"
                      % (rel, i, k, self.args.drain_timeout), flush=True)
                return False
            time.sleep(5)
        return True

    def await_verdict(self, final, rel):
        """After the last piece: wait for the puller's assembled-file verdict."""
        t0 = time.time()
        while True:
            if os.path.exists(final + ".done"):
                self.clear_hints(final)
                print("[complete] %s (pull side verified)" % rel, flush=True)
                return True
            if os.path.exists(final + ".failed"):
                self.clear_hints(final)
                print("[rejected] %s: puller failed verification, will refetch" % rel, flush=True)
                return False
            if time.time() - t0 > self.args.assemble_timeout:
                print("[assemble-timeout] %s: no verdict from puller in %ds"
                      % (rel, self.args.assemble_timeout), flush=True)
                return False
            time.sleep(5)

    def _fetch_range(self, rel, part, journal, off, length):
        """Fetch [off, off+length) of `rel` into `part`.

        Chunk offsets inside the journal are piece-local; the HTTP Range header
        carries the absolute offset, because ModelScope serves the whole object
        and only hands back the bytes asked for.
        """
        if os.path.exists(part) and os.path.getsize(part) > length:
            os.remove(part)
        fresh = not os.path.exists(part)
        if fresh:
            with open(part, "wb") as fh:
                fh.truncate(length)
            # Publish an empty journal together with the part.  Without it a
            # preallocated part that lost every chunk (killed before the first
            # journal write) is indistinguishable from a finished one, because
            # its size already equals the piece length -- and for k > 1 there is
            # no manifest SHA256 for a piece to catch a piece full of zeros.
            with open(journal + ".tmp", "w") as fh:
                json.dump({"done": []}, fh)
            os.replace(journal + ".tmp", journal)
        elif os.path.getsize(part) < length:
            with open(part, "r+b") as fh:
                fh.truncate(length)

        chunk = self.args.chunk_mb * 1024 * 1024
        ranges = [(o, min(o + chunk, length) - 1) for o in range(0, length, chunk)]
        done = set()
        if os.path.exists(journal):
            try:
                done = set(tuple(x) for x in json.load(open(journal))["done"])
            except Exception:
                done = set()
        # No journal means nothing is known to be complete: fetch every chunk.
        # (Trusting the file size as a contiguous prefix, as the pre-segment
        # version did, is unsafe now that parts are preallocated to full length.)
        todo = [r for r in ranges if r not in done]

        if todo:
            qlock = threading.Lock()
            queue = list(todo)
            fl = threading.Lock()
            bad = []

            def worker():
                while True:
                    with qlock:
                        if not queue:
                            return
                        s, e = queue.pop(0)
                    if not self._chunk(rel, part, s, e, off, fl, journal, done):
                        with qlock:
                            bad.append((s, e))

            ts = [threading.Thread(target=worker, daemon=True)
                  for _ in range(min(self.args.parallel, len(todo)))]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            if bad:
                print("[fail] %s: %d chunks" % (rel, len(bad)), flush=True)
                return False
        return True

    def _chunk(self, rel, part, s, e, off, fl, journal, done):
        for attempt in range(1, self.args.retries + 1):
            try:
                req = urllib.request.Request(
                    url_for(self.args.repo, self.args.revision, rel),
                    headers=dict(UA, Range="bytes=%d-%d" % (off + s, off + e)))
                # Charge the limiter BEFORE the read, not after.  The limiter
                # only paces its callers, so charging after the fact lets every
                # --parallel worker hold a whole chunk in flight at once
                # (default 16 x 64 MiB = 1 GiB).  On a 100 Mbps uplink that
                # burst runs at line rate (~96 Mbps measured 2026-09-14) for
                # ~90 s after every idle gap, which defeats "keep the external
                # link under 80 Mbps" no matter what --rate-mbps says.
                want = e - s + 1
                self.limiter.acquire(want)
                payload = urllib.request.urlopen(req, timeout=self.args.timeout).read()
                if len(payload) != want:
                    raise IOError("short %d" % len(payload))
                with fl:
                    with open(part, "r+b") as fh:
                        fh.seek(s)
                        fh.write(payload)
                    done.add((s, e))
                    tmp = journal + ".tmp"
                    with open(tmp, "w") as fh:
                        json.dump({"done": sorted(done)}, fh)
                    os.replace(tmp, journal)
                with self.lock:
                    self.bytes += len(payload)
                return True
            except Exception as exc:  # noqa: BLE001
                if attempt == self.args.retries:
                    print("[chunk-fail] %s %d-%d %r" % (rel, s, e, exc), flush=True)
                    return False
                time.sleep(min(20, 1.5 ** attempt))
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklist", required=True, help="JSON list of {path,size,sha256}")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--repo", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--revision", default="master")
    ap.add_argument("--rate-mbps", type=float, default=80.0)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--reserve-bytes", type=int, default=3 * 1024**3)
    ap.add_argument("--segment-bytes", type=int, default=SEG_BYTES,
                    help="max size of one staged piece; anything larger is cut up")
    ap.add_argument("--drain-timeout", type=int, default=1800,
                    help="give up on a piece the puller has not taken in this many seconds")
    ap.add_argument("--assemble-timeout", type=int, default=1800,
                    help="wait this long for the puller's verdict on an assembled file")
    args = ap.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    # One stager per staging dir, enforced here rather than by hoping the caller
    # noticed.  Two stagers would share every `.part`/`.chunks` file and rewrite
    # each other's chunk journals last-writer-wins, which can publish a piece
    # assembled from two different downloads.
    lock = open(os.path.join(args.dest, ".astrill_stage.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("ASTRiLL_STAGE FAIL another stager already holds %s/.astrill_stage.lock"
              % args.dest, flush=True)
        return 2

    work = json.load(open(args.worklist))
    st = Stage(args)
    ok = 0
    fail = []
    t0 = time.time()
    for i, entry in enumerate(work):
        rel = entry["path"]
        print("[%d/%d] %s" % (i + 1, len(work), rel), flush=True)
        if st.fetch(entry):
            ok += 1
        else:
            fail.append(rel)
        el = max(time.time() - t0, 1e-6)
        print("progress ok=%d/%d staged_bytes=%.2f GiB rate=%.1f Mbps elapsed=%.1f min"
              % (ok, len(work), st.bytes / 1024**3, st.bytes / el * 8 / 1e6, el / 60), flush=True)
    print("ASTRiLL_STAGE %s ok=%d/%d failed=%s"
          % ("PASS" if not fail else "FAIL", ok, len(work), fail[:5]), flush=True)
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
