#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only self-test for w1-model-smoke-harness probe-ext copy (no NPU/torch/model)."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd):
    p = subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout


class TrapTensor:
    """Fake tensor that counts sync calls; trap=True raises on any host read."""
    def __init__(self, value, trap=False):
        self.value = value
        self.trap = trap
        self.calls = []

    def item(self):
        self.calls.append("item")
        if self.trap:
            raise AssertionError("sync .item() called under graph mode")
        return self.value

    def detach(self):
        self.calls.append("detach")
        if self.trap:
            raise AssertionError("sync .detach() called under graph mode")
        return self

    def cpu(self):
        self.calls.append("cpu")
        if self.trap:
            raise AssertionError("sync .cpu() called under graph mode")
        return self

    def tolist(self):
        self.calls.append("tolist")
        if self.trap:
            raise AssertionError("sync .tolist() called under graph mode")
        return list(self.value)


class FakeBuf:
    num_ranks = 8
    rank_idx = 3

    def __init__(self, cache, bad_combine):
        self._bad_combine = bad_combine
        self._static_cache = {"k": cache}


def main():
    errors = []

    def check(name, ok, detail=""):
        print("HOST_CHECK name=%s ok=%s %s" % (name, ok, detail))
        if not ok:
            errors.append(name)

    for fn in ("w1_smoke_probe.py", "w1_model_smoke_launcher.py", "w1_smoke_decider.py",
               "selftest_w1_model_smoke.py"):
        path = os.path.join(HERE, fn)
        try:
            compile(open(path, encoding="utf-8").read(), path, "exec")
            rc, out = 0, ""
        except Exception as exc:
            rc, out = 1, repr(exc)
        check("py_compile_%s" % fn, rc == 0, out)

    rc, out = run(["bash", "-n", "npu_w1_model_smoke.sh"])
    check("bash_n", rc == 0, out.strip()[:200])

    rc, out = run(["python3", "-B", "w1_smoke_decider.py", "--selftest"])
    check("decider_selftest", rc == 0 and "SELFTEST_W1_MODEL_SMOKE cases=32 failed=0" in out,
          out.strip().splitlines()[-1] if out.strip() else "")
    if rc != 0 or "failed=0" not in out:
        errors.extend(["decider_selftest_failed:" + l for l in out.splitlines() if "FAIL" in l][:5])

    # Probe pure helper logic (no torch imported at module import time).
    import w1_smoke_probe as probe
    probe._reset_state()
    probe.STATE["rank"] = 3
    probe._bump("dispatch_static_tn", 4)
    probe._bump("dispatch_static_tn", 4)
    with probe._ctx(32, "test", layer=7, N=8, phase="combine_begin"):
        probe._bump_kernel("ub_tn_combine_direct", probe._current_T())
        in_ctx = probe._current_layer() == 7 and probe._current_N() == 8
        phase_in = probe.STATE["current_phase"]
    ok_probe = (probe.STATE["dispatch_static_tn"]["4"] == 2 and
                probe.STATE["kernels"]["ub_tn_combine_direct"]["32"] == 1 and
                probe.STATE["installed"] is False and
                probe.STATE["main_exception"] is None and in_ctx and
                phase_in == "combine_begin" and not probe.STATE["phase_stack"] and
                probe.STATE["probe_schema"] == "w1-badcombine-probe-ext/v1" and
                probe.STATE["combine_reads"] == [] and
                probe.STATE["bad_combine_events"] == [] and
                set(probe.STATE["max_seen"]) >= {"bad_combine", "bad_route_nonzero",
                                                 "token_err_nonzero", "relay_err_nonzero",
                                                 "trigger_geometry"})
    check("probe_counter_logic", ok_probe, "dispatch=2 kernel_T32=1 layer=7 N=8")

    # Probe-ext eager attribution: before/after/delta + bad_route/token_err/relay_err.
    probe._reset_state()
    probe.STATE["rank"] = 3
    cache = {"bad_route": TrapTensor([0, 1, 0, 0]),
             "token_err": TrapTensor([0, 2, 0, 0, 0, 0]),
             "relay_err": TrapTensor([0, 0, 3, 0, 0, 0])}
    scalar = TrapTensor(0)
    buf = FakeBuf(cache, scalar)
    before = probe._probe_take_bad_combine(buf, cache, "eager")
    scalar.value = 2
    after = probe._probe_take_bad_combine(buf, cache, "eager")
    ev = probe._record_probe_sample(buf, "combine_end", meta={"T": 6}, before=before,
                                    after=after, phase="combine_end", mode="eager", cache=cache)
    ok_eager = (isinstance(ev, dict) and ev["bad_combine_before"] == 0 and
                ev["bad_combine_after"] == 2 and ev["bad_combine_delta"] == 2 and
                ev["T"] == 6 and ev["N"] == 8 and ev["phase"] == "combine_end" and
                ev["mode"] == "eager" and ev["sync_skipped"] is False and
                ev["bad_route_nonzero"] == 1 and ev["bad_route_indices"] == [1] and
                ev["token_err"] == [0, 2, 0, 0, 0, 0] and ev["token_err_nonzero"] == 1 and
                ev["relay_err"] == [0, 0, 3, 0, 0, 0] and ev["relay_err_nonzero"] == 1 and
                len(probe.STATE["combine_reads"]) == 1 and
                len(probe.STATE["bad_combine_events"]) == 1 and
                probe.STATE["max_seen"]["bad_combine"] == 2 and
                probe.STATE["tensor_fields_found"].get("token_err") == "cache.token_err")
    check("probe_ext_eager_fields", ok_eager, "delta=2 te_nz=1 re_nz=1 br_nz=1")

    # Per-cache static_cache enumeration: T=1 old cache + T=32 direct cache.
    probe._reset_state()
    probe.STATE["rank"] = 3
    t1_cache = {"T": 1, "K": 6, "E": 416, "H": 5120, "m_recv": 400, "n": 6,
                "direct_ready": False, "direct_guard_reason": "T=1 old path"}
    te32 = TrapTensor([0] * 31 + [1])
    re32 = TrapTensor([0] * 32)
    br32 = TrapTensor([0, 0, 2, 0])
    t32_cache = {"T": 32, "K": 6, "E": 416, "H": 5120, "m_recv": 896, "n": 192,
                 "direct_ready": True, "direct_guard_reason": "",
                 "token_err": te32, "relay_err": re32, "bad_route": br32}
    mbuf = FakeBuf(t32_cache, TrapTensor(0))
    mbuf._static_cache = {"k1": t1_cache, "k32": t32_cache}
    ch = probe._probe_cache_channels(mbuf, "eager")
    c1 = next(c for c in ch["caches"] if c["T"] == 1)
    c32 = next(c for c in ch["caches"] if c["T"] == 32)
    f32 = c32["fields"]
    picked = probe._probe_cache(mbuf, prefer_T=1)
    ok_multi = (ch["cache_count"] == 2 and ch["breakdown_available"] is True and
                c1["breakdown_available"] is False and
                set(c1["unavailable"]) == {"token_err", "relay_err", "bad_route"} and
                c32["breakdown_available"] is True and
                f32["token_err"]["nonzero"] == 1 and f32["token_err"]["indices"] == [31] and
                f32["relay_err"]["nonzero"] == 0 and f32["relay_err"]["indices"] == [] and
                f32["bad_route"]["nonzero"] == 1 and f32["bad_route"]["indices"] == [2] and
                ch["summary"]["nonzero_by_field"]["token_err"] == 1 and
                ch["summary"]["nonzero_by_field"]["bad_route"] == 1 and
                picked is t32_cache)
    check("probe_cache_channels_multi", ok_multi,
          "caches=2 t32_te_nz=1 br_indices=[2] picked_t32=%s" % (picked is t32_cache))

    # Negative: no static cache / no channel fields must report unavailable, not crash.
    probe._reset_state()
    probe.STATE["rank"] = 3
    empty_cache = {"T": 4, "K": 6, "E": 416, "H": 5120, "m_recv": 144, "n": 24,
                   "direct_ready": False}
    ebuf = FakeBuf(empty_cache, TrapTensor(0))
    ebuf._static_cache = {}
    ch_empty = probe._probe_cache_channels(ebuf, "eager")
    probe._reset_state()
    b2 = FakeBuf(empty_cache, TrapTensor(0))
    b2._static_cache = {"only": empty_cache}
    ch_fields_missing = probe._probe_cache_channels(b2, "eager")
    ok_missing = (ch_empty["cache_count"] == 0 and
                  set(ch_empty["unavailable_all"]) == {"token_err", "relay_err", "bad_route"} and
                  ch_empty["breakdown_available"] is False and
                  ch_fields_missing["cache_count"] == 1 and
                  set(ch_fields_missing["caches"][0]["unavailable"]) == {"token_err", "relay_err", "bad_route"} and
                  not probe.STATE["errors"])
    check("probe_cache_channels_missing_negative", ok_missing,
          "empty_cache_count=0 missing_fields=3 errors=0")

    # Graph capture/replay: enumeration must not sync any tensor.
    probe._reset_state()
    probe.STATE["rank"] = 3
    probe.STATE["mode"] = "capture"
    gcache = {"T": 32, "K": 6, "E": 416, "H": 5120, "m_recv": 896, "n": 192,
              "direct_ready": True,
              "token_err": TrapTensor([1, 0], trap=True),
              "relay_err": TrapTensor([0, 0], trap=True),
              "bad_route": TrapTensor([1, 0], trap=True)}
    gbuf = FakeBuf(gcache, TrapTensor(0, trap=True))
    gbuf._static_cache = {"g": gcache}
    chg = probe._probe_cache_channels(gbuf, "capture")
    trap_calls = sum(len(t.calls) for t in (gcache["token_err"], gcache["relay_err"], gcache["bad_route"]))
    ok_graph = (trap_calls == 0 and chg["sync_skipped"] is True and
                chg["caches"][0]["sync_skipped"] is True and
                all(chg["caches"][0]["fields"][f]["nonzero"] is None for f in
                    ("token_err", "relay_err", "bad_route")))
    check("probe_cache_channels_graph_no_sync", ok_graph, "trap_calls=0 sync_skipped=True")

    # Probe-ext reset/delta: reset must not swallow the increment consumed before zeroing.
    probe._reset_state()
    probe.STATE["rank"] = 3
    cache0 = {"bad_route": TrapTensor([0, 0]), "token_err": TrapTensor([0, 0]),
              "relay_err": TrapTensor([0, 0])}
    scalar0 = TrapTensor(3)
    buf0 = FakeBuf(cache0, scalar0)
    b0 = probe._probe_take_bad_combine(buf0, cache0, "eager")
    scalar0.value = 0
    a0 = probe._probe_take_bad_combine(buf0, cache0, "eager")
    ev_r = probe._record_probe_sample(buf0, "check_capacity_overflow", meta={"T": 2},
                                      before=b0, after=a0,
                                      capacity_info={"capacity": 0, "pad": 0, "bad_meta": 0,
                                                     "bad_combine": 3, "bad_wait": 0},
                                      reset=True, phase="capacity", mode="eager", cache=cache0)
    ok_reset = (isinstance(ev_r, dict) and ev_r["reset"] is True and
                ev_r["bad_combine_before"] == 3 and ev_r["bad_combine_after"] == 0 and
                ev_r["bad_combine_delta"] == 3 and ev_r["reset_consumed"] == 3)
    check("probe_ext_reset_delta", ok_reset, "before=3 after=0 delta=3")

    # Probe-ext graph safety: capture/replay must never call .item()/.tolist()/.cpu().
    probe._reset_state()
    probe.STATE["rank"] = 3
    probe.STATE["mode"] = "capture"
    trap_cache = {"bad_route": TrapTensor([1, 0], trap=True),
                  "token_err": TrapTensor([1, 0], trap=True),
                  "relay_err": TrapTensor([1, 0], trap=True)}
    trap_scalar = TrapTensor(5, trap=True)
    tbuf = FakeBuf(trap_cache, trap_scalar)
    tb = probe._probe_take_bad_combine(tbuf, trap_cache, "capture")
    ta = probe._probe_take_bad_combine(tbuf, trap_cache, "capture")
    ev_c = probe._record_probe_sample(tbuf, "combine_end", meta={"T": 2}, before=tb,
                                      after=ta, phase="combine_end", mode="capture", cache=trap_cache)
    trap_calls = len(trap_scalar.calls) + sum(len(t.calls) for t in trap_cache.values())
    ok_capture = (isinstance(ev_c, dict) and trap_calls == 0 and
                  ev_c["sync_skipped"] is True and ev_c["mode"] == "capture" and
                  ev_c["bad_combine_before"] is None and ev_c["token_err"] is None and
                  ev_c["tensor_sync_ops"] == [] and
                  probe.STATE["deferred_reads"] >= 1)
    check("probe_ext_graph_no_sync", ok_capture, "trap_calls=0 sync_skipped=True")

    # Deferred capture event must be post-processed at the next eager read with breakdown.
    probe.STATE["mode"] = "eager"
    ecache = {"bad_route": TrapTensor([0, 0]), "token_err": TrapTensor([0, 0]),
             "relay_err": TrapTensor([0, 1])}
    esc = TrapTensor(7)
    ebuf = FakeBuf(ecache, esc)
    eb = probe._probe_take_bad_combine(ebuf, ecache, "eager")
    ea = probe._probe_take_bad_combine(ebuf, ecache, "eager")
    ev_e = probe._record_probe_sample(ebuf, "check_capacity_overflow", meta={"T": 2},
                                      before=eb, after=ea,
                                      capacity_info={"capacity": 0, "pad": 0, "bad_meta": 0,
                                                     "bad_combine": 7, "bad_wait": 0},
                                      reset=False, phase="capacity", mode="eager", cache=ecache)
    ok_post = (isinstance(ev_e, dict) and ev_c.get("deferred_postprocess") is True and
               ev_c.get("postprocess", {}).get("resolved_at_seq") == ev_e.get("seq") and
               probe.STATE["deferred_events_resolved"] >= 1 and
               len(probe.STATE["deferred_postprocess"]) >= 1)
    check("probe_ext_deferred_postprocess", ok_post, "capture event resolved at eager read")

    sh = open(os.path.join(HERE, "npu_w1_model_smoke.sh"), encoding="utf-8").read()
    for label, fn in (("EXPECT_SMOKE_PROBE", "w1_smoke_probe.py"),
                      ("EXPECT_SMOKE_LAUNCHER", "w1_model_smoke_launcher.py"),
                      ("EXPECT_SMOKE_DECIDER", "w1_smoke_decider.py")):
        m = re.search(r"^%s=([0-9a-f]{64})$" % label, sh, re.M)
        got = sha(os.path.join(HERE, fn))
        check("pin_%s" % label, bool(m) and m.group(1) == got, "got=%s" % got)

    for token in ("flock -n 9", "trap on_exit EXIT INT TERM", "systemctl stop ub950-api.service",
                  "UB950_EP_COMBINE_DIRECT=\"$direct_flag\"", "PROD_CACHE_SNAPSHOT",
                  "RESTORE_DONE", "ISOLATION_VERIFY_PRE", "W1_MODEL_SMOKE_WINDOW verdict=PASS",
                  "bad_combine", "bad_wait", "--seqs \"$SEQS\"", "out_tokens",
                  "W1_SMOKE_PROBE_DIR", "W1_BADCOMBINE_PROBE", "W1_PROBE_RING_MAX"):
        check("shell_anchor_%s" % token.split()[0], token in sh, token)
    check("no_placeholder_pending", "PENDING" not in sh and "@{PIN_SPECS" not in sh)

    # Probe must not import torch at top-level (host-safe import) and no unsafe sync helper calls.
    import ast
    src = open(os.path.join(HERE, "w1_smoke_probe.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    top_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            top_imports.append(node.module or "")
    check("probe_no_torch_top_import", "torch" not in top_imports and "deep_ep" not in top_imports,
          ",".join(top_imports))
    check("probe_schema_anchor", "w1-badcombine-probe-ext/v1" in src and
          "_read_scalar_tensor" in src and "_record_probe_sample" in src,
          "schema/helpers present")

    verdict = "PASS" if not errors else "FAIL"
    print("SELFTEST_W1_MODEL_SMOKE_HOST verdict=%s checks_failed=%d" % (verdict, len(errors)))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
