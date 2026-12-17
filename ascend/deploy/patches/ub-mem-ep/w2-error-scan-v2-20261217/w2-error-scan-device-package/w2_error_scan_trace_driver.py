#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal read-only 8-rank trace driver for P1b location/C4-independence check.

NOT EXECUTED / NOT QUALIFIED on NPU in the offline prerequisite bundle.  It is
a target-side design implementation using only existing DeepInfer APIs observed
in v25/probes/profile_n4_v25.py and rank-skew-candidate style profiler usage;
no production source/config/cache is modified and no service is stopped or
started by this file.  It must run later in an owner-approved stopped window,
covered by the owner_window_gate lease, with timeout supplied by run_trace_min_v3.sh.

Coverage: fresh independent process per point (N=4 anchor + N=8/16/32 P1b
targets; N=1 supported if specifically approved/reconciled).  It warms decode
outside the profiler, synchronizes + settles, runs exactly K active engine.step
calls with host step markers around each, records active token-count increments
and step markers sidecar, and exports kernel_details.csv/task_time.csv for all
8 ranks.  No new NPU kernel is compiled or launched.  Step markers are host-
profiler annotations/sidecar markers; device row grouping is K x 40 final
kernels and is checked by analyze_trace_v3.py.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SCHEMA_CAPTURE = "p1b-trace-capture/1"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _host_barrier(run_dir: str, rank: int, tag: str, n: int = 8, timeout_s: float = 180.0) -> None:
    bdir = os.path.join(run_dir, "barrier", tag)
    os.makedirs(bdir, exist_ok=True)
    tmp = os.path.join(bdir, ".r%d.tmp" % rank)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("1\n")
    os.replace(tmp, os.path.join(bdir, "r%d.ready" % rank))
    deadline = time.monotonic() + float(timeout_s)
    while True:
        if all(os.path.isfile(os.path.join(bdir, "r%d.ready" % r)) for r in range(n)):
            return
        if time.monotonic() > deadline:
            got = [r for r in range(n) if os.path.isfile(os.path.join(bdir, "r%d.ready" % r))]
            raise RuntimeError("host barrier %s timeout: ready=%r" % (tag, got))
        time.sleep(0.05)


def _fail_gate(res: dict) -> None:
    reasons = res.get("reasons") or [res.get("gate")]
    raise SystemExit("P1B_TRACE_OWNER_GATE_FAIL " + "; ".join(str(x) for x in reasons[:10]))


def _validate_gate(lease_path: str, point: int, manifest_path: str, program_path: str) -> dict:
    res = OWG.validate_lease(lease_path, scope="trace", point=point,
                             manifest_path=manifest_path,
                             capture_program_path=program_path, now=None)
    if res.get("gate") != "PASS":
        _fail_gate(res)
    return res


def _load_lease(lease_path: str) -> dict:
    with open(lease_path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    if not isinstance(obj, dict):
        raise SystemExit("lease must be JSON object")
    return obj


def _profile_step_marker(npu_prof, torch, name: str, record_function_supported: bool):
    if not record_function_supported:
        return contextlib.nullcontext(), False
    fn = getattr(npu_prof, "record_function", None)
    try:
        if callable(fn):
            return fn(name), True
    except Exception:
        pass
    try:
        fn = getattr(getattr(torch, "autograd", None), "profiler", None)
        fn = getattr(fn, "record_function", None)
        if callable(fn):
            return fn(name), True
    except Exception:
        pass
    return contextlib.nullcontext(), False


def _counts(outs, RequestOutput):
    vals = []
    for o in outs:
        try:
            vals.append(int(RequestOutput.clone(o).num_output_tokens))
        except Exception:
            vals.append(-1)
    return sorted(vals)


def main_rank(dp_size: int, dp_rank: int, a) -> None:
    # Standalone trace driver (no lease gate; window script owns service exclusivity).
    os.environ.setdefault("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "1")
    os.environ["DEEPINFER_PREFILL_ATTEMPT_INTERVAL"] = "1"
    os.environ["DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL"] = "1"
    os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")
    root = a.deepinfer_root
    fork = a.ub_fork
    for p in (os.path.join(root, "examples"), root, fork):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(root)
    import numpy as np
    from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
    setup_common_env(model_name=DEFAULT_MODEL_NAME, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=False)
    llm = create_llm(
        DEFAULT_MODEL_NAME, dp_rank, ep_size=8, cp_size=1, data_parallel_size=dp_size,
        env={"DEEPINFER_LOGGING_INTERVAL_STEP": "1000000"},
        max_num_batched_tokens=a.batch, max_model_len=a.length,
        max_num_seqs=a.max_seqs, gpu_memory_utilization=a.gpu_mem,
        lookahead_tokens=0,
    )
    import torch
    import torch_npu
    import torch_npu.profiler as npu_prof
    from deepinfer.sampling_params import SamplingParams
    from deepinfer._C.engine import RequestOutput
    engine = llm.llm_engine
    tok = engine.tokenizer
    run_dir = a.out
    raw_dir = os.path.join(run_dir, "raw", "r%d" % dp_rank)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "status"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "prof", "r%d" % dp_rank), exist_ok=True)
    markers_path = os.path.join(raw_dir, "markers.jsonl")
    status = {
        "rank": dp_rank, "pid": os.getpid(), "n": a.n, "t": a.n,
        "active_steps": a.active_steps, "status": "error", "errors": [],
        "warnings": [],
        "owner_window_id": a.window_id, "run_id": a.run_id,
        "started_at": _utc_now(), "record_function_available": False,
        "active_counts": [], "step_markers": [],
    }
    errors = status["errors"]
    markers_fh = open(markers_path, "w", encoding="utf-8")
    def marker(ev: str, g: int, counts_before=None, counts_after=None, rf=False):
        rec = {"event": ev, "step": g, "rank": dp_rank, "n": a.n,
               "counts_before": counts_before, "counts_after": counts_after,
               "wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
               "record_function_used": bool(rf)}
        markers_fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        markers_fh.flush()
    try:
        pids = np.asarray(tok.encode("你好", add_special_tokens=False), dtype=np.int32)
        def submit(tag: str, max_tokens: int):
            base = "p1b_%d_%s_%d" % (dp_rank, tag, time.time_ns())
            for i in range(a.n):
                sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
                engine.add_request(user_id="0", request_id="%s_%d" % (base, i),
                                   sampling_params=sp, prompt_token_ids=pids,
                                   multi_modal_data={"image_bytes": [], "image_sizes": []})
        def drain():
            guard = 0
            while engine.has_unfinished_requests():
                cs = _counts(engine.step(), RequestOutput)
                if not cs:
                    time.sleep(a.settle_seconds)
                guard += 1
                if guard > 4096:
                    raise RuntimeError("too many warm steps")
            engine.flush_inflight_reqs()
        # Warm one complete request batch outside profiler (multimodal worker gets chance to settle).
        submit("warm_done", 1)
        drain()
        torch.npu.synchronize()
        time.sleep(a.settle_seconds)
        # FIXED number of warmup steps on every rank. Do NOT break here on local
        # RequestOutput counts and do NOT call engine.has_unfinished_requests():
        # that method is a DP-collective all_reduce, and RequestOutput delivery can
        # lag one step on an individual rank. A local early break left one rank in
        # has_unfinished_requests() while peers waited at the host barrier, deadlocking
        # the run (observed on target at N=1; 5 fixed steps still yielded only 2 tokens on slow ranks).
        warm_steps = a.warm_decode + 8
        max_tokens = 1 + warm_steps + a.active_steps + 2
        submit("trace", max_tokens)
        base_counts = []
        for g in range(warm_steps):
            cs = _counts(engine.step(), RequestOutput)
            if g == warm_steps - 1:
                if len(cs) != a.n or min(cs) < 1 + a.warm_decode:
                    raise RuntimeError("trace warmup counts not ready after %d steps: %r" % (warm_steps, cs))
                if max(cs) > max_tokens - a.active_steps:
                    raise RuntimeError("trace requests near completion before profiler window: %r" % cs)
                base_counts = cs
        torch.npu.synchronize()
        time.sleep(a.settle_seconds)
        status["warmup_decode_steps_completed"] = warm_steps
        status["pre_window_counts"] = base_counts
        _host_barrier(run_dir, dp_rank, "pre")

        # Try the Text/AiCoreNone minimal export; fallback to proven Level1+PipeUtilization.
        try:
            exp = npu_prof._ExperimentalConfig(
                export_type=[npu_prof.ExportType.Text],
                profiler_level=npu_prof.ProfilerLevel.Level1,
                aic_metrics=npu_prof.AiCMetrics.AiCoreNone,
                l2_cache=False, mstx=False, op_attr=False,
                data_simplification=True, record_op_args=False)
            prof_kind = "level1_aicnone_text"
        except Exception as exc:  # noqa: BLE001
            status["warnings"].append("preferred profiler config failed: %r; fallback Level1+PipeUtilization" % (exc,))
            exp = npu_prof._ExperimentalConfig(
                profiler_level=npu_prof.ProfilerLevel.Level1,
                aic_metrics=npu_prof.AiCMetrics.PipeUtilization, l2_cache=False)
            prof_kind = "level1_pipeutilization_fallback"
        status["profiler_config"] = prof_kind
        prof_root = os.path.join(run_dir, "prof", "r%d" % dp_rank)
        handler = npu_prof.tensorboard_trace_handler(str(prof_root), worker_name="rank%d" % dp_rank,
                                                    analyse_flag=True, async_mode=False)
        rf_supported = bool(callable(getattr(npu_prof, "record_function", None)))
        status["record_function_available"] = rf_supported
        prof = npu_prof.profile(
            activities=[npu_prof.ProfilerActivity.CPU, npu_prof.ProfilerActivity.NPU],
            on_trace_ready=handler, record_shapes=False, profile_memory=False,
            with_stack=False, with_flops=False, with_modules=False, experimental_config=exp)
        prof.__enter__()
        prof_active = True
        try:
            _host_barrier(run_dir, dp_rank, "prof_entered")
            expected = base_counts
            active = []
            for g in range(a.active_steps):
                before = list(base_counts)
                marker("step_begin", g, counts_before=before)
                t0 = time.perf_counter()
                ctx, used = _profile_step_marker(npu_prof, torch, "p1b_trace_step_%d_r%d" % (g, dp_rank), rf_supported)
                try:
                    with ctx:
                        outs = engine.step()
                finally:
                    pass
                dt = (time.perf_counter() - t0) * 1000.0
                cs = _counts(outs, RequestOutput)
                exp_counts = sorted(x + 1 for x in before)
                ok_step = (len(cs) == a.n and cs == exp_counts)
                if not ok_step:
                    errors.append("active step %d counts=%r expected=%r" % (g, cs, exp_counts))
                base_counts = cs if len(cs) == a.n and all(x > 0 for x in cs) else base_counts
                status["active_counts"].append(list(cs))
                status["step_markers"].append({"step": g, "counts_before": before,
                                               "counts_after": cs, "wall_ms": round(dt, 4),
                                               "record_function_used": bool(used)})
                marker("step_end", g, counts_before=before, counts_after=cs, rf=used)
                active.append({"g": g, "counts": cs, "ok": ok_step, "wall_ms": round(dt, 4)})
            torch.npu.synchronize()
            status["active"] = active
        finally:
            try:
                torch.npu.synchronize()
            except Exception:
                pass
            if prof_active:
                prof.__exit__(None, None, None)
        # Locate exactly one Text-export kernel_details.csv and task_time.csv under this rank prof dir.
        kd_files, tt_files = [], []
        for dirpath, _dirs, files in os.walk(prof_root):
            for fn in files:
                if fn == "kernel_details.csv":
                    kd_files.append(os.path.join(dirpath, fn))
                elif fn == "task_time.csv":
                    tt_files.append(os.path.join(dirpath, fn))
        if len(kd_files) != 1 or len(tt_files) != 1:
            raise RuntimeError("expected exactly one kernel_details/task_time CSV, got %d/%d" % (len(kd_files), len(tt_files)))
        kd_dst = os.path.join(raw_dir, "kernel_details.csv")
        tt_dst = os.path.join(raw_dir, "task_time.csv")
        shutil.copyfile(kd_files[0], kd_dst)
        shutil.copyfile(tt_files[0], tt_dst)
        status["kernel_details_sha256"] = _sha_file(kd_dst)
        status["task_time_sha256"] = _sha_file(tt_dst)
        status["active_count"] = len(status["active_counts"])
        status["ok"] = bool(not errors and len(status["active_counts"]) == a.active_steps)
        print("P1B_TRACE_RANK_DONE rank=%d ok=%s N=%d steps=%d rf=%s profiler=%s" % (
              dp_rank, status["ok"], a.n, len(status["active_counts"]), rf_supported, prof_kind), flush=True)
    except Exception:
        errors.append(traceback.format_exc()[-3000:])
        status["ok"] = False
        print("P1B_TRACE_RANK_FAIL rank=%d %s" % (dp_rank, errors[-1].splitlines()[-1] if errors[-1].splitlines() else "failed"), flush=True)
    finally:
        markers_fh.close()
        status["ended_at"] = _utc_now()
        status["markers_sha256"] = _sha_file(markers_path) if os.path.isfile(markers_path) else None
        status["status"] = "ok" if status.get("ok") is True else "error"
        status["gate_signature_verified"] = False
        _write_json(os.path.join(run_dir, "status", "r%d.json" % dp_rank), status)
        try:
            _host_barrier(run_dir, dp_rank, "pre_close", timeout_s=60.0)
        except Exception:
            pass
        try:
            llm.close()
        except Exception:
            pass
    _host_barrier(run_dir, dp_rank, "status_written")
    if dp_rank == 0:
        cap = {
            "schema": SCHEMA_CAPTURE, "synthetic_fixture": False,
            "run_id": a.run_id, "window_id": a.window_id,
            "owner": "lead",
            "lease_sha256": "",
            "capture_program_sha256": _sha_file(os.path.abspath(__file__)),
            "bundle_manifest_sha256": "",
            "n": a.n, "t": a.n, "active_steps": a.active_steps, "layers_per_step": 40,
            "warmup_decode_steps": a.warm_decode, "settle_seconds": a.settle_seconds,
            "gpu_memory_utilization": a.gpu_mem, "max_num_seqs": a.max_seqs,
            "capture_path": "minimal_trace_driver.py",
            "run_started_at": a.run_started_at, "started_at": a.run_started_at, "ended_at": _utc_now(),
            "marker_policy": "host profiler range + raw/markers.jsonl sidecar; device grouping by K x 40 final kernels",
            "new_npu_kernel_added": False,
            "owner_stop_recovery_ref": "",
            "ranks": {},
        }
        all_ok = True
        for r in range(8):
            p = os.path.join(run_dir, "status", "r%d.json" % r)
            if not os.path.isfile(p):
                all_ok = False
                cap["ranks"][str(r)] = {"status": "error", "errors": ["missing rank status"]}
                continue
            with open(p, "r", encoding="utf-8") as fh:
                st = json.load(fh)
            ok = st.get("status") == "ok" and not st.get("errors")
            all_ok = all_ok and ok
            cap["ranks"][str(r)] = {
                "status": st.get("status"), "errors": st.get("errors", []),
                "warnings": st.get("warnings", []),
                "active_counts": st.get("active_counts", []),
                "step_markers": st.get("step_markers", []),
                "record_function_available": bool(st.get("record_function_available", False)),
                "kernel_details_sha256": st.get("kernel_details_sha256"),
                "task_time_sha256": st.get("task_time_sha256"),
                "markers_sha256": st.get("markers_sha256"),
                "pid": st.get("pid"),
            }
        cap["capture_ok"] = bool(all_ok)
        _write_json(os.path.join(run_dir, "capture_manifest.json"), cap)
        print("P1B_TRACE_DRIVER_DONE ok=%s N=%d out=%s" % (all_ok, a.n, run_dir), flush=True)


def _entry(dp_size: int, dp_rank: int) -> None:
    raw = json.loads(os.environ["P1B_TRACE_ARGS_JSON"])
    a = argparse.Namespace(**raw)
    main_rank(dp_size, dp_rank, a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deepinfer-root", required=True)
    ap.add_argument("--ub-fork", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--active-steps", type=int, default=2)
    ap.add_argument("--warm-decode", type=int, default=2)
    ap.add_argument("--settle-seconds", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--window-id", default="n32-trace")
    args = ap.parse_args(argv)
    if args.active_steps < 1 or args.active_steps > 4:
        ap.error("--active-steps must be 1..4")
    if args.warm_decode < 1 or args.settle_seconds < 0 or args.settle_seconds > 5:
        ap.error("bad warm/settle")
    if args.max_seqs is None:
        args.max_seqs = args.n
    if args.max_seqs != args.n:
        ap.error("exact bucket requires --max-seqs == --n")
    if args.gpu_mem != 0.85:
        ap.error("gpu_memory_utilization is frozen at 0.85")
    if args.n not in (1, 4, 8, 16, 32):
        ap.error("N must be in {1,4,8,16,32}")
    if os.path.exists(args.out):
        raise SystemExit("refusing existing --out; a fresh run dir is required")
    os.makedirs(args.out, mode=0o700)
    run_started_at = _utc_now()
    args_json = {
        "window_id": args.window_id,
        "deepinfer_root": args.deepinfer_root, "ub_fork": args.ub_fork,
        "n": args.n, "out": args.out, "run_id": args.run_id,
        "active_steps": args.active_steps, "warm_decode": args.warm_decode,
        "settle_seconds": args.settle_seconds, "batch": args.batch, "length": args.length,
        "max_seqs": args.max_seqs, "gpu_mem": args.gpu_mem,
        "run_started_at": run_started_at,
    }
    _write_json(os.path.join(args.out, "run_intent.json"), args_json)
    os.environ["P1B_TRACE_ARGS_JSON"] = json.dumps(args_json, ensure_ascii=False)
    for p in (os.path.join(args.deepinfer_root, "examples"), args.deepinfer_root, args.ub_fork):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(args.deepinfer_root)
    from _launch import launch_dp
    launch_dp(_entry, 8)
    cap_path = os.path.join(args.out, "capture_manifest.json")
    if not os.path.isfile(cap_path):
        print("P1B_TRACE_DRIVER_FAIL no_capture_manifest", flush=True)
        return 2
    with open(cap_path, "r", encoding="utf-8") as fh:
        cap = json.load(fh)
    ok = bool(cap.get("capture_ok")) and all(v.get("status") == "ok" for v in cap.get("ranks", {}).values())
    print("P1B_TRACE_DRIVER verdict=%s N=%d out=%s" % ("PASS" if ok else "FAIL", args.n, args.out), flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
