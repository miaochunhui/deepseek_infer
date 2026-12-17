"""直连逐步计时版 8×950PR 五点性能基准（替换旧 margin 差分口径）。

口径（同一节点 8 rank DP+EP8；rank0 落盘结果）：
  - 直接驱动 engine.add_request/step()，每次 engine.step() 量真实墙钟。
  - prefill 墙钟 = max_tokens=1 运行中从开始到最后一个产出请求结束的 kind=="step" 墙钟之和（chunked_prefill=True
    时 N=32 长 prompt 会跨多个 prompt 步；含调度起始占位步，短/长同 N 差分时抵消；不含收尾空 step 与 flush 步）。
    marginal prefill 吞吐 = (pt_long-pt_short)*N / (t_long-t_short)。
  - decode 步墙钟 = max_tokens=1+K 运行中所有请求都已进入 decode 后（该步全部 out_counts>=2）的 engine.step()
    墙钟的中位数；不混入 placeholder 步、prefill 步与 flush 步；tok/s/user = 1/step；整节点 N 路吞吐 = N/step。
  - TTFT 直接值 = 长 prompt 的 engine 侧 prefill 总墙钟 t_long（不含 HTTP/网络，不是 SLA）。
  - 显式 pin: DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1、DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1、
    DEEPINFER_USE_NEXTN_DECODE=0、DEEPINFER_LOGGING_INTERVAL_STEP=1000000、
    DEEPINFER_ZERO_OVERHEAD_SCHEDULING=${DEEPINFER_ZERO_OVERHEAD_SCHEDULING:-1}（与 NORMAL 引擎
    EngineArgs.__post_init__ 的默认一致、售卖服务同为 1；显式传 0 可对照，实测同脚本 ZOS=0 慢 0.81–0.87 ms/步）。

用法（远端 /home/mch/dev/DeepInfer）：
  python3 -u examples/experiments_pcie_metrics.py --seqs 1,4,8,16,32 --out_tokens 16 --repeats 3 --out_json ...
"""
import argparse
import copy
import json
import os
import socket
import statistics
import time

import numpy as np

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=8, type=int)
parser.add_argument("--batch", default=2048, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--seqs", default="1,4,8,16,32")
parser.add_argument("--out_tokens", default=16, type=int, help="每个请求 decode 步数 K（请求 max_tokens=1+K）")
parser.add_argument("--repeats", default=3, type=int)
parser.add_argument("--long_tokens", default=200, type=int)
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--mode-label", default="direct_step")
parser.add_argument("--eplb", type=int, default=0)
parser.add_argument("--max-seqs", default=0, type=int, help="0 => max(seqs)")
parser.add_argument("--out_json", default="/home/mch/dev/bench-noub/ub950_direct_metrics.json")
args = parser.parse_args()
EP = args.ep
SEQS = [int(s) for s in args.seqs.split(",") if s.strip()]
K = args.out_tokens


def main(dp_size: int, dp_rank: int) -> None:
    os.environ["DEEPINFER_PREFILL_ATTEMPT_INTERVAL"] = "1"
    os.environ["DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL"] = "1"
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = os.environ.get("DEEPINFER_USE_NEXTN_DECODE", "0")
    os.environ["DEEPINFER_LOGGING_INTERVAL_STEP"] = "1000000"
    os.environ.setdefault("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "1")
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=bool(args.eplb))
    max_seqs = args.max_seqs if args.max_seqs > 0 else max(SEQS)
    llm = create_llm(
        args.model_name, dp_rank, ep_size=EP, cp_size=1,
        env={"DEEPINFER_LOGGING_INTERVAL_STEP": "1000000"},
        data_parallel_size=dp_size, max_num_batched_tokens=args.batch,
        max_model_len=args.len, max_num_seqs=max_seqs, gpu_memory_utilization=args.gpu_mem,
        lookahead_tokens=0,
    )
    from deepinfer.sampling_params import SamplingParams
    from deepinfer._C.engine import RequestOutput

    engine = llm.llm_engine
    tok = engine.tokenizer
    short = "你好"
    long_prompt = ("杭州是浙江省的省会城市，历史悠久，风景秀丽。" * 8)[: args.long_tokens]
    pt_short = len(tok.encode(short, add_special_tokens=False))
    pt_long = len(tok.encode(long_prompt, add_special_tokens=False))

    def run_direct(prompts, max_tokens):
        sps = [SamplingParams(max_tokens=max_tokens, ignore_eos=True) for _ in prompts]
        for i, (p, sp) in enumerate(zip(prompts, sps)):
            ids = np.asarray(tok.encode(p, add_special_tokens=False), dtype=np.int32)
            engine.add_request(user_id="0", request_id="direct_%d_%d_%d" % (dp_rank, time.time_ns(), i),
                               sampling_params=copy.deepcopy(sp), prompt_token_ids=ids,
                               multi_modal_data={"image_bytes": [], "image_sizes": []})
        steps = []
        while True:
            unfinished = engine.has_unfinished_requests()
            t0 = time.perf_counter()
            outs = engine.step() if unfinished else engine.flush_inflight_reqs()
            dt = (time.perf_counter() - t0) * 1000.0
            nos = []
            for raw in outs:
                o = RequestOutput.clone(raw)
                nos.append(int(o.num_output_tokens))
            steps.append({"wall_ms": dt, "outs": len(outs), "out_counts": nos, "kind": "step" if unfinished else "flush"})
            if not unfinished:
                break
            if len(steps) > 4096:
                raise RuntimeError("too many steps")
        # max_tokens=1: every kind=="step" step up to and including the last step that emitted a token is prompt
        # work (chunked_prefill=True can split N=32 long prompts across several steps; a trailing step after all
        # requests finish is excluded). A leading idle scheduling step (~1.5 ms) is included and cancels in Δt.
        last_out_idx = max((i for i, s in enumerate(steps)
                            if s["kind"] == "step" and s["outs"]), default=-1)
        prefill_steps = [s for s in steps[:last_out_idx + 1] if s["kind"] == "step"]
        if max_tokens == 1 and not any(c == 1 for s in prefill_steps for c in s["out_counts"]):
            raise RuntimeError("no prefill output step found: %s" % (steps[:5],))
        prefill_wall = sum(s["wall_ms"] for s in prefill_steps)
        if max_tokens == 1:
            decode_walls = []
        else:
            decode_walls = [s["wall_ms"] for s in steps
                            if s["kind"] == "step" and s["outs"] == len(prompts) and min(s["out_counts"]) >= 2]
        return {"prefill_ms": prefill_wall, "prefill_step_count": len(prefill_steps),
                "prefill_step_detail": [
                    {"i": i, "kind": s["kind"], "wall_ms": round(s["wall_ms"], 4),
                     "outs": s["outs"], "min_out": min(s["out_counts"]) if s["out_counts"] else None,
                     "max_out": max(s["out_counts"]) if s["out_counts"] else None}
                    for i, s in enumerate(steps[:last_out_idx + 1])
                ] if max_tokens == 1 else None,
                "decode_walls_ms": decode_walls, "all_steps": steps}

    def median(xs):
        return statistics.median(xs) if xs else float("nan")

    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": socket.gethostname(), "script": "examples/experiments_pcie_metrics.py",
        "mode": args.mode_label,
        "protocol": {
            "method": "direct engine.step() wall-clock per-step timing (no margin differencing)",
            "prefill_step": "sum of all engine.step walls in max_tokens=1 run (covers chunked prefill; excludes final flush)",
            "prefill_tok_s_whole_node": "(pt_long-pt_short)*N / (t_long-t_short) [tok/s, marginal]",
            "ttft_ms_direct": "t_long: engine-side prefill total wall for N long prompts (excludes HTTP/network; not SLA)",
            "decode_step": "requests max_tokens=1+K; decode walls = steps with all N outputs present and num_output_tokens>=2; median",
            "decode_tok_s_user": "1000/decode_step_ms",
            "decode_tok_s_whole_node": "N*1000/decode_step_ms",
            "K": K, "repeats": args.repeats, "long_tokens_chars": args.long_tokens,
            "cudagraph_batch_size_interval": os.environ.get("DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL"),
            "zero_overhead_scheduling": os.environ.get("DEEPINFER_ZERO_OVERHEAD_SCHEDULING"),
            "prefill_attempt_interval": os.environ.get("DEEPINFER_PREFILL_ATTEMPT_INTERVAL"),
            "nextn": os.environ.get("DEEPINFER_USE_NEXTN_DECODE"),
            "eplb": args.eplb,
        },
        "config": {
            "ep": EP, "dp_size": dp_size, "batch": args.batch, "max_model_len": args.len,
            "max_num_seqs": max_seqs, "gpu_mem": args.gpu_mem,
            "ub_ep": os.environ.get("DEEPINFER_UB_EP"), "pcie_ep": os.environ.get("DEEPINFER_PCIE_EP"),
            "prompt_tokens_short": pt_short, "prompt_tokens_long": pt_long,
        },
        "ladder": [],
    }

    def write_result(partial=False):
        if dp_rank != 0:
            return
        result["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        if partial:
            result["partial"] = True
        else:
            result.pop("partial", None)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, args.out_json)
        print("METRICS_JSON_PARTIAL", args.out_json, "rows=%d" % len(result["ladder"]), flush=True)

    ub_capacity_gate = os.environ.get("DEEPINFER_UB_EP", "0") == "1"
    if ub_capacity_gate:
        import gc as _gc
        import math as _math
        import torch as _torch
        from deep_ep import UBMemEPBuffer as _UBMemEPBuffer

        def _ub_buffers():
            return [o for o in _gc.get_objects() if isinstance(o, _UBMemEPBuffer)]

        def _reset_capacity_overflow():
            bufs = _ub_buffers()
            with _torch.inference_mode():
                for buf in bufs:
                    buf.check_capacity_overflow(raise_on_overflow=False, reset=True)
                if hasattr(_torch, "npu"):
                    _torch.npu.synchronize()
            return len(bufs)

        def _read_capacity_overflow():
            bufs = _ub_buffers()
            with _torch.inference_mode():
                return [buf.check_capacity_overflow(raise_on_overflow=False, reset=False) for buf in bufs]

        def _stat_capacity(num_rows, num_buckets, sigma, margin):
            # Mirror deep_ep/buffers/ub_ep.py::stat_capacity for the runtime geometry check.
            if num_rows <= 0:
                return 1
            p = 1.0 / num_buckets
            mean = num_rows * p
            std = _math.sqrt(num_rows * p * (1.0 - p))
            return int(min(num_rows, max(1, _math.ceil(mean + sigma * std) + margin)))

        def _flag(name, default="0"):
            return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")

        _require_fast_tn = _flag("DEEPINFER_CAP_GATE_REQUIRE_FAST_TN")
        _fast_env_disabled = ("0", "false", "no", "off")
        _fast_master_enabled = os.environ.get("UB950_EP_FAST", "1").strip().lower() not in _fast_env_disabled
        _fast_tn_enabled = os.environ.get("UB950_EP_FAST_TN", "1").strip().lower() not in _fast_env_disabled

        def _ub_path_snapshot(N):
            reports, caches = [], []
            with _torch.inference_mode():
                for buf in _ub_buffers():
                    try:
                        rep = dict(buf.capacity_report())
                    except Exception as exc:
                        rep = {"error": repr(exc)}
                    reports.append(rep)
                    try:
                        cache_map = getattr(buf, "_static_cache", {})
                    except Exception:
                        cache_map = {}
                    for c in list(cache_map.values()) if isinstance(cache_map, dict) else []:
                        if not isinstance(c, dict):
                            continue
                        try:
                            if int(c.get("T", -1)) != N:
                                continue
                            caches.append({
                                "T": int(c.get("T", -1)), "K": int(c.get("K", -1)),
                                "E": int(c.get("E", -1)), "align": int(c.get("align", -1)),
                                "C": int(c.get("C", -1)), "m_recv": int(c.get("m_recv", -1)),
                                "n": int(c.get("n", -1)),
                                "fast_tn": bool(c.get("fast_tn", False)),
                                "fast_t1": bool(c.get("fast_t1", False)),
                            })
                        except Exception as exc:
                            caches.append({"error": repr(exc)})
            required = bool(_require_fast_tn and N > 1)
            path = {"required": required, "fast_tn_env_enabled": bool(_fast_tn_enabled),
                    "fast_env_enabled": bool(_fast_master_enabled),
                    "report": reports, "static_cache_TN": caches, "checks": [], "ok": True}
            if not required:
                return path
            if not (_fast_master_enabled and _fast_tn_enabled):
                path["checks"].append("fast_tn_env_disabled(UB950_EP_FAST=%s,UB950_EP_FAST_TN=%s)" % (
                    os.environ.get("UB950_EP_FAST"), os.environ.get("UB950_EP_FAST_TN")))
            if not reports:
                path["checks"].append("no_buffer")
            for rep in reports:
                if "error" in rep:
                    path["checks"].append("capacity_report_error:%s" % rep["error"])
                    continue
                sigma, margin = rep.get("cap_sigma"), rep.get("cap_margin")
                if not isinstance(sigma, (int, float)) or not isinstance(margin, int):
                    path["checks"].append("report_missing_sigma_margin")
                    continue
                fast_caches = [c for c in caches if isinstance(c, dict) and c.get("fast_tn")]
                if not fast_caches:
                    path["checks"].append("no_fast_tn_cache_T%d" % N)
                    continue
                matched = False
                for c in fast_caches:
                    C, m_recv, K, n = c.get("C", -1), c.get("m_recv", -1), c.get("K", -1), c.get("n", -1)
                    if C <= 0 or m_recv <= 0 or m_recv % C != 0 or K <= 0:
                        continue
                    S = m_recv // C
                    exp_C = _stat_capacity(2 * N * K, 2 * S, float(sigma), int(margin))
                    if (C == exp_C and n == N * K and
                            rep.get("last_capacity") == C and rep.get("last_m_recv") == m_recv and
                            rep.get("last_n") == n):
                        matched = True
                        break
                if not matched:
                    path["checks"].append(
                        "geometry_mismatch(sigma=%s,margin=%s,last_n=%s,last_capacity=%s,"
                        "last_m_recv=%s,caches=%s)" % (
                            sigma, margin, rep.get("last_n"), rep.get("last_capacity"),
                            rep.get("last_m_recv"),
                            [(c.get("T"), c.get("K"), c.get("C"), c.get("m_recv"), c.get("fast_tn"))
                             for c in fast_caches]))
            if path["checks"]:
                path["ok"] = False
            return path

    capacity_failures = []
    for N in SEQS:
        sp_prompts = [short] * N
        lp_prompts = [long_prompt] * N
        # warmup exact shapes (capture graphs + JIT + allocations)
        run_direct(sp_prompts, 1)
        run_direct(lp_prompts, 1)
        run_direct(sp_prompts, 1 + K)
        if ub_capacity_gate:
            ub_reset_n = 0
            _reset_error = None
            try:
                ub_reset_n = _reset_capacity_overflow()
                if ub_reset_n == 0:
                    _reset_error = "no UBMemEPBuffer found after warmup"
            except Exception as exc:
                _reset_error = repr(exc)
            if _reset_error is None:
                print("CAP_GATE_RESET rank=%d N=%d buffers=%d" % (dp_rank, N, ub_reset_n), flush=True)
            else:
                capacity_failures.append({"N": N, "check": "reset", "error": _reset_error})
                print("CAP_GATE_RESET rank=%d N=%d buffers=%d error=%s" % (
                    dp_rank, N, ub_reset_n, _reset_error), flush=True)
        s_pre, l_pre, dec, pre_steps, pre_detail = [], [], [], [], []
        for _ in range(args.repeats):
            r = run_direct(sp_prompts, 1)
            s_pre.append(r["prefill_ms"])
            r = run_direct(lp_prompts, 1)
            l_pre.append(r["prefill_ms"])
            pre_steps.append(r["prefill_step_count"])
            pre_detail.append(r["prefill_step_detail"])
            r = run_direct(sp_prompts, 1 + K)
            dec.append(r["decode_walls_ms"])
        if ub_capacity_gate:
            _cap_read_error = None
            try:
                _cap_infos = _read_capacity_overflow()
            except Exception as exc:
                _cap_infos = []
                _cap_read_error = repr(exc)
            _cap_bad = bool(_cap_read_error) or (not _cap_infos) or any(
                info.get("capacity", 0) != 0 or info.get("pad", 0) != 0 or info.get("bad_meta", 0) != 0
                for info in _cap_infos)
            _path = _ub_path_snapshot(N)
            if _path.get("required") and not _path.get("ok"):
                _cap_bad = True
            _cap_entry = {
                "rank": dp_rank,
                "n_buffers": len(_cap_infos),
                "capacity": max((info.get("capacity") for info in _cap_infos), default=None),
                "pad": max((info.get("pad") for info in _cap_infos), default=None),
                "bad_meta": max((info.get("bad_meta") for info in _cap_infos), default=None),
                "buffers": _cap_infos,
                "path": _path,
                "gate": "FAIL" if _cap_bad else "PASS",
            }
            if _cap_read_error:
                _cap_entry["read_error"] = _cap_read_error
            if _cap_bad:
                capacity_failures.append({"N": N, "check": _cap_entry})
            print("CAP_GATE_CHECK rank=%d N=%d info=%s" % (
                dp_rank, N, json.dumps(_cap_entry, sort_keys=True, default=str)), flush=True)
            if _path.get("required"):
                print("CAP_PATH_CHECK rank=%d N=%d verdict=%s detail=%s" % (
                    dp_rank, N, "PASS" if _path.get("ok") else "FAIL",
                    ",".join(_path.get("checks") or []) or "ok"), flush=True)
            for _bi, _buf in enumerate(_ub_buffers()):
                _rep = _buf.capacity_report() if hasattr(_buf, "capacity_report") else {}
                _caches = {}
                for _k, _v in getattr(_buf, "_static_cache", {}).items():
                    try:
                        _caches[str(_k)] = {
                            "T": _v.get("T"), "K": int(_v.get("K", -1)), "n": int(_v.get("n", -1)),
                            "C": _v.get("C"), "m_recv": _v.get("m_recv"),
                            "cap_tier": _v.get("cap_tier"), "cap_sigma": _v.get("cap_sigma"),
                            "cap_margin": _v.get("cap_margin"),
                            "fast_t1": bool(_v.get("fast_t1")), "fast_tn": bool(_v.get("fast_tn")),
                        }
                    except Exception:
                        pass
                print("CAP_REPORT rank=%d N=%d idx=%d report=%s cache=%s" % (
                    dp_rank, N, _bi, json.dumps(_rep, sort_keys=True, default=str),
                    json.dumps(_caches, sort_keys=True, default=str)), flush=True)
        t_short = median(s_pre)
        t_long = median(l_pre)
        all_dec = [x for rep in dec for x in rep]
        if len(all_dec) < K:
            # some repeats may omit trailing step; use per-repeat medians then median
            per_rep = [median(rep) for rep in dec if rep]
            dec_step = median(per_rep)
        else:
            dec_step = median(all_dec)
        dt_prefill = t_long - t_short
        pre_tok_s = (pt_long - pt_short) * N / (dt_prefill / 1000.0) if dt_prefill > 0 else float("nan")
        row = {
            "N": N,
            "prefill_step_ms_short": round(t_short, 3),
            "prefill_step_ms_long": round(t_long, 3),
            "prefill_tok_s": round(pre_tok_s, 2),
            "ttft_ms_direct": round(t_long, 2),
            "decode_step_ms": round(dec_step, 4),
            "decode_tok_s_user": round(1000.0 / dec_step, 3),
            "decode_tok_s_whole_node": round(N * 1000.0 / dec_step, 2),
            "samples": {
                "prefill_short_ms": [round(x, 3) for x in s_pre],
                "prefill_long_ms": [round(x, 3) for x in l_pre],
                "prefill_long_step_counts": pre_steps,
                "prefill_long_step_detail": pre_detail,
                "decode_walls_median_ms": [round(median(x), 4) for x in dec],
                "decode_walls_min_ms": [round(min(x), 4) if x else None for x in dec],
                "decode_walls_max_ms": [round(max(x), 4) if x else None for x in dec],
                "decode_walls_all_ms": [[round(y, 4) for y in x] for x in dec],
                "decode_steps_per_rep": [len(x) for x in dec],
            },
        }
        if ub_capacity_gate:
            row["capacity_overflow"] = _cap_entry
        result["ladder"].append(row)
        write_result(partial=True)
        if dp_rank == 0:
            print("METRICS_ROW mode=%s N=%d prefill_tok_s=%.2f decode_step_ms=%.3f decode_tok_s_user=%.2f "
                  "decode_tok_s_whole_node=%.1f ttft_ms=%.1f K_steps=%s" % (
                      args.mode_label, N, row["prefill_tok_s"], row["decode_step_ms"], row["decode_tok_s_user"],
                      row["decode_tok_s_whole_node"], row["ttft_ms_direct"], row["samples"]["decode_steps_per_rep"]),
                  flush=True)

    if ub_capacity_gate:
        _capacity_gate_ok = not capacity_failures
        result["capacity_gate"] = {
            "verdict": "PASS" if _capacity_gate_ok else "FAIL",
            "rank": dp_rank,
            "require_fast_tn": bool(_require_fast_tn),
            "cap_sigma_env": os.environ.get("UB950_EP_CAP_SIGMA"),
            "cap_margin_env": os.environ.get("UB950_EP_CAP_MARGIN"),
            "fast_tn_env": os.environ.get("UB950_EP_FAST_TN"),
            "fast_tn_enabled": bool(_fast_tn_enabled),
            "fast_env": os.environ.get("UB950_EP_FAST"),
            "fast_env_enabled": bool(_fast_master_enabled),
            "failures": capacity_failures,
        }
    else:
        _capacity_gate_ok = True
    write_result(partial=False)
    print("METRICS_JSON", args.out_json, flush=True)
    print("METRICS_RESULT verdict=%s mode=%s rows=%d" % (
        "PASS" if _capacity_gate_ok else "FAIL", args.mode_label, len(result["ladder"])), flush=True)
    if ub_capacity_gate:
        print("CAP_GATE_FINAL rank=%d verdict=%s failures=%s" % (
            dp_rank, "PASS" if _capacity_gate_ok else "FAIL",
            json.dumps(capacity_failures, sort_keys=True, default=str)), flush=True)
    llm.close()
    if not _capacity_gate_ok:
        raise AssertionError("capacity gate failed (rank=%d): %s" % (
            dp_rank, json.dumps(capacity_failures, sort_keys=True, default=str)))


if __name__ == "__main__":
    launch_dp(main, EP)
