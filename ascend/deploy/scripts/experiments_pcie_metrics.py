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
    EngineArgs.__post_init__ 的默认一致、售卖服务同为 1；显式传 0 可对照，实测 ZOS=0 会慢 ~1.5–1.7 ms/步）。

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
        tmp = args.out_json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, args.out_json)
        print("METRICS_JSON_PARTIAL", args.out_json, "rows=%d" % len(result["ladder"]), flush=True)

    for N in SEQS:
        sp_prompts = [short] * N
        lp_prompts = [long_prompt] * N
        # warmup exact shapes (capture graphs + JIT + allocations)
        run_direct(sp_prompts, 1)
        run_direct(lp_prompts, 1)
        run_direct(sp_prompts, 1 + K)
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
        result["ladder"].append(row)
        write_result(partial=True)
        if dp_rank == 0:
            print("METRICS_ROW mode=%s N=%d prefill_tok_s=%.2f decode_step_ms=%.3f decode_tok_s_user=%.2f "
                  "decode_tok_s_whole_node=%.1f ttft_ms=%.1f K_steps=%s" % (
                      args.mode_label, N, row["prefill_tok_s"], row["decode_step_ms"], row["decode_tok_s_user"],
                      row["decode_tok_s_whole_node"], row["ttft_ms_direct"], row["samples"]["decode_steps_per_rep"]),
                  flush=True)

    write_result(partial=False)
    print("METRICS_JSON", args.out_json, flush=True)
    print("METRICS_RESULT verdict=PASS mode=%s rows=%d" % (args.mode_label, len(result["ladder"])), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)
