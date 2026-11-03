"""EP7 PCIe 回退：分形状预热 + 分相计时的推理性能基准（Graph-safe 收口用）。

为什么不用旧 experiments_pcie_aggbench.py：
  旧脚本只跑 run([short], 1) 做预热，新并发档 N 的首次 generate 仍会包含该 batch shape 的
  JIT 编译 / EPLB 重排 / 图相关一次性开销（实测约 4 s 固定开销），导致 decode tok/s/user
  被严重低估，且不同 out_tokens 档位不可比。本脚本对每个待测配置先做**完全同形状**的预热，
  再用「同批 prompt 的 out_tokens=1 与 1+K 两次墙钟之差」抽 decode 每步稳态墙钟。

测量口径（每个并发档 N，每 rank 有 N 路并发；7 rank 数据并行）：
  prefill 边际吞吐  = (pt_long - pt_short) / (t_long(out=1) - t_short(out=1))      [tok/s/rank]
  decode 每步墙钟    = (t_out(1+K) - t_out(1)) / K                                  [s/step]
  decode tok/s/GPU   = N / decode_step_s                                           [tok/s/rank]
  decode tok/s/agg7  = EP * N / decode_step_s                                      [tok/s, 7 rank 聚合]
  decode tok/s/user  = 1 / decode_step_s                                           [tok/s/请求]
  TTFT 批墙钟        = t_long(out=1)（N 路长 prompt 批预填墙钟，不是逐请求 p50 分位）
以上每项测 repeats 次，主值为中位数，同时保留全部样本与最小值。

用法（远端 /home/mch/dev/DeepInfer）：
  source /home/mch/dev/deepinfer-env.sh
  export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1
  export DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
  export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
  python -u examples/experiments_pcie_metrics.py --seqs 1,2,4,8,16,32 --out_tokens 16 \
      --mode-label graph --out_json /home/mch/dev/bench-noub/metrics_graph.json
"""
import argparse
import json
import os
import socket
import statistics
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--batch", default=512, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--seqs", default="1,2,4,8,16,32")
parser.add_argument("--out_tokens", default=16, type=int, help="每个请求生成的 token 数 K")
parser.add_argument("--repeats", default=2, type=int)
parser.add_argument("--long_tokens", default=200, type=int, help="长 prompt 字符数（约等于 token 数）")
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--mode-label", default="graph", help="graph / eager_static，写进结果用于报告")
parser.add_argument("--eplb", type=int, default=0, help="1=按 aggbench 默认开启 EPLB 重排；0=关闭周期/预填后重排以测稳态")
parser.add_argument("--out_json", default="/home/mch/dev/bench-noub/pcie_ep7_metrics.json")
args = parser.parse_args()
EP = args.ep
SEQS = [int(s) for s in args.seqs.split(",") if s.strip()]
K = args.out_tokens


def _median(xs):
    return statistics.median(xs) if xs else float("nan")


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=bool(args.eplb))
    llm = create_llm(args.model_name, dp_rank, ep_size=EP, cp_size=1,
                     env={"DEEPINFER_LOGGING_INTERVAL_STEP": "10"}, data_parallel_size=dp_size,
                     max_num_batched_tokens=args.batch, max_model_len=args.len,
                     max_num_seqs=max(SEQS), gpu_memory_utilization=args.gpu_mem,
                     lookahead_tokens=0)
    from deepinfer.sampling_params import SamplingParams

    short = "你好"
    long_prompt = ("杭州是浙江省的省会城市，历史悠久，风景秀丽。" * 8)[: args.long_tokens]
    pt_short = len(llm.llm_engine.tokenizer.encode(short))
    pt_long = len(llm.llm_engine.tokenizer.encode(long_prompt))

    def run(prompts, out_tokens):
        sps = [SamplingParams(max_tokens=out_tokens, ignore_eos=True) for _ in prompts]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts=prompts, sampling_params=sps,
                               multi_modal_data=None, use_tqdm=False)
        dt = time.perf_counter() - t0
        n_out = sum(len(o) for o in outputs)
        assert n_out >= len(prompts) * out_tokens or out_tokens == 1, (n_out, len(prompts), out_tokens)
        return dt, n_out

    def measure(fn, repeats):
        xs = []
        for _ in range(repeats):
            xs.append(fn())
        return xs

    ladder = []
    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": socket.gethostname(),
        "script": "examples/experiments_pcie_metrics.py",
        "mode": args.mode_label,
        "engram_graph_safe_env": os.environ.get("DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE", "0"),
        "enforce_eager_env": os.environ.get("DEEPINFER_ENFORCE_EAGER", "0"),
        "ep_static_env": os.environ.get("DEEPINFER_PCIE_EP_STATIC", "0"),
        "protocol": {
            "method": "same-shape warmup then margin-based phase timing",
            "warmup": "each (prompt-set, out_tokens) shape run once before measuring",
            "decode_step": "(median_wall(out=1+K) - median_wall(out=1)) / K",
            "prefill_tok_s": "(pt_long-pt_short)*N / (median_wall_long(out=1)-median_wall_short(out=1))",
            "decode_tok_s_per_gpu": "N / decode_step_s (single rank); agg7 = EP * that",
            "ttft_batch_ms": "raw median wall of N long prompts with out_tokens=1; CONTAMINATED by per-generate harness overhead, do not publish",
            "ttft_est_ms": "DERIVED = (long_out1 - short_out1) + decode_step: marginal batch prefill wall + 1 decode step; use this for publishing, label as derived",
            "harness_fixed_overhead_ms": "per-generate engine placeholder-step overhead (observed ~2.7s, ~67 placeholder forwards); not a token-level serving metric",
            "repeats": args.repeats,
            "K": K,
            "long_tokens": args.long_tokens,
            "eplb": "enabled" if args.eplb else "disabled for steady-state measurement",
        },
        "config": {
            "ep": EP, "batch": args.batch, "max_model_len": args.len,
            "gpu_mem": args.gpu_mem, "nextn": os.environ.get("DEEPINFER_USE_NEXTN_DECODE", "5"),
            "index_attn_memory_limit": os.environ.get("DEEPINFER_INDEX_ATTN_MEMORY_LIMIT"),
            "pcie_fallback": os.environ.get("DEEPINFER_PCIE_FALLBACK", "0"),
            "pcie_engram": os.environ.get("DEEPINFER_PCIE_ENGRAM", "0"),
            "pcie_ep": os.environ.get("DEEPINFER_PCIE_EP", "0"),
            "npu_summary": "7x Ascend 950PR (PCIe, no UB)",
        },
        "ladder": ladder,
    }

    def write_result(partial: bool = False) -> None:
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
        print("METRICS_JSON_PARTIAL", args.out_json, "rows=%d" % len(ladder), flush=True)

    for N in SEQS:
        short_p = [short] * N
        long_p = [long_prompt] * N
        # ---- 同形状预热：每个待测配置各跑一次完全相同形状（编译/重排一次性开销落在预热里）----
        run(short_p, 1)
        run(long_p, 1)
        run(short_p, 1 + K)
        # ---- 测量 ----
        s1 = measure(lambda: run(short_p, 1)[0], args.repeats)
        l1 = measure(lambda: run(long_p, 1)[0], args.repeats)
        sk = measure(lambda: run(short_p, 1 + K)[0], args.repeats)
        t_short1, t_long1, t_outk = _median(s1), _median(l1), _median(sk)
        dec_step = (t_outk - t_short1) / K
        pre_tok_s = (pt_long - pt_short) * N / (t_long1 - t_short1) if (t_long1 - t_short1) > 0 else float("nan")
        print("METRICS_SAMPLES mode=%s N=%d short1=%s long1=%s outK=%s" % (args.mode_label, N, [round(x,3) for x in s1], [round(x,3) for x in l1], [round(x,3) for x in sk]), flush=True)
        row = {
            "N": N,
            "prefill_tok_s_per_rank": round(pre_tok_s, 3),
            "prefill_tok_s_agg7": round(EP * pre_tok_s, 2),
            "decode_step_s": round(dec_step, 6),
            "decode_step_ms": round(dec_step * 1000.0, 3),
            "decode_tok_s_per_gpu": round(N / dec_step, 3) if dec_step > 0 else float("nan"),
            "decode_tok_s_agg7": round(EP * N / dec_step, 2) if dec_step > 0 else float("nan"),
            "decode_tok_s_per_user": round(1.0 / dec_step, 3) if dec_step > 0 else float("nan"),
            "ttft_batch_ms": round(t_long1 * 1000.0, 2),
            "ttft_est_ms": round((t_long1 - t_short1 + dec_step) * 1000.0, 2),
            "harness_fixed_overhead_ms": round(
                max(0.0, t_short1 - (pt_short * N / pre_tok_s if pre_tok_s == pre_tok_s else 0.0) - dec_step) * 1000.0, 2),
            "prompt_tokens_short": pt_short,
            "prompt_tokens_long": pt_long,
            "samples": {
                "short_out1_s": [round(x, 4) for x in s1],
                "long_out1_s": [round(x, 4) for x in l1],
                "short_out1plusK_s": [round(x, 4) for x in sk],
            },
        }
        ladder.append(row)
        write_result(partial=True)
        print("METRICS_ROW mode=%s N=%d prefill_tok_s_per_rank=%.2f decode_step_ms=%.2f "
              "decode_tok_s_per_gpu=%.2f decode_tok_s_per_user=%.3f ttft_batch_ms=%.1f"
              % (args.mode_label, N, row["prefill_tok_s_per_rank"], row["decode_step_ms"],
                 row["decode_tok_s_per_gpu"], row["decode_tok_s_per_user"], row["ttft_batch_ms"]),
              flush=True)

    write_result(partial=False)
    print("METRICS_JSON", args.out_json, flush=True)
    print("METRICS_RESULT verdict=PASS mode=%s rows=%d" % (args.mode_label, len(ladder)), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)