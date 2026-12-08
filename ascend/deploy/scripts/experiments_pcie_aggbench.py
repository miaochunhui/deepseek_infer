"""EP7 PCIe 回退：聚合吞吐基准（每 rank N 路并发）。"""
import argparse
import json
import os
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--batch", default=256, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--seqs", default=8, type=int)
parser.add_argument("--out_tokens", default=32, type=int)
parser.add_argument("--long_tokens", default=200, type=int)
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--out_json", default="/home/mch/dev/bench-noub/pcie_ep7_agg.json")
args = parser.parse_args()
EP = args.ep
N = args.seqs


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=True)
    llm = create_llm(args.model_name, dp_rank, ep_size=EP, cp_size=1,
                     env={"DEEPINFER_LOGGING_INTERVAL_STEP": "10"}, data_parallel_size=dp_size,
                     max_num_batched_tokens=args.batch, max_model_len=args.len,
                     max_num_seqs=max(N, 2), gpu_memory_utilization=args.gpu_mem, lookahead_tokens=0)
    from deepinfer.sampling_params import SamplingParams

    short = "你好"
    long_prompt = ("杭州是浙江省的省会城市，历史悠久，风景秀丽。" * 4)[: args.long_tokens]

    def run(prompts, out_tokens):
        sps = [SamplingParams(max_tokens=out_tokens, ignore_eos=True) for _ in prompts]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts=prompts, sampling_params=sps,
                               multi_modal_data=None, use_tqdm=False)
        dt = time.perf_counter() - t0
        n_out = sum(len(o) for o in outputs)
        return dt, n_out, outputs

    def tok_count(prompts):
        return sum(len(llm.llm_engine.tokenizer.encode(p)) for p in prompts)

    # warmup
    run([short], 1)

    results = {}
    for tag, prompts, out_tok in (
            ("decode_agg", [short] * N, args.out_tokens),
            ("prefill_agg", [long_prompt] * N, 1)):
        dt, n_out, _ = run(prompts, out_tok)
        pt = tok_count(prompts)
        # 本进程 1 个 rank；7 rank 并行 => 聚合乘 EP
        results[tag] = {"seqs": N, "prompt_tokens": pt, "out_tokens": n_out,
                        "wall_s": round(dt, 3),
                        "rank_tok_s": round((n_out if tag == "decode_agg" else pt) / dt, 3)
                        if dt > 0 else 0.0,
                        "agg_tok_s": round(EP * (n_out if tag == "decode_agg" else pt) / dt, 2)
                        if dt > 0 else 0.0}
        print("AGG_%s seqs=%d prompt_tokens=%d out_tokens=%d wall=%.3f rank_tok_s=%.2f agg7_tok_s=%.2f"
              % (tag, N, pt, n_out, dt, results[tag]["rank_tok_s"], results[tag]["agg_tok_s"]), flush=True)

    if dp_rank == 0:
        print("AGG_RESULT verdict=%s seqs=%d decode_agg7_tok_s=%.2f prefill_agg7_tok_s=%.2f"
              % ("PASS" if results["decode_agg"]["out_tokens"] > 0 else "FAIL", N,
                 results["decode_agg"]["agg_tok_s"], results["prefill_agg"]["agg_tok_s"]), flush=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1)
        print("AGG_JSON", args.out_json, flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)
