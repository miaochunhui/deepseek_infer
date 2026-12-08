"""EP7 PCIe 回退的吞吐基准：一次加载模型，跑 warmup + prefill/decode 分离的多组 generate。"""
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
parser.add_argument("--long_tokens", default=200, type=int)
parser.add_argument("--out_json", default="/home/mch/dev/bench-noub/pcie_ep7_bench.json")
args = parser.parse_args()
EP = args.ep


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=True)
    llm = create_llm(args.model_name, dp_rank, ep_size=EP, cp_size=1,
                     env={"DEEPINFER_LOGGING_INTERVAL_STEP": "10"}, data_parallel_size=dp_size,
                     max_num_batched_tokens=args.batch, max_model_len=args.len,
                     max_num_seqs=2, gpu_memory_utilization=0.85, lookahead_tokens=0)
    from deepinfer.sampling_params import SamplingParams
    from deepinfer import pcie_ep

    def run(prompt: str, out_tokens: int) -> tuple[float, int]:
        sp = [SamplingParams(max_tokens=out_tokens, ignore_eos=True)]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts=[prompt], sampling_params=sp,
                               multi_modal_data=None, use_tqdm=False)
        dt = time.perf_counter() - t0
        n = sum(len(o) for o in outputs)
        return dt, n

    short = "你好"
    long_prompt = "杭州是浙江省的省会城市，历史悠久，风景秀丽。" * 20
    st = {"d_s": 0.0, "c_s": 0.0, "d_n": 0, "c_n": 0}
    results = []
    # warmup（触发全部 JIT；测时不统计）
    print("BENCH_WARMUP_START", flush=True)
    run(short, 1)
    print("BENCH_WARMUP_DONE", flush=True)
    for tag, prompt, out_tok in (("prefill_only", long_prompt, 1),
                                 ("prefill_plus16", long_prompt, 17),
                                 ("decode32_short", short, 33)):
        print("BENCH_CALL_START", tag, flush=True)
        before = dict(pcie_ep._STATS)
        dt, n = run(prompt, out_tok)
        after = dict(pcie_ep._STATS)
        ep_d = after["dispatch_s"] - before["dispatch_s"]
        ep_c = after["combine_s"] - before["combine_s"]
        p_len = len(llm.llm_engine.tokenizer.encode(prompt))
        results.append({"tag": tag, "prompt_tokens": p_len, "out_tokens": n, "wall_s": round(dt, 3),
                        "tokens_per_s": round(n / dt, 3) if dt > 0 else 0.0,
                        "ep_dispatch_s": round(ep_d, 3), "ep_combine_s": round(ep_c, 3)})
        print("BENCH_%s prompt=%d out=%d wall=%.3f tok/s=%.3f ep_comm=%.3fs"
              % (tag, p_len, n, dt, n / dt if dt > 0 else 0.0, ep_d + ep_c), flush=True)

    rd = {r["tag"]: r for r in results}
    pre = rd["prefill_only"]; tot = rd["prefill_plus16"]; dec = rd["decode32_short"]
    decode_window = tot["wall_s"] - pre["wall_s"]
    decode_tps = 16 / decode_window if decode_window > 0 else 0.0
    prefill_tps = pre["prompt_tokens"] / pre["wall_s"] if pre["wall_s"] > 0 else 0.0
    summary = {"ranks": EP, "results": results,
               "prefill_tokens_per_s": round(prefill_tps, 2),
               "decode_tokens_per_s": round(decode_tps, 2),
               "decode32_tokens_per_s_e2e": dec["tokens_per_s"],
               "ep_comm_share_prefill": round((pre["ep_dispatch_s"] + pre["ep_combine_s"]) / pre["wall_s"], 3) if pre["wall_s"] > 0 else 0}
    if dp_rank == 0:
        print("PCIE_EP7_BENCH verdict=%s ranks=%d prefill_tok_s=%.2f decode_tok_s=%.2f e2e_decode32_tok_s=%.2f ep_comm_share_prefill=%.3f"
              % ("PASS" if dec["out_tokens"] > 0 else "FAIL", EP, prefill_tps, decode_tps,
                 dec["tokens_per_s"], summary["ep_comm_share_prefill"]), flush=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        print("BENCH_JSON", args.out_json, flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)
