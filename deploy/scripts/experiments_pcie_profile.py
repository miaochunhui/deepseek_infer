"""EP7 PCIe 回退推理的组件级 profiling：engram fetch / EP dispatch / EP combine / 其余。"""
import argparse
import json
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--batch", default=256, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--out_json", default="/home/mch/dev/bench-noub/pcie_ep7_profile.json")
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
    from deepinfer import pcie_ep, pcie_engram

    # 包装 engram fetch 计时
    eng = {"s": 0.0, "n": 0, "call": 0}
    cls = pcie_engram.PCIeEngramBuffer
    orig_fetch = cls.fetch

    def timed_fetch(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return orig_fetch(self, *a, **k)
        finally:
            eng["s"] += time.perf_counter() - t0
            eng["n"] += 1

    cls.fetch = timed_fetch

    def snap():
        return {"eng": dict(eng), "ep": dict(pcie_ep._STATS)}

    def diff(a, b):
        return {
            "engram_s": round(b["eng"]["s"] - a["eng"]["s"], 3),
            "engram_calls": b["eng"]["n"] - a["eng"]["n"],
            "ep_dispatch_s": round(b["ep"]["dispatch_s"] - a["ep"]["dispatch_s"], 3),
            "ep_dispatch_calls": b["ep"]["dispatch_calls"] - a["ep"]["dispatch_calls"],
            "ep_combine_s": round(b["ep"]["combine_s"] - a["ep"]["combine_s"], 3),
            "ep_combine_calls": b["ep"]["combine_calls"] - a["ep"]["combine_calls"],
        }

    def run(prompt: str, out_tokens: int):
        sp = [SamplingParams(max_tokens=out_tokens, ignore_eos=True)]
        s0 = snap()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts=[prompt], sampling_params=sp,
                               multi_modal_data=None, use_tqdm=False)
        dt = time.perf_counter() - t0
        s1 = snap()
        d = diff(s0, s1)
        d["wall_s"] = round(dt, 3)
        d["out_tokens"] = sum(len(o) for o in outputs)
        d["rest_s"] = round(dt - d["engram_s"] - d["ep_dispatch_s"] - d["ep_combine_s"], 3)
        return d

    short = "你好"
    long_prompt = "杭州是浙江省的省会城市，历史悠久，风景秀丽。" * 20
    run(short, 1)  # warmup
    pre = run(long_prompt, 1)
    dec = run(short, 9)
    if dp_rank == 0:
        print("PROFILE_PREFILL " + json.dumps(pre, ensure_ascii=False), flush=True)
        print("PROFILE_DECODE " + json.dumps(dec, ensure_ascii=False), flush=True)
        out = {"prefill": pre, "decode": dec}
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print("PROFILE_JSON", args.out_json, flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)
