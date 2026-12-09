"""ub950 数值等价对照 v2（2026-12-10）：教师强制固定 token 轨迹，比较 PCIe 回退与 UB_MEM EP 的每步
token_logprobs（以及 top 候选），避免贪心 argmax 在近并列 logits 上因微小归约顺序差异导致的轨迹分叉。

用法（由 run-ub950.sh parity 调用）：
  UB950_PROFILE=pcie  bash run-ub950.sh parity
  UB950_PROFILE=ubmem bash run-ub950.sh parity
输出每 dp_rank / 每 prompt 的 `PARITY_SAMPLE dp=... sample=... ids=[...] lps=[...] top_ids=[[...]] top_lps=[[...]]`。
"""
import argparse
import time
from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

PROMPTS = ["你好，请用一句话介绍杭州。", "1+1等于几？请直接回答。"]
GOLDEN = [223, 2788, 642, 34543, 6657, 24463, 320, 223]

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=8, type=int)
parser.add_argument("--batch", default=2048, type=int)
parser.add_argument("--len", default=16384, type=int)
parser.add_argument("--seqs", default=2, type=int)
parser.add_argument("--eplb", default=0, type=int)
parser.add_argument("--top_logprobs", default=3, type=int)
args = parser.parse_args()
EP = args.ep
DP = EP


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=0,
                     set_override_experts=True, enable_eplb=bool(args.eplb))
    llm = create_llm(
        args.model_name, dp_rank,
        ep_size=EP, cp_size=1,
        env={"DEEPINFER_LOGGING_INTERVAL_STEP": "10"},
        data_parallel_size=dp_size,
        max_num_batched_tokens=args.batch,
        max_model_len=args.len,
        max_num_seqs=args.seqs,
        gpu_memory_utilization=0.85,
        lookahead_tokens=0,
    )
    from deepinfer.sampling_params import SamplingParams
    # temperature=1 + top_p=1/top_k=-1 so token_logprobs are true full-vocab model logprobs; golden_token_ids
    # pins the autoregressive trajectory so pcie/ubmem are compared on identical prefixes.
    sps = [
        SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=len(GOLDEN), ignore_eos=True,
                       golden_token_ids=list(GOLDEN), top_logprobs=args.top_logprobs)
        for _ in PROMPTS
    ]
    t0 = time.perf_counter()
    outputs = llm.generate(prompts=list(PROMPTS), sampling_params=sps,
                           multi_modal_data=None, use_tqdm=False)
    wall = time.perf_counter() - t0
    for i, out in enumerate(outputs):
        ids = [int(x.token_id) for x in out]
        lps = [round(float(x.token_logprobs), 6) for x in out]
        top_ids = [[int(v) for v in (x.top_token_ids or [])] for x in out]
        top_lps = [[round(float(v), 6) for v in (x.top_logprobs or [])] for x in out]
        print("PARITY_SAMPLE dp=%d sample=%d n=%d ids=%s lps=%s top_ids=%s top_lps=%s" % (
            dp_rank, i, len(ids), ids, lps, top_ids, top_lps), flush=True)
    if dp_rank == 0:
        print("PARITY_RESULT ranks=%d samples=%d per_sample_tokens=%s wall_s=%.3f" % (
            DP, len(outputs), [len(o) for o in outputs], wall), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP)
