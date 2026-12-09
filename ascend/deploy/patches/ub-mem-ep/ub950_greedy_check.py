"""ub950 贪心等价对照（2026-12-09）：同一驱动分别以 UB950_PROFILE=pcie / ubmem 运行，比较各 dp_rank 的贪心 token id。

与 experiments_pcie_smoke.py 相同地构造引擎，但采样用 temperature=0（贪心）、2 条固定 prompt、每条 16 token，
每个 dp_rank 打印 `GREEDY_SAMPLE dp=<r> sample=<i> ids=<...> text=<...>`，父进程之外由调用方 grep 对比两次运行。
若模型路由/专家计算数值等价，两次运行的 8×2 条 token id 序列应逐条相同（bf16/fp8 量化路径一致时；末位舍入边界
偶发差异单独标注）。
用法（EP8，由 run-ub950.sh greedy 调用）：
  UB950_PROFILE=ubmem bash run-ub950.sh greedy
  UB950_PROFILE=pcie  bash run-ub950.sh greedy
"""
import argparse
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

PROMPTS = ["你好，请用一句话介绍杭州。", "1+1等于几？请直接回答。"]

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=8, type=int)
parser.add_argument("--batch", default=2048, type=int, help="max_num_batched_tokens")
parser.add_argument("--len", default=16384, type=int, help="max_model_len")
parser.add_argument("--seqs", default=2, type=int)
parser.add_argument("--out_tokens", default=16, type=int)
args = parser.parse_args()
EP = args.ep
DP = EP


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=True)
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
    sampling_params = [SamplingParams(temperature=0.0, max_tokens=args.out_tokens, ignore_eos=True) for _ in PROMPTS]
    t0 = time.perf_counter()
    outputs = llm.generate(prompts=list(PROMPTS), sampling_params=sampling_params,
                           multi_modal_data=None, use_tqdm=False)
    wall = time.perf_counter() - t0
    for i, out in enumerate(outputs):
        ids = [int(x.token_id) for x in out]
        text = llm.llm_engine.tokenizer.decode(ids)
        print("GREEDY_SAMPLE dp=%d sample=%d n=%d ids=%s text=%r" % (dp_rank, i, len(ids), ids, text), flush=True)
    if dp_rank == 0:
        print("GREEDY_RESULT ranks=%d samples=%d per_sample_tokens=%s wall_s=%.3f" % (
            DP, len(outputs), [len(o) for o in outputs], wall), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP)
