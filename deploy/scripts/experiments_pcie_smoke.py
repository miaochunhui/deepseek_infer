"""EP7 PCIe 回退的最小 smoke 驱动：缩短 profile/上下文以绕开 CANN 9.2.1 bisheng 在
get_sparse_mqa_logits_metadata 大 capacity 模板上的编译器崩溃；跑通后输出 token 与墙钟。

用法（7 卡，先 export 回退开关）：
  DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1 \
  DEEPINFER_DISABLE_SYNC_GUARD=1 python experiments_pcie_smoke.py --batch 2048 --len 4096
"""
import argparse
import os
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--batch", default=2048, type=int, help="max_num_batched_tokens（profile/前向规模）")
parser.add_argument("--len", default=4096, type=int, help="max_model_len")
parser.add_argument("--seqs", default=2, type=int)
parser.add_argument("--out_tokens", default=8, type=int)
parser.add_argument("--prompt", default="你好，请用一句话介绍杭州。")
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

    prompts = [args.prompt]
    sampling_params = [SamplingParams(max_tokens=args.out_tokens, ignore_eos=True)]
    t0 = time.perf_counter()
    outputs = llm.generate(prompts=prompts, sampling_params=sampling_params,
                           multi_modal_data=None, use_tqdm=False)
    wall = time.perf_counter() - t0
    n_tok = sum(len(o) for o in outputs)
    if dp_rank == 0:
        for i, out in enumerate(outputs):
            text = llm.llm_engine.tokenizer.decode([x.token_id for x in out])
            print("SMOKE_SAMPLE dp=%d sample=%d gen_tokens=%d text=%r" % (dp_rank, i, len(out), text), flush=True)
        print("SMOKE_RESULT verdict=%s ranks=%d gen_tokens_total=%d wall_s=%.3f tokens_per_s=%.2f len=%d batch=%d"
              % ("PASS" if n_tok > 0 else "FAIL", DP, n_tok, wall, n_tok / wall if wall > 0 else 0.0,
                 args.len, args.batch), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP)
