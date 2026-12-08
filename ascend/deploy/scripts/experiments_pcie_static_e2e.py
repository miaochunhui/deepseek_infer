#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型级 Graph-safe 静态 EP 端到端检查：capture 是否成功 + capture/replay 与 eager 数值（token）一致。

行为：同一个固定 prompt 集合跑 2 次 greedy 生成，打印 token ids：
  * graph 模式（不设 DEEPINFER_ENFORCE_EAGER）：第 1 次生成会触发 NPU graph capture，
    第 2 次生成走 graph replay；两次 token ids 必须完全一致（capture vs replay 数值一致）；
  * eager 模式（DEEPINFER_ENFORCE_EAGER=1）：两次 ids 也必须一致（同进程确定性基线）。
外部 driver（run_capture_replay.sh）再对比 eager-run 与 graph-run 的 ids 是否一致。

用法（远端 DeepInfer 工作树，7 卡）：
  source /home/mch/dev/deepinfer-env.sh
  python -u examples/experiments_pcie_static_e2e.py --mode-label graph --out_json /home/mch/dev/bench-noub/static-opt/e2e_graph.json
输出：E2E_RUN ... / E2E_SAMPLE ... / E2E_RESULT verdict=PASS|FAIL
"""
import argparse
import json
import os
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--batch", default=512, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--out_tokens", default=8, type=int)
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--mode-label", default="graph")
parser.add_argument("--runs", default=2, type=int)
parser.add_argument("--out_json", default="")
args = parser.parse_args()

EP = args.ep
PROMPTS = [
    "你好",
    "杭州是浙江省的省会城市，历史悠久，风景秀丽。",
    "1+1=? 只回答数字。",
]


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=False)
    llm = create_llm(args.model_name, dp_rank, ep_size=EP, cp_size=1,
                     env={"DEEPINFER_LOGGING_INTERVAL_STEP": "10"},
                     data_parallel_size=dp_size,
                     max_num_batched_tokens=args.batch, max_model_len=args.len,
                     max_num_seqs=len(PROMPTS), gpu_memory_utilization=args.gpu_mem,
                     lookahead_tokens=0)
    from deepinfer.sampling_params import SamplingParams

    runs = []
    for run_i in range(args.runs):
        sps = [SamplingParams(max_tokens=args.out_tokens, ignore_eos=True, temperature=0.0)
               for _ in PROMPTS]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts=PROMPTS, sampling_params=sps,
                               multi_modal_data=None, use_tqdm=False)
        wall = time.perf_counter() - t0
        ids = [[int(x.token_id) for x in out] for out in outputs]
        runs.append(ids)
        if dp_rank == 0:
            for i, one in enumerate(ids):
                text = llm.llm_engine.tokenizer.decode(one)
                print("E2E_SAMPLE run=%d sample=%d ids=%s text=%r" % (run_i, i, one, text), flush=True)
            print("E2E_RUN run=%d wall_s=%.3f n_out=%d mode=%s eager_env=%s graph_safe_engram_env=%s"
                  % (run_i, wall, sum(len(x) for x in ids), args.mode_label,
                     os.environ.get("DEEPINFER_ENFORCE_EAGER", "0"),
                     os.environ.get("DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE", "0")), flush=True)

    same = all(runs[i] == runs[0] for i in range(1, len(runs)))
    if dp_rank == 0:
        out = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "mode": args.mode_label,
            "enforce_eager_env": os.environ.get("DEEPINFER_ENFORCE_EAGER", "0"),
            "ep_static_env": os.environ.get("DEEPINFER_PCIE_EP_STATIC", "0"),
            "engram_graph_safe_env": os.environ.get("DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE", "0"),
            "out_tokens": args.out_tokens,
            "prompts": PROMPTS,
            "runs_token_ids": runs,
            "runs_identical": bool(same),
        }
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=1)
            print("E2E_JSON", args.out_json, flush=True)
        print("E2E_RESULT verdict=%s mode=%s runs=%d runs_identical=%s"
              % ("PASS" if same else "FAIL", args.mode_label, args.runs, same), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)
