#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-process host->device engram two-pass numerical check.

Loads the model ONCE per rank (EP7, eager), then generates the same prompts twice
with fixed per-sequence sampling seeds:

  pass A: DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE unset        -> engram host fetch (oracle)
  pass B: DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1 (decode)   -> real device-only fetch

Because both passes run in the same process on the same engine with the same
sampling seeds, any token difference is attributable to the engram fetch path
alone (this removes the cross-process RNG / rank-scheduling nondeterminism that
made the 3-arm token compare inconclusive).

Verdict lines:
  ENGRAM_TWOPASS rank=<r> verdict=PASS|FAIL prompt=<i> identical=<bool> first_diff=<pos|None>
  ENGRAM_TWOPASS_RESULT verdict=PASS|FAIL ranks_passed=<n>/<n> device_fetch_calls=<n>

Run (eager, EP7):
  DEEPINFER_ENFORCE_EAGER=1 python experiments_pcie_engram_twopass.py --out_dir DIR
"""
from __future__ import annotations

import argparse
import json
import os
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

DEFAULT_PROMPTS = [
    "你好，请用一句话介绍杭州。",
    "杭州是浙江省的省会城市，历史悠久，风景秀丽。",
]
SAMPLING_SEED = 20261103

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--seqs", default=2, type=int)
parser.add_argument("--batch", default=512, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--out_tokens", default=8, type=int)
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--out_dir", default="/home/mch/dev/bench-noub/engram_grapthsafe/twopass")
parser.add_argument("--noise_floor", action="store_true",
                    help="also run the host path twice (pass A2) to measure the same-code token noise floor")
args = parser.parse_args()

EP = args.ep
DP = EP
TRACKED_FILES = (
    "deepinfer/pcie_ep_static.py",
    "deepinfer/pcie_ep.py",
    "deepinfer/pcie_engram.py",
)


def _file_md5(rel_path: str) -> str | None:
    import hashlib

    try:
        with open(rel_path, "rb") as fh:
            return hashlib.md5(fh.read()).hexdigest()
    except OSError:
        return None


def main(dp_size: int, dp_rank: int) -> None:
    # Same-process comparison requires eager: no capture, no graph bucket padding.
    os.environ["DEEPINFER_ENFORCE_EAGER"] = "1"
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=False)
    llm = create_llm(
        args.model_name, dp_rank,
        ep_size=EP, cp_size=1,
        env={"DEEPINFER_LOGGING_INTERVAL_STEP": "10"},
        data_parallel_size=dp_size,
        max_num_batched_tokens=args.batch,
        max_num_seqs=max(args.seqs, 2),
        max_model_len=args.len,
        gpu_memory_utilization=args.gpu_mem,
        lookahead_tokens=0,
    )
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from deepinfer.sampling_params import SamplingParams

    prompts = DEFAULT_PROMPTS[: args.seqs]

    def generate(tag: str):
        sampling_params = [SamplingParams(max_tokens=args.out_tokens, ignore_eos=True,
                                          temperature=0.0, seq_seed=SAMPLING_SEED + index)
                           for index in range(len(prompts))]
        started = time.perf_counter()
        outputs = llm.generate(prompts=prompts, sampling_params=sampling_params,
                               multi_modal_data=None, use_tqdm=False)
        wall = time.perf_counter() - started
        records = [{"prompt": prompt, "token_ids": [int(item.token_id) for item in output],
                    "text": llm.llm_engine.tokenizer.decode([int(item.token_id) for item in output])}
                   for prompt, output in zip(prompts, outputs)]
        return {"tag": tag, "wall_s": round(wall, 3), "records": records}

    def device_calls() -> int:
        buffer = userbuffer.engram
        if buffer is None or not hasattr(buffer, "graph_safe_counters"):
            return 0
        return int(buffer.graph_safe_counters()["graph_safe_calls"])

    calls_before = device_calls()
    os.environ.pop("DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE", None)
    host_pass = generate("host")
    calls_after_host = device_calls()  # must not grow on the host path

    # Same-code, same-engine noise floor: if two identical host passes already differ,
    # the token-level criterion itself is below this machine's run-to-run noise.
    noise_floor = None
    if args.noise_floor:
        host_pass_2 = generate("host_again")
        noise_floor = [{"prompt": left["prompt"],
                        "identical": left["token_ids"] == right["token_ids"],
                        "left": left["token_ids"], "right": right["token_ids"]}
                       for left, right in zip(host_pass["records"], host_pass_2["records"])]
        for index, item in enumerate(noise_floor):
            print("ENGRAM_NOISE_FLOOR rank=%d prompt=%d identical=%s host_ids=%s host_ids_2=%s"
                  % (dp_rank, index, item["identical"], item["left"], item["right"]), flush=True)

    os.environ["DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE"] = "1"
    device_pass = generate("device")
    calls_after_device = device_calls()

    failures = []
    for index, (left, right) in enumerate(zip(host_pass["records"], device_pass["records"])):
        identical = left["token_ids"] == right["token_ids"]
        first_diff = None
        if not identical:
            first_diff = next((pos for pos, (a, b) in enumerate(zip(left["token_ids"], right["token_ids"]))
                               if a != b), min(len(left["token_ids"]), len(right["token_ids"])))
            failures.append("prompt %d first_diff=%s host=%s device=%s"
                            % (index, first_diff, left["token_ids"], right["token_ids"]))
        print("ENGRAM_TWOPASS rank=%d verdict=%s prompt=%d identical=%s first_diff=%s host_ids=%s device_ids=%s"
              % (dp_rank, "PASS" if identical else "FAIL", index, identical, first_diff,
                 left["token_ids"], right["token_ids"]), flush=True)

    host_calls = calls_after_host - calls_before
    device_calls_used = calls_after_device - calls_after_host
    if device_calls_used <= 0:
        failures.append("device path was not used in pass B (graph_safe_calls delta=0)")
    if host_calls != 0:
        failures.append("host pass A unexpectedly used the device path (delta=%d)" % host_calls)
    verdict = "PASS" if not failures else "FAIL"
    print("ENGRAM_TWOPASS_RESULT rank=%d verdict=%s ranks_passed=1/1 device_fetch_calls=%d host_pass_calls=%d %s"
          % (dp_rank, verdict, device_calls_used, host_calls,
             "" if not failures else "failures=%r" % failures), flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    payload = {"rank": dp_rank, "world": dp_size, "verdict": verdict, "failures": failures,
               "host_pass": host_pass, "device_pass": device_pass,
               "device_fetch_calls": device_calls_used, "host_pass_device_calls": host_calls,
               "noise_floor": noise_floor,
               "sampling": {"temperature": 0.0, "ignore_eos": True, "seq_seed_base": SAMPLING_SEED},
               "files_md5": {name: _file_md5(name) for name in TRACKED_FILES},
               "env": {name: os.environ.get(name) for name in (
                   "DEEPINFER_ENFORCE_EAGER", "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE",
                   "DEEPINFER_PCIE_EP_STATIC")}}
    with open(os.path.join(args.out_dir, "rank%d.json" % dp_rank), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP)
