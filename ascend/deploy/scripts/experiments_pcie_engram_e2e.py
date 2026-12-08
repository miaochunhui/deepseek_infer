#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Engram device-only decode end-to-end check (token-level cross-run parity).

Each run arm loads the model under one env variant and dumps the greedy token ids
and decoded text of the same prompts, so a driver can compare the arms:

  * host      GRAPH_SAFE unset + DEEPINFER_ENFORCE_EAGER=1
              -> engram host fetch (the numerical oracle) on every step
  * dev_eager GRAPH_SAFE=1 + DEEPINFER_ENFORCE_EAGER=1
              -> prefill host fetch, decode device-only fetch, eager (no graph)
  * graph     GRAPH_SAFE=1 (capture enabled)
              -> prefill host fetch, decode device-only fetch inside NPU graphs

Verdict lines:
  E2E_RESULT tag=<t> rank=<r> verdict=PASS ...
  ENGRAM_E2E_COMPARE verdict=PASS|FAIL ref=<dir> cand=<dir> ranks=<n> ...

Usage:
  python experiments_pcie_engram_e2e.py --tag graph --out_dir /home/mch/dev/bench-noub/engram_grapthsafe/graph
  python experiments_pcie_engram_e2e.py --compare DIR_A DIR_B --ranks 7

NOTE: main must stay a module-level function: the DP launcher uses the spawn
start method, which pickles the target by reference.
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

parser = argparse.ArgumentParser()
parser.add_argument("--compare", nargs=2, default=None, metavar=("REF_DIR", "CAND_DIR"))
parser.add_argument("--tag", default="run")
parser.add_argument("--out_dir", default="/home/mch/dev/bench-noub/engram_grapthsafe/run")
parser.add_argument("--ranks", type=int, default=7, help="world size for --compare")
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--seqs", default=2, type=int)
parser.add_argument("--batch", default=512, type=int)
parser.add_argument("--len", default=4096, type=int)
parser.add_argument("--out_tokens", default=8, type=int)
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--check", action="store_true", help="exit non-zero unless the comparison passes")
args = parser.parse_args()

EP = args.ep
DP = EP
# All ranks and all arms share the same seeds, so only the engram fetch path differs.
SAMPLING_SEED = 20261103
# Recorded in every payload so evidence can be tied to the installed static-EP build.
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


def _load_rank_tree(directory: str, ranks: int) -> dict:
    payload = {}
    for rank in range(ranks):
        path = os.path.join(directory, "rank%d.json" % rank)
        with open(path, encoding="utf-8") as fh:
            payload[rank] = json.load(fh)
    return payload


def compare_mode() -> int:
    ref_dir, cand_dir = args.compare
    failures = []
    if not (os.path.isdir(ref_dir) and os.path.isdir(cand_dir)):
        print("ENGRAM_E2E_COMPARE verdict=FAIL missing dir ref=%s cand=%s" % (ref_dir, cand_dir), flush=True)
        return 1
    ref = _load_rank_tree(ref_dir, args.ranks)
    cand = _load_rank_tree(cand_dir, args.ranks)
    for rank in range(args.ranks):
        ref_records, cand_records = ref[rank]["records"], cand[rank]["records"]
        if len(ref_records) != len(cand_records):
            failures.append("rank %d prompt count %d vs %d" % (rank, len(ref_records), len(cand_records)))
            continue
        for index, (ref_record, cand_record) in enumerate(zip(ref_records, cand_records)):
            if ref_record["prompt"] != cand_record["prompt"]:
                failures.append("rank %d prompt %d differs" % (rank, index))
            if ref_record["token_ids"] != cand_record["token_ids"]:
                first = next((i for i, (a, b) in enumerate(zip(ref_record["token_ids"], cand_record["token_ids"]))
                              if a != b), None)
                failures.append("rank %d prompt %d token_ids differ at %s: ref=%s cand=%s"
                                % (rank, index, first, ref_record["token_ids"], cand_record["token_ids"]))
            elif ref_record["text"] != cand_record["text"]:
                failures.append("rank %d prompt %d text differs" % (rank, index))
    verdict = "PASS" if not failures else "FAIL"
    print("ENGRAM_E2E_COMPARE verdict=%s ref=%s cand=%s ranks=%d prompts=%d mismatches=%d %s"
          % (verdict, ref_dir, cand_dir, args.ranks, len(ref[0]["records"]), len(failures),
             "" if not failures else "failures=%r" % failures[:6]), flush=True)
    return 0 if verdict == "PASS" else 1


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=True)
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
    from deepinfer.sampling_params import SamplingParams

    prompts = DEFAULT_PROMPTS[: args.seqs]
    # Fixed per-sequence seed so the arms are comparable: SamplingParams(seq_seed=None)
    # draws a fresh random seed per process/rank, which made cross-arm token diffs pure
    # RNG noise. Same seed + temperature=0.0 => deterministic sampling for identical logits.
    sampling_params = [SamplingParams(max_tokens=args.out_tokens, ignore_eos=True,
                                      temperature=0.0, seq_seed=SAMPLING_SEED + index)
                       for index in range(len(prompts))]
    started = time.perf_counter()
    outputs = llm.generate(prompts=prompts, sampling_params=sampling_params,
                           multi_modal_data=None, use_tqdm=False)
    wall = time.perf_counter() - started
    records = []
    for prompt, output in zip(prompts, outputs):
        token_ids = [int(item.token_id) for item in output]
        records.append({
            "prompt": prompt,
            "token_ids": token_ids,
            "text": llm.llm_engine.tokenizer.decode(token_ids),
        })
    os.makedirs(args.out_dir, exist_ok=True)
    payload = {
        "tag": args.tag,
        "rank": dp_rank,
        "world": dp_size,
        "prompts": prompts,
        "out_tokens": args.out_tokens,
        "sampling": {"temperature": 0.0, "ignore_eos": True, "seq_seed_base": SAMPLING_SEED},
        "files_md5": {name: _file_md5(name) for name in TRACKED_FILES},
        "wall_s": round(wall, 3),
        "env": {name: os.environ.get(name) for name in (
            "DEEPINFER_ENFORCE_EAGER", "DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE",
            "DEEPINFER_PCIE_ENGRAM_ZERO_HOOK", "DEEPINFER_PCIE_EP_STATIC")},
        "records": records,
    }
    path = os.path.join(args.out_dir, "rank%d.json" % dp_rank)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    for index, record in enumerate(records):
        print("E2E_SAMPLE tag=%s rank=%d sample=%d ids=%s text=%r"
              % (args.tag, dp_rank, index, record["token_ids"], record["text"]), flush=True)
    ok = all(len(record["token_ids"]) == args.out_tokens and record["text"] for record in records)
    print("E2E_RESULT tag=%s rank=%d verdict=%s prompts=%d gen_tokens=%d wall_s=%.3f out_tokens=%d json=%s"
          % (args.tag, dp_rank, "PASS" if ok else "FAIL", len(records),
             sum(len(record["token_ids"]) for record in records), wall, args.out_tokens, path), flush=True)
    llm.close()


if __name__ == "__main__":
    if args.compare is not None:
        raise SystemExit(compare_mode())
    launch_dp(main, DP)
