"""诊断脚本：定位每次 llm.generate() 里约 2.8-4s 的固定开销去了哪里（Graph-safe 收口用）。

做法：
1) 把 engine.step 与 engine.flush_inflight_reqs 包一层计时，得到单次 generate 的逐步墙钟与 flush 墙钟；
2) 用 deepinfer.timer.cpu_timer 的快照差，给出该次 generate 内各 CPU 记录项（schedule/run_workers/
   prepare_input/worker.post_process...）的耗时；
3) 分别计时 generate 的 add_request 段与 run_engine 段。
只做诊断，不改引擎代码；输出 PROBE_JSON 一行供解析。
"""
import argparse
import json
import statistics
import time

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
parser.add_argument("--ep", default=7, type=int)
parser.add_argument("--batch", default=512, type=int)
parser.add_argument("--len", default=32768, type=int)
parser.add_argument("--gpu_mem", default=0.85, type=float)
parser.add_argument("--eplb", type=int, default=0)
parser.add_argument("--repeats", default=2, type=int)
parser.add_argument("--out_json", default="/home/mch/dev/bench-noub/engine_overhead_probe.json")
args = parser.parse_args()
EP = args.ep


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(model_name=args.model_name, sampler_force_topk=4096,
                     set_override_experts=True, enable_eplb=bool(args.eplb))
    llm = create_llm(args.model_name, dp_rank, ep_size=EP, cp_size=1,
                     env={"DEEPINFER_LOGGING_INTERVAL_STEP": "1"}, data_parallel_size=dp_size,
                     max_num_batched_tokens=args.batch, max_model_len=args.len,
                     max_num_seqs=32, gpu_memory_utilization=args.gpu_mem, lookahead_tokens=0)
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.timer import cpu_timer

    engine = llm.llm_engine
    short = "你好"
    long_prompt = ("杭州是浙江省的省会城市，历史悠久，风景秀丽。" * 8)[:200]

    def run_with_timing(prompts, out_tokens):
        sps = [SamplingParams(max_tokens=out_tokens, ignore_eos=True) for _ in prompts]
        before = dict(cpu_timer.times)
        calls_before = dict(cpu_timer.called)
        steps = []
        flushes = []
        orig_step = engine.step
        orig_flush = engine.flush_inflight_reqs

        def timed_step():
            t0 = time.perf_counter()
            r = orig_step()
            steps.append(time.perf_counter() - t0)
            return r

        def timed_flush():
            t0 = time.perf_counter()
            r = orig_flush()
            flushes.append(time.perf_counter() - t0)
            return r

        engine.step = timed_step
        engine.flush_inflight_reqs = timed_flush
        t_add0 = time.perf_counter()
        for i, p in enumerate(prompts):
            llm._add_request(p, sps[i], None, None)
        t_add = time.perf_counter() - t_add0
        t0 = time.perf_counter()
        outputs = llm._run_engine(False)
        wall = time.perf_counter() - t0
        engine.step = orig_step
        engine.flush_inflight_reqs = orig_flush
        after = dict(cpu_timer.times)
        after_calls = dict(cpu_timer.called)
        deltas = {}
        for k, v in after.items():
            d = v - before.get(k, 0.0)
            n = after_calls.get(k, 0) - calls_before.get(k, 0)
            if abs(d) > 1e-4 or n > 0:
                deltas[k] = {"t": round(d, 4), "n": n}
        n_out = sum(len(o) for o in outputs)
        return {"wall_s": round(wall, 4), "add_s": round(t_add, 4),
                "steps": [round(x, 4) for x in steps], "step_sum": round(sum(steps), 4),
                "flush_s": [round(x, 4) for x in flushes], "n_out": n_out,
                "cpu_timer_deltas": dict(sorted(deltas.items(), key=lambda kv: -kv[1]["t"])[:20])}

    # 预热
    run_with_timing([short], 2)
    run_with_timing([short], 2)

    cases = [("N1_out1", [short], 1), ("N1_out2", [short], 2),
             ("N16_out1", [short] * 16, 1), ("N16_out2", [short] * 16, 2)]
    results = []
    for name, prompts, out in cases:
        reps = [run_with_timing(prompts, out) for _ in range(args.repeats)]
        results.append({"case": name, "reps": reps})
        print("PROBE_CASE", name, json.dumps(reps, ensure_ascii=False), flush=True)

    if dp_rank == 0:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump({"cases": results}, fh, ensure_ascii=False, indent=1)
        print("PROBE_JSON", args.out_json, flush=True)
        print("PROBE_RESULT verdict=PASS cases=%d" % len(results), flush=True)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, EP)
