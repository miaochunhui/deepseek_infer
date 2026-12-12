#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_bench_v2_n4.py -- layer-level dispatch/combine timing of UBMemEPBuffer on production dims.

Production dims: E=416 (52/rank), H=5120, K=6, fp8 dispatch, expert_align=64 (v2.2+).
Measures paired dispatch+combine device events (dispatch_ms / combine_ms / total) and wall per
iteration with NPU event timing, for static decode buckets (arg=32 -> static path, T=bucket)
and dynamic prefill (arg=2048 -> dynamic path, T=sizes).
Env: T_STATIC=4,8,16,32  T_DYN=4,96,384,2048  FP8=1  ITERS=10
"""
from __future__ import annotations

import os
import time
import traceback


def worker(rank, world, cfg, q):
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
        import torch
        import torch_npu  # noqa: F401
        import torch.distributed as dist
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL

        torch.npu.set_device(0)
        dev = torch.device("npu")
        dist.init_process_group("gloo", rank=rank, world_size=world)
        opt = ProcessGroupHCCL.Options()
        ep_group = dist.new_group(list(range(world)), backend="hccl", pg_options=opt)
        dist.all_reduce(torch.zeros(1, dtype=torch.float32, device=dev), group=ep_group)
        torch.npu.synchronize()
        import deep_ep

        H, K, E, align = 5120, 6, 416, 64
        max_tok = 2048
        t0 = time.time()
        buf = deep_ep.UBMemEPBuffer(
            group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
            num_topk=K, use_fp8_dispatch=bool(cfg["fp8"]),
            allow_multiple_reduction=True, explicitly_destroy=True,
        )
        if rank == 0:
            print("[r0] init %.2fs report=%s" % (time.time() - t0, buf.capacity_report()), flush=True)
        res = {}

        def bench(T: int, dynamic: bool, iters: int):
            torch.manual_seed(1000 + rank + T)
            x = (torch.randn(T, H, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)
            logits = torch.randn(T, E, dtype=torch.float32)
            tw, ti = torch.topk(logits, K, dim=1)
            tw = torch.softmax(tw, dim=1)
            ti = ti.to(torch.int64).to(dev)
            tw = tw.to(torch.float32).to(dev)
            arg = max_tok if dynamic else 32
            m_rows = (E // world) * align + 1
            expert_out = torch.zeros((m_rows, H), dtype=torch.bfloat16, device=dev)

            def step():
                ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw, num_experts=E, layer_idx=0,
                                  num_max_tokens_per_rank=arg, expert_alignment=align,
                                  async_with_compute_stream=True, defer_epilogue=True)
                rx, _tk, rw, hd = ov.current_stream_wait()
                x_in = expert_out if cfg["fp8"] else torch.zeros_like(rx)
                ov2 = buf.combine(x_in, hd, bias=None, async_with_compute_stream=True, defer_epilogue=True)
                y, _ = ov2.current_stream_wait()
                return y

            def step_events():
                ev0 = torch.npu.Event(enable_timing=True)
                evm = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                ev0.record()
                ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw, num_experts=E, layer_idx=0,
                                  num_max_tokens_per_rank=arg, expert_alignment=align,
                                  async_with_compute_stream=True, defer_epilogue=True)
                rx, _tk, rw, hd = ov.current_stream_wait()
                evm.record()
                x_in = expert_out if cfg["fp8"] else torch.zeros_like(rx)
                ov2 = buf.combine(x_in, hd, bias=None, async_with_compute_stream=True, defer_epilogue=True)
                y, _ = ov2.current_stream_wait()
                ev1.record()
                return ev0, evm, ev1, y

            step()
            torch.npu.synchronize()
            # event-level phase timing (device)
            pairs = []
            for _ in range(iters):
                pairs.append(step_events())
            torch.npu.synchronize()
            disp_ms, comb_ms, tot_ms = [], [], []
            for e0, em, e1, _y in pairs:
                d = e0.elapsed_time(em)
                t = e0.elapsed_time(e1)
                disp_ms.append(d)
                comb_ms.append(t - d)
                tot_ms.append(t)
            disp_ms.sort(); comb_ms.sort(); tot_ms.sort()
            def med(arr):
                return round(arr[len(arr) // 2], 4)
            # wall timing with a fresh event span around iters
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            w0 = time.perf_counter()
            ev0.record()
            for _ in range(iters):
                step()
            ev1.record()
            torch.npu.synchronize()
            wall_ms = round((time.perf_counter() - w0) * 1000 / iters, 4)
            span_ms = round(ev0.elapsed_time(ev1) / iters, 4)
            ovf = buf.check_capacity_overflow(reset=True)
            return {
                "device_total_min": tot_ms[0], "device_total_med": med(tot_ms), "device_total_max": tot_ms[-1],
                "dispatch_med": med(disp_ms), "combine_med": med(comb_ms),
                "span_avg": span_ms, "wall_avg": wall_ms, "ovf": ovf,
                "last_capacity": getattr(buf, "last_capacity", None), "last_m_recv": getattr(buf, "last_m_recv", None),
            }

        for T in (cfg["static"] or []):
            r = bench(T, False, cfg["iters"])
            res["static_T%d" % T] = r
            if rank == 0:
                print("[r0] STATIC T=%d disp=%.4f comb=%.4f total=%.4f span=%.4f wall=%.4f ovf=%s cap=%s m_recv=%s" % (
                    T, r["dispatch_med"], r["combine_med"], r["device_total_med"], r["span_avg"], r["wall_avg"],
                    r["ovf"], r["last_capacity"], r["last_m_recv"]), flush=True)
        for T in (cfg["dyn"] or []):
            r = bench(T, True, max(3, cfg["iters"] // 2))
            res["dyn_T%d" % T] = r
            if rank == 0:
                print("[r0] DYN T=%d disp=%.4f comb=%.4f total=%.4f span=%.4f wall=%.4f ovf=%s m_recv=%s" % (
                    T, r["dispatch_med"], r["combine_med"], r["device_total_med"], r["span_avg"], r["wall_avg"],
                    r["ovf"], r["last_m_recv"]), flush=True)
        q.put(("r%d" % rank, True, res))
        dist.barrier()
        buf.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False, {}))


def main():
    import multiprocessing as mp
    st = [int(s) for s in os.environ.get("T_STATIC", "4,8,16,32").split(",") if s]
    dy = [int(s) for s in os.environ.get("T_DYN", "4,96,384,2048").split(",") if s]
    cfg = dict(static=st, dyn=dy, fp8=os.environ.get("FP8", "1") == "1",
               iters=int(os.environ.get("ITERS", "10")))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, cfg, q)) for r in range(8)]
    for p in ps:
        p.start()
    ok = 0
    res = {}
    for _ in ps:
        try:
            k, v, extra = q.get(timeout=600)
            ok += int(v)
            res[k] = extra
        except Exception as exc:  # noqa: BLE001
            print("wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    import json
    with open(os.environ.get("OUT_JSON", "/home/mch/dev/bench-noub/n4opt-20261211/ub_bench_v2_n4.json"), "w") as fh:
        json.dump({"ok": ok, "cfg": cfg, "r0": res.get("r0", {})}, fh, indent=1)
    print("UB_BENCH_V2_N4 verdict=%s ok=%d/8 r0=%s" % ("PASS" if ok == 8 else "FAIL", ok,
          json.dumps(res.get("r0", {}), ensure_ascii=False)), flush=True)


if __name__ == "__main__":
    main()
