#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_bench_v2.py -- layer-level dispatch+combine timing of UBMemEPBuffer v2 on realistic model dims
(E=384, H=5120, K=6, align=256, fp8 dispatch), static decode (T buckets) and dynamic prefill (T=2048).

Measures device-stream/wall time of dispatch + trivial expert stand-in + combine (expert GEMM excluded).
Run: PYTHONPATH=fork MASTER_PORT=29901 python3 -u ub_bench_v2.py
Env: T_STATIC=1,16,32 T_DYN=2048 FP8=1
"""
import datetime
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
        H, K, E, align = 5120, 6, 384, 256
        max_tok = max(2048, max(cfg['static'] or [1]) * 4)
        t0 = time.time()
        buf = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                    num_topk=K, use_fp8_dispatch=bool(cfg['fp8']),
                                    allow_multiple_reduction=True, explicitly_destroy=True)
        if rank == 0:
            print("[r0] init %.2fs report=%s" % (time.time() - t0, buf.capacity_report()), flush=True)
        res = {}

        def bench(T, dynamic, iters=5):
            torch.manual_seed(1000 + rank + T)
            x = (torch.randn(T, H, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)
            logits = torch.randn(T, E, dtype=torch.float32)
            tw, ti = torch.topk(logits, K, dim=1)
            tw = torch.softmax(tw, dim=1)
            ti = ti.to(torch.int64).to(dev)
            tw = tw.to(torch.float32).to(dev)
            arg = max_tok if dynamic else min(32, max_tok - 1)
            m_rows = (E // world) * align + 1
            expert_out = torch.zeros((m_rows, H), dtype=torch.bfloat16, device=dev)

            def step():
                ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw, num_experts=E, layer_idx=0,
                                  num_max_tokens_per_rank=arg, expert_alignment=align,
                                  async_with_compute_stream=True, defer_epilogue=True)
                rx, _tk, rw, hd = ov.current_stream_wait()
                x_in = expert_out if cfg['fp8'] else torch.zeros_like(rx)
                ov2 = buf.combine(x_in, hd, bias=None, async_with_compute_stream=True, defer_epilogue=True)
                y, _ = ov2.current_stream_wait()
                return y

            step()
            torch.npu.synchronize()
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            w0 = time.perf_counter()
            ev0.record()
            for _ in range(iters):
                step()
            ev1.record()
            torch.npu.synchronize()
            dev_ms = ev0.elapsed_time(ev1) / iters
            wall_ms = (time.perf_counter() - w0) * 1000 / iters
            ovf = buf.check_capacity_overflow(reset=True)
            return round(dev_ms, 4), round(wall_ms, 4), ovf

        for T in (cfg['static'] or []):
            dev_ms, wall_ms, ovf = bench(T, False)
            res['static_T%d' % T] = (dev_ms, wall_ms, ovf)
            if rank == 0:
                print("[r0] static T=%d: dev %.3f ms wall %.3f ms ovf=%s last_cap=%s last_m_recv=%s" % (
                    T, dev_ms, wall_ms, ovf, buf.last_capacity, buf.last_m_recv), flush=True)
        if cfg['dyn']:
            for T in cfg['dyn']:
                dev_ms, wall_ms, ovf = bench(T, True, iters=3)
                res['dyn_T%d' % T] = (dev_ms, wall_ms, ovf)
                if rank == 0:
                    print("[r0] dynamic T=%d: dev %.3f ms wall %.3f ms ovf=%s last_m_recv=%s" % (
                        T, dev_ms, wall_ms, ovf, buf.last_m_recv), flush=True)
        q.put(("r%d" % rank, True, res))
        dist.barrier()
        buf.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False, {}))


def main():
    import multiprocessing as mp
    st = [int(s) for s in os.environ.get('T_STATIC', '1,16,32').split(',') if s]
    dy = [int(s) for s in os.environ.get('T_DYN', '2048').split(',') if s]
    cfg = dict(static=st, dyn=dy, fp8=os.environ.get('FP8', '1') == '1')
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, cfg, q)) for r in range(8)]
    for p in ps:
        p.start()
    ok = 0
    res = {}
    for _ in ps:
        try:
            k, v, extra = q.get(timeout=300)
            ok += int(v)
            res[k] = extra
        except Exception as exc:  # noqa: BLE001
            print("wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    print("UB_BENCH_V2 done ok=%d/8 r0=%s" % (ok, res.get('r0', {})), flush=True)


if __name__ == "__main__":
    main()
