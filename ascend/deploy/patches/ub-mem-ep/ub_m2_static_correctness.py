#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m2_static_correctness.py -- validate UBMemEPBuffer v2 static decode path (eager + NPU graph replay) vs
a torch reference on 8 ranks. Expert fn is synthetic: out_row = 2 * x_row * recv_w_row (so combine tests
routing, weights, origin/twin paths and padding masks end-to-end).

Env: T=16 H=1024 K=6 E=128 ALIGN=128 ROUNDS=3 DO_GRAPH=1
"""
import datetime
import os
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def make_case(T, H, E, K, rank, seed, dev):
    import torch
    torch.manual_seed(seed)
    x = (torch.randn(T, H, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    logits = torch.randn(T, E, dtype=torch.float32)
    tw, ti = torch.topk(logits, K, dim=1)
    tw = torch.softmax(tw, dim=1)
    drop = torch.rand(T, K) < 0.2
    drop[0, 1:] = True
    ti = torch.where(drop, torch.full_like(ti, -1), ti).to(torch.int64)
    tw = torch.where(drop, torch.zeros_like(tw), tw).to(torch.float32)
    shared = (torch.randn(T, H, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    if rank == 0:
        # force all-remote and all-local patterns when E > 8 (guard T for small-batch edge cases)
        if T > 1:
            ti[1, :] = torch.tensor(list(range(E - 1, max(E - 1 - K, -1), -1))[:K], dtype=torch.int64)
            ti[1, drop[1]] = -1
        if T > 2:
            ti[2, :] = torch.arange(K, dtype=torch.int64)
            ti[2, drop[2]] = -1
    ref = torch.zeros(T, H, dtype=torch.float32)
    for t in range(T):
        for k in range(K):
            e = int(ti[t, k].item())
            if e < 0:
                continue
            ref[t] += 2.0 * float(tw[t, k].item()) * x[t].float()
        ref[t] += shared[t].float()
    return (x.to(dev), ti.to(dev), tw.to(dev), shared.to(dev), ref)


def worker(rank: int, world: int, cfg: dict, q) -> None:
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
        T, H, K, E, align, rounds = cfg["T"], cfg["H"], cfg["K"], cfg["E"], cfg["align"], cfg["rounds"]
        max_tok = max(64, T * 4)
        decode_arg = min(32, max_tok - 1)
        assert decode_arg < max_tok
        t0 = datetime.datetime.now()
        buf = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                    num_topk=K, use_fp8_dispatch=False, allow_multiple_reduction=True,
                                    explicitly_destroy=True)
        if rank == 0:
            print("[%s r%d] buffer created %.2fs report=%s" % (
                now(), rank, (datetime.datetime.now() - t0).total_seconds(), buf.capacity_report()), flush=True)

        def run_eager(x, ti, tw, shared):
            ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw,
                              cumulative_local_expert_recv_stats=torch.zeros(E // world, dtype=torch.int32, device=dev),
                              num_experts=E, layer_idx=0, num_max_tokens_per_rank=decode_arg,
                              expert_alignment=align, do_cpu_sync=False, do_expand=True,
                              use_tma_aligned_col_major_sf=True, async_with_compute_stream=True, defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            moe_out = (recv_x * recv_w.unsqueeze(1) * 2.0).to(torch.bfloat16)
            ov2 = buf.combine(moe_out, handle, bias=shared, async_with_compute_stream=True, defer_epilogue=True)
            y, _ = ov2.current_stream_wait()
            return y, handle

        worst = 0.0
        ok = True
        for rnd in range(rounds):
            x, ti, tw, shared, ref = make_case(T, H, E, K, rank, 1000 * (rnd + 1) + rank, dev)
            y, handle = run_eager(x, ti, tw, shared)
            yf = y.float().cpu()
            err = float((yf - ref).abs().max())
            worst = max(worst, err)
            good = err < 0.2
            ok = ok and good
            if rank in (0, 3, 4, 7) or not good:
                print("[%s r%d] eager round=%d err=%.5f %s recv_shape=%s" % (
                    now(), rank, rnd, err, "OK" if good else "MISMATCH", tuple(y.shape)), flush=True)

        if cfg["graph"]:
            try:
                # persistent input buffers for capture
                x0, ti0, tw0, sh0, _ = make_case(T, H, E, K, rank, 777 + rank, dev)
                x_buf = torch.empty_like(x0)
                ti_buf = torch.empty((T, K), dtype=torch.int64, device=dev)
                tw_buf = torch.empty((T, K), dtype=torch.float32, device=dev)
                sh_buf = torch.empty_like(sh0)

                def step():
                    ov = buf.dispatch(x_buf, topk_idx=ti_buf, topk_weights=tw_buf, num_experts=E, layer_idx=0,
                                      num_max_tokens_per_rank=decode_arg, expert_alignment=align,
                                      async_with_compute_stream=True, defer_epilogue=True)
                    rx, _tk, rw, hd = ov.current_stream_wait()
                    mo = (rx * rw.unsqueeze(1) * 2.0).to(torch.bfloat16)
                    ov2 = buf.combine(mo, hd, bias=sh_buf, async_with_compute_stream=True, defer_epilogue=True)
                    yy, _ = ov2.current_stream_wait()
                    return yy

                x_buf.copy_(x0); ti_buf.copy_(ti0); tw_buf.copy_(tw0); sh_buf.copy_(sh0)
                y_warm = step()
                torch.npu.synchronize()
                gph = torch.npu.NPUGraph()
                with torch.npu.graph(gph):
                    y_graph = step()
                torch.npu.synchronize()
                for rnd in range(rounds):
                    x, ti, tw, sh, ref = make_case(T, H, E, K, rank, 5000 * (rnd + 1) + rank, dev)
                    x_buf.copy_(x); ti_buf.copy_(ti); tw_buf.copy_(tw); sh_buf.copy_(sh)
                    torch.npu.synchronize()
                    gph.replay()
                    torch.npu.synchronize()
                    err = float((y_graph.float().cpu() - ref).abs().max())
                    worst = max(worst, err)
                    good = err < 0.2
                    ok = ok and good
                    if rank in (0, 3, 4, 7) or not good:
                        print("[%s r%d] graph replay=%d err=%.5f %s" % (
                            now(), rank, rnd, err, "OK" if good else "MISMATCH"), flush=True)
            except Exception as exc:  # noqa: BLE001
                ok = False
                print("[r%d] graph capture FAILED: %r" % (rank, exc), flush=True)
                traceback.print_exc()

        ovf = buf.check_capacity_overflow()
        if ovf['capacity'] > 0 or ovf['pad'] > 0:
            ok = False
        if rank in (0, 4):
            print("[%s r%d] overflow_report=%s" % (now(), rank, ovf), flush=True)
        q.put(("r%d" % rank, (bool(ok), worst)))
        dist.barrier()
        buf.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, (False, -1.0)))


def main() -> None:
    import multiprocessing as mp
    cfg = dict(T=int(os.environ.get("T", "16")), H=int(os.environ.get("H", "1024")),
               K=int(os.environ.get("K", "6")), E=int(os.environ.get("E", "128")),
               align=int(os.environ.get("ALIGN", "128")), rounds=int(os.environ.get("ROUNDS", "3")),
               graph=os.environ.get("DO_GRAPH", "1") == "1")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, cfg, q)) for r in range(8)]
    t0 = datetime.datetime.now()
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=300)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    ok = sum(1 for v in res.values() if v[0])
    worst = max((v[1] for v in res.values()), default=-1.0)
    print("UB_M2 verdict=%s ok_ranks=%d/8 cfg=%s worst_err=%.5f wall_s=%.1f" % (
        "PASS" if ok == 8 else "FAIL", ok, cfg, worst, (datetime.datetime.now() - t0).total_seconds()), flush=True)


if __name__ == "__main__":
    main()
