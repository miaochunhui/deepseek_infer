#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_dyn_smoke.py -- correctness gate for C2 dynamic-path changes (UB950_EP_DYN / UB950_EP_OVERLAP_DYN).

Covers (8 ranks, real dims H=5120 K=6 E=416, max_tok=512, synthetic linear expert out = 2*x*w):
  * T in {16, 96, 384} same across ranks, bf16 and fp8 dispatch
  * mixed-T across boards: T=32 (board0 ranks 0-3) vs T=96 (board1 ranks 4-7) -> asymmetric twin counts
  * UB950_EP_DYN in {0, 1} (old torch scatter_add/sync path vs C2 fast path) and
    UB950_EP_OVERLAP_DYN in {0, 1} (single-stream combine vs side-stream combine_begin/end)
  * bias [T,H] and [1,H]
  * cross-combination parity: each mode vs reference (faithful torch expectation), and fast/overlap vs
    baseline outputs (maxabs within bf16/fp8 tolerances)
Verdict line: UB_DYN_SMOKE verdict=PASS ok_ranks=8/8 worst=...
"""
from __future__ import annotations

import datetime
import os
import traceback


def now():
    return datetime.datetime.now().strftime("%H:%M:%S")


CAST_KW = dict(fmt="e4m3", num_per_channels=32, round_sf=True, use_packed_ue8m0=True,
               use_tma_aligned_col_major_sf=True)


def make_case(T, H, K, E, rank, seed, dev, bias_mode):
    import torch
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    logits = torch.randn(T, E, generator=g, dtype=torch.float32)
    tw, ti = torch.topk(logits, K, dim=1)
    tw = torch.softmax(tw, dim=1)
    drop = torch.rand(T, K, generator=g) < 0.15
    ti = torch.where(drop, torch.full_like(ti, -1), ti).to(torch.int64)
    tw = torch.where(drop, torch.zeros_like(tw), tw).to(torch.float32)
    if rank == 0 and T > 2:
        ti[1, :] = torch.tensor(list(range(E - 1, max(E - 1 - K, -1), -1))[:K], dtype=torch.int64)
        ti[1, drop[1]] = -1
        ti[2, :] = torch.arange(K, dtype=torch.int64)
        ti[2, drop[2]] = -1
    if bias_mode == 1:
        bias = (torch.randn(1, H, generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        ref_bias = bias.float().expand(T, H)
    else:
        bias = (torch.randn(T, H, generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        ref_bias = bias.float()
    ref = torch.zeros(T, H, dtype=torch.float32)
    for t in range(T):
        for k in range(K):
            e = int(ti[t, k].item())
            if e < 0:
                continue
            ref[t] += 2.0 * float(tw[t, k].item()) * x[t].float()
    ref += ref_bias
    return x.to(dev), ti.to(dev), tw.to(dev), bias.to(dev), ref


def worker(rank, world, q):
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29791")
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
        import tile_kernels

        H, K, E = 5120, 6, 416
        max_tok = 512
        t0 = datetime.datetime.now()
        bufs = {}
        for fp8 in (False, True):
            bufs[fp8] = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                              num_topk=K, use_fp8_dispatch=fp8,
                                              allow_multiple_reduction=True, explicitly_destroy=True)
        print("[%s r%d] bufs ready %.1fs" % (now(), rank, (datetime.datetime.now() - t0).total_seconds()), flush=True)

        def run(buf, fp8, x, ti, tw, bias, dyn, overlap):
            os.environ["UB950_EP_DYN"] = "1" if dyn else "0"
            os.environ["UB950_EP_OVERLAP_DYN"] = "1" if overlap else "0"
            ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw, num_experts=E, layer_idx=0,
                              num_max_tokens_per_rank=max_tok, expert_alignment=64,
                              async_with_compute_stream=True, defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            if fp8:
                rx_bf = tile_kernels.quant.cast_back(recv_x, fmt="bf16", x_block_size=(1, 32))
            else:
                rx_bf = recv_x
            moe_out = (rx_bf * recv_w.unsqueeze(1) * 2.0).to(torch.bfloat16)
            state = None
            if overlap and hasattr(buf, "combine_begin"):
                os.environ["UB950_EP_DYN"] = "1" if dyn else "0"
                state = buf.combine_begin(moe_out, handle)
            if state is not None:
                br = bias
                ov2 = buf.combine_end(state, br)
            else:
                ov2 = buf.combine(moe_out, handle, bias=bias,
                                  async_with_compute_stream=True, defer_epilogue=True)
            y, _ = ov2.current_stream_wait()
            return y, state is not None

        cases = []
        for fp8 in (False, True):
            for T in (16, 96, 384):
                for bias_mode in (0, 1):
                    cases.append((tag_s("sameT", fp8, T), fp8, T, bias_mode))
            cases.append((tag_s("mixedT", fp8, 32 if rank < 4 else 96), fp8, 32 if rank < 4 else 96, 0))

        worst = 0.0
        worst_par = 0.0
        ok = True
        for rnd in range(2):
            for (tag, fp8, T, bias_mode) in cases:
                seed = 700000 + 1000 * T + 13 * bias_mode + 7 * int(fp8) + 101 * rnd + rank
                x, ti, tw, bias, ref = make_case(T, H, K, E, rank, seed, dev, bias_mode)
                tol = 0.35 if fp8 else 0.25
                y_base, st_base = run(bufs[fp8], fp8, x, ti, tw, bias, dyn=False, overlap=False)
                err_b = float((y_base.float().cpu() - ref).abs().max())
                worst = max(worst, err_b)
                good = err_b < tol and not st_base
                for dyn, overlap in ((True, False), (False, True), (True, True)):
                    if overlap and not os.environ.get("TEST_OVERLAP_DYN", "1") == "1":
                        continue
                    y, used = run(bufs[fp8], fp8, x, ti, tw, bias, dyn=dyn, overlap=overlap)
                    err = float((y.float().cpu() - ref).abs().max())
                    maybe = (y.float().cpu() - y_base.float().cpu()).abs().max()
                    worst = max(worst, err)
                    worst_par = max(worst_par, float(maybe))
                    g = err < tol and float(maybe) < tol and ((not overlap) or used)
                    good = good and g
                    if rank in (0, 3, 4, 7) or not g:
                        print("[%s r%d] %-24s rnd=%d dyn=%d ov=%d used=%s err=%.5f vs_base=%.5f %s" % (
                            now(), rank, tag, rnd, int(dyn), int(overlap), used, err, float(maybe),
                            "OK" if g else "MISMATCH"), flush=True)
                ok = ok and good
        os.environ["UB950_EP_DYN"] = "1"
        os.environ["UB950_EP_OVERLAP_DYN"] = "1"
        q.put(("r%d" % rank, (bool(ok), worst, worst_par)))
        dist.barrier()
        for b in bufs.values():
            b.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, (False, -1.0, -1.0)))


def tag_s(kind, fp8, T):
    return "%s fp8=%d T=%d" % (kind, int(fp8), T)


def main():
    import multiprocessing as mp
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29791")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    t0 = datetime.datetime.now()
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=900)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("wait failed", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    ok = sum(1 for v in res.values() if v[0])
    worst = max((v[1] for v in res.values()), default=-1.0)
    wp = max((v[2] for v in res.values()), default=-1.0)
    print("UB_DYN_SMOKE verdict=%s ok_ranks=%d/8 worst_err=%.5f worst_vs_base=%.5f wall_s=%.1f" % (
        "PASS" if ok == 8 else "FAIL", ok, worst, wp, (datetime.datetime.now() - t0).total_seconds()), flush=True)


if __name__ == "__main__":
    main()
