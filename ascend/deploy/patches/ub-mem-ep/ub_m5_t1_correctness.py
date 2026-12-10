#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m5_t1_correctness.py -- T=1 correctness gate for the n1opt fused static decode dispatch path.

Validates UBMemEPBuffer static decode at T=1 (the NPU-graph decode shape used in production) against a
torch reference, both bf16 dispatch and fp8 dispatch (row dequant exactness), eager + NPU graph replay with
changing routing, and checks psum/overflow/cumulative stats. Run with PYTHONPATH pointing at the fork under test.
"""
import datetime
import os
import traceback

SPLIT_COMBINE = os.environ.get("M5_SPLIT_COMBINE", "0").lower() in ("1", "true", "yes", "on")


def now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def make_case(rank, E, K, seed, dev, pattern):
    import torch
    torch.manual_seed(seed)
    x = (torch.randn(1, 5120, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    if pattern == "all_drop":
        ti = torch.full((1, K), -1, dtype=torch.int64)
        tw = torch.zeros((1, K), dtype=torch.float32)
    elif pattern == "local":
        ti = torch.arange(K, dtype=torch.int64).unsqueeze(0) % 52 + (rank * 52)
        tw = torch.softmax(torch.randn(1, K), dim=1)
    elif pattern == "twin":
        # experts on the twin board (for rank r, ranks r^4 experts -> board 1-r//4)
        other_board = 1 - rank // 4
        base = other_board * 208
        ti = (torch.arange(K, dtype=torch.int64) * 7 % 208 + base).unsqueeze(0)
        tw = torch.softmax(torch.randn(1, K), dim=1)
    else:
        logits = torch.randn(1, E, dtype=torch.float32)
        tw, ti = torch.topk(logits, K, dim=1)
        tw = torch.softmax(tw, dim=1)
        drop = torch.rand(1, K) < 0.15
        ti = torch.where(drop, torch.full_like(ti, -1), ti).to(torch.int64)
        tw = torch.where(drop, torch.zeros_like(tw), tw).to(torch.float32)
    shared = (torch.randn(1, 5120, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    ref = torch.zeros(1, 5120, dtype=torch.float32)
    for k in range(K):
        e = int(ti[0, k].item())
        if e >= 0:
            ref[0] += 2.0 * float(tw[0, k].item()) * x[0].float()
    ref[0] += shared[0].float()
    return x.to(dev), ti.to(dev), tw.to(dev), shared.to(dev), ref


def worker(rank, world, q):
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
        import tile_kernels
        H, K, E, align = 5120, 6, 416, int(os.environ.get("M5_ALIGN", "256"))
        E_r = E // world
        max_tok = 64
        decode_arg = 32
        assert decode_arg < max_tok
        t0 = datetime.datetime.now()
        buf = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                    num_topk=K, use_fp8_dispatch=False, allow_multiple_reduction=True,
                                    explicitly_destroy=True)
        if rank == 0:
            print("[%s r0] bf16 buffer created %.2fs report=%s" % (
                now(), (datetime.datetime.now() - t0).total_seconds(), buf.capacity_report()), flush=True)
        stats = torch.zeros(E_r, dtype=torch.int32, device=dev)
        worst = 0.0
        ok = True

        def run_eager(x, ti, tw, shared, with_stats=False):
            ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw,
                              cumulative_local_expert_recv_stats=stats if with_stats else None,
                              num_experts=E, layer_idx=0, num_max_tokens_per_rank=decode_arg,
                              expert_alignment=align, do_cpu_sync=False, do_expand=True,
                              use_tma_aligned_col_major_sf=True, async_with_compute_stream=True,
                              defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            moe_out = (recv_x * recv_w.unsqueeze(1) * 2.0).to(torch.bfloat16)
            if SPLIT_COMBINE and hasattr(buf, "combine_begin"):
                st = buf.combine_begin(moe_out, handle)
                if st is not None:
                    torch.add(shared, 0, out=shared)  # main-stream op between fork and join
                    ov2 = buf.combine_end(st, shared)
                    y, _ = ov2.current_stream_wait()
                    return y, handle, recv_x
            ov2 = buf.combine(moe_out, handle, bias=shared, async_with_compute_stream=True,
                              defer_epilogue=True)
            y, _ = ov2.current_stream_wait()
            return y, handle, recv_x

        patterns = ["rand0", "local", "twin", "all_drop", "rand1", "rand2", "rand3"]
        for idx, pat in enumerate(patterns):
            x, ti, tw, shared, ref = make_case(rank, E, K, 1000 + 17 * idx + rank, dev, pat)
            y, hd, rx = run_eager(x, ti, tw, shared)
            yf = y.float().cpu()
            err = float((yf - ref).abs().max())
            worst = max(worst, err)
            good = err < 0.25 and rx.shape[0] == E_r * align + 1
            ok = ok and good
            if rank in (0, 3, 4, 7) or not good:
                print("[%s r%d] eager pat=%-8s err=%.5f psum_last=%d rx=%s %s" % (
                    now(), rank, pat, err, int(hd.psum_num_recv_tokens_per_expert[-1].item()),
                    tuple(rx.shape), "OK" if good else "MISMATCH"), flush=True)
        # psum vs global routing reference
        exp_cnt = torch.zeros(E_r, dtype=torch.int64)
        _, ti_chk, tw_chk, _, _ = make_case(rank, E, K, 1000 + 17 * (len(patterns) - 1) + rank, dev, patterns[-1])
        meta_send = [int(v) for v in ti_chk[0].cpu().tolist()]
        all_meta = [None] * world
        dist.all_gather_object(all_meta, meta_send)
        for r in range(world):
            for e in all_meta[r]:
                if e >= 0 and e // E_r == rank:
                    exp_cnt[e - rank * E_r] += 1
        aligned = torch.where(exp_cnt > 0, (exp_cnt + align - 1) // align * align, torch.zeros_like(exp_cnt))
        # DeepGEMM/tile_kernels psum-layout contract: valid-token end row = aligned_start + valid_count
        exp_psum = (torch.cumsum(aligned, 0) - aligned + exp_cnt).to(torch.int32)
        got_psum = hd.psum_num_recv_tokens_per_expert.cpu()
        ps_ok = bool(torch.equal(got_psum, exp_psum))
        # cumulative stats check (dispatch added counts for patterns run with stats; fresh run):
        stats.zero_()
        x, ti, tw, shared, ref = make_case(rank, E, K, 4242 + rank, dev, "rand4")
        y, hd, rx = run_eager(x, ti, tw, shared, with_stats=True)
        meta_send = [int(v) for v in ti[0].cpu().tolist()]
        all_meta = [None] * world
        dist.all_gather_object(all_meta, meta_send)
        exp_cnt = torch.zeros(E_r, dtype=torch.int64)
        for r in range(world):
            for e in all_meta[r]:
                if e >= 0 and e // E_r == rank:
                    exp_cnt[e - rank * E_r] += 1
        st_ok = bool(torch.equal(stats.cpu().to(torch.int64), exp_cnt))
        ok = ok and ps_ok and st_ok

        # graph capture replay with changing routing
        x0, ti0, tw0, sh0, _ = make_case(rank, E, K, 777 + rank, dev, "rand0")
        x_buf = torch.empty_like(x0)
        ti_buf = torch.empty((1, K), dtype=torch.int64, device=dev)
        tw_buf = torch.empty((1, K), dtype=torch.float32, device=dev)
        sh_buf = torch.empty_like(sh0)

        def step():
            ov = buf.dispatch(x_buf, topk_idx=ti_buf, topk_weights=tw_buf, num_experts=E, layer_idx=0,
                              num_max_tokens_per_rank=decode_arg, expert_alignment=align,
                              async_with_compute_stream=True, defer_epilogue=True)
            rx, _tk, rw, hd = ov.current_stream_wait()
            mo = (rx * rw.unsqueeze(1) * 2.0).to(torch.bfloat16)
            if SPLIT_COMBINE and hasattr(buf, "combine_begin"):
                st = buf.combine_begin(mo, hd)
                if st is not None:
                    torch.add(sh_buf, 0, out=sh_buf)  # main-stream op between fork and join (captured)
                    ov2 = buf.combine_end(st, sh_buf)
                    yy, _ = ov2.current_stream_wait()
                    return yy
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
        for idx, pat in enumerate(["rand5", "local", "twin", "all_drop", "rand6"]):
            x, ti, tw, sh, ref = make_case(rank, E, K, 9000 + 31 * idx + rank, dev, pat)
            x_buf.copy_(x); ti_buf.copy_(ti); tw_buf.copy_(tw); sh_buf.copy_(sh)
            torch.npu.synchronize()
            gph.replay()
            torch.npu.synchronize()
            err = float((y_graph.float().cpu() - ref).abs().max())
            worst = max(worst, err)
            good = err < 0.25
            ok = ok and good
            if rank in (0, 4) or not good:
                print("[%s r%d] graph pat=%-8s err=%.5f %s" % (
                    now(), rank, pat, err, "OK" if good else "MISMATCH"), flush=True)
        ovf = buf.check_capacity_overflow()
        if ovf['capacity'] > 0 or ovf['pad'] > 0:
            ok = False
        if rank in (0, 4):
            print("[%s r%d] check psum_eq=%s stats_eq=%s overflow=%s" % (
                now(), rank, ps_ok, st_ok, ovf), flush=True)

        # ---- fp8 dispatch T=1 exact row check ----
        fp8_ok = True
        buf_fp8 = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                        num_topk=K, use_fp8_dispatch=True, allow_multiple_reduction=True,
                                        explicitly_destroy=True)
        torch.manual_seed(5555 + rank)
        xf = (torch.randn(1, H, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        logits = torch.randn(1, E, dtype=torch.float32)
        twf, tif = torch.topk(logits, K, dim=1)
        twf = torch.softmax(twf, dim=1)
        drop = torch.rand(1, K) < 0.2
        tif = torch.where(drop, torch.full_like(tif, -1), tif).to(torch.int64)
        twf = torch.where(drop, torch.zeros_like(twf), twf).to(torch.float32)
        meta_send = [int(v) for v in tif[0].tolist()]
        all_meta = [None] * world
        dist.all_gather_object(all_meta, meta_send)
        exp_rows = [[] for _ in range(E_r)]
        for r in range(world):
            torch.manual_seed(5555 + r)
            xrow = (torch.randn(1, H, dtype=torch.float32) * 0.5).to(torch.bfloat16)[0]
            for e in all_meta[r]:
                if e >= 0 and e // E_r == rank:
                    exp_rows[e - rank * E_r].append(xrow)
        cast_kw = dict(fmt="e4m3", num_per_channels=32, round_sf=True, use_packed_ue8m0=True,
                       use_tma_aligned_col_major_sf=True)
        ref_deq = []
        for le in range(E_r):
            if exp_rows[le]:
                emb = torch.stack(exp_rows[le]).to(dev)
                pair = tile_kernels.quant.per_token_cast(emb, **cast_kw)
                ref_deq.append(tile_kernels.quant.cast_back(pair, fmt="bf16", x_block_size=(1, 32)).float().cpu())
            else:
                ref_deq.append(None)
        ov = buf_fp8.dispatch(xf, topk_idx=tif.to(dev), topk_weights=twf.to(dev), num_experts=E,
                              layer_idx=0, num_max_tokens_per_rank=decode_arg, expert_alignment=align,
                              async_with_compute_stream=True, defer_epilogue=True)
        pair, _tk, rw, hd = ov.current_stream_wait()
        psum = [int(v) for v in hd.psum_num_recv_tokens_per_expert.cpu().tolist()]
        exp_cnt_fp8 = torch.tensor([0 if r is None else r.shape[0] for r in ref_deq], dtype=torch.int64)
        exp_aligned_fp8 = torch.where(exp_cnt_fp8 > 0, (exp_cnt_fp8 + align - 1) // align * align,
                                      torch.zeros_like(exp_cnt_fp8))
        pad_start_fp8 = [int(v) for v in (torch.cumsum(exp_aligned_fp8, 0) - exp_aligned_fp8).tolist()]
        deq = tile_kernels.quant.cast_back(pair, fmt="bf16", x_block_size=(1, 32)).float().cpu()
        matched = 0
        total = 0
        for le in range(E_r):
            rows = ref_deq[le]
            if rows is None:
                continue
            cnt = rows.shape[0]
            total += cnt
            start = pad_start_fp8[le]
            got = deq[start:start + cnt]
            used = [False] * cnt
            for i in range(cnt):
                diffs = (got - rows[i]).abs().amax(dim=1)
                j = int(diffs.argmin().item())
                if diffs[j] <= 1e-2 and not used[j]:
                    used[j] = True
                    matched += 1
                else:
                    fp8_ok = False
        exp_psum_fp8 = torch.tensor([s + int(c) for s, c in zip(pad_start_fp8, exp_cnt_fp8.tolist())],
                                    dtype=torch.int32).tolist()
        fp8_ok = fp8_ok and (matched == total) and (psum == exp_psum_fp8)
        if rank in (0, 4):
            print("[%s r%d] fp8 T=1 rows %d/%d shape=%s ok=%s" % (
                now(), rank, matched, total, tuple(pair[0].shape), fp8_ok), flush=True)
        ok = ok and fp8_ok
        buf_fp8.check_capacity_overflow()
        q.put(("r%d" % rank, (bool(ok), worst)))
        dist.barrier()
        buf_fp8.destroy()
        buf.destroy()
        dist.destroy_process_group()
    except Exception:
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, (False, -1.0)))


def main():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    t0 = datetime.datetime.now()
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=420)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=20)
    ok = sum(1 for v in res.values() if v[0])
    worst = max((v[1] for v in res.values()), default=-1.0)
    print("UB_M5 verdict=%s ok_ranks=%d/8 worst_err=%.5f wall_s=%.1f ts=%s" % (
        "PASS" if ok == 8 else "FAIL", ok, worst,
        (datetime.datetime.now() - t0).total_seconds(), now()), flush=True)


if __name__ == "__main__":
    main()
