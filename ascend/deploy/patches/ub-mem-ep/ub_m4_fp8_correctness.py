#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m4_fp8_dispatch.py -- validate UBMemEPBuffer v2 fp8 dispatch (static + dynamic) at real model dims:
every valid row in the padded fp8/SF layout must dequantise exactly back to per_token_cast(expected bf16 row)
of the correct (source rank, token) routed to that local expert."""
import datetime
import os
import traceback


def now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def next_x(r, t, H):
    import torch
    g = torch.Generator().manual_seed(10000 * (r + 1) + t)
    return (torch.randn(H, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)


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
        H, K, E, align = 5120, 6, 416, 256
        T = 8
        W = world
        E_r = E // W
        max_tok = 64
        static_arg = 32
        buf = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                    num_topk=K, use_fp8_dispatch=True, allow_multiple_reduction=True,
                                    explicitly_destroy=True)
        x = torch.stack([next_x(rank, t, H) for t in range(T)]).to(dev)
        g = torch.Generator().manual_seed(4242 + rank)
        logits = torch.randn(T, E, generator=g, dtype=torch.float32)
        tw, ti = torch.topk(logits, K, dim=1)
        tw = torch.softmax(tw, dim=1)
        drop = torch.rand(T, K, generator=g) < 0.15
        ti = torch.where(drop, torch.full_like(ti, -1), ti).to(torch.int64)
        tw = torch.where(drop, torch.zeros_like(tw), tw).to(torch.float32)
        # distribute topk pattern via gloo so every rank can compute expected routing for all senders
        meta_send = [(int(ti[t, k]), float(tw[t, k])) for t in range(T) for k in range(K)]
        all_meta = [None] * W
        dist.all_gather_object(all_meta, meta_send)
        # expected per local expert: list of cpu bf16 rows
        exp_rows = [[] for _ in range(E_r)]
        for r in range(W):
            for t in range(T):
                xrow = next_x(r, t, H)
                for k in range(K):
                    e, _w = all_meta[r][t * K + k]
                    if e >= 0 and e // E_r == rank:
                        exp_rows[e - rank * E_r].append(xrow)
        cast_kw = dict(fmt="e4m3", num_per_channels=32, round_sf=True, use_packed_ue8m0=True,
                       use_tma_aligned_col_major_sf=True)
        # precompute reference dequant rows per local expert
        ref_deq = []
        for le in range(E_r):
            if exp_rows[le]:
                emb = torch.stack(exp_rows[le]).to(dev)
                pair = tile_kernels.quant.per_token_cast(emb, **cast_kw)
                deq = tile_kernels.quant.cast_back(pair, fmt="bf16", x_block_size=(1, 32))
                ref_deq.append(deq.float().cpu())
            else:
                ref_deq.append(None)

        exp_cnt = [0 if r is None else r.shape[0] for r in ref_deq]
        pad_start = []
        run = 0
        for c in exp_cnt:
            pad_start.append(run)
            if c > 0:
                run += (c + align - 1) // align * align
        exp_psum = [pad_start[le] + exp_cnt[le] for le in range(E_r)]

        ok = True
        res = {}
        ps = {}
        for mode, arg in (("dynamic", max_tok), ("static", static_arg)):
            ov = buf.dispatch(x, topk_idx=ti.to(dev), topk_weights=tw.to(dev), num_experts=E, layer_idx=0,
                              num_max_tokens_per_rank=arg, expert_alignment=align,
                              async_with_compute_stream=True, defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            psum = [int(v) for v in handle.psum_num_recv_tokens_per_expert.cpu().tolist()]
            ps[mode] = psum
            pair = (recv_x if isinstance(recv_x, tuple) else None)
            if pair is None:
                ok = False
                print("[r%d] %s recv_x not tuple: %r" % (rank, mode, type(recv_x)), flush=True)
                continue
            deq = tile_kernels.quant.cast_back(pair, fmt="bf16", x_block_size=(1, 32)).float().cpu()
            mode_ok = psum == exp_psum
            if not mode_ok and rank in (0, 4):
                print("[r%d] %s psum mismatch got[-4:]=%s exp[-4:]=%s" % (
                    rank, mode, psum[-4:], exp_psum[-4:]), flush=True)
            total_match = 0
            total_exp = 0
            for le in range(E_r):
                rows = ref_deq[le]
                if rows is None:
                    continue
                cnt = rows.shape[0]
                total_exp += cnt
                start = pad_start[le]
                got = deq[start:start + cnt]
                # match each expected row to a got row exactly (maxabs < 1e-3 due to cast_back rounding)
                used = [False] * cnt
                m = True
                for i in range(cnt):
                    diffs = (got - rows[i]).abs().amax(dim=1)
                    j = int(diffs.argmin().item())
                    if diffs[j] > 1e-2 or used[j]:
                        m = False
                        break
                    used[j] = True
                if m:
                    total_match += cnt
                else:
                    mode_ok = False
                    print("[r%d] %s le=%d mismatch cnt=%d min_diffs=%s" % (
                        rank, mode, le, cnt, diffs.tolist()[:5]), flush=True)
            ok = ok and mode_ok
            res[mode] = (total_match, total_exp, tuple(recv_x[0].shape))
            if rank in (0, 3, 4, 7) or not mode_ok:
                print("[%s r%d] %s fp8-dispatch rows %d/%d shape=%s psum_last=%s ok=%s" % (
                    now(), rank, mode, total_match, total_exp, tuple(recv_x[0].shape), psum[-1], mode_ok), flush=True)
        if ps.get("dynamic") != ps.get("static"):
            ok = False
            if rank in (0, 4):
                print("[r%d] psum mismatch dyn=%s stat=%s" % (rank, ps.get("dynamic")[-5:], ps.get("static")[-5:]), flush=True)
        if rank in (0, 4):
            print("[r%d] summary %s" % (rank, res), flush=True)
        q.put(("r%d" % rank, bool(ok)))
        dist.barrier()
        buf.destroy()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    t0 = datetime.datetime.now()
    for p in ps:
        p.start()
    ok = 0
    for _ in ps:
        try:
            k, v = q.get(timeout=240)
            ok += int(v)
        except Exception as exc:  # noqa: BLE001
            print("wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    print("UB_M4 verdict=%s ok_ranks=%d/8 wall_s=%.1f" % (
        "PASS" if ok == 8 else "FAIL", ok, (datetime.datetime.now() - t0).total_seconds()), flush=True)


if __name__ == "__main__":
    main()
