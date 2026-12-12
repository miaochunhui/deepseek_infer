#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_tn_smoke.py -- correctness gate for the n4opt fused static decode T>1 path (fast_tn).

Covers (8 ranks, real EP8 topology, synthetic linear expert fn out = 2 * x_row * recv_w):
  * T in {2,4,8,16,32}, align in {64,256}, bf16 and fp8 dispatch
  * eager single-stream, eager combine_begin/end overlap (UB950_EP_OVERLAP_TN=1)
  * NPUGraph capture + replay with changed inputs/routing (T in {2,4,8,16,32} subset per fp8)
  * bias None / [1,H] broadcast / [T,H] per-token
  * direct parity vs the torch static path (UB950_EP_FAST_TN=0): y maxabs, psum exact, recv_w exact
  * cumulative_local_expert_recv_stats exact vs routing
  * check_capacity_overflow(reset=True): capacity == pad == bad_meta == 0
Env: UB950_EP_FAST_TN=1 required; UB950_EP_OVERLAP_TN toggled internally per case.
Dims default H=5120 K=6 E=416; use real dims for production-like coverage.
"""
from __future__ import annotations

import datetime
import os
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


CAST_KW = dict(fmt="e4m3", num_per_channels=32, round_sf=True, use_packed_ue8m0=True,
               use_tma_aligned_col_major_sf=True)


def make_case(T, H, K, E, rank, seed, dev, bias_mode):
    import torch
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    x = (torch.randn(T, H, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    logits = torch.randn(T, E, generator=g, dtype=torch.float32)
    tw, ti = torch.topk(logits, K, dim=1)
    tw = torch.softmax(tw, dim=1)
    drop = torch.rand(T, K, generator=g) < 0.2
    drop[0, 1:] = True  # at least token 0 has a single route
    ti = torch.where(drop, torch.full_like(ti, -1), ti).to(torch.int64)
    tw = torch.where(drop, torch.zeros_like(tw), tw).to(torch.float32)
    if rank == 0:
        if T > 1:
            ti[1, :] = torch.tensor(list(range(E - 1, max(E - 1 - K, -1), -1))[:K], dtype=torch.int64)
            ti[1, drop[1]] = -1
        if T > 2:
            ti[2, :] = torch.arange(K, dtype=torch.int64)
            ti[2, drop[2]] = -1
    if bias_mode == 0:
        bias = None
        ref_bias = torch.zeros(T, H, dtype=torch.float32)
    elif bias_mode == 1:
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
    bias_d = bias.to(dev) if bias is not None else None
    return x.to(dev), ti.to(dev), tw.to(dev), bias_d, ref


def worker(rank: int, world: int, cfg: dict, q) -> None:
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
        os.environ["UB950_EP_FAST_TN"] = "1"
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

        H, K, E = cfg["H"], cfg["K"], cfg["E"]
        E_r = E // world
        max_tok = 64
        decode_arg = 32  # static path: decode_arg < max_tok
        t_start = datetime.datetime.now()
        bufs = {}
        for fp8 in (False, True):
            b = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                      num_topk=K, use_fp8_dispatch=fp8, allow_multiple_reduction=True,
                                      explicitly_destroy=True)
            bufs[fp8] = b
        if rank == 0:
            print("[%s r%d] buffers created %.2fs fp8=True report=%s" % (
                now(), rank, (datetime.datetime.now() - t_start).total_seconds(),
                bufs[True].capacity_report()), flush=True)

        results = {}

        def run_step(buf, fp8, x, ti, tw, bias, align, overlap, stats=None):
            os.environ["UB950_EP_OVERLAP_TN"] = "1" if overlap else "0"
            ov = buf.dispatch(x, topk_idx=ti, topk_weights=tw,
                              cumulative_local_expert_recv_stats=stats,
                              num_experts=E, layer_idx=0, num_max_tokens_per_rank=decode_arg,
                              expert_alignment=align, do_cpu_sync=False, do_expand=True,
                              use_tma_aligned_col_major_sf=True, async_with_compute_stream=True,
                              defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            if fp8:
                rx_bf = tile_kernels.quant.cast_back(recv_x, fmt="bf16", x_block_size=(1, 32))
            else:
                rx_bf = recv_x
            moe_out = (rx_bf * recv_w.unsqueeze(1) * 2.0).to(torch.bfloat16)
            state = None
            if overlap and hasattr(buf, "combine_begin"):
                state = buf.combine_begin(moe_out, handle)
            if state is not None:
                ov2 = buf.combine_end(state, bias)
            else:
                ov2 = buf.combine(moe_out, handle, bias=bias,
                                  async_with_compute_stream=True, defer_epilogue=True)
            y, _ = ov2.current_stream_wait()
            return y, handle, recv_w

        case_list = []
        for fp8 in (False, True):
            for T in (2, 4, 8, 16, 32):
                # keep runtime bounded: full T sweep for align=64; align=256 spot checks
                case_list.append((fp8, T, 64, 0))
            for T in (2, 8):
                case_list.append((fp8, T, 64, 1))
                case_list.append((fp8, T, 64, 2))
                case_list.append((fp8, T, 256, 0))
                case_list.append((fp8, T, 256, 2))

        rounds = cfg["rounds"]
        worst = 0.0
        ok = True
        for (fp8, T, align, bias_mode) in case_list:
            tag = "fp8=%d T=%d align=%d bias=%d" % (int(fp8), T, align, bias_mode)
            buf = bufs[fp8]
            tol = 0.35 if fp8 else 0.25
            for rnd in range(rounds):
                seed = 100000 + 1000 * T + 17 * align + 5 * bias_mode + 3 * int(fp8) + 97 * rnd + rank
                x, ti, tw, bias, ref = make_case(T, H, K, E, rank, seed, dev, bias_mode)
                # expected local expert counts
                send = [(t, k, int(ti[t, k].item())) for t in range(T) for k in range(K)]
                gather = [None] * world
                dist.all_gather_object(gather, send)
                exp_stats = [0] * E_r
                for r in range(world):
                    for (_t, _k, e) in gather[r]:
                        if e >= 0 and e // E_r == rank:
                            exp_stats[e - rank * E_r] += 1
                stats = torch.zeros(E_r, dtype=torch.int32, device=dev)
                # overlap case on odd rounds
                overlap = bool(rnd % 2 == 1)
                y, handle, recv_w = run_step(buf, fp8, x, ti, tw, bias, align, overlap, stats=stats)
                err = float((y.float().cpu() - ref).abs().max())
                worst = max(worst, err)
                good = err < tol
                stats_got = [int(v) for v in stats.cpu().tolist()]
                stats_ok = stats_got == exp_stats
                # direct parity vs torch static path on same inputs
                os.environ["UB950_EP_FAST_TN"] = "0"
                y_s, handle_s, recv_w_s = run_step(buf, fp8, x, ti, tw, bias, align, overlap=False)
                os.environ["UB950_EP_FAST_TN"] = "1"
                err_s = float((y.float().cpu() - y_s.float().cpu()).abs().max())
                psum_tn = [int(v) for v in handle.psum_num_recv_tokens_per_expert.cpu().tolist()]
                psum_st = [int(v) for v in handle_s.psum_num_recv_tokens_per_expert.cpu().tolist()]
                psum_eq = psum_tn == psum_st
                # rw_pad is a persistent buffer in fast_tn (same design as shipped T=1 fast path): rows past
                # the current step's padded total keep stale weights from earlier steps (DeepGEMM/tile_kernels
                # bound their reads by psum valid-end), while the torch static path allocates fresh zeros each
                # call. Compare the valid (nonzero-weight in reference) entries only.
                rw_tn_c = recv_w.cpu()
                rw_st_c = recv_w_s.cpu()
                pos_tn = handle.meta.get("pos_pad").detach().cpu()
                pos_st = handle_s.meta.get("pos_pad").detach().cpu()
                pos_eq = bool(torch.equal(pos_tn, pos_st))
                # Also exclude row m_pad_max: it is the special padding row outside every expert block (never
                # read downstream per psum valid-end); the torch static path index_copy_'s ALL m_recv rows and
                # invalid rows carry stale slot weights, so static row m_pad_max may hold arbitrary stale bits
                # (duplicate-index writes), while fast_tn leaves it 0. Compare valid rows (static nonzero with
                # idx < m_pad_max) bitwise; invalid/stale tail is covered by pos_eq/psum_eq/y checks.
                m_pad_max = (E // world) * align
                idx_all_rows = torch.arange(rw_st_c.numel(), dtype=torch.int64)
                rw_mask = (rw_st_c != 0) & (idx_all_rows < m_pad_max)
                rw_ok = bool(torch.equal(rw_tn_c[rw_mask], rw_st_c[rw_mask]))
                good = good and stats_ok and err_s < tol and psum_eq and rw_ok and pos_eq
                ok = ok and good
                if rank in (0, 3, 4, 7) or not good:
                    print("[%s r%d] %-28s rnd=%d overlap=%d err=%.5f err_vs_static=%.5f psum_eq=%s rw_ok=%s pos_eq=%s stats_eq=%s %s" % (
                        now(), rank, tag, rnd, int(overlap), err, err_s, psum_eq, rw_ok, pos_eq, stats_ok,
                        "OK" if good else "MISMATCH"), flush=True)
                if not rw_ok or not pos_eq:
                    neq = (rw_tn_c != rw_st_c)
                    idx_all = torch.nonzero(neq).reshape(-1)
                    sample = [(int(i), float(rw_tn_c[i]), float(rw_st_c[i]))
                              for i in idx_all[:8].tolist()]
                    print("[%s r%d] RW_DETAIL %-28s rnd=%d neq=%d nz_tn=%d nz_st=%d sample(tn,st)=%s pos_diff=%d" % (
                        now(), rank, tag, rnd, int(idx_all.numel()), int((rw_tn_c != 0).sum()),
                        int((rw_st_c != 0).sum()), sample, int((pos_tn != pos_st).sum())), flush=True)
                    if not pos_eq:
                        pidx = torch.nonzero(pos_tn != pos_st).reshape(-1)[:8].tolist()
                        print("    POS_DETAIL %s" % [(int(i), int(pos_tn[i]), int(pos_st[i])) for i in pidx], flush=True)
            ovf = buf.check_capacity_overflow(reset=True)
            if ovf["capacity"] != 0 or ovf["pad"] != 0 or ovf["bad_meta"] != 0:
                print("[r%d] %s overflow=%s" % (rank, tag, ovf), flush=True)
                ok = False
            results[tag] = ok

        # graph capture + replay (T subset, both dtypes, overlap on final case)
        graph_cases = [(False, 2, 64, 0, False), (False, 4, 64, 2, False), (False, 8, 64, 1, True),
                       (False, 32, 64, 0, False), (True, 4, 64, 2, False), (True, 8, 64, 0, True)]
        for (fp8, T, align, bias_mode, overlap) in graph_cases:
            tag = "graph fp8=%d T=%d bias=%d overlap=%d" % (int(fp8), T, bias_mode, int(overlap))
            buf = bufs[fp8]
            tol = 0.35 if fp8 else 0.25
            try:
                os.environ["UB950_EP_OVERLAP_TN"] = "1" if overlap else "0"
                x0, ti0, tw0, b0, _ = make_case(T, H, K, E, rank, 777 + rank, dev, bias_mode)
                x_buf = torch.empty_like(x0)
                ti_buf = torch.empty((T, K), dtype=torch.int64, device=dev)
                tw_buf = torch.empty((T, K), dtype=torch.float32, device=dev)
                b_buf = torch.empty_like(b0) if b0 is not None else None

                def gstep():
                    ov = buf.dispatch(x_buf, topk_idx=ti_buf, topk_weights=tw_buf, num_experts=E,
                                      layer_idx=0, num_max_tokens_per_rank=decode_arg,
                                      expert_alignment=align, async_with_compute_stream=True,
                                      defer_epilogue=True)
                    rx, _tk, rw, hd = ov.current_stream_wait()
                    if fp8:
                        rx = tile_kernels.quant.cast_back(rx, fmt="bf16", x_block_size=(1, 32))
                    mo = (rx * rw.unsqueeze(1) * 2.0).to(torch.bfloat16)
                    st = buf.combine_begin(mo, hd) if overlap else None
                    if st is not None:
                        ov2 = buf.combine_end(st, b_buf)
                    else:
                        ov2 = buf.combine(mo, hd, bias=b_buf, async_with_compute_stream=True,
                                          defer_epilogue=True)
                    return ov2.current_stream_wait()[0]

                x_buf.copy_(x0); ti_buf.copy_(ti0); tw_buf.copy_(tw0)
                if b_buf is not None:
                    b_buf.copy_(b0)
                torch.npu.synchronize()
                _ = gstep()
                torch.npu.synchronize()
                gph = torch.npu.NPUGraph()
                with torch.npu.graph(gph):
                    y_graph = gstep()
                torch.npu.synchronize()
                g_worst = 0.0
                for rnd in range(rounds):
                    x, ti, tw, bias, ref = make_case(T, H, K, E, rank, 9000 + 1000 * T + 31 * rnd + rank,
                                                     dev, bias_mode)
                    x_buf.copy_(x); ti_buf.copy_(ti); tw_buf.copy_(tw)
                    if b_buf is not None:
                        b_buf.copy_(bias)
                    torch.npu.synchronize()
                    gph.replay()
                    torch.npu.synchronize()
                    err = float((y_graph.float().cpu() - ref).abs().max())
                    g_worst = max(g_worst, err)
                    if err >= tol:
                        ok = False
                        print("[r%d] %s replay=%d err=%.5f MISMATCH" % (rank, tag, rnd, err), flush=True)
                worst = max(worst, g_worst)
                if rank in (0, 3, 4, 7):
                    print("[%s r%d] %-28s worst=%.5f OK" % (now(), rank, tag, g_worst), flush=True)
            except Exception as exc:  # noqa: BLE001
                ok = False
                print("[r%d] %s FAILED: %r" % (rank, tag, exc), flush=True)
                traceback.print_exc()

        for fp8, buf in bufs.items():
            ovf = buf.check_capacity_overflow(reset=True)
            if ovf["capacity"] != 0 or ovf["pad"] != 0 or ovf["bad_meta"] != 0:
                ok = False
                print("[r%d] final fp8=%d overflow=%s" % (rank, int(fp8), ovf), flush=True)
        q.put(("r%d" % rank, (bool(ok), worst)))
        dist.barrier()
        for buf in bufs.values():
            buf.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, (False, -1.0)))


def main() -> None:
    import multiprocessing as mp
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29731")
    cfg = dict(H=int(os.environ.get("H", "5120")), K=int(os.environ.get("K", "6")),
               E=int(os.environ.get("E", "416")), rounds=int(os.environ.get("ROUNDS", "2")))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, cfg, q)) for r in range(8)]
    t0 = datetime.datetime.now()
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=600)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    okc = sum(1 for v in res.values() if v[0])
    worst = max((v[1] for v in res.values()), default=-1.0)
    print("UB_TN_SMOKE verdict=%s ok_ranks=%d/8 cfg=%s worst_err=%.5f wall_s=%.1f" % (
        "PASS" if okc == 8 else "FAIL", okc, cfg, worst,
        (datetime.datetime.now() - t0).total_seconds()), flush=True)


if __name__ == "__main__":
    main()
