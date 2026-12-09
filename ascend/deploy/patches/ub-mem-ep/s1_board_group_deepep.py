#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""s1_board_group_deepep.py -- S1 smoke for the self-built two-level UB EP operator.

Question: does the *old* DeepEP-Ascend `EPBuffer` (the one shipped with the v13.8 checkout, which only
supports a single all-UBMEM domain) work on a 4-rank board-local HCCL subgroup of the 4P+4P 950PR box?

Topology: 8 ranks = board A [0,1,2,3] (UB) + board B [4,5,6,7] (UB). Each board makes one 4-rank HCCL
subgroup; every rank creates `deep_ep.EPBuffer(group=board_group, num_experts=16, ...)` and runs
dispatch -> per-expert elementwise fn -> combine; output is compared against a torch reference.

Env: MODE=bf16|fp8 (default bf16), T=16 tokens/rank, H=1024, K=4 topk, MAXT=64, EPER=4 experts/rank.
Run: source /home/mch/dev/deepinfer-env-ub950.sh; python3 -u s1_board_group_deepep.py
"""
import datetime
import os
import sys
import time
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def worker(rank: int, world: int, cfg: dict, q) -> None:
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29571")
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
        import torch
        import torch_npu  # noqa: F401
        import torch.distributed as dist
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL
        torch.npu.set_device(0)
        dist.init_process_group("gloo", rank=rank, world_size=world)

        T, H, K, MAXT, EPER = cfg["T"], cfg["H"], cfg["K"], cfg["MAXT"], cfg["EPER"]
        use_fp8 = cfg["mode"] == "fp8"
        board = rank // 4            # 0: ranks 0-3, 1: ranks 4-7
        lrank = rank % 4             # rank inside the board
        E_BOARD = EPER * 4           # 16 board-local experts

        def mk_and_warm(ranks, name):
            t0 = time.time()
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(list(ranks), backend="hccl", pg_options=opt)
            dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=g)
            torch.npu.synchronize()
            if rank == ranks[0]:
                print("[%s r%d] group %s %s created+warmed %.2fs" % (now(), rank, name, ranks, time.time() - t0), flush=True)
            return g

        # interleaved create+warm (ub950 rule): board A first, then board B; non-members also call new_group
        gA = mk_and_warm([0, 1, 2, 3], "boardA")
        gB = mk_and_warm([4, 5, 6, 7], "boardB")
        bg = gA if board == 0 else gB

        import deep_ep
        from deep_ep import EPBuffer
        print("[%s r%d] deep_ep from %s; domain(board group)=%s logical=%s" % (
            now(), rank, os.path.dirname(deep_ep.__file__),
            EPBuffer.get_physical_domain_size(bg), EPBuffer.get_logical_domain_size(bg)), flush=True)

        t0 = time.time()
        ep = EPBuffer(group=bg, num_max_tokens_per_rank=MAXT, hidden=H, num_topk=K,
                      use_fp8_dispatch=use_fp8, allow_hybrid_mode=True,
                      allow_multiple_reduction=True, explicitly_destroy=True)
        torch.npu.synchronize()
        print("[%s r%d] EPBuffer created %.2fs num_bytes=%.1f MiB scaleup=%s" % (
            now(), rank, time.time() - t0, ep.num_bytes / 2**20, ep.num_scaleup_ranks), flush=True)

        dev = torch.device("npu")
        # deterministic inputs (same on all ranks for reference; x differs per rank)
        torch.manual_seed(1000 + rank)
        x = torch.randn(T, H, dtype=torch.float32).to(torch.bfloat16)
        logits = torch.randn(T, E_BOARD, dtype=torch.float32)
        # mask ~25% of topk slots to -1 (deterministic pattern), token 0 keeps only 1 slot
        topk_w, topk_i = torch.topk(logits, K, dim=1)
        topk_w = torch.softmax(topk_w, dim=1).to(torch.float32)
        torch.manual_seed(2000 + rank)
        drop = torch.rand(T, K) < 0.25
        drop[0, 1:] = True
        topk_i = torch.where(drop, torch.full_like(topk_i, -1), topk_i)
        topk_w = torch.where(drop, torch.zeros_like(topk_w), topk_w)
        topk_i = topk_i.to(torch.int64)

        # per-expert fn: f_e(x) = x * s_e + b_e (bf16), tables identical across the board
        torch.manual_seed(4242)
        S = (torch.rand(E_BOARD, H, dtype=torch.float32) * 1.6 - 0.8).to(torch.bfloat16)
        Bv = (torch.rand(E_BOARD, H, dtype=torch.float32) * 0.5 - 0.25).to(torch.bfloat16)

        # reference on CPU (fp32 accumulate)
        xr = x.to(dev)
        ref = torch.zeros(T, H, dtype=torch.float32)
        xf = x.float()
        for t in range(T):
            acc = torch.zeros(H, dtype=torch.float32)
            for k in range(K):
                e = int(topk_i[t, k].item())
                if e < 0:
                    continue
                w = float(topk_w[t, k].item())
                fe = (x[t].to(torch.bfloat16) * S[e] + Bv[e]).float()   # bf16 elementwise like the device
                acc += w * fe
            ref[t] = acc
        del xf

        def run_once(x_in, tag):
            # Mirrors mlp.py's native dispatch call shape (minus layer_idx, which old EPBuffer.dispatch does not take).
            return ep.dispatch(
                x_in,
                topk_idx=topk_i.to(dev),
                topk_weights=topk_w.to(dev),
                cumulative_local_expert_recv_stats=torch.zeros(EPER, dtype=torch.int32, device=dev),
                num_experts=E_BOARD,
                num_max_tokens_per_rank=MAXT,
                expert_alignment=128,
                num_sms=0,
                previous_event=None,
                async_with_compute_stream=True,
                allocate_on_comm_stream=False,
                do_handle_copy=False,
                do_cpu_sync=False,
                do_expand=True,
                use_tma_aligned_col_major_sf=True,
                defer_epilogue=True,
            )

        # dispatch (defer_epilogue=True + async -> EventOverlap)
        t_d = time.time()
        ov = run_once(x.to(dev).to(torch.bfloat16), "first")
        if hasattr(ov, "current_stream_wait") and not isinstance(ov, tuple):
            res = ov.current_stream_wait()
        else:
            res = ov
        recv_x, recv_topk_idx, recv_w, handle = res
        if isinstance(recv_x, tuple):
            recv_rows = int(recv_x[0].shape[0])
        else:
            recv_rows = int(recv_x.shape[0])
        torch.npu.synchronize()
        print("[%s r%d] dispatch done %.2fs recv_rows=%d psum_last=%d type(recv_x)=%s" % (
            now(), rank, time.time() - t_d, recv_rows, int(handle.psum_num_recv_tokens_per_expert[-1].item()),
            type(recv_x).__name__), flush=True)

        # per-expert elementwise fn on received expanded rows (layout: aligned blocks per local expert)
        xrow = (recv_x[0] if isinstance(recv_x, tuple) else recv_x).to(torch.bfloat16)
        psum = handle.psum_num_recv_tokens_per_expert.to(torch.int64).cpu().tolist()
        moe_out = torch.empty((recv_rows, H), dtype=torch.bfloat16, device=dev)
        s0 = 0
        Sd, Bd = S.to(dev), Bv.to(dev)
        for le in range(EPER):
            end = int(psum[le])
            if end > s0:
                moe_out[s0:end] = xrow[s0:end] * Sd[board * EPER + le] + Bd[board * EPER + le]
            s0 = end

        t_c = time.time()
        ov2 = ep.combine(moe_out, handle, topk_weights=None, bias=None, num_sms=0,
                         async_with_compute_stream=True, defer_epilogue=True)
        out, cw = ov2.current_stream_wait() if hasattr(ov2, "current_stream_wait") else ov2[:2]
        torch.npu.synchronize()
        out_f = out.float().cpu()
        err = (out_f - ref).abs()
        rel = float(err.max() / (ref.abs().max() + 1e-6))
        maxabs = float(err.max())
        print("[%s r%d] combine done %.2fs out=%s maxabs=%.5f rel=%.5f %s" % (
            now(), rank, time.time() - t_c, tuple(out.shape), maxabs, rel,
            "OK" if maxabs < 0.08 else "MISMATCH"), flush=True)

        # second timing pass (warm) for a quick number
        t_d2 = time.time()
        ov3 = run_once(x.to(dev).to(torch.bfloat16), "warm")
        res3 = ov3.current_stream_wait() if (hasattr(ov3, "current_stream_wait") and not isinstance(ov3, tuple)) else ov3
        r3 = res3[0]
        r3row = (r3[0] if isinstance(r3, tuple) else r3).to(torch.bfloat16)
        r3n = int(r3row.shape[0])
        psum3 = res3[3].psum_num_recv_tokens_per_expert.to(torch.int64).cpu().tolist()
        mo3 = torch.empty((r3n, H), dtype=torch.bfloat16, device=dev)
        s0 = 0
        for le in range(EPER):
            end = int(psum3[le])
            if end > s0:
                mo3[s0:end] = r3row[s0:end] * Sd[board * EPER + le] + Bd[board * EPER + le]
            s0 = end
        ov4 = ep.combine(mo3, res3[3], topk_weights=None, bias=None, async_with_compute_stream=True, defer_epilogue=True)
        out4, _ = ov4.current_stream_wait() if hasattr(ov4, "current_stream_wait") else ov4[:2]
        torch.npu.synchronize()
        rel4 = float((out4.float().cpu() - ref).abs().max() / (ref.abs().max() + 1e-6))
        print("[%s r%d] warm pass %.3fs rel=%.5f %s" % (now(), rank, time.time() - t_d2, rel4, "OK" if rel4 < 0.1 else "MISMATCH"), flush=True)
        q.put(("r%d" % rank, maxabs < 0.08 and rel4 < 0.1))
        ep.destroy()
        dist.barrier()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main() -> None:
    import multiprocessing as mp
    cfg = dict(mode=os.environ.get("MODE", "bf16"), T=int(os.environ.get("T", "16")), H=int(os.environ.get("H", "1024")),
               K=int(os.environ.get("K", "4")), MAXT=int(os.environ.get("MAXT", "64")), EPER=int(os.environ.get("EPER", "4")))
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    ps = [ctx.Process(target=worker, args=(r, 8, cfg, q)) for r in range(8)]
    t0 = time.time()
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v = q.get(timeout=240)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue timeout/err", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=20)
    ok = sum(1 for v in res.values() if v)
    print("S1_RESULT verdict=%s mode=%s ok_ranks=%d/8 wall_s=%.1f res=%s" % ("PASS" if ok == 8 else "FAIL", cfg["mode"], ok, time.time() - t0, res), flush=True)


if __name__ == "__main__":
    main()
