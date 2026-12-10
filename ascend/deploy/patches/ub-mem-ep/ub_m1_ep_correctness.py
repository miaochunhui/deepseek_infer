#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m1_ep_correctness.py -- M1: 8-rank numerical correctness of UBMemEPBuffer (two-level UB_MEM EP) vs a
torch reference.

Per rank: T tokens, topk K experts (global ids 0..E-1, E divisible by 8), ~20% slots masked to -1. Expert fn:
f_e(x) = x * S[e] + B[e] (bf16 elementwise, tables identical on all ranks). Bias on combine = small random bf16.
Runs `ROUNDS` rounds with fresh inputs (catches stale symmetric-buffer state).

Run (fork on PYTHONPATH):
  MASTER_PORT=29701 PYTHONPATH=/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950:$PYTHONPATH python3 -u ub_m1_ep_correctness.py
Env: T (16), H (1024), K (6), E (64), ROUNDS (3), MASK (0.2)
"""
import datetime
import os
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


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
        dist.init_process_group("gloo", rank=rank, world_size=world)

        opt = ProcessGroupHCCL.Options()
        ep_group = dist.new_group(list(range(world)), backend="hccl", pg_options=opt)
        dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=ep_group)
        torch.npu.synchronize()

        import deep_ep
        t0 = datetime.datetime.now()
        buf = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=cfg["T"] * 2, hidden=cfg["H"],
                                    num_topk=cfg["K"], use_fp8_dispatch=False, allow_multiple_reduction=True,
                                    explicitly_destroy=True)
        if rank == 0:
            print("[%s r%d] UBMemEPBuffer created %.2fs (board_size=%d board=%d brank=%d twin=%d)" % (
                now(), rank, (datetime.datetime.now() - t0).total_seconds(), buf.board_size, buf.board, buf.brank, buf.twin_rank), flush=True)

        dev = torch.device("npu")
        T, H, K, E, R = cfg["T"], cfg["H"], cfg["K"], cfg["E"], cfg["ROUNDS"]
        E_r = E // world
        worst_rel, worst_abs, all_ok = 0.0, 0.0, True
        for rnd in range(R):
            torch.manual_seed(1000 * (rnd + 1) + rank)
            x = torch.randn(T, H, dtype=torch.float32).to(torch.bfloat16) * 0.5
            logits = torch.randn(T, E, dtype=torch.float32)
            tw, ti = torch.topk(logits, K, dim=1)
            tw = torch.softmax(tw, dim=1)
            drop = torch.rand(T, K) < cfg["MASK"]
            drop[0, 1:] = True                       # token 0 keeps a single slot
            ti = torch.where(drop, torch.full_like(ti, -1), ti).to(torch.int64)
            tw = torch.where(drop, torch.zeros_like(tw), tw).to(torch.float32)
            shared = (torch.randn(T, H, dtype=torch.float32) * 0.1).to(torch.bfloat16)
            # force at least one all-remote token and one all-local token pattern when possible
            if rank == 0 and rnd == 0 and E > 8:
                ti[1, :] = torch.tensor([E - 1, E - 2, E - 3, E - 4, E - 5, E - 6, E - 7, E - 8][:K], dtype=torch.int64)
                ti[1, drop[1]] = -1
                ti[2, :] = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7][:K], dtype=torch.int64)
                ti[2, drop[2]] = -1

            # expert tables (same on every rank)
            torch.manual_seed(4242)
            Sf = (torch.rand(E, H, dtype=torch.float32) * 1.6 - 0.8).to(torch.bfloat16)
            Bf = (torch.rand(E, H, dtype=torch.float32) * 0.5 - 0.25).to(torch.bfloat16)
            # reference (CPU, fp32 accumulate over bf16 elementwise expert outputs)
            ref = torch.zeros(T, H, dtype=torch.float32)
            for t in range(T):
                acc = torch.zeros(H, dtype=torch.float32)
                for k in range(K):
                    e = int(ti[t, k].item())
                    if e < 0:
                        continue
                    acc += float(tw[t, k].item()) * (x[t].to(torch.bfloat16) * Sf[e] + Bf[e]).float()
                ref[t] = acc + shared[t].float()

            # ---- dispatch
            ov = buf.dispatch(x.to(dev), topk_idx=ti.to(dev), topk_weights=tw.to(dev),
                              cumulative_local_expert_recv_stats=torch.zeros(E_r, dtype=torch.int32, device=dev),
                              num_experts=E, layer_idx=0, num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
                              expert_alignment=128, do_cpu_sync=False, do_expand=True,
                              use_tma_aligned_col_major_sf=True, async_with_compute_stream=True, defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            psum = [int(v) for v in handle.psum_num_recv_tokens_per_expert.cpu().tolist()]
            m_pad = int(recv_x.shape[0])
            # routed_experts_forward emulation: psum[le] is the valid-token end row in the padded layout
            # (group_start + valid_count); group_start = align_up(psum[le-1], align) (0 for le==0).
            align = 128
            moe_out = torch.zeros((m_pad, H), dtype=torch.bfloat16, device=dev)
            for le in range(E_r):
                start = 0 if le == 0 else ((psum[le - 1] + align - 1) // align) * align
                end = psum[le]
                if end > start:
                    g = rank * E_r + le
                    expert_out = (recv_x[start:end].float() * Sf[g].to(dev).float() + Bf[g].to(dev).float())
                    # routed_experts_forward applies the routing weights inside swiglu (topk_weights=recv_w)
                    moe_out[start:end] = (expert_out * recv_w[start:end].unsqueeze(1)).to(torch.bfloat16)
            # sanity: recv_w matches weights? (not needed for output, check finite)
            assert recv_w.shape[0] == m_pad
            # ---- combine
            ov2 = buf.combine(moe_out, handle, bias=shared.to(dev), async_with_compute_stream=True, defer_epilogue=True)
            y, _ = ov2.current_stream_wait()
            yf = y.float().cpu()
            err = (yf - ref).abs()
            maxabs = float(err.max())
            rel = maxabs / (float(ref.abs().max()) + 1e-6)
            ok = maxabs < 0.15
            worst_rel, worst_abs = max(worst_rel, rel), max(worst_abs, maxabs)
            all_ok = all_ok and ok
            if rank in (0, 3, 4, 7) or not ok:
                print("[%s r%d] round=%d recv_rows_pad=%d psum_last=%s maxabs=%.5f rel=%.5f %s" % (
                    now(), rank, rnd, m_pad, psum[-3:], maxabs, rel, "OK" if ok else "MISMATCH"), flush=True)
        q.put(("r%d" % rank, (bool(all_ok), worst_abs, worst_rel)))
        dist.barrier()
        buf.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, (False, -1.0, -1.0)))


def main() -> None:
    import multiprocessing as mp
    cfg = dict(T=int(os.environ.get("T", "16")), H=int(os.environ.get("H", "1024")), K=int(os.environ.get("K", "6")),
               E=int(os.environ.get("E", "64")), ROUNDS=int(os.environ.get("ROUNDS", "3")), MASK=float(os.environ.get("MASK", "0.2")))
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
    okr = sum(1 for v in res.values() if v[0])
    worst = max((v[1] for v in res.values()), default=-1.0)
    print("UB_M1 verdict=%s ok_ranks=%d/8 cfg=%s worst_maxabs=%.5f wall_s=%.1f" % (
        "PASS" if okr == 8 else "FAIL", okr, cfg, worst, (datetime.datetime.now() - t0).total_seconds()), flush=True)


if __name__ == "__main__":
    main()
