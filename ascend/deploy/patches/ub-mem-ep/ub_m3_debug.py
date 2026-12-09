#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m3_debug.py -- fine-grained dispatch/combine diagnostics for UBMemEPBuffer v2 (dynamic + static)."""
import os
import traceback


def expert_of(r, t, k, E=16, K=2):
    if (r + t + k) % 5 == 0:
        return -1
    return (r * 7 + t * 3 + k * 5) % E


def weight_of(r, t, k):
    return 1.0 + 0.5 * ((r + t + k) % 3)


def xval(r, t):
    return 10 + r * 4 + t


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
        T, H, K, E, align = 2, 16, 2, 16, 8
        E_r = E // world
        max_tok = 16
        buf = deep_ep.UBMemEPBuffer(group=ep_group, num_max_tokens_per_rank=max_tok, hidden=H,
                                    num_topk=K, use_fp8_dispatch=False, allow_multiple_reduction=True,
                                    explicitly_destroy=True)
        x_np = [[[xval(rank, t)] * H for t in range(T)]]
        x = torch.tensor(x_np[0], dtype=torch.float32).to(torch.bfloat16)
        ti = torch.tensor([[expert_of(rank, t, k, E, K) for k in range(K)] for t in range(T)], dtype=torch.int64)
        tw = torch.tensor([[weight_of(rank, t, k) for k in range(K)] for t in range(T)], dtype=torch.float32)
        shared = torch.tensor([[[200 + rank * 10 + t] * H for t in range(T)]][0], dtype=torch.float32).to(torch.bfloat16)
        x_d, ti_d, tw_d, sh_d = x.to(dev), ti.to(dev), tw.to(dev), shared.to(dev)

        # expected entries for my rank: (expert_local, xval, weight)
        exp = []
        for r in range(world):
            for t in range(T):
                for k in range(K):
                    e = expert_of(r, t, k, E, K)
                    if e >= 0 and e // E_r == rank:
                        exp.append((e % E_r, xval(r, t), weight_of(r, t, k)))
        exp.sort()

        for mode in ("dynamic", "static"):
            arg = max_tok if mode == "dynamic" else min(8, max_tok - 1)
            ov = buf.dispatch(x_d, topk_idx=ti_d, topk_weights=tw_d, num_experts=E, layer_idx=0,
                              num_max_tokens_per_rank=arg, expert_alignment=align,
                              async_with_compute_stream=True, defer_epilogue=True)
            recv_x, _tk, recv_w, handle = ov.current_stream_wait()
            psum = handle.psum_num_recv_tokens_per_expert.cpu().tolist()
            rx = recv_x.float().cpu()
            rw = recv_w.float().cpu()
            # collect valid-looking rows grouped by expert block
            got = []
            bounds = [0] + psum
            for le in range(E_r):
                s, e = bounds[le], bounds[le + 1]
                for i in range(s, e):
                    v = float(rx[i, 0])
                    # distinguish valid rows from padding (padding is zero / stale)
                    if v != 0.0 and abs(float(rx[i].max()) - float(rx[i].min())) < 1e-4:
                        got.append((le, round(v, 4), round(float(rw[i]), 4)))
            got.sort()
            exp_r = [(le, round(float(v), 4), round(float(w), 4)) for (le, v, w) in exp]
            disp_ok = (got == exp_r)
            if rank in (0, 3, 4, 7):
                print("[r%d] %s dispatch ok=%s got=%s exp=%s psum=%s shape=%s" % (
                    rank, mode, disp_ok, got, exp_r, psum, tuple(recv_x.shape)), flush=True)
            moe_out = (recv_x.float() * recv_w.float().unsqueeze(1) * 2.0).to(torch.bfloat16)
            ov2 = buf.combine(moe_out, handle, bias=sh_d, async_with_compute_stream=True, defer_epilogue=True)
            y, _ = ov2.current_stream_wait()
            yf = y.float().cpu()
            ref = torch.zeros((T, H), dtype=torch.float32)
            for t in range(T):
                acc = 0.0
                for k in range(K):
                    e = expert_of(rank, t, k, E, K)
                    if e >= 0:
                        acc += 2.0 * weight_of(rank, t, k) * xval(rank, t)
                ref[t] = acc + 200 + rank * 10 + t
            comb_ok = bool(torch.allclose(yf, ref, atol=0.05))
            if rank in (0, 3, 4, 7) or not comb_ok:
                print("[r%d] %s combine ok=%s y[:,0]=%s ref[:,0]=%s ovf=%s" % (
                    rank, mode, comb_ok, [round(float(v), 3) for v in yf[:, 0]],
                    [round(float(v), 3) for v in ref[:, 0]], buf.check_capacity_overflow()), flush=True)
            dist.barrier()
        q.put(("r%d" % rank, True))
        buf.destroy()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    for p in ps:
        p.start()
    ok = 0
    for _ in ps:
        try:
            k, v = q.get(timeout=180)
            ok += int(v)
        except Exception as exc:  # noqa: BLE001
            print("wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=10)
    print("UB_M3 done ok=%d/8" % ok, flush=True)


if __name__ == "__main__":
    main()
