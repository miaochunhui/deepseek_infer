#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0e_probe.py -- v2 design probes on the 4P+4P 950PR box (rev2).

A. 8-rank HCCL all_to_all_single with explicit sparse splits (send only to twin slot, recv only from it):
   exact-byte correctness; C=3/64/154; also with C not divisible by 8.
B. latency C=6/64/154 rows x M=5376 bf16
C1. NPU graph capture+replay of sparse-split a2a
E. ub_scatter JIT throughput at R=64/1024/4096/12288 rows x 10752 B + local aclrtMemcpy bandwidth
C2. NPU graph capture+replay of ub_scatter JIT kernel
F. ub_signal/ub_wait epoch fence latency (pipelined vs per-epoch sync)
G. board (4-rank) tiny a2a latency
Run: PYTHONPATH=/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950:$PYTHONPATH MASTER_PORT=29813 python3 -u ub_m0e_probe.py
"""
import datetime
import hashlib
import os
import time
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def sha(t: "torch.Tensor") -> str:
    import torch
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    arr = t.detach().contiguous().cpu().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def worker(rank: int, world: int, q) -> None:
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
        dev = torch.device("npu")

        def mk(ranks):
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(list(ranks), backend="hccl", pg_options=opt)
            if rank in ranks:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device=dev), group=g)
                torch.npu.synchronize()
            return g

        gw = mk(list(range(world)))       # full 8-rank HCCL group (mirrors DeepInfer EP group)
        gA = mk([0, 1, 2, 3])
        gB = mk([4, 5, 6, 7])
        boards = [gA, gB]
        board, brank = rank // 4, rank % 4
        bg = boards[board]
        peer = rank ^ 4
        ok = True
        res = {}

        def gloo_say(key, val):
            objs = [None] * world
            dist.all_gather_object(objs, (rank, key, val))
            return objs

        def sparse_splits(C: int):
            ins = [0] * world
            ins[peer] = C
            return ins, list(ins)

        # ---------------- A: sparse-split full-group a2a correctness ----------------
        for C in (3, 6, 64, 154):
            M = 128
            ins, outs = sparse_splits(C)
            g = torch.Generator().manual_seed(2000 + rank * 31 + C)
            send_i = torch.randint(-100000, 100000, (C, M), generator=g, dtype=torch.int32).to(dev)
            send_f = torch.randn((C, M), generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
            objs = gloo_say("a2a", {"int": sha(send_i), "bf": sha(send_f)})
            exp_i = [v for (r, k, v) in objs if r == peer][0]["int"]
            exp_f = [v for (r, k, v) in objs if r == peer][0]["bf"]
            try:
                recv_i = torch.empty_like(send_i)
                recv_f = torch.empty_like(send_f)
                dist.all_to_all_single(recv_i, send_i, output_split_sizes=outs, input_split_sizes=ins, group=gw)
                dist.all_to_all_single(recv_f, send_f, output_split_sizes=outs, input_split_sizes=ins, group=gw)
                torch.npu.synchronize()
                got_i, got_f = sha(recv_i), sha(recv_f)
                good = (got_i == exp_i and got_f == exp_f)
                ok = ok and good
                if rank in (0, 4):
                    print("[%s r%d] A sparse full-group a2a C=%d int32=%s bf16=%s" % (
                        now(), rank, C, got_i == exp_i, got_f == exp_f), flush=True)
            except Exception as exc:  # noqa: BLE001
                ok = False
                if rank in (0, 4):
                    print("[%s r%d] A sparse full-group a2a C=%d FAILED: %r" % (now(), rank, C, exc), flush=True)

        # ---------------- B: latency ----------------
        M = 5376
        for C in (6, 64, 154):
            ins, outs = sparse_splits(C)
            s = torch.randn((C, M), dtype=torch.float32).to(torch.bfloat16).to(dev)
            r = torch.empty_like(s)
            try:
                for _ in range(3):
                    dist.all_to_all_single(r, s, output_split_sizes=outs, input_split_sizes=ins, group=gw)
                torch.npu.synchronize()
                iters = 20
                t0 = time.perf_counter()
                for _ in range(iters):
                    dist.all_to_all_single(r, s, output_split_sizes=outs, input_split_sizes=ins, group=gw)
                torch.npu.synchronize()
                ms = (time.perf_counter() - t0) * 1000 / iters
                res["sparse_a2a_C%d" % C] = round(ms, 4)
                if rank in (0, 4):
                    print("[%s r%d] B sparse a2a C=%d M=%d (%.2f MB/dir): %.3f ms/iter" % (
                        now(), rank, C, M, C * M * 2 / 1e6, ms), flush=True)
            except Exception as exc:  # noqa: BLE001
                if rank in (0, 4):
                    print("[%s r%d] B sparse a2a C=%d FAILED: %r" % (now(), rank, C, exc), flush=True)

        # ---------------- C1: graph capture of sparse full-group a2a ----------------
        try:
            C, M = 8, 128
            ins, outs = sparse_splits(C)
            s = torch.randn((C, M), dtype=torch.float32).to(torch.bfloat16).to(dev)
            r = torch.empty_like(s)
            torch.npu.synchronize()
            gph = torch.npu.NPUGraph()
            with torch.npu.graph(gph):
                dist.all_to_all_single(r, s, output_split_sizes=outs, input_split_sizes=ins, group=gw)
            torch.npu.synchronize()
            s.copy_(torch.full_like(s, float(rank + 1)))
            torch.npu.synchronize()
            gph.replay()
            torch.npu.synchronize()
            exp = float(peer + 1)
            v = r.float()
            good = bool(torch.all(v == exp).item())
            ok = ok and good
            if rank in (0, 4):
                print("[%s r%d] C1 sparse a2a NPU graph capture+replay exact=%s (min=%s max=%s exp=%s)" % (
                    now(), rank, good, float(v.min().item()), float(v.max().item()), exp), flush=True)
        except Exception as exc:  # noqa: BLE001
            ok = False
            if rank in (0, 4):
                print("[%s r%d] C1 sparse a2a graph capture FAILED: %r" % (now(), rank, exc), flush=True)
                traceback.print_exc()

        # ---------------- board UB setup ----------------
        from deep_ep import _C
        S = 4
        cb = 4096
        Mr = 5376
        num_rows = 2 * S * cb + 8
        num_bytes = num_rows * Mr * 2
        t0 = time.time()
        sym_ptr = int(_C.ub_ep_alloc(num_bytes, True))
        torch.npu.synchronize()
        gname = bg._get_backend(dev).get_hccl_comm_name(brank)
        tag = "ubm0e/%s/%d/%d" % (os.environ.get("MASTER_PORT", "0"), board, brank)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(gname, sym_ptr, num_bytes, brank, S, tag, True)]
        torch.npu.synchronize()
        if rank in (0, 4):
            print("[%s r%d] board UB acquire %.2fs peer_ptrs=%s self=%s" % (
                now(), rank, time.time() - t0, [hex(p) for p in peer_ptrs], hex(sym_ptr)), flush=True)
        pp_dev = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        flags_off = 2 * S * cb * Mr * 2

        # ---------------- E: ub_scatter throughput ----------------
        def bench_scatter(R: int, iters: int = 10):
            src = torch.randint(-1000, 1000, (R, Mr), dtype=torch.int32).to(dev)
            d = (torch.arange(R, dtype=torch.int64, device=dev) % S).contiguous()
            pos = torch.arange(R, dtype=torch.int64, device=dev) // S
            off = ((brank * cb + pos) * (Mr * 2)).contiguous()
            for _ in range(2):
                _C.ub_scatter_probe(src.data_ptr(), d.data_ptr(), off.data_ptr(), pp_dev.data_ptr(), R, Mr * 2, 32)
            torch.npu.synchronize()
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                _C.ub_scatter_probe(src.data_ptr(), d.data_ptr(), off.data_ptr(), pp_dev.data_ptr(), R, Mr * 2, 32)
            ev1.record()
            torch.npu.synchronize()
            ms = ev0.elapsed_time(ev1) / iters
            gbs = R * Mr * 2 / (ms * 1e6) if ms > 0 else float("nan")
            return ms, gbs

        for R in (64, 1024, 4096, 12288):
            ms, gbs = bench_scatter(R)
            res["scatter_R%d" % R] = [round(ms, 4), round(gbs, 2)]
            if rank in (0, 4):
                print("[%s r%d] E ub_scatter R=%d M=%d: %.3f ms  %.1f GB/s (per rank)" % (
                    now(), rank, R, Mr, ms, gbs), flush=True)

        # local aclrtMemcpy sync bandwidth
        for mb in (1, 32):
            n = mb * 1024 * 1024 // 2
            a = torch.randint(0, 1000, (n,), dtype=torch.int16).to(dev)
            b = torch.empty_like(a)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                _C.ub_ep_d2d_copy(b.data_ptr(), a.data_ptr(), n * 2)
            dt = (time.perf_counter() - t0) / 5
            if rank in (0, 4):
                print("[%s r%d] E2 aclrtMemcpy(sync) %d MB: %.3f ms  %.1f GB/s" % (
                    now(), rank, mb, dt * 1000, (n * 2) / dt / 1e9), flush=True)

        # ---------------- C2: graph capture of ub_scatter ----------------
        try:
            R = 64
            src = torch.randint(-1000, 1000, (R, Mr), dtype=torch.int32).to(dev)
            d = (torch.arange(R, dtype=torch.int64, device=dev) % S).contiguous()
            off = ((brank * cb + torch.arange(R, dtype=torch.int64, device=dev) // S) * (Mr * 2)).contiguous()
            torch.npu.synchronize()
            gph2 = torch.npu.NPUGraph()
            with torch.npu.graph(gph2):
                _C.ub_scatter_probe(src.data_ptr(), d.data_ptr(), off.data_ptr(), pp_dev.data_ptr(), R, Mr * 2, 32)
            torch.npu.synchronize()
            src.fill_(12345)
            torch.npu.synchronize()
            gph2.replay()
            torch.npu.synchronize()
            out = torch.zeros((R, Mr), dtype=torch.int32, device=dev)
            for i in range(R):
                dr = int(d[i].item())
                rowoff = int(off[i].item()) // (Mr * 2)
                if dr == brank:
                    _C.ub_ep_d2d_copy(out[i].data_ptr(), sym_ptr + rowoff * Mr * 2, Mr * 2)
            torch.npu.synchronize()
            self_rows = (d.cpu() == brank).nonzero().reshape(-1)
            good = all(bool(torch.all(out[int(i)] == 12345).item()) for i in self_rows) if len(self_rows) else True
            ok = ok and good
            if rank in (0, 4):
                print("[%s r%d] C2 ub_scatter NPU graph capture+replay exact=%s self_rows=%d" % (
                    now(), rank, good, len(self_rows)), flush=True)
        except Exception as exc:  # noqa: BLE001
            ok = False
            if rank in (0, 4):
                print("[%s r%d] C2 ub_scatter graph capture FAILED: %r" % (now(), rank, exc), flush=True)
                traceback.print_exc()

        # ---------------- F: ub_signal / ub_wait latency ----------------
        epochs = 100
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for e in range(1, epochs + 1):
            _C.ub_signal(pp_dev.data_ptr(), flags_off, brank, S, e)
            _C.ub_wait(sym_ptr + flags_off, S, e, 2000000000)
        torch.npu.synchronize()
        dt_pipe = (time.perf_counter() - t0) * 1000 / epochs
        t0 = time.perf_counter()
        for e in range(epochs + 1, 2 * epochs + 1):
            _C.ub_signal(pp_dev.data_ptr(), flags_off, brank, S, e)
            _C.ub_wait(sym_ptr + flags_off, S, e, 2000000000)
            torch.npu.synchronize()
        dt_sync = (time.perf_counter() - t0) * 1000 / epochs
        if rank in (0, 4):
            print("[%s r%d] F ub_signal+ub_wait x%d: pipelined %.3f ms/epoch | per-epoch sync %.3f ms/epoch" % (
                now(), rank, epochs, dt_pipe, dt_sync), flush=True)
        res["fence_pipe_ms"] = round(dt_pipe, 4)
        res["fence_sync_ms"] = round(dt_sync, 4)

        # ---------------- G: board group tiny a2a latency ----------------
        cnt_in = torch.arange(S, dtype=torch.int32, device=dev)
        cnt_out = torch.empty_like(cnt_in)
        for _ in range(3):
            dist.all_to_all_single(cnt_out, cnt_in, group=bg)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            dist.all_to_all_single(cnt_out, cnt_in, group=bg)
        torch.npu.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 50
        if rank in (0, 4):
            print("[%s r%d] G board tiny a2a: %.3f ms/iter" % (now(), rank, ms), flush=True)
        res["board_a2a_ms"] = round(ms, 4)

        try:
            _C.ub_ep_release(tag)
            _C.ub_ep_free(sym_ptr)
        except Exception:  # noqa: BLE001
            pass
        dist.barrier()
        q.put(("r%d" % rank, bool(ok), res))
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False, {}))


def main() -> None:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, 8, q)) for r in range(8)]
    for p in ps:
        p.start()
    res = {}
    for _ in ps:
        try:
            k, v, extra = q.get(timeout=180)
            res[k] = (v, extra)
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    ok = sum(1 for v, _ in res.values() if v)
    r0 = res.get("r0", (False, {}))[1]
    print("UB_M0E verdict=%s ok_ranks=%d/8 timings=%s" % ("PASS" if ok == 8 else "FAIL", ok, r0), flush=True)


if __name__ == "__main__":
    main()
