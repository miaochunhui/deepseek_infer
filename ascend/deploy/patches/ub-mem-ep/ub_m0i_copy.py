#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0i_copy.py -- fast copy / auto-epoch fence probes for v2 on the 4P+4P 950PR box."""
import datetime
import os
import time
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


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

        gA = mk([0, 1, 2, 3])
        gB = mk([4, 5, 6, 7])
        bg = gA if rank < 4 else gB
        board, brank = rank // 4, rank % 4
        from deep_ep import _C
        S = 4
        cb = 4096
        Mr = 5376
        row_bytes = Mr * 2
        num_bytes = (2 * S * cb + 8) * Mr * 2
        t0 = time.time()
        sym_ptr = int(_C.ub_ep_alloc(num_bytes, True))
        torch.npu.synchronize()
        gname = bg._get_backend(dev).get_hccl_comm_name(brank)
        tag = "ubm0i/%s/%d/%d" % (os.environ.get("MASTER_PORT", "0"), board, brank)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(gname, sym_ptr, num_bytes, brank, S, tag, True)]
        torch.npu.synchronize()
        pp_dev = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        flags_off = 2 * S * cb * Mr * 2
        epoch = torch.zeros((1,), dtype=torch.int64, device=dev)
        ok = True
        res = {}

        def seg_arrays(R: int):
            assert R % S == 0
            Rs = R // S
            seg_rows = torch.full((S,), Rs, dtype=torch.int64, device=dev)
            seg_src = torch.arange(S, dtype=torch.int64, device=dev) * Rs
            seg_dst_rank = torch.arange(S, dtype=torch.int64, device=dev)
            seg_dst_row = torch.full((S,), brank * cb, dtype=torch.int64, device=dev)
            return Rs, seg_src.contiguous(), seg_dst_rank.contiguous(), seg_dst_row.contiguous(), seg_rows.contiguous()

        def make_src(R: int):
            # int32 [R, Mr/2] values = rank*1e6 + row index (row index global across all segments)
            rows = (torch.arange(R, dtype=torch.int64, device=dev) + rank * 1000000).to(torch.int32)
            return rows.unsqueeze(1).expand(R, Mr // 2).contiguous()

        def verify(R: int, label: str):
            Rs = R // S
            d = brank  # my destination rank: each source sent its segment d to me
            ok_all = True
            for s in range(S):
                back = torch.zeros((Rs, Mr // 2), dtype=torch.int32, device=dev)
                _C.ub_ep_d2d_copy(back.data_ptr(), sym_ptr + (s * cb) * row_bytes, Rs * row_bytes)
                src_rank = board * 4 + s
                # source block s holds source's segment d rows (src row offset d*Rs)
                exp_rows = (torch.arange(Rs, dtype=torch.int64, device=dev) + d * Rs + src_rank * 1000000).to(torch.int32)
                exp = exp_rows.unsqueeze(1).expand(Rs, Mr // 2)
                good = bool(torch.equal(back, exp))
                ok_all = ok_all and good
            return ok_all

        # ---------------- A: correctness of MTE and SIMT segment copy ----------------
        for label, fn in (("mte", _C.ub_copy_segments), ("simt", _C.ub_copy_simt)):
            R = 1024
            Rs, ss, sd, sdr, sr = seg_arrays(R)
            src = make_src(R)
            for _ in range(2):
                fn(src.data_ptr(), ss.data_ptr(), sd.data_ptr(), sdr.data_ptr(), sr.data_ptr(), pp_dev.data_ptr(), S, row_bytes, 56)
            torch.npu.synchronize()
            dist.barrier(group=bg)
            good = verify(R, label)
            ok = ok and good
            if rank in (0, 4):
                print("[%s r%d] A %s copy exact=%s" % (now(), rank, label, good), flush=True)

        # ---------------- B: throughput at several R ----------------
        for label, fn in (("mte", _C.ub_copy_segments), ("simt", _C.ub_copy_simt)):
            for R in (64, 1024, 4096, 12288):
                Rs, ss, sd, sdr, sr = seg_arrays(R)
                src = make_src(R)
                for _ in range(2):
                    fn(src.data_ptr(), ss.data_ptr(), sd.data_ptr(), sdr.data_ptr(), sr.data_ptr(), pp_dev.data_ptr(), S, row_bytes, 56)
                torch.npu.synchronize()
                dist.barrier(group=bg)
                iters = 20
                ev0 = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    fn(src.data_ptr(), ss.data_ptr(), sd.data_ptr(), sdr.data_ptr(), sr.data_ptr(), pp_dev.data_ptr(), S, row_bytes, 56)
                ev1.record()
                torch.npu.synchronize()
                ms = ev0.elapsed_time(ev1) / iters
                gbs = R * row_bytes / (ms * 1e6) if ms > 0 else 0.0
                res["%s_R%d" % (label, R)] = [round(ms, 4), round(gbs, 1)]
                if rank in (0, 4):
                    print("[%s r%d] B %s R=%d: %.3f ms  %.1f GB/s (per rank)" % (now(), rank, label, R, ms, gbs), flush=True)

        # ---------------- C: visibility without host sync: write -> auto signal -> auto wait -> async copy out ----------------
        R = 1024
        Rs, ss, sd, sdr, sr = seg_arrays(R)
        src = make_src(R)
        out = torch.zeros((S * cb * (Mr // 2),), dtype=torch.int32, device=dev)
        good_vis = True
        for round_i in range(3):
            src.copy_(make_src(R))
            dist.barrier(group=bg)
            # stream-ordered: copy kernel -> signal_auto -> wait_auto -> async d2d copy of full region A
            _C.ub_copy_simt(src.data_ptr(), ss.data_ptr(), sd.data_ptr(), sdr.data_ptr(), sr.data_ptr(), pp_dev.data_ptr(), S, row_bytes, 56)
            _C.ub_signal_auto(pp_dev.data_ptr(), flags_off, brank, S, epoch.data_ptr())
            _C.ub_wait_auto(sym_ptr + flags_off, S, epoch.data_ptr(), 2000000000)
            _C.ub_ep_d2d_copy_async(out.data_ptr(), sym_ptr, S * cb * row_bytes)
            torch.npu.synchronize()
            # verify block rows via out view
            out_v = out.view(S * cb, Mr // 2)
            g = True
            for s in range(S):
                src_rank = board * 4 + s
                exp_rows = (torch.arange(Rs, dtype=torch.int64, device=dev) + brank * Rs + src_rank * 1000000).to(torch.int32)
                exp = exp_rows.unsqueeze(1).expand(Rs, Mr // 2)
                if not torch.equal(out_v[s * cb:s * cb + Rs], exp):
                    g = False
            good_vis = good_vis and g
            if rank in (0, 4):
                print("[%s r%d] C no-host-sync visibility round=%d exact=%s epoch=%d" % (
                    now(), rank, round_i, g, int(epoch.item())), flush=True)
        ok = ok and good_vis
        dist.barrier(group=bg)

        # ---------------- D: async d2d copy graph capture ----------------
        try:
            a = torch.zeros((1024, 1024), dtype=torch.int32, device=dev)
            b = torch.zeros_like(a)
            src_t = torch.full((1024, 1024), 3, dtype=torch.int32, device=dev)
            torch.npu.synchronize()
            gph = torch.npu.NPUGraph()
            with torch.npu.graph(gph):
                _C.ub_ep_d2d_copy_async(a.data_ptr(), src_t.data_ptr(), a.numel() * 4)
                b.add_(1)
            torch.npu.synchronize()
            src_t.fill_(7)
            b.zero_()
            torch.npu.synchronize()
            gph.replay()
            torch.npu.synchronize()
            good = bool(torch.all(a == 7).item()) and bool(torch.all(b == 1).item())
            ok = ok and good
            if rank in (0, 4):
                print("[%s r%d] D graph capture async memcpy + torch op exact=%s" % (now(), rank, good), flush=True)
        except Exception as exc:  # noqa: BLE001
            ok = False
            print("[r%d] D FAILED: %r" % (rank, exc), flush=True)
            traceback.print_exc()

        # ---------------- E: auto signal/wait pipelined + graph capture ----------------
        try:
            # Graph capture of the fence pair alone, then replay 5x
            ep2 = torch.zeros((1,), dtype=torch.int64, device=dev)
            torch.npu.synchronize()
            gph2 = torch.npu.NPUGraph()
            with torch.npu.graph(gph2):
                _C.ub_signal_auto(pp_dev.data_ptr(), flags_off, brank, S, ep2.data_ptr())
                _C.ub_wait_auto(sym_ptr + flags_off, S, ep2.data_ptr(), 2000000000)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                gph2.replay()
            torch.npu.synchronize()
            dt = (time.perf_counter() - t0) * 1000 / 5
            epv = int(ep2.item())
            good = (epv == 5)
            ok = ok and good
            if rank in (0, 4):
                print("[%s r%d] E graph-captured auto fence replay x5: epoch=%d exact=%s %.3f ms/replay" % (
                    now(), rank, epv, good, dt), flush=True)
            # pipelined eager 100 epochs, no host sync between
            ep3 = torch.zeros((1,), dtype=torch.int64, device=dev)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                _C.ub_signal_auto(pp_dev.data_ptr(), flags_off, brank, S, ep3.data_ptr())
                _C.ub_wait_auto(sym_ptr + flags_off, S, ep3.data_ptr(), 2000000000)
            torch.npu.synchronize()
            dt = (time.perf_counter() - t0) * 1000 / 100
            epv = int(ep3.item())
            good2 = (epv == 100)
            ok = ok and good2
            res["fence_pipe_ms"] = round(dt, 4)
            if rank in (0, 4):
                print("[%s r%d] E pipelined auto fence x100: epoch=%d exact=%s %.3f ms/epoch (no host sync)" % (
                    now(), rank, epv, good2, dt), flush=True)
        except Exception as exc:  # noqa: BLE001
            ok = False
            print("[r%d] E FAILED: %r" % (rank, exc), flush=True)
            traceback.print_exc()

        try:
            _C.ub_ep_release(tag)
            _C.ub_ep_free(sym_ptr)
        except Exception:  # noqa: BLE001
            pass
        dist.barrier(group=bg)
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
            k, v, extra = q.get(timeout=240)
            res[k] = (v, extra)
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    ok = sum(1 for v, _ in res.values() if v)
    r0 = res.get("r0", (False, {}))[1]
    print("UB_M0I verdict=%s ok_ranks=%d/8 timings=%s" % ("PASS" if ok == 8 else "FAIL", ok, r0), flush=True)


if __name__ == "__main__":
    main()
