#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0_probe.py -- M0 smoke for the self-built UB_MEM EP data plane on the 4P+4P 950PR box.

Question: can a device kernel on one NPU write rows straight into a same-board peer NPU's registered symmetric
buffer through the remote VA returned by HcclChannelGetRemoteMems() (UB_MEM channel acquired via HcclChannelAcquire),
with every byte landing intact and no stray bytes?

8 ranks (boards: 0-3 / 4-7). Each rank: registers a 1 MiB torch NPU buffer with HcclCommMemReg, acquires UB_MEM
channels to its 3 board peers, collects peer_ptrs, scatters NR=6 random 2048-byte rows to random board ranks via
deep_ep._C.ub_scatter_probe (JIT Ascend C kernel from the modified DeepEP v1.1 fork), then every rank checks its own
buffer against the globally known expected rows.

Run (env sourced, fork on PYTHONPATH):
  MASTER_PORT=29671 PYTHONPATH=/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950:$PYTHONPATH python3 -u ub_m0_probe.py
"""
import ctypes
import datetime
import hashlib
import os
import traceback


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


class CommMem(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int32), ("addr", ctypes.c_void_p), ("size", ctypes.c_uint64)]


PROTO_UB_MEM = 6
COMM_ENGINE_AIV = 4
DESC_SIZE = 496
LINK_SIZE = 464
LINK_SRC_OFF, LINK_DST_OFF, LINK_ATTR_OFF = 16, 176, 336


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

        def mk_and_warm(ranks):
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(list(ranks), backend="hccl", pg_options=opt)
            if rank in ranks:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=g)
                torch.npu.synchronize()
            return g

        # NOTE: no cross-board 8-rank HCCL group here on purpose (M0 isolates the UB_MEM path; global exchanges
        # use the default gloo group). UB_M0_WITH_G8=1 re-adds the 8-rank HCCL group for an A/B check.
        g8 = mk_and_warm(list(range(8))) if os.environ.get("UB_M0_WITH_G8", "0") == "1" else None
        gA = mk_and_warm([0, 1, 2, 3])
        gB = mk_and_warm([4, 5, 6, 7])
        board = rank // 4
        brank = rank % 4                      # index inside board group [0..3]
        bg = gA if board == 0 else gB
        board_ranks = [0, 1, 2, 3] if board == 0 else [4, 5, 6, 7]

        NR, ROW, BUF = 6, 2048, 1 << 20
        import deep_ep
        from deep_ep import _C

        # Symmetric buffer: UB_M0_BUF=torch (default) registers a plain torch NPU tensor; UB_M0_BUF=raw uses aclrtMalloc.
        dev = torch.device("npu")
        use_torch_buf = os.environ.get("UB_M0_BUF", "torch") == "torch"
        if use_torch_buf:
            sym_tensor = torch.zeros(BUF, dtype=torch.uint8, device=dev)
            local_ptr = int(sym_tensor.data_ptr())
        else:
            sym_tensor = None
            local_ptr = int(_C.ub_ep_alloc(BUF, True))
        # Register it on the board communicator and acquire UB_MEM channels to the 3 board peers; the fork's
        # C++ helper (csrc/ub_ep_probe.hpp) returns every board rank's registered buffer address.
        gname = bg._get_backend(torch.device("npu")).get_hccl_comm_name(brank)
        tag = "ubm0/%s/%d/%d" % (os.environ.get("MASTER_PORT", "0"), board, brank)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(gname, local_ptr, BUF, brank, 4, tag, True)]
        assert len(peer_ptrs) == 4 and all(peer_ptrs), peer_ptrs
        if brank == 0:
            print("[%s r%d] board %d UB_MEM channels ready: comm=%s peer_ptrs=%s" % (
                now(), rank, board, gname, [hex(x) for x in peer_ptrs]), flush=True)

        # Sender metadata: NR random rows to random board ranks, distinct offsets partitioned per source rank.
        torch.manual_seed(100 + rank)
        src = torch.randint(0, 256, (NR, ROW), dtype=torch.uint8)
        dst_rank = torch.randint(0, 4, (NR,), dtype=torch.int64)
        dst_off = (brank * NR + torch.arange(NR, dtype=torch.int64)) * ROW
        all_meta = [None] * world
        dist.all_gather_object(all_meta, {"brank": brank, "board": board, "dst_rank": dst_rank.tolist(),
                                          "dst_off": dst_off.tolist(), "rows": src.numpy().tobytes(),
                                          "peer_ptrs": [hex(x) for x in peer_ptrs]})

        src_d = src.to(dev)
        dr_d = dst_rank.to(dev)
        do_d = dst_off.to(dev)
        pp_d = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        t0 = datetime.datetime.now()
        _C.ub_scatter_probe(src_d.data_ptr(), dr_d.data_ptr(), do_d.data_ptr(), pp_d.data_ptr(), NR, ROW, 8)
        torch.npu.synchronize()
        dt = (datetime.datetime.now() - t0).total_seconds()
        if g8 is not None:
            dist.barrier(group=g8)
        dist.barrier()           # gloo global barrier (also guarantees every peer's scatter kernel finished)
        torch.npu.synchronize()

        # Pull my raw symmetric buffer into a torch tensor and build the expected bytes: rows from every rank
        # whose dst_rank == my brank.
        if use_torch_buf:
            got = sym_tensor.cpu().numpy()
        else:
            got_t = torch.empty(BUF, dtype=torch.uint8, device=dev)
            _C.ub_ep_d2d_copy(got_t.data_ptr(), local_ptr, BUF)
            torch.npu.synchronize()
            got = got_t.cpu().numpy()
        expected = bytearray(BUF)
        touched = bytearray(BUF)
        n_exp = 0
        for r, m in enumerate(all_meta):
            if m["board"] != board:
                continue
            rows = m["rows"]
            for j in range(NR):
                if m["dst_rank"][j] != brank:
                    continue
                off = m["dst_off"][j]
                expected[off: off + ROW] = rows[j * ROW: (j + 1) * ROW]
                touched[off: off + ROW] = b"\x01" * ROW
                n_exp += 1
        got_b = bytes(got)
        exp_b = bytes(expected)
        bad_rows = 0
        for off in range(0, BUF, ROW):
            if touched[off] and got_b[off: off + ROW] != exp_b[off: off + ROW]:
                bad_rows += 1
        stray = sum(1 for i in range(BUF) if got_b[i] != 0 and not touched[i])
        ok = (bad_rows == 0) and (stray == 0)
        print("[%s r%d] board=%d brank=%d sent=%d expected_recv_rows=%d bad_rows=%d stray_bytes=%d scatter_s=%.4f %s" % (
            now(), rank, board, brank, NR, n_exp, bad_rows, stray, dt, "OK" if ok else "MISMATCH"), flush=True)
        if rank in (0, 4):
            print("[%s r%d] demo peer_ptrs (rank %d): %s -> sha1=%s" % (now(), rank, rank, all_meta[rank]["peer_ptrs"],
                  hashlib.sha1(str(all_meta[rank]["peer_ptrs"]).encode()).hexdigest()[:12]), flush=True)
        q.put(("r%d" % rank, ok))
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)
        q.put(("r%d" % rank, False))


def main() -> None:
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
            k, v = q.get(timeout=240)
            res[k] = v
        except Exception as exc:  # noqa: BLE001
            print("parent: queue wait failed:", exc, flush=True)
            break
    for p in ps:
        p.join(timeout=15)
    ok = sum(1 for v in res.values() if v)
    print("UB_M0 verdict=%s ok_ranks=%d/8 wall_s=%.1f res=%s" % ("PASS" if ok == 8 else "FAIL", ok, (datetime.datetime.now() - t0).total_seconds(), res), flush=True)


if __name__ == "__main__":
    main()
