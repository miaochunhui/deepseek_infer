#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hccl_rankgraph_probe.py -- what does HCCL's rank graph report for this 4P+4P 950PR box?

For several HCCL subgroups (all 8 ranks, each 4-rank board, a 2-rank intra-board pair, a 2-rank cross-board pair)
print HcclRankGraphGetLayers() / per-layer instance sizes / per-peer link protocols from HcclRankGraphGetLinks().
Run inside the deepinfer env:  MASTER_PORT=29661 python3 -u hccl_rankgraph_probe.py
"""
import ctypes
import datetime
import os
import sys
import time
import traceback

PROTO = {0: "HCCS", 1: "ROCE", 2: "PCIE", 3: "SIO", 4: "UB_CTP/UBC_CTP", 5: "UBC_TP", 6: "UB_MEM", 7: "UBOE", 8: "HCCS_ONLY", 9: "UB_RTP/UBG", -1: "RESERVED"}


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def worker(rank: int, world: int) -> None:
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

        hccl = ctypes.CDLL("libhccl.so", mode=ctypes.RTLD_GLOBAL)
        hccl.HcclCommGetHandleWithName.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        hccl.HcclCommGetHandleWithName.restype = ctypes.c_int
        hccl.HcclRankGraphGetLayers.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint32)]
        hccl.HcclRankGraphGetLayers.restype = ctypes.c_int
        hccl.HcclRankGraphGetInstSizeListByLayer.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint32)]
        hccl.HcclRankGraphGetInstSizeListByLayer.restype = ctypes.c_int
        hccl.HcclRankGraphGetLinks.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                               ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)]
        hccl.HcclRankGraphGetLinks.restype = ctypes.c_int

        def mk(ranks, name):
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(list(ranks), backend="hccl", pg_options=opt)
            if rank in ranks:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device="npu"), group=g)
                torch.npu.synchronize()
            dist.barrier()
            return g

        groups = []
        g8 = mk(list(range(8)), "world8"); groups.append(("all8", list(range(8)), g8))
        gb0 = mk([0, 1, 2, 3], "boardA"); gb1 = mk([4, 5, 6, 7], "boardB")
        groups.append(("boardA(0-3)", [0, 1, 2, 3], gb0)); groups.append(("boardB(4-7)", [4, 5, 6, 7], gb1))
        gp_in = mk([0, 1], "pair01"); groups.append(("pair-inboard(0,1)", [0, 1], gp_in))
        gp_x = mk([0, 4], "pair04"); groups.append(("pair-crossboard(0,4)", [0, 4], gp_x))

        for label, ranks, g in groups:
            if rank not in ranks:
                continue
            grank = ranks.index(rank)
            if grank != 0 and len(ranks) > 2:
                continue  # print one reporter per group (rank 0 of group); 2-rank pairs print from member 0 only
            name = g._get_backend(torch.device("npu")).get_hccl_comm_name(grank)
            comm = ctypes.c_void_p(0)
            rc = hccl.HcclCommGetHandleWithName(name.encode(), ctypes.byref(comm))
            print("[%s r%d] == group %-22s comm_name=%s GetHandle rc=%d" % (now(), rank, label, name, rc), flush=True)
            if rc != 0:
                continue
            layers_p = ctypes.POINTER(ctypes.c_uint32)()
            nlayers = ctypes.c_uint32(0)
            rc = hccl.HcclRankGraphGetLayers(comm, ctypes.byref(layers_p), ctypes.byref(nlayers))
            layers = [int(layers_p[i]) for i in range(nlayers.value)] if rc == 0 and nlayers.value else []
            print("[%s r%d]    GetLayers rc=%d num_layers=%d layers=%s" % (now(), rank, rc, nlayers.value, layers), flush=True)
            for layer in layers:
                inst_p = ctypes.POINTER(ctypes.c_uint32)()
                ninst = ctypes.c_uint32(0)
                rc2 = hccl.HcclRankGraphGetInstSizeListByLayer(comm, layer, ctypes.byref(inst_p), ctypes.byref(ninst))
                insts = [int(inst_p[i]) for i in range(ninst.value)] if rc2 == 0 and ninst.value else []
                pel = []
                for peer in range(len(ranks)):
                    if peer == grank:
                        continue
                    lp = ctypes.c_void_p()
                    nl = ctypes.c_uint32(0)
                    rc3 = hccl.HcclRankGraphGetLinks(comm, layer, grank, peer, ctypes.byref(lp), ctypes.byref(nl))
                    if rc3 != 0:
                        pel.append("->%d:rc=%d" % (peer, rc3)); continue
                    protos = []
                    base = lp.value or 0
                    for i in range(nl.value):
                        addr = base + i * 464 + 16 + 160 + 160  # CommLink.linkAttr.linkProtocol offset (header 16 + 2*EndpointDesc 160)
                        if addr:
                            protos.append(PROTO.get(ctypes.c_int32.from_address(addr + 16).value if False else struct_proto(ctypes, addr), "?"))
                    pel.append("->%d:%s" % (peer, ",".join(protos) if protos else "nolinks(n=%d)" % nl.value))
                print("[%s r%d]    layer=%d instSizes=%s (rc=%d) links: %s" % (now(), rank, layer, insts, rc2, " | ".join(pel)), flush=True)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        print("[r%d] EXC:\n%s" % (rank, traceback.format_exc()), flush=True)


def struct_proto(ctypes, link_attr_addr: int) -> int:
    # union linkAttr { uint8 raws[128]; struct { CommProtocol linkProtocol (4 bytes); uint8 hop; }; } -- linkProtocol at offset 0
    return ctypes.c_int32.from_address(link_attr_addr).value


if __name__ == "__main__":
    import multiprocessing as mp
    world = int(os.environ.get("WORLD", "8"))
    procs = [mp.get_context("spawn").Process(target=worker, args=(r, world)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
    print("PROBE_DONE", flush=True)
