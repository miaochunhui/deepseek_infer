#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hcomm_ep_dump.py -- dump HCOMM endpoint descriptors per physical NPU (CANN 9.2.1 hcomm_res.h via ctypes).

Layouts mirror include/hcomm/hcomm_res_defs.h:
  CommAddr     { int32 type; union { uint8 raws[36]; }; }               -> 40 bytes
  EndpointLoc  { int32 locType; union { uint8 raws[60]; struct{u32 devPhyId, superDevId, serverIdx, superPodIdx}; }; } -> 64 bytes
  EndpointDesc { int32 protocol; CommAddr commAddr; EndpointLoc loc; uint8 raws[52]; } -> 160 bytes
Run: source /home/mch/dev/deepinfer-env-ub950.sh; python3 hcomm_ep_dump.py [ndev]
"""
import ctypes
import sys


class CommAddr(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int32), ("raws", ctypes.c_uint8 * 36)]


class EndpointLoc(ctypes.Structure):
    _fields_ = [("locType", ctypes.c_int32), ("raws", ctypes.c_uint8 * 60)]


class EndpointDesc(ctypes.Structure):
    _fields_ = [("protocol", ctypes.c_int32), ("commAddr", CommAddr), ("loc", EndpointLoc), ("raws", ctypes.c_uint8 * 52)]


PROTO = {0: "HCCS", 1: "ROCE", 2: "PCIE", 3: "SIO", 4: "UB_CTP/UBC_CTP", 5: "UBC_TP", 6: "UB_MEM", 7: "UBOE", 8: "HCCS_ONLY", 9: "UB_RTP/UBG"}


def main() -> None:
    ndev = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
    hc = ctypes.CDLL("libhcomm.so", mode=ctypes.RTLD_GLOBAL)
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclInit.restype = ctypes.c_int
    acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
    acl.aclrtSetDevice.restype = ctypes.c_int
    acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
    acl.aclrtResetDevice.restype = ctypes.c_int
    acl.aclFinalize.restype = ctypes.c_int
    hc.HcommEndpointGetDescNum.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32)]
    hc.HcommEndpointGetDescNum.restype = ctypes.c_int32
    hc.HcommEndpointGetDescs.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(EndpointDesc)]
    hc.HcommEndpointGetDescs.restype = ctypes.c_int32
    assert ctypes.sizeof(CommAddr) == 40 and ctypes.sizeof(EndpointLoc) == 64 and ctypes.sizeof(EndpointDesc) == 160, (
        ctypes.sizeof(CommAddr), ctypes.sizeof(EndpointLoc), ctypes.sizeof(EndpointDesc))
    print("aclInit rc=%d" % acl.aclInit(None), flush=True)
    for dev in range(ndev):
        rc = acl.aclrtSetDevice(dev)
        if rc != 0:
            print("dev%d setDevice rc=%d" % (dev, rc), flush=True)
            continue
        num = ctypes.c_uint32(0)
        hr = hc.HcommEndpointGetDescNum(dev, ctypes.byref(num))
        if hr != 0 or num.value == 0:
            print("dev%d HcommEndpointGetDescNum rc=%d num=%d" % (dev, hr, num.value), flush=True)
            acl.aclrtResetDevice(dev)
            continue
        arr = (EndpointDesc * num.value)()
        cap = ctypes.c_uint32(num.value)
        hr = hc.HcommEndpointGetDescs(dev, ctypes.byref(cap), arr)
        print("dev%d GetDescs rc=%d num=%d (asked %d)" % (dev, hr, cap.value, num.value), flush=True)
        for i in range(cap.value):
            d = arr[i]
            raw = bytes(d.commAddr.raws)
            dev_ids = struct_unpack_u32(d.loc.raws)
            print("  [%d] proto=%d(%-12s) addrType=%d eid=%s raw36=%s locType=%d devPhyId=%d superDev=%d serverIdx=%d superPod=%d" % (
                i, d.protocol, PROTO.get(d.protocol, "RESERVED"), d.commAddr.type, raw[:16].hex(), raw.hex(),
                d.loc.locType, dev_ids[0] if len(dev_ids) > 0 else -1, dev_ids[1] if len(dev_ids) > 1 else -1,
                dev_ids[2] if len(dev_ids) > 2 else -1, dev_ids[3] if len(dev_ids) > 3 else -1), flush=True)
        acl.aclrtResetDevice(dev)
    acl.aclFinalize()


def struct_unpack_u32(raws) -> list:
    import struct
    b = bytes(raws)
    return list(struct.unpack("<4I", b[:16]))


if __name__ == "__main__":
    main()
