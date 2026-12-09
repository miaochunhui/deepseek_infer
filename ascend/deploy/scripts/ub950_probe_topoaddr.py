#!/usr/bin/env python3
"""ub950_probe_topoaddr.py -- dump TopoAddrInfo JSON per physical NPU (libtopoaddrinfo.so via ctypes)."""
import ctypes, json, sys
lib = ctypes.CDLL("/usr/local/Ascend/cann-9.2.1/x86_64-linux/lib64/libtopoaddrinfo.so")
getsize, get = lib.TopoAddrInfoGetSize, lib.TopoAddrInfoGet
for dev in [int(x) for x in sys.argv[1:]] or list(range(8)):
    size = ctypes.c_size_t(0)
    getsize.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]; getsize.restype = ctypes.c_int
    rc = getsize(dev, ctypes.byref(size))
    if rc != 0 or size.value == 0:
        # try alternate arg order (size pointer first)
        rc2 = getsize(ctypes.cast(ctypes.byref(size), ctypes.POINTER(ctypes.c_uint32))[0]*0 + dev, ctypes.byref(size))
        print("dev%d getsize rc=%d size=%d (alt rc=%d)" % (dev, rc, size.value, rc2)); continue
    buf = ctypes.create_string_buffer(size.value + 1)
    get.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]; get.restype = ctypes.c_int
    rc = get(dev, buf, ctypes.byref(size))
    txt = buf.raw[:size.value].decode("utf-8", "replace")
    open("/home/mch/dev/topoaddr-dev%d.json" % dev, "w").write(txt)
    try:
        d = json.loads(txt)
        rl = d.get("rank_list", [])
        li = [r for r in rl if r.get("device_id") in (dev, str(dev))] or (rl if len(rl) == 1 else [])
        desc = []
        for r in li[:1]:
            for lv in r.get("level_list", []):
                al = lv.get("rank_addr_list", [])
                a0 = al[0] if al else {}
                desc.append("L%s:%s/%s naddr=%d inst=%s plane=%s eid=%s" % (lv.get("net_layer"), lv.get("net_type"), (lv.get("net_pattern") or "")[:8], len(al), str(lv.get("net_instance_id"))[:28], str(lv.get("net_plane") or lv.get("plane") or "")[:20], str(a0.get("addr") or a0.get("eid") or "")[:24]))
        print("dev%d rc=%d size=%d ranks=%d :: %s" % (dev, rc, size.value, len(rl), " | ".join(desc) if desc else txt[:200].replace("\n", " ")))
    except Exception as exc:
        print("dev%d rc=%d size=%d nonjson(%s): %r" % (dev, rc, size.value, type(exc).__name__, txt[:160]))
