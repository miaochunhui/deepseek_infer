#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ub_m0g_jit_graph.py -- single-rank isolate NPU graph capture of the ub_scatter DeepJIT kernel."""
import os
import sys
import torch
import torch_npu  # noqa: F401
from deep_ep import _C

dev = torch.device("npu")
R, M = 64, 512
row_bytes = M * 2
src = torch.arange(R * (M // 2), dtype=torch.int32, device=dev).reshape(R, M // 2)
dst = torch.zeros((R, M // 2), dtype=torch.int32, device=dev)
peer = torch.tensor([dst.data_ptr()], dtype=torch.int64, device=dev)
d = torch.zeros(R, dtype=torch.int64, device=dev)
off = (torch.arange(R, dtype=torch.int64, device=dev) * row_bytes).contiguous()

def launch(s):
    _C.ub_scatter_probe(s.data_ptr(), d.data_ptr(), off.data_ptr(), peer.data_ptr(), R, row_bytes, 32)

# 1) eager sanity
launch(src)
torch.npu.synchronize()
print("eager exact:", bool(torch.equal(dst, src)), flush=True)

# 2) capture with torch.npu.graph default internal stream
dst.zero_()
torch.npu.synchronize()
g1 = torch.npu.NPUGraph()
with torch.npu.graph(g1):
    launch(src)
    dst.add_(1)
torch.npu.synchronize()
src.fill_(777); dst.zero_()
torch.npu.synchronize()
g1.replay()
torch.npu.synchronize()
print("default-stream graph: add_=%s scatter=%s" % (
    bool(torch.all(dst == 778).item()), bool(torch.all(dst == 777).item())), flush=True)

# 3) DeepEP-test-style: explicit capture stream + warmup on it
cap_stream = torch.npu.Stream()
dst.zero_()
with torch.npu.stream(cap_stream):
    launch(src)
torch.npu.synchronize()
g2 = torch.npu.NPUGraph()
with torch.npu.graph(g2, stream=cap_stream):
    launch(src)
    dst.add_(1)
torch.npu.synchronize()
src.fill_(888); dst.zero_()
torch.npu.synchronize()
g2.replay()
torch.npu.synchronize()
print("side-stream graph: add_=%s scatter=%s" % (
    bool(torch.all(dst == 889).item()), bool(torch.all(dst == 888).item())), flush=True)

# 4) graph-only kernel (no torch op) on side stream
dst.zero_()
src.fill_(999)
torch.npu.synchronize()
g3 = torch.npu.NPUGraph()
with torch.npu.graph(g3, stream=cap_stream):
    launch(src)
torch.npu.synchronize()
src.fill_(1111)
torch.npu.synchronize()
g3.replay()
torch.npu.synchronize()
print("side-stream kernel-only graph: scatter=%s" % bool(torch.all(dst == 1111).item()), flush=True)

# 5) mixed: torch op then kernel on side stream
dst.zero_(); src.fill_(3)
torch.npu.synchronize()
g4 = torch.npu.NPUGraph()
with torch.npu.graph(g4, stream=cap_stream):
    dst.add_(5)
    launch(src)
torch.npu.synchronize()
dst.zero_(); src.fill_(2222)
torch.npu.synchronize()
g4.replay()
torch.npu.synchronize()
print("side-stream op+kernel graph: value=%s unique=%s" % (
    bool(torch.all(dst == 2222).item()), torch.unique(dst).cpu().tolist()[:5]), flush=True)
