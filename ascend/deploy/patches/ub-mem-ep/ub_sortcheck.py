#!/usr/bin/env python3
# ub_sortcheck.py -- does NPU torch.argsort(int64, stable=True) return a correct permutation on this stack?
import torch
import torch_npu  # noqa
torch.npu.set_device(0)
dev = torch.device("npu")
torch.manual_seed(1000)
bad = 0
for trial in range(20):
    R = int(torch.randint(20, 130, (1,)).item())
    d_cpu = torch.randint(0, 4, (R,), dtype=torch.int64)
    ref = torch.argsort(d_cpu, stable=True)
    got = torch.argsort(d_cpu.to(dev), stable=True).cpu()
    ok_perm = sorted(got.tolist()) == list(range(R))
    ok_sorted = torch.equal(d_cpu[got], d_cpu[ref]) and torch.equal(got, ref)
    if not (ok_perm and ok_sorted):
        bad += 1
        if bad <= 3:
            print("trial", trial, "R=", R, "perm_ok=", ok_perm, "matches_cpu=", ok_sorted,
                  "\n got[:16]=", got[:16].tolist(), "\n ref[:16]=", ref[:16].tolist())
    # also int32 and torch.sort
    got32 = torch.argsort(d_cpu.to(torch.int32).to(dev), stable=True).cpu()
    if not torch.equal(got32, ref):
        bad += 1
        if bad <= 5:
            print("trial", trial, "int32 mismatch; got32[:16]=", got32[:16].tolist())
print("ARGSORT_CHECK bad=%d/40" % bad)
