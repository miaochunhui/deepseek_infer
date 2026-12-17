#!/usr/bin/env python3
"""Static/host-only checks for the W1 direct metadata visibility fix candidate."""
import hashlib
import pathlib
import sys

TASK = pathlib.Path(__file__).resolve().parents[1]
PROTO = TASK / "prototype"
COMM = PROTO / "deep_ep" / "include" / "deep_ep" / "impls" / "comm"
BASE = TASK / "baseline_headers"
checks = []


def check(name, cond, detail=""):
    checks.append((name, bool(cond), detail))
    if not cond:
        print(f"FAIL {name} {detail}")


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]

tn = (COMM / "ub_ep_tn.hpp").read_text()
tn_base = (BASE / "ub_ep_tn.hpp").read_text()
recv_fn = between(tn, 'extern "C" __global__ __vector__ void ub_tn_recv_meta_kernel(', '#endif')
wait_idx = recv_fn.index("asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);")
bar_idx = recv_fn.index("AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();")
check("tn_recv_meta_ddr_barrier_after_mte3_wait", bar_idx > wait_idx)
check("tn_recv_meta_barrier_at_end", recv_fn.count("AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();") == 1)
check("tn_recv_meta_abi_unchanged",
      between(tn_base, 'extern "C" __global__ __vector__ void ub_tn_recv_meta_kernel(', "using namespace deep_ep_tn;")
      == between(tn, 'extern "C" __global__ __vector__ void ub_tn_recv_meta_kernel(', "using namespace deep_ep_tn;"))

direct = (COMM / "ub_ep_direct.hpp").read_text()
direct_base = (BASE / "ub_ep_direct.hpp").read_text()
simt = between(direct, "void direct_back_meta_simt(", "}  // namespace deep_ep_direct")
check("direct_back_meta_simt_no_asc_ldcg", "asc_ldcg" not in simt)
check("direct_back_meta_simt_reads_ub_valid_byte", "ub->valid_back[j]" in simt)
check("direct_back_meta_simt_reads_ub_order_perm", "ub->order_back[j]" in simt and "ub->perm[pos]" in simt)
check("direct_back_meta_simt_reads_ub_ext", "ub->ext + r * kBackMetaExtStride" in simt)
check("direct_back_meta_simt_no_packed_vb_word", "vb_word" not in simt and ">> ((j & 3)" not in simt)

kern = between(direct, 'extern "C" __global__ __vector__ void ub_direct_back_meta_kernel(', "#endif")
check("direct_back_meta_abi_unchanged",
      between(direct_base, 'extern "C" __global__ __vector__ void ub_direct_back_meta_kernel(', "using namespace deep_ep_direct;")
      == between(direct, 'extern "C" __global__ __vector__ void ub_direct_back_meta_kernel(', "using namespace deep_ep_direct;"))
check("direct_back_meta_four_mte2_copies", kern.count("asc_copy_gm2ub_align(") == 4)
check("direct_back_meta_ext_strided_copy",
      "recv_pad + H * 2 + kExtOff" in kern
      and "static_cast<uint32_t>(m_recv), static_cast<uint32_t>(kBackMetaExtStride)" in kern
      and "static_cast<uint64_t>(row_bytes)" in kern)
check("direct_back_meta_mte2_to_v_sync",
      kern.index("asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);") < kern.index("asc_vf_call<direct_back_meta_simt>"))
check("direct_back_meta_ddr_barrier", "AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();" in kern)
check("direct_back_meta_ub_budget_static_assert", "sizeof(DirectBackMetaUB) <= kUbBudget" in direct)
check("direct_back_meta_ext_prefix_static_assert", "kBackMetaExtStride >= kExtKindOff + 4" in direct)

# Unchanged contract files / old T=1 path.
check("ub_ep_py_unchanged", sha(PROTO / "deep_ep" / "buffers" / "ub_ep.py") == "e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf")
check("ub_ep_t1_unchanged", sha(COMM / "ub_ep_t1.hpp") == "0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766")
check("ub_ep_direct_layout_unchanged", sha(COMM / "ub_ep_direct_layout.hpp") == "6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b")
check("ub_ep_probe_unchanged", sha(PROTO / "csrc" / "ub_ep_probe.hpp") == "847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b")

scatter = (COMM / "ub_scatter.hpp").read_text()
sig = between(scatter, 'extern "C" __global__ __vector__ void ub_signal_auto_kernel(', "    if (AscendC::GetBlockIdx() != 0)")
check("signal_auto_abi_unchanged",
      sig == between((BASE / "ub_scatter.hpp").read_text(), 'extern "C" __global__ __vector__ void ub_signal_auto_kernel(', "    if (AscendC::GetBlockIdx() != 0)"))
flags_idx = scatter.index("WriteGmByPassDCache(flag, epoch);")
epoch_idx = scatter.index("WriteGmByPassDCache(epoch_ptr, epoch);")
check("signal_auto_flags_before_epoch", flags_idx < epoch_idx)
check("signal_auto_two_ddr_barriers", between(scatter, "ub_signal_auto_kernel(", "#elif defined(UB_IMPL_WAIT_AUTO)").count("DataSyncBarrier<AscendC::MemDsbT::DDR>()") == 2)
check("signal_auto_matches_graph_fix_hash", sha(COMM / "ub_scatter.hpp") == "e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0")
check("signal_auto_patch_single_hunk", sum(1 for l in (TASK / "PATCH" / "w1-signal-auto-barrier.patch").read_text().splitlines() if l.startswith("@@")) == 1)

# New hashes recorded for pin update.
new_hashes = {p.name: sha(p) for p in [
    COMM / "ub_ep_tn.hpp", COMM / "ub_ep_direct.hpp", COMM / "ub_scatter.hpp"]}
check("new_hash_tn_direct_distinct_from_baseline",
      new_hashes["ub_ep_tn.hpp"] != sha(BASE / "ub_ep_tn.hpp")
      and new_hashes["ub_ep_direct.hpp"] != sha(BASE / "ub_ep_direct.hpp"))
print("NEW_HASHES " + " ".join(f"{k}={v}" for k, v in sorted(new_hashes.items())))
failed = [c for c in checks if not c[1]]
print(f"W1_VISIBILITY_STATIC_SELFTEST verdict={'PASS' if not failed else 'FAIL'} checks={len(checks)} failed={len(failed)} NPU_RUN=NO")
sys.exit(0 if not failed else 1)
