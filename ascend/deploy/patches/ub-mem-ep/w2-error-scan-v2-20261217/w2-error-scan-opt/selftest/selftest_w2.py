#!/usr/bin/env python3
"""W2 error-scan host-only static + CPU kernel selftest (no NPU run)."""
import hashlib, pathlib, subprocess, sys

TASK = pathlib.Path(__file__).resolve().parents[1]
FORK = TASK / "DeepEP-direct-visfix2"
PINNED = TASK / "DeepEP-direct-visfix2.pinned"
COMM = FORK / "deep_ep/include/deep_ep/impls/comm"
checks = []
def check(name, cond, detail=""):
    checks.append((name, bool(cond), detail))
    if not cond: print(f"FAIL {name} {detail}")
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def between(text, a, b):
    i = text.index(a); j = text.index(b, i); return text[i:j]

header_rel = "deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp"
probe_rel = "csrc/ub_ep_probe.hpp"
py_rel = "deep_ep/buffers/ub_ep.py"
# 1) old scalar kernel stays byte-identical to pinned baseline (fallback preserved)
old_pin = (PINNED / header_rel).read_text()
new_hdr = (FORK / header_rel).read_text()
pin_for_scan = old_pin[old_pin.index("extern \"C\" __global__ __vector__ void ub_direct_error_scan_kernel("):]
check("old_scalar_kernel_unchanged", pin_for_scan in new_hdr)
check("new_symbol_present", "ub_direct_error_scan_v2_kernel" in new_hdr and "UB_IMPL_DIRECT_ERROR_SCAN_V2" in new_hdr)

# 2) ABI: identical 6 parameter order and types
abis = "token_err, __gm__ uint8_t* relay_err,\n        int64_t T, __gm__ uint8_t* bad_combine,\n        __gm__ uint8_t* bad_route, int64_t m_recv"
v2k = between(new_hdr, "extern \"C\" __global__ __vector__ void ub_direct_error_scan_v2_kernel(", ") {")
check("abi_6_params_same_order", abis in v2k and v2k.count("int64_t") == 2)
check("single_block_guard", "GetBlockIdx() != 0" in new_hdr[new_hdr.index("ub_direct_error_scan_v2_kernel"):])

# 3) structural: MTE2 bulk load -> SIMT -> V->S -> scalar partial sum -> monotonic write -> DDR barrier
v2 = new_hdr[new_hdr.index("#if defined(UB_IMPL_DIRECT_ERROR_SCAN_V2)"):]
check("uses_mte2_bulk", v2.count("asc_copy_gm2ub_align(") == 3)
check("uses_simt_reduction", "asc_vf_call<direct_error_scan_count_simt>" in v2)
check("mte2_to_v_sync", "asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0)" in v2 and "asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0)" in v2)
check("v_to_s_sync", "asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0)" in v2 and "asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0)" in v2)
check("monotonic_rmw_preserved", "const int64_t old = rd64(bad_combine);" in v2 and "wr64(bad_combine, old + add);" in v2 and "if (add > 0)" in v2)
check("ddr_barrier_last", v2.rfind("AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();") > v2.rfind("wr64(bad_combine, old + add);"))
check("chunked_t_and_m_recv", "base < T; base += kErrScanChunk" in v2 and "base < m_recv; base += kErrScanChunk" in v2)
check("static_ub_budget", "sizeof(DirectErrorScanUB) <= kUbBudget" in v2)

# 4) probe wiring: new compile/launch/pybind; old name/arity intact
probe = (FORK / probe_rel).read_text()
check("probe_compile_v2", "compile_ub_direct_error_scan_v2()" in probe and "UB_IMPL_DIRECT_ERROR_SCAN_V2" in probe)
check("probe_launch_v2", "launch_ub_direct_error_scan_v2(" in probe and ".num_blocks = 1}" in between(probe, "static void launch_ub_direct_error_scan_v2(", "static void register_ub_ep_host_apis"))
check("probe_bind_v2", 'm.def("ub_direct_error_scan_v2", &launch_ub_direct_error_scan_v2,' in probe)
check("probe_old_bind_kept", 'm.def("ub_direct_error_scan", &launch_ub_direct_error_scan,' in probe)
check("probe_prewarm_env_gated", 'ub_ep_env_flag_enabled("UB950_EP_ERROR_SCAN_V2")' in probe)

# 5) Python: default off, old path remains default, v2 call added
py = (FORK / py_rel).read_text()
check("py_flag_default_off", "_UB950_EP_ERROR_SCAN_V2_ENV = 'UB950_EP_ERROR_SCAN_V2'" in py and "return _env_flag_enabled(_UB950_EP_ERROR_SCAN_V2_ENV, False)" in py)
check("py_old_call_kept", '_C.ub_direct_error_scan(c["token_err"].data_ptr()' in py)
check("py_v2_call_added", '_C.ub_direct_error_scan_v2(c["token_err"].data_ptr()' in py)
check("py_kernel_list_has_v2", "'ub_direct_error_scan_v2'" in py)

# 6) host compile/syntax: generated JIT unit for v2 and Python byte-compile
build = TASK / "selftest/build"; build.mkdir(parents=True, exist_ok=True)
gen = build / "gen_v2.cpp"
gen.write_text("#define UB_IMPL_DIRECT_ERROR_SCAN_V2\n#include <deep_ep/impls/comm/ub_ep_direct.hpp>\nstatic void __instantiate_kernel(){ auto p = reinterpret_cast<void*>(&ub_direct_error_scan_v2_kernel); (void)p; }\n")
inc = ["-I", str(TASK / "host_stubs"), "-I", str(FORK / "deep_ep/include")]
for label, cmd in [
    ("host_syntax_gen_v2", ["g++", "-std=c++20", "-fsyntax-only", *inc, str(gen)]),
    ("host_compile_harness", ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", *inc, str(TASK / "selftest/host_kernel_harness.cpp"), "-o", str(build / "host_kernel_harness")]),
    ("py_compile", [sys.executable, "-m", "py_compile", str(FORK / py_rel)]),
]:
    r = subprocess.run(cmd, capture_output=True, text=True)
    check(label, r.returncode == 0, (r.stderr or r.stdout)[-400:])

# 7) numerical/negative CPU selftest runs the compiled kernel over boundary/negative fixtures
r = subprocess.run([str(build / "host_kernel_harness")], capture_output=True, text=True)
check("host_kernel_selftest_pass", r.returncode == 0 and "HOST_KERNEL_SELFTEST PASS" in r.stdout, r.stdout + r.stderr)
print(r.stdout.strip())

failed = [c for c in checks if not c[1]]
print(f"W2_ERROR_SCAN_SELFTEST verdict={'PASS' if not failed else 'FAIL'} checks={len(checks)} failed={len(failed)} NPU_RUN=NO")
sys.exit(0 if not failed else 1)