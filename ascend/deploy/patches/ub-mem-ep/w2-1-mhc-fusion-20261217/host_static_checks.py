#!/usr/bin/env python3
"""Host syntax / static checks for W2-1 MHC fusion candidate (no NPU, no imports of runtime)."""
import os, py_compile, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HC = ROOT / "src/deepinfer/model_executor/models/v4_modules/hc.py"
KER = ROOT / "src/deepinfer/model_executor/layers/tilelang_ops/asc/mhc_post_pre_norm.py"
PATCH = ROOT / "PATCH"

def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("STATIC_CHECK PASS " + msg)

def main():
    # 1. syntax compile without leaving pycache in src
    for p in (HC, KER):
        py_compile.compile(str(p), cfile=str(ROOT / "tmp" / (p.name + ".pyc")), doraise=True)
        print("STATIC_CHECK PASS py_compile " + p.name)

    patch_text = PATCH.read_text()
    headers = re.findall(r"^(?:---|\+\+\+) (.*)$", patch_text, re.M)
    touched = sorted({h.split("\t")[0] for h in headers if h != "/dev/null"})
    expect_touched = sorted(["a/" + str(HC.relative_to(ROOT / "src")),
                             "b/" + str(HC.relative_to(ROOT / "src")),
                             "b/" + str(KER.relative_to(ROOT / "src"))])
    check(touched == expect_touched,
          "patch scope = hc.py + new mhc_post_pre_norm.py only: " + repr(touched))
    check("diff --git" not in patch_text and "deleted file" not in patch_text, "patch has no deletions")

    # 2. clean patch apply on baseline copy
    work = ROOT / "tmp" / "apply_check"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(ROOT / "work" / "base", work)
    (work / "deepinfer/model_executor/layers/tilelang_ops/asc").mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["patch", "-p1", "-d", str(work), "-i", str(PATCH)], capture_output=True, text=True)
    check(r.returncode == 0, "patch -p1 apply cleanly: " + r.stdout.strip().replace("\n", "; "))
    for rel in ("deepinfer/model_executor/models/v4_modules/hc.py",
                "deepinfer/model_executor/layers/tilelang_ops/asc/mhc_post_pre_norm.py"):
        a = (ROOT / "src" / rel).read_bytes()
        b = (work / rel).read_bytes()
        check(a == b, "patched file byte-identical to candidate: " + rel)

    hc = HC.read_text()
    ker = KER.read_text()
    # 3. fusion path + fallback tokens
    for tok in ["_NPU_FUSE_MHC = os.environ.get(\"DEEPINFER_NPU_FUSE_MHC\", \"1\")",
                "self.use_npu_mhc_fused = PLATFORM.is_npu and self.hc_shifted and self.hc_mult == 4",
                "self._npu_mhc_fused_guard(hc_modules, prev_layer_out, prev_lazy_data)",
                "return self._npu_fused_post_pre(prev_layer_out, prev_lazy_data, hc_modules)",
                "hc_post_intervention is None", "not cast_kwargs", "num_tokens > 1",
                "ln.use_fp8", "get_fp8_casting_granularity() == 32",
                "PLATFORM.fp8_sf_type == torch.int16", "hidden % 256 == 0", "hidden <= 5120",
                "sf_storage.mT", "if prev_lazy_data is None:",
                "next_residual = self.hc_post(prev_layer_out, prev_lazy_data)"]:
        check(tok in hc, "hc.py token: " + tok)
    check(hc.count("def _npu_fused_post_pre") == 1, "single fused method definition")
    check("use_mega_mhc = (\n            PLATFORM.is_gpu" in hc, "GPU mega_mhc path preserved")

    # 4. kernel structure tokens / no host sync / static grid
    for tok in ["@tilelang.jit", "with T.Kernel(num_vec_cores) as core_id:",
                "T.Persistent([num_tokens], num_vec_cores, core_id, group_size=1)",
                "rstd_impl = make_rstd_impl(hidden_size, rms_eps)", "S.vmula(out[c], rs[r], cm[r * 4 + c], mask)",
                "S.vcadd(", "FP8_AMAX_MARGIN", "FLOAT8E4M3_MAX", "PK4_B32", "E2B_B16",
                "DINTLV_B16", "sf_u16_ub", "T.float8_e4m3fn", "sf: T.Tensor[(num_pairs, num_tokens), T.uint16]"]:
        check(tok in ker, "kernel token: " + tok)
    for bad in ["torch.cuda", ".item()", "synchronize(", "time.sleep", "readback", "host_sync"]:
        check(bad not in ker, "kernel lacks host-sync token: " + bad)
    check(ker.count("S.mem_bar") >= 4, "kernel has UB write->read barriers")

    # 5. UB budget (H=5120, single version)
    H = 5120
    num_groups = H // 32
    sf_stride = ((num_groups + 63) // 64) * 64
    ub = {
        "res_ub": 4 * H * 2, "x_ub": H * 2, "new_res_ub": 4 * H * 2, "layer_ub": H * 2,
        "y_bf16_ub": H * 2, "y_fp8_ub": H * 1, "weight_bf16_ub": H * 2, "weight_ub": H * 4,
        "mix_ub": 32 * 4, "row_sqrsum_ub": 64 * 4, "amax_ub": sf_stride * 4,
        "inv_sf_ub": sf_stride * 2, "sf_bytes_ub": sf_stride * 1,
    }
    total = sum(ub.values())
    print("STATIC_UB_BUDGET bytes=%d KiB=%.1f limit=253952" % (total, total / 1024.0))
    check(total == 150208, "UB budget matches design constant 150208")
    check(total <= 248 * 1024, "UB budget <= 248 KiB")
    check("150208" in ker and "146.7" in ker, "kernel docstring records UB budget")

    # 6. guard matrix completeness (documented cases -> staged path)
    guard_tokens = {
        "T=1/num_tokens<=1": "num_tokens > 1",
        "engram intervention": "hc_post_intervention is None",
        "first layer prev_lazy_data is None": "if prev_lazy_data is None:",
        "non-shifted mHC": "self.hc_shifted",
        "cast_kwargs (mega_moe/extra_sf)": "not cast_kwargs",
        "fp8 disabled": "ln.use_fp8",
        "granularity != 32": "get_fp8_casting_granularity() == 32",
        "sf dtype != int16": "PLATFORM.fp8_sf_type == torch.int16",
        "H not multiple of 256 / > 5120": "hidden % 256 == 0",
        "last layer/HCHead/nextn": "self._npu_mhc_fused_guard(hc_modules, prev_layer_out, prev_lazy_data)",
    }
    for label, tok in guard_tokens.items():
        check(tok in hc, "guard covers " + label)

    # 7. host oracle selftest
    r = subprocess.run([sys.executable, str(ROOT / "host_oracle_selftest.py")], capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr)
    check(r.returncode == 0 and "SELFTEST_W2_1 ALL_PASS" in r.stdout, "host oracle selftest ALL_PASS")
    print("STATIC_CHECKS ALL_PASS")

if __name__ == "__main__":
    main()
