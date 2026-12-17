"""W2-1: NPU fused mhc_post + mhc_pre_apply_mix + RMSNorm + FP8 cast (TileLang Ascend).

Token-persistent one-token-per-work-item kernel. Mirrors bit-exactly the staged
semantics of mhc_post_fwd -> mhc_pre_apply_mix_fwd -> norm (bf16/fp8 col-major SF):
  * post:   out[c] = fp32_rne(y*post[c] + sum_r res[r]*comb[r,c])  (vmul then r=0..3 vmula)
  * pre:    layer  = bf16_rne(sum_c new_res[c]*pre[c])              (c=0 vmul then c=1..3 vmula)
  * norm:   four-accumulator sqrsum + compensated rstd (rstd_1ulp) + (x*rstd)*w
  * fp8:    bf16-quant path (per-32 amax, FP8_AMAX_MARGIN, round_sf UE8M0, bf16 inverse
            multiply, e4m3 RNE) and packed column-major SF [packs, T] uint16.

UB budget (H=5120, single version): 150208 bytes = 146.7 KiB (< 248 KiB).
"""
import torch
import tilelang
from tile_kernels.config import get_num_vec_cores
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from ..common import FLOAT8E4M3_MAX, FP8_AMAX_MARGIN
from .rstd_1ulp import make_rstd_impl


@tilelang.jit
def mhc_post_pre_norm_tn_kernel(
    x,
    residual,
    post_mix,
    comb_res_mix,
    pre_mix,
    weight,
    new_residual,
    y_bf16,
    y_fp8,
    sf,
    hidden_size: int,
    rms_eps: float,
    out_scale: float,
    num_vec_cores: int,
):
    num_tokens = T.dynamic("num_tokens")
    num_groups = hidden_size // 32
    num_pairs = num_groups // 2
    sf_stride = ((num_groups + 63) // 64) * 64
    x: T.Tensor[(num_tokens, hidden_size), T.bfloat16]
    residual: T.Tensor[(num_tokens, 4, hidden_size), T.bfloat16]
    post_mix: T.Tensor[(num_tokens, 4), T.float32]
    comb_res_mix: T.Tensor[(num_tokens, 16), T.float32]
    pre_mix: T.Tensor[(num_tokens, 4), T.float32]
    weight: T.Tensor[(hidden_size,), T.bfloat16]
    new_residual: T.Tensor[(num_tokens, 4, hidden_size), T.bfloat16]
    y_bf16: T.Tensor[(num_tokens, hidden_size), T.bfloat16]
    y_fp8: T.Tensor[(num_tokens, hidden_size), T.float8_e4m3fn]
    sf: T.Tensor[(num_pairs, num_tokens), T.uint16]

    rstd_impl = make_rstd_impl(hidden_size, rms_eps)

    with T.Kernel(num_vec_cores) as core_id:
        res_ub = T.alloc_shared((4, hidden_size), T.bfloat16)
        x_ub = T.alloc_shared((hidden_size,), T.bfloat16)
        new_res_ub = T.alloc_shared((4, hidden_size), T.bfloat16)
        layer_ub = T.alloc_shared((hidden_size,), T.bfloat16)
        y_bf16_ub = T.alloc_shared((hidden_size,), T.bfloat16)
        y_fp8_ub = T.alloc_shared((hidden_size,), T.float8_e4m3fn)
        weight_bf16_ub = T.alloc_shared((hidden_size,), T.bfloat16)
        weight_ub = T.alloc_shared((hidden_size,), T.float32)
        mix_ub = T.alloc_shared((32,), T.float32)
        row_sqrsum_ub = T.alloc_shared((64,), T.float32)
        amax_ub = T.alloc_shared((sf_stride,), T.float32)
        inv_sf_ub = T.alloc_shared((sf_stride,), T.bfloat16)
        sf_bytes_ub = T.alloc_shared((sf_stride,), T.uint8)
        sf_u16_ub = T.Tensor((sf_stride // 2,), T.uint16, sf_bytes_ub.data)

        # Load weight once, widen bf16 -> f32 exactly, and fold out_scale
        # (same order as norm.py: weight_f32 * out_scale before the row multiply).
        T.copy(weight, weight_bf16_ub)
        with T.SimdVF():
            wvals = S.alloc_local((2,), T.float32)
            for pair in T.serial(hidden_size // 128):
                col = pair * 128
                packed = S.vld(weight_bf16_ub[col])
                wvals[0] = S.vcvt(packed, T.float32, part=0)
                wvals[1] = S.vcvt(packed, T.float32, part=1)
                if out_scale != 1.0:
                    wvals[0] = S.vmuls(wvals[0], T.float32(out_scale))
                    wvals[1] = S.vmuls(wvals[1], T.float32(out_scale))
                S.vsts(weight_ub[col], wvals[0])
                S.vsts(weight_ub[col + 64], wvals[1])

        for pid in T.Persistent([num_tokens], num_vec_cores, core_id, group_size=1):
            with T.SimtVF(threads=64):
                for i in T.Parallel(64):
                    if i < 4:
                        mix_ub[i] = post_mix[pid, i]
                    elif i < 20:
                        mix_ub[i] = comb_res_mix[pid, i - 4]
                    elif i < 24:
                        mix_ub[i] = pre_mix[pid, i - 20]
            T.copy(x[pid, 0], x_ub)
            T.copy(residual[pid, 0, 0], res_ub)

            # post + pre_apply_mix (bf16 rounding between stages preserved)
            with T.SimdVF():
                mask = S.pset(32)
                pm = S.alloc_local((4,), T.float32)
                cm = S.alloc_local((16,), T.float32)
                prm = S.alloc_local((4,), T.float32)
                for k in T.unroll(4, explicit=True):
                    pm[k] = S.vld(mix_ub[k], dist="BRC_B32")
                    prm[k] = S.vld(mix_ub[20 + k], dist="BRC_B32")
                for k in T.unroll(16, explicit=True):
                    cm[k] = S.vld(mix_ub[4 + k], dist="BRC_B32")
                xf = S.alloc_local((1,), T.float32)
                rs = S.alloc_local((4,), T.float32)
                out = S.alloc_local((4,), T.float32)
                nv = S.alloc_local((1,), T.float32)
                acc = S.alloc_local((1,), T.float32)
                for chunk in T.serial(hidden_size // 64):
                    col = chunk * 64
                    xf[0] = S.vcvt(S.vld(x_ub[col], dist="UNPK_B16"), T.float32)
                    for r in T.unroll(4, explicit=True):
                        rs[r] = S.vcvt(S.vld(res_ub[r, col], dist="UNPK_B16"), T.float32)
                    for c in T.unroll(4, explicit=True):
                        out[c] = S.vmul(xf[0], pm[c], mask)
                        for r in T.unroll(4, explicit=True):
                            S.vmula(out[c], rs[r], cm[r * 4 + c], mask)
                        S.vsts(new_res_ub[c, col], S.vcvt(out[c], T.bfloat16), dist="PK_B32")
                    S.mem_bar("VST_VLD")
                    for c in T.unroll(4, explicit=True):
                        nv[0] = S.vcvt(S.vld(new_res_ub[c, col], dist="UNPK_B16"), T.float32)
                        if c == 0:
                            acc[0] = S.vmul(nv[0], prm[0], mask)
                        else:
                            S.vmula(acc[0], nv[0], prm[c], mask)
                    S.vsts(layer_ub[col], S.vcvt(acc[0], T.bfloat16), dist="PK_B32")

            # RMSNorm square-sum: exact norm.py four-accumulator order
            with T.SimdVF():
                mask = S.pset(32)
                row_sums = S.alloc_local((4,), T.float32)
                vals = S.alloc_local((2,), T.float32)
                for a in T.unroll(4, explicit=True):
                    row_sums[a] = S.vdup(0.0, T.float32, mask)
                for pair_group in T.serial(hidden_size // 256):
                    for pair in T.unroll(2, explicit=True):
                        col = (pair_group * 2 + pair) * 128
                        packed = S.vld(layer_ub[col])
                        vals[0] = S.vcvt(packed, T.float32, part=0)
                        vals[1] = S.vcvt(packed, T.float32, part=1)
                        S.vmula(row_sums[pair * 2], vals[0], vals[0])
                        S.vmula(row_sums[pair * 2 + 1], vals[1], vals[1])
                sq = S.vcadd(S.vadd(S.vadd(row_sums[0], row_sums[1]), S.vadd(row_sums[2], row_sums[3])))
                S.vsts(row_sqrsum_ub[0], S.vdup(0.0, T.float32, mask))
                S.mem_bar("VST_VLD")
                S.vsts(row_sqrsum_ub[0], sq, dist="ONEPT_B32")

            # rstd + normalized bf16 output: (x * rstd) * weight_scaled
            with T.SimdVF():
                mask = S.pset(32)
                sqrsums = S.vld(row_sqrsum_ub[0])
                rstd_values = rstd_impl(sqrsums)
                rstd0 = S.vselr(rstd_values, S.vdup(T.int32(0), T.int32))
                wvals = S.alloc_local((2,), T.float32)
                vvals = S.alloc_local((2,), T.float32)
                for pair in T.serial(hidden_size // 128):
                    col = pair * 128
                    wvals[0] = S.vld(weight_ub[col])
                    wvals[1] = S.vld(weight_ub[col + 64])
                    packed = S.vld(layer_ub[col])
                    vvals[0] = S.vcvt(packed, T.float32, part=0)
                    vvals[1] = S.vcvt(packed, T.float32, part=1)
                    even = S.vmul(S.vmul(vvals[0], rstd0, mask), wvals[0], mask)
                    odd = S.vmul(S.vmul(vvals[1], rstd0, mask), wvals[1], mask)
                    even_bf = S.vcvt(even, T.bfloat16, part=0)
                    odd_bf = S.vcvt(odd, T.bfloat16, part=1)
                    merged = T.reinterpret(
                        S.vor(T.reinterpret(even_bf, "uint16x128"), T.reinterpret(odd_bf, "uint16x128")),
                        "bfloat16x128",
                    )
                    S.vsts(y_bf16_ub[col], merged, dist="NORM_B16")

            # FP8 quant (same bf16-quant path as asc/norm.py use_bf16_quant=True)
            with T.SimdVF():
                abs_mask = S.vdup(0x7FFF, T.uint16)
                zero = S.vdup(0.0, T.bfloat16)
                mask_vl8 = S.pset(32, "PAT_VL8")
                for tile in T.serial(hidden_size // 256):
                    col = tile * 256
                    value0, value1 = S.vld2(y_bf16_ub[col], dist="DINTLV_B16")
                    abs0 = S.vand(T.reinterpret(value0, "uint16x128"), abs_mask)
                    abs1 = S.vand(T.reinterpret(value1, "uint16x128"), abs_mask)
                    maximum = S.vcgmax(S.vmax(abs0, abs1))
                    dense, _ = S.vintlv(zero, T.reinterpret(maximum, "bfloat16x128"))
                    S.vsts(amax_ub[tile * 8], T.reinterpret(dense, "float32x64"), mask_vl8,
                           dist="NORM_B32", extent=8)
                S.mem_bar("VST_VLD")
                for sf_tile in T.serial(sf_stride // 64):
                    sf_col = sf_tile * 64
                    clamped = S.vmaxs(S.vld(amax_ub[sf_col]), T.float32(FP8_AMAX_MARGIN))
                    bits = T.reinterpret(S.vmuls(clamped, T.float32(1.0 / FLOAT8E4M3_MAX)), "uint32x64")
                    exponent = S.vadds(S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1)
                    inverse = T.reinterpret(S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23), "float32x64")
                    S.vsts(sf_bytes_ub[sf_col], T.reinterpret(exponent, "uint8x256"), dist="PK4_B32")
                    S.vsts(inv_sf_ub[sf_col], S.vcvt(inverse, T.bfloat16), dist="PK_B32")
                S.mem_bar("VST_VLD")
                for tile in T.serial(hidden_size // 256):
                    col = tile * 256
                    value0, value1 = S.vld2(y_bf16_ub[col], dist="DINTLV_B16")
                    inverse = S.vld(inv_sf_ub[tile * 8], dist="E2B_B16")
                    scaled0 = S.vmul(value0, inverse)
                    scaled1 = S.vmul(value1, inverse)
                    parts = S.alloc_local((4,), T.float8_e4m3fn)
                    parts[0] = S.vcvt(S.vcvt(scaled0, T.float32, part=0), T.float8_e4m3fn, part=0)
                    parts[2] = S.vcvt(S.vcvt(scaled0, T.float32, part=1), T.float8_e4m3fn, part=2)
                    parts[1] = S.vcvt(S.vcvt(scaled1, T.float32, part=0), T.float8_e4m3fn, part=1)
                    parts[3] = S.vcvt(S.vcvt(scaled1, T.float32, part=1), T.float8_e4m3fn, part=3)
                    merged02 = S.vor(T.reinterpret(parts[0], "uint8x256"), T.reinterpret(parts[2], "uint8x256"))
                    merged13 = S.vor(T.reinterpret(parts[1], "uint8x256"), T.reinterpret(parts[3], "uint8x256"))
                    S.vsts(y_fp8_ub[col], T.reinterpret(S.vor(merged02, merged13), "float8_e4m3fnx256"),
                           dist="NORM_B8")

            T.copy(new_res_ub, new_residual[pid, 0, 0])
            T.copy(y_bf16_ub, y_bf16[pid, 0])
            T.copy(y_fp8_ub, y_fp8[pid, 0])
            with T.SimtVF(threads=64):
                for p in T.Parallel(64):
                    if p < num_pairs:
                        sf[p, pid] = sf_u16_ub[p]
                    if p + 64 < num_pairs:
                        sf[p + 64, pid] = sf_u16_ub[p + 64]


def mhc_post_pre_norm_tn(
    x,
    residual,
    post_mix,
    comb_res_mix,
    pre_mix,
    weight,
    *,
    rms_eps,
    out_scale=1.0,
    new_residual=None,
    y_bf16=None,
    y_fp8=None,
    sf_storage=None,
    num_vec_cores=None,
):
    """Launch the fused NPU kernel. Returns (new_residual, y_bf16, y_fp8, sf_storage).

    sf_storage is [num_groups//2, T] int16 (column-major NPU packed UE8M0 layout);
    its .mT is the [T, num_groups//2] view returned by norm() on Ascend.
    """
    num_tokens, hidden = x.shape
    dev = x.device
    assert hidden % 256 == 0 and hidden <= 5120 and num_tokens > 0
    assert x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
    if new_residual is None:
        new_residual = torch.empty((num_tokens, 4, hidden), dtype=torch.bfloat16, device=dev)
    if y_bf16 is None:
        y_bf16 = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=dev)
    if y_fp8 is None:
        y_fp8 = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=dev)
    if sf_storage is None:
        sf_storage = torch.empty((hidden // 64, num_tokens), dtype=torch.int16, device=dev)
    if num_vec_cores is None:
        num_vec_cores = get_num_vec_cores()
    mhc_post_pre_norm_tn_kernel(
        x.contiguous(),
        residual.contiguous(),
        post_mix.contiguous(),
        comb_res_mix.contiguous(),
        pre_mix.contiguous(),
        weight.contiguous(),
        new_residual,
        y_bf16,
        y_fp8,
        sf_storage.view(torch.uint16),
        int(hidden),
        float(rms_eps),
        float(out_scale),
        int(num_vec_cores),
    )
    return new_residual, y_bf16, y_fp8, sf_storage
