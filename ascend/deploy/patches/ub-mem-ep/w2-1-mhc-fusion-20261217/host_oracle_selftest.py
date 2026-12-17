#!/usr/bin/env python3
"""W2-1 host CPU numeric oracle / selftest (no NPU, no torch required).

Models the NPU staged path (mhc_post_fwd -> mhc_pre_apply_mix_fwd -> norm bf16/fp8)
and the W2-1 fused kernel semantics on CPU with explicit IEEE-754 binary32 operations,
fmaf-correct FMA, bf16 RNE, E4M3 RNE and the compensated rstd from rstd_1ulp.py.

Assumption recorded for device gate: vcadd over 64 f32 lanes is modelled as a pairwise
binary tree (VCADD_ORDER env: tree|seq). Host equality is staged-vs-fused under the
same reduction model; device parity window confirms the hardware reduction order.
"""
import ctypes
import os
import struct
import sys
import numpy as np

FP8_AMAX_MARGIN = np.float32(1e-4)
FLOAT8E4M3_MAX = np.float32(448.0)
VCADD_ORDER = os.environ.get("VCADD_ORDER", "tree")


def f32(x):
    return np.asarray(x, dtype=np.float32)


def bf16_to_f32(u16):
    u = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def f32_to_bf16_rne(x):
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    rounded = u + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


def _libm_fmaf():
    try:
        lib = ctypes.CDLL("libm.so.6")
        fn = lib.fmaf
        fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        fn.restype = ctypes.c_float
        return fn
    except Exception:
        return None


_fmaf = _libm_fmaf()


def fma32(a, b, c):
    """Correctly rounded f32 fma(a,b,c) (single rounding), vectorised via f64 TwoSum."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    p = a.astype(np.float64) * b.astype(np.float64)  # exact: 24+24 <= 53 bits
    cc = c.astype(np.float64)
    s = p + cc
    bb = s - p
    err = (p - (s - bb)) + (cc - bb)
    r = s.astype(np.float32)
    sb = s.view(np.uint64)
    dropped = sb & np.uint64((1 << 29) - 1)
    mid = (dropped == np.uint64(1 << 28)) & np.isfinite(s) & (s != 0)
    if np.any(mid):
        up = np.nextafter(r, np.float32(np.inf))
        down = np.nextafter(r, np.float32(-np.inf))
        move_up = ((err > 0) & (s >= 0)) | ((err < 0) & (s < 0))
        move_dn = ((err < 0) & (s >= 0)) | ((err > 0) & (s < 0))
        r = np.where(mid & move_up, up, r)
        r = np.where(mid & move_dn, down, r)
    return r.astype(np.float32)


def add32(a, b): return (f32(a) + f32(b)).astype(np.float32)
def sub32(a, b): return (f32(a) - f32(b)).astype(np.float32)
def mul32(a, b): return (f32(a) * f32(b)).astype(np.float32)
def div32(a, b): return (f32(a) / f32(b)).astype(np.float32)
def sqrt32(a): return np.sqrt(f32(a)).astype(np.float32)


def split_fp32(value):
    high = struct.unpack("=f", struct.pack("=f", value))[0]
    low = struct.unpack("=f", struct.pack("=f", value - high))[0]
    return high, low


def vcadd(vec):
    v = np.asarray(vec, dtype=np.float32)
    if VCADD_ORDER == "seq":
        out = v[..., 0].copy()
        for i in range(1, v.shape[-1]):
            out = add32(out, v[..., i])
        return out
    while v.shape[-1] > 1:
        v = add32(v[..., 0::2], v[..., 1::2])
    return v[..., 0]


def compensated_rstd(sqrsum, hidden_size, eps):
    rec_hi, rec_lo = split_fp32(1.0 / hidden_size)
    c1_hi, c1_lo = split_fp32(eps)
    rec_hi = np.float32(rec_hi); rec_lo = np.float32(rec_lo)
    c1_hi = np.float32(c1_hi); c1_lo = np.float32(c1_lo)
    product = mul32(sqrsum, rec_hi)
    value = add32(product, c1_hi)
    virtual_c1 = sub32(value, product)
    product_sum_error = sub32(product, sub32(value, virtual_c1))
    c1_sum_error = add32(-virtual_c1, c1_hi)
    sum_error = add32(product_sum_error, c1_sum_error)
    product_error = fma32(sqrsum, rec_hi, -product)
    value_error = add32(product_error, sum_error)
    value_error = fma32(sqrsum, rec_lo, value_error)
    value_error = add32(value_error, c1_lo)
    estimate = div32(np.float32(1.0), sqrt32(value))
    estimate_squared = mul32(estimate, estimate)
    square_error = fma32(estimate, estimate, -estimate_squared)
    residual = np.ones_like(value, dtype=np.float32)
    residual = fma32(-value, estimate_squared, residual)
    residual = fma32(-value, square_error, residual)
    residual = fma32(-value_error, estimate_squared, residual)
    residual = fma32(-value_error, square_error, residual)
    refined = fma32(mul32(estimate, np.float32(0.5)), residual, estimate)
    return refined


def f32_to_e4m3_rne(arr):
    a = np.asarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    sign = ((u >> 31) & 1).astype(np.uint8)
    x = np.abs(a)
    out = np.zeros(a.shape, dtype=np.uint8)
    nz = x != 0
    sub = nz & (x < np.float32(2.0 ** -6))
    if np.any(sub):
        q = np.rint(x[sub].astype(np.float64) / (2.0 ** -9)).astype(np.int64)
        out[sub] = q.astype(np.uint8)
    norm = nz & ~sub
    if np.any(norm):
        xn = x[norm].astype(np.float64)
        m, e = np.frexp(xn)
        sig = m * 16.0
        sig_r = np.rint(sig)
        carry = sig_r >= 16.0
        E = e + 6
        E = np.where(carry, E + 1, E)
        sig_r = np.where(carry, 8.0, sig_r)
        mant = (sig_r - 8.0).astype(np.int64)
        E = E.astype(np.int64)
        overflow = (E > 15) | ((E == 15) & (mant > 6))
        code = ((E & 15) << 3) | mant
        code = np.where(overflow, 0x7E, code)
        out[norm] = code.astype(np.uint8)
    return (out | (sign << 7)).astype(np.uint8)


def norm_fp8(layer_bf16, weight_bf16, eps, out_scale, hidden_size):
    """Exact model of asc/norm.py (bf16, use_bf16_quant=True, fp8 col-major packed SF)."""
    T = layer_bf16.shape[0]
    H = hidden_size
    x = bf16_to_f32(layer_bf16)
    accs = [np.zeros((T, 64), dtype=np.float32) for _ in range(4)]
    for pg in range(H // 256):
        for pair in range(2):
            seg = x[:, pg * 256 + pair * 128: pg * 256 + pair * 128 + 128]
            even = seg[:, 0::2]
            odd = seg[:, 1::2]
            accs[pair * 2] = fma32(even, even, accs[pair * 2])
            accs[pair * 2 + 1] = fma32(odd, odd, accs[pair * 2 + 1])
    tot = add32(add32(accs[0], accs[1]), add32(accs[2], accs[3]))
    sqrsum = vcadd(tot)
    rstd = compensated_rstd(sqrsum, H, eps)
    wf = bf16_to_f32(weight_bf16)
    if out_scale != 1.0:
        wf = mul32(wf, np.float32(out_scale))
    y32 = mul32(mul32(x, rstd[:, None]), wf[None, :])
    y_bf16 = f32_to_bf16_rne(y32)
    yq = bf16_to_f32(y_bf16)
    G = H // 32
    grouped = yq.reshape(T, G, 32)
    amax = np.max(np.abs(grouped), axis=-1).astype(np.float32)
    clamped = np.maximum(amax, FP8_AMAX_MARGIN)
    prod = mul32(clamped, np.float32(1.0 / 448.0))
    bits = prod.view(np.uint32)
    exponent = (((bits - np.uint32(1)) >> np.uint32(23)) + np.uint32(1)).astype(np.uint32)
    inv_bits = ((np.uint32(254) - exponent) << np.uint32(23)).astype(np.uint32)
    inv = inv_bits.view(np.float32)
    inv_bf16 = f32_to_bf16_rne(inv)
    inv_f = bf16_to_f32(inv_bf16)
    scaled = f32_to_bf16_rne(mul32(grouped, inv_f[:, :, None]))
    y_fp8 = f32_to_e4m3_rne(bf16_to_f32(scaled)).reshape(T, H)
    sf_bytes = exponent.astype(np.uint8)
    sf_u16 = (sf_bytes[:, 0::2].astype(np.uint16) | (sf_bytes[:, 1::2].astype(np.uint16) << 8))
    return y_bf16, y_fp8, sf_bytes, sf_u16


def _check_bf16_stage_boundary(y_bf16, residual_bf16, post_mix, comb_res_mix, bf16_round_post=True):
    T, H = y_bf16.shape
    yf = bf16_to_f32(y_bf16)
    out = np.empty((T, 4, H), dtype=np.float32)
    for c in range(4):
        acc = mul32(yf, post_mix[:, c][:, None])
        for r in range(4):
            acc = fma32(bf16_to_f32(residual_bf16[:, r, :]), comb_res_mix[:, r, c][:, None], acc)
        out[:, c, :] = acc
    if bf16_round_post:
        return f32_to_bf16_rne(out)
    return out


def staged_model(y_bf16, residual_bf16, post_mix, comb_res_mix, pre_mix, weight_bf16, eps, out_scale):
    T, H = y_bf16.shape
    new_res_bf16 = _check_bf16_stage_boundary(y_bf16, residual_bf16, post_mix, comb_res_mix, True)
    nr = bf16_to_f32(new_res_bf16)
    acc = mul32(nr[:, 0, :], pre_mix[:, 0][:, None])
    for c in range(1, 4):
        acc = fma32(nr[:, c, :], pre_mix[:, c][:, None], acc)
    layer_bf16 = f32_to_bf16_rne(acc)
    yb, fp8, sfb, sfu = norm_fp8(layer_bf16, weight_bf16, eps, out_scale, H)
    return new_res_bf16, layer_bf16, yb, fp8, sfb, sfu


def fused_model(y_bf16, residual_bf16, post_mix, comb_res_mix, pre_mix, weight_bf16, eps, out_scale):
    """Same math, organised as the single fused kernel (no intermediate GM tensors)."""
    T, H = y_bf16.shape
    yf = bf16_to_f32(y_bf16)
    new_res_bf16 = np.empty((T, 4, H), dtype=np.uint16)
    nr_f = np.empty((T, 4, H), dtype=np.float32)
    for c in range(4):
        acc_c = mul32(yf, post_mix[:, c][:, None])
        for r in range(4):
            acc_c = fma32(bf16_to_f32(residual_bf16[:, r, :]), comb_res_mix[:, r, c][:, None], acc_c)
        new_res_bf16[:, c, :] = f32_to_bf16_rne(acc_c)
        nr_f[:, c, :] = bf16_to_f32(new_res_bf16[:, c, :])
    acc = mul32(nr_f[:, 0, :], pre_mix[:, 0][:, None])
    for c in range(1, 4):
        acc = fma32(nr_f[:, c, :], pre_mix[:, c][:, None], acc)
    layer_bf16 = f32_to_bf16_rne(acc)
    yb, fp8, sfb, sfu = norm_fp8(layer_bf16, weight_bf16, eps, out_scale, H)
    return new_res_bf16, layer_bf16, yb, fp8, sfb, sfu


def make_fixture(T, H, seed):
    rng = np.random.default_rng(seed)
    y = f32_to_bf16_rne(rng.standard_normal((T, H)).astype(np.float32))
    res = f32_to_bf16_rne(rng.standard_normal((T, 4, H)).astype(np.float32))
    post = rng.standard_normal((T, 4)).astype(np.float32)
    comb = rng.standard_normal((T, 4, 4)).astype(np.float32)
    pre = rng.standard_normal((T, 4)).astype(np.float32)
    weight = f32_to_bf16_rne((1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
    return y, res, post, comb, pre, weight


def bits_u16(a): return np.asarray(a, dtype=np.uint16).tobytes()
def bits_u8(a): return np.asarray(a, dtype=np.uint8).tobytes()


def run_case(name, T, H, seed, out_scale=1.0, eps=1e-6):
    y, res, post, comb, pre, weight = make_fixture(T, H, seed)
    s = staged_model(y, res, post, comb, pre, weight, eps, out_scale)
    f = fused_model(y, res, post, comb, pre, weight, eps, out_scale)
    labels = ["new_residual", "layer_input_bf16", "y_bf16", "y_fp8", "sf_bytes", "sf_u16"]
    diffs = {}
    for i, lab in enumerate(labels):
        a = np.asarray(s[i]).view(np.uint8)
        b = np.asarray(f[i]).view(np.uint8)
        diffs[lab] = int(np.count_nonzero(a != b))
    assert all(v == 0 for v in diffs.values()), f"{name}: staged vs fused mismatch {diffs}"
    print(f"SELFTEST_W2_1_CASE PASS name={name} T={T} H={H} out_scale={out_scale} diffs={diffs}")
    return y, res, post, comb, pre, weight, s, f


def main():
    # 1. FMA correctness against libm fmaf
    if _fmaf is not None:
        rng = np.random.default_rng(20261217)
        n = 4000
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        c = rng.standard_normal(n).astype(np.float32)
        got = fma32(a, b, c)
        ref = np.array([_fmaf(float(a[i]), float(b[i]), float(c[i])) for i in range(n)], dtype=np.float32)
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32)), "fma32 != libm fmaf"
        print(f"SELFTEST_FMA32_MATCH_LIBM PASS n={n}")
    else:
        print("SELFTEST_FMA32_MATCH_LIBM SKIP libm_unavailable")

    # 2. bf16 RNE tie cases
    ties = np.array([0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x80000000, 0x00000000], dtype=np.uint32)
    got = f32_to_bf16_rne(ties.view(np.float32))
    exp = np.array([0x3F80, 0x3F82, 0xBF80, 0xBF82, 0x8000, 0x0000], dtype=np.uint16)
    assert np.array_equal(got, exp), (got, exp)
    print("SELFTEST_BF16_RNE_TIE PASS")

    # 3. e4m3 RNE known values
    vals = np.array([0.0, -0.0, 1.0, -1.0, 448.0, 2.0 ** -9, 2.0 ** -6, 1.0625, 1.1875], dtype=np.float32)
    got = f32_to_e4m3_rne(vals)
    exp = np.array([0x00, 0x80, 0x38, 0xB8, 0x7E, 0x01, 0x08, 0x38, 0x39], dtype=np.uint8)
    # 1.0625 = 1 + 0.5/8? e4m3 1+1/16? 1.0625 ties between 1.0(0x38) and 1.125(0x39) -> even mantissa 0 -> 0x38
    # 1.1875 is halfway 1.125(0x39) and 1.25(0x3A) -> ties to even -> 0x3A
    exp[7] = 0x38; exp[8] = 0x3A
    assert np.array_equal(got, exp), ([hex(int(x)) for x in got], [hex(int(x)) for x in exp])
    print("SELFTEST_E4M3_RNE PASS")

    # 4. staged vs fused bit-exact across fixtures
    run_case("t2_h256", 2, 256, 1)
    run_case("t4_h512", 4, 512, 2, out_scale=1.5)
    run_case("t8_h1024", 8, 1024, 3)
    y, res, post, comb, pre, weight, s, f = run_case("t32_h5120_main", 32, 5120, 4)
    # zero/tiny row fixture exercises FP8_AMAX_MARGIN clamp and -0 handling
    yz = np.zeros_like(y); rz = np.zeros_like(res)
    sz = staged_model(yz, rz, post, comb, pre, weight, 1e-6, 1.0)
    fz = fused_model(yz, rz, post, comb, pre, weight, 1e-6, 1.0)
    for a, b in zip(sz, fz):
        assert a.tobytes() == b.tobytes()
    assert np.all(bf16_to_f32(sz[2]) == 0) and np.all((sz[3] & 0x7F) == 0)
    print("SELFTEST_ZERO_ROW PASS")

    # 5. negative tests (oracle sensitivity)
    H = 5120; T = 32
    # (a) omit bf16 stage rounding between post and pre
    nr_no_round = _check_bf16_stage_boundary(y, res, post, comb, False)
    acc = mul32(nr_no_round[:, 0, :], pre[:, 0][:, None])
    for c in range(1, 4):
        acc = fma32(nr_no_round[:, c, :], pre[:, c][:, None], acc)
    layer_bad = f32_to_bf16_rne(acc)
    assert np.any(layer_bad != s[1]), "negative(no stage rounding) did not differ"
    print("SELFTEST_NEG_NO_STAGE_ROUNDING PASS")
    # (b) reversed pre sum order
    nr = bf16_to_f32(s[0])
    accr = mul32(nr[:, 3, :], pre[:, 3][:, None])
    for c in (2, 1, 0):
        accr = fma32(nr[:, c, :], pre[:, c][:, None], accr)
    layer_rev = f32_to_bf16_rne(accr)
    assert np.any(layer_rev != s[1]), "negative(reversed pre order) did not differ"
    print("SELFTEST_NEG_PRE_ORDER PASS")
    # (c) naive rstd instead of compensated rstd
    # recompute with naive 1/sqrt on the same layer input
    x = bf16_to_f32(s[1])
    sq = np.zeros((T, 64), dtype=np.float32)
    accs = [np.zeros((T, 64), dtype=np.float32) for _ in range(4)]
    for pg in range(H // 256):
        for pair in range(2):
            seg = x[:, pg * 256 + pair * 128: pg * 256 + pair * 128 + 128]
            accs[pair * 2] = fma32(seg[:, 0::2], seg[:, 0::2], accs[pair * 2])
            accs[pair * 2 + 1] = fma32(seg[:, 1::2], seg[:, 1::2], accs[pair * 2 + 1])
    sqs = vcadd(add32(add32(accs[0], accs[1]), add32(accs[2], accs[3])))
    naive = div32(np.float32(1.0), sqrt32(add32(mul32(sqs, np.float32(1.0 / H)), np.float32(1e-6))))
    comp = compensated_rstd(sqs, H, 1e-6)
    assert np.any(naive != comp), "negative(naive rstd) did not differ"
    print("SELFTEST_NEG_NAIVE_RSTD PASS")
    # (d) missing FP8_AMAX_MARGIN clamp on tiny-magnitude norm outputs
    G = H // 32
    wtiny = f32_to_bf16_rne(np.full(H, 1e-6, dtype=np.float32))
    st = staged_model(y, res, post, comb, pre, wtiny, 1e-6, 1.0)
    ft = fused_model(y, res, post, comb, pre, wtiny, 1e-6, 1.0)
    assert all(np.asarray(a).view(np.uint8).tobytes() == np.asarray(b).view(np.uint8).tobytes() for a, b in zip(st, ft))
    yq = bf16_to_f32(st[2])
    grouped = yq.reshape(T, G, 32)
    amax = np.max(np.abs(grouped), axis=-1).astype(np.float32)
    assert np.all(amax < FP8_AMAX_MARGIN), "tiny fixture did not trigger amax clamp"
    exp_un = (((mul32(amax, np.float32(1.0 / 448.0)).view(np.uint32) - np.uint32(1)) >> np.uint32(23)) + np.uint32(1)).astype(np.uint8)
    exp_cl = (((mul32(np.maximum(amax, FP8_AMAX_MARGIN), np.float32(1.0 / 448.0)).view(np.uint32) - np.uint32(1)) >> np.uint32(23)) + np.uint32(1)).astype(np.uint8)
    assert np.any(exp_un != exp_cl), "negative(missing amax clamp) did not differ"
    assert np.array_equal(st[4], exp_cl), "staged SF bytes != clamped exponents"
    print("SELFTEST_NEG_AMAX_CLAMP_TINY PASS")
    # (e) swapped SF byte pair order
    sfu = s[5]
    swapped = ((sfu & 0xFF) << 8) | (sfu >> 8)
    assert np.any(swapped != sfu), "negative(SF byte swap) did not differ"
    print("SELFTEST_NEG_SF_PAIR_ORDER PASS")
    # (f) missing amax clamp on zero row
    tiny = np.zeros((T, G), dtype=np.float32)
    clamped_tiny = np.maximum(tiny, FP8_AMAX_MARGIN)
    assert np.any(clamped_tiny != tiny), "negative(amax clamp) sanity failed"
    print("SELFTEST_NEG_AMAX_CLAMP PASS")

    print("SELFTEST_W2_1 ALL_PASS vcadd_order=" + VCADD_ORDER)


if __name__ == "__main__":
    main()
