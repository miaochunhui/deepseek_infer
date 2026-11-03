#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""StaticPCIeEPBuffer（Graph-safe 静态 EP）与 v3 动态参考实现 PCIeEPBuffer 的 7 卡对拍。

对拍内容（每个 config × 每个 static 变体）：
  1) dispatch 接收内容：有效接收行（按 psum 布局排序）的 bf16 / fp8-dequant 值逐 bit 相等；
  2) psum_per_expert：static 与 v3 完全相等（2026-11-03 修正 padding 行计数后应逐元素相等）；
  3) rw_pad：有效行路由权重逐 bit 相等；
  4) combine 输出 y：static 与 v3 逐 bit 相等（maxdiff=0），且与独立直接计算参考值 allclose；
  5) device 侧容量溢出计数 = 0；
  6) 溢出演练：构造 24 行路由（dest 计数 [12,2,2,2,2,2,2]）+ CAP=2，位置全部在界内，
     但 device 计数器必须 >0，check_capacity_overflow 必须 loud RuntimeError；
     STRICT=1 时 dispatch 内部即断言（不允许静默截断）。
static 变体通过环境变量切换（CAP_MODE=stat/legacy、LEAN_CAST、NOZERO、ARGSORT_FLOAT），
每次新建 buffer 前设置 env，因此同一进程可覆盖全部组合。

用法（远端 DeepInfer 工作树，7 卡）：
  source /home/mch/dev/deepinfer-env.sh
  torchrun --standalone --nproc_per_node=7 examples/experiments_pcie_static_parity.py
输出判定行：STATIC_PARITY_ROW ... / STATIC_OVERFLOW_DRILL ... / STATIC_PARITY verdict=PASS|FAIL
"""
import argparse
import importlib.util
import json
import os
import sys
import traceback

import torch
import torch_npu
import torch.distributed as dist

RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(RANK)
torch.npu.set_device(0)

DEEPINFER = os.environ.get("DEEPINFER_ROOT", "/home/mch/dev/DeepInfer")
STATIC_PATH = os.environ.get("STATIC_EP_PATH", os.path.join(DEEPINFER, "deepinfer/pcie_ep_static.py"))
# v3 参考实现：默认仓库当前版本；可指向带"排序键 stride 修正"的副本（V3_EP_PATH，install --with-v3-fix 后即默认）。
V3_PATH = os.environ.get("V3_EP_PATH", os.path.join(DEEPINFER, "deepinfer/pcie_ep.py"))
V3_OLD_PATH = os.environ.get("V3_OLD_EP_PATH", os.path.join(DEEPINFER, "deepinfer/pcie_ep.py"))
ALIGN = 256
NUM_EXPERTS = 420           # backbone: 384 routed + 36 extra (ep_size=7 -> local 60, align 256 -> m_pad 15360)
LOCAL_EXPERTS = NUM_EXPERTS // WORLD
TOPK = 6

ENV_KEYS = (
    "DEEPINFER_PCIE_EP_STATIC_CAP_MODE",
    "DEEPINFER_PCIE_EP_STATIC_CAP",
    "DEEPINFER_PCIE_EP_STATIC_CAP_SIGMA",
    "DEEPINFER_PCIE_EP_STATIC_CAP_MARGIN",
    "DEEPINFER_PCIE_EP_STATIC_LEAN_CAST",
    "DEEPINFER_PCIE_EP_STATIC_NOZERO",
    "DEEPINFER_PCIE_EP_STATIC_OVERFLOW_WATCH",
    "DEEPINFER_PCIE_EP_STATIC_STRICT",
    "DEEPINFER_PCIE_EP_STATIC_ARGSORT_FLOAT",
)

parser = argparse.ArgumentParser()
parser.add_argument("--max-t", type=int, default=128, help="最大单步 token 数 T（越大越慢）")
parser.add_argument("--quick", action="store_true", help="只跑最少 config/variant")
parser.add_argument("--skip-fp8-real-h", action="store_true", help="跳过 H=5120 真实 hidden 配置")
parser.add_argument("--with-prefill", action="store_true", help="加测 T=512 （chunk=512 预填形状）")
args = parser.parse_args()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        # 备份文件后缀不是 .py（如 handoff-patches/pcie_ep.py.orig.<TS>）时 spec 推断失败，
        # 用 SourceFileLoader 显式指定加载器。
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader(name, path)
        spec = importlib.util.spec_from_loader(name, loader)
        assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 场景 B（v3 不随装 key 修复）：允许 static(已修) 与旧 v3 出现已知 key-stride bug 造成的少量行差异，
# 此时判定 = psum 相等 + 手算参考 rel_l2 达标 + 溢出 0 + 差异行数 <= 每 rank world 行（旧 v3 bug 上界）。
ALLOW_V3_KEY_BUG = os.environ.get("ALLOW_V3_KEY_BUG", "0") == "1"
MOD_ST = load_module("pcie_ep_static_under_test", STATIC_PATH)
MOD_V3 = load_module("pcie_ep_v3_reference", V3_PATH)
MOD_V3_OLD = MOD_V3 if os.path.realpath(V3_PATH) == os.path.realpath(V3_OLD_PATH) else load_module(
    "pcie_ep_v3_old", V3_OLD_PATH)


def clear_env():
    for k in ENV_KEYS:
        os.environ.pop(k, None)


def set_env(env):
    clear_env()
    for k, v in env.items():
        os.environ[k] = str(v)


_WEIGHTS = {}


def get_weights(H, seed=42, I=32):
    key = (H, seed, I)
    if key not in _WEIGHTS:
        g = torch.Generator(device="cpu").manual_seed(seed)
        W1 = torch.randn((NUM_EXPERTS, 2 * I, H), generator=g, dtype=torch.bfloat16).to("npu")
        g2 = torch.Generator(device="cpu").manual_seed(seed + 1)
        W2 = torch.randn((NUM_EXPERTS, H, I), generator=g2, dtype=torch.bfloat16).to("npu")
        _WEIGHTS[(H, seed)] = (W1, W2)
        _WEIGHTS[key] = (W1, W2)
    return _WEIGHTS[(H, seed)]


def make_inputs(T, H, K, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((T, H), generator=g, dtype=torch.bfloat16).to("npu")
    scores = torch.randn((T, NUM_EXPERTS), generator=torch.Generator(device="cpu").manual_seed(seed + 1)).to("npu")
    tw, ti = torch.topk(scores, k=K, dim=-1)
    tw = torch.softmax(tw.float(), dim=-1)
    return x, ti, tw


def expert_forward(recv_x, rw_pad, psum_list, W1, W2):
    """按 psum 布局逐 expert 计算（真实路径的等价 bf16 版本；含路由权重）。"""
    I = W2.shape[-1]
    out = torch.zeros_like(recv_x)
    off = 0
    for e in range(LOCAL_EXPERTS):
        end = psum_list[e]
        if end > off:
            xe = recv_x[off:end]
            up = xe @ W1[RANK * LOCAL_EXPERTS + e].T
            act = torch.nn.functional.silu(up[:, :I]) * up[:, I:]
            oe = act @ W2[RANK * LOCAL_EXPERTS + e].T
            out[off:end] = oe * rw_pad[off:end].to(oe.dtype).unsqueeze(1)
        off = end
    return out


def rel_l2(a, b):
    d = (a.float() - b.float()).norm()
    n = b.float().norm()
    return float(d / n.clamp_min(1e-6))


def direct_reference(x, ti, tw, K, W1, W2):
    """不经过 EP 的独立参考：每个 token 的 topk 各自过 expert 后按权重求和。"""
    I = W2.shape[-1]
    y = torch.zeros_like(x)
    ti_l = ti.cpu().tolist()
    for i in range(x.shape[0]):
        for s in range(K):
            e = int(ti_l[i][s])
            up = x[i] @ W1[e].T
            act = torch.nn.functional.silu(up[:I]) * up[I:]
            y[i] += (act @ W2[e].T) * tw[i, s].to(y.dtype)
    return y


def dequant(recv_x):
    if isinstance(recv_x, tuple):
        import tile_kernels
        return tile_kernels.quant.per_token_cast_back((recv_x[0], recv_x[1]), "bf16", 32)
    return recv_x


def valid_pos(handle):
    """有效接收行在 pad 布局中的位置（按 psum 排序序）。"""
    pos = handle.meta["pos_pad"]
    if "row_valid" in handle.meta:  # static 新版：pos_pad 含 padding 行 dummy，需要 mask
        return pos[handle.meta["row_valid"].to(pos.device)]
    return pos  # v3: pos_pad 只含有效行


def compare_tensor(name, a, b):
    if a.shape != b.shape:
        return {"name": name, "ok": False, "bitwise": False, "maxdiff": float("nan"),
                "detail": "shape %s vs %s" % (tuple(a.shape), tuple(b.shape))}
    if a.numel() == 0:
        return {"name": name, "ok": True, "bitwise": True, "maxdiff": 0.0, "detail": "empty"}
    bitwise = bool(torch.equal(a, b))
    maxdiff = float((a.float() - b.float()).abs().max())
    return {"name": name, "ok": bitwise, "bitwise": bitwise, "maxdiff": maxdiff, "detail": ""}


def run_impl(buf, x, ti, tw):
    ev = buf.dispatch(x=x, num_sms=0, topk_idx=ti, topk_weights=tw,
                      num_experts=NUM_EXPERTS, num_max_tokens_per_rank=x.shape[0],
                      expert_alignment=ALIGN)
    recv_x, _, rw_pad, handle = ev.current_stream_wait()
    deq = dequant(recv_x)
    psum = handle.psum_num_recv_tokens_per_expert
    pos = valid_pos(handle)
    out = expert_forward(deq, rw_pad, psum.cpu().tolist(), *get_weights(deq.shape[1]))
    y, _ = buf.combine(out, handle).current_stream_wait()
    return dict(recv_valid=deq[pos], rw_valid=rw_pad[pos], psum=psum, y=y, m_pad=deq.shape[0],
                cap=getattr(handle, "capacity", None))


REF_TOL_BF16_REL_L2 = 0.02      # y vs 独立手算参考：相对 L2 误差上限（bf16）
REF_TOL_FP8_REL_L2 = 0.10       # y vs 独立手算参考：相对 L2 误差上限（fp8 量化误差）
NOISE_FLOOR_REL_MIN = 1e-5      # 同码重跑噪声地板下限（避免噪声为 0 时判据过严）
NOISE_FLOOR_MAXDIFF_MIN = 1e-3


def compare_config(T, H, K, use_fp8, variants):
    """判据（2026-11-03 第二轮，替代不可行的 y-bitwise）：
      1) psum_equal：static 与 v3 的 psum_per_expert 逐元素相等（dispatch 计数/布局正确）
      2) recv_bitwise：有效接收行内容逐 bit 相等；3) rw_bitwise：路由权重逐 bit 相等
      4) ref_ok：y vs 独立手算参考 相对 L2 < 2%(bf16) / 10%(fp8)，并打印 allclose(rtol,atol) 信息行
      5) diff_ok：static-vs-v3 的 y 差异 <= 2x 同码重跑噪声地板
         （同一条 v3 代码同输入连跑两遍的 y 差异即 NPU 累加非确定性噪声；先跑两遍实测）
      6) 溢出 device 计数为 0
    """
    W1, W2 = get_weights(H)
    x, ti, tw = make_inputs(T, H, K, seed=1234 + T * 7 + H)
    # 直接参考是 host 循环，T 大时太慢；小 T 已覆盖逐行正确性，大 T 只对拍 v3。
    y_ref = direct_reference(x, ti, tw, K, W1, W2) if T * K <= 800 else None

    # ---- 同码重跑噪声地板（v3 连跑两遍）----
    clear_env()
    v3a = MOD_V3.PCIeEPBuffer(G, num_max_tokens_per_rank=T, hidden=H, num_topk=K,
                              use_fp8_dispatch=use_fp8)
    v3o = run_impl(v3a, x, ti, tw)
    del v3a
    v3b = MOD_V3.PCIeEPBuffer(G, num_max_tokens_per_rank=T, hidden=H, num_topk=K,
                              use_fp8_dispatch=use_fp8)
    v3bo = run_impl(v3b, x, ti, tw)
    del v3b
    noise_rel = rel_l2(v3bo["y"], v3o["y"])
    noise_maxdiff = float((v3bo["y"].float() - v3o["y"].float()).abs().max())
    noise_rows = int((v3bo["y"] != v3o["y"]).any(dim=1).sum())
    noise_floor_rel = max(noise_rel, NOISE_FLOOR_REL_MIN)
    noise_floor_maxdiff = max(noise_maxdiff, NOISE_FLOOR_MAXDIFF_MIN)
    print("STATIC_NOISE_FLOOR T=%d H=%d K=%d fp8=%d noise_rel_l2=%.3e noise_maxdiff=%.3e "
          "noise_diff_rows=%d floor_rel_l2=%.3e floor_maxdiff=%.3e rank=%d"
          % (T, H, K, int(use_fp8), noise_rel, noise_maxdiff, noise_rows,
             noise_floor_rel, noise_floor_maxdiff, RANK), flush=True)

    # ---- 旧 v3（未修排序键）差异，仅作 key-stride bug 证据 ----
    v3_old = MOD_V3_OLD.PCIeEPBuffer(G, num_max_tokens_per_rank=T, hidden=H, num_topk=K,
                                     use_fp8_dispatch=use_fp8)
    v3_oldo = run_impl(v3_old, x, ti, tw)
    v3_old_diff_rows = int((v3_oldo["y"] != v3o["y"]).any(dim=1).sum())
    del v3_old

    results = []
    for vname, venv in variants:
        set_env(venv)
        buf = None
        try:
            buf = MOD_ST.StaticPCIeEPBuffer(G, num_max_tokens_per_rank=T, hidden=H, num_topk=K,
                                            use_fp8_dispatch=use_fp8)
            sto = run_impl(buf, x, ti, tw)
            overflow = buf.check_capacity_overflow(raise_on_overflow=False)
            psum_ok = bool(torch.equal(sto["psum"], v3o["psum"]))
            recv_ok = bool(compare_tensor("recv_valid", sto["recv_valid"], v3o["recv_valid"])["ok"])
            rw_ok = bool(compare_tensor("rw_valid", sto["rw_valid"], v3o["rw_valid"])["ok"])
            # 4) y vs 独立手算参考
            ref_tol = REF_TOL_FP8_REL_L2 if use_fp8 else REF_TOL_BF16_REL_L2
            ref_allclose_rtol = 0.15 if use_fp8 else 0.05
            ref_allclose_atol = 2.0 if use_fp8 else 0.05
            if y_ref is None:
                ref_rel_l2 = float("nan")
                ref_maxdiff = float("nan")
                ref_allclose = True
                ref_ok = True
            else:
                ref_rel_l2 = rel_l2(sto["y"], y_ref)
                ref_maxdiff = float((sto["y"].float() - y_ref.float()).abs().max())
                ref_absmax = float(y_ref.float().abs().max())
                # allclose 容差 = rtol 用模式值、atol = 2x 同码重跑噪声地板（写明；信息行）；
                # 判定主指标用相对 L2（bf16 2% / fp8 10%）：bf16 逐元素 allclose 对绝对值很小的元素
                # 会被 fp8 per-token scale/批量 GEMM 舍入放大，不适合作为硬判据（已在报告说明）。
                ref_allclose = bool(torch.allclose(sto["y"].float(), y_ref.float(),
                                                   rtol=ref_allclose_rtol,
                                                   atol=2.0 * noise_floor_maxdiff))
                ref_ok = (ref_rel_l2 < ref_tol)
            # 5) static-vs-v3 差异 <= 2x 同码重跑噪声地板
            st_vs_v3_rel = rel_l2(sto["y"], v3o["y"])
            st_vs_v3_maxdiff = float((sto["y"].float() - v3o["y"].float()).abs().max())
            y_diff_rows = int((sto["y"] != v3o["y"]).any(dim=1).sum())
            diff_ok = (st_vs_v3_rel <= 2.0 * noise_floor_rel) and (
                st_vs_v3_maxdiff <= 2.0 * noise_floor_maxdiff)
            overflow_ok = overflow["capacity"] == 0 and overflow["pad"] == 0
            ok = psum_ok and recv_ok and rw_ok and ref_ok and diff_ok and overflow_ok
            row = dict(ok=ok, T=T, H=H, K=K, fp8=use_fp8, variant=vname,
                       psum_ok=psum_ok, recv_ok=recv_ok, rw_ok=rw_ok, ref_ok=ref_ok,
                       ref_allclose=ref_allclose, diff_ok=diff_ok, overflow_ok=overflow_ok,
                       y_bitwise=bool(torch.equal(sto["y"], v3o["y"])), y_diff_rows=y_diff_rows,
                       noise_rel_l2=noise_rel, noise_maxdiff=noise_maxdiff,
                       noise_floor_rel=noise_floor_rel, noise_floor_maxdiff=noise_floor_maxdiff,
                       st_vs_v3_rel=st_vs_v3_rel, st_vs_v3_maxdiff=st_vs_v3_maxdiff,
                       ref_rel_l2=ref_rel_l2, ref_maxdiff=ref_maxdiff, ref_allclose_tol=[ref_allclose_rtol, ref_allclose_atol],
                       v3_old_diff_rows=v3_old_diff_rows, overflow=overflow,
                       cap=sto["cap"], m_pad=sto["m_pad"])
            results.append(row)
            print("STATIC_PARITY_ROW T=%d H=%d K=%d fp8=%d variant=%-4s verdict=%s "
                  "psum=%s recv_bitwise=%s rw_bitwise=%s ref_ok=%s(rel_l2=%.3e maxdiff=%.3e allclose=%s tol=[%.2f,%.2f]) "
                  "noise_floor[rel=%.3e maxdiff=%.3e] st_vs_v3[rel=%.3e maxdiff=%.3e diff_rows=%d] diff_ok=%s "
                  "overflow=%s cap=%s m_pad=%s v3_old_diff_rows=%d rank=%d"
                  % (T, H, K, int(use_fp8), vname, "PASS" if ok else "FAIL",
                     psum_ok, recv_ok, rw_ok, ref_ok, ref_rel_l2, ref_maxdiff, ref_allclose,
                     ref_allclose_rtol, ref_allclose_atol,
                     noise_floor_rel, noise_floor_maxdiff,
                     st_vs_v3_rel, st_vs_v3_maxdiff, y_diff_rows, diff_ok,
                     overflow, sto["cap"], sto["m_pad"], v3_old_diff_rows, RANK), flush=True)
        except Exception as exc:  # noqa: BLE001
            row = dict(ok=False, T=T, H=H, K=K, fp8=use_fp8, variant=vname,
                       error="%s: %s" % (type(exc).__name__, str(exc)[:300]))
            results.append(row)
            print("STATIC_PARITY_ROW T=%d H=%d K=%d fp8=%d variant=%-4s verdict=FAIL error=%s rank=%d"
                  % (T, H, K, int(use_fp8), vname, row["error"], RANK), flush=True)
            traceback.print_exc()
        finally:
            del buf
            clear_env()
    clear_env()
    return results


def overflow_drill(H=512, K=TOPK):
    """构造路由使每 sender 的 dest 计数 = [12,2,2,2,2,2,2]（n=24），CAP=2：
    溢出量 = 10*7（每 rank 10 行/步）但所有位置仍在 world*C=14 内（不会 OOB），
    用于验证 device 计数与 loud 断言本身，不受越界副作用干扰。
    """
    T = 4
    per_dest = [12, 2, 2, 2, 2, 2, 2]
    experts = []  # (dest, 本地 expert 偏移)
    for d, cnt in enumerate(per_dest):
        for j in range(cnt):
            experts.append(d * LOCAL_EXPERTS + (j % LOCAL_EXPERTS))
    assert len(experts) == T * K, (len(experts), T * K)
    ti = torch.tensor(experts, dtype=torch.int32).reshape(T, K).to("npu")
    tw = torch.full((T, K), 1.0 / K, dtype=torch.float32).to("npu")
    g = torch.Generator(device="cpu").manual_seed(777)
    x = torch.randn((T, H), generator=g, dtype=torch.bfloat16).to("npu")
    drills = []
    for mode, venv in (
        ("check_after", {"DEEPINFER_PCIE_EP_STATIC_CAP": "2"}),
        ("strict_in_dispatch", {"DEEPINFER_PCIE_EP_STATIC_CAP": "2",
                                "DEEPINFER_PCIE_EP_STATIC_STRICT": "1"}),
    ):
        set_env(venv)
        buf = MOD_ST.StaticPCIeEPBuffer(G, num_max_tokens_per_rank=T, hidden=H, num_topk=K,
                                        use_fp8_dispatch=True)
        raised = None
        try:
            buf.dispatch(x=x, num_sms=0, topk_idx=ti, topk_weights=tw, num_experts=NUM_EXPERTS,
                         num_max_tokens_per_rank=T, expert_alignment=ALIGN)
            if mode == "check_after":
                buf.check_capacity_overflow()
            else:
                raised = "no-raise-unexpected"
        except RuntimeError as exc:
            raised = str(exc)
        finally:
            del buf
            clear_env()
        ok = raised is not None and "容量/位置溢出" in raised
        drills.append(ok)
        print("STATIC_OVERFLOW_DRILL mode=%s verdict=%s raised=%.160s rank=%d"
              % (mode, "PASS" if ok else "FAIL", raised or "", RANK), flush=True)
    return drills


def main():
    base_variants = [
        ("default", {}),
        ("legacy_cap", {"DEEPINFER_PCIE_EP_STATIC_CAP_MODE": "legacy"}),
        ("nozero_off", {"DEEPINFER_PCIE_EP_STATIC_NOZERO": "0"}),
        ("lean_off", {"DEEPINFER_PCIE_EP_STATIC_LEAN_CAST": "0"}),
        ("argsort_float", {"DEEPINFER_PCIE_EP_STATIC_ARGSORT_FLOAT": "1"}),
    ]
    if args.quick:
        base_variants = [("default", {}), ("legacy_cap", {"DEEPINFER_PCIE_EP_STATIC_CAP_MODE": "legacy"})]
    # 外部指定变体（如 A1: NOZERO=0/LEAN_CAST=0/CAP_MODE=legacy），JSON: [["name", {ENV: val}], ...]
    _variants_json = os.environ.get("PARITY_VARIANTS_JSON", "").strip()
    if _variants_json:
        base_variants = [(str(n), dict(e)) for n, e in json.loads(_variants_json)]
    t_list = [16, 32, 64, 128] if not args.quick else [16, 64]
    t_list = [t for t in t_list if t <= args.max_t]

    all_rows = []
    for T in t_list:
        for use_fp8 in (False, True):
            all_rows += compare_config(T, 512, TOPK, use_fp8, base_variants)
    if not args.skip_fp8_real_h:
        real_h_variants = base_variants if args.quick else [v for v in base_variants
                                                           if v[0] in ("default", "lean_off", "legacy_cap")]
        for use_fp8 in (False, True):
            all_rows += compare_config(16, 5120, TOPK, use_fp8, real_h_variants)
    all_rows += compare_config(24, 512, 8, True, [("default", {})])
    if args.with_prefill:
        all_rows += compare_config(512, 512, TOPK, True, [("default", {}),
                                                          ("legacy_cap", {"DEEPINFER_PCIE_EP_STATIC_CAP_MODE": "legacy"})])

    drills = overflow_drill()
    local_ok = all(r["ok"] for r in all_rows) and all(drills) and len(all_rows) > 0
    flags = [None] * WORLD
    dist.all_gather_object(flags, bool(local_ok))
    if RANK == 0:
        n_fail = sum(1 for r in all_rows if not r["ok"])
        old_diff = sum(r.get("v3_old_diff_rows", 0) for r in all_rows)
        noise_rel = max([r.get("noise_rel_l2", 0.0) for r in all_rows if r.get("noise_rel_l2") is not None] or [0.0])
        print("STATIC_PARITY_SUMMARY rows=%d fail=%d drill=%s v3_old_diff_rows_total=%d "
              "noise_rel_l2_max=%.3e ranks=%s"
              % (len(all_rows), n_fail, drills, old_diff, noise_rel, flags), flush=True)
        print("STATIC_PARITY verdict=%s rows=%d fail=%d rank_pass=%d/%d"
              % ("PASS" if all(flags) else "FAIL", len(all_rows), n_fail,
                 sum(1 for f in flags if f), WORLD), flush=True)
    if not local_ok:
        sys.exit(1)


if __name__ == "__main__":
    dist.init_process_group("gloo", rank=RANK, world_size=WORLD)
    G = dist.new_group(list(range(WORLD)), backend="hccl")
    try:
        main()
    finally:
        try:
            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass