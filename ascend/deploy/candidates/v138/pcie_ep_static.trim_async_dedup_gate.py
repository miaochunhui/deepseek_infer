#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph-safe（device-only、定长切分）EPBuffer 回退实现，用于 decode NPU graph 捕获。

与 pcie_ep.py（v3 动态版）的区别：所有 routing/padding/psum 计算都在设备上完成，
无 .item()/.cpu()/bool().any()/nonzero/bincount 等 host 同步或动态形状算子，
集合通信用**等长切分**（每 peer 固定 C 行），因此 forward 可被 NPU graph 捕获。

容量 C 的两种口径（2026-11-03 static-opt 优化，A/B 可用环境变量切换）：
  * legacy：C = n（n = t_tokens * topk），最坏情况假设“所有 topk 选择都去同一个 peer”；
    每步 all_to_all 要传 world*C 行，decode N=16 时 n=96、C=96，而实际每 peer 只收到
    ~n/world 行（均值 13.7），通信量与位置计算被放大。
  * stat（默认，统计安全容量）：每 peer 收到行数 ~ Binomial(n, 1/world)，
        C = min(n, ceil(n/world + SIGMA * sqrt(n * (1/world) * (1 - 1/world))) + MARGIN)
    且 C >= 1；默认 SIGMA=6、MARGIN=16（2026-11-03 第三轮收紧；原 8σ+32）。
    N=16 decode: C 74->51（a2a 行数 -31%）；溢出尾概率见 test_capacity_math.py（~1e-9 量级）。
    同一 C 统一用于 send buffer / 位置编码 / combine 回传 buffer。
    溢出失败模式保持 loud：
      1) device 侧计数器（2026-11-03 第三轮：由 8 kernel/层压缩为 accumulated-max，约 4 kernel/层：
         cap=max(cnt-C)、pad=max(psum[-1])，host 检查时对比 m_pad 上界）；
      2) 严格模式（DEEPINFER_PCIE_EP_STATIC_STRICT=1）在 eager 下每层 dispatch 后 host 断言；
      3) 溢出时位置会越界，下游 index_copy_/gemm 可能直接 RuntimeError，不会静默截断。
      DEEPINFER_PCIE_EP_STATIC_OVERFLOW_WATCH=0 可关闭（A/B 最好成绩用；验收默认开）。

排序键 stride 修正（2026-11-03）：旧 `lex*(world*t+1)+src*(t+1)+rtok` 的 stride 小于
(src,rtok) 偏移上界 world*(t+1)-2，world>2 时相邻 expert 组键区间重叠，偶发少量行被排到
错误 expert 块（用错权重，静默数值错；v3 pcie_ep.py 有同样问题）。新键
`(lex*world+src)*(t+1)+rtok` 是 lex 严格分组的键，无需额外 host 同步。

接收侧 padding 行的处理（2026-11-03 修正）：只有 rtok >= 0 的接收行参与 expert 计数
（旧实现把“从未写入的 padding 行”按 rexp=0 clamp 计入 local expert 0，导致 psum 被放大；
decode N=32/预填时 psum[-1] 可能超过 m_pad 上界）。padding 行的位置统一落到尾部 dummy 行。

环境变量（均默认新行为，便于 A/B 与回滚）：
  DEEPINFER_PCIE_EP_STATIC_CAP_MODE   stat（默认）| legacy（C=n，旧行为）
  DEEPINFER_PCIE_EP_STATIC_CAP        >0 时强制 C（调试/溢出演练用）
  DEEPINFER_PCIE_EP_STATIC_CAP_SIGMA  默认 6（第三轮由 8 收紧）
  DEEPINFER_PCIE_EP_STATIC_CAP_MARGIN 默认 16（第三轮由 32 收紧）
  DEEPINFER_PCIE_EP_STATIC_LEAN_CAST  1（默认）：dispatch 只 cast 实际接收行再散射进
                                       padded fp8/TMA col-major SF 布局（0=旧版全量 cast）。
                                       散射 fp8 时走同 storage 的 uint8 视图（NPU 不支持 fp8 dtype 的
                                       index_copy_/index_put_，aclnn 161002），仍是 device-only/graph-safe。
  DEEPINFER_PCIE_EP_STATIC_NOZERO     1（默认）：rx_pad/combine back buffer 用 empty 省 memset
                                       （0=旧版 zeros 初始化）
  DEEPINFER_PCIE_EP_STATIC_OVERFLOW_WATCH 1（默认）：device 侧溢出计数（accumulated-max，
                                       约 4 kernel/层；0 关闭，A/B 最好成绩用）
  DEEPINFER_PCIE_EP_STATIC_STRICT     1：eager 下每层 dispatch 后 host 断言溢出
                                       （capture 期间自动跳过；默认 0，测试/A-B 用）
"""
from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.distributed as dist

_DEFAULT_SIGMA = 6.0
_DEFAULT_MARGIN = 16


def _env_str(name: str, default: str) -> str:
    return str(os.environ.get(name, default)).strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name, "1" if default else "0").lower()
    return raw in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return int(default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return float(default)


def stat_capacity(n: int, world: int, sigma: float = _DEFAULT_SIGMA,
                  margin: int = _DEFAULT_MARGIN) -> int:
    """每个 peer 接收行数 ~ Binomial(n, 1/world) 的统计安全容量 C（且不超过 n）。

    C = min(n, ceil(mean + sigma*std) + margin)，mean = n/world，
    std = sqrt(n * (1/world) * (1 - 1/world))；保证 >= 1。
    n 由张量形状得到（trace 期 Python int），不含 host 同步。

    默认 sigma=6、margin=16（2026-11-03 第三轮收紧；原 8σ+32 在 N=16 时 C=74，
    6σ+16 时为 51，a2a 行数再降 ~31%）。6σ+16 对应的 Binomial 尾概率已在
    test_capacity_math.py 中逐 n 精确计算（n=96 -> C=51，尾概率 ~1e-9 量级）。
    """
    if n <= 0:
        return 1
    w = max(int(world), 1)
    mean = n / w
    std = math.sqrt(n * (1.0 / w) * (1.0 - 1.0 / w))
    cap = math.ceil(mean + float(sigma) * std) + int(margin)
    return max(1, min(int(n), int(cap)))


def _is_capturing() -> bool:
    """当前 stream 是否处于 graph capture（仅 eager 严格模式用来跳过 host 断言）。"""
    try:
        if hasattr(torch, "npu") and hasattr(torch.npu, "is_current_stream_capturing"):
            return bool(torch.npu.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False
    try:
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "is_current_stream_capturing"):
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False
    return False


def _stable_argsort(keys: torch.Tensor, use_float: bool) -> torch.Tensor:
    """稳定 argsort；use_float=True 时把 int 键精确转 float32 走 AiCore 排序。

    键为小整数（<= 2**24）时 float32 精确可表示，排序结果与 int64 完全一致，
    仅用于绕开 NPU ArgSort int32/int64 走 AiCpu 的慢路径。
    """
    if use_float:
        return torch.argsort(keys.to(torch.float32), stable=True)
    return torch.argsort(keys, stable=True)


class _EventOverlap:
    def __init__(self, *result: Any) -> None:
        self._result = result

    def current_stream_wait(self):
        return self._result


class _DummyEvent:
    def wait(self, stream=None) -> None:  # noqa: D401, ANN001
        return None


class StaticEPHandle:
    def __init__(self, psum, meta, num_tokens, hidden, num_experts, world, rank):
        self.psum_num_recv_tokens_per_expert = psum
        self.meta = meta
        self.num_tokens = num_tokens
        self.hidden = hidden
        self.num_experts = num_experts
        self.world = world
        self.rank = rank
        # 本步容量信息（仅 Python 数字，无 host 同步；供测试/证据读取）
        self.capacity = int(meta.get("C", 0))
        self.num_routed_rows = int(meta.get("n", 0))


class _AsyncDynHandle:
    def __init__(self, ev, finish):
        self.ev = ev
        self._finish = finish

    def current_stream_wait(self):
        # _finish() returns an _EventOverlap; unwrap to the same tuple shape as serial path.
        return self._finish().current_stream_wait()


class StaticPCIeEPBuffer:
    def __init__(self, group, num_max_tokens_per_rank: int, hidden: int, num_topk: int,
                 use_fp8_dispatch: bool = False, allow_hybrid_mode: bool = True,
                 allow_multiple_reduction: bool = True, explicitly_destroy: bool = False,
                 **kwargs: Any) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.hidden = int(hidden)
        self.num_topk = int(num_topk)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.use_fp8_dispatch = bool(use_fp8_dispatch)
        self.num_bytes = self.world * self.num_max_tokens_per_rank * self.num_topk * (self.hidden * 2 + 32) + 2**22

        # ---- 容量/优化开关（__init__ 读一次；A/B 用不同进程 + env）----
        self.cap_mode = _env_str("DEEPINFER_PCIE_EP_STATIC_CAP_MODE", "stat").lower()
        self.cap_override = _env_int("DEEPINFER_PCIE_EP_STATIC_CAP", 0)
        self.cap_sigma = _env_float("DEEPINFER_PCIE_EP_STATIC_CAP_SIGMA", _DEFAULT_SIGMA)
        self.cap_margin = _env_int("DEEPINFER_PCIE_EP_STATIC_CAP_MARGIN", _DEFAULT_MARGIN)
        self.async_comm = _env_bool("DEEPINFER_PCIE_EP_STATIC_ASYNC_COMM", False)
        self.dispatch_dedup = _env_bool("DEEPINFER_PCIE_EP_DISPATCH_DEDUP", False)
        self._dispatch_dedup_runtime = None  # mlp sets per-forward (num_reqs gate)
        self._async_a2a = None  # async split uses _async_a2a_stream; no external module import
        self.prefill_cap_mode = _env_str("DEEPINFER_PCIE_EP_STATIC_PREFILL_CAP_MODE", "n").lower()
        self.decode_cap_mode = _env_str("DEEPINFER_PCIE_EP_STATIC_DECODE_CAP_MODE", "stat").lower()
        self.prefill_dyn = _env_bool("DEEPINFER_PCIE_EP_STATIC_PREFILL_DYN", True)
        self.lean_cast = _env_bool("DEEPINFER_PCIE_EP_STATIC_LEAN_CAST", True) and self.use_fp8_dispatch
        self.nozero = _env_bool("DEEPINFER_PCIE_EP_STATIC_NOZERO", True)
        self.watch_overflow = _env_bool("DEEPINFER_PCIE_EP_STATIC_OVERFLOW_WATCH", True)
        self.strict = _env_bool("DEEPINFER_PCIE_EP_STATIC_STRICT", False)
        self.argsort_float = _env_bool("DEEPINFER_PCIE_EP_STATIC_ARGSORT_FLOAT", False)
        # kernel_trim: 仅 kernel 级等价消除（env 默认关；子项 K1/K2/K3 全由 master 控制）
        self.kernel_trim = _env_bool("DEEPINFER_KERNEL_TRIM", False)
        self._kt_const: dict = {}
        self._kt_k2_checked = False

        # device 侧溢出检测：accumulated-max（每层约 4 kernel，取代旧版 8 kernel 的 sum 累计）
        self._cap_over_max: torch.Tensor | None = None   # max(cnt_d - C)，>=1 即溢出
        self._pad_last_max: torch.Tensor | None = None   # max(psum[-1])，host 对比 m_pad 上界
        self._m_pad_max_ref = 0
        self._lean_cast_bufs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.last_capacity = 0
        self.last_n = 0
        self.last_m_pad_max = 0

    @staticmethod
    def get_buffer_size_hint(**kwargs: Any) -> int:
        world = int(kwargs.get("world_size", 8))
        return world * int(kwargs.get("num_max_tokens_per_rank", 0)) * int(kwargs.get("num_topk", 0)) * (
            int(kwargs.get("hidden", 0)) * 2 + 32) + 2**22

    def get_theoretical_num_sms(self, num_experts: int = 0, num_topk: int = 0) -> int:
        return 8

    def _trim_make_consts(self, dev, t_tokens, topk, n, C):
        """K1 常量缓存构造器（capture 前 prebuild / 首次 eager 调用共用）。"""
        key = (dev, int(t_tokens), int(topk), int(n), int(C))
        _kc = self._kt_const.get(key)
        if _kc is None:
            s_tok = torch.arange(t_tokens, device=dev, dtype=torch.int32).unsqueeze(1)
            s_tok = s_tok.expand(t_tokens, topk).reshape(-1).contiguous()
            s_spec = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0)
            s_spec = s_spec.expand(t_tokens, topk).reshape(-1).contiguous()
            s_ar = torch.arange(n, device=dev, dtype=torch.int64)
            s_ones = torch.ones(n, device=dev, dtype=torch.int64)
            s_modv = torch.arange(n, device=dev, dtype=torch.int64) % int(self.world)
            s_srcof = torch.arange(self.world, device=dev, dtype=torch.int32)
            s_srcof = s_srcof.repeat_interleave(C).contiguous()
            _kc = {"src_tok": s_tok, "spec": s_spec, "ar": s_ar, "ones": s_ones,
                   "modv": s_modv, "src_of": s_srcof}
            self._kt_const[key] = _kc
        return _kc

    def capture(self) -> _DummyEvent:
        if getattr(self, "kernel_trim", False):
            # K1 要求：decode graph capture 前把所有 bucket 的常量建好，避免 capture 内首次分配/算子。
            try:
                dev = torch.device("cuda")
                max_t = min(int(self.num_max_tokens_per_rank), 64)
                for t_tok in range(1, max_t + 1):
                    n_tok = t_tok * int(self.num_topk)
                    if self.decode_cap_mode == "n":
                        cap = int(n_tok)
                    else:
                        cap = self._resolve_capacity(n_tok)
                    self._trim_make_consts(dev, t_tok, int(self.num_topk), n_tok, cap)
            except Exception:
                # 设备别名不可用时退化为首次 eager 调用建缓存；capture 内 miss 会显式报错（见 dispatch）
                pass
        return _DummyEvent()

    def destroy(self) -> None:
        pass

    # ------------------------------------------------------------------ 容量/溢出
    def _resolve_capacity(self, n: int) -> int:
        if self.cap_override > 0:
            return max(1, int(self.cap_override))
        if self.cap_mode == "legacy":
            return max(1, int(n))
        return stat_capacity(n, self.world, self.cap_sigma, self.cap_margin)

    def _update_overflow_max(self, dev, cap_slack=None, pad_last=None) -> None:
        """graph-safe 的溢出检测（accumulated-max；每层约 4 kernel）。

        - cap_slack = cnt - C（int64 [world]）：记录其最大值到 persistent scalar，
          只保留最大值（>=1 即发生"某 peer 发送行数超过 C"）；
        - pad_last = psum[-1]（int32 scalar）：记录历次最大值，host 侧与 m_pad 上界比较。
        相比旧版 sum 累计（clamp+sum+add，每层 8 kernel），用 maximum(out=) 原地更新，
        kernel 数减半；语义从"累计行数"变为"最大越界量"，判定能力等价（>0 即溢出）。
        """
        if not self.watch_overflow:
            return
        if self._cap_over_max is None or self._cap_over_max.device != dev:
            self._cap_over_max = torch.zeros((), dtype=torch.int64, device=dev)
            self._pad_last_max = torch.zeros((), dtype=torch.int32, device=dev)
        if cap_slack is not None:
            torch.maximum(self._cap_over_max, cap_slack.amax(), out=self._cap_over_max)
        if pad_last is not None:
            torch.maximum(self._pad_last_max, pad_last, out=self._pad_last_max)

    def check_capacity_overflow(self, raise_on_overflow: bool = True, reset: bool = False) -> dict:
        """读 device 侧溢出统计（host 同步，只能在 eager/图外调用）。

        返回 {"capacity": 观察到的 max(cnt_d - C)（>0 即溢出）,
              "pad": 观察到的 max(psum[-1] - m_pad 上界)（>0 即溢出）}。
        accumulated-max 语义：只保留历次 dispatch 的最大越界量，不做求和。
        """
        info = {"capacity": 0, "pad": 0}
        if self._cap_over_max is not None:
            info["capacity"] = int(self._cap_over_max.item())
        if self._pad_last_max is not None:
            info["pad"] = max(0, int(self._pad_last_max.item()) - int(self._m_pad_max_ref))
        if reset:
            if self._cap_over_max is not None:
                self._cap_over_max.zero_()
            if self._pad_last_max is not None:
                self._pad_last_max.zero_()
        if raise_on_overflow and (info["capacity"] > 0 or info["pad"] > 0):
            raise RuntimeError(
                "StaticPCIeEPBuffer 容量/位置溢出（不允许静默截断）: "
                f"capacity_overflow={info['capacity']} pad_overflow={info['pad']} "
                f"cap_mode={self.cap_mode} cap_override={self.cap_override} "
                f"world={self.world} last_capacity={self.last_capacity} last_n={self.last_n} "
                f"m_pad_max={self.last_m_pad_max} 请提高 DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat 的 "
                "SIGMA/MARGIN 或排查路由倾斜"
            )
        return info

    def capacity_report(self) -> dict:
        return {
            "cap_mode": self.cap_mode,
            "cap_override": self.cap_override,
            "cap_sigma": self.cap_sigma,
            "cap_margin": self.cap_margin,
            "lean_cast": self.lean_cast,
            "nozero": self.nozero,
            "watch_overflow": self.watch_overflow,
            "overflow_watch_impl": "accumulated_max",
            "argsort_float": self.argsort_float,
            "world": self.world,
            "last_n": self.last_n,
            "last_capacity": self.last_capacity,
            "last_m_pad_max": self.last_m_pad_max,
        }

    # ------------------------------------------------------------------ comm
    def _a2a(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        dist.all_to_all_single(out, x, group=self.group)
        return out

    def _get_lean_cast_buffers(self, m_rows: int, hidden: int, dev):
        """persistent padded fp8 + TMA col-major SF 布局 buffer（只 cast 有效行后散射到这里）。

        SF 契约与 tile_kernels.quant.per_token_cast(use_tma_aligned_col_major_sf=True,
        use_packed_ue8m0=True) 的返回值一致：底层 raw uint8 buffer reshape 成 packed int16
        后转置，即 (m_rows, k_groups) int16、stride (1, m_rows)，正是 deep_gemm psum/TMA
        布局要求的列主序 SF。
        """
        key = (int(m_rows), int(hidden))
        entry = self._lean_cast_bufs.get(key)
        if entry is not None:
            return entry
        import tile_kernels.quant.common as _qc

        cfg = _qc.get_cast_output_config(
            "e4m3", (1, 32), use_tma_aligned_col_major_sf=True, round_sf=True,
            use_packed_ue8m0=True, use_e4m3_sf=False)
        raw_shape = tuple(_qc.get_sf_shape((int(m_rows), int(hidden)), cfg))
        raw = torch.zeros(raw_shape, dtype=cfg.sf_torch_dtype, device=dev)  # uint8 on Ascend
        packed_sf = raw.view(_qc.get_packed_ue8m0_torch_dtype())  # int16: (k_groups, m_rows)
        fp8 = torch.zeros((int(m_rows), int(hidden)), dtype=torch.float8_e4m3fn, device=dev)
        # NPU 对 dtype=float8_e4m3fn 的 self 不支持 index_copy_/index_put_（aclnn 161002）；
        # 用同 storage 的 uint8 视图做散射（实测 uint8 index_copy_ OK），fp8 张量零拷贝可见。
        fp8_u8 = fp8.view(torch.uint8)
        entry = (fp8, fp8_u8, raw, packed_sf)
        self._lean_cast_bufs[key] = entry
        return entry

    # ------------------------------------------------------------------ dispatch
    def dispatch(self, x, num_sms: int = 0, topk_idx: torch.Tensor | None = None,
                 topk_weights: torch.Tensor | None = None, cumulative_local_expert_recv_stats=None,
                 num_experts: int | None = None, num_max_tokens_per_rank: int | None = None,
                 expert_alignment: int | None = None, previous_event=None,
                 async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                 do_handle_copy: bool = False, do_cpu_sync: bool = False, do_expand: bool = True,
                 use_tma_aligned_col_major_sf: bool = True, defer_epilogue: bool = False,
                 is_prompt: bool | None = None,
                 **kwargs: Any) -> _EventOverlap:
        assert isinstance(x, torch.Tensor)
        num_experts = int(num_experts or 0)
        assert num_experts > 0 and num_experts % self.world == 0
        local_experts = num_experts // self.world
        align = max(int(expert_alignment or 256), 1)
        dev = x.device
        x_bf = x.to(torch.bfloat16)
        t_tokens, hidden = x_bf.shape
        idx = topk_idx.to(torch.int32).reshape(-1)
        wts = topk_weights.to(torch.float32).reshape(-1)
        topk = int(topk_idx.shape[1])
        n = t_tokens * topk
        is_decode = (num_max_tokens_per_rank is not None
                     and int(num_max_tokens_per_rank) < self.num_max_tokens_per_rank)
        self.last_is_decode = bool(is_decode)
        # Phase-2: prefill 永远 eager -> 动态 per-peer count + 变长 a2a（rows=n，无容量溢出）
        if (not is_decode) and getattr(self, "prefill_dyn", True) and (not _is_capturing()):
            return self._dispatch_prefill_dyn(x_bf, idx, wts, topk, t_tokens, hidden,
                                              local_experts, align, dev, num_experts,
                                              cumulative_local_expert_recv_stats)
        if is_decode and self.decode_cap_mode == "n":
            C = int(n)
        elif (not is_decode) and self.prefill_cap_mode == "n":
            C = int(n)
        else:
            C = self._resolve_capacity(n)
        mrecv = self.world * C
        self.last_capacity = C
        self.last_n = n

        # ---- 发送侧：每个 peer 固定 C 行（等长 all_to_all）----
        valid = idx >= 0
        if self.kernel_trim:
            # K1: (dev,t,topk,n,C) 常量缓存；capture() 已按 num_max_tokens_per_rank 预建全部 bucket。
            _kkey = (dev, int(t_tokens), int(topk), int(n), int(C))
            if _is_capturing() and _kkey not in self._kt_const:
                raise RuntimeError(
                    "KERNEL_TRIM K1 常量缓存 capture miss: shape=%r 未被 capture() prebuild 覆盖" % (_kkey,))
            _kc = self._trim_make_consts(dev, t_tokens, topk, n, C)
            src_tok, spec = _kc["src_tok"], _kc["spec"]
            dest = torch.div(idx.to(torch.int64).clamp_min(0), local_experts, rounding_mode="floor")
            dest = torch.where(valid, dest, _kc["modv"])
            order = _stable_argsort(dest, self.argsort_float)
            dest_sorted = dest[order]
            cnt = torch.zeros((self.world,), dtype=torch.int64, device=dev)
            cnt.scatter_add_(0, dest, _kc["ones"])
            start = torch.cumsum(cnt, 0) - cnt
            ar = _kc["ar"]
            pos_sorted = dest_sorted * C + (ar - start[dest_sorted])
        else:
            src_tok = torch.arange(t_tokens, device=dev, dtype=torch.int32).unsqueeze(1).expand(t_tokens, topk).reshape(-1)
            spec = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0).expand(t_tokens, topk).reshape(-1)
            dest = torch.div(torch.where(valid, idx, torch.zeros_like(idx)).to(torch.int64), local_experts,
                             rounding_mode="floor")  # [n]
            # P0: invalid/padding 路由不能全压 dest0（否则 n 条全到同一 peer -> 容量溢出/负载塌缩）
            _ar_n = torch.arange(n, device=dev, dtype=torch.int64)
            dest = torch.where(valid.to(torch.bool), dest, _ar_n % int(self.world))
            order = _stable_argsort(dest, self.argsort_float)
            dest_sorted = dest[order]
            cnt = torch.zeros((self.world,), dtype=torch.int64, device=dev)
            cnt.scatter_add_(0, dest, torch.ones_like(dest))
            start = torch.cumsum(cnt, 0) - cnt
            ar = torch.arange(n, device=dev, dtype=torch.int64)
            pos_sorted = dest_sorted * C + (ar - start[dest_sorted])
        if self.watch_overflow:
            # 每 peer 发送行数超过 C 会让 pos_sorted 落进相邻 peer 段（静默错）；
            # accumulated-max 记录 max(cnt_d - C)（sub+amax+maximum，3 kernel）。
            self._update_overflow_max(dev, cap_slack=cnt - C)

        # 用 contiguous send_h 中转而不是直接 index_copy_ 进 packed 的 strided 视图：
        # 后者在 NPU graph capture 下的行为未验证（旧实现即此写法且 capture 已验证 PASS），
        # 这里优先保证 capture 兼容性（代价 ~10MB/层 memset+copy）。
        # K2 invariant（staged trim）：packed 的 hidden 段 = send_h 全行 copy，meta 段 = meta_i 全行 copy，
        # 所以 zeros 初始化是冗余的；unused 行只会是 invalid 行：接收侧 row_valid = rtok[perm] >= 0，
        # 且 pos_pad 对 invalid 行统一落到尾部 dummy 行（不参与 GEMM/combine），其 payload 永不被消费。
        # 首次 eager 调用做一次 zeros 路径 vs empty 路径的字节级断言（DEEPINFER_KERNEL_TRIM_CHECK=1，默认开）。
        if self.kernel_trim:
            packed = torch.empty((mrecv, hidden + 8), dtype=torch.bfloat16, device=dev)
        else:
            packed = torch.zeros((mrecv, hidden + 8), dtype=torch.bfloat16, device=dev)
        meta_i = torch.zeros((mrecv, 4), dtype=torch.int32, device=dev)
        meta_i[:, 0] = -1
        send_h = torch.zeros((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        rows = src_tok[order]
        valid_sorted = valid[order]
        send_rows = torch.where(valid_sorted.unsqueeze(1), x_bf[rows], torch.zeros_like(x_bf[rows]))
        send_h.index_copy_(0, pos_sorted, send_rows)
        packed[:, :hidden] = send_h
        mm = torch.empty((n, 4), dtype=torch.int32, device=dev)
        mm[:, 0] = torch.where(valid_sorted, rows, torch.full_like(rows, -1))
        mm[:, 1] = spec[order]
        if self.kernel_trim:
            mm[:, 2] = idx[order]                    # invalid 本身 -1；valid 原值
            mm[:, 3] = wts[order].view(torch.int32)  # invalid weights 被 row_valid 屏蔽
        else:
            mm[:, 2] = torch.where(valid_sorted, idx[order], torch.full_like(idx[order], -1))
            mm[:, 3] = torch.where(valid_sorted, wts[order], torch.zeros_like(wts[order])).view(torch.int32)
        meta_i.index_copy_(0, pos_sorted, mm)
        packed[:, hidden:] = meta_i.view(torch.bfloat16)
        if (self.kernel_trim and _env_bool("DEEPINFER_KERNEL_TRIM_CHECK", True)
                and (not _is_capturing()) and (not self._kt_k2_checked)):
            # K2 guard: 用同一 send_h/meta 写入路径构造 zeros 参考，字节级验证 empty 版被完全覆盖。
            try:
                ref = torch.zeros_like(packed)
                ref_h = torch.zeros((mrecv, hidden), dtype=torch.bfloat16, device=dev)
                ref_h.index_copy_(0, pos_sorted, send_rows)
                ref[:, :hidden] = ref_h
                ref[:, hidden:] = meta_i.view(torch.bfloat16)
                assert torch.equal(ref.view(torch.uint8), packed.view(torch.uint8)), (
                    "KERNEL_TRIM K2 guard failed: packed empty 未被完整写入")
            finally:
                self._kt_k2_checked = True
        rp = self._a2a(packed)
        rx = rp[:, :hidden]
        meta_r = rp[:, hidden:].contiguous().view(torch.int32)
        rtok, rslot, rexp = meta_r[:, 0], meta_r[:, 1], meta_r[:, 2]
        rw = meta_r[:, 3].contiguous().view(torch.float32)

        # ---- 接收侧：只把 rtok>=0 的行计入 expert 计数/psum；padding 行位置落 dummy ----
        src_of = _kc["src_of"] if self.kernel_trim else torch.arange(self.world, device=dev, dtype=torch.int32).repeat_interleave(C)
        lex = (rexp.to(torch.int64) - self.rank * local_experts)
        # 排序键必须是 lex-major 的严格分组键：stride 要覆盖 (src*(t+1)+rtok) 的最大值
        # world*(t+1)-2。旧实现用 (world*t+1) 作 stride，world>2 时相邻 expert 组会交错，
        # 少量行会被放到错误 expert 块（用错专家权重，静默错；v3 pcie_ep.py 同样问题）。
        key = (lex * self.world + src_of.to(torch.int64)) * (t_tokens + 1) + rtok.to(torch.int64)
        perm = _stable_argsort(key, self.argsort_float)
        exp_sorted = lex[perm]
        exp_safe = exp_sorted.clamp_min(0)
        row_valid = rtok[perm] >= 0
        vcum = torch.cumsum(row_valid.to(torch.int64), 0) - row_valid.to(torch.int64)
        counts = torch.zeros((local_experts,), dtype=torch.int32, device=dev)
        counts.scatter_add_(0, exp_safe.to(torch.int32), row_valid.to(torch.int32))
        aligned = torch.div(counts + (align - 1), align, rounding_mode="floor") * align
        if not self.kernel_trim:  # counts==0 时 ceil(0/align)*align 已恒为 0
            aligned = torch.where(counts > 0, aligned, torch.zeros_like(aligned))
        psum = torch.cumsum(aligned.to(torch.int64), 0).to(torch.int32)
        m_pad_max = local_experts * align
        self.last_m_pad_max = m_pad_max
        self._m_pad_max_ref = m_pad_max
        if self.watch_overflow:
            # 只记录 max(psum[-1])（1 kernel，maximum(out=)），host 检查时再与 m_pad 上界比较。
            self._update_overflow_max(dev, pad_last=psum[-1])
        m_rows = m_pad_max + 1  # 最后一行是 padding 行 dummy 槽（永远不被 expert 消费）
        if self.nozero:
            rx_pad = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=dev)
        else:
            rx_pad = torch.zeros((m_rows, hidden), dtype=torch.bfloat16, device=dev)
        rw_pad = torch.zeros((m_rows,), dtype=torch.float32, device=dev)
        starts = torch.cumsum(counts.to(torch.int64), 0) - counts.to(torch.int64)
        block_start = psum.to(torch.int64) - aligned.to(torch.int64)
        pos_raw = block_start[exp_safe] + (vcum - starts[exp_safe])
        dummy = m_pad_max
        pos_pad = (pos_raw.masked_fill(~row_valid, dummy) if self.kernel_trim
                   else torch.where(row_valid, pos_raw, torch.full_like(pos_raw, dummy)))
        rx_pad.index_copy_(0, pos_pad, rx[perm])
        rw_pad.index_copy_(0, pos_pad, rw[perm])
        if cumulative_local_expert_recv_stats is not None:
            try:
                cumulative_local_expert_recv_stats.add_(counts.to(cumulative_local_expert_recv_stats.dtype))
            except Exception:  # noqa: BLE001
                pass

        if self.use_fp8_dispatch:
            import tile_kernels
            cast_kwargs = dict(fmt="e4m3", num_per_channels=32, round_sf=True,
                               use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
            if self.lean_cast:
                # 只 cast 实际接收到的 mrecv 行（rx_pad[pos_pad]），再散射到 padded fp8/SF 布局；
                # 未被消费的 padding 行保持 persistent buffer 的初始零值。
                fp8_buf, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, hidden, dev)
                gathered = rx_pad[pos_pad]
                cast_x, cast_sf = tile_kernels.quant.per_token_cast(gathered, **cast_kwargs)
                # fp8 dtype 的 index_copy_ 在 NPU 不可用（aclnn 161002）：走同 storage 的 uint8 视图。
                fp8_u8.index_copy_(0, pos_pad, cast_x.view(torch.uint8))
                packed_sf.index_copy_(1, pos_pad, cast_sf.T)
                # 注意：mlp.py 在 gemm 后会把收到的 tuple 元素 .data 置空（hidden_states[0].data = Tensor()）。
                # persistent buffer 不能把"裸 buffer 对象"直接返回，否则第二次 dispatch 复用到的对象已被置空
                # （dtype 变成 float32，deep_gemm 断言失败）。这里返回共享 storage 的新视图对象，隔离该改写。
                recv_x = (fp8_buf.detach(), packed_sf.T.detach())
            else:
                recv_x = tile_kernels.quant.per_token_cast(rx_pad, **cast_kwargs)
        else:
            recv_x = rx_pad

        meta = {"perm": perm, "mrecv": mrecv, "C": C, "rtok": rtok, "src_of": src_of,
                "pos_pad": pos_pad, "hidden": hidden, "t": t_tokens, "topk": topk, "n": n,
                "m_pad_max": m_pad_max, "row_valid": row_valid, "x": rx_pad}
        handle = StaticEPHandle(psum, meta, t_tokens, hidden, num_experts, self.world, self.rank)
        if self.strict and not _is_capturing():
            self.check_capacity_overflow()
        return _EventOverlap(recv_x, None, rw_pad, handle)

    # ------------------------------ async split helpers (_ASYNC_MANUAL_V1)
    def _ensure_async_a2a_stream(self):
        if getattr(self, "_async_a2a_stream", None) is None:
            self._async_a2a_stream = torch.npu.Stream()

    def _submit_on_comm_stream(self, fn):
        self._ensure_async_a2a_stream()
        prep = torch.npu.Event(); prep.record(torch.npu.current_stream())
        with torch.npu.stream(self._async_a2a_stream):
            self._async_a2a_stream.wait_event(prep)
            fn()
            ev = torch.npu.Event(); ev.record()
        return ev

    def _dedup_is_on(self):
        rt = getattr(self, "_dispatch_dedup_runtime", None)
        if rt is not None:
            return bool(rt)
        return bool(getattr(self, "dispatch_dedup", False))

    # ------------------------------ Step3A: prefill dispatch token->peer dedup
    def _dispatch_prefill_dyn_dedup(self, x_bf, idx, wts, topk, t_tokens, hidden, local_experts,
                                    align, dev, num_experts, cumulative_local_expert_recv_stats,
                                    async_mode: bool):
        """prefill dyn dispatch：同 (token, dest_peer) 的多条 route 只发一份 payload。
        纯复制：发送端按组打包，接收端 repeat 展开成 per-route 行后完全复用原 receiver 逻辑。
        invalid route 保持单行（expert=-1/wts=0，k=1）。"""
        world = self.world
        topk = int(topk)
        n = int(t_tokens) * topk
        src_tok = torch.arange(t_tokens, device=dev, dtype=torch.int32).unsqueeze(1).expand(t_tokens, topk).reshape(-1)
        spec = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0).expand(t_tokens, topk).reshape(-1)
        valid = (idx >= 0) & (idx < int(num_experts))
        dest = torch.div(torch.where(valid, idx, torch.zeros_like(idx)).to(torch.int64), local_experts,
                         rounding_mode="floor")
        _ar_n = torch.arange(n, device=dev, dtype=torch.int64)
        dest = torch.where(valid, dest, _ar_n % int(world))
        # 发送端一次 host sync 前：group key 按 (peer, token) 排序；invalid route 用唯一 key 保持单行。
        stride = int(t_tokens) + n + 1
        tok_i = src_tok.to(torch.int64)
        gkey = torch.where(valid, dest * stride + tok_i,
                          dest * stride + (int(t_tokens) + _ar_n))
        sort_idx = _stable_argsort(gkey, self.argsort_float)
        sg = gkey[sort_idx]
        newg = torch.ones(n, dtype=torch.bool, device=dev)
        if n > 1:
            newg[1:] = sg[1:] != sg[:-1]
        gid_sorted = torch.cumsum(newg.to(torch.int64), 0) - 1
        n_groups = int(gid_sorted[-1].item()) + 1
        grp_dest = sg[newg] // stride
        grp_route = sort_idx[newg]
        grp_tok = src_tok[grp_route]
        grp_valid = valid[grp_route]
        grp_sizes = torch.bincount(gid_sorted, minlength=n_groups)
        gstart = torch.zeros(n_groups, dtype=torch.int64, device=dev)
        gstart.index_copy_(0, gid_sorted[newg], torch.arange(n, device=dev, dtype=torch.int64)[newg])
        rank_in_group = torch.arange(n, device=dev, dtype=torch.int64) - gstart[gid_sorted]
        spec_s, idx_s, wts_s = spec[sort_idx], idx[sort_idx], wts[sort_idx]
        valid_s = valid[sort_idx]
        words = 2 + 3 * topk
        meta = torch.zeros((n_groups, words), dtype=torch.int32, device=dev)
        meta[:, 0] = grp_tok
        meta[:, 1] = grp_sizes.to(torch.int32)
        pos = gid_sorted * words + 2 + rank_in_group
        meta_flat = meta.view(-1)
        meta_flat.index_copy_(0, pos, spec_s)
        meta_flat.index_copy_(0, pos + topk,
                             torch.where(valid_s, idx_s, torch.full_like(idx_s, -1)))
        wbits = wts_s.view(torch.int32)
        meta_flat.index_copy_(0, pos + 2 * topk,
                             torch.where(valid_s, wbits, torch.zeros_like(wbits)))
        send_x = torch.where(grp_valid.unsqueeze(1), x_bf[grp_tok], torch.zeros_like(x_bf[grp_tok]))
        payload = torch.zeros((n_groups, hidden + 2 * words), dtype=torch.bfloat16, device=dev)
        payload[:, :hidden] = send_x
        payload[:, hidden:] = meta.view(torch.bfloat16)
        # group-level split 只用于本次 a2a payload；combine 仍需要 route-level split（原语义）。
        cnt = torch.bincount(grp_dest, minlength=world).to(torch.int64)
        route_cnt = torch.bincount(dest, minlength=world).to(torch.int64)
        gathered = [torch.empty((world,), dtype=torch.int64, device=dev) for _ in range(world)]
        dist.all_gather(gathered, cnt, group=self.group)
        gathered_r = [torch.empty((world,), dtype=torch.int64, device=dev) for _ in range(world)]
        dist.all_gather(gathered_r, route_cnt, group=self.group)
        _allv = torch.stack([cnt] + gathered, 0).cpu().tolist()
        _allr = torch.stack([route_cnt] + gathered_r, 0).cpu().tolist()
        send_split_groups = [int(v) for v in _allv[0]]
        grp_recv_split = [int(row[self.rank]) for row in _allv[1:]]
        send_split = [int(v) for v in _allr[0]]          # route-level（combine 用）
        recv_split = [int(row[self.rank]) for row in _allr[1:]]
        route_order = _stable_argsort(dest, self.argsort_float)
        send_tok_route = src_tok[route_order]
        send_valid_route = valid[route_order]
        total_recv = int(sum(grp_recv_split))
        rp = torch.empty((total_recv, hidden + 2 * words), dtype=torch.bfloat16, device=dev)

        def _submit():
            dist.all_to_all_single(rp, payload, output_split_sizes=grp_recv_split,
                                   input_split_sizes=send_split_groups, group=self.group)

        ev = self._submit_on_comm_stream(_submit) if async_mode else None
        if not async_mode:
            _submit()

        def _finish_impl():
            meta_r = rp[:, hidden:].contiguous().view(torch.int32).reshape(total_recv, words)
            tokg = meta_r[:, 0]
            kg = meta_r[:, 1].to(torch.int64)
            specg = meta_r[:, 2:2 + topk]
            expg = meta_r[:, 2 + topk:2 + 2 * topk]
            wtsg = meta_r[:, 2 + 2 * topk:2 + 3 * topk].view(torch.float32)
            mask = (torch.arange(topk, device=dev).unsqueeze(0) < kg.unsqueeze(1)).reshape(-1)
            gid_route = torch.repeat_interleave(torch.arange(total_recv, device=dev), kg)
            spec_x = specg.reshape(-1)[mask]
            exp_x = expg.reshape(-1)[mask]
            wts_x = wtsg.reshape(-1)[mask]
            tok_x = tokg[gid_route]
            rtok = torch.where(exp_x >= 0, tok_x, torch.full_like(tok_x, -1))
            rslot = spec_x
            rexp = exp_x
            rw = wts_x
            src_of_grp = torch.arange(world, device=dev, dtype=torch.int32).repeat_interleave(
                torch.tensor(grp_recv_split, dtype=torch.int64, device=dev))
            src_of = src_of_grp[gid_route]
            rx = rp[:, :hidden][gid_route]
            mrecv = int(gid_route.numel())
            assert mrecv == int(sum(recv_split)), (mrecv, recv_split)
            # 还原原 per-sender route order：sender 内按 (true token, spec) = 原 route index 顺序
            ordkey = (src_of.to(torch.int64) * (int(t_tokens) + 1) + tok_x.to(torch.int64)) * topk + rslot.to(torch.int64)
            ord = _stable_argsort(ordkey, self.argsort_float)
            rx, rtok, rslot, rexp, rw, src_of = rx[ord], rtok[ord], rslot[ord], rexp[ord], rw[ord], src_of[ord]
            lex = (rexp.to(torch.int64) - self.rank * local_experts)
            key = (lex * world + src_of.to(torch.int64)) * (int(t_tokens) + 1) + rtok.to(torch.int64)
            perm = _stable_argsort(key, self.argsort_float)
            exp_sorted = lex[perm]
            exp_safe = exp_sorted.clamp_min(0)
            row_valid = rtok[perm] >= 0
            vcum = torch.cumsum(row_valid.to(torch.int64), 0) - row_valid.to(torch.int64)
            counts = torch.zeros((local_experts,), dtype=torch.int32, device=dev)
            counts.scatter_add_(0, exp_safe.to(torch.int32), row_valid.to(torch.int32))
            aligned = torch.div(counts + (align - 1), align, rounding_mode="floor") * align
            aligned = torch.where(counts > 0, aligned, torch.zeros_like(aligned))
            psum = torch.cumsum(aligned.to(torch.int64), 0).to(torch.int32)
            m_pad_max = max(int(local_experts) * align, int(psum[-1].item()))
            self.last_m_pad_max = m_pad_max
            self._m_pad_max_ref = m_pad_max
            m_rows = m_pad_max + 1
            rx_pad = (torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=dev) if self.nozero
                      else torch.zeros((m_rows, hidden), dtype=torch.bfloat16, device=dev))
            rw_pad = torch.zeros((m_rows,), dtype=torch.float32, device=dev)
            starts = torch.cumsum(counts.to(torch.int64), 0) - counts.to(torch.int64)
            block_start = psum.to(torch.int64) - aligned.to(torch.int64)
            pos_raw = block_start[exp_safe] + (vcum - starts[exp_safe])
            dummy = m_pad_max
            pos_pad = torch.where(row_valid, pos_raw, torch.full_like(pos_raw, dummy))
            rx_pad.index_copy_(0, pos_pad, rx[perm])
            rw_pad.index_copy_(0, pos_pad, rw[perm])
            if cumulative_local_expert_recv_stats is not None:
                try:
                    cumulative_local_expert_recv_stats.add_(counts.to(cumulative_local_expert_recv_stats.dtype))
                except Exception:  # noqa: BLE001
                    pass
            if self.use_fp8_dispatch:
                import tile_kernels
                cast_kwargs = dict(fmt="e4m3", num_per_channels=32, round_sf=True,
                                   use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
                if self.lean_cast:
                    fp8_buf, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, hidden, dev)
                    gathered = rx_pad[pos_pad]
                    cast_x, cast_sf = tile_kernels.quant.per_token_cast(gathered, **cast_kwargs)
                    fp8_u8.index_copy_(0, pos_pad, cast_x.view(torch.uint8))
                    packed_sf.index_copy_(1, pos_pad, cast_sf.T)
                    recv_x = (fp8_buf.detach(), packed_sf.T.detach())
                else:
                    recv_x = tile_kernels.quant.per_token_cast(rx_pad, **cast_kwargs)
            else:
                recv_x = rx_pad
            meta = {"perm": perm, "mrecv": mrecv, "C": 0, "rtok": rtok, "src_of": src_of,
                    "pos_pad": pos_pad, "hidden": hidden, "t": t_tokens, "topk": topk, "n": n,
                    "m_pad_max": m_pad_max, "row_valid": row_valid, "x": rx_pad,
                    "dyn": True, "send_split": send_split, "recv_split": recv_split,
                    "send_tok": send_tok_route, "send_valid": send_valid_route,
                    "send_split_groups": send_split_groups, "grp_recv_split": grp_recv_split,
                    "dedup": True, "dedup_groups": n_groups}
            handle = StaticEPHandle(psum, meta, t_tokens, hidden, num_experts, world, self.rank)
            return _EventOverlap(recv_x, None, rw_pad, handle)

        def _finish():
            if async_mode:
                torch.npu.current_stream().wait_event(ev)
            return _finish_impl()

        if async_mode:
            return _AsyncDynHandle(ev, _finish)
        return _finish_impl()

    # ---------------------------------------------------- Phase-2: prefill 动态 a2a
    def _dispatch_prefill_dyn(self, x_bf, idx, wts, topk, t_tokens, hidden, local_experts,
                              align, dev, num_experts, cumulative_local_expert_recv_stats):
        if self._dedup_is_on():
            return self._dispatch_prefill_dyn_dedup(x_bf, idx, wts, topk, t_tokens, hidden, local_experts,
                                                    align, dev, num_experts, cumulative_local_expert_recv_stats,
                                                    async_mode=bool(getattr(self, "async_comm", False)))
        if not getattr(self, "async_comm", False):
            return self._dispatch_prefill_dyn_serial(x_bf, idx, wts, topk, t_tokens, hidden, local_experts, align, dev, num_experts, cumulative_local_expert_recv_stats)
        world = self.world
        n = int(t_tokens) * int(topk)
        src_tok = torch.arange(t_tokens, device=dev, dtype=torch.int32).unsqueeze(1).expand(t_tokens, topk).reshape(-1)
        spec = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0).expand(t_tokens, topk).reshape(-1)
        valid = (idx >= 0) & (idx < int(num_experts))
        dest = torch.div(torch.where(valid, idx, torch.zeros_like(idx)).to(torch.int64), local_experts,
                         rounding_mode="floor")
        _ar_n = torch.arange(n, device=dev, dtype=torch.int64)
        dest = torch.where(valid.to(torch.bool), dest, _ar_n % int(world))
        order = _stable_argsort(dest, self.argsort_float)
        cnt = torch.zeros((world,), dtype=torch.int64, device=dev)
        cnt.scatter_add_(0, dest, torch.ones_like(dest))
        self._last_cnt_dev = cnt
        # 单次 host sync：把本地 cnt 与 all_gather 结果一起取回（prefill eager 允许，但尽量少 sync）
        gathered = [torch.empty((world,), dtype=torch.int64, device=dev) for _ in range(world)]
        dist.all_gather(gathered, cnt, group=self.group)
        _allv = torch.stack([cnt] + gathered, 0).cpu().tolist()
        send_split = [int(v) for v in _allv[0]]
        recv_split = [int(row[self.rank]) for row in _allv[1:]]
        total_send, total_recv = int(sum(send_split)), int(sum(recv_split))
        assert total_send == n
        payload = torch.zeros((n, hidden + 8), dtype=torch.bfloat16, device=dev)
        meta_i = torch.zeros((n, 4), dtype=torch.int32, device=dev)
        meta_i[:, 0] = -1
        rows = src_tok[order]
        valid_sorted = valid[order]
        send_rows = torch.where(valid_sorted.unsqueeze(1), x_bf[rows], torch.zeros_like(x_bf[rows]))
        payload[:, :hidden] = send_rows
        mm = torch.empty((n, 4), dtype=torch.int32, device=dev)
        mm[:, 0] = torch.where(valid_sorted, rows, torch.full_like(rows, -1))
        mm[:, 1] = spec[order]
        mm[:, 2] = torch.where(valid_sorted, idx[order], torch.full_like(idx[order], -1))
        mm[:, 3] = torch.where(valid_sorted, wts[order], torch.zeros_like(wts[order])).view(torch.int32)
        meta_i.index_copy_(0, torch.arange(n, device=dev, dtype=torch.int64), mm)
        payload[:, hidden:] = meta_i.view(torch.bfloat16)
        rp = torch.empty((total_recv, hidden + 8), dtype=torch.bfloat16, device=dev)
        def _submit():
            dist.all_to_all_single(rp, payload, output_split_sizes=recv_split,
                                   input_split_sizes=send_split, group=self.group)
        ev = self._submit_on_comm_stream(_submit)
        def _finish():
            torch.npu.current_stream().wait_event(ev)
            rx = rp[:, :hidden]
            meta_r = rp[:, hidden:].contiguous().view(torch.int32)
            rtok, rslot, rexp = meta_r[:, 0], meta_r[:, 1], meta_r[:, 2]
            rw = meta_r[:, 3].contiguous().view(torch.float32)
            src_of = torch.arange(world, device=dev, dtype=torch.int32).repeat_interleave(
                torch.tensor(recv_split, dtype=torch.int64, device=dev))
            mrecv = total_recv
            lex = (rexp.to(torch.int64) - self.rank * local_experts)
            key = (lex * world + src_of.to(torch.int64)) * (t_tokens + 1) + rtok.to(torch.int64)
            perm = _stable_argsort(key, self.argsort_float)
            exp_sorted = lex[perm]
            exp_safe = exp_sorted.clamp_min(0)
            row_valid = rtok[perm] >= 0
            vcum = torch.cumsum(row_valid.to(torch.int64), 0) - row_valid.to(torch.int64)
            counts = torch.zeros((local_experts,), dtype=torch.int32, device=dev)
            counts.scatter_add_(0, exp_safe.to(torch.int32), row_valid.to(torch.int32))
            aligned = torch.div(counts + (align - 1), align, rounding_mode="floor") * align
            aligned = torch.where(counts > 0, aligned, torch.zeros_like(aligned))
            psum = torch.cumsum(aligned.to(torch.int64), 0).to(torch.int32)
            m_pad_max = max(int(local_experts) * align, int(psum[-1].item()))
            self.last_m_pad_max = m_pad_max
            self._m_pad_max_ref = m_pad_max
            m_rows = m_pad_max + 1
            if self.nozero:
                rx_pad = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=dev)
            else:
                rx_pad = torch.zeros((m_rows, hidden), dtype=torch.bfloat16, device=dev)
            rw_pad = torch.zeros((m_rows,), dtype=torch.float32, device=dev)
            starts = torch.cumsum(counts.to(torch.int64), 0) - counts.to(torch.int64)
            block_start = psum.to(torch.int64) - aligned.to(torch.int64)
            pos_raw = block_start[exp_safe] + (vcum - starts[exp_safe])
            dummy = m_pad_max
            pos_pad = torch.where(row_valid, pos_raw, torch.full_like(pos_raw, dummy))
            rx_pad.index_copy_(0, pos_pad, rx[perm])
            rw_pad.index_copy_(0, pos_pad, rw[perm])
            if cumulative_local_expert_recv_stats is not None:
                try:
                    cumulative_local_expert_recv_stats.add_(counts.to(cumulative_local_expert_recv_stats.dtype))
                except Exception:  # noqa: BLE001
                    pass
            if self.use_fp8_dispatch:
                import tile_kernels
                cast_kwargs = dict(fmt="e4m3", num_per_channels=32, round_sf=True,
                                   use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
                if self.lean_cast:
                    fp8_buf, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, hidden, dev)
                    gathered = rx_pad[pos_pad]
                    cast_x, cast_sf = tile_kernels.quant.per_token_cast(gathered, **cast_kwargs)
                    fp8_u8.index_copy_(0, pos_pad, cast_x.view(torch.uint8))
                    packed_sf.index_copy_(1, pos_pad, cast_sf.T)
                    recv_x = (fp8_buf.detach(), packed_sf.T.detach())
                else:
                    recv_x = tile_kernels.quant.per_token_cast(rx_pad, **cast_kwargs)
            else:
                recv_x = rx_pad
            meta = {"perm": perm, "mrecv": mrecv, "C": 0, "rtok": rtok, "src_of": src_of,
                    "pos_pad": pos_pad, "hidden": hidden, "t": t_tokens, "topk": topk, "n": n,
                    "m_pad_max": m_pad_max, "row_valid": row_valid, "x": rx_pad,
                    "dyn": True, "send_split": send_split, "recv_split": recv_split,
                    "send_tok": rows, "send_valid": valid_sorted}
            handle = StaticEPHandle(psum, meta, t_tokens, hidden, num_experts, world, self.rank)
            return _EventOverlap(recv_x, None, rw_pad, handle)
        return _AsyncDynHandle(ev, _finish)

    def _dispatch_prefill_dyn_serial(self, x_bf, idx, wts, topk, t_tokens, hidden, local_experts,
                              align, dev, num_experts, cumulative_local_expert_recv_stats):
        if self._dedup_is_on():
            return self._dispatch_prefill_dyn_dedup(x_bf, idx, wts, topk, t_tokens, hidden, local_experts,
                                                    align, dev, num_experts, cumulative_local_expert_recv_stats,
                                                    async_mode=False)
        world = self.world
        n = int(t_tokens) * int(topk)
        src_tok = torch.arange(t_tokens, device=dev, dtype=torch.int32).unsqueeze(1).expand(t_tokens, topk).reshape(-1)
        spec = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0).expand(t_tokens, topk).reshape(-1)
        valid = (idx >= 0) & (idx < int(num_experts))
        dest = torch.div(torch.where(valid, idx, torch.zeros_like(idx)).to(torch.int64), local_experts,
                         rounding_mode="floor")
        _ar_n = torch.arange(n, device=dev, dtype=torch.int64)
        dest = torch.where(valid.to(torch.bool), dest, _ar_n % int(world))
        order = _stable_argsort(dest, self.argsort_float)
        cnt = torch.zeros((world,), dtype=torch.int64, device=dev)
        cnt.scatter_add_(0, dest, torch.ones_like(dest))
        self._last_cnt_dev = cnt
        # 单次 host sync：把本地 cnt 与 all_gather 结果一起取回（prefill eager 允许，但尽量少 sync）
        gathered = [torch.empty((world,), dtype=torch.int64, device=dev) for _ in range(world)]
        dist.all_gather(gathered, cnt, group=self.group)
        _allv = torch.stack([cnt] + gathered, 0).cpu().tolist()
        send_split = [int(v) for v in _allv[0]]
        recv_split = [int(row[self.rank]) for row in _allv[1:]]
        total_send, total_recv = int(sum(send_split)), int(sum(recv_split))
        assert total_send == n
        payload = torch.zeros((n, hidden + 8), dtype=torch.bfloat16, device=dev)
        meta_i = torch.zeros((n, 4), dtype=torch.int32, device=dev)
        meta_i[:, 0] = -1
        rows = src_tok[order]
        valid_sorted = valid[order]
        send_rows = torch.where(valid_sorted.unsqueeze(1), x_bf[rows], torch.zeros_like(x_bf[rows]))
        payload[:, :hidden] = send_rows
        mm = torch.empty((n, 4), dtype=torch.int32, device=dev)
        mm[:, 0] = torch.where(valid_sorted, rows, torch.full_like(rows, -1))
        mm[:, 1] = spec[order]
        mm[:, 2] = torch.where(valid_sorted, idx[order], torch.full_like(idx[order], -1))
        mm[:, 3] = torch.where(valid_sorted, wts[order], torch.zeros_like(wts[order])).view(torch.int32)
        meta_i.index_copy_(0, torch.arange(n, device=dev, dtype=torch.int64), mm)
        payload[:, hidden:] = meta_i.view(torch.bfloat16)
        rp = torch.empty((total_recv, hidden + 8), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(rp, payload, output_split_sizes=recv_split,
                               input_split_sizes=send_split, group=self.group)
        rx = rp[:, :hidden]
        meta_r = rp[:, hidden:].contiguous().view(torch.int32)
        rtok, rslot, rexp = meta_r[:, 0], meta_r[:, 1], meta_r[:, 2]
        rw = meta_r[:, 3].contiguous().view(torch.float32)
        src_of = torch.arange(world, device=dev, dtype=torch.int32).repeat_interleave(
            torch.tensor(recv_split, dtype=torch.int64, device=dev))
        mrecv = total_recv
        lex = (rexp.to(torch.int64) - self.rank * local_experts)
        key = (lex * world + src_of.to(torch.int64)) * (t_tokens + 1) + rtok.to(torch.int64)
        perm = _stable_argsort(key, self.argsort_float)
        exp_sorted = lex[perm]
        exp_safe = exp_sorted.clamp_min(0)
        row_valid = rtok[perm] >= 0
        vcum = torch.cumsum(row_valid.to(torch.int64), 0) - row_valid.to(torch.int64)
        counts = torch.zeros((local_experts,), dtype=torch.int32, device=dev)
        counts.scatter_add_(0, exp_safe.to(torch.int32), row_valid.to(torch.int32))
        aligned = torch.div(counts + (align - 1), align, rounding_mode="floor") * align
        aligned = torch.where(counts > 0, aligned, torch.zeros_like(aligned))
        psum = torch.cumsum(aligned.to(torch.int64), 0).to(torch.int32)
        m_pad_max = max(int(local_experts) * align, int(psum[-1].item()))
        self.last_m_pad_max = m_pad_max
        self._m_pad_max_ref = m_pad_max
        m_rows = m_pad_max + 1
        if self.nozero:
            rx_pad = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=dev)
        else:
            rx_pad = torch.zeros((m_rows, hidden), dtype=torch.bfloat16, device=dev)
        rw_pad = torch.zeros((m_rows,), dtype=torch.float32, device=dev)
        starts = torch.cumsum(counts.to(torch.int64), 0) - counts.to(torch.int64)
        block_start = psum.to(torch.int64) - aligned.to(torch.int64)
        pos_raw = block_start[exp_safe] + (vcum - starts[exp_safe])
        dummy = m_pad_max
        pos_pad = torch.where(row_valid, pos_raw, torch.full_like(pos_raw, dummy))
        rx_pad.index_copy_(0, pos_pad, rx[perm])
        rw_pad.index_copy_(0, pos_pad, rw[perm])
        if cumulative_local_expert_recv_stats is not None:
            try:
                cumulative_local_expert_recv_stats.add_(counts.to(cumulative_local_expert_recv_stats.dtype))
            except Exception:  # noqa: BLE001
                pass
        if self.use_fp8_dispatch:
            import tile_kernels
            cast_kwargs = dict(fmt="e4m3", num_per_channels=32, round_sf=True,
                               use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
            if self.lean_cast:
                fp8_buf, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, hidden, dev)
                gathered = rx_pad[pos_pad]
                cast_x, cast_sf = tile_kernels.quant.per_token_cast(gathered, **cast_kwargs)
                fp8_u8.index_copy_(0, pos_pad, cast_x.view(torch.uint8))
                packed_sf.index_copy_(1, pos_pad, cast_sf.T)
                recv_x = (fp8_buf.detach(), packed_sf.T.detach())
            else:
                recv_x = tile_kernels.quant.per_token_cast(rx_pad, **cast_kwargs)
        else:
            recv_x = rx_pad
        meta = {"perm": perm, "mrecv": mrecv, "C": 0, "rtok": rtok, "src_of": src_of,
                "pos_pad": pos_pad, "hidden": hidden, "t": t_tokens, "topk": topk, "n": n,
                "m_pad_max": m_pad_max, "row_valid": row_valid, "x": rx_pad,
                "dyn": True, "send_split": send_split, "recv_split": recv_split,
                "send_tok": rows, "send_valid": valid_sorted}
        handle = StaticEPHandle(psum, meta, t_tokens, hidden, num_experts, world, self.rank)
        return _EventOverlap(recv_x, None, rw_pad, handle)

    def _combine_dyn(self, x, handle):
        if not getattr(self, "async_comm", False):
            return self._combine_dyn_serial(x, handle)

        meta = handle.meta
        dev = x.device
        hidden = meta["hidden"]
        mrecv = meta["mrecv"]
        x = x.to(torch.bfloat16)
        gather = x[meta["pos_pad"]]
        if self.nozero:
            rev = torch.empty((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        else:
            rev = torch.zeros((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        rev[meta["perm"]] = gather
        tok = torch.zeros((mrecv,), dtype=torch.int32, device=dev)
        tok[meta["perm"]] = meta["rtok"][meta["perm"]]
        back = torch.empty((mrecv, hidden + 2), dtype=torch.bfloat16, device=dev)
        back[:, :hidden] = rev
        back[:, hidden:] = tok.unsqueeze(1).view(torch.bfloat16)
        n_out = int(sum(meta["send_split"]))
        out = torch.empty((n_out, hidden + 2), dtype=torch.bfloat16, device=dev)
        def _submit():
            dist.all_to_all_single(out, back, output_split_sizes=meta["send_split"],
                                   input_split_sizes=meta["recv_split"], group=self.group)
        ev = self._submit_on_comm_stream(_submit)
        def _finish():
            torch.npu.current_stream().wait_event(ev)
            contrib = out[:, :hidden]
            y = torch.zeros((meta["t"], hidden), dtype=torch.bfloat16, device=dev)
            sv = meta["send_valid"]
            st = meta["send_tok"]
            y.index_add_(0, st[sv].to(torch.int64), contrib[sv])
            return _EventOverlap(y, None)
        return _AsyncDynHandle(ev, _finish)

    def _combine_dyn_serial(self, x, handle):
        meta = handle.meta
        dev = x.device
        hidden = meta["hidden"]
        mrecv = meta["mrecv"]
        x = x.to(torch.bfloat16)
        gather = x[meta["pos_pad"]]
        if self.nozero:
            rev = torch.empty((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        else:
            rev = torch.zeros((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        rev[meta["perm"]] = gather
        tok = torch.zeros((mrecv,), dtype=torch.int32, device=dev)
        tok[meta["perm"]] = meta["rtok"][meta["perm"]]
        back = torch.empty((mrecv, hidden + 2), dtype=torch.bfloat16, device=dev)
        back[:, :hidden] = rev
        back[:, hidden:] = tok.unsqueeze(1).view(torch.bfloat16)
        n_out = int(sum(meta["send_split"]))
        out = torch.empty((n_out, hidden + 2), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(out, back, output_split_sizes=meta["send_split"],
                               input_split_sizes=meta["recv_split"], group=self.group)
        contrib = out[:, :hidden]
        y = torch.zeros((meta["t"], hidden), dtype=torch.bfloat16, device=dev)
        sv = meta["send_valid"]
        st = meta["send_tok"]
        y.index_add_(0, st[sv].to(torch.int64), contrib[sv])
        return _EventOverlap(y, None)

    # ------------------------------------------------------------------ combine
    def combine(self, x: torch.Tensor, handle: StaticEPHandle, num_sms: int = 0,
                bias: torch.Tensor | None = None, previous_event=None,
                async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                defer_epilogue: bool = False, **kwargs: Any) -> _EventOverlap:
        meta = handle.meta
        dev = x.device
        perm, mrecv = meta["perm"], meta["mrecv"]
        if meta.get("dyn"):
            return self._combine_dyn(x, handle)
        hidden, C = meta["hidden"], meta["C"]
        x = x.to(torch.bfloat16)
        gather = x[meta["pos_pad"]]                      # 有效行（按 pad 顺序）
        # perm 是 mrecv 行的置换，rev[perm] = gather 会写满所有行：用 empty 省一次 memset
        # （NOZERO=0 时保留旧版 zeros 语义，便于回退对拍）。
        if self.nozero:
            rev = torch.empty((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        else:
            rev = torch.zeros((mrecv, hidden), dtype=torch.bfloat16, device=dev)
        rev[perm] = gather
        if self.kernel_trim:
            # K3: perm 是置换 => tok[perm]=rtok[perm] 恒等于 tok=rtok；contiguous 为后续 view(bf16)
            tok = meta["rtok"].contiguous()
        else:
            tok = torch.zeros((mrecv,), dtype=torch.int32, device=dev)
            tok[perm] = meta["rtok"][perm]
        # 回传与接收同序（recv 顺序即 peer rank 顺序的等长块）；mrecv 行全部被填写。
        if self.nozero:
            back = torch.empty((self.world * C, hidden + 2), dtype=torch.bfloat16, device=dev)
        else:
            back = torch.zeros((self.world * C, hidden + 2), dtype=torch.bfloat16, device=dev)
        n_valid = tok.numel()
        back[:n_valid, :hidden] = rev
        back[:n_valid, hidden:] = tok.unsqueeze(1).view(torch.bfloat16)
        out = self._a2a(back)
        if self.kernel_trim:
            # K3: otok 直接 int32 视图取 meta 列，去掉 Slice+contiguous 的 ViewCopy
            otok = out.view(torch.int32)[:, hidden // 2].reshape(-1)
        else:
            otok = out[:, hidden:].contiguous().view(torch.int32).reshape(-1)
        y = torch.zeros((meta["t"], hidden), dtype=torch.bfloat16, device=dev)
        row_ok = otok >= 0
        # masked_fill 而不是 “NaN * 0”：padding 行/未初始化行即使是 NaN 也不会污染正常行。
        contrib = out[:, :hidden].masked_fill((~row_ok).unsqueeze(1), 0.0)
        y.index_add_(0, otok.clamp_min(0).to(torch.int64), contrib)
        if bias is not None:
            y = y + bias
        return _EventOverlap(y, None)

    # ------------------------------------------------------ async comm（staged）
    def _submit_a2a_async(self, out, inp):
        """在独立 comm stream 提交 a2a；调用方用 handle.current_stream_wait() 延迟等待。"""
        assert self._async_a2a is not None
        return self._async_a2a.submit(out, inp)
