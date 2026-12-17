# -*- coding: utf-8 -*-
"""ub950 (2026-12-09): UBMemEPBuffer v2 -- EP8 on a 2 x 4-card Ascend 950PR box whose public HDK cannot bring
up HCOMM UB jetties.

Two-level transport:
  * intra-board (4 cards, one UB plane): every rank registers a large `aclrtMalloc` symmetric buffer over a
    board-local HCCL UB_MEM channel (deep_ep._C.ub_ep_acquire). Token rows are staged in local UB by the
    MTE2/MTE3 multi-segment copy kernel (deep_ep/include/deep_ep/impls/comm/ub_copy.hpp) and written straight
    into the destination rank's symmetric buffer window, followed by a graph-safe device-side epoch fence
    (ub_signal_auto / ub_wait_auto: monotonic flag compare, epoch counter in device memory).
  * cross-board (twin ranks r <-> r ^ board_size): rows ride on the full 8-rank EP group via
    `all_to_all_single` with explicit sparse splits (only the twin slot is non-zero). Every such exchange is a
    globally ordered collective (prevents cross-layer pairing races and keeps all 8 ranks in lockstep) and is
    static-shape in the decode path, so NPU graph capture works.

Two data paths:
  * static decode path (decode call / NPU graph capture): fully device-only, no `.item()` / `.cpu()` /
    `nonzero`, fixed per-(source, destination) capacity C_bd inside region A/B, masked padding rows, fp8
    re-quantisation via persistent lean-cast buffers. Shapes depend only on T (= x.shape[0]) and constructor
    parameters. This is the graph-capturable path used by decode.
  * dynamic prefill path (eager): host-known exact counts exchange once per dispatch; region A/B blocks are
    packed with dynamic prefix offsets so arbitrary routing skew (e.g. many identical long prompts) can never
    overflow a per-destination bucket. Transfers still use the fast UB copy kernel and async D2D pull-ins.

Row layouts (bf16 elements; M = UBMemEPBuffer._row_len(hidden); the tail 8 bf16 = four int32 slots):
  dispatch row  : [ payload (hidden) | out_slot i32 | lex (board-local expert) i32 | weight f32 | origin i32 ]
  combine back  : [ y (hidden)           | out_slot i32 | origin i32                     | valid i32  | 0 ]
lex < 0 marks an unused/padding row (origin=1 handoff rows for the twin keep lex >= 0).

Symmetric buffer layout (rows of M bf16, byte offset = row * M * 2):
  rows [0, capA)                 region A (dispatch inbox)
      static : S source blocks of C_bd rows each (A[src][pos])
      dynamic: S source blocks of exact sizes, packed from row 0 (prefix offsets from the count matrix)
  rows [capA, capA + capB)       region B (combine inbox), same block schemes
  rows [capA + capB, +8)         completion flags (one 64-byte epoch slot per source brank)

Capacity sizing (constructor num_max_tokens_per_rank * num_topk = n_max):
  static decode : per-(src, dst) C_bd from per-T capacity tiers (T<=4: 6*sigma+16, T<=16: 8*sigma+32,
                  T<=32: 8*sigma+80, T>32: exact 2*T*K) clipped to 2*T*K; explicit
                  UB950_EP_CAP_SIGMA/MARGIN env keeps the legacy global pair.
  dynamic       : capA = num_ranks * n_max (worst-case entries bound to one rank),
                  capB = num_boards * n_max (own + twin-forwarded rows bound).
"""
from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.distributed as dist

from .ep import EPBuffer, EPHandle
from ..utils.event import EventOverlap, EventHandle


# W1 one-pass direct-write combine (isolated Python prototype; default off).
_UB950_EP_COMBINE_DIRECT_ENV = 'UB950_EP_COMBINE_DIRECT'
_DIRECT_MAX_SLOTS = 192
_DIRECT_SLOT_META_BYTES = 64
_DIRECT_WAIT_MAX_SPINS = 2000000000
_DIRECT_TN_KERNELS = (
    'ub_tn_direct_dispatch_sender',
    'ub_tn_direct_dispatch_expand',
    'ub_direct_back_meta',
    'ub_tn_combine_direct',
    'ub_tn_relay_reduce',
    'ub_tn_combine_final_direct',
    'ub_direct_error_scan',
)


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ('', '0', 'false', 'no', 'off')


def _combine_direct_env_enabled() -> bool:
    return _env_flag_enabled(_UB950_EP_COMBINE_DIRECT_ENV, False)


def _ub_row_len(hidden: int) -> int:
    return (int(hidden) + 8 + 255) // 256 * 256


def _direct_sym_layout(hidden: int, capA: int, capB: int, tail_rows: int = 8,
                       n_max: int = _DIRECT_MAX_SLOTS) -> dict:
    """Pure host-side layout for the W1 direct inbox appended after the old sym tail."""
    H = int(hidden)
    M = _ub_row_len(H)
    row_bytes = M * 2
    slot_stride = H * 2 + _DIRECT_SLOT_META_BYTES
    ext_off = ((H * 2 + 16 + 63) // 64) * 64
    base_bytes = (int(capA) + int(capB) + int(tail_rows)) * row_bytes
    direct_base = (base_bytes + 63) // 64 * 64
    local_bytes = int(n_max) * slot_stride
    relay_bytes = int(n_max) * slot_stride
    raw_direct_bytes = local_bytes + relay_bytes
    direct_rows = (raw_direct_bytes + row_bytes - 1) // row_bytes
    direct_bytes = direct_rows * row_bytes
    return dict(H=H, M=M, row_bytes=row_bytes, slot_stride=slot_stride, ext_off=ext_off,
                ext_end=ext_off + _DIRECT_SLOT_META_BYTES, n_max=int(n_max),
                base_bytes=base_bytes, direct_base=direct_base,
                local_bytes=local_bytes, relay_bytes=relay_bytes,
                raw_direct_bytes=raw_direct_bytes, direct_rows=direct_rows,
                direct_bytes=direct_bytes, local_off=direct_base,
                relay_off=direct_base + local_bytes,
                total_bytes=direct_base + direct_bytes,
                old_rows=int(capA) + int(capB) + int(tail_rows),
                new_rows=int(capA) + int(capB) + int(tail_rows) + direct_rows)


class _DummyEvent:
    """Placeholder for capture(): our comms are synchronous on the current stream."""

    def __init__(self) -> None:
        self.event = None

    def current_stream_wait(self, *args: Any, **kwargs: Any) -> None:
        return None


class _SyncOverlap(EventOverlap):
    """EventOverlap whose work is on the current stream; yields the stored result tuple."""

    def __init__(self, *result: Any) -> None:
        super().__init__(event=None)
        self._result = result

    def current_stream_wait(self, release_handle: bool = False) -> Any:
        return self._result

    def wait(self) -> Any:
        return self._result


class UBMemEPHandle(EPHandle):
    """Duck-typed EPHandle: routed_experts_forward only needs `psum_num_recv_tokens_per_expert`."""

    def __init__(self, psum: torch.Tensor, meta: dict) -> None:
        self.psum_num_recv_tokens_per_expert = psum
        self.meta = meta


def stat_capacity(num_rows: int, num_buckets: int, sigma: float = 6.0, margin: int = 16) -> int:
    """Per-bucket capacity for `num_rows` independent uniform assignments (Binomial tail bound), clipped to num_rows."""
    if num_rows <= 0:
        return 1
    p = 1.0 / num_buckets
    mean = num_rows * p
    std = math.sqrt(num_rows * p * (1.0 - p))
    return int(min(num_rows, max(1, math.ceil(mean + sigma * std) + margin)))


class UBMemEPBuffer:
    _NBLOCKS = 56          # vector cores on 950PR (28 AI cores x 2)
    # Per-T static decode capacity tiers: (max_T_inclusive, sigma, margin, tier_name).
    # T is per-rank decode batch (x.shape[0]), i.e. the graph bucket shape.
    # cap768c: T<=4 CAP6; 5<=T<=8 default; 9<=T<=16 default40; 17<=T<=32 margin124.
    # T=8 stays default (CAP6 at T=8 overflowed, rank2 capacity=2, C=48).
    # default40 at T=16 gives C=101/m_recv=404 (covers observed diverse real-model parity
    # bucket peak 93+1=94 with 7 rows headroom; statistical margin, not worst-case 2n=192).
    # margin124 at T=32 gives C=224/m_recv=896 (kMaxRecv=896/out_pack=45056 B/static budget
    # 160 KiB; covers observed diverse parity bucket peak 192+1=193 with 31 rows headroom;
    # still a statistical margin, not the 2n=384 worst case).
    _CAP_POLICY_TIERS = ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124'))

    def __init__(self, group: dist.ProcessGroup, num_max_tokens_per_rank: int = 0, hidden: int = 0, num_topk: int = 0,
                 use_fp8_dispatch: bool = False, allow_hybrid_mode: bool = True, allow_multiple_reduction: bool = True,
                 explicitly_destroy: bool = False, **kwargs: Any) -> None:
        assert allow_multiple_reduction, 'Ascend requires allow_multiple_reduction=True'
        self.group = group
        self.rank_idx = group.rank()
        self.num_ranks = group.size()
        assert self.num_ranks % 2 == 0 and self.num_ranks >= 2, 'UBMemEPBuffer needs an even EP size'
        self.num_boards = 2
        self.board_size = self.num_ranks // self.num_boards          # cards per UB board
        self.board = self.rank_idx // self.board_size
        self.brank = self.rank_idx % self.board_size
        self.twin_rank = self.rank_idx ^ self.board_size             # same slot on the other board
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.hidden = int(hidden)
        self.num_topk = int(num_topk)
        self.use_fp8_dispatch = bool(use_fp8_dispatch)
        self.explicitly_destroy = explicitly_destroy
        self.destroyed = False
        self.num_bytes = self.get_buffer_size_hint(group, self.num_max_tokens_per_rank, self.hidden, self.num_topk)
        self.deterministic = False
        self.allow_hybrid_mode = allow_hybrid_mode
        self.allow_multiple_reduction = allow_multiple_reduction
        self.prefer_overlap_with_compute = True
        self.runtime = None
        self.context = None

        self._cap_sigma = float(os.environ.get('UB950_EP_CAP_SIGMA', '8.0'))
        self._cap_margin = int(os.environ.get('UB950_EP_CAP_MARGIN', '32'))
        cap_policy = os.environ.get('UB950_EP_CAP_POLICY', '').strip().lower()
        if not cap_policy:
            # Backward compatible: explicitly setting sigma/margin env keeps legacy global behavior
            # (existing experiment scripts); otherwise use the per-T table.
            cap_policy = 'legacy' if ('UB950_EP_CAP_SIGMA' in os.environ or 'UB950_EP_CAP_MARGIN' in os.environ) else 'tiered'
        assert cap_policy in ('tiered', 'legacy'), cap_policy
        self._cap_policy = cap_policy
        self._watch_overflow = os.environ.get('UB950_EP_OVERFLOW_WATCH', '1').lower() not in ('0', 'false', 'no', 'off')

        from torch_npu._C._distributed_c10d import ProcessGroupHCCL

        # Board-local HCCL subgroups, created + warmed one by one (interleaved rule for the 4P+4P box: never
        # pre-create every group before the first collective). Cross-board traffic uses the caller's full EP
        # group (sparse-split all_to_all_single), so no twin subgroups are created.
        S = self.board_size
        self.board_group = None
        for b in range(self.num_boards):
            ranks = list(range(b * S, (b + 1) * S))
            opt = ProcessGroupHCCL.Options()
            g = dist.new_group(ranks, backend='hccl', pg_options=opt)
            if self.board == b:
                dist.all_reduce(torch.zeros(1, dtype=torch.float32, device='npu'), group=g)
                self.board_group = g
        torch.npu.synchronize()

        self._board_comm_name = self.board_group._get_backend(torch.device('npu')).get_hccl_comm_name(self.brank)
        self._sym_tag_base = 'ubep/%s/%d' % (self._board_comm_name, int(os.getpid()))
        self._tag_seq = 0
        self._sym_ptr = 0
        self._sym_tag: str | None = None
        self._sym_M = 0
        self._sym_hidden = 0
        self._capA = 0
        self._capB = 0
        self._flags_off = 0
        self._peer_ptrs_dev: torch.Tensor | None = None
        self._epoch: torch.Tensor | None = None
        self._cap_over: torch.Tensor | None = None
        self._pad_over: torch.Tensor | None = None
        self._seg_dst_rank: torch.Tensor | None = None
        self._bad_combine: torch.Tensor | None = None
        self._bad_wait: torch.Tensor | None = None
        self._direct_alloc = False
        self._direct_base = 0
        self._direct_bytes = 0
        self._direct_local_off = 0
        self._direct_relay_off = 0
        self._direct_slot_stride = 0
        self._direct_n_max = _DIRECT_MAX_SLOTS
        self._direct_ext_off = 0
        self._direct_guard_reason = ''
        self._sym_base_bytes = 0
        self._sym_bytes = 0
        self._static_cache: dict = {}
        self._cast_bufs: dict = {}
        self.last_n = 0
        self.last_capacity = 0
        self.last_m_recv = 0
        self.last_m_pad_max = 0
        self.last_cap_tier = ''
        self.last_fast_tn = False
        self._dyn_cache: dict = {}

        self._overlap_enabled = os.environ.get('UB950_EP_OVERLAP', '1').lower() not in ('0', 'false', 'no', 'off')
        if self._overlap_enabled:
            self._side_stream = torch.npu.Stream()
            # Event ring: each combine call inside one captured graph gets distinct fork/join events so graph
            # edge resolution is unambiguous across layers/replays (256 > max layers per graph).
            self._ev_routed_pool = [torch.npu.Event() for _ in range(256)]
            self._ev_comb_pool = [torch.npu.Event() for _ in range(256)]
            self._ev_pos = 0
        else:
            self._side_stream = None
            self._ev_routed_pool = None
            self._ev_comb_pool = None
            self._ev_pos = 0

        if self.hidden > 0 and self.num_topk > 0 and self.num_max_tokens_per_rank > 0:
            if _combine_direct_env_enabled():
                direct_plan = self._plan_direct_sym(self.hidden)
                if direct_plan.get('ok'):
                    self._alloc_sym(self.hidden, torch.device('npu'),
                                    extra_bytes=int(direct_plan['direct_bytes']))
                    self._enable_direct_sym(torch.device('npu'), direct_plan)
                else:
                    self._direct_guard_reason = str(direct_plan.get('reason', 'direct_guard_failed'))
                    self._alloc_sym(self.hidden, torch.device('npu'))
                    if os.environ.get('UB_EP_DEBUG'):
                        print('[ub_ep][r%d] direct disabled: %s' % (
                            self.rank_idx, self._direct_guard_reason), flush=True)
            else:
                self._alloc_sym(self.hidden, torch.device('npu'))

    # ------------------------------------------------------------------ buffer management
    @staticmethod
    def get_buffer_size_hint(group: dist.ProcessGroup, num_max_tokens_per_rank: int, hidden: int, num_topk: int = 0,
                             use_fp8_dispatch: bool = False, allow_hybrid_mode: bool = True,
                             allow_multiple_reduction: bool = True, **kwargs: Any) -> int:
        world = group.size() if hasattr(group, 'size') else int(kwargs.get('world_size', 8))
        n = max(1, int(num_max_tokens_per_rank)) * max(1, int(num_topk))
        return 8 * world * n * (2 * int(hidden) + 64) + (64 << 20)

    def get_theoretical_num_sms(self, num_experts: int = 0, num_topk: int = 0, *a: Any, **kw: Any) -> int:
        return self._NBLOCKS

    def get_theoretical_num_qps(self, num_sms: int = 0) -> int:
        return 1

    def capture(self) -> _DummyEvent:
        return _DummyEvent()

    def reset(self) -> None:
        return None

    def destroy(self) -> None:
        from deep_ep import _C
        if self._sym_tag is not None:
            try:
                _C.ub_ep_release(self._sym_tag)
            except Exception:  # noqa: BLE001
                pass
        if self._sym_ptr:
            try:
                _C.ub_ep_free(self._sym_ptr)
            except Exception:  # noqa: BLE001
                pass
        self._sym_ptr = 0
        self._sym_tag = None
        self._peer_ptrs_dev = None
        self._epoch = None
        self._bad_combine = None
        self._bad_wait = None
        self._direct_alloc = False
        self._direct_base = 0
        self._direct_bytes = 0
        self._static_cache.clear()
        self._cast_bufs.clear()
        self._dyn_cache.clear()
        self.destroyed = True

    def _alloc_sym(self, hidden: int, dev: torch.device, extra_bytes: int = 0) -> None:
        """Allocate the symmetric buffer once with worst-case-safe capacity for the dynamic path.

        The buffer is allocated with aclrtMalloc (huge pages) rather than from the torch NPU caching allocator:
        HCOMM's UB_MEM endpoint registration calls rtSetIpcMemoryName on it, which was observed to fail (rc
        507899) for large torch-allocator segments inside the engine process.
        """
        from deep_ep import _C
        S, W = self.board_size, self.num_ranks
        M = self._row_len(hidden)
        n_max = max(1, self.num_max_tokens_per_rank * max(1, self.num_topk))
        capA = W * n_max
        capB = self.num_boards * n_max
        num_rows = capA + capB + 8
        num_bytes = num_rows * M * 2
        self._sym_base_bytes = num_bytes
        self._direct_base = 0
        self._direct_bytes = 0
        if extra_bytes:
            assert extra_bytes > 0 and extra_bytes % 64 == 0, extra_bytes
            direct_base = (num_bytes + 63) // 64 * 64
            num_bytes = direct_base + extra_bytes
            self._direct_base = direct_base
            self._direct_bytes = extra_bytes
        self._sym_bytes = num_bytes
        sym_ptr = int(_C.ub_ep_alloc(num_bytes, True))
        torch.npu.synchronize()
        self._tag_seq += 1
        tag = '%s/%d' % (self._sym_tag_base, self._tag_seq)
        peer_ptrs = [int(x) for x in _C.ub_ep_acquire(self._board_comm_name, sym_ptr, num_bytes, self.brank, S,
                                                      tag, True)]
        assert len(peer_ptrs) == S and all(peer_ptrs), peer_ptrs
        torch.npu.synchronize()
        self._sym_ptr, self._sym_tag = sym_ptr, tag
        self._sym_M, self._sym_hidden = M, hidden
        self._capA, self._capB = capA, capB
        self._flags_off = (capA + capB) * M * 2
        # Count metadata area lives right after the S 64-byte flag slots in the trailing 8-row metadata region.
        # Each source writes its S destination counts as one 64-byte block per peer (counts-validity mask for the
        # static path's fixed capacity blocks).
        assert 64 * (2 * self.board_size) <= 8 * M * 2, (self.board_size, M)
        self._meta_off = self._flags_off + 64 * self.board_size
        self._peer_ptrs_dev = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        self._epoch = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._cap_over = torch.zeros((), dtype=torch.int64, device=dev)
        self._pad_over = torch.zeros((), dtype=torch.int32, device=dev)
        # Corrupt/out-of-range slot metadata count (dynamic/static). Kept as a device scalar
        # so graph replay never syncs; check_capacity_overflow() raises when nonzero.
        self._bad_meta = torch.zeros((), dtype=torch.int64, device=dev)
        self._seg_dst_rank = torch.arange(S, dtype=torch.int64, device=dev)
        _C.ub_ep_prewarm()
        if (os.environ.get('UB950_EP_FAST', '1').lower() not in ('0', 'false', 'no', 'off')
                and os.environ.get('UB950_EP_FAST_TN', '1').lower() not in ('0', 'false', 'no', 'off')):
            _C.ub_ep_prewarm_tn()
        if os.environ.get('UB_EP_DEBUG'):
            print('[ub_ep][r%d] sym alloc: rows=%d bytes=%d capA=%d capB=%d M=%d' % (
                self.rank_idx, num_rows, num_bytes, capA, capB, M), flush=True)

    def _plan_direct_sym(self, hidden: int) -> dict:
        from deep_ep import _C
        H = int(hidden)
        W, S, D = self.num_ranks, self.board_size, self.num_boards
        M = self._row_len(H)
        n_cap = max(1, self.num_max_tokens_per_rank * max(1, self.num_topk))
        capA = W * n_cap
        capB = D * n_cap
        lay = _direct_sym_layout(H, capA, capB, tail_rows=8, n_max=_DIRECT_MAX_SLOTS)

        def _bad(reason: str) -> dict:
            d = dict(lay)
            d.update(ok=False, reason=reason, capA=capA, capB=capB)
            return d

        if H <= 0 or H % 128 != 0:
            return _bad('H%128!=0')
        if S <= 0 or S > 8:
            return _bad('board_size_out_of_range')
        if lay['slot_stride'] % 64 != 0 or lay['local_bytes'] % 64 != 0 or lay['relay_bytes'] % 64 != 0:
            return _bad('slot_alignment')
        if lay['ext_off'] % 64 != 0 or lay['ext_end'] > lay['row_bytes']:
            return _bad('dispatch_extension_does_not_fit')
        flags_off = (capA + capB) * M * 2
        meta_off = flags_off + 64 * S
        if lay['direct_base'] % 64 != 0 or lay['direct_base'] < meta_off + 64 * S:
            return _bad('direct_base_overlap_with_meta')
        if lay['local_off'] + lay['local_bytes'] > lay['relay_off']:
            return _bad('local_relay_overlap')
        if lay['relay_off'] + lay['relay_bytes'] > lay['total_bytes']:
            return _bad('relay_out_of_region')
        missing = [name for name in _DIRECT_TN_KERNELS if not hasattr(_C, name)]
        if missing:
            return _bad('missing_C_kernels:' + ','.join(missing))
        d = dict(lay)
        d.update(ok=True, reason='', capA=capA, capB=capB, flags_off=flags_off, meta_off=meta_off)
        return d

    def _enable_direct_sym(self, dev: torch.device, plan: dict) -> None:
        assert int(plan['direct_base']) == self._direct_base, (plan['direct_base'], self._direct_base)
        assert int(plan['direct_bytes']) == self._direct_bytes, (plan['direct_bytes'], self._direct_bytes)
        assert self._sym_bytes == int(plan['total_bytes'])
        self._direct_alloc = True
        self._direct_local_off = int(plan['local_off'])
        self._direct_relay_off = int(plan['relay_off'])
        self._direct_slot_stride = int(plan['slot_stride'])
        self._direct_n_max = int(plan['n_max'])
        self._direct_ext_off = int(plan['ext_off'])
        self._direct_guard_reason = ''
        self._bad_combine = torch.zeros((), dtype=torch.int64, device=dev)
        self._bad_wait = torch.zeros((), dtype=torch.int64, device=dev)

    @staticmethod
    def _direct_cache_guard(T: int, K: int, H: int, M: int, n: int, m_recv: int, E_r: int,
                            S: int, n_slot_max: int = _DIRECT_MAX_SLOTS) -> tuple[bool, str]:
        if T <= 1:
            return False, 't1_deferred'
        if T > 64:
            return False, 'T>64'
        if K <= 0 or H <= 0:
            return False, 'bad_shape'
        if H % 128 != 0:
            return False, 'H%128!=0'
        if M != _ub_row_len(H):
            return False, 'M_mismatch'
        if n <= 0 or n != T * K:
            return False, 'n!=T*K'
        if n > n_slot_max:
            return False, 'n>direct_slots'
        if m_recv <= 0 or m_recv > 896 or m_recv % 4 != 0:
            return False, 'm_recv_out_of_range'
        if E_r <= 0 or E_r > 128:
            return False, 'E_r_out_of_range'
        if S <= 0 or S > 8:
            return False, 'S_out_of_range'
        slot_stride = H * 2 + _DIRECT_SLOT_META_BYTES
        if slot_stride % 64 != 0:
            return False, 'slot_stride_alignment'
        ext_off = ((H * 2 + 16 + 63) // 64) * 64
        if ext_off + _DIRECT_SLOT_META_BYTES > M * 2:
            return False, 'dispatch_extension_does_not_fit'
        if T > H // 2:
            return False, 'status_row_capacity'
        return True, ''

    def _attach_direct_cache(self, dev: torch.device, c: dict) -> None:
        if not self._direct_alloc or not _combine_direct_env_enabled():
            return
        if not c.get('fast_tn'):
            return
        T, K, H, M, n = int(c['T']), int(c['K']), int(c['H']), int(c['M']), int(c['n'])
        m_recv, E_r, S = int(c['m_recv']), int(c['E_r']), int(c['S'])
        ok, reason = self._direct_cache_guard(T, K, H, M, n, m_recv, E_r, S, self._direct_n_max)
        if ok and int(S) != int(self.board_size):
            ok, reason = False, 'S!=board_size'
        if ok and int(H) != int(self.hidden):
            ok, reason = False, 'H!=hidden'
        if ok and (self._direct_slot_stride != H * 2 + _DIRECT_SLOT_META_BYTES
                   or int(M) != _ub_row_len(H)):
            ok, reason = False, 'layout_mismatch'
        if not ok:
            c['direct_ready'] = False
            c['direct_guard_reason'] = reason
            if os.environ.get('UB_EP_DEBUG'):
                print('[ub_ep][r%d] direct cache T=%d disabled: %s' % (self.rank_idx, T, reason), flush=True)
            return
        relay_part = torch.zeros((T + 1, H), dtype=torch.float32, device=dev)
        remote_part = torch.zeros((T + 1, H), dtype=torch.float32, device=dev)
        c['relay_part'] = relay_part
        c['remote_part'] = remote_part
        c['relay_status_row'] = relay_part[T]
        c['remote_status_row'] = remote_part[T]
        c['status'] = relay_part[T].view(torch.int64)[:T]
        c['remote_status'] = remote_part[T].view(torch.int64)[:T]
        c['route_kind'] = torch.zeros((n,), dtype=torch.uint8, device=dev)
        c['twin_need'] = torch.zeros((n,), dtype=torch.uint8, device=dev)
        c['rid_back'] = torch.zeros((m_recv,), dtype=torch.int32, device=dev)
        c['kind_back'] = torch.zeros((m_recv,), dtype=torch.int32, device=dev)
        c['token_err'] = torch.zeros((T,), dtype=torch.int32, device=dev)
        c['relay_err'] = torch.zeros((T,), dtype=torch.int32, device=dev)
        c['bad_route'] = torch.zeros((m_recv,), dtype=torch.int32, device=dev)
        c['bad_combine'] = self._bad_combine
        c['bad_wait'] = self._bad_wait
        c['direct_splits'] = self._twin_splits(T + 1)
        c['direct_local_off'] = self._direct_local_off
        c['direct_relay_off'] = self._direct_relay_off
        c['direct_slot_stride'] = self._direct_slot_stride
        c['direct_ext_off'] = self._direct_ext_off
        c['direct_ready'] = True
        c['direct_guard_reason'] = ''

    def _maybe_attach_direct_cache(self, dev: torch.device, c: dict) -> None:
        if self._direct_alloc and _combine_direct_env_enabled():
            self._attach_direct_cache(dev, c)

    def _direct_meta_ready(self, c: dict) -> bool:
        return (_combine_direct_env_enabled() and self._direct_alloc
                and self._bad_combine is not None and c.get('direct_ready') is True)

    def _direct_combine_ready(self, meta: dict, c: dict) -> bool:
        return bool(meta.get('direct') is True and self._direct_meta_ready(c))

    def _require_sym(self, hidden: int, dev: torch.device) -> int:
        if not self._sym_ptr:
            self._alloc_sym(hidden, dev)
        assert self._row_len(hidden) == self._sym_M, 'UBMemEPBuffer hidden size mismatch'
        return self._sym_M

    def check_capacity_overflow(self, raise_on_overflow: bool = False, reset: bool = False) -> dict:
        info = {'capacity': 0, 'pad': 0, 'bad_meta': 0, 'bad_combine': 0, 'bad_wait': 0}
        if self._cap_over is not None:
            info['capacity'] = int(self._cap_over.item())
            info['pad'] = int(self._pad_over.item())
            info['bad_meta'] = int(self._bad_meta.item())
            if self._bad_combine is not None:
                info['bad_combine'] = int(self._bad_combine.item())
            if self._bad_wait is not None:
                info['bad_wait'] = int(self._bad_wait.item())
        if raise_on_overflow and (info['capacity'] > 0 or info['pad'] > 0 or info['bad_meta'] > 0
                                  or info['bad_combine'] > 0 or info['bad_wait'] > 0):
            raise RuntimeError('UBMemEPBuffer capacity/pad/metadata overflow: %s' % info)
        if reset and self._cap_over is not None:
            self._cap_over.zero_()
            self._pad_over.zero_()
            self._bad_meta.zero_()
            if self._bad_combine is not None:
                self._bad_combine.zero_()
            if self._bad_wait is not None:
                self._bad_wait.zero_()
        return info

    def capacity_report(self) -> dict:
        rep = {'cap_policy': self._cap_policy,
               'cap_tiers': [list(t) for t in self._CAP_POLICY_TIERS],
               'cap_sigma': self._cap_sigma, 'cap_margin': self._cap_margin, 'watch_overflow': self._watch_overflow,
               'last_cap_tier': self.last_cap_tier, 'last_fast_tn': self.last_fast_tn,
               'num_max_tokens_per_rank': self.num_max_tokens_per_rank, 'hidden': self.hidden,
               'num_topk': self.num_topk, 'capA': self._capA, 'capB': self._capB,
               'last_n': self.last_n, 'last_capacity': self.last_capacity, 'last_m_recv': self.last_m_recv,
               'last_m_pad_max': self.last_m_pad_max}
        if self._direct_base or self._direct_guard_reason:
            rep.update({'direct_base': self._direct_base, 'direct_bytes': self._direct_bytes,
                        'direct_slot_stride': self._direct_slot_stride, 'direct_n_max': self._direct_n_max,
                        'direct_guard_reason': self._direct_guard_reason})
        return rep

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _row_len(hidden: int) -> int:
        """bf16 elements per row: payload + 8-bf16 slot tail, rounded up to 512 bytes (64-byte multiple required
        by UB_MEM remote writes; 512 B alignment for sector behaviour)."""
        return (hidden + 8 + 255) // 256 * 256

    @staticmethod
    def _pack4(x_rows: torch.Tensor, s0: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor,
               s3: torch.Tensor) -> torch.Tensor:
        """[n, H] bf16 + four int32-compatible slot vectors -> [n, M] bf16 (M = _row_len(H))."""
        n, H = int(x_rows.shape[0]), int(x_rows.shape[1])
        M = UBMemEPBuffer._row_len(H)
        dev = x_rows.device
        out = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
        if n:
            out[:, :H] = x_rows
            slots = torch.empty((n, 4), dtype=torch.int32, device=dev)
            slots[:, 0] = s0.to(torch.int32)
            slots[:, 1] = s1.to(torch.int32)
            slots[:, 2] = s2.contiguous().view(torch.int32).reshape(n) if s2.dtype == torch.float32 else s2.to(torch.int32)
            slots[:, 3] = s3.to(torch.int32)
            out[:, H:H + 8] = slots.view(torch.bfloat16)
        return out

    @staticmethod
    def _unpack_slots(rows: torch.Tensor, H: int) -> torch.Tensor:
        return rows[:, H:H + 8].contiguous().view(torch.int32).reshape(-1, 4)

    def _fence(self) -> None:
        """Graph-safe device-side completion fence across the board (no host synchronisation)."""
        from deep_ep import _C
        _C.ub_signal_auto(self._peer_ptrs_dev.data_ptr(), self._flags_off, self.brank, self.board_size,
                          self._epoch.data_ptr())
        _C.ub_wait_auto(self._sym_ptr + self._flags_off, self.board_size, self._epoch.data_ptr(), 2000000000)

    def _twin_splits(self, rows: int) -> list[int]:
        out = [0] * self.num_ranks
        out[self.twin_rank] = int(rows)
        return out

    def _copy_segments_raw(self, src: torch.Tensor, seg_src_row: torch.Tensor, seg_dst_rank: torch.Tensor,
                           seg_dst_row: torch.Tensor, seg_rows: torch.Tensor, row_bytes: int) -> None:
        from deep_ep import _C
        if int(src.shape[0]) == 0:
            return
        _C.ub_copy_segments(src.data_ptr(), seg_src_row.data_ptr(), seg_dst_rank.data_ptr(),
                            seg_dst_row.data_ptr(), seg_rows.data_ptr(), self._peer_ptrs_dev.data_ptr(),
                            self.board_size, row_bytes, self._NBLOCKS)

    def _seg_copy(self, src: torch.Tensor, seg_src_row: torch.Tensor, seg_dst_rank: torch.Tensor,
                  seg_dst_row: torch.Tensor, seg_rows: torch.Tensor, M: int) -> None:
        self._copy_segments_raw(src, seg_src_row, seg_dst_rank, seg_dst_row, seg_rows, M * 2)

    @staticmethod
    def _argsort(keys: torch.Tensor, max_abs: int) -> torch.Tensor:
        """Stable argsort; small non-negative keys go through float32 AiCore sort (exact below 2**24)."""
        if max_abs < (1 << 24):
            return torch.argsort(keys.to(torch.float32), stable=True)
        return torch.argsort(keys, stable=True)

    def _trace(self, msg: str) -> None:
        if os.environ.get('UB_EP_TRACE'):
            print('[ub_ep-trace][r%d] %s' % (self.rank_idx, msg), flush=True)

    @staticmethod
    def _tn_bias_ok(bias: Any, meta: dict) -> bool:
        """n4opt fast_tn combine bias contract: None, contiguous bf16 [1, H] (broadcast) or [T, H]."""
        if bias is None:
            return True
        if not isinstance(bias, torch.Tensor):
            return False
        c = meta.get('cache', {})
        T, H = int(meta.get('T', 0)), int(c.get('H', 0))
        return (bias.dtype == torch.bfloat16 and bias.is_contiguous() and bias.ndim == 2
                and int(bias.shape[1]) == H and int(bias.shape[0]) in (1, T))

    def _cached_fill(self, n: int, dtype: torch.dtype, dev: torch.device, fill: float) -> torch.Tensor:
        """n4opt C2: cached constant 1D buffers (returns a view slice; avoids per-layer torch.ones AICPU
        OnesLike 132 us x 80 calls in prefill dispatch/combine). Dynamic path is eager-only."""
        key = (str(dev), dtype, fill)
        buf = self._dyn_cache.get(key)
        if buf is None or int(buf.shape[0]) < int(n):
            buf = torch.full((max(int(n), 1024),), fill, dtype=dtype, device=dev)
            self._dyn_cache[key] = buf
        return buf[:int(n)]

    def _cached_ones(self, n: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
        return self._cached_fill(n, dtype, dev, 1.0)

    def _cached_zeros(self, n: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
        return self._cached_fill(n, dtype, dev, 0.0)

    def _cached_arange(self, n: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
        key = (str(dev), dtype, 'arange')
        buf = self._dyn_cache.get(key)
        if buf is None or int(buf.shape[0]) < int(n):
            buf = torch.arange(max(int(n), 1024), dtype=dtype, device=dev)
            self._dyn_cache[key] = buf
        return buf[:int(n)]

    # ------------------------------------------------------------------ fp8 lean cast
    def _get_lean_cast_buffers(self, m_rows: int, hidden: int, dev: torch.device):
        key = (int(m_rows), int(hidden), str(dev))
        entry = self._cast_bufs.get(key)
        if entry is not None:
            return entry
        import tile_kernels.quant.common as _qc
        cfg = _qc.get_cast_output_config(
            'e4m3', (1, 32), use_tma_aligned_col_major_sf=True, round_sf=True,
            use_packed_ue8m0=True, use_e4m3_sf=False)
        raw_shape = tuple(_qc.get_sf_shape((int(m_rows), int(hidden)), cfg))
        raw = torch.zeros(raw_shape, dtype=cfg.sf_torch_dtype, device=dev)
        packed_sf = raw.view(_qc.get_packed_ue8m0_torch_dtype())
        fp8 = torch.zeros((int(m_rows), int(hidden)), dtype=torch.float8_e4m3fn, device=dev)
        fp8_u8 = fp8.view(torch.uint8)
        entry = (fp8, fp8_u8, raw, packed_sf)
        self._cast_bufs[key] = entry
        return entry

    def _lean_cast_scatter(self, gathered_rows: torch.Tensor, pos_pad: torch.Tensor, m_rows: int,
                           hidden: int, dev: torch.device, persistent: bool = True, zero_init: bool = False):
        import tile_kernels
        cast_kwargs = dict(fmt='e4m3', num_per_channels=32, round_sf=True,
                           use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
        if persistent:
            fp8, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, hidden, dev)
        else:
            cfg = self._get_cast_cfg()
            import tile_kernels.quant.common as _qc
            raw_shape = tuple(_qc.get_sf_shape((int(m_rows), int(hidden)), cfg))
            alloc = torch.zeros if zero_init else torch.empty
            raw = alloc(raw_shape, dtype=cfg.sf_torch_dtype, device=dev)
            packed_sf = raw.view(_qc.get_packed_ue8m0_torch_dtype())
            fp8 = alloc((int(m_rows), int(hidden)), dtype=torch.float8_e4m3fn, device=dev)
            fp8_u8 = fp8.view(torch.uint8)
        cast_x, cast_sf = tile_kernels.quant.per_token_cast(gathered_rows, **cast_kwargs)
        fp8_u8.index_copy_(0, pos_pad, cast_x.view(torch.uint8))
        packed_sf.index_copy_(1, pos_pad, cast_sf.T)
        # return fresh view objects: routed_experts_forward rebinds hidden_states[i].data = Tensor()
        return fp8.detach(), packed_sf.T.detach()

    def _get_cast_cfg(self):
        cfg = getattr(self, '_cast_cfg_obj', None)
        if cfg is None:
            import tile_kernels.quant.common as _qc
            cfg = _qc.get_cast_output_config(
                'e4m3', (1, 32), use_tma_aligned_col_major_sf=True, round_sf=True,
                use_packed_ue8m0=True, use_e4m3_sf=False)
            self._cast_cfg_obj = cfg
        return cfg

    # ------------------------------------------------------------------ static decode cache
    def _cap_params_for_t(self, T: int):
        """Return (sigma, margin, tier) for static decode capacity at per-rank batch T.

        legacy: explicit UB950_EP_CAP_SIGMA/MARGIN (or UB950_EP_CAP_POLICY=legacy) uses the global pair.
        tiered: T<=4 CAP6 (6,16), T<=8 default (8,32), T<=16 default40 (8,40), T<=32 margin124 (8,124); T>32 -> exact (None,None).
        """
        if self._cap_policy == 'legacy':
            return self._cap_sigma, self._cap_margin, 'legacy'
        for t_max, sigma, margin, tier in self._CAP_POLICY_TIERS:
            if T <= t_max:
                return sigma, margin, tier
        return None, None, 'exact'

    def _get_static_cache(self, dev: torch.device, T: int, K: int, E: int, align: int, H: int) -> dict:
        key = (str(dev), T, K, E, align, H)
        c = self._static_cache.get(key)
        if c is not None:
            return c
        S, D, W = self.board_size, self.num_boards, self.num_ranks
        assert E % W == 0 and E % D == 0, (E, W, D)
        E_r = E // W
        E_half = E // D
        assert E_half == S * E_r
        n = T * K
        assert n <= self._capA and n * 2 <= self._capB
        sigma_t, margin_t, cap_tier = self._cap_params_for_t(T)
        if sigma_t is None:
            # T > 32: exact worst-case bound (at most 2*n valid rows across all S buckets).
            C_bd = 2 * n
        else:
            C_bd = stat_capacity(2 * n, 2 * S, sigma_t, margin_t)
        assert S * C_bd <= self._capA and S * C_bd <= self._capB
        m_recv = S * C_bd
        m_pad_max = E_r * align
        M = self._row_len(H)
        toks = torch.arange(T, dtype=torch.int64, device=dev).unsqueeze(1).expand(T, K).reshape(-1).contiguous()
        ar = torch.arange(n, dtype=torch.int64, device=dev)
        ar2 = torch.arange(2 * n, dtype=torch.int64, device=dev)
        ar_mrecv = torch.arange(m_recv, dtype=torch.int64, device=dev)
        ones2 = torch.ones(2 * n, dtype=torch.int64, device=dev)
        seg_dst_rank = torch.arange(S, dtype=torch.int64, device=dev)
        disp_dst_row = torch.full((S,), self.brank * C_bd, dtype=torch.int64, device=dev)
        comb_src_row = torch.arange(S, dtype=torch.int64, device=dev) * C_bd
        comb_dst_row = torch.full((S,), self._capA + self.brank * C_bd, dtype=torch.int64, device=dev)
        comb_rows = torch.full((S,), C_bd, dtype=torch.int64, device=dev)
        splits = self._twin_splits(n)
        assert S <= 8, 'metadata block packs up to 8 int64 counts'
        ar_C = torch.arange(C_bd, dtype=torch.int64, device=dev)
        meta_seg_dst_row = torch.full((S,), self._meta_off // 64 + self.brank, dtype=torch.int64, device=dev)
        ones_S = torch.ones(S, dtype=torch.int64, device=dev)
        c = dict(key=key, T=T, K=K, n=n, E=E, E_r=E_r, E_half=E_half, align=align, H=H, M=M, S=S, W=W,
                 C=C_bd, m_recv=m_recv, m_pad_max=m_pad_max, m_rows=m_pad_max + 1,
                 cap_tier=cap_tier, cap_sigma=sigma_t, cap_margin=margin_t,
                 toks=toks, ar=ar, ar2=ar2, ar_mrecv=ar_mrecv, ones2=ones2,
                 seg_dst_rank=seg_dst_rank, disp_dst_row=disp_dst_row,
                 comb_src_row=comb_src_row, comb_dst_row=comb_dst_row, comb_rows=comb_rows,
                 splits=splits, ar_C=ar_C, meta_seg_dst_row=meta_seg_dst_row, ones_S=ones_S)
        if T == 1 and E_r <= 128 and S <= 8 and m_recv <= 128 and m_recv % 4 == 0 and H <= 16384 and H % 16 == 0:
            # n1opt fused static decode buffers (persistent so NPU graph captures stable addresses).
            c["fast_t1"] = True
            c["hand"] = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
            c["recv_hand"] = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
            c["own"] = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
            c["rows_sorted"] = torch.empty((2 * n, M), dtype=torch.bfloat16, device=dev)
            c["rows_order"] = torch.empty((2 * n,), dtype=torch.int32, device=dev)
            c["cum_fast"] = torch.empty((S,), dtype=torch.int64, device=dev)
            # Zero-padded 8-int64 store: dispatch_meta updates [0:S] each step; push copies all 64B per peer.
            c["counts_dst_store"] = torch.zeros((8,), dtype=torch.int64, device=dev)
            c["counts_dst"] = c["counts_dst_store"][:S]
            c["meta_buf"] = torch.empty((S, 8), dtype=torch.int64, device=dev)
            c["recv_pad"] = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            e_pad = (E_r + 7) // 8 * 8
            vb_pad = (m_recv + 31) // 32 * 32
            al32 = lambda v: (int(v) + 31) // 32 * 32  # noqa: E731
            m_perm = 0
            m_pos = m_perm + al32(m_recv * 8)
            m_order = m_pos + al32(m_recv * 8)
            m_comb = m_order + al32(m_recv * 8)
            m_rs = m_comb + al32(m_recv * 8)
            m_valid = m_rs + al32(m_recv * 16)
            m_psum = m_valid + al32(vb_pad)
            m_counts = m_psum + al32(e_pad * 4)
            m_total = m_counts + al32(e_pad * 4)
            c["meta_pack"] = torch.empty((m_total,), dtype=torch.uint8, device=dev)
            mp = c["meta_pack"]
            c["perm"] = mp[m_perm:m_perm + m_recv * 8].view(torch.int64)
            c["pos_pad"] = mp[m_pos:m_pos + m_recv * 8].view(torch.int64)
            c["order_back"] = mp[m_order:m_order + m_recv * 8].view(torch.int64)
            c["comb_idx"] = mp[m_comb:m_comb + m_recv * 8].view(torch.int64)
            c["rs_back"] = mp[m_rs:m_rs + m_recv * 16].view(torch.int32).reshape(m_recv, 4)
            c["valid_back_store"] = mp[m_valid:m_valid + vb_pad].view(torch.bool)
            c["valid_back"] = c["valid_back_store"][:m_recv]
            c["rem_valid"] = torch.empty((n,), dtype=torch.bool, device=dev)
            c["rem_tok"] = torch.empty((n,), dtype=torch.int64, device=dev)
            c["rw_pad"] = torch.zeros((m_pad_max + 1,), dtype=torch.float32, device=dev)
            c["psum_store"] = mp[m_psum:m_psum + e_pad * 4].view(torch.int32)
            c["psum"] = c["psum_store"][:E_r]
            c["counts_store"] = mp[m_counts:m_counts + e_pad * 4].view(torch.int32)
            c["counts"] = c["counts_store"][:E_r]
            q_own = 32
            q_twin = q_own + al32(m_recv * 4)
            q_tj = q_twin + al32(m_recv * 4)
            c["comb_pack"] = torch.empty((q_tj + al32(m_recv * 4),), dtype=torch.uint8, device=dev)
            qp = c["comb_pack"]
            c["comb_counts"] = qp[0:8].view(torch.int32)
            c["comb_own_rows"] = qp[q_own:q_own + m_recv * 4].view(torch.int32)
            c["comb_twin_rows"] = qp[q_twin:q_twin + m_recv * 4].view(torch.int32)
            c["comb_twin_j"] = qp[q_tj:q_tj + m_recv * 4].view(torch.int32)
            c["back_pad"] = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            c["back_recv"] = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            c["tw_out"] = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
            c["twin_in"] = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
            c["y_out"] = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
            c["gathered"] = torch.empty((m_recv, H), dtype=torch.bfloat16, device=dev)
        else:
            c["fast_t1"] = False
        c["fast_tn"] = False
        if (T > 1 and T <= 64 and n <= 192 and E_r <= 128 and S <= 8 and m_recv <= 896
                and m_recv % 4 == 0 and H % 128 == 0):
            # n4opt fused static decode (T > 1) buffers (persistent so NPU graph captures stable addresses).
            # Limits mirror ub_ep_tn.hpp constants (kMaxT=64, kMaxN=192, kMaxRecv=896, kMaxE=128, kMaxS=8);
            # out_pack is constexpr-sized from these constants (kMaxRecv=896, kMaxE=128 -> 45056 B).
            al32 = lambda v: (int(v) + 31) // 32 * 32  # noqa: E731
            c["fast_tn"] = True
            c["hand"] = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
            c["recv_hand"] = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
            c["own"] = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
            # P1: compact cross-board hand (token payload rows + raw idx/weights), expanded on receiver.
            p1_payload_bytes = T * H * 2
            p1_idx_off = p1_payload_bytes
            p1_w_off = p1_idx_off + n * 8
            c["compact_words"] = (p1_w_off + n * 4) // 4
            c["compact_splits"] = self._twin_splits(c["compact_words"])
            c["hand_compact"] = torch.empty((c["compact_words"],), dtype=torch.int32, device=dev)
            c["recv_compact"] = torch.empty((c["compact_words"],), dtype=torch.int32, device=dev)
            p1_base = c["recv_compact"].view(torch.uint8)
            c["recv_x_view"] = p1_base[0:p1_payload_bytes].view(torch.bfloat16).view(T, H)
            c["recv_idx_view"] = p1_base[p1_idx_off:p1_idx_off + n * 8].view(torch.int64).view(n)
            c["recv_w_view"] = p1_base[p1_w_off:p1_w_off + n * 4].view(torch.float32).view(n)
            c["rows_sorted"] = torch.empty((2 * n, M), dtype=torch.bfloat16, device=dev)
            c["rows_order"] = torch.empty((2 * n,), dtype=torch.int32, device=dev)
            c["cum_fast"] = torch.empty((S,), dtype=torch.int64, device=dev)
            # Zero-padded 8-int64 store: tn dispatch_meta updates [0:S] each step; push copies all 64B per peer.
            c["counts_dst_store"] = torch.zeros((8,), dtype=torch.int64, device=dev)
            c["counts_dst"] = c["counts_dst_store"][:S]
            c["meta_buf"] = torch.empty((S, 8), dtype=torch.int64, device=dev)
            c["recv_pad"] = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            rv_pad = (n + 31) // 32 * 32
            c["rem_valid_store"] = torch.empty((rv_pad,), dtype=torch.bool, device=dev)
            c["rem_valid"] = c["rem_valid_store"][:n]
            rt_pad = (n * 8 + 31) // 32 * 4  # int64 elements for a 32B-aligned byte length
            c["rem_tok_store"] = torch.empty((rt_pad,), dtype=torch.int64, device=dev)
            c["rem_tok"] = c["rem_tok_store"][:n]
            vb_pad = (m_recv + 31) // 32 * 32
            e_pad = (E_r + 7) // 8 * 8
            m_perm = 0
            m_pos = m_perm + al32(m_recv * 8)
            m_order = m_pos + al32(m_recv * 8)
            m_comb = m_order + al32(m_recv * 8)
            m_rs = m_comb + al32(m_recv * 8)
            m_valid = m_rs + al32(m_recv * 16)
            m_psum = m_valid + al32(vb_pad)
            m_counts = m_psum + al32(e_pad * 4)
            m_total = m_counts + al32(e_pad * 4)
            c["meta_pack"] = torch.empty((m_total,), dtype=torch.uint8, device=dev)
            mp = c["meta_pack"]
            c["perm"] = mp[m_perm:m_perm + m_recv * 8].view(torch.int64)
            c["pos_pad"] = mp[m_pos:m_pos + m_recv * 8].view(torch.int64)
            c["order_back"] = mp[m_order:m_order + m_recv * 8].view(torch.int64)
            c["comb_idx"] = mp[m_comb:m_comb + m_recv * 8].view(torch.int64)
            c["rs_back"] = mp[m_rs:m_rs + m_recv * 16].view(torch.int32).reshape(m_recv, 4)
            c["valid_back_store"] = mp[m_valid:m_valid + vb_pad].view(torch.bool)
            c["valid_back"] = c["valid_back_store"][:m_recv]
            c["psum_store"] = mp[m_psum:m_psum + e_pad * 4].view(torch.int32)
            c["psum"] = c["psum_store"][:E_r]
            c["counts_store"] = mp[m_counts:m_counts + e_pad * 4].view(torch.int32)
            c["counts"] = c["counts_store"][:E_r]
            c["rw_pad"] = torch.zeros((m_pad_max + 1,), dtype=torch.float32, device=dev)
            Tp = al32(T * 4)
            Rp = al32(m_recv * 4)
            Jp = al32(n * 4)
            q_own_cnt = 32
            q_own_off = q_own_cnt + Tp
            q_tw_cnt = q_own_off + Tp
            q_tw_off = q_tw_cnt + Tp
            q_own_rows = q_tw_off + Tp
            q_back_rows = q_own_rows + Rp
            q_back_j = q_back_rows + Rp
            q_twin_j = q_back_j + Rp
            q_total = q_twin_j + Jp
            c["comb_pack"] = torch.empty((q_total,), dtype=torch.uint8, device=dev)
            qp = c["comb_pack"]
            c["comb_counts"] = qp[0:32].view(torch.int32)
            c["comb_own_counts"] = qp[q_own_cnt:q_own_cnt + T * 4].view(torch.int32)
            c["comb_own_offs"] = qp[q_own_off:q_own_off + T * 4].view(torch.int32)
            c["comb_twin_counts"] = qp[q_tw_cnt:q_tw_cnt + T * 4].view(torch.int32)
            c["comb_twin_offs"] = qp[q_tw_off:q_tw_off + T * 4].view(torch.int32)
            c["comb_own_rows"] = qp[q_own_rows:q_own_rows + m_recv * 4].view(torch.int32)
            c["comb_back_tw_rows"] = qp[q_back_rows:q_back_rows + m_recv * 4].view(torch.int32)
            c["comb_back_tw_j"] = qp[q_back_j:q_back_j + m_recv * 4].view(torch.int32)
            c["comb_twin_j"] = qp[q_twin_j:q_twin_j + n * 4].view(torch.int32)
            c["back_pad"] = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            c["back_recv"] = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            c["tw_out"] = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
            c["twin_in"] = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
            c["y_out"] = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            # P1b: invalid gather rows (perm = -1) are skipped and stay zero-initialized.
            c["gathered"] = torch.zeros((m_recv, H), dtype=torch.bfloat16, device=dev)
        self._static_cache[key] = c
        self._maybe_attach_direct_cache(dev, c)
        return c

    # ------------------------------------------------------------------ dispatch
    def dispatch(self, x: Any, topk_idx: torch.Tensor, topk_weights: torch.Tensor, cumulative_local_expert_recv_stats=None,
                 num_experts: int | None = None, num_max_tokens_per_rank: int | None = None, expert_alignment: int | None = None,
                 num_sms: int = 0, num_qps: int = 0, layer_idx: int = 0, previous_event=None, async_with_compute_stream: bool = False,
                 allocate_on_comm_stream: bool = False, handle: EPHandle | None = None, do_handle_copy: bool = False,
                 do_cpu_sync: bool | None = None, do_expand: bool = True, do_zero_padding: bool = False,
                 use_tma_aligned_col_major_sf: bool = False, defer_epilogue: bool = False, **kwargs: Any) -> EventOverlap:
        assert isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16, 'UBMemEPBuffer expects bf16 [T, H] activations'
        assert handle is None, 'cached dispatch handles are not supported by UBMemEPBuffer'
        dev = x.device
        H = int(x.shape[1])
        M = self._require_sym(H, dev)
        T = int(x.shape[0])
        K = int(topk_idx.shape[1])
        E = int(num_experts or 0)
        assert E > 0 and E % self.num_ranks == 0, (E, self.num_ranks)
        assert T * K <= self._capA, 'T*K exceeds constructor capacity'
        align = max(int(expert_alignment or 128), 1)
        is_decode = (num_max_tokens_per_rank is not None
                     and int(num_max_tokens_per_rank) < self.num_max_tokens_per_rank)
        if is_decode:
            fast_env = os.environ.get('UB950_EP_FAST', '1').lower() not in ('0', 'false', 'no', 'off')
            if (fast_env and T == 1 and x.is_contiguous() and topk_idx.is_contiguous()
                    and topk_weights.is_contiguous() and topk_idx.dtype == torch.int64
                    and topk_weights.dtype == torch.float32 and align % 32 == 0
                    and T * K <= 64):
                c_probe = self._get_static_cache(dev, T, K, E, align, H)
                if c_probe.get("fast_t1"):
                    return self._dispatch_static_t1(x, topk_idx, topk_weights,
                                                    cumulative_local_expert_recv_stats,
                                                    num_experts=E, align=align, layer_idx=layer_idx)
            if (fast_env and T > 1
                    and os.environ.get('UB950_EP_FAST_TN', '1').lower() not in ('0', 'false', 'no', 'off')
                    and T <= 64 and x.is_contiguous() and topk_idx.is_contiguous()
                    and topk_weights.is_contiguous() and topk_idx.dtype == torch.int64
                    and topk_weights.dtype == torch.float32 and topk_idx.ndim == 2
                    and topk_weights.shape == topk_idx.shape and int(topk_idx.shape[0]) == T
                    and align % 32 == 0 and T * K <= 192):
                c_probe = self._get_static_cache(dev, T, K, E, align, H)
                if c_probe.get("fast_tn"):
                    return self._dispatch_static_tn(x, topk_idx, topk_weights,
                                                    cumulative_local_expert_recv_stats,
                                                    num_experts=E, align=align, layer_idx=layer_idx)
            return self._dispatch_static(x, topk_idx, topk_weights, cumulative_local_expert_recv_stats,
                                         num_experts=E, align=align, layer_idx=layer_idx)
        return self._dispatch_dynamic(x, topk_idx, topk_weights, cumulative_local_expert_recv_stats,
                                      num_experts=E, align=align, layer_idx=layer_idx)

    def combine(self, x: torch.Tensor, handle: EPHandle, topk_weights: torch.Tensor | None = None, bias: Any = None,
                num_sms: int = 0, num_qps: int = 0, previous_event=None, async_with_compute_stream: bool = False,
                allocate_on_comm_stream: bool = False, defer_epilogue: bool = False, **kwargs: Any) -> EventOverlap:
        meta = handle.meta
        if meta.get('static'):
            fast_env = os.environ.get('UB950_EP_FAST', '1').lower() not in ('0', 'false', 'no', 'off')
            c = meta.get('cache', {})
            if (meta.get('fast') and fast_env and x.is_contiguous()
                    and int(x.shape[0]) == c.get('m_rows') and int(x.shape[1]) == c.get('H')
                    and int(c.get('H', 0)) % 128 == 0
                    and (bias is None or (bias.is_contiguous() and int(bias.shape[0]) == 1
                                          and int(bias.shape[1]) == int(c.get('H'))))):
                return self._combine_static_t1(x, meta, bias)
            if (meta.get('fast_tn') and fast_env
                    and os.environ.get('UB950_EP_FAST_TN', '1').lower() not in ('0', 'false', 'no', 'off')
                    and x.is_contiguous()
                    and int(x.shape[0]) == c.get('m_rows') and int(x.shape[1]) == c.get('H')
                    and int(c.get('H', 0)) % 128 == 0
                    and self._tn_bias_ok(bias, meta)):
                if self._direct_combine_ready(meta, c):
                    return self._combine_direct_tn(x, meta, bias)
                return self._combine_static_tn(x, meta, bias)
            return self._combine_static(x, meta, bias)
        return self._combine_dynamic(x, meta, bias)

    # ------------------------------------------------------------------ static decode (graph-safe)
    def _dispatch_static(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                         cumulative_stats, num_experts: int, align: int, layer_idx: int) -> EventOverlap:
        dev = x.device
        T, H = int(x.shape[0]), int(x.shape[1])
        K = int(topk_idx.shape[1])
        E = int(num_experts)
        S, W = self.board_size, self.num_ranks
        c = self._get_static_cache(dev, T, K, E, align, H)
        n, M, C = c['n'], c['M'], c['C']
        row_bytes = M * 2
        m_recv, m_pad_max = c['m_recv'], c['m_pad_max']
        E_r, E_half = c['E_r'], c['E_half']

        idx = topk_idx.reshape(-1).to(torch.int64)
        wts = topk_weights.reshape(-1).to(torch.float32)
        valid = (idx >= 0) & (idx < E)
        safe = torch.where(valid, idx, torch.zeros_like(idx))
        dest_rank = torch.div(safe, E_r, rounding_mode='floor')
        dest_board = torch.div(dest_rank, S, rounding_mode='floor')
        own_mask = valid & (dest_board == self.board)
        rem_mask = valid & (dest_board != self.board)

        # --- twin handoff (fixed n rows, remote entries sorted to the front; padding rows lex=-1)
        key_t = torch.where(rem_mask, c['ar'], c['ar'] + n)
        order_t = self._argsort(key_t, 2 * n)
        rem_sorted = rem_mask.index_select(0, order_t)
        exp_sorted = safe.index_select(0, order_t)
        tok_sorted = c['toks'].index_select(0, order_t)
        w_sorted = wts.index_select(0, order_t)
        hand = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
        hand[:, :H] = x.index_select(0, tok_sorted)
        sl = torch.empty((n, 4), dtype=torch.int32, device=dev)
        sl[:, 0] = torch.where(rem_sorted, c['ar'], torch.full_like(c['ar'], -1)).to(torch.int32)
        sl[:, 1] = torch.where(rem_sorted, torch.remainder(exp_sorted, E_half),
                               torch.full_like(exp_sorted, -1)).to(torch.int32)
        sl[:, 2] = torch.where(rem_sorted, w_sorted, torch.zeros_like(w_sorted)).view(torch.int32)
        sl[:, 3] = 1
        hand[:, H:H + 8] = sl.view(torch.bfloat16)

        recv_hand = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(recv_hand, hand, output_split_sizes=c['splits'], input_split_sizes=c['splits'],
                               group=self.group)

        # --- own-board entries (all n routes packed; padding rows lex=-1)
        own = torch.empty((n, M), dtype=torch.bfloat16, device=dev)
        own[:, :H] = x.index_select(0, c['toks'])
        so = torch.empty((n, 4), dtype=torch.int32, device=dev)
        so[:, 0] = c['toks'].to(torch.int32)
        so[:, 1] = torch.where(own_mask, torch.remainder(safe, E_half),
                               torch.full_like(safe, -1)).to(torch.int32)
        so[:, 2] = torch.where(own_mask, wts, torch.zeros_like(wts)).view(torch.int32)
        so[:, 3] = 0
        own[:, H:H + 8] = so.view(torch.bfloat16)

        rows_all = torch.cat((own, recv_hand), dim=0)
        rs_in = rows_all[:, H:H + 8].contiguous().view(torch.int32).reshape(2 * n, 4)
        lex_all = rs_in[:, 1].to(torch.int64)
        row_valid = lex_all >= 0
        dst_raw = torch.div(lex_all, E_r, rounding_mode='floor')
        # Corrupt slot metadata (e.g. cross-rank graph-size mismatch) must never reach
        # hist.scatter_add_: an out-of-range index faults the ScatterElementsV2 kernel
        # (aivec 334, reproduced standalone). Drop such rows into the padding bucket and
        # count them for fail-loud gates.
        meta_valid = row_valid & (dst_raw >= 0) & (dst_raw < S)
        self._bad_meta.add_((row_valid & ~meta_valid).sum().to(torch.int64))
        dst = torch.where(meta_valid, dst_raw, torch.zeros_like(dst_raw))
        sort_key = torch.where(meta_valid, dst, torch.full_like(dst, S))
        order = self._argsort(sort_key, S)
        rows_sorted = rows_all.index_select(0, order)

        hist = torch.zeros((S + 1,), dtype=torch.int64, device=dev)
        hist.scatter_add_(0, sort_key, c['ones2'])
        counts_dst = hist[:S].contiguous()
        if self._watch_overflow:
            torch.maximum(self._cap_over, (counts_dst - C).amax(), out=self._cap_over)
        cum = torch.cumsum(counts_dst, 0) - counts_dst
        self._seg_copy(rows_sorted, cum, c['seg_dst_rank'], c['disp_dst_row'], counts_dst, M)
        # Publish this source's per-destination valid row counts (64 B per destination) so receivers can mask
        # the unwritten tail of each fixed capacity block without any host synchronisation.
        counts_src = torch.zeros((S, 8), dtype=torch.int64, device=dev)
        counts_src[:, :S] = counts_dst
        self._copy_segments_raw(counts_src, c['seg_dst_rank'], c['seg_dst_rank'],
                                c['meta_seg_dst_row'], c['ones_S'], 64)
        self._fence()

        # --- pull fixed region A back (async, stream-ordered)
        recv_pad = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
        meta_buf = torch.empty((S, 8), dtype=torch.int64, device=dev)
        from deep_ep import _C
        _C.ub_ep_d2d_copy_async(recv_pad.data_ptr(), self._sym_ptr, m_recv * row_bytes)
        _C.ub_ep_d2d_copy_async(meta_buf.data_ptr(), self._sym_ptr + self._meta_off, S * 64)

        # --- receiver: expert grouping (fixed m_pad_max+1 padded layout, masked invalid rows)
        rs = recv_pad[:, H:H + 8].contiguous().view(torch.int32).reshape(m_recv, 4)
        lex_r = rs[:, 1].to(torch.int64)
        w_r = rs[:, 2].contiguous().view(torch.float32)
        cnt_from_src = meta_buf[:, self.brank]                      # [S] rows source s sent to me
        valid_fixed = (c['ar_C'].unsqueeze(0) < cnt_from_src.unsqueeze(1)).reshape(-1)
        valid_r = valid_fixed & (lex_r >= 0) & (lex_r < E_half)
        rx = recv_pad[:, :H]
        le_safe = torch.where(valid_r, torch.remainder(lex_r, E_r), torch.zeros_like(lex_r))
        key_e = torch.where(valid_r, le_safe * m_recv + c['ar_mrecv'],
                            torch.full_like(le_safe, E_r * m_recv) + c['ar_mrecv'])
        perm = self._argsort(key_e, (E_r + 1) * m_recv)
        le_sorted = le_safe.index_select(0, perm)
        valid_sorted = valid_r.index_select(0, perm)
        counts = torch.zeros((E_r,), dtype=torch.int32, device=dev)
        counts.scatter_add_(0, le_sorted.to(torch.int32), valid_sorted.to(torch.int32))
        aligned = torch.div(counts + (align - 1), align, rounding_mode='floor') * align
        aligned = torch.where(counts > 0, aligned, torch.zeros_like(aligned))
        psum_aligned = torch.cumsum(aligned.to(torch.int64), dim=0)
        if self._watch_overflow:
            torch.maximum(self._pad_over, (psum_aligned[-1] - m_pad_max).to(torch.int32), out=self._pad_over)
        counts64 = counts.to(torch.int64)
        starts = torch.cumsum(counts64, dim=0) - counts64
        vcum = torch.cumsum(valid_sorted.to(torch.int64), dim=0) - valid_sorted.to(torch.int64)
        block_start = psum_aligned - aligned.to(torch.int64)
        # DeepGEMM/tile_kernels psum-layout contract: valid-token end row per expert (block_start + count);
        # NOT the aligned block end (that made swiglu compute every padding row).
        psum = (block_start + counts64).to(torch.int32)
        pos_raw = block_start.index_select(0, le_sorted) + (vcum - starts.index_select(0, le_sorted))
        pos_pad = torch.where(valid_sorted, pos_raw, torch.full_like(pos_raw, m_pad_max))
        rx_perm = rx.index_select(0, perm)
        if self.use_fp8_dispatch:
            recv_x = self._lean_cast_scatter(rx_perm, pos_pad, c['m_rows'], H, dev)
        else:
            rx_pad = torch.empty((c['m_rows'], H), dtype=torch.bfloat16, device=dev)
            rx_pad.index_copy_(0, pos_pad, rx_perm)
            recv_x = rx_pad
        rw_pad = torch.zeros((c['m_rows'],), dtype=torch.float32, device=dev)
        rw_pad.index_copy_(0, pos_pad, w_r.index_select(0, perm))
        if cumulative_stats is not None:
            try:
                cumulative_stats.add_(counts.to(cumulative_stats.dtype))
            except Exception:  # noqa: BLE001
                pass
        # Combine metadata must line up with x[pos_pad]: pos_pad is indexed in expert-sorted order (perm), while
        # recv_slots are in receive order. Map slots through perm and sort by source block into region-B order.
        src_perm = torch.div(c['ar_mrecv'], C, rounding_mode='floor').index_select(0, perm)
        order_back = self._argsort(src_perm, S)
        rs_perm = rs.index_select(0, perm).index_select(0, order_back)
        valid_back = valid_r.index_select(0, perm).index_select(0, order_back)
        comb_idx = pos_pad.index_select(0, order_back)
        self.last_n = n
        self.last_capacity = C
        self.last_m_recv = m_recv
        self.last_m_pad_max = m_pad_max
        self.last_cap_tier = c.get('cap_tier', '')
        self.last_fast_tn = False
        meta = dict(static=True, cache=c, pos_pad=pos_pad, order_back=order_back, comb_idx=comb_idx,
                    rs_back=rs_perm, valid_back=valid_back,
                    rem_valid_pad=rem_sorted, rem_tok_pad=torch.where(rem_sorted, tok_sorted, 0),
                    T=T, K=K, n=n, H=H, M=M)
        return _SyncOverlap(recv_x, None, rw_pad, UBMemEPHandle(psum, meta))

    def _dispatch_static_t1(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                            cumulative_stats, num_experts: int, align: int, layer_idx: int) -> EventOverlap:
        """n1opt: T=1 static decode path using fused device kernels (4 kernels replace ~150 tiny torch ops)."""
        from deep_ep import _C
        dev = x.device
        T, H = int(x.shape[0]), int(x.shape[1])
        K = int(topk_idx.shape[1])
        E = int(num_experts)
        M = self._require_sym(H, dev)
        c = self._get_static_cache(dev, T, K, E, align, H)
        assert c.get("fast_t1"), "fast_t1 cache missing"
        n, S, E_r, E_half = c["n"], c["S"], c["E_r"], c["E_half"]
        C, m_recv, m_pad_max, m_rows = c["C"], c["m_recv"], c["m_pad_max"], c["m_rows"]
        M = c["M"]
        row_bytes = M * 2

        _C.ub_t1_dispatch_prep(x.data_ptr(), topk_idx.data_ptr(), topk_weights.data_ptr(),
                               c["hand"].data_ptr(), c["own"].data_ptr(),
                               c["rem_valid"].data_ptr(), c["rem_tok"].data_ptr(),
                               n, H, M, E, E_r, E_half, self.board, S)

        dist.all_to_all_single(c["recv_hand"], c["hand"], output_split_sizes=c["splits"],
                               input_split_sizes=c["splits"], group=self.group)

        _C.ub_t1_dispatch_meta(c["own"].data_ptr(), c["recv_hand"].data_ptr(), c["rows_order"].data_ptr(),
                               c["cum_fast"].data_ptr(), c["counts_dst"].data_ptr(),
                               self._cap_over.data_ptr(),
                               2 * n, n, M, H, S, E_r, C)
        nb = min(self._NBLOCKS, 2 * n)
        _C.ub_t1_dispatch_copy(c["own"].data_ptr(), c["recv_hand"].data_ptr(), c["rows_order"].data_ptr(),
                               c["rows_sorted"].data_ptr(), 2 * n, n, row_bytes, nb)

        _C.ub_t1_dispatch_push(c["rows_sorted"].data_ptr(), c["cum_fast"].data_ptr(),
                                c["counts_dst"].data_ptr(),
                                self._peer_ptrs_dev.data_ptr(), S,
                                self.brank * C, self._meta_off + self.brank * 64, row_bytes,
                                self._NBLOCKS)
        self._fence()

        _C.ub_ep_d2d_copy_async(c["recv_pad"].data_ptr(), self._sym_ptr, m_recv * row_bytes)
        _C.ub_ep_d2d_copy_async(c["meta_buf"].data_ptr(), self._sym_ptr + self._meta_off, S * 64)

        _C.ub_t1_recv_meta(c["recv_pad"].data_ptr(), c["meta_buf"].data_ptr(),
                           c["meta_pack"].data_ptr(),
                           c["rw_pad"].data_ptr(), self._pad_over.data_ptr(),
                           m_recv, S, C, E_r, self.brank, align, m_pad_max, H, M)

        _C.ub_t1_gather_rows(c["recv_pad"].data_ptr(), c["perm"].data_ptr(),
                             c["gathered"].data_ptr(), m_recv, H, M, min(self._NBLOCKS, m_recv))
        rx_perm = c["gathered"]
        if self.use_fp8_dispatch:
            import tile_kernels
            cast_kwargs = dict(fmt='e4m3', num_per_channels=32, round_sf=True,
                               use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
            fp8, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, H, dev)
            cast_x, cast_sf = tile_kernels.quant.per_token_cast(rx_perm, **cast_kwargs)
            _C.ub_t1_scatter_rows(cast_x.data_ptr(), c["pos_pad"].data_ptr(),
                                  fp8_u8.data_ptr(), m_recv, H, m_pad_max, min(self._NBLOCKS, m_recv))
            packed_sf.index_copy_(1, c["pos_pad"], cast_sf.T)
            recv_x = (fp8.detach(), packed_sf.T.detach())
        else:
            rx_pad = torch.empty((m_rows, H), dtype=torch.bfloat16, device=dev)
            _C.ub_t1_scatter_rows(rx_perm.data_ptr(), c["pos_pad"].data_ptr(),
                                  rx_pad.data_ptr(), m_recv, H * 2, m_rows, min(self._NBLOCKS, m_recv))
            recv_x = rx_pad
        if cumulative_stats is not None:
            try:
                cumulative_stats.add_(c["counts"].to(cumulative_stats.dtype))
            except Exception:  # noqa: BLE001
                pass
        self.last_n = n
        self.last_capacity = C
        self.last_m_recv = m_recv
        self.last_m_pad_max = m_pad_max
        self.last_cap_tier = c.get('cap_tier', '')
        self.last_fast_tn = False
        meta = dict(static=True, fast=True, cache=c, pos_pad=c["pos_pad"], order_back=c["order_back"],
                    comb_idx=c["comb_idx"], rs_back=c["rs_back"], valid_back=c["valid_back"],
                    rem_valid_pad=c["rem_valid"], rem_tok_pad=c["rem_tok"],
                    T=T, K=K, n=n, H=H, M=M)
        return _SyncOverlap(recv_x, None, c["rw_pad"], UBMemEPHandle(c["psum"], meta))

    def _combine_side_t1(self, x: torch.Tensor, meta: dict) -> None:
        """Board write-back + fence + twin cross-board a2a (runs on the current stream)."""
        from deep_ep import _C
        c = meta["cache"]
        H, M, n = meta["H"], meta["M"], meta["n"]
        m_recv = c["m_recv"]
        row_bytes = M * 2
        _C.ub_t1_combine_pack(x.data_ptr(), c["comb_idx"].data_ptr(), c["rs_back"].data_ptr(),
                              c["valid_back"].data_ptr(), c["back_pad"].data_ptr(),
                              m_recv, H, M, min(self._NBLOCKS, m_recv))
        self._seg_copy(c["back_pad"], c["comb_src_row"], c["seg_dst_rank"],
                       c["comb_dst_row"], c["comb_rows"], M)
        self._fence()
        _C.ub_ep_d2d_copy_async(c["back_recv"].data_ptr(), self._sym_ptr + self._capA * row_bytes,
                                m_recv * row_bytes)
        _C.ub_t1_combine_prep(c["back_recv"].data_ptr(), c["comb_pack"].data_ptr(),
                              m_recv, H, M)
        _C.ub_t1_combine_twin(c["back_recv"].data_ptr(), c["comb_counts"].data_ptr(),
                              c["comb_twin_rows"].data_ptr(), c["comb_twin_j"].data_ptr(),
                              c["tw_out"].data_ptr(), H, M, min(self._NBLOCKS, n))
        dist.all_to_all_single(c["twin_in"], c["tw_out"], output_split_sizes=c["splits"],
                               input_split_sizes=c["splits"], group=self.group)

    def _combine_final_t1(self, meta: dict, bias: Any) -> EventOverlap:
        from deep_ep import _C
        c = meta["cache"]
        H, M, n = meta["H"], meta["M"], meta["n"]
        if bias is not None:
            assert bias.is_contiguous() and bias.ndim == 2 and int(bias.shape[0]) == 1 \
                and int(bias.shape[1]) == H, "fast combine bias must be contiguous [1, H]"
        has_bias = 1 if bias is not None else 0
        bias_ptr = bias.data_ptr() if has_bias else 0
        _C.ub_t1_combine_final(c["back_recv"].data_ptr(), c["comb_counts"].data_ptr(),
                               c["comb_own_rows"].data_ptr(), c["twin_in"].data_ptr(),
                               c["rem_valid"].data_ptr(), bias_ptr, c["y_out"].data_ptr(),
                               H, M, n, has_bias, (H + 127) // 128)
        return _SyncOverlap(c["y_out"], None)

    def _combine_static_t1(self, x: torch.Tensor, meta: dict, bias: Any) -> EventOverlap:
        """n1opt: T=1 static combine using fused pack/prep/twin/final kernels."""
        self._combine_side_t1(x, meta)
        return self._combine_final_t1(meta, bias)

    # ------------------------------------------------------------------ static decode T>1 fast path (n4opt)
    def _dispatch_static_tn(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                            cumulative_stats, num_experts: int, align: int, layer_idx: int) -> EventOverlap:
        """n4opt: T>1 static decode path using fused device kernels (replaces ~100 tiny torch ops/layer)."""
        from deep_ep import _C
        dev = x.device
        T, H = int(x.shape[0]), int(x.shape[1])
        K = int(topk_idx.shape[1])
        E = int(num_experts)
        M = self._require_sym(H, dev)
        c = self._get_static_cache(dev, T, K, E, align, H)
        assert c.get("fast_tn"), "fast_tn cache missing"
        assert c["m_recv"] <= 896 and c["m_recv"] % 4 == 0, (
            "fast_tn m_recv out of ub_ep_tn.hpp kMaxRecv=896 limits: %r" % (c["m_recv"],))
        n, S, E_r, E_half = c["n"], c["S"], c["E_r"], c["E_half"]
        C, m_recv, m_pad_max, m_rows, M = c["C"], c["m_recv"], c["m_pad_max"], c["m_rows"], c["M"]
        row_bytes = M * 2
        use_direct = self._direct_meta_ready(c)

        _C.ub_tn_dispatch_prep(x.data_ptr(), topk_idx.data_ptr(), topk_weights.data_ptr(),
                               c["hand_compact"].data_ptr(), c["own"].data_ptr(),
                               c["rem_valid"].data_ptr(), c["rem_tok"].data_ptr(),
                               n, K, T, H, M, E, E_r, E_half, self.board, S, min(self._NBLOCKS, n))
        if use_direct:
            _C.ub_tn_direct_dispatch_sender(topk_idx.data_ptr(), c["own"].data_ptr(),
                                            c["route_kind"].data_ptr(),
                                            n, K, T, H, M, E, E_r, self.board, S, min(self._NBLOCKS, n))

        dist.all_to_all_single(c["recv_compact"], c["hand_compact"],
                               output_split_sizes=c["compact_splits"],
                               input_split_sizes=c["compact_splits"], group=self.group)

        peer_board = self.twin_rank // self.board_size
        _C.ub_tn_dispatch_prep(int(c["recv_x_view"].data_ptr()), int(c["recv_idx_view"].data_ptr()),
                               int(c["recv_w_view"].data_ptr()),
                               c["recv_hand"].data_ptr(), c["own"].data_ptr(),
                               c["rem_valid"].data_ptr(), c["rem_tok"].data_ptr(),
                               n, K, T, H, M, E, E_r, E_half, -(peer_board + 1), S, min(self._NBLOCKS, n))
        if use_direct:
            _C.ub_tn_direct_dispatch_expand(int(c["recv_idx_view"].data_ptr()),
                                            c["recv_hand"].data_ptr(), c["twin_need"].data_ptr(),
                                            n, K, T, H, M, E, E_r, -(peer_board + 1),
                                            S, min(self._NBLOCKS, n))

        _C.ub_tn_dispatch_meta(c["own"].data_ptr(), c["recv_hand"].data_ptr(), c["rows_order"].data_ptr(),
                               c["cum_fast"].data_ptr(), c["counts_dst"].data_ptr(),
                               self._cap_over.data_ptr(), self._bad_meta.data_ptr(),
                               2 * n, n, M, H, S, E_r, C)
        nb = min(self._NBLOCKS, 2 * n)
        _C.ub_t1_dispatch_copy(c["own"].data_ptr(), c["recv_hand"].data_ptr(), c["rows_order"].data_ptr(),
                               c["rows_sorted"].data_ptr(), 2 * n, n, row_bytes, nb)
        _C.ub_t1_dispatch_push(c["rows_sorted"].data_ptr(), c["cum_fast"].data_ptr(),
                               c["counts_dst"].data_ptr(), self._peer_ptrs_dev.data_ptr(), S,
                               self.brank * C, self._meta_off + self.brank * 64, row_bytes, self._NBLOCKS)
        self._fence()

        _C.ub_ep_d2d_copy_async(c["recv_pad"].data_ptr(), self._sym_ptr, m_recv * row_bytes)
        _C.ub_ep_d2d_copy_async(c["meta_buf"].data_ptr(), self._sym_ptr + self._meta_off, S * 64)
        _C.ub_tn_recv_meta(c["recv_pad"].data_ptr(), c["meta_buf"].data_ptr(), c["meta_pack"].data_ptr(),
                           c["rw_pad"].data_ptr(), self._pad_over.data_ptr(),
                           m_recv, S, C, E_r, E_half, self.brank, align, m_pad_max, H, M)
        if use_direct:
            _C.ub_direct_back_meta(c["recv_pad"].data_ptr(), c["perm"].data_ptr(),
                                   c["order_back"].data_ptr(), c["valid_back"].data_ptr(),
                                   c["rid_back"].data_ptr(), c["kind_back"].data_ptr(),
                                   m_recv, n, H, M)
        _C.ub_t1_gather_rows(c["recv_pad"].data_ptr(), c["perm"].data_ptr(),
                             c["gathered"].data_ptr(), m_recv, H, M, min(self._NBLOCKS, m_recv))
        rx_perm = c["gathered"]
        if self.use_fp8_dispatch:
            import tile_kernels
            cast_kwargs = dict(fmt='e4m3', num_per_channels=32, round_sf=True,
                               use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
            fp8, fp8_u8, _raw, packed_sf = self._get_lean_cast_buffers(m_rows, H, dev)
            cast_x, cast_sf = tile_kernels.quant.per_token_cast(rx_perm, **cast_kwargs)
            _C.ub_t1_scatter_rows(cast_x.data_ptr(), c["pos_pad"].data_ptr(), fp8_u8.data_ptr(),
                                  m_recv, H, m_pad_max, min(self._NBLOCKS, m_recv))
            packed_sf.index_copy_(1, c["pos_pad"], cast_sf.T)
            recv_x = (fp8.detach(), packed_sf.T.detach())
        else:
            rx_pad = torch.empty((m_rows, H), dtype=torch.bfloat16, device=dev)
            _C.ub_t1_scatter_rows(rx_perm.data_ptr(), c["pos_pad"].data_ptr(), rx_pad.data_ptr(),
                                  m_recv, H * 2, m_rows, min(self._NBLOCKS, m_recv))
            recv_x = rx_pad
        if cumulative_stats is not None:
            try:
                cumulative_stats.add_(c["counts"].to(cumulative_stats.dtype))
            except Exception:  # noqa: BLE001
                pass
        self.last_n = n
        self.last_capacity = C
        self.last_m_recv = m_recv
        self.last_m_pad_max = m_pad_max
        self.last_cap_tier = c.get('cap_tier', '')
        self.last_fast_tn = True
        meta = dict(static=True, fast_tn=True, cache=c, pos_pad=c["pos_pad"], order_back=c["order_back"],
                    comb_idx=c["comb_idx"], rs_back=c["rs_back"], valid_back=c["valid_back"],
                    rem_valid_pad=c["rem_valid"], rem_tok_pad=c["rem_tok"],
                    T=T, K=K, n=n, H=H, M=M)
        if use_direct:
            meta["direct"] = True
        return _SyncOverlap(recv_x, None, c["rw_pad"], UBMemEPHandle(c["psum"], meta))

    def _combine_side_tn(self, x: torch.Tensor, meta: dict) -> None:
        """n4opt: fast_tn combine side work (expert-output pack, board write-back, fence, pull, prep, twin a2a)."""
        from deep_ep import _C
        c = meta["cache"]
        H, M, n, T = meta["H"], meta["M"], meta["n"], meta["T"]
        m_recv = c["m_recv"]
        row_bytes = M * 2
        _C.ub_t1_combine_pack(x.data_ptr(), c["comb_idx"].data_ptr(), c["rs_back"].data_ptr(),
                              c["valid_back"].data_ptr(), c["back_pad"].data_ptr(),
                              m_recv, H, M, min(self._NBLOCKS, m_recv))
        self._seg_copy(c["back_pad"], c["comb_src_row"], c["seg_dst_rank"],
                       c["comb_dst_row"], c["comb_rows"], M)
        self._fence()
        _C.ub_ep_d2d_copy_async(c["back_recv"].data_ptr(), self._sym_ptr + self._capA * row_bytes,
                                m_recv * row_bytes)
        _C.ub_tn_combine_prep(c["back_recv"].data_ptr(), c["comb_pack"].data_ptr(),
                              c["rem_valid"].data_ptr(), c["rem_tok"].data_ptr(),
                              self._bad_meta.data_ptr(), m_recv, T, n, H, M)
        _C.ub_t1_combine_twin(c["back_recv"].data_ptr(), c["comb_counts"].data_ptr(),
                              c["comb_back_tw_rows"].data_ptr(), c["comb_back_tw_j"].data_ptr(),
                              c["tw_out"].data_ptr(), H, M, min(self._NBLOCKS, n))
        dist.all_to_all_single(c["twin_in"], c["tw_out"], output_split_sizes=c["splits"],
                               input_split_sizes=c["splits"], group=self.group)

    def _combine_final_tn(self, meta: dict, bias: Any) -> EventOverlap:
        from deep_ep import _C
        c = meta["cache"]
        T, H, M, n, m_recv = meta["T"], meta["H"], meta["M"], meta["n"], c["m_recv"]
        bias_mode = 0
        bias_ptr = 0
        if bias is not None:
            assert isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16 and bias.is_contiguous() \
                and bias.ndim == 2 and int(bias.shape[1]) == H and int(bias.shape[0]) in (1, T), \
                "fast_tn combine bias must be contiguous bf16 [1, H] or [T, H]"
            bias_mode = 2 if int(bias.shape[0]) == T else 1
            bias_ptr = bias.data_ptr()
        ntiles = H // 128
        _C.ub_tn_combine_final(c["back_recv"].data_ptr(),
                               c["comb_own_counts"].data_ptr(), c["comb_own_offs"].data_ptr(),
                               c["comb_own_rows"].data_ptr(),
                               c["comb_twin_counts"].data_ptr(), c["comb_twin_offs"].data_ptr(),
                               c["comb_twin_j"].data_ptr(),
                               c["twin_in"].data_ptr(), bias_ptr, c["y_out"].data_ptr(),
                               T, n, H, M, m_recv, bias_mode, T * ntiles)
        return _SyncOverlap(c["y_out"], None)

    def _combine_static_tn(self, x: torch.Tensor, meta: dict, bias: Any) -> EventOverlap:
        """n4opt: T>1 static combine using fused pack/prep/twin/final kernels."""
        self._combine_side_tn(x, meta)
        return self._combine_final_tn(meta, bias)

    # ------------------------------------------------------------------ W1 direct combine (env-gated, T>1)
    def _combine_side_direct_tn(self, x: torch.Tensor, meta: dict) -> None:
        """W1 direct token-mailbox side chain: direct writes -> signal -> fused wait/reduce -> twin a2a."""
        from deep_ep import _C
        c = meta["cache"]
        T, K, H, M, n = meta["T"], meta["K"], meta["H"], meta["M"], meta["n"]
        m_recv = c["m_recv"]
        S = self.board_size
        assert c.get("direct_ready") is True and self._direct_alloc, "direct cache not ready"
        stride = self._direct_slot_stride
        assert stride == H * 2 + _DIRECT_SLOT_META_BYTES, (stride, H)
        nb_direct = min(self._NBLOCKS, max(1, m_recv))
        _C.ub_tn_combine_direct(
            x.data_ptr(), c["comb_idx"].data_ptr(), c["valid_back"].data_ptr(),
            c["rid_back"].data_ptr(), c["kind_back"].data_ptr(),
            self._peer_ptrs_dev.data_ptr(), self._direct_local_off, self._direct_relay_off,
            m_recv, n, H, M, c["C"], c["m_rows"], self.brank, S,
            c["bad_route"].data_ptr(), self._epoch.data_ptr(), nb_direct)
        _C.ub_signal_auto(self._peer_ptrs_dev.data_ptr(), self._flags_off, self.brank, S,
                          self._epoch.data_ptr())
        origin_board = self.twin_rank // self.board_size
        _C.ub_tn_relay_reduce(
            self._sym_ptr + self._direct_relay_off, c["twin_need"].data_ptr(),
            int(c["recv_idx_view"].data_ptr()),
            self._sym_ptr + self._flags_off, self._epoch.data_ptr(),
            c["relay_part"].data_ptr(), c["relay_err"].data_ptr(),
            T, K, n, H, S, c["E"], c["E_r"], origin_board, _DIRECT_WAIT_MAX_SPINS)
        dist.all_to_all_single(c["remote_part"], c["relay_part"],
                               output_split_sizes=c["direct_splits"],
                               input_split_sizes=c["direct_splits"], group=self.group)

    def _combine_final_direct_tn(self, meta: dict, bias: Any) -> EventOverlap:
        """W1 direct final: validate token completion and reduce local slots + remote_part + bias once to bf16."""
        from deep_ep import _C
        c = meta["cache"]
        T, K, H, M, n = meta["T"], meta["K"], meta["H"], meta["M"], meta["n"]
        assert c.get("direct_ready") is True and self._direct_alloc, "direct cache not ready"
        bias_mode = 0
        bias_ptr = 0
        if bias is not None:
            assert isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16 and bias.is_contiguous() \
                and bias.ndim == 2 and int(bias.shape[1]) == H and int(bias.shape[0]) in (1, T), \
                "fast_tn direct combine bias must be contiguous bf16 [1, H] or [T, H]"
            bias_mode = 2 if int(bias.shape[0]) == T else 1
            bias_ptr = bias.data_ptr()
        _C.ub_tn_combine_final_direct(
            self._sym_ptr + self._direct_local_off, c["route_kind"].data_ptr(),
            c["remote_part"].data_ptr(), bias_ptr, c["y_out"].data_ptr(),
            self._epoch.data_ptr(), c["token_err"].data_ptr(),
            T, K, n, H, bias_mode, T * (H // 128))
        _C.ub_direct_error_scan(c["token_err"].data_ptr(), c["relay_err"].data_ptr(),
                                T, self._bad_combine.data_ptr())
        return _SyncOverlap(c["y_out"], None)

    def _combine_direct_tn(self, x: torch.Tensor, meta: dict, bias: Any) -> EventOverlap:
        self._combine_side_direct_tn(x, meta)
        return self._combine_final_direct_tn(meta, bias)

    # ------------------------------------------------------------------ split combine (shared-expert overlap)
    def combine_begin(self, x: torch.Tensor, handle: EPHandle) -> dict | None:
        """Start the combine side work (pack/fence/prep/twin a2a) on a persistent side stream so the caller can
        run the shared-expert GEMM on the main stream concurrently; returns None when the fast overlap path is
        not applicable (caller must fall back to combine())."""
        if not self._overlap_enabled:
            return None
        meta = handle.meta
        fast_env = os.environ.get('UB950_EP_FAST', '1').lower() not in ('0', 'false', 'no', 'off')
        idx = self._ev_pos
        self._ev_pos = (idx + 1) % 256
        ev_routed = self._ev_routed_pool[idx]
        ev_comb = self._ev_comb_pool[idx]
        main = torch.npu.current_stream()
        if not meta.get("static"):
            # n4opt C2b: dynamic (prefill, eager) combine side work overlaps the shared-expert GEMM on main.
            dyn_env = os.environ.get('UB950_EP_OVERLAP_DYN', '1').lower() not in ('0', 'false', 'no', 'off')
            if not dyn_env or not x.is_contiguous() or int(x.shape[1]) != int(meta['H']):
                return None
            T, H = int(meta['T']), int(meta['H'])
            dev = x.device
            # y and twin_in allocated on the main stream: y is written on side then finalized on main;
            # twin_in is written by the HCCL twin a2a on side and read on main after ev_comb wait.
            y = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
            twin_in = torch.empty((int(meta['cnt_mr']), H), dtype=torch.bfloat16, device=dev)
            # v2.5 accepted (W3b/W3c): default on (side-stream rem reduction overlaps shared-expert GEMM)
            side_rem = os.environ.get('UB950_EP_SIDE_REM', '1').lower() not in ('0', 'false', 'no', 'off')
            state = {"meta": meta, "ev_comb": ev_comb, "kind": "dyn", "y": y, "twin_in": twin_in,
                     "side_rem": side_rem}
            ev_routed.record(main)
            with torch.npu.stream(self._side_stream):
                self._side_stream.wait_event(ev_routed)
                self._combine_side_dyn(x, meta, y, twin_in, side_rem=side_rem)
                ev_comb.record(self._side_stream)
            return state
        c = meta.get("cache", {})
        kind = None
        if (meta.get("fast") and fast_env and x.is_contiguous()
                and int(x.shape[0]) == c.get("m_rows") and int(x.shape[1]) == c.get("H")
                and int(c.get("H", 0)) % 128 == 0):
            kind = "t1"
        elif (meta.get("fast_tn") and fast_env
                and os.environ.get('UB950_EP_FAST_TN', '1').lower() not in ('0', 'false', 'no', 'off')
                and os.environ.get('UB950_EP_OVERLAP_TN', '1').lower() not in ('0', 'false', 'no', 'off')
                and x.is_contiguous()
                and int(x.shape[0]) == c.get("m_rows") and int(x.shape[1]) == c.get("H")
                and int(c.get("H", 0)) % 128 == 0):
            kind = "tn"
        if kind is None:
            return None
        direct = bool(kind == "tn" and self._direct_combine_ready(meta, c))
        state = {"meta": meta, "cache": c, "ev_comb": ev_comb, "kind": kind}
        if direct:
            state["direct"] = True
        ev_routed.record(main)
        with torch.npu.stream(self._side_stream):
            self._side_stream.wait_event(ev_routed)
            if kind == "tn":
                if direct:
                    self._combine_side_direct_tn(x, meta)
                else:
                    self._combine_side_tn(x, meta)
            else:
                self._combine_side_t1(x, meta)
            ev_comb.record(self._side_stream)
        return state

    def combine_end(self, state: dict, bias: Any) -> EventOverlap:
        """Join the side-stream combine work with the main stream (after shared-expert GEMM) and finish reduce."""
        torch.npu.current_stream().wait_event(state["ev_comb"])
        if state.get("kind") == "dyn":
            return self._combine_final_dyn(state["meta"], state["y"], state["twin_in"], bias,
                                           side_rem=bool(state.get("side_rem", False)))
        if state.get("kind") == "tn":
            if state.get("direct") is True:
                return self._combine_final_direct_tn(state["meta"], bias)
            return self._combine_final_tn(state["meta"], bias)
        return self._combine_final_t1(state["meta"], bias)

    def _combine_static(self, x: torch.Tensor, meta: dict, bias: Any) -> EventOverlap:
        dev = x.device
        c = meta['cache']
        T, H, M, n, m_recv = meta['T'], meta['H'], meta['M'], meta['n'], c['m_recv']
        row_bytes = M * 2
        from deep_ep import _C
        gather = x.index_select(0, meta['comb_idx'])
        back_pad = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
        back_pad[:, :H] = gather
        sb = torch.empty((m_recv, 4), dtype=torch.int32, device=dev)
        rs = meta['rs_back']
        sb[:, 0] = rs[:, 0]
        sb[:, 1] = rs[:, 3]
        sb[:, 2] = meta['valid_back'].to(torch.int32)
        sb[:, 3] = 0
        back_pad[:, H:H + 8] = sb.view(torch.bfloat16)
        self._seg_copy(back_pad, c['comb_src_row'], c['seg_dst_rank'], c['comb_dst_row'], c['comb_rows'], M)
        self._fence()
        back_recv = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
        _C.ub_ep_d2d_copy_async(back_recv.data_ptr(), self._sym_ptr + self._capA * row_bytes, m_recv * row_bytes)
        bs = back_recv[:, H:H + 8].contiguous().view(torch.int32).reshape(m_recv, 4)
        out_slot = bs[:, 0].to(torch.int64)
        origin = bs[:, 1]
        validb = bs[:, 2] != 0
        payload = back_recv[:, :H]
        y = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        mask_own = validb & (origin == 0) & (out_slot >= 0) & (out_slot < T)
        idx_own = torch.where(mask_own, out_slot, torch.zeros_like(out_slot))
        y.index_add_(0, idx_own, payload.masked_fill((~mask_own).unsqueeze(1), 0.0))
        mask_tw = validb & (origin == 1) & (out_slot >= 0) & (out_slot < n)
        j_safe = torch.where(mask_tw, out_slot, torch.zeros_like(out_slot))
        tw_out = torch.zeros((n, H), dtype=torch.bfloat16, device=dev)
        tw_out.index_add_(0, j_safe, payload.masked_fill((~mask_tw).unsqueeze(1), 0.0))
        twin_in = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(twin_in, tw_out, output_split_sizes=c['splits'], input_split_sizes=c['splits'],
                               group=self.group)
        mask_rem = meta['rem_valid_pad']
        idx_rem = torch.where(mask_rem, meta['rem_tok_pad'], torch.zeros_like(meta['rem_tok_pad']))
        y.index_add_(0, idx_rem, twin_in.masked_fill((~mask_rem).unsqueeze(1), 0.0))
        if bias is not None:
            y = y + bias
        return _SyncOverlap(y, None)

    # ------------------------------------------------------------------ dynamic prefill (eager)
    def _dispatch_dynamic(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                          cumulative_stats, num_experts: int, align: int, layer_idx: int) -> EventOverlap:
        from deep_ep import _C
        dev = x.device
        T, H = int(x.shape[0]), int(x.shape[1])
        K = int(topk_idx.shape[1])
        S, D, W = self.board_size, self.num_boards, self.num_ranks
        M = self._sym_M
        row_bytes = M * 2
        E = int(num_experts)
        assert T <= self.num_max_tokens_per_rank, (T, self.num_max_tokens_per_rank)
        E_r = E // W
        E_half = E // D
        n = T * K
        dyn_fast = os.environ.get('UB950_EP_DYN', '1').lower() not in ('0', 'false', 'no', 'off')

        idx = topk_idx.reshape(-1).to(torch.int64)
        wts = topk_weights.reshape(-1).to(torch.float32)
        toks = torch.arange(T, dtype=torch.int64, device=dev).unsqueeze(1).expand(T, K).reshape(-1)
        valid = (idx >= 0) & (idx < E)
        safe = torch.where(valid, idx, torch.zeros_like(idx))
        dest_rank = torch.div(safe, E_r, rounding_mode='floor')
        dest_board = torch.div(dest_rank, S, rounding_mode='floor')
        own_mask = valid & (dest_board == self.board)
        rem_mask = valid & (dest_board != self.board)

        # --- remote handoff to twin (dynamic counts via one tiny full-group a2a + host read)
        ar_n = self._cached_arange(n, torch.int64, dev) if dyn_fast else torch.arange(n, dtype=torch.int64, device=dev)
        rem_order_full = own_order_full = cnt_work = None
        dedup_hand = (dyn_fast
                      and os.environ.get('UB950_EP_DEDUP_HAND', '0').lower() not in ('0', 'false', 'no', 'off')
                      and H % 2 == 0 and (M - H) >= 6 * K)
        # v2.5 accepted (W3c): overlap count a2a with the local stable argsorts (default on; =0 rollback)
        async_cnt = (dyn_fast and not dedup_hand
                     and os.environ.get('UB950_EP_DYN_ASYNC_CNT', '1').lower()
                     not in ('0', 'false', 'no', 'off'))
        twin_T = T
        if dyn_fast:
            rem_sum = rem_mask.sum()
            own_sum = own_mask.sum()
            if dedup_hand:
                # v2.5 staged: exchange [T, rem_sum] with twin so hand can carry all T token rows once
                # (validated by per-entry metadata in the row tail) instead of one row per remote entry.
                cnt_vec2 = torch.zeros((2 * W,), dtype=torch.int64, device=dev)
                cnt_vec2[2 * self.twin_rank] = T
                cnt_vec2[2 * self.twin_rank + 1] = rem_sum
                cnt_out2 = torch.empty((2 * W,), dtype=torch.int64, device=dev)
                dist.all_to_all_single(cnt_out2, cnt_vec2, group=self.group)
                twin_vals = cnt_out2[2 * self.twin_rank:2 * self.twin_rank + 2]
                vals = torch.stack((rem_sum, own_sum, twin_vals[0], twin_vals[1])).cpu().tolist()
                cnt_mr, cnt_own, twin_T, recv_cnt = [int(v) for v in vals]
            else:
                # n4opt C2: build the twin-count vector on device and merge the two host reads (local rem/own
                # counts and twin's count) into a single .cpu().tolist() sync per layer (was 2 syncs).
                cnt_vec = torch.zeros(W, dtype=torch.int64, device=dev)
                cnt_vec[self.twin_rank] = rem_sum
                cnt_out = torch.empty(W, dtype=torch.int64, device=dev)
                if async_cnt:
                    cnt_work = dist.all_to_all_single(cnt_out, cnt_vec, group=self.group, async_op=True)
                    # v2.5 staged: overlap the two full stable argsorts with the HCCL count exchange.
                    rem_order_full = self._argsort(torch.where(rem_mask, ar_n, ar_n + n), 2 * n)
                    own_order_full = self._argsort(torch.where(own_mask, ar_n, ar_n + n), 2 * n)
                    cnt_work.wait()
                else:
                    dist.all_to_all_single(cnt_out, cnt_vec, group=self.group)
                cnt_mr, cnt_own, recv_cnt = [
                    int(v) for v in torch.stack((rem_sum, own_sum, cnt_out[self.twin_rank])).cpu().tolist()]
        else:
            cnt_mr, cnt_own = [int(v) for v in torch.stack((rem_mask.sum(), own_mask.sum())).cpu().tolist()]
            cnt_vec = torch.zeros(W, dtype=torch.int64, device=dev)
            cnt_vec[self.twin_rank] = cnt_mr
            cnt_out = torch.empty(W, dtype=torch.int64, device=dev)
            dist.all_to_all_single(cnt_out, cnt_vec, group=self.group)
            recv_cnt = int(cnt_out[self.twin_rank].item())
        self._trace('dispatch-dyn: cnt_mr=%d recv_cnt=%d peer_T=%d dedup=%s' % (
            cnt_mr, recv_cnt, twin_T, dedup_hand))
        # v2.5 accepted (W3b/W3c): async hand a2a overlapped with own_rows packing (default on; =0 rollback)
        async_hand = os.environ.get('UB950_EP_DYN_ASYNC_HAND', '1').lower() not in ('0', 'false', 'no', 'off')
        hand_work = None
        hand_recv_raw = None
        if dedup_hand:
            rem_m2 = rem_mask.view(T, K)
            tok_m2 = toks.view(T, K)
            safe_m2 = safe.view(T, K)
            wts_m2 = wts.view(T, K)
            rem_tok = tok_m2[rem_m2]
            # remote entries in the same (token-major, rank) order the baseline rem_order yields
            # per-(token, route) metadata packed in each token row's unused tail columns:
            #   int32 [K] rem_valid | [K] lex(-1 if not rem) | [K] weight bits
            tail = torch.empty((T, 3 * K), dtype=torch.int32, device=dev)
            tail[:, 0:K] = rem_m2.to(torch.int32)
            lex_m2 = torch.where(rem_m2, torch.remainder(safe_m2, E_half), torch.full_like(safe_m2, -1))
            tail[:, K:2 * K] = lex_m2.to(torch.int32)
            w_m2 = torch.where(rem_m2, wts_m2, torch.zeros_like(wts_m2)).contiguous()
            tail[:, 2 * K:3 * K] = w_m2.view(torch.int32)
            hand = torch.empty((T, M), dtype=torch.bfloat16, device=dev)
            hand[:, :H] = x
            hand[:, H:H + 6 * K] = tail.view(torch.bfloat16)
            hand_recv_raw = torch.empty((twin_T, M), dtype=torch.bfloat16, device=dev)
            in_splits = self._twin_splits(T)
            out_splits = self._twin_splits(twin_T)
            if async_hand:
                hand_work = dist.all_to_all_single(hand_recv_raw, hand, output_split_sizes=out_splits,
                                                   input_split_sizes=in_splits, group=self.group, async_op=True)
            else:
                dist.all_to_all_single(hand_recv_raw, hand, output_split_sizes=out_splits,
                                       input_split_sizes=in_splits, group=self.group)
        else:
            if cnt_mr > 0:
                rem_order = (rem_order_full[:cnt_mr] if rem_order_full is not None else
                             self._argsort(torch.where(rem_mask, ar_n, ar_n + n), 2 * n)[:cnt_mr])
                rem_tok = toks.index_select(0, rem_order)
                rem_exp = safe.index_select(0, rem_order)
                rem_w = wts.index_select(0, rem_order)
                hand = self._pack4(x.index_select(0, rem_tok),
                                   (self._cached_arange(cnt_mr, torch.int64, dev) if dyn_fast else
                                    torch.arange(cnt_mr, dtype=torch.int64, device=dev)),
                                   torch.remainder(rem_exp, E_half), rem_w,
                                   (self._cached_ones(cnt_mr, torch.int32, dev) if dyn_fast else
                                    torch.ones(cnt_mr, dtype=torch.int32, device=dev)))
            else:
                rem_tok = torch.empty(0, dtype=torch.int64, device=dev)
                hand = torch.empty((0, M), dtype=torch.bfloat16, device=dev)
            recv_hand = torch.empty((recv_cnt, M), dtype=torch.bfloat16, device=dev)
            in_splits = self._twin_splits(cnt_mr)
            out_splits = self._twin_splits(recv_cnt)
            if async_hand:
                hand_work = dist.all_to_all_single(recv_hand, hand, output_split_sizes=out_splits,
                                                   input_split_sizes=in_splits, group=self.group, async_op=True)
            else:
                dist.all_to_all_single(recv_hand, hand, output_split_sizes=out_splits,
                                       input_split_sizes=in_splits, group=self.group)

        # --- own-board entries
        if cnt_own > 0:
            own_order = (own_order_full[:cnt_own] if own_order_full is not None else
                         self._argsort(torch.where(own_mask, ar_n, ar_n + n), 2 * n)[:cnt_own])
            own_tok = toks.index_select(0, own_order)
            own_exp = safe.index_select(0, own_order)
            own_rows = self._pack4(x.index_select(0, own_tok), own_tok,
                                   torch.remainder(own_exp, E_half), wts.index_select(0, own_order),
                                   (self._cached_zeros(cnt_own, torch.int32, dev) if dyn_fast else
                                    torch.zeros(cnt_own, dtype=torch.int32, device=dev)))
        else:
            own_rows = torch.empty((0, M), dtype=torch.bfloat16, device=dev)
        if hand_work is not None:
            hand_work.wait()
        if dedup_hand:
            # expand received token rows back to one row per remote entry (j = token-major valid order)
            meta_tail = hand_recv_raw[:, H:H + 6 * K].contiguous().view(torch.int32).view(twin_T, 3, K)
            valid_e = meta_tail[:, 0, :].reshape(-1) != 0
            t_idx = torch.arange(twin_T, dtype=torch.int64, device=dev).unsqueeze(1).expand(twin_T, K).reshape(-1)[valid_e]
            lex_e = meta_tail[:, 1, :].reshape(-1)[valid_e].to(torch.int32)
            w_e = meta_tail[:, 2, :].reshape(-1)[valid_e]
            recv_hand = torch.empty((recv_cnt, M), dtype=torch.bfloat16, device=dev)
            if recv_cnt > 0:
                recv_hand[:, :H] = hand_recv_raw[:, :H].index_select(0, t_idx)
                slots_exp = torch.empty((recv_cnt, 4), dtype=torch.int32, device=dev)
                slots_exp[:, 0] = torch.arange(recv_cnt, dtype=torch.int32, device=dev)
                slots_exp[:, 1] = lex_e
                slots_exp[:, 2] = w_e
                slots_exp[:, 3] = 1
                recv_hand[:, H:H + 8] = slots_exp.view(torch.bfloat16)
        if cnt_own > 0 and recv_cnt > 0:
            rows = torch.cat((own_rows, recv_hand), dim=0)
        elif cnt_own > 0:
            rows = own_rows
        else:
            rows = recv_hand
        R = cnt_own + recv_cnt

        # --- board-local destination distribution + exact 4x4 count matrix
        if R > 0:
            slots_r = self._unpack_slots(rows, H)
            lex = slots_r[:, 1].to(torch.int64)
            valid_lex = (lex >= 0) & (lex < E_half)
            self._bad_meta.add_((~valid_lex).sum().to(torch.int64))
            lex_s = torch.where(valid_lex, lex, torch.zeros_like(lex))
            d = torch.div(lex_s, E_r, rounding_mode='floor')
            # n4opt C2: broadcast-compare + reduce instead of scatter_add int64 (+ ones). Microbench on NPU
            # (bench_counts_npu): S=4 n=2616 scatter+ones 0.69 ms -> 0.031 ms (22x).
            if dyn_fast:
                ar_s = self._cached_arange(S, torch.int64, dev)
                counts_in = (d.unsqueeze(1) == ar_s.unsqueeze(0)).sum(0, dtype=torch.int64)
            else:
                counts_in = torch.zeros(S, dtype=torch.int64, device=dev)
                counts_in.scatter_add_(0, d, torch.ones(R, dtype=torch.int64, device=dev))
        else:
            d = torch.empty(0, dtype=torch.int64, device=dev)
            counts_in = torch.zeros(S, dtype=torch.int64, device=dev)
        counts_in_i32 = counts_in.to(torch.int32)
        # v2.5 accepted (W3b/W3c): all_gather_into_tensor board counts, optionally overlapped with local
        # sort/cumsum (both default on; set either to 0 to roll back)
        use_ag_into = os.environ.get('UB950_EP_DYN_AG_INTO', '1').lower() not in ('0', 'false', 'no', 'off')
        use_ag_async = use_ag_into and os.environ.get('UB950_EP_DYN_AG_ASYNC', '1').lower() not in (
            '0', 'false', 'no', 'off')
        pre_order = pre_rows_sorted = pre_cum = None
        if use_ag_into:
            mat = torch.empty((S, S), dtype=torch.int32, device=dev)
            if use_ag_async:
                ag_work = dist.all_gather_into_tensor(mat.view(-1), counts_in_i32, group=self.board_group, async_op=True)
                # overlap board count exchange with local sort/pack of the incoming rows
                if R > 0:
                    pre_order = self._argsort(d, S)
                    pre_rows_sorted = rows.index_select(0, pre_order)
                pre_cum = torch.cumsum(counts_in, dim=0) - counts_in
                ag_work.wait()
            else:
                dist.all_gather_into_tensor(mat.view(-1), counts_in_i32, group=self.board_group)
        else:
            gathered = [torch.empty_like(counts_in_i32) for _ in range(S)]
            dist.all_gather(gathered, counts_in_i32, group=self.board_group)
            mat_rows = [counts_in_i32 if r == self.brank else gathered[r] for r in range(S)]
            mat = torch.stack(mat_rows, dim=0)                             # [src brank][dst brank]
        mat_list = mat.cpu().tolist()
        cnt_rs = [int(mat_list[s][self.brank]) for s in range(S)]
        m_recv = sum(cnt_rs)
        if m_recv > self._capA:
            raise RuntimeError('UBMemEPBuffer dynamic region A overflow: m_recv=%d > capA=%d' % (m_recv, self._capA))
        if R > self._capB:
            raise RuntimeError('UBMemEPBuffer dynamic region B overflow: R=%d > capB=%d' % (R, self._capB))
        row_pref = torch.cumsum(mat, dim=0) - mat
        base_A = row_pref[self.brank].to(torch.int64)
        col_pref = torch.cumsum(mat, dim=1) - mat
        comb_dst_row = self._capA + col_pref[:, self.brank].to(torch.int64)
        counts_in_list = [int(mat_list[self.brank][e]) for e in range(S)]
        cnt_rs_t = mat[:, self.brank].to(torch.int64)
        cum = pre_cum if pre_cum is not None else (torch.cumsum(counts_in, dim=0) - counts_in)
        if R > 0:
            if pre_rows_sorted is not None:
                rows_sorted = pre_rows_sorted
            else:
                order = self._argsort(d, S)
                rows_sorted = rows.index_select(0, order)
            self._seg_copy(rows_sorted, cum, self._seg_dst_rank, base_A, counts_in, M)
        self._fence()

        # --- pull exact rows out of region A (source-rank blocks are contiguous [0, m_recv))
        if m_recv > 0:
            recv_stage = torch.empty((m_recv, M), dtype=torch.bfloat16, device=dev)
            _C.ub_ep_d2d_copy_async(recv_stage.data_ptr(), self._sym_ptr, m_recv * row_bytes)
            slots = self._unpack_slots(recv_stage, H)
            out_slot = slots[:, 0].to(torch.int64)
            lex = slots[:, 1].to(torch.int64)
            w_recv = slots[:, 2].contiguous().view(torch.float32)
            origin = slots[:, 3]
            rx = recv_stage[:, :H]
            le = torch.remainder(lex, E_r)
            perm = self._argsort(le, E_r)
            le_sorted = le.index_select(0, perm)
            # n4opt C2: E_r=52 broadcast-compare + reduce replaces scatter_add int64 (+ ones):
            # microbench t436 scatter+ones 0.34 ms -> 0.032 ms (11x); t2048 1.16 ms -> 0.034 ms (35x).
            if dyn_fast:
                ar_e = self._cached_arange(E_r, torch.int64, dev)
                counts_le = (le_sorted.unsqueeze(1) == ar_e.unsqueeze(0)).sum(0, dtype=torch.int64)
            else:
                counts_le = torch.zeros(E_r, dtype=torch.int64, device=dev)
                counts_le.scatter_add_(0, le_sorted, torch.ones(m_recv, dtype=torch.int64, device=dev))
            aligned = torch.where(counts_le > 0,
                                  torch.div(counts_le + (align - 1), align, rounding_mode='floor') * align,
                                  torch.zeros_like(counts_le))
            psum_aligned = torch.cumsum(aligned, dim=0)
            if dyn_fast:
                # n4opt C2: no per-layer host sync for m_pad. Per-expert aligned block <= count + align - 1
                # (0 when count==0), so total aligned <= m_recv + E_r*(align-1); round up to align so
                # grouped-GEMM M stays in the prewarmed 64-aligned domain. Downstream (DeepGEMM psum layout +
                # swiglu) bounds reads by psum valid-end, so rows beyond the actual padded total are unused.
                m_pad = ((m_recv + E_r * (align - 1) + align - 1) // align) * align
            else:
                m_pad = int(psum_aligned[-1].item())
            starts = torch.cumsum(counts_le, dim=0) - counts_le
            block_start = psum_aligned - aligned
            # DeepGEMM/tile_kernels psum-layout contract: valid-token end row per expert.
            psum = (block_start + counts_le).to(torch.int32)
            ar = torch.arange(m_recv, dtype=torch.int64, device=dev)
            pos_pad = block_start.index_select(0, le_sorted) + (ar - starts.index_select(0, le_sorted))
            cast_rows = rx.index_select(0, perm)
            rw_pad = torch.zeros((m_pad,), dtype=torch.float32, device=dev)
            rw_pad.index_copy_(0, pos_pad, w_recv.index_select(0, perm))
            if cumulative_stats is not None:
                try:
                    cumulative_stats.add_(counts_le.to(cumulative_stats.dtype))
                except Exception:  # noqa: BLE001
                    pass
            if self.use_fp8_dispatch:
                recv_x = self._lean_cast_scatter(cast_rows, pos_pad, m_pad, H, dev, persistent=False,
                                                 zero_init=not dyn_fast)
            else:
                rx_pad = (torch.empty if dyn_fast else torch.zeros)((m_pad, H), dtype=torch.bfloat16, device=dev)
                rx_pad.index_copy_(0, pos_pad, cast_rows)
                recv_x = rx_pad
            src_of = torch.repeat_interleave(torch.arange(S, dtype=torch.int64, device=dev), cnt_rs_t)
            # x[pos_pad] is in expert-sorted (perm) order: align out_slot/origin/src with it, then sort by source
            src_sorted = src_of.index_select(0, perm)
            order_back = self._argsort(src_sorted, S)
            out_back = out_slot.index_select(0, perm).index_select(0, order_back)
            orig_back = origin.index_select(0, perm).index_select(0, order_back)
            comb_idx = pos_pad.index_select(0, order_back)
            seg_src_row_B = torch.cumsum(cnt_rs_t, dim=0) - cnt_rs_t
        else:
            psum = torch.zeros(E_r, dtype=torch.int32, device=dev)
            m_pad = 1 if self.use_fp8_dispatch else 0
            if self.use_fp8_dispatch:
                import tile_kernels
                recv_x = tile_kernels.quant.per_token_cast(
                    torch.zeros((1, H), dtype=torch.bfloat16, device=dev), fmt='e4m3', num_per_channels=32,
                    round_sf=True, use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True)
            else:
                recv_x = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
            rw_pad = torch.zeros(m_pad, dtype=torch.float32, device=dev)
            pos_pad = torch.empty(0, dtype=torch.int64, device=dev)
            order_back = torch.empty(0, dtype=torch.int64, device=dev)
            out_back = torch.empty(0, dtype=torch.int32, device=dev)
            orig_back = torch.empty(0, dtype=torch.int32, device=dev)
            comb_idx = torch.empty(0, dtype=torch.int64, device=dev)
            seg_src_row_B = torch.cumsum(cnt_rs_t, dim=0) - cnt_rs_t

        # back-block offsets on my buffer B (blocks by sender expert brank, sizes = my outgoing counts)
        back_off_host = []
        acc = 0
        for e in range(S):
            back_off_host.append(acc)
            acc += counts_in_list[e]
        meta = dict(static=False, T=T, K=K, n=n, H=H, M=M, S=S, E=E, E_r=E_r, E_half=E_half, align=align,
                    m_recv=m_recv, m_pad=m_pad, pos_pad=pos_pad, order_back=order_back, comb_idx=comb_idx,
                    out_back=out_back, orig_back=orig_back, cnt_rs=cnt_rs, cnt_rs_t=cnt_rs_t,
                    seg_src_row_B=seg_src_row_B, comb_dst_row=comb_dst_row,
                    rem_tok=rem_tok, cnt_mr=cnt_mr, recv_cnt=recv_cnt, R=R,
                    back_counts_host=counts_in_list, back_off_host=back_off_host,
                    keep=[hand, recv_hand, rows, cum, mat, base_A])
        if os.environ.get('UB_EP_DEBUG'):
            print('[ub_ep][r%d L%s] dyn dispatch T=%d K=%d cnt_own=%d cnt_mr=%d recv_cnt=%d R=%d cnt_rs=%s '
                  'counts_in=%s m_recv=%d m_pad=%d' % (
                      self.rank_idx, str(layer_idx), T, K, cnt_own, cnt_mr, recv_cnt, R, cnt_rs,
                      counts_in_list, m_recv, m_pad), flush=True)
        self.last_n = n
        self.last_m_recv = m_recv
        return _SyncOverlap(recv_x, None, rw_pad, UBMemEPHandle(psum, meta))

    def _combine_side_dyn(self, x: torch.Tensor, meta: dict, y: torch.Tensor, twin_in: torch.Tensor,
                          side_rem: bool = False) -> None:
        """n4opt C2b: dynamic combine side work (expert-output pack/write-back/fence/pull, own+twin partial
        reduction into pre-zeroed y and tw_out, twin cross-board a2a into preallocated twin_in)."""
        from deep_ep import _C
        dev = x.device
        T, H, M, S = meta['T'], meta['H'], meta['M'], meta['S']
        row_bytes = M * 2
        m_recv = meta['m_recv']
        R = meta['R']
        if m_recv > 0:
            y_pack = x.index_select(0, meta['comb_idx'])
            out_back = meta['out_back']
            orig_back = meta['orig_back']
            valid_one = self._cached_ones(m_recv, torch.int32, dev)
            back_rows = self._pack4(y_pack, out_back, orig_back, valid_one,
                                    self._cached_zeros(m_recv, torch.int32, dev))
            self._seg_copy(back_rows, meta['seg_src_row_B'], self._seg_dst_rank, meta['comb_dst_row'],
                           meta['cnt_rs_t'], M)
        self._fence()

        back_stage = torch.empty((R, M), dtype=torch.bfloat16, device=dev)
        if R > 0:
            # region B processor blocks are contiguous [0, R) from capA (row order preserved)
            _C.ub_ep_d2d_copy_async(back_stage.data_ptr(),
                                    self._sym_ptr + self._capA * row_bytes, R * row_bytes)
        recv_cnt = meta['recv_cnt']
        cnt_mr = meta['cnt_mr']
        if R > 0:
            slots = self._unpack_slots(back_stage, H)
            out_slot = slots[:, 0].to(torch.int64)
            origin = slots[:, 1]
            valid = slots[:, 2] != 0
            payload = back_stage[:, :H]
            mask_own = valid & (origin == 0)
            idx_own = torch.where(mask_own, out_slot, torch.zeros_like(out_slot))
            y.index_add_(0, idx_own, payload.masked_fill((~mask_own).unsqueeze(1), 0.0))
            mask_tw = valid & (origin == 1)
            j_safe = torch.where(mask_tw, out_slot, torch.zeros_like(out_slot))
            tw_out = torch.zeros((recv_cnt, H), dtype=torch.bfloat16, device=dev)
            if recv_cnt > 0:
                tw_out.index_add_(0, j_safe, payload.masked_fill((~mask_tw).unsqueeze(1), 0.0))
        else:
            tw_out = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
        in_splits = self._twin_splits(recv_cnt)
        out_splits = self._twin_splits(cnt_mr)
        dist.all_to_all_single(twin_in, tw_out, output_split_sizes=out_splits,
                               input_split_sizes=in_splits, group=self.group)
        if side_rem and cnt_mr > 0:
            # v2.5 staged: receive board is on this side stream order; add remote partials here
            # (overlaps the caller's shared-expert GEMM on the main stream) instead of in combine_end.
            y.index_add_(0, meta['rem_tok'], twin_in)

    @staticmethod
    def _combine_final_dyn(meta: dict, y: torch.Tensor, twin_in: torch.Tensor, bias: Any,
                           side_rem: bool = False) -> EventOverlap:
        if not side_rem and int(meta['cnt_mr']) > 0:
            y.index_add_(0, meta['rem_tok'], twin_in)
        if bias is not None:
            y = y + bias
        return _SyncOverlap(y, None)

    def _combine_dynamic(self, x: torch.Tensor, meta: dict, bias: Any) -> EventOverlap:
        dev = x.device
        T, H = meta['T'], meta['H']
        y = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        twin_in = torch.empty((int(meta['cnt_mr']), H), dtype=torch.bfloat16, device=dev)
        self._combine_side_dyn(x, meta, y, twin_in)
        return self._combine_final_dyn(meta, y, twin_in, bias)
