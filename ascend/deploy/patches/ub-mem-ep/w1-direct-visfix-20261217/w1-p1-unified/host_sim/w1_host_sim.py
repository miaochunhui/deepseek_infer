# -*- coding: utf-8 -*-
"""W1 Direct Token Mailbox + Token-Partial Return: CPU reference simulator and negative harness.

Scope: host-only (no NPU, no torch/NPU runtime). Models the frozen W1 DESIGN.md protocol on top of
the pinned P1b+engram baseline geometry and compares it against the old combine path (prep/twin a2a/final).
The model is algorithmic/byte-accounting level, not a cycle simulator. All writes go through a bounds/
policy checker so out-of-bounds or old-path overwrites raise immediately.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

import numpy as np

# --------------------------------------------------------------------------- constants (DESIGN.md / baseline)
W = 8                 # ranks
D = 2                 # boards
S = 4                 # ranks per board
H = 5120
M = ((H + 8 + 255) // 256) * 256   # _row_len(5120) = 5376 bf16 elems
ROW_BYTES = M * 2                   # 10752
PAYLOAD_BYTES = H * 2               # 10240
SLOT_STRIDE = H * 2 + 64            # 10304
META_BYTES = 64
K = 6
E = 416
E_R = E // W                        # 52 experts per rank
E_HALF = E // D                     # 208 experts per board
N_FAST_MAX = 192
TAIL_ROWS = 8
ALIGN = 64
M_PAD_MAX = E_R * ALIGN             # 3328 (design production/tight align64)
M_ROWS = M_PAD_MAX + 1              # 3329 = x rows for combine_direct xrow bounds

# production constructor: num_max_tokens_per_rank=2048, K=6 -> n_max=12288
PROD_N_MAX = 2048 * K
TIGHT_N_MAX = 96 * K

# baseline fast_t1/fast_tn guards (ub_ep.py)
def fast_t1_guard(T: int, n: int, C: int, m_recv: int, E_r: int, S: int, H_: int) -> bool:
    return (T == 1 and E_r <= 128 and S <= 8 and m_recv <= 128 and m_recv % 4 == 0
            and H_ <= 16384 and H_ % 16 == 0)

def fast_tn_guard(T: int, n: int, C: int, m_recv: int, E_r: int, S: int, H_: int) -> bool:
    return (T > 1 and T <= 64 and n <= 192 and E_r <= 128 and S <= 8 and m_recv <= 896
            and m_recv % 4 == 0 and H_ % 128 == 0)

CAP_TIER = {1: (6.0, 16, 'cap6'), 2: (6.0, 16, 'cap6'), 4: (6.0, 16, 'cap6'),
            8: (8.0, 32, 'default'), 16: (8.0, 40, 'default40'), 24: (8.0, 124, 'margin124'),
            32: (8.0, 124, 'margin124')}

def stat_capacity(num_rows: int, num_buckets: int, sigma: float = 6.0, margin: int = 16) -> int:
    if num_rows <= 0:
        return 1
    p = 1.0 / num_buckets
    mean = num_rows * p
    std = math.sqrt(num_rows * p * (1.0 - p))
    return int(min(num_rows, max(1, math.ceil(mean + sigma * std) + margin)))

def cap_for_T(T: int) -> int:
    sigma, margin, _ = CAP_TIER[T]
    return stat_capacity(2 * T * K, 2 * S, sigma, margin)

TIER_C = {t: cap_for_T(t) for t in (1, 2, 4, 8, 16, 24, 32)}
TIER_M = {t: S * c for t, c in TIER_C.items()}

# --------------------------------------------------------------------------- bf16 / fp32 helpers
def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)

def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(b, dtype=np.uint16)
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)

def bf16_ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint16).astype(np.int64)
    b = np.asarray(b, dtype=np.uint16).astype(np.int64)
    ka = np.where(a & 0x8000 != 0, -(a & 0x7FFF), a)
    kb = np.where(b & 0x8000 != 0, -(b & 0x7FFF), b)
    return np.abs(ka - kb)

# --------------------------------------------------------------------------- geometry / layout
@dataclass(frozen=True)
class Geometry:
    T: int
    C: int
    n: int
    m_recv: int
    H: int = H
    K: int = K
    M: int = M
    W: int = W
    D: int = D
    S: int = S
    E: int = E
    E_r: int = E_R
    E_half: int = E_HALF
    deterministic: bool = True

    @property
    def row_bytes(self) -> int:
        return self.M * 2

    @property
    def slot_stride(self) -> int:
        return self.H * 2 + 64

    @property
    def fast_t1(self) -> bool:
        return fast_t1_guard(self.T, self.n, self.C, self.m_recv, self.E_r, self.S, self.H)

    @property
    def fast_tn(self) -> bool:
        return fast_tn_guard(self.T, self.n, self.C, self.m_recv, self.E_r, self.S, self.H)

    @property
    def path_class(self) -> str:
        if self.fast_t1:
            return 'fast_t1'
        if self.fast_tn:
            return 'fast_tn'
        return 'generic_static'

def make_geom(T: int, C: int) -> Geometry:
    n = T * K
    m = S * C
    g = Geometry(T=T, C=C, n=n, m_recv=m)
    assert n <= N_FAST_MAX, (T, n)
    assert m <= 896, (T, C, m)
    assert T in (1, 2, 4, 8, 16, 24, 32)
    return g

@dataclass(frozen=True)
class Layout:
    n_max: int
    capA: int
    capB: int
    old_rows: int
    old_bytes: int
    flags_off: int
    meta_off: int
    direct_base: int
    direct_bytes: int
    direct_rows: int
    total_rows: int
    total_bytes: int
    n_fast_max: int = N_FAST_MAX
    H_: int = H
    M_: int = M

def align64(x: int) -> int:
    return (x + 63) // 64 * 64

def layout_for(n_max: int) -> Layout:
    capA = W * n_max
    capB = D * n_max
    tail_rows = TAIL_ROWS
    old_rows = capA + capB + tail_rows
    row_bytes = M * 2
    old_bytes = old_rows * row_bytes
    flags_off = (capA + capB) * row_bytes
    meta_off = flags_off + 64 * S
    direct_base = align64(old_rows * row_bytes)
    direct_bytes = 2 * N_FAST_MAX * SLOT_STRIDE
    direct_rows = (direct_bytes + row_bytes - 1) // row_bytes
    total_rows = old_rows + direct_rows
    total_bytes = total_rows * row_bytes
    return Layout(n_max=n_max, capA=capA, capB=capB, old_rows=old_rows, old_bytes=old_bytes,
                  flags_off=flags_off, meta_off=meta_off, direct_base=direct_base,
                  direct_bytes=direct_bytes, direct_rows=direct_rows,
                  total_rows=total_rows, total_bytes=total_bytes)

PROD_LAYOUT = layout_for(PROD_N_MAX)
TIGHT_LAYOUT = layout_for(TIGHT_N_MAX)

def layout_assertions(lay: Layout, tight: bool = False) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    def ck(name: str, cond: bool, detail: str = '') -> None:
        checks.append((name, bool(cond), detail))
    ck('flags_meta_within_tail', lay.meta_off + 64 * S <= lay.direct_base,
       f'meta_end={lay.meta_off + 64*S} direct_base={lay.direct_base}')
    ck('flags_off_unchanged_formula', lay.flags_off == (lay.capA + lay.capB) * (M * 2),
       f'flags_off={lay.flags_off}')
    ck('meta_off_after_flags', lay.meta_off == lay.flags_off + 64 * S, f'meta_off={lay.meta_off}')
    ck('direct_base_64B_aligned', lay.direct_base % 64 == 0, f'direct_base={lay.direct_base}')
    ck('direct_base_after_old_rows', lay.direct_base >= lay.old_bytes,
       f'old_bytes={lay.old_bytes} direct_base={lay.direct_base}')
    ck('direct_rows_exact', lay.direct_rows == 368, f'direct_rows={lay.direct_rows}')
    ck('direct_bytes_exact', lay.direct_bytes == 2 * N_FAST_MAX * SLOT_STRIDE,
       f'direct_bytes={lay.direct_bytes}')
    ck('slot_stride_64B_multiple', SLOT_STRIDE % 64 == 0, f'slot_stride={SLOT_STRIDE}')
    ck('payload_64B_multiple', PAYLOAD_BYTES % 64 == 0 and PAYLOAD_BYTES == H * 2,
       f'payload={PAYLOAD_BYTES}')
    if not tight:
        ck('prod_direct_base_design', lay.direct_base == 1321291776, str(lay.direct_base))
        ck('prod_total_rows_design', lay.total_rows == 123256, str(lay.total_rows))
        ck('prod_capA_capB', (lay.capA, lay.capB) == (98304, 24576), f'{lay.capA},{lay.capB}')
    else:
        ck('tight_direct_base_design', lay.direct_base == 62017536, str(lay.direct_base))
        ck('tight_total_rows_design', lay.total_rows == 6136, str(lay.total_rows))
        ck('tight_old_rows_actual', lay.old_rows == 5768,
           f'actual={lay.old_rows} (DESIGN table says rows 0..5759; tail 8 rows => 0..5767)')
    return checks

# --------------------------------------------------------------------------- memory policy / bounds
class OOBWrite(RuntimeError):
    pass

class PolicyViolation(RuntimeError):
    pass

class DuplicateWriter(RuntimeError):
    pass

class MemoryTracker:
    """Byte-range write guard. Every simulated write must name a buffer and pass bounds + phase policy."""
    def __init__(self, geom: Geometry, layout: Layout = PROD_LAYOUT):
        self.geom = geom
        self.layout = layout
        T, n, m = geom.T, geom.n, geom.m_recv
        self.sizes = {
            'sym': layout.total_bytes,
            'old_back_pad': m * ROW_BYTES,
            'old_back_recv': m * ROW_BYTES,
            'old_tw_out': n * PAYLOAD_BYTES,
            'old_twin_in': n * PAYLOAD_BYTES,
            'relay_part': (T + 1) * H * 4,
            'remote_part': (T + 1) * H * 4,
            'route_kind': n,
            'twin_need': n,
            'token_err': T * 4,
            'bad_combine': 8,
            'bad_wait': 8,
            'bad_route': n * 4,
            'y_out': T * H * 2,
            'epoch': 8,
        }
        self.bytes_by = Counter()   # (phase, rank, buf, writer) -> bytes
        self.writes_by = Counter()
        self.events: list[tuple[Any, ...]] = []

    def write(self, rank: int, buf: str, off: int, nbytes: int, writer: str, phase: str = 'new_combine',
              tag: str = '') -> None:
        if buf not in self.sizes:
            raise OOBWrite(f'unknown buffer {buf}')
        size = self.sizes[buf]
        if off < 0 or nbytes < 0 or off + nbytes > size:
            ev = ('OOB', rank, buf, off, nbytes, size, writer, phase, tag)
            self.events.append(ev)
            raise OOBWrite(f'{ev}')
        if phase == 'new_combine':
            if buf.startswith('old_'):
                raise PolicyViolation(f'new combine wrote old buffer {buf} rank={rank} writer={writer} tag={tag}')
            if buf == 'sym':
                lay = self.layout
                if writer == 'signal_auto':
                    if not (lay.flags_off <= off and off + nbytes <= lay.meta_off):
                        raise PolicyViolation(f'signal_auto wrote outside flags region off={off} n={nbytes}')
                elif writer == 'combine_direct':
                    if not (lay.direct_base <= off and off + nbytes <= lay.direct_base + lay.direct_bytes):
                        raise PolicyViolation(f'combine_direct wrote outside direct region off={off} n={nbytes}')
                else:
                    raise PolicyViolation(f'writer {writer} not allowed to write sym in new_combine phase')
        key = (phase, rank, buf, writer)
        self.bytes_by[key] += nbytes
        self.writes_by[key] += 1
        self.events.append(('W', rank, buf, off, nbytes, writer, phase, tag))

    # --- convenience wrappers
    def direct_slot(self, target_rank: int, kind: int, rid: int, writer_q: int, tag: str = '') -> int:
        lay = self.layout
        assert kind in (1, 2)
        base = lay.direct_base + (0 if kind == 1 else N_FAST_MAX * SLOT_STRIDE)
        off = base + rid * SLOT_STRIDE
        # exact slot alignment must hold before bounds/policy check
        if rid < 0 or rid >= N_FAST_MAX:
            raise OOBWrite(f'direct slot rid out of range: rid={rid} kind={kind}')
        self.write(target_rank, 'sym', off, SLOT_STRIDE, 'combine_direct', 'new_combine',
                   tag=f'{tag}:q{writer_q}:k{kind}:rid{rid}')
        return off

    def flag_slot(self, target_rank: int, src_brank: int, writer_rank: int) -> int:
        off = self.layout.flags_off + src_brank * 64
        self.write(target_rank, 'sym', off, 64, 'signal_auto', 'new_combine', tag=f'w{writer_rank}')
        return off

    def total_new_bytes(self) -> int:
        return sum(v for k, v in self.bytes_by.items() if k[0] == 'new_combine')

# --------------------------------------------------------------------------- routes / contributions
@dataclass
class RouteSet:
    geom: Geometry
    pattern: str
    seed: int
    experts: np.ndarray      # [W, n] int32, -1 invalid
    weights: np.ndarray      # [W, n] float32 (metadata only)
    contrib: np.ndarray      # [W, n, H] uint16 bf16 bits (valid rows written)
    mode: str
    valid_count: int
    cap_peak: int
    cap_over: int
    rid_usage: tuple[int, int]

def board_of_rank(r: int) -> int:
    return r // S

def brank_of_rank(r: int) -> int:
    return r % S

def twin_of_rank(r: int) -> int:
    return r ^ S

def expert_rank(e: int, geom: Geometry) -> int:
    return e // geom.E_r

def expert_board(e: int, geom: Geometry) -> int:
    return expert_rank(e, geom) // S

def expert_le(e: int, geom: Geometry) -> int:
    return e % geom.E_r

def make_contrib(geom: Geometry, rng: np.random.Generator, valid_mask: np.ndarray,
                 kind: str = 'normal') -> np.ndarray:
    W_, n, H_ = geom.W, geom.n, geom.H
    out = np.zeros((W_, n, H_), dtype=np.uint16)
    if kind == 'normal':
        vals = rng.standard_normal((W_, n, H_), dtype=np.float32)
        out = f32_to_bf16_bits(vals)
    elif kind == 'wide':
        # random sign + exponent spanning ~30 binades, mantissa random
        u = rng.integers(0, 1 << 16, size=(W_, n, H_), dtype=np.uint16)
        exp = rng.integers(105, 145, size=(W_, n, H_), dtype=np.uint16)  # 2^-22 .. 2^17
        sign = rng.integers(0, 2, size=(W_, n, H_), dtype=np.uint16) << 15
        out = (sign | (exp << 7) | (u & 0x7F)).astype(np.uint16)
    else:
        raise ValueError(kind)
    out = np.where(valid_mask[:, :, None], out, np.uint16(0))
    return out

def compute_block_counts(geom: Geometry, experts: np.ndarray) -> tuple[int, Counter]:
    """Count dispatch rows per (destination expert rank q, source brank s) = region-A block load."""
    counts: Counter = Counter()
    W_, n = experts.shape
    for p in range(W_):
        for rid in range(n):
            e = int(experts[p, rid])
            if e < 0 or e >= geom.E:
                continue
            q = expert_rank(e, geom)
            s = brank_of_rank(p)
            counts[(q, s)] += 1
    peak = max(counts.values()) if counts else 0
    return peak, counts

def make_routes(geom: Geometry, pattern: str, seed: int, contrib_kind: str = 'normal',
                use_sparse: Optional[bool] = None) -> RouteSet:
    """Deterministic balanced routing generator.

    Patterns: local | remote | mixed | all_invalid. For cross-geometry stress combos where the
    tier capacity is too small, sparse mode keeps per-block rows <= C while still touching rid 0 and n-1.
    """
    rng = np.random.default_rng(seed)
    W_, n, T, K_ = geom.W, geom.n, geom.T, geom.K
    experts = np.full((W_, n), -1, dtype=np.int32)
    weights = rng.random((W_, n), dtype=np.float32)

    def pick_expert(p: int, i: int, want_remote: Optional[bool]) -> int:
        # board: same as p (local) or twin board (remote); destination brank balanced across i
        b = board_of_rank(p)
        dest_board = b if want_remote is False else (1 - b if want_remote is True else b)
        # mixed alternates board; keep balance per board: even i local, odd i remote
        d = (i + (p * 3 + seed) % S) % S
        q = dest_board * S + d
        le = int(rng.integers(0, geom.E_r))
        return q * geom.E_r + le

    # Determine valid route ids
    if pattern == 'all_invalid':
        valid_rids_per_rank = [[] for _ in range(W_)]
        mode = 'invalid'
    else:
        if use_sparse is None:
            # dense by default; caller decides sparse after capacity check
            use_sparse = False
        if not use_sparse:
            V = n
            mode = 'dense'
        else:
            V = max(1, min(n, max(1, geom.C // 2)))
            mode = 'sparse'
        if V >= n:
            rids = list(range(n))
        elif V == 1:
            rids = [n - 1]
        else:
            rids = sorted(set(int(round(j * (n - 1) / (V - 1))) for j in range(V)))
        valid_rids_per_rank = [list(rids) for _ in range(W_)]

    for p in range(W_):
        for rid in valid_rids_per_rank[p]:
            i = rid
            if pattern == 'local':
                e = pick_expert(p, i, False)
            elif pattern == 'remote':
                e = pick_expert(p, i, True)
            elif pattern == 'mixed':
                # deterministic alternating board, with ~1/8 invalid (but keep enough local+remote)
                if (i % 16 == 14) or (i == n - 2):
                    continue
                e = pick_expert(p, i, bool(i % 2 == 1))
            elif pattern == 'all_invalid':
                continue
            else:
                raise ValueError(pattern)
            experts[p, rid] = e

    valid_mask = (experts >= 0) & (experts < geom.E)
    peak, counts = compute_block_counts(geom, experts)
    cap_over = max(0, peak - geom.C)
    contrib = make_contrib(geom, rng, valid_mask, contrib_kind)
    rid_used = (int(valid_mask.any(axis=0).nonzero()[0].min()) if valid_mask.any() else -1,
                int(valid_mask.any(axis=0).nonzero()[0].max()) if valid_mask.any() else -1)
    return RouteSet(geom=geom, pattern=pattern, seed=seed, experts=experts, weights=weights,
                    contrib=contrib, mode=mode, valid_count=int(valid_mask.sum()),
                    cap_peak=peak, cap_over=cap_over, rid_usage=rid_used)

def route_direct_key(geom: Geometry, p: int, rid: int, expert: int) -> tuple[tuple[int, int, int], int]:
    """Return ((target_rank, kind, rid), expert_rank) for a valid route."""
    q = expert_rank(expert, geom)
    bq = q // S
    origin = 0 if bq == board_of_rank(p) else 1
    kind = 1 if origin == 0 else 2
    dest_peer = brank_of_rank(p)
    target_rank = bq * S + dest_peer
    return (target_rank, kind, rid), q


def find_route(geom: Geometry, rs: RouteSet, p: int, want_kind: str, token: int = 0) -> tuple[int, int]:
    """Find a valid route rid/expert of the given kind ('local'/'remote') for origin rank p."""
    bp = board_of_rank(p)
    for k in range(geom.K):
        rid = token * geom.K + k
        e = int(rs.experts[p, rid])
        if e < 0 or e >= geom.E:
            continue
        is_local = expert_board(e, geom) == bp
        if (want_kind == 'local' and is_local) or (want_kind == 'remote' and not is_local):
            return rid, e
    raise AssertionError(f'no {want_kind} route for p={p} token={token} pattern={rs.pattern}')


def routes_fit(geom: Geometry, pattern: str, seed: int, contrib_kind: str = 'normal') -> RouteSet:
    """Dense if capacity fits, else sparse fallback (stress geometry only)."""
    rs = make_routes(geom, pattern, seed, contrib_kind, use_sparse=False)
    if rs.cap_over == 0:
        return rs
    rs2 = make_routes(geom, pattern, seed, contrib_kind, use_sparse=True)
    if rs2.cap_over != 0:
        raise AssertionError(f'sparse routing still over capacity: {geom.T},{geom.C},{pattern} peak={rs2.cap_peak}')
    return rs2

def make_bias(geom: Geometry, mode: int, seed: int, kind: str = 'normal') -> Optional[np.ndarray]:
    if mode == 0:
        return None
    rows = 1 if mode == 1 else geom.T
    rng = np.random.default_rng(seed + 991)
    vals = rng.standard_normal((rows, geom.H), dtype=np.float32)
    return f32_to_bf16_bits(vals)

# --------------------------------------------------------------------------- old protocol reference
def old_order_key(geom: Geometry, expert: int, k: int) -> tuple[int, int, int]:
    q = expert_rank(expert, geom)
    return (q % S, expert_le(expert, geom), k)

def route_semantics(geom: Geometry, experts_row: np.ndarray) -> dict[str, Any]:
    """Return per-token route classes/orders for one origin rank."""
    T, K_ = geom.T, geom.K
    per_tok = []
    for t in range(T):
        local: list[tuple[int, int]] = []   # (k, rid) plus sort key
        remote: list[int] = []
        invalid: list[int] = []
        for k in range(K_):
            rid = t * K_ + k
            e = int(experts_row[rid])
            if e < 0 or e >= geom.E:
                invalid.append(rid)
                continue
            if expert_board(e, geom) == 0:  # patched by caller for board
                pass
            local.append((k, rid))
        per_tok.append({'local_k': local, 'remote': remote, 'invalid': invalid})
    return {'tokens': per_tok}

def old_reference(geom: Geometry, rs: RouteSet, bias_bits: Optional[np.ndarray], bias_mode: int):
    """Old protocol combine final reference.

    Order (from ub_ep_tn.hpp ub_tn_combine_prep/final and ub_ep_t1.hpp combine_prep/final):
      own origin==0 rows ordered by back_recv scan: block q.brank ascending, within block
      (local expert le, route k) ascending; then origin==1 twin_in rows by j=t*K+k ascending;
      then bias; fp32 accumulate left-to-right, single RNE to bf16.
    """
    W_, T, K_, H_ = geom.W, geom.T, geom.K, geom.H
    y = np.zeros((W_, T, H_), dtype=np.uint16)
    orders: dict[tuple[int, int], dict[str, Any]] = {}
    contrib_f32_cache: dict[tuple[int, int], np.ndarray] = {}
    for p in range(W_):
        bp = board_of_rank(p)
        for t in range(T):
            local: list[tuple[tuple[int, int, int], int]] = []
            remote: list[tuple[int, int]] = []
            invalid: list[int] = []
            for k in range(K_):
                rid = t * K_ + k
                e = int(rs.experts[p, rid])
                if e < 0 or e >= geom.E:
                    invalid.append(rid)
                    continue
                if expert_board(e, geom) == bp:
                    local.append((old_order_key(geom, e, k), rid))
                else:
                    remote.append((rid, k))
            local_sorted = [rid for _, rid in sorted(local, key=lambda x: x[0])]
            remote_sorted = [rid for rid, _ in sorted(remote, key=lambda x: x[0])]
            acc = np.zeros(H_, dtype=np.float32)
            seq_rids: list[int] = []
            for rid in local_sorted:
                acc = acc + bf16_bits_to_f32(rs.contrib[p, rid])
                seq_rids.append(rid)
            for rid in remote_sorted:
                acc = acc + bf16_bits_to_f32(rs.contrib[p, rid])
                seq_rids.append(rid)
            if bias_mode == 1:
                acc = acc + bf16_bits_to_f32(bias_bits[0])
            elif bias_mode == 2:
                acc = acc + bf16_bits_to_f32(bias_bits[t])
            y[p, t] = f32_to_bf16_bits(acc)
            orders[(p, t)] = {
                'local': local_sorted, 'remote': remote_sorted, 'invalid': invalid,
                'sequence': seq_rids, 'local_count': len(local_sorted), 'remote_count': len(remote_sorted),
                'exact_sum_f64': None,
            }
    return y, orders

# --------------------------------------------------------------------------- new protocol simulator
@dataclass
class Slot:
    seq: int = 0
    rid: int = 0xFFFFFFFF
    src_brank: int = 0
    kind: int = 0
    flags: int = 0
    payload: Optional[np.ndarray] = None

@dataclass
class FaultPlan:
    skip_writes: set = field(default_factory=set)          # (target_rank, kind, rid)
    poison_meta: dict = field(default_factory=dict)        # key -> dict(seq/rid/kind/flags/src_brank/payload_rid/payload_zero)
    corrupt_back_rows: list = field(default_factory=list)  # list of (match dict, changes dict)
    skip_combine_flag_writes: set = field(default_factory=set)  # (victim_rank, writer_rank)
    twin_need_clear: set = field(default_factory=set)      # (rank, rid)
    seq_minus_one: bool = False
    constant_epoch: Optional[int] = None
    duplicate_write: Optional[tuple] = None                # (target_rank, kind, rid)
    force_timeout_ranks: set = field(default_factory=set)

@dataclass
class LayerResult:
    T: int
    C: int
    pattern: str
    rank_ids: dict
    y_bits: np.ndarray
    orders: dict
    epoch_before_combine: list[int]
    epoch_after_combine: list[int]
    expected_epoch: list[int]
    seq_written: dict
    bad_combine: list[int]
    bad_wait: list[int]
    bad_route: list[int]
    bad_slot: list[int]
    token_err: np.ndarray
    remote_status: np.ndarray  # [W, T] uint64 status words copied via twin a2a (P1 kernel layout)
    relay_err: np.ndarray      # [W, T] int32 relay_reduce per-token error words
    a2a_bytes_per_rank: int
    direct_write_bytes: int
    direct_write_count: int
    timeout_ranks: list[int]
    duplicate_detected: bool
    slot_writes: dict

class NewSimState:
    def __init__(self, geom: Geometry, layout: Layout = PROD_LAYOUT):
        self.geom = geom
        self.layout = layout
        self.epoch = [0] * W
        self.flags = [[0] * S for _ in range(W)]
        self.local_slots = [[Slot() for _ in range(N_FAST_MAX)] for _ in range(W)]
        self.relay_slots = [[Slot() for _ in range(N_FAST_MAX)] for _ in range(W)]
        self.relay_part = [np.zeros((geom.T + 1, H), dtype=np.float32) for _ in range(W)]
        self.remote_part = [np.zeros((geom.T + 1, H), dtype=np.float32) for _ in range(W)]
        # P1 kernel status row: row T bytes = T uint64 words (expected epoch or 0), stored inside [T+1,H] fp32.
        self.relay_status = [np.zeros(geom.T, dtype=np.uint64) for _ in range(W)]
        self.remote_status = [np.zeros(geom.T, dtype=np.uint64) for _ in range(W)]
        self.route_kind = [np.zeros(geom.n, dtype=np.uint8) for _ in range(W)]
        self.twin_need = [np.zeros(geom.n, dtype=np.uint8) for _ in range(W)]
        self.token_err = np.zeros((W, geom.T), dtype=np.int32)
        self.relay_err = np.zeros((W, geom.T), dtype=np.int32)
        self.bad_combine = [0] * W
        self.bad_wait = [0] * W
        self.bad_route = [0] * W
        self.bad_slot = [0] * W
        self.y_out = np.zeros((W, geom.T, H), dtype=np.uint16)
        self.mem = MemoryTracker(geom, layout)
        self.buffer_ids = {
            'local_slots': id(self.local_slots), 'relay_slots': id(self.relay_slots),
            'relay_part': id(self.relay_part), 'remote_part': id(self.remote_part),
            'route_kind': id(self.route_kind), 'twin_need': id(self.twin_need),
            'y_out': id(self.y_out), 'token_err': id(self.token_err),
        }
        self.splits_old: Optional[list[int]] = None
        self.splits_new: Optional[list[int]] = None
        self.layer_count = 0
        self.total_a2a_bytes = 0
        self.total_direct_bytes = 0
        self.total_direct_writes = 0
        self.all_timeout_ranks: list[int] = []
        self.all_duplicate = False

    def set_route_meta(self, routes_experts: np.ndarray) -> None:
        geom = self.geom
        for p in range(W):
            bp = board_of_rank(p)
            for rid in range(geom.n):
                e = int(routes_experts[p, rid])
                if e < 0 or e >= geom.E:
                    rk = 0
                elif expert_board(e, geom) == bp:
                    rk = 1
                else:
                    rk = 2
                self.route_kind[p][rid] = rk
        # twin_need on relay rank r mirrors route_kind of twin(r), remote routes only
        for r in range(W):
            srcp = twin_of_rank(r)
            self.twin_need[r][:] = np.where(self.route_kind[srcp] == 2, 1, 0).astype(np.uint8)
        for r in range(W):
            self.mem.write(r, 'route_kind', 0, geom.n, 'dispatch_ext', 'new_combine', tag='route_kind')
            self.mem.write(r, 'twin_need', 0, geom.n, 'dispatch_ext', 'new_combine', tag='twin_need')

    def build_back_rows(self, rs: RouteSet, faults: FaultPlan) -> list[list[dict]]:
        geom = self.geom
        rows: list[list[dict]] = [[] for _ in range(W)]
        for p in range(W):
            bp = board_of_rank(p)
            for rid in range(geom.n):
                e = int(rs.experts[p, rid])
                if e < 0 or e >= geom.E:
                    continue
                q = expert_rank(e, geom)
                bq = q // S
                origin = 0 if bq == bp else 1
                kind = 1 if origin == 0 else 2
                dest_peer = brank_of_rank(p)
                target_rank = bq * S + dest_peer
                entry = {
                    'p': p, 'rid': rid, 'q': q, 's': dest_peer, 'le': expert_le(e, geom),
                    'origin': origin, 'kind': kind, 'dest_peer': dest_peer,
                    'target_rank': target_rank, 'comb_idx': rid, 'k': rid % geom.K,
                    't': rid // geom.K, 'expert': e, 'q_brank': q % S,
                }
                rows[q].append(entry)
        # stable order within each (q,s) block by (le, k, p, rid) ~ recv_meta order_back
        for q in range(W):
            rows[q].sort(key=lambda x: (x['s'], x['le'], x['k'], x['p'], x['rid']))
        # apply back-row metadata corruptions (negative tests)
        for match, changes in faults.corrupt_back_rows:
            hit = False
            for q in range(W):
                for entry in rows[q]:
                    if all(entry.get(mk) == mv for mk, mv in match.items()):
                        entry.update(changes)
                        hit = True
                        break
                if hit:
                    break
            if not hit:
                raise AssertionError(f'corrupt_back_rows match not found: {match}')
        return rows

    def _direct_write(self, rs: RouteSet, entry: dict, seq: int, faults: FaultPlan,
                      writer_map: dict, tag: str) -> bool:
        geom = self.geom
        q = entry['q']
        rid = entry.get('rid', -1)
        kind = entry.get('kind', 0)
        origin = entry.get('origin', -1)
        dest_peer = entry.get('dest_peer', -1)
        target_rank = entry.get('target_rank', -1)
        comb_idx = entry.get('comb_idx', -1)
        p = entry.get('p', -1)
        valid = True
        reasons = []
        if not (isinstance(dest_peer, int) and 0 <= dest_peer < S):
            valid = False; reasons.append('dest_peer')
        if not (isinstance(rid, int) and 0 <= rid < geom.n and rid < N_FAST_MAX):
            valid = False; reasons.append('rid')
        # P1 kernel validates kind in {1,2} only; it does NOT cross-check kind against origin.
        if kind not in (1, 2):
            valid = False; reasons.append('kind')
        if not (isinstance(comb_idx, int) and 0 <= comb_idx < M_ROWS):
            valid = False; reasons.append('comb_idx')
        board_q = q // S
        if not (isinstance(target_rank, int) and 0 <= target_rank < W):
            valid = False; reasons.append('target_rank_range')
        elif target_rank // S != board_q:
            valid = False; reasons.append('target_board')
        elif isinstance(dest_peer, int) and 0 <= dest_peer < S and target_rank != board_q * S + dest_peer:
            valid = False; reasons.append('target_mismatch')
        if p < 0 or p >= W:
            valid = False; reasons.append('p')
        if not valid:
            self.bad_route[q] += 1
            return False
        key = (target_rank, kind, rid)
        if key in faults.skip_writes:
            return False
        if key in writer_map:
            raise DuplicateWriter(f'duplicate writer key={key} writer_q={q} prev={writer_map[key]}')
        off = self.mem.direct_slot(target_rank, kind, rid, q, tag=tag)
        slot = self.local_slots[target_rank][rid] if kind == 1 else self.relay_slots[target_rank][rid]
        src_brank = q % S
        slot.seq = int(seq)
        slot.rid = int(rid)
        slot.src_brank = int(src_brank)
        slot.kind = int(kind)
        slot.flags = 1
        slot.payload = rs.contrib[p, rid]  # bf16 bits view; model payload row
        writer_map[key] = q
        # optional duplicate-writer negative injection: attempt a second write to same slot
        if faults.duplicate_write is not None and faults.duplicate_write == key:
            self.mem.direct_slot(target_rank, kind, rid, (q + 1) % S, tag=tag + ':dup')
            # second write with different payload
            slot.payload = rs.contrib[p, rid]
            raise DuplicateWriter(f'duplicate write injected key={key}')
        return True

    def run_layer(self, rs: RouteSet, bias_bits: Optional[np.ndarray], bias_mode: int,
                  faults: Optional[FaultPlan] = None, tag: str = '') -> LayerResult:
        geom = self.geom
        faults = faults or FaultPlan()
        self.layer_count += 1
        self.set_route_meta(rs.experts)
        # apply twin_need clearing injections AFTER meta derivation
        for (r, rid) in faults.twin_need_clear:
            self.twin_need[r][rid] = 0
        back_rows = self.build_back_rows(rs, faults)
        if faults.constant_epoch is not None:
            self.epoch = [int(faults.constant_epoch)] * W
        # ---------------- stage 1: dispatch fence (old _fence, epoch +1)
        for r in range(W):
            if faults.constant_epoch is None:
                self.epoch[r] += 1
            self._signal_flags(r, skip_set=set())
        # dispatch-side wait is not separately faulted in this host harness
        # ---------------- stage 2: combine_direct
        epoch_before = list(self.epoch)
        seq_written: dict[tuple[int, int, int], int] = {}
        writer_map: dict[tuple[int, int, int], int] = {}
        direct_bytes_before = self.mem.total_new_bytes()
        direct_writes_before = sum(v for k, v in self.mem.writes_by.items() if k[0] == 'new_combine' and k[3] == 'combine_direct')
        direct_ok = 0
        for q in range(W):
            E = self.epoch[q]
            seq = E if faults.seq_minus_one else E + 1
            if faults.constant_epoch is not None:
                seq = faults.constant_epoch
            for entry in back_rows[q]:
                ok = self._direct_write(rs, entry, seq, faults, writer_map, tag)
                if ok:
                    direct_ok += 1
                    key = (entry['target_rank'], entry['kind'], entry['rid'])
                    seq_written[key] = seq
        # apply post-write meta poison
        for (target_rank, kind, rid), ch in faults.poison_meta.items():
            slot = self.local_slots[target_rank][rid] if kind == 1 else self.relay_slots[target_rank][rid]
            if 'seq' in ch:
                slot.seq = int(ch['seq'])
            if 'rid' in ch:
                slot.rid = int(ch['rid'])
            if 'src_brank' in ch:
                slot.src_brank = int(ch['src_brank'])
            if 'kind' in ch:
                slot.kind = int(ch['kind'])
            if 'flags' in ch:
                slot.flags = int(ch['flags'])
            if ch.get('payload_zero'):
                slot.payload = np.zeros(geom.H, dtype=np.uint16)
            if 'payload_rid' in ch:
                # phantom payload from another route (same origin rank p if provided)
                pr = int(ch['payload_rid'])
                pp = int(ch.get('payload_p', target_rank))
                if slot.payload is None:
                    slot.payload = np.zeros(geom.H, dtype=np.uint16)
                slot.payload = rs.contrib[pp, pr]
        # ---------------- stage 3: combine signal_auto (epoch +1, broadcast flags)
        for r in range(W):
            if faults.constant_epoch is None:
                self.epoch[r] += 1
            for target in self._board_peers(r):
                if (target, r) in faults.skip_combine_flag_writes:
                    continue
                self._write_flag(target, r)
        epoch_after = list(self.epoch)
        expected = []
        for r in range(W):
            if faults.constant_epoch is not None:
                expected.append(faults.constant_epoch)
            else:
                expected.append(self.epoch[r])
        # ---------------- stage 4: relay_reduce (P1 kernel semantics)
        # Grid = T blocks (one per token). Every block waits on local flags; on timeout every block errors:
        # relay_part[t]=0, uint64 status[t]=0, relay_err[t]=1. Validation checks twin_need==1 slots only
        # (seq/rid/kind==2/flags bit0). P1 has NO unexpected-slot/twin_need coverage scan.
        timeout_ranks: list[int] = []
        relay_err_new = np.zeros((W, geom.T), dtype=np.int32)
        for r in range(W):
            exp = expected[r]
            ready = True
            for src_brank in range(S):
                if self.flags[r][src_brank] < exp:
                    ready = False
            if r in faults.force_timeout_ranks:
                ready = False
            part = self.relay_part[r]
            status = self.relay_status[r]
            if not ready:
                timeout_ranks.append(r)
                self.bad_wait[r] += 1  # diagnostic only; device sees relay_err
                part[:] = 0.0
                status[:] = 0
                relay_err_new[r, :] = 1
                self.mem.write(r, 'relay_part', 0, geom.T * H * 4, 'relay_reduce', 'new_combine', tag='timeout_part')
                self.mem.write(r, 'relay_part', geom.T * H * 4, geom.T * 8, 'relay_reduce', 'new_combine', tag='timeout_status')
                continue
            for t in range(geom.T):
                acc = np.zeros(H, dtype=np.float32)
                ok = True
                for k in range(geom.K):
                    rid = t * geom.K + k
                    if int(self.twin_need[r][rid]) == 0:
                        continue
                    slot = self.relay_slots[r][rid]
                    good = (slot.seq == exp and slot.rid == rid and slot.kind == 2
                            and (slot.flags & 1) != 0 and slot.payload is not None)
                    if not good:
                        ok = False
                        self.bad_slot[r] += 1
                        break
                    acc = acc + bf16_bits_to_f32(slot.payload)
                if ok:
                    part[t] = acc
                    status[t] = int(exp)
                    relay_err_new[r, t] = 0
                else:
                    part[t] = 0.0
                    status[t] = 0
                    relay_err_new[r, t] = 1
                self.mem.write(r, 'relay_part', t * H * 4, H * 4, 'relay_reduce', 'new_combine', tag=f't{t}')
                self.mem.write(r, 'relay_part', geom.T * H * 4 + t * 8, 8, 'relay_reduce', 'new_combine', tag=f'st{t}')
        # ---------------- stage 5: twin all_to_all_single fp32 [T+1,H]
        a2a_bytes = (geom.T + 1) * H * 4
        for r in range(W):
            tw = twin_of_rank(r)
            self.mem.write(tw, 'remote_part', 0, a2a_bytes, 'a2a_alltoall', 'new_combine', tag=f'from{r}')
            self.remote_part[tw][:, :] = self.relay_part[r][:, :]
            self.remote_status[tw][:] = self.relay_status[r][:]
        self.total_a2a_bytes += W * a2a_bytes
        # static per-rank splits: only the twin destination slot carries T+1 rows
        self.splits_new = [[(geom.T + 1) if d == twin_of_rank(r) else 0 for d in range(W)] for r in range(W)]
        # old path a2a splits (rows = n) for ratio/unchanged accounting
        self.splits_old = [[geom.n if d == twin_of_rank(r) else 0 for d in range(W)] for r in range(W)]
        # ---------------- stage 6: combine_final_direct (P1 kernel semantics)
        # Validates local slots (k ascending) and remote uint64 status; on any error the tile kernel writes
        # bf16 zeros (error=1 skips accumulation/remote/bias) and token_err[t]=1.
        token_err_new = np.zeros((W, geom.T), dtype=np.int32)
        for p in range(W):
            exp = expected[p]
            for t in range(geom.T):
                acc = np.zeros(H, dtype=np.float32)
                err = False
                has_remote = False
                for k in range(geom.K):
                    rid = t * geom.K + k
                    rk = int(self.route_kind[p][rid])
                    if rk == 0:
                        continue
                    if rk == 1:
                        slot = self.local_slots[p][rid]
                        good = (slot.seq == exp and slot.rid == rid and slot.kind == 1
                                and (slot.flags & 1) != 0 and slot.payload is not None)
                        if not good:
                            err = True
                            self.bad_slot[p] += 1
                        else:
                            acc = acc + bf16_bits_to_f32(slot.payload)
                    elif rk == 2:
                        has_remote = True
                    else:
                        err = True
                        self.bad_slot[p] += 1
                if has_remote:
                    if int(self.remote_status[p][t]) != int(exp):
                        err = True
                        self.bad_slot[p] += 1  # remote status validation diagnostic
                if err:
                    self.y_out[p, t, :] = 0
                    token_err_new[p, t] = 1
                else:
                    if has_remote:
                        acc = acc + self.remote_part[p][t]
                    if bias_mode == 1:
                        acc = acc + bf16_bits_to_f32(bias_bits[0])
                    elif bias_mode == 2:
                        acc = acc + bf16_bits_to_f32(bias_bits[t])
                    self.y_out[p, t] = f32_to_bf16_bits(acc)
            self.mem.write(p, 'y_out', 0, geom.T * H * 2, 'combine_final_direct', 'new_combine', tag='y')
            self.mem.write(p, 'token_err', 0, geom.T * 4, 'combine_final_direct', 'new_combine', tag='token_err')
            self.mem.write(p, 'bad_combine', 0, 8, 'combine_error_scan', 'new_combine', tag='bad_combine')
            # ub_direct_error_scan: device scalar += nonzero(token_err[p]) + nonzero(relay_err[p])
            self.bad_combine[p] += int(np.count_nonzero(token_err_new[p])) + int(np.count_nonzero(relay_err_new[p]))
        self.token_err = token_err_new
        self.relay_err = relay_err_new
        direct_writes = sum(v for k, v in self.mem.writes_by.items() if k[0] == 'new_combine' and k[3] == 'combine_direct') - direct_writes_before
        self.total_direct_bytes += direct_writes * SLOT_STRIDE
        self.total_direct_writes += direct_writes
        self.all_timeout_ranks = timeout_ranks
        remote_status_snapshot = np.stack([s.copy() for s in self.remote_status])
        orders: dict[tuple[int, int], dict[str, Any]] = {}
        for p in range(W):
            bp = board_of_rank(p)
            for t in range(geom.T):
                local_k: list[tuple[int, int]] = []
                remote_k: list[int] = []
                invalid: list[int] = []
                for k in range(geom.K):
                    rid = t * geom.K + k
                    rk = int(self.route_kind[p][rid])
                    if rk == 1:
                        local_k.append((k, rid))
                    elif rk == 2:
                        remote_k.append(rid)
                    else:
                        invalid.append(rid)
                orders[(p, t)] = {
                    'local': [rid for _, rid in local_k],
                    'remote': remote_k,
                    'invalid': invalid,
                    'local_count': len(local_k), 'remote_count': len(remote_k),
                    'local_k_asc': [rid for _, rid in local_k],
                }
        return LayerResult(T=geom.T, C=geom.C, pattern=rs.pattern,
                           rank_ids=dict(self.buffer_ids),
                           y_bits=self.y_out.copy(), orders=orders,
                           epoch_before_combine=epoch_before, epoch_after_combine=epoch_after,
                           expected_epoch=expected, seq_written=seq_written,
                           bad_combine=list(self.bad_combine), bad_wait=list(self.bad_wait),
                           bad_route=list(self.bad_route), bad_slot=list(self.bad_slot),
                           token_err=token_err_new.copy(), remote_status=remote_status_snapshot,
                           relay_err=relay_err_new.copy(),
                           a2a_bytes_per_rank=a2a_bytes,
                           direct_write_bytes=direct_writes * SLOT_STRIDE,
                           direct_write_count=direct_writes,
                           timeout_ranks=timeout_ranks,
                           duplicate_detected=False, slot_writes=dict(writer_map))

    def _board_peers(self, r: int) -> list[int]:
        b = board_of_rank(r)
        return [b * S + i for i in range(S)]

    def _signal_flags(self, writer_rank: int, skip_set: set) -> None:
        src_b = brank_of_rank(writer_rank)
        for target in self._board_peers(writer_rank):
            if (target, writer_rank) in skip_set:
                continue
            self._write_flag(target, writer_rank)

    def _write_flag(self, target_rank: int, writer_rank: int) -> None:
        src_b = brank_of_rank(writer_rank)
        self.mem.flag_slot(target_rank, src_b, writer_rank)
        self.flags[target_rank][src_b] = self.epoch[writer_rank]

# --------------------------------------------------------------------------- comparison helpers
def compare_outputs(geom: Geometry, y_old: np.ndarray, y_new: np.ndarray,
                    old_orders: dict, new_orders: dict) -> dict[str, Any]:
    T, W_, H_ = geom.T, geom.W, geom.H
    exact_tokens = 0
    total_tokens = 0
    diff_tokens = 0
    max_ulp = 0
    max_abs = 0.0
    assoc_expected_exact = 0
    assoc_exact_violations = 0
    assoc_order_changed = 0
    assoc_grouping_risk = 0
    exact_by_assoc = {'same': [0, 0], 'diff': [0, 0]}  # [exact, total]
    for p in range(W_):
        for t in range(T):
            o = old_orders[(p, t)]
            n = new_orders[(p, t)]
            # same multiset of route contributions?
            assert sorted(o['local'] + o['remote']) == sorted(n['local'] + n['remote']), (p, t)
            old_bits = y_old[p, t]
            new_bits = y_new[p, t]
            same = bool(np.array_equal(old_bits, new_bits))
            ulp = int(bf16_ulp_distance(old_bits, new_bits).max())
            exact_tokens += int(same)
            total_tokens += 1
            if not same:
                diff_tokens += 1
            max_ulp = max(max_ulp, ulp)
            if not same:
                absd = float(np.abs(bf16_bits_to_f32(old_bits) - bf16_bits_to_f32(new_bits)).max())
                max_abs = max(max_abs, absd)
            order_same = (o['local'] == n['local'])
            grouping_risk = (o['local_count'] > 0 and o['remote_count'] >= 2)
            expected_exact = order_same and not grouping_risk
            if expected_exact:
                assoc_expected_exact += 1
                if not same:
                    assoc_exact_violations += 1
            if not order_same:
                assoc_order_changed += 1
            if grouping_risk:
                assoc_grouping_risk += 1
            bucket = 'same' if expected_exact else 'diff'
            exact_by_assoc[bucket][1] += 1
            exact_by_assoc[bucket][0] += int(same)
    return {
        'tokens': total_tokens, 'exact_tokens': exact_tokens, 'diff_tokens': diff_tokens,
        'max_ulp': max_ulp, 'max_abs': max_abs,
        'assoc_expected_exact_tokens': assoc_expected_exact,
        'assoc_exact_violations': assoc_exact_violations,
        'assoc_order_changed_tokens': assoc_order_changed,
        'assoc_grouping_risk_tokens': assoc_grouping_risk,
        'exact_by_assoc': {k: list(v) for k, v in exact_by_assoc.items()},
    }

def a2a_bytes(geom: Geometry) -> dict[str, int | float]:
    old_per_rank = geom.n * H * 2           # tw_out [n,H] bf16
    new_per_rank = (geom.T + 1) * H * 4     # relay_part [T+1,H] fp32
    return {
        'old_rows': geom.n, 'old_bytes_per_rank': old_per_rank,
        'new_rows': geom.T + 1, 'new_bytes_per_rank': new_per_rank,
        'ratio': new_per_rank / old_per_rank,
        'old_cluster_bytes': W * old_per_rank,
        'new_cluster_bytes': W * new_per_rank,
    }

def expected_a2a_ratio(T: int) -> float:
    n = T * K
    return (T + 1) * H * 4 / (n * H * 2)

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

# --------------------------------------------------------------------------- self-test
if __name__ == '__main__':
    print('TIER_C', TIER_C)
    print('TIER_M', TIER_M)
    lay = layout_for(PROD_N_MAX)
    for name, ok, detail in layout_assertions(lay):
        assert ok, (name, detail)
    print('PROD_LAYOUT', lay)
    lay2 = layout_for(TIGHT_N_MAX)
    for name, ok, detail in layout_assertions(lay2, tight=True):
        assert ok, (name, detail)
    print('TIGHT_LAYOUT', lay2)
    # bf16 RNE sanity: 1.0 + 2^-8 tie -> 1.0 (even), 1.0 + 2^-7 -> next
    vals = np.array([1.0, 1.0 + 2**-8, 1.0 + 2**-7, 1.0 + 3 * 2**-8], dtype=np.float32)
    bits = f32_to_bf16_bits(vals)
    assert bits[0] == bits[1], (bits, 'tie-to-even at 1.0 should stay 1.0')
    assert bits[2] == 0x3F81, hex(int(bits[2]))
    print('selftest ok')