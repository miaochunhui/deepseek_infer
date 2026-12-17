#!/usr/bin/env python3
"""Host numerical oracle/selftest for W2-2 direct combine_final persistent candidate.

Baseline model reproduces ub_tn_combine_final_direct_kernel per (token, 128-bf16 tile) block.
Persistent model reproduces ub_tn_combine_final_direct_persistent_kernel contiguous token
task ranges with per-token metadata preload. Both use the same explicit fp32 addition order
(local slots in k ascending, remote_part fp32, bias last) and one bf16 RNE conversion.
"""
import argparse, json, math, struct, sys
from pathlib import Path
import numpy as np

TILE = 128
META_BYTES = 64
META_SEQ = 0
META_RID = 8
META_SRC = 12
META_FLAGS = 16

def bf16_to_f32(bits):
    u = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)

def f32_to_bf16_bits(vals):
    arr = np.asarray(vals, dtype=np.float32)
    u = arr.view(np.uint32)
    exp = u & 0x7F800000
    mant = u & 0x007FFFFF
    lsb = (u >> 16) & 1
    rounded = u + (0x7FFF + lsb)
    out = (rounded >> 16).astype(np.uint16)
    is_inf = (exp == 0x7F800000) & (mant == 0)
    is_nan = (exp == 0x7F800000) & (mant != 0)
    out = np.where(is_inf, (u >> 16).astype(np.uint16), out)
    out = np.where(is_nan, ((u >> 16) | np.uint16(0x0040)).astype(np.uint16), out)
    return out

def rne_scalar(x):
    return int(f32_to_bf16_bits(np.asarray([x], dtype=np.float32))[0])

def rne_selftest():
    cases = [
        (0x3F800000, 0x3F80),  # 1.0 exact
        (0x3F808000, 0x3F80),  # tie, lsb even -> down
        (0x3F808001, 0x3F81),  # above tie -> up
        (0x3F818000, 0x3F82),  # tie, lsb odd -> up to even
        (0xBF808000, 0xBF80),  # negative tie even -> down in magnitude
        (0x00000000, 0x0000),
        (0x80000000, 0x8000),  # -0.0 preserved
        (0x00010000, 0x0001),  # min subnormal bf16
        (0x7F800000, 0x7F80),  # +inf
        (0xFF800000, 0xFF80),  # -inf
    ]
    for u, want in cases:
        got = int(f32_to_bf16_bits(np.asarray([u], dtype=np.uint32).view(np.float32))[0])
        assert got == want, f'RNE 0x{u:08x}: got 0x{got:04x} want 0x{want:04x}'
    return len(cases)

class Conv:
    def __init__(self, T, K, H, bias_mode, route_kind, slots, remote_part, bias, epoch, n=None):
        self.T, self.K, self.H = T, K, H
        self.n = n if n is not None else T * K
        self.ntiles = H // TILE
        self.bias_mode = bias_mode
        self.route_kind = np.asarray(route_kind, dtype=np.uint8)
        self.slots = slots  # uint8 [n, stride]
        self.remote_part = remote_part.astype(np.float32)
        self.bias = None if bias is None else np.asarray(bias, dtype=np.uint16)
        self.epoch = np.uint64(epoch)
        self.hb = H * 2
        self.stride = H * 2 + META_BYTES

    def slot_payload(self, rid, col):
        # bf16 bits [rid, col:col+128]
        raw = self.slots[rid, col * 2:(col + TILE) * 2]
        return raw.view(np.uint16)

    def read_token_meta(self, t, stats):
        err = False
        has_remote = False
        local_rids = []
        for k in range(self.K):
            rid = t * self.K + k
            if rid >= self.n:
                err = True
                break
            rk = int(self.route_kind[rid])
            stats['route_reads'] += 1
            if rk == 0:
                continue
            if rk == 1:
                slot = self.slots[rid]
                meta = slot[self.hb:self.hb + 32]
                seq = int(np.frombuffer(meta[META_SEQ:META_SEQ+8].tobytes(), dtype='<u8')[0])
                srid = int(np.frombuffer(meta[META_RID:META_RID+4].tobytes(), dtype='<u4')[0])
                srckind = int(np.frombuffer(meta[META_SRC:META_SRC+4].tobytes(), dtype='<u4')[0])
                sflags = int(np.frombuffer(meta[META_FLAGS:META_FLAGS+4].tobytes(), dtype='<u4')[0])
                stats['slot_reads'] += 4
                stats['meta_bytes'] += 24
                skind = srckind >> 16
                if seq != int(self.epoch) or srid != rid or skind != 1 or (sflags & 1) == 0:
                    err = True
                if len(local_rids) < 128:
                    local_rids.append(rid)
                else:
                    err = True
            elif rk == 2:
                has_remote = True
            else:
                err = True
        if has_remote:
            status_row = self.remote_part[self.T].view(np.uint64)
            stats['status_reads'] += 1
            stats['meta_bytes'] += 8
            if int(status_row[t]) != int(self.epoch):
                err = True
        if err:
            return True, [], False
        return False, local_rids, has_remote

    def tile_compute(self, t, tile, err, local_rids, has_remote):
        col = tile * TILE
        out = np.zeros(TILE, dtype=np.uint16)
        if err:
            return out
        a0 = np.zeros(64, dtype=np.float32)
        a1 = np.zeros(64, dtype=np.float32)
        for rid in local_rids:
            row = bf16_to_f32(self.slot_payload(rid, col))
            a0 = (a0 + row[:64]).astype(np.float32)
            a1 = (a1 + row[64:]).astype(np.float32)
        if has_remote:
            r0 = self.remote_part[t, col:col+64].astype(np.float32)
            r1 = self.remote_part[t, col+64:col+TILE].astype(np.float32)
            a0 = (a0 + r0).astype(np.float32)
            a1 = (a1 + r1).astype(np.float32)
        if self.bias_mode != 0:
            brow = t if self.bias_mode == 2 else 0
            b = bf16_to_f32(self.bias[brow, col:col+TILE])
            a0 = (a0 + b[:64]).astype(np.float32)
            a1 = (a1 + b[64:]).astype(np.float32)
        out[:64] = f32_to_bf16_bits(a0)
        out[64:] = f32_to_bf16_bits(a1)
        return out

    def run_baseline(self):
        y = np.zeros((self.T, self.H), dtype=np.uint16)
        token_err = np.zeros(self.T, dtype=np.int32)
        stats = {'route_reads': 0, 'slot_reads': 0, 'status_reads': 0, 'meta_bytes': 0, 'token_segments': 0}
        for t in range(self.T):
            for tile in range(self.ntiles):
                err, local_rids, has_remote = self.read_token_meta(t, stats)
                stats['token_segments'] += 1
                y[t, tile*TILE:(tile+1)*TILE] = self.tile_compute(t, tile, err, local_rids, has_remote)
                if tile == 0:
                    token_err[t] = 1 if err else 0
        return y, token_err, stats

    def run_persistent(self, max_blocks=56):
        y = np.zeros((self.T, self.H), dtype=np.uint16)
        token_err = np.zeros(self.T, dtype=np.int32)
        stats = {'route_reads': 0, 'slot_reads': 0, 'status_reads': 0, 'meta_bytes': 0, 'token_segments': 0}
        total = self.T * self.ntiles
        blocks = min(max_blocks, total)
        for bid in range(blocks):
            start = bid * total // blocks
            end = (bid + 1) * total // blocks
            task = start
            while task < end:
                t = task // self.ntiles
                tile0 = task - t * self.ntiles
                token_end = min(end, (t + 1) * self.ntiles)
                err, local_rids, has_remote = self.read_token_meta(t, stats)
                stats['token_segments'] += 1
                if tile0 == 0:
                    token_err[t] = 1 if err else 0
                tile = tile0
                while task < token_end:
                    y[t, tile*TILE:(tile+1)*TILE] = self.tile_compute(t, tile, err, local_rids, has_remote)
                    task += 1
                    tile += 1
        return y, token_err, stats

def make_fixture(name, T, K, H, bias_mode, seed, error_mode='mixed', route_pattern='mixed', n_override=None):
    rng = np.random.default_rng(seed)
    n = n_override if n_override is not None else T * K
    M = ((H + 8 + 255) // 256) * 256
    stride = H * 2 + META_BYTES
    slots = np.zeros((max(n, T*K), stride), dtype=np.uint8)
    epoch = 7 + seed
    for rid in range(max(n, T*K)):
        # random bf16 payload, including ties/negatives/subnormals
        vals = rng.integers(0, 65536, size=H, dtype=np.uint16)
        vals[0:8] = np.array([0x3F80, 0xBF80, 0x0000, 0x8000, 0x3F81, 0x0001, 0x7F80, 0x3F82], dtype=np.uint16)
        slots[rid, 0:H*2].view(np.uint16)[:] = vals
        meta = slots[rid, H*2:H*2+32]
        meta[0:8] = np.frombuffer(np.uint64(epoch).tobytes(), dtype=np.uint8)
        meta[8:12] = np.frombuffer(np.uint32(rid).tobytes(), dtype=np.uint8)
        src_kind = np.uint32(3 | (1 << 16))
        meta[12:16] = np.frombuffer(src_kind.tobytes(), dtype=np.uint8)
        meta[16:20] = np.frombuffer(np.uint32(1).tobytes(), dtype=np.uint8)
    if route_pattern == 'all_local':
        route_kind = np.ones(max(n, T*K), dtype=np.uint8)
    elif route_pattern == 'all_remote':
        route_kind = np.full(max(n, T*K), 2, dtype=np.uint8)
    elif route_pattern == 'empty':
        route_kind = np.zeros(max(n, T*K), dtype=np.uint8)
    else:
        route_kind = rng.integers(0, 3, size=max(n, T*K), dtype=np.uint8)
    # inject metadata errors
    if error_mode == 'mixed' and T > 1:
        # token 1: bad seq on first local slot
        for k in range(K):
            rid = 1*K + k
            if rid < max(n, T*K) and route_kind[rid] == 1:
                slots[rid, H*2:H*2+8] = np.frombuffer(np.uint64(epoch + 1).tobytes(), dtype=np.uint8)
                break
        # token 2: bad route kind 3
        if 2*K < max(n, T*K):
            route_kind[2*K] = 3
        # token 3: remote with bad status
        if 3*K < max(n, T*K):
            route_kind[3*K] = 2
    remote_part = rng.standard_normal((T + 1, H)).astype(np.float32)
    status = np.full(T, epoch, dtype=np.uint64)
    if error_mode == 'mixed' and T > 3:
        status[3] = np.uint64(epoch + 1)
    remote_part[T].view(np.uint64)[:T] = status
    bias = None
    if bias_mode == 1:
        bias = rng.integers(0, 65536, size=(1, H), dtype=np.uint16)
    elif bias_mode == 2:
        bias = rng.integers(0, 65536, size=(T, H), dtype=np.uint16)
    return name, Conv(T, K, H, bias_mode, route_kind, slots, remote_part, bias, epoch, n=n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    rne_cases = rne_selftest()
    fixtures = [
        make_fixture('main_n32_k6_h5120_biasT', 32, 6, 5120, 2, 11),
        make_fixture('n32_bias_none', 32, 6, 5120, 0, 12),
        make_fixture('n32_bias_broadcast_all_local', 32, 6, 5120, 1, 13, error_mode='none', route_pattern='all_local'),
        make_fixture('n32_all_remote', 32, 6, 5120, 2, 14, error_mode='none', route_pattern='all_remote'),
        make_fixture('n32_empty_routes', 32, 6, 5120, 1, 15, error_mode='none', route_pattern='empty'),
        make_fixture('n4_k4_h256_bias1', 4, 4, 256, 1, 21),
        make_fixture('n2_k3_h128_bias0', 2, 3, 128, 0, 22),
        make_fixture('n16_k6_h512_biasT', 16, 6, 512, 2, 23),
        make_fixture('n8_k6_h128_n_short', 8, 6, 128, 1, 24, n_override=40),
        make_fixture('n4_k2_h128_biasT', 4, 2, 128, 2, 25),
    ]
    results = []
    failures = []
    for name, conv in fixtures:
        y0, e0, s0 = conv.run_baseline()
        y1, e1, s1 = conv.run_persistent()
        y_eq = np.array_equal(y0.view(np.uint16), y1.view(np.uint16))
        e_eq = np.array_equal(e0, e1)
        task_total = conv.T * conv.ntiles
        blocks = min(56, task_total)
        # coverage check: partition covers all tasks exactly once
        seen = []
        for bid in range(blocks):
            start = bid * task_total // blocks
            end = (bid + 1) * task_total // blocks
            seen.extend(range(start, end))
        cov = (seen == list(range(task_total)))
        rec = {
            'fixture': name, 'T': conv.T, 'K': conv.K, 'H': conv.H, 'n': conv.n,
            'bias_mode': conv.bias_mode, 'tasks': task_total, 'blocks': blocks,
            'y_bit_exact': bool(y_eq), 'token_err_exact': bool(e_eq), 'task_partition_exact': bool(cov),
            'baseline': s0, 'persistent': s1,
            'route_read_reduction': (1 - s1['route_reads']/s0['route_reads']) if s0['route_reads'] else 1.0,
            'meta_bytes_reduction': (1 - s1['meta_bytes']/s0['meta_bytes']) if s0['meta_bytes'] else 1.0,
        }
        results.append(rec)
        if not (y_eq and e_eq and cov):
            failures.append(name)
        print(f"{name}: y_bit_exact={y_eq} token_err_exact={e_eq} partition={cov} blocks={blocks} "
              f"route_reads={s0['route_reads']}->{s1['route_reads']} meta_bytes={s0['meta_bytes']}->{s1['meta_bytes']}")
    print(f"RNE_SELFTEST cases={rne_cases} failed=0")
    print(f"PERSISTENT_ORACLE fixtures={len(fixtures)} failed={len(failures)} verdict={'PASS' if not failures else 'FAIL'}")
    out = {'verdict': 'PASS' if not failures else 'FAIL', 'rne_cases': rne_cases, 'fixtures': results, 'failures': failures}
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
    return 1 if failures else 0

if __name__ == '__main__':
    sys.exit(main())
