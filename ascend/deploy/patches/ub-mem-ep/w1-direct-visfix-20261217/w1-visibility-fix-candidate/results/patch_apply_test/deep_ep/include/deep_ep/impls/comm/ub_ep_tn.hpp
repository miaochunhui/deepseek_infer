#pragma once

// ub950 n4opt (2026-12-12): fused device-side kernels for the static decode path generalized to T > 1
// (2 <= T*K <= 192, S*C_bd <= 768) of UBMemEPBuffer.
//
// Same rationale as ub_ep_t1.hpp: the generic static path expresses per-layer metadata with ~100 tiny torch
// ops, each becoming a 1-4 us device kernel. These kernels keep the exact same stable ordering, slot layout
// ([payload | out_slot | lex | weight f32 bits | origin | pad]), psum contract (aligned_start + valid_count),
// bad_meta fail-loud counter and graph safety (no host sync, static shapes, parameters only) as the torch
// static path, with MTE payload copies and SIMT/scalar tiny-array bookkeeping.
//
// The generic kernels ub_t1_dispatch_copy / ub_t1_dispatch_push / ub_t1_gather_rows / ub_t1_scatter_rows /
// ub_t1_combine_pack / ub_t1_combine_twin are reused unchanged (they are T-agnostic); this header provides the
// T>1 variants: dispatch_prep, dispatch_meta (works on own+recv_hand with bad_meta), recv_meta, combine_prep,
// combine_final. Keeping a separate header preserves the ub_ep_t1.hpp include-hash (T=1 kernels stay cached).
//
// DeepJIT requires exactly one __global__ kernel per compiled unit; each launcher defines one UB_IMPL_TN_* macro.

#include <kernel_operator.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

namespace deep_ep_tn {

constexpr int64_t kMaxT = 64;        // tokens per rank (graph bucket T)
constexpr int64_t kMaxN = 192;       // n = T*K
constexpr int64_t kMax2N = 384;      // 2*n
// m_recv = S*C_bd with C_bd = stat_capacity(2*n, 2*S, sigma=8, margin<=124).
// For the EP8 deployment (S=4) and n<=192: C_bd <= ceil(48+8*sqrt(42))+124 = 224 -> m_recv <= 896.
// margin124 for 17<=T<=32 covers the observed diverse real-model parity bucket peak (192+1=193)
// with 31 rows of headroom; it is still a statistical margin below the 2n=384 worst-case bound,
// so the per-rank capacity/pad/bad_meta gate remains mandatory.
// Larger margin/sigma/S falls back to the generic static path via ub_ep.py's guard.
constexpr int64_t kMaxRecv = 896;
constexpr int64_t kMaxE = 128;       // E_r
constexpr int64_t kMaxS = 8;         // board size
constexpr int64_t kCopyChunk = 32768;

// Packed recv_meta image upper bounds (m_recv <= kMaxRecv, E_r <= kMaxE, m_recv % 4 == 0).
// Keep in lockstep with the runtime offsets in tn_recv_meta_simt and the MTE3 copy length in
// ub_tn_recv_meta_kernel. out_pack is sized from these constants, rounded up to 4 KiB so the
// kMaxRecv=896 image is 45056 B (44 KiB, rounded up from 44960 B), not a fixed 32 KiB.
constexpr int64_t align32_c(int64_t v) {
    return (v + 31) & ~static_cast<int64_t>(31);
}
constexpr int64_t kRecvMetaEpad = ((kMaxE + 7) / 8) * 8;
constexpr int64_t kRecvMetaPermBytes = align32_c(kMaxRecv * 8);
constexpr int64_t kRecvMetaRsBytes = align32_c(kMaxRecv * 16);
constexpr int64_t kRecvMetaVbBytes = align32_c(((kMaxRecv + 31) / 32) * 32);
constexpr int64_t kRecvMetaEp4Bytes = align32_c(kRecvMetaEpad * 4);
constexpr int64_t kRecvMetaOffPerm = 0;
constexpr int64_t kRecvMetaOffPos = kRecvMetaOffPerm + kRecvMetaPermBytes;
constexpr int64_t kRecvMetaOffOrder = kRecvMetaOffPos + kRecvMetaPermBytes;
constexpr int64_t kRecvMetaOffComb = kRecvMetaOffOrder + kRecvMetaPermBytes;
constexpr int64_t kRecvMetaOffRs = kRecvMetaOffComb + kRecvMetaPermBytes;
constexpr int64_t kRecvMetaOffValid = kRecvMetaOffRs + kRecvMetaRsBytes;
constexpr int64_t kRecvMetaOffPsum = kRecvMetaOffValid + kRecvMetaVbBytes;
constexpr int64_t kRecvMetaOffCounts = kRecvMetaOffPsum + kRecvMetaEp4Bytes;
constexpr int64_t kRecvMetaRawBytes = kRecvMetaOffCounts + kRecvMetaEp4Bytes;
constexpr int64_t kRecvMetaOutPackBytes = ((kRecvMetaRawBytes + 4095) / 4096) * 4096;
// Conservative software ceiling for this kernel's static UB use; device compile/run is still required.
constexpr int64_t kTnRecvStaticUbBudget = 160 * 1024;

__aicore__ __forceinline__ int32_t rd32(__gm__ uint8_t* p) {
    return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(p));
}

__aicore__ __forceinline__ void wr32(__gm__ uint8_t* p, int32_t v) {
    AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(p), v);
}

__aicore__ __forceinline__ void wr_u32(__gm__ uint8_t* p, uint32_t v) {
    AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(p), v);
}

__aicore__ __forceinline__ void wr64(__gm__ uint8_t* p, int64_t v) {
    AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ int64_t*>(p), v);
}

__aicore__ __forceinline__ int64_t rd64(__gm__ uint8_t* p) {
    return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int64_t*>(p));
}

__aicore__ __forceinline__ void wr8(__gm__ uint8_t* p, uint8_t v) {
    AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint8_t*>(p), v);
}

// Slot tail is 4 x int32 at bf16 element offset H inside a row of M bf16 elements.
__aicore__ __forceinline__ __gm__ uint8_t* slot_ptr(__gm__ uint8_t* row, int64_t H) {
    return row + H * 2;
}

__aicore__ __forceinline__ int64_t align32_i64(int64_t v) {
    return (v + 31) & ~static_cast<int64_t>(31);
}

}  // namespace deep_ep_tn

#if defined(UB_IMPL_TN_DISP_PREP)
// P1: compact cross-board hand. Sender mode (board >= 0) writes own[n,M] as before and a compact
// hand buffer: T token payload rows [T,H] bf16, then n raw int64 topk_idx and n raw uint32 topk_w.
// Receiver mode (board < 0, real_board = -board-1) expands received token rows into recv_hand[n,M]
// with the exact old hand slot layout (origin=1) relative to real_board.
extern "C" __global__ __vector__ void ub_tn_dispatch_prep_kernel(
        __gm__ uint8_t* x, __gm__ int64_t* topk_idx, __gm__ uint32_t* topk_w,
        __gm__ uint8_t* hand, __gm__ uint8_t* own,
        __gm__ uint8_t* rem_valid, __gm__ uint8_t* rem_tok,
        int64_t n, int64_t K, int64_t T, int64_t H, int64_t M,
        int64_t E, int64_t E_r, int64_t E_half, int64_t board, int64_t S) {
    using namespace deep_ep_tn;
    AscendC::InitSocState();
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    const bool expand_mode = (board < 0);
    const int64_t real_board = expand_mode ? (-board - 1) : board;
    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int64_t payload_bytes = H * 2;
    const int64_t row_bytes = M * 2;
    const int64_t idx_off = T * payload_bytes;
    const int64_t w_off = idx_off + n * 8;
    for (int64_t r = block_idx; r < n; r += num_blocks) {
        const int64_t tok = r / K;
        const int64_t v = AscendC::ReadGmBypassDCache(topk_idx + r);
        const uint32_t wv = AscendC::ReadGmBypassDCache(topk_w + r);
        const bool valid = (v >= 0) && (v < E);
        const int64_t safe = valid ? v : 0;
        const int64_t dest_rank = safe / E_r;
        const int64_t dest_board = dest_rank / S;
        const bool is_rem = valid && (dest_board != real_board);
        if (expand_mode) {
            __gm__ uint8_t* hrow = slot_ptr(hand + r * row_bytes, H);
            wr32(hrow + 0, static_cast<int32_t>(r));
            wr32(hrow + 4, is_rem ? static_cast<int32_t>(safe % E_half) : -1);
            wr_u32(hrow + 8, is_rem ? wv : 0U);
            wr32(hrow + 12, 1);
            for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
                int64_t len = payload_bytes - off;
                if (len > kCopyChunk) len = kCopyChunk;
                asc_copy_gm2ub_align(ub, x + tok * payload_bytes + off, 1, static_cast<uint32_t>(len),
                                     0, 0, true, 0, 0, 0);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(hand + r * row_bytes + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
            continue;
        }
        const bool is_own = valid && (dest_board == real_board);
        __gm__ uint8_t* orow = slot_ptr(own + r * row_bytes, H);
        wr32(orow + 0, tok);
        wr32(orow + 4, is_own ? static_cast<int32_t>(safe % E_half) : -1);
        wr_u32(orow + 8, is_own ? wv : 0U);
        wr32(orow + 12, 0);
        wr8(rem_valid + r, is_rem ? 1U : 0U);
        wr64(rem_tok + r * 8, static_cast<int64_t>(tok));
        wr64(hand + idx_off + r * 8, v);
        wr_u32(hand + w_off + r * 4, wv);
        const bool copy_tok = ((r % K) == 0);
        for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
            int64_t len = payload_bytes - off;
            if (len > kCopyChunk) len = kCopyChunk;
            asc_copy_gm2ub_align(ub, x + tok * payload_bytes + off, 1, static_cast<uint32_t>(len),
                                 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(own + r * row_bytes + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            if (copy_tok)
                asc_copy_ub2gm_align(hand + tok * payload_bytes + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_DISP_META)
// Board-local dispatch metadata from own[n, M] and recv_hand[n, M] (T > 1):
// rows_order[2n] (stable bucket sort by board destination rank; -1 beyond valid), cum[S], counts_dst[S],
// cap_over = max(cap_over, max_d(counts_dst[d] - C)), bad_meta += #{rows with lex > 0 out of [0, E_half)}.
// C2: single-block SIMT implementation. Tail slots (32B) of own/recv_hand rows are loaded by MTE2 into
// UB; 160 threads classify rows, count destinations, and perform a chunk-stable scatter to rows_order
// matching the scalar reference order (destination ascending, row index ascending, then -1 tail).
#include <simt_api/asc_simt.h>
#include <simt_api/device_atomic_functions.h>
#include <simt_api/device_sync_functions.h>

namespace deep_ep_tn {

constexpr int64_t kDispMetaChunk = 32;
constexpr int64_t kDispMetaMaxChunks = (kMax2N + kDispMetaChunk - 1) / kDispMetaChunk;
constexpr int kDispMetaThreads = 160;

struct alignas(32) TnDispMetaUB {
    int32_t slots[kMax2N * 8];
    int32_t dst[kMax2N];
    int32_t counts[kMaxS];
    int32_t chunk_counts[kDispMetaMaxChunks * kMaxS];
    int32_t chunk_base[kDispMetaMaxChunks * kMaxS];
    int32_t cum[kMaxS];
    int32_t bad_total[8];
    int32_t out_total[8];
};
static_assert(kDispMetaMaxChunks * kMaxS <= 256);
static_assert(sizeof(TnDispMetaUB) <= kTnRecvStaticUbBudget);

__simt_vf__ __aicore__ __launch_bounds__(kDispMetaThreads) void tn_disp_meta_simt(
        __ubuf__ TnDispMetaUB* ub, __gm__ int32_t* rows_order,
        int32_t two_n, int32_t S, int32_t E_r) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = kDispMetaThreads;
    for (int d = tid; d < S; d += threads)
        ub->counts[d] = 0;
    if (tid == 0)
        ub->bad_total[0] = 0;
    const int nb = (two_n + static_cast<int>(kDispMetaChunk) - 1) / static_cast<int>(kDispMetaChunk);
    for (int i = tid; i < nb * S; i += threads)
        ub->chunk_counts[i] = 0;
    asc_syncthreads();

    int local_bad = 0;
    for (int r = tid; r < two_n; r += threads) {
        const int32_t lex = ub->slots[r * 8 + 1];
        const bool ok = lex >= 0;
        int d = -1;
        if (ok) {
            const int64_t dd = static_cast<int64_t>(lex) / static_cast<int64_t>(E_r);
            if (dd < 0 || dd >= static_cast<int64_t>(S)) {
                ++local_bad;
                d = -1;
            } else {
                d = static_cast<int>(dd);
            }
        }
        ub->dst[r] = d;
        if (d >= 0)
            asc_atomic_add(&ub->counts[d], 1);
    }
    if (local_bad > 0)
        asc_atomic_add(&ub->bad_total[0], local_bad);
    asc_syncthreads();

    if (tid < nb) {
        const int r0 = tid * static_cast<int>(kDispMetaChunk);
        int r1 = r0 + static_cast<int>(kDispMetaChunk);
        if (r1 > two_n) r1 = two_n;
        for (int r = r0; r < r1; ++r) {
            const int d = ub->dst[r];
            if (d >= 0)
                asc_atomic_add(&ub->chunk_counts[tid * S + d], 1);
        }
    }
    asc_syncthreads();

    if (tid < S) {
        int off = 0;
        for (int c = 0; c < nb; ++c) {
            ub->chunk_base[c * S + tid] = off;
            off += ub->chunk_counts[c * S + tid];
        }
    }
    if (tid == 0) {
        int off = 0;
        for (int d = 0; d < S; ++d) {
            ub->cum[d] = off;
            off += ub->counts[d];
        }
        ub->out_total[0] = off;
    }
    asc_syncthreads();

    const int total = ub->out_total[0];
    if (tid < nb) {
        const int r0 = tid * static_cast<int>(kDispMetaChunk);
        int r1 = r0 + static_cast<int>(kDispMetaChunk);
        if (r1 > two_n) r1 = two_n;
        int pos_base[kMaxS];
        for (int d = 0; d < S; ++d)
            pos_base[d] = ub->cum[d] + ub->chunk_base[tid * S + d];
        for (int r = r0; r < r1; ++r) {
            const int d = ub->dst[r];
            if (d >= 0) {
                const int pos = pos_base[d];
                pos_base[d] = pos + 1;
                asc_stcg(rows_order + pos, r);
            }
        }
    }
    for (int i = tid; i < two_n; i += threads) {
        if (i >= total)
            asc_stcg(rows_order + i, -1);
    }
    asc_threadfence();
}
}  // namespace deep_ep_tn

extern "C" __global__ __vector__ void ub_tn_dispatch_meta_kernel(
        __gm__ uint8_t* own, __gm__ uint8_t* recv_hand,
        __gm__ uint8_t* rows_order, __gm__ uint8_t* cum, __gm__ uint8_t* counts_dst,
        __gm__ uint8_t* cap_over, __gm__ uint8_t* bad_meta,
        int64_t two_n, int64_t n, int64_t M, int64_t H, int64_t S, int64_t E_r, int64_t C) {
    using namespace deep_ep_tn;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;

    __ubuf__ __align__(32) uint8_t work[sizeof(TnDispMetaUB)];
    auto* ub = reinterpret_cast<__ubuf__ TnDispMetaUB*>(work);
    const uint64_t row_bytes = static_cast<uint64_t>(M * 2);
    const int64_t own_rows = (two_n < n) ? two_n : n;
    const int64_t recv_rows = two_n - own_rows;
    if (own_rows > 0) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->slots),
                             own + H * 2, static_cast<uint32_t>(own_rows), 32,
                             0, 0, true, 0, row_bytes, 32);
    }
    if (recv_rows > 0) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->slots + own_rows * 8),
                             recv_hand + H * 2, static_cast<uint32_t>(recv_rows), 32,
                             0, 0, true, 0, row_bytes, 32);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

    asc_vf_call<tn_disp_meta_simt>(dim3(kDispMetaThreads, 1, 1), ub,
                                   reinterpret_cast<__gm__ int32_t*>(rows_order),
                                   static_cast<int32_t>(two_n), static_cast<int32_t>(S),
                                   static_cast<int32_t>(E_r));

    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

    for (int64_t d = 0; d < S; ++d)
        wr64(counts_dst + d * 8, static_cast<int64_t>(ub->counts[d]));
    int64_t excess = 0;
    for (int64_t d = 0; d < S; ++d) {
        const int64_t e = static_cast<int64_t>(ub->counts[d]) - C;
        if (e > excess)
            excess = e;
    }
    const int64_t old_cap = rd64(cap_over);
    if (excess > old_cap)
        wr64(cap_over, excess);
    int64_t off = 0;
    for (int64_t d = 0; d < S; ++d) {
        wr64(cum + d * 8, off);
        off += static_cast<int64_t>(ub->counts[d]);
    }
    const int32_t bad = ub->bad_total[0];
    if (bad > 0) {
        const int64_t old_bad = rd64(bad_meta);
        wr64(bad_meta, old_bad + static_cast<int64_t>(bad));
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_RECV_META)
// Receiver-side metadata after the board-local pull into recv_pad[m_recv, M] (T > 1):
// outputs packed meta image with the exact same layout as ub_ep_t1.hpp:
//   perm(int64[m_recv]), pos_pad(int64), order_back(int64), comb_idx(int64), rs_back(int32[m_recv,4]),
//   valid_back(bool padded), psum(int32 e_pad), counts(int32 e_pad), plus rw_pad zeroing / weights and
//   pad_over. Same stable ordering (expert ascending, then receive row ascending; back order by src block
//   then perm order) and psum contract (aligned block start + valid count per expert).
// m_recv <= kMaxRecv, m_recv % 4 == 0 (all int64 outputs 32B-multiple length), E_r <= kMaxE.
#include <simt_api/asc_simt.h>
#include <simt_api/device_atomic_functions.h>
#include <simt_api/device_sync_functions.h>

namespace deep_ep_tn {

struct alignas(32) TnRecvWorkUB {
    int32_t slots[kMaxRecv * 8];
    int32_t meta32[kMaxS * 16];
    int32_t counts_src[kMaxS];
    int32_t s0[kMaxRecv];
    int32_t lex[kMaxRecv];
    int32_t w[kMaxRecv];
    int32_t org[kMaxRecv];
    int32_t le[kMaxRecv];
    int32_t src[kMaxRecv];
    int32_t rowpos[kMaxRecv];
    int32_t pospad[kMaxRecv];
    int32_t hist[kMaxE + 8];
    int32_t cnt[kMaxE];
    int32_t psum[kMaxE];
    int32_t bstart[kMaxE];
    int32_t scnt[kMaxE];
    int32_t perm64[2 * kMaxRecv];
    int32_t pospad64[2 * kMaxRecv];
    int32_t order64[2 * kMaxRecv];
    int32_t comb64[2 * kMaxRecv];
    int32_t rs4[4 * kMaxRecv];
    uint8_t validb[((kMaxRecv + 31) / 32) * 32];
    int32_t v_total[2];
};

static_assert(kMaxRecv % 4 == 0, "m_recv must be a multiple of 4 for 32B-aligned int64 packed outputs");
static_assert(kRecvMetaOffValid == 4 * kRecvMetaPermBytes + kRecvMetaRsBytes,
              "recv meta valid offset must match tn_recv_meta_simt layout");
static_assert(kRecvMetaOffPsum == kRecvMetaOffValid + kRecvMetaVbBytes,
              "recv meta psum offset must match tn_recv_meta_simt layout");
static_assert(kRecvMetaOffCounts == kRecvMetaOffPsum + kRecvMetaEp4Bytes,
              "recv meta counts offset must match tn_recv_meta_simt layout");
static_assert(kRecvMetaRawBytes <= kRecvMetaOutPackBytes,
              "recv meta packed image must fit in out_pack");
static_assert(kRecvMetaOutPackBytes % 32 == 0,
              "recv meta out_pack bytes must stay 32B aligned for asc_copy_ub2gm_align");
static_assert(sizeof(TnRecvWorkUB) + kRecvMetaOutPackBytes <= kTnRecvStaticUbBudget,
              "ub_tn_recv_meta_kernel static UB exceeds the 128 KiB budget");
// combine_prep pack image: 32 + 4*align32(T*4) + 3*align32(m_recv*4) + align32(n*4); worst case
// T<=kMaxT, m_recv<=kMaxRecv, n<=kMaxN must stay inside pack_ub[16 KiB] (ub_ep_tn.hpp:633,652-656).
static_assert(32 + 4 * align32_c(kMaxT * 4) + 3 * align32_c(kMaxRecv * 4) + align32_c(kMaxN * 4) <= 16 * 1024,
              "ub_tn_combine_prep pack_ub[16 KiB] cannot hold the worst-case packed image");

constexpr int kTnRecvThreads = 160;

__simt_vf__ __aicore__ __launch_bounds__(kTnRecvThreads) void tn_recv_meta_simt(
        __ubuf__ TnRecvWorkUB* ub, __ubuf__ uint8_t* out_pack,
        __gm__ int32_t* rw_pad, __gm__ int32_t* pad_over,
        int32_t m_recv, int32_t S, int32_t C, int32_t E_r, int32_t E_half, int32_t brank,
        int32_t align, int32_t m_pad_max) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = kTnRecvThreads;
    // C1 scratch (vlist + aux) reuses ub->slots (8*kMaxRecv int32) and must stay in bounds;
    // chunk ownership below is `if (tid < nb/nv)`, so the chunk count must not exceed the thread count.
    static_assert(kMaxRecv + ((kMaxRecv + 31) / 32) * kMaxE <= 8 * kMaxRecv,
                  "tn_recv_meta scratch (vlist + chunk hist) must fit in ub->slots");
    static_assert(kMaxRecv + ((kMaxRecv + 31) / 32) * kMaxS <= 8 * kMaxRecv,
                  "tn_recv_meta Phase 4 aux (nb*kMaxS) must fit in ub->slots");
    static_assert((kMaxRecv + 31) / 32 <= kTnRecvThreads,
                  "tn_recv_meta chunks must not outnumber kTnRecvThreads");

    for (int i = tid; i <= E_r; i += threads)
        ub->hist[i] = 0;
    const int e_pad = ((E_r + 7) / 8) * 8;
    for (int i = tid; i < e_pad; i += threads) {
        ub->psum[i] = 0;
        ub->cnt[i] = 0;
    }
    const int vb_pad = ((m_recv + 31) / 32) * 32;
    for (int i = tid; i < vb_pad; i += threads)
        ub->validb[i] = 0;
    if (tid < S)
        ub->counts_src[tid] = ub->meta32[(tid * 8 + brank) * 2];
    asc_syncthreads();

    for (int r = tid; r < m_recv; r += threads) {
        const int32_t s0 = ub->slots[r * 8 + 0];
        const int32_t lex = ub->slots[r * 8 + 1];
        const int32_t w = ub->slots[r * 8 + 2];
        const int32_t org = ub->slots[r * 8 + 3];
        const int src = r / C;
        const int inb = r - src * C;
        const bool ok = (inb < ub->counts_src[src]) && (lex >= 0) && (lex < E_half);
        const int e = ok ? static_cast<int>(static_cast<int64_t>(lex) % E_r) : E_r;
        ub->s0[r] = s0;
        ub->lex[r] = lex;
        ub->w[r] = w;
        ub->org[r] = org;
        ub->src[r] = src;
        ub->le[r] = e;
        if (ok)
            asc_atomic_add(&ub->hist[e], 1);
    }
    asc_syncthreads();

    for (int e = tid; e < E_r; e += threads) {
        int scnt = 0;
        int padded = 0;
        for (int j = 0; j < e; ++ j) {
            const int cj = ub->hist[j];
            scnt += cj;
            padded += cj > 0 ? ((cj + align - 1) / align) * align : 0;
        }
        ub->cnt[e] = ub->hist[e];
        ub->scnt[e] = scnt;
        ub->bstart[e] = padded;
        ub->psum[e] = padded + ub->hist[e];
    }
    if (tid == 0) {
        int v = 0;
        int total = 0;
        for (int j = 0; j < E_r; ++ j) {
            const int cj = ub->hist[j];
            v += cj;
            total += cj > 0 ? ((cj + align - 1) / align) * align : 0;
        }
        ub->v_total[0] = v;
        ub->v_total[1] = total;
        const int excess = total - m_pad_max;
        const int old = asc_ldcg(pad_over);
        if (excess > old)
            asc_stcg(pad_over, excess);
    }
    asc_syncthreads();

    const int total_psum = ub->v_total[1];
    const int zero_n = (total_psum <= m_pad_max + 1) ? total_psum : (m_pad_max + 1);
    for (int i = tid; i < zero_n; i += threads)
        asc_stcg(rw_pad + i, 0);
    asc_threadfence_block();
    asc_syncthreads();

    // C1 valid-only rewrite: split rows into valid (le < E_r) and invalid (le == E_r) lanes.
    // Scratch aliases ub->slots, which is dead after the classification loop above, so the
    // TnRecvWorkUB footprint is unchanged and out_pack stays kRecvMetaOutPackBytes. Deterministic order:
    //   pos < v_total  : valid rows, expert ascending then receive row ascending
    //   pos >= v_total : invalid rows, receive row ascending
    // Chunk size 32 turns both former O(m_recv^2) scans into chunk-count prefixes.
    constexpr int kChunk = 32;
    const int nb = (m_recv + kChunk - 1) / kChunk;
    const int v_total = ub->v_total[0];
    __ubuf__ int32_t* vlist = &ub->slots[0];       // [m_recv] valid row ids, r ascending
    __ubuf__ int32_t* aux = &ub->slots[kMaxRecv];  // chunk counts / per-chunk bases

    // Phase 2: stable chunk compaction of valid rows + invalid tail placement (r ascending).
    if (tid < nb) {
        int cnt = 0;
        const int r0 = tid * kChunk;
        const int r1 = (r0 + kChunk < m_recv) ? (r0 + kChunk) : m_recv;
        for (int r = r0; r < r1; ++ r)
            if (ub->le[r] < E_r)
                ++ cnt;
        aux[tid] = cnt;
    }
    asc_syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int c = 0; c < nb; ++ c) {
            const int c_cnt = aux[c];
            aux[c] = sum;
            sum += c_cnt;
        }
    }
    asc_syncthreads();
    if (tid < nb) {
        const int r0 = tid * kChunk;
        const int r1 = (r0 + kChunk < m_recv) ? (r0 + kChunk) : m_recv;
        const int valid_before = aux[tid];
        int lv = 0;
        int li = 0;
        for (int r = r0; r < r1; ++ r) {
            if (ub->le[r] < E_r) {
                vlist[valid_before + lv] = r;
                ++ lv;
            } else {
                const int pos = v_total + (r0 - valid_before) + li;
                ++ li;
                ub->rowpos[pos] = r;
                ub->pospad[pos] = m_pad_max;
                ub->perm64[2 * pos] = -1;
                ub->perm64[2 * pos + 1] = -1;
                ub->pospad64[2 * pos] = m_pad_max;
                ub->pospad64[2 * pos + 1] = 0;
            }
        }
    }
    asc_syncthreads();

    // Phase 3: valid rows grouped by expert ascending, stable by r (vlist order).
    // Chunk histogram over the compact valid list: O(v + chunks*E_r) instead of O(v^2).
    const int nv = (v_total + kChunk - 1) / kChunk;
    for (int i = tid; i < nv * E_r; i += threads)
        aux[i] = 0;
    asc_syncthreads();
    if (tid < nv) {
        const int k0 = tid * kChunk;
        const int k1 = (k0 + kChunk < v_total) ? (k0 + kChunk) : v_total;
        for (int k = k0; k < k1; ++ k) {
            const int e = ub->le[vlist[k]];
            aux[tid * E_r + e] += 1;
        }
    }
    asc_syncthreads();
    for (int e = tid; e < E_r; e += threads) {
        int base = ub->scnt[e];
        for (int c = 0; c < nv; ++ c) {
            const int c_cnt = aux[c * E_r + e];
            aux[c * E_r + e] = base;
            base += c_cnt;
        }
    }
    asc_syncthreads();
    if (tid < nv) {
        const int k0 = tid * kChunk;
        const int k1 = (k0 + kChunk < v_total) ? (k0 + kChunk) : v_total;
        for (int k = k0; k < k1; ++ k) {
            const int r = vlist[k];
            const int e = ub->le[r];
            const int pos = aux[tid * E_r + e];
            aux[tid * E_r + e] = pos + 1;
            const int rank = pos - ub->scnt[e];
            const int row_pad = ub->bstart[e] + rank;
            ub->rowpos[pos] = r;
            ub->pospad[pos] = row_pad;
            ub->perm64[2 * pos] = r;
            ub->perm64[2 * pos + 1] = 0;
            ub->pospad64[2 * pos] = row_pad;
            ub->pospad64[2 * pos + 1] = 0;
            if (row_pad <= m_pad_max)
                asc_stcg(rw_pad + row_pad, ub->w[r]);
        }
    }
    asc_syncthreads();

    // Phase 4: back mapping j = src*C + rank_src (rank over pos ascending), chunked by src.
    for (int i = tid; i < nb * S; i += threads)
        aux[i] = 0;
    asc_syncthreads();
    if (tid < nb) {
        const int p0 = tid * kChunk;
        const int p1 = (p0 + kChunk < m_recv) ? (p0 + kChunk) : m_recv;
        for (int pos = p0; pos < p1; ++ pos) {
            const int r = ub->rowpos[pos];
            const int src = ub->src[r];
            aux[tid * S + src] += 1;
        }
    }
    asc_syncthreads();
    for (int src = tid; src < S; src += threads) {
        int base = 0;
        for (int c = 0; c < nb; ++ c) {
            const int c_cnt = aux[c * S + src];
            aux[c * S + src] = base;
            base += c_cnt;
        }
    }
    asc_syncthreads();
    if (tid < nb) {
        const int p0 = tid * kChunk;
        const int p1 = (p0 + kChunk < m_recv) ? (p0 + kChunk) : m_recv;
        for (int pos = p0; pos < p1; ++ pos) {
            const int r = ub->rowpos[pos];
            const int src = ub->src[r];
            const int rank = aux[tid * S + src];
            aux[tid * S + src] = rank + 1;
            const int j = src * C + rank;
            ub->order64[2 * j] = pos;
            ub->order64[2 * j + 1] = 0;
            ub->comb64[2 * j] = ub->pospad[pos];
            ub->comb64[2 * j + 1] = 0;
            ub->rs4[4 * j + 0] = ub->s0[r];
            ub->rs4[4 * j + 1] = ub->lex[r];
            ub->rs4[4 * j + 2] = ub->w[r];
            ub->rs4[4 * j + 3] = ub->org[r];
            ub->validb[j] = (ub->le[r] < E_r) ? 1U : 0U;
        }
    }
    asc_syncthreads();

    const int64_t vb_pad64 = ((static_cast<int64_t>(m_recv) + 31) / 32) * 32;
    const int64_t e_pad64 = ((static_cast<int64_t>(E_r) + 7) / 8) * 8;
    const int64_t perm_sz = ((static_cast<int64_t>(m_recv) * 8 + 31) & ~static_cast<int64_t>(31));
    const int64_t rs_sz = ((static_cast<int64_t>(m_recv) * 16 + 31) & ~static_cast<int64_t>(31));
    const int64_t vb_sz = ((vb_pad64 + 31) & ~static_cast<int64_t>(31));
    const int64_t ep4_sz = ((e_pad64 * 4 + 31) & ~static_cast<int64_t>(31));
    const int64_t off_perm = 0;
    const int64_t off_pos = perm_sz;
    const int64_t off_order = off_pos + perm_sz;
    const int64_t off_comb = off_order + perm_sz;
    const int64_t off_rs = off_comb + perm_sz;
    const int64_t off_valid = off_rs + rs_sz;
    const int64_t off_psum = off_valid + vb_sz;
    const int64_t off_counts = off_psum + ep4_sz;
    __ubuf__ int32_t* out32 = reinterpret_cast<__ubuf__ int32_t*>(out_pack);
    for (int i = tid; i < m_recv * 2; i += threads) {
        out32[off_perm / 4 + i] = ub->perm64[i];
        out32[off_pos / 4 + i] = ub->pospad64[i];
        out32[off_order / 4 + i] = ub->order64[i];
        out32[off_comb / 4 + i] = ub->comb64[i];
    }
    for (int i = tid; i < m_recv * 4; i += threads)
        out32[off_rs / 4 + i] = ub->rs4[i];
    for (int i = tid; i < static_cast<int>(vb_pad64); i += threads)
        out_pack[off_valid + i] = ub->validb[i];
    for (int i = tid; i < static_cast<int>(e_pad64); i += threads) {
        out32[off_psum / 4 + i] = ub->psum[i];
        out32[off_counts / 4 + i] = ub->cnt[i];
    }
    asc_threadfence();
}

}  // namespace deep_ep_tn

extern "C" __global__ __vector__ void ub_tn_recv_meta_kernel(
        __gm__ uint8_t* recv_pad, __gm__ uint8_t* meta_buf, __gm__ uint8_t* meta_out,
        __gm__ uint8_t* rw_pad_out, __gm__ uint8_t* pad_over,
        int64_t m_recv, int64_t S, int64_t C, int64_t E_r, int64_t E_half, int64_t brank,
        int64_t align, int64_t m_pad_max, int64_t H, int64_t M) {
    using namespace deep_ep_tn;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    __ubuf__ __align__(32) uint8_t work_bytes[sizeof(TnRecvWorkUB)];
    auto* ub = reinterpret_cast<__ubuf__ TnRecvWorkUB*>(work_bytes);
    __ubuf__ __align__(32) uint8_t out_pack[kRecvMetaOutPackBytes];

    const int64_t row_bytes = M * 2;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->slots), recv_pad + H * 2,
                         static_cast<uint32_t>(m_recv), 32,
                         0, 0, true, 0, static_cast<uint64_t>(row_bytes), 32);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->meta32), meta_buf,
                         1, static_cast<uint32_t>(S * 64),
                         0, 0, true, 0, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

    asc_vf_call<tn_recv_meta_simt>(dim3(kTnRecvThreads, 1, 1), ub, out_pack,
                                   reinterpret_cast<__gm__ int32_t*>(rw_pad_out),
                                   reinterpret_cast<__gm__ int32_t*>(pad_over),
                                   static_cast<int32_t>(m_recv), static_cast<int32_t>(S),
                                   static_cast<int32_t>(C), static_cast<int32_t>(E_r),
                                   static_cast<int32_t>(E_half), static_cast<int32_t>(brank),
                                   static_cast<int32_t>(align), static_cast<int32_t>(m_pad_max));

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const int64_t vb_pad = ((m_recv + 31) / 32) * 32;
    const int64_t e_pad = ((E_r + 7) / 8) * 8;
    const int64_t off_pos = align32_i64(m_recv * 8);
    const int64_t off_order = off_pos + align32_i64(m_recv * 8);
    const int64_t off_comb = off_order + align32_i64(m_recv * 8);
    const int64_t off_rs = off_comb + align32_i64(m_recv * 8);
    const int64_t off_valid = off_rs + align32_i64(m_recv * 16);
    const int64_t off_psum = off_valid + align32_i64(vb_pad);
    const int64_t off_counts = off_psum + align32_i64(e_pad * 4);
    const uint32_t total_bytes = static_cast<uint32_t>(off_counts + align32_i64(e_pad * 4));
    asc_copy_ub2gm_align(meta_out, reinterpret_cast<__ubuf__ uint8_t*>(out_pack), 1, total_bytes, 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    // Visibility fix: publish meta_pack (perm/order_back/valid_back) to DDR before the following
    // SIMT/MTE2 consumers (ub_direct_back_meta, gather_rows) read it on another engine.
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_COMB_PREP)
// After the combine pull (T > 1): classify back_recv slots and emit grouped compact lists:
//   hdr int32[8]: [0]=own_total, [1]=twin_back_count (origin==1 back rows, for ub_t1_combine_twin),
//                 [2]=bad_count, [3]=twin_in_total
//   own_counts[T], own_offs[T]        : origin==0 back rows grouped by token (stable by back row index)
//   twin_back_counts? (not needed)    : compact twin_rows/twin_j lists in back row order
//   twin_tok_counts[T], twin_tok_offs[T] : rem_valid/rem_tok entries grouped by token (stable by j)
//   own_rows[m_recv], twin_rows[m_recv], twin_j[m_recv], twin_in_j[n]
// Out-of-range origin/out_slot on valid rows are excluded (masked) and counted into bad_meta.
#include <simt_api/asc_simt.h>
#include <simt_api/device_sync_functions.h>

namespace deep_ep_tn {

struct alignas(32) TnCombPrepUB {
    int32_t slots[kMaxRecv * 8];
    int32_t outslot[kMaxRecv];
    int32_t kind[kMaxRecv];       // 0=invalid, 1=own(origin 0), 2=twin_back(origin 1)
    uint8_t rem_valid[kMaxN];
    alignas(32) int64_t rem_tok[kMaxN];
    int32_t hist_own[kMaxT];
    int32_t offs_own[kMaxT];
    int32_t hist_tw[kMaxT];
    int32_t offs_tw[kMaxT];
    int32_t own_total;
    int32_t twin_total;
    int32_t twin_tok_total;
    int32_t bad_count;
};

constexpr int kTnCombThreads = 160;

__simt_vf__ __aicore__ __launch_bounds__(kTnCombThreads) void tn_comb_prep_simt(
        __ubuf__ TnCombPrepUB* ub, __ubuf__ uint8_t* out_pack,
        int32_t m_recv, int32_t T, int32_t n) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = kTnCombThreads;
    if (tid == 0) {
        ub->own_total = 0;
        ub->twin_total = 0;
        ub->twin_tok_total = 0;
        ub->bad_count = 0;
    }
    for (int t = tid; t < T; t += threads) {
        ub->hist_own[t] = 0;
        ub->hist_tw[t] = 0;
    }
    asc_syncthreads();

    for (int r = tid; r < m_recv; r += threads) {
        const int32_t s0 = ub->slots[r * 8 + 0];
        const int32_t org = ub->slots[r * 8 + 1];
        const int32_t vb = ub->slots[r * 8 + 2];
        int k = 0;
        int32_t os = -1;
        if (vb != 0) {
            if (org == 0 && s0 >= 0 && s0 < T) {
                k = 1;
                os = s0;
                asc_atomic_add(&ub->hist_own[s0], 1);
            } else if (org == 1 && s0 >= 0 && s0 < n) {
                k = 2;
                os = s0;
                asc_atomic_add(&ub->twin_total, 1);
            } else {
                asc_atomic_add(&ub->bad_count, 1);
            }
        }
        ub->kind[r] = k;
        ub->outslot[r] = os;
    }
    for (int j = tid; j < n; j += threads) {
        if (ub->rem_valid[j] != 0) {
            const int64_t tok = ub->rem_tok[j];
            if (tok >= 0 && tok < T)
                asc_atomic_add(&ub->hist_tw[tok], 1);
        }
    }
    asc_syncthreads();

    if (tid == 0) {
        int co = 0;
        int ct = 0;
        for (int t = 0; t < T; ++ t) {
            ub->offs_own[t] = co;
            co += ub->hist_own[t];
            ub->offs_tw[t] = ct;
            ct += ub->hist_tw[t];
        }
        ub->own_total = co;
        ub->twin_tok_total = ct;
    }
    asc_syncthreads();

    const int64_t Tp = ((static_cast<int64_t>(T) * 4 + 31) & ~static_cast<int64_t>(31));
    const int64_t Rp = ((static_cast<int64_t>(m_recv) * 4 + 31) & ~static_cast<int64_t>(31));
    __ubuf__ int32_t* out32 = reinterpret_cast<__ubuf__ int32_t*>(out_pack);
    const int64_t off_own_cnt = 32;
    const int64_t off_own_off = off_own_cnt + Tp;
    const int64_t off_tw_cnt = off_own_off + Tp;
    const int64_t off_tw_off = off_tw_cnt + Tp;
    const int64_t off_own_rows = off_tw_off + Tp;
    const int64_t off_tw_rows = off_own_rows + Rp;
    const int64_t off_tw_j = off_tw_rows + Rp;
    const int64_t off_twin_j = off_tw_j + Rp;

    if (tid == 0) {
        out32[0] = ub->own_total;
        out32[1] = ub->twin_total;
        out32[2] = ub->bad_count;
        out32[3] = ub->twin_tok_total;
    }
    for (int t = tid; t < T; t += threads) {
        out32[off_own_cnt / 4 + t] = ub->hist_own[t];
        out32[off_own_off / 4 + t] = ub->offs_own[t];
        out32[off_tw_cnt / 4 + t] = ub->hist_tw[t];
        out32[off_tw_off / 4 + t] = ub->offs_tw[t];
    }
    for (int r = tid; r < m_recv; r += threads) {
        const int k = ub->kind[r];
        if (k == 1) {
            const int tok = ub->outslot[r];
            int rank = 0;
            for (int rp = 0; rp < r; ++ rp)
                if (ub->kind[rp] == 1 && ub->outslot[rp] == tok)
                    rank += 1;
            out32[off_own_rows / 4 + ub->offs_own[tok] + rank] = r;
        } else if (k == 2) {
            int rank = 0;
            for (int rp = 0; rp < r; ++ rp)
                if (ub->kind[rp] == 2)
                    rank += 1;
            out32[off_tw_rows / 4 + rank] = r;
            out32[off_tw_j / 4 + rank] = ub->outslot[r];
        }
    }
    for (int j = tid; j < n; j += threads) {
        if (ub->rem_valid[j] != 0) {
            const int64_t tok64 = ub->rem_tok[j];
            if (tok64 >= 0 && tok64 < T) {
                int rank = 0;
                for (int jp = 0; jp < j; ++ jp)
                    if (ub->rem_valid[jp] != 0 && ub->rem_tok[jp] == tok64)
                        rank += 1;
                out32[off_twin_j / 4 + ub->offs_tw[static_cast<int>(tok64)] + rank] = j;
            }
        }
    }
    asc_threadfence();
}

}  // namespace deep_ep_tn

extern "C" __global__ __vector__ void ub_tn_combine_prep_kernel(
        __gm__ uint8_t* back_recv, __gm__ uint8_t* out_pack,
        __gm__ uint8_t* rem_valid, __gm__ uint8_t* rem_tok, __gm__ uint8_t* bad_meta,
        int64_t m_recv, int64_t T, int64_t n, int64_t H, int64_t M) {
    using namespace deep_ep_tn;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    __ubuf__ __align__(32) uint8_t work[sizeof(TnCombPrepUB)];
    auto* ub = reinterpret_cast<__ubuf__ TnCombPrepUB*>(work);
    __ubuf__ __align__(32) uint8_t pack_ub[16 * 1024];
    const uint64_t row_bytes = static_cast<uint64_t>(M * 2);
    const uint32_t rv_bytes = static_cast<uint32_t>(((n + 31) / 32) * 32);
    const uint32_t rt_bytes = static_cast<uint32_t>(((n * 8 + 31) / 32) * 32);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->slots), back_recv + H * 2,
                         static_cast<uint32_t>(m_recv), 32, 0, 0, true, 0, row_bytes, 32);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->rem_valid), rem_valid,
                         1, rv_bytes, 0, 0, true, 0, 0, 0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->rem_tok), rem_tok,
                         1, rt_bytes, 0, 0, true, 0, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

    asc_vf_call<tn_comb_prep_simt>(dim3(kTnCombThreads, 1, 1), ub, pack_ub,
                                   static_cast<int32_t>(m_recv), static_cast<int32_t>(T),
                                   static_cast<int32_t>(n));

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const int64_t Tp = align32_i64(T * 4);
    const int64_t Rp = align32_i64(m_recv * 4);
    const int64_t Jp = align32_i64(n * 4);
    const int64_t total_bytes = 32 + 4 * Tp + 3 * Rp + Jp;
    asc_copy_ub2gm_align(out_pack, pack_ub, 1, static_cast<uint32_t>(total_bytes), 0, 0, 0);

    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const int32_t bad = ub->bad_count;
    if (bad > 0) {
        const int64_t old_bad = rd64(bad_meta);
        wr64(bad_meta, old_bad + static_cast<int64_t>(bad));
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_COMB_FINAL)
// Final combine reduce for T > 1: grid = T * ceil(H / 128) blocks, one (token, 128-bf16 column tile) per block.
// Accumulates (fp32) own back rows for token t (grouped order) then twin_in rows for token t (j ascending),
// then optional bias (per-token or broadcast bf16 row), rounds once (RNE) and writes y[t, tile].
#include <c_api/asc_simd.h>

namespace deep_ep_tn {

constexpr int kTnCombTile = 128;
constexpr int kTnFinalMaxRows = static_cast<int>(kMaxN) + 2;

__simd_vf__ __forceinline__ void tn_comb_final_vf(
        __ubuf__ bfloat16_t* rows, __ubuf__ bfloat16_t* bias, __ubuf__ bfloat16_t* out,
        int cnt, int has_bias) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t bfz;
    asc_duplicate_scalar(bfz, 0);
    vector_float a0, a1;
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(a0), reinterpret_cast<vector_bfloat16_t&>(a1), bfz, bfz);
    for (int i = 0; i < cnt; ++ i) {
        vector_bfloat16_t v;
        asc_loadalign(v, rows + i * kTnCombTile);
        vector_float f0, f1;
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0), reinterpret_cast<vector_bfloat16_t&>(f1), bfz, v);
        asc_add(a0, a0, f0, m32);
        asc_add(a1, a1, f1, m32);
    }
    if (has_bias) {
        vector_bfloat16_t vb;
        asc_loadalign(vb, bias);
        vector_float f0, f1;
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0), reinterpret_cast<vector_bfloat16_t&>(f1), bfz, vb);
        asc_add(a0, a0, f0, m32);
        asc_add(a1, a1, f1, m32);
    }
    vector_bfloat16_t b0, b1;
    asc_float2bfloat16_rn(b0, a0, m32);
    asc_float2bfloat16_rn(b1, a1, m32);
    asc_deintlv(b0, b1, b0, b1);
    asc_storealign(out, b0, m16);
}

}  // namespace deep_ep_tn

extern "C" __global__ __vector__ void ub_tn_combine_final_kernel(
        __gm__ uint8_t* back_recv,
        __gm__ uint8_t* own_counts, __gm__ uint8_t* own_offs, __gm__ uint8_t* own_rows,
        __gm__ uint8_t* twin_counts, __gm__ uint8_t* twin_offs, __gm__ uint8_t* twin_j,
        __gm__ uint8_t* twin_in, __gm__ uint8_t* bias, __gm__ uint8_t* y_out,
        int64_t T, int64_t n, int64_t H, int64_t M, int64_t m_recv, int64_t bias_mode) {
    using namespace deep_ep_tn;
    AscendC::InitSocState();
    const int64_t ntiles = H / kTnCombTile;
    const int64_t task = static_cast<int64_t>(AscendC::GetBlockIdx());
    if (task >= T * ntiles)
        return;
    const int64_t t = task / ntiles;
    const int64_t tile = task - t * ntiles;
    const int64_t col_off = tile * (kTnCombTile * 2);
    __ubuf__ __align__(32) bfloat16_t ub_rows[kTnFinalMaxRows * kTnCombTile];
    __ubuf__ __align__(32) bfloat16_t ub_bias[kTnCombTile];
    __ubuf__ __align__(32) bfloat16_t ub_out[kTnCombTile];
    const uint32_t tile_bytes = static_cast<uint32_t>(kTnCombTile * 2);

    int loaded = 0;
    const int32_t cnt_own = rd32(own_counts + t * 4);
    const int32_t off_own = rd32(own_offs + t * 4);
    for (int32_t i = 0; i < cnt_own && loaded < kTnFinalMaxRows; ++ i) {
        const int32_t r = rd32(own_rows + static_cast<int64_t>(off_own + i) * 4);
        if (r < 0 || r >= m_recv)
            continue;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_rows + loaded * kTnCombTile),
                             back_recv + static_cast<int64_t>(r) * (M * 2) + col_off,
                             1, tile_bytes, 0, 0, true, 0, 0, 0);
        ++ loaded;
    }
    const int32_t cnt_tw = rd32(twin_counts + t * 4);
    const int32_t off_tw = rd32(twin_offs + t * 4);
    for (int32_t i = 0; i < cnt_tw && loaded < kTnFinalMaxRows; ++ i) {
        const int32_t j = rd32(twin_j + static_cast<int64_t>(off_tw + i) * 4);
        if (j < 0 || j >= n)
            continue;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_rows + loaded * kTnCombTile),
                             twin_in + static_cast<int64_t>(j) * (H * 2) + col_off,
                             1, tile_bytes, 0, 0, true, 0, 0, 0);
        ++ loaded;
    }
    if (bias_mode != 0) {
        const int64_t brow = (bias_mode == 2) ? t : 0;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_bias),
                             bias + brow * (H * 2) + col_off, 1, tile_bytes, 0, 0, true, 0, 0, 0);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    tn_comb_final_vf(ub_rows, ub_bias, ub_out, loaded, (bias_mode != 0) ? 1 : 0);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(y_out + t * (H * 2) + col_off, reinterpret_cast<__ubuf__ uint8_t*>(ub_out),
                         1, tile_bytes, 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif
