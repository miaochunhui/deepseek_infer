#pragma once

// ub950 n4opt (2026-12-12): fused device-side kernels for the static decode path generalized to T > 1
// (2 <= T*K <= 192, S*C_bd <= 576) of UBMemEPBuffer.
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
constexpr int64_t kMaxRecv = 576;    // m_recv = S*C_bd (T=32, E=416, K=6 -> 528)
constexpr int64_t kMaxE = 128;       // E_r
constexpr int64_t kMaxS = 8;         // board size
constexpr int64_t kCopyChunk = 32768;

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
// Build hand[n, M] / own[n, M] rows for static decode T > 1 from x[T, H] bf16, topk_idx[n] int64,
// topk_weights[n] f32 (raw bits). Route r (0 <= r < n = T*K) belongs to token r / K.
//   own[r]  : [slot0=token (0..T-1), lex=is_own ? expert_in_board : -1, w=is_own ? w : 0, origin=0]
//   hand[r] : [slot0=r (route index used as twin return slot), lex=is_rem ? expert_in_board : -1,
//              w=is_rem ? w : 0, origin=1]
//   rem_valid[r] = is_rem, rem_tok[r] = token.
// Unlike T=1, hand rows are not compacted (padding rows carry lex=-1 and are filtered by the receiver);
// this lets every block compute its rows independently without a cross-block dependency.
// Block 0 writes all slot tails and rem arrays; all blocks copy row payloads (chunked MTE2->MTE3).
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

    if (block_idx == 0) {
        for (int64_t r = 0; r < n; ++ r) {
            const int64_t v = AscendC::ReadGmBypassDCache(topk_idx + r);
            const uint32_t wv = AscendC::ReadGmBypassDCache(topk_w + r);
            const bool valid = (v >= 0) && (v < E);
            const int64_t safe = valid ? v : 0;
            const int64_t dest_rank = safe / E_r;
            const int64_t dest_board = dest_rank / S;
            const bool is_own = valid && (dest_board == board);
            const bool is_rem = valid && (dest_board != board);
            const int32_t tok = static_cast<int32_t>(r / K);
            __gm__ uint8_t* hrow = slot_ptr(hand + r * M * 2, H);
            wr32(hrow + 0, static_cast<int32_t>(r));
            wr32(hrow + 4, is_rem ? static_cast<int32_t>(safe % E_half) : -1);
            wr_u32(hrow + 8, is_rem ? wv : 0U);
            wr32(hrow + 12, 1);
            __gm__ uint8_t* orow = slot_ptr(own + r * M * 2, H);
            wr32(orow + 0, tok);
            wr32(orow + 4, is_own ? static_cast<int32_t>(safe % E_half) : -1);
            wr_u32(orow + 8, is_own ? wv : 0U);
            wr32(orow + 12, 0);
            wr8(rem_valid + r, is_rem ? 1U : 0U);
            wr64(rem_tok + r * 8, static_cast<int64_t>(tok));
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }

    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int64_t payload_bytes = H * 2;
    const int64_t row_bytes = M * 2;
    for (int64_t r = block_idx; r < n; r += num_blocks) {
        const int64_t tok = r / K;
        for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
            int64_t len = payload_bytes - off;
            if (len > kCopyChunk) len = kCopyChunk;
            asc_copy_gm2ub_align(ub, x + tok * payload_bytes + off, 1, static_cast<uint32_t>(len),
                                 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(own + r * row_bytes + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            asc_copy_ub2gm_align(hand + r * row_bytes + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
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
extern "C" __global__ __vector__ void ub_tn_dispatch_meta_kernel(
        __gm__ uint8_t* own, __gm__ uint8_t* recv_hand,
        __gm__ uint8_t* rows_order, __gm__ uint8_t* cum, __gm__ uint8_t* counts_dst,
        __gm__ uint8_t* cap_over, __gm__ uint8_t* bad_meta,
        int64_t two_n, int64_t n, int64_t M, int64_t H, int64_t S, int64_t E_r, int64_t C) {
    using namespace deep_ep_tn;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;

    __ubuf__ __align__(32) int32_t w_dst[kMax2N];
    __ubuf__ __align__(32) int32_t w_valid[kMax2N];
    __ubuf__ __align__(32) int32_t w_counts[kMaxS];
    for (int64_t d = 0; d < kMaxS; ++ d)
        w_counts[d] = 0;

    int64_t bad_cnt = 0;
    for (int64_t r = 0; r < two_n; ++ r) {
        const bool is_own = r < n;
        const int64_t rr = is_own ? r : (r - n);
        __gm__ uint8_t* row = (is_own ? own : recv_hand) + rr * M * 2;
        const int32_t lex = rd32(slot_ptr(row, H) + 4);
        const bool ok = lex >= 0;
        int64_t d = ok ? (static_cast<int64_t>(lex) / E_r) : -1;
        if (ok && (d < 0 || d >= S)) {
            ++ bad_cnt;
            d = -1;
        }
        w_valid[r] = (d >= 0) ? 1 : 0;
        w_dst[r] = static_cast<int32_t>(d);
        if (d >= 0)
            w_counts[d] += 1;
    }
    if (bad_cnt > 0) {
        const int64_t old_bad = rd64(bad_meta);
        wr64(bad_meta, old_bad + bad_cnt);
    }

    for (int64_t d = 0; d < S; ++ d)
        wr64(counts_dst + d * 8, static_cast<int64_t>(w_counts[d]));
    int64_t excess = 0;
    for (int64_t d = 0; d < S; ++ d) {
        const int64_t e = static_cast<int64_t>(w_counts[d]) - C;
        if (e > excess)
            excess = e;
    }
    const int64_t old_cap = rd64(cap_over);
    if (excess > old_cap)
        wr64(cap_over, excess);

    int64_t out_idx = 0;
    int64_t off = 0;
    for (int64_t d = 0; d < S; ++ d) {
        wr64(cum + d * 8, off);
        for (int64_t r = 0; r < two_n; ++ r) {
            if (w_valid[r] && w_dst[r] == d) {
                wr32(rows_order + out_idx * 4, static_cast<int32_t>(r));
                ++ out_idx;
            }
        }
        off += static_cast<int64_t>(w_counts[d]);
    }
    for (; out_idx < two_n; ++ out_idx)
        wr32(rows_order + out_idx * 4, -1);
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

constexpr int kTnRecvThreads = 160;

__simt_vf__ __aicore__ __launch_bounds__(kTnRecvThreads) void tn_recv_meta_simt(
        __ubuf__ TnRecvWorkUB* ub, __ubuf__ uint8_t* out_pack,
        __gm__ int32_t* rw_pad, __gm__ int32_t* pad_over,
        int32_t m_recv, int32_t S, int32_t C, int32_t E_r, int32_t E_half, int32_t brank,
        int32_t align, int32_t m_pad_max) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = kTnRecvThreads;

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

    for (int r = tid; r < m_recv; r += threads) {
        const int e = ub->le[r];
        if (e < E_r) {
            int rank = 0;
            for (int rp = 0; rp < r; ++ rp)
                if (ub->le[rp] == e)
                    rank += 1;
            const int pos = ub->scnt[e] + rank;
            const int row_pad = ub->bstart[e] + rank;
            ub->rowpos[pos] = r;
            ub->pospad[pos] = row_pad;
            ub->perm64[2 * pos] = r;
            ub->perm64[2 * pos + 1] = 0;
            ub->pospad64[2 * pos] = row_pad;
            ub->pospad64[2 * pos + 1] = 0;
            if (row_pad <= m_pad_max)
                asc_stcg(rw_pad + row_pad, ub->w[r]);
        } else {
            int irank = 0;
            for (int rp = 0; rp < r; ++ rp)
                if (ub->le[rp] == E_r)
                    irank += 1;
            const int pos = ub->v_total[0] + irank;
            ub->rowpos[pos] = r;
            ub->pospad[pos] = m_pad_max;
            ub->perm64[2 * pos] = r;
            ub->perm64[2 * pos + 1] = 0;
            ub->pospad64[2 * pos] = m_pad_max;
            ub->pospad64[2 * pos + 1] = 0;
        }
    }
    asc_syncthreads();

    for (int pos = tid; pos < m_recv; pos += threads) {
        const int r = ub->rowpos[pos];
        const int src = ub->src[r];
        int rank_src = 0;
        for (int pp = 0; pp < pos; ++ pp)
            if (ub->src[ub->rowpos[pp]] == src)
                rank_src += 1;
        const int j = src * C + rank_src;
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
    __ubuf__ __align__(32) uint8_t out_pack[32 * 1024];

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
