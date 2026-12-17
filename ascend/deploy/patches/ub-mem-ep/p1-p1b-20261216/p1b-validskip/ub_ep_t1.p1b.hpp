#pragma once

// ub950 n1opt (2026-12-10): fused device-side kernels for the static decode path (T == 1) of UBMemEPBuffer.
//
// Background: the original static path expressed its per-layer metadata (routing split/sort/histogram/cumsum,
// expert grouping, combine ordering) with ~150 tiny PyTorch ops, each becoming a 1-4 us device kernel
// (T=1 trace: 152.5 dispatch + 47.2 combine kernels/layer, ~21 ms of a 38 ms decode step). These kernels do
// the same fixed-shape tiny-array bookkeeping in scalar AIV code and use MTE for the row payload copies.
//
// DeepJIT requires exactly one __global__ kernel per compiled unit; each launcher defines one UB_IMPL_* macro.
// All kernels are graph-capture safe (no host sync, static shapes, parameters only) and write GM metadata via
// WriteGmBypassDCache + DataSyncBarrier<DDR> so following kernels / remote UB_MEM copies observe it.

#include <kernel_operator.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

namespace deep_ep_t1 {

constexpr int64_t kMaxN = 64;        // n = T*K
constexpr int64_t kMax2N = 128;      // 2*n
constexpr int64_t kMaxRecv = 128;    // m_recv = S*C_bd (T=1: <= 48)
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

}  // namespace deep_ep_t1

#if defined(UB_IMPL_T1_DISP_PREP)
// Build hand[n, M] (remote routes sorted to the front, padding lex=-1) and own[n, M] rows from x[1, H] bf16,
// topk_idx[n] int64, topk_weights[n] f32 (raw bits), plus rem_valid[n]/rem_tok[n] for the combine twin return.
// Single AIV block: tiny metadata in scalar registers + one MTE payload replication to 2n destination rows.
extern "C" __global__ __vector__ void ub_t1_dispatch_prep_kernel(
        __gm__ uint8_t* x, __gm__ int64_t* topk_idx, __gm__ uint32_t* topk_w,
        __gm__ uint8_t* hand, __gm__ uint8_t* own,
        __gm__ uint8_t* rem_valid, __gm__ uint8_t* rem_tok,
        int64_t n, int64_t H, int64_t M, int64_t E, int64_t E_r, int64_t E_half,
        int64_t board, int64_t S) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;

    __ubuf__ __align__(32) uint8_t ubx[32768];
    int32_t own_lex[kMaxN];
    uint32_t own_w[kMaxN];
    int32_t hand_lex[kMaxN];
    uint32_t hand_w[kMaxN];

    int64_t cnt_rem = 0;
    for (int64_t r = 0; r < n; ++ r) {
        const int64_t v = AscendC::ReadGmBypassDCache(topk_idx + r);
        const uint32_t wv = AscendC::ReadGmBypassDCache(topk_w + r);
        const bool valid = (v >= 0) && (v < E);
        const int64_t safe = valid ? v : 0;
        const int64_t dest_rank = safe / E_r;
        const int64_t dest_board = dest_rank / S;
        const bool is_own = valid && (dest_board == board);
        const bool is_rem = valid && (dest_board != board);
        own_lex[r] = is_own ? static_cast<int32_t>(safe % E_half) : -1;
        own_w[r] = is_own ? wv : 0U;
        if (is_rem) {
            const int64_t b = cnt_rem ++;
            hand_lex[b] = static_cast<int32_t>(safe % E_half);
            hand_w[b] = wv;
        }
    }
    for (int64_t b = cnt_rem; b < n; ++ b) {
        hand_lex[b] = -1;
        hand_w[b] = 0U;
    }

    // Scalar slot/metadata stores (bypass scalar DCache for cross-core / MTE visibility).
    for (int64_t b = 0; b < n; ++ b) {
        __gm__ uint8_t* hrow = slot_ptr(hand + b * M * 2, H);
        wr32(hrow + 0, (b < cnt_rem) ? static_cast<int32_t>(b) : -1);
        wr32(hrow + 4, hand_lex[b]);
        wr_u32(hrow + 8, hand_w[b]);
        wr32(hrow + 12, 1);
        wr8(rem_valid + b, (b < cnt_rem) ? 1U : 0U);
        wr64(rem_tok + b * 8, 0);
    }
    for (int64_t r = 0; r < n; ++ r) {
        __gm__ uint8_t* orow = slot_ptr(own + r * M * 2, H);
        wr32(orow + 0, 0);
        wr32(orow + 4, own_lex[r]);
        wr_u32(orow + 8, own_w[r]);
        wr32(orow + 12, 0);
    }

    // Payload x[0] (T == 1) replicated into all 2n rows by MTE (payload bytes only; slots stay in the tail).
    const uint32_t payload_bytes = static_cast<uint32_t>(H * 2);
    asc_copy_gm2ub_align(ubx, x, 1, payload_bytes, 0, 0, true, 0, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    for (int64_t b = 0; b < n; ++ b)
        asc_copy_ub2gm_align(hand + b * M * 2, ubx, 1, payload_bytes, 0, 0, 0);
    for (int64_t r = 0; r < n; ++ r)
        asc_copy_ub2gm_align(own + r * M * 2, ubx, 1, payload_bytes, 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_T1_DISP_META)
// Board-local dispatch metadata from own[n, M] and recv_hand[n, M]:
// rows_order[2n] (stable bucket sort by board destination rank; -1 beyond valid), cum[S], counts_dst[S],
// counts_src[S, 8] (row s = counts_dst padded), cap_over = max(cap_over, max_d(counts_dst[d] - C)).
extern "C" __global__ __vector__ void ub_t1_dispatch_meta_kernel(
        __gm__ uint8_t* own, __gm__ uint8_t* recv_hand,
        __gm__ uint8_t* rows_order, __gm__ uint8_t* cum, __gm__ uint8_t* counts_dst,
        __gm__ uint8_t* cap_over,
        int64_t two_n, int64_t n, int64_t M, int64_t H, int64_t S, int64_t E_r, int64_t C) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;

    __ubuf__ __align__(32) int32_t w_dst[kMax2N];
    __ubuf__ __align__(32) int32_t w_valid[kMax2N];
    __ubuf__ __align__(32) int32_t w_counts[kMaxS];
    for (int64_t d = 0; d < kMaxS; ++ d)
        w_counts[d] = 0;

    for (int64_t r = 0; r < two_n; ++ r) {
        const bool is_own = r < n;
        const int64_t rr = is_own ? r : (r - n);
        __gm__ uint8_t* row = (is_own ? own : recv_hand) + rr * M * 2;
        const int32_t lex = rd32(slot_ptr(row, H) + 4);
        const bool ok = lex >= 0;
        int64_t d = ok ? (static_cast<int64_t>(lex) / E_r) : -1;
        if (ok && (d < 0 || d >= S))
            d = -1;
        w_valid[r] = (d >= 0) ? 1 : 0;
        w_dst[r] = static_cast<int32_t>(d);
        if (d >= 0)
            w_counts[d] += 1;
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

#if defined(UB_IMPL_T1_DISP_COPY)
// Copy 2n rows (own/recv_hand) into rows_sorted according to rows_order, spread over num_blocks AIVs.
extern "C" __global__ __vector__ void ub_t1_dispatch_copy_kernel(
        __gm__ uint8_t* own, __gm__ uint8_t* recv_hand, __gm__ uint8_t* rows_order,
        __gm__ uint8_t* rows_sorted, int64_t two_n, int64_t n, int64_t row_bytes) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int64_t num_blocks = AscendC::GetBlockNum();
    const int64_t block_idx = AscendC::GetBlockIdx();

    for (int64_t i = block_idx; i < two_n; i += num_blocks) {
        const int32_t r = rd32(rows_order + i * 4);
        if (r < 0)
            continue;
        const bool is_own = static_cast<int64_t>(r) < n;
        const int64_t rr = is_own ? static_cast<int64_t>(r) : (static_cast<int64_t>(r) - n);
        __gm__ uint8_t* src = (is_own ? own : recv_hand) + rr * row_bytes;
        __gm__ uint8_t* dst = rows_sorted + i * row_bytes;
        for (int64_t off = 0; off < row_bytes; off += kCopyChunk) {
            int64_t len = row_bytes - off;
            if (len > kCopyChunk)
                len = kCopyChunk;
            asc_copy_gm2ub_align(ub, src + off, 1, static_cast<uint32_t>(len), 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(dst + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif

#if defined(UB_IMPL_T1_RECV_META)
// Receiver grouping metadata after the board-local pull into recv_pad[m_recv, M].
// SIMT single-block implementation: the previous scalar version serialised ~4500 on-chip/GM scalar accesses
// (~150 us/lane); 128 SIMT threads operate on UB-resident tiny arrays and MTE stages inputs/outputs.
// Outputs: perm (int64, stable sort by local expert; invalid -> last bucket), pos_pad (int64),
// order_back/comb_idx (int64), rs_back (int32 [m_recv,4]), valid_back (bool, padded storage),
// counts/psum (int32 [E_r], padded storage), rw_pad (active padded rows zeroed, valid rows weighted),
// pad_over (int32 monotonic max). Requires m_recv % 4 == 0 (all int64 outputs 32B-multiple length).
#include <simt_api/asc_simt.h>
#include <simt_api/device_atomic_functions.h>
#include <simt_api/device_sync_functions.h>

namespace deep_ep_t1 {

struct alignas(32) T1RecvWorkUB {
    int32_t slots[kMaxRecv * 8];       // 32B slot prefix per row
    int32_t meta32[kMaxS * 16];        // S x 64B meta_buf (int64 as low/high int32 pairs)
    int32_t counts_src[kMaxS];
    int32_t s0[kMaxRecv];
    int32_t lex[kMaxRecv];
    int32_t w[kMaxRecv];
    int32_t org[kMaxRecv];
    int32_t le[kMaxRecv];
    int32_t src[kMaxRecv];
    int32_t rowpos[kMaxRecv];
    int32_t pospad[kMaxRecv];
    int32_t hist[kMaxE + 8];           // rounded to 32B so subsequent MTE-source fields stay aligned
    int32_t hist_src[kMaxS];
    int32_t ss[kMaxS];
    int32_t cnt[kMaxE];
    int32_t psum[kMaxE];
    int32_t bstart[kMaxE];
    int32_t scnt[kMaxE];
    int32_t perm64[2 * kMaxRecv];      // int64 as [low32, 0]
    int32_t pospad64[2 * kMaxRecv];
    int32_t order64[2 * kMaxRecv];
    int32_t comb64[2 * kMaxRecv];
    int32_t rs4[4 * kMaxRecv];
    uint8_t validb[((kMaxRecv + 31) / 32) * 32];
    int32_t v_total[2];                // [0]=V valid rows, [1]=total padded rows
};

constexpr int kRecvThreads = 160;

__simt_vf__ __aicore__ __launch_bounds__(kRecvThreads) void t1_recv_meta_simt(
        __ubuf__ T1RecvWorkUB* ub, __ubuf__ uint8_t* out_pack,
        __gm__ int32_t* rw_pad, __gm__ int32_t* pad_over,
        int32_t m_recv, int32_t S, int32_t C, int32_t E_r, int32_t brank,
        int32_t align, int32_t m_pad_max) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid <= E_r)
        ub->hist[tid] = 0;
    if (tid < S)
        ub->counts_src[tid] = ub->meta32[(tid * 8 + brank) * 2];
    asc_syncthreads();

    if (tid < m_recv) {
        const int r = tid;
        const int s0 = ub->slots[r * 8 + 0];
        const int lex = ub->slots[r * 8 + 1];
        const int w = ub->slots[r * 8 + 2];
        const int org = ub->slots[r * 8 + 3];
        const int src = r / C;
        const int inb = r - src * C;
        const bool ok = (inb < ub->counts_src[src]) && (lex >= 0);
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

    if (tid < E_r) {
        const int e = tid;
        int scnt = 0;    // valid rows in earlier experts
        int padded = 0;  // aligned rows in earlier experts
        for (int j = 0; j < e; ++ j) {
            const int cj = ub->hist[j];
            scnt += cj;
            padded += cj > 0 ? ((cj + align - 1) / align) * align : 0;
        }
        ub->cnt[e] = ub->hist[e];
        ub->scnt[e] = scnt;
        ub->bstart[e] = padded;
        // DeepGEMM/tile_kernels psum-layout contract: psum[e] is the *valid-token end row* in the
        // aligned padded layout (group_start + valid_count), not the aligned block end. swiglu bounds
        // its work by psum[e], so emitting block_end made it compute every padding row.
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
    for (int i = tid; i < total_psum; i += kRecvThreads)
        asc_stcg(rw_pad + i, 0);
    asc_threadfence_block();
    asc_syncthreads();

    if (tid < m_recv) {
        const int r = tid;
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

    if (tid < m_recv) {
        const int pos = tid;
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
    // Stage all metadata outputs into one packed UB image for a single MTE3 copy.
    const int64_t vb_pad = ((static_cast<int64_t>(m_recv) + 31) / 32) * 32;
    const int64_t e_pad = ((static_cast<int64_t>(E_r) + 7) / 8) * 8;
    const int64_t off_perm = 0;
    const int64_t off_pos = (static_cast<int64_t>(m_recv) * 8 + 31) & ~static_cast<int64_t>(31);
    const int64_t off_order = off_pos + ((static_cast<int64_t>(m_recv) * 8 + 31) & ~static_cast<int64_t>(31));
    const int64_t off_comb = off_order + ((static_cast<int64_t>(m_recv) * 8 + 31) & ~static_cast<int64_t>(31));
    const int64_t off_rs = off_comb + ((static_cast<int64_t>(m_recv) * 8 + 31) & ~static_cast<int64_t>(31));
    const int64_t off_valid = off_rs + ((static_cast<int64_t>(m_recv) * 16 + 31) & ~static_cast<int64_t>(31));
    const int64_t off_psum = off_valid + ((vb_pad + 31) & ~static_cast<int64_t>(31));
    const int64_t off_counts = off_psum + ((e_pad * 4 + 31) & ~static_cast<int64_t>(31));
    __ubuf__ int32_t* out32 = reinterpret_cast<__ubuf__ int32_t*>(out_pack);
    for (int i = tid; i < m_recv * 2; i += kRecvThreads) {
        out32[off_perm / 4 + i] = ub->perm64[i];
        out32[off_pos / 4 + i] = ub->pospad64[i];
        out32[off_order / 4 + i] = ub->order64[i];
        out32[off_comb / 4 + i] = ub->comb64[i];
    }
    for (int i = tid; i < m_recv * 4; i += kRecvThreads)
        out32[off_rs / 4 + i] = ub->rs4[i];
    for (int i = tid; i < static_cast<int>(vb_pad); i += kRecvThreads)
        out_pack[off_valid + i] = ub->validb[i];
    for (int i = tid; i < static_cast<int>(e_pad); i += kRecvThreads) {
        out32[off_psum / 4 + i] = ub->psum[i];
        out32[off_counts / 4 + i] = ub->cnt[i];
    }
    asc_threadfence();
}

}  // namespace deep_ep_t1

extern "C" __global__ __vector__ void ub_t1_recv_meta_kernel(
        __gm__ uint8_t* recv_pad, __gm__ uint8_t* meta_buf, __gm__ uint8_t* meta_out,
        __gm__ uint8_t* rw_pad_out, __gm__ uint8_t* pad_over,
        int64_t m_recv, int64_t S, int64_t C, int64_t E_r, int64_t brank,
        int64_t align, int64_t m_pad_max, int64_t H, int64_t M) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    __ubuf__ __align__(32) uint8_t work_bytes[sizeof(T1RecvWorkUB)];
    auto* ub = reinterpret_cast<__ubuf__ T1RecvWorkUB*>(work_bytes);
    __ubuf__ __align__(32) uint8_t out_pack[8 * 1024];

    const int64_t row_bytes = M * 2;
    // burst_src_stride / burst_dst_stride are row start-to-start strides in bytes (not gaps).
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->slots), recv_pad + H * 2,
                         static_cast<uint32_t>(m_recv), 32,
                         0, 0, true, 0, static_cast<uint64_t>(row_bytes), 32);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->meta32), meta_buf,
                         1, static_cast<uint32_t>(S * 64),
                         0, 0, true, 0, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

    asc_vf_call<t1_recv_meta_simt>(dim3(kRecvThreads, 1, 1), ub, out_pack,
                                   reinterpret_cast<__gm__ int32_t*>(rw_pad_out),
                                   reinterpret_cast<__gm__ int32_t*>(pad_over),
                                   static_cast<int32_t>(m_recv), static_cast<int32_t>(S),
                                   static_cast<int32_t>(C), static_cast<int32_t>(E_r),
                                   static_cast<int32_t>(brank), static_cast<int32_t>(align),
                                   static_cast<int32_t>(m_pad_max));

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

#if defined(UB_IMPL_T1_COMB_PACK)
// Combine board write-back packing: gather x[comb_idx[r], :H] into back_pad row r and write the
// [out_slot, origin, valid, 0] slot tail from rs_back/valid_back.
extern "C" __global__ __vector__ void ub_t1_combine_pack_kernel(
        __gm__ uint8_t* x, __gm__ uint8_t* comb_idx, __gm__ uint8_t* rs_back,
        __gm__ uint8_t* valid_back, __gm__ uint8_t* back_pad,
        int64_t m_recv, int64_t H, int64_t M) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int64_t num_blocks = AscendC::GetBlockNum();
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t row_bytes = M * 2;
    const int64_t payload_bytes = H * 2;
    for (int64_t r = block_idx; r < m_recv; r += num_blocks) {
        const uint8_t vb = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint8_t*>(valid_back + r));
        __gm__ uint8_t* dst = back_pad + r * row_bytes;
        // P1b: invalid rows are filtered by combine_prep via their valid slot; skip their payload copy.
        if (vb != 0) {
            const int64_t src_row = rd64(comb_idx + r * 8);
            __gm__ uint8_t* src = x + src_row * payload_bytes;
            for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
                int64_t len = payload_bytes - off;
                if (len > kCopyChunk)
                    len = kCopyChunk;
                asc_copy_gm2ub_align(ub, src + off, 1, static_cast<uint32_t>(len), 0, 0, true, 0, 0, 0);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(dst + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
        __gm__ uint8_t* sp = dst + payload_bytes;
        wr32(sp + 0, rd32(rs_back + r * 16 + 0));
        wr32(sp + 4, rd32(rs_back + r * 16 + 12));
        wr32(sp + 8, vb ? 1 : 0);
        wr32(sp + 12, 0);
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_T1_COMB_PREP)
// After the combine pull: scan back_recv slots (MTE2-staged) and emit deterministic compact row lists
// (row order preserved): counts[2] = {own_cnt, twin_cnt}, own_rows[], twin_rows[], twin_j[].
#include <simt_api/asc_simt.h>
#include <simt_api/device_sync_functions.h>

namespace deep_ep_t1 {

struct alignas(32) T1CombPrepUB {
    int32_t slots[kMaxRecv * 8];
    int32_t valid[kMaxRecv];
    int32_t origin[kMaxRecv];
    int32_t outslot[kMaxRecv];
};

__simt_vf__ __aicore__ __launch_bounds__(128) void t1_comb_prep_simt(
        __ubuf__ T1CombPrepUB* ub, __ubuf__ uint8_t* out_pack,
        int32_t m_recv) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < m_recv) {
        ub->outslot[tid] = ub->slots[tid * 8 + 0];
        ub->origin[tid] = ub->slots[tid * 8 + 1];
        ub->valid[tid] = ub->slots[tid * 8 + 2];
    }
    asc_syncthreads();
    const int64_t off_own = 32;
    const int64_t off_twin = off_own + ((static_cast<int64_t>(m_recv) * 4 + 31) & ~static_cast<int64_t>(31));
    const int64_t off_tj = off_twin + ((static_cast<int64_t>(m_recv) * 4 + 31) & ~static_cast<int64_t>(31));
    __ubuf__ int32_t* out32 = reinterpret_cast<__ubuf__ int32_t*>(out_pack);
    if (tid < m_recv) {
        if (ub->valid[tid] != 0) {
            const int org = ub->origin[tid];
            if (org == 0) {
                int rank = 0;
                for (int r = 0; r < tid; ++ r)
                    if (ub->valid[r] != 0 && ub->origin[r] == 0)
                        rank += 1;
                out32[off_own / 4 + rank] = tid;
            } else if (org == 1) {
                int rank = 0;
                for (int r = 0; r < tid; ++ r)
                    if (ub->valid[r] != 0 && ub->origin[r] == 1)
                        rank += 1;
                out32[off_twin / 4 + rank] = tid;
                out32[off_tj / 4 + rank] = ub->outslot[tid];
            }
        }
    }
    if (tid == 0) {
        int co = 0, ct = 0;
        for (int r = 0; r < m_recv; ++ r) {
            if (ub->valid[r] != 0) {
                if (ub->origin[r] == 0)
                    co += 1;
                else if (ub->origin[r] == 1)
                    ct += 1;
            }
        }
        out32[0] = co;
        out32[1] = ct;
    }
    asc_threadfence();
}

}  // namespace deep_ep_t1

extern "C" __global__ __vector__ void ub_t1_combine_prep_kernel(
        __gm__ uint8_t* back_recv, __gm__ uint8_t* out_pack,
        int64_t m_recv, int64_t H, int64_t M) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    __ubuf__ __align__(32) uint8_t work[sizeof(T1CombPrepUB)];
    auto* ub = reinterpret_cast<__ubuf__ T1CombPrepUB*>(work);
    __ubuf__ __align__(32) uint8_t pack_ub[2 * 1024];
    const uint64_t row_bytes = static_cast<uint64_t>(M * 2);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->slots), back_recv + H * 2,
                         static_cast<uint32_t>(m_recv), 32, 0, 0, true, 0, row_bytes, 32);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<t1_comb_prep_simt>(dim3(128, 1, 1), ub, pack_ub,
                                   static_cast<int32_t>(m_recv));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const int64_t off_twin = 32 + align32_i64(m_recv * 4);
    const int64_t off_tj = off_twin + align32_i64(m_recv * 4);
    const uint32_t total_bytes = static_cast<uint32_t>(off_tj + align32_i64(m_recv * 4));
    asc_copy_ub2gm_align(out_pack, pack_ub, 1, total_bytes, 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif

#if defined(UB_IMPL_T1_COMB_TWIN)
// Copy valid origin==1 rows (compact list) from back_recv payloads into tw_out[out_slot].
extern "C" __global__ __vector__ void ub_t1_combine_twin_kernel(
        __gm__ uint8_t* back_recv, __gm__ uint8_t* counts,
        __gm__ uint8_t* twin_rows, __gm__ uint8_t* twin_j,
        __gm__ uint8_t* tw_out, int64_t H, int64_t M) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int32_t cnt = rd32(counts + 4);
    const int64_t num_blocks = AscendC::GetBlockNum();
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t payload_bytes = H * 2;
    for (int64_t b = block_idx; b < static_cast<int64_t>(cnt); b += num_blocks) {
        const int32_t r = rd32(twin_rows + b * 4);
        const int32_t j = rd32(twin_j + b * 4);
        __gm__ uint8_t* src = back_recv + static_cast<int64_t>(r) * (M * 2);
        __gm__ uint8_t* dst = tw_out + static_cast<int64_t>(j) * payload_bytes;
        for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
            int64_t len = payload_bytes - off;
            if (len > kCopyChunk)
                len = kCopyChunk;
            asc_copy_gm2ub_align(ub, src + off, 1, static_cast<uint32_t>(len), 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(dst + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif

#if defined(UB_IMPL_T1_COMB_FINAL)
// Final combine reduce (T == 1): y[0, col] = sum(own rows from back_recv) + sum(valid twin_in rows) + bias.
// Grid covers H in 128-bf16 (256 B) tiles; SIMD widens bf16 -> fp32, accumulates, rounds once (RNE).
#include <c_api/asc_simd.h>

namespace deep_ep_t1 {

constexpr int kCombTile = 128;

__simd_vf__ __forceinline__ void t1_comb_final_vf(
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
        asc_loadalign(v, rows + i * kCombTile);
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

}  // namespace deep_ep_t1

extern "C" __global__ __vector__ void ub_t1_combine_final_kernel(
        __gm__ uint8_t* back_recv, __gm__ uint8_t* counts,
        __gm__ uint8_t* own_rows, __gm__ uint8_t* twin_in,
        __gm__ uint8_t* rem_valid, __gm__ uint8_t* bias, __gm__ uint8_t* y_out,
        int64_t H, int64_t M, int64_t n, int64_t has_bias) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    const int64_t colbase = AscendC::GetBlockIdx() * kCombTile;
    if (colbase >= H)
        return;
    __ubuf__ __align__(32) bfloat16_t ub_rows[(2 * kMaxN + 1) * kCombTile];
    __ubuf__ __align__(32) bfloat16_t ub_bias[kCombTile];
    __ubuf__ __align__(32) bfloat16_t ub_out[kCombTile];
    const uint32_t tile_bytes = static_cast<uint32_t>(kCombTile * 2);
    const int64_t col_off = colbase * 2;

    int cnt = 0;
    const int32_t cnt_own = rd32(counts + 0);
    for (int32_t i = 0; i < cnt_own && cnt < 2 * kMaxN; ++ i) {
        const int32_t r = rd32(own_rows + i * 4);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_rows + cnt * kCombTile),
                             back_recv + static_cast<int64_t>(r) * (M * 2) + col_off,
                             1, tile_bytes, 0, 0, true, 0, 0, 0);
        ++ cnt;
    }
    for (int64_t j = 0; j < n && cnt < 2 * kMaxN; ++ j) {
        const uint8_t rv = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint8_t*>(rem_valid + j));
        if (rv) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_rows + cnt * kCombTile),
                                 twin_in + j * (H * 2) + col_off,
                                 1, tile_bytes, 0, 0, true, 0, 0, 0);
            ++ cnt;
        }
    }
    if (has_bias) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_bias),
                             bias + col_off, 1, tile_bytes, 0, 0, true, 0, 0, 0);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    t1_comb_final_vf(ub_rows, ub_bias, ub_out, cnt, static_cast<int>(has_bias));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(y_out + col_off, reinterpret_cast<__ubuf__ uint8_t*>(ub_out),
                         1, tile_bytes, 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif

#if defined(UB_IMPL_T1_GATHER_ROWS)
// Gather recv_pad[perm[r], :H] into a contiguous [m_recv, H] bf16 buffer (replaces Slice + GatherV2 torch ops).
extern "C" __global__ __vector__ void ub_t1_gather_rows_kernel(
        __gm__ uint8_t* recv_pad, __gm__ uint8_t* perm, __gm__ uint8_t* out,
        int64_t m_recv, int64_t H, int64_t M) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int64_t num_blocks = AscendC::GetBlockNum();
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t src_row_bytes = M * 2;
    const int64_t payload_bytes = H * 2;
    for (int64_t r = block_idx; r < m_recv; r += num_blocks) {
        const int64_t src_row = rd64(perm + r * 8);
        if (src_row < 0)
            continue;
        __gm__ uint8_t* src = recv_pad + src_row * src_row_bytes;
        __gm__ uint8_t* dst = out + r * payload_bytes;
        for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
            int64_t len = payload_bytes - off;
            if (len > kCopyChunk)
                len = kCopyChunk;
            asc_copy_gm2ub_align(ub, src + off, 1, static_cast<uint32_t>(len), 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(dst + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif

#if defined(UB_IMPL_T1_SCATTER_ROWS)
// Scatter contiguous src[r, :payload_bytes] rows into dst[pos_pad[r], :payload_bytes] (replaces aclnn scatter).
extern "C" __global__ __vector__ void ub_t1_scatter_rows_kernel(
        __gm__ uint8_t* src, __gm__ uint8_t* pos_pad, __gm__ uint8_t* dst,
        int64_t m_recv, int64_t payload_bytes, int64_t row_limit) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t ub[kCopyChunk];
    const int64_t num_blocks = AscendC::GetBlockNum();
    const int64_t block_idx = AscendC::GetBlockIdx();
    for (int64_t r = block_idx; r < m_recv; r += num_blocks) {
        const int64_t dst_row = rd64(pos_pad + r * 8);
        if (dst_row >= row_limit)
            continue;
        __gm__ uint8_t* src_row = src + r * payload_bytes;
        __gm__ uint8_t* dst_row_p = dst + dst_row * payload_bytes;
        for (int64_t off = 0; off < payload_bytes; off += kCopyChunk) {
            int64_t len = payload_bytes - off;
            if (len > kCopyChunk)
                len = kCopyChunk;
            asc_copy_gm2ub_align(ub, src_row + off, 1, static_cast<uint32_t>(len), 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(dst_row_p + off, ub, 1, static_cast<uint32_t>(len), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif

#if defined(UB_IMPL_T1_DISP_PUSH)
// Fused board-local remote push for dispatch: per destination rank s, copy rows_sorted
// [cum[s] : cum[s]+counts_dst[s]] to peer_ptrs[s] + disp_row*row_bytes, and publish this source's
// counts_src[s] (64 B row) to peer_ptrs[s] + meta_byte_off. Replaces two ub_copy_segments launches.
extern "C" __global__ __vector__ void ub_t1_dispatch_push_kernel(
        __gm__ uint8_t* rows_sorted, __gm__ uint8_t* cum, __gm__ uint8_t* counts_dst,
        __gm__ uint8_t* peer_ptrs,
        int64_t S, int64_t disp_row, int64_t meta_byte_off, int64_t row_bytes) {
    using namespace deep_ep_t1;
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t cnt_ub[64];
    __ubuf__ __align__(32) uint8_t ub[2][kCopyChunk];
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());

    if (block_idx < S) {
        const uint64_t cnt_dst_ptr = AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(peer_ptrs) + block_idx);
        // counts_dst points to an 8-int64 zero-padded store (first S entries updated each step).
        asc_copy_gm2ub_align(cnt_ub, counts_dst, 1, 64, 0, 0, true, 0, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(cnt_dst_ptr + static_cast<uint64_t>(meta_byte_off)),
                             cnt_ub, 1, 64, 0, 0, 0);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }

    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    int64_t chunk_serial = 0;
    int slot = 0;
    for (int64_t s = 0; s < S; ++ s) {
        const int64_t rows = rd64(counts_dst + s * 8);
        if (rows <= 0)
            continue;
        const int64_t src_row = rd64(cum + s * 8);
        const uint64_t dst_ptr = AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(peer_ptrs) + s);
        __gm__ uint8_t* src = rows_sorted + src_row * row_bytes;
        __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(
            dst_ptr + static_cast<uint64_t>(disp_row * row_bytes));
        const int64_t bytes = rows * row_bytes;
        const int64_t nchunks = (bytes + kCopyChunk - 1) / kCopyChunk;
        for (int64_t c = 0; c < nchunks; ++ c, ++ chunk_serial) {
            if (chunk_serial % num_blocks != block_idx)
                continue;
            const int64_t off = c * kCopyChunk;
            const uint32_t nb = static_cast<uint32_t>(
                off + kCopyChunk <= bytes ? kCopyChunk : (bytes - off));
            const event_t ev = slot == 0 ? EVENT_ID0 : EVENT_ID1;
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
            asc_copy_gm2ub_align(ub[slot], src + off, 1, nb, 0, 0, true, 0, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
            asc_copy_ub2gm_align(dst + off, ub[slot], 1, nb, 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
            slot ^= 1;
        }
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
#endif
