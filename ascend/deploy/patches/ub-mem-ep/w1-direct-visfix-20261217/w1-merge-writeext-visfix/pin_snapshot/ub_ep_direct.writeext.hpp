#pragma once

// W1 P1 isolated direct-combine kernels (Direct Token Mailbox + relay_reduce + combine_final_direct).
//
// Isolation contract:
//  * Old ub_ep_tn.hpp / ub_ep_t1.hpp kernels and their JIT keys are untouched. This header is only
//    compiled/launched when UB950_EP_COMBINE_DIRECT is enabled (default off in ub_ep.py).
//  * Exactly one __global__ kernel per compiled unit; each launcher defines one UB_IMPL_* macro.
//  * No device run is claimed by this revision; host g++ syntax + static_assert gates only.

#include <kernel_operator.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>
#include <deep_ep/impls/comm/ub_ep_direct_layout.hpp>

namespace deep_ep_direct {

__aicore__ __forceinline__ int32_t rd32(__gm__ uint8_t* p) {
    return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(p));
}
__aicore__ __forceinline__ int64_t rd64(__gm__ uint8_t* p) {
    return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int64_t*>(p));
}
__aicore__ __forceinline__ uint32_t rd_u32(__gm__ uint8_t* p) {
    return static_cast<uint32_t>(AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(p)));
}
__aicore__ __forceinline__ uint64_t rd_u64(__gm__ uint8_t* p) {
    return AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(p));
}
__aicore__ __forceinline__ uint8_t rd8(__gm__ uint8_t* p) {
    return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint8_t*>(p));
}
__aicore__ __forceinline__ void wr8(__gm__ uint8_t* p, uint8_t v) {
    AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint8_t*>(p), v);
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
__aicore__ __forceinline__ void ub_wr32(__ubuf__ uint8_t* p, uint32_t v) {
    *reinterpret_cast<__ubuf__ uint32_t*>(p) = v;
}
__aicore__ __forceinline__ void ub_wr64(__ubuf__ uint8_t* p, uint64_t v) {
    *reinterpret_cast<__ubuf__ uint64_t*>(p) = v;
}

// Stage the 64 B extension in UB, then publish it as one 64 B MTE3 burst.
// The previous scalar wr64/wr_u32 sequence issued 11 bypass-DCache stores to the
// same 64 B region (which starts at H*2+32 and straddles a 64 B cache-line
// boundary). The S->MTE3->S handshake plus the kernel-end DDR barrier makes the
// whole 64 B block visible as one DMA write, matching the old prep path.
__aicore__ __forceinline__ void write_ext(__gm__ uint8_t* row_base, int64_t H,
                                         __ubuf__ uint8_t* ub,
                                         int32_t rid, uint32_t kind, uint32_t need) {
    for (int i = 0; i < 8; ++i)
        ub_wr64(ub + i * 8, 0ULL);
    ub_wr32(ub + kExtRidOff, static_cast<uint32_t>(rid));
    ub_wr32(ub + kExtKindOff, kind);
    ub_wr32(ub + kExtNeedOff, need);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(row_base + H * 2 + kExtOff, ub, 1,
                         static_cast<uint32_t>(kExtBytes), 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

}  // namespace deep_ep_direct

#if defined(UB_IMPL_TN_DIRECT_DISP_SENDER)
// Sender-side combine extension for T > 1 (runs after old ub_tn_dispatch_prep(board >= 0)).
// Writes 64 B extension into own[n, M] row padding and the origin route_kind[n] (0 invalid/1 local/2 remote).
extern "C" __global__ __vector__ void ub_tn_direct_dispatch_sender_kernel(
        __gm__ uint8_t* topk_idx, __gm__ uint8_t* own, __gm__ uint8_t* route_kind,
        int64_t n, int64_t K, int64_t T, int64_t H, int64_t M,
        int64_t E, int64_t E_r, int64_t board, int64_t S) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    (void)K; (void)T;
    __ubuf__ __align__(32) uint8_t ub_ext[kExtBytes];
    for (int64_t r = block_idx; r < n; r += num_blocks) {
        const int64_t v = rd64(topk_idx + r * 8);
        const bool valid = (v >= 0) && (v < E);
        const int64_t safe = valid ? v : 0;
        const int64_t dest_rank = safe / E_r;
        const int64_t dest_board = dest_rank / S;
        const bool is_own = valid && (dest_board == board);
        const uint32_t rk = is_own ? 1U : (valid ? 2U : 0U);
        write_ext(own + r * (M * 2), H, ub_ext, static_cast<int32_t>(r), rk, (rk == 2U) ? 1U : 0U);
        wr8(route_kind + r, static_cast<uint8_t>(rk));
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_DIRECT_DISP_EXPAND)
// Receiver-side (twin board) extension for T > 1 (runs after old ub_tn_dispatch_prep(board < 0)).
// Writes extension into recv_hand[n, M] and twin_need[n] indexed by the origin board's rid.
extern "C" __global__ __vector__ void ub_tn_direct_dispatch_expand_kernel(
        __gm__ uint8_t* recv_idx, __gm__ uint8_t* recv_hand, __gm__ uint8_t* twin_need,
        int64_t n, int64_t K, int64_t T, int64_t H, int64_t M,
        int64_t E, int64_t E_r, int64_t board, int64_t S) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    (void)K; (void)T;
    const int64_t real_board = -board - 1;
    __ubuf__ __align__(32) uint8_t ub_ext[kExtBytes];
    for (int64_t r = block_idx; r < n; r += num_blocks) {
        const int64_t v = rd64(recv_idx + r * 8);
        const bool valid = (v >= 0) && (v < E);
        const int64_t safe = valid ? v : 0;
        const int64_t dest_rank = safe / E_r;
        const int64_t dest_board = dest_rank / S;
        const bool is_rem = valid && (dest_board != real_board);
        write_ext(recv_hand + r * (M * 2), H, ub_ext, static_cast<int32_t>(r), is_rem ? 2U : 0U,
                  is_rem ? 1U : 0U);
        wr8(twin_need + r, is_rem ? 1U : 0U);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_T1_DIRECT_DISP_EXT)
// T=1 sender extension (runs after old ub_t1_dispatch_prep). Old prep sorts remote routes to the
// front of hand[]; this kernel mirrors that sort to stamp orig_rid into hand extension rows and
// stamps own[] extension + origin route_kind[n].
extern "C" __global__ __vector__ void ub_t1_direct_dispatch_ext_kernel(
        __gm__ uint8_t* topk_idx, __gm__ uint8_t* hand, __gm__ uint8_t* own,
        __gm__ uint8_t* route_kind,
        int64_t n, int64_t H, int64_t M, int64_t E, int64_t E_r, int64_t E_half,
        int64_t board, int64_t S) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    (void)E_half;
    bool is_rem_buf[kMaxN];
    int64_t rem_n = 0;
    __ubuf__ __align__(32) uint8_t ub_ext[kExtBytes];
    for (int64_t b = 0; b < n; ++b) {
        write_ext(hand + b * (M * 2), H, ub_ext, -1, 0U, 0U);
        is_rem_buf[b] = false;
    }
    for (int64_t r = 0; r < n; ++r) {
        const int64_t v = rd64(topk_idx + r * 8);
        const bool valid = (v >= 0) && (v < E);
        const int64_t safe = valid ? v : 0;
        const int64_t dest_rank = safe / E_r;
        const int64_t dest_board = dest_rank / S;
        const bool is_own = valid && (dest_board == board);
        const bool is_rem = valid && (dest_board != board);
        const uint32_t rk = is_own ? 1U : (is_rem ? 2U : 0U);
        write_ext(own + r * (M * 2), H, ub_ext, static_cast<int32_t>(r), rk, is_rem ? 1U : 0U);
        wr8(route_kind + r, static_cast<uint8_t>(rk));
        is_rem_buf[r] = is_rem;
    }
    for (int64_t r = 0; r < n; ++r) {
        if (is_rem_buf[r]) {
            if (rem_n < n)
                write_ext(hand + rem_n * (M * 2), H, ub_ext, static_cast<int32_t>(r), 2U, 1U);
            ++rem_n;
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_T1_DIRECT_TWIN_NEED)
// T=1 relay-side twin_need[n] built from the received hand extension (after twin a2a).
extern "C" __global__ __vector__ void ub_t1_direct_twin_need_kernel(
        __gm__ uint8_t* recv_hand, __gm__ uint8_t* twin_need,
        int64_t n, int64_t H, int64_t M) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    for (int64_t r = 0; r < n; ++r)
        wr8(twin_need + r, 0U);
    for (int64_t b = 0; b < n; ++b) {
        __gm__ uint8_t* e = recv_hand + b * (M * 2) + H * 2 + kExtOff;
        const int32_t rid = rd32(e + kExtRidOff);
        const uint32_t kind = rd_u32(e + kExtKindOff);
        if (kind == 2U && rid >= 0 && rid < n)
            wr8(twin_need + rid, 1U);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_DIRECT_BACK_META)
// Back-row metadata mapper: old recv_meta stays untouched; this kernel maps order_back/perm to the
// 64 B extension carried in recv_pad rows and emits rid_back[m_recv]/kind_back[m_recv] for combine_direct.
#include <simt_api/asc_simt.h>
#include <simt_api/device_sync_functions.h>
namespace deep_ep_direct {
constexpr int kBackMetaThreads = 160;
constexpr int64_t kBackMetaExtStride = 32;  // extension prefix covering rid/kind/need (64 B total)
static_assert(kBackMetaExtStride >= kExtKindOff + 4, "staged extension prefix must cover rid/kind");
constexpr int64_t kBackMetaValidBytes = ((kMaxRecv + 31) / 32) * 32;
struct alignas(32) DirectBackMetaUB {
    alignas(32) int64_t perm[kMaxRecv];
    alignas(32) int64_t order_back[kMaxRecv];
    alignas(32) uint8_t valid_back[kBackMetaValidBytes];
    alignas(32) uint8_t ext[kMaxRecv * kBackMetaExtStride];
};
static_assert(sizeof(DirectBackMetaUB) <= kUbBudget,
              "ub_direct_back_meta_kernel staged UB exceeds the 64 KiB direct budget");
__simt_vf__ __aicore__ __launch_bounds__(kBackMetaThreads) void direct_back_meta_simt(
        __ubuf__ DirectBackMetaUB* ub, __gm__ int32_t* rid_back, __gm__ int32_t* kind_back,
        int32_t m_recv, int32_t n) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int j = tid; j < m_recv; j += kBackMetaThreads) {
        int32_t rid = -1;
        int32_t kind = 0;
        // Visibility fix: read everything from UB staged by MTE2 below; no SIMT GM loads of the
        // freshly written metadata/extension. valid_back is read byte-wise (no 4 B packing assumption).
        const uint8_t vb = ub->valid_back[j];
        if (vb != 0) {
            const int64_t pos = ub->order_back[j];
            if (pos >= 0 && pos < m_recv) {
                const int64_t r = ub->perm[pos];
                if (r >= 0 && r < m_recv) {
                    __ubuf__ uint8_t* e = ub->ext + r * kBackMetaExtStride;
                    const int32_t erid = *reinterpret_cast<__ubuf__ int32_t*>(e + kExtRidOff);
                    const uint32_t ekind = static_cast<uint32_t>(
                        *reinterpret_cast<__ubuf__ uint32_t*>(e + kExtKindOff));
                    if (erid >= 0 && erid < n && (ekind == 1U || ekind == 2U)) {
                        rid = erid;
                        kind = static_cast<int32_t>(ekind);
                    }
                }
            }
        }
        asc_stcg(rid_back + j, rid);
        asc_stcg(kind_back + j, kind);
    }
    asc_threadfence();
}
}  // namespace deep_ep_direct
extern "C" __global__ __vector__ void ub_direct_back_meta_kernel(
        __gm__ uint8_t* recv_pad, __gm__ uint8_t* perm, __gm__ uint8_t* order_back,
        __gm__ uint8_t* valid_back, __gm__ uint8_t* rid_back, __gm__ uint8_t* kind_back,
        int64_t m_recv, int64_t n, int64_t H, int64_t M) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    __ubuf__ __align__(32) uint8_t ub_bytes[sizeof(DirectBackMetaUB)];
    auto* ub = reinterpret_cast<__ubuf__ DirectBackMetaUB*>(ub_bytes);
    const int64_t row_bytes = M * 2;
    const uint32_t perm_bytes = static_cast<uint32_t>((m_recv * 8 + 31) & ~static_cast<int64_t>(31));
    const uint32_t vb_bytes = static_cast<uint32_t>(((m_recv + 31) / 32) * 32);
    // Stage the recv_meta outputs (perm/order_back/valid_back) and the 32 B rid/kind prefix of each
    // recv_pad extension into UB with MTE2.  The producer ub_tn_recv_meta ends with a DDR barrier;
    // MTE2 reads bypass the scalar/SIMT DCache so no stale line can be observed.
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->perm), perm, 1, perm_bytes,
                         0, 0, true, 0, 0, 0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->order_back), order_back, 1, perm_bytes,
                         0, 0, true, 0, 0, 0);
    asc_copy_gm2ub_align(ub->valid_back, valid_back, 1, vb_bytes, 0, 0, true, 0, 0, 0);
    asc_copy_gm2ub_align(ub->ext, recv_pad + H * 2 + kExtOff,
                         static_cast<uint32_t>(m_recv), static_cast<uint32_t>(kBackMetaExtStride),
                         0, 0, true, 0, static_cast<uint64_t>(row_bytes),
                         static_cast<uint32_t>(kBackMetaExtStride));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<direct_back_meta_simt>(dim3(kBackMetaThreads, 1, 1), ub,
        reinterpret_cast<__gm__ int32_t*>(rid_back),
        reinterpret_cast<__gm__ int32_t*>(kind_back),
        static_cast<int32_t>(m_recv), static_cast<int32_t>(n));
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_COMB_DIRECT)
// Direct Token Mailbox writer (T=1 and T>1: layout/geometry are parameterized).
// For each valid back row r (src_peer = r/C): MTE2 reads x[comb_idx[r]] payload, scalar stamps
// [seq=epoch+1, rid, src_brank, kind, flags=1] into the trailing 64 B, MTE3 writes one 64 B-aligned
// slot_stride row into peer_ptrs[src_peer] + (local_off|relay_off) + rid*slot_stride.
extern "C" __global__ __vector__ void ub_tn_combine_direct_kernel(
        __gm__ uint8_t* x, __gm__ uint8_t* comb_idx, __gm__ uint8_t* valid_back,
        __gm__ uint8_t* rid_back, __gm__ uint8_t* kind_back,
        __gm__ uint8_t* peer_ptrs, int64_t local_off, int64_t relay_off,
        int64_t m_recv, int64_t n, int64_t H, int64_t M, int64_t C, int64_t m_rows,
        int64_t my_brank, int64_t S, __gm__ uint8_t* bad_route, __gm__ uint8_t* epoch_ptr) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    __ubuf__ __align__(64) uint8_t ub[kDirectCombineUbBytes];
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    const int64_t payload_bytes = H * 2;
    const int64_t stride = H * 2 + kMetaBytes;
    const uint64_t seq = rd_u64(epoch_ptr) + 1ULL;
    for (int64_t r = block_idx; r < m_recv; r += num_blocks) {
        if (rd8(valid_back + r) == 0) {
            wr32(bad_route + r * 4, 0);
            continue;
        }
        const int64_t xrow = rd64(comb_idx + r * 8);
        const int32_t rid = rd32(rid_back + r * 4);
        const int32_t kind = rd32(kind_back + r * 4);
        const int64_t src_peer = r / C;
        const bool bad = (xrow < 0) || (xrow >= m_rows) || (rid < 0) || (rid >= n)
                       || (kind != 1 && kind != 2) || (src_peer < 0) || (src_peer >= S);
        if (bad) {
            wr32(bad_route + r * 4, 1);
            continue;
        }
        const uint64_t peer_ptr = AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(peer_ptrs) + src_peer);
        const int64_t base_off = (kind == 1) ? local_off : relay_off;
        __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(
            peer_ptr + static_cast<uint64_t>(base_off + static_cast<int64_t>(rid) * stride));
        asc_copy_gm2ub_align(ub, x + xrow * payload_bytes, 1,
                             static_cast<uint32_t>(payload_bytes), 0, 0, true, 0, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (int i = 0; i < 8; ++i)
            ub_wr64(ub + payload_bytes + i * 8, 0ULL);
        ub_wr64(ub + payload_bytes + kMetaSeqOff, seq);
        ub_wr32(ub + payload_bytes + kMetaRidOff, static_cast<uint32_t>(rid));
        ub_wr32(ub + payload_bytes + kMetaSrcOff,
                static_cast<uint32_t>(static_cast<uint16_t>(my_brank))
                | (static_cast<uint32_t>(static_cast<uint16_t>(kind)) << 16));
        ub_wr32(ub + payload_bytes + kMetaFlagsOff, 1U);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(dst, ub, 1, static_cast<uint32_t>(stride), 0, 0, 0);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wr32(bad_route + r * 4, 0);
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_RELAY_REDUCE)
// Fused per-peer epoch wait + relay_slot validation + token fp32 reduction + timeout error.
// Grid = T blocks (one token per block); relay_part is [T+1, H] fp32, row T is the uint64 status row.
#include <c_api/asc_simd.h>
namespace deep_ep_direct {
__simd_vf__ __forceinline__ void direct_relay_tile_vf(
        __ubuf__ bfloat16_t* rows, int cnt, __ubuf__ float* out) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t bfz;
    asc_duplicate_scalar(bfz, 0);
    vector_float a0, a1;
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(a0),
              reinterpret_cast<vector_bfloat16_t&>(a1), bfz, bfz);
    for (int i = 0; i < cnt; ++i) {
        vector_bfloat16_t v;
        asc_loadalign(v, rows + i * kTile);
        vector_float f0, f1;
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                  reinterpret_cast<vector_bfloat16_t&>(f1), bfz, v);
        asc_add(a0, a0, f0, m32);
        asc_add(a1, a1, f1, m32);
    }
    asc_storealign(out, a0, m32);
    asc_storealign(out + 64, a1, m32);
}
}  // namespace deep_ep_direct
extern "C" __global__ __vector__ void ub_tn_relay_reduce_kernel(
        __gm__ uint8_t* relay_slot, __gm__ uint8_t* twin_need,
        __gm__ uint8_t* recv_idx, __gm__ uint8_t* local_flags, __gm__ uint8_t* epoch_ptr,
        __gm__ uint8_t* relay_part, __gm__ uint8_t* relay_err,
        int64_t T, int64_t K, int64_t n, int64_t H, int64_t S,
        int64_t E, int64_t E_r, int64_t origin_board, int64_t max_spins) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    const int64_t t = static_cast<int64_t>(AscendC::GetBlockIdx());
    if (t >= T)
        return;
    __ubuf__ __align__(64) bfloat16_t ub_rows[kMaxK * kTile];
    __ubuf__ __align__(64) float ub_out[kTile];
    const int64_t stride = H * 2 + kMetaBytes;
    const int64_t hb = H * 2;
    const uint64_t expected = rd_u64(epoch_ptr);
    bool err = false;
    for (int64_t src = 0; src < S; ++src) {
        __gm__ uint8_t* flag = local_flags + src * 64;
        int64_t spins = 0;
        while (rd_u64(flag) < expected && spins < max_spins)
            ++spins;
        if (rd_u64(flag) < expected) {
            err = true;
            break;
        }
    }
    int64_t cnt = 0;
    int64_t rids[kMaxK];
    if (!err) {
        for (int64_t k = 0; k < K; ++k) {
            const int64_t rid = t * K + k;
            if (rid >= n) {
                err = true;
                break;
            }
            // Independent coverage source: origin's raw top-k index for this rid (received in the twin
            // compact packet). A route is relay-needed iff it is valid and its expert lives off the
            // origin board. This catches cleared twin_need bits (missing contribution) and stale bits.
            const int64_t v = rd64(recv_idx + rid * 8);
            const bool vvalid = (v >= 0) && (v < E);
            const int64_t safe = vvalid ? v : 0;
            const int64_t dest_board = (safe / E_r) / S;
            const bool exp_remote = vvalid && (dest_board != origin_board);
            const bool need = rd8(twin_need + rid) != 0U;
            if (exp_remote != need) {
                err = true;
                break;
            }
            __gm__ uint8_t* slot = relay_slot + rid * stride;
            const uint64_t seq = rd_u64(slot + hb + kMetaSeqOff);
            const uint32_t srid = rd_u32(slot + hb + kMetaRidOff);
            const uint32_t srckind = rd_u32(slot + hb + kMetaSrcOff);
            const uint32_t sflags = rd_u32(slot + hb + kMetaFlagsOff);
            const uint32_t skind = srckind >> 16;
            const bool current_kind2 = (seq == expected) && (srid == static_cast<uint32_t>(rid))
                && (skind == 2U) && ((sflags & 1U) != 0U);
            if (need) {
                if (!current_kind2) {
                    err = true;
                    break;
                }
                if (cnt >= kMaxK) {
                    err = true;
                    break;
                }
                rids[cnt++] = rid;
            } else if (current_kind2) {
                // Unexpected current-epoch relay contribution for a non-remote/invalid route.
                err = true;
                break;
            }
        }
    }
    __gm__ uint8_t* status_row = relay_part + T * H * 4;
    if (err) {
        for (int64_t tile = 0; tile < H / kTile; ++tile) {
            for (int i = 0; i < kTile; ++i)
                ub_out[i] = 0.0f;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(relay_part + (t * H + tile * kTile) * 4,
                                 reinterpret_cast<__ubuf__ uint8_t*>(ub_out), 1,
                                 static_cast<uint32_t>(kTile * 4), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        }
        wr64(status_row + t * 8, 0);
        wr32(relay_err + t * 4, 1);
    } else {
        for (int64_t tile = 0; tile < H / kTile; ++tile) {
            const int64_t col_off = tile * kTile * 2;
            for (int64_t i = 0; i < cnt; ++i) {
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(ub_rows + i * kTile),
                    relay_slot + rids[i] * stride + col_off, 1,
                    static_cast<uint32_t>(kTile * 2), 0, 0, true, 0, 0, 0);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            direct_relay_tile_vf(ub_rows, static_cast<int>(cnt), ub_out);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(relay_part + (t * H + tile * kTile) * 4,
                                 reinterpret_cast<__ubuf__ uint8_t*>(ub_out), 1,
                                 static_cast<uint32_t>(kTile * 4), 0, 0, 0);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        }
        wr64(status_row + t * 8, static_cast<int64_t>(expected));
        wr32(relay_err + t * 4, 0);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_TN_COMB_FINAL_DIRECT)
// Direct final (T=1 and T>1 parameterized): per (token, 128-bf16 tile) block.
// local_slot rows are validated (seq/rid/kind/valid) and fp32-summed in k ascending order;
// remote_part[t] fp32 is added after status[t]==expected; bias added; single RNE write to y_out.
#include <c_api/asc_simd.h>
namespace deep_ep_direct {
__simd_vf__ __forceinline__ void direct_final_tile_vf(
        __ubuf__ bfloat16_t* rows, int cnt,
        __ubuf__ float* remote, int has_remote,
        __ubuf__ bfloat16_t* bias, int has_bias,
        int error, __ubuf__ bfloat16_t* out) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t bfz;
    asc_duplicate_scalar(bfz, 0);
    vector_float a0, a1;
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(a0),
              reinterpret_cast<vector_bfloat16_t&>(a1), bfz, bfz);
    if (!error) {
        for (int i = 0; i < cnt; ++i) {
            vector_bfloat16_t v;
            asc_loadalign(v, rows + i * kTile);
            vector_float f0, f1;
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), bfz, v);
            asc_add(a0, a0, f0, m32);
            asc_add(a1, a1, f1, m32);
        }
        if (has_remote) {
            vector_float r0, r1;
            asc_loadalign(r0, remote);
            asc_loadalign(r1, remote + 64);
            asc_add(a0, a0, r0, m32);
            asc_add(a1, a1, r1, m32);
        }
        if (has_bias) {
            vector_bfloat16_t vb;
            asc_loadalign(vb, bias);
            vector_float f0, f1;
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), bfz, vb);
            asc_add(a0, a0, f0, m32);
            asc_add(a1, a1, f1, m32);
        }
    }
    vector_bfloat16_t b0, b1;
    asc_float2bfloat16_rn(b0, a0, m32);
    asc_float2bfloat16_rn(b1, a1, m32);
    asc_deintlv(b0, b1, b0, b1);
    asc_storealign(out, b0, m16);
}
}  // namespace deep_ep_direct
extern "C" __global__ __vector__ void ub_tn_combine_final_direct_kernel(
        __gm__ uint8_t* local_slot, __gm__ uint8_t* route_kind, __gm__ uint8_t* remote_part,
        __gm__ uint8_t* bias, __gm__ uint8_t* y_out, __gm__ uint8_t* epoch_ptr,
        __gm__ uint8_t* token_err, int64_t T, int64_t K, int64_t n, int64_t H,
        int64_t bias_mode) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    const int64_t ntiles = H / kTile;
    const int64_t task = static_cast<int64_t>(AscendC::GetBlockIdx());
    if (task >= T * ntiles)
        return;
    const int64_t t = task / ntiles;
    const int64_t tile = task - t * ntiles;
    const int64_t stride = H * 2 + kMetaBytes;
    const int64_t hb = H * 2;
    const uint64_t expected = rd_u64(epoch_ptr);
    __ubuf__ __align__(64) bfloat16_t ub_rows[kMaxK * kTile];
    __ubuf__ __align__(64) float ub_remote[kTile];
    __ubuf__ __align__(64) bfloat16_t ub_bias[kTile];
    __ubuf__ __align__(64) bfloat16_t ub_out[kTile];
    bool err = false;
    bool has_remote = false;
    int cnt = 0;
    int64_t local_rids[kMaxK];
    for (int64_t k = 0; k < K; ++k) {
        const int64_t rid = t * K + k;
        if (rid >= n) {
            err = true;
            break;
        }
        const uint8_t rk = rd8(route_kind + rid);
        if (rk == 0U)
            continue;
        if (rk == 1U) {
            __gm__ uint8_t* slot = local_slot + rid * stride;
            const uint64_t seq = rd_u64(slot + hb + kMetaSeqOff);
            const uint32_t srid = rd_u32(slot + hb + kMetaRidOff);
            const uint32_t srckind = rd_u32(slot + hb + kMetaSrcOff);
            const uint32_t sflags = rd_u32(slot + hb + kMetaFlagsOff);
            const uint32_t skind = srckind >> 16;
            if (seq != expected || srid != static_cast<uint32_t>(rid) || skind != 1U
                || (sflags & 1U) == 0U)
                err = true;
            if (cnt < kMaxK)
                local_rids[cnt++] = rid;
            else
                err = true;
        } else if (rk == 2U) {
            has_remote = true;
        } else {
            err = true;
        }
    }
    if (has_remote) {
        const uint64_t status = rd_u64(remote_part + T * H * 4 + t * 8);
        if (status != expected)
            err = true;
    }
    if (err) {
        cnt = 0;
        has_remote = false;
    }
    const int64_t col_off_bf = tile * kTile * 2;
    for (int i = 0; i < cnt; ++i) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(ub_rows + i * kTile),
            local_slot + local_rids[i] * stride + col_off_bf, 1,
            static_cast<uint32_t>(kTile * 2), 0, 0, true, 0, 0, 0);
    }
    if (has_remote) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(ub_remote),
            remote_part + t * H * 4 + tile * kTile * 4, 1,
            static_cast<uint32_t>(kTile * 4), 0, 0, true, 0, 0, 0);
    }
    if (bias_mode != 0) {
        const int64_t brow = (bias_mode == 2) ? t : 0;
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(ub_bias),
            bias + brow * H * 2 + col_off_bf, 1,
            static_cast<uint32_t>(kTile * 2), 0, 0, true, 0, 0, 0);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    direct_final_tile_vf(ub_rows, cnt, ub_remote, has_remote ? 1 : 0,
                         ub_bias, (bias_mode != 0) ? 1 : 0, err ? 1 : 0, ub_out);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(y_out + t * H * 2 + col_off_bf,
                         reinterpret_cast<__ubuf__ uint8_t*>(ub_out), 1,
                         static_cast<uint32_t>(kTile * 2), 0, 0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    if (tile == 0)
        wr32(token_err + t * 4, err ? 1 : 0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif

#if defined(UB_IMPL_DIRECT_ERROR_SCAN)
// Single-block monotonic error aggregation into bad_combine (int64 device scalar).
// Consumes token_err[T], relay_err[T] and int32 bad_route[m_recv] written by combine_direct.
extern "C" __global__ __vector__ void ub_direct_error_scan_kernel(
        __gm__ uint8_t* token_err, __gm__ uint8_t* relay_err,
        int64_t T, __gm__ uint8_t* bad_combine,
        __gm__ uint8_t* bad_route, int64_t m_recv) {
    using namespace deep_ep_direct;
    AscendC::InitSocState();
    if (AscendC::GetBlockIdx() != 0)
        return;
    int64_t add = 0;
    for (int64_t t = 0; t < T; ++t) {
        if (rd32(token_err + t * 4) != 0)
            ++add;
        if (rd32(relay_err + t * 4) != 0)
            ++add;
    }
    for (int64_t r = 0; r < m_recv; ++r) {
        if (rd32(bad_route + r * 4) != 0)
            ++add;
    }
    if (add > 0) {
        const int64_t old = rd64(bad_combine);
        wr64(bad_combine, old + add);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif
