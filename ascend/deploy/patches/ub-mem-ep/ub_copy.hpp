#pragma once

// ROI-2 opt (2026-12-10): keep 2x32 KiB UB staging, but interleave segment chunks across blocks so
// all board destinations are driven concurrently (original kernel exhausted segments one by one;
// M0I R=12288: 2.175 ms / 60.7 GB/s -> 1.050 ms / 125.8 GB/s, exact=True).

// ub950 (2026-12-09): fast multi-segment row copy for the UB_MEM EP data plane.
//
// Replaces the scalar uint64 per-row scatter loop (measured ~2.2 GB/s on 950PR) with either
//  * MTE2/MTE3 DMA through a double-buffered UB staging area (two 32 KiB slots), or
//  * a SIMT worker (512 coalesced threads per vector core) using 64-bit global loads/stores.
//
// Segments: every segment is a contiguous slice of rows at `src_rows + seg_src_row[s] * row_bytes` written
// contiguously to `peer_ptrs[seg_dst_rank[s]] + seg_dst_row[s] * row_bytes`. Row bytes must be a multiple of 8
// (ours are multiples of 512). `peer_ptrs` holds the local VA of every board rank's registered buffer, including
// self (the HcclChannelGetRemoteMems layout).
//
// DeepJIT requires exactly one __global__ kernel per compiled unit; each launcher defines
// UB_IMPL_COPY_MTE or UB_IMPL_COPY_SIMT before including this header.

#include <kernel_operator.h>
#if defined(UB_IMPL_COPY_MTE)
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>
#endif

#if defined(UB_IMPL_COPY_MTE)
static constexpr int64_t kUbCopyChunkBytes = 32 * 1024;
static constexpr int64_t kUbCopyMaxSegs = 8;

extern "C" __global__ __vector__ void ub_copy_segments_kernel(
        __gm__ uint8_t* src_rows, __gm__ int64_t* seg_src_row,
        __gm__ int64_t* seg_dst_rank, __gm__ int64_t* seg_dst_row,
        __gm__ int64_t* seg_rows, __gm__ uint64_t* peer_ptrs,
        int64_t num_segs, int64_t row_bytes) {
    AscendC::InitSocState();
    __ubuf__ __align__(32) uint8_t ub[2][kUbCopyChunkBytes];
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    if (num_segs > kUbCopyMaxSegs)
        num_segs = kUbCopyMaxSegs;

    int64_t seg_bytes[kUbCopyMaxSegs];
    int64_t seg_nchunks[kUbCopyMaxSegs];
    __gm__ uint8_t* seg_src[kUbCopyMaxSegs];
    __gm__ uint8_t* seg_dst[kUbCopyMaxSegs];
    int64_t max_nchunks = 0;
    for (int64_t s = 0; s < num_segs; ++ s) {
        const int64_t rows_s = static_cast<int64_t>(AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(seg_rows + s)));
        const int64_t bytes = rows_s * row_bytes;
        seg_bytes[s] = bytes;
        seg_nchunks[s] = bytes > 0 ? (bytes + kUbCopyChunkBytes - 1) / kUbCopyChunkBytes : 0;
        if (seg_nchunks[s] > max_nchunks)
            max_nchunks = seg_nchunks[s];
        if (bytes <= 0) {
            seg_src[s] = nullptr;
            seg_dst[s] = nullptr;
            continue;
        }
        const int64_t src_row_s = static_cast<int64_t>(AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(seg_src_row + s)));
        const int64_t dst_rank_s = static_cast<int64_t>(AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(seg_dst_rank + s)));
        const int64_t dst_row_s = static_cast<int64_t>(AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(seg_dst_row + s)));
        const uint64_t dst_ptr = AscendC::ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(peer_ptrs + dst_rank_s));
        seg_src[s] = src_rows + src_row_s * row_bytes;
        seg_dst[s] = reinterpret_cast<__gm__ uint8_t*>(dst_ptr + static_cast<uint64_t>(dst_row_s * row_bytes));
    }

    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

    int64_t chunk_serial = 0;
    int slot = 0;
    // Round-robin over segments per chunk index: consecutive serials hit different peer ranks.
    for (int64_t c = 0; c < max_nchunks; ++ c) {
        for (int64_t s = 0; s < num_segs; ++ s) {
            if (c >= seg_nchunks[s])
                continue;
            if (chunk_serial % num_blocks == block_idx) {
                const int64_t off = c * kUbCopyChunkBytes;
                const int64_t remain = seg_bytes[s] - off;
                const uint32_t nb = static_cast<uint32_t>(
                    remain >= kUbCopyChunkBytes ? kUbCopyChunkBytes : remain);
                const event_t ev = slot == 0 ? EVENT_ID0 : EVENT_ID1;
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
                asc_copy_gm2ub_align(ub[slot], seg_src[s] + off,
                                     /* n_burst= */ 1, /* len_burst= */ nb,
                                     /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                                     /* enable_constant_pad= */ true, /* l2_cache_mode= */ 0,
                                     /* src_gap= */ 0, /* dst_gap= */ 0);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
                asc_copy_ub2gm_align(seg_dst[s] + off, ub[slot],
                                     /* n_burst= */ 1, /* len_burst= */ nb,
                                     /* l2_cache_mode= */ 0,
                                     /* dst_gap= */ 0, /* src_gap= */ 0);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
                slot ^= 1;
            }
            ++ chunk_serial;
        }
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

#elif defined(UB_IMPL_COPY_SIMT)
#include <c_api/sync/sync.h>
#include <simt_api/asc_simt.h>

static constexpr int kUbCopySimtThreads = 512;

__simt_vf__ __aicore__ __launch_bounds__(kUbCopySimtThreads) void simt_copy_worker(
        __gm__ uint8_t* src_rows, __gm__ const int64_t* seg_src_row,
        __gm__ const int64_t* seg_dst_rank, __gm__ const int64_t* seg_dst_row,
        __gm__ const int64_t* seg_rows, __gm__ const uint64_t* peer_ptrs,
        int64_t num_segs, int64_t row_bytes, int64_t block_idx, int64_t num_blocks) {
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t gid = block_idx * kUbCopySimtThreads + tid;
    const int64_t total_threads = num_blocks * kUbCopySimtThreads;
    for (int64_t s = 0; s < num_segs; ++ s) {
        const int64_t bytes = seg_rows[s] * row_bytes;
        if (bytes <= 0)
            continue;
        const int64_t words = bytes >> 3;
        __gm__ uint64_t* src = reinterpret_cast<__gm__ uint64_t*>(
            src_rows + seg_src_row[s] * row_bytes);
        __gm__ uint64_t* dst = reinterpret_cast<__gm__ uint64_t*>(
            peer_ptrs[seg_dst_rank[s]] + static_cast<uint64_t>(seg_dst_row[s] * row_bytes));
        for (int64_t w = gid; w < words; w += total_threads)
            asc_stcg(dst + w, asc_ldcg(src + w));
    }
}

extern "C" __global__ __vector__ void ub_copy_simt_kernel(
        __gm__ uint8_t* src_rows, __gm__ const int64_t* seg_src_row,
        __gm__ const int64_t* seg_dst_rank, __gm__ const int64_t* seg_dst_row,
        __gm__ const int64_t* seg_rows, __gm__ const uint64_t* peer_ptrs,
        int64_t num_segs, int64_t row_bytes) {
    AscendC::InitSocState();
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    asc_vf_call<simt_copy_worker>(dim3(kUbCopySimtThreads, 1, 1),
        src_rows, seg_src_row, seg_dst_rank, seg_dst_row, seg_rows, peer_ptrs,
        num_segs, row_bytes, block_idx, num_blocks);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
}
#endif
