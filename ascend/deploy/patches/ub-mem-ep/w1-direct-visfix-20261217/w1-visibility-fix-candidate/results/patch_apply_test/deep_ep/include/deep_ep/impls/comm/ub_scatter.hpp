#pragma once

// ub950 (2026-12-09): UB_MEM remote row scatter.
//
// Moves whole rows into the symmetric UB_MEM buffers of same-board peers using the remote virtual addresses
// returned by HcclChannelGetRemoteMems() (peer_ptrs[dst_rank]). No HCOMM jetty is involved: every row is a
// plain 64-bit store stream into `peer_ptrs[dst_rank[i]] + dst_off_bytes[i]`, which is the block-wide UB_MEM
// window that HCCL maps for the 4 cards of one board.
//
//   src_rows    : [num_rows, row_bytes] local source rows (any device memory readable by AIV)
//   dst_rank    : [num_rows] int64, destination rank inside the board [0, num_peers_total)
//   dst_off     : [num_rows] int64, byte offset inside the destination's symmetric buffer (8-byte aligned)
//   peer_ptrs   : [num_peers_total] uint64, local VA of every board rank's symmetric buffer (self included)
//   num_rows    : number of rows to move
//   row_bytes   : bytes per row (multiple of 8)
//
// Rows are striped over blocks (AscendC::GetBlockIdx()); all blocks run concurrently.

#include <kernel_operator.h>

// NOTE: DeepJIT requires exactly one __global__ kernel per compiled unit; each launcher defines one of
// UB_IMPL_SCATTER / UB_IMPL_SIGNAL / UB_IMPL_WAIT before including this header.

#if defined(UB_IMPL_SCATTER)
extern "C" __global__ __vector__ void ub_scatter_probe_kernel(
        __gm__ const uint8_t* src_rows, __gm__ const int64_t* dst_rank, __gm__ const int64_t* dst_off,
        __gm__ const uint64_t* peer_ptrs, int64_t num_rows, int64_t row_bytes) {
    const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t num_blocks = static_cast<int64_t>(AscendC::GetBlockNum());
    const int64_t num_words = row_bytes >> 3;
    for (int64_t i = block_idx; i < num_rows; i += num_blocks) {
        __gm__ const uint64_t* src = reinterpret_cast<__gm__ const uint64_t*>(src_rows + i * row_bytes);
        __gm__ uint64_t* dst = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs[dst_rank[i]] + dst_off[i]);
        for (int64_t k = 0; k < num_words; ++ k)
            dst[k] = src[k];
    }
}

// Completion signals. UB_MEM remote writes are posted: a kernel retiring on the sender does not mean the rows
// have reached the destination's HBM yet. Mirroring DeepEP v1.1's remote-store convention, the sender launches
// `ub_signal_kernel` right after the scatter kernel on the same stream (one uint64 "epoch" per destination at
// peer_ptr[dst] + flags_base_bytes + my_rank * 64) and every board rank then runs `ub_wait_kernel`, which spins
// on its LOCAL flag slots until every source rank's epoch has arrived. A source's flag is issued only after all
// payload stores of that rank retired, so observing it implies the payload has landed.

#elif defined(UB_IMPL_SIGNAL)
extern "C" __global__ __vector__ void ub_signal_kernel(
        __gm__ const uint64_t* peer_ptrs, int64_t flags_base_bytes, int64_t my_rank, int64_t num_ranks, int64_t epoch) {
    if (AscendC::GetBlockIdx() != 0)
        return;
    for (int64_t dst = 0; dst < num_ranks; ++ dst) {
        // flags must bypass DCache (same rule as DeepEP v1.1's barrier signals)
        __gm__ uint64_t* flag = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs[dst] + flags_base_bytes + my_rank * 64);
        AscendC::WriteGmByPassDCache(flag, static_cast<uint64_t>(epoch));
    }
}

#elif defined(UB_IMPL_WAIT)
extern "C" __global__ __vector__ void ub_wait_kernel(
        __gm__ uint8_t* local_flags, int64_t num_ranks, int64_t epoch, int64_t max_spins) {
    if (AscendC::GetBlockIdx() != 0)
        return;
    for (int64_t src = 0; src < num_ranks; ++ src) {
        // poll with DCache bypass: remote stores never invalidate this core's data cache.
        // Monotonic compare (>=): a faster peer may already have signalled epoch+1 before this core observes epoch.
        __gm__ uint64_t* flag = reinterpret_cast<__gm__ uint64_t*>(local_flags + src * 64);
        int64_t spins = 0;
        while (AscendC::ReadGmByPassDCache(flag) < static_cast<uint64_t>(epoch) and spins < max_spins)
            ++ spins;
    }
}

// Graph-capture-safe variant: the epoch lives in device memory (a persistent int64 counter). The signal kernel
// increments it and broadcasts the new value; the wait kernel polls until every source's flag is >= that value.
// A Python-side integer epoch cannot be used in a captured NPU graph because its kernel arguments are frozen at
// capture time (the flag would stay at the same value across replays and the wait would pass immediately).
#elif defined(UB_IMPL_SIGNAL_AUTO)
// GRAPH_REPLAY_FIX: flags are published before the epoch commit and both stores are fenced with
// DataSyncBarrier<DDR>.  A captured/replayed relay_reduce must never observe an advanced epoch_ptr
// while the matching flags are still invisible (that false-timeout produced relay_err=T/status=0).
extern "C" __global__ __vector__ void ub_signal_auto_kernel(
        __gm__ const uint64_t* peer_ptrs, int64_t flags_base_bytes, int64_t my_rank, int64_t num_ranks,
        __gm__ uint64_t* epoch_ptr) {
    if (AscendC::GetBlockIdx() != 0)
        return;
    const uint64_t epoch = AscendC::ReadGmByPassDCache(epoch_ptr) + 1;
    for (int64_t dst = 0; dst < num_ranks; ++ dst) {
        __gm__ uint64_t* flag = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs[dst] + flags_base_bytes + my_rank * 64);
        AscendC::WriteGmByPassDCache(flag, epoch);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmByPassDCache(epoch_ptr, epoch);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

#elif defined(UB_IMPL_WAIT_AUTO)
extern "C" __global__ __vector__ void ub_wait_auto_kernel(
        __gm__ uint8_t* local_flags, int64_t num_ranks, __gm__ uint64_t* epoch_ptr, int64_t max_spins) {
    if (AscendC::GetBlockIdx() != 0)
        return;
    const uint64_t epoch = AscendC::ReadGmByPassDCache(epoch_ptr);
    for (int64_t src = 0; src < num_ranks; ++ src) {
        __gm__ uint64_t* flag = reinterpret_cast<__gm__ uint64_t*>(local_flags + src * 64);
        int64_t spins = 0;
        while (AscendC::ReadGmByPassDCache(flag) < epoch and spins < max_spins)
            ++ spins;
    }
}
#endif
