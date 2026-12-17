
#include <cstdint>
#include <cstddef>
#define __ubuf__
#define __gm__
#define __simt_vf__
#define __aicore__
#define __global__
#define __vector__
#define __launch_bounds__(x)
#define __forceinline__ inline
#define __align__(x) alignas(x)
#define PIPE_MTE2 0
#define PIPE_MTE3 1
#define PIPE_V 2
#define PIPE_S 3
#define EVENT_ID0 0
struct { int x; } threadIdx{0};
inline void asc_syncthreads() {}
inline void asc_threadfence_block() {}
inline void asc_threadfence() {}
inline void asc_stcg(int32_t* p, int32_t v) { *p = v; }
inline int32_t asc_ldcg(int32_t* p) { return *p; }
inline void asc_atomic_add(int32_t* p, int32_t v) { *p += v; }
template<typename... A> inline void asc_copy_gm2ub_align(A...) {}
template<typename... A> inline void asc_copy_ub2gm_align(A...) {}
template<typename... A> inline void asc_sync_notify(A...) {}
template<typename... A> inline void asc_sync_wait(A...) {}
namespace AscendC {
inline void InitSocState() {}
inline int64_t GetBlockIdx() { return 0; }
inline int64_t GetBlockNum() { return 56; }
template<typename T> inline T ReadGmBypassDCache(T* p) { return T{}; }
struct MemDsbT { enum { DDR = 0 }; };
template<int T> inline void DataSyncBarrier() {}
}
namespace deep_ep_tn {
constexpr int64_t kCopyChunk = 32768;
__aicore__ __forceinline__ int32_t rd32(__gm__ uint8_t* p) { return 0; }
__aicore__ __forceinline__ void wr32(__gm__ uint8_t* p, int32_t v) {}
__aicore__ __forceinline__ void wr_u32(__gm__ uint8_t* p, uint32_t v) {}
__aicore__ __forceinline__ void wr64(__gm__ uint8_t* p, int64_t v) {}
__aicore__ __forceinline__ void wr8(__gm__ uint8_t* p, uint8_t v) {}
__aicore__ __forceinline__ __gm__ uint8_t* slot_ptr(__gm__ uint8_t* row, int64_t H) { return row; }
}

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

