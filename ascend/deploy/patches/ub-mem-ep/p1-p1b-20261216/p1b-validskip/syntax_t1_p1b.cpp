
#include <cstdint>
#define __ubuf__
#define __gm__
#define __global__
#define __vector__
#define __align__(x) alignas(x)
#define PIPE_MTE2 0
#define PIPE_MTE3 1
#define PIPE_S 3
#define EVENT_ID0 0
template<typename... A> inline void asc_copy_gm2ub_align(A...) {}
template<typename... A> inline void asc_copy_ub2gm_align(A...) {}
template<typename... A> inline void asc_sync_notify(A...) {}
template<typename... A> inline void asc_sync_wait(A...) {}
namespace AscendC { inline void InitSocState(){} inline int64_t GetBlockNum(){return 56;} inline int64_t GetBlockIdx(){return 0;} template<typename T> inline T ReadGmBypassDCache(T* p){return T{};} struct MemDsbT{enum{DDR=0};}; template<int T> inline void DataSyncBarrier(){} }
namespace deep_ep_t1 { constexpr int64_t kCopyChunk=32768; inline int64_t rd64(__gm__ uint8_t* p){return 0;} inline int32_t rd32(__gm__ uint8_t* p){return 0;} inline void wr32(__gm__ uint8_t* p,int32_t v){} inline void wr_u32(__gm__ uint8_t* p,uint32_t v){} }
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

