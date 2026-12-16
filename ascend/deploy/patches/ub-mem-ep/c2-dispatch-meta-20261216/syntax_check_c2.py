#!/usr/bin/env python3
# Syntax check C2 header block with mock Ascend primitives (g++ -std=c++17 -fsyntax-only).
import subprocess, pathlib, re, sys
here = pathlib.Path(__file__).resolve().parent
hdr = (here / 'ub_ep_tn.c2.hpp').read_text()
start = hdr.index('#if defined(UB_IMPL_TN_DISP_META)')
end = hdr.index('#if defined(UB_IMPL_TN_RECV_META)')
block = hdr[start:end]
block = '\n'.join(line for line in block.splitlines() if not line.startswith('#if defined') and line.strip() != '#endif')
preamble = r'''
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
struct dim3 { dim3(int, int, int) {} };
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
template<auto F, typename... A> inline void asc_vf_call(dim3, A...) {}
namespace AscendC {
inline void InitSocState() {}
inline int64_t GetBlockIdx() { return 0; }
struct MemDsbT { enum { DDR = 0 }; };
template<int T> inline void DataSyncBarrier() {}
}
namespace deep_ep_tn {
constexpr int64_t kMaxT = 64; constexpr int64_t kMaxN = 192; constexpr int64_t kMax2N = 384;
constexpr int64_t kMaxRecv = 720; constexpr int64_t kMaxE = 128; constexpr int64_t kMaxS = 8;
constexpr int64_t kCopyChunk = 32768;
constexpr int64_t kTnRecvStaticUbBudget = 128 * 1024;
__aicore__ __forceinline__ int32_t rd32(__gm__ uint8_t* p) { return 0; }
__aicore__ __forceinline__ void wr32(__gm__ uint8_t* p, int32_t v) {}
__aicore__ __forceinline__ void wr_u32(__gm__ uint8_t* p, uint32_t v) {}
__aicore__ __forceinline__ void wr64(__gm__ uint8_t* p, int64_t v) {}
__aicore__ __forceinline__ int64_t rd64(__gm__ uint8_t* p) { return 0; }
__aicore__ __forceinline__ void wr8(__gm__ uint8_t* p, uint8_t v) {}
__aicore__ __forceinline__ __gm__ uint8_t* slot_ptr(__gm__ uint8_t* row, int64_t H) { return row; }
__aicore__ __forceinline__ int64_t align32_i64(int64_t v) { return (v + 31) & ~static_cast<int64_t>(31); }
}
'''
out = here / 'syntax_c2.cpp'
out.write_text(preamble + '\n' + block + '\n')
r = subprocess.run(['g++','-std=c++17','-fsyntax-only',str(out)], capture_output=True, text=True)
(here / 'syntax_c2.out').write_text('rc=%d\nstdout:\n%s\nstderr:\n%s\n' % (r.returncode, r.stdout, r.stderr))
print('SYNTAX_RC', r.returncode)
if r.returncode != 0: print(r.stderr[:2000])
sys.exit(r.returncode)