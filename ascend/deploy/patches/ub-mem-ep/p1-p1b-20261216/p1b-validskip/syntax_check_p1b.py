#!/usr/bin/env python3
import subprocess, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
hdr = (here / 'ub_ep_tn.p1b.hpp').read_text()
start = hdr.index('#if defined(UB_IMPL_TN_DISP_PREP)')
end = hdr.index('#if defined(UB_IMPL_TN_DISP_META)')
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
'''
out = here / 'syntax_p1b.cpp'
out.write_text(preamble + '\n' + block + '\n')
r = subprocess.run(['g++','-std=c++17','-fsyntax-only',str(out)], capture_output=True, text=True)
(here / 'syntax_p1b.out').write_text('rc=%d\nstdout:\n%s\nstderr:\n%s\n' % (r.returncode, r.stdout, r.stderr))
print('SYNTAX_RC', r.returncode)
if r.returncode != 0: print(r.stderr[:2000])
sys.exit(r.returncode)
