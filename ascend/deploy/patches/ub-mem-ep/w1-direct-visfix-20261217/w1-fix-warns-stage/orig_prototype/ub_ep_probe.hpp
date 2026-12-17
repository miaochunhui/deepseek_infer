#pragma once

// ub950 (2026-12-09): host-side support for the self-built UB_MEM EP data plane.
//
//  * ub_ep_acquire : registers a symmetric device buffer on a board-local HCCL communicator, acquires one UB_MEM
//                    channel per board peer (HcclChannelAcquire, AIV engine) and returns every rank's registered
//                    buffer address (the local VA for this rank, the remote UB_MEM window VA for the peers).
//  * ub_scatter_probe : launches the JIT Ascend C row-scatter kernel that writes rows straight into those
//                    remote VAs (see deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp).
//
// Both entry points take raw device pointers as int64 so the Python side can drive them with torch NPU tensors
// (data_ptr()) while the transport is being validated and integrated.
//
// NOTE on the ABI: we deliberately do NOT include the CANN <hccl/hccl_comm.h> / <hccl/hccl_rank_graph.h> headers
// here. torch_npu's bundled legacy HCCL headers (pulled in through NPUStream.h -> HcclInterface.h) conflict with
// them in the same translation unit. The POD layouts below replicate the CANN 9.2.1 ABI, verified on this box by
// compiling a probe against the real headers (ascend/deploy/patches/ub-jetty-none/hccl_desc_layout.cpp):
//   EndpointDesc 160 B (int32 protocol; 40 B CommAddr; 64 B EndpointLoc; 52 B reserved), CommLink 464 B
//   (16 B header; src EndpointDesc; dst EndpointDesc; 128 B linkAttr with int32 linkProtocol at offset 0),
//   HcclChannelDesc 496 B (16 B header; remoteRank@16; channelProtocol@20; localEndpoint@24; remoteEndpoint@184;
//   notifyNum@344; memHandles@352; memHandleNum@360; 128 B union@364), CommMem 24 B (type@0; addr@8; size@16).

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "runtime/jit.hpp"

extern "C" {
int HcclCommGetHandleWithName(const char* commName, void** comm);
int HcclCommMemReg(void* comm, const char* memTag, const void* mem, void** memHandle);
int HcclRankGraphGetLayers(void* comm, uint32_t** netLayers, uint32_t* layerNum);
int HcclRankGraphGetLinks(void* comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, void** links, uint32_t* linkNum);
int HcclChannelAcquire(void* comm, int engine, const void* channelDescs, uint32_t channelNum, uint64_t* channels);
int HcclChannelGetRemoteMems(void* comm, uint64_t channel, uint32_t* memNum, void** remoteMems, char*** memTags);
}

namespace deep_ep::ub_ep_host {

static constexpr int kProtoUbMem = 6;
static constexpr int kEngineAiv = 4;
static constexpr size_t kEndpointBytes = 160;
static constexpr size_t kLinkBytes = 464;
static constexpr size_t kLinkDstOffset = 176;
static constexpr size_t kLinkAttrOffset = 336;
static constexpr size_t kDescBytes = 496;
static constexpr size_t kEndpointPayloadBytes = 108;   // protocol(4) + CommAddr(40) + EndpointLoc(64)

struct alignas(8) DescAbi {
    // 496-byte HcclChannelDesc image
    uint8_t raw[kDescBytes];
};
static_assert(sizeof(DescAbi) == kDescBytes);

struct alignas(8) UbCommMem {
    int32_t type;
    int32_t pad;
    void* addr;
    uint64_t size;
};
static_assert(sizeof(UbCommMem) == 24);

static inline void put_u32(uint8_t* dst, int64_t offset, uint32_t v) {
    std::memcpy(dst + offset, &v, 4);
}
static inline void put_u64(uint8_t* dst, int64_t offset, uint64_t v) {
    std::memcpy(dst + offset, &v, 8);
}

struct UbChannelSet {
    int num_ranks = 0;
    int rank_idx = 0;
    int64_t num_bytes = 0;
    int64_t mem_handle = 0;
    std::vector<uint64_t> channels;
    std::vector<int> channel_peers;
    std::vector<int64_t> peer_ptrs;
};

inline std::map<std::string, UbChannelSet>& channel_registry() {
    static std::map<std::string, UbChannelSet> channel_registry_instance;
    return channel_registry_instance;
}

// Picks the highest rank-graph layer on which every peer has a UB_MEM link; returns (layer, per-peer links in
// increasing peer order, self excluded) -> links[i] corresponds to peer (i < rank_idx ? i : i + 1).
static uint32_t pick_ubmem_layer(void* comm, int num_ranks, int rank_idx, std::vector<std::vector<uint8_t>>* picked_links) {
    uint32_t* layers = nullptr;
    uint32_t num_layers = 0;
    auto rc = HcclRankGraphGetLayers(comm, &layers, &num_layers);
    TORCH_CHECK(rc == 0 and num_layers > 0, "HcclRankGraphGetLayers failed rc=", rc, " num_layers=", num_layers);
    const std::vector<uint32_t> layer_list(layers, layers + num_layers);
    for (auto it = layer_list.rbegin(); it != layer_list.rend(); ++ it) {
        std::vector<std::vector<uint8_t>> chosen;
        bool all = true;
        for (int peer = 0; peer < num_ranks and all; ++ peer) {
            if (peer == rank_idx)
                continue;
            void* links = nullptr;
            uint32_t num_links = 0;
            rc = HcclRankGraphGetLinks(comm, *it, static_cast<uint32_t>(rank_idx), static_cast<uint32_t>(peer), &links, &num_links);
            if (rc != 0 or links == nullptr) { all = false; break; }
            const auto* bytes = static_cast<const uint8_t*>(links);
            bool found = false;
            for (uint32_t i = 0; i < num_links and not found; ++ i) {
                int32_t proto = 0;
                std::memcpy(&proto, bytes + i * kLinkBytes + kLinkAttrOffset, 4);
                if (proto == kProtoUbMem) {
                    chosen.emplace_back(bytes + i * kLinkBytes, bytes + (i + 1) * kLinkBytes);
                    found = true;
                }
            }
            all = found;
        }
        if (all and static_cast<int>(chosen.size()) == num_ranks - 1) {
            *picked_links = std::move(chosen);
            return *it;
        }
    }
    TORCH_CHECK(false, "ub_ep_acquire: no rank-graph layer offers a UB_MEM link to every board peer");
}

static std::vector<int64_t> ub_ep_acquire(const std::string& comm_name, const int64_t& local_ptr, const int64_t& num_bytes,
                                          const int64_t& rank_idx_i64, const int64_t& num_ranks_i64,
                                          const std::string& tag, const bool& rebuild) {
    auto& registry = channel_registry();
    if (not rebuild) {
        const auto it = registry.find(tag);
        if (it != registry.end() and it->second.num_bytes == num_bytes and it->second.num_ranks == static_cast<int>(num_ranks_i64))
            return it->second.peer_ptrs;
    }
    const int rank_idx = static_cast<int>(rank_idx_i64);
    const int num_ranks = static_cast<int>(num_ranks_i64);
    TORCH_CHECK(num_ranks > 0 and rank_idx >= 0 and rank_idx < num_ranks, "bad rank/size ", rank_idx, "/", num_ranks);

    UbChannelSet entry;
    entry.num_ranks = num_ranks;
    entry.rank_idx = rank_idx;
    entry.num_bytes = num_bytes;
    entry.peer_ptrs.assign(num_ranks, 0);
    entry.peer_ptrs[rank_idx] = local_ptr;
    if (num_ranks == 1) {
        registry[tag] = entry;
        return entry.peer_ptrs;
    }

    void* comm = nullptr;
    auto rc = HcclCommGetHandleWithName(comm_name.c_str(), &comm);
    TORCH_CHECK(rc == 0 and comm != nullptr, "HcclCommGetHandleWithName(", comm_name, ") failed rc=", rc);

    UbCommMem mem{};
    mem.type = 0;   // COMM_MEM_TYPE_DEVICE
    mem.addr = reinterpret_cast<void*>(local_ptr);
    mem.size = static_cast<uint64_t>(num_bytes);
    void* mem_handle = nullptr;
    rc = HcclCommMemReg(comm, tag.c_str(), &mem, &mem_handle);
    TORCH_CHECK(rc == 0 and mem_handle != nullptr, "HcclCommMemReg(", tag, ") failed rc=", rc);
    entry.mem_handle = reinterpret_cast<int64_t>(mem_handle);

    std::vector<std::vector<uint8_t>> links;
    const auto layer = pick_ubmem_layer(comm, num_ranks, rank_idx, &links);

    std::vector<DescAbi> descs(links.size());
    for (size_t i = 0; i < links.size(); ++ i) {
        const int peer = static_cast<int>(i) < rank_idx ? static_cast<int>(i) : static_cast<int>(i) + 1;
        auto* d = descs[i].raw;
        // Mirror HcclChannelDescInit(): whole descriptor 0xFF, header + key fields reset, endpoints keep 0xFF in
        // their trailing 52-byte area, union raws stay 0xFF (ubMemAttr.pathMode = 0xFF -> default path).
        std::memset(d, 0xFF, kDescBytes);
        put_u32(d, 0, 1);                       // header.version = HCCL_CHANNEL_VERSION
        put_u32(d, 4, 0x0f0f0f0fU);             // header.magicWord
        put_u32(d, 8, static_cast<uint32_t>(kDescBytes));
        put_u32(d, 12, 0);                      // header.reserved
        put_u32(d, 16, static_cast<uint32_t>(peer));         // remoteRank
        put_u32(d, 20, static_cast<uint32_t>(kProtoUbMem));  // channelProtocol
        std::memcpy(d + 24, links[i].data() + 16, kEndpointPayloadBytes);        // localEndpoint from CommLink.srcEndpointDesc
        std::memcpy(d + 184, links[i].data() + kLinkDstOffset, kEndpointPayloadBytes);  // remoteEndpoint from dst
        put_u32(d, 344, 3);                     // notifyNum (same as HCCL); bytes 348..352 keep 0xFF like the legacy engine
        // memHandles is a pointer to an ARRAY of handles (HcclMemHandle*): store the address of `mem_handle`.
        put_u64(d, 352, reinterpret_cast<uint64_t>(&mem_handle));
        put_u32(d, 360, 1);                     // memHandleNum
        put_u32(d, 364, 0xFFFFFFFFU);           // ubMemAttr.pathMode = 0xFF (default)
        entry.channel_peers.push_back(peer);
    }
    entry.channels.assign(descs.size(), 0);
    if (std::getenv("UB_EP_DEBUG") != nullptr) {
        const auto* d0 = descs[0].raw;
        std::printf("[ub_ep_acquire] rank=%d comm=%s mem_handle=%p (&mem_handle=%p) desc[0] bytes[16..24]=%02x%02x%02x%02x %02x%02x%02x%02x bytes[344..368]=", rank_idx, comm_name.c_str(), mem_handle, static_cast<void*>(&mem_handle),
                    d0[16], d0[17], d0[18], d0[19], d0[20], d0[21], d0[22], d0[23]);
        for (int i = 344; i < 368; ++ i) std::printf("%02x", d0[i]);
        std::printf(" desc0_ptr=%p sizeof(DescAbi)=%zu\n", static_cast<const void*>(descs.data()), sizeof(DescAbi));
        std::fflush(stdout);
    }
    rc = HcclChannelAcquire(comm, kEngineAiv, descs.data(), static_cast<uint32_t>(descs.size()), entry.channels.data());
    TORCH_CHECK(rc == 0, "HcclChannelAcquire(UB_MEM x", descs.size(), " on rank-graph layer ", layer, ") failed rc=", rc);

    for (size_t i = 0; i < entry.channels.size(); ++ i) {
        uint32_t num_mems = 0;
        void* remote_mems = nullptr;
        char** mem_tags = nullptr;
        rc = HcclChannelGetRemoteMems(comm, entry.channels[i], &num_mems, &remote_mems, &mem_tags);
        TORCH_CHECK(rc == 0 and num_mems >= 1 and remote_mems != nullptr, "HcclChannelGetRemoteMems failed rc=", rc);
        const auto* mems = static_cast<const UbCommMem*>(remote_mems);
        int64_t addr = 0;
        for (uint32_t m = 0; m < num_mems; ++ m) {
            if (static_cast<int64_t>(mems[m].size) == num_bytes and mems[m].addr != nullptr)
                addr = reinterpret_cast<int64_t>(mems[m].addr);     // the registered user buffer
        }
        TORCH_CHECK(addr != 0, "HcclChannelGetRemoteMems: no remote segment of size ", num_bytes, " for peer ",
                    entry.channel_peers[i], " (num_mems=", num_mems, ")");
        entry.peer_ptrs[entry.channel_peers[i]] = addr;
    }
    const auto result = entry.peer_ptrs;
    registry[tag] = std::move(entry);
    return result;
}

static void ub_ep_release(const std::string& tag) {
    channel_registry().erase(tag);
}

// Symmetric-buffer allocation through aclrtMalloc (same allocator class the legacy DeepEP engine registers).
static int64_t ub_ep_alloc(const int64_t& num_bytes, const bool& zero) {
    void* ptr = nullptr;
    const auto rc = aclrtMalloc(&ptr, static_cast<size_t>(num_bytes), ACL_MEM_MALLOC_HUGE_FIRST);
    TORCH_CHECK(rc == 0 and ptr != nullptr, "aclrtMalloc(", num_bytes, ") failed rc=", rc);
    if (zero) {
        const auto mrc = aclrtMemset(ptr, static_cast<size_t>(num_bytes), 0, static_cast<size_t>(num_bytes));
        TORCH_CHECK(mrc == 0, "aclrtMemset failed rc=", mrc);
    }
    return reinterpret_cast<int64_t>(ptr);
}

static void ub_ep_free(const int64_t& ptr) {
    if (ptr != 0)
        aclrtFree(reinterpret_cast<void*>(ptr));
}

// Device-to-device copy (used to pull raw symmetric buffers into torch tensors for verification, or stage inputs).
static void ub_ep_d2d_copy(const int64_t& dst, const int64_t& src, const int64_t& num_bytes) {
    const auto rc = aclrtMemcpy(reinterpret_cast<void*>(dst), static_cast<size_t>(num_bytes),
                                reinterpret_cast<void*>(src), static_cast<size_t>(num_bytes), ACL_MEMCPY_DEVICE_TO_DEVICE);
    TORCH_CHECK(rc == 0, "aclrtMemcpy(D2D, ", num_bytes, ") failed rc=", rc);
}

// Stream-ordered D2D copy (no host synchronisation; captured by NPU graphs as a normal device memcpy node).
static void ub_ep_d2d_copy_async(const int64_t& dst, const int64_t& src, const int64_t& num_bytes) {
    if (num_bytes <= 0)
        return;
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto rc = aclrtMemcpyAsync(reinterpret_cast<void*>(dst), static_cast<size_t>(num_bytes),
                                     reinterpret_cast<void*>(src), static_cast<size_t>(num_bytes),
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, stream.stream());
    TORCH_CHECK(rc == 0, "aclrtMemcpyAsync(D2D, ", num_bytes, ") failed rc=", rc);
}

static void launch_ub_scatter_probe(const int64_t& src_rows, const int64_t& dst_rank, const int64_t& dst_off,
                                    const int64_t& peer_ptrs, const int64_t& num_rows, const int64_t& row_bytes,
                                    const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = jit->compile("ub_scatter_probe", std::format(R"(
#define UB_IMPL_SCATTER
#include <deep_ep/impls/comm/ub_scatter.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_scatter_probe_kernel);
}}
)"));
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(src_rows), reinterpret_cast<void*>(dst_rank), reinterpret_cast<void*>(dst_off),
                reinterpret_cast<void*>(peer_ptrs), num_rows, row_bytes);
}

static void launch_ub_signal(const int64_t& peer_ptrs, const int64_t& flags_base_bytes, const int64_t& my_rank,
                             const int64_t& num_ranks, const int64_t& epoch) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = jit->compile("ub_signal", std::format(R"(
#define UB_IMPL_SIGNAL
#include <deep_ep/impls/comm/ub_scatter.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_signal_kernel);
}}
)"));
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(peer_ptrs), flags_base_bytes, my_rank, num_ranks, epoch);
}

static void launch_ub_wait(const int64_t& local_flags, const int64_t& num_ranks, const int64_t& epoch, const int64_t& max_spins) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = jit->compile("ub_wait", std::format(R"(
#define UB_IMPL_WAIT
#include <deep_ep/impls/comm/ub_scatter.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_wait_kernel);
}}
)"));
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(local_flags), num_ranks, epoch, max_spins);
}

inline auto compile_ub_signal_auto() {
    return jit->compile("ub_signal_auto", std::format(R"(
#define UB_IMPL_SIGNAL_AUTO
#include <deep_ep/impls/comm/ub_scatter.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_signal_auto_kernel);
}}
)"));
}

inline auto compile_ub_wait_auto() {
    return jit->compile("ub_wait_auto", std::format(R"(
#define UB_IMPL_WAIT_AUTO
#include <deep_ep/impls/comm/ub_scatter.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_wait_auto_kernel);
}}
)"));
}

inline auto compile_ub_copy_segments() {
    return jit->compile("ub_copy_segments", std::format(R"(
#define UB_IMPL_COPY_MTE
#include <deep_ep/impls/comm/ub_copy.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_copy_segments_kernel);
}}
)"));
}

inline auto compile_ub_copy_simt() {
    return jit->compile("ub_copy_simt", std::format(R"(
#define UB_IMPL_COPY_SIMT
#include <deep_ep/impls/comm/ub_copy.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_copy_simt_kernel);
}}
)"));
}

// ---- n1opt (2026-12-10): fused static decode (T == 1) metadata kernels (ub_ep_t1.hpp) ----
inline auto compile_ub_t1_dispatch_prep() {
    return jit->compile("ub_t1_dispatch_prep", std::format(R"(
#define UB_IMPL_T1_DISP_PREP
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_dispatch_prep_kernel);
}}
)"));
}

inline auto compile_ub_t1_dispatch_meta() {
    return jit->compile("ub_t1_dispatch_meta", std::format(R"(
#define UB_IMPL_T1_DISP_META
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_dispatch_meta_kernel);
}}
)"));
}

inline auto compile_ub_t1_dispatch_copy() {
    return jit->compile("ub_t1_dispatch_copy", std::format(R"(
#define UB_IMPL_T1_DISP_COPY
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_dispatch_copy_kernel);
}}
)"));
}

inline auto compile_ub_t1_recv_meta() {
    return jit->compile("ub_t1_recv_meta", std::format(R"(
#define UB_IMPL_T1_RECV_META
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_recv_meta_kernel);
}}
)"));
}

inline auto compile_ub_t1_combine_pack() {
    return jit->compile("ub_t1_combine_pack", std::format(R"(
#define UB_IMPL_T1_COMB_PACK
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_combine_pack_kernel);
}}
)"));
}

inline auto compile_ub_t1_combine_prep() {
    return jit->compile("ub_t1_combine_prep", std::format(R"(
#define UB_IMPL_T1_COMB_PREP
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_combine_prep_kernel);
}}
)"));
}

inline auto compile_ub_t1_combine_twin() {
    return jit->compile("ub_t1_combine_twin", std::format(R"(
#define UB_IMPL_T1_COMB_TWIN
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_combine_twin_kernel);
}}
)"));
}

inline auto compile_ub_t1_combine_final() {
    return jit->compile("ub_t1_combine_final", std::format(R"(
#define UB_IMPL_T1_COMB_FINAL
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_combine_final_kernel);
}}
)"));
}

inline auto compile_ub_t1_gather_rows() {
    return jit->compile("ub_t1_gather_rows", std::format(R"(
#define UB_IMPL_T1_GATHER_ROWS
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_gather_rows_kernel);
}}
)"));
}

inline auto compile_ub_t1_scatter_rows() {
    return jit->compile("ub_t1_scatter_rows", std::format(R"(
#define UB_IMPL_T1_SCATTER_ROWS
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_scatter_rows_kernel);
}}
)"));
}

inline auto compile_ub_t1_dispatch_push() {
    return jit->compile("ub_t1_dispatch_push", std::format(R"(
#define UB_IMPL_T1_DISP_PUSH
#include <deep_ep/impls/comm/ub_ep_t1.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_t1_dispatch_push_kernel);
}}
)"));
}

// ---- n4opt (2026-12-12): fused static decode (T > 1) kernels (ub_ep_tn.hpp) ----
inline auto compile_ub_tn_dispatch_prep() {
    return jit->compile("ub_tn_dispatch_prep", std::format(R"(
#define UB_IMPL_TN_DISP_PREP
#include <deep_ep/impls/comm/ub_ep_tn.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_tn_dispatch_prep_kernel);
}}
)"));
}

inline auto compile_ub_tn_dispatch_meta() {
    return jit->compile("ub_tn_dispatch_meta", std::format(R"(
#define UB_IMPL_TN_DISP_META
#include <deep_ep/impls/comm/ub_ep_tn.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_tn_dispatch_meta_kernel);
}}
)"));
}

inline auto compile_ub_tn_recv_meta() {
    return jit->compile("ub_tn_recv_meta", std::format(R"(
#define UB_IMPL_TN_RECV_META
#include <deep_ep/impls/comm/ub_ep_tn.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_tn_recv_meta_kernel);
}}
)"));
}

inline auto compile_ub_tn_combine_prep() {
    return jit->compile("ub_tn_combine_prep", std::format(R"(
#define UB_IMPL_TN_COMB_PREP
#include <deep_ep/impls/comm/ub_ep_tn.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_tn_combine_prep_kernel);
}}
)"));
}

inline auto compile_ub_tn_combine_final() {
    return jit->compile("ub_tn_combine_final", std::format(R"(
#define UB_IMPL_TN_COMB_FINAL
#include <deep_ep/impls/comm/ub_ep_tn.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&ub_tn_combine_final_kernel);
}}
)"));
}

// Compile all kernels used by the UB_MEM EP data plane ahead of any NPU graph capture so that no JIT loading
// happens inside a capture context.
// ---- W1 P1 direct-combine kernels (ub_ep_direct.hpp; prewarmed/launched only when UB950_EP_COMBINE_DIRECT=1) ----
inline auto compile_ub_direct_kernel(const char* name, const char* macro, const char* kernel) {
    return jit->compile(name, std::format(R"(
#define {}
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{});
}}
)", macro, kernel));
}
inline auto compile_ub_tn_direct_dispatch_sender() {
    return compile_ub_direct_kernel("ub_tn_direct_dispatch_sender", "UB_IMPL_TN_DIRECT_DISP_SENDER",
                                    "ub_tn_direct_dispatch_sender_kernel");
}
inline auto compile_ub_tn_direct_dispatch_expand() {
    return compile_ub_direct_kernel("ub_tn_direct_dispatch_expand", "UB_IMPL_TN_DIRECT_DISP_EXPAND",
                                    "ub_tn_direct_dispatch_expand_kernel");
}
inline auto compile_ub_t1_direct_dispatch_ext() {
    return compile_ub_direct_kernel("ub_t1_direct_dispatch_ext", "UB_IMPL_T1_DIRECT_DISP_EXT",
                                    "ub_t1_direct_dispatch_ext_kernel");
}
inline auto compile_ub_t1_direct_twin_need() {
    return compile_ub_direct_kernel("ub_t1_direct_twin_need", "UB_IMPL_T1_DIRECT_TWIN_NEED",
                                    "ub_t1_direct_twin_need_kernel");
}
inline auto compile_ub_direct_back_meta() {
    return compile_ub_direct_kernel("ub_direct_back_meta", "UB_IMPL_DIRECT_BACK_META",
                                    "ub_direct_back_meta_kernel");
}
inline auto compile_ub_tn_combine_direct() {
    return compile_ub_direct_kernel("ub_tn_combine_direct", "UB_IMPL_TN_COMB_DIRECT",
                                    "ub_tn_combine_direct_kernel");
}
inline auto compile_ub_tn_relay_reduce() {
    return compile_ub_direct_kernel("ub_tn_relay_reduce", "UB_IMPL_TN_RELAY_REDUCE",
                                    "ub_tn_relay_reduce_kernel");
}
inline auto compile_ub_tn_combine_final_direct() {
    return compile_ub_direct_kernel("ub_tn_combine_final_direct", "UB_IMPL_TN_COMB_FINAL_DIRECT",
                                    "ub_tn_combine_final_direct_kernel");
}
inline auto compile_ub_direct_error_scan() {
    return compile_ub_direct_kernel("ub_direct_error_scan", "UB_IMPL_DIRECT_ERROR_SCAN",
                                    "ub_direct_error_scan_kernel");
}

inline bool ub_ep_env_flag_enabled(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr)
        return false;
    std::string value(raw);
    for (char& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return false;
    const auto last = value.find_last_not_of(" \t\r\n");
    const auto token = value.substr(first, last - first + 1);
    return token != "0" && token != "false" && token != "no" && token != "off";
}

static void ub_ep_prewarm_direct() {
    (void)compile_ub_tn_direct_dispatch_sender();
    (void)compile_ub_tn_direct_dispatch_expand();
    (void)compile_ub_t1_direct_dispatch_ext();
    (void)compile_ub_t1_direct_twin_need();
    (void)compile_ub_direct_back_meta();
    (void)compile_ub_tn_combine_direct();
    (void)compile_ub_tn_relay_reduce();
    (void)compile_ub_tn_combine_final_direct();
    (void)compile_ub_direct_error_scan();
}

static void ub_ep_prewarm() {
    (void)compile_ub_signal_auto();
    (void)compile_ub_wait_auto();
    (void)compile_ub_copy_segments();
    (void)compile_ub_copy_simt();
    (void)compile_ub_t1_dispatch_prep();
    (void)compile_ub_t1_dispatch_meta();
    (void)compile_ub_t1_dispatch_copy();
    (void)compile_ub_t1_recv_meta();
    (void)compile_ub_t1_combine_pack();
    (void)compile_ub_t1_combine_prep();
    (void)compile_ub_t1_combine_twin();
    (void)compile_ub_t1_combine_final();
    (void)compile_ub_t1_gather_rows();
    (void)compile_ub_t1_scatter_rows();
    (void)compile_ub_t1_dispatch_push();
}

// T > 1 static fast-path kernels (prewarmed separately, only when UB950_EP_FAST_TN is enabled, so the
// T=1-only production deployment does not compile/load unused kernels).
static void ub_ep_prewarm_tn() {
    (void)compile_ub_tn_dispatch_prep();
    (void)compile_ub_tn_dispatch_meta();
    (void)compile_ub_tn_recv_meta();
    (void)compile_ub_tn_combine_prep();
    (void)compile_ub_tn_combine_final();
    // W1 direct-combine kernels are opt-in (default off). Keep the old TN cache/compile set unchanged
    // when the flag is off, and prewarm the direct kernels before graph capture when it is on.
    if (ub_ep_env_flag_enabled("UB950_EP_COMBINE_DIRECT"))
        ub_ep_prewarm_direct();
}

static void launch_ub_signal_auto(const int64_t& peer_ptrs, const int64_t& flags_base_bytes, const int64_t& my_rank,
                                  const int64_t& num_ranks, const int64_t& epoch_ptr) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_signal_auto();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(peer_ptrs), flags_base_bytes, my_rank, num_ranks,
                reinterpret_cast<void*>(epoch_ptr));
}

static void launch_ub_wait_auto(const int64_t& local_flags, const int64_t& num_ranks, const int64_t& epoch_ptr,
                                const int64_t& max_spins) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_wait_auto();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(local_flags), num_ranks, reinterpret_cast<void*>(epoch_ptr), max_spins);
}

static void launch_ub_copy_segments(const int64_t& src_rows, const int64_t& seg_src_row,
                                    const int64_t& seg_dst_rank, const int64_t& seg_dst_row,
                                    const int64_t& seg_rows, const int64_t& peer_ptrs,
                                    const int64_t& num_segs, const int64_t& row_bytes,
                                    const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_copy_segments();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(src_rows), reinterpret_cast<void*>(seg_src_row),
                reinterpret_cast<void*>(seg_dst_rank), reinterpret_cast<void*>(seg_dst_row),
                reinterpret_cast<void*>(seg_rows), reinterpret_cast<void*>(peer_ptrs),
                num_segs, row_bytes);
}

static void launch_ub_copy_simt(const int64_t& src_rows, const int64_t& seg_src_row,
                                const int64_t& seg_dst_rank, const int64_t& seg_dst_row,
                                const int64_t& seg_rows, const int64_t& peer_ptrs,
                                const int64_t& num_segs, const int64_t& row_bytes,
                                const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_copy_simt();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(src_rows), reinterpret_cast<void*>(seg_src_row),
                reinterpret_cast<void*>(seg_dst_rank), reinterpret_cast<void*>(seg_dst_row),
                reinterpret_cast<void*>(seg_rows), reinterpret_cast<void*>(peer_ptrs),
                num_segs, row_bytes);
}

static void launch_ub_t1_dispatch_prep(
        const int64_t& x, const int64_t& topk_idx, const int64_t& topk_w,
        const int64_t& hand, const int64_t& own,
        const int64_t& rem_valid, const int64_t& rem_tok,
        const int64_t& n, const int64_t& H, const int64_t& M,
        const int64_t& E, const int64_t& E_r, const int64_t& E_half,
        const int64_t& board, const int64_t& S) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_t1_dispatch_prep();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(x), reinterpret_cast<void*>(topk_idx), reinterpret_cast<void*>(topk_w),
                reinterpret_cast<void*>(hand), reinterpret_cast<void*>(own),
                reinterpret_cast<void*>(rem_valid), reinterpret_cast<void*>(rem_tok),
                n, H, M, E, E_r, E_half, board, S);
}

static void launch_ub_t1_dispatch_meta(
        const int64_t& own, const int64_t& recv_hand,
        const int64_t& rows_order, const int64_t& cum, const int64_t& counts_dst,
        const int64_t& cap_over,
        const int64_t& two_n, const int64_t& n, const int64_t& M, const int64_t& H,
        const int64_t& S, const int64_t& E_r, const int64_t& C) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_t1_dispatch_meta();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(own), reinterpret_cast<void*>(recv_hand),
                reinterpret_cast<void*>(rows_order), reinterpret_cast<void*>(cum),
                reinterpret_cast<void*>(counts_dst),
                reinterpret_cast<void*>(cap_over),
                two_n, n, M, H, S, E_r, C);
}

static void launch_ub_t1_dispatch_copy(
        const int64_t& own, const int64_t& recv_hand, const int64_t& rows_order,
        const int64_t& rows_sorted, const int64_t& two_n, const int64_t& n,
        const int64_t& row_bytes, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_dispatch_copy();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(own), reinterpret_cast<void*>(recv_hand),
                reinterpret_cast<void*>(rows_order), reinterpret_cast<void*>(rows_sorted),
                two_n, n, row_bytes);
}

static void launch_ub_t1_dispatch_push(
        const int64_t& rows_sorted, const int64_t& cum, const int64_t& counts_dst,
        const int64_t& peer_ptrs,
        const int64_t& S, const int64_t& disp_row, const int64_t& meta_byte_off,
        const int64_t& row_bytes, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_dispatch_push();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(rows_sorted), reinterpret_cast<void*>(cum),
                reinterpret_cast<void*>(counts_dst),
                reinterpret_cast<void*>(peer_ptrs), S, disp_row, meta_byte_off, row_bytes);
}

static void launch_ub_t1_gather_rows(
        const int64_t& recv_pad, const int64_t& perm, const int64_t& out,
        const int64_t& m_recv, const int64_t& H, const int64_t& M, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_gather_rows();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(recv_pad), reinterpret_cast<void*>(perm),
                reinterpret_cast<void*>(out), m_recv, H, M);
}

static void launch_ub_t1_scatter_rows(
        const int64_t& src, const int64_t& pos_pad, const int64_t& dst,
        const int64_t& m_recv, const int64_t& payload_bytes, const int64_t& row_limit,
        const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_scatter_rows();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(src), reinterpret_cast<void*>(pos_pad),
                reinterpret_cast<void*>(dst), m_recv, payload_bytes, row_limit);
}

static void launch_ub_t1_recv_meta(
        const int64_t& recv_pad, const int64_t& meta_buf, const int64_t& meta_out,
        const int64_t& rw_pad_out, const int64_t& pad_over,
        const int64_t& m_recv, const int64_t& S, const int64_t& C, const int64_t& E_r,
        const int64_t& brank, const int64_t& align, const int64_t& m_pad_max,
        const int64_t& H, const int64_t& M) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_t1_recv_meta();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(recv_pad), reinterpret_cast<void*>(meta_buf),
                reinterpret_cast<void*>(meta_out),
                reinterpret_cast<void*>(rw_pad_out), reinterpret_cast<void*>(pad_over),
                m_recv, S, C, E_r, brank, align, m_pad_max, H, M);
}

static void launch_ub_t1_combine_pack(
        const int64_t& x, const int64_t& comb_idx, const int64_t& rs_back,
        const int64_t& valid_back, const int64_t& back_pad,
        const int64_t& m_recv, const int64_t& H, const int64_t& M,
        const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_combine_pack();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(x), reinterpret_cast<void*>(comb_idx),
                reinterpret_cast<void*>(rs_back), reinterpret_cast<void*>(valid_back),
                reinterpret_cast<void*>(back_pad), m_recv, H, M);
}

static void launch_ub_t1_combine_prep(
        const int64_t& back_recv, const int64_t& out_pack,
        const int64_t& m_recv, const int64_t& H, const int64_t& M) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_t1_combine_prep();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(back_recv), reinterpret_cast<void*>(out_pack),
                m_recv, H, M);
}

static void launch_ub_t1_combine_twin(
        const int64_t& back_recv, const int64_t& counts, const int64_t& twin_rows,
        const int64_t& twin_j, const int64_t& tw_out,
        const int64_t& H, const int64_t& M, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_combine_twin();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(back_recv), reinterpret_cast<void*>(counts),
                reinterpret_cast<void*>(twin_rows), reinterpret_cast<void*>(twin_j),
                reinterpret_cast<void*>(tw_out), H, M);
}

static void launch_ub_t1_combine_final(
        const int64_t& back_recv, const int64_t& counts, const int64_t& own_rows,
        const int64_t& twin_in, const int64_t& rem_valid, const int64_t& bias,
        const int64_t& y_out, const int64_t& H, const int64_t& M, const int64_t& n,
        const int64_t& has_bias, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_t1_combine_final();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(back_recv), reinterpret_cast<void*>(counts),
                reinterpret_cast<void*>(own_rows), reinterpret_cast<void*>(twin_in),
                reinterpret_cast<void*>(rem_valid), reinterpret_cast<void*>(bias),
                reinterpret_cast<void*>(y_out), H, M, n, has_bias);
}

static void launch_ub_tn_dispatch_prep(
        const int64_t& x, const int64_t& topk_idx, const int64_t& topk_w,
        const int64_t& hand, const int64_t& own,
        const int64_t& rem_valid, const int64_t& rem_tok,
        const int64_t& n, const int64_t& K, const int64_t& T, const int64_t& H, const int64_t& M,
        const int64_t& E, const int64_t& E_r, const int64_t& E_half,
        const int64_t& board, const int64_t& S, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_tn_dispatch_prep();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(x), reinterpret_cast<void*>(topk_idx), reinterpret_cast<void*>(topk_w),
                reinterpret_cast<void*>(hand), reinterpret_cast<void*>(own),
                reinterpret_cast<void*>(rem_valid), reinterpret_cast<void*>(rem_tok),
                n, K, T, H, M, E, E_r, E_half, board, S);
}

static void launch_ub_tn_dispatch_meta(
        const int64_t& own, const int64_t& recv_hand,
        const int64_t& rows_order, const int64_t& cum, const int64_t& counts_dst,
        const int64_t& cap_over, const int64_t& bad_meta,
        const int64_t& two_n, const int64_t& n, const int64_t& M, const int64_t& H,
        const int64_t& S, const int64_t& E_r, const int64_t& C) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_tn_dispatch_meta();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(own), reinterpret_cast<void*>(recv_hand),
                reinterpret_cast<void*>(rows_order), reinterpret_cast<void*>(cum),
                reinterpret_cast<void*>(counts_dst),
                reinterpret_cast<void*>(cap_over), reinterpret_cast<void*>(bad_meta),
                two_n, n, M, H, S, E_r, C);
}

static void launch_ub_tn_recv_meta(
        const int64_t& recv_pad, const int64_t& meta_buf, const int64_t& meta_out,
        const int64_t& rw_pad_out, const int64_t& pad_over,
        const int64_t& m_recv, const int64_t& S, const int64_t& C, const int64_t& E_r,
        const int64_t& E_half, const int64_t& brank, const int64_t& align, const int64_t& m_pad_max,
        const int64_t& H, const int64_t& M) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_tn_recv_meta();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(recv_pad), reinterpret_cast<void*>(meta_buf),
                reinterpret_cast<void*>(meta_out),
                reinterpret_cast<void*>(rw_pad_out), reinterpret_cast<void*>(pad_over),
                m_recv, S, C, E_r, E_half, brank, align, m_pad_max, H, M);
}

static void launch_ub_tn_combine_prep(
        const int64_t& back_recv, const int64_t& out_pack,
        const int64_t& rem_valid, const int64_t& rem_tok, const int64_t& bad_meta,
        const int64_t& m_recv, const int64_t& T, const int64_t& n,
        const int64_t& H, const int64_t& M) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_tn_combine_prep();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(back_recv), reinterpret_cast<void*>(out_pack),
                reinterpret_cast<void*>(rem_valid), reinterpret_cast<void*>(rem_tok),
                reinterpret_cast<void*>(bad_meta), m_recv, T, n, H, M);
}

static void launch_ub_tn_combine_final(
        const int64_t& back_recv,
        const int64_t& own_counts, const int64_t& own_offs, const int64_t& own_rows,
        const int64_t& twin_counts, const int64_t& twin_offs, const int64_t& twin_j,
        const int64_t& twin_in, const int64_t& bias, const int64_t& y_out,
        const int64_t& T, const int64_t& n, const int64_t& H, const int64_t& M,
        const int64_t& m_recv, const int64_t& bias_mode, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_tn_combine_final();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(back_recv),
                reinterpret_cast<void*>(own_counts), reinterpret_cast<void*>(own_offs),
                reinterpret_cast<void*>(own_rows),
                reinterpret_cast<void*>(twin_counts), reinterpret_cast<void*>(twin_offs),
                reinterpret_cast<void*>(twin_j),
                reinterpret_cast<void*>(twin_in), reinterpret_cast<void*>(bias),
                reinterpret_cast<void*>(y_out),
                T, n, H, M, m_recv, bias_mode);
}

// ---- W1 P1 direct-combine launchers ----
static void launch_ub_tn_direct_dispatch_sender(
        const int64_t& topk_idx, const int64_t& own, const int64_t& route_kind,
        const int64_t& n, const int64_t& K, const int64_t& T, const int64_t& H, const int64_t& M,
        const int64_t& E, const int64_t& E_r, const int64_t& board, const int64_t& S,
        const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_tn_direct_dispatch_sender();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(topk_idx), reinterpret_cast<void*>(own),
                reinterpret_cast<void*>(route_kind), n, K, T, H, M, E, E_r, board, S);
}
static void launch_ub_tn_direct_dispatch_expand(
        const int64_t& recv_idx, const int64_t& recv_hand, const int64_t& twin_need,
        const int64_t& n, const int64_t& K, const int64_t& T, const int64_t& H, const int64_t& M,
        const int64_t& E, const int64_t& E_r, const int64_t& board, const int64_t& S,
        const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_tn_direct_dispatch_expand();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(recv_idx), reinterpret_cast<void*>(recv_hand),
                reinterpret_cast<void*>(twin_need), n, K, T, H, M, E, E_r, board, S);
}
static void launch_ub_t1_direct_dispatch_ext(
        const int64_t& topk_idx, const int64_t& hand, const int64_t& own, const int64_t& route_kind,
        const int64_t& n, const int64_t& H, const int64_t& M, const int64_t& E,
        const int64_t& E_r, const int64_t& E_half, const int64_t& board, const int64_t& S) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_t1_direct_dispatch_ext();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(topk_idx), reinterpret_cast<void*>(hand),
                reinterpret_cast<void*>(own), reinterpret_cast<void*>(route_kind),
                n, H, M, E, E_r, E_half, board, S);
}
static void launch_ub_t1_direct_twin_need(
        const int64_t& recv_hand, const int64_t& twin_need,
        const int64_t& n, const int64_t& H, const int64_t& M) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_t1_direct_twin_need();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(recv_hand), reinterpret_cast<void*>(twin_need), n, H, M);
}
static void launch_ub_direct_back_meta(
        const int64_t& recv_pad, const int64_t& perm, const int64_t& order_back,
        const int64_t& valid_back, const int64_t& rid_back, const int64_t& kind_back,
        const int64_t& m_recv, const int64_t& n, const int64_t& H, const int64_t& M) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_direct_back_meta();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(recv_pad), reinterpret_cast<void*>(perm),
                reinterpret_cast<void*>(order_back), reinterpret_cast<void*>(valid_back),
                reinterpret_cast<void*>(rid_back), reinterpret_cast<void*>(kind_back),
                m_recv, n, H, M);
}
static void launch_ub_tn_combine_direct(
        const int64_t& x, const int64_t& comb_idx, const int64_t& valid_back,
        const int64_t& rid_back, const int64_t& kind_back, const int64_t& peer_ptrs,
        const int64_t& local_off, const int64_t& relay_off,
        const int64_t& m_recv, const int64_t& n, const int64_t& H, const int64_t& M,
        const int64_t& C, const int64_t& m_rows, const int64_t& my_brank, const int64_t& S,
        const int64_t& bad_route, const int64_t& epoch_ptr, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_tn_combine_direct();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(x), reinterpret_cast<void*>(comb_idx),
                reinterpret_cast<void*>(valid_back), reinterpret_cast<void*>(rid_back),
                reinterpret_cast<void*>(kind_back), reinterpret_cast<void*>(peer_ptrs),
                local_off, relay_off, m_recv, n, H, M, C, m_rows, my_brank, S,
                reinterpret_cast<void*>(bad_route), reinterpret_cast<void*>(epoch_ptr));
}
static void launch_ub_tn_relay_reduce(
        const int64_t& relay_slot, const int64_t& twin_need, const int64_t& recv_idx,
        const int64_t& local_flags, const int64_t& epoch_ptr, const int64_t& relay_part,
        const int64_t& relay_err, const int64_t& T, const int64_t& K, const int64_t& n,
        const int64_t& H, const int64_t& S, const int64_t& E, const int64_t& E_r,
        const int64_t& origin_board, const int64_t& max_spins) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(T > 0 ? T : 1);
    const auto kernel = compile_ub_tn_relay_reduce();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(relay_slot), reinterpret_cast<void*>(twin_need),
                reinterpret_cast<void*>(recv_idx), reinterpret_cast<void*>(local_flags),
                reinterpret_cast<void*>(epoch_ptr), reinterpret_cast<void*>(relay_part),
                reinterpret_cast<void*>(relay_err),
                T, K, n, H, S, E, E_r, origin_board, max_spins);
}
static void launch_ub_tn_combine_final_direct(
        const int64_t& local_slot, const int64_t& route_kind, const int64_t& remote_part,
        const int64_t& bias, const int64_t& y_out, const int64_t& epoch_ptr,
        const int64_t& token_err, const int64_t& T, const int64_t& K, const int64_t& n,
        const int64_t& H, const int64_t& bias_mode, const int64_t& num_blocks) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto blocks = static_cast<int>(num_blocks > 0 ? num_blocks : 1);
    const auto kernel = compile_ub_tn_combine_final_direct();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = blocks},
                reinterpret_cast<void*>(local_slot), reinterpret_cast<void*>(route_kind),
                reinterpret_cast<void*>(remote_part), reinterpret_cast<void*>(bias),
                reinterpret_cast<void*>(y_out), reinterpret_cast<void*>(epoch_ptr),
                reinterpret_cast<void*>(token_err), T, K, n, H, bias_mode);
}
static void launch_ub_direct_error_scan(
        const int64_t& token_err, const int64_t& relay_err, const int64_t& T,
        const int64_t& bad_combine) {
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto kernel = compile_ub_direct_error_scan();
    jit->launch(kernel, {.stream = stream.stream(), .num_blocks = 1},
                reinterpret_cast<void*>(token_err), reinterpret_cast<void*>(relay_err), T,
                reinterpret_cast<void*>(bad_combine));
}

static void register_ub_ep_host_apis(pybind11::module_& m) {
    m.def("ub_signal", &launch_ub_signal, pybind11::arg("peer_ptrs"), pybind11::arg("flags_base_bytes"),
          pybind11::arg("my_rank"), pybind11::arg("num_ranks"), pybind11::arg("epoch"));
    m.def("ub_wait", &launch_ub_wait, pybind11::arg("local_flags"), pybind11::arg("num_ranks"), pybind11::arg("epoch"),
          pybind11::arg("max_spins") = 2000000000LL);
    m.def("ub_signal_auto", &launch_ub_signal_auto, pybind11::arg("peer_ptrs"), pybind11::arg("flags_base_bytes"),
          pybind11::arg("my_rank"), pybind11::arg("num_ranks"), pybind11::arg("epoch_ptr"));
    m.def("ub_wait_auto", &launch_ub_wait_auto, pybind11::arg("local_flags"), pybind11::arg("num_ranks"),
          pybind11::arg("epoch_ptr"), pybind11::arg("max_spins") = 2000000000LL);
    m.def("ub_ep_acquire", &ub_ep_acquire, pybind11::arg("comm_name"), pybind11::arg("local_ptr"),
          pybind11::arg("num_bytes"), pybind11::arg("rank_idx"), pybind11::arg("num_ranks"),
          pybind11::arg("tag"), pybind11::arg("rebuild") = false);
    m.def("ub_ep_release", &ub_ep_release, pybind11::arg("tag"));
    m.def("ub_ep_alloc", &ub_ep_alloc, pybind11::arg("num_bytes"), pybind11::arg("zero") = true);
    m.def("ub_ep_free", &ub_ep_free, pybind11::arg("ptr"));
    m.def("ub_ep_d2d_copy", &ub_ep_d2d_copy, pybind11::arg("dst"), pybind11::arg("src"), pybind11::arg("num_bytes"));
    m.def("ub_ep_d2d_copy_async", &ub_ep_d2d_copy_async, pybind11::arg("dst"), pybind11::arg("src"),
          pybind11::arg("num_bytes"));
    m.def("ub_scatter_probe", &launch_ub_scatter_probe,
          pybind11::arg("src_rows"), pybind11::arg("dst_rank"), pybind11::arg("dst_off"), pybind11::arg("peer_ptrs"),
          pybind11::arg("num_rows"), pybind11::arg("row_bytes"), pybind11::arg("num_blocks") = 8);
    m.def("ub_copy_segments", &launch_ub_copy_segments,
          pybind11::arg("src_rows"), pybind11::arg("seg_src_row"), pybind11::arg("seg_dst_rank"),
          pybind11::arg("seg_dst_row"), pybind11::arg("seg_rows"), pybind11::arg("peer_ptrs"),
          pybind11::arg("num_segs"), pybind11::arg("row_bytes"), pybind11::arg("num_blocks") = 56);
    m.def("ub_copy_simt", &launch_ub_copy_simt,
          pybind11::arg("src_rows"), pybind11::arg("seg_src_row"), pybind11::arg("seg_dst_rank"),
          pybind11::arg("seg_dst_row"), pybind11::arg("seg_rows"), pybind11::arg("peer_ptrs"),
          pybind11::arg("num_segs"), pybind11::arg("row_bytes"), pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_dispatch_prep", &launch_ub_t1_dispatch_prep,
          pybind11::arg("x"), pybind11::arg("topk_idx"), pybind11::arg("topk_w"),
          pybind11::arg("hand"), pybind11::arg("own"),
          pybind11::arg("rem_valid"), pybind11::arg("rem_tok"),
          pybind11::arg("n"), pybind11::arg("H"), pybind11::arg("M"),
          pybind11::arg("E"), pybind11::arg("E_r"), pybind11::arg("E_half"),
          pybind11::arg("board"), pybind11::arg("S"));
    m.def("ub_t1_dispatch_meta", &launch_ub_t1_dispatch_meta,
          pybind11::arg("own"), pybind11::arg("recv_hand"),
          pybind11::arg("rows_order"), pybind11::arg("cum"), pybind11::arg("counts_dst"),
          pybind11::arg("cap_over"),
          pybind11::arg("two_n"), pybind11::arg("n"), pybind11::arg("M"), pybind11::arg("H"),
          pybind11::arg("S"), pybind11::arg("E_r"), pybind11::arg("C"));
    m.def("ub_t1_dispatch_copy", &launch_ub_t1_dispatch_copy,
          pybind11::arg("own"), pybind11::arg("recv_hand"), pybind11::arg("rows_order"),
          pybind11::arg("rows_sorted"), pybind11::arg("two_n"), pybind11::arg("n"),
          pybind11::arg("row_bytes"), pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_recv_meta", &launch_ub_t1_recv_meta,
          pybind11::arg("recv_pad"), pybind11::arg("meta_buf"), pybind11::arg("meta_out"),
          pybind11::arg("rw_pad_out"), pybind11::arg("pad_over"),
          pybind11::arg("m_recv"), pybind11::arg("S"), pybind11::arg("C"), pybind11::arg("E_r"),
          pybind11::arg("brank"), pybind11::arg("align"), pybind11::arg("m_pad_max"),
          pybind11::arg("H"), pybind11::arg("M"));
    m.def("ub_t1_combine_pack", &launch_ub_t1_combine_pack,
          pybind11::arg("x"), pybind11::arg("comb_idx"), pybind11::arg("rs_back"),
          pybind11::arg("valid_back"), pybind11::arg("back_pad"),
          pybind11::arg("m_recv"), pybind11::arg("H"), pybind11::arg("M"),
          pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_combine_prep", &launch_ub_t1_combine_prep,
          pybind11::arg("back_recv"), pybind11::arg("out_pack"),
          pybind11::arg("m_recv"), pybind11::arg("H"), pybind11::arg("M"));
    m.def("ub_t1_combine_twin", &launch_ub_t1_combine_twin,
          pybind11::arg("back_recv"), pybind11::arg("counts"), pybind11::arg("twin_rows"),
          pybind11::arg("twin_j"), pybind11::arg("tw_out"),
          pybind11::arg("H"), pybind11::arg("M"), pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_combine_final", &launch_ub_t1_combine_final,
          pybind11::arg("back_recv"), pybind11::arg("counts"), pybind11::arg("own_rows"),
          pybind11::arg("twin_in"), pybind11::arg("rem_valid"), pybind11::arg("bias"),
          pybind11::arg("y_out"), pybind11::arg("H"), pybind11::arg("M"), pybind11::arg("n"),
          pybind11::arg("has_bias"), pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_dispatch_push", &launch_ub_t1_dispatch_push,
          pybind11::arg("rows_sorted"), pybind11::arg("cum"), pybind11::arg("counts_dst"),
          pybind11::arg("peer_ptrs"),
          pybind11::arg("S"), pybind11::arg("disp_row"), pybind11::arg("meta_byte_off"),
          pybind11::arg("row_bytes"), pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_gather_rows", &launch_ub_t1_gather_rows,
          pybind11::arg("recv_pad"), pybind11::arg("perm"), pybind11::arg("out"),
          pybind11::arg("m_recv"), pybind11::arg("H"), pybind11::arg("M"),
          pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_scatter_rows", &launch_ub_t1_scatter_rows,
          pybind11::arg("src"), pybind11::arg("pos_pad"), pybind11::arg("dst"),
          pybind11::arg("m_recv"), pybind11::arg("payload_bytes"), pybind11::arg("row_limit"),
          pybind11::arg("num_blocks") = 56);
    m.def("ub_tn_dispatch_prep", &launch_ub_tn_dispatch_prep,
          pybind11::arg("x"), pybind11::arg("topk_idx"), pybind11::arg("topk_w"),
          pybind11::arg("hand"), pybind11::arg("own"),
          pybind11::arg("rem_valid"), pybind11::arg("rem_tok"),
          pybind11::arg("n"), pybind11::arg("K"), pybind11::arg("T"), pybind11::arg("H"), pybind11::arg("M"),
          pybind11::arg("E"), pybind11::arg("E_r"), pybind11::arg("E_half"),
          pybind11::arg("board"), pybind11::arg("S"), pybind11::arg("num_blocks") = 56);
    m.def("ub_tn_dispatch_meta", &launch_ub_tn_dispatch_meta,
          pybind11::arg("own"), pybind11::arg("recv_hand"),
          pybind11::arg("rows_order"), pybind11::arg("cum"), pybind11::arg("counts_dst"),
          pybind11::arg("cap_over"), pybind11::arg("bad_meta"),
          pybind11::arg("two_n"), pybind11::arg("n"), pybind11::arg("M"), pybind11::arg("H"),
          pybind11::arg("S"), pybind11::arg("E_r"), pybind11::arg("C"));
    m.def("ub_tn_recv_meta", &launch_ub_tn_recv_meta,
          pybind11::arg("recv_pad"), pybind11::arg("meta_buf"), pybind11::arg("meta_out"),
          pybind11::arg("rw_pad_out"), pybind11::arg("pad_over"),
          pybind11::arg("m_recv"), pybind11::arg("S"), pybind11::arg("C"), pybind11::arg("E_r"),
          pybind11::arg("E_half"), pybind11::arg("brank"), pybind11::arg("align"), pybind11::arg("m_pad_max"),
          pybind11::arg("H"), pybind11::arg("M"));
    m.def("ub_tn_combine_prep", &launch_ub_tn_combine_prep,
          pybind11::arg("back_recv"), pybind11::arg("out_pack"),
          pybind11::arg("rem_valid"), pybind11::arg("rem_tok"), pybind11::arg("bad_meta"),
          pybind11::arg("m_recv"), pybind11::arg("T"), pybind11::arg("n"),
          pybind11::arg("H"), pybind11::arg("M"));
    m.def("ub_tn_combine_final", &launch_ub_tn_combine_final,
          pybind11::arg("back_recv"),
          pybind11::arg("own_counts"), pybind11::arg("own_offs"), pybind11::arg("own_rows"),
          pybind11::arg("twin_counts"), pybind11::arg("twin_offs"), pybind11::arg("twin_j"),
          pybind11::arg("twin_in"), pybind11::arg("bias"), pybind11::arg("y_out"),
          pybind11::arg("T"), pybind11::arg("n"), pybind11::arg("H"), pybind11::arg("M"),
          pybind11::arg("m_recv"), pybind11::arg("bias_mode"), pybind11::arg("num_blocks") = 56);
    m.def("ub_tn_direct_dispatch_sender", &launch_ub_tn_direct_dispatch_sender,
          pybind11::arg("topk_idx"), pybind11::arg("own"), pybind11::arg("route_kind"),
          pybind11::arg("n"), pybind11::arg("K"), pybind11::arg("T"), pybind11::arg("H"),
          pybind11::arg("M"), pybind11::arg("E"), pybind11::arg("E_r"), pybind11::arg("board"),
          pybind11::arg("S"), pybind11::arg("num_blocks") = 56);
    m.def("ub_tn_direct_dispatch_expand", &launch_ub_tn_direct_dispatch_expand,
          pybind11::arg("recv_idx"), pybind11::arg("recv_hand"), pybind11::arg("twin_need"),
          pybind11::arg("n"), pybind11::arg("K"), pybind11::arg("T"), pybind11::arg("H"),
          pybind11::arg("M"), pybind11::arg("E"), pybind11::arg("E_r"), pybind11::arg("board"),
          pybind11::arg("S"), pybind11::arg("num_blocks") = 56);
    m.def("ub_t1_direct_dispatch_ext", &launch_ub_t1_direct_dispatch_ext,
          pybind11::arg("topk_idx"), pybind11::arg("hand"), pybind11::arg("own"),
          pybind11::arg("route_kind"), pybind11::arg("n"), pybind11::arg("H"),
          pybind11::arg("M"), pybind11::arg("E"), pybind11::arg("E_r"), pybind11::arg("E_half"),
          pybind11::arg("board"), pybind11::arg("S"));
    m.def("ub_t1_direct_twin_need", &launch_ub_t1_direct_twin_need,
          pybind11::arg("recv_hand"), pybind11::arg("twin_need"), pybind11::arg("n"),
          pybind11::arg("H"), pybind11::arg("M"));
    m.def("ub_direct_back_meta", &launch_ub_direct_back_meta,
          pybind11::arg("recv_pad"), pybind11::arg("perm"), pybind11::arg("order_back"),
          pybind11::arg("valid_back"), pybind11::arg("rid_back"), pybind11::arg("kind_back"),
          pybind11::arg("m_recv"), pybind11::arg("n"), pybind11::arg("H"), pybind11::arg("M"));
    m.def("ub_tn_combine_direct", &launch_ub_tn_combine_direct,
          pybind11::arg("x"), pybind11::arg("comb_idx"), pybind11::arg("valid_back"),
          pybind11::arg("rid_back"), pybind11::arg("kind_back"), pybind11::arg("peer_ptrs"),
          pybind11::arg("local_off"), pybind11::arg("relay_off"), pybind11::arg("m_recv"),
          pybind11::arg("n"), pybind11::arg("H"), pybind11::arg("M"), pybind11::arg("C"),
          pybind11::arg("m_rows"), pybind11::arg("my_brank"), pybind11::arg("S"),
          pybind11::arg("bad_route"), pybind11::arg("epoch_ptr"), pybind11::arg("num_blocks") = 56);
    m.def("ub_tn_relay_reduce", &launch_ub_tn_relay_reduce,
          pybind11::arg("relay_slot"), pybind11::arg("twin_need"), pybind11::arg("recv_idx"),
          pybind11::arg("local_flags"), pybind11::arg("epoch_ptr"), pybind11::arg("relay_part"),
          pybind11::arg("relay_err"), pybind11::arg("T"), pybind11::arg("K"), pybind11::arg("n"),
          pybind11::arg("H"), pybind11::arg("S"), pybind11::arg("E"), pybind11::arg("E_r"),
          pybind11::arg("origin_board"), pybind11::arg("max_spins") = 2000000000LL);
    m.def("ub_tn_combine_final_direct", &launch_ub_tn_combine_final_direct,
          pybind11::arg("local_slot"), pybind11::arg("route_kind"), pybind11::arg("remote_part"),
          pybind11::arg("bias"), pybind11::arg("y_out"), pybind11::arg("epoch_ptr"),
          pybind11::arg("token_err"), pybind11::arg("T"), pybind11::arg("K"), pybind11::arg("n"),
          pybind11::arg("H"), pybind11::arg("bias_mode"), pybind11::arg("num_blocks") = 56);
    m.def("ub_direct_error_scan", &launch_ub_direct_error_scan,
          pybind11::arg("token_err"), pybind11::arg("relay_err"), pybind11::arg("T"),
          pybind11::arg("bad_combine"));
    m.def("ub_ep_prewarm_direct", &ub_ep_prewarm_direct);
    m.def("ub_ep_prewarm", &ub_ep_prewarm);
    m.def("ub_ep_prewarm_tn", &ub_ep_prewarm_tn);
}

}  // namespace deep_ep::ub_ep_host
