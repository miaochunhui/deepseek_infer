/* Classic HCCL API shim for CANN 9.2.1 on the Ascend 950PR host.
 *
 * CANN 9.2.1 no longer ships libhccl.so with the classic collective API:
 *   - libhcomm.so keeps the comm-management API as weak classic symbols
 *     (HcclCommInitRootInfoConfig, HcclGetCommName, HcclGroupStart, ...);
 *   - the 14 collective ops only exist as *V2 symbols in libhccl_v2.so.
 * torch_npu 2.13.0rc1 dlopens "libhccl.so" and looks up the classic names,
 * so this shim exports them and forwards to the two real libraries.
 *
 * Forwarding rules:
 *   - collective ops  -> libhccl_v2.so  <name>V2 (classic argument order)
 *   - everything else -> libhcomm.so    <name>  (weak classic symbol)
 * Missing symbols return HCCL_E_NOT_SUPPORT instead of crashing the process.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>

extern "C" {

static void *g_hcomm = 0;
static void *g_v2 = 0;

/* Comm name registry.
 *
 * torch_npu creates the HCCL communicator through this shim (classic
 * HcclCommInitRootInfoConfig -> V2), but consumers such as DeepEP look the
 * communicator up again by name via HcclCommGetHandleWithName.  hcomm's weak
 * classic implementation only knows the communicators it created itself and
 * returns HCCL_E_PARA for ours, so the shim keeps its own name table. */
static std::mutex g_registry_mutex;
static std::unordered_map<std::string, HcclComm> g_registry;

static void registry_add(const char *name, HcclComm comm) {
    if (name == nullptr || *name == '\0' || comm == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_registry[name] = comm;
    if (getenv("HCCL_SHIM_DEBUG")) {
        fprintf(stderr, "[hccl-shim] registry add '%s' -> %p\n", name, comm);
        fflush(stderr);
    }
}

static bool registry_get(const char *name, HcclComm *comm) {
    if (name == nullptr || *name == '\0') {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const auto it = g_registry.find(name);
    if (it == g_registry.end()) {
        return false;
    }
    *comm = it->second;
    return true;
}

__attribute__((constructor)) static void hccl_shim_init(void) {
    /* Keep the real libraries LOCAL: they also export the classic
       management symbols (weakly), and a GLOBAL load would shadow this shim
       in the symbol resolution scope (first-loaded wins). */
    g_hcomm = dlopen("libhcomm.so", RTLD_NOW | RTLD_LOCAL);
    g_v2 = dlopen("libhccl_v2.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_hcomm) g_hcomm = dlopen("libhcomm.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_v2) g_v2 = dlopen("libhccl_v2.so", RTLD_LAZY | RTLD_LOCAL);
    if (getenv("HCCL_SHIM_DEBUG")) {
        fprintf(stderr, "[hccl-shim] loaded hcomm=%p v2=%p err=%s pid=%d\n", g_hcomm, g_v2,
                dlerror() ? dlerror() : "-", (int)getpid());
        fflush(stderr);
    }
}

/* Prefer the V2 collective in libhccl_v2.so, fall back to hcomm. */
#define FWD_V2(NAME, PARAMS, ARGS)                       \
    HcclResult NAME PARAMS {                             \
        typedef HcclResult (*fn_t) PARAMS;               \
        static fn_t fn = 0;                              \
        if (!fn && g_v2) fn = (fn_t)dlsym(g_v2, #NAME "V2"); \
        if (!fn && g_hcomm) fn = (fn_t)dlsym(g_hcomm, #NAME); \
        if (!fn) return HCCL_E_NOT_SUPPORT;              \
        return fn ARGS;                                  \
    }

/* Prefer hcomm (proven comm management), fall back to V2. */
#define FWD_HCOMM(NAME, PARAMS, ARGS)                    \
    HcclResult NAME PARAMS {                             \
        typedef HcclResult (*fn_t) PARAMS;               \
        static fn_t fn = 0;                              \
        if (!fn && g_hcomm) fn = (fn_t)dlsym(g_hcomm, #NAME); \
        if (!fn && g_v2) fn = (fn_t)dlsym(g_v2, #NAME "V2"); \
        if (!fn) return HCCL_E_NOT_SUPPORT;              \
        return fn ARGS;                                  \
    }

/* ---------------- collective operations (V2) ---------------- */
FWD_V2(HcclAllReduce,
       (void *sendBuf, void *recvBuf, uint64_t count, HcclDataType dataType, HcclReduceOp op, HcclComm comm, aclrtStream stream),
       (sendBuf, recvBuf, count, dataType, op, comm, stream))
FWD_V2(HcclAllGather,
       (void *sendBuf, void *recvBuf, uint64_t sendCount, HcclDataType dataType, HcclComm comm, aclrtStream stream),
       (sendBuf, recvBuf, sendCount, dataType, comm, stream))
FWD_V2(HcclAllGatherV,
       (void *sendBuf, uint64_t sendCount, void *recvBuf, const void *recvCounts, const void *recvDispls, HcclDataType dataType, HcclComm comm, aclrtStream stream),
       (sendBuf, sendCount, recvBuf, recvCounts, recvDispls, dataType, comm, stream))
FWD_V2(HcclBroadcast,
       (void *buf, uint64_t count, HcclDataType dataType, uint32_t root, HcclComm comm, aclrtStream stream),
       (buf, count, dataType, root, comm, stream))
FWD_V2(HcclReduceScatter,
       (void *sendBuf, void *recvBuf, uint64_t recvCount, HcclDataType dataType, HcclReduceOp op, HcclComm comm, aclrtStream stream),
       (sendBuf, recvBuf, recvCount, dataType, op, comm, stream))
FWD_V2(HcclReduceScatterV,
       (void *sendBuf, const void *sendCounts, const void *sendDispls, void *recvBuf, uint64_t recvCount, HcclDataType dataType, HcclReduceOp op, HcclComm comm, aclrtStream stream),
       (sendBuf, sendCounts, sendDispls, recvBuf, recvCount, dataType, op, comm, stream))
FWD_V2(HcclScatter,
       (void *sendBuf, void *recvBuf, uint64_t recvCount, HcclDataType dataType, uint32_t root, HcclComm comm, aclrtStream stream),
       (sendBuf, recvBuf, recvCount, dataType, root, comm, stream))
FWD_V2(HcclSend,
       (void *sendBuf, uint64_t count, HcclDataType dataType, uint32_t destRank, HcclComm comm, aclrtStream stream),
       (sendBuf, count, dataType, destRank, comm, stream))
FWD_V2(HcclRecv,
       (void *recvBuf, uint64_t count, HcclDataType dataType, uint32_t srcRank, HcclComm comm, aclrtStream stream),
       (recvBuf, count, dataType, srcRank, comm, stream))
FWD_V2(HcclAlltoAll,
       (const void *sendBuf, uint64_t sendCount, HcclDataType sendType, const void *recvBuf, uint64_t recvCount, HcclDataType recvType, HcclComm comm, aclrtStream stream),
       (sendBuf, sendCount, sendType, recvBuf, recvCount, recvType, comm, stream))
FWD_V2(HcclAlltoAllV,
       (const void *sendBuf, const void *sendCounts, const void *sdispls, HcclDataType sendType, const void *recvBuf, const void *recvCounts, const void *rdispls, HcclDataType recvType, HcclComm comm, aclrtStream stream),
       (sendBuf, sendCounts, sdispls, sendType, recvBuf, recvCounts, rdispls, recvType, comm, stream))
FWD_V2(HcclAlltoAllVC,
       (const void *sendBuf, const void *sendCountMatrix, HcclDataType sendType, const void *recvBuf, HcclDataType recvType, HcclComm comm, aclrtStream stream),
       (sendBuf, sendCountMatrix, sendType, recvBuf, recvType, comm, stream))
FWD_V2(HcclReduce,
       (void *sendBuf, void *recvBuf, uint64_t count, HcclDataType dataType, HcclReduceOp op, uint32_t root, HcclComm comm, aclrtStream stream),
       (sendBuf, recvBuf, count, dataType, op, root, comm, stream))
FWD_V2(HcclBatchSendRecv,
       (HcclSendRecvItem *sendRecvInfo, uint32_t itemNum, HcclComm comm, aclrtStream stream),
       (sendRecvInfo, itemNum, comm, stream))

/* ---------------- communicator management (hcomm) ---------------- */
FWD_V2(HcclGetRootInfo, (HcclRootInfo *rootInfo), (rootInfo))
FWD_V2(HcclCommInitRootInfo,
          (uint32_t nRanks, const HcclRootInfo *rootInfo, uint32_t rank, HcclComm *comm),
          (nRanks, rootInfo, rank, comm))
HcclResult HcclCommInitRootInfoConfig(
    uint32_t nRanks, const HcclRootInfo *rootInfo, uint32_t rank,
    const HcclCommConfig *config, HcclComm *comm) {
    typedef HcclResult (*fn_t)(uint32_t, const HcclRootInfo *, uint32_t, const HcclCommConfig *, HcclComm *);
    static fn_t fn = 0;
    if (!fn && g_v2) fn = (fn_t)dlsym(g_v2, "HcclCommInitRootInfoConfigV2");
    if (!fn && g_hcomm) fn = (fn_t)dlsym(g_hcomm, "HcclCommInitRootInfoConfig");
    if (!fn) return HCCL_E_NOT_SUPPORT;
    const HcclResult rc = fn(nRanks, rootInfo, rank, config, comm);
    if (rc == HCCL_SUCCESS && config != nullptr) {
        registry_add(config->hcclCommName, *comm);
    }
    return rc;
}
FWD_V2(HcclCommInitClusterInfo, (const char *clusterInfo, uint32_t rank, HcclComm *comm), (clusterInfo, rank, comm))
FWD_V2(HcclCommInitClusterInfoConfig,
          (const char *clusterInfo, uint32_t rank, HcclCommConfig *config, HcclComm *comm),
          (clusterInfo, rank, config, comm))
FWD_V2(HcclCreateSubCommConfig,
          (HcclComm *comm, uint32_t rankNum, uint32_t *rankIds, uint64_t subCommId, uint32_t subCommRankId, HcclCommConfig *config, HcclComm *subComm),
          (comm, rankNum, rankIds, subCommId, subCommRankId, config, subComm))
FWD_V2(HcclCommInitAll, (uint32_t ndev, int32_t *devices, HcclComm *comms), (ndev, devices, comms))
FWD_V2(HcclCommDestroy, (HcclComm comm), (comm))
FWD_V2(HcclGetCommName, (HcclComm comm, char *commName), (comm, commName))
HcclResult HcclCommGetHandleWithName(const char *commName, HcclComm *comm) {
    if (getenv("HCCL_SHIM_DEBUG")) {
        fprintf(stderr, "[hccl-shim] GetHandleWithName('%s') registry=%s\n",
                commName ? commName : "(null)", registry_get(commName, comm) ? "hit" : "miss");
        fflush(stderr);
    }
    if (registry_get(commName, comm)) {
        return HCCL_SUCCESS;
    }
    /* torch_npu names its comms "<group name>" while torch's
       _get_process_group_name may hand consumers a different spelling; fall
       back to the prefixed form and, for a single registered comm, to it. */
    if (commName != nullptr && *commName != '\0') {
        std::string prefixed = std::string("group_name_") + commName;
        if (registry_get(prefixed.c_str(), comm)) {
            return HCCL_SUCCESS;
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (g_registry.size() == 1) {
            *comm = g_registry.begin()->second;
            return HCCL_SUCCESS;
        }
    }
    typedef HcclResult (*fn_t)(const char *, HcclComm *);
    static fn_t fn = 0;
    if (!fn && g_hcomm) fn = (fn_t)dlsym(g_hcomm, "HcclCommGetHandleWithName");
    if (!fn && g_v2) fn = (fn_t)dlsym(g_v2, "HcclCommGetHandleWithNameV2");
    if (!fn) return HCCL_E_NOT_SUPPORT;
    return fn(commName, comm);
}
FWD_V2(HcclGetRankSize, (HcclComm comm, uint32_t *rankSize), (comm, rankSize))
FWD_V2(HcclGetRankId, (HcclComm comm, uint32_t *rank), (comm, rank))
FWD_V2(HcclGetCommAsyncError, (HcclComm comm, HcclResult *asyncError), (comm, asyncError))
FWD_V2(HcclBarrier, (HcclComm comm, aclrtStream stream), (comm, stream))
FWD_V2(HcclGroupStart, (void), ())
FWD_V2(HcclGroupEnd, (void), ())
FWD_V2(HcclSetConfig, (HcclConfig config, HcclConfigValue configValue), (config, configValue))
FWD_V2(HcclGetConfig, (HcclConfig config, HcclConfigValue *configValue), (config, configValue))
FWD_V2(HcclCommSuspend, (HcclComm comm), (comm))
FWD_V2(HcclCommResume, (HcclComm comm), (comm))
FWD_V2(HcclCommWorkingDevNicSet, (HcclComm comm, uint32_t *ranks, bool *useBackup, uint32_t nRanks), (comm, ranks, useBackup, nRanks))
FWD_V2(HcclCommRegister, (HcclComm comm, void *addr, uint64_t size, void **handle), (comm, addr, size, handle))
FWD_V2(HcclCommDeregister, (HcclComm comm, void *handle), (comm, handle))
FWD_V2(HcclCommSetMemoryRange, (HcclComm comm, void *baseVirPtr, size_t size, size_t alignment, uint64_t flags), (comm, baseVirPtr, size, alignment, flags))
FWD_V2(HcclCommUnsetMemoryRange, (HcclComm comm, void *baseVirPtr), (comm, baseVirPtr))
FWD_V2(HcclCommActivateCommMemory, (HcclComm comm, void *virPtr, size_t size, size_t offset, aclrtDrvMemHandle handle, uint64_t flags), (comm, virPtr, size, offset, handle, flags))
FWD_V2(HcclCommDeactivateCommMemory, (HcclComm comm, void *virPtr), (comm, virPtr))

/* ---------------- functions with non-HcclResult return types ---------------- */
const char *HcclGetErrorString(HcclResult code) {
    typedef const char *(*fn_t)(HcclResult);
    static fn_t fn = 0;
    if (!fn && g_hcomm) fn = (fn_t)dlsym(g_hcomm, "HcclGetErrorString");
    return fn ? fn(code) : "unknown HCCL error";
}

uint32_t HcclGetCommConfigCapability(void) {
    typedef uint32_t (*fn_t)(void);
    static fn_t fn = 0;
    if (!fn && g_hcomm) fn = (fn_t)dlsym(g_hcomm, "HcclGetCommConfigCapability");
    return fn ? fn() : 0u;
}
}