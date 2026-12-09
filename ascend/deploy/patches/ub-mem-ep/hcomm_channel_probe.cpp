// hcomm_channel_probe.cpp -- step-by-step return codes of HCOMM endpoint APIs on one device (default user dev 0).
// Build (on the 950PR box, env sourced so $CXX is GCC 14):
//   $CXX -O1 -std=c++20 -I$ASCEND_TOOLKIT_HOME/x86_64-linux/include -I$ASCEND_TOOLKIT_HOME/x86_64-linux/include/acl \
//        -o hcomm_channel_probe hcomm_channel_probe.cpp -L$ASCEND_TOOLKIT_HOME/x86_64-linux/lib64 -Wl,-rpath,$ASCEND_TOOLKIT_HOME/x86_64-linux/lib64 \
//        -lhcomm -lascendcl
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <acl/acl.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/hcomm_channel.h>

static void print_eid(const char* tag, const EndpointDesc& d) {
    char buf[33];
    static const char* h = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) { buf[2*i] = h[(d.commAddr.eid[i] >> 4) & 0xf]; buf[2*i+1] = h[d.commAddr.eid[i] & 0xf]; }
    buf[32] = 0;
    printf("%s proto=%d eid=%s\n", tag, (int)d.protocol, buf);
    fflush(stdout);
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    uint32_t which = argc > 2 ? (uint32_t)atoi(argv[2]) : 99;  // endpoint index, 99 = all
    size_t bytes = argc > 3 ? strtoull(argv[3], nullptr, 10) : (64ull << 20);
    aclError aerr = aclInit(nullptr);
    printf("aclInit rc=%d\n", (int)aerr);
    aerr = aclrtSetDevice(dev);
    printf("setDevice(%d) rc=%d\n", dev, (int)aerr);
    uint32_t num = 0;
    HcommResult hr = HcommEndpointGetDescNum(dev, &num);
    printf("GetDescNum rc=%d num=%u\n", (int)hr, num);
    std::vector<EndpointDesc> descs(num);
    uint32_t cap = num;
    hr = HcommEndpointGetDescs(dev, &cap, descs.data());
    printf("GetDescs rc=%d cap=%u\n", (int)hr, cap);
    void* p = nullptr;
    aerr = aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    printf("aclrtMalloc(%zu MiB) rc=%d ptr=%p\n", bytes >> 20, (int)aerr, p);
    for (uint32_t i = 0; i < cap && i < num; ++i) {
        if (which != 99 && which != i) continue;
        const EndpointDesc& d = descs[i];
        printf("---- endpoint %u:\n", i); fflush(stdout);
        print_eid("  desc", d);
        // 1) UBC_CTP endpoint
        {
            EndpointDesc e = d;
            EndpointHandle h = nullptr, mh = nullptr;
            hr = HcommEndpointCreate(&e, &h); printf("  [ctp] EndpointCreate rc=%d h=%p\n", (int)hr, (void*)h); fflush(stdout);
            if (hr == 0) {
                CommMem mem{}; mem.type = COMM_MEM_TYPE_DEVICE; mem.addr = p; mem.size = bytes;
                char tag[64]; snprintf(tag, sizeof(tag), "probe/ctp/%d", (int)which == 99 ? (int)i : dev);
                hr = HcommMemReg(h, tag, &mem, &mh); printf("  [ctp] MemReg rc=%d\n", (int)hr); fflush(stdout);
                uint32_t port = 0;
                hr = HcommEndpointGetListenPort(h, &port); printf("  [ctp] GetListenPort rc=%d port=%u\n", (int)hr, port); fflush(stdout);
                if (mh) { hr = HcommMemUnreg(h, mh); printf("  [ctp] MemUnreg rc=%d\n", (int)hr); }
                hr = HcommEndpointDestroy(h); printf("  [ctp] Destroy rc=%d\n", (int)hr); fflush(stdout);
            }
        }
        // 2) UB_MEM endpoint cloned from the same desc
        {
            EndpointDesc e = d; e.protocol = COMM_PROTOCOL_UB_MEM;
            EndpointHandle h = nullptr, mh = nullptr;
            hr = HcommEndpointCreate(&e, &h); printf("  [mem] EndpointCreate rc=%d h=%p\n", (int)hr, (void*)h); fflush(stdout);
            if (hr == 0) {
                CommMem mem{}; mem.type = COMM_MEM_TYPE_DEVICE; mem.addr = p; mem.size = bytes;
                char tag[64]; snprintf(tag, sizeof(tag), "probe/mem/%d", (int)which == 99 ? (int)i : dev);
                hr = HcommMemReg(h, tag, &mem, &mh); printf("  [mem] MemReg rc=%d\n", (int)hr); fflush(stdout);
                uint32_t port = 0;
                hr = HcommEndpointGetListenPort(h, &port); printf("  [mem] GetListenPort rc=%d port=%u\n", (int)hr, port); fflush(stdout);
                if (mh) { hr = HcommMemUnreg(h, mh); printf("  [mem] MemUnreg rc=%d\n", (int)hr); }
                hr = HcommEndpointDestroy(h); printf("  [mem] Destroy rc=%d\n", (int)hr); fflush(stdout);
            }
        }
    }
    aclrtFree(p);
    aclrtResetDevice(dev);
    aclFinalize();
    return 0;
}
