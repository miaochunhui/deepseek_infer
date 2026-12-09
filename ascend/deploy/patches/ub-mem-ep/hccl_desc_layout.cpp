// hccl_desc_layout.cpp -- print ABI sizes/offsets of HcclChannelDesc / CommLink / EndpointDesc / CommMem.
#include <cstddef>
#include <cstdio>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_rank_graph.h>

int main() {
    printf("sizeof(CommAbiHeader)=%zu\n", sizeof(CommAbiHeader));
    printf("sizeof(CommAddr)=%zu sizeof(EndpointLoc)=%zu sizeof(EndpointDesc)=%zu\n", sizeof(CommAddr), sizeof(EndpointLoc), sizeof(EndpointDesc));
    printf("sizeof(HcclChannelDesc)=%zu\n", sizeof(HcclChannelDesc));
    printf("  remoteRank=%zu channelProtocol=%zu localEndpoint=%zu remoteEndpoint=%zu notifyNum=%zu memHandles=%zu memHandleNum=%zu raws=%zu\n",
           offsetof(HcclChannelDesc, remoteRank), offsetof(HcclChannelDesc, channelProtocol),
           offsetof(HcclChannelDesc, localEndpoint), offsetof(HcclChannelDesc, remoteEndpoint),
           offsetof(HcclChannelDesc, notifyNum), offsetof(HcclChannelDesc, memHandles),
           offsetof(HcclChannelDesc, memHandleNum), offsetof(HcclChannelDesc, raws));
    printf("sizeof(CommLink)=%zu srcEndpointDesc=%zu dstEndpointDesc=%zu linkAttr=%zu linkProtocol=%zu\n",
           sizeof(CommLink), offsetof(CommLink, srcEndpointDesc), offsetof(CommLink, dstEndpointDesc),
           offsetof(CommLink, linkAttr), offsetof(CommLink, linkAttr.linkProtocol));
    printf("sizeof(CommMem)=%zu addr=%zu size=%zu\n", sizeof(CommMem), offsetof(CommMem, addr), offsetof(CommMem, size));
    printf("HCCL_CHANNEL_MAGIC_WORD=0x%08x HCCL_CHANNEL_VERSION=%u HCCL_SUCCESS=%d\n", HCCL_CHANNEL_MAGIC_WORD, (unsigned)HCCL_CHANNEL_VERSION, (int)HCCL_SUCCESS);
    printf("COMM_ENGINE_AIV=%d COMM_PROTOCOL_UB_MEM=%d\n", (int)COMM_ENGINE_AIV, (int)COMM_PROTOCOL_UB_MEM);
    return 0;
}
