// hcomm_pair_channel_probe.cpp -- two NPUs on the same board (dev S = server / lower, dev C = client), one HCOMM
// channel, selectable endpoint mode:
//   ctp : native UBC_CTP endpoints, listen port from HcommEndpointGetListenPort (the DeepEP v1.1 jetty path)
//   mem : endpoints cloned with protocol UB_MEM; port = server's ctp listen port (piped), which is what the
//         DeepEP v1.1 scaleup_mem path needs and where HcommEndpointGetListenPort(UB_MEM) returns rc=5.
// Usage: hcomm_pair_channel_probe ctp|mem DEV_SERVER DEV_CLIENT [PORT_OVERRIDE]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/hcomm_channel.h>

extern "C" HcommResult HcommChannelGetRemoteMems(ChannelHandle channel, uint32_t* numMems, CommMem** remoteMems, char*** memTags);
static int g_engine = 4;  // CommEngine: 0 CPU, 1 CPU_TS, 2 AICPU, 3 AICPU_TS, 4 AIV

static EndpointDesc first_ctp(int dev) {
    uint32_t num = 0;
    HcommEndpointGetDescNum(dev, &num);
    std::vector<EndpointDesc> descs(num);
    uint32_t cap = num;
    HcommEndpointGetDescs(dev, &cap, descs.data());
    for (uint32_t i = 0; i < cap && i < num; ++i)
        if ((int)descs[i].protocol == (int)COMM_PROTOCOL_UBC_CTP) return descs[i];
    EndpointDesc z{}; return z;
}

static void run_role(const char* mode, int dev, int peer_dev, bool server, const char* role, int fd_in, int fd_out, int port_override) {
    aclInit(nullptr);
    aclError aerr = aclrtSetDevice(dev);
    if (aerr != 0) { printf("[%s] setDevice(%d) rc=%d\n", role, dev, (int)aerr); _exit(1); }
    bool mem_mode = strcmp(mode, "mem") == 0;
    EndpointDesc my = first_ctp(dev), peer = first_ctp(peer_dev);
    if (mem_mode) { my.protocol = COMM_PROTOCOL_UB_MEM; peer.protocol = COMM_PROTOCOL_UB_MEM; }
    void* buf = nullptr;
    size_t bytes = 32ull << 20;
    aclrtMalloc(&buf, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    EndpointHandle ep = nullptr, mh = nullptr;
    HcommResult hr = HcommEndpointCreate(&my, &ep);
    CommMem mem{}; mem.type = COMM_MEM_TYPE_DEVICE; mem.addr = buf; mem.size = bytes;
    std::string tag = "probe/pair/buf";
    HcommResult hr2 = HcommMemReg(ep, tag.c_str(), &mem, &mh);
    uint32_t my_port = 0;
    HcommResult hr3 = HcommEndpointGetListenPort(ep, &my_port);
    printf("[%s] mode=%s dev=%d EndpointCreate rc=%d MemReg rc=%d GetListenPort(%s) rc=%d port=%u buf=%p\n", role, mode, dev,
           (int)hr, (int)hr2, mem_mode ? "UB_MEM" : "UB_CTP", (int)hr3, my_port, buf); fflush(stdout);
    uint32_t send_port = server ? my_port : 0;
    (void)!write(fd_out, &send_port, sizeof(send_port));
    uint32_t use_port_raw = 0;
    (void)!read(fd_in, &use_port_raw, sizeof(use_port_raw));
    uint16_t use_port = (uint16_t)(port_override > 0 ? port_override : (int)use_port_raw);
    HcommChannelDesc d;
    HcommChannelDescInit(&d, 1);
    d.remoteEndpoint = peer;
    d.notifyNum = 3;
    d.memHandles = &mh; d.memHandleNum = 1;
    d.role = server ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
    d.port = use_port;
    std::string cname = std::string("probe/") + mode + "/pair";
    d.channelName = cname.c_str();
    ChannelHandle ch = 0;
    auto t0 = std::chrono::steady_clock::now();
    hr = HcommChannelCreate(ep, (CommEngine)g_engine, &d, 1, &ch);
    printf("[%s] ChannelCreate(engine=%d port=%u src=%s role=%s) rc=%d ch=%llu\n", role, g_engine, use_port, port_override > 0 ? "override" : "server_port",
           server ? "SERVER" : "CLIENT", (int)hr, (unsigned long long)ch); fflush(stdout);
    if (hr == 0) {
        for (int i = 0; i < 400; ++i) {
            int32_t st = HCOMM_CHANNEL_STATUS_CONNECTING;
            HcommResult gr = HcommChannelGetStatus(&ch, 1, &st);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (i < 2 || (gr == 0 && st == HCOMM_CHANNEL_STATUS_READY) || st >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL || i % 100 == 99)
                printf("[%s] iter=%d getrc=%d st=%d (%.2fs)\n", role, i, (int)gr, st, el);
            if (gr == 0 && st == HCOMM_CHANNEL_STATUS_READY) {
                char** mem_tags = nullptr; CommMem* rm = nullptr; uint32_t n = 0;
                HcommResult rr = HcommChannelGetRemoteMems(ch, &n, &rm, &mem_tags);
                printf("[%s] READY in %.2fs; GetRemoteMems rc=%d n=%u addr=%p size=%llu tag=%s\n", role, el, (int)rr, n,
                       n > 0 && rm ? rm[0].addr : nullptr, (unsigned long long)(n > 0 && rm ? rm[0].size : 0ull),
                       (n > 0 && mem_tags && mem_tags[0]) ? mem_tags[0] : (char*)"(null)");
                break;
            }
            if (gr == 0 && st >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL) { printf("[%s] FAILED st=%d after %.2fs\n", role, st, el); break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    fflush(stdout);
    _exit(0);
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: %s ctp|mem DEV_SERVER DEV_CLIENT [PORT_OVERRIDE]\n", argv[0]); return 2; }
    const char* mode = argv[1];
    int dev_s = atoi(argv[2]), dev_c = atoi(argv[3]), port_override = argc > 4 ? atoi(argv[4]) : 0;
    g_engine = argc > 6 ? atoi(argv[6]) : 4;
    int ps_in[2], ps_out[2], pc_in[2], pc_out[2];
    if (pipe(ps_in) || pipe(ps_out) || pipe(pc_in) || pipe(pc_out)) return 2;
    pid_t ps = fork();
    if (ps == 0) { close(ps_in[1]); close(ps_out[0]); close(pc_in[0]); close(pc_in[1]); close(pc_out[0]); close(pc_out[1]);
                   run_role(mode, dev_s, dev_c, true, "SERVER", ps_in[0], ps_out[1], port_override); }
    pid_t pc = fork();
    if (pc == 0) { close(pc_in[1]); close(pc_out[0]); close(ps_in[0]); close(ps_in[1]); close(ps_out[0]); close(ps_out[1]);
                   run_role(mode, dev_c, dev_s, false, "CLIENT", pc_in[0], pc_out[1], port_override); }
    close(ps_in[0]); close(ps_out[1]); close(pc_in[0]); close(pc_out[1]);
    uint32_t s_port = 0, c_port = 0;
    (void)!read(ps_out[0], &s_port, sizeof(s_port));    // server's listen port (0 in mem mode)
    (void)!read(pc_out[0], &c_port, sizeof(c_port));    // client sends 0
    uint32_t to_server = s_port, to_client = s_port;
    (void)!write(ps_in[1], &to_server, sizeof(to_server));   // server creates/listens first
    usleep(argc > 5 ? atoi(argv[5]) * 1000 : 400000);
    (void)!write(pc_in[1], &to_client, sizeof(to_client));   // then the client connects
    int st = 0; waitpid(ps, &st, 0); waitpid(pc, &st, 0);
    return 0;
}
