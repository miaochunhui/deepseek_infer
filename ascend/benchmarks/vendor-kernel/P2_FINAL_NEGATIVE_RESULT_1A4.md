# P2 最终负结果（≤1 A4）：融合 MegaMoE 的 PCIe 传输层在 CANN 9.2.1 上不可实现

**背景**：P1 已证明 28 核 Ascend950PR 上融合 MegaMoE 单卡正确可用（bitwise PASS）；P2 要把它扩展到 7×PCIe（无 UB）：用本地 staging + 传输层替换原 kernel 的 UB 远程 store/atomic。是否值得投 3–6 周取决于 CANN 能否在 PCIe 上提供“单边写+notify”原语。

**做法**：2 卡窗口、host-only、逐 (路径, engine, channel-mode, stage) 子进程隔离矩阵（12 cells，91 s）。native 路径=HcommEndpointCreate→MemReg→MemExport/Import→HcommChannelCreate→ThreadAlloc→WriteWithNotify→NotifyWait；hccl 路径=HcclChannelAcquire(PCIE link)+同样线程写原语。

**判定行**：

    P2_MATRIX verdict=PARTIAL best=None cells=12 crashes=[]
    P2_A_DECISION verdict=FAIL
      native 6/6 cells stage1 FAIL：HcommAcquireComm rc=2、HcommEndpointGetDescs rc=19（host 侧 native hcomm 不可用）
      hccl acquire 3/3 PASS：AICPU/AICPU_TS/AIV 均可建 PCIE channel 并拿到 peer 设备 VA（magic=0x0f0f0f0f）
      hccl write 0/3：AICPU=SIGSEGV（混用 HCCL-channel 与 hcomm 线程原语）；AIV=HcommThreadAlloc rc=1“parameter error”；
                      AICPU_TS=只交换到 HcclBuffer、无应用 remote mem
      receive_check 全 0：没有任何字节跨 rank 送达

**结论**：在 CANN 9.2.1 + 纯 PCIe 上，公开 API 无法完成“engine 直驱单边写+notify”的融合 MoE 传输层 ⇒ 路线 B 停在设计/原型，不投 3–6 周（P2-b/P2-c 不启动）。P1 交付不受影响。

**需要 CANN/华为侧补充（任一即可重启 P2）**：
1. host 进程可用的 native hcomm 初始化序列：HcommAcquireComm 应传什么 id（现 rc=2）、HcommEndpointGetDescs 的前置条件（现 rc=19）；是否仅限 AICPU/device 侧调用。
2. PCIe（COMM_PROTOCOL_PCIE）下任一 engine 的可用完整示例：HcclChannelAcquire/HcommChannelCreate + HcommThreadAlloc + HcommWriteWithNotifyOnThread + HcommChannelNotifyWaitOnThread（当前 AICPU 崩溃、AIV 线程分配 param error、AICPU_TS 不交换应用内存）。
3. 或提供 AICORE kernel 内可直调的 put/notify/arrival 原语（当前 hcomm/CCU API 均为 host/引擎侧，无 __aicore__ 公开接口）。

**证据**：/data/tmp/vendor-kernel-20261103/{design/P2_UB_to_HCCL_transport_design.md §10, design/P2_PROBE_INTERPRETATION_GUIDE.md, evidence/p2/matrix_round3.json, evidence/p2/p2matrix_round3/}；3FS 备份 /hf3fs-jd/data/tmp/vendor-kernel-20261103/。
