# Vendor-kernel P1 交付包核验摘要（2026-11-03）

> 来源：vendor-kernel 工作区 `/data/tmp/vendor-kernel-20261103/`（本仓收录 patches、compile-check 工具与证据摘要；
> 完整交付 tarball 不重复入库，sha256 与清单见下）。基准 = `vendor/DeepGEMM-Ascend` @ `3a35326271b069b8b5bf1a754435acd6cc91575b`。
> **只记录已验证事实，不写未验证性能数字。**

## 交付包（deterministic）

| 项 | sha256 / 值 |
|---|---|
| `dist/p1_delivery_20261103.tar.gz` | `ff5a3ad7b5924af7bfb836f354e7b2b0d4d3147b0e519e1a271382c247073c71`（51615 bytes / 32 files） |
| `dist/p1_delivery_20261103.json`（清单，已收录） | `5c419bdba4a461921077f9138134675f88466c6ed26aa6425fd747fdf764129c` |
| patch 0001 28core-adaptation | `9a0800a6110858607325c363749cf4b479aeede9d15deaef5d51e66f3434476d` |
| patch 0002 cann921-header-compat | `5061a598a004942b99066cbc6ff27db36336384944f5b5d736d08076976b2a82` |
| patch 0003 all-in-one（= 0001+0002 合并版） | `bf14cb060a639d103def60ff9abea981e24696625b8e86b0663cfa062bb85b72` |

## cleanroom 判定（全 PASS）

- apply（干净 baseline）PASS；compile `small`=53432 bytes / `overlap`=61624 bytes（与 delivery manifest 一致）；
- host build PASS（**需要 vendor-ep / nnopbase**，仅 compile-check 的 CI 不需要 vendor-ep 环境）；
- rollback PASS + 回滚后编译 `expected FAIL`（验证补丁是必需项、非冗余）。

## P1 验收（28 核单卡，已验证）

`P1_28CORE_OVERALL verdict=PASS`：t16 `diff=0`；t2048 `maxabs=1.027e-9`；invalid routes=0；
overlap smoke PASS；设备 `num_sms=28 / vector_core_num=56`（`Ascend950PR_9579`，`npu_arch=dav-3510`）。

## P2 最终负结果（原样收录，见 `P2_FINAL_NEGATIVE_RESULT_1A4.md`）

- `P2_MATRIX verdict=PARTIAL best=None cells=12 crashes=[]`；`P2_A_DECISION verdict=FAIL`：
  native 6/6 stage1 FAIL（HcommAcquireComm rc=2、HcommEndpointGetDescs rc=19）；
  hccl acquire 3/3 PASS（可建 PCIE channel、拿到 peer 设备 VA magic=0x0f0f0f0f）；
  hccl write 0/3（AICPU SIGSEGV、AIV HcommThreadAlloc rc=1 parameter error、AICPU_TS 只交换到 HcclBuffer）；
  receive_check 全 0（无字节送达）。
- 结论：CANN 9.2.1 + 纯 PCIe 下公开 API 无法完成"engine 直驱单边写+notify"的融合 MoE 传输层；
  P2 路线停在设计/原型，不投 3–6 周；P1 交付不受影响。3 条 CANN/华为缺口见原文件。
