# MegaMoE-PCIe 状态（P1/P2 可行性，2026-11-03）

> **STATUS: V13 / 已发布（安全容量正确数据）**。本页只记录**已验证事实**，不含未验证性能数字；v13 修复与模型级验证前不构成性能宣称。
> 关联：根目录 `CORRECTION-20261103-capacity-overflow.md`（容量溢出事件）、`ADOPTED_ENV.md`（当前 graph-safe 主线）。

## P1 —— 28 核单卡：设备可运行 + 数值一致（PASS）

- 设备：`Ascend950PR_9579`，`cube_core_num=28 / vector_core_num=56 / num_sms_from_deep_gemm=28 / npu_arch=dav-3510`。
- 编译：CANN 9.2.1 + bisheng，28 核源码编译 **PASS**（small / overlap，见 `compile_check.json`）。
- 数值：`p1_single_card_small` t16/t2048 与修正参考 **bitwise/数值一致**（`diff=0.0, maxabs=0.0,
  max_token_diff=0.0, repeat_bitwise=true, verdict=PASS`；stats 与 expected 逐项相同）。
- overlap smoke：`p1_single_card_overlap` t1024 `stats_ok=true, repeat_bitwise=true, verdict=PASS`（无 NaN）。
- **CANN 9.2.1 debug 原语修复（两行 header）**：DeepGEMM-Ascend 需显式 include `<utils/debug/asc_assert.h>`
  （`ascendc_assert` 在 9.2.1 不再隐式可用；`bisheng -E -dD` 证实根因：早 include 后 debug header 走 3510 路径）。
  修复脚本 `vendor-kernel/scripts_patch/patch_cann_headers.py`，两处 header 变更，未改其他源码。
- 证据：`/home/mch/dev/bench-noub/vendor-kernel/{p1/,compile_check/,scripts_patch/}`。

## P2 —— PCIe HCCL 通道/远端内存（部分可用），native hcomm host 写路径失败

- **PCIe HCCL channel + remote mem：可建链/可注册**：`comm.rc=0, rankgraph.rc=0 (num_layers=1),
  mem_reg.rc=0 (1 MiB)`；`HcclChannelGetRemoteMems` 可枚举 peer **PCIe link（layer=0, protocol=2, hop=1）**，
  首轮 probe 报告可拿到 peer VA 描述符（`p2probe/`、`p2matrix/hccl_*` 结果 JSON）。
- **native hcomm host stage1：FAIL（全部 9/9 native cells）**：`acquire_comm.rc=2`、
  `HcommEndpointGetDescs rc=19 num=8` → `RuntimeError`；AICPU / AICPU_TS / AIV × bare/exchange/explicit 全 FAIL。
- **HCCL channel 写原语：FAIL（3/3 cells）**：engine `acquire_rc=1 "parameter error"`（AICPU/AICPU_TS/AIV 全 false），
  接收端 `nonzero_count=0`、期望 peer 值未出现 → 写未落地；**归因：HCCL channel 引擎获取参数错误**，
  probe 明确 FAIL，不是静默丢数据。
- 矩阵汇总：`p2matrix/matrix.json` **verdict=FAIL, cells=12/12 FAIL, best=null**。
- 证据：`/home/mch/dev/bench-noub/vendor-kernel/{p2probe/,p2matrix/,p2_hcomm_native_probe.py,p2_hccl_pcie_probe.py}`。

## alignment32 探针（待模型级验证；模型级验证与 v13 均按 5 点典型工况）

- 7 卡层内 alignment 探针（`p4/p5align/summary.json`）：arm=256 `layer_ms=2.919` → arm=32 `layer_ms=1.898`
  = **1.54x/层**（`diff256=0, graphdiff=0, graph=True, pass=True`；arm=128 异常为 FAIL，按无效处理）。
- L1 cast 微探针：align 256→64/32 从 `0.4725 ms → 0.0890 ms`（**5.3x**）。
- **结论：待静态 EP 全链路/模型级验证后再采用；本页不写吞吐数字。模型级验证与 v13 数据统一采用 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned），不再使用 17 点扫描口径。**

## 容量溢出事件与 P0 修复方向（P0 修复的模型级验证与 v13 按 5 点典型工况）

- 事件：长 prefill `tokens=512, topk=6 → n=3072`、`world=7`、`C=572` 下 dispatch 溢出（`cnt_max=747`，超 175 行；
  `capacity_overflow=80..175`）；CAP_IMPACT `OVERFLOW_FOUND 22/22`（prefill 99.8%、decode 1.2%）。
  详见根目录 `CORRECTION-20261103-capacity-overflow.md` 与 `megamoe-pcie/p4/g2f/strict*.log`。
- **P0 修复方向（未安装上线）**：按实测 `cnt_max` 分位构**分形状容量表**（`cap_table_v4`：
  `C=min(n, ceil(p9999*1.2)+16)`，未测 n 用 `C/n` 线性插值、缺层用 per-n max）+ P0 分支文件
  （`megamoe-pcie/p0/{mega_moe_pcie.p0.py,mlp.p0.py,model_runner.p0.py}`、`p0_install.sh`/`p0_revert.sh`、manifest）。
  需模型级 parity + 图捕获 + **v13 5 点典型工况**数据验证后才可发布。

## 状态汇总

| 项 | 状态 | 可对外宣称 |
|---|---|---|
| P1 28 核单卡运行/数值 | PASS（已验证） | 可（非性能） |
| P2 HCCL channel/remote mem | 部分可用（可建链/可注册，peer link 可枚举） | 可（非性能） |
| P2 native hcomm host stage1 / 写原语 | FAIL（rc/engine 参数错误，已归因） | 可（缺陷记录） |
| alignment32 优化 | 探针 1.54x/层、5.3x micro（待模型级验证） | **否** |
| 容量溢出修复（P0 cap table） | 方案就绪，未上线 | **否**（v13 后） |

> 版本/数据口径：本页 `STATUS: PRE-V13`。v13 数据到件后由 `deploy/scripts/update_v13_benchmarks.py` 更新
> 根目录数字与 `CORRECTION` 状态，并刷新本页状态行。

## Vendor-kernel P1/P2 交付（2026-11-03，已验证事实 + 最终负结果）

- **P1 交付包**：deterministic tarball \`p1_delivery_20261103.tar.gz\`（sha256 \`ff5a3ad7…\`，51615B/32 files）；
  baseline \`vendor/DeepGEMM-Ascend\` @ \`3a353262…\`；patches 已收录至 \`deploy/patches/vendorkernel/\`
  （0001 \`9a0800a6…\` / 0002 \`5061a598…\` / 0003 合并版 \`bf14cb06…\`），清单见 \`benchmarks/vendor-kernel/p1_delivery_20261103.json\`。
- **cleanroom**：apply PASS、compile small=53432B / overlap=61624B PASS、host build PASS（需 vendor-ep nnopbase）、
  rollback PASS + 回滚后编译 expected FAIL。
- **P1 验收**：\`P1_28CORE_OVERALL verdict=PASS\`（t16 diff=0、t2048 maxabs=1.027e-9、invalid=0、overlap smoke PASS，
  设备 num_sms=28 / vec=56 / dav-3510）。摘要：\`benchmarks/vendor-kernel/P1_VERIFY_SUMMARY.md\`；
  编译检查工具：\`deploy/tools/compile_check_28core.py\`（CI 只做编译检查不需要 vendor-ep；host build 需要）。
- **P2 最终负结果（原样收录）**：\`benchmarks/vendor-kernel/P2_FINAL_NEGATIVE_RESULT_1A4.md\`。
  \`P2_MATRIX verdict=PARTIAL best=None cells=12 crashes=[]\`、\`P2_A_DECISION verdict=FAIL\`：native stage1 6/6 FAIL
  （HcommAcquireComm rc=2 / HcommEndpointGetDescs rc=19）、hccl acquire 3/3 PASS（peer VA magic=0x0f0f0f0f）、
  write 0/3（AICPU SIGSEGV、AIV rc=1 parameter error、AICPU_TS 仅 HcclBuffer）、receive_check 全 0。
  结论：CANN 9.2.1 + 纯 PCIe 公开 API 无法完成单边写+notify 传输层，P2 不启动；P1 交付不受影响。
  3 条 CANN/华为缺口见原文件。

## v13 发布（2026-11-03）

- N=16 prefill 1287.9 tok/s/rank、decode 290.7 tok/s/GPU（18.17 tok/s/user）、TTFT_est 1235 ms；N=32 prefill 1294.2 tok/s/rank、decode 435.8 tok/s/GPU。
- 口径：prefill 动态 per-peer count + invalid 行均衡；decode stat 容量 6σ+16；loud 安全网；环境档 refbench；5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。与 v11 差异：v11 为容量溢出态（prefill 99.8%/decode 1.2% dispatch 溢出），其数字仅历史/不可引用；v13 为修复后安全容量数据，可引用。

## EPLB/容量研究暂停（2026-11-04）

- guard 证实 v13 生产配置 decode 存在真实容量溢出（cap_diag NONCAP n=192 C=73 slack 21；guard_prod 累计溢出 29）。v13 数字不可引用。
- v13.1（安全容量 C=n）已于 2026-11-04 发布：zero overflow、graph 7/7；此前 107027 暂缓已解除。EPLB/容量研究暂停，待设备恢复后先 smoke（overflow=0、graph 7/7）再重测。

## v13.1 发布（2026-11-04）

- N=16 prefill 1288.0 tok/s/rank、decode 240.0 tok/s/GPU（15.00 tok/s/user）、TTFT_est 1247 ms；N=32 prefill 1290.0 tok/s/rank、decode 300.4 tok/s/GPU。
- 口径：安全容量 decode C=n（legacy 容量模式）+ prefill 动态 per-peer + 变长 a2a + invalid 行修复 + loud guard （zero overflow）+ 环境档 refbench fast + 5 点典型工况（N=1,4,8,16,32，variant=5pt_bucket_aligned）。
- EPLB/容量研究恢复条件：v13.1 数据为安全容量 C=n，可引用；后续优化另行立项。
