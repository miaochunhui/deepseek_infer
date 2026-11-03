# 修复清单：让本机 7 卡 950PR 具备运行 DeepInfer EP7 的条件

> 生成：2026-11-01，配合 `HANDOFF_DEEPINFER.md` §14 使用。
> 现状：模型/代码/补丁全部就绪，**仅差 Ascend 软件栈补全与拓扑**。以下每条都给出验证命令。

## 0. 先确认三个症状（root 或普通用户均可先查前两行）

```bash
# A. 经典 HCCL 库缺失（当前只有 v2/hcomm，没有经典 API）
ls -la /usr/local/Ascend/cann-9.2.1/x86_64-linux/lib64/libhccl*.so
nm -D --defined-only /usr/local/Ascend/cann-9.2.1/x86_64-linux/lib64/libhccl_v2.so | grep -c ' T HcclAllReduceV2'   # 期望 >=1
# 当前：libhccl.so 不存在；经典 HcclAllReduce 在任何库都不存在

# B. device 侧 aicpu 内核缺失（HCCL 执行必需）
ls -la /usr/lib64/aicpu_kernels/0/aicpu_kernels_device/0_0/libaicpu_kernels.so
# 当前：目录不存在；device 日志反复报 Load so libaicpu_kernels.so failed

# C. 每卡 TLS 状态不一致（hcomm 建组时校验）
# 驱动错误原文：Value Disable for config "tls" is invalid. Expected: All ranks are consistent.
#                rankList for enabled tls: 0,2,4,6; rankList for disabled tls: 1,3,5
# D. 拓扑无 UB 互联
npu-smi info -t topo     # 当前只有 PHB/SYS，无 UB
```

## 1. Root 修复步骤（按顺序）

1. **完整重装 driver + firmware**（以官方 run 包执行，确保 deviced 侧内核库落地）：
   - 验收：`ls /usr/lib64/aicpu_kernels/0/aicpu_kernels_device/0_0/libaicpu_kernels.so` 存在
   - 验收：`npu-smi info -t health -i 0` 正常
2. **完整重装 CANN**（9.2.1 对应整包，不要只装 toolkit 子包）：
   - 确认 `/usr/local/Ascend/cann-9.2.1/compat/cann-hcomm-compat.tar.gz` 已被官方安装脚本解密展开，
     最终 `lib64/libhccl.so` 出现且导出经典 `HcclAllReduce / HcclAllGather / ...`
   - 确认 950 的 ops 包已安装（`opp/built-in/op_impl/ai_core/tbe/impl` 下不再是只有 ops_oam）
   - 验收：`nm -D /usr/local/Ascend/cann-9.2.1/x86_64-linux/lib64/libhccl.so | grep ' T HcclAllReduce$'`
3. **统一设备 TLS 状态**：让 7 张卡 TLS 全开或全关（安装/清除证书，或关闭该特性），
   否则 `hcomm` 的 `VerifyClusterTlsConsistency` 会拒绝任何跨奇偶 die 的建组。
   - 验收：普通用户跑 `dist.new_group(list(range(7)), backend="hccl")` 不再报 tls
4. **HCCL 执行链路**：确认 `/usr/lib64/aicpu_kernels` 就位后，2 rank `dist.all_reduce(torch.zeros(1).cuda())` 成功
   （当前 5 种 `HCCL_OP_EXPANSION_MODE` 全部失败，证据 /tmp/hm_results.txt）
5. **拓扑**：DeepEP-Ascend 的 EP 路径硬性要求
   - `num_ranks % 2 == 0`（源码 `vendor/DeepEP-Ascend/csrc/kernels/comm/hccl.hpp:79`）；
   - `HcclRankGraphGetLayers` 返回 `num_layers > 1` 且使用 UB 内存通道（Jetties）。
   PCIe-only 的 7 卡单机不满足 → 需要 **8 卡 UB 整机**或 **双节点 EP16**；
   若只能维持 7 卡，则 EP 推理在本栈上不可行。

## 2. 修复后的验收命令（应依次通过）

```bash
source /home/mch/dev/deepinfer-env.sh
cd /home/mch/dev/DeepInfer

# (1) 7 rank HCCL 建组（TLS 已统一 + 经典库已恢复）
python - <<'PY'
import torch, torch.distributed as dist
dist.init_process_group("hccl", rank=0, world_size=1); print("single-rank ok")
PY

# (2) 真实入口（失败点会从 TLS 前移到权重加载）
python examples/offline_inference.py --ep 7 --cp 1

# (3) 吞吐
python examples/benchmark.py --cp 1 --decode_num_requests 64 \
  --context_length 32768 --prefill_batch_size 32768 \
  --non_cached_tokens 4096 --result_jsonl /home/mch/dev/bench-32k.jsonl
```

## 3. 修复后必须做的一件事：回滚 HCCL shim

官方 `libhccl.so` 恢复后，必须撤掉本 session 的兼容 shim，否则会遮蔽官方实现：

```bash
cd /home/mch/dev/deepinfer-lib
cp -P libhccl.so.symlink.bak libhccl.so   # 恢复为原 symlink（指向 libhccl_fwk.so）
# 若官方 libhccl.so 到位：改成指回官方路径即可
```

## 4. 已就绪、修复后无需重做的资产

| 资产 | 路径 | 状态 |
|---|---|---|
| 模型（510,310,549,975 B，sha256 全对） | /home/mch/dev/models/DeepSeek-V4.1-Flash-1017 | 完整 |
| ACL 拷贝层 | /home/mch/dev/DeepInfer/deepinfer/npu_memcpy.py | 已验证 |
| aclnn 原语 shim | /home/mch/dev/DeepInfer/deepinfer/npu_torch_compat.py | 已验证 |
| 权重加载补丁 | deepinfer/hugging_face/weights.py（备份 handoff-patches/weights.py.orig） | 已验证 |
| 入口 shim 安装 | examples/_config.py（备份 handoff-patches/_config.py.orig） | 已验证 |
| vendor wheels | build/ascend-x86_64/vendor-wheels/*.whl | 已构建安装 |
| 显存预算 | EP7 权重 77.1 GiB/卡，剩余 50.9 GiB | 装得下 |
## 5. 追加（2026-11-01 goal round 2）：deep_jit JIT 编译修复（已做，需保留）

deep_jit 调用 `$ASCEND_HOME_PATH/bin/bisheng` 时不含 `--gcc-toolchain`，会用到系统 GCC12 的
`stl_pair.h`，clang15 报 `class member cannot be redeclared`。已把
`/home/mch/dev/cann-x86/bin` 从 symlink 改为实目录，`bisheng` 换成 wrapper（原 symlink 备份
`cann-x86/bin.symlink.bak`），wrapper 自动追加 `--gcc-toolchain=GCC14(已打补丁)`。
**换机/重装后必须重建该 wrapper**，否则 DeepGEMM/DeepEP 的 JIT kernel 编译会失败。

DeepEP 的 EPBuffer 还要求 `num_ranks %% 2 == 0`（源码硬断言）且 `HcclRankGraphGetLayers > 1`（UB 互联），
7 卡 PCIe-only 不满足；即便 4 张同构偶号卡能建组，allreduce 仍在设备侧失败（缺 aicpu 内核）。
## 6. 追加（goal round 3 发现）：CANN 9.2.1 的 HCCL 双栈不可桥接

CANN 9.2.1 同时存在 hcomm（新栈）与 libhccl_v2（旧 V2 栈），两者的 comm 结构互不兼容；
官方经典 `libhccl.so` 就是桥接层，本机缺失。实测：软件 shim 可以让 7 rank 的 V2 init 成功，
但 DeepEP 调用 hcomm 侧 `HcclCommMemReg` 时会直接段错误；单 rank 改走 hcomm 经典 init 也段错误。
**因此必须安装官方 CANN 完整包（恢复 libhccl.so）才能让 DeepEP 路径可用**，任何 shim 都替代不了。

## 7. 追加（root session 2026-11-01）：TLS 已修、UB 硬件封死 EP

### 7.1 已用 root 修复 TLS（保留，勿随意回滚）
```bash
for i in 0 1 2 3 4 5 6; do hccn_tool -s -tls -i $i -enable 0; done
# 验证：7 rank dist.new_group(backend="hccl") 7/7 成功
```

### 7.2 硬件结论：UB 互联 DOWN，EP 推理不可行
```bash
hccn_tool -g -ub_connect -i 0..6   # 全部 DOWN
ip -br link                        # 无 UB netdev；网卡 NO-CARRIER
npu-smi info -t topo               # 仅 PHB/SYS
```
DeepEP-Ascend README 要求 "UBMEM connectivity and UBC_CTP/URMA channels"；
源码硬断言 num_ranks % 2 == 0 且用 rank-graph layer 1 的 UBMEM 通道。
→ **需要 UB 互联的整机**；本机 4 卡 PCIe 部署不具备。

### 7.3 CANN 安装缺 libhccl.so（官方 hccl_test 也需要）
```bash
find / -xdev -name libhccl.so          # 空
grep -n "lhccl" /usr/local/Ascend/cann-9.2.1/tools/hccl_test/Makefile   # -lhccl -lhcomm
```
本机安装介质（/root）不含提供 libhccl.so 的包；compat 包为加密格式未被安装器解密。
需从华为获取**完整 CANN 9.2.1 包**（含经典 HCCL 兼容层与 950 ops）或成套重装。

## 8. 追加（goal round 4）：compat 包解密方法 + UB 硬件结论

### 8.1 CANN compat 包解密（已验证）
格式：0xAA55AA55 头 + 偏移 8448 开始的 gzip 流；内容为 HCCP/HCCD/TSCH/UDF 运行时兼容层，**不含 libhccl.so**。
```bash
tail -c +8449 /usr/local/Ascend/cann-9.2.1/compat/cann-hcomm-compat.tar.gz | gunzip -c > inner.tar
```

### 8.2 UB 硬件结论（root 级证据）
7 个 Huawei d806 PCI 设备；`hccn_tool -g -ub_connect` 全 DOWN；无 UB netdev、无光模块、dmesg 无 UB 日志；
`npu-smi info -t sio-info` 全零。DeepEP-Ascend 明确要求 UBMEM/UBC_CTP/URMA 通道 → **本机无法跑 EP 推理**。

### 8.3 要完成目标需要什么
1) 支持 UB 互联的 950 机型（4 卡 UB 组或 8 卡整机）；或
2) 若只需 HCCL 通信能力：华为完整 CANN 9.2.1 包（含经典 libhccl.so、950 ops），配合本机已有的 TLS 修复；
   但仍无法运行 DeepEP 的 EP all-to-all（缺 UB）。

## 9. 2026-11-01 12:0x：安装 950-ops 包后 HCCL 恢复（已验证）

缺的不是 toolkit，而是 **Ascend-cann-950-ops_9.2.1_linux-x86_64.run**（本机 /root/cann 已有，未安装）。
安装后可获得 libhccl.so + 950 ops：
```bash
bash /root/cann/Ascend-cann-950-ops_9.2.1_linux-x86_64.run --install --quiet
# 或从官方 OBS 下载 x86_64 版：
# https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-950-ops_9.2.1_linux-x86_64.run
```
验证：7 rank dist.new_group(hccl)+allreduce 成功（结果 7.0）；torch 原生 aclnn ops 可用。

剩余唯一阻塞：**硬件 UB 互联缺失**（hccn_tool -g -ub_connect 全 DOWN；DeepEP 要求 UB_MEM/UBC_CTP 链路），
EP 推理需换 UB 机型。

## 10. 2026-11-01 round 6：全 CANN 栈下真实入口复现结果

`python examples/offline_inference.py --ep 7 --cp 1` 现可完成：tokenizer → init_parallel_groups（7/7 rank 成功）→ 进入权重加载；
首个失败为 DeepEP 断言：
```
RuntimeError: Assertion exception (vendor/DeepEP-Ascend/csrc/kernels/comm/hccl.hpp:85): num_ranks % 2 == 0
# 6 rank 时前移至 hccl.hpp:90: num_layers > 1（UB 层缺失）
```
→ 软件栈（CANN/ops/aclnn/HCCL）已全部可用；**唯一缺口是硬件 UB 互联**（7 卡奇数 + 无 UB 链路）。
要完成目标：换支持 UB 的机型，或提供 6/8 卡且 UB 可用的整机。
