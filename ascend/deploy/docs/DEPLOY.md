# DSv41f 在昇腾 950PR 上的部署方案（技术与流程）

> 依据：2026-10-31 → 2026-11-01 在 123.207.203.54（7×Ascend 950PR 开发机）的实机执行记录。
> 本文件只写**已验证**的事实；未验证的都标注"未验证"。

## 1. 目标架构

- 交付形态：**单机 8×Ascend 950PR（带 UB 互联）** 上运行 DeepInfer 的 EP8 离线推理并测 prefill/decode 吞吐。
- 现有开发机：7×950PR、PCIe 拓扑、UB 全 DOWN；软件栈已打通，可做 HCCL/单卡算子与部署演练，但
  DeepEP（MoE dispatch/combine）不可用 → **EP 推理未跑通**。
- 两种机器共用同一套部署件；差异只在 EP/CP/DP 参数与硬件检查（UB）。

## 2. 软件栈（已验证版本）

| 组件 | 版本 |
|---|---|
| OS / 内核 | openEuler 24.03 LTS-SP4 / 6.6.0 |
| 驱动 / 固件 | 25.7.rc1.12 / 7.0.9.201.200 |
| CANN | 9.2.1（toolkit） |
| 950 ops | Ascend-cann-950-ops 9.2.1（**关键**：提供 libhccl.so 与 950 内置算子） |
| Python / torch / torch-npu | 3.12.16 / 2.13.0+cpu / 2.13.0rc1 |
| DeepInfer | commit 5537415 + 本仓 patches |
| vendor | DeepEP-Ascend / DeepGEMM-Ascend / FlashMLA / DeepSelect（本机源码构建） |

## 3. 部署流程（换机照做）

1. **硬件前置检查**：`hccn_tool -g -ub_connect -i 0..N` 必须全 UP；`npu-smi info -t topo` 应出现 UB 链路。
   不满足就不要继续（这是本机 7 卡无法跑 EP 的唯一原因）。
2. 安装驱动 + 固件（同版本 run 包）→ 装 CANN toolkit 9.2.1 → **补装 Ascend-cann-950-ops 9.2.1**。
   验收：`ls ${CANN}/x86_64-linux/lib64/libhccl.so` 存在；`opp/built-in/op_impl/ai_core/tbe/impl` 有
   ops_math/ops_nn/ops_cv/ops_transformer 等。
3. 创建 venv 并安装 torch/torch-npu 与 requirements-ascend.txt；安装 DeepInfer（本仓 patches 覆盖后）。
4. 构建 vendor：DeepEP-Ascend、DeepGEMM-Ascend、FlashMLA（需 cxx-dispatch：.cpp 用 GCC14 g++、
   .asc 用 bisheng；本机做法见 `patches/cxx-dispatch.sh`）、DeepSelect。
5. 应用补丁（见 `patches/`）：
   - `weights.py.diff`：HF 权重加载改为 CPU 读取 + ACL 直拷贝（缺 ops 场景的兜底；950-ops 就位后仍可用）；
   - `_config.py.diff`：ACL shim 默认关闭（`DEEPINFER_ACL_COMPAT=1` 才启用）；
   - `npu_memcpy.py` / `npu_torch_compat.py`：ACL 直拷贝与 torch 原语 shim（历史兼容，可不用）；
   - `bisheng-wrapper.sh`：deep_jit JIT 编译强制 `--gcc-toolchain=GCC14`；
   - `libhccl_shim.c`：历史 HCCL 兼容层（950-ops 补装后**已禁用**，仅留档）。
6. 模型：用 `tools/download_model.py` 断点续传（48 shard，510,310,549,975 B），
   `scripts/verify-model.py --sha256` 与 ModelScope 清单对照。
7. 验收：`scripts/verify-env.py`、`scripts/verify-hccl.py --ranks N`、`scripts/run-smoke.py --ep N`；
   最后 `examples/benchmark.py` 出 jsonl。

## 4. 已解决的问题（本机实测）

| 问题 | 处理 |
|---|---|
| 缺 950 ops / libhccl.so | 补装 Ascend-cann-950-ops 9.2.1（含 cann-hccl 子包）；之后 7 rank allreduce = 7.0 |
| 多卡建组 TLS 一致性失败 | `hccn_tool -s -tls -i N -enable 0` 统一关闭（偶号卡原本有证书，奇号卡没有） |
| aclnn 缺 ops 时权重加载不可用 | ACL 直拷贝补丁（npu_memcpy + weights.py）；950-ops 就位后原生 aclnn 已可用 |
| deep_jit JIT 编译失败（clang15 vs GCC12 头） | `cann-x86/bin/bisheng` 包装器强制 GCC14 工具链 |
| deep_jit 找不到 adv_api | `ASCEND_HOME_PATH=/home/mch/dev/cann-x86`（aarch64-linux 兼容前缀） |
| 经典 HCCL API 缺失（历史） | 曾有 `libhccl.so` shim（49 API → v2/hcomm）；950-ops 补装后官方库可用，shim 禁用 |

## 5. 当前阻塞（源码级证据）

- `hccn_tool -g -ub_connect` 7/7 DOWN；无 UB netdev / 光模块 / dmesg 日志；rank graph 仅 1 层。
- DeepEP-Ascend：
  - `csrc/comm/handle.hpp`：`EP_HOST_ASSERT(has_ubmem and "Ascend currently requires direct UBMEM connectivity to every peer")`
  - `csrc/kernels/comm/hccl.hpp:85,90`：`num_ranks % 2 == 0`、`num_layers > 1`（layer 1 = UBMEM 通道/Jetties）
- 结论：EP 推理需 UB 机型；7 卡奇数 rank 亦不满足。**换机前不要承诺吞吐数字。**

## 6. 换机参数建议

- 8 卡：EP8 / CP1 / DP8（官方 CI 为 EP16/CP8 多节点，未验证单机 8 卡；以本仓 ACCEPTANCE 逐条验收决定）。
- 显存：模型 475.2 GiB 权重；EP7 均摊 77.1 GiB/卡；EP8 更低，留出 KV/激活余量。
- 若 OOM：按顺序尝试 Engram 放 CPU（改 environ.py 的强制 GPU 逻辑）、降 context/batch、再考虑更多卡。

## 7. 回滚

- 补丁：`git -C DeepInfer checkout -- deepinfer/hugging_face/weights.py examples/_config.py`；
- ACL shim：保持默认关闭；需要时 `DEEPINFER_ACL_COMPAT=1`；
- HCCL shim：把 `deepinfer-lib/libhccl.so.shim-disabled` 改名回 `libhccl.so` 即可恢复（不推荐，除非再次缺库）；
- TLS：偶号卡 `hccn_tool -s -tls -i 0/2/4/6 -enable 1` 可恢复（奇号卡无证书）。
