# ub-mem-ep：950PR（4P+4P Atlas A5 HDK，公开版 HDK 25.7.0）自研 UB_MEM 数据面 EP 算子

本目录是 950PR 一体机上“8 卡跑 EP8 且把板内 UB 真正用起来”的自研 EP 数据面交付物。背景、判定行与踩坑记录见
`docs/PLAN-20261209-ascend-950pr-ub-deploy.md` §4.6–§4.9（v1 起步 + v2 性能重写与图捕获路径）。

## 是什么

- **基线 = 最新 DeepEP-Ascend v1.1（`f5ea3045`，2026-11-27）+ DeepJIT（`c1d103f4`）**。v1.1 的 EP 数据面建在 HCOMM
  jetty 通道（`UBC_CTP`/`UB_RTP`）上，在本机公开版 HDK 上建不起链（`HcclChannelAcquire` 立即 `FAILED_INTERNAL` 或挂起，
  见 PLAN §4.6 表 D/表 F）。
- **`deepep-v11-ub950-fork.patch`**（对 v1.1 的最小改动，9 个文件；v2 起数据面重写）：
  1. `csrc/kernels/comm/hcomm.hpp`：补声明 `HcommChannelGetRemoteMems`（libhcomm 导出、CANN 9.2.1 头未声明）；`UB_MEM`
     端点 `GetListenPort` 失败（rc=5）时回退复用 `UBC_CTP` 端点端口（为 HDK 升级后走 v1.1 原生路径留门）。
  2. `csrc/comm/topology.cpp`：固件不报 CLOS layer-1 时回退拓扑发现（首个 `UBC_CTP` 端点 EID + 物理卡号/4 为板级实例）。
  3. `csrc/ub_ep_probe.hpp`（新）：`ub_ep_acquire`（`HcclCommMemReg` + 按“所有 peer 均有 `UB_MEM` 链路的最高层”建
     `HcclChannelDesc` + `HcclChannelAcquire` + `HcclChannelGetRemoteMems` → 返回 `peer_ptrs`）、
     `ub_copy_segments`/`ub_signal_auto`/`ub_wait_auto` JIT 启动器及 `ub_ep_prewarm`（图捕获前预编译全部内核）、
     `ub_ep_alloc/free/d2d_copy(_async)` 辅助；ABI 说明：为避开 torch_npu 自带旧 HCCL 头与 CANN 头冲突，本 TU 自带 POD 声明
     （`EndpointDesc` 160 B / `CommLink` 464 B / `HcclChannelDesc` 496 B / `CommMem` 24 B，由 `hccl_desc_layout.cpp` 实测）。
  4. `deep_ep/include/deep_ep/impls/comm/ub_copy.hpp`（新）：快速段拷贝 JIT Ascend C 内核。MTE2→UB 双缓冲（2×32 KiB）
     →MTE3 写远端窗口，实测 60–90 GB/s（v1 标量逐字散射 2.2 GB/s 的 27×）；段描述（源行偏移/目标 rank/目标行偏移/行数）
     可留在设备内存，内核用 DCache-bypass 读取，支持图重放时行数随数据变化。另保留 SIMT 512 线程版本（26–31 GB/s）作对照。
  5. `deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp`：`ub_signal_auto_kernel`（从设备端 int64 计数器自增 epoch 并写入各
     peer flag 槽，`WriteGmByPassDCache`）+ `ub_wait_auto_kernel`（轮询本地 flag **单调 `>=`** 期望 epoch，解决流水 epoch
     覆盖导致的漏等挂死）；保留旧标量 `ub_signal/ub_wait/ub_scatter_probe` 供探针回归。
  6. `deep_ep/buffers/ub_ep.py`（新，可读全文见同目录 `ub_ep.py`）：`UBMemEPBuffer` —— EPBuffer 兼容的两级 EP：
     - 板内 4 卡：**`aclrtMalloc`（huge page）对称缓冲**注册到板内 HCCL 子组（交错建组+预热，只建 2 个板内子组）；
       **不可用 torch 缓存分配器的张量充当对称缓冲**（大块 `>~550 MB` 在 HCOMM 端点注册时 `rtSetIpcMemoryName` 失败，
       rc 507899 → `HcclChannelAcquire` rc=2，`ub950-ubmem-smoke-run1-ipcname.log` 留证）；缓冲一次分配：区域 A
       `8·n_max` 行、区域 B `2·n_max` 行、尾部 8 行放 flags + 每源 64B 计数元数据（真模型 5120/2048/6 → 122888 行
       ≈1.32 GB/卡）。
     - 跨板：孪生 rank（`r <-> r^4`）经**调用方 8 卡 EP 组的显式零 split `all_to_all_single`** 交换（2 卡子组 a2a 在本机
       不可用；稀疏全组集合全局有序、无跨层配对竞态；静态路径形状由 T 决定可图捕获；动态路径按精确计数传 split，0 行合法）。
     - **静态 decode 路径（图捕获默认）**：全 device-only，无 `.item/.cpu/nonzero`；稀疏 a2a 定长 n 行；板内
       per-(源,目的) 桶容量 `stat_capacity(2n, 2S, 8σ, +32)`，发送端用 64B 段拷贝发布本步各目标行数、接收端行掩码剔除残留槽；
       `fp8_dispatch` 跳过 bf16 `rx_pad`，只对有效行做 `per_token_cast` 散射进持久 fp8/SF 缓冲；异步 D2D 拉回 + 自动
       epoch 栅栏（无主机同步）。
     - **动态 prefill 路径（eager）**：每层一次板内 4×4 精确计数矩阵（`all_to_all_single`/`all_gather`）→ 动态块前缀偏移，
       任意路由偏斜（如重复长 prompt，N=32 prefill 实测 m_recv≈2.6n）都不再触发 per-dst 桶溢出；MTE 段拷贝 + 自动栅栏 +
       异步拉回；combine 孪生回传复用 dispatch 已知计数（单次 a2a、无计数交换）。
  7. `csrc/python_api.cpp` / `deep_ep/__init__.py` / `setup.py`（导出与 `-lhccl`）。
- **`deepinfer-v138-ubep-integration.patch`**（旧检出 v13.8 的 3 处小改）：`environ.py` 增 `DEEPINFER_UB_EP`；
  `userbuffer.py::allocate_ep` 增 `DEEPINFER_UB_EP` 分支（`from deep_ep import UBMemEPBuffer`）；
  `v4_modules/mlp.py` 把 `DEEPINFER_UB_EP` 与 PCIe 回退同列（dispatch 传 bf16 激活）。
- `run-ub950.sh`（`smoke|metrics|greedy|parity`；`UB950_PROFILE=ubmem` 默认 `DEEPINFER_ENFORCE_EAGER=0` 走图捕获，
  `UB950_UBMEM_EAGER=1` 可回退 eager）、`ub_logprob_parity.py` + `ub950_parity_compare.py`（教师强制逐步 logprob 对照）、
  `ub950_greedy_check.py`、全部探针 `ub_m0*.py`/`ub_m1*`/`ub_m2*`/`ub_m3*`/`ub_bench_v2.py`。

## 部署布局（root@ub950）

| 远端路径 | 内容 |
|---|---|
| `/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950/` | v1.1 fork 工作树（`python3 setup.py build_ext --inplace` 产出 `deep_ep/_C*.so`；`PYTHONPATH` 前置即覆盖环境里旧 `deep_ep`，不覆盖即可回滚） |
| `/home/mch/dev/DeepInfer/` | 旧检出 v13.8（已打 `deepinfer-v138-ubep-integration.patch`；原文件备份 `*.pre-ubep`） |
| `/home/mch/dev/deploy/scripts/run-ub950.sh` | 一键启动器，`UB950_PROFILE=pcie|ubmem` 切换回退/自研 UB 形态 |

重建步骤：`git clone https://github.com/deepseek-ai/DeepEP-Ascend.git && git checkout f5ea3045` → `git submodule update --init third-party/deep_jit`
（本机经 hadoop6 `socks5h://127.0.0.1:1081` US 新节点）→ `git apply deepep-v11-ub950-fork.patch` → `source /home/mch/dev/deepinfer-env-ub950.sh && python3 setup.py build_ext --inplace`
→ 旧检出 `git apply`/手工套 `deepinfer-v138-ubep-integration.patch` → 用本目录 `run-ub950.sh` 替换远端脚本，
并把 `ub950_greedy_check.py`/`ub_logprob_parity.py` 放到旧检出 `examples/`。

## 判定行（证据在 `/hf3fs-jd/data/tmp/ascend-ub950-20261209/`）

| 用例 | 判定行 | 证据 |
|---|---|---|
| `ub_m0_probe.py` 板内 UB 散射（4 卡×2 板） | `UB_M0 verdict=PASS ok_ranks=8/8` | `epdev/ub-m0.log`、`ub-m0-torchbuf.log` |
| `ub_m0b_twin.py` 孪生 P2P | 8/8 正确；919 KB 单向 0.11–1.25 ms（注：2 卡子组 a2a 在本机不可用，M0E 判定） | `epdev/ub-m0b.log`、`ub-m0e.log` |
| `ub_m0c_multisrc.py` 行宽/容量矩阵 | 2048/2112/2560 B 行逐字节精确；2064 B 行尾损坏 | `epdev/ub-m0c-*.log` |
| `ub_m0d_fence.py` epoch 信号/等待 | `UB_M0D verdict=PASS ok_ranks=8/8`（0.04 s） | 见 PLAN §4.7 |
| `ub_m0e_probe.py` 8 卡稀疏 split a2a + 图捕获 + 拷贝/栅栏时延 | `UB_M0E verdict=PASS ok_ranks=8/8`；C=154×5376 bf16 0.102 ms；MTE 段拷贝 60–90 GB/s vs 标量 2.2 GB/s | `epdev/ub-m0e.log` |
| `ub_m0h_remote_dma.py` 远端窗口 DMA | 读回错误（FAIL）→ 判定：远端窗口只能由 AIV/MTE 内核写 | `epdev/ub_m0h_remote_dma.py`（日志见 PLAN §4.9 表 G） |
| `ub_m0i_copy.py` 拷贝内核 + 自动栅栏 + 异步拉回 + 图捕获 | `UB_M0I verdict=PASS ok_ranks=8/8`；无主机同步写→栅栏→拉回 3 轮字节级 PASS；栅栏流水 0.007 ms/epoch | `epdev/ub-m0i.log` |
| `ub_m0j_zero_a2a.py` 零行显式 split a2a | `UB_M0J verdict=PASS ok_ranks=8/8`（`(0,M)` 与单侧非零均正确） | `epdev/ub-m0j.log` |
| `ub_m0k_mte_vis.py` MTE+设备端动态计数+自动栅栏无主机同步 | `UB_M0K verdict=PASS ok_ranks=8/8`（MTE/SIMT 各 5 轮字节级） | `epdev/ub-m0k.log` |
| `ub_m1_ep_correctness.py`（v2 动态路径：1024/64/6/16、7168/256/8/16、**真实维度 5120/416/6/T=8**） | `UB_M1 verdict=PASS ok_ranks=8/8`（worst maxabs 0.0073–0.0088） | `epdev/ub-m1*.log` |
| `ub_m2_static_correctness.py`（v2 静态路径 eager + **NPU graph 重放**；真实维度 5120/416/6/align256/T=4、T=2） | `UB_M2 verdict=PASS ok_ranks=8/8`（worst_err 0.032–0.042；overflow 0/0） | `epdev/ub-m2*.log` |
| `ub_m4_fp8_correctness.py`（v2 动态+静态 fp8 dispatch，真实维度） | `UB_M4 verdict=PASS ok_ranks=8/8`：有效行经 `cast_back` 与 `per_token_cast(expected row)` 逐行全中，psum 两路径一致 | `epdev/ub-m4.log` |
| 真模型冒烟（eager / graph） | `SMOKE_RESULT verdict=PASS ranks=8`（17.762 s / 7.291 s） | `$EV/ub950-ubmem-smoke-{eager,graph}-v2.log` |
| 教师强制 logprob 对照（`run-ub950.sh parity`） | pcie 基线自身两次运行 mean|Δlp|≈0.52、top1 77%；跨 profile≈1.52/66% → 不作严格等价门（首轮失败留证）；正确性以 M1/M2/M4 独立参考对拍为准（PLAN §4.9） | `$EV/ub950-parity-*.log`、`$EV/ub-greedy-diag*.log` |
| 真模型 5 点性能（`UB950_PROFILE=ubmem run-ub950.sh metrics --mode-label graph_ubmem`） | `METRICS_RESULT verdict=PASS mode=graph_ubmem rows=5`；decode N=1/4/8 step 12.99/28.18/38.62 ms（PCIe 基线 13.61/29.85/39.39，快 2–5.6%），N=16/32 53.78/77.92（慢 3.8/11.5%）；Prefill N=4 3222 tok/s/rank（+15.5%），其余 1396–2071（−16~−27%） | `$EV/ub950-ubmem-5pt-v2.json`、`$EV/ub950-ubmem-metrics-v2.1.log` |

## 已知边界（v2）

- 需要两块 4 卡板的对称拓扑（8 卡 = 2×4）；`DEEPINFER_PCIE_EP` 必须为 0；Engram 仍走 `PCIeEngramBuffer`（`DEEPINFER_PCIE_ENGRAM=1`）。
- UB_MEM 远端窗口**只能由 AIV/MTE 内核写**（`aclrtMemcpy` 对 `peer_ptrs` 返回成功但读回不符，M0H）；本地拉回可用
  `aclrtMemcpyAsync`。远端写为 posted，必须配套 `ub_signal_auto`+`ub_wait_auto`（设备端 epoch 单调 `>=`，**不可**用 `==`），
  且内核参数张量与异步操作源数据在调用返回后可能仍被设备读取（当前实现将依赖张量挂在 handle meta 或依赖同流顺序）。
- 行宽必须是 64 字节整数倍（`_row_len` 以 512 B 对齐：hidden=5120→M=5376 bf16=10752 B）。
- 静态 decode 路径按 `stat_capacity(2T·K, 2S, 8σ, +32)` 定长桶，属于统计容量（与旧 `StaticPCIeEPBuffer` 同思路）；设备端
  溢出计数可用 `check_capacity_overflow()` 读回（测试断言为 0），极端路由塌缩仍可能越界；decode 图按 batch bucket 形状
  （1/2/4/8/16/24/32）各捕获一份，依赖各 EP rank 的 decode bucket 与基线一致（同 `StaticPCIeEPBuffer` 前提）。
- 动态 prefill 路径为 eager，含精确计数交换带来的少量 host 同步；容量硬上限 `capA=8·n_max`、`capB=2·n_max`。
- 对称缓冲一次分配 ≈1.32 GB/卡（hidden=5120、max_tokens=2048、topk=6），`allocate_ep` 的 `num_bytes` 属性仍沿用保守
  size-hint 值而非真实分配字节数。
- 数值等价验证必须用固定轨迹的逐位 logprob（`parity`）：本机该模型/NPU 前向自身存在 bf16 归约抖动，即使 pcie 基线
  `temperature=0`/`top_k=1` 连跑两次贪心 token 序列也不一致（证据 `ub-greedy-diag*.log`），不能以贪心 token 逐字相等作判据。
