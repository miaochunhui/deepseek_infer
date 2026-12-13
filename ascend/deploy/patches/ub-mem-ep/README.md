# ub-mem-ep：950PR（4P+4P Atlas A5 HDK，公开版 HDK 25.7.0）自研 UB_MEM 数据面 EP 算子

本目录是 950PR 一体机上“8 卡跑 EP8 且把板内 UB 真正用起来”的自研 EP 数据面交付物。背景、判定行与踩坑记录见
`docs/PLAN-20261209-ascend-950pr-ub-deploy.md` §4.6–§4.9（v1 起步 + v2 性能重写与图捕获路径）、§4.11（v2.2 N=1 decode
专项优化：逐步直接计时、理论上限、A/B、正确性门、反证与发布记录）、§4.12（v2.3 遗留 ROI：段拷贝交错、AIVEC 334 根因与
DP 图形状安全、五点同表重测）、§4.13（v2.4-C1 静态 decode T>1 fast_tn）与 §4.14（v2.4-C2 动态 prefill/TTFT fast_dyn、
生产部署与服务验收）。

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
- **`deepep-v11-ub950-fork-n1opt-20261210.patch`**（v2.2 增量，应用在 v2.1 生产 fork 之上；3 个文件）：
  1. `deep_ep/include/deep_ep/impls/comm/ub_ep_t1.hpp`（新，11 个 DeepJIT Ascend C 内核，全文可读同目录 `ub_ep_t1.hpp`）：
     T=1 静态 decode 的 dispatch/combine 元数据与行拷贝全部落到设备端——`dispatch_prep/meta/copy/recv_meta`、
     `combine_pack/prep/twin/final`、`gather_rows/scatter_rows/dispatch_push`；多输出元数据在 UB 合并后单次 MTE3 写回，
     `scatter_rows` 带 `row_limit` 跳过无效行，`dispatch_push` 合并 push 与 counts 发布；均图捕获安全（无主机同步）。
  2. `csrc/ub_ep_probe.hpp`：上述内核 JIT 启动器 + prewarm。
  3. `deep_ep/buffers/ub_ep.py`（全文可读同目录 `ub_ep.py`）：T=1 fast 分支（`UB950_EP_FAST=0` 回退旧静态路径；
     适用 `T==1, E_r<=128, S<=8, m_recv<=128, m_recv%4==0, H<=16384, H%16==0`）、psum 输出改为 DeepGEMM/tile_kernels
     的「aligned_start+valid_count」契约（有效行尾，三路径：fast SIMT recv_meta / 静态 / 动态）、持久侧流 +
     `combine_begin()/combine_end()` 多流 API（`UB950_EP_OVERLAP=0` 回退单流 `combine()`；256 对 fork/join event 环）。
- **`deepgemm-n1opt-20261210.patch`**（DeepGEMM-Ascend 4 个文件）：`csrc/jit/jit.hpp` `kMkAlignment` 256→64；
  `csrc/jit_kernels/heuristics.hpp` m-grouped `block_n` 上限取 `min(block_cap, L0C/block_m, align(n))`（避免缩小
  block_m 后 N 方向并行度跌破 28 AIC）；`deep_gemm/tilelang_ops/hc_prenorm.py` 行循环改 `actual_aiv_num_tokens`
  （decode M=1 不再跑 64 行）且 deterministic 路径固定 `splits=min(aic, hidden_blocks, 10)` 的整除约数（batch-invariant，
  K=20480→10 splits；非 deterministic 单 token-block 路径保留最大约数规则）；`tests/generators.py` m-grouped 测试
  `alignment` 改为运行时 `deep_gemm.get_mk_alignment_for_contiguous_layout()`（修测试硬编码 256 与运行期 64 不一致）。
- **`deepinfer-engram-fetch-mixedt-20261210.patch`**（DeepInfer 1 个文件 `deepinfer/pcie_engram.py`，生产恢复时发现的
  **既有**缺陷修复，基线 11:30 已复现）：根因是 **DP attention 各 rank 同一步 prompt token 数 T 可以不同**——售卖服务
  对纯文本请求沿用上游 `LLM._add_request` 注入空 `multi_modal_data` dict，`csrc/engine/pybind_sequence.cpp:35`
  `schedulable = multi_modal_data.is_none()` 使请求初始不可调度，须等异步 multimodal worker 经 `llm_engine.step()`
  的 `multi_modal_fetch()`（在 `schedule()` 之后）调 `set_schedulable()`；8 个 DP rank 各自独立调度，NORMAL 引擎 ANY
  投票（生产 `PREFILL_ANY_ATTEMPT_INTERVAL=1`）触发 prompt 步时，部分 rank 做真实 prefill（同毫秒 trace 实测 T=9），
  其余 rank 陪跑空 prompt 占位（T=1、`input_ids=[0]`、`is_prompt=True`）。`PCIeEngramBuffer.fetch`（prefill 走的 host
  oracle 路径）原先假设各 rank T 相同：Round2 `meta` all_gather 输入长度 `num_layers*T*entries*3` 随 T 变化
  （432 vs 48 int32），同一 HCCL collective 形状错配污染 meta/counts，`max_served` 偏小导致 weight/SF slot
  `index_copy_`/copy 越界，表现为 NPU `ScatterUpdate` aivec error 341 → 507035（11:30 基线 v2.1 与 15:17 v2.2 同签名；
  15:28/15:47 rank 级 trace 实测 T=9/T=1 混合）。初版 `deepinfer-engram-fetch-sync-20261210.patch` 误归因为 HCCL
  流同步竞态（显式同步+断言后仍在首请求失败，已废弃删除；HCCL 微基准 `hccl_gather_probe.py` 8 rank×8 模式全对）。
  修复：Round1 固定 `[1]` int32 token 数 all_gather 得全组 `T_max`；Round2 各 rank metadata 尾部补
  `num_layers*num_entries*(T_max-T)` 行 `owner=-1` 到 `T_max` 再 all_gather；counts 由 `meta_all` 单一真源推导
  （去掉独立 counts collective）并保留 owner/row/slots 越界断言。验证：8 rank NPU 混-T 测试
  `ub_engram_fetch_mixed_t_test.py` 6 用例/9 调用 8/8 PASS `maxdiff=0`（含生产 9/1 split 与换位、T=1..8、TMA/非 TMA SF、
  bf16、全 `-1` rank、uniform T=1 graph-safe 对照、T=16）；既有 host oracle vs `fetch_graph_safe` parity 8 rank 7/7
  `maxdiff=0`。仅改 eager prefill host-fetch 路径，decode `fetch_graph_safe` 图捕获路径未改（N=1 decode 性能口径不受
  影响）；但 `fetch_graph_safe` 按各 rank 自身 decode graph size 发起静态交换，售卖服务 `max_num_seqs=1` 时全 rank
  图尺寸恒 1，将来开批前需先保证 decode graph size 跨 engram group 一致（已知边界）。
- **`deepinfer-n1opt-20261210.patch`**（DeepInfer 3 个文件）：`v4_modules/mlp.py` 在 `ep_buffer` 有 `combine_begin`
  时先发 combine 侧流工作再跑主共享专家、最后 `combine_end` 汇合（无该方法自动回退，CUDA/PCIe 不受影响）；
  `v4_modules/hc.py` NPU T=1（`default_n_splits()==1`）走单个 SimdVF 融合核 `mhc_reduce_split_sinkhorn_t1`
  （reduce_rmsnorm + split_mixes + sinkhorn 三合一，`DEEPINFER_N1_FUSE_MHC=0` 回退原算子链）；
  新增 `layers/tilelang_ops/asc/mhc_fuse_t1.py`（2.60 µs/调用，探针 d_comb=5.96e-8；仅适配本模型 mhc_mult=4/hc_dim=24）。
- **`deepep-ub-copy-roi-20261210.patch`**（v2.3 ROI-2，应用在 v2.2 生产 fork 之上；2 个文件）：
  1. `deep_ep/include/deep_ep/impls/comm/ub_copy.hpp`：MTE 段拷贝内核保持 2×32 KiB UB 暂存，改为**按段轮转交错**
     发块（原实现把每段顺序发完才换段，只在单条目的上打满；交错后同时驱动各板内目标）。M0I 微基准：R=12288 行
     2.1752 ms / 60.7 GB/s → **1.0503 ms / 125.8 GB/s（2.07×，字节级 exact=True）**，R=1024 87.5→117.8 GB/s，
     R=4096 62.1→124.1 GB/s；试验 2×64 KiB 版无额外收益（125.7 GB/s），保持原占用。
  2. `deep_ep/buffers/ub_ep.py`：① 动态 prefill dispatch 的板内接收拉回由 4 段 `ub_ep_d2d_copy_async` 循环合并为 1 次
     （源区间连续）；② 动态 combine 回程拉回同样由 4 段循环合并为 1 次（区域 B 处理块连续 `[0,R)`）；不改容量/累加口径。
- **`deepinfer-engram-graph-shape-20261210.patch`**（v2.3 ROI-3，应用在 mixed-T 补丁后的基线之上；3 个文件）：
  - `pcie_engram.py::fetch_graph_safe`：`set_config(graph_shape_guard=...)` 新增固定形状 `[world]` token 数握手
    （int32 all_gather + 比较计数落设备端 `_shape_mismatch_count`，无 host 同步），`graph_safe_counters()` 暴露
    `shape_mismatch`；`engram.py` 以 `graph_shape_guard = max_num_seqs > 1` 推导并经 `userbuffer.py::allocate_engram`
    透传，保证生产 `max_num_seqs=1` 零额外开销。正控测试 `ub_engram_graph_hetero_test.py --mode positive`
    （共识最大 T + -1 补齐 + NPUGraph 捕获/重放、各 rank 本地真实 token 不同）：8/8 PASS `maxdiff=0`、`shape_mismatch=0`；
    负控 `--mode negative`（跳过共识、各 rank 各自捕获异构 T 图）：8/8 触发 `shape_mismatch_detected=2/case`，
    `ENGRAM_GRAPH_HETERO_NEG verdict=FAIL(reproduced)`（首轮负控为静默数值损坏 `maxdiff≈13094`，留证）。
- **`deepinfer-dp-graph-consensus-20261210.patch`**（v2.3 ROI-3，2 个文件）：
  - `worker.py` 新增 `dp_graph_consensus_total_q`：仅当捕获了多张 decode 图（`batch_sizes>1`，即
    `max_num_seqs>1`）时，在每个 decode 步之前对 DP 组做 max 共识（gloo/HCCL all_reduce），返回共识 `total_q`；
    `model_runner.py::prepare_input` 以 `graph_min_total_q` padding 到共识图桶并广播 driver `graph_size` 给 CP follower，
    保证图捕获的 engram/EP 集合通信形状跨 DP rank 一致。生产 `max_num_seqs=1`（单图桶）完全短路，零开销。
    离线 8 rank gloo 测试 `deepinfer_dp_graph_consensus_test.py`：
    `DEEPINFER_DP_CONSENSUS_TEST verdict=PASS ranks=8/8 cases=4`（含 placeholder local_q=1 映射同桶）。
  - `ub_ep.py`（同文件另含 ROI-3 防御修复）：新增设备端 `_bad_meta` 计数与越界掩码——静态 T=1 fast 分发先校验
    `dst_raw=lex//E_r ∈ [0,S)` 再进 `hist.scatter_add_`（越界行落入 padding 桶并计数），静态 T>1 校验 `lex<E_half`，
    动态路径校验 `lex ∈ [0,E_half)`，动态/孪生 combine 对 `out_slot` 加 `[0,T)`/`[0,n)` 掩码；
    `check_capacity_overflow()` 返回/断言 `bad_meta`，`reset` 一并清零。
- **`deepinfer-v138-ubep-integration.patch`**（旧检出 v13.8 的 3 处小改）：`environ.py` 增 `DEEPINFER_UB_EP`；
  `userbuffer.py::allocate_ep` 增 `DEEPINFER_UB_EP` 分支（`from deep_ep import UBMemEPBuffer`）；
  `v4_modules/mlp.py` 把 `DEEPINFER_UB_EP` 与 PCIe 回退同列（dispatch 传 bf16 激活）。
- `run-ub950.sh`（`smoke|metrics|greedy|parity`；`UB950_PROFILE=ubmem` 默认 `DEEPINFER_ENFORCE_EAGER=0` 走图捕获，
  `UB950_UBMEM_EAGER=1` 可回退 eager）、`ub_logprob_parity.py` + `ub950_parity_compare.py`（教师强制逐步 logprob 对照）、
  `ub950_greedy_check.py`、全部探针 `ub_m0*.py`/`ub_m1*`/`ub_m2*`/`ub_m3*`/`ub_bench_v2.py`、
  `ub_engram_fetch_mixed_t_test.py`（8 rank 混-T engram fetch 正确性门）、`ub_engram_graph_hetero_test.py`
  与 `deepinfer_dp_graph_consensus_test.py`（v2.3 DP 图形状一致性正/负控与共识单元测试）。

## 部署布局（root@ub950）

| 远端路径 | 内容 |
|---|---|
| `/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950/` | v1.1 fork 工作树（**v2.4 已部署，2026-12-12 22:08–22:22 +08**：C1 fast_tn + C2 fast_dyn 三文件，ub_ep sha `cb178a70…`、probe `2d13fda7…`、tn.hpp `399f7b1a…`、重建 `_C.so` sha `755caa8e…`；部署前备份 `/home/mch/dev/backup/n4opt-20261211/pre-main-deploy-20261212/`；`python3 setup.py build_ext --inplace`/`bash develop.sh` 产出 `deep_ep/_C*.so`；`PYTHONPATH` 前置即覆盖环境里旧 `deep_ep`，不覆盖即可回滚） |
| `/home/mch/dev/DeepInfer/` | 旧检出 v13.8（已打 `deepinfer-v138-ubep-integration.patch` + `deepinfer-n1opt-20261210.patch` + `deepinfer-engram-fetch-mixedt-20261210.patch` + v2.3 的 `deepinfer-engram-graph-shape-20261210.patch` + `deepinfer-dp-graph-consensus-20261210.patch`；原文件备份 `*.pre-ubep`/`*.pre-n1opt-*`/`pcie_engram.py.pre-engramfix`/`pre-mixedtfix` 与 `/home/mch/dev/backup/roi-20261210/`） |
| `/home/mch/dev/DeepGEMM-Ascend-n1opt/`（实验）与 `/home/mch/dev/deepinfer-env/lib/python3.12/site-packages/deep_gemm/`（生产实际导入） | `deepgemm-n1opt-20261210.patch`：`csrc/jit/jit.hpp`、`csrc/jit_kernels/heuristics.hpp`、`deep_gemm/tilelang_ops/hc_prenorm.py`、重建后的 `_C*.so`（DeepGEMM 生产走 site-packages，回灌后需 `cmp` 校验与 fork 一致） |
| `/home/mch/dev/deploy/scripts/run-ub950.sh` | 一键启动器，`UB950_PROFILE=pcie|ubmem` 切换回退/自研 UB 形态 |

重建步骤：`git clone https://github.com/deepseek-ai/DeepEP-Ascend.git && git checkout f5ea3045` → `git submodule update --init third-party/deep_jit`
（本机经 hadoop6 `socks5h://127.0.0.1:1081` US 新节点）→ `git apply deepep-v11-ub950-fork.patch` →
`git apply deepep-v11-ub950-fork-n1opt-20261210.patch` → `git apply deepep-ub-copy-roi-20261210.patch` →
`git apply deepep-v11-ub950-fork-n4opt-20261212.patch`（v2.4-C1）→
`git apply deepep-ub950-fork-n4opt-c2-20261212.patch`（v2.4-C2）→
`source /home/mch/dev/deepinfer-env-ub950.sh && bash develop.sh`（或
`python3 setup.py build_ext --inplace`）→ 旧检出套 `deepinfer-v138-ubep-integration.patch` + `deepinfer-n1opt-20261210.patch` +
`deepinfer-engram-fetch-mixedt-20261210.patch` + `deepinfer-engram-graph-shape-20261210.patch` +
`deepinfer-dp-graph-consensus-20261210.patch` →
DeepGEMM 套 `deepgemm-n1opt-20261210.patch` 并 `bash develop.sh`，把 `_C*.so`/`include/**`/`csrc/jit/{jit.hpp}`/
`csrc/jit_kernels/heuristics.hpp`/`tilelang_ops/hc_prenorm.py` 同步进 site-packages `deep_gemm`（或直接在 site-packages 环境装该 fork；
注意 vendor 头与 site-packages 存在 `asc_assert.h` 差异，需保持一致）→ 用本目录 `run-ub950.sh`、
`run-ub950-api.sh`/`ub950_openai_server.py` 替换远端脚本，并把 `ub950_greedy_check.py`/`ub_logprob_parity.py` 放到旧检出
`examples/`，`ascend/deploy/scripts/experiments_pcie_metrics.py` 放到 `examples/`。

## N=1 decode 专项优化（v2.2，2026-12-10；详见 PLAN §4.11）

**口径纠正**：此前公开的 N=1「12.99 ms/step ≈ 77 tok/s」与五点表均来自旧 `experiments_pcie_metrics.py` 的 margin 差分
`(median(out=1+K) − median(out=1))/K`，受每步调度占位步与 harness 固定开销噪声污染，是**伪影**；同模型引擎日志、
API 实测与逐步直接计时都对不上该值。v2.2 起脚本改为直接驱动 `engine.step()` 逐步墙钟：prefill = `max_tokens=1` 运行中到
最后一个产出步为止的全部 step 墙钟之和（覆盖长 prompt 分块预填）；decode = `max_tokens=1+K` 运行中全部 N 路输出
`num_output_tokens>=2` 的 step 墙钟中位数；显式 pin `DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1`、
`DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1`、`DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`（与 NORMAL 引擎默认/售卖服务一致；
同脚本设 0 实测慢 0.81–0.87 ms/步，首轮误设 0 的记录见 PLAN §4.11）、`nextn=0`、`eplb=0`。

表 N1：优化项 A/B（同 harness `run_profile_n1.sh` 直接 `engine.step()` 中位数，N=1，表内为当轮累计状态；单次新增收益可跨行近似）

| 累计状态 | 中位步长 ms（run2） | tok/s | 相对上一行 | 证据（`/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`） |
|---|---|---|---|---|
| 基线 v2.1（align256，torch 胶水 EP） | 38.1136（37.8084） | 26.24 | — | `profile_n1.json`、`trace_n1.kernel_details.csv` |
| + fast T=1 EP 路径（dispatch+combine 设备端内核） | 26.4173（26.4113） | 37.85 | −11.70 ms | `profile_n1_fast2.json` |
| + DeepGEMM align64（block_n cap） | 23.2506（23.0288） | 43.01 | −3.17 ms | `profile_n1_align64.json` |
| + psum 有效行契约修正（aligned_start+valid_count） | 21.2702（21.2642） | 47.01 | −1.98 ms | `profile_n1_psumfix.json` |
| + hc_prenorm 有效行循环修复 | 20.7205（20.7904） | 48.26 | −0.55 ms | `profile_n1_hcsplit.json` |
| + combine 侧流与 shared expert 多流重叠 | 20.0101（19.8343） | 49.97 | −0.71 ms | `profile_n1_overlap.json` |
| + deterministic hc split=10 与 dispatch gather/scatter/push 融合 | 19.2904（19.3912） | 51.84 | −0.72 ms | `profile_n1_dispopt.json` |
| + 元数据 UB 打包单次 MTE3、scatter 跳过无效行 | 19.0160（18.9956） | 52.59 | −0.27 ms | `profile_n1_metapack.json` |
| + mHC T=1 三合一 SimdVF 融合核 | 18.7214（18.8099） | 53.41 | −0.29 ms | `profile_n1_mhcfuse.json` |
| **生产组件回灌后复测**（site-packages DeepGEMM + 生产 UB fork + DeepInfer） | **18.6951（18.8193）** | **53.49** | 与实验口径一致 | `prod_gates/prod_profile_n1.json`、`prod_gates/prod_profile.log` |

五点同表口径（脚本 `ascend/deploy/scripts/experiments_pcie_metrics.py`：短 prompt、K=16、repeats=3、`max_num_seqs=32`、显式 ZOS=1）下 N=1 = **19.5839 ms（51.06 tok/s）**，同口径 PCIe 回退 33.3136 ms（快 41.2%）；`--max-seqs 1` 复测 19.515 ms，确认批图数量/`max_num_seqs` 无影响；同脚本 ZOS=0 比 ZOS=1 慢 0.81–0.87 ms/步（脚本首版误设 ZOS=0 得 20.39 ms 的首轮 JSON 保留为失败证据）；profile（较长 prompt、K=33）与五点短 prompt/K=16 的剩余 ~0.7–0.85 ms 差异归因 harness/prompt/K。完整五点表与口径见 PLAN §4.11 表 L。

理论上限（第一性原理）：每 token 每卡必读复制权重约 8.22 GB（attention 40L 5.15 GB + shared 1.42 GB + router/HC/norm ~0.33 GB +
lm_head 1.324 GB；routed 专家按激活 top6 仅 ~14–56 MB/卡/步），HBM 下界 8.22 GB / 1.6 TB/s = **5.14 ms**，按实测 stream
copy 1.45 TB/s 为 **5.67 ms**；基线 38.11 ms 为 SOL 的 6.7–7.4×，最终 18.70 ms 为 2.72–3.01×（SOL%≈27–30%），剩余差距主要是
小消息/Fence 等待与逐层小内核延迟，不是 HBM 带宽打满（方法参考 deep-kernel-agent 的 SOL 分解与 950 wiki：L2 128 MiB、
MTE2 128 B/clk、kernel 固定头尾 2–3.5 µs、冷/热 L2 双口径）。

**反证 / 首轮失败（全部留证，不隐藏）**：
- `DG_CFG_L2B=1`（GEMM B 改 NORMAL_FIRST_VICTIM）：全模型 21.6430 ms（run2 21.9859），比不改的 20.7205 ms **慢 0.92 ms** → 不采纳；
  单形状 dense sweep 的 2.2× 提升是 20 次重复调用命中 128 MiB L2 的伪影（`$B/dg_dense_sweep.log`，远端 bench 目录）。
  `block_k=512` 单改无效。
- mHC prenorm 拆 20 splits 仅在非 deterministic 路径有效；DeepInfer 在 NPU 恒开 `use_deterministic_algorithms(True)`，故生产固定
  splits=10（与 M 无关、batch-invariant，M=1/7/128 正确性且 M=1 vs M=7 row0 逐位相等；`hc_prenorm_probe4.py`）。
- mHC 融合首版标量单线程版正确（d_comb=5.96e-8）但 ~10.2 µs/调用（AIV 标量访存 ~30 ns/次）→ 改 SimdVF 寄存器版 2.60 µs。
- `swiglu_probe` 首版把 host 发射等待算进设备时间（显示 65–85 µs）；改为 graph 内 20 次调用后 aligned_end 45.6 µs vs
  DeepGEMM reference valid-end 5.9 µs，才定位 psum 契约问题。
- 官方 DeepGEMM m-grouped 测试首轮 FAIL（`transform_sf.hpp:21 Assertion ...`）：测试 `GemmTestDesc.alignment` 硬编码 256 与运行期 64
  不符，改运行时取值后 dequant/fp8/bf16 三套全 PASS；首轮失败日志与原测试备份保留。
- `ub_ep_t1.hpp` 首轮 SIMT 编译失败（非 `simt_callee` 辅助函数 + `__ubuf__` 强转缺地址空间）→ 修复后 M5 PASS；M5 首轮失败 1 次为
  环境缺 `MASTER_ADDR/MASTER_PORT`，另 1 次为测试脚本 fp8 切片起点用错（测试 bug，均留证）。
- 贪心 token 逐位相等不能当判据：模型/NPU 自身两次运行即不同（PLAN §4.9 留证），正确性以独立参考算子门（下）为准。

表 N2：v2.2 正确性门（全部 8 卡实测）

| 门 | 判定行 | 证据 |
|---|---|---|
| DeepGEMM 官方 m-grouped（dequant/fp8/bf16） | 3/3 `OK (m=33664, n=4096, k=2048, layout=NN, bf16, acc=0, m-grouped, expected-m=4096)` rc=0 | `final_dgtest_test_{fp8_dequant_gemm,fp8_gemm,bf16_gemm}_mgrouped.log` |
| DeepGEMM 官方 hyperconnection（prenorm deterministic + batch-invariance） | `all --skip-prof` rc=0，M=1/13/128/4096..32768 全 `OK`，deterministic 10 次逐位重复 + 单行 vs 全批逐位断言 PASS | `final_dgtest_hyperconnection.log` |
| UB M1（动态 bf16，real dim T=8，psum 新契约测试） | `UB_M1 verdict=PASS ok_ranks=8/8 worst_maxabs=0.00783` | `prod_gates/ub_m1.log` |
| UB M2（静态 eager+graph T=4/T=2，real dim align64） | `UB_M2 verdict=PASS ok_ranks=8/8`（worst_err 0.03809 / 0.04150） | `prod_gates/ub_m2_t{4,2}.log` |
| UB M4（动态+静态 fp8 dispatch，real dim，psum 精确断言） | `UB_M4 verdict=PASS ok_ranks=8/8` | `prod_gates/ub_m4.log` |
| UB M5（T=1 fast + split overlap，align64/256） | `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758`，psum_eq/stats_eq True，overflow 0/0，fp8 T=1 逐行全中 | `prod_gates/ub_m5_a{64,256}.log` |
| 真模型冒烟（生产 fork+site-packages 回灌后） | `SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=6.216` | `prod_gates/smoke.log` |
| 生产等价 N=1 profile | `PROFILE_RESULT verdict=PASS n1_median_ms=18.6951 n1_tok_s=53.49 n1_run2_median_ms=18.8193` | `prod_gates/prod_profile.log` |
| PCIe 回退回归（新 DeepGEMM/DeepInfer 下） | smoke `SMOKE_RESULT verdict=PASS ranks=8 wall_s=7.025`；五点 `METRICS_RESULT verdict=PASS mode=graph_pcie_direct rows=5` | `pcie_smoke.log`、`logs/metrics_pcie_direct.log` |
| 售卖服务恢复（engram host-fetch 混-T 形状修复后） | `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`；`ENGRAM_PARITY verdict=PASS ranks=8 failures=0 maxdiff=0`；`full PASS items=14 ok=14`（10 请求/上限 496 token，dur 14.8 s）；`limits run2 PASS items=8 ok=8`（run1 首轮 7/8 留证：concurrency 5×200+1×429 为公网建连错峰假阴性，admit 锁内计数无超发，见 serving README §8）；`API_LATENCY PASS runs=3 ttft_median_ms=647.36 decode_ms_tok_median=19.203 decode_tok_s_median=52.08` | `prod_gates/engram_mixed_t.json`、`prod_gates/engram_parity_afterfix_summary.json`、`verify-public-full-n1opt.json`、`verify-limits-n1opt-afterengramfix-run{1,2}.json`、`api-latency-n1opt.json`、`logs/provider-verify-full-afterengramfix.log`、`logs/limits-run1-timeline.log`、`logs/api_tail_afterfix.log` |

**首轮失败（服务恢复阶段，全部留证）**：① 恢复服务首轮 `provider_verify --mode full` FAIL 14/3——我的等待命令被外层
`timeout 60` 提前杀掉，验证脚本在服务就绪前开跑拿 502（`verify-public-full-n1opt-run1-FAIL.json`、`logs/provider-verify-full-run1-FAIL.log`），
后续等待用足 timeout；② 就绪后 3 个请求 TTFT 17–21 s → DeepInfer/TileLang 按 prompt token 形状一次性 JIT 编译（缓存
重建后新形状首请求付一次编译，旧服务快是因为早前本机 full 预热过同形状缓存），非本次逻辑回归，登记为已知边界/ROI；
③ 第 4 个请求（"hi" 9 token prefill）触发 engram host-fetch 既有 DP 混-T 缺陷（基线 11:30 `main_empty` 复现同 kernel/同代码行/
同 error 341；初版 15:31 误归因 HCCL 流同步、15:33 仍失败，最终按上文 patch 说明修于 15:58，备份 `pcie_engram.py.pre-engramfix` 与
失败版 `pre-mixedtfix`），混-T 测试/parity PASS 后 limits/full 复验见 PLAN §4.11 表 L2。

**回滚**：单项开关 `UB950_EP_FAST=0`（回旧静态 T=1 路径）、`UB950_EP_OVERLAP=0`（回单流 combine）、
`DEEPINFER_N1_FUSE_MHC=0`（回 mHC 原三算子链）；整体回滚 = 从 `/home/mch/dev/backup/n1opt-20261210/` 还原
`site-packages_deep_gemm_pre_n1opt.tar.gz`、`ub950_fork_pre_n1opt.tar.gz` 并在 DeepInfer 还原真正的 pre-n1opt `mlp.py`/`hc.py`：
用 **`deepinfer_pre_n1opt_FIXED.tar.gz`**（sha256 `98ce837920ff1cb57a57d6ac7bb552466b0afe4631f6ca8c3b852cd8d2af6c36`，内含规范路径
`deepinfer/model_executor/models/v4_modules/{mlp.py,hc.py}`，基线 sha `b282fbd4…`/`1dd2d2e8…`；新增
`mhc_fuse_t1.py` 在回滚后可删除），重建 UB fork/DeepGEMM 后重启 `ub950-api.service`。
**备份审计更正（2026-12-10 16:15 +08 dry-run 发现）**：原 `deepinfer_pre_n1opt.tar.gz` 内容实际为已打补丁后的
`mlp.py`/`hc.py`（sha `861699c6…`/`d359f70b…`，与部署一致），**不可用于回滚**，仅保留作审计证据；真基线另存于
`deepinfer_pre_n1opt_extra.tar.gz` 的 `*.pre-n1opt-overlap`/`*.pre-n1opt-mhcfuse`（与 FIXED 包逐字节一致）。
round-trip 验证：FIXED 包解包 → `git apply --check deepinfer-n1opt-20261210.patch` PASS → 打补丁后两文件 sha 与部署一致。
生产恢复修复 `pcie_engram.py` 单项回滚用 `pcie_engram.py.pre-engramfix`（clean sha `a0254a98…`；`pre-mixedtfix` 为失败同步版，
只作留证）。四个 n1opt/恢复补丁对真基线 dry-run 全部 PASS。

## v2.3 遗留 ROI 收口：ROI-2 通信优化 + ROI-3 图形状安全（2026-12-10 晚；详见 PLAN §4.12）

### ROI-2：UB_MEM MTE 段拷贝交错 + 动态拉回合并

- 改动见上文 `deepep-ub-copy-roi-20261210.patch`；不改容量/累加/数值口径，旧 kernel 由 DeepJIT source hash 自动失效重建。
- M0I 微基准（`ub_m0i_copy.py` 8 rank，行宽 hidden=5120 bf16 → 10752 B/行，post-优化记录为生产 fork 实测
  `$EV/logs/m0i_prod_after_roi.log`；基线 `$EV/logs/m0i_exp_baseline.log`；2×64 KiB 试验 `$EV/logs/m0i_exp_v2_64k.log`）：

表 N3：MTE 段拷贝微基准（per-rank，8 卡板内对称缓冲，exact=True）

| R 行数 | v2.2 基线 ms / GB/s | v2.3 ms / GB/s | 提速 |
|---|---|---|---|
| 64 | 0.0100 ms / 68.5 | 0.0102 ms / 67.2 | 噪声内 |
| 1024 | 0.1259 ms / 87.5 | 0.0934 ms / 117.8 | 1.35× |
| 4096 | 0.7087 ms / 62.1 | 0.3549 ms / 124.1 | 2.00× |
| 12288 | 2.1752 ms / 60.7 | **1.0503 ms / 125.8** | **2.07×** |

- 正确性门（生产 fork 回灌后，`$EV/prod_gates_roi/ub_correctness_after_roi.log`）：`UB_M1 PASS` worst 0.00825、
  `UB_M2 T=4/T=2 PASS`（eager+graph，worst_err 0.04614/0.02477，`bad_meta=0`）、`UB_M4 PASS`、
  `UB_M5 align64/256 PASS` worst_err 0.01758 overflow 0/0。
- **五点同表同口径重测（v2.3 最终表；直接逐步计时 ZOS=1、max_num_seqs=32、batch 2048、len 32768、out 16、
  repeats 3、eplb 0；nproc=256，loadavg ubmem 起 `3.74/8.02/7.94` 止 `5.74/8.31/8.21`，pcie 起 `5.74/8.31/8.21`
  止 `6.54/8.86/8.55`，NPU util 未采）**：`METRICS_RESULT verdict=PASS mode=graph_ubmem_direct_zos1 rows=5` /
  `mode=graph_pcie_direct_zos1 rows=5`；JSON
  `$EV/roi_20261210_5pt_final/metrics_{ubmem,pcie}_5pt.json`（sha256 前缀 `69faf2ae12decf94` / `c4bc1ae4713f2490`）。

表 N4：整节点五点（v2.3；ubmem = 图捕获 + 新 UB_MEM 通信 + O1 DP 图桶共识，pcie = 同节点回退同口径）

| N | Prefill ubmem tok/s | Prefill pcie tok/s | ubmem/pcie prefill | decode ubmem ms | decode pcie ms | 整节点 Decode tok/s | 单路用户 tok/s | decode 相对 pcie |
|---|---|---|---|---|---|---|---|---|
| 1 | 1140.4 | 1664.2 | −31.5% | 19.8218 | 33.5942 | 50.5 | 50.5 | 快 41.0% |
| 4 | 3530.2 | 2239.1 | **+57.7%** | 46.3002 | 47.5276 | 86.4 | 21.6 | 快 2.6% |
| 8 | 2154.9 | 1966.2 | **+9.6%** | 56.1864 | 58.2898 | 142.4 | 17.8 | 快 3.6% |
| 16 | 1754.6 | 1801.9 | −2.6% | 68.5324 | 69.1995 | 233.5 | 14.6 | 快 1.0% |
| 32 | 1511.9 | 1629.4 | −7.2% | 88.3489 | 85.9946 | 362.2 | 11.3 | 慢 2.7% |

- 相对 v2.2 表 L（同 max_num_seqs=32 口径）：Prefill N=4/8/16/32 提升 **+23.8% / +14.9% / +11.4% / +9.6%**，
  N=1 为 −6.4%（1140.4 vs 1218.1）；decode N=1/4/8/16/32 增量 +0.24 / +1.11 / +0.94 / +1.60 / +0.70 ms
  （pcie 同轮 N=1 也 +0.28 ms、N=32 −0.27 ms）。该基准下 `max_num_seqs=32` 会启用 O1 DP 图桶共识与 engram
  `graph_shape_guard`，生产 `max_num_seqs=1` 两者短路（生产等价 profile 实测见 serving README 表 3）；剩余 ms 级
  差异归因**疑似**是共识/守护在批图口径的运行开销与设备热状态噪声（未单独消融定罪）。
- **边界（未达标项如实登记）**：ROI-2 目标中 N=32 decode「转正」未达成（v2.2 慢 1.6% → v2.3 慢 2.7%）；
  M0I 实测 R=1024 段拷贝 0.093 ms、R=64 0.010 ms，v2.2 trace 记录静态 T=32 接收约 528 行（板内 4 源，单段百行量级），
  大块段拷贝带宽已非主项；剩余差距**疑似**在静态路径小算子/计数元数据发布/固定容量桶无效行处理（本轮未逐项消融，
  PLAN §5 下一批候选），不改容量口径故不硬赌。
- **首轮失败留证**：O2「固定最大几何填充」方案在五点下使 N=1 decode +2.6 ms（ubmem 22.166 ms、pcie 35.782 ms，
  归档 `$EV/roi_20261210_5pt_run1_engramfixedmax_regressed/`）→ 回退，改采 O1「引擎 DP 图桶共识 + 固定形状守护」。

### ROI-3：AIVEC 334 根因链与修复、`fetch_graph_safe` 跨 rank 图尺寸安全

- **AIVEC 334 实锤复现**（单卡微测 `$EV/roi_tools/aivec_scatter_{stress,far_oob}.py`，日志
  `$EV/logs/aivec_scatter_probe.log`、`aivec_scatter_far_oob.log`）：NPU `hist.scatter_add_`（int64/int64）lowering 到
  `ScatterElementsV2_6aede0514f1e17ea8dca3dd41e1a0fb4_high_performance_1001109`。合法形状（hist[5]、index[48]，即 UB EP
  静态 `_dispatch_static` T=4 几何：S=4 → hist[S+1]、2·T·K=48）eager 200 轮 + NPUGraph 重放 1000 轮 PASS；index=19
  （越界到 hist[5] 旁）静默写坏相邻张量（hist sum=47）；index=10^7 → aivec error **334** / PTA 507035，符号
  `_ZN15ScatterElements15SimtComputeDim1IlljjLj1ELj512EEEvPU3AS1T0_PU3AS1T_S6_PU3AS1T2_S9_T1__simt_entry+0xd8`，与
  2026-12-10 09:34 历史 plog `plog-892020_20261210093416958.log` 同 kernel hash/同符号；历史 plog DFX args
  `idx_len=0x30(48)`、`hist_len=0x5` 与该几何吻合（`$EV/logs/aivec334_plog_detail.log`）。
- **根因链（旧服务 max_num_seqs=4）**：DP 各 rank 独立调度/占位 → decode graph 尺寸跨 rank 不一致 → engram
  `fetch_graph_safe` 静态交换与 UB EP 静态路径 slot metadata 形状错配被污染 → `dst = lex // E_r` 越界未校验 →
  `hist.scatter_add_` OOB。（前一轮 v2.2 已修 prefill host-fetch 混-T；本轮补 decode 图层与 EP 层的双保险。）
- **修复（纵深防御）**：① `ub_ep.py` 设备端 `_bad_meta` 计数 + 静态/动态/combine 越界掩码（越界行丢 padding 桶，
  `check_capacity_overflow` 可断言，图内零 host sync）；② 引擎 `worker.dp_graph_consensus_total_q` 图桶最大共识 +
  `graph_min_total_q` padding + driver 广播图尺寸（仅 `max_num_seqs>1` 启用）；③ `fetch_graph_safe` 固定 `[world]`
  token 数握手计数 `shape_mismatch`（`graph_shape_guard=max_num_seqs>1`）。
- **判定行**：
  - `UB_M1/M2/M4/M5` 生产 fork 8/8 PASS（见上）；`ub_correctness_after_roi.log` 中 `bad_meta=0`。
  - `DEEPINFER_DP_CONSENSUS_TEST verdict=PASS ranks=8/8 cases=4`（`$EV/logs/dp_graph_consensus_test.log`）。
  - `ENGRAM_GRAPH_HETERO verdict=PASS ranks=8 mode=positive cases=2 maxdiff=0`；负控
    `ENGRAM_GRAPH_HETERO_NEG verdict=FAIL(reproduced) ranks=8 mode=negative mode_reason=guard_detected`（每 case
    `shape_mismatch_detected=2`；首轮负控以静默数值损坏 `maxdiff≈13094` 形式暴露，日志
    `$EV/logs/engram_hetero_negative_run1.log`）；正控首轮脚本缺 `MASTER_PORT` 环境失败留证 `dbg_engram_hetero.log`。
  - `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`、
    `ENGRAM_PARITY verdict=PASS ranks=8 failures=0 maxdiff=0`（`$EV/logs/engram_final_tests.log`）。
  - 同引擎五点 `max_num_seqs=32` 跑完 N=1..32（含 N=4..32 批图桶）零 AIVEC 异常（表 N4）。
- **开批判定**：仍**保留售卖服务串行单路**（`max_num_seqs=1`）。内核 OOB 根因已定位并修复/守住、引擎批图路径
  在同引擎基准与 8 卡门中通过，但服务调度器当前按设计只把 1 个请求交给引擎（`load_config` 强制 `max_num_seqs=1`，
  pending 队列逐个出队），开批需要新增多请求调度/流式多路复用代码，并重跑并发 full + 功耗/占空比预算评估；
  在此之前生产单图桶路径零额外开销。

### v2.3 备份、补丁 round-trip 与回滚

- 备份根 `/home/mch/dev/backup/roi-20261210/`：`deepinfer_pre_graphshape/{pcie_engram.py 58524c99…, engram.py
  1b648555…, userbuffer.py 296742c1…}`、`deepinfer_pre_dpcons/{worker.py ad32e595…, model_runner.py d08cc03e…}`、
  `ub_fork_pre_opt/{ub_copy.hpp 959289bc…, ub_ep.py 5396155f…}`、`serving_pre_roi/{ub950_openai_server.py
  20379837…, ub950-api.service 335bbaa1…, config.json 6304d14d…}`、`site-packages_deep_gemm_pre_roi.tar.gz
  2e2fabb0…`、`ub950_fork_pre_roi.tar.gz b01147f6…`，以及 ROI 前 n1opt 产物副本（`mlp.py`/`hc.py`/`pcie_engram.py`）。
- 补丁 round-trip（`$EV/logs/patch-dryrun-roi-20261210.txt`，对备份真基线 `patch --dry-run -p1` + 顺序 apply）：
  三个新补丁全部 `PATCH_DRYRUN PASS`，apply 后 7 个文件 sha 与线上部署逐一 `MATCH=PASS`。
- 回滚：① EP 还原 `ub_fork_pre_opt/{ub_ep.py→deep_ep/buffers/, ub_copy.hpp→deep_ep/include/deep_ep/impls/comm/}` 并
  `bash develop.sh`/`python3 setup.py build_ext --inplace` 重建 fork（DeepJIT 缓存按源码 hash 自动 miss 重编）；
  ② DeepInfer 还原 `deepinfer_pre_graphshape/*`（`deepinfer/` 与 `model_executor/...`）与 `deepinfer_pre_dpcons/{worker,model_runner}.py`
  并保持属主 1001:1001/644（远端无 `patch` 命令，用 install 逐文件替换 + sha 校验）；③ 服务还原
  `serving_pre_roi/{ub950_openai_server.py,ub950-api.service,config.json}` + `systemctl daemon-reload` + restart
  （同时移除 unit 的预热根 `ReadOnlyPaths` 与 config 的 `jit_warmup_root`）。

## v2.4 N=4 优化 C1：UB EP 静态 decode 设备端融合 fast_tn（2026-12-12；详见 PLAN §4.13）

> 证据根（3FS 已于 2026-12-11 变动，本轮不改用 3FS）：`EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`。
> 状态：已随 v2.4（C1+C2）于 2026-12-12T22:08–22:22+08 部署到生产主 fork 并通过全门/服务验收（见下文 C2 节与
> PLAN §4.14；`max_num_seqs=1` 生产服务仍只走 T=1 路径，C1 不改变其运行时代码路径）。

### 改动与边界

- 新增增量补丁 `deepep-v11-ub950-fork-n4opt-20261212.patch`（基于 v2.3 部署 fork，含新文件与两处修改；round-trip
  `git apply --check` / `patch --dry-run` 均 PASS），新增设备头 `ub_ep_tn.hpp`（5 个 DeepJIT 核：dispatch_prep /
  dispatch_meta / recv_meta / combine_prep / combine_final；复用 T=1 既有通用核 dispatch_copy / dispatch_push /
  gather_rows / scatter_rows / combine_pack / combine_twin），`ub_ep_probe.hpp` 新增 launch + `ub_ep_prewarm_tn()`，
  `ub_ep.py` 新增 `fast_tn` 缓存/分派与 `combine_begin/end` 侧流支持；T=1 `ub_ep_t1.hpp` **零改动**（include-hash 不变，
  既有 T=1 JIT 缓存全部命中）。
- 适用范围：静态 decode 且 `T>1, T<=64, T*K<=192, E_r<=128, S<=8, m_recv<=576, m_recv%4==0, H%128==0, align%32==0`，
  覆盖生产图桶 T=2/4/8/16/24/32；超界自动回退旧静态路径。bias 契约支持 None / `[1,H]` 广播 / `[T,H]` 逐 token bf16。
  combine 以 fp32 累加 own（back 行序）→ twin（j 升序）→ bias 后单次 RNE 写 bf16（确定性序）。
- 开关（默认开）：`UB950_EP_FAST_TN=0` 关闭 T>1 融合（回退旧静态 torch 路径）；`UB950_EP_OVERLAP_TN=0` 关闭 T>1
  combine 与 shared expert 侧流重叠；`UB950_EP_FAST=0` 为 T=1/T>1 总管关闭（T=1 另有 `UB950_EP_OVERLAP=0`）。
- 判据与已知细节：row 布局/稳定排序/psum「aligned_start+valid_count」/`bad_meta`/容量桶/64B 对齐/图捕获安全不变；
  fast_tn 的持久 `rw_pad` 在 `[当前 aligned total, m_pad_max]` 保留历史权重（与已发布 T=1 fast 同构，下游按 psum
  valid-end 不读；静态 torch 路径的 `m_pad_max` 特殊 padding 行则可能含 invalid 行陈旧位，fast_tn 恒 0）；
  `~/.dj` 首次启动新增 5 个 EP JIT 条目（实测 944→949，之后 0 增长）。

### 正确性门（8 rank；全部 PASS，`~/.dj/cache 949→949`）

表 N5：fast_tn 正确性门（2026-12-12 20:39–20:46 +08，首次编译 20:19）

| 门 | 判定行 | 覆盖 |
|---|---|---|
| `ub_tn_smoke.py`（新增，8 rank） | `UB_TN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.26758` | T∈{2,4,8,16,32}×align{64,256}×bf16/fp8×eager/overlap×bias{None,[1,H],[T,H]}×NPUGraph 重放；tp/static 对拍（pos_pad 全等、psum 全等、有效权重逐位、stats 精确、overflow capacity/pad/bad_meta 全 0） |
| `ub_m2_static_correctness.py`（真实维度 T=2/T=4 align64） | `UB_M2 verdict=PASS ok_ranks=8/8 worst_err=0.01562 / 0.01526` | eager + graph 重放换路由 |
| 同上（T=16 默认 H1024/E128/align128；T=32 H1024/E128/align128） | `UB_M2 verdict=PASS 8/8 worst_err=0.01563 / 0.01953` | eager + graph |
| `ub_m4_fp8_correctness.py`（T=8 真实维度 align256，静态走 fast_tn） | `UB_M4 verdict=PASS ok_ranks=8/8` | fp8 行级 dequant/psum 逐位=动态 |
| `ub_m5_t1_correctness.py` | `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758` | T=1 fast + split overlap 回归 |
| `ub_m1_ep_correctness.py` | `UB_M1 verdict=PASS ok_ranks=8/8 worst_maxabs=0.00730` | 动态 bf16 回归 |
| 真模型冒烟 `run-ub950.sh smoke`（默认 env，n4opt fork） | `SMOKE_RESULT verdict=PASS ranks=8 wall_s=6.246` | 8 rank 图 decode |
| 生产等价 `profile_n1.py`（2 次 ×2 run） | `PROFILE_RESULT verdict=PASS n1_median_ms=18.7373/18.7160，run2=18.8046/18.5273` | max_num_seqs=1 不退化（v2.3 18.8345/18.8579） |

首轮失败留证（均保留于 `EVN/`，未改写）：smoke 首轮漏设 `MASTER_PORT`（0/8，15 s 退出）；smoke `rw` 判据先后误把
持久缓冲尾部历史残留、static `m_pad_max` 特殊行陈旧位当作有效行；Window B2 r1 两轮 profile 未设 `UB950_UB_FORK`
导致导入部署主 fork（trace `ub_tn_*`=0，等同基线复测）。上述均已修根因/修判据后复验 PASS。

### 性能 A/B（停服 NPU 独占，同窗口，2026-12-12 20:55–21:02 +08）

表 N6：ub_bench_v2_n4 static T 层内 dispatch/combine（rank0 device-event 中位 ms，eager 含 host enqueue 间隙）

| T | TN=0 disp / comb / total | TN=1 disp / comb / total | total 降幅 |
|---|---|---|---|
| 2 | — | 0.1439 / 0.1690 / 0.3114 | — |
| 4 | 1.0404 / 1.0436 / 2.0815 | **0.2673 / 0.0872 / 0.3574** | **−82.8%** |
| 8 | 1.0711 / 0.8174 / 2.0088 | **0.3111 / 0.1784 / 0.4922** | **−75.5%** |
| 16 | 1.6862 / 1.2427 / 2.9205 | **0.3291 / 0.2128 / 0.5449** | **−81.3%** |
| 32 | 1.4699 / 0.6448 / 2.1066 | **0.5835 / 0.3571 / 0.9371** | **−55.5%** |

表 N7：profile_n4 N=4 decode（max_num_seqs=32 图桶 4；3 rep×16 步中位，同脚本窗口；`ub_tn_*` 核 1200 个）

| 配置 | decode16 ms | decode33 ms | 单路 tok/s | device_forward ms/step | 相对基线 |
|---|---|---|---|---|---|
| 基线（部署主 fork） | 46.6269 | 48.0918 | 21.447 | 46.57 | — |
| fast_tn，OVERLAP_TN=0 | 31.8728 | 32.9298 | 31.375 | 31.3955 | −31.6% |
| fast_tn，OVERLAP_TN=1 | **31.0218** | **32.1485** | **32.235** | **30.8347** | **−33.5%** |

trace 归因（稳态步）：UB EP torch 胶水 15.4 ms → 0.47 ms/step（每步核 10418→2458 行），tn 设备核合计 ≈2.6 ms/step
（最大单核 recv_meta 39.5 µs×40），GEMM 13.3→13.9 ms（未动），mHC 1.4 ms，wait_auto 3.28 ms；overlap 额外 −0.85 ms。

表 N8：官方五点 v2.4-C1（n4opt fork，默认态，2026-12-12 21:16–21:22 +08，停服 NPU 独占，nproc=256，
loadavg ubmem 10.35→6.35、pcie 6.35→6.60；ubmem JSON sha `e864f6be…`、pcie `22e910f9…`，
`METRICS_RESULT verdict=PASS mode=graph_{ubmem,pcie}_direct_zos1 rows=5`）对照 v2.3 表 N4

| N | Prefill ubmem tok/s（v2.4 / v2.3 / δ） | decode ubmem ms（v2.4 / v2.3 / δ） | TTFT engine ms（v2.4 / 今日基线） | 整节点 / 单路 tok/s | Prefill pcie | decode pcie ms |
|---|---|---|---|---|---|---|
| 1 | 1072.3 / 1140.4 / −6.0%* | 19.9009 / 19.8218 / +0.4%* | 285.70 / 285.96 | 50.2 / 50.25 | 1666.7 | 33.3158 |
| 4 | 3358.0 / 3530.2 / −4.9%* | **30.5295 / 46.3002 / −34.1%** | 395.20 / 393.81 | **131.0 / 32.76** | 2276.9 | 47.8369 |
| 8 | 2146.9 / 2154.9 / −0.4% | **40.8035 / 56.1864 / −27.4%** | 645.60 / 645.37 | 196.1 / 24.51 | 1952.3 | 58.2938 |
| 16 | 1759.0 / 1754.6 / +0.3% | **55.4825 / 68.5324 / −19.0%** | 1158.95 / 1157.33 | 288.4 / 18.02 | 1786.5 | 68.9174 |
| 32 | 1514.1 / 1511.9 / +0.1% | **81.1494 / 88.3489 / −8.1%** | 2308.64 / 2307.44 | 394.3 / 12.32 | 1584.2 | 85.5828 |

\* 注：fast_tn 只改静态 decode 路径，prefill/动态路径与 N=1 T=1 fast 路径代码字节级未动；同日早间同机基线
（Window A，load 1.0→6.0）N=1/N=4 prefill 为 1134.1/3378.8、TTFT 285.96/393.81、N=1 decode 19.6253，
本表 prefill/TTFT 及 N=1 decode 的跨窗口波动属机器热/负载漂移（本轮多窗口负载 6–30），最终 v2.4 收口将在同窗口
重新交替跑基线/候选五点与生产 profile 复核；N=32 decode −8.1% 已反超 pcie（81.15 vs 85.58）。

## v2.4 N=4 优化 C2：UB EP 动态 prefill/TTFT 融合 fast_dyn（2026-12-12；详见 PLAN §4.14）

> 证据根：`EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`（Window C `EVN/windowC/`、Window D `EVN/windowD/`、
> 部署窗口 `EVN/deploywin/`、服务验收 `EVN/service_evidence/`）。状态：实现/门/A/B/同窗口五点/部署/服务验收全部完成，
> `UB950_EP_DYN` 与 `UB950_EP_OVERLAP_DYN` 默认开。

### 改动与边界

- 增量补丁 `deepep-ub950-fork-n4opt-c2-20261212.patch`（C1→C2 的 `ub_ep.py` diff，patch round-trip PASS），
  `ub_ep.py` sha `cb178a70…`；同目录 `ub_ep.py` + `ub_ep_probe.hpp` + `ub_ep_tn.hpp` 构成 v2.4 三文件。纯 Python 改动
  （无新设备核/头文件；C1 的 C++/头需随 v2.4 重建一次 `_C.so`）。新增正确性门 `ub_dyn_smoke.py`。
- 四项改动：
  1. `_dispatch_dynamic` S1+S2 合并：孪生计数向量设备端构造（`cnt_vec[twin]=rem_mask.sum()`），一次 `.cpu().tolist()`
     同时读回 rem/own/twin 计数（每层 host sync 2→1）；
  2. 去 S4 host sync：删除 `psum_aligned[-1].item()`，`m_pad = ceil((m_recv + E_r*(align-1))/align)*align`（数学上界，
     保持 64 对齐预编译域；下游按 psum valid-end 不读 padding 区）；bf16 rx_pad、fp8 激活与 SF 分配 zeros→empty；
  3. 直方图/常量去慢算子：两处 `scatter_add_ + torch.ones` 改 broadcast-compare + sum（NPU 微基准 11–35×），
     ones/zeros/arange 改设备级持久缓存视图（`_dyn_cache`，按需扩容，destroy 清空）；动态路径为 eager 专用；
  4. combine 侧流重叠扩展到动态路径：`combine_begin/end` 在侧流执行 pack/段拷贝/fence/d2d/own+twin 部分归约/twin a2a，
     主 stream 并发 shared-expert GEMM，`combine_end` 等待后 rem 归约 + bias；复用既有 256 对事件环。
- 开关（默认全开）：`UB950_EP_DYN=0` 回退旧动态 prefill 路径（原 scatter_add/每层分配/4 次 host sync）；`UB950_EP_OVERLAP_DYN=0`
  关闭动态 combine 侧流重叠（总管 `UB950_EP_OVERLAP=0` 同时关闭静态/动态侧流）；静态 T=1/T>1 开关见 v2.2/C1 节。
  环境变量随服务进程重启生效（约 100–115 s）。
- 边界：动态路径仍为 eager，容量硬上限 `capA=8·n_max / capB=2·n_max`；`m_pad` 上界比原值最多多 `E_r*(align-1)` 行
  （真实维度 8064 行）的 empty 分配（不零初始化，不做 host sync）；`_dyn_cache` 随最大 T 单调扩容、缓冲销毁时清空；
  `UB950_EP_DYN=0` / `UB950_EP_OVERLAP_DYN=0` 运行时可回退，不改持久化数据/通信布局。

### 正确性门（默认态与部署主 fork；停服 NPU 独占）

表 N9：v2.4-C2 正确性门与部署复核（Window D 21:44–22:05 +08；部署主 fork 22:08–22:22 +08）

| 门 | 判定行 | 覆盖 / 证据 |
|---|---|---|
| `ub_dyn_smoke.py`（新增） | `UB_DYN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.29602 worst_vs_base=0.06250 wall_s=64.0`（部署主 fork `wall_s=61.2`） | T∈{16,96,384} same-T + mixed-T（板0 T=32 / 板1 T=96）×bf16/fp8×bias{None 条件为 [T,H]/[1,H]}×DYN{0,1}×OVERLAP_DYN{0,1} 全组合对参考与基线交叉对拍；`EVN/windowC/`、`EVN/windowD/gateD_dyn_smoke_default.log`、`EVN/deploywin/deploy_gate_dyn_smoke.log` |
| `ub_tn_smoke.py`（部署主 fork） | `UB_TN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.26758 wall_s=49.5` | C1 fast_tn 回归（默认 env）；`EVN/deploywin/deploy_gate_tn_smoke.log` |
| M1 动态 bf16 回归 | WindowD 默认态 `UB_M1 verdict=PASS ok_ranks=8/8 worst_maxabs=0.00730`；部署同 0.00730 | WindowC 另测 DYN=0/1 = 0.00730/0.00773；`EVN/windowD/gateD_m1_default.log`、`EVN/deploywin/deploy_gate_m1.log` |
| M2 T=4 真实维度 align64 + graph（部署主 fork） | `UB_M2 verdict=PASS ok_ranks=8/8 worst_err=0.01526` | H5120 E416 K6 align64；`EVN/deploywin/deploy_gate_m2_t4.log` |
| M4 fp8 真实维度 | WindowC DYN=0/1 PASS；WindowD 默认与部署主 fork `UB_M4 verdict=PASS ok_ranks=8/8` | `EVN/windowD/gateD_m4_default.log`、`EVN/deploywin/deploy_gate_m4.log` |
| M5 T=1 fast 回归 | WindowD 与部署主 fork `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758` | T=1 代码未改；`EVN/windowD/gateD_m5_default.log`、`EVN/deploywin/deploy_gate_m5.log` |
| Engram 混-T | `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`（+driver PASS） | `EVN/windowD/gateD_engram_mixedt_default.log` |
| 模型 smoke（主 fork 默认 env） | `SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=6.236`（WindowD 6.249） | `EVN/deploywin/deploy_model_smoke.log` |
| 生产等价 `profile_n1.py`（主 fork×2） | r1 `PROFILE_RESULT verdict=PASS n1_median_ms=18.7821 n1_tok_s=53.24 run2=18.8374`；r2 `18.7614 / 53.30 / run2 18.4198`（v2.3 主 fork 18.8345/18.8579 不退化） | `EVN/deploywin/deploy_profile_n1_r{1,2}.{log,json}` |
| JIT 缓存（部署窗口） | 构建后全门 + 服务启动：`~/.dj/cache 969→969`、预热 DeepGEMM 1284→1284、TileLang 1358→1358（0 增长） | `EVN/deploywin/windowDeploy.log` |

首轮失败留证：Window C/D 正确性门均一次通过；服务验收首轮失败与根因修复见 `ascend/deploy/serving/README.md` §8
（首轮 cold metrics 失败为远端禁用 SSH 端口转发与本地中继缓冲判据；公网 full `concurrency_cap` 差分实锤为服务端
TLS 握手在 accept 线程串行化 + 公网 edge→frp 建连长尾（0.65–1.39 s）：已改每连接线程握手 + 15 s 超时；本地中继
3/3 稳定 4×200+2×429；公网 full 首轮及 retry1/2 FAIL 保留，retry3 22:34:46 PASS 14/14、limits 22:35:03 PASS 8/8，
原始 JSON 全部在 `EVN/service_evidence/`）。

### 性能 A/B（Window C profile_n4，停服 NPU 独占，同窗口 21:30–21:40 +08；long prompt=109 token）

表 N10：C2 profile A/B（N=4，max_num_seqs=32 图桶 4；3 rep 中位）

| 配置 | prefill short / long ms | TTFT ms | prefill tok/s（同脚本） | decode16 ms |
|---|---|---|---|---|
| C1 基线（n4opt 默认） | 249.54 / 449.92 | 449.92 | 2155.98 | 30.794 |
| C2 DYN=1 OVERLAP_DYN=0 | 248.14 / 370.58 | 370.58 | 3528.17（+63.6%） | 30.649 |
| C2 DYN=1 OVERLAP_DYN=1 | **247.53 / 338.22** | **338.22（−24.8%）** | **4763.63（+121%）** | 30.77 |

trace（profiler 下相对量）：主 stream busy 197.1→101.6 ms（ScatterAdd 82→4、OnesLike 80→0），侧流 stream56 busy
38.3 ms（combine pack/seg/wait/a2a/IndexAdd 与 shared expert 并发）；残留 dispatch twin a2a ~1.16 ms×40、步首 prepare
~2×14.7 ms、engram host fetch ~7.3 ms。

### 官方五点（Window D 同窗口交替，2026-12-12 21:55–22:05 +08，停服 NPU 独占，nproc=256）

- 顺序：base 主 fork v2.3 ubmem → cand c2 fork 默认态 ubmem → cand c2 fork pcie（三窗口 loadavg 见
  `EVN/windowD/windowD.log`）；判定行三次 `METRICS_RESULT verdict=PASS mode=graph_{ubmem,pcie}_direct_zos1 rows=5`；
  JSON sha base `5ecf6fae…`、cand_ubmem `bf3ab9b7…`、cand_pcie `2579d771…`（完整摘要
  `EVN/analysis/windowD_final_table.txt`）。
- 口径：短/长 prompt=1/96 token；`prefill_tok_s`=边际 `(pt_long-pt_short)*N/(t_long-t_short)`；`TTFT`=engine 侧长
  prompt 墙钟 `t_long`（不含 HTTP）；decode=稳态 `engine.step` 中位；单路=1000/decode_ms；整节点=N*1000/decode_ms；
  ZOS=1、prefill interval=1、nextn=0、eplb=0、out=16、repeats=3、max_num_seqs=32。

表 N11：v2.4 同窗口官方五点（base=v2.3 主 fork、cand=v2.4-C2 c2 fork 默认态、pcie=cand 同窗口回退）

| N | prefill ub base→cand tok/s（δ） | TTFT base→cand ms（δ） | decode base→cand ms（δ） | 单路 base→cand tok/s | 整节点 base→cand tok/s | pcie prefill tok/s | pcie decode ms |
|---|---|---|---|---|---|---|---|
| 1 | 1172.4→**1214.3**（+3.6%） | 286.52→**272.48**（−4.9%） | 19.6488→19.6935（+0.2%） | 50.89→50.78 | 50.9→50.8 | 1718.2 | 33.3670 |
| 4 | 3478.3→**13260.3**（+281.2%） | 396.32→**319.12**（−19.5%） | 46.4420→**30.4244**（−34.5%） | 21.53→**32.87** | 86.1→**131.5** | 1783.3 | 47.5823 |
| 8 | 2137.8→**3407.5**（+59.4%） | 647.04→**514.08**（−20.5%） | 56.3425→**41.2075**（−26.9%） | 17.75→24.27 | 142.0→194.1 | 2019.1 | 57.9925 |
| 16 | 1762.4→**2409.0**（+36.7%） | 1158.60→**929.03**（−19.8%） | 68.2408→**55.8105**（−18.2%） | 14.65→17.92 | 234.5→286.7 | 1789.7 | 69.1091 |
| 32 | 1514.0→**1955.4**（+29.2%） | 2306.55→**1849.73**（−19.8%） | 88.4725→**80.9941**（−8.5%） | 11.30→12.35 | 361.7→395.1 | 1573.3 | 85.6947 |

- Pareto 结论：N=4 decode **−34.5%**、单路 21.53→32.87 tok/s（+52.7%）、整节点 86.1→131.5（+52.7%）、prefill 边际
  **+281.2%**、TTFT **−19.5%**；N=1 decode +0.2%（T=1 路径字节未改，噪声带内）、prefill +3.6%、TTFT −4.9%；
  N=8/16/32 decode −26.9%/−18.2%/−8.5%、prefill +59.4%/+36.7%/+29.2%、TTFT −20% 附近——满足 Pareto 不回退约束。
- 同表 PCIe 对照：v2.4 ubmem decode 全 N 快于 pcie（N=1/4/8/16/32 快 41.0%/36.1%/28.9%/19.2%/5.5%；v2.3 时 N=32 慢
  2.7%）；prefill ubmem N=4/8/16/32 领先 pcie（+644%/+68.8%/+34.6%/+24.3%），N=1 仍低于 pcie（小批固定开销形态差异）。

### 部署与回滚（2026-12-12T22:08–22:22 +08，EVN/deploywin/）

- 备份：`/home/mch/dev/backup/n4opt-20261211/pre-main-deploy-20261212/`（ub_ep `344f47ee…`、probe `2fa39df1…`、
  t1.hpp `5d592c43…`、旧 `_C.so` `f07dfea2…` + SHA256SUMS）。停服（`inactive npu_ok=8`）→ 下发三文件 → `develop.sh`
  rc=0/33 s → 新 `_C.so` `755caa8e…`（`ub_tn_` 符号 37）→ 默认 env 全门 + 模型 smoke + profile_n1×2（表 N9）→
  `--selftest PASS cases=13` / `--check-config PASS` → 起服 `UB950_API_READY 22:22:38+08`，`MainPID=1756997`、
  `NRestarts=0`、`npu_ok=8`、三处缓存 0 增长，`WINDOW_DEPLOY_VERDICT PASS`。
- 回滚顺序：运行时先回退开关（`UB950_EP_DYN=0`、`UB950_EP_OVERLAP_DYN=0`，必要时 `UB950_EP_FAST_TN=0` 或总管
  `UB950_EP_FAST=0`，systemd drop-in `Environment=…` 后 restart 约 100–115 s）；整体回滚拷回备份三文件到主 fork，
  `rm -f deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp`，`bash develop.sh` 重建，再 restart 服务；窗口脚本
  `EVN/roi_tools/windowDeploy.sh` 内置门失败自动回滚。

## v2.5：动态 prefill 五开关与 mHC 1<T≤64 融合 C3（2026-12-13；详见 PLAN §4.15）

> 状态：补丁 round-trip 与 W1–W4b 筛选完成（首轮失败保留）；生产部署 `DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00`、服务验收 `SERVICE_GATE_V25_VERDICT=PASS t=2026-12-13T18:22:42+08:00`；公开页 `[待 owner 决策 O4 / 待公网发布]`。部署窗口 `mhc_probe=skipped`（owner 决定 M8，未执行，不记为 PASS）；筛选≠生产验收。
> 证据根 EVN=`/data/dev/tmp/ascend-ub950-n4opt-20261211/`（3FS 自 2026-12-11 不可用）；远端 `$V=/home/mch/dev/bench-noub/n4opt-20261211/v25`。

### 改动、开关、回退、负结果
- `deepep-ub950-fork-n4opt-v25-20261213.patch`（`f5b05d59…`，17,809 B，9 hunk/+158/−41）：基线=本目录 v2.4 `ub_ep.py`（`cb178a70…`，88,150 B；本目录现为 v2.5 `51fadaa6…`，重放 patch 需先取 v2.4 版本）→ deploy `ub_ep.py`（`51fadaa6…`，95,927 B）；`EVN/backup_src` 的 `344f47ee…` 为 pre-n4opt 非基线；`UBEP_APPLY_CHECK=PASS`、`UBEP_CMP=DEPLOY_EXACT`。
- `deepinfer-mhc-fuse-tn-20261213.patch`（`4c12e4d2…`，11,070 B，246 行/3 hunk）：基线=生产旧 `EVN/v25/read_src/hc.py`（`d359f70b…`，19,620 B；仓库无 `deepinfer/` 源树，非仓库现有 `hc.py`）→ deploy `hc.py`（`2372e6f6…`，+22/−1）+ 新 `deepinfer/model_executor/layers/tilelang_ops/asc/mhc_fuse_tn.py`（201 行，8,019 B，`ab669896…`）；`MHC_APPLY_CHECK=PASS`、`HC_CMP=DEPLOY_EXACT`、`MHC_NEW_CMP=DEPLOY_EXACT`（`T2/repo-release-prep/roundtrip.log`）。纯 Python，**不重编 `_C.so`**：部署窗口装前/装后/起服后三轮 sha 断言 `755caa8e…` 一致（10,199,248 B）。
- 默认/回退（`ub_ep.py` L1134/1257/1300/1416/1417、`hc.py` L39–40）：EP 五开关 `UB950_EP_SIDE_REM`/`UB950_EP_DYN_ASYNC_HAND`/`UB950_EP_DYN_AG_INTO`/`UB950_EP_DYN_ASYNC_CNT`/`UB950_EP_DYN_AG_ASYNC` 默认 **1**，仅动态 eager prefill（静态 T=1/TN 不变）；逐项 `0/false/no/off` 回退。代码默认即开，env 只用于关闭，重启约 100–115 s。C3：`DEEPINFER_FUSE_MHC_TN=1`、`DEEPINFER_FUSE_MHC_TN_MAX=64`，仅 NPU、`hc_shifted`、`1<T≤64`、`n_splits=1`；T=1 既有 `_N1_FUSE_MHC`，T>64 原链；`TN=0` 回退。配置/证书/接口/通信布局不变（v2.5 不改服务端配置；限电/输出契约见 D 节与 serving README §7：运行值来自 config，非硬编码，非 SLA）。C3 probe W1b T=2/4/8/16/32/64 PASS（max d_comb 1.19e-7、d_post 2.38e-7；graph replay max 1.19e-7 PASS；T=4 9.63→7.24 µs/call，`v25/results/mhc_fuse_tn_probe_r2.log`），W2 T=2..436 PASS。
- 负结果：`UB950_EP_DEDUP_HAND` 默认 **0** 不启用（W3b `p2p1a2d` vs `p2p1a2` short **+19.0%**/long **+7.6%** 回退（`EVN/v25/results/ab_cand_w3b.json`；W3c 未含 dedup 设置、未重测）；W3b DEDUP=1 三态门 8/8 PASS 仅证路径，代码留实验分支）；C3 `MAX=2048` 明示负结果（W3b T=436 long prefill **+55 ms**），禁止默认 2048。
- 部署复核（2026-12-13）：三文件 sha `51fadaa6…`/`2372e6f6…`/`ab669896…`、`config.json bd7d3814…`、`_C.so 755caa8e…` 装前/装后/起服后一致；`python3 -m py_compile` PASS。

### 正确性门与性能（筛选窗口，非生产验收）

表 N12：v2.5 筛选窗口正确性门与首轮失败（W1–W4b 跨窗口，非单次全门；W4 路径=`EVN/v25/windows/W4/`）

| 窗口 | 判定行 / 首轮失败（保留） | 证据 |
|---|---|---|
| W1 / W1b | P2 门 `UB_DYN_SMOKE PASS 8/8 worst_err=0.29602 worst_vs_base=0.06250`、M1 `0.00673`、M4 8/8；首轮 probe `MHC_TN_CHECK T=2..64 PASS` 但 `MHC_TN_PROBE FAIL`（旧断言误比 `prev_mix`；NPE 细节待原件回填）、`COLL_BENCH FAIL`（EI0015）、profile rc=2（runner 指向不存在的父目录 `profile_n4_v25.py`）；该轮编译 **21** 文件（1358→1379）。W1b：probe/coll PASS、user before/post 均 1379（增量 **0**）；尾部 profile c3/p2_c3 rc=1（候选 DI 缺 `_so`→`W1B_VERDICT FAIL`，正确性门已过） | `EVN/v25/logs/windowW1*_ssh.log`、`EVN/v25/remote_logs/*`、`T2/evidence-qa/evidence_qa_v25.md`、`T2/cache-diff/cache_diff.md` §2 |
| W2 / W2b | ALLFLAGS 门 dyn_smoke/M1(0.00772)/M4 PASS 8/8、C3 T=2..436 PASS；profile rc=1 因 `if not outs:` numpy 判空→改 `len(outs)==0` 后 W2b rc=0（漂移不作准） | `EVN/v25/logs/windowW2*`、`EVN/v25/remote_logs/gate_c3_largeT.log` |
| W3 首轮 FAIL | dedup tail 广播错配（6 vs 96）→ smoke/M1/M4 FAIL；AB 把 `np.uint64` request id 当 `RequestOutput`；`HOME=/mch`→530 编译/capture 136 s/误建 `/mch`；`W3_VERDICT FAIL`，失败版 `remote_w3_fail_4c2ff020.py` | `EVN/v25/logs/windowW3_ssh.log`、`EVN/v25/remote_logs/windowW3.log` |
| W3b / W3c | W3b 三态门/M1/M4/AB PASS；recapture capture stream 未 drain→紧随 prefill **+10–53 ms**；W3c sync+settle 后 AB PASS（4 rounds×5 settings）；EP a2 vs base −2.69%/−2.65%（4/4）；C3 vs a2 short −2.34%/long −0.14%、d16 −1.23%/d33 −0.60% | `EVN/v25/logs/windowW3b*`、`EVN/v25/logs/windowW3c*`、`EVN/v25/results/ab_cand_w3{b,c}.json` |
| W4 / W4b | W4 默认态全门（dyn/TN/M1/M2 T4 graph/M4/M5/engram）+模型 smoke PASS；**profile_n1×2 rc=2 FAIL 留证**（旧名 `profile_n1.py`，非 NPU 失败）；W4b 修 runner 后 r1 `18.4522/18.6769`、r2 `18.8269/18.8049` ms PASS，同窗五点五次运行 rc=0（每文件 8 条/每臂 3 条 `METRICS_RESULT PASS rows=5`），`W4B_VERDICT PASS 2026-12-13T01:52:08+08:00`、`RESTORE_DONE active mainpid=1975256 nrestarts=0 npu_ok=8`、`TILELANG_NEW 0` | `EVN/v25/windows/W4/{windowW4,windowW4b}.log`、`final_*`、`w4b_cand_profile_n1_r*`、`T2/repo-release-prep/runner_audit.md` |

表 N13：W4b 同窗口中位五点（base=v2.4 主 fork，cand=v2.5 默认态；筛选窗口；8×950PR EP8 整节点、N 路同批、short/long=1/96 token、batch 2048、len 32768、max_num_seqs=32、out=16、repeats=3、ZOS=1、interval=1、nextn=0、eplb=0；每臂 2 独立 run×3 rep×16 decode 步，固定顺序 base_r1→cand_r1→base_r2→cand_r2→pcie 非 ABBA；跨 run 取字段中位，非严格时间中位；PCIe 仅 1 run；8×950PR NPU 利用率未采集（现有采集未覆盖）；N=32 长 prefill chunk=3、其余 N=2（跨 N 可读性注））

| N | 边际 Prefill base→cand tok/s（字段中位） | TTFT base→cand ms | decode 步 base→cand ms | 整节点 Decode base/cand tok/s（字段中位；相对） | 第 6 列（[待 owner 决策 O4]） |
|---|---:|---:|---:|---:|---:|
| 1 | 1292.685→1323.940（+2.418%） | 276.97→268.35 | 19.806→19.584 | 50.490/51.060（+1.1289%，同路径噪声） | 41.6% |
| 4 | 11548.400→10825.880（−6.256%） | 320.16→309.68 | 30.595→30.507 | 130.745/131.115（+0.2830%） | 35.3% |
| 8 | 3390.520→3369.195（−0.629%） | 514.29→501.58 | 40.859→40.574 | 195.795/197.175（+0.7048%） | 29.9% |
| 16 | 2386.255→2392.300（+0.253%） | 929.74→912.61 | 55.645→55.346 | 287.540/289.090（+0.5391%） | 19.8% |
| 32 | 1952.790→1972.790（+1.024%） | 1850.73→1820.87 | 81.400→80.932 | 393.125/395.395（+0.5774%） | 6.1% |

- 双口径：严格 `N*1000/median(decode_step)` 相对 +1.1354/+0.2891/+0.7043/+0.5401/+0.5790%（差 ≤0.01 tok/s）；增益与 ±1% 漂移带重叠，N=1 路径未改（+1.13% 噪声），不称显著提升。边际 prefill=`(pt_long−pt_short)×N×1000/(t_long−t_short)`；N=4 时间中位口径 10824.21/11538.93=**−6.194%**（cand short/long 274.570/309.676 ms Δ=35.106；base 287.231/320.163 Δ=32.932）；short prefill 全 N 降 −3.38~−5.30%、TTFT 降 −1.61~−3.27%，短降幅大于长致分母变大；两口径引用二选一并注明，禁混旧窗 13260.3。51.06 tok/s 为五点实验口径，非服务 `profile_n1`（筛选 profile r1/r2 18.4522/18.8269 ms≈53.65 tok/s 仅内部换算；生产部署窗口 r1 `19.1961/18.913 ms`、r2 `18.8086/18.502 ms`（`steps_9=13`））；模型逐位等价不作声明。
- PCIe 单 run：decode 33.5470/47.1542/57.9077/68.9717/86.1816 ms、TTFT 247.25/420.04/639.49/1108.91/2175.95 ms、prefill 1689.24/2173.25/1965.10/1783.67/1588.36 tok/s；N=1 ubmem TTFT(268.35) 比 PCIe **慢 +8.5%**，不可写 N≥1 TTFT 全领先（仅 N≥4）。原 PCIe 第 6 列对照（表 2 第 6 列/`perf_headers[5]` 方案 **`[待 owner 决策 O4]`**，未拍板不写死；历史草案「快 x%」仅作对照）=`1−cand_step/pcie_step` 的每步耗时降幅（单 run），非吞吐提升（另口径 +71.28/+54.56/+42.73/+24.62/+6.49%）。
- `partial=true`：`final_*.json` 遗留该键（`write_result(partial=False)` 不清旧键）；完整性按终日志 `METRICS_JSON`（非 PARTIAL）+ `METRICS_RESULT verdict=PASS rows=5`（每文件 8 条/每臂 3 条共 15 条）+ 5×`5pt_*_rc=0` + ladder 五行齐全（3 rep×16 步）+ `W4B_VERDICT PASS` + `RESTORE_DONE ready` 判（`T2/evidence-qa/evidence_qa_v25.md`）；数源 `EVN/v25/windows/W4/final_*.json`。

### TileLang 缓存登记（终选 N=7；warm 1358→1365）
- 口径（`T2/cache-diff/cache_diff.md`）：user 1393 vs warm 1358 → user-only **35**、warm-only 0、common 1358；**20**=`EVN/v25/remote_logs/tilelang_new_entries.txt` 历史快照（`head -20` 截断：14 baseline-ref+6 C3）；**21**=W1 首轮 probe 失败但编译（3 组×7=21=14 baseline-ref+7 probe C3_TN，eps=1e-6/repeat=10，1358→1379）；**W1b before/post 均 1379，增量 0**（“W1b 21”误记）。
- 终选（`T2/cache-final-select/select.md`；`cache_files.recommended.txt` 7 行、sha256 `ff3543cd3755175b05fc2fa2f24f97e3ffc770418aac30737e8f0a109f965831`、EXPECTED_LIST_SHA 同值；`CACHE_FINAL_SELECT verdict=PASS 16:14:00 register_files=7 warm_before=1358 warm_expected_after=1365`）：**只登记 C3 模型常量 7 文件**（kernel `621200f6…3580aa` 5 + binary `3534387e…f1d39` 2；rms_eps=1e-20/repeat=20/hc_eps=1e-6，W2 profile 编译，动态 T 覆盖 `1<T≤64`，warm 7/7 ABSENT，16:13:57 warm=1358）；**排除** probe C3_TN 7、probe baseline-ref 14、`_fused_sample` 7（`cde12a39…` 为 candidate 路径 debug 串变体，生产命中 warm `d60329ee…`）。登记后 warm 预期 **1358+7=1365**；清单须普通相对路径、无重复/符号链接/`..`、目标不存在。部署窗口实测（`EVN/deploywin_v25_20261213T1756/remote_evidence/redeploy_20261213T1756/console.log` L127–163）：`CACHE_REGISTERED added=7 warm_before=1358 warm_after=1365`，manifest `f7de00e5…`→`f426a701…`，模型 smoke 前后 manifest 同为 `f426a701…`；起服后 `dj 969 / warmDG 1284 / warmTL 1365 / userTL 1393`（delta 0，userTL 仅记录不判）。C3 key 生产命中部署前 UNKNOWN（select UNKNOWN_1），由 warm-cache 模型 smoke 与 `profile_n1×2` 放行/回滚；任何增长/新 key miss 即 FAIL 回滚、不盲加条目、不放宽判据；`_fused_sample` 其余组合未穷举（UNKNOWN_2），由原零增长门捕获；改引擎/编译器/约束须重建 warm 根（serving README §7）。

### 部署、验收、发布（2026-12-13）
- 部署窗口首轮失败（全部留证，不改判据）：17:33:44 `DEPLOYV25_VERDICT=FAIL`（args：`DEPLOY_TS/GATE_DIR/BACKUP_ROOT` 未传，mutated=0）；17:37:01 FAIL（env 检查把 `compgen -e 'UB950_EP_'` 无匹配 rc=1 当异常，mutated=0）；17:38:17 `PREFLIGHT_FAIL`（远端残留旧脚本 sha `48311946…`≠新 `6368b5d7…`，preflight 拒绝覆盖）；17:49:57 FAIL（`V25VAL output-check FAIL reason=profile_n1 … steps_9!=15`，实测 `steps_9=13`）→ 自动回滚 `ROLLBACK_DONE=PASS 17:51:47`（ub_ep 回 `cb178a70…`、hc 回 `d359f70b…`、mhc 删除、`_C.so 755caa8e…`、warm 回 1358/manifest `f7de00e5…`）。产物 `EVN/deploywin_v25_20261213T{1738,1745,1749,1752}/`。
- 判据修正（部署门，非引擎 PASS）：`steps_9` 由硬等值 15 改为区间 **9..18** 且要求与主 JSON `n1_9.total_steps` 一致（engine step 数含 0/1/2 token/step，W4b 实测 15、本窗口 13 均合法）；修正后 `deploy_validator.py` sha `bf8aa3bb…`（52,519 B）、`windowV25Deploy_hardened.sh` sha `6368b5d7…`（1,158 行，L1098 PASS/L1117 FAIL），selftest 增 steps=13 正例与 `steps_9` 负例。
- 部署窗口（`EVN/deploywin_v25_20261213T1756/`；远端 `$V/redeploy_20261213T1756/gates`）：17:54:20 起，`DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00 service_touched=1 mutated=1 mhc_probe=skipped`；停服 inactive+npu 8/8+无残留 → 备份 `/home/mch/dev/backup/n4opt-20261211/pre-v25-deploy-20261213T1756/`（旧 ub_ep `cb178a70…`/hc `d359f70b…`、manifest、SHA256SUMS）→ 现场 comm 复验登记 warm 7 行 → 装三文件 `py_compile` PASS、`_C.so`/config 不变 → 默认态全门（dyn_smoke `worst_err=0.29602 worst_vs_base=0.06250`、tn_smoke `0.26758`、M1 `0.00772`、M2 T4 graph `0.01526`、M4 PASS、M5 `0.01758`、engram `maxdiff=0`）+ warm-cache 模型 smoke（`SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8`）+ profile_n1×2 PASS（r1 `19.1961/18.913 ms`、r2 `18.8086/18.502 ms`，`steps_9=13`，JSON/sidecar/trace 断言 PASS）→ `--selftest PASS cases=13` / `--check-config PASS` → 18:06:39 起服、18:08:35 ready；`MainPID=2052646`（旧 2022898）、`NRestarts=0`、`/healthz` ready busy=0、`npu_ok=8`、journal 0 阻断；四缓存 delta 0。
- 服务验收（`EVN/service_evidence/v25_20261213T1830/run_20261213T182209_all/`）：`SERVICE_GATE_V25_VERDICT=PASS t=2026-12-13T18:22:42+08:00`，pre/cold/post_cold/metrics/limits/full/latency/final 全 PASS（另 tool_verify_metrics/tool_provider_verify/tool_api_latency_probe/key_metadata/remote_preflight PASS）；冷形状 26/208 token 契约（`completion_tokens=4`、200）、limits `items=8 ok=8`、full `items=14 ok=14`（`model_requests=10 max_tokens_sum=496`，`dur_s=14.5`）、`METRICS_VERIFY … metrics=18`、流式 3×64 PASS（样本 TTFT 599.81/645.93/730.20 ms、completion 24/24/36、decode 26.99–94.98 tok/s；样本差异大、非 SLA）、journal 0、终态 `active mainpid=2052646 nrestarts=0 npu_ok=8`、三文件 sha 与 `_C.so` 一致、四缓存 pre=post_cold=final `969/1284/1365/1393`。公开根 `/healthz=503` 属 edge 默认回源（openrouter），门用 `/ascend-950pr` 前缀（`/v1` 200）；docs 匿名 401 为既有 Basic Auth。
- 发布 `[待 owner 决策 O4 / 待公网发布]`：`site/page-data.json`、`gen_pages.py`、`site/out` 本轮不改不发布；O4（Prefill 第 6 列）未拍板，公开页不写死列语义。
- 回滚：本轮部署一次 PASS、服务验收 PASS，**未触发回滚**；运行时回退（EP 五项=0+DEDUP=0+`DEEPINFER_FUSE_MHC_TN=0` 后重启约 100–115 s）与整体回滚（恢复备份旧 ub_ep/hc、删 `mhc_fuse_tn.py`、按本次 7 行删 warm 新增并恢复 warm manifest → 重启 → 回读 healthz/NRestarts/npu/旧 sha/`_C.so`/warm 1358）路径保留但**未实测**；上一窗口 1752 的自动回滚已实测 PASS（见上）。

## 判定行（v2.1–v2.3 证据在 `/hf3fs-jd/data/tmp/ascend-ub950-20261209/`、`$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`；v2.4 证据在 `EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`；v2.5 部署/服务验收证据 `EVN/deploywin_v25_20261213T1756/`、`EVN/service_evidence/v25_20261213T1830/`）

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
| `ub_m1_ep_correctness.py`（v2 动态路径 + **v2.2 psum 新契约切片**；真实维度 5120/416/6/T=8） | `UB_M1 verdict=PASS ok_ranks=8/8`（v2.1 历史 0.0073–0.0088；v2.2 align64 `worst_maxabs=0.00783`） | `epdev/ub-m1*.log`、`prod_gates/ub_m1.log` |
| `ub_m2_static_correctness.py`（静态路径 eager + **NPU graph 重放**；真实维度 T=4/T=2） | v2.1 align256：`UB_M2 verdict=PASS ok_ranks=8/8`（worst_err 0.032–0.042）；v2.2 align64：`UB_M2 verdict=PASS ok_ranks=8/8`（worst_err 0.03809/0.04150） | `epdev/ub-m2*.log`、`prod_gates/ub_m2_t{4,2}.log` |
| `ub_m4_fp8_correctness.py`（动态+静态 fp8 dispatch，真实维度；v2.2 起按 psum 新契约重建预期起点并断言 psum 相等） | v2.2 `UB_M4 verdict=PASS ok_ranks=8/8`，有效行经 `cast_back` 与 `per_token_cast(expected row)` 逐行全中 | `prod_gates/ub_m4.log`（旧 `epdev/ub-m4.log`） |
| `ub_m5_t1_correctness.py`（v2.2 新增：T=1 fast 路径 eager + graph 换路由重放、bf16/fp8、psum/stats/overflow；`M5_ALIGN=64/256`、`M5_SPLIT_COMBINE=1`） | `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758`，psum_eq/stats_eq True，overflow 0/0，fp8 T=1 逐行全中 | `$EV/ub_m5_*.log`、`prod_gates/ub_m5_a{64,256}.log` |
| DeepGEMM 官方测试（v2.2：m-grouped 三套 + hyperconnection） | 3 套 m-grouped rc=0；hyperconnection 全 `OK`（deterministic 逐位重复 + batch-invariance） | `$EV/final_dgtest_*.log` |
| `ub_tn_smoke.py` + M2 realdim T=2/4/16/32 + M4 + M5 + M1（v2.4-C1 fast_tn，默认开） | 见表 N5 全部 PASS（`UB_TN_SMOKE verdict=PASS ok_ranks=8/8`、`UB_M2 … PASS 8/8`、`UB_M4/UB_M5/UB_M1 PASS 8/8`） | `EVN/windowB1_r5/`、`EVN/windowB3a/` |
| v2.4-C1 官方五点（ubmem+pcie 同窗口，默认态） | `METRICS_RESULT verdict=PASS mode=graph_ubmem_direct_zos1 rows=5` / `…pcie… rows=5`；N=4 decode 30.5295 ms（−34.1%）、N=32 81.1494 ms 反超 pcie（表 N8） | `EVN/windowB3b/final5pt_{ubmem,pcie}.json` |
| v2.4-C2 正确性门（默认态；WindowD + 部署主 fork） | 表 N9 全部 PASS：`UB_DYN_SMOKE PASS 8/8`、`UB_TN_SMOKE PASS 8/8`、`UB_M1/M2(T4 graph)/M4/M5 PASS 8/8`、`ENGRAM_MIXED_T PASS maxdiff=0`、模型 smoke PASS、profile_n1 18.7821/18.7614 ms 不退化；服务启动缓存 0 增长 | `EVN/windowD/`、`EVN/deploywin/` |
| v2.4 同窗口官方五点（基线/候选交替 ubmem + 候选 pcie） | 三次 `METRICS_RESULT verdict=PASS mode=graph_{ubmem,pcie}_direct_zos1 rows=5`；N=4 decode 46.4420→30.4244 ms（−34.5%）、prefill 3478.3→13260.3 tok/s（+281.2%）、TTFT 396.32→319.12 ms（−19.5%）；N=1/8/16/32 全指标改善或噪声带内；N=32 decode 80.9941 vs pcie 85.6947 ms（表 N11） | `EVN/windowD/final_{base_ubmem,cand_ubmem,cand_pcie}.json` |
| v2.4 生产部署与回滚点 | `WINDOW_DEPLOY_VERDICT PASS`；`UB950_API_READY 2026-12-12T22:22:38+08:00`、`MainPID=1756997 NRestarts=0 npu_ok=8`；`~/.dj 969→969`、预热 1284、TileLang 1358；备份 `pre-main-deploy-20261212/` | `EVN/deploywin/windowDeploy.log` |
| v2.4 服务验收（TLS 修复合入后终态） | `UB950_PROVIDER_VERIFY verdict=PASS mode=full items=14 ok=14 … ts=2026-12-12T22:34:46+0800`（retry3；前序 FAIL 留证）、`mode=limits items=8 ok=8 ts=22:35:03`、`METRICS_VERIFY PASS ts=22:32:23`、`API_LATENCY PASS ttft_median_ms=808.69 decode_ms_tok=20.347 ts=22:35:08`、冷形状缓存 0 增长、`active mainpid=1763493 nrestarts=0 npu_ok=8`、缓存 969/1284/1358、journal 0 错误、`--selftest PASS cases=13`/`--check-config PASS` | `EVN/service_evidence/`、`EVN/tlsfixwin/windowTlsFix.log` |
| 真模型冒烟（v2.1 历史 eager/graph；v2.2 生产回灌后 graph） | v2.1：`SMOKE_RESULT verdict=PASS ranks=8`（17.762 s / 7.291 s）；v2.2：`SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=6.216` | `$EV/ub950-ubmem-smoke-*-v2.log`、`prod_gates/smoke.log` |
| 教师强制 logprob 对照（`run-ub950.sh parity`） | pcie 基线自身两次运行 mean|Δlp|≈0.52、top1 77%；跨 profile≈1.52/66% → 不作严格等价门（首轮失败留证）；正确性以 M1/M2/M4/M5 独立参考对拍为准（PLAN §4.9/§4.11） | `$EV/ub950-parity-*.log`、`$EV/ub-greedy-diag*.log` |
| 真模型 5 点性能（v2.1 旧行，**口径已证伪，仅留历史**） | 旧 margin 差分口径报 N=1 decode 12.99 ms（77 tok/s）与 PCIe 13.61 ms — **伪影**，见 §「口径纠正」与 PLAN §4.11 | 旧 `ub950-ubmem-5pt-v2.json`、`ub950-ubmem-metrics-v2.1.log` |
| 真模型 5 点性能（v2.2 直接逐步计时） | 见 PLAN §4.11 表 L（`METRICS_RESULT verdict=PASS mode=graph_ubmem_direct rows=5` 与 `mode=graph_pcie_direct rows=5`） | `$EV/metrics_ubmem_direct_5pt.json`、`$EV/metrics_pcie_direct_5pt.json` |
| 售卖 API 流式端到端（v2.2） | 见 PLAN §4.11 表 L2 与 `ascend/deploy/serving/README.md`（公网 full 验证 + 流式延迟探针） | `$EV/verify-public-full-n1opt.json`、`$EV/api-latency-n1opt.json` |
| v2.5 补丁 round-trip（离线） | `UBEP_APPLY_CHECK=PASS`、`MHC_APPLY_CHECK=PASS`、`UBEP_CMP=DEPLOY_EXACT`、`HC_CMP=DEPLOY_EXACT`、`MHC_NEW_CMP=DEPLOY_EXACT`、reverse PASS；deepep +158/−41（9 hunk）/ mhc 246 行（3 hunk，含新增 201 行）；hc diff 42 行 + mhc 新增 204 行 | `T2/repo-release-prep/roundtrip.log` |
| v2.5 筛选门 / warm 终选 / 生产部署与服务验收（2026-12-13） | 表 N12/N13；W1b `MHC_TN_PROBE verdict=PASS`（d≤2.38e-7）；W4b 5×`METRICS_RESULT verdict=PASS rows=5`、`W4B_VERDICT PASS 2026-12-13T01:52:08+08:00`；`CACHE_FINAL_SELECT verdict=PASS … register_files=7 warm_expected_after=1365`；`DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00`（mainpid=2052646 nrestarts=0 npu_ok=8，warm 1358→1365）、`SERVICE_GATE_V25_VERDICT=PASS t=18:22:42`（full 14/14、limits 8/8）；发布 `[待 O4/待公网]` | `EVN/v25/windows/W4/`、`T2/cache-final-select/select.md`、`EVN/deploywin_v25_20261213T1756/`、`EVN/service_evidence/v25_20261213T1830/` |

## 已知边界（v2.4 / v2.5）

- 需要两块 4 卡板的对称拓扑（8 卡 = 2×4）；`DEEPINFER_PCIE_EP` 必须为 0；Engram 仍走 `PCIeEngramBuffer`（`DEEPINFER_PCIE_ENGRAM=1`）。
- **v2.2 fast T=1 路径**：仅静态 decode 且 `T==1, E_r<=128, S<=8, m_recv<=128, m_recv%4==0, H<=16384, H%16==0`（多流重叠另要求
  `H%128==0`）时启用，否则自动回退旧静态/动态路径；`UB950_EP_FAST=0` 关闭 fast 内核，`UB950_EP_OVERLAP=0` 关闭多流重叠；
  DeepInfer 侧 `DEEPINFER_N1_FUSE_MHC=0` 关闭 mHC T=1 融合核（该核硬编码本模型 `mhc_mult=4`、`hc_dim=24`，且仅
  `PLATFORM.is_npu and T==1 and default_n_splits()==1` 时走）。侧流事件环为 256 对 fork/join 事件（多层重复捕获安全）。
- **v2.4 fast_tn（T>1 静态 decode）**：仅 `T>1, T<=64, T*K<=192, E_r<=128, S<=8, m_recv<=576, m_recv%4==0,
  H%128==0, align%32==0` 启用，否则自动回退旧静态路径；`UB950_EP_FAST_TN=0` 关融合、`UB950_EP_OVERLAP_TN=0` 关
  侧流重叠、`UB950_EP_FAST=0` 总管关闭（T=1/T>1）；持久 `rw_pad` 尾部与 static `m_pad_max` 特殊行的语义差异仅位于
  下游按 psum valid-end 不读的 padding 区；新增 5 个 EP JIT 核首次启动一次性写入 `~/.dj`（实测 944→949；v2.4 部署窗口
  起服 `969→969` 零增长）；T=1 `ub_ep_t1.hpp` 零改动（include-hash 稳定）；动态 prefill 路径见下条 C2。
- **v2.4 fast_dyn（动态 prefill/TTFT）**：`UB950_EP_DYN` / `UB950_EP_OVERLAP_DYN` 默认开，`=0` 分别回退旧动态路径/
  关闭动态 combine 侧流重叠（总管 `UB950_EP_OVERLAP=0`）；动态路径仍为 eager，容量硬上限 `capA=8·n_max / capB=2·n_max`；
  `m_pad` 采用数学上界（最多多 `E_r*(align-1)`=8064 行 empty 分配，下游不读 padding 区）；`_dyn_cache` 常量缓冲随最大 T
  扩容、销毁时清空；prefill_tok_s 为「长短 prompt 增量」边际口径，绝对时延看 TTFT/`prefill_step_ms_long`。
- **首请求形状编译：v2.3 起改为有界预编译缓存覆盖（ROI-1，见 serving README §7「冷形状 JIT 预热」）**：DeepGEMM
  侧按服务约束（`max_num_batched_tokens=2048`、chunked prefill、`max_num_seqs=1`、`max_model_len=32768`、
  `INDEX_ATTN_MEMORY_LIMIT=16777216`）离线预编译 30,317 次 API 调用覆盖的全部 M/模板到独立缓存根（1,284 条目 /
  27.8 MB，`--verify` 0 缺）；服务以只读回退根命中（首轮枚举误把 KProject 当成只取 M=floor(T/2) ≤1024，服务
  1674-token 新形状探测抓到 1 次 C1 层 M=1674 编译并修正为 1..2048，增量 rebuild 后同 hash kernel 已在预热根、
  verify 0 缺）。边界：长 prompt 按 `max_num_batched_tokens` 分块，块内每步
  T_step≤2048 均被覆盖；`DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` 变化会改变 sparse metadata chunk（当前 512）；T>512 的
  schedule>1 模板在 bisheng 15.0.5 触发 ICE，不在覆盖范围（生产约束下不会触达）；升级 DeepGEMM/改头文件/换
  bisheng/CANN、调大 `max_num_batched_tokens` 或开 `max_num_seqs>1` 必须重建预热根；TileLang 单根预热副本保留
  fail-soft（未覆盖桶按需编译并写预热副本，服务探测已验证新形状 0 新增条目）。
- **Engram prefill host-fetch 混-T 修复**：`deepinfer-engram-fetch-mixedt-20261210.patch` 在 eager prefill fetch 路径以组内
  `T_max` 补齐 metadata/由 meta_all 推导 counts；回滚备份
  `/home/mch/dev/backup/n1opt-20261210/pcie_engram.py.pre-engramfix`（clean sha a0254a98…）。
- **Engram decode 图形状一致性（v2.3 已加固）**：引擎 DP 图桶最大共识（`worker.py::dp_graph_consensus_total_q`，
  仅 `max_num_seqs>1`）+ `fetch_graph_safe` 固定 `[world]` 握手守护（`graph_shape_guard=max_num_seqs>1`，
  `shape_mismatch` 计数可门控）使异构 DP 批图安全；正/负控 8 卡测试与 parity 均 PASS。生产售卖服务仍
  `max_num_seqs=1`（单图桶零开销）；开批仍受服务串行调度器设计与功耗/占空比门约束（见上文「开批判定」）。
- **DeepGEMM align64 与 UB/mHC 改动强耦合**：`kMkAlignment=64` 必须与 UB psum「aligned_start+valid_count」契约、
  `tile_kernels.set_token_alignment(64)`、以及测试侧运行时 alignment 同套使用；只回退 DeepGEMM 二进制的完整回滚走
  `/home/mch/dev/backup/n1opt-20261210/` 备份（见上文「回滚」）。
- 五点 benchmark 引擎 `max_num_seqs=max(N)`（N=1…32 同引擎，捕获 7 个批图），售卖服务 `max_num_seqs=1`（仅捕获 batch=1 图）；
  受控探针证实两者 N=1 步长一致（19.584 vs 19.515 ms，ZOS=1），与 profile harness 的剩余口径差异见 PLAN §4.11。
- UB_MEM 远端窗口**只能由 AIV/MTE 内核写**（`aclrtMemcpy` 对 `peer_ptrs` 返回成功但读回不符，M0H）；本地拉回可用
  `aclrtMemcpyAsync`。远端写为 posted，必须配套 `ub_signal_auto`+`ub_wait_auto`（设备端 epoch 单调 `>=`，**不可**用 `==`），
  且内核参数张量与异步操作源数据在调用返回后可能仍被设备读取（当前实现将依赖张量挂在 handle meta 或依赖同流顺序）。
- 行宽必须是 64 字节整数倍（`_row_len` 以 512 B 对齐：hidden=5120→M=5376 bf16=10752 B）。
- 静态 decode 路径按 `stat_capacity(2T·K, 2S, 8σ, +32)` 定长桶，属于统计容量（与旧 `StaticPCIeEPBuffer` 同思路）；设备端
  溢出计数可用 `check_capacity_overflow()` 读回（测试断言为 0），极端路由塌缩仍可能越界；decode 图按 batch bucket 形状
  （1/2/4/8/16/24/32）各捕获一份；v2.3 起引擎 `dp_graph_consensus_total_q`（仅 `max_num_seqs>1`）在每个 decode 步
  取 DP 组图桶最大共识并 padding，保证各 EP rank 选同一 decode bucket（`deepinfer_dp_graph_consensus_test.py` 8 rank
  4 case PASS）；生产 `max_num_seqs=1` 恒单桶短路（同 `StaticPCIeEPBuffer` 前提）。
- 动态 prefill 路径为 eager，含精确计数交换带来的少量 host 同步；容量硬上限 `capA=8·n_max`、`capB=2·n_max`。
- 对称缓冲一次分配 ≈1.32 GB/卡（hidden=5120、max_tokens=2048、topk=6），`allocate_ep` 的 `num_bytes` 属性仍沿用保守
  size-hint 值而非真实分配字节数。
- 数值等价验证必须用固定轨迹的逐位 logprob（`parity`）：本机该模型/NPU 前向自身存在 bf16 归约抖动，即使 pcie 基线
  `temperature=0`/`top_k=1` 连跑两次贪心 token 序列也不一致（证据 `ub-greedy-diag*.log`），不能以贪心 token 逐字相等作判据。
- **v2.5 部署/验收工具口径**：`steps_9` 为 engine step 数（含 0/1/2 token/step），判据 **9..18** 区间且与主 JSON `n1_9.total_steps` 一致（W4b 15、部署窗口 13 均合法；硬等值 15 是工具缺陷，17:49:57 因此误 FAIL 并自动回滚）；`mhc_probe=skipped`（owner 决定 M8）不记为 PASS；服务门 5 处自身缺陷（`curl -w` 以 `@` 开头被当文件、文件变量名含 `.py` 非法、`/metrics` 401 被当异常、全量项按集合比较未保序、SSH banner 误判 relay 错误）修正后同窗口 PASS，详见 serving README §7「验收工具」与 PLAN §4.15；工具 sha：部署 `windowV25Deploy_hardened.sh 6368b5d7…` / `deploy_validator.py bf8aa3bb…`、服务 `service_gate_v25.py fbcbe18d…`。
