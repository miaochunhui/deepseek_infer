# ub-mem-ep：950PR（4P+4P Atlas A5 HDK，公开版 HDK 25.7.0）自研 UB_MEM 数据面 EP 算子

本目录是 950PR 一体机上“8 卡跑 EP8 且把板内 UB 真正用起来”的自研 EP 数据面交付物。背景、判定行与踩坑记录见
`docs/PLAN-20261209-ascend-950pr-ub-deploy.md` §4.6–§4.9（v1 起步 + v2 性能重写与图捕获路径）与 §4.11（v2.2 N=1 decode
专项优化：逐步直接计时、理论上限、A/B、正确性门、反证与发布记录）。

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
- **`deepinfer-v138-ubep-integration.patch`**（旧检出 v13.8 的 3 处小改）：`environ.py` 增 `DEEPINFER_UB_EP`；
  `userbuffer.py::allocate_ep` 增 `DEEPINFER_UB_EP` 分支（`from deep_ep import UBMemEPBuffer`）；
  `v4_modules/mlp.py` 把 `DEEPINFER_UB_EP` 与 PCIe 回退同列（dispatch 传 bf16 激活）。
- `run-ub950.sh`（`smoke|metrics|greedy|parity`；`UB950_PROFILE=ubmem` 默认 `DEEPINFER_ENFORCE_EAGER=0` 走图捕获，
  `UB950_UBMEM_EAGER=1` 可回退 eager）、`ub_logprob_parity.py` + `ub950_parity_compare.py`（教师强制逐步 logprob 对照）、
  `ub950_greedy_check.py`、全部探针 `ub_m0*.py`/`ub_m1*`/`ub_m2*`/`ub_m3*`/`ub_bench_v2.py`、
  `ub_engram_fetch_mixed_t_test.py`（8 rank 混-T engram fetch 正确性门）。

## 部署布局（root@ub950）

| 远端路径 | 内容 |
|---|---|
| `/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950/` | v1.1 fork 工作树（v2.2 已含 n1opt 增量；`python3 setup.py build_ext --inplace` 产出 `deep_ep/_C*.so`；`PYTHONPATH` 前置即覆盖环境里旧 `deep_ep`，不覆盖即可回滚） |
| `/home/mch/dev/DeepInfer/` | 旧检出 v13.8（已打 `deepinfer-v138-ubep-integration.patch` + `deepinfer-n1opt-20261210.patch` + `deepinfer-engram-fetch-mixedt-20261210.patch`；原文件备份 `*.pre-ubep`/`*.pre-n1opt-*`/`pcie_engram.py.pre-engramfix`/`pre-mixedtfix`） |
| `/home/mch/dev/DeepGEMM-Ascend-n1opt/`（实验）与 `/home/mch/dev/deepinfer-env/lib/python3.12/site-packages/deep_gemm/`（生产实际导入） | `deepgemm-n1opt-20261210.patch`：`csrc/jit/jit.hpp`、`csrc/jit_kernels/heuristics.hpp`、`deep_gemm/tilelang_ops/hc_prenorm.py`、重建后的 `_C*.so`（DeepGEMM 生产走 site-packages，回灌后需 `cmp` 校验与 fork 一致） |
| `/home/mch/dev/deploy/scripts/run-ub950.sh` | 一键启动器，`UB950_PROFILE=pcie|ubmem` 切换回退/自研 UB 形态 |

重建步骤：`git clone https://github.com/deepseek-ai/DeepEP-Ascend.git && git checkout f5ea3045` → `git submodule update --init third-party/deep_jit`
（本机经 hadoop6 `socks5h://127.0.0.1:1081` US 新节点）→ `git apply deepep-v11-ub950-fork.patch` →
`git apply deepep-v11-ub950-fork-n1opt-20261210.patch` → `source /home/mch/dev/deepinfer-env-ub950.sh && bash develop.sh`（或
`python3 setup.py build_ext --inplace`）→ 旧检出套 `deepinfer-v138-ubep-integration.patch` + `deepinfer-n1opt-20261210.patch` +
`deepinfer-engram-fetch-mixedt-20261210.patch` →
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
| `ub_m1_ep_correctness.py`（v2 动态路径 + **v2.2 psum 新契约切片**；真实维度 5120/416/6/T=8） | `UB_M1 verdict=PASS ok_ranks=8/8`（v2.1 历史 0.0073–0.0088；v2.2 align64 `worst_maxabs=0.00783`） | `epdev/ub-m1*.log`、`prod_gates/ub_m1.log` |
| `ub_m2_static_correctness.py`（静态路径 eager + **NPU graph 重放**；真实维度 T=4/T=2） | v2.1 align256：`UB_M2 verdict=PASS ok_ranks=8/8`（worst_err 0.032–0.042）；v2.2 align64：`UB_M2 verdict=PASS ok_ranks=8/8`（worst_err 0.03809/0.04150） | `epdev/ub-m2*.log`、`prod_gates/ub_m2_t{4,2}.log` |
| `ub_m4_fp8_correctness.py`（动态+静态 fp8 dispatch，真实维度；v2.2 起按 psum 新契约重建预期起点并断言 psum 相等） | v2.2 `UB_M4 verdict=PASS ok_ranks=8/8`，有效行经 `cast_back` 与 `per_token_cast(expected row)` 逐行全中 | `prod_gates/ub_m4.log`（旧 `epdev/ub-m4.log`） |
| `ub_m5_t1_correctness.py`（v2.2 新增：T=1 fast 路径 eager + graph 换路由重放、bf16/fp8、psum/stats/overflow；`M5_ALIGN=64/256`、`M5_SPLIT_COMBINE=1`） | `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758`，psum_eq/stats_eq True，overflow 0/0，fp8 T=1 逐行全中 | `$EV/ub_m5_*.log`、`prod_gates/ub_m5_a{64,256}.log` |
| DeepGEMM 官方测试（v2.2：m-grouped 三套 + hyperconnection） | 3 套 m-grouped rc=0；hyperconnection 全 `OK`（deterministic 逐位重复 + batch-invariance） | `$EV/final_dgtest_*.log` |
| 真模型冒烟（v2.1 历史 eager/graph；v2.2 生产回灌后 graph） | v2.1：`SMOKE_RESULT verdict=PASS ranks=8`（17.762 s / 7.291 s）；v2.2：`SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=6.216` | `$EV/ub950-ubmem-smoke-*-v2.log`、`prod_gates/smoke.log` |
| 教师强制 logprob 对照（`run-ub950.sh parity`） | pcie 基线自身两次运行 mean|Δlp|≈0.52、top1 77%；跨 profile≈1.52/66% → 不作严格等价门（首轮失败留证）；正确性以 M1/M2/M4/M5 独立参考对拍为准（PLAN §4.9/§4.11） | `$EV/ub950-parity-*.log`、`$EV/ub-greedy-diag*.log` |
| 真模型 5 点性能（v2.1 旧行，**口径已证伪，仅留历史**） | 旧 margin 差分口径报 N=1 decode 12.99 ms（77 tok/s）与 PCIe 13.61 ms — **伪影**，见 §「口径纠正」与 PLAN §4.11 | 旧 `ub950-ubmem-5pt-v2.json`、`ub950-ubmem-metrics-v2.1.log` |
| 真模型 5 点性能（v2.2 直接逐步计时） | 见 PLAN §4.11 表 L（`METRICS_RESULT verdict=PASS mode=graph_ubmem_direct rows=5` 与 `mode=graph_pcie_direct rows=5`） | `$EV/metrics_ubmem_direct_5pt.json`、`$EV/metrics_pcie_direct_5pt.json` |
| 售卖 API 流式端到端（v2.2） | 见 PLAN §4.11 表 L2 与 `ascend/deploy/serving/README.md`（公网 full 验证 + 流式延迟探针） | `$EV/verify-public-full-n1opt.json`、`$EV/api-latency-n1opt.json` |

## 已知边界（v2.2）

- 需要两块 4 卡板的对称拓扑（8 卡 = 2×4）；`DEEPINFER_PCIE_EP` 必须为 0；Engram 仍走 `PCIeEngramBuffer`（`DEEPINFER_PCIE_ENGRAM=1`）。
- **v2.2 fast T=1 路径**：仅静态 decode 且 `T==1, E_r<=128, S<=8, m_recv<=128, m_recv%4==0, H<=16384, H%16==0`（多流重叠另要求
  `H%128==0`）时启用，否则自动回退旧静态/动态路径；`UB950_EP_FAST=0` 关闭 fast 内核，`UB950_EP_OVERLAP=0` 关闭多流重叠；
  DeepInfer 侧 `DEEPINFER_N1_FUSE_MHC=0` 关闭 mHC T=1 融合核（该核硬编码本模型 `mhc_mult=4`、`hc_dim=24`，且仅
  `PLATFORM.is_npu and T==1 and default_n_splits()==1` 时走）。侧流事件环为 256 对 fork/join 事件（多层重复捕获安全）。
- **首请求形状编译（既有行为，非 v2.2 引入）**：DeepInfer/TileLang 按 prompt token 形状 JIT 编译；服务实例首次遇到某
  prompt token 长度会付一次性 17–21 s 预填编译（落盘缓存后同形状命中，实测 tool_call 316 / multiturn 425 / reasoning 60
  token 首轮各 ~20 s，第二轮 full ~秒级）。售卖延迟口径只对已命中缓存形状成立。
- **Engram prefill host-fetch 混-T 修复**：`deepinfer-engram-fetch-mixedt-20261210.patch` 只在 eager prefill fetch 路径以组内
  `T_max` 补齐 metadata/由 meta_all 推导 counts（decode 的 `fetch_graph_safe` 未改，N=1 decode 五点数值不受影响）；回滚备份
  `/home/mch/dev/backup/n1opt-20261210/pcie_engram.py.pre-engramfix`（clean sha a0254a98…）。
- **Engram decode 图形状一致性**：`fetch_graph_safe` 的静态交换尺寸随各 rank decode graph size 变化，DP 下必须跨 rank 一致；
  当前服务 `max_num_seqs=1`（图尺寸恒 1）。开大 `max_num_seqs` 前须先统一跨 rank decode 图形状并重跑 engram parity + full。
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
  （1/2/4/8/16/24/32）各捕获一份，依赖各 EP rank 的 decode bucket 与基线一致（同 `StaticPCIeEPBuffer` 前提）。
- 动态 prefill 路径为 eager，含精确计数交换带来的少量 host 同步；容量硬上限 `capA=8·n_max`、`capB=2·n_max`。
- 对称缓冲一次分配 ≈1.32 GB/卡（hidden=5120、max_tokens=2048、topk=6），`allocate_ep` 的 `num_bytes` 属性仍沿用保守
  size-hint 值而非真实分配字节数。
- 数值等价验证必须用固定轨迹的逐位 logprob（`parity`）：本机该模型/NPU 前向自身存在 bf16 归约抖动，即使 pcie 基线
  `temperature=0`/`top_k=1` 连跑两次贪心 token 序列也不一致（证据 `ub-greedy-diag*.log`），不能以贪心 token 逐字相等作判据。
