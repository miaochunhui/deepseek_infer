# v13.8 (gated): v13.7 + dispatch token→peer dedup + num_reqs gate

> 本文件由 sync-public-v138.py 从 benchmarks/v138_kernel_dedup.json 渲染；内部发布门全 PASS（component 7-rank, interleaved 5pt, graph 7/7, overflow=0）。
> GPU 机已安装 gated 版本（Lead 执行；所有 flags 默认 OFF）；model_runner 9c028acd 未变。

## 补丁（base = v13.7 installed）

| role | file | md5 | sha256 | base installed md5 |
|---|---|---|---|---|
| pcie | pcie_ep_static.trim_async_dedup_gate.py | 119a2f0caaac5159699d8bed27e8573e | 7585b72c6fafc8457b7b5e6fd7353fc4… | cbd3addd2325ff7725f931f2539b52d0 |
| mlp | mlp_dedup_gate.py | f9e66a908e5ad5aaa50931513b2b48a0 | 950f777305daf1209d40083d1d89a390… | 6be695b47e6a34777715d1fcb7b13dcf |

## 开关（v13.7 flags + DEDUP + DEDUP_MIN_REQS；默认全关）

| flag | 值 |
|---|---|
| DEEPINFER_KERNEL_TRIM | 1 |
| DEEPINFER_PCIE_EP_STATIC_ASYNC_COMM | 1 |
| DEEPINFER_PREFILL_CHUNK2_OVERLAP | 1 |
| DEEPINFER_PREFILL_CHUNK2_MIN_REQS | 4 |
| DEEPINFER_PREFILL_CHUNK2_MIN_TOKENS | 0 |
| DEEPINFER_PCIE_EP_DISPATCH_DEDUP | 1 |
| DEEPINFER_PCIE_EP_DISPATCH_DEDUP_MIN_REQS | 4 |

## 机制

- 发送侧按 (dest_peer, token) 分组：每组一行 activation/SF + meta[k,spec,expert,wt]；invalid 路由保持单行。
- 接收侧 repeat_interleave 展开回 per-route 行，重建原 per-sender 路由顺序，再复用既有 lex/key/perm/psum/pos_pad/cast 路径。
- 纯复制、无浮点重结合 ⇒ bitwise；combine 仍 per-route，meta send_split/recv_split 保持 route-level 以喂回 combine a2a。
- 运行门：dedup 仅在 prefill dyn 且 InputMetadata.num_reqs ≥ 4 时启用（DEEPINFER_PCIE_EP_DISPATCH_DEDUP_MIN_REQS=4，默认关）；N1 自动关闭、由 v13.7 路径服务（+3.9% prefill 来自 trim/async 基线）。
- 全部 flags 默认 0/off ⇒ serial byte-identical 路径。

## 组件门：7-rank

- DEDUP_COMP_SUMMARY=PASS；ranks=7；bitwise: psum / pos / x / fp8 / sf / y
- dispatch 行数 reduction 26.6–33.9%（avg 30.1%）

## 最终 interleaved 5pt（base1 → cand → base2，seqs 1/4/8/16/32，AIV+g1+batch2048，repeats=2）

| N | prefill base→cand | delta | decode_step ms base→cand | delta | TTFT_est ms base→cand | delta |
|---|---|---|---|---|---|---|
| 1 | 441.9 → 459.3 | +3.9% | 35.54 → 35.37 | -0.5% | 250.5 → 242.2 | -3.3% |
| 4 | 830.7 → 1034.7 | +24.6% | 51.41 → 50.70 | -1.4% | 508.9 → 418.0 | -17.9% |
| 8 | 1812.9 → 2100.4 | +15.9% | 65.09 → 64.98 | -0.2% | 484.3 → 426.8 | -11.9% |
| 16 | 2052.2 → 2484.3 | +21.1% | 89.17 → 89.13 | -0.0% | 829.9 → 701.0 | -15.5% |
| 32 | 1685.8 → 1895.2 | +12.4% | 130.25 → 130.40 | +0.1% | 1933.6 → 1734.5 | -10.3% |

- graph: 7/7（三臂）；overflow: 0
- component: PASS；5pt: PASS
- interleaved 5pt（seqs 1/4/8/16/32）PASS；N1 由 DEDUP_MIN_REQS=4 保护（dedup off）；收益集中在 N4–N32：prefill +12.4~+24.6%，ttft_est −10.3~−17.9%

## 限制

- v13.8 已在 GPU 机安装（Lead 更新；所有 flags 默认 OFF）；model_runner 9c028acd 未变；本页发布的是 gated 产物与 5pt 证据。
- 收益依赖显式开 flags；默认路径 serial byte-identical。N1（num_reqs<4）dedup 关闭，收益来自 v13.7 基线。
- 单窗口 interleaved 括号；引擎非确定 ⇒ 精度同级非 bitwise（dedup assemble 内部为纯复制 bitwise）。
- 行数减少 ~30% 是 dispatch 行数口径，不等于端到端等比例收益。
- 通信仍为 host-relay HCCL AIV ceiling 的 82.3%；GEMM/带宽结论沿用 v13.7（未变）。

## 安装 / 回滚

§§§
Lead 已在 GPU 机安装 gated：cp pcie_ep_static.trim_async_dedup_gate.py deepinfer/pcie_ep_static.py；cp mlp_dedup_gate.py deepinfer/model_executor/models/v4_modules/mlp.py
launch with v13.7 flags + DEEPINFER_PCIE_EP_DISPATCH_DEDUP=1 + DEEPINFER_PCIE_EP_DISPATCH_DEDUP_MIN_REQS=4（默认全关）
§§§

§§§
restore installed v13.7 pcie cbd3addd2325ff7725f931f2539b52d0 + mlp 6be695b47e6a34777715d1fcb7b13dcf from /home/mch/dev/handoff-patches/install_v138/ 备份
verify md5 cbd3addd… / 6be695b4…（model_runner 9c028acd 不变）
§§§

- 数据文件：benchmarks/v138_kernel_dedup.json sha256 7615c8303bc6b858ee06e6179c67c91fbf5dd47b39124b050201104e7c397ba1
- 补丁：deploy/patches/pcie-trim-async-dedup-gate-v138.patch / deploy/patches/mlp-dedup-gate-v138.patch
- 公开页：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-vers13-8.html
