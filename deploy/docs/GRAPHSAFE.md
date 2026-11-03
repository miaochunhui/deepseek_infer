# GRAPHSAFE —— 7×950PR（PCIe 无 UB）Graph-safe 推理：设计、口径与回滚

> 面向本仓使用者的精简版；完整开发记录在内部 a5 仓。数据口径 = round3（v9）；对外页面见 README 链接。

## 结论

- 7/7 rank decode **NPU graph 捕获成功**（真机日志 `All graph capturing finished`，7 行/次）。
- engram **真实 device-only fetch** 与 host fetch 7 卡 parity 逐 case `maxdiff=0`（`ENGRAM_PARITY verdict=PASS`）。
- round3 静态 EP（Lead override 采纳）：相对旧基线 decode N=16 **+8.7%**、N=32 +13.8%（min +15.2%），
  prefill **+225~228%**、TTFT **−47~−55%**；严格 median≥+15% 门槛差 1.22pp，如实标注。
- 旧 zero-hook 探测数字已作废（数值错误，仅链路验证；对应开关 `DEEPINFER_PCIE_ENGRAM_ZERO_HOOK`）。

## 组成

1. **PCIe 回退层**（`pcie_ep.py` v3 + `pcie_ep_static.py`）：dispatch/combine 全设备侧（argsort/cumsum/
   scatter_add/index_*，无 `.item()`/`.cpu()`/nonzero）；静态版按 peer **等长切分**，all_to_all 形状编译期固定。
   容量 stat 模式 `C=min(n, ceil(n/world+6σ)+16)`（decode N=16 C≈51 / N=32 C≈73 / prefill C≈572），
   device 溢出计数 loud；`CAP_MODE=legacy` 可回退 `C=n=T×K`。
2. **engram device-only fetch**（`pcie_engram.py: fetch_graph_safe`）：两轮定长 all_gather；`-1` 取零；
   越界行 drop + counter；prefill 仍走 host fetch（数值 oracle）。
3. **decode graph 捕获**：`model_runner.py` 图 runner 懒创建（capture 前才建，避免加载期 OOM）；
   前提 = 不设 `DEEPINFER_ENFORCE_EAGER`、静态 EP + GRAPH_SAFE 开、gpu_mem≤0.85、chunk=512、无孤儿进程。

## 开关（默认全关；采纳口径见根 `ADOPTED_ENV.md`）

`DEEPINFER_PCIE_FALLBACK` / `PCIE_ENGRAM` / `PCIE_EP` / `PCIE_EP_STATIC` / `PCIE_ENGRAM_GRAPH_SAFE`
均默认 False；`PCIE_EP_STATIC_*`（CAP_MODE/CAP_SIGMA/CAP_MARGIN/LEAN_CAST/NOZERO/OVERFLOW_WATCH/STRICT）
由 `pcie_ep_static.py` 直接读环境变量。

## 部署（本仓路径）

```bash
cd DeepInfer
for p in pcie-fallback pcie-epbuffer-static pcie-engram-graphsafe model-runner-lazy-graph graphsafe-bench-scripts; do
  git apply -p1 ../deploy/patches/$p.patch; done
```
逐文件 sha256/顺序见 `deploy/patches/MANIFEST.json`；上游基线见 `BASE_COMMIT.txt`。

## 回滚

- 代码：按补丁逆序 `git apply -R -p1 <patch>`；或回到上游 BASE_COMMIT 重来。
- 静态 EP：`DEEPINFER_PCIE_EP_STATIC_CAP_MODE=legacy` 回旧容量行为；`DEEPINFER_PCIE_EP_STATIC=0` 回 v3 动态版。
- graph：`DEEPINFER_ENFORCE_EAGER=1` 关图；`unset DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE` 回 host fetch。

## 测时协议（`examples/experiments_pcie_metrics.py`）

- **同形状预热**：每个 (N, out_tokens) 先各跑一次完全相同形状，吃掉 JIT/EPLB 一次性开销。
- **差分口径**：decode 每步=(median t(out=1+K)−median t(out=1))/K；prefill tok/s=(pt_long−pt_short)·N/(Δt)；
  decode tok/s/user=1/每步；tok/s/GPU=N/每步（agg7=EP×）。
- **稳态**：`--eplb 0`；repeats≥3 取中位并报离散度。
- **TTFT**：`ttft_est=(t_long1−t_short1)+decode_step`（推导值，注明 derived）；原始 ttft_batch 含每次
  generate ~2.7-2.8s 引擎占位步固定开销，**不发布**。
- 已知限制：N=64 capture 触发 HCCL 250s 超时（扫描止 N=32）；eager-static prefill/TTFT 未测；
  eager 对照 K=64/repeats=2。

## NPU 设备健康与停用策略

- 任一卡 `npu-smi info -t health -i N` ≠ OK → **不启长任务、不并发**，只允许短任务分片+增量落盘。
- 复位（需 root）：`echo Y | npu-smi set -t reset -i <card> -m 1`（必须管道 Y 且带 `-m 1`），
  逐卡复位后 `info -t health -i 0..6` 全 OK、`current-fault-event` count=0；先 N=1 短 smoke 再放全量。
- 故障码示例：`8C4BA00C`（driver_kernel，General Software，不可恢复）——本机曾出现 card 0/1/5/6，
  经上述复位恢复（7/7 OK，2026-11-03 12:25 +08:00）。

## 未收 / 下轮

1. decode 优化（目标 +15%）：overflow-watch 再降 kernel、容量 C 再压、同进程交错 A/B（repeats≥5）。
2. e2e seeded token 对比 inconclusive（EP 非确定性）；下轮同进程 twopass 归因。
3. N≥64 需拆 capture 档或调低 max_num_seqs 后重测。
4. 8 卡 UB 一体机切原生 DeepEP 路径（见 DEPLOY.md）。
