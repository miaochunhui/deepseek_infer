> WARNING 更正（2026-11-04）：v13 数据不可引用（decode 容量溢出态），以 v13.1 重测为准。
> 详见根目录 CORRECTION-20261104-v13-capacity-overflow.md。

> ✅ v13 已正式发布（2026-11-03）：v13 为安全容量正确数据，可引用；v11 数字为容量溢出态历史数据，不可引用（见 CORRECTION 文档）。

# DeepSeek-V4.1-Flash × 7×昇腾950PR（PCIe，无 UB）· EP7 回退推理 · Graph-safe

本仓把 `deepseek-ai/DeepInfer` 在 **7 卡昇腾 950PR（PCIe 互联、无 UB）** 上跑 DeepSeek-V4.1-Flash
EP7 推理所需的**全部代码改动、部署脚本、配置模板与最终基准数据**打包到一处，目标：任何人可访问、可本地部署、可复现。

核心内容：
- **PCIe 回退层**：无 UB / 奇数 rank 下绕开原生 DeepEP（要求偶数 rank + UBMEM 对端访问），用 HCCL 实现
  EP dispatch/combine 回退（v3 动态版 + graph-safe 静态版）。
- **Graph-safe 推理**：dispatch/combine 与 engram fetch 全部 device-only、定长形状，decode 可被 NPU graph 捕获
  （真机 7/7 rank `All graph capturing finished`）。
- **真实 device-only engram fetch**：两轮定长 all_gather，无 host 同步；与 host fetch 7 卡 parity `maxdiff=0`。
- **round3 静态 EP（已采纳，Lead override）**：统计安全容量 C=mean+6σ+16 + 仅有效行 cast + v3 排序键修复；
  相对旧基线 decode N=16 **+8.7%**、N=32 +13.8%（min +15.2%），prefill **+225~228%**，TTFT **−47~−55%**。

## 快速开始（从零本地部署，约 10 条命令）

```bash
# 0) 前置：7×Ascend 950PR（PCIe，无 UB）+ CANN 9.2.1 + 950-ops + driver 25.7.rc1.12；python 3.12 venv
git clone https://gitlab.ai4everyone.top/mch/deepseek_v41f_ascend.git && cd deepseek_v41f_ascend
git clone https://github.com/deepseek-ai/DeepInfer.git DeepInfer
cd DeepInfer && git checkout $(cat ../BASE_COMMIT.txt)                    # 上游基线 commit
for p in pcie-fallback pcie-epbuffer-static pcie-engram-graphsafe model-runner-lazy-graph graphsafe-bench-scripts; do
  git apply -p1 ../deploy/patches/$p.patch; done                          # 5 件代码补丁（按序）
cd vendor/FlashMLA && git apply -p1 ../../../deploy/patches/flashmla.patch && cd ../..
cd vendor/DeepSelect && git apply -p1 ../../../deploy/patches/deepselect.patch && cd ../..
# 重建 CANN/950-ops/vendor wheel：按 deploy/docs/RUNBOOK_FIX_ASCEND_STACK.md（含 GRID_SHAPE=28、gcc toolchain）
source ../deploy/env/deepinfer-env.sh.template   # 按本机路径改 model dir / venv / CANN
python3 ../deploy/scripts/verify-env.py && python3 ../deploy/scripts/verify-model.py --model-dir $DEEPINFER_HF_MODEL_DIR
python3 examples/experiments_pcie_engram_parity.py --mode npu --ranks 7    # 正确性：ENGRAM_PARITY verdict=PASS
python3 examples/experiments_pcie_metrics.py --seqs 16 --out_tokens 16 --repeats 3 --eplb 0 --mode-label graph_real --out_json /tmp/m.json
```

> 模型权重 **不在本仓**（约 510GB）。按官方发布渠道获取到本地目录，用 `DEEPINFER_HF_MODEL_DIR` 指向；
> 也可用 `deploy/tools/download_model.py` 做断点续传（不发布权重）。

## 前置条件

| 项 | 要求 |
|---|---|
| 硬件 | 7×Ascend 950PR，PCIe 互联、**无 UB**（本仓为无 UB 回退实现；有 UB 的 8 卡机另行切换） |
| CANN | 9.2.1（含 950-ops → `libhccl.so`、原生 aclnn）；驱动 25.7.rc1.12 |
| DeepInfer | 上游 `github.com/deepseek-ai/DeepInfer` @ `BASE_COMMIT.txt` 的 commit |
| Python | 3.12 + torch/torch-npu + vendor 算子 wheel（重建步骤见 RUNBOOK） |
| 模型 | DeepSeek-V4.1-Flash HF 格式权重（本地路径，不随仓发布） |

## 环境变量（采纳口径见 `ADOPTED_ENV.md`）

```bash
export DEEPINFER_HF_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216
export DEEPINFER_PCIE_FALLBACK=1 DEEPINFER_PCIE_ENGRAM=1 DEEPINFER_PCIE_EP=1
export DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1
export DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0
export DEEPINFER_DISABLE_SYNC_GUARD=1 ASCEND_GLOBAL_LOG_LEVEL=2
```

## 冒烟 / 正确性 / 性能

- 环境：`python3 deploy/scripts/verify-env.py`；HCCL：`python3 deploy/scripts/verify-hccl.py --ranks 7`
- 正确性：`examples/experiments_pcie_engram_parity.py --mode npu --ranks 7`（expect `ENGRAM_PARITY verdict=PASS`）
- 性能：`examples/experiments_pcie_metrics.py`（分形状预热 + 分相计时；口径见 `deploy/docs/GRAPHSAFE.md`）
- 终版数据与复现命令：`deploy/docs/RESULTS.md` / `deploy/docs/RESULTS_SUMMARY.md`

## 已知限制

1. **N=64 decode graph capture 会触发 HCCL 250s 超时**，当前扫描止于 N=32（N=64 取消）。
2. **e2e seeded token 级对比 inconclusive**：同码重跑 token 也不同（EP 非确定性），正确性以 engram parity `maxdiff=0` 为准。
3. 本仓面向 **7 卡 PCIe 无 UB** 特定机型；8 卡 UB 机需按 `deploy/docs/DEPLOY.md` 切换原生路径。
4. round3 静态 EP 的 decode 增益 N=16 +8.7%、N=32 +13.8%（median；min 口径 +15.2%），仍低于严格 +15% median 门槛（Lead override 采纳，见 RESULTS）。
5. zero-hook（`DEEPINFER_PCIE_ENGRAM_ZERO_HOOK`）仅链路验证，数值错误，不可用于结果。

## 目录

```
README.md  MANIFEST.json  BASE_COMMIT.txt  ADOPTED_ENV.md  LICENSE-NOTES.md
deploy/
  patches/   # 5 件代码补丁 + vendor 补丁/包装器/回滚参考
  scripts/   # verify-*、benchmark、run-*、render_results、restore_verify
  env/       # deepinfer-env.sh.template
  tools/     # download_model.py
  docs/      # GRAPHSAFE.md / DEPLOY.md / RUNBOOK_FIX_ASCEND_STACK.md / RESULTS*.md
benchmarks/  # 小而可复现的最终 JSON/报告（大日志在 3FS，见 benchmarks/NOTES.md）
```

## 在线页面

- 开源项目索引：https://docs.ai4everyone.top/projects/opensource/
- 生产部署口径 v13：静态 EP 安全版 pcie_ep_static.py md5 33aa04d8（补丁 deploy/patches/v13-static-ep-safe.patch；默认 prefill_dyn=1、decode cap mode=stat、loud 溢出检查；安装/回滚见 deploy/docs/V13_STATIC_EP_SAFE.md）。
- 在线页 v13（已失效，见 2026-11-04 更正；数字不可引用）；同源 sha a7914273fa6a3cc0d8b8f1cf728b7c6cf5597ae49c0273997f3c071e6a810e6e）：N=16 prefill 1287.9 tok/s/rank、decode 290.7 tok/s/GPU（18.17 tok/s/user）、TTFT_est 1235 ms；5 点典型工况（N=1,4,8,16,32），安全容量口径见 deploy/docs/RESULTS.md。
- 昇腾 950PR · DeepSeek-V4.1-Flash 推理部署（面向用户）：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f.html
- 面向开发者版：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-v1.html

## 许可

上游 DeepInfer / 昇腾算子仓库的许可与再分发边界见 `LICENSE-NOTES.md`；本仓**不包含模型权重**。
