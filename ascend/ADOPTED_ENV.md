# 采纳运行环境（adopted env，round3 / v9 数据口径）

> 依据：static-opt round3 GPU 窗口（2026-11-03 12:38–12:48）+ Lead `LEAD_DECISION = ADOPT (override)`。
> 代码：`pcie_ep_static.py` sha256 `5058d409ea52688c636963de5ea99f604c184a91fff4cac2d306bdd9dcaf5c1f`
> （md5 `af6d57234fba4f72a3e3e06e29bf89e5`）；`pcie_ep.py` sha256 `3a2004874fefe5c7f889bc54788583e5d9e301cd0bf64dd3e9e565059b9b678b`（v3 排序键修复）。

## 必须设置

```bash
DEEPINFER_PCIE_FALLBACK=1
DEEPINFER_PCIE_ENGRAM=1
DEEPINFER_PCIE_EP=1
DEEPINFER_PCIE_EP_STATIC=1                 # 使用 graph-safe 静态 EP
DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1         # decode 走真实 device-only engram fetch
DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat     # 统计安全容量（默认 stat；legacy=C=n 可回退）
DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1       # 仅对有效行 cast（默认 1）
DEEPINFER_PCIE_EP_STATIC_NOZERO=0          # round3 采纳口径（显式关掉 empty 优化）
DEEPINFER_PCIE_EP_STATIC_CAP_SIGMA=6       # round3 默认 6（旧默认 8）
DEEPINFER_PCIE_EP_STATIC_CAP_MARGIN=16     # round3 默认 16（旧默认 32）
DEEPINFER_DISABLE_SYNC_GUARD=1
ASCEND_GLOBAL_LOG_LEVEL=2
DEEPINFER_USE_NEXTN_DECODE=0
DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216 # chunk=512，绕 CANN 9.2.1 bisheng q>=1024 segfault
```

## 容量公式（CAP_MODE=stat）

`C = min(n, ceil(n/world + SIGMA*sqrt(n*(1/world)*(1-1/world))) + MARGIN)`，`n = T×topk`，topk=6，world=7。
round3 6σ+16：decode N=16 → C≈51；N=32 → C≈73；prefill chunk=512（n=3072）→ C≈572。
二项尾概率 worst-case ≈ 1.6e-11；溢出用 device 计数器 + `OVERFLOW_WATCH=1`（accumulated-max，~4 kernel/层）loud 捕获。
回退：`DEEPINFER_PCIE_EP_STATIC_CAP_MODE=legacy` 恢复 `C=n` 最坏值旧行为。

## 其它默认值

`DEEPINFER_PCIE_EP_STATIC_OVERFLOW_WATCH=1`（reduced 实现：accumulated-max）、
`DEEPINFER_PCIE_EP_STATIC_STRICT=0`、`DEEPINFER_PCIE_EP_STATIC_ARGSORT_FLOAT=0`。
这些 `DEEPINFER_PCIE_EP_STATIC_*` 开关由 `pcie_ep_static.py` 直接读取 `os.environ`（未注册进 `environ.py`）。

## 已知回退

round2 曾出现 decode N=16 −9.4%；round3 已修复为 **+8.7%**（N=32 +13.8%，min 口径 +15.2%）。
严格 median≥+15% 门槛仍差 1.22pp，本仓按 Lead override 采纳并如实标注（见 `deploy/docs/RESULTS.md`）。

## v13 生产部署（静态 EP 安全版，2026-11-03）

- 安装态 pcie_ep_static.py = md5 33aa04d849295847c91aa52d10119302（sha256 5c8154d86a35af0fcf7a70726cbb8bdadf26cbbfe7957472b88181ab543713bf）；基线 af6d57234fba4f72a3e3e06e29bf89e5。
- 补丁：deploy/patches/v13-static-ep-safe.patch（+156/-2，6 hunks）。
- 默认 env：DEEPINFER_PCIE_EP_STATIC_PREFILL_DYN=1（prefill 动态 per-peer + 变长 a2a，invalid 行均匀分散）、DEEPINFER_PCIE_EP_STATIC_DECODE_CAP_MODE=stat（6 sigma + 16）、loud 溢出检查、capture 常量路径。
- 安装/回滚/冒烟判定行见 deploy/docs/V13_STATIC_EP_SAFE.md。
