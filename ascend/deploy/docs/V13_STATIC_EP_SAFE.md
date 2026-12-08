# V13 静态 EP 安全版部署（生产变更，2026-11-03）

## 变更摘要

生产安装态 pcie_ep_static.py 从固定容量版切到安全版：
- prefill：动态 per-peer count + 变长 all_to_all（不再依赖单一 C 兜底长 prefill，消除长 prefill dispatch 溢出根因）
- invalid 行均匀分散（避免无效行聚集单 peer 造成计数长尾）
- decode：容量 stat 6 sigma + 16 为默认（DEEPINFER_PCIE_EP_STATIC_DECODE_CAP_MODE=stat）
- capture 常量路径（图捕获分支保持形状/控制流常量）
- 溢出 loud 检查（overflow 计数 -> loud 失败，不静默截断）

| 项 | 值 |
|---|---|
| 基线 before | md5 af6d57234fba4f72a3e3e06e29bf89e5 |
| 安装态 after | md5 33aa04d849295847c91aa52d10119302 / sha256 5c8154d86a35af0fcf7a70726cbb8bdadf26cbbfe7957472b88181ab543713bf |
| 补丁 | deploy/patches/v13-static-ep-safe.patch（+156/-2，6 hunks；入库 sha256 615bf604f8771255e93f69dc17ffb4aa39ee4a1aa8343972e139dd1759ae53c8；原始绝对路径版 sha256 f2a2bb01f59b9123b4ca7a8e1507888ec2ef2d7c9350dc3d8518d14746a0f8d7） |

## 默认 env（v13 部署口径）

DEEPINFER_PCIE_EP_STATIC_PREFILL_DYN=1
DEEPINFER_PCIE_EP_STATIC_DECODE_CAP_MODE=stat
DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat
DEEPINFER_PCIE_EP_STATIC_CAP_SIGMA=6
DEEPINFER_PCIE_EP_STATIC_CAP_MARGIN=16
DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1
DEEPINFER_PCIE_EP_STATIC_NOZERO=0
DEEPINFER_PCIE_EP_STATIC_OVERFLOW_WATCH=1
（环境档 refbench；v13 数据 = 上述口径 + 5 点典型工况）

## 安装

cd DeepInfer
cp deepinfer/pcie_ep_static.py ../handoff-patches/static_safe_bak/pcie_ep_static.py.prod_before_v13adopt   # 若备份不存在
git apply -p1 ../deploy/patches/v13-static-ep-safe.patch
python3 -c "import hashlib;print(hashlib.md5(open('deepinfer/pcie_ep_static.py','rb').read()).hexdigest())"
# 期望 33aa04d849295847c91aa52d10119302

## 回滚

cp ../handoff-patches/static_safe_bak/pcie_ep_static.py.prod_before_v13adopt deepinfer/pcie_ep_static.py
# 或 git apply -R -p1 ../deploy/patches/v13-static-ep-safe.patch；恢复后核对 md5 = af6d57234fba4f72a3e3e06e29bf89e5

## 冒烟判定行（2026-11-03 22:34 窗口）

V13_OVERFLOW=0
V13_GRAPH=7
V13_EXIT=0
来源：bench-noub/megamoe-pcie/p4/v13_safe/{evidence.txt,overflow_check.txt,v13_outer.log}
（OVERFLOW_CHECK dispatch_overflow=0 safety_net=loud graph_capture=7/7；窗口 22:17-22:22，安装态切换记录 22:34）
本文件不新增性能数字；v13 性能数字见 deploy/docs/RESULTS.md（安全容量口径，5 点典型工况）。
