# 最终安装态清单（round3，2026-11-03，供 a5 / v9 口径）

- static: /home/mch/dev/DeepInfer/deepinfer/pcie_ep_static.py
  sha256=5058d409ea52688c636963de5ea99f604c184a91fff4cac2d306bdd9dcaf5c1f
  md5=af6d57234fba4f72a3e3e06e29bf89e5
- v3: /home/mch/dev/DeepInfer/deepinfer/pcie_ep.py
  sha256=3a2004874fefe5c7f889bc54788583e5d9e301cd0bf64dd3e9e565059b9b678b
  md5=bba2d14f3213c6ae10518aff72d8c670（含排序键 stride 修复）
- 安装命令: bash /home/mch/dev/static-opt-work/install/bench-noub/static-opt/install_pcie_ep_static.sh --install --with-v3-fix
- manifest: /home/mch/dev/static-opt-work/install/manifest.20261103-123805.json
- 回滚点/命令:
  old static sha256=67caf51a6ce7a03a91d51bbf3c1d74bf45e28260dc943f529b238a24e719486a -> /home/mch/dev/handoff-patches/pcie_ep_static.py.orig.20261103-123805
  old v3     sha256=bea7e88d5498b9c0bb47c5a4c3934dbb6daf942f33ce1718b55419e4c0f2ae66 -> /home/mch/dev/handoff-patches/pcie_ep.py.orig.20261103-123805
  bash .../install_pcie_ep_static.sh --revert /home/mch/dev/static-opt-work/install/manifest.20261103-123805.json
- 运行 env（A3）: DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0
  其他默认: CAP_SIGMA=6 CAP_MARGIN=16 OVERFLOW_WATCH=1 ARGSORT_FLOAT=0
- 新增文件（untracked）: examples/experiments_pcie_static_parity.py、examples/experiments_pcie_static_e2e.py
- 验证: install --verify VERIFY verdict=PASS（4 文件 sha256 与 manifest 一致）
- 窗口结果: parity PASS（7/7）；graph capture PASS；A/B N16 +8.7%、N32 +13.8%（min +15.2%）；prefill +225~228%；TTFT -47~-55%
- 决策: AB3_DECISION=REJECT（严格 median≥15% 差 1.22pp）；**LEAD_DECISION=ADOPT(override)** -> round3 为 v9 数据口径
  （decode N16 +8.7%、N32 +13.8%(median)/+15.2%(min)、prefill +225~228%、TTFT -47~-55%；严格门槛差异记入口径，不阻塞）
- 健康窗口: GPU 窗口 6 次快照全 7/7 Health=OK、0 Alarm（round3_window/health_0*.txt）
- a5 同步: 由 a5-pack 执行；本轮安装态保持不动
