# static-opt task-9 最终裁决（2026-11-03）

## 裁决：REJECT（按既定决策规则），已 revert 旧版；GPU_OWNER=free
规则：parity PASS 且 A/B decode 增益≥15%（N=16 或 N=32）且 prefill 不退化>5% → adopt；否则 revert。
实测：parity PASS（4 次独立 PASS），prefill +207~210%（3.1x），**decode N=16 -9.4%（组内噪声~2%，判为真实回归）、N=32 +6.7%（<15%）** → 不满足 decode 门槛。

## Q1 parity 首轮 ref_ok=False vs 第二轮 PASS 的解释（非环境抖动）
- 两轮数值完全相同：bf16 y vs 手算参考 rel_L2≈4.2e-3，fp8≈3.97e-2。
- 首轮把参考判据写成"逐元素 torch.allclose(rtol=0.05, atol=0.05)"（固定小 atol）；bf16/fp8 在逐元素尺度上
  对绝对值小的元素必然失败，与全局相对 L2 4e-3 并不矛盾。=> 判据/容差问题，不是首轮环境问题。
- 第二轮判据：主判据=相对 L2（bf16<2%、fp8<10%，容差写明）；allclose 保留为信息行（atol=2x 同码重跑噪声地板});
  并新增：psum_equal + recv/rw bitwise + static-vs-v3 diff ≤ 2x 同码重跑噪声地板 + device 溢出=0。
- 干净权威 PASS 证据：parity_final_A3_20261103-111339.log（对最终安装字节 e5f4b9c7 跑）：
  STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7；溢出 drill check_after/strict_in_dispatch 全 PASS。
  另 A1/A2/A3 三组矩阵均 PASS（可复现 3 次）。

## Q2 N=16 decode -9% 的噪声分析
- before N=16 samples ms: [140.519, 59.856, 58.681] -> median 59.856, min 58.681
- after  N=16 samples ms: [125.969, 65.463, 64.344] -> median 65.463, min 64.344
- 丢弃首样本（两轮首个 generate 均含一次性开销）：before 58.681~59.856（组内离散 2.0%）；after 64.344~65.463（1.7%）。
  -9.4%（median）/ -9.7%（min vs min）远大于组内噪声 => N=16 回归大概率真实。
  解释：N=16 时 a2a 行数只降 23%（672→518），新增 overflow-watch 8 个小 kernel/层 + lean cast 的 gather/scatter
  固定成本占主导，NOZERO=0 仍付 memset；N=32 时 a2a 行数降 48% 才转正（+6.7%）。
- N=32 samples: before [178.344,96.119,96.288] after [149.637,89.806,88.0] -> 丢首样本 +6.8%/+8.6%，一致为正但 <15%。

## Q3/Q4 当前安装态与一键命令
- 当前 repo=旧版（已 revert，sha256_diff_count=0）：static 67caf51a…、v3 bea7e88d…；
  manifest.20261103-110534.json 为回滚证据；GPU_OWNER=free（现已释放，可直接跑 sweep）。
- Lead 提到的 md5 b6212ca1… = **staging 新版** pcie_ep_static.py 的 md5（对应 sha256=e5f4b9c754ca6d05060b14a5ce9ba578f7706320cf081e641dca8eff52b03c2a）；
  当前安装态（旧版）md5=636456ea…
- 若 Lead 决定按 prefill 收益破例 adopt（1 条命令，约 10 秒）：
    bash /home/mch/dev/static-opt-work/install/bench-noub/static-opt/install_pcie_ep_static.sh --install --with-v3-fix
  安装后：static sha256=e5f4b9c7…(md5 b6212ca1…)、v3 修复版 sha256=3a200487…
  建议默认 env（A3 配置）：DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1
    DEEPINFER_PCIE_EP_STATIC_NOZERO=0（OVERFLOW_WATCH=1、ARGSORT_FLOAT=0 为默认）
  回滚：install_pcie_ep_static.sh --revert /home/mch/dev/static-opt-work/install/manifest.20261103-110534.json
- examples/experiments_pcie_static_{parity,e2e}.py 已按 Lead 要求恢复到 repo examples/ 保留作证据（untracked）。
- 注意：若 adopt，A/B after 是 N=16 decode -9.4% 的版本；sweep 报告需标注该已知 decode 回归，或先按下一轮优化项（overflow-watch 降 kernel、C 再压）再跑。

---

## 追加：Lead 最终决策（2026-11-03，覆盖本轮 AB 规则裁决）
- AB_DECISION = REJECT（规则内：decode 未达 +15%，N16 -9.4% 真实回归、N32 +6.7%）。
- **LEAD_DECISION = ADOPT（override，综合口径）**：依据 prefill_tok/s/rank +209.6%(N16)/+207.4%(N32)、
  TTFT 批墙钟 5.996s→4.240s、2 个 correctness 修复（padding psum / v3 排序键 stride）、
  decode N16 -9.4%（已知回退，须在发布/报告标注）/ N32 +6.7%；用户目标含"更大吞吐、更低延迟"，预填/TTFT 收益决定性。
- Lead 已安装新版并跑 graph sweep：static md5 b6212ca1…（sha256 e5f4b9c7…）、v3 md5 bba2d14f…（sha256 3a200487…），
  env DEEPINFER_PCIE_EP_STATIC_NOZERO=0（A3 配置）；我未再改动 DeepInfer 文件、未占 GPU。
- 最终安装态/回滚点/一键回滚命令见 20261103-static-opt-round2.md §7 与 20261103-static-opt-final-install-state.md。
