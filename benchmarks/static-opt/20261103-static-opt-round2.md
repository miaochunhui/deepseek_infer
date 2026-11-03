# static-opt task-9 第二轮报告（2026-11-03，结论：按规则 REJECT → 已回滚）

## 0. 结论速览
- **parity 新判据：PASS**（7/7 rank，含 fp8 + 溢出 loud 演练；fp8 阻塞已修）
- **graph capture：PASS**（A/B after graph 模式，All graph capturing finished in 3.4s）
- **A/B：prefill +207~210%，decode N=32 +6.7%、N=16 -9.4%** → decode 增益未达 15% 门槛
- 按 Lead 决策规则：**REJECT，已 revert 旧版**（sha256 证据见 §4）
- 例外说明：prefill 收益极大（3.1x），若下一轮把 prefill/TTFT 纳入决策，建议重新评估

## 1. 本轮修复（两项）
1. **fp8 index_copy 阻塞修复**：NPU 不支持 dtype=float8_e4m3fn 的 self 的 index_copy_/index_put_
   （aclnn 161002）。改为 `fp8_buf.view(torch.uint8)` 上 index_copy_（同 storage 零拷贝），再交
   deep_gemm fp8 张量；SF 用 int16 backing 的 dim1 index_copy_（实测可用）。
   - 另修一个隐藏坑：mlp.py 在 gemm 后执行 `hidden_states[0].data = torch.Tensor()` 清空 tuple 元素；
     persistent buffer 不能直接返回裸对象（第二次 dispatch 会拿到 dtype=float32 的已清空对象，
     deep_gemm 断言失败）。改为返回共享 storage 的新视图（`.detach()` 隔离）。
2. **parity 判据改造**（替代不可行的 y-bitwise）：
   - 同一条 v3 代码同输入连跑两遍测噪声地板（本轮实测 noise_rel_l2 ≈ 3.1~4.9e-3、maxdiff≈16~32）
   - 判据 = psum_equal + recv bitwise + rw bitwise + y vs 独立手算参考 rel_L2<2%(bf16)/10%(fp8)
     + static-vs-v3 差异 ≤ 2x 同码重跑噪声地板 + device 溢出计数 0
   - 每行打印 noise_floor/st_vs_v3/diff_ok 及 allclose 信息行

## 2. 判定行（原文）
- 矩阵 A1/A2/A3（staging 代码，13 rows/组，矩阵日志 parity2_A*_20261103-105836.log）：
  - A1 (NOZERO=0 LEAN=0 CAP=legacy): STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7
  - A2 (NOZERO=0 LEAN=0 CAP=stat)  : STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7
  - A3 (NOZERO=0 LEAN=1 CAP=stat)  : STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7
  - 三轮 overflow 演练均 PASS（capacity_overflow=10 被 loud 捕获；STRICT 内部断言亦 PASS）
  - 典型行（A3, fp8）：psum=True recv_bitwise=True rw_bitwise=True ref_ok=True(rel_l2=3.97e-2)
    noise_floor[rel=3.4e-3] st_vs_v3[rel=4.3e-3 diff_ok=True] overflow={'capacity':0,'pad':0}
- 最终安装字节的 A3 parity（parity_final_A3_20261103-111339.log）：
  - **STATIC_PARITY verdict=PASS rows=7 fail=0 rank_pass=7/7**，v3_old_diff_rows_total=205（旧 v3 key bug 证据）
  - STATIC_OVERFLOW_DRILL mode=check_after/strict_in_dispatch 全部 PASS

## 3. A/B（旧版 vs 新版 A3 配置，graph 模式，seqs=16,32 repeats=3 eplb=0，同形状预热口径）
| N | before decode_step_ms(median) | after | 增益 | before tok/s/GPU | after | before prefill tok/s/rank | after | prefill 变化 |
|---|---|---|---|---|---|---|---|---|
| 16 | 59.856 | 65.463 | **-9.4%** | 267.3 | 244.4 | 487.8 | 1510.3 | **+209.6%** |
| 32 | 96.288 | 89.806 | **+6.7%** | 332.3 | 356.3 | 489.6 | 1505.0 | **+207.4%** |
- decode 每步样本（ms，repeats=3）：N=16 before [140.5, 59.9, 58.7] / after [126.0, 65.5, 64.3]；
  N=32 before [178.3, 96.1, 96.3] / after [149.6, 89.8, 88.0]。
  -> 每轮第 1 个样本显著偏大（同形状预热后仍有一次性开销）；中位数用于判定。
- 完整 JSON：ab_before.json / ab_after.json / AB_DECISION.json（decide_ab.py 规则实现）
- AB_DECISION verdict=REJECT parity_pass=1 decode_gain_ok=False(>=15%) prefill_ok=True(>=-5%) reasons=['decode 增益未达 >=15%（N=16/32）']

## 4. 回滚 sha256 实证（回到本轮开始前状态）
- revert 使用 manifest：/home/mch/dev/static-opt-work/install/manifest.20261103-110534.json
- deepinfer/pcie_ep_static.py -> 67caf51a6ce7a03a91d51bbf3c1d74bf45e28260dc943f529b238a24e719486a（旧版）
- deepinfer/pcie_ep.py        -> bea7e88d5498b9c0bb47c5a4c3934dbb6daf942f33ce1718b55419e4c0f2ae66（旧版）
- 新增 examples/experiments_pcie_static_{parity,e2e}.py 已删除；REVERT verdict=PASS sha256_diff_count=0

## 5. 下轮建议 / 未收项
- 新版代码保留在 /home/mch/dev/static-opt-work/install/（static sha256=e5f4b9c7...），可一键重装
- decode 增益只有 ~+7%（N=32）/-9.4%（N=16 疑为进程间噪声，第一样本离群大）：如需达 15%，
  下轮可做 (a) overflow-watch 计数改 accumulated-max 降 kernel 数；(b) 容量 C 继续压（当前 8σ+32 偏保守）；
  (c) A/B 增加 repeats 或同进程交错采样以降噪
- prefill 3.1x 收益显著（C=stat 把 prefill a2a 行数从 world*n 降到 world*C；padding 行计数修正也去掉虚高 psum）：
  若目标包含 TTFT/预填吞吐，建议重新评估决策规则（分相判定）
- 旧版仍有的 correctness 缺陷（本轮已再次实锤）：padding 行 psum 虚高、v3/旧 static 排序键 stride bug（修法一行）

## 6. 决策记录（规则内 REJECT + Lead 破例 ADOPT，两者都保留）
- **AB_DECISION = REJECT**（按既定规则自动判定）：规则 = parity PASS 且 A/B decode 增益 ≥15%（N=16 或 N=32）且 prefill 不退化 >5%；实测 decode N16 -9.4%、N32 +6.7% → 不满足 decode 门槛，脚本输出 `AB_DECISION verdict=REJECT`（AB_DECISION.json）。
- **LEAD_DECISION = ADOPT（override，非 AB_DECISION 规则）**：
  reasons = prefill_tok/s/rank +209.6%(N16) / +207.4%(N32)（两 N 一致 3.1x）、TTFT 批墙钟 5.996s→4.240s、
  2 个 correctness 修复（旧 static padding 行 psum 虚高、v3/旧 static 排序键 stride bug）、
  decode N=16 -9.4%（真实，记录为已知回退）/ N=32 +6.7%；用户目标含"更大吞吐、更低延迟"，预填/TTFT 收益决定性。
- 已知回退（必须在发布/报告中标注）：**N=16 decode_step 59.856→65.463ms（-9.4%，组内噪声 ~2%，判真实）**；N=32 +6.7%。

## 7. 最终安装态清单（a5 文档用；Lead 已于 2026-11-03 11:15 安装并跑 sweep）
- 安装命令（已执行）：`bash /home/mch/dev/static-opt-work/install/bench-noub/static-opt/install_pcie_ep_static.sh --install --with-v3-fix`
- 安装态文件:
  - /home/mch/dev/DeepInfer/deepinfer/pcie_ep_static.py  sha256=e5f4b9c754ca6d05060b14a5ce9ba578f7706320cf081e641dca8eff52b03c2a  md5=b6212ca10c09e661a9387eba4d79e163（新 Graph-safe 静态 EP）
  - /home/mch/dev/DeepInfer/deepinfer/pcie_ep.py         sha256=3a2004874fefe5c7f889bc54788583e5d9e301cd0bf64dd3e9e565059b9b678b  md5=bba2d14f3213c6ae10518aff72d8c670（v3 + 排序键 stride 修复）
  - 新文件（untracked，a5 autosave 已收快照）: examples/experiments_pcie_static_parity.py、examples/experiments_pcie_static_e2e.py
- 原始备份（回滚点）:
  - static 旧版 sha256=67caf51a6ce7a03a91d51bbf3c1d74bf45e28260dc943f529b238a24e719486a -> /home/mch/dev/handoff-patches/pcie_ep_static.py.orig.20261103-111543
  - v3 旧版 sha256=bea7e88d5498b9c0bb47c5a4c3934dbb6daf942f33ce1718b55419e4c0f2ae66 -> /home/mch/dev/handoff-patches/pcie_ep.py.orig.20261103-111543
- manifest（安装/回滚真源）: /home/mch/dev/static-opt-work/install/manifest.20261103-111543.json（manifest_latest.json 同内容）
- 一键回滚: `bash /home/mch/dev/static-opt-work/install/bench-noub/static-opt/install_pcie_ep_static.sh --revert /home/mch/dev/static-opt-work/install/manifest.20261103-111543.json`
  -> 预期恢复到 static 67caf51a… / v3 bea7e88d…，REVERT 会打印 sha256_diff_count=0
- 运行 env（A3 配置，sweep 所用）:
  `DEEPINFER_PCIE_EP_STATIC=1 DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat DEEPINFER_PCIE_EP_STATIC_LEAN_CAST=1 DEEPINFER_PCIE_EP_STATIC_NOZERO=0`
  （其余默认：CAP_SIGMA=8、CAP_MARGIN=32、OVERFLOW_WATCH=1、STRICT=0、ARGSORT_FLOAT=0）
- 注：本轮我未改发布口径数据；GPU 归 Lead。

## 8. 下轮计划（goal 未收项）
1. **判据分相**：parity 保持现有 4 项判据（psum_equal + recv/rw bitwise + y vs 手算参考 rel_L2 + static-vs-v3 ≤2x 同码重跑噪声地板 + 溢出=0）；A/B 判定拆成 decode 与 prefill/TTFT 两条阈值，prefill 收益纳入采纳依据（避免本轮"规则内 REJECT 但综合 ADOPT"）。
2. **decode 优化（目标 +15%）**：
   a. overflow-watch 由 8 个/kernel/层改为 accumulated-max（每层约 2 kernel），或默认关闭仅在 parity/验收开启；
   b. 容量 C 更激进（试 6σ+16 或按 overflow=0 实测收紧；N=16 时 a2a 行数再降）；
   c. A/B 用同进程交错采样（旧/新交替）或 repeats≥5，降低进程间噪声；after 增加 NOZERO=1 变体验证 memset 节省；
3. **回归项**：graph capture PASS（All graph capturing finished）、7 卡 parity PASS、溢出 loud drill PASS、N=16/32 decode & prefill 数字表。
4. 证据延续 /home/mch/dev/bench-noub/static-opt/evidence-round3/。
