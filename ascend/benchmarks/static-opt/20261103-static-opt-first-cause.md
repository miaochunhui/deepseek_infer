# static-opt task-9 首因报告（2026-11-03，GPU 窗口一轮即停）

## 0. 当前状态（已回滚，可直接接手）
- DeepInfer 已 revert 回旧文件，sha256 与 GPU 窗口开始前逐字节一致：
  - deepinfer/pcie_ep_static.py 67caf51a6ce7a03a91d51bbf3c1d74bf45e28260dc943f529b238a24e719486a（旧版）
  - deepinfer/pcie_ep.py        bea7e88d5498b9c0bb47c5a4c3934dbb6daf942f33ce1718b55419e4c0f2ae66（旧版）
  - REVERT verdict=PASS sha256_diff_count=0；examples/experiments_pcie_static_{parity,e2e}.py 已删除（新增文件）
- git status 与 preinstall 基线一致，无 static-opt 残留（pcie_ep.py / pcie_ep_static.py 仍为 ??，与原来相同）
- GPU_OWNER = free
- 新版本代码与全部测试脚本仍在 staging：/home/mch/dev/static-opt-work/install/（未装进 repo）

## 1. 首因（按严重度排序）
### ① LEAN_CAST 硬失败（阻塞）——NPU 不支持 fp8 张量的 index_copy_/index_put
- 现象：fp8=1 时 RuntimeError: index_copy_ ... call aclnnInplaceIndexCopy failed, error code 161002
- 最小复现（单卡，已探测）：对 dtype=torch.float8_e4m3fn 的 self 调 index_copy_ / __setitem__ / index_put_ 全部失败；
  与 shape、重复 index 无关（小张量也失败）。uint8 视图上的 index_copy_/scatter_ 正常。
- 修法（下轮，未验证）：cast 结果经 fp8.view(torch.uint8) 散射进 persistent buffer（零拷贝共享 storage），
  再以 fp8 张量交给 deep_gemm；SF 侧 dim1 index_copy_（int16）实测可用。
- 证据：npu_debug2/3.py 输出（见 evidence-20261103/），parity_A3_*.log（fp8 报错）

### ② 新版 y 与修后 v3 y 非 bitwise —— 判据问题，非实现 bug（重要澄清）
- 现象：bf16 与 fp8 路径均 psum_equal=True、recv_maxdiff=0、vs 独立手算参考 ref_ok=True（ref_rel_l2≈4.2e-3 bf16 / 3.97e-2 fp8），
  但 y_bitwise=False、y_diff_rows≈14-64、maxdiff 16-32。
- 首因证据：**同一条 v3 代码、同一输入连跑两次 y 也不 bitwise**：rel_l2≈3.7-4.4e-3、maxdiff=32（npu_debug1.py V3_DETERMINISM 行）。
  => NPU 上 y 的累加（combine 的 index_add_ 等）非确定性；bf16 累加顺序差异量级 = static vs v3 的差异量级。
- 结论：parity 判据应为 psum_equal + recv bitwise + y vs 独立参考 allclose/rel_l2 + y vs v3 的差异 <= 同码重跑噪声；
  不能再要求 NPU 上 y bitwise。该判据需 Lead/下轮确认后写进验收。
- 旧版 st3 parity 曾报 maxdiff=0.00000：当时形状更小（T=16/H=128/topk=2）且用手算参考 allclose，未做同码重跑噪声对照。

### ③ NOZERO 排除实验（Lead 假设被排除）
- A1 组 env：NOZERO=0 LEAN_CAST=0 CAP_MODE=legacy（旧行为+padding/key 修复，逐字节等价于旧 combine 的 zeros 语义）
- 结果：y_bitwise 仍 False（同②），psum_equal=True、recv_maxdiff=0、ref_ok=True；fp8 无硬错。
  => NOZERO/未初始化行不是 y 差异原因；与②的 NPU 累加非确定性一致。
- A 组矩阵结果（13 rows/组，parity_A{1,2,3}_093852.log）：
  - A1 (NOZERO=0, LEAN=0, CAP=legacy): bf16 psum=T/recv=0/ref_ok=T/y_bitwise=F；fp8 无错、同样 psum/recv/ref OK、y_bitwise=F
  - A2 (NOZERO=0, LEAN=0, CAP=stat)  : 同 A1（cap=74 生效），无硬错，y_bitwise=F（同②）
  - A3 (NOZERO=0, LEAN=1, CAP=stat)  : bf16 同 A1；fp8 硬报错（=①）

## 2. 真实发现（与性能优化无关的 correctness bugs，建议保留证据/下轮修）
- 旧 pcie_ep_static.py（当前已回滚回去的版本）接收侧 padding 行 psum 虚高：
  未写入行按 rexp=0 被 clamp 计入 local expert 0，psum[-1] 可超过 m_pad 上界（N=32/预填 T 大时越界/静默丢行可能；
  NPU 上越界 index_copy_ 可能不报错）。CPU 复现脚本：cpu_parity_smoke.py（旧版代码 vs 手算参考）。
- v3 pcie_ep.py 排序键 stride 不够（且旧 static 同样）：
  key = lex*(world*t+1)+src*(t+1)+rtok 的 stride < (src,rtok) 偏移上界 world*(t+1)-2；
  world>2（本机 world=7）时相邻 expert 组键区间重叠，偶发少量行被排到错误 expert 块（用错权重，静默数值错）。
  CPU 7 进程实锤：旧 v3 vs 修 key 的 v3 出现 16 行差异（cpu_precheck_20261103-091803.log v3_old_diff_rows_total=16）；
  修法一行：key=(lex*world+src)*(t+1)+rtok。修后 static vs 修后 v3 在 CPU 上逐 bit/psum/手算参考全 PASS。

## 3. A/B before 基线数字（旧文件，graph 模式，可供最终扫描口径参考）
- METRICS_ROW mode=before N=16 prefill_tok_s_per_rank=439.92 decode_step_ms=100.51
  decode_tok_s_per_gpu=159.19 decode_tok_s_per_user=9.949
- samples: short1=[2.212,2.871] long1=[5.986,6.008] outK=[4.482,3.817]；两次 decode step 样本=141.9ms/59.1ms（离散大，见下）
- 注：该次测量样本离散度很大（同 run 两次 decode step 相差 2.4x），A/B 需更长 repeats 或同进程交错才能分辨 <20% 的收益。

## 4. 未收项 / 下轮建议
- 若继续优化：先修 ①（uint8 视图散射）+ ②判据；再用 A2 组（NOZERO=0/LEAN=0/CAP=stat）验证 y 判据 → 再开 A/B（建议 repeats>=3 且同进程交错旧/新，或改用 interleaved 采样）。
- LEAN_CAST 是变更 B 的主要收益（cast 15361→518 行/层），但当前被 NPU fp8 index_copy 阻塞，不能上发布口径。
- CAP=stat 收益（C 96→74，a2a 行数 -23%）与 NOZERO 收益，理论仍在，但需在②判据修好后重测。
- 所有 staging 代码/脚本/证据保留在 /home/mch/dev/static-opt-work/install/ 与 /home/mch/dev/bench-noub/static-opt/。

## 5. 证据索引（/home/mch/dev/bench-noub/static-opt/）
- parity 一轮（新版默认）：parity_20261103-093409.log
- A 组三轮：parity_A1_093852.log / parity_A2_093852.log / parity_A3_093852.log
- CPU 预检（修 key 后全 PASS+v3 bug 实测）：cpu_precheck_20261103-091803.log
- A/B before：ab_before.json / ab_before_093328.log
- 只读探针：evidence-20261103/npu_debug1.py（非确定性）、npu_debug2.py / npu_debug3.py（fp8 index 算子不支持）
- 回滚 manifest：/home/mch/dev/static-opt-work/install/manifest.20261103-093319.json
