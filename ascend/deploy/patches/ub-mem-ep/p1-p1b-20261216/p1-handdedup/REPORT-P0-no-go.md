# P0 跨层流水隐藏 combine 侧链：可行性评估与 no-go 记录（2026-12-16）

- 目标：验证是否能把 combine 侧链（copy_segments 2.95、wait_auto 4.60、combine_prep 4.40、twin alltoall 等，合计约 0.55–0.58 ms/层）从 N=32 主路关键路径隐藏，回收新 trace 中约 17.49 ms/step 的 `ub_tn_combine_final_kernel` 前主路等待。
- 代码依赖证据：DeepInfer `v25/read_src/mlp.py:596-657` 的实际顺序为 gate → dispatch → `routed_experts_forward` → `combine_begin(moe_out_hidden, handle)` → `shared_forward` → `combine_end(combine_state, shared_out)` → 返回 `moe_combined_hidden`；下一层 attention/MLP 的输入严格依赖 `moe_combined_hidden`，combine 侧链无法延迟到下一层主路计算。
- 实测时间线证据（`cap768ctrace-20261216-182400`，rank0，单层）：主路共享专家 `4608×5120 GEMM + swiglu + 5120×2304 GEMM` 仅约 0.098 ms；侧链 `combine_pack + copy_segments + signal/wait + combine_prep + twin + hcom_alltoallv` 约 0.58 ms；主路在自身共享专家完成后空等约 0.44–0.48 ms；40 层/步累计 17.49 ms/step。当前实现已经把唯一独立的共享专家计算与侧链重叠，之后主路无同层独立工作可做。
- 跨层/跨微批替代评估：把 N=32 拆成两个微批做跨层流水会重复读取专家权重，HBM 权重流下界从 22–30 ms/step 增至约 44–60 ms/step，超过可隐藏的 17.5 ms，预期负收益；不采用。单纯删除 `wait_auto`/fence 有竞态（旧实验也显示净收益为 0），不采用。
- 结论：P0 的“跨层流水隐藏 combine 侧链”在当前单层串行依赖与 8×950PR 双板拓扑下判为 **no-go（reject）**，不做错误正确性的无效实现；关闭判据按“拒绝并留证据”闭环。后续改为压侧链关键路径本身（P1 跨板 dispatch hand 压缩、P1b valid-only、P2 步边界/小算子、P3 GEMM/HBM），并保留 17.49 ms 作为侧链优化上限参考。
./REPORT-trace-20261216-182400.md
