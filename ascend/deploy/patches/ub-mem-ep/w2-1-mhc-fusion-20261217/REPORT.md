# W2-1：NPU 融合 mhc_post + mhc_pre_apply_mix + RMSNorm + FP8 cast（隔离副本实现/设计）

- 席位：scheduled worker `agent-254`；root task `w2-1-mhc-fusion`；时间：2026-12-17 19:2x +08。
- 边界：只写本任务目录 `/data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-1-mhc-fusion/`；**未运行 NPU、未 SSH/复制远端、未改共享 DeepInfer/生产源码、fork、缓存或服务**。
- 判定行：`W2_1_MHC_FUSION verdict=HOST_READY_DEVICE_PENDING; FILES=2; HOST_STATIC=PASS; HOST_ORACLE=PASS(4 fixtures + zero row + 5 negative, 0 mismatch); NPU_RUN=NO; PROD_TOUCHED=NO; DEVICE_PARITY_PENDING=YES`

## 1. 交付物

| 文件 | 说明 |
|---|---|
| [PATCH](PATCH) | 相对 `pc-decode-path/src_snapshot`（即 DeepInfer 根 `a/` `b/` 前缀）的统一 diff，共 2 文件：修改 `hc.py`、新增 `asc/mhc_post_pre_norm.py`；`patch -p1` 实测干净应用且与候选源逐字节一致 |
| [src/.../hc.py](src/deepinfer/model_executor/models/v4_modules/hc.py) | 候选 `hc.py`：`_hc_fused_post_pre` 新增 NPU 分支、`_npu_mhc_fused_guard`、`_npu_fused_post_pre`；GPU `use_mega_mhc` 路径保持不变 |
| [src/.../mhc_post_pre_norm.py](src/deepinfer/model_executor/layers/tilelang_ops/asc/mhc_post_pre_norm.py) | 新 TileLang Ascend 融合 kernel（token-persistent）+ launcher `mhc_post_pre_norm_tn` |
| [host_oracle_selftest.py](host_oracle_selftest.py) | CPU 数值 oracle/selftest（numpy，无 torch；显式 f32/fmaf/bf16 RNE/e4m3 RNE/rstd_1ulp 补偿） |
| [host_static_checks.py](host_static_checks.py) | 语法、patch 范围/应用、融合/回退 token、UB 预算、guard 矩阵、oracle 自检 |
| [WINDOW_PLAN.md](WINDOW_PLAN.md) | 隔离 fork / 设备 parity / ABBA / 回滚窗口计划（本席未执行） |
| [tmp/selftest.out](tmp/selftest.out)、[tmp/static_checks.out](tmp/static_checks.out)、[tmp/sha256.txt](tmp/sha256.txt) | 本席现跑证据 |

## 2. 融合路径（C2 范围）

`hc.py:_hc_fused_post_pre` 在进入原分段路径前新增分支：满足 guard 时调用 `_npu_fused_post_pre`，由单个 token-persistent kernel 代替三段：

```text
baseline: combine_final -> mhc_post -> mhc_pre_apply_mix -> norm(+fp8 cast) -> prenorm gemm + sinkhorn mixes
fused:    combine_final -> [mhc_post + mhc_pre_apply_mix + RMSNorm + FP8 cast] -> prenorm gemm + sinkhorn mixes
```

- kernel grid：`T.Kernel(num_vec_cores)` + `T.Persistent([num_tokens], num_vec_cores, core_id, group_size=1)`，每个 work item 处理一个 token 整行（H=5120）；保持 `T` 动态、grid 静态（graph capture 安全），无 host sync/无动态分配。
- 数值顺序严格按 `w2-combine-final-fusion/DESIGN.md §5.1` 与 `asc/norm.py`/`rstd_1ulp.py` 现读：
  - post：`out[c] = vmul(y, post[c])`，再按 `r=0..3` 做 `vmula(res[r], comb[r,c])`；每个 c 单独 RNE→bf16 写回 `new_residual`，并重新以 bf16 读回参与 pre。
  - pre_apply_mix：`c=0 vmul`，`c=1..3 vmula`；RNE→bf16 得 `layer_input`（阶段间 bf16 舍入不省）。
  - RMSNorm：bf16 权重先精确展宽 f32 并乘 `out_scale`；平方和按 `pair_group=0..H/256-1`、`pair=0/1` 的四累加器顺序；`rstd` 用 `make_rstd_impl`（TwoSum + 补偿 rsqrt）；输出 `(x*rstd)*weight_scaled`，RNE→bf16 写 `y_bf16`。
  - FP8 cast：复用 `asc/norm.py` 的 `use_bf16_quant=True` 路径（H%256==0）：per-32 通道 bf16 abs-max、`FP8_AMAX_MARGIN=1e-4` 下限、`round_sf` UE8M0 指数、bf16 inverse、`e4m3` RNE；SF 按 NPU packed column-major 布局写入 `[packs=H/64, T] uint16`，`sf_storage.mT` 给出与 `norm()` 相同的 `[T, packs]` int16 视图（stride `(1, T)`）。
- 输出：`new_residual [T,4,H] bf16`、`y_bf16 [T,H] bf16`、`y_fp8 [T,H] e4m3`、`sf_storage [80,T] int16`；随后原样执行 `mhc_prenorm_gemm` + `mhc_reduce_split_sinkhorn_tn`（或通用 fallback）生成下一层 mixes，返回 `(y_fp8, sf.mT), y_bf16, HCLazyPostData`。
- UB 预算（H=5120，单版本）：**150,208 B = 146.7 KiB**（< 248 KiB；逐项见 `host_static_checks.py` 表）。

## 3. Fallback（guard 任一不满足均走原分段路径）

| 条件 | guard 实现 |
|---|---|
| NPU / 非 GPU / hc_mult!=4 / 非 shifted mHC | `self.use_npu_mhc_fused = PLATFORM.is_npu and self.hc_shifted and self.hc_mult == 4 and _NPU_FUSE_MHC` |
| T=1（首版只融合 T>1） | `num_tokens > 1` |
| 首层（无 lazy post） | 原 `if prev_lazy_data is None:` 分支，fusion guard 要求 `prev_lazy_data` 完整 |
| engram `hc_post_intervention` | `hc_post_intervention is None` |
| FFN mega_moe / extra_sf layout (`cast_kwargs` 非空) | `not cast_kwargs` |
| 非 fp8 / 粒度!=32 / SF dtype!=int16 | `ln.use_fp8`、`get_fp8_casting_granularity() == 32`、`PLATFORM.fp8_sf_type == torch.int16` |
| H 不满足 256 对齐或 H>5120 / fn 形状不符 / dtype/contiguity 不符 | `hidden % 256 == 0 and hidden <= 5120 and hc_modules.fn.shape == (24, hc_mult*hidden)` 等 |
| 末层/HCHead/nextn、非 shifted、hc_enabled=False、`DEEPINFER_FUSE_MHC_TN=0` | 不进入 `_hc_fused_post_pre` 或走原有 `_hc_pre` 分支/通用 mixes fallback；本 kernel 只替换 post/pre/norm 发射，原调用点逻辑不变 |
| 运行期回滚 | 环境变量 `DEEPINFER_NPU_FUSE_MHC=0`（无需改代码/重打补丁） |

GPU `use_mega_mhc` / `_mega_mhc` 分支逐字保留，未改 combine_final、未改侧链/事件/fence、未跨层、未拆分微批（符合 P0 no-go 约束）。

## 4. Host 检查结果（本席已执行，无 NPU）

命令与证据：`cd <task> && python3 host_static_checks.py`（输出 `tmp/static_checks.out`），`python3 host_oracle_selftest.py`（`tmp/selftest.out`）。

- **语法**：`hc.py`、`mhc_post_pre_norm.py` `py_compile` PASS。
- **Patch**：仅 2 文件（改 hc.py、新增 kernel）；在 `work/base` 干净副本上 `patch -p1` 成功且逐字节等于候选源。
- **静态 token/guard 矩阵**：融合分支、fallback 条件、GPU 路径保留、无 host sync token、`T.Persistent` 静态 grid、UB 预算 150,208 B 全部 PASS；另检查 kernel 有 4 处以上 `S.mem_bar` UB 写后读屏障。
- **数值 oracle 自检（`SELFTEST_W2_1 ALL_PASS`）**：
  - `FMA`：numpy f64 TwoSum 实现的 single-rounding fma32 与 libm `fmaf` 4000 组逐位一致（`SELFTEST_FMA32_MATCH_LIBM PASS`）。
  - `bf16` RNE tie（含正负与 -0）、`e4m3` RNE 已知值 PASS。
  - staged vs fused 逐字节 0 mismatch：T=2/H=256、T=4/H=512（out_scale=1.5）、T=8/H=1024、**T=32/H=5120 主 fixture**；比较 `new_residual`、`layer_input_bf16`、`y_bf16`、`y_fp8`、`sf_bytes`、`sf_u16` 六个输出全部 0 diff。
  - 零行 fixture（`FP8_AMAX_MARGIN`/`-0`）PASS。
  - 负例（证明 oracle 能发现语义偏差）：省略 post→pre 阶段 bf16 舍入、反转 pre 累加顺序、用朴素 `1/sqrt` 替代补偿 rstd、微小输出漏 `FP8_AMAX_MARGIN` clamp、交换 SF 字节对顺序，均产生 non-zero diff PASS。
- **vcadd 口径**：host oracle 默认将 64 lane `vcadd` 建模为 pairwise binary tree（`VCADD_ORDER=tree`；可切 `seq`）。staged/fused 使用同一归约模型；**硬件真实归约树顺序需由设备 parity 确认**（见 WINDOW_PLAN.md）。

## 5. 设备验证步骤（计划，本席未执行）

完整命令/验收行/回滚见 [WINDOW_PLAN.md](WINDOW_PLAN.md)。摘录：

1. **隔离副本**：沿用 `engram-isolation-pkg` 的 `prepare_exp_copy.sh`/`verify_isolation.py` 机制，把远端只读 `/home/mch/dev/DeepInfer` 复制到新的 `/home/mch/dev/bench-noub/perf-curve-20261215/p2-mhc-fusion/DeepInfer-exp-w2-1-mhc-fusion`（排除大目录，JIT/profiler/tmp 重定向到 `OUT`，生产 manifest/缓存前后比对不变），对新副本应用本 `PATCH`，保留反向 patch/回滚备份。
2. **D0 编译/静态**：远端 Python 3.12 下 `py_compile` + TileLang JIT 编译/prewarm 新 kernel（含 `T=32,H=5120` 的形状特化），确认无 host sync、单 `__global__`/Tetlang 约束、graph capture 可捕获；保留首轮编译失败证据。
3. **D1 kernel 级逐位 parity**：独占窗口 `window.lock` 下停服/隔离 NPU，同输入分别跑 A=`DEEPINFER_NPU_FUSE_MHC=0`（staged）与 B=默认（fused），T∈{2,4,8,16,32}、H=5120（另 H=256/1024 小形状），比较 `new_residual`、`y_bf16`、`y_fp8`、`sf_bytes`/`sf_u16` 逐字节 0 mismatch；覆盖零/极小行、out_scale!=1、负值/RNE tie。
4. **D1 fallback 矩阵**：T=1、engram 层（`hc_post_intervention`）、首层、末层/HCHead、非 shifted、`use_fp8=False`、`cast_kwargs` 非空、`DEEPINFER_NPU_FUSE_MHC=0`：A/B 输出与单走 staged 行为一致，确认 fallback 未改变原路径。
5. **D2 真实模型 parity**：用现有 `real_model_tn_parity.py`/`compare_real_parity.py` 同窗 A/B，N=32 decode（加 T=1 小 bucket），比较 logits/采样 token；优先 bit-exact，如硬件累加顺序差异需按现有 parity 比较器容差明确记录，不得静默放宽。
6. **D3 N=32 ABBA 性能窗**：A=`DEEPINFER_NPU_FUSE_MHC=0`、B 默认，四臂 A1→B1→B2→A2、独立 JIT cache、gate5 N=32；记录 `decode_step_ms`/tok/s、drift 门、服务 restore active/npu_ok=8、prod cache delta 0；trace 核对 `mhc_post_fwd_asc_kernel`/`mhc_pre_apply_mix_fwd_asc_kernel`/`_norm_kernel` 被融合 kernel 取代、`combine_final` 与 `pre_cf_gap` 不变。审计基线参考 1.0429 ms/step、目标 0.3–0.6 ms/step（估算，非承诺）。

## 6. 边界、风险与未验证项

- **未在 TileLang/Ascend 编译器上编译或运行**：当前仅 host Python 语法/静态/token 检查与 numpy oracle；设备 D0 可能暴露 TileLang API 细节（例如 `S.vselr` 广播参数、`T.Tensor(..., sf_bytes_ub.data)` 别名作用域、SimtVF 从 UB 读/向 GM 写 `sf`、`T.copy` 的 `residual[pid,0,0]` 2D 切片、`T.float32(...)` 常量写法）。失败时保留首轮证据并在隔离副本修正，不改生产。
- **SF 布局**：按 `norm` wrapper 的 NPU `m_pad=T`、`pack_dtype=int16` 实现 `[packs=80, T]` 底层存储、`mT` 返回 `[T,80]` stride `(1,T)`；与 GPU `_mega_mhc` 的 int32/m_pad 对齐布局不同，设备 gate 必须核对 GEMM 消费端真实 stride。
- **vcadd 归约顺序**：host oracle 采用 pairwise tree 假设；若硬件顺序不同，可能表现为 rstd 1 ulp 级差异（进而偶发 bf16/fp8 不同）。设备 D1 先核对 staged-vs-fused 的 kernel 级字节相等；若出现差异，按硬件归约重写 oracle 或调整累加顺序后再判，不直接宣称 bit parity。
- **未融合部分（另设 stretch 门）**：本次 C2 只做 post + pre_apply_mix + RMSNorm + FP8；`tf32_hc_prenorm_gemm` + `mhc_reduce_split_sinkhorn` 仍按原路径在新 residual 上执行，未回收该段 0.3–0.6 ms/step（stretch 0.8–1.2 总目标）。
- **T=1 与 cast_kwargs/extra_sf**：首版回退原路径，不承诺覆盖；`hc_shifted` 需在设备上由模型配置/日志确认（trace 序列支持但代码未打印）。
- 收益数字来自 W2/W3 审计的估算与历史 trace（N=32 8-rank median；`mhc_post` 0.1907 + `mhc_pre_apply_mix` 0.1581 + `_norm_kernel` 0.6941 = 1.0429 ms/step），**未在本任务实测，不可写成已兑现**。

## 7. 产物清单（task 目录）

```text
w2-1-mhc-fusion/
├── PATCH                         # 2 文件 unified diff（a/ b/，相对 DeepInfer 根）
├── REPORT.md                     # 本文件
├── WINDOW_PLAN.md                # 隔离 fork / 设备 parity / ABBA / 回滚窗口计划
├── host_oracle_selftest.py       # CPU 数值 oracle/selftest
├── host_static_checks.py         # 语法/静态/patch/guard/UB 检查
├── src/.../hc.py                 # 候选 hc.py
├── src/.../mhc_post_pre_norm.py  # 新融合 kernel + launcher
├── work/base/...                 # baseline 副本（仅供 patch 应用校验）
├── work/apply/...                # patch 应用后副本
└── tmp/                          # selftest.out / static_checks.out / sha256.txt / pyc
```
