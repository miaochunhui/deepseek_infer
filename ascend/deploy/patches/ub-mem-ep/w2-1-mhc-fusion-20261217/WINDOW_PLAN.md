# W2-1 隔离 fork / 设备 parity / ABBA 窗口计划（未执行）

- 本文件只定义后续由 Lead/owner 在授权独占窗执行的步骤；本 worker 未 SSH、未复制远端、未跑 NPU、未改生产/缓存/服务。
- 目标：在隔离 DeepInfer 副本上验证 W2-1 融合 kernel 的编译安全、逐字节数值 parity（staged vs fused）、fallback 矩阵、真实模型 parity 与 N=32 ABBA 性能；任一 gate 失败保留首轮证据并回滚。
- 参考隔离机制：`p2/agent-tasks/engram-isolation-pkg/`（`prepare_exp_copy.sh` / `env_exp.sh` / `verify_isolation.py` / `rollback.sh`）与 `w2-1-mhc-fusion/PATCH`（sha256 见 `tmp/sha256.txt`）。

## 0. 前置（本地产物上传；只新建目录，不覆盖历史窗）

远端约定（沿用现有 perf-curve 路径）：`REMOTE=root@123.207.203.54:6020`，`ROOT=/home/mch/dev/bench-noub/perf-curve-20261215/p2-mhc-fusion`。

```bash
# 本地（由 Lead/操作席执行）：
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-1-mhc-fusion
ssh -p 6020 root@123.207.203.54 'mkdir -p /home/mch/dev/bench-noub/perf-curve-20261215/p2-mhc-fusion/scripts'
scp -P 6020 PATCH host_oracle_selftest.py host_static_checks.py WINDOW_PLAN.md \
  root@123.207.203.54:/home/mch/dev/bench-noub/perf-curve-20261215/p2-mhc-fusion/
```

## 1. 隔离副本准备（不触碰 /home/mch/dev/DeepInfer）

1. 以 `engram-isolation-pkg/prepare_exp_copy.sh` 为模板，使用 `EXP_ROOT=/home/mch/dev/bench-noub/perf-curve-20261215/p2-mhc-fusion`、`EXP_LABEL=w2-1-mhc-fusion`、`PROD_DI=/home/mch/dev/DeepInfer`，复制到 `DeepInfer-exp-w2-1-mhc-fusion`（排除 `*.profiler/extra-info/.git/__pycache__`；保留 `build/`、`vendor/`、`examples/`；预留 ≥1 GiB）。
2. 复制前/后对生产 `/home/mch/dev/DeepInfer` 做 sha256/符号链接 manifest 并 `cmp`；`verify_isolation.py` 检查所有可写路径（`TILELANG_CACHE_DIR`/`DEEPINFER_JIT_CACHE_DIR`/`EP_JIT_CACHE_DIR`/`TMPDIR`/`XDG_CACHE_HOME`/profiler）只在 `$OUT` 下，生产缓存计数不变，服务保持 active（准备阶段不跑 NPU）。
3. 应用补丁：`patch -p1 -d $EXP -i $ROOT/PATCH`，备份被改 `hc.py` 到 `$META/backup-patch-<ts>/`；反向 `patch --dry-run -R` 校验；核对只新增 `mhc_post_pre_norm.py` 并改 `hc.py`。脚本期望判定行：`W2_1_PREP verdict=PASS prod_unchanged=1 copy_size=...`。
4. 生产源码/服务/缓存零变更：任何 manifest/缓存/服务断言失败立即停手，不应用补丁、不进入窗口。

## 2. D0：编译/静态门（不占 NPU 或轻量窗口）

```bash
# 在 EXP 内（PYTHONDONTWRITEBYTECODE=1；JIT 缓存指向 $OUT/jit-D0）
python3 -m py_compile $EXP/deepinfer/model_executor/models/v4_modules/hc.py \
  $EXP/deepinfer/model_executor/layers/tilelang_ops/asc/mhc_post_pre_norm.py
PYTHONPATH=$EXP:$PYTHONPATH TILELANG_CACHE_DIR=$OUT/jit-D0 PYTHONDONTWRITEBYTECODE=1 \
  python3 -c "from deepinfer.model_executor.layers.tilelang_ops.asc.mhc_post_pre_norm import mhc_post_pre_norm_tn_kernel; print('IMPORT_OK')"
```

- 触发 `T=32,H=5120,eps=1e-6,out_scale=1.0` 的 TileLang JIT 编译（prewarm/最小调用），确认：单 `__global__`/kernel 约束、无 host sync、静态 grid（`T.Persistent`）、UB 预算 ≤ 248 KiB、graph capture 前可完成编译；核对生成的 device_kernel 中 `mhc_post`/`pre_apply_mix` 不再作为独立 kernel 发射。
- 首次编译若因 TileLang API/语法失败：保留失败日志与报错行，按报错修正 kernel 后重新 `py_compile`/JIT，覆盖 `PATCH` 并更新 sha256；不得静默绕过或改生产。
- 期望判定行：`W2_1_D0_COMPILE verdict=PASS kernel=... ub_bytes=150208 host_sync=none graph_static=yes`。

## 3. D1：kernel 级逐字节 parity（独占 NPU 窗，需 window.lock）

1. 入口检查：`flock -n /home/mch/dev/bench-noub/perf-curve-20261215/window.lock`；确认 `ub950-api.service` 非 active（或按既有窗口协议停服）、无残留 gate5/推理进程；记录 `npu_ok`、服务状态、进程 PID、prod cache delta 基线。
2. 测试驱动（在 `$EXP/examples/` 或 `$OUT` 内新增 host-only script，调用 `mhc_post_pre_norm_tn`；staged 基线用同输入调用 `mhc_post_fwd`/`mhc_pre_apply_mix_fwd`/`norm`）：
   - Fixtures：`T∈{2,4,8,16,32}`、`H∈{256,512,1024,5120}`、`hc_mult=4`、`out_scale∈{1.0,1.5}`、`eps=1e-6`；随机 normal、零行、极小行（触发 `FP8_AMAX_MARGIN`）、RNE tie 行、负值、`-0.0`。
   - 输出对比：`new_residual`（bf16 bits）、`y_bf16`（bf16 bits）、`y_fp8`（uint8 bytes）、`sf_storage`（int16/uint16 bytes，含 stride `(T,1)` 布局与 `[80,T]` 底层）；全部要求 0 mismatch。
   - 独立 CPU oracle 对照：把设备输入导出后跑 `host_oracle_selftest.py` 的 `staged_model`/`fused_model` 逐字节比对，定位差异属于 kernel 还是硬件归约顺序（`vcadd`）。
3. Fallback 矩阵（A=`DEEPINFER_NPU_FUSE_MHC=0` 与 B=默认必须一致）：T=1、engram 层（`hc_post_intervention`）、首层 `prev_lazy_data is None`、末层/HCHead、非 shifted、`use_fp8=False`、`cast_kwargs` 非空（mega_moe/extra_sf）、H 不在 guard、`DEEPINFER_NPU_FUSE_MHC=0` 全程）。
4. 退出与恢复：trap 恢复服务、验证 `active=active`、`nrestarts=0`、`npu_ok=8`、`healthz_ready=1`、prod cache delta 0；保存日志与失败证据，用新 `WIN_ID` 重跑不受旧失败影响。
- 期望判定行：`W2_1_KERNEL_PARITY verdict=PASS cases=N outputs=... mismatches=0 fallback_cases=... restore_ok=1 prod_cache_delta=0`。

## 4. D2：真实模型 parity（同窗或下一独占窗）

- 复用现有 `real_model_tn_parity.py` / `compare_p1b_parity.py` / `compare_relative_parity` 的 A/B 模式；A=`DEEPINFER_NPU_FUSE_MHC=0`，B=默认。
- 覆盖：N=32 decode（主），T=1 小 bucket，engram layer、末层、first layer；比较 logits/采样 token/诊断 JSON。优先 bit-exact；若硬件 `vcadd`/FMA 导致 1 ulp 差异，按现有 comparator 明确容差与判定行，不得放宽到掩盖错误。
- 期望判定行：`W2_1_REAL_PARITY verdict=PASS|TOLERANCE_PASS cases=... tokens_match=... logits_maxdiff=... restore_ok=1`。

## 5. D3：N=32 ABBA 性能窗（同 gate5 协议）

1. 四臂 A1→B1→B2→A2，A=`DEEPINFER_NPU_FUSE_MHC=0`，B=默认；各臂独立 `EP_JIT_CACHE_DIR`/`TILELANG_CACHE_DIR` 到 `$OUT/jit-<arm>`，避免互相预热污染。
2. 指标与门：`decode_step_ms`、tok/s、drift 门（沿用现有 ≤0.5%）、pair 同号、服务恢复 active/npu_ok=8/nrestarts=0、prod cache delta 0。
3. trace 核对：`mhc_post_fwd_asc_kernel`、`mhc_pre_apply_mix_fwd_asc_kernel`、`_norm_kernel` 被融合 kernel 取代；`ub_tn_combine_final_kernel`、side-stream combine_prep/twin、pre_cf_gap 不变；逐层调用数符合 T/层。
4. 结果口径：基线参考 `mhc_post 0.1907 + mhc_pre_apply_mix 0.1581 + _norm_kernel 0.6941 = 1.0429 ms/step`（N=32 8-rank median，历史审计）；目标 `0.3–0.6 ms/step` 为估算，最终以 ABBA 实测与判定行为准，未通过则不写收益。
- 期望判定行：`W2_1_ABBA verdict=BENEFIT|NO_BENEFIT|DRIFT_FAIL A_mean=... B_mean=... delta=... driftA=... driftB=... restore_ok=1 prod_cache_delta=0`。

## 6. 回滚

1. **运行期开关回滚（不改代码）**：设置 `DEEPINFER_NPU_FUSE_MHC=0` 启动引擎，等价旧 staged 路径，重新 capture 后 `verify_isolation.py` 确认 env/报告；这是 B 臂回退的首选。
2. **代码回滚（只动 EXP）**：从 `$META/backup-patch-<ts>/` 恢复 `hc.py` 并删除新增 `mhc_post_pre_norm.py`（或 `patch -R -p1 -i PATCH`），重跑 `py_compile` 与 `verify_isolation.py`；`patch_state` 回到 `none`。
3. **重建干净副本**：新 `EXP_LABEL` 重跑 `prepare_exp_copy.sh`，退役旧副本（改名 `.retired-<ts>`，不删除失败证据）。
4. **生产回滚**：本流程从未写入 `/home/mch/dev/DeepInfer`、生产缓存/服务；每次窗口结束跑 `rollback.sh verify` 核对生产 manifest/links/cache/service。任何服务异常先按既有窗口协议恢复服务，再排查。

## 7. 窗口验收总判定（仅设备窗后可声称）

```text
W2_1_MHC_FUSION_DEVICE verdict=PASS
  D0_COMPILE=PASS
  D1_KERNEL_PARITY=PASS mismatches=0 fallback_ok=1
  D2_REAL_PARITY=PASS (或显式 TOLERANCE_PASS 并记录容差)
  D3_ABBA=<BENEFIT|NO_BENEFIT|DRIFT_FAIL> delta=<ms>
  restore_ok=1 active=active nrestarts=0 npu_ok=8 prod_cache_delta=0
```
