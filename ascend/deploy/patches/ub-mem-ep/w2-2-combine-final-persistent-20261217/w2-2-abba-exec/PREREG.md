# PREREG：W2-2 combine_final persistent N=32 gate5 四臂 ABBA 可执行预注册

- 日期：2026-12-17（窗口执行前冻结）；状态：包已就绪，**未在 NPU 上执行**。
- 候选：W2-2 `ub_tn_combine_final_direct_persistent_kernel`（token-persistent / 元数据预载）；隔离 fork `$ROOT/p2-w2-2/forks/DeepEP-direct-visfix2-persistent`。
- 前置证据：W22 设备 parity/微基准窗 `w22parity-20261217-1950` 已 PASS（53/53 输出项 env0/env1 逐字节一致，byte_diff=0、chunk64_diff=0、graph 4/4、persistent_layer_us=13.312 ≤ 45.0 us/层门；prod cache 0 变化；restore ok）。脚本 preflight 以 sha256 pin 该窗 `window.log` / `compare.json` / `fork_identity.txt` 并 grep 其 PASS 判定行；缺失/不符即预检失败（exit 3），不得运行正式窗。
- 常量：N=32（8 rank，gate5 `--seqs 32 --max-seqs 32 --repeats 3 --out_tokens 16 --long_tokens 200`）；四臂顺序 A1 → B1 → B2 → A2；每臂 1 个 fresh 8-rank gate5 进程，3 repeats × 16 步合并中位为 `decode_step_ms`（decider 从 JSON `decode_walls_all_ms` 复算，差 >0.01ms 判 GATE_FAIL）。

表 1：臂定义（同一 fork、同一 `_C`、同一 header、同一 engram DeepInfer）

| 臂 | UB950_EP_COMBINE_DIRECT | UB950_EP_COMB_FINAL_PERSISTENT | 语义 |
|---|---|---|---|
| A1 / A2 | 1 | 0 | 基线 `ub_tn_combine_final_direct_kernel` |
| B1 / B2 | 1 | 1 | persistent 候选 `ub_tn_combine_final_direct_persistent_kernel` |

表 2：预注册判定公式（窗口前冻结，不得中途放宽）

| 项 | 口径 |
|---|---|
| 每臂指标 | 3 repeats × 16 步 = 48 个 decode wall 的合并中位 |
| A_mean / B_mean | `(A1+A2)/2`、`(B1+B2)/2` |
| savings | `savings_ms=A_mean−B_mean`；`savings_pct=savings_ms/A_mean×100%` |
| pair | `pair1=A1−B1`、`pair2=A2−B2`，必须同时 >0 |
| drift | `driftA=|A1−A2|/min(A1,A2)×100%`、`driftB=|B1−B2|/min(B1,B2)×100%`，均 ≤0.5% |
| floor | `floor_ms=max(0.5 ms, 1.0%×A_mean)`；要求 `savings_ms≥floor_ms` 且 `savings_pct≥1.0%` |
| BENEFIT | 全部硬门通过 ∧ driftA≤0.5% ∧ driftB≤0.5% ∧ pair1>0 ∧ pair2>0 ∧ savings_ms≥floor_ms ∧ savings_pct≥1.0% |
| 其他 | DRIFT_FAIL（drift/pair 不符）、REGRESSION、INCONCLUSIVE（有效窗但收益不足）、GATE_FAIL（硬门失败）；均非通过 |

表 3：硬门（任一失败 → 本窗 FAIL，证据保留，不放宽阈值）

| 硬门 | 要求 |
|---|---|
| 前置证据 | parity window `w22parity-20261217-1950` 三个证据文件 sha256 匹配且 window.log 含 `W22_DEVICE_PARITY_WINDOW verdict=PASS win=w22parity-20261217-1950`、`W22_DEVICE_PARITY verdict=PASS ... byte_diff=0 chunk64_diff=0`、`CACHE_ISOLATION verdict=PASS prod_dj_new_total=0 prod_dj_removed_total=0`、restore ok 行 |
| pin | 19 项：gate5、engram_peng、engram_di_so、prod_peng、env_exp_sh、verify_iso_py、warm_seed_manifest、3 个 parity 证据、fork py/tn/t1/probe/_C/direct/layout/scatter/header；窗前后全部一致 |
| 执行环境 | 同一 fork/DeepInfer 隔离副本；所有 cache 变量位于本臂 `$OUT/<arm>/cache`；`EP_JIT_CACHE_DIR=JIT_CACHE_DIR=<arm>/cache/deepinfer/deep_ep`；`DJ_JIT_CACHE_DIR` 未设置；无冒号多根/无生产 `~/.dj`、`~/.tilelang` |
| 4 臂完整性 | A1/B1/B2/A2 各 1 个 fresh 8-rank gate5 进程；rc=0；CAP 8/8（8 rank 全 PASS，capacity/pad/bad_meta/bad_combine/bad_wait=0）；decode 形状 [16,16,16]；arm env 与臂定义一致；每臂日志含 8 条 CAP_GATE_FINAL PASS 与 8 条 METRICS_RESULT PASS |
| kernel 证据 | 每臂 deep_ep cache 含全部 direct kernel（含 pinned `ub_tn_combine_final_direct.c19b5bcfe3dcea0c21c9cc480321c026` 与 `ub_tn_combine_final_direct_persistent.240e447f926dcdfb98eaff5f4aa279ff`） |
| cache 隔离 | 每臂独立 cache 从同一 896 文件 warm seed 复制且 seed manifest 一致；臂后与 restore 后 `~/.dj/cache`、`~/.dj/tmp`、`~/.tilelang` 新增/删除全 0 |
| 恢复 | 窗末服务 active/ready、NRestarts=0、MainPID 数值、`npu-smi info` OK=8；否则 exit 98 |
| 锁 | 全程 `window.lock`（`flock -n`）；忙 exit 4 |

- 失败政策：任何 FAIL/DRIFT/INCONCLUSIVE 保留完整 `$OUT`（window.log、decision.json、每臂 JSON/log/env/cache、sha256sums.txt），不覆盖旧 OUT、不挑 run、不连续重跑；治理交 owner。
- 判定行（模板）：`W22_GATE5_ABBA verdict=<...> A1=... B1=... B2=... A2=... A_mean=... B_mean=... savings_ms=... savings_pct=... driftA=...% driftB=...% floor_ms=... pair1=... pair2=... tok_s_A=... tok_s_B=... errors=0`；`W22_GATE5_ABBA_WINDOW verdict=PASS win=<WIN_ID> order=A1-B1-B2-A2 arm_rc=0/0/0/0 decision=BENEFIT prod_cache_unchanged=1 verify=1 restore_ok=1 sha256sums=PASS`。
- 退出码：0 PASS（BENEFIT + 全部门）；1 arm/cache/verify/JSON/sha 失败（已恢复服务）；2 fatal/setup；3 预检失败或停服后中止（已恢复）；4 锁忙；5 有效窗但判定非 BENEFIT（DRIFT_FAIL/REGRESSION/INCONCLUSIVE）；98 恢复失败。
- 通过仅构成候选 window-level 接受条件之一，仍需最终组合重冻结、真实模型 parity 正式窗与 M2/M4/N≤16/T=1 收口。
