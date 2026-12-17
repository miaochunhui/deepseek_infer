# PREREG：W2 error_scan v2 N=32 gate5 四臂 ABBA（设备 parity/bench 窗口通过后）

- 状态：预注册模板，窗口未执行。仅在 `W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS` 之后才允许进入。
- 模板脚本：`npu_w2_error_scan_abba_n32_prereg.sh`（`ALLOW_TEMPLATE_EXEC=1` 前只打印 TEMPLATE_ONLY）；判定器 `w2_error_scan_abba_decider.py`。
- 候选：`ub_direct_error_scan_v2_kernel`（隔离 fork `DeepEP-direct-visfix2-error-scan`，`_C.so` 由 `build_w2_error_scan_isolated.sh` 重建并写 pin）。
- 臂：A1/A2 = `UB950_EP_ERROR_SCAN_V2=0`（旧标量 kernel）；B1/B2 = `=1`（v2 MTE2+SIMT kernel）；同一隔离 fork、同一 DeepInfer 配置、`UB950_EP_COMBINE_DIRECT=1`。
- 顺序：A1 → B1 → B2 → A2；N=32（8 rank，gate5），每臂 3 repeats，每 repeat 独立 fresh JIT cache（从同一 pinned `WARM_SEED_DIR` 复制）；禁止共享可写 cache 或生产 cache。

表 1：预注册阈值与判定公式（窗口前冻结；不中途放宽）

| 项 | 口径 |
|---|---|
| 每臂指标 | 3 repeats 的 `decode_step_ms` 中位（decider 从每 repeat JSON 复算） |
| A_mean / B_mean | `(A1+A2)/2`、`(B1+B2)/2` |
| savings | `savings_ms=A_mean−B_mean`；`savings_pct=savings_ms/A_mean×100%` |
| pair | `pair1=A1−B1`、`pair2=A2−B2`，必须同时 >0 |
| drift | `driftA=|A1−A2|/min(A1,A2)×100%`、`driftB=|B1−B2|/min(B1,B2)×100%`，均 ≤0.5% |
| floor | `max(0.5 ms, 1.0%×A_mean)`；要求 `savings_ms≥floor_ms` 且 `savings_pct≥1.0%` |
| BENEFIT | 硬门全过 ∧ driftA≤0.5% ∧ driftB≤0.5% ∧ pair1>0 ∧ pair2>0 ∧ savings_ms≥floor ∧ savings_pct≥1.0% |
| 其他 | HARD_FAIL（drift/pair/硬门失败）、NO_BENEFIT（硬门过但收益不足）；均非通过 |

表 2：硬门（任一失败 → 本窗 FAIL，保留证据，不放宽阈值）

| 硬门 | 要求 |
|---|---|
| 设备前置 | `DEVICE_PARITY_VERDICT_FILE` 含 `W2_ERROR_SCAN_DEVICE_WINDOW verdict=PASS`，否则退出 9 |
| 4 臂完整性 | A1/B1/B2/A2 各 ≥3 repeats；每 repeat `gate5_pass=true`、`parity_pass=true`、`cap_pass=8`（8 rank 全过）、`env` 与臂一致 |
| 执行环境 | 同 fork/pin；每 repeat 独立 fresh JIT cache 且从同一 `WARM_SEED_DIR` 复制；`EP_JIT_CACHE_DIR` 位于窗口 OUT 下；无生产/共享 cache 回退 |
| cache 隔离 | 窗前后 `~/.dj/cache`、`~/.dj/tmp`、`~/.tilelang` 快照 new/removed=0 |
| 恢复 | 窗末服务 active/ready、`NRestarts=0`、`npu-smi info` OK=8，否则退出 98 |
| 失败政策 | 任何 FAIL/DRIFT/INCONCLUSIVE 完整保留，不覆盖旧 OUT、不挑 run、不连续重跑 |

- 模板输入：`GATE5_CMD` 运行一次 N=32 8-rank gate5 repeat，必须写 `$OUT/$arm/repeat-$W2_ERROR_SCAN_REPEAT.json`（本模板会复制为 `repeat-$r.json` 并汇总 `repeats.json`），字段 `decode_step_ms`、`gate5_pass`、`cap_pass`（0..8）、`parity_pass`、`env`。
- 预期输出：`W2_ERROR_SCAN_GATE5_ABBA verdict=BENEFIT ... driftA=... driftB=... floor_ms=... pair1=... pair2=...` 与 `W2_ERROR_SCAN_GATE5_ABBA_WINDOW verdict=BENEFIT win=<WIN_ID> ... restore_ok=1 restore_active=active restore_npu=8`。
- 历史参照（非门）：既有 N=32 profiled trace 中 `ub_direct_error_scan` 为约 3.1155 ms/step（来自 w1v2-postdirect-trace 文档），仅供理解量级；本模板不以其作为阈值或已得结论。
