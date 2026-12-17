# PREREG：W2-2 combine_final persistent N=32 gate5 四臂 ABBA（设备 parity 通过后）

- 状态：预注册模板；窗口未执行。仅在 W2-2 设备 parity/微基准独占窗输出  
  `W22_DEVICE_PARITY_WINDOW verdict=PASS`（env=0/1 全量 53 输出项逐字节 parity + persistent ≤45 us/层）之后才允许进入本窗。
- 模板脚本：`npu_w22_gate5_abba_n32_prereg.sh`（`ALLOW_TEMPLATE_EXEC=1` 前只打印 TEMPLATE_ONLY，不运行任何设备命令）；判定器 `gate5_abba_decider.py`。
- 候选：W2-2 `ub_tn_combine_final_direct_persistent_kernel`（隔离 fork `DeepEP-direct-visfix2-persistent`，`_C.so` 由 `build_w22_isolated.sh` 重建并写 pin）。
- 臂定义：A1/A2 = `UB950_EP_COMBINE_DIRECT=1 UB950_EP_COMB_FINAL_PERSISTENT=0`（基线 direct kernel）；B1/B2 = `UB950_EP_COMBINE_DIRECT=1 UB950_EP_COMB_FINAL_PERSISTENT=1`（persistent 候选）；同一隔离 fork、同一 DeepInfer 配置。
- 顺序：A1 → B1 → B2 → A2；N=32（8 rank，gate5 管线），每臂 3 repeats，每 repeat 独立 fresh `EP_JIT_CACHE_DIR`（从同一 pin 过的 `WARM_SEED_DIR` 复制，禁止共享可写 cache 或生产 cache）。

表 1：预注册阈值与判定公式（窗口前冻结；不得中途放宽）

| 项 | 口径 |
|---|---|
| 每臂指标 | 3 repeats 的 `decode_step_ms` 中位（decider 从每 repeat JSON 复算） |
| A_mean / B_mean | `(A1+A2)/2`、`(B1+B2)/2` |
| savings | `savings_ms=A_mean−B_mean`；`savings_pct=savings_ms/A_mean×100%` |
| pair | `pair1=A1−B1`、`pair2=A2−B2`，必须同时 >0 |
| drift | `driftA=|A1−A2|/min(A1,A2)×100%`、`driftB=|B1−B2|/min(B1,B2)×100%`，均 ≤0.5% |
| floor | `max(0.5 ms, 1.0%×A_mean)`；要求 `savings_ms≥floor_ms` 且 `savings_pct≥1.0%` |
| BENEFIT | 硬门全过 ∧ driftA≤0.5% ∧ driftB≤0.5% ∧ pair1>0 ∧ pair2>0 ∧ savings_ms≥floor ∧ savings_pct≥1.0% |
| 其他 | HARD_FAIL（drift/pair 不符或硬门失败）、NO_BENEFIT（硬门过但收益不足）；两者都不是通过 |

表 2：硬门（任一失败 → 本窗 FAIL，保留证据，不放宽阈值）

| 硬门 | 要求 |
|---|---|
| 设备前置 | `DEVICE_PARITY_VERDICT_FILE` 含 `W22_DEVICE_PARITY_WINDOW verdict=PASS`，否则退出 9 |
| 4 臂完整性 | A1/B1/B2/A2 各 ≥3 repeats；每 repeat `gate5_pass=true`、`parity_pass=true`、`cap_pass=8`（8 rank 全过）、`env` 与臂一致 |
| 执行环境 | 同 fork/pin；每 repeat 独立 fresh JIT cache 且从同一 `WARM_SEED_DIR` 复制；`EP_JIT_CACHE_DIR` 位于窗口 OUT 下；无生产/共享 cache 回退 |
| cache 隔离 | 窗前后 `~/.dj/cache` 快照 `new_total=0` 且 `removed_total=0` |
| 恢复 | 窗末服务 active/ready、`NRestarts=0`、`npu-smi info` OK=8，否则退出 98 |
| 失败政策 | 任何 FAIL/DRIFT/INCONCLUSIVE 完整保留，不覆盖旧 OUT、不挑 run、不连续重跑；治理交 owner |

- 模板输入：`GATE5_CMD` 运行一次 N=32 8-rank gate5 repeat，必须写 `$W22_ABBA_OUT/repeat-$W22_ABBA_REPEAT.json`，字段 `decode_step_ms`、`gate5_pass`、`cap_pass`（0..8）、`parity_pass`、`env`。
- 预期输出：`W22_GATE5_ABBA verdict=BENEFIT ... driftA=... driftB=... floor_ms=... pair1=... pair2=...` 与 `W22_GATE5_ABBA_WINDOW verdict=BENEFIT win=<WIN_ID> ... restore_ok=1 restore_active=active restore_npu=8`。
- 判定行仅表示窗口级收益接受条件之一；PASS 仍需最终组合重冻结与后续真实模型 parity 收口。
