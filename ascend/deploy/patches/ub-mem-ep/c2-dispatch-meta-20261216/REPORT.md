# C2（ub_tn_dispatch_meta SIMT）N=32 decode 优化实现与同窗筛查

- 日期：2026-12-16（Asia/Shanghai）；目标：8×950PR 单 EP8 / DeepSeek-V4.1-Flash-1214 的 N=32 decode 速度。
- 边界：本报告为同窗顺序筛查（A→B，单 run，非 ABBA）与 smoke/容量门结果；未做真实模型 token/logprob parity、M2/M4、设备逐字节 parity、N≤16 回归，不能作为发布/验收数字。未 commit/push。

判定行：`C2_SCREEN verdict=SCREEN_ONLY_POSITIVE_N32; A_final=76.8584ms/416.35tok_s; B_c2=71.9024ms/445.05tok_s; delta=-4.9560ms(-6.45%step); tok=+28.70(+6.89%); smoke_A=8/8 PASS; smoke_B=8/8 PASS worst=0.26758; cap_gate_B=PASS(8/8); restore=ok(active/ready/mainpid=3629504,nrestarts=0,npu_ok=8); FORMAL_ABBA=NOT_RUN; REAL_PARITY=NOT_RUN; DEVICE_BYTE_PARITY=NOT_RUN; PAGE=NOT_UPDATED`

## 1. 实现

- 候选头：`p2/p2-c2-impl/ub_ep_tn.c2.hpp`（sha256 `de9f2238ca41e266977ca3f38d3e4f6a75f691915b02ea2f2f94dfae1e9c225c`），相对最终 C1 头 `c88fdaba…` 仅改 `UB_IMPL_TN_DISP_META` 块（+146/−41 行）；py 仍为 `c8e3573b…`，`_C.so` 不变（头文件 JIT 重建 5 个 T>1 key）。
- 改动内容：原单线程标量 `ub_tn_dispatch_meta_kernel`（2n 次 GM `rd32` + S×2n 扫描）改为单 block SIMT（160 线程）：MTE2 两次按 stride 载入 own[n]/recv_hand[n] 的 32B slot tail 到 UB，`asc_vf_call<tn_disp_meta_simt>` 并行分类/直方图，chunk=32 的稳定散布写 `rows_order`（目的升序、同目的 r 升序、尾部 -1），外层保留 counts_dst/cum/cap_over/bad_meta 与 DDR barrier；UB 结构 `TnDispMetaUB` ≈ 15.5KB（static_assert ≤128KiB）。
- 本地验证：host 等价仿真 `sim_c2_equiv.py`：3084 cases（含随机/边界/恶意 lex，含 287 个 two_n≠2n 边界）0 mismatch，`sim_c2_equiv.out` PASS；`syntax_check_c2.py` mock g++ `-std=c++17 -fsyntax-only` rc=0（`syntax_c2.out`）。

## 2. 证据（窗口 20261216-101956）

表 1：同窗 N=32 顺序筛查（口径：8×950PR 单 EP8、1214、tiered/C=180/m=720、nextn=0、gate5 harness、graph direct wall；每臂 smoke 8/8 + N=32 perf repeats=3）

| 臂 | fork/hpp | decode_step_ms | 整节点 tok/s | 单路 tok/s | smoke | CAP_GATE_FINAL |
|---|---|---:|---:|---:|---|---|
| A_final（C1 基线） | final / `c88fdaba…` | 76.8584 | 416.35 | 13.011 | PASS 8/8（worst_err 0.26758） | PASS 8/8 |
| B_c2（C1+C2） | capfix-c2 / `de9f2238…` | 71.9024 | 445.05 | 13.908 | PASS 8/8（worst_err 0.26758） | PASS 8/8 |
| 差（B−A） | — | **−4.9560 ms（−6.45%）** | **+28.70 tok/s（+6.89%）** | +0.897 | — | — |

- 每 rep median（decode wall，ms）：A = 76.8167 / 76.9337 / 76.9256；B = 71.7249 / 72.2110 / 71.9491；steps/rep=16。
- 负载：A perf 起始 loadavg 113.08/48.03/23.25；B perf 起始 loadavg 90.91/50.43/28.70（同窗顺序，非平衡 ABBA；高负载但两臂同量级）。
- 窗口日志：`window-20261216-101956/window.log`；A `A_final/{perf_n32.json,perf_n32.log,smoke.log}`；B `B_c2/{perf_n32.json,perf_n32.log,smoke.log}`（均在 `p2/p2-c2-impl/` 下）。
- 服务恢复：`RESTORE_DONE ok=1 active=active mainpid=3629504 nrestarts=0 npu_ok=8`（10:30:39）；post 检查 healthz engine=ready、npu_ok=8、无残留 harness/进程、gate5 临时文件已移除、根分区 55G 可用。
- 首轮失败证据（保留）：窗口 20261216-101154 中 B_c2 smoke 因 C2 块未 include `<simt_api/asc_simt.h>` 等头导致 JIT 编译失败（`asc_syncthreads/asc_atomic_add/asc_stcg/asc_threadfence` undeclared；smoke verdict=FAIL ok=0/8），同窗 A 通过；修正 include 后窗口 20261216-101956 通过。两次窗口的失败/通过日志均保留。

## 3. 未闭合门（必须补，不能拿 screen 当发布）

1. 正式同窗 ABBA（A1/B1/B2/A2；至少 N=32；建议记录 drift/loadavg；A=C1 基线头，B=C1+C2）。
2. 设备逐字节 parity：`rows_order/cum/counts_dst/cap_over/bad_meta` 对旧核（含 -1 尾、坏 lex 计数）；C2 已过 smoke 与 CAP 门，但未见逐字节 kernel 级对照。
3. 真实模型 token/logprob parity（fast_tn vs generic）与 M2/M4 T=32（C=180/m=720；M2/M4 日志需含容量 0）。
4. N≤16 回归（C2 同时处理 T 小值；N=4 预估可能接近 0，需阈值分支/回归确认）。
5. 最终服务验收与页面更新（需 owner 签字/授权；旧 1017/8×PR 与 16×DT 口径分离）。

## 4. 复现路径与文件

- 候选头/脚本：`p2/p2-c2-impl/{ub_ep_tn.c2.hpp,npu_c2_screen_window.sh,sim_c2_equiv.py,syntax_check_c2.py}`；
- 远端候选 fork：`/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2`（py `c8e3573b…`，hpp `de9f2238…`，与 final 仅 DISP_META 块不同）；
- 远端证据：`/home/mch/dev/bench-noub/perf-curve-20261215/c2_screen/20261216-101956/`（同窗 A/B）；首轮失败：`.../20261216-101154/`。
- 备注：本窗口 gate5 harness 是 N=32 单点（`--seqs 32 --max-seqs 32 --out_tokens 16 --repeats 3`）；正式五点/ABBA 需按既定 pre-registration 另开窗口。

## 5. 正式同窗 ABBA（N=32，窗口 20261216-104557）

判定行：`C2_ABBA verdict=PASS_N32_ABBA; A_mean=77.22085ms/414.396tok_s; B_mean=71.92580ms/444.903tok_s; delta=-5.29505ms(-6.857%step); tok=+7.362%; drift_A=0.5355ms, drift_B=0.2738ms; CAP_GATE_FINAL=PASS(8/8 all arms); RESTORE=ok(active/ready/mainpid=3663364,nrestarts=0,npu_ok=8); REMAINING=DEVICE_BYTE_PARITY,REAL_MODEL_PARITY,M2M4,NLE16_REGRESSION,SERVICE_ACCEPTANCE,PAGE`

表 2：C2 N=32 同窗 ABBA（口径：8×950PR 单 EP8、1214、tiered/C=180/m=720、nextn=0、gate5 harness、graph direct wall、out_tokens=16、repeats=3；顺序 A1→B1→B2→A2；每臂独立 8-rank 进程；A=C1 final 头 c88fdaba，B=C1+C2 头 de9f2238）

| 臂 | decode_step_ms | 整节点 tok/s | 对臂 drift | 说明 |
|---|---:|---:|---:|---|
| A1（final C1） | 76.9531 | 415.84 | — | load 1.06/2.33/9.88 |
| B1（C1+C2） | 71.7889 | 445.75 | — | load 6.84/6.35/10.10 |
| B2（C1+C2） | 72.0627 | 444.06 | B drift 0.2738 ms | load 7.23/8.48/10.28 |
| A2（final C1） | 77.4886 | 412.96 | A drift 0.5355 ms | load 8.29/9.89/10.61 |
| A mean / B mean | **77.22085 / 71.92580** | **414.396 / 444.903** | — | — |
| B−A | **−5.29505 ms（−6.857%）** | **+30.507 tok/s（+7.362%）** | — | 收益≈10× drift |

- 两臂 8/8 rank `CAP_GATE_FINAL PASS failures=[]`；服务恢复 `RESTORE_DONE ok=1 active=active mainpid=3663364 nrestarts=0 npu_ok=8`（11:00:41）；窗口日志 `abba_window.log`，各臂 JSON `abba_*_perf_n32.json`。
- 说明：本 ABBA 仅 N=32 单点（未含 N=1/4/8/16 回归）；未在本次窗口重跑 smoke（头 sha 与窗口 20261216-101956 完全相同，复用该窗 smoke 8/8 PASS 证据：`smoke_A_final.log` / `smoke_B_c2.log`）。
- 未闭合门（不能作为发布/验收数字）：设备逐字节 parity（rows_order/cum/counts_dst/cap_over/bad_meta 对旧核）、真实模型 token/logprob parity、M2/M4 T=32、N≤16 回归、服务验收与页面更新。