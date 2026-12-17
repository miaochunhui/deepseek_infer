# w2-error-scan-abba-exec（W2 error_scan v2 N=32 四臂 gate5 ABBA 可执行窗口包）

判定行：`W2_ERROR_SCAN_ABBA_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; SAME_FORK_AB=YES; A_SCAN_V2=0; B_SCAN_V2=1; ARMS=A1-B1-B2-A2; N=32; REPEATS=3x16; CACHE=4_independent_from_pinned_warm_seed; BASH_N=PASS; SHELLCHECK=PASS; SELFTEST=PASS(29/29)`（最终脚本 sha 与实测行见 `REPORT.md` / `selftest.out`）。

- 本目录为独立可执行包；未运行 NPU、未 staging、未停/启服务、未改共享 fork/生产缓存/旧包；失败窗完整保留。
- A 臂（A1/A2）：`DeepEP-direct-visfix2-error-scan` fork + 隔离 DeepInfer，`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_ERROR_SCAN_V2=0`（旧标量 `ub_direct_error_scan`）。
- B 臂（B1/B2）：同一 fork + 同一隔离 DeepInfer，`UB950_EP_COMBINE_DIRECT=1`、`UB950_EP_ERROR_SCAN_V2=1`（`ub_direct_error_scan_v2`）。
- 顺序 A1→B1→B2→A2；每臂一个 fresh 8-rank gate5 进程（`--seqs 32 --max-seqs 32 --repeats 3 --out_tokens 16`，decode 形状 `[16,16,16]`）；每臂独立 JIT cache（从同一 896 文件 warm seed 复制）；prod cache 快照、`window.lock`、trap restore、CAP 8/8、drift≤0.5%、`savings≥max(0.5ms,1%)`、双 pair 同正。
- 冻结 pin 与预注册口径：`PREREG-DECISION.md`；使用、preflight/正式窗命令与判定行：`REPORT.md`。

## 本机 host-only 检查

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-abba-exec
bash -n npu_w2_error_scan_abba_n32.sh
shellcheck -S warning npu_w2_error_scan_abba_n32.sh
bash selftest.sh
```

## NPU 主机（由 Lead 在独占窗口执行）

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/p2-w2-error-scan/abba
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-error-scan-abba-exec/npu_w2_error_scan_abba_n32.sh root@123.207.203.54:$STAGE/

# 只读预检（不停服、不跑 NPU；短暂占 $ROOT/window.lock 并建 OUT_ROOT/<WIN_ID>）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/p2-w2-error-scan/abba && PREFLIGHT_ONLY=1 WIN_ID=w2errscanabba-pre-$(date +%Y%m%d-%H%M%S) bash npu_w2_error_scan_abba_n32.sh'

# 正式独占窗（不要外层再套同一 window.lock）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/p2-w2-error-scan/abba && WIN_ID=w2errscanabba-$(date +%Y%m%d-%H%M%S) bash npu_w2_error_scan_abba_n32.sh'
```

默认证据目录：`$ROOT/p2-w2-error-scan/abba/out/<WIN_ID>/`（window.log、decision.json、verdicts.txt、每臂 JSON/log/env/cache、expected_pins.txt、expected_identity.txt、sha256sums.txt）。失败勿覆盖，改 `WIN_ID` 重跑。
