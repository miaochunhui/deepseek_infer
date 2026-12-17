# w2-2-abba-exec

W2-2 combine_final persistent 的 N=32 四臂 gate5 ABBA 可执行预注册包（A/B 同一新 fork，仅 `UB950_EP_COMB_FINAL_PERSISTENT=0/1` 不同）；只交付脚本/文档/host 自检，**未运行 NPU**。

判定行：`W22_ABBA_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; PARITY_EVIDENCE_WIN=w22parity-20261217-1950(PASS); SELFTEST=PASS(27/27)+PIN19; SCRIPT_SHA256=afbd195a60d0830bd372e86decd8623142559d81d795109350e2496602fc8aae`

## 快速入口

- 窗口脚本（自包含 decider）：`npu_w22_persistent_abba_n32.sh`（`SELFTEST=1`、`PREFLIGHT_ONLY=1`、正式窗）
- 预注册正文：`PREREG.md`；详细 pin/证据/命令/判定行：`REPORT.md`；自检完整输出：`selftest.out`；parity 证据副本：`EVIDENCE/w22parity-20261217-1950/`

## 本机 host-only

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w2-2-abba-exec
bash -n npu_w22_persistent_abba_n32.sh
shellcheck -S warning npu_w22_persistent_abba_n32.sh
SELFTEST=1 bash npu_w22_persistent_abba_n32.sh | tee selftest.out
```

## NPU 主机（由 Lead 在独占窗口执行；本轮未 staging）

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215
STAGE=$ROOT/w2-2-abba-exec
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 npu_w22_persistent_abba_n32.sh root@123.207.203.54:$STAGE/

# 只读预检（不停服、不跑 NPU）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w2-2-abba-exec && PREFLIGHT_ONLY=1 WIN_ID=w22perspre-$(date +%Y%m%d-%H%M%S) bash npu_w22_persistent_abba_n32.sh'

# 正式独占窗（停 ub950-api.service；trap 恢复；不要外层再套 window.lock）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w2-2-abba-exec && WIN_ID=w22pers-$(date +%Y%m%d-%H%M%S) bash npu_w22_persistent_abba_n32.sh'
```

证据目录：`$ROOT/w2-2-abba-exec/out/<WIN_ID>/`。失败勿覆盖，改 `WIN_ID` 重跑；任何 FAIL/DRIFT/INCONCLUSIVE 完整保留。
