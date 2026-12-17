# w1-real-relative-parity

W1 真实模型 relative parity 窗口包：A=P1b fork old path + engram (`UB950_EP_COMBINE_DIRECT=0`)，B=DeepEP-direct-visfix2 fork + 同一 engram (`UB950_EP_COMBINE_DIRECT=1`)；8 rank 独占窗口 ABBA（A1→B1→B2→A2），比较 teacher-forced logprob/top-3 输出差异、`bad_combine/bad_wait`、`token_err/relay_err/bad_route`、容量、服务恢复与 prod cache。仅交付脚本/host selftest，未运行 NPU。

## 本机 host selftest（无 NPU）

```bash
cd /data/dev/tmp/perf-curve-20261215/p2/agent-tasks/w1-real-relative-parity
bash -n npu_w1_real_relative_parity.sh
bash selftest.sh          # 等价 SELFTEST=1 bash npu_w1_real_relative_parity.sh
```

判定行：`W1_REAL_RELATIVE_PARITY_PACKAGE verdict=READY_FOR_WINDOW; NPU_RUN=NO; SELFTEST=PASS`。

## 远端（未执行；由 Lead 在独占窗口运行）

```bash
ROOT=/home/mch/dev/bench-noub/perf-curve-20261215; STAGE=$ROOT/w1-real-relative-parity
ssh -p 6020 root@123.207.203.54 "mkdir -p $STAGE"
scp -P 6020 real_model_tn_parity_w1_relative.py compare_relative_parity_w1.py relative_gate_w1.py w1_relative_channels.py npu_w1_real_relative_parity.sh pins.json root@123.207.203.54:$STAGE/
# 只读预检
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-real-relative-parity && PREFLIGHT_ONLY=1 WIN_ID=w1relpre-$(date +%Y%m%d-%H%M%S) bash npu_w1_real_relative_parity.sh'
# 正式 8-rank 独占窗（tmux 建议）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/bench-noub/perf-curve-20261215/w1-real-relative-parity && WIN_ID=w1rel-$(date +%Y%m%d-%H%M%S) bash npu_w1_real_relative_parity.sh'
```

退出码：0 `PASS_STRICT`，2 `PASS_RELATIVE_ONLY`（非模型级等价），1 `FAIL`，3 preflight/fatal，4 lock busy，98 restore 失败。A/B 口径、pin、硬门与判定条件见 `REPORT.md` 与 `pins.json`。
