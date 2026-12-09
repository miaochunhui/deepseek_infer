#!/bin/bash
# run_ep_test.sh LOGFILE NPROC MASTER_PORT TIMEOUT_S [test_ep.py args...]
# Runs DeepEP-Ascend v1.1 fork's official tests/ep/test_ep.py against the fork tree (PYTHONPATH prepended).
LOG="$1"; NP="$2"; PORT="$3"; TMO="$4"; shift 4
D=/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950
export HOME=/home/mch
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1
pkill -9 -f "[t]est_ep.py" 2>/dev/null; sleep 2
cd "$D" || exit 9
export PYTHONPATH="$D:$PYTHONPATH"
echo "RUN_START $(date '+%F %T') host=$(hostname) nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg) tree=$D" > "$LOG"
MASTER_ADDR=127.0.0.1 MASTER_PORT="$PORT" timeout "$TMO" python3 -u tests/ep/test_ep.py --num-processes "$NP" "$@" >> "$LOG" 2>&1
rc=$?
echo "RUN_END $(date '+%F %T') rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
sleep 1
pkill -9 -f "[t]est_ep.py" 2>/dev/null
tail -3 "$LOG" | cut -c1-220
