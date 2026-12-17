#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash -n npu_w1_real_relative_parity.sh
python3 -B -m py_compile real_model_tn_parity_w1_relative.py compare_relative_parity_w1.py relative_gate_w1.py w1_relative_channels.py selftest_w1_relative.py
python3 -B selftest_w1_relative.py --stage-src "$PWD"
