#!/bin/bash
# ub950 wrapper env (2026-12-09): original old-machine env + ub950 bring-up additions. Source this file.
source /home/mch/dev/deepinfer-env.sh
# 1) interleaved-warmup + no HCCL_*_SOCKET_PORT_RANGE live in the checkout (parallel_state.py / platform.py patches)
# 2) make deep_jit pick the GCC14 bisheng wrapper instead of the raw compiler symlink
export PATH="/home/mch/dev/cann-x86/bin:$PATH"
unset HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE
