#!/bin/bash
# run-ub950-api.sh -- 950PR OpenAI 兼容售卖服务启动器（8x950PR，UB_MEM EP v2.1 graph decode）。
#
# 与 run-ub950.sh 的 ubmem 形态同环境（deepinfer-env-ub950.sh + ub-mem-ep 接入补丁 + 自研 DeepEP fork 前置）；
# 服务端自己负责 DP=EP=8 的 8 个 rank 进程、HTTP 前端与 prefill 尝试间隔=1（见 ub950_openai_server.py 头注释）。
#
# 用法（远端 /home/mch/dev/deploy/serving/）：
#   ub950_openai_server.py --selftest                                   # 离线自检，不占 NPU
#   bash run-ub950-api.sh /home/mch/dev/deploy/serving/config.json      # 前台启动（systemd 用这个）
# 远端文件：ub950_openai_server.py / dsv41_encoding.py / config.json（0640，只在 keys[].sha256 存密钥哈希）。
set -uo pipefail
CONFIG=${1:-/home/mch/dev/deploy/serving/config.json}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -r "$CONFIG" ] || { echo "run-ub950-api.sh: config not readable: $CONFIG" >&2; exit 2; }
source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1
exec python3 -u "$HERE/ub950_openai_server.py" --config "$CONFIG"
