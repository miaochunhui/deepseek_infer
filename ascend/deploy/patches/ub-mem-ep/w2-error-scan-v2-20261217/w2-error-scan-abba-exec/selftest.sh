#!/bin/bash
# Host-only selftest wrapper (no NPU/SSH); runs the embedded decider selftest + static pin gates.
set -euo pipefail
cd "$(dirname "$0")"
SELFTEST=1 bash npu_w2_error_scan_abba_n32.sh
