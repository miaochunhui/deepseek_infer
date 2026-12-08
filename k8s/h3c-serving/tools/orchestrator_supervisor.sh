#!/usr/bin/env bash
# Keep the V4.1-Flash download orchestrator alive for the whole multi-hour run.
#
# The orchestrator is the *puller* half of the pipeline (the stager runs on
# astrill and is independent).  If it dies, staging continues until astrill's
# disk fills and then blocks -- a silent stall, not a loud failure.  So restart
# it; each restart resumes from the chunk journals and re-verifies what is
# already on disk, so a restart costs nothing but a re-hash of new files.
set -uo pipefail

cd "$(dirname "$0")/.."
LOG="${LOG:-logs/orchestrator-supervisor.log}"
PARALLEL="${PARALLEL:-16}"
# 68, not 80: --rate-mbps caps the *payload* the stager reads, while the ISP
# cares about what the line carries.  Measured 2026-09-14 on this tunnel:
# payload x 1.055 (TCP/TLS inside the tunnel) x 1.08 (VPN framing) ~= x1.14, so
# a payload cap of 80 ran the external 100 Mbps link at 89-96 Mbps.  68 keeps
# the line at ~78 and still leaves the ISP 20+ Mbps for everything else.
RATE="${RATE:-68}"
# Where the weights land.  This must be the 3FS tree the serving pods mount;
# /data/k8s/v41f-weights is the 30 GB frozen rollback anchor owned by another
# account, and pointing a full run at it fails on the first write and then spins
# until --max-hours (the puller now refuses an unwritable --dest outright).
DEST="${DEST:-/3fs/research3fs/data/deepseek-v41-flash-serving/weights}"
# Where the per-pass downloader log goes.  Kept separate from LOG because the
# puller now runs as `infra` (the 3FS data tree is infra-owned) and must not be
# assumed to have write access to the repo tree -- the repo is read-only input
# for it.
LOGDIR="${LOGDIR:-logs}"
# DIRECT=1 takes astrill out of the byte path: hadoop6 fetches ModelScope
# itself.  Measured 2026-09-14 -- the hub answers this host directly (302/200/
# 206 from the domestic CDN at 6.69 MB/s on 8 connections) while the astrill
# route is a detour out of the country (217 ms VPN, 12-30 Mbps).  The staged
# mode stays the default because it is the one with the longer track record;
# choosing direct is a deliberate act.  DIRECT_PARALLEL stays at the 8 that was
# actually measured -- raising it needs a fresh measurement, not optimism.
DIRECT="${DIRECT:-0}"
DIRECT_PARALLEL="${DIRECT_PARALLEL:-8}"

mkdir -p "$(dirname "$LOG")" "$LOGDIR"
# Append only.  The launcher redirects this script's stdout to the same file,
# so piping through `tee -a` as well would write every line twice.
log() { printf '%s %s\n' "$(date '+%F %T%z')" "$*" >>"$LOG"; }

log "SUPERVISOR start parallel=${PARALLEL} rate=${RATE} direct=${DIRECT} dest=${DEST}"
restarts=0
while true; do
    restarts=$((restarts + 1))
    log "ORCH_START attempt=${restarts}"
    if [ "$DIRECT" = "1" ]; then
        python3 tools/orchestrate_v41f_download.py --dest "$DEST" \
            --parallel "$PARALLEL" --rate-mbps "$RATE" \
            --direct --direct-parallel "$DIRECT_PARALLEL" >>"$LOGDIR/orchestrator.log" 2>&1
    else
        python3 tools/orchestrate_v41f_download.py --dest "$DEST" \
            --parallel "$PARALLEL" --rate-mbps "$RATE" >>"$LOGDIR/orchestrator.log" 2>&1
    fi
    rc=$?
    log "ORCH_END attempt=${restarts} rc=${rc}"
    if [ "$rc" -eq 0 ]; then
        log "ORCH_COMPLETE attempt=${restarts}"
        exit 0
    fi
    sleep 30
done
