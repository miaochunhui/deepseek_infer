#!/usr/bin/env bash
# Distribute a container image to cluster nodes by export/import instead of pull.
#
# Why this exists
# ---------------
# Pulling `lmsysorg/sglang:dev-dsv41` (13.8 GiB) through this cluster's image
# proxy ran at ~3 MiB/s and then decayed to ~0.19 MiB/s -- after 75 minutes two
# nodes still had nothing.  The same bytes over the LAN move at ~110 MB/s.  So:
# export once from a node that already has the image, stage it on hadoop6, and
# import on the nodes that need it.
#
# This is deliberately a manual tool, not a daemonset: it touches the host
# containerd of named nodes, which is not something that should happen
# implicitly on every deploy.
#
# usage: distribute_image.sh <image-ref> <source-node-ip> <target-ip> [<target-ip> ...]
set -uo pipefail

IMAGE="${1:?usage: distribute_image.sh <image-ref> <source-node-ip> <target-ip> [...]}"
SRC_IP="${2:?source node ip required}"
shift 2
TARGETS=("$@")
[ "${#TARGETS[@]}" -gt 0 ] || { echo "at least one target ip required" >&2; exit 2; }

STAGE_DIR="${STAGE_DIR:-/3fs/research3fs/data/deepseek-v41-flash-serving/image-staging}"
SSH="sudo -n -u infra ssh -o BatchMode=yes -o StrictHostKeyChecking=no"
TAR_REMOTE="/var/tmp/image-distribute.tar"
STAMP="$(date '+%Y%m%dT%H%M%S')"
SAFE_NAME="$(printf '%s' "$IMAGE" | tr '/:@' '___')"
TAR_LOCAL="${STAGE_DIR}/${SAFE_NAME}-${STAMP}.tar"

mkdir -p "$STAGE_DIR"
say() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

say "STEP1 export on ${SRC_IP}"
# REUSE_REMOTE_TAR=1 skips the export when the source node still holds a
# complete archive from a previous attempt.  Retrying after a failure downstream
# of the export (staging dir missing, target unreachable) should not pay for the
# four-minute export again -- and re-exporting also invalidates the size check
# that proves the archive is whole.
EXISTING=$($SSH "infra@${SRC_IP}" "sudo -n stat -c %s ${TAR_REMOTE} 2>/dev/null || echo 0" | tail -1)
if [ "${REUSE_REMOTE_TAR:-0}" = "1" ] && [ "${EXISTING:-0}" -gt 0 ]; then
    say "reusing existing remote archive bytes=${EXISTING}"
else
    $SSH "infra@${SRC_IP}" "sudo -n rm -f ${TAR_REMOTE}; sudo -n ctr -n k8s.io images export --platform linux/amd64 ${TAR_REMOTE} '${IMAGE}'" \
        || { say "EXPORT FAIL"; exit 1; }
fi
SRC_SIZE=$($SSH "infra@${SRC_IP}" "sudo -n stat -c %s ${TAR_REMOTE}" | tail -1)
say "exported bytes=${SRC_SIZE}"

say "STEP2 fetch to hadoop6"
$SSH "infra@${SRC_IP}" "sudo -n cat ${TAR_REMOTE}" > "$TAR_LOCAL" || { say "FETCH FAIL"; exit 1; }
LOCAL_SIZE=$(stat -c %s "$TAR_LOCAL")
say "staged bytes=${LOCAL_SIZE} path=${TAR_LOCAL}"
if [ "$LOCAL_SIZE" != "$SRC_SIZE" ]; then
    say "SIZE MISMATCH source=${SRC_SIZE} local=${LOCAL_SIZE} -- refusing to distribute a truncated image"
    exit 1
fi
$SSH "infra@${SRC_IP}" "sudo -n rm -f ${TAR_REMOTE}"

rc=0
for ip in "${TARGETS[@]}"; do
    say "STEP3 import on ${ip}"
    if ! $SSH "infra@${ip}" "cat > ${TAR_REMOTE}" < "$TAR_LOCAL"; then
        say "  push failed for ${ip}"; rc=1; continue
    fi
    imported=$($SSH "infra@${ip}" "sudo -n ctr -n k8s.io images import --platform linux/amd64 ${TAR_REMOTE} 2>&1 | tail -2; sudo -n rm -f ${TAR_REMOTE}; sudo -n ctr -n k8s.io images ls | grep -c 'lmsysorg/sglang'" | tail -1)
    say "  ${ip} sglang_refs=${imported}"
    [ "${imported:-0}" -ge 1 ] || { say "  IMPORT FAIL on ${ip}"; rc=1; }
done

if [ "$rc" -eq 0 ]; then
    say "IMAGE_DISTRIBUTE PASS image=${IMAGE} targets=${TARGETS[*]}"
else
    say "IMAGE_DISTRIBUTE FAIL image=${IMAGE}"
fi
exit "$rc"
