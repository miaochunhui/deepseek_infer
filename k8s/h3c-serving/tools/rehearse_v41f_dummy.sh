#!/usr/bin/env bash
# Run the dummy-weights rehearsal on whichever three nodes are actually free.
#
# Why this exists: the 3 x 8-GPU gang is all-or-nothing, and this is a shared
# cluster -- another line's long-lived worker holds one GPU on h3c1 while a
# rotating smoke pod takes one on h3c2, so "the" node set is not stable.  The
# production manifest pins a fixed triple (03-serving-lws.yaml); the rehearsal
# does not have to, and taking any free triple is what lets it run today.
#
# It renders manifests/17-dummy-rehearsal-4x6.yaml (4 pods x 6 GPUs = 24 ranks) with the
# chosen nodeAffinity
# into a temp file (nothing in the repo is modified), applies it, watches the
# startup for the transitions that matter, saves the leader log, and deletes
# everything again.  Nothing here is production: LOAD_FORMAT=dummy.
#
#   sudo -n -u infra bash tools/rehearse_v41f_dummy.sh --pick-only      # just pick nodes, apply nothing
#   sudo -n -u infra bash tools/rehearse_v41f_dummy.sh [--wait-min N] [--keep]
set -uo pipefail
cd "$(dirname "$0")/.."

export KUBECONFIG="${KUBECONFIG:-/home/mch/.kube/h3c-gpu-admin.conf}"
NS=vllm-v41-serving
LWS=v41f-flash-dummy
# The gang is all-or-nothing on a shared cluster, so a single instantaneous
# sample is not a decision: with the old default of 0 the tool exited
# REHEARSAL_SKIPPED on the first unlucky moment, and since nothing downstream
# consumes the verdict the "rehearsal" step silently amounted to nothing.
WAIT_MIN=30
KEEP=0
PICK_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --wait-min) WAIT_MIN="$2"; shift 2 ;;
        --keep) KEEP=1; shift ;;
        # Select the nodes and print what would be used, then stop before applying
        # anything.  Added after I ran the whole tool just to check its node picker
        # and thereby started a 24-GPU rehearsal by accident.
        --pick-only) PICK_ONLY=1; shift ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

kubectl_() { sudo -n -u infra env KUBECONFIG="$KUBECONFIG" kubectl "$@"; }

free_gpus() { # print "<node> <free>" for the candidate nodes
    for n in h3c0 h3c1 h3c2 h3c3; do
        kubectl_ get pods -A --field-selector "spec.nodeName=$n" -o json 2>/dev/null | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print('$n ?'); raise SystemExit
used = 0
for p in d.get('items', []):
    if p.get('status', {}).get('phase') in ('Succeeded', 'Failed'):
        continue
    for c in p['spec'].get('containers', []):
        used += int((c.get('resources', {}).get('requests', {}) or {}).get('nvidia.com/gpu', 0) or 0)
print('$n %d' % (8 - used))"
    done
}

pick_nodes() {
    free_gpus | awk '$2 >= 6 {print $1}' | head -4 | tr '\n' ' ' | sed 's/ $//'
}

echo "$(date '+%F %T') looking for four nodes with >=6 free GPUs (4 pods x 6 GPUs; waiting up to ${WAIT_MIN} min)"
NODES=""
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
while :; do
    NODES="$(pick_nodes)"
    n=$(printf '%s' "$NODES" | wc -w)
    if [ "$n" -ge 4 ]; then break; fi
    echo "$(date '+%F %T') only $n free node(s): ${NODES:-none}"
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "REHEARSAL_SKIPPED no four free nodes (need h3c0-h3c3 to each have >=6 free GPUs)"
        free_gpus
        exit 3
    fi
    sleep 60
done
set -- $NODES
A=$1; B=$2; C=$3; D=$4
echo "$(date '+%F %T') using nodes: $A $B $C $D"

if [ "$PICK_ONLY" = "1" ]; then
    echo "PICK_ONLY would rehearse on: $A $B $C $D (nothing applied)"
    exit 0
fi

TMP="$(mktemp /tmp/v41f-rehearsal.XXXXXX.yaml)"
# The LWS name is read out of the rendered manifest instead of hardcoded: the
# watch loop and the cleanup below both key on it, and when it was the constant
# `v41f-flash-dummy` while manifest 17 named the group `v41f-flash-dummy4`, this
# tool watched a group that did not exist -- it would have printed nothing for
# 150 x 20 s, exited NO_VERDICT_IN_WINDOW and left a 24-GPU LWS running.
LWS="$(python3 - "$A" "$B" "$C" "$D" "$TMP" <<'PY'
import sys, yaml
a, b, c, d, out = sys.argv[1:6]
docs = [x for x in yaml.safe_load_all(open('manifests/17-dummy-rehearsal-4x6.yaml')) if x]
lws = [x for x in docs if x['kind'] == 'LeaderWorkerSet'][0]
for who in ('leaderTemplate', 'workerTemplate'):
    spec = lws['spec']['leaderWorkerTemplate'][who]['spec']
    expr = spec['affinity']['nodeAffinity']['requiredDuringSchedulingIgnoredDuringExecution']['nodeSelectorTerms'][0]['matchExpressions'][0]
    expr['values'] = [a, b, c, d]
open(out, 'w').write(yaml.safe_dump_all(docs, sort_keys=False, default_flow_style=False, allow_unicode=True, width=1000))
print(lws['metadata']['name'])
PY
)"
echo "$(date '+%F %T') rendered $TMP (lws=$LWS)"

STAMP="$(date '+%Y%m%dT%H%M%S')"
OUT="results/dummy-rehearsal-${STAMP}"
mkdir -p "$OUT"

cleanup() {
    if [ "$KEEP" = "1" ]; then echo "keeping $LWS (--keep)"; return; fi
    kubectl_ -n "$NS" delete leaderworkerset "$LWS" --wait=false >/dev/null 2>&1
    kubectl_ -n "$NS" delete podgroup "$LWS" --ignore-not-found >/dev/null 2>&1
}
trap cleanup EXIT

# This manifest mounts the entrypoint ConfigMap by name and does not define it,
# so a stale live copy silently changes what is being rehearsed: on 2026-09-14
# the live copy predated "engram on the host also needs the shard gate", which
# turned a fast FATAL into a 28-minute silent hang after "Load weight begin".
# Apply the repo copy (exactly what deploy_v41f.sh gate 1 does) and then require
# the live content to equal the manifest instead of trusting a marker string.
kubectl_ apply -f manifests/04-entrypoint-cm.yaml | tail -1
repo_cm="$(python3 -c "import yaml;print(yaml.safe_load(open('manifests/04-entrypoint-cm.yaml'))['data']['v41f-entrypoint.sh'],end='')" 2>/dev/null)"
live_cm="$(kubectl_ -n "$NS" get cm v41f-entrypoint -o jsonpath='{.data.v41f-entrypoint\.sh}' 2>/dev/null)"
if [ "$live_cm" != "$repo_cm" ]; then
    echo "REHEARSAL_ABORT live entrypoint ConfigMap != manifests/04-entrypoint-cm.yaml even after apply"
    exit 2
fi
echo "$(date '+%F %T') entrypoint ConfigMap refreshed (content == repo)"

kubectl_ apply -f "$TMP" | tail -2
echo "$(date '+%F %T') watching startup (log -> $OUT/leader.log)"

verdict=""
for i in $(seq 1 150); do
    ready=$(kubectl_ -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=$LWS" --no-headers 2>/dev/null | awk '{print $2}' | tr '\n' ' ')
    restarts=$(kubectl_ -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=$LWS" -o jsonpath='{range .items[*]}{.status.containerStatuses[*].restartCount}{" "}{end}' 2>/dev/null)
    log=$(kubectl_ -n "$NS" logs "$LWS-0" --tail=400 2>/dev/null)
    printf '%s\n' "$log" > "$OUT/leader.log"
    last=$(printf '%s' "$log" | tail -1 | cut -c1-110)
    echo "$(date '+%T') ready=[$ready] restarts=[$restarts] | $last"

    case "$ready" in "1/1 1/1 1/1 1/1 "*) verdict="ALL_READY"; break ;; esac
    for pat in "not divisible by" "block_n = 32" "invalid device ordinal" "CUDA out of memory" \
               "no GPU memory" "Capture cuda graph failed" "chunked_prefill_size must be" \
               "FATAL" "fired up"; do
        if printf '%s' "$log" | grep -q "$pat"; then verdict="HIT: $pat"; break 2; fi
    done
    sleep 20
done

echo "$(date '+%F %T') verdict=${verdict:-NO_VERDICT_IN_WINDOW}  log=$OUT/leader.log"
printf '%s' "$verdict" > "$OUT/verdict.txt"
if [ -n "$verdict" ] && [ "${verdict#ALL_READY}" != "$verdict" ]; then
    echo "REHEARSAL_ALL_READY -- the serving stack came up at 24 ranks (dummy weights)"
    exit 0
fi
case "$verdict" in
    "HIT: not divisible by"|"HIT: block_n = 32"|"HIT: invalid device ordinal"|"HIT: CUDA out of memory"|"HIT: no GPU memory"|"HIT: Capture cuda graph failed"|"HIT: chunked_prefill_size must be"|"HIT: FATAL") exit 1 ;;
    "HIT: fired up") echo "REHEARSAL_SERVER_FIRED_UP"; exit 0 ;;
    *) exit 4 ;;
esac
