#!/usr/bin/env bash
# Gated deploy of the DeepSeek-V4.1-Flash serving group (4 pods x 6 GPUs = 24 ranks).
#
# The sequence is not a convenience wrapper: each gate has caught something real
# in this project, and running them out of order costs a 475 GiB reload.
#
#   gate 0  preflight_v41f.sh            weights complete + FOUR nodes with 6 free GPUs
#   gate 1  apply namespace / PV / CM    the ConfigMap carries the vocab-pad patch, the
#                                        rank contract AND the dp-attention + chunked-prefill
#                                        values this model needs to build at all
#   gate 2  dry-run LWS (GPU-free)       the real script, the real 3FS, the real image:
#                                        proves patch + shard precondition + rank contract
#                                        before spending 24 GPUs
#   gate 3  apply the serving LWS        then smoke_v41f.sh waits for Ready and benches
#
#   bash tools/deploy_v41f.sh --check-only   # gates only, change nothing
#   bash tools/deploy_v41f.sh                # gates + apply (stops before the LWS unless --go)
#   bash tools/deploy_v41f.sh --go           # also apply the serving LWS
set -uo pipefail
cd "$(dirname "$0")/.."

export KUBECONFIG="${KUBECONFIG:-/home/mch/.kube/h3c-gpu-admin.conf}"
NS="${NS:-vllm-v41-serving}"
LWS="${LWS:-v41f-flash-serving}"
DRYRUN_LWS="${DRYRUN_LWS:-v41f-flash-dryrun}"
SVC="${SVC:-v41f-flash-openai}"
CHECK_ONLY=0; GO=0
while [ $# -gt 0 ]; do
    case "$1" in
        --check-only) CHECK_ONLY=1; shift ;;
        --go) GO=1; shift ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

K() { sudo -n -u infra env KUBECONFIG="$KUBECONFIG" kubectl "$@"; }
say() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { say "DEPLOY_STOP $*"; exit 1; }

say "=== gate 0: preflight ==="
if ! sudo -n -u infra bash tools/preflight_v41f.sh; then
    die "preflight failed -- fix the FAIL lines above (weights incomplete, or fewer than four nodes with 6 free GPUs)"
fi
say "gate 0 PASS"
[ "$CHECK_ONLY" = "1" ] && { say "check-only: stopping before anything is applied"; exit 0; }

say "=== gate 1: namespace, weight PV, entrypoint ConfigMap ==="
K apply -f manifests/00-namespace.yaml        || die "namespace apply failed"
K apply -f manifests/02b-weights-pv-3fs.yaml  || die "weight PV apply failed"
K apply -f manifests/04-entrypoint-cm.yaml    || die "entrypoint ConfigMap apply failed"
# The ConfigMap is the thing that carries the patch and the launch contract; assert
# the live object really has them rather than trusting the apply output.
live=$(K -n "$NS" get cm v41f-entrypoint -o jsonpath='{.data.v41f-entrypoint\.sh}' 2>/dev/null)
# '0|1|2' was the rank-contract marker until the contract was generalised to
# 0..LWS_GROUP_SIZE-1; it now survives only inside a comment, so grepping for it
# passed for every copy of the ConfigMap -- including a stale one.  Assert real
# code markers, then require the live script to equal the repo manifest, because
# this is the one object whose staleness silently changes behaviour: a pre-fix
# copy skips the engram shard gate and the run hangs after "Load weight begin"
# instead of failing fast.
for needle in 'LWS_GROUP_SIZE' 'V41F_VOCAB_PAD_PATCH' 'shard precondition ok' 'enable-dp-attention' 'chunked-prefill-size'; do
    printf '%s' "$live" | grep -q -- "$needle" || die "live ConfigMap is missing '$needle'"
done
repo_cm="$(python3 -c "import yaml;print(yaml.safe_load(open('manifests/04-entrypoint-cm.yaml'))['data']['v41f-entrypoint.sh'],end='')" 2>/dev/null)"
[ "$live" = "$repo_cm" ] || die "live ConfigMap differs from manifests/04-entrypoint-cm.yaml (see: kubectl diff -f manifests/04-entrypoint-cm.yaml)"
say "gate 1 PASS (patch + generalised rank contract + dp-attention + chunked-prefill live, content == repo)"

say "=== gate 2: GPU-free dry-run of the real entrypoint ==="
K -n "$NS" delete leaderworkerset "$DRYRUN_LWS" --ignore-not-found --wait=true >/dev/null 2>&1
K apply -f manifests/09-dryrun-lws.yaml || die "dry-run LWS apply failed"
# Every pod of the dry-run group has to report DRY_RUN_OK, not just whichever one
# is enumerated first: the defects this gate exists for (a patch that will not
# apply, a rank contract that rejects a high index) show up on the *later* ranks,
# so "the leader is green" is exactly the wrong pass condition.
DRYRUN_EXPECT="${DRYRUN_EXPECT:-3}"
ok=0
for i in $(seq 1 40); do
    total=0; green=0; fatal=""
    for p in $(K -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=$DRYRUN_LWS" -o name 2>/dev/null); do
        total=$((total + 1))
        log=$(K -n "$NS" logs "${p#pod/}" --tail=40 2>/dev/null)
        if printf '%s' "$log" | grep -q "DRY_RUN_OK"; then green=$((green + 1))
        elif printf '%s' "$log" | grep -q "FATAL"; then fatal="${p#pod/}"; fi
    done
    if [ -n "$fatal" ]; then
        K -n "$NS" logs "$fatal" --tail=40 2>/dev/null | grep "FATAL" | tail -3
        K -n "$NS" delete leaderworkerset "$DRYRUN_LWS" --wait=false >/dev/null 2>&1
        die "dry-run pod $fatal reported FATAL (see above)"
    fi
    if [ "$total" -ge "$DRYRUN_EXPECT" ] && [ "$green" -eq "$total" ]; then ok=1; break; fi
    say "dry-run: ${green}/${total} pods green (want $DRYRUN_EXPECT) after $((i * 10))s"
    sleep 10
done
K -n "$NS" delete leaderworkerset "$DRYRUN_LWS" --wait=false >/dev/null 2>&1
[ "$ok" = "1" ] || die "dry-run never had all $DRYRUN_EXPECT pods print DRY_RUN_OK within 400s"
say "gate 2 PASS (entrypoint ran the real preconditions against the real weight tree)"

if [ "$GO" != "1" ]; then
    say "gates 0-2 PASS.  nothing about the serving group has been changed yet."
    say "next: re-run with --go to apply manifests/03-serving-lws.yaml, then: bash tools/smoke_v41f.sh"
    exit 0
fi

# The rehearsal is the only step that has ever taken this shape through KV
# allocation / CUDA graph / HTTP / a token, and it is not part of this script --
# so without this gate a "deploy --go" could claim 24 GPUs on the strength of
# nothing.  Escalate deliberately, never by accident: ALLOW_STALE_REHEARSAL=1.
if [ "${ALLOW_STALE_REHEARSAL:-0}" != "1" ]; then
    say "=== gate 2.5: a fresh, successful rehearsal verdict ==="
    v=$(ls -t results/dummy-rehearsal-*/verdict.txt 2>/dev/null | head -1)
    [ -n "$v" ] || die "no rehearsal verdict found (results/dummy-rehearsal-*/verdict.txt) -- run tools/rehearse_v41f_dummy.sh first, or set ALLOW_STALE_REHEARSAL=1 to accept the risk"
    grep -q "ALL_READY" "$v" || die "newest rehearsal verdict is '$(head -c 40 "$v")' (not ALL_READY) -- fix it before claiming 24 GPUs, or set ALLOW_STALE_REHEARSAL=1"
    [ "$v" -nt manifests/03-serving-lws.yaml ] || die "rehearsal verdict $v predates manifests/03-serving-lws.yaml -- re-run the rehearsal, or set ALLOW_STALE_REHEARSAL=1"
    say "gate 2.5 PASS ($v is ALL_READY and newer than the serving manifest)"
fi

say "=== gate 3: serving LWS (this claims 24 GPUs) ==="
K apply -f manifests/03-serving-lws.yaml || die "serving LWS apply failed"
say "serving group applied.  watch it, do not walk away: if a container restarts during weight"
say "load the whole group reloads 475 GiB."
say "  DO NOT delete pods: the LWS is restartPolicy=$([ -n "${LWS:-}" ] && echo RecreateGroupOnPodRestart); deleting a pod rebuilds the whole group and reloads 475 GiB."
say "  to stop a restart loop, delete the WHOLE group (pods and logs survive briefly):"
say "    kubectl -n $NS delete leaderworkerset $LWS"
say "  then read:  kubectl -n $NS get pods;  kubectl -n $NS logs $LWS-0 --tail=200"
say "then:  bash tools/smoke_v41f.sh   # waits for Ready, then benches and writes results/smoke-<stamp>/"
say "DEPLOY_APPLIED service=$SVC"
