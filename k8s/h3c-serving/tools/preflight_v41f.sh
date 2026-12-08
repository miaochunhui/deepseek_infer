#!/usr/bin/env bash
# Read-only pre-flight for the 3-node TP=24 DeepSeek-V4.1-Flash deploy.
#
# Every check here is one that has actually blocked this deployment, or would
# have: a half-downloaded checkpoint that loads for minutes and then dies on a
# missing shard (and the LWS recreates the whole group, so it reloads 475 GiB in
# a loop), a transient 1-GPU pod on one of the three target nodes while
# Volcano's gang has minMember: 3, a leftover pod holding quota out of an
# exactly-24 GPU budget, a stale entrypoint ConfigMap that makes pod index 2 exit
# 64, a node whose 3FS mount is gone.
#
# It applies nothing and deletes nothing.  Run it, fix what it reports, then
# apply the manifests (the exact order is printed at the end).
#
#   sudo -n -u infra bash tools/preflight_v41f.sh
set -uo pipefail
cd "$(dirname "$0")/.."

NS="${NS:-vllm-v41-serving}"
LWS="${LWS:-v41f-flash-serving}"
F3="${F3:-/3fs/research3fs/data/deepseek-v41-flash-serving}"
WEIGHTS="${WEIGHTS:-$F3/weights}"
# All four GPU nodes: the serving LWS now accepts any three of them (the gang is
# all-or-nothing, and this is a shared cluster), so the pre-flight asks for three
# nodes with 8 free GPUs each rather than a fixed triple.
NODES="${NODES:-h3c0:192.168.1.190 h3c1:192.168.1.191 h3c2:192.168.1.192 h3c3:192.168.1.193}"
# Digest pinned in manifests/03-serving-lws.yaml.
IMG_PREFIX="${IMG_PREFIX:-sha256:4a5d132a06a77c8331e15845}"
export KUBECONFIG="${KUBECONFIG:-/home/mch/.kube/h3c-gpu-admin.conf}"

FAILS=0
say()  { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
ok()   { say "ok   $*"; }
bad()  { say "FAIL $*"; FAILS=$((FAILS + 1)); }
warn() { say "WARN $*"; }
node() { sudo -n -u infra ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=15 "infra@$1" "$2" 2>/dev/null; }

say "=== 0. kubectl reachable ==="
if kubectl version >/dev/null 2>&1 || kubectl get ns >/dev/null 2>&1; then
    ok "kubectl works (KUBECONFIG=$KUBECONFIG)"
else
    bad "kubectl cannot reach the cluster with KUBECONFIG=$KUBECONFIG"
fi

say "=== 1. weights complete (48/48 shards, non-empty) ==="
msg=$(python3 - "$WEIGHTS" <<'PY'
import json, os, sys
p = sys.argv[1]
try:
    idx = json.load(open(os.path.join(p, "model.safetensors.index.json")))
except Exception as e:
    print("FAIL cannot read weight index under %s: %r" % (p, e)); raise SystemExit
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards
           if not os.path.exists(os.path.join(p, s)) or os.path.getsize(os.path.join(p, s)) == 0]
if missing:
    print("FAIL %d/%d shards missing (first: %s)" % (len(missing), len(shards), ", ".join(missing[:4])))
    raise SystemExit
need = ["config.json", "tokenizer.json", "tokenizer_config.json"]
gone = [f for f in need if not os.path.exists(os.path.join(p, f))]
if gone:
    print("FAIL tokenizer/config missing: %s" % ", ".join(gone)); raise SystemExit
print("ok   %d/%d shards present + config/tokenizer" % (len(shards), len(shards)))
PY
)
case "$msg" in
    ok*)   ok "${msg#ok   }" ;;
    WARN*) warn "${msg#WARN }" ;;
    *)     bad "${msg#FAIL }" ;;
esac

say "=== 2. free GPUs: the gang needs FOUR nodes with >=6 free each (4 pods x 6 GPUs) ==="
free_nodes=""
for entry in $NODES; do
    name="${entry%%:*}"; ip="${entry##*:}"
    holders=$(kubectl get pods -A --field-selector "spec.nodeName=${name}" -o json 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("?"); raise SystemExit
rows = []
used = 0
for p in d.get("items", []):
    if p.get("status", {}).get("phase") in ("Succeeded", "Failed"):
        continue
    n = 0
    for c in p["spec"].get("containers", []):
        n += int((c.get("resources", {}).get("requests", {}) or {}).get("nvidia.com/gpu", 0) or 0)
    used += n
    if n:
        rows.append("%s/%s:%d" % (p["metadata"]["namespace"], p["metadata"]["name"], n))
print("%d|%s" % (8 - used, " ".join(rows) or "-"))')
    used_free="${holders%%|*}"; who="${holders#*|}"
    if [ "${used_free:-0}" -ge 6 ] 2>/dev/null; then
        ok "$name: ${used_free}/8 free (>=6 needed)"
        free_nodes="$free_nodes $name"
    else
        warn "$name: ${used_free:-?}/8 free (held by [$who])"
    fi
done
nfree=$(printf '%s' "$free_nodes" | wc -w)
if [ "$nfree" -ge 4 ]; then
    ok "four schedulable nodes available:$free_nodes"
else
    bad "only $nfree node(s) with >=6 free GPUs:$free_nodes -- the 4-pod gang cannot be placed"
fi

say "=== 2b. no weight bytes on the nodes' LOCAL disks (3FS-only invariant) ==="
for entry in $NODES; do
    name="${entry%%:*}"; ip="${entry##*:}"
    # The serving pods read the checkpoint through the 3FS mount; a copy on a node's
    # local disk would be invisible to this check only until the day it silently
    # substitutes for 3FS.  /3fs is a FUSE mount, so anything found under /tmp,
    # /var/tmp or the containerd tree is a stray.
    # Two things this check used to get wrong, both of which made it green for
    # the wrong reason: it ran as the unprivileged `infra` user (so
    # /var/lib/containerd, mode 0700 root, was simply unreadable) and it threw
    # stderr away, which made "found nothing" and "could not look" the same
    # output.  Run it with sudo, separate the two, and include a positive
    # control: if the same scan cannot see the 46 real shards under /3fs either,
    # then "no stray files" says nothing at all.
    ctl=$(node "$ip" "sudo find /3fs/research3fs/data/deepseek-v41-flash-serving/weights -maxdepth 1 -name '*.safetensors' 2>/dev/null | wc -l")
    raw=$(node "$ip" "sudo find /tmp /var/tmp /var/lib/containerd -maxdepth 5 \( -name '*.safetensors' -o -name '*.incoming' \) 2>&1 | grep -v '^/3fs' | head -50")
    n=$(printf '%s\n' "$raw" | grep -cE '\.(safetensors|incoming)$')
    perm=$(printf '%s\n' "$raw" | grep -c 'Permission denied')
    if [ "${ctl:-0}" -lt 1 ] 2>/dev/null; then
        bad "$name: positive control failed -- the scan cannot see the real shards under /3fs either, so its 'no stray files' verdict means nothing"
    elif [ "${perm:-0}" -gt 0 ] 2>/dev/null; then
        bad "$name: scan hit $perm unreadable path(s) (run it as root) -- 'no stray files' cannot be concluded"
    elif [ "${n:-1}" = "0" ]; then ok "$name: no checkpoint files outside /3fs (control: $ctl shards visible)"; else bad "$name: $n checkpoint file(s) outside /3fs -- weights must live on 3FS only"; fi
done

say "=== 3. namespace clean (a leftover pod spends the exact-24 quota) ==="
# Only non-terminal pods matter: a Succeeded pod holds no quota (the quota
# controller ignores terminal pods too), and the probe manifests README tells you
# to run (05-mount-probe) leave exactly such a pod behind.  Counting it made this
# check fail forever after a documented step.
allpods=$(kubectl -n "$NS" get pods --no-headers 2>/dev/null | wc -l)
pods=$(kubectl -n "$NS" get pods --no-headers 2>/dev/null | awk '$3 != "Succeeded" && $3 != "Failed"' | wc -l)
lws=$(kubectl -n "$NS" get leaderworkerset --no-headers 2>/dev/null | wc -l)
pg=$(kubectl -n "$NS" get podgroup --no-headers 2>/dev/null | wc -l)
if [ "$pods" -eq 0 ]; then ok "no live pods in $NS (total=$allpods, terminal ones hold no quota; lws=$lws podgroups=$pg)"; else bad "$pods live pod(s) in $NS -- delete them before applying"; fi

say "=== 4. GPU quota headroom ==="
# The quota is written as requests.nvidia.com/gpu / limits.nvidia.com/gpu (NOT
# the bare nvidia.com/gpu key), and it is set to exactly 3x8 = 24: any pod still
# counted in the namespace makes the next group unschedulable, so `used` must be
# 0 before apply.
msg=$(kubectl -n "$NS" get resourcequota v41f-capacity -o json 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("WARN cannot read resourcequota v41f-capacity"); raise SystemExit
st = d.get("status", {})
used = st.get("used", {})
hard = st.get("hard", {}) or d.get("spec", {}).get("hard", {})
req, lim = used.get("requests.nvidia.com/gpu"), used.get("limits.nvidia.com/gpu")
hreq, hlim = hard.get("requests.nvidia.com/gpu"), hard.get("limits.nvidia.com/gpu")
if req is None and lim is None:
    print("WARN quota reports no GPU usage keys at all (used=%r)" % (used,))
elif str(req or "0") == "0" and str(lim or "0") == "0":
    # An absent key means zero usage: Kubernetes only reports the dimensions
    # something actually consumed, so limits.nvidia.com/gpu is often missing
    # from `used` even though it is present in `hard`.
    print("ok   gpu quota used=req:%s/lim:%s of hard=req:%s/lim:%s" % (req or "0", lim or "0", hreq, hlim))
else:
    print("FAIL gpu quota already used=req:%s/lim:%s of hard=req:%s/lim:%s (must be 0)" % (req or "0", lim or "0", hreq, hlim))
'
)
case "$msg" in
    ok*)   ok "${msg#ok   }" ;;
    WARN*) warn "${msg#WARN }" ;;
    *)     bad "${msg#FAIL }" ;;
esac

say "=== 5. 3FS mounted and the weight tree readable on each node ==="
for entry in $NODES; do
    name="${entry%%:*}"; ip="${entry##*:}"
    # findmnt -T on the WEIGHTS path, not on /3fs: /3fs itself is just a
    # directory on the root filesystem, the FUSE mount lives at /3fs/research3fs.
    out=$(node "$ip" "findmnt -T '$WEIGHTS' -o FSTYPE,SOURCE -n 2>/dev/null | tail -1; test -r '$WEIGHTS/model.safetensors.index.json' && echo READABLE")
    if printf '%s' "$out" | grep -q hf3fs && printf '%s' "$out" | grep -q READABLE; then
        ok "$name: $(printf '%s' "$out" | tr '\n' ' ')"
    else
        bad "$name: 3FS mount/readability problem: ${out:-<no output>}"
    fi
done

say "=== 6. weights PVC bound (the serving pods mount it read-only at /3fs) ==="
pvc="${PVC:-v41f-weights-3fs}"
phase=$(kubectl -n "$NS" get pvc "$pvc" -o jsonpath='{.status.phase}' 2>/dev/null)
vol=$(kubectl -n "$NS" get pvc "$pvc" -o jsonpath='{.spec.volumeName}' 2>/dev/null)
if [ "$phase" = "Bound" ]; then
    ok "PVC $pvc Bound to PV ${vol:-?}"
elif [ -z "$phase" ]; then
    bad "PVC $pvc does not exist -- apply manifests/02b-weights-pv-3fs.yaml first"
else
    bad "PVC $pvc is $phase (must be Bound; check the PV in manifests/02b-weights-pv-3fs.yaml)"
fi

say "=== 7. SGLang image present on each node (no pull at deploy time) ==="
for entry in $NODES; do
    name="${entry%%:*}"; ip="${entry##*:}"
    n=$(node "$ip" "sudo ctr -n k8s.io images ls -q 2>/dev/null | grep -c '$IMG_PREFIX' || true")
    if [ "${n:-0}" -ge 1 ] 2>/dev/null; then ok "$name: image present"; else warn "$name: could not confirm the image digest (ctr unavailable or image gone)"; fi
done

say "=== 8. live entrypoint ConfigMap vs the repo (staleness check) ==="
live=$(kubectl -n "$NS" get cm v41f-entrypoint -o jsonpath='{.data.v41f-entrypoint\.sh}' 2>/dev/null)
if [ -z "$live" ]; then
    warn "ConfigMap v41f-entrypoint not in the namespace yet (apply 04-entrypoint-cm.yaml)"
else
    # Compare content, not a marker.  The old marker ('0|1|2') survives inside a
    # comment in every copy, so this check used to print "ok" for a stale
    # ConfigMap -- including the 2026-09-14 one that lacked the engram shard gate.
    repo_cm="$(python3 -c "import yaml;print(yaml.safe_load(open('manifests/04-entrypoint-cm.yaml'))['data']['v41f-entrypoint.sh'],end='')" 2>/dev/null)"
    if [ "$live" = "$repo_cm" ]; then
        ok "live ConfigMap content == manifests/04-entrypoint-cm.yaml"
    else
        warn "live ConfigMap is STALE vs manifests/04-entrypoint-cm.yaml (deploy gate 1 re-applies it; a pre-fix copy skips the engram shard gate)"
    fi
fi

say "=== verdict ==="
if [ "$FAILS" -eq 0 ]; then
    say "PREFLIGHT PASS ($FAILS blocking problems)"
else
    say "PREFLIGHT FAIL $FAILS blocking problem(s) -- fix them before applying"
fi
cat <<'EOF'

apply order (from the repo root; ConfigMap BEFORE the LWS):
  export KUBECONFIG=/home/mch/.kube/h3c-gpu-admin.conf
  kubectl apply -f ops/deepseek-v41-flash-serving/manifests/00-namespace.yaml
  kubectl apply -f ops/deepseek-v41-flash-serving/manifests/02b-weights-pv-3fs.yaml
  kubectl apply -f ops/deepseek-v41-flash-serving/manifests/04-entrypoint-cm.yaml
  kubectl apply -f ops/deepseek-v41-flash-serving/manifests/03-serving-lws.yaml
then:  bash ops/deepseek-v41-flash-serving/tools/smoke_v41f.sh   # waits for Ready, then benches
EOF
exit $((FAILS > 0))
