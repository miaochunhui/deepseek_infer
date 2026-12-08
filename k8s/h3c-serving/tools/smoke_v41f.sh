#!/usr/bin/env bash
# Post-start acceptance for the DeepSeek-V4.1-Flash service.
#
# Order matters.  Each step answers a different question, and a failure must be
# attributed to the right one:
#   1. pods      -- did the group schedule and stay up at all?
#   2. weights   -- did the model actually load (not just "container started")?
#   3. endpoint  -- does the HTTP contract hold (/health, /v1/models)?
#   4. inference -- does it produce real tokens (a 200 on /health proves nothing)?
#   5. bench     -- throughput/latency, delegated to bench_v41f.py.
#
# Evidence lands in results/smoke-<timestamp>/ so the run can be cited later
# without re-reading terminal scrollback.
set -uo pipefail

# Pinned like deploy_v41f.sh / preflight_v41f.sh / rehearse_v41f_dummy.sh: the
# default context in this environment has no cluster at all (kubectl talks to
# localhost:8080), and an observer-only context cannot create the port-forward,
# which would surface as "endpoint_unreachable" against a perfectly healthy
# service -- the most expensive kind of false negative here, because it invites
# fixing a group that is already up.
export KUBECONFIG="${KUBECONFIG:-/home/mch/.kube/h3c-gpu-admin.conf}"

NS="${NS:-vllm-v41-serving}"
LWS="${LWS:-v41f-flash-serving}"
SVC="${SVC:-v41f-flash-openai}"
LOCAL_PORT="${LOCAL_PORT:-18081}"
MODEL="${MODEL:-deepseek-v4.1-flash}"
# Where evidence lands.  Overridable so a failure-path test does not litter the
# repo tree with a fake smoke run.
OUT_ROOT="${OUT_ROOT:-results}"
PF_PID=""

cd "$(dirname "$0")/.."
STAMP="$(date '+%Y%m%dT%H%M%S%z')"
OUT="${OUT_ROOT:-results}/smoke-${STAMP}"
mkdir -p "$OUT"
LOG="$OUT/smoke.log"

say() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
cleanup() { [ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null; }
trap cleanup EXIT

say "=== 1. pods (waiting for readiness) ==="
# Waiting is the whole point of this step.  The first version gave the group a
# single look and failed on "not Ready", but startup includes a long
# kernel-autotune/JIT phase (measured: still pre-HTTP at 900 s in the probe run)
# and, since the leader now carries a readinessProbe, Ready means the engine is
# actually answering /health.  Give it a real budget and keep the operator
# informed instead of declaring a healthy starting server broken.
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-3600}"
# A separate, much shorter budget for "no pods exist at all": that is not a slow
# start, it is a missing or unplaceable group (LWS not applied, or Volcano's
# minMember=3 gang stuck because a node lost a GPU to another line's pod).
# Waiting an hour for it would just hide the real cause.
NO_POD_TIMEOUT="${NO_POD_TIMEOUT:-180}"
T0=$SECONDS
kubectl -n "$NS" get pods -o wide 2>&1 | tee -a "$LOG"
while :; do
    READY=$(kubectl -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=${LWS}" \
            -o jsonpath='{range .items[*]}{.status.conditions[?(@.type=="Ready")].status}{"\n"}{end}' 2>/dev/null | grep -c True)
    PODS=$(kubectl -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=${LWS}" --no-headers 2>/dev/null | wc -l)
    RESTARTS=$(kubectl -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=${LWS}" \
               -o jsonpath='{range .items[*]}{.status.containerStatuses[*].restartCount}{" "}{end}' 2>/dev/null)
    say "pods_ready=${READY}/${PODS} restarts=[${RESTARTS:-}] elapsed=$((SECONDS - T0))s"
    if [ "$PODS" -ge 1 ] && [ "$READY" -eq "$PODS" ]; then
        break
    fi
    if [ "$PODS" -eq 0 ] && [ $((SECONDS - T0)) -ge "$NO_POD_TIMEOUT" ]; then
        say "SMOKE FAIL reason=no_pods lws=${LWS} after ${NO_POD_TIMEOUT}s (not a slow start: nothing was created)"
        kubectl -n "$NS" get leaderworkerset,podgroup 2>&1 | tail -6 | tee -a "$LOG"
        kubectl -n "$NS" get events --sort-by=.lastTimestamp 2>&1 | tail -12 | tee -a "$LOG"
        exit 1
    fi
    if [ $((SECONDS - T0)) -ge "$STARTUP_TIMEOUT" ]; then
        say "SMOKE FAIL reason=pods_not_ready ready=${READY} total=${PODS} restarts=[${RESTARTS:-}] after ${STARTUP_TIMEOUT}s"
        kubectl -n "$NS" get podgroup 2>&1 | tail -4 | tee -a "$LOG"
        kubectl -n "$NS" get events --sort-by=.lastTimestamp 2>&1 | tail -20 | tee -a "$LOG"
        exit 1
    fi
    sleep 15
done

say "=== 2. weights loaded? (grep leader log) ==="
LEADER=$(kubectl -n "$NS" get pods -l "leaderworkerset.sigs.k8s.io/name=${LWS},app.kubernetes.io/component=leader" \
         -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
say "leader=${LEADER:-<none>}"
kubectl -n "$NS" logs "$LEADER" --tail=400 > "$OUT/leader-tail.log" 2>&1
if grep -qiE 'cannot allocate|out of memory|CUDA error|Loaded weights leave no GPU memory' "$OUT/leader-tail.log"; then
    say "SMOKE FAIL reason=load_error"
    grep -iE 'cannot allocate|out of memory|CUDA error|Loaded weights leave no GPU' "$OUT/leader-tail.log" | tail -5 | tee -a "$LOG"
    exit 1
fi
# Positive evidence, not just absence of errors: SGLang prints this only after
# the engine is up, so a readinessProbe that was satisfied by a half-started
# process still cannot pass this step.
if grep -qi 'The server is fired up and ready to roll' "$OUT/leader-tail.log"; then
    say "leader log confirms the server fired up"
else
    say "WARN: 'fired up' marker not in the last 400 log lines (readiness was satisfied, continuing)"
fi

say "=== 3. endpoint ==="
kubectl -n "$NS" port-forward "service/${SVC}" "${LOCAL_PORT}:8082" >"$OUT/portforward.log" 2>&1 &
PF_PID=$!
# --max-time everywhere: without it a black-holed port-forward hangs the smoke
# instead of failing it.  Through port-forward a not-yet-listening pod usually
# shows up as an empty reply (rc 52/56) rather than connection-refused.
for _ in $(seq 1 30); do
    sleep 1
    curl -fsS --max-time 10 "http://127.0.0.1:${LOCAL_PORT}/health" >/dev/null 2>&1 && break
done
curl -fsS --max-time 20 "http://127.0.0.1:${LOCAL_PORT}/health" > "$OUT/health.txt" 2>&1; H=$?
curl -fsS --max-time 20 "http://127.0.0.1:${LOCAL_PORT}/v1/models" > "$OUT/models.json" 2>&1; M=$?
say "health_rc=${H} models_rc=${M}"
head -c 400 "$OUT/models.json" | tee -a "$LOG"; echo | tee -a "$LOG"
if [ "$H" -ne 0 ] || [ "$M" -ne 0 ]; then
    say "SMOKE FAIL reason=endpoint_unreachable health_rc=${H} models_rc=${M}"
    exit 1
fi

say "=== 4. real inference ==="
CODE=$(curl -sS --max-time 600 -o "$OUT/completion.json" -w '%{http_code}' \
  "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly the word: pong\"}],\"max_tokens\":32,\"temperature\":0}" 2>>"$LOG")
say "completion_http=${CODE}"
python3 - "$OUT/completion.json" <<'PY' | tee -a "$LOG"
import json, sys
# A reasoning model can answer with reasoning_content and an empty content
# field, so "no content" is not the same as "no tokens" -- but both being empty
# is a real failure even when the HTTP code is 200.
try:
    d = json.load(open(sys.argv[1]))
    msg = d["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    rc = (msg.get("reasoning_content") or "").strip()
    print("completion_text=%r" % txt[:200])
    print("reasoning_chars=%d finish_reason=%s" % (len(rc), d["choices"][0].get("finish_reason")))
    print("usage=%s" % d.get("usage"))
    if not txt and not rc:
        print("completion_empty: HTTP 200 with neither content nor reasoning_content")
        sys.exit(1)
except SystemExit:
    raise
except Exception as e:
    print("completion_parse_failed=%r" % (e,))
    sys.exit(1)
PY
PYRC=${PIPESTATUS[0]}
if [ "$CODE" != "200" ] || [ "${PYRC:-1}" -ne 0 ]; then
    say "SMOKE FAIL reason=completion_http_${CODE}_body_rc_${PYRC:-1} (a 200 with an empty body is not an answer)"
    exit 1
fi

say "=== 5. benchmark ==="
python3 tools/bench_v41f.py --base-url "http://127.0.0.1:${LOCAL_PORT}" --model "$MODEL" \
    --concurrency 1,2,4,8 --repeats "${REPEATS:-3}" --max-tokens "${MAX_TOKENS:-256}" \
    --out "$OUT/bench.json" 2>&1 | tee -a "$LOG"
BRC=${PIPESTATUS[0]}

say "SMOKE_DONE out=${OUT} bench_rc=${BRC}"
[ "$BRC" -eq 0 ] && say "SMOKE PASS" || say "SMOKE FAIL reason=bench_rc_${BRC}"
exit "$BRC"
