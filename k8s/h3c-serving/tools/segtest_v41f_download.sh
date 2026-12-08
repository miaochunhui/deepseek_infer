#!/usr/bin/env bash
# Protocol test for the segmented astrill -> 3FS weight pipeline.
#
# Runs the real orchestrator (real ModelScope Range fetches, real astrill
# staging, real SHA256) against a scratch staging dir and a scratch destination,
# with a 1 MB piece size and a low rate cap so the windows between pieces are
# wide enough to inject the failures below.  It never touches the production
# staging dir (/var/tmp/v41f-stage) or the production weights dir.
#
#   test 1  happy path: single-piece and multi-piece files
#   test 2  stager killed mid-file -> orchestrator restarts it -> it resumes from
#           the drained counter instead of refetching piece 1
#   test 3  corrupted bytes -> puller fails assembly -> `.failed` verdict ->
#           stager refetches -> the file verifies
#
# Usage: sudo -n -u infra bash tools/segtest_v41f_download.sh
set -uo pipefail
cd "$(dirname "$0")/.."

STAGE=/var/tmp/v41f-segtest
DEST=/3fs/research3fs/data/deepseek-v41-flash-serving/segtest
SEG=1000000
RATE=4
LOG=$(mktemp /tmp/v41f-segtest.XXXXXX.log)
FAILURES=0

remote() { sudo -n -u infra ssh -o BatchMode=yes -o StrictHostKeyChecking=no infra@astrill "$@"; }
say() { printf '\n=== %s ===\n' "$*"; }
fail() { echo "FAIL: $*"; FAILURES=$((FAILURES + 1)); }
pass() { echo "ok: $*"; }

ORCH_CMD=(python3 tools/orchestrate_v41f_download.py --dest "$DEST" --remote-dir "$STAGE"
           --segment-bytes "$SEG" --rate-mbps "$RATE" --poll 3 --liveness-seconds 5)
orch() { timeout 900 "${ORCH_CMD[@]}" "$@"; }
orch_bg() { setsid timeout 900 "${ORCH_CMD[@]}" "$@" >"$LOG" 2>&1 & ORCH_PID=$!; }
orch_kill() { [ -n "${ORCH_PID:-}" ] && kill -TERM -"$ORCH_PID" 2>/dev/null; ORCH_PID=""; }
orch_wait() { # bounded wait for the backgrounded orchestrator to exit on its own
    for _ in $(seq 1 "${1:-300}"); do kill -0 "$ORCH_PID" 2>/dev/null || break; sleep 2; done
    orch_kill
}

cleanup() {
    orch_kill
    pkill -f "[o]rchestrate_v41f_download.py .*--remote-dir $STAGE" 2>/dev/null
    remote "pkill -f 'astrill_stage.p[y] .*--dest $STAGE'" 2>/dev/null
    # Wait for both ends to actually go quiet before wiping state: a stager that
    # outlives this window keeps the flock and answers the next test with a
    # stale worklist.
    for _ in $(seq 1 15); do
        remote "pgrep -f 'astrill_stage.p[y] .*--dest $STAGE' >/dev/null" 2>/dev/null || break
        sleep 2
    done
    rm -rf "$DEST"
    remote "rm -rf $STAGE"
    mkdir -p "$DEST"
}

wait_until() { # wait_until <seconds> <description> <command...>
    local end=$((SECONDS + $1)) desc=$2
    shift 2
    while [ $SECONDS -lt $end ]; do
        if "$@" >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    echo "TIMEOUT waiting for $desc"
    return 1
}

verify() { # verify <file...> : size + sha256 against the hub manifest
    python3 - "$DEST" "$@" <<'PYEOF'
import importlib.util, os, sys
sys.path.insert(0, "tools")
spec = importlib.util.spec_from_file_location("orch", "tools/orchestrate_v41f_download.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
dest, names = sys.argv[1], sys.argv[2:]
manifest = {f["path"]: f for f in m.fetch_manifest()}
bad = 0
for n in names:
    e = manifest.get(n)
    if e is None:
        print("  %s: NOT IN MANIFEST" % n); bad += 1; continue
    p = os.path.join(dest, n)
    if not os.path.exists(p):
        print("  %s: MISSING" % n); bad += 1; continue
    got = os.path.getsize(p)
    sha = m.sha256_of(p)
    ok = got == e["size"] and (not e["sha256"] or sha == e["sha256"])
    print("  %s: size=%d sha256=%s %s" % (n, got, sha[:16], "OK" if ok else "MISMATCH"))
    bad += 0 if ok else 1
sys.exit(1 if bad else 0)
PYEOF
}

cleanup   # start from a clean slate: no orphan puller, no stager, no scratch state

say "test 1/3 happy path (single-piece, multi-piece and subdir files)"
orch --only 'test_encoding|Tech_Report|requirements' >"$LOG" 2>&1
if grep -q "V41F_DOWNLOAD PASS" "$LOG"; then
    pass "orchestrator reported PASS"
else
    fail "orchestrator did not report PASS"; tail -20 "$LOG"
fi
if verify "inference/requirements.txt" "encoding/test_encoding.py" "DeepSeek_V41_Tech_Report.pdf"; then
    pass "pulled bytes verify against the hub manifest"
else
    fail "pulled bytes do not verify"
fi
if [ -z "$(ls -A "$DEST" | grep -E '\.incoming$' || true)" ]; then
    pass "no .incoming leftovers"
else
    fail ".incoming leftovers in $DEST"
fi

say "test 2/3 stager killed mid-file, restart resumes from the drained counter"
cleanup
orch_bg --only '^tokenizer.json$' --max-hours 0.2
drained_two() { [ "$(remote "cat $STAGE/tokenizer.json.drained 2>/dev/null")" = 2 ]; }
if wait_until 180 "the puller to drain 2 pieces" drained_two; then
    pass "2 pieces drained (staging is genuinely mid-file)"
    remote "pkill -f 'astrill_stage.p[y] .*--dest $STAGE'" || true
    if wait_until 120 "the orchestrator to notice the dead stager" \
            grep -q "restarting it" "$LOG"; then
        pass "orchestrator restarted the dead stager by itself"
    else
        fail "orchestrator never restarted the stager"; tail -20 "$LOG"
    fi
else
    fail "never saw 2 drained pieces"; tail -20 "$LOG"
fi
orch_wait 300
if grep -q "V41F_DOWNLOAD PASS" "$LOG"; then
    pass "file completed after the restart"
else
    fail "did not complete after restart"; tail -20 "$LOG"
fi
if remote "grep -q 'piece 1/$(( (6367257 + SEG - 1) / SEG ))' $STAGE/stage.log"; then
    fail "restarted stager refetched piece 1 (no resume)"
else
    pass "restarted stager did not refetch piece 1 (resumed from .drained)"
fi
if verify tokenizer.json; then
    pass "resumed assembly verifies against the hub manifest"
else
    fail "resumed assembly does not verify"
fi

say "test 3/3 corrupted bytes are caught, rejected and refetched"
cleanup
# A multi-piece file on purpose: corrupting an early piece only gets caught at
# the end if later pieces still follow it, which is exactly the property the
# whole-file SHA256 is there to provide (per-piece sizes cannot catch it).
orch_bg --only '^tokenizer.json$' --max-hours 0.2
drained_one() { [ "$(remote "cat $STAGE/tokenizer.json.drained 2>/dev/null")" = 1 ]; }
if wait_until 180 "the first piece to be appended" drained_one; then
    printf 'X' | dd of="$DEST/tokenizer.json.incoming" bs=1 seek=0 conv=notrunc status=none
    pass "corrupted byte 0 of the in-flight assembly (pieces 2..7 still to come)"
else
    fail "never saw an in-flight assembly to corrupt"; tail -20 "$LOG"
fi
orch_wait 300
if grep -q "failed verification" "$LOG"; then
    pass "pull side rejected the corrupted assembly"
else
    fail "corruption was not detected"; tail -20 "$LOG"
fi
if grep -q "V41F_DOWNLOAD PASS" "$LOG"; then
    pass "refetch completed and verified"
else
    fail "did not recover after the rejection"; tail -20 "$LOG"
fi
if verify tokenizer.json; then
    pass "recovered bytes verify against the hub manifest"
else
    fail "recovered bytes do not verify"
fi

say "result"
if [ "$FAILURES" -eq 0 ]; then
    echo "SEGTEST PASS (log: $LOG)"
else
    echo "SEGTEST FAIL ($FAILURES checks failed; log: $LOG)"
fi
exit $((FAILURES > 0))
