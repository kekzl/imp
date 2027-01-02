#!/usr/bin/env bash
# A server that answers nothing must not pass a gate: scripts/check_alloc_interpose.sh and
# scripts/qwen4_answer_gate.sh against curl/docker/nvidia-smi stubs. No Docker, no GPU.
# Wired into scripts/ci_static_gates.sh (group gpulock).
set -uo pipefail

cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
command -v jq >/dev/null || { echo "test_gate_liveness: jq missing" >&2; exit 1; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
PASS=0 FAIL=0
expect() {  # expect <name> <want rc> <got rc> <text that must be in the output>
    if [ "$3" -eq "$2" ] && grep -q -- "$4" "$T/out"; then
        PASS=$((PASS + 1)); echo "  ok    $1"
    else
        FAIL=$((FAIL + 1)); echo "  FAIL  $1 (rc $3, want $2)"; tail -4 "$T/out"
    fi
}

export STUB="$T"
mkdir -p "$T/bin" "$T/models/M"
# curl: /ready and /v1/models always answer. Chat: MODE=dead empty body, 503 error body, ok a right answer.
cat > "$T/bin/curl" <<'STUB_END'
#!/bin/bash
case "$*" in
    */ready*) exit 0 ;;
    */v1/models*) echo '{"data":[{"id":"M"}]}'; exit 0 ;;
esac
case "$MODE" in
    dead) exit 52 ;;
    503) echo '{"error":{"message":"no room"}}' ;;
    ok) case "$*" in
            *get_weather*) echo '{"choices":[{"message":{"content":"","tool_calls":[{"function":{"name":"get_weather","arguments":"{\"city\":\"Hamburg\",\"unit\":\"celsius\"}"}}]}}],"usage":{"completion_tokens":9}}' ;;
            *) echo '{"choices":[{"message":{"content":"17 * 23 is 391."}}],"usage":{"completion_tokens":9}}' ;;
        esac ;;
esac
STUB_END
cat > "$T/bin/docker" <<'STUB_END'
#!/bin/bash
case "$1" in
    ps) echo interpose ;;
    logs) printf '%s\n' 'MTP spec-decode enabled' 'Ragged prefill: 4 seqs' 'ConstrainedPipeline: launched' \
              '[alloc-interpose] steady state clean' ;;
esac
STUB_END
cat > "$T/bin/nvidia-smi" <<'STUB_END'
#!/bin/bash
r="${GPU:-1500, 5}"
case "$*" in *utilization*) echo "$r" ;; *) echo "${r%%,*}" ;; esac
STUB_END
printf '#!/bin/bash\nexec sleep 60\n' > "$T/server"
chmod +x "$T/bin/"* "$T/server"
export PATH="$T/bin:$PATH" IMP_GPU_SAMPLES=1 IMP_GPU_LOCK="$T/lock" IMP_GPU_LOCK_LEGACY="$T/legacy"

interpose() {  # phase A only: phase B pins 3 allocations, the stub log is clean
    BIN="$T/server" MODELS_DIR="$T/models" INTERPOSE_MODEL=/models/M INTERPOSE_PHASES=A \
        bash scripts/check_alloc_interpose.sh > "$T/out" 2>&1
}
MODE=503 interpose; expect "interpose: 20 refused requests are not a clean run" 1 $? "0 of 20 requests were answered"
MODE=dead interpose; expect "interpose: 20 empty replies are not a clean run" 1 $? "0 of 20 requests were answered"
MODE=ok interpose; expect "interpose: 20 answers and no allocation pass" 0 $? "PASS(A)"
MODE=ok GPU="3120, 8" interpose; expect "interpose: an idle desktop at 3120 MiB does not refuse" 0 $? "PASS(A)"
MODE=ok GPU="6640, 81" interpose; expect "interpose: a game refuses" 1 $? "computing on the card"

answers() { bash scripts/qwen4_answer_gate.sh "$T/server" "$T/models/M" > "$T/out" 2>&1; }
MODE=dead answers; expect "answer gate: empty replies fail" 1 $? "4 failure(s)"
MODE=ok answers; expect "answer gate: right answers pass" 0 $? "0 failure(s)"
url() { QWEN4_GATE_URL=http://x bash scripts/qwen4_answer_gate.sh /nonexistent "$T/models/M" > "$T/out" 2>&1; }
MODE=dead url; expect "answer gate on a running server: empty replies fail" 1 $? "4 failure(s)"
MODE=ok url; expect "answer gate on a running server: right answers pass, none started" 0 $? "0 failure(s)"

# server_tps_gate.sh: the stub bench prints one line of $T/tps per run.
printf '%s\n' '#!/bin/bash' 'head -1 "$STUB/tps"; sed -i 1d "$STUB/tps"' > "$T/bench"
echo '{"metrics":{"server":{"agg_tps_c8":2000}},"thresholds":{"server_regression_pct":8}}' > "$T/base.json"
tps() { printf '%s\n' "$@" > "$T/tps"; IMP_SERVER_BENCH="$T/bench" IMP_SERVER_BENCH_PAUSE=0 bash scripts/server_tps_gate.sh s m "$T/base.json" > "$T/out" 2>&1; }
tps "1990 480"; expect "server tps: a run in range passes" 0 $? "run 1"
tps "1700 600" "1990 480"; expect "server tps: one slow run is repeated" 0 $? "run 2"
tps "1830 520" "1835 520" "1820 520"; expect "server tps: 8.25 % slower in all 3 runs fails" 1 $? "run 3"
tps ""; expect "server tps: no number fails" 1 $? "returned no number"

# verify.sh re-execs in a container: a variable it reads but does not forward is silently ignored there.
# IMP_VERIFY_SKIP_INTERPOSE is read on the host only.
missing=""
for v in $(grep -oE '\$\{IMP_VERIFY_[A-Z0-9_]+' scripts/verify.sh | tr -d '${' | sort -u); do
    [ "$v" = IMP_VERIFY_SKIP_INTERPOSE ] || grep -qE -- "^ +-e $v(=| )" scripts/verify.sh || missing+=" $v"
done
echo "not forwarded:${missing:- none}" > "$T/out"
expect "verify.sh forwards every variable it reads" 0 "$([ -z "$missing" ]; echo $?)" "none"

# bench_competitive.sh: vLLM that starts on no model leaves nothing compared; that is not a passed release bar.
B="$T/bc"; mkdir -p "$B/bin"
cat > "$B/bin/docker" <<'STUB_END'
#!/bin/bash
case "$*" in
    "run -d"*vllm/*) echo vllm > "$BC/arm" ;;
    "run -d"*) echo imp > "$BC/arm" ;;
    "run --rm"*) if [ "$(cat "$BC/arm")" = vllm ]; then echo "MEDIAN 100"; else echo "MEDIAN 200"; fi ;;
    logs*) echo "ValueError: Free memory on device"; seq 30 ;;
esac
STUB_END
printf '%s\n' '#!/bin/bash' '[ "$(cat "$BC/arm")" != vllm ] || [ "$VLLM" = ok ]' > "$B/bin/curl"
printf '%s\n' '#!/bin/bash' 'echo 500' > "$B/bin/nvidia-smi"
printf '%s\n' '#!/bin/bash' > "$B/bin/sleep"
chmod +x "$B"/bin/*
while IFS= read -r m; do mkdir -p "$B/models/$m"; echo '{}' > "$B/models/$m/config.json"; done \
    < <(awk -F'\t' 'NF>=3 && $3=="hero" {print $2}' scripts/bench_competitive.sh)
bar() { BC="$B" VLLM=$1 PATH="$B/bin:$PATH" TMPDIR="$T" PORT=1 IMP_BENCH_MAX_LOAD=99999 IMP_BENCH_FROZEN=1 IMP_BENCH_REPO="$PWD" \
    MODELS_DIR="$B/models" OUT="$B/out.tsv" RELEASE_BAR=1 bash scripts/bench_competitive.sh > "$T/out" 2>&1; }
bar ok; expect "release bar: imp ahead of vLLM on every model passes" 0 $? "RELEASE BAR: 8/"
bar dead; expect "release bar: vLLM that never started is not a pass" 1 $? "nothing was compared"
expect "release bar: vLLM's root error is shown" 0 0 "ValueError: Free memory"

echo "test_gate_liveness: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
