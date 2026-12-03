#!/usr/bin/env bash
# Roadmap row 126 acceptance: the prefix cache survives a graceful restart. Per model, deterministic greedy:
#   start (kv_cache.persist_dir) -> turn A (~20k-token prompt, cold) -> same turn again (in-process hit)
#   -> docker stop (SIGTERM: drain, Engine teardown writes the file) -> start -> same turn (restored hit)
#   -> CONTROL=1: start with a KV-changing key (gemm.moe_imma_prefill=false): the file must be ignored.
# PASS = after the restart cached_tokens > 0 and the text sha256 equals the cold turn's; the control start
# reports cached_tokens 0. TTFT, /health-ready time and the persist log lines are reported for every start.
# Usage: tools/analysis/prefix_persist_e2e.sh [MODEL_DIR_NAME ...]
#   default models: Qwen3-8B-FP8 (dense) Qwen3.8-27B-NVFP4-vllm (GDN hybrid, snapshots persisted too)
#   IMP_SERVER_IMG=imp:toolchain (default) runs build-dev/imp-server from this tree; imp:test the image's.
#   MODELS_DIR=/srv/models, OUT=$HOME/.cache/imp-prefix-persist-e2e (NVMe, not tmpfs), PORT=8098,
#   PROMPT_FILE=$MODELS_DIR/calib_corpus.txt, CHARS=84000 (~20k tokens), MAX_TOKENS=96, CONTROL=1,
#   EXTRA="--set k=v ..." appended to every start.
# Output (stdout, TSV): model, run, health_s, ttft_ms, wall_ms, prompt_tokens, cached_tokens, sha256[:12];
# then one PASS/FAIL line per model. Logs: $OUT/<model>/.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
IMG=${IMP_SERVER_IMG:-imp:toolchain}
MODELS_DIR=${MODELS_DIR:-/srv/models}
OUT=${OUT:-$HOME/.cache/imp-prefix-persist-e2e}
PORT=${PORT:-8098}
PROMPT_FILE=${PROMPT_FILE:-$MODELS_DIR/calib_corpus.txt}
CHARS=${CHARS:-84000}
MAX_TOKENS=${MAX_TOKENS:-96}
CONTROL=${CONTROL:-1}
PY_IMG=${PY_IMG:-python:3.13-slim}
NAME=imp-prefix-persist
MODELS=("$@")
[[ ${#MODELS[@]} -eq 0 ]] && MODELS=(Qwen3-8B-FP8 Qwen3.8-27B-NVFP4-vllm)

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1; }
trap cleanup EXIT

if ! "$HOME/.claude/skills/gpu-stats/gpu-busy-check.sh"; then
    echo "GPU busy: not starting (report and ask)" >&2
    exit 2
fi

# start_server LOGDIR TAG [extra args...]: prints seconds until /health answers 200.
start_server() {
    local dir="$1" tag="$2"
    shift 2
    cleanup
    local bin=imp-server mounts=(-v "$MODELS_DIR:/models:ro" -v "$dir/persist:/persist")
    if [[ "$IMG" == imp:toolchain ]]; then
        bin=/src/build-dev/imp-server
        mounts+=(-v "$PWD:/src:ro")
    fi
    local t0
    t0=$(date +%s.%N)
    # shellcheck disable=SC2086
    docker run -d --name "$NAME" --gpus all -u "$(id -u):$(id -g)" -e HOME=/tmp -p "$PORT:8080" "${mounts[@]}" \
        --entrypoint "$bin" "$IMG" --host 0.0.0.0 --port 8080 --model "/models/$MODEL" \
        --set runtime.deterministic=true --set server.prefix_cache=true --set kv_cache.persist_dir=/persist \
        "$@" ${EXTRA:-} >/dev/null || return 1
    for _ in $(seq 1 600); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN { printf "%.1f\n", a - b }'
            return 0
        fi
        if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
            docker logs "$NAME" > "$dir/$tag.log" 2>&1
            tail -20 "$dir/$tag.log" >&2
            return 1
        fi
        sleep 0.5
    done
    return 1
}

# stop_server LOGDIR TAG: SIGTERM (graceful: drain, teardown, persist), then the log.
stop_server() {
    docker stop -t 300 "$NAME" >/dev/null 2>&1
    docker logs "$NAME" > "$1/$2.log" 2>&1
    docker rm -f "$NAME" >/dev/null 2>&1
    grep -h "kv_cache.persist" "$1/$2.log" | sed "s/^/  [$2] /" >&2
}

# turn LOGDIR TAG HEALTH_S: one client turn, prints the TSV row, keeps the JSON.
turn() {
    docker run --rm --network host -v "$PWD/tools/analysis:/t:ro" -v "$(dirname "$PROMPT_FILE"):/p:ro" "$PY_IMG" \
        python -I /t/prefix_persist_client.py --url "http://127.0.0.1:$PORT" \
        --prompt-file "/p/$(basename "$PROMPT_FILE")" --chars "$CHARS" --max-tokens "$MAX_TOKENS" \
        > "$1/$2.json" 2> "$1/$2.client.err" || { cat "$1/$2.client.err" >&2; return 1; }
    jq -r --arg m "$MODEL" --arg r "$2" --arg h "$3" \
        '[$m, $r, $h, .ttft_ms, .wall_ms, .prompt_tokens, .cached_tokens, .sha256[0:12]] | @tsv' "$1/$2.json"
}

field() { jq -r ".$2" "$1"; }

printf 'model\trun\thealth_s\tttft_ms\twall_ms\tprompt_tokens\tcached_tokens\tsha256\n'
for MODEL in "${MODELS[@]}"; do
    dir="$OUT/$MODEL"
    mkdir -p "$dir/persist"
    rm -f "$dir/persist/"*.impkv "$dir/"*.json "$dir/"*.log
    h=$(start_server "$dir" start1) || { echo "$MODEL: start 1 failed" >&2; continue; }
    turn "$dir" cold "$h"
    turn "$dir" inproc "-"
    stop_server "$dir" start1
    ls -l "$dir/persist" >&2
    h=$(start_server "$dir" start2) || { echo "$MODEL: start 2 failed" >&2; continue; }
    turn "$dir" restart "$h"
    stop_server "$dir" start2
    verdict=PASS
    why=()
    [[ "$(field "$dir/restart.json" cached_tokens)" -gt 0 ]] || { verdict=FAIL; why+=("restart cached_tokens 0"); }
    [[ "$(field "$dir/restart.json" sha256)" == "$(field "$dir/cold.json" sha256)" ]] ||
        { verdict=FAIL; why+=("restart text differs from cold"); }
    [[ "$(field "$dir/inproc.json" sha256)" == "$(field "$dir/cold.json" sha256)" ]] ||
        why+=("note: in-process resend also differs from cold")
    if [[ "$CONTROL" == 1 ]]; then
        h=$(start_server "$dir" start3 --set gemm.moe_imma_prefill=false) || { echo "$MODEL: control start failed" >&2; }
        turn "$dir" control "$h"
        stop_server "$dir" start3
        [[ "$(field "$dir/control.json" cached_tokens)" -eq 0 ]] ||
            { verdict=FAIL; why+=("control (other config) restored KV"); }
    fi
    echo "$MODEL $verdict ${why[*]:-}"
done
