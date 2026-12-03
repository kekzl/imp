#!/usr/bin/env bash
# Roadmap row 126 acceptance: the prefix cache survives a graceful restart. Per model, deterministic greedy:
#   start1 (kv_cache.persist_dir) -> cold turn (~20k-token prompt) -> same turn again (in-process hit)
#   -> docker stop (SIGTERM: drain, Engine teardown writes the file) -> start2 -> same turn (restored hit)
#   -> CONTROL=1: start3 with a KV-changing key (gemm.moe_imma_prefill=false): the file must be ignored.
#   -> FP8 KV checkpoints only: start4 at the default kv_cache.fp8_scale (legacy): persistence must refuse.
# A checkpoint with per-layer k_scale/v_scale runs starts 1-3 at kv_cache.fp8_scale=checkpoint, the FP8 KV
# mode persistence accepts (Qwen3-8B-FP8 serves FP8 KV by default).
# PASS = start1 logged "saved", start2 logged "restored" with blocks > 0, the restart turn reports
# cached_tokens > 0 and its text sha256 equals the in-process resend's (a cached prefix may answer
# other bytes than cold); the control start logged "written for
# another config"; the refusal start logged "off (FP8 KV". TTFT and /health-ready time per start.
# Usage: tools/analysis/prefix_persist_e2e.sh [MODEL_DIR_NAME ...]
#   default models: Qwen3-8B-FP8 (dense) Qwen3.8-27B-NVFP4-vllm (GDN hybrid, snapshots persisted too)
#   IMP_SERVER_IMG=imp:toolchain (default) runs build-dev/imp-server from this tree; imp:test the image's.
#   MODELS_DIR=/srv/models, OUT=$HOME/.cache/imp-prefix-persist-e2e (NVMe, not tmpfs), PORT=8098,
#   PROMPT_FILE=$MODELS_DIR/calib_corpus.txt, CHARS=84000 (~20k tokens), MAX_TOKENS=96, CONTROL=1,
#   EXTRA="--set k=v ..." appended to every start.
# Output (stdout, TSV): model, run, health_s, ttft_ms, wall_ms, prompt_tokens, cached_tokens, sha256[:12];
# then one PASS/FAIL line per model; exit 1 when any model fails. Logs: $OUT/<model>/.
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

# turn LOGDIR TAG HEALTH_S: one client turn (model id from /v1/models), prints the TSV row, keeps the JSON.
turn() {
    rm -f "$1/$2.json"
    if ! docker run --rm --network host -v "$PWD/tools/analysis:/t:ro" -v "$(dirname "$PROMPT_FILE"):/p:ro" \
        "$PY_IMG" python -I /t/prefix_persist_client.py --url "http://127.0.0.1:$PORT" \
        --prompt-file "/p/$(basename "$PROMPT_FILE")" --chars "$CHARS" --max-tokens "$MAX_TOKENS" \
        > "$1/$2.json" 2> "$1/$2.client.err"; then
        tail -3 "$1/$2.client.err" >&2
        rm -f "$1/$2.json"
        printf '%s\t%s\t%s\trequest failed\n' "$MODEL" "$2" "$3"
        return 1
    fi
    jq -r --arg m "$MODEL" --arg r "$2" --arg h "$3" \
        '[$m, $r, $h, .ttft_ms, .wall_ms, .prompt_tokens, .cached_tokens, .sha256[0:12]] | @tsv' "$1/$2.json"
}

# field JSON KEY: the value, or "missing" when the turn failed.
field() { [[ -s "$1" ]] && jq -r ".$2" "$1" || echo missing; }
# logged LOG PATTERN: the server log has a line matching the extended regex.
logged() { grep -qE "$2" "$1" 2>/dev/null; }

rc=0
printf 'model\trun\thealth_s\tttft_ms\twall_ms\tprompt_tokens\tcached_tokens\tsha256\n'
for MODEL in "${MODELS[@]}"; do
    dir="$OUT/$MODEL"
    mkdir -p "$dir/persist"
    rm -f "$dir/persist/"*.impkv "$dir/"*.json "$dir/"*.log "$dir/"*.err
    # FP8 KV with checkpoint scales: the static-scale mode is the one persistence accepts.
    base=()
    fp8_ckpt=0
    if grep -q 'k_scale"' "$MODELS_DIR/$MODEL/model.safetensors.index.json" 2>/dev/null; then
        base=(--set kv_cache.fp8_scale=checkpoint)
        fp8_ckpt=1
    fi
    verdict=PASS
    why=()
    fail() { verdict=FAIL; why+=("$1"); }

    if h=$(start_server "$dir" start1 "${base[@]}"); then
        turn "$dir" cold "$h"
        turn "$dir" inproc "-"
        stop_server "$dir" start1
    else
        fail "start1 failed"
    fi
    logged "$dir/start1.log" 'kv_cache\.persist: saved [1-9]' || fail "start1 saved nothing"
    ls -l "$dir/persist" >&2
    if h=$(start_server "$dir" start2 "${base[@]}"); then
        turn "$dir" restart "$h"
        stop_server "$dir" start2
    else
        fail "start2 failed"
    fi
    logged "$dir/start2.log" 'kv_cache\.persist: restored [1-9]' || fail "start2 restored no block"
    cached=$(field "$dir/restart.json" cached_tokens)
    [[ "$cached" =~ ^[0-9]+$ && "$cached" -gt 0 ]] || fail "restart cached_tokens $cached"
    # The unrestarted server's answer to a cached resend is the in-process one: a cached prefix can
    # answer other bytes than a cold prefill (Qwen3-8B-FP8 KV, 2026-12-03), persisted or not.
    [[ "$(field "$dir/restart.json" sha256)" == "$(field "$dir/inproc.json" sha256)" &&
        "$(field "$dir/inproc.json" sha256)" != missing ]] || fail "restart text differs from the in-process resend"
    [[ "$(field "$dir/inproc.json" sha256)" == "$(field "$dir/cold.json" sha256)" ]] ||
        why+=("note: the cached resend differs from cold in process too")
    if [[ "$CONTROL" == 1 ]]; then
        if h=$(start_server "$dir" start3 "${base[@]}" --set gemm.moe_imma_prefill=false); then
            turn "$dir" control "$h"
            stop_server "$dir" start3
        else
            fail "control start failed"
        fi
        logged "$dir/start3.log" 'kv_cache\.persist: .* ignored, written for another config' ||
            fail "control (other config) not refused by identity"
        ctl=$(field "$dir/control.json" cached_tokens)
        [[ "$ctl" == 0 ]] || fail "control cached_tokens $ctl"
    fi
    if [[ "$fp8_ckpt" == 1 ]]; then
        if h=$(start_server "$dir" start4); then
            stop_server "$dir" start4
        else
            fail "refusal start failed"
        fi
        logged "$dir/start4.log" 'kv_cache\.persist: off \(FP8 KV' || fail "default fp8_scale not refused"
    fi
    echo "$MODEL $verdict ${why[*]:-}"
    [[ "$verdict" == PASS ]] || rc=1
done
exit "$rc"
