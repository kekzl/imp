#!/usr/bin/env bash
# MTP head A/B on one checkpoint (B-144): 10 fixed prompts x MAXTOK, imp-server in Docker, fresh server per run,
# arms alternated across rounds. Per run: MTP drafted/accepted (/metrics), decode tok/s ((completion_tokens - 1) /
# first-to-last streamed token), VRAM own peak, md5 of every reply (reasoning + content); per prompt in per_prompt.csv.
# Arms: sib = embedded head completed by find_sibling_mtp_head, vllm = speculative.mtp_head from VLLM_DIR, k0 = off,
# auto = server defaults (mtp_k auto; pair with DET=false MAX_BATCH=0, auto turns MTP off under deterministic).
# Usage: IMP_IMAGE=imp:test bash tools/analysis/mtp_head_ab.sh  [ROUNDS=3] [ARMS="sib vllm k0"] [MTP_K=2] [MAXTOK=300]
set -uo pipefail
IMG=${IMP_IMAGE:-imp:test}
MODELS_DIR=${MODELS_DIR:-/srv/models}
MODEL=${MTP_MODEL:-/models/Qwen3.8-27B-NVFP4-QAD}
VLLM_DIR=${VLLM_DIR:-Qwen3.8-27B-NVFP4-vllm}
ROUNDS=${ROUNDS:-3}
ARMS=${ARMS:-"sib vllm k0"}
MTP_K=${MTP_K:-2}
# 8 as in the B-144 report; 0 = auto (the deterministic auto batch 29 -> 15 leaves the head no upload reserve).
DET=${DET:-true}
MAX_BATCH=${MAX_BATCH:-8}
MAXTOK=${MAXTOK:-300}
PORT=${PORT:-8099}
NAME=${NAME:-mtp_head_ab}
OUTDIR=${OUTDIR:-/tmp/mtp_head_ab}
mkdir -p "$OUTDIR"

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1; }
trap cleanup EXIT

# Shard of VLLM_DIR that holds mtp.fc.weight, as the container sees it.
vllm_head() {
    local s
    s=$(jq -r '.weight_map["mtp.fc.weight"] // empty' "$MODELS_DIR/$VLLM_DIR/model.safetensors.index.json")
    [ -n "$s" ] && echo "/models/$VLLM_DIR/$s"
}

arm_flags() {
    case "$1" in
    sib) echo "--set speculative.mtp_k=$MTP_K" ;;
    vllm) echo "--set speculative.mtp_k=$MTP_K --set speculative.mtp_head=$(vllm_head)" ;;
    k0) echo "--set speculative.mtp_k=0" ;;
    auto) echo "" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
    esac
}

start_arm() { # arm round
    local flags
    flags=$(arm_flags "$1") || return 1
    docker rm -f "$NAME" >/dev/null 2>&1
    # shellcheck disable=SC2086
    docker run -d --name "$NAME" --gpus all -p "127.0.0.1:$PORT:8080" -v "$MODELS_DIR:/models:ro" "$IMG" \
        imp-server --host 0.0.0.0 --port 8080 --model "$MODEL" \
        $([ "$MAX_BATCH" -gt 0 ] && echo --max-batch "$MAX_BATCH") --set runtime.deterministic="$DET" \
        --set speculative.ngram=false $flags ${EXTRA:-} >/dev/null || return 1
    for _ in $(seq 1 300); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        docker ps --format '{{.Names}}' | grep -qx "$NAME" || {
            echo "# DIED $1 r$2" >&2
            docker logs "$NAME" 2>&1 | tail -20 >&2
            return 1
        }
        sleep 2
    done
    echo "# TIMEOUT $1 r$2" >&2
    return 1
}

metric() { # name -> value
    awk -v k="$1" '$1==k{print $2}' <<<"$(curl -s "http://127.0.0.1:$PORT/metrics")"
}

PROMPTS=(
    "Hi! What are three good ways to spend a rainy Sunday afternoon at home?"
    "Write a Python function that merges overlapping intervals in a list of [start, end] pairs, with a short docstring."
    "A train leaves at 09:40 and travels 248 km at 62 km/h. At what time does it arrive? Show the steps."
    "Return only JSON: an object with keys name, email, tags (array of strings) for a user Jane Doe, jane@example.com, tags admin and beta."
    "Erklaere in einfachen Worten, wie eine Waermepumpe funktioniert und wann sie sich lohnt."
    "Think step by step: is 391 a prime number? Check every candidate divisor and explain how you decided when to stop."
    "Write a C++ function that reverses a singly linked list in place, then explain its time and space complexity."
    "Summarize the causes of the French Revolution in five bullet points."
    "Call the tool get_weather for Berlin in celsius. Reply only with a JSON object {\"name\": ..., \"arguments\": {...}}."
    "Compare quicksort and mergesort: worst case, average case, memory use, stability, and when you would pick each."
)

ask() { # idx outfile -> "tokens decode_ms"
    local body raw
    body=$(jq -nc --arg m "$(basename "$MODEL")" --arg p "${PROMPTS[$1]}" --argjson n "$MAXTOK" \
        '{model:$m,messages:[{role:"user",content:$p}],max_tokens:$n,temperature:0,stream:true,
          stream_options:{include_usage:true}}')
    raw="$2.sse"
    curl -sN "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
        while IFS= read -r line; do printf '%s\t%s\n' "$EPOCHREALTIME" "$line"; done >"$raw"
    # Text: reasoning + content deltas; token chunks: lines with a non-empty delta.
    awk -F'\t' '$2 ~ /^data: \{/{sub(/^data: /,"",$2); print $2}' "$raw" |
        jq -rj '.choices[0].delta? // {} | (.reasoning_content // "") + (.content // "")' >"$2"
    local t0 t1 n
    t0=$(awk -F'\t' '$2 ~ /"(content|reasoning_content)":"[^"]/{print $1; exit}' "$raw")
    t1=$(awk -F'\t' '$2 ~ /"(content|reasoning_content)":"[^"]/{t=$1} END{print t}' "$raw")
    n=$(awk -F'\t' '$2 ~ /"completion_tokens"/{sub(/^data: /,"",$2); print $2}' "$raw" | jq -r '.usage.completion_tokens' | tail -1)
    [ -z "$t0" ] || [ -z "$n" ] && { echo "0 0"; return; }
    echo "$n $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b-a)*1000}')"
}

echo "arm,round,tokens,decode_ms,decode_tok_s,drafted,accepted,accept_pct,vram_own_peak_mib,texts_md5,head"
for r in $(seq 1 "$ROUNDS"); do
    ORDER="$ARMS"
    [ $((r % 2)) -eq 0 ] && ORDER=$(tr ' ' '\n' <<<"$ARMS" | tac | tr '\n' ' ')
    for arm in $ORDER; do
        start_arm "$arm" "$r" || continue
        logf="$OUTDIR/${arm}_r${r}.log"
        tok=0; ms=0; d0=0; a0=0
        # per_prompt.csv: arm,round,prompt,tokens,decode_ms,mtp_drafted,mtp_accepted
        for i in "${!PROMPTS[@]}"; do
            read -r t m <<<"$(ask "$i" "$OUTDIR/${arm}_r${r}_p${i}.txt")"
            tok=$((tok + t)); ms=$(awk -v a="$ms" -v b="$m" 'BEGIN{print a+b}')
            d1=$(metric imp_spec_mtp_drafted_total); a1=$(metric imp_spec_mtp_accepted_total)
            echo "$arm,$r,$i,$t,$m,$((${d1:-0} - d0)),$((${a1:-0} - a0))" >>"$OUTDIR/per_prompt.csv"
            d0=${d1:-0}; a0=${a1:-0}
        done
        d=$(metric imp_spec_mtp_drafted_total); a=$(metric imp_spec_mtp_accepted_total)
        v=$(metric imp_vram_own_peak_bytes)
        docker logs "$NAME" >"$logf" 2>&1
        head=$(grep -oE "MTP head (completed from|attached from|loaded:) [^ ]+" "$logf" | tail -1 | awk '{print $NF}')
        md5=$(cat "$OUTDIR/${arm}_r${r}"_p*.txt | md5sum | cut -c1-12)
        awk -v arm="$arm" -v r="$r" -v tok="$tok" -v ms="$ms" -v n="${#PROMPTS[@]}" -v d="${d:-0}" -v a="${a:-0}" \
            -v v="${v:-0}" -v md5="$md5" -v head="${head:-none}" 'BEGIN{
            printf "%s,%s,%d,%.1f,%.2f,%d,%d,%.1f,%.0f,%s,%s\n", arm, r, tok, ms,
                (ms > 0 ? (tok - n) / (ms / 1000) : 0), d, a, (d > 0 ? 100 * a / d : 0), v / 1048576, md5, head}'
        docker rm -f "$NAME" >/dev/null 2>&1
    done
done
