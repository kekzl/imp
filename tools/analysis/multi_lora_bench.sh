#!/usr/bin/env bash
# Roadmap row 129 acceptance: two LoRA adapters at 8 streams each within 10 % of one adapter at 16 streams,
# and greedy byte identity of every stream against the same request alone.
#
# Arms, alternated TRIALS times, fresh server per arm, same 16 prompts, GEN tokens each (ignore_eos):
#   single  server.lora_batch_adapters=1 (today's engine-global adapter), 16 streams on a1
#   mixed1  server.lora_batch_adapters=4, 16 streams on a1 (cost of the mixed path itself)
#   mixed2  server.lora_batch_adapters=4, 8 streams on a1 + 8 on a2 (the row-129 batch)
# Verdict: median tok/s mixed2 >= 0.90 x median single. Identity: after each wave every stream runs alone
# on the same server; `single` is the control (batch-vs-alone drift the engine already has).
#
# No local LLM adapter exists under /srv/models (checked 2026-12-03), so the script writes two random-init
# PEFT adapters of the base model's shape (tools/analysis/make_random_lora.py, rank RANK, seeds 1 / 2)
# into ADAPTERS unless they exist.
#
# Usage: IMAGE=imp:test-... MODEL=Qwen3-8B-NVFP4-cortecs tools/analysis/multi_lora_bench.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR=${MODELS_DIR:-/srv/models}
MODEL=${MODEL:-Qwen3-8B-NVFP4-cortecs}
IMAGE=${IMAGE:-$(bash "$HERE/../../scripts/image_tag.sh")}
ADAPTERS=${ADAPTERS:-${TMPDIR:-/tmp}/r129_adapters/$MODEL}
RANK=${RANK:-16}
GEN=${GEN:-256}
TRIALS=${TRIALS:-3}
PORT=${PORT:-8091}
PYIMG=${PYIMG:-python:3.13-slim}
OUT=${OUT:-${TMPDIR:-/tmp}/r129_bench}
mkdir -p "$OUT" "$ADAPTERS"
LOG="$OUT/bench.log"
: > "$LOG"

for a in 1 2; do
    if [ ! -f "$ADAPTERS/a$a/adapter_model.safetensors" ]; then
        docker run --rm -u "$(id -u):$(id -g)" -v "$MODELS_DIR/$MODEL":/m:ro -v "$HERE":/t:ro \
            -v "$ADAPTERS":/out "$PYIMG" python3 -I /t/make_random_lora.py --config /m/config.json \
            --out "/out/a$a" --rank "$RANK" --seed "$a" | tee -a "$LOG" || exit 4
    fi
done

start_server() {  # $1 = arm name, $2 = lora_batch_adapters
    docker rm -f imp-r129 >/dev/null 2>&1
    docker run -d --name imp-r129 --gpus all -v "$MODELS_DIR":/models:ro -v "$ADAPTERS":/adapters:ro \
        -p "$PORT:$PORT" "$IMAGE" imp-server --model "/models/$MODEL" --port "$PORT" --host 0.0.0.0 \
        --lora a1=/adapters/a1 --lora a2=/adapters/a2 --max-concurrent 32 --think-budget 0 \
        --set "server.lora_batch_adapters=$2" --set runtime.max_batch_size=16 --set runtime.deterministic=true \
        --set server.prefix_cache=false --set speculative.ngram=false --set speculative.mtp_k=0 >/dev/null
    for _ in $(seq 1 240); do
        sleep 2
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        if [ -z "$(docker ps -q -f name=imp-r129)" ]; then
            echo "server died ($1):" | tee -a "$LOG"
            docker logs imp-r129 2>&1 | tail -20 | tee -a "$LOG"
            return 1
        fi
    done
    echo "server never became healthy ($1)" | tee -a "$LOG"
    return 1
}

run_arm() {  # $1 = arm, $2 = lora_batch_adapters, $3 = adapter list, $4 = trial
    if [ -x "$HOME/.claude/skills/gpu-stats/gpu-busy-check.sh" ]; then
        "$HOME/.claude/skills/gpu-stats/gpu-busy-check.sh" >/dev/null || {
            echo "GPU BUSY before $1 - aborting" | tee -a "$LOG"; exit 2; }
    fi
    start_server "$1" "$2" || exit 3
    echo "== arm $1 trial $4 ==" | tee -a "$LOG"
    docker run --rm --network host -e GEN="$GEN" -v "$HERE":/t:ro -v "$OUT":/o "$PYIMG" \
        python3 -I /t/multi_lora_client.py "$PORT" "$3" "/o/$1_$4.json" --alone 2>&1 | sed "s/^/$1 /" | tee -a "$LOG"
    docker logs imp-r129 2>&1 | grep -E "LoRA batch|LoRA: loaded|CUDA error|falling back|NaN" | tail -6 | tee -a "$LOG"
    docker rm -f imp-r129 >/dev/null 2>&1
    sleep 3
}

A1=$(printf 'a1,%.0s' $(seq 1 16)); A1=${A1%,}
MIX=$(printf 'a1,a2,%.0s' $(seq 1 8)); MIX=${MIX%,}
for t in $(seq 1 "$TRIALS"); do
    run_arm single 1 "$A1" "$t"
    run_arm mixed1 4 "$A1" "$t"
    run_arm mixed2 4 "$MIX" "$t"
done

median() { sort -g | awk '{a[NR]=$1} END {if (NR == 0) print "nan"; else print (NR % 2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}'; }
echo "=== summary ($TRIALS trials, $GEN tokens x 16 streams, $MODEL, $IMAGE) ===" | tee -a "$LOG"
for arm in single mixed1 mixed2; do
    m=$(grep "^$arm WAVE" "$LOG" | sed 's/.*tok_s=\([0-9.]*\).*/\1/' | median)
    ident=$(grep "^$arm IDENTITY" "$LOG" | sed 's/.*identical=\([0-9]*\) of \([0-9]*\).*/\1\/\2/' | tr '\n' ' ')
    echo "$arm median_tok_s=$m identity_per_trial=$ident" | tee -a "$LOG"
done
s=$(grep "^single median" "$LOG" | sed 's/.*median_tok_s=\([0-9.]*\).*/\1/')
x=$(grep "^mixed2 median" "$LOG" | sed 's/.*median_tok_s=\([0-9.]*\).*/\1/')
awk -v s="$s" -v x="$x" 'BEGIN { r = x / s; printf "ACCEPT %s: mixed2/single = %.3f (>= 0.900)\n", (r >= 0.9 ? "PASS" : "FAIL"), r }' \
    | tee -a "$LOG"
