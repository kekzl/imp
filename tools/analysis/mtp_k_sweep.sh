#!/bin/bash
# MTP k-sweep: throughput, acceptance and cost-per-verify against chain length.
# Controls, each earned by a past false result: speculative.ngram=false (MTP is the ONLY
# drafter), speculative.mtp_econ_min_emit=0 (else the guard unbinds after 8 verifies),
# server.prefix_cache=false (a hit fakes throughput), --think-budget 0 (default 0.5 disables
# speculation in a think block on this reasoning model), fresh process per arm, arms ALTERNATED
# across rounds, tokens from usage.completion_tokens, verifies from /metrics.
# Prints CSV: k,round,tokens,ms,tok_s,drafted,accepted,verifies. Results: docs/ROADMAP.md.
# Usage: bash tools/analysis/mtp_k_sweep.sh [KS="0 1"] [ROUNDS=1] [MTP_MODEL=...] [PROMPT_FILE=...] [EXTRA="--set ..."].
set -uo pipefail
IMG=${IMP_IMAGE:-imp:test}
MODEL=${MTP_MODEL:-/models/Qwen3.8-27B-NVFP4}
PORT=8099
ROUNDS=${ROUNDS:-2}
KS=${KS:-"0 1 2 3"}

cleanup(){ docker rm -f mtpsweep >/dev/null 2>&1; }
trap cleanup EXIT

start_arm(){ # k
  docker rm -f mtpsweep >/dev/null 2>&1
  docker run -d --name mtpsweep --gpus all -p $PORT:8080 \
    -v "${MODELS_DIR:-$HOME/models}":/models "$IMG" \
    imp-server --host 0.0.0.0 --port 8080 --model "$MODEL" --think-budget 0 \
      --set speculative.ngram=false \
      --set speculative.mtp_k=$1 \
      --set speculative.mtp_econ_min_emit=0 \
      --set server.prefix_cache=false ${EXTRA:-} >/dev/null
  for _ in $(seq 1 200); do
    curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1 && return 0  # a PLE model warms 7-22 s past /health (B-185)
    docker ps --format '{{.Names}}' | grep -q '^mtpsweep$' || { echo "DIED k=$1"; docker logs mtpsweep 2>&1|tail -20; return 1; }
    sleep 3
  done; echo "TIMEOUT k=$1"; return 1
}

# Refuse to measure on a card someone else is on — the load says so since #1476.
# Herestring: grep -q closes the pipe at the first match, docker logs dies of
# EPIPE, and pipefail turns a MATCH into a non-zero pipeline, i.e. "not poisoned".
poisoned(){ grep -q "Weight upload consumed" <<< "$(docker logs mtpsweep 2>&1)"; }

metrics(){ curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^imp_spec_(drafted|accepted|verify_steps)_total/{print $1"="$2}' | tr '\n' ' '; }

# Python in python:3.13-slim, never host python3; the ~0.7 s container start stays outside t0..t1.
py(){ docker run --rm python:3.13-slim python3 "$@"; }

ask(){ # prompt -> "tokens elapsed_ms"
  local p="$1" t0 t1 j
  j=$(py -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$p")
  t0=$(date +%s%N)
  local r
  r=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$(basename $MODEL)\",\"messages\":[{\"role\":\"user\",\"content\":$j}],\"max_tokens\":700,\"temperature\":0,\"top_k\":1,\"stream\":false}")
  t1=$(date +%s%N)
  py -c "
import json,sys
try:
  d=json.loads(sys.argv[1]); print(d['usage']['completion_tokens'], int(($t1-$t0)/1000000))
  import hashlib; print('# answer md5', hashlib.md5(d['choices'][0]['message']['content'].encode()).hexdigest(), file=sys.stderr)
except Exception as e: print(0,0)
" "$r"
}

PROMPTS=(
 "Explain how a paged KV cache works in an LLM inference engine, and why block size matters."
 "Write a Python function that merges overlapping intervals, then explain its complexity."
 "List the trade-offs between speculative decoding and larger batch sizes on a memory-bound GPU."
)
[ -n "${PROMPT_FILE:-}" ] && mapfile -t PROMPTS < "$PROMPT_FILE"  # one prompt per line

echo "k,round,tokens,ms,tok_s,drafted,accepted,verifies"
for r in $(seq 1 $ROUNDS); do
  # alternate direction each round so an ordering effect cannot masquerade as a trend
  ORDER="$KS"; [ $((r % 2)) -eq 0 ] && ORDER=$(echo $KS | tr ' ' '\n' | tac | tr '\n' ' ')
  for k in $ORDER; do
    start_arm "$k" || continue
    if poisoned; then echo "# k=$k round=$r POISONED CARD — skipping" >&2; continue; fi
    # Host-expert models: the expert cache size follows free VRAM at start (765 vs 768 slots = 23202 PCIe
    # misses per run on Qwen4-35B-A3B + MTP); stderr names it per arm.
    grep -o "served from the expert cache ([0-9]* slots/layer" <<< "$(docker logs mtpsweep 2>&1)" | sed "s/^/# k=$k round=$r /" >&2
    tot_tok=0; tot_ms=0
    for p in "${PROMPTS[@]}"; do
      read -r tk ms <<< "$(ask "$p")"
      tot_tok=$((tot_tok+tk)); tot_ms=$((tot_ms+ms))
    done
    m=$(metrics)
    d=$(echo "$m" | grep -oP 'drafted_total=\K[0-9.e+]+' || echo 0)
    a=$(echo "$m" | grep -oP 'accepted_total=\K[0-9.e+]+' || echo 0)
    v=$(echo "$m" | grep -oP 'verify_steps_total=\K[0-9.e+]+' || echo 0)
    ts=$(py -c "print(f'{$tot_tok/($tot_ms/1000):.2f}' if $tot_ms>0 else '0')")
    echo "$k,$r,$tot_tok,$tot_ms,$ts,$d,$a,$v"
  done
done
