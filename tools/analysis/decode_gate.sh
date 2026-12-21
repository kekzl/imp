#!/usr/bin/env bash
# Decode-quality gate for a decode-only numerics change (ROADMAP B-137 / B-141 "G3" method), plus the
# task check and the decode-speed A/B the gate row reports. Arms differ only by --set flags.
#   quality: the REF arm greedily generates GEN tokens for each prompt of decode_gate_prompts.txt,
#            then forces that text through the per-step decode route and dumps every row's logits
#            (diagnostics.decode_logits_dump); every arm (REF again = control) is forced through the
#            same ids and compared row by row (diagnostics.decode_logits_ref): KL(ref || arm) mean,
#            p99, max, argmax agreement. runtime.deterministic=true, runtime.cuda_graphs=never.
#            Control: REF's argmax equals the forced token on 100 % of rows, REF vs REF KL 0.
#   tasks:   decode_gate_client.py tasks per arm (30 arithmetic, 20 named tool_choice calls), fresh server.
#   speed:   decode_gate_client.py speed, TRIALS alternating rounds over REF + arms, fresh server each,
#            plus nvidia-smi memory.used after start and the sidecar line of the server log.
# Gate (owner, 2026-11-27): KL mean < 0.01 nats, top-1 >= 99 %, tasks within 1 of REF.
# Usage: [MODE="quality tasks speed"] [MODEL=/models/Gemma-4-26B-A4B-it-NVFP4] [IMP_IMG=imp:test]
#        [REF_SETS=""] [ARMS='qo=--set gemm.fp8_attn_proj=qo;on=--set gemm.fp8_attn_proj=on']
#        [WORK=~/.cache/imp-decode-gate] [GEN=256] [TRIALS=3] [KEEP=0] tools/analysis/decode_gate.sh
# GATE_DET replaces the deterministic base flags of every arm. MTP gate (production numerics, server expert
# placement): GATE_DET="--max-seq-len 1048576 --set speculative.ngram=false" (the flag: imp-cli sets 4096 itself
# and that wins over runtime.max_seq_len), REF_SETS mtp_k=0,
# an arm with --set diagnostics.decode_logits_verify=true: its forced rows run the MTP verify.
# With GATE_DET the reference runs one process per sequence: graphs on, plain decode keeps the largest split
# plan the process has captured (#948), so in one process it scores 96.16 % top-1 against itself (2026-12-21).
# The caller holds the GPU lock; the ref dump is 1 MiB per row at a 262144 vocab (5.3 GB for 20 x 255).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_HOST="${MODELS_HOST:-$HOME/models}"
MODEL="${MODEL:-/models/Gemma-4-26B-A4B-it-NVFP4}"
IMG="${IMP_IMG:-imp:test}"
MODE="${MODE:-quality tasks speed}"
REF_SETS="${REF_SETS:-}"
ARMS="${ARMS:-qo=--set gemm.fp8_attn_proj=qo;on=--set gemm.fp8_attn_proj=on}"
WORK="${WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/imp-decode-gate/$(basename "$MODEL")}"
GEN="${GEN:-256}"
TRIALS="${TRIALS:-3}"
PORT="${PORT:-18137}"
CNAME="imp-decode-gate-$$"
DET="${GATE_DET-"--set runtime.deterministic=true --set runtime.cuda_graphs=never --set speculative.ngram=false"}"
mkdir -p "$WORK" && chmod 777 "$WORK"
LOG="$WORK/gate.log"
echo "== decode_gate $(date -Is) model=$MODEL img=$IMG mode=$MODE ref='$REF_SETS' arms='$ARMS'" | tee -a "$LOG"

arms() {  # name|sets per line: REF first
    echo "ref|$REF_SETS"
    (IFS=';'; for a in $ARMS; do echo "${a%%=*}|${a#*=}"; done)
}

cli() {  # cli <log> <args...>: imp-cli in the image, prompts and WORK mounted
    local out="$1"; shift
    # shellcheck disable=SC2068
    docker run --rm --gpus all -v "$MODELS_HOST:/models:ro" -v "$WORK:/work" \
        -v "$HERE/decode_gate_prompts.txt:/prompts.txt:ro" "$IMG" imp-cli --model "$MODEL" $@ > "$out" 2>&1
}

ref_dump() {  # work/ref.bin: records of [vocab, forced][logits] per row, so per-process dumps concatenate
    if [ -z "${GATE_DET:-}" ]; then
        # shellcheck disable=SC2086
        cli "$WORK/ref.log" --teacher-force /work/forced.txt $DET $REF_SETS \
            --set diagnostics.decode_logits_dump=/work/ref.bin
        return
    fi
    local line
    : > "$WORK/ref.bin"
    while IFS= read -r line <&3; do
        echo "$line" > "$WORK/one.txt"
        # shellcheck disable=SC2086
        cli "$WORK/ref.log" --teacher-force /work/one.txt $DET $REF_SETS \
            --set diagnostics.decode_logits_dump=/work/one.bin || return 1
        cat "$WORK/one.bin" >> "$WORK/ref.bin" || return 1
    done 3< "$WORK/forced.txt"
    rm -f "$WORK/one.txt" "$WORK/one.bin"
}

quality() {
    # shellcheck disable=SC2086
    cli "$WORK/gen.log" --teacher-force /prompts.txt --max-tokens "$GEN" $DET $REF_SETS || {
        echo "generation failed: $WORK/gen.log" | tee -a "$LOG"; return 1; }
    grep '^ids ' "$WORK/gen.log" > "$WORK/forced.txt"
    echo "reference: $(wc -l < "$WORK/forced.txt") sequences x $GEN tokens" | tee -a "$LOG"
    # shellcheck disable=SC2086
    ref_dump || { echo "ref dump failed" | tee -a "$LOG"; return 1; }
    echo "ref dump: $(grep 'decode gate:' "$WORK/ref.log" | tail -1 | sed 's/.*decode gate: //')" | tee -a "$LOG"
    echo "ref ppl:  $(grep '^teacher-force:' "$WORK/ref.log")" | tee -a "$LOG"
    while IFS='|' read -r name sets; do
        # shellcheck disable=SC2086
        cli "$WORK/q_$name.log" --teacher-force /work/forced.txt $DET $sets \
            --set diagnostics.decode_logits_ref=/work/ref.bin || echo "arm $name failed" | tee -a "$LOG"
        echo "quality $name: $(grep 'decode gate:' "$WORK/q_$name.log" | tail -1 | sed 's/.*decode gate: //')" |
            tee -a "$LOG"
        echo "ppl $name: $(grep '^teacher-force:' "$WORK/q_$name.log")" | tee -a "$LOG"
        grep -h "fp8 decode sidecar" "$WORK/q_$name.log" | tail -1 | tee -a "$LOG"
        grep -ho "verify_steps=.*tok/verify" "$WORK/q_$name.log" | tail -1 | sed "s/^/spec $name: /" | tee -a "$LOG"
    done < <(arms)
    [ "${KEEP:-0}" = 1 ] || docker run --rm -v "$WORK:/work" --entrypoint /bin/sh "$IMG" -c "rm -f /work/ref.bin"
}

server_up() {  # server_up <sets>
    docker rm -f "$CNAME" >/dev/null 2>&1
    # shellcheck disable=SC2086
    docker run -d --name "$CNAME" --gpus all -v "$MODELS_HOST:/models:ro" -p "127.0.0.1:$PORT:$PORT" "$IMG" \
        imp-server --model "$MODEL" --port "$PORT" --host 0.0.0.0 $1 >/dev/null
    for _ in $(seq 1 300); do
        sleep 2
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        [ -n "$(docker ps -q -f name="$CNAME")" ] || break
    done
    echo "server failed:" | tee -a "$LOG"; docker logs "$CNAME" 2>&1 | tail -20 | tee -a "$LOG"
    return 1
}

server_down() {  # server_down <name>: sidecar / KV lines into the log, then remove
    docker logs "$CNAME" 2>&1 | grep -E "fp8 decode sidecar|KV: live pass|max_seq_len" | tail -3 |
        sed "s/^/  $1: /" | tee -a "$LOG"
    docker rm -f "$CNAME" >/dev/null 2>&1
}

client() {  # client <mode> <tag>
    docker run --rm --network host -e GEN -v "$HERE:/t:ro" python:3.13-slim \
        python3 /t/decode_gate_client.py "$1" "$PORT" "$2" 2>&1 | tee -a "$LOG"
}

tasks() {
    while IFS='|' read -r name sets; do
        server_up "$sets" || continue
        client tasks "$name"
        server_down "$name"
    done < <(arms)
}

speed() {
    for t in $(seq 1 "$TRIALS"); do
        while IFS='|' read -r name sets; do
            server_up "$sets" || continue
            echo "vram $name trial $t: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) MiB used after start" |
                tee -a "$LOG"
            GEN=300 client speed "$name.t$t" | grep "speed mean"
            server_down "$name"
        done < <(arms)
    done
}

trap 'docker rm -f "$CNAME" >/dev/null 2>&1' EXIT
for m in $MODE; do "$m"; done
echo "== summary ($LOG)"
grep -E "^(quality|ppl|ref|reference)|tasks math|speed mean|^vram" "$LOG" | tail -60
