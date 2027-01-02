#!/usr/bin/env bash
# qwen4_mtp_equal_gate.sh <imp-server> <Qwen4-35B-A3B dir> [port]: speculative.mtp_k=2 (opt-in) must answer the
# 20 decode_gate prompts (one process, 256 greedy tokens, thinking off) byte for byte like the flag-free server,
# whose auto stays off. #3662-#3665 shipped verify rows that differed from the step (#3672).
# Contexts stay under 1024: past it plain grows its split plan and changes its own later answers.
# The default server then takes qwen4_answer_gate.sh (one start to /ready is 29-56 s), after the 20 answers.
# Prints one line per check; exit 1 = a check failed, 2 = no server.
set -uo pipefail
SRV="$1" MODEL="$2" PORT="${3:-18182}"
command -v curl >/dev/null && command -v jq >/dev/null || { echo "FAIL curl or jq missing"; exit 2; }
URL="http://127.0.0.1:$PORT"
LOG=$(mktemp)
PID=""
stop() { [ -n "$PID" ] && { kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; }; PID=""; }
trap 'stop; rm -f "$LOG" "$LOG.mtp"' EXIT
start() {  # extra server args...
    stop
    "$SRV" --model "$MODEL" --host 127.0.0.1 --port "$PORT" "$@" >"$LOG" 2>&1 &
    PID=$!
    for _ in $(seq 1 600); do  # /ready waits for the PLE copy and the graph prewarm
        curl -sf -m 2 "$URL/ready" >/dev/null 2>&1 && return 0
        kill -0 "$PID" 2>/dev/null || { tail -5 "$LOG" >&2; return 1; }
        sleep 1
    done
    return 1
}
mapfile -t P < <(sed -n "s/^chat //p" "$(dirname "$0")/../tools/analysis/decode_gate_prompts.txt")
[ "${#P[@]}" = 20 ] || { echo "FAIL ${#P[@]} prompts read, want 20"; exit 2; }
answers() {  # -> one md5 per prompt
    local m p
    m=$(curl -sf "$URL/v1/models" | jq -r '.data[0].id') || return 1
    for p in "${P[@]}"; do
        jq -n --arg m "$m" --arg c "$p" '{model:$m,messages:[{role:"user",content:$c}],max_tokens:256,
            temperature:0,ignore_eos:true,chat_template_kwargs:{enable_thinking:false}}' |
            curl -s -m 300 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d @- |
            jq -r '.choices[0].message.content // "ERROR"' | md5sum | cut -c1-8
    done
}

FAILS=0
ok()  { echo "ok   $*"; }
bad() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
start --set speculative.mtp_k=2 || { echo "FAIL MTP server did not start"; exit 2; }
mtp=$(answers | tr '\n' ' ')
drafted=$(curl -sf "$URL/metrics" | awk '/^imp_spec_drafted_total/ {s += $2} END {print s + 0}')
accepted=$(curl -sf "$URL/metrics" | awk '/^imp_spec_accepted_total/ {s += $2} END {print s + 0}')
# Exact verify hides a broken head: with wrong head weights the answers stay equal and 1 % is accepted (healthy 62.7 %).
if awk -v a="$accepted" -v d="$drafted" 'BEGIN {exit !(d > 0 && a >= 0.4 * d)}'; then ok "MTP accepted $accepted of $drafted drafted tokens"; else bad "MTP accepted $accepted of $drafted drafted tokens, want 40 %"; fi
cp "$LOG" "$LOG.mtp"
start || { echo "FAIL default server did not start"; exit 2; }
auto=$(grep -o "speculative.mtp_k: auto -> [^ ]*" "$LOG" | head -1)
if [ "$auto" = "speculative.mtp_k: auto -> off" ]; then ok "default server: $auto"; else bad "default server: '${auto:-no auto line}', want auto -> off"; fi
plain=$(answers | tr '\n' ' ')
if QWEN4_GATE_URL="$URL" bash "$(dirname "$0")/qwen4_answer_gate.sh" "$SRV" "$MODEL"; then ok "qwen4_answer_gate.sh"; else bad "qwen4_answer_gate.sh (lines above)"; fi
stop
read -ra a <<<"$mtp"; read -ra b <<<"$plain"
same=0
for i in "${!P[@]}"; do
    if [ -n "${a[i]:-}" ] && [ "${a[i]}" = "${b[i]:-}" ]; then same=$((same + 1)); else echo "     prompt $i: MTP ${a[i]:-none}, plain ${b[i]:-none}"; fi
done
# 1 of 43 runs differed (2026-12-23) and nothing was kept: what each server decided at load.
if [ "$same" != 20 ]; then
    for l in "$LOG.mtp" "$LOG"; do
        echo "     --- $([ "$l" = "$LOG" ] && echo plain || echo MTP) server"
        grep -aE 'slots commit|not committed|graphs captured|gemm-algo|before weight upload|Warm cache:|LRU cache: ' "$l" | cut -c1-200
    done
fi
uniq=$(tr " " "\n" <<<"$plain" | grep . | sort -u | wc -l)  # equal error replies would compare equal
if [ "$same" = 20 ] && [ "$uniq" = 20 ]; then ok "mtp_k=2 == default: 20 of 20 md5"; else bad "mtp_k=2 == default: $same of 20 md5, $uniq distinct plain answers"; fi
echo "$FAILS failure(s)"
[ "$FAILS" = 0 ]
