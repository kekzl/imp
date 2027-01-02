#!/usr/bin/env bash
# qwen4_answer_gate.sh <imp-server> <Qwen4-35B-A3B dir> [port]: answers of the main LLM through the server,
# thinking on by default, as 1 request and as 4 concurrent ones (decode pipeline): the weather tool call
# equals vLLM's, 17 * 23 answers 391. #3601 turned the call into "<function_calls>" text for 9 days; a
# stale pipeline token feed turns it into "I'll I'll'll call call call". Path parity: Qwen4PipelineParity.
# QWEN4_GATE_URL=<url>: ask that running server (qwen4_mtp_equal_gate.sh passes its default one), start none.
# Prints one line per check; exit 1 = a check failed, 2 = no server.
set -uo pipefail
SRV="$1" MODEL="$2" PORT="${3:-18181}"
command -v curl >/dev/null && command -v jq >/dev/null || { echo "FAIL curl or jq missing"; exit 2; }
URL="${QWEN4_GATE_URL:-http://127.0.0.1:$PORT}"
PID=""
if [ -z "${QWEN4_GATE_URL:-}" ]; then
    LOG=$(mktemp)
    "$SRV" --model "$MODEL" --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
    PID=$!
    trap 'kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; rm -f "$LOG"' EXIT
fi
# /ready stays 503 "warming" until the PLE device copy and graph prewarm finish: before that no row pipelines.
for _ in $(seq 1 600); do
    curl -sf -m 2 "$URL/ready" >/dev/null 2>&1 && break
    [ -z "$PID" ] || kill -0 "$PID" 2>/dev/null || { tail -5 "$LOG" >&2; exit 2; }
    sleep 1
done
curl -sf -m 2 "$URL/ready" >/dev/null 2>&1 || { echo "FAIL server not ready after 600 s"; exit 2; }
M=$(curl -sf "$URL/v1/models" | jq -r '.data[0].id') || exit 2

TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city",
  "parameters":{"type":"object","properties":{"city":{"type":"string"},
  "unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}},
 {"type":"function","function":{"name":"web_search","description":"Search the web",
  "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]'
TOOL_REQ="{\"messages\":[{\"role\":\"user\",\"content\":\"What's the weather in Hamburg right now, in celsius?\"}],\"tools\":$TOOLS,\"max_tokens\":384}"
MATH_REQ='{"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number and one sentence."}],"max_tokens":384}'
WANT_CALL='{"name":"get_weather","args":{"city":"Hamburg","unit":"celsius"}}'

ask() {  # request json -> {call, content}
    local body reply
    body=$(jq -c --arg m "$M" '. + {model:$m,temperature:0}' <<<"$1")
    reply=$(curl -s -m 300 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")
    # jq prints nothing for an empty body: a dead server would leave no wrong answer to find.
    jq -e . >/dev/null 2>&1 <<<"$reply" || reply='{}'
    jq -c '.choices[0].message // {} | {call: ((.tool_calls // [])[0].function // {} |
               {name, args: (.arguments // "null" | fromjson? // "unparsed")}), content: (.content // "")}' <<<"$reply"
}
asks() {  # request json, count -> one reply per line, all sent at once
    local d i pids=()
    d=$(mktemp -d)
    for i in $(seq 1 "$2"); do
        ask "$1" >"$d/$i" &
        pids+=($!)
    done
    wait "${pids[@]}"
    cat "$d"/*
    rm -rf "$d"
}

FAILS=0
ok()  { echo "ok   $*"; }
bad() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
ask "$MATH_REQ" >/dev/null  # warm
for rows in 1 4; do
    bad_calls=$(asks "$TOOL_REQ" "$rows" | jq -c --argjson w "$WANT_CALL" 'select(.call != $w) | .call')
    if [ -z "$bad_calls" ]; then
        ok "tool call with thinking, $rows at once: $WANT_CALL"
    else
        bad "tool call with thinking, $rows at once: $(head -1 <<<"$bad_calls"), want $WANT_CALL (vLLM)"
    fi
    bad_math=$(asks "$MATH_REQ" "$rows" | jq -c 'select(.content | test("391") | not) | .content[0:80]')
    if [ -z "$bad_math" ]; then
        ok "17 * 23, $rows at once: 391 in every answer"
    else
        bad "17 * 23, $rows at once: $(head -1 <<<"$bad_math")"
    fi
done
echo "$FAILS failure(s)"
[ "$FAILS" = 0 ]
