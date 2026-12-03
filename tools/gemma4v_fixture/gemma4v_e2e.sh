#!/usr/bin/env bash
#!/usr/bin/env bash
# Gemma-4-26B-A4B-it-NVFP4 sees through its SafeTensors vision tower: imp-server answers 8 image prompts
# (synthetic 768 x 768 scenes and a 1024 x 576 one from gen_ref.py --images-only, bus / cat / pizza photos,
# each at its own aspect ratio, B-175), one request with two
# images, three requests with the picture in the second user turn plus `tools` and enable_thinking (B-177),
# then tools/analysis/vision_sight_check.py. GPU. Exit 0 only if every check passes.
#   tools/gemma4v_fixture/gemma4v_e2e.sh [IMAGE]   (default imp:test)
# Env: IMP_MODELS_DIR (default $HOME/models), IMP_E2E_MODEL (dir under it, e.g. gemma-4-E4B-it), IMP_E2E_PORT (default 8096), IMP_E2E_LOGDIR (keep raw outputs).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(cd "$HERE/../.." && pwd)"
IMG="${1:-imp:test}"
MODELS="${IMP_MODELS_DIR:-$HOME/models}"
MODEL="${IMP_E2E_MODEL:-Gemma-4-26B-A4B-it-NVFP4}"
PICS="$MODELS/gemma-3-4b-vl"
PORT="${IMP_E2E_PORT:-8096}"
WORK="$(mktemp -d)"
CTR="imp-gemma4v-e2e-$$"
cleanup() {
    [ -n "${IMP_E2E_LOGDIR:-}" ] && mkdir -p "$IMP_E2E_LOGDIR" && docker logs "$CTR" >"$IMP_E2E_LOGDIR/server.log" 2>&1 &&
        cp "$WORK"/*.json "$WORK"/sight.log "$IMP_E2E_LOGDIR"/ 2>/dev/null
    docker rm -f "$CTR" >/dev/null 2>&1 || true
    rm -rf "$WORK"
}
trap cleanup EXIT
rc=0

bash "$HERE/run_ref.sh" "$MODELS/$MODEL" "$WORK/img" --images-only >"$WORK/ref.log" 2>&1 || { echo "FAIL fixture images"; tail -5 "$WORK/ref.log"; exit 1; }
docker run -d --name "$CTR" --gpus all -v "$MODELS":/models:ro -p "$PORT:$PORT" "$IMG" \
    imp-server --model "/models/$MODEL" --host 0.0.0.0 --port "$PORT" >/dev/null
for _ in $(seq 1 150); do
    curl -s "localhost:$PORT/health" 2>/dev/null | grep -q '"model_loaded":true' && break
    sleep 2
done

# ask <tag> <regex> <prompt> <image>...: one user turn, the images first, then the prompt.
ask() {
    local tag="$1" want="$2" prompt="$3"
    shift 3
    local f mime
    echo '[]' >"$WORK/parts.json"
    for f in "$@"; do  # files, not arguments: a photo's base64 exceeds ARG_MAX
        mime=image/png
        [[ "$f" == *.jpg ]] && mime=image/jpeg
        { printf 'data:%s;base64,' "$mime"; base64 -w0 "$f"; } | jq -Rs . >"$WORK/u.json"
        jq -c --slurpfile u "$WORK/u.json" '. + [{type: "image_url", image_url: {url: $u[0]}}]' \
            "$WORK/parts.json" >"$WORK/parts.next" && mv "$WORK/parts.next" "$WORK/parts.json"
    done
    jq -n --slurpfile parts "$WORK/parts.json" --arg p "$prompt" --arg m "$MODEL" '{model: $m, max_tokens: 60,
        temperature: 0, messages: [{role: "user", content: ($parts[0] + [{type: "text", text: $p}])}]}' >"$WORK/req.json"
    curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        --data-binary @"$WORK/req.json" >"$WORK/resp_$tag.json"
    local ans
    ans=$(jq -r '.choices[0].message.content // .error.message // "no response"' "$WORK/resp_$tag.json" | tr '\n' ' ')
    echo "$tag: $ans"
    grep -qiE "$want" <<<"$ans" || { echo "FAIL $tag (want /$want/)"; rc=1; }
}

I="$WORK/img"
ask colors 'red.*green.*blue.*yellow' "Name the color of each quadrant in the order top-left, top-right, bottom-left, bottom-right." "$I/colors.png"
# vLLM 0.31.0 and imp both read 6 on Gemma-4-26B (5 drawn) once pictures attend bidirectionally (B-175).
ask count '\b(5|6|five|six)\b' "How many black circles are in this image? Answer with a number." "$I/count.png"
ask text 'HELLO 42' "What text is written in the image? Reply with the text only." "$I/text.png"
ask shapes 'square|rectangle' "List the shapes in this image and the color of each." "$I/shapes.png"
ask wide 'red.*green.*blue' "Name the color of each shape from left to right." "$I/wide.png"
ask cat 'cat|kitten' "What animal is in this picture? Answer in one word." "$PICS/test_cat.jpg"
ask bus 'bus' "What vehicle is in this picture? Answer in one word." "$PICS/test_bus.jpg"
ask pizza 'pizza' "What food is in this picture? Answer in one word." "$PICS/test_pizza.jpg"
ask two 'cat.*pizza|pizza.*cat' "Name the subject of the first picture, then of the second, one word each." \
    "$PICS/test_cat.jpg" "$PICS/test_pizza.jpg"

# B-177: the picture in the SECOND user turn, `tools` declared, enable_thinking set (each a 400 on the
# mmproj prompt), rendered by the model's own template. turn2 <tag> <think> <prompt>; resp_<tag>.json.
turn2() {
    local tag="$1" think="$2" prompt="$3"
    { printf 'data:image/png;base64,'; base64 -w0 "$I/colors.png"; } | jq -Rs . >"$WORK/u.json"
    jq -n --slurpfile u "$WORK/u.json" --arg p "$prompt" --arg m "$MODEL" --argjson t "$think" '{model: $m,
        max_tokens: 1024, temperature: 0, enable_thinking: $t,
        tools: [{type: "function", function: {name: "get_weather", description: "Current weather for a city.",
            parameters: {type: "object", properties: {city: {type: "string", description: "City name"}},
            required: ["city"]}}}],
        messages: [{role: "system", content: "You are a careful assistant."},
            {role: "user", content: "Hello, can you see pictures?"}, {role: "assistant", content: "Yes, send one."},
            {role: "user", content: [{type: "image_url", image_url: {url: $u[0]}}, {type: "text", text: $p}]}]}' \
        >"$WORK/req.json"
    curl -s -o "$WORK/resp_$tag.json" -w '%{http_code}' "localhost:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' --data-binary @"$WORK/req.json" >"$WORK/code_$tag"
    echo "$tag: HTTP $(cat "$WORK/code_$tag"), prompt_tokens $(jq -r '.usage.prompt_tokens // "-"' "$WORK/resp_$tag.json")," \
        "content: $(jq -r '.choices[0].message.content // .error.message // "none"' "$WORK/resp_$tag.json" | tr '\n' ' ')," \
        "tool_calls: $(jq -c '[.choices[0].message.tool_calls[]?.function.name]' "$WORK/resp_$tag.json")"
    [ "$(cat "$WORK/code_$tag")" = 200 ] || { echo "FAIL $tag (want HTTP 200)"; rc=1; }
}
Q='Name the color of each quadrant in the order top-left, top-right, bottom-left, bottom-right.'
turn2 turn2_think true "$Q"
jq -r '.choices[0].message.content // ""' "$WORK/resp_turn2_think.json" | tr '\n' ' ' | grep -qiE 'red.*green.*blue.*yellow' ||
    { echo "FAIL turn2_think (want /red.*green.*blue.*yellow/)"; rc=1; }
turn2 turn2_tool true "Use the get_weather tool to look up the weather in Paris."
[ "$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "$WORK/resp_turn2_tool.json")" = get_weather ] ||
    { echo "FAIL turn2_tool (want a get_weather call)"; rc=1; }
# Informational: prompt_tokens equal to turn2_think = enable_thinking does not reach the template.
turn2 turn2_nothink false "$Q"
docker logs "$CTR" 2>&1 | grep -E "Vision tower \(Gemma-4\)|Vision encoder ready" | tail -2

docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$TREE":"$TREE":ro -w "$TREE" \
    python:3.12-slim python3 tools/analysis/vision_sight_check.py --url "http://127.0.0.1:$PORT" --model "$MODEL" \
    >"$WORK/sight.log" 2>&1
sight=$?
tail -6 "$WORK/sight.log"
echo "vision_sight_check exit $sight"
[ "$sight" = 0 ] || rc=1
[ "$rc" = 0 ] && echo "PASS gemma4v e2e: 9 image requests, 3 second-turn requests with tools (B-177) + sight check"
exit "$rc"
