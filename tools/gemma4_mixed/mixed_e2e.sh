#!/usr/bin/env bash
# gemma-4-E4B-it hears and sees in one request (B-176): imp-server gets tests/fixtures/gemma4v_e4b/shapes.png
# (red square, blue circle, green triangle) and the LibriSpeech clip Narsil/asr_dummy 1.flac (10.4 s) as
# image_url + input_audio parts of one user turn. GPU (take the card first: gpu-busy-check / gpu-lock).
#   tools/gemma4_mixed/mixed_e2e.sh [IMAGE]   (default imp:test)
# Env: IMP_MODELS_DIR (default $HOME/models), IMP_E2E_MODEL (default gemma-4-E4B-it), IMP_E2E_PORT (8097),
#   IMP_E2E_AUDIO (a PCM16 mono 16 kHz WAV; default: 1.flac fetched from huggingface.co once, converted,
#   cached in IMP_E2E_CACHE, default $HOME/.cache/imp-e2e), IMP_E2E_LOGDIR (keep responses + server log),
#   IMP_E2E_PICTURE (default shapes.png) with IMP_E2E_PICTURE_RE1 / _RE2 (what the answer must name),
#   IMP_E2E_AUDIO_RE (transcript words the clip must yield; default the 1.flac words), IMP_E2E_HF_REF=1 (also
#   run the HF fp32 CPU reference on the audio, mixed and reversed requests, ~32 GB RAM, prompt from the
#   processor's apply_chat_template: prompt token count, first token and the greedy text must match).
# Exit 0 only if: audio alone transcribes the clip, the mixed and the reversed answers (clip ahead of the
# picture: its own prompt, the parts sit in request order) name the shapes and >= 3 transcript words, the
# reversed prompt has the mixed one's token count, a repeat (prefix-cache salt path) answers byte-identically.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(cd "$HERE/../.." && pwd)"
IMG="${1:-imp:test}"
MODELS="${IMP_MODELS_DIR:-$HOME/models}"
MODEL="${IMP_E2E_MODEL:-gemma-4-E4B-it}"
PORT="${IMP_E2E_PORT:-8097}"
CACHE="${IMP_E2E_CACHE:-$HOME/.cache/imp-e2e}"
AUDIO_RE="${IMP_E2E_AUDIO_RE:-stew|dinner|turnip|carrot|potato}"
PICTURE="${IMP_E2E_PICTURE:-$TREE/tests/fixtures/gemma4v_e4b/shapes.png}"
PICTURE_RE1="${IMP_E2E_PICTURE_RE1:-square|rectangle}"
PICTURE_RE2="${IMP_E2E_PICTURE_RE2:-circle|triangle}"
CLIP_URL="https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac"
PROMPT="What shapes are in the image and what does the speaker say?"
WORK="$(mktemp -d)"
CTR="imp-gemma4-mixed-e2e-$$"
cleanup() {
    [ -n "${IMP_E2E_LOGDIR:-}" ] && mkdir -p "$IMP_E2E_LOGDIR" && docker logs "$CTR" >"$IMP_E2E_LOGDIR/server.log" 2>&1 &&
        cp "$WORK"/*.json "$IMP_E2E_LOGDIR"/ 2>/dev/null
    docker rm -f "$CTR" >/dev/null 2>&1 || true
    rm -rf "$WORK"
}
trap cleanup EXIT
rc=0

# The clip: a caller's WAV, else 1.flac -> PCM16 WAV once (soundfile in a pip volume).
CLIP="${IMP_E2E_AUDIO:-$CACHE/asr_dummy_1.wav}"
if [ ! -s "$CLIP" ]; then
    mkdir -p "$CACHE"
    curl -fsSL -o "$CACHE/asr_dummy_1.flac" "$CLIP_URL" || { echo "FAIL fetch $CLIP_URL"; exit 1; }
    docker volume create imp-g4mixed-pip >/dev/null
    docker run --rm -v imp-g4mixed-pip:/pip python:3.12-slim chown "$(id -u):$(id -g)" /pip
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v imp-g4mixed-pip:/pip -v "$HERE":/h:ro -v "$CACHE":/c \
        python:3.12-slim bash -c "python -I -c 'import sys; sys.path.insert(0, \"/pip/site\"); import soundfile' \
        2>/dev/null || pip -q install --target /pip/site soundfile numpy >/dev/null 2>&1; \
        python -I /h/flac_to_wav.py /c/asr_dummy_1.flac /c/asr_dummy_1.wav" || { echo "FAIL flac -> wav"; exit 1; }
fi

docker run -d --name "$CTR" --gpus all -v "$MODELS":/models:ro -p "$PORT:$PORT" "$IMG" \
    imp-server --model "/models/$MODEL" --host 0.0.0.0 --port "$PORT" >/dev/null
for _ in $(seq 1 150); do
    curl -s "localhost:$PORT/health" 2>/dev/null | grep -q '"model_loaded":true' && break
    sleep 2
done

{ printf 'data:image/png;base64,'; base64 -w0 "$PICTURE"; } | jq -Rs '{type: "image_url", image_url: {url: .}}' \
    >"$WORK/part_i.json"
base64 -w0 "$CLIP" | jq -Rs '{type: "input_audio", input_audio: {data: ., format: "wav"}}' >"$WORK/part_a.json"

# ask <tag> <prompt> <part file>...: one user turn, the parts in order, then the text; greedy, top-5 logprobs.
ask() {
    local tag="$1" prompt="$2"
    shift 2
    jq -s --arg p "$prompt" --arg m "$MODEL" '{model: $m, max_tokens: 160, temperature: 0, logprobs: true,
        top_logprobs: 5, messages: [{role: "user", content: (. + [{type: "text", text: $p}])}]}' "$@" \
        >"$WORK/req_$tag.json"
    curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        --data-binary @"$WORK/req_$tag.json" >"$WORK/resp_$tag.json"
    jq -r '.choices[0].message.content // .error.message // "no response"' "$WORK/resp_$tag.json" | tr '\n' ' '
}
check() {  # check <tag> <regex> <text>
    grep -qiE "$2" <<<"$3" || { echo "FAIL $1 (want /$2/)"; rc=1; }
}

audio=$(ask audio "Transcribe the audio." "$WORK/part_a.json")
echo "audio: $audio"
check audio "$AUDIO_RE" "$audio"
image=$(ask image "List the shapes in this image." "$WORK/part_i.json")
echo "image: $image"
mixed=$(ask mixed "$PROMPT" "$WORK/part_i.json" "$WORK/part_a.json")
echo "mixed: $mixed"
echo "mixed usage: $(jq -c '.usage' "$WORK/resp_mixed.json")"
check mixed "$PICTURE_RE1" "$mixed"
check mixed "$PICTURE_RE2" "$mixed"
check mixed "$AUDIO_RE" "$mixed"
# >= 3 of the audio-only transcript's words of 5+ letters reappear in the mixed answer.
hits=0
for w in $(tr -cs 'A-Za-z' '\n' <<<"$audio" | tr 'A-Z' 'a-z' | awk 'length >= 5' | sort -u); do
    grep -qiw "$w" <<<"$mixed" && hits=$((hits + 1))
done
echo "transcript words in the mixed answer: $hits"
[ "$hits" -ge 3 ] || { echo "FAIL mixed (transcript words $hits < 3)"; rc=1; }
# The clip ahead of the picture: its own prompt (parts in request order, as HF renders them), the same
# token count, the same content.
reversed=$(ask reversed "$PROMPT" "$WORK/part_a.json" "$WORK/part_i.json")
echo "reversed: $reversed"
echo "reversed usage: $(jq -c '.usage' "$WORK/resp_reversed.json")"
check reversed "$PICTURE_RE1" "$reversed"
check reversed "$PICTURE_RE2" "$reversed"
check reversed "$AUDIO_RE" "$reversed"
[ "$(jq .usage.prompt_tokens "$WORK/resp_reversed.json")" = "$(jq .usage.prompt_tokens "$WORK/resp_mixed.json")" ] ||
    { echo "FAIL reversed prompt token count differs from mixed"; rc=1; }
repeat=$(ask repeat "$PROMPT" "$WORK/part_i.json" "$WORK/part_a.json")
echo "repeat usage: $(jq -c '.usage' "$WORK/resp_repeat.json")"
[ "$repeat" = "$mixed" ] || { echo "FAIL repeat (prefix cache) answered differently: $repeat"; rc=1; }
docker logs "$CTR" 2>&1 | grep -E "image \+ audio|not served" | tail -3

# hf_compare <tag>: HF hf_<tag>.json vs imp resp_<tag>.json: prompt tokens, first token, greedy text prefix.
hf_compare() {
    local hf="$WORK/hf_$1.json" imp="$WORK/resp_$1.json"
    [ -s "$hf" ] || { echo "FAIL HF reference $1 missing"; rc=1; return; }
    echo "$1: HF prompt tokens $(jq .prompt_tokens "$hf"), imp $(jq .usage.prompt_tokens "$imp")"
    echo "$1: HF top-5:  $(jq -c '[.top5[] | [.text, (.logprob * 1000 | round / 1000)]]' "$hf")"
    echo "$1: imp top-5: $(jq -c '[.choices[0].logprobs.content[0].top_logprobs[] | [.token, (.logprob * 1000 | round / 1000)]]' "$imp")"
    local hf_text imp_text
    hf_text=$(jq -r .greedy_text "$hf")
    imp_text=$(jq -r '.choices[0].message.content' "$imp")
    echo "$1: HF greedy: $(tr '\n' ' ' <<<"$hf_text")"
    [ "$(jq -r '.top5[0].text' "$hf")" = "$(jq -r '.choices[0].logprobs.content[0].token' "$imp")" ] ||
        { echo "FAIL $1 first token differs from HF"; rc=1; }
    [ "$(jq .prompt_tokens "$hf")" = "$(jq .usage.prompt_tokens "$imp")" ] ||
        { echo "FAIL $1 prompt token count differs from HF"; rc=1; }
    [[ "$imp_text" == "$hf_text"* ]] || { echo "FAIL $1 greedy text is not HF's (HF stops at its 48 tokens)"; rc=1; }
}
if [ "${IMP_E2E_HF_REF:-0}" = 1 ]; then
    # MODELS.md#audio parity (audio alone) and the mixed request in both part orders, one model load.
    bash "$HERE/run_hf_ref.sh" "$MODELS/$MODEL" "$PICTURE" "$CLIP" "$WORK" 48 "audio=a=Transcribe the audio." \
        "mixed=ia=$PROMPT" "reversed=ai=$PROMPT" >"$WORK/hf.log" 2>&1 ||
        { echo "FAIL HF reference"; tail -5 "$WORK/hf.log"; rc=1; }
    for t in audio mixed reversed; do hf_compare "$t"; done
fi
[ "$rc" = 0 ] && echo "PASS gemma4 mixed e2e: image + audio in one request"
exit "$rc"
