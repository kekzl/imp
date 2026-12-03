#!/usr/bin/env bash
# HF fp32 CPU references for the Gemma-4 vision tower (gen_ref.py), no GPU.
#   tools/gemma4v_fixture/run_ref.sh [MODEL_DIR] [OUT_DIR] [--images-only] [--keep-aspect] [extra.jpg ...]
# Default OUT_DIR tests/fixtures/gemma4v; the test reads <stem>.png + <stem>_embeds.f16 there.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(cd "$HERE/../.." && pwd)"
MODEL="$(cd "${1:-$HOME/models/Gemma-4-26B-A4B-it-NVFP4}" && pwd)"
OUT="${2:-$TREE/tests/fixtures/gemma4v}"
shift $(( $# > 2 ? 2 : $# ))
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
PY_IMG=python:3.12-slim
PY_PKGS="transformers==5.22.1 torch torchvision numpy pillow safetensors"
PY_INDEX="--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple"

mounts=() args=()
for f in "$@"; do
    [[ "$f" == --* ]] && { args+=("$f"); continue; }
    mounts+=(-v "$(realpath "$f")":/extra/"$(basename "$f")":ro)
    args+=(/extra/"$(basename "$f")")
done
docker volume create imp-g4vision-pip >/dev/null
# A new volume is root-owned and the install below runs as the caller: hand it over first.
docker run --rm -v imp-g4vision-pip:/pip "$PY_IMG" chown "$(id -u):$(id -g)" /pip
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/pip/site \
    -v imp-g4vision-pip:/pip -v "$HERE":/h:ro -v "$MODEL":/model:ro -v "$OUT":/out "${mounts[@]}" "$PY_IMG" \
    bash -c "python -c 'import transformers' 2>/dev/null || pip -q install --target /pip/site $PY_INDEX $PY_PKGS >/dev/null 2>&1 || { echo 'pip install into imp-g4vision-pip failed' >&2; exit 1; }; python /h/gen_ref.py /model /out ${args[*]}"
