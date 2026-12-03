#!/usr/bin/env bash
# HF fp32 CPU reference for Gemma-4 picture / audio requests (hf_mixed_ref.py), no GPU. ~32 GB RAM for E4B.
#   tools/gemma4_mixed/run_hf_ref.sh MODEL_DIR IMAGE WAV OUT_DIR MAX_NEW_TOKENS TAG=PARTS=TEXT...
# One model load for every case; OUT_DIR/hf_TAG.json per case. Reuses the pip volume of
# tools/gemma4v_fixture/run_ref.sh (transformers 5.22.1, torch CPU).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="$(cd "$1" && pwd)"
IMAGE="$(realpath "$2")"
WAV="$(realpath "$3")"
OUT_DIR="$(cd "$4" && pwd)"
MAX_NEW="$5"
shift 5
PY_IMG=python:3.12-slim
PY_PKGS="transformers==5.22.1 torch torchvision numpy pillow safetensors"
PY_INDEX="--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple"

docker volume create imp-g4vision-pip >/dev/null
docker run --rm -v imp-g4vision-pip:/pip "$PY_IMG" chown "$(id -u):$(id -g)" /pip
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v imp-g4vision-pip:/pip -v "$HERE":/h:ro \
    -v "$MODEL":/model:ro -v "$IMAGE":/in/image.png:ro -v "$WAV":/in/clip.wav:ro -v "$OUT_DIR":/out "$PY_IMG" \
    bash -c "python -I -c 'import sys; sys.path.insert(0, \"/pip/site\"); import transformers' 2>/dev/null ||
             pip -q install --target /pip/site $PY_INDEX $PY_PKGS >/dev/null 2>&1 ||
             { echo 'pip install into imp-g4vision-pip failed' >&2; exit 1; }
             python -I /h/hf_mixed_ref.py /model /in/image.png /in/clip.wav /out $MAX_NEW \"\$@\"" bash "$@"
