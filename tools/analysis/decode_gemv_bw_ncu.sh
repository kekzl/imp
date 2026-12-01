#!/usr/bin/env bash
# Achieved DRAM bandwidth of the attention decode GEMVs (B-137): ncu over one eager decode step of
# `imp-cli --bench` (pp 64, tg 16, no graphs), caches flushed per kernel (the weights are cold in a real
# decode step: 1.5 GB of q/k/v/o per token against a 96 MB L2), boost clocks. Per kernel:
# gpu__time_duration and dram__bytes_op_read; decode_gemv_bw.py groups them by grid and prints GB/s.
# Usage: IMG=imp:test TAG=off [KERNELS='regex:gemv_fp16_kernel|i8_proj_kernel'] [SKIP=400] [COUNT=115]
#        [NCU=~/.cache/imp-ncu/nsight-compute/<ver>] tools/analysis/decode_gemv_bw_ncu.sh [imp-cli args]
# SKIP: launches of the regex to pass first (prefill and warmup steps), COUNT: one step's launches.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG=${IMG:-imp:test}
TAG=${TAG:-arm}
MODEL=${MODEL:-/models/Gemma-4-26B-A4B-it-NVFP4}
OUT_DIR=${OUT_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/imp-ncu/out}
NCU=${NCU:-$(ls -d "${XDG_CACHE_HOME:-$HOME/.cache}"/imp-ncu/nsight-compute/* | sort -V | tail -1)}
KERNELS=${KERNELS:-'regex:gemv_fp16_kernel|i8_proj_kernel'}
mkdir -p "$OUT_DIR"; chmod 777 "$OUT_DIR"
docker run --rm --gpus all --user root --cap-add SYS_ADMIN -v "$HOME/models:/models:ro" -v "$NCU:/ncu:ro" \
    -v "$OUT_DIR:/out" --entrypoint /ncu/ncu "$IMG" --kernel-name "$KERNELS" --launch-skip "${SKIP:-400}" \
    --launch-count "${COUNT:-115}" --clock-control none --cache-control all --csv --page raw \
    --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,launch__grid_size \
    imp-cli --model "$MODEL" --bench --bench-pp 64 --max-tokens 16 --bench-reps 1 --no-cuda-graphs \
    --set speculative.ngram=false "$@" > "$OUT_DIR/$TAG.csv" 2> "$OUT_DIR/$TAG.err"
docker run --rm -v "$OUT_DIR:/out:ro" -v "$HERE:/t:ro" python:3.13-slim python3 /t/decode_gemv_bw.py "/out/$TAG.csv"
