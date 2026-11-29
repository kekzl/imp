#!/bin/bash
# FP4 KV paged decode sweep over PagedNvfp4Decode.LongContextMicrobench: format x head_dim x batch x
# context, arms multitok:mma = 1:0 (scalar kernels), 4:0 (multitok / grouped), 4:64 (MMA split-K,
# NVFP4 at HD <= 256 only). One process per shape.
# Runs inside the toolchain image with the GPU lock held by the caller:
#   scripts/gpu_lock.sh run "fp4 sweep" -- docker run --rm --gpus all -v $PWD:/src -w /src \
#     imp:toolchain bash tools/analysis/paged_fp4_headdim_sweep.sh [build-dev/test-bench]
# Env: PAIRS ("fmt:hd" list), CTXS, BATCHES, ARMS ("multitok:mma" list).
# Heads per head_dim: 64 = 64/8 (gpt-oss), 128 = 32/8, 256 = 24/4 (Qwen3.8-27B), 512 = 16/2
# (Gemma-4-26B-A4B global layers).
set -euo pipefail
BIN=${1:-build-dev/test-bench}
PAIRS=${PAIRS:-"nvfp4:64 nvfp4:512 mxfp4:64 mxfp4:128 mxfp4:256 mxfp4:512"}
CTXS=${CTXS:-"4096 32768 131072"}
BATCHES=${BATCHES:-"1 8"}
ARMS=${ARMS:-"1:0 4:0 4:64"}
echo "harness: md5=$(md5sum "$0" | cut -c1-12) bin=$BIN md5=$(md5sum "$BIN" | cut -c1-12)"
for pair in $PAIRS; do
    fmt=${pair%%:*}
    hd=${pair##*:}
    case $hd in
        64) nh=64 nkv=8 ;;
        128) nh=32 nkv=8 ;;
        256) nh=24 nkv=4 ;;
        512) nh=16 nkv=2 ;;
        *) echo "unknown head_dim $hd" >&2; exit 2 ;;
    esac
    mx=0
    [ "$fmt" = mxfp4 ] && mx=1
    for b in $BATCHES; do
        for ctx in $CTXS; do
            for arm in $ARMS; do
                mt=${arm%%:*}
                mma=${arm##*:}
                [ "$mma" != 0 ] && { [ "$mx" = 1 ] || [ "$hd" = 512 ]; } && continue
                IMP_NVFP4_BENCH_MXFP4=$mx IMP_NVFP4_BENCH_HD=$hd IMP_NVFP4_BENCH_HEADS=$nh \
                    IMP_NVFP4_BENCH_KV_HEADS=$nkv IMP_NVFP4_BENCH_BATCH=$b IMP_NVFP4_BENCH_CTX=$ctx \
                    IMP_NVFP4_BENCH_MULTITOK=$mt IMP_NVFP4_BENCH_MMA=$mma \
                    "$BIN" --gtest_filter='PagedNvfp4Decode.LongContextMicrobench' 2>&1 |
                    grep -E '^PagedNvfp4Decode:|FAILED' || echo "NO RESULT fmt=$fmt hd=$hd b=$b ctx=$ctx arm=$arm"
            done
        done
    done
done
