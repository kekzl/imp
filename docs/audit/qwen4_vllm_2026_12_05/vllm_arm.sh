#!/usr/bin/env bash
# vLLM arm with the same client.py: recipe flags from qwen4acc (no spec). Usage: vllm_arm.sh TAG
set -uo pipefail
TAG=$1
D=${D:-$(cd "$(dirname "$0")" && pwd)}
PORT=8098
mkdir -p "$D/out"
${BUSY_CHECK:-true} > /dev/null || { echo "GPU busy, abort"; exit 1; }
docker rm -f q4pf2-vllm > /dev/null 2>&1
docker run -d --name q4pf2-vllm --gpus all --ipc host -v /srv/models:/models:ro -p $PORT:$PORT \
    -e VLLM_USE_RUST_FRONTEND=1 vllm/vllm-openai:qwen4 /models/Qwen4-35B-A3B-NVFP4 \
    --served-model-name Qwen4-35B-A3B-NVFP4 --host 0.0.0.0 --port $PORT --trust-remote-code \
    --max-model-len 65536 --gpu-memory-utilization 0.92 --kv-cache-dtype nvfp4 --enable-prefix-caching \
    --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 > /dev/null
ok=0
for _ in $(seq 1 300); do
    curl -sf 127.0.0.1:$PORT/health > /dev/null && { ok=1; break; }
    [ -z "$(docker ps -q -f name=q4pf2-vllm)" ] && break
    sleep 3
done
if [ $ok = 1 ]; then
    for r in 1 2 3; do
        docker run --rm --user 1000:1000 --network host -v "$(git rev-parse --show-toplevel)":/repo:ro -v $D:/w \
            python:3.13-slim python3 /w/client.py http://127.0.0.1:$PORT /w/out/$TAG-r$r > /dev/null 2>&1
        echo "$TAG-r$r $(grep MEDIAN $D/out/$TAG-r$r.perf.txt) $(grep cold $D/out/$TAG-r$r.perf.txt | grep -oE 'tok/s [0-9.]+')"
    done
else
    echo "vllm did not come up"
fi
docker logs q4pf2-vllm > $D/out/$TAG.server.log 2>&1
docker stop -t 30 q4pf2-vllm > /dev/null; docker rm q4pf2-vllm > /dev/null
