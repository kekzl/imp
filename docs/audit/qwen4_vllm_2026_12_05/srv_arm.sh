#!/usr/bin/env bash
# One server arm: start imp-server (IMAGE, extra args), run client.py, record VRAM, stop.
# Usage: srv_arm.sh IMAGE TAG [extra imp-server args]
set -uo pipefail
IMG=$1; TAG=$2; shift 2
D=${D:-$(cd "$(dirname "$0")" && pwd)}
O=$D/out
PORT=8096
mkdir -p "$D/out"
${BUSY_CHECK:-true} > /dev/null || { echo "GPU busy, abort"; exit 1; }
docker rm -f q4pf2-srv > /dev/null 2>&1
docker run -d --name q4pf2-srv --gpus all -v /srv/models:/models:ro -p $PORT:$PORT "$IMG" imp-server \
    --model /models/${MODEL:-Qwen4-35B-A3B-NVFP4} --host 0.0.0.0 --port $PORT \
    --set speculative.ngram=false --set speculative.mtp_k=0 "$@" > /dev/null
ok=0
for _ in $(seq 1 200); do
    if curl -sf 127.0.0.1:$PORT/health > /dev/null; then ok=1; break; fi
    if [ -z "$(docker ps -q -f name=q4pf2-srv)" ]; then break; fi
    sleep 2
done
if [ $ok = 1 ]; then
    docker run --rm --user 1000:1000 --network host -v "$(git rev-parse --show-toplevel)":/repo:ro -v $D:/w python:3.13-slim \
        python3 /w/client.py http://127.0.0.1:$PORT /w/out/$TAG
    echo "vram_used_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> $O/$TAG.perf.txt
else
    echo "server did not come up"
fi
docker logs q4pf2-srv > $O/$TAG.server.log 2>&1
docker stop -t 20 q4pf2-srv > /dev/null; docker rm q4pf2-srv > /dev/null
echo "== $TAG"; tail -2 $O/$TAG.perf.txt
grep -E "uploading ALL|do not fit the|-> [0-9]+ slots/layer" $O/$TAG.server.log | cut -c1-170 | head -3
