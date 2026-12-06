#!/usr/bin/env bash
# Row 135: imp (this PR, PLE device gather + decode pipeline) vs imp main e6d42c0e vs vLLM qwen4 image, Qwen4-35B-A3B-NVFP4.
# Per (arm, conc, trial): fresh server, 20 s settle after /health (imp's n-gram copy lands in 3-17 s), short waves
# (PLEN 0, GEN 300, 3 waves) and long waves (PLEN 16000, GEN 256, 2 waves), ignore_eos, tools/analysis/conc_client.py.
# Order rotates per trial. Host 1-min load > 4 aborts. Image tags: imp:r135-branch, imp:r135-main-e6d42c0e.
set -u
R=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
D=$(cd "$(dirname "$0")" && pwd)
LOG=$D/run.log
PORT=8097
M=Qwen4-35B-A3B-NVFP4
CONCS=${CONCS:-"8 32"}
TRIALS=${TRIALS:-2}
: > "$LOG"
for img in imp:r135-branch imp:r135-main-e6d42c0e vllm/vllm-openai:qwen4; do
    echo "image $img $(docker image inspect --format '{{.Id}}' "$img" | cut -c1-19)" >> "$LOG"
done

start() {  # $1 arm, $2 conc
    docker rm -f r135 > /dev/null 2>&1
    case $1 in
        branch|main)
            img=imp:r135-branch; [ "$1" = main ] && img=imp:r135-main-e6d42c0e
            docker run -d --name r135 --gpus all -v /srv/models:/models:ro -p $PORT:$PORT $img imp-server \
                --model /models/$M --host 0.0.0.0 --port $PORT --max-concurrent "$2" \
                --set "runtime.max_batch_size=$2" --set speculative.ngram=false --set speculative.mtp_k=0 > /dev/null ;;
        vllm)
            docker run -d --name r135 --gpus all --ipc host -v /srv/models:/models:ro -p $PORT:$PORT \
                -e VLLM_USE_RUST_FRONTEND=1 vllm/vllm-openai:qwen4 /models/$M \
                --served-model-name $M --host 0.0.0.0 --port $PORT --trust-remote-code \
                --max-model-len 65536 --gpu-memory-utilization 0.92 --kv-cache-dtype nvfp4 --enable-prefix-caching \
                --reasoning-parser qwen4 --max-num-seqs "$2" > /dev/null ;;
    esac
    for _ in $(seq 1 400); do
        curl -sf 127.0.0.1:$PORT/health > /dev/null && { sleep 20; return 0; }
        [ -n "$(docker ps -q -f name=r135)" ] || break
        sleep 3
    done
    echo "server not healthy" >> "$LOG"; return 1
}

client() {  # $1 tag, $2 conc, $3 waves, $4 plen, $5 gen
    docker run --rm --network host -e IGNORE_EOS=1 -e GEN="$5" -e MODEL_NAME=$M \
        -v $R/tools/analysis:/t:ro imp:toolchain python3 /t/conc_client.py $PORT "$2" "$3" "$1" "$4" 2>&1 \
        | grep -E 'wave|MEDIAN|ERR' | sed "s/^/$1 /" >> "$LOG"
}

for c in $CONCS; do
    for t in $(seq 1 "$TRIALS"); do
        case $((t % 3)) in 1) order="branch vllm main" ;; 2) order="main branch vllm" ;; 0) order="vllm main branch" ;; esac
        for a in $order; do
            l=$(cut -d' ' -f1 /proc/loadavg)
            [ "${l%.*}" -le 4 ] || { echo "HOST LOAD $l before $a c$c t$t, abort" >> "$LOG"; echo done > $D/rc; exit 3; }
            bash "$R/scripts/require_free_gpu.sh" > /dev/null || { echo "GPU BUSY before $a c$c t$t" >> "$LOG"; echo done > $D/rc; exit 2; }
            echo "== $a c$c t$t $(date +%T) load $l" >> "$LOG"
            if start $a $c; then
                client "$a-short-c$c-t$t" "$c" 3 0 300
                client "$a-long-c$c-t$t" "$c" 2 16000 256
            fi
            docker logs r135 > $D/$a-c$c-t$t.server.log 2>&1
            docker stop -t 30 r135 > /dev/null; docker rm r135 > /dev/null
            sleep 5
        done
    done
done
echo done > $D/rc
