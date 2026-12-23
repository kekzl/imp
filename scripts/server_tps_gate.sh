#!/usr/bin/env bash
# server_tps_gate.sh <imp-server> <model> <baseline>: scripts/server_bench.sh (8 clients x 128 tokens) against
# .metrics.server.agg_tps_c8. One run times ~480 ms and reads 1747-2147 tok/s on unchanged code: a run below
# the threshold repeats after a pause, up to 3 runs. Load only slows a run, a regression is in all 3. Exit 1 = regressed or no number.
set -uo pipefail
SRV="$1" MODEL="$2" BASELINE="$3"
BENCH="${IMP_SERVER_BENCH:-scripts/server_bench.sh}"
BL=$(jq -er '.metrics.server.agg_tps_c8' "$BASELINE") || { echo "  no server pin in $BASELINE"; exit 1; }
THR=$(jq -r '.thresholds.server_regression_pct // 8' "$BASELINE")
for run in 1 2 3; do
    [ "$run" -eq 1 ] || sleep "${IMP_SERVER_BENCH_PAUSE:-15}"
    tps="" max_ms=""
    read -r tps max_ms < <(bash "$BENCH" "$SRV" "$MODEL" 8 128 || true)
    [ -n "$tps" ] || { echo "  run $run: $BENCH returned no number"; exit 1; }
    delta=$(awk -v a="$tps" -v b="$BL" 'BEGIN {printf "%.2f", (a - b) / b * 100}')
    echo "  server c8 = $tps tok/s, slowest request $max_ms ms  (baseline $BL, delta ${delta}%, run $run)"
    awk -v d="$delta" -v t="$THR" 'BEGIN {exit !(d >= -t)}' && exit 0
done
exit 1
