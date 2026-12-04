#!/usr/bin/env bash
# Targeted re-check for survivors whose would-be oracle was red in the baseline.
#
# Usage: recheck.sh <MID> <binary> <gtest_filter>
#
# test-e2e loads three large models in one process; on WSL2 a process never gets its peak VRAM
# back, so ~38 tests fail for capacity alone and cannot kill a mutant there. This re-runs one
# mutant against a small, isolated filter that is green on the clean tree in a fresh process.
set -uo pipefail
cd "$(dirname "$0")/../.."
MID=$1 BIN=$2 FILTER=$3 REPEATS=${4:-1}
MODELS=$(readlink -f "${IMP_MODELS_DIR:-$HOME/models}")
CAT=tools/mutation/catalogue.json
OUT=loop/evidence/recheck
mkdir -p "$OUT"

# python:3.13-slim, never host python3; repo, models dir and TMPDIR (holds the saved original) at host paths.
T=${TMPDIR:-/tmp}
py() {
  docker run --rm -i -u "$(id -u):$(id -g)" -v "$PWD":"$PWD" -w "$PWD" -v "$T":"$T" -e TMPDIR="$T" \
    -v "$MODELS":"$MODELS":ro -e IMP_MODELS_DIR="$MODELS" python:3.13-slim python3 "$@"
}
# Model env = run.py MODEL_ENV minus the paths missing here (a set-but-missing path fails the test).
ENV_FILE="$T/imp_recheck_env"
py tools/mutation/run.py --env-file "$ENV_FILE" || exit 2

run() {
  docker run --rm --gpus all -v "$PWD":/src -v "$MODELS":/models \
    -w /src --env-file "$ENV_FILE" \
    imp:toolchain /src/build-dev/"$BIN" --gtest_filter="$FILTER" 2>&1
}
build() { docker run --rm -v "$PWD":/src -w /src imp:toolchain ninja -C /src/build-dev 2>&1; }

py - "$MID" <<'PY'
import json, os, sys, pathlib
mid = sys.argv[1]
m = [x for x in json.load(open('tools/mutation/catalogue.json'))['mutants'] if x['id'] == mid][0]
p = pathlib.Path(m['file']); t = p.read_text()
assert t.count(m['find']) == 1, f'{mid}: anchor not unique'
orig = pathlib.Path(os.environ.get('TMPDIR', '/tmp')) / 'imp_recheck_orig'
orig.write_text(t)
p.write_text(t.replace(m['find'], m['replace'], 1))
print(f'{mid} applied to {m["file"]}')
PY

build > "$OUT/$MID-build.log" 2>&1
# Repeat the run: DetEvalE2ETest is flaky on the clean tree (see
# loop/evidence/P0-deteval-flake.log), so a single red run is not a kill and a
# single green run is not a survival.
for i in $(seq 1 "$REPEATS"); do
  run > "$OUT/$MID-mutant-r$i.log" 2>&1
done
cp "$OUT/$MID-mutant-r1.log" "$OUT/$MID-mutant.log"

py - "$MID" <<'PY'
import json, os, sys, pathlib
mid = sys.argv[1]
m = [x for x in json.load(open('tools/mutation/catalogue.json'))['mutants'] if x['id'] == mid][0]
orig = pathlib.Path(os.environ.get('TMPDIR', '/tmp')) / 'imp_recheck_orig'
pathlib.Path(m['file']).write_text(orig.read_text())
print(f'{mid} reverted')
PY
build > "$OUT/$MID-rebuild.log" 2>&1

echo "--- $MID against $BIN [$FILTER] × $REPEATS ---"
for i in $(seq 1 "$REPEATS"); do
  printf '  run %d: ' "$i"
  grep -E '^\[  (PASSED|FAILED)  \] [0-9]+ test' "$OUT/$MID-mutant-r$i.log" | tr '\n' ' '
  grep -E '^\[  FAILED  \] [A-Za-z]' "$OUT/$MID-mutant-r$i.log" | sort -u | sed 's/\[  FAILED  \] //' | tr '\n' ' '
  echo
done
echo "--- tree ---"
git status --porcelain | grep -v '^??' || echo CLEAN
