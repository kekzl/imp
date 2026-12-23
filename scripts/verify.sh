#!/bin/bash
# Pre-commit/pre-push verification for imp. Four-step gate: build (incremental), tests (gtest
# filter or full suite), perf vs tests/perf_baseline.json (decode regression >3% fails), smoke
# prompts on real models (degeneration detector). Steps 3/4 plus peak-VRAM/CUDA-graph gates need
# real checkpoints under $MODELS and skip individually when absent; a run where no model-backed
# gate measured anything fails rather than reporting OK.
# Modes: verify.sh fast (unit tests + perf + 1 smoke ~90s, + Inkling serve smoke + I2 row), verify.sh full (full ctest + perf +
# 2 smoke, ~5min).
# Env: IMP_VERIFY_BIN, IMP_VERIFY_TESTS, IMP_VERIFY_MODELS, IMP_VERIFY_MODEL_STORE, IMP_VERIFY_BASELINE,
# IMP_VERIFY_CHUNK_SIZE (0=single-chunk), IMP_VERIFY_SKIP_BUILD=1, IMP_VERIFY_SKIP_INKLING=1,
# IMP_VERIFY_SKIP_INTERPOSE=1 (I2 row), IMP_VERIFY_SKIP_QWEN4=1, IMP_VERIFY_QWEN4_MODEL, IMP_VERIFY_SKIP_PERF=1
# (stale baseline; refresh via gen_perf_baseline.sh), IMP_VERIFY_TRIALS=3 (processes the perf
# gate medians over), IMP_VERIFY_IN_DOCKER=1 (internal re-exec sentinel, do not set manually).
# Auto-Docker fallback: re-execs inside the worktree image (scripts/image_tag.sh) when cmake is
# not on PATH (Clean-Host), using the prebuilt /usr/local/bin binaries; requires make build first.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

# The PPL drift gate reads the KPI corpus, rebuilt from git blobs (gitignored); the container has no
# history, so the host builds it before any re-exec.
[ -f "$ROOT/tools/analysis/ppl_corpus_45k.txt" ] ||
    bash "$ROOT/tools/analysis/make_ppl_corpus.sh" "$ROOT/tools/analysis/ppl_corpus_45k.txt" >/dev/null 2>&1 || true

# I2 row (docs/internals/MEMORY.md): check_alloc_interpose.sh starts its own container and reads host
# nvidia-smi, so it runs here on the host, before any re-exec; its verdict rides in as
# IMP_VERIFY_INTERPOSE_RESULT and prints as a row with the others. Binary: make interpose-build.
if [ "${IMP_VERIFY_IN_DOCKER:-0}" != "1" ]; then
    INTERPOSE_MODEL_DIR="${MODELS_DIR:-$HOME/models}/$(basename "${INTERPOSE_MODEL:-Qwen3.8-27B-NVFP4-vllm}")"
    if [ "${IMP_VERIFY_SKIP_INTERPOSE:-0}" = "1" ]; then
        IMP_VERIFY_INTERPOSE_RESULT="SKIP (IMP_VERIFY_SKIP_INTERPOSE=1)"
    elif [ ! -d "$INTERPOSE_MODEL_DIR" ] || ! command -v docker >/dev/null 2>&1 || ! command -v jq >/dev/null 2>&1; then
        IMP_VERIFY_INTERPOSE_RESULT="SKIP ($INTERPOSE_MODEL_DIR, docker or jq missing)"
    else
        echo "verify: I2 alloc-interpose row (scripts/check_alloc_interpose.sh, 2 server boots)"
        interpose_t0=$SECONDS
        interpose_log=$(mktemp /tmp/imp_verify_interpose.XXXXXX.log)
        bash "$ROOT/scripts/check_alloc_interpose.sh" >"$interpose_log" 2>&1
        interpose_rc=$?
        grep -E '^(PASS|FAIL|FATAL)' "$interpose_log" | sed 's/^/  /'
        interpose_detail="$((SECONDS - interpose_t0)) s, log $interpose_log"
        if [ "$interpose_rc" -eq 0 ]; then
            IMP_VERIFY_INTERPOSE_RESULT="PASS ($interpose_detail)"
        else
            IMP_VERIFY_INTERPOSE_RESULT="FAIL (rc $interpose_rc, $interpose_detail)"
        fi
    fi
    export IMP_VERIFY_INTERPOSE_RESULT
fi

# Auto re-exec into the worktree image when cmake is unavailable on the host (Clean-Host);
# points IMP_VERIFY_BIN/TESTS at the image's prebuilt /usr/local/bin binaries. Refuses an image
# built from another tree (image_tag.sh check). IMP_VERIFY_IN_DOCKER guards against re-exec loops.
if ! command -v cmake >/dev/null 2>&1 && [ "${IMP_VERIFY_IN_DOCKER:-0}" != "1" ]; then
    IMG="$(bash "$ROOT/scripts/image_tag.sh")"
    bash "$ROOT/scripts/image_tag.sh" check "$IMG" || exit 1
    echo "verify: host cmake unavailable, re-executing in $IMG container"
    exec bash "$ROOT/scripts/gpu_lock.sh" run "verify.sh $*" -- docker run --rm --gpus all \
        -v "$ROOT":/src -w /src \
        -v "$HOME/models":"$HOME/models":ro \
        -e IMP_VERIFY_IN_DOCKER=1 \
        -e IMP_VERIFY_BIN=/usr/local/bin/imp-cli \
        -e IMP_VERIFY_TESTS=/usr/local/bin/imp-tests \
        -e IMP_VERIFY_SKIP_BUILD=1 \
        -e IMP_VERIFY_MODELS="${IMP_VERIFY_MODELS:-models}" \
        -e IMP_VERIFY_MODEL_STORE="${IMP_VERIFY_MODEL_STORE:-$HOME/models}" \
        -e IMP_VERIFY_SKIP_PERF="${IMP_VERIFY_SKIP_PERF:-0}" \
        -e IMP_VERIFY_SKIP_VRAM="${IMP_VERIFY_SKIP_VRAM:-0}" \
        -e IMP_VERIFY_SKIP_GRAPHS="${IMP_VERIFY_SKIP_GRAPHS:-0}" \
        -e IMP_VERIFY_SKIP_SERVER="${IMP_VERIFY_SKIP_SERVER:-0}" \
        -e IMP_VERIFY_SKIP_DRIFT="${IMP_VERIFY_SKIP_DRIFT:-0}" \
        -e IMP_VERIFY_SKIP_INKLING="${IMP_VERIFY_SKIP_INKLING:-0}" \
        -e IMP_VERIFY_INTERPOSE_RESULT \
        -e IMP_VERIFY_BASELINE="${IMP_VERIFY_BASELINE:-tests/perf_baseline.json}" \
        -e IMP_VERIFY_CHUNK_SIZE="${IMP_VERIFY_CHUNK_SIZE:-0}" \
        -e IMP_VERIFY_TRIALS="${IMP_VERIFY_TRIALS:-3}" \
        --entrypoint bash "$IMG" scripts/verify.sh "$@"
fi

MODE="${1:-fast}"

# Wall clock at start and summary: every measurement below is a throughput number on a card
# shared with other sessions, and without a timestamp an overlapping neighbour job can't be
# ruled in or out after the fact.
# UTC with the Z: this script re-execs into the test image, whose clock is UTC while
# the host runs local time; a bare local time from one side is worse than none.
VERIFY_T_START="$(date -u +%H:%M:%SZ)"
echo "verify: started $VERIFY_T_START ($MODE)"

BIN="${IMP_VERIFY_BIN:-build/imp-cli}"
TESTS_BIN="${IMP_VERIFY_TESTS:-build/imp-tests}"
MODELS="${IMP_VERIFY_MODELS:-models}"
# models/ is a per-checkout symlink farm: a smoke or parity checkpoint missing there still runs from
# the store (2026-11-20: 3 Qwen3.8-27B gates of verify full skipped, both checkpoints in the store).
MODEL_STORE="${IMP_VERIFY_MODEL_STORE:-$HOME/models}"
model_dir() {
    if [ -e "$MODELS/$1" ]; then
        echo "$MODELS/$1"
    elif [ -e "$MODEL_STORE/$1" ]; then
        echo "$MODEL_STORE/$1"
    fi
}
BASELINE="${IMP_VERIFY_BASELINE:-tests/perf_baseline.json}"
# IMP_VERIFY_CHUNK_SIZE: prefill chunk size to use for the perf bench.
# Empty/unset = use whatever the baseline JSON specifies, or 0 (single-chunk) by default.
CHUNK_SIZE="${IMP_VERIFY_CHUNK_SIZE:-0}"

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YLW=$'\033[0;33m'; RST=$'\033[0m'
FAIL=0
section() { echo; echo "${YLW}== $* ==${RST}"; }
pass()    { echo "${GRN}PASS${RST} $*"; }
fail()    { echo "${RED}FAIL${RST} $*"; FAIL=$((FAIL+1)); }
skip()    { echo "${YLW}SKIP${RST} $*"; }
warn()    { echo "${YLW}WARN${RST} $*"; }

# Model-backed gates that actually measured something. Every gate that loads a checkpoint
# degrades to SKIP when the file is absent, so a run can reach the summary having put nothing
# in front of the GPU; the summary refuses to report OK while this is still zero.
MODEL_GATES_RUN=0
model_gate_ran() { MODEL_GATES_RUN=$((MODEL_GATES_RUN+1)); }

# Host-drift guard (#526): this WSL2 box has day-level "depressed host" states where decode
# reads 8-15% low despite full methodology (host/driver state, not code). Samples GPU
# clocks/power during the decode bench; a regression coinciding with the depressed-host
# signature degrades FAIL->WARN instead of a false positive.
# Depressed: mem-clock median < 13801 MHz, OR power max < 400W, OR SM-clock median < 2000MHz
# (healthy decode is ~2850MHz sustained). First 2 samples dropped (SM ramps ~1s at bench start);
# a run with only 1-2 samples can't drop the ramp and is treated as no-data (fails open: plain
# FAIL). Fail-open if nvidia-smi is missing: sampler no-ops, no degradation logic kicks in.
GPU_DRIFT_MEM_FLOOR=13801   # mem clock (MHz) at/above which the host is healthy
GPU_DRIFT_POWER_FLOOR=400   # power (W) max below which the host is depressed
GPU_DRIFT_SM_FLOOR=2000     # SM clock (MHz) median below which the host is depressed
_SAMPLE_FILE=""
_SAMPLE_PID=""

# Start a background sampler writing "sm,mem,power" CSV rows every 1s.
# No-op (leaves _SAMPLE_PID empty) if nvidia-smi can't be queried.
gpu_sample_start() {
    _SAMPLE_FILE=""; _SAMPLE_PID=""
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw \
        --format=csv,noheader,nounits >/dev/null 2>&1 || return 0
    _SAMPLE_FILE=$(mktemp)
    ( while true; do
        nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw \
            --format=csv,noheader,nounits 2>/dev/null | head -1
        sleep 1
      done ) >>"$_SAMPLE_FILE" 2>/dev/null &
    _SAMPLE_PID=$!
}

# Stop the sampler and classify the run. Sets globals:
#   GPU_DRIFT_DEPRESSED = 0|1
#   GPU_DRIFT_DESC      = human-readable "mem=… power=…" summary ("" if no data)
gpu_sample_stop() {
    GPU_DRIFT_DEPRESSED=0
    GPU_DRIFT_DESC=""
    [ -n "$_SAMPLE_PID" ] && kill "$_SAMPLE_PID" >/dev/null 2>&1
    [ -n "$_SAMPLE_PID" ] && wait "$_SAMPLE_PID" 2>/dev/null
    [ -n "$_SAMPLE_FILE" ] && [ -s "$_SAMPLE_FILE" ] || { _cleanup_sample; return 0; }
    # Drop the first 2 samples (clock-ramp cold-start), then aggregate:
    # median mem clock + max power over the steady portion of the run.
    read -r MEM_MED PWR_MAX SM_MED N < <(awk -F, '
        { gsub(/ /,""); n++; sm[n]=$1+0; mem[n]=$2+0; pwr[n]=$3+0 }
        END {
            # n<=2 is too short to drop the ~1s cold-ramp samples: classify as
            # no-data (N=0) so the gate fails open (plain FAIL on regression),
            # never letting cold-ramp low-mem samples force a depressed WARN.
            if (n <= 2) { print 0, 0, 0, 0; exit }
            start = 3; cnt = 0; pmax = 0;
            for (i = start; i <= n; i++) {
                m[++cnt] = mem[i]; sm2[cnt] = sm[i];
                if (pwr[i] > pmax) pmax = pwr[i];
            }
            if (cnt == 0) { print 0, 0, 0, 0; exit }
            # medians of m[1..cnt] and sm2[1..cnt]
            for (a = 1; a <= cnt; a++) for (b = a+1; b <= cnt; b++) {
                if (m[b] < m[a]) { t=m[a]; m[a]=m[b]; m[b]=t }
                if (sm2[b] < sm2[a]) { t=sm2[a]; sm2[a]=sm2[b]; sm2[b]=t }
            }
            med = (cnt % 2) ? m[(cnt+1)/2] : (m[cnt/2] + m[cnt/2+1]) / 2;
            smmed = (cnt % 2) ? sm2[(cnt+1)/2] : (sm2[cnt/2] + sm2[cnt/2+1]) / 2;
            printf "%.0f %.0f %.0f %d\n", med, pmax, smmed, cnt;
        }' "$_SAMPLE_FILE")
    _cleanup_sample
    [ "${N:-0}" -gt 0 ] || return 0
    GPU_DRIFT_DESC="sm=${SM_MED}MHz(med) mem=${MEM_MED}MHz(med) power=${PWR_MAX}W(max) n=${N}"
    if [ "$MEM_MED" -lt "$GPU_DRIFT_MEM_FLOOR" ] || [ "$PWR_MAX" -lt "$GPU_DRIFT_POWER_FLOOR" ] ||
       [ "$SM_MED" -lt "$GPU_DRIFT_SM_FLOOR" ]; then
        GPU_DRIFT_DEPRESSED=1
    fi
}

_cleanup_sample() {
    [ -n "$_SAMPLE_FILE" ] && rm -f "$_SAMPLE_FILE"
    _SAMPLE_FILE=""; _SAMPLE_PID=""
}

# Report a decode regression, degrading FAIL→WARN under the depressed-host
# signature (#526). $1 = context label for the message.
decode_regression() {
    local ctx="$1"
    if [ "${GPU_DRIFT_DEPRESSED:-0}" = "1" ]; then
        warn "$ctx: depressed-host signature ($GPU_DRIFT_DESC) — decode delta not attributable to code, FAIL degraded to WARN (#526)"
    else
        fail "$ctx"
    fi
}

# Docker-only host (no cmake, no build/ dir): run the canonical Docker build, then exit early;
# the test/perf/smoke gates below need host build artifacts with no clean path from here.
# Override with IMP_VERIFY_SKIP_BUILD=1 if cmake-on-host is preferred.
if [ "${IMP_VERIFY_SKIP_BUILD:-0}" != "1" ] && ! command -v cmake >/dev/null 2>&1; then
    section "build (docker — host has no cmake)"
    if make build >/tmp/imp_verify_build.log 2>&1; then
        pass "docker build"
    else
        fail "docker build (see /tmp/imp_verify_build.log)"
        tail -20 /tmp/imp_verify_build.log
        exit 1
    fi
    section "remaining gates (skipped — Docker-only host)"
    skip "tests / perf / smoke require host build artefacts; run 'make test-gpu'"
    skip "and 'make verify' inside Docker manually for the full pre-merge gate"
    exit 0
fi

# Every GPU-touching gate below resolves its checkpoint under $MODELS and degrades to SKIP
# when absent; with the directory missing outright, everything skips and the summary used to
# print OK anyway. models/ is a gitignored symlink farm present only in the main checkout, so a
# fresh worktree produced a green pre-push gate that tested nothing.
case "$MODELS" in
    /*) MODELS_ABS="$MODELS";        MODELS_IS_RELATIVE=0 ;;
    *)  MODELS_ABS="$ROOT/$MODELS";  MODELS_IS_RELATIVE=1 ;;
esac
if [ ! -d "$MODELS_ABS" ]; then
    section "models"
    fail "model directory not found: $MODELS_ABS"
    if [ "${IMP_VERIFY_IN_DOCKER:-0}" = "1" ] && [ "$MODELS_IS_RELATIVE" = "1" ]; then
        echo "  ($ROOT is where this container has the repo mounted, so the"
        echo "   missing directory is '$MODELS/' in the checkout you ran this from)"
    fi
    echo "  perf, peak VRAM, graphs ON/OFF and the smoke prompts all read their"
    echo "  checkpoints from there, so this run would have measured nothing."
    echo "  Fix on the host, from the repo root, with either of:"
    echo "    ln -s \"\$HOME/models\" models"
    echo "    IMP_VERIFY_MODELS=\"\$HOME/models\" make verify-fast"
    echo
    echo "${RED}=== verify $MODE: $FAIL failure(s) ===${RST} (started $VERIFY_T_START, ended $(date -u +%H:%M:%SZ))"
    exit 1
fi

# -------------------------------------------------------------------- 1. build
section "build"
if [ "${IMP_VERIFY_SKIP_BUILD:-0}" = "1" ]; then
    skip "build (IMP_VERIFY_SKIP_BUILD=1)"
elif [ ! -d build ]; then
    fail "no build/ directory — run 'cmake -B build -DCMAKE_BUILD_TYPE=Release' first"
else
    if cmake --build build -j"$(nproc)" >/tmp/imp_verify_build.log 2>&1; then
        pass "incremental build"
    else
        fail "build (see /tmp/imp_verify_build.log)"
        tail -20 /tmp/imp_verify_build.log
        exit 1
    fi
fi

# -------------------------------------------------------------------- 2. tests
section "tests"
if [ ! -x "$TESTS_BIN" ]; then
    fail "$TESTS_BIN not found"
else
    if [ "$MODE" = "fast" ]; then
        # VramBudgetReserve and ForwardPassTest are SKIP_IF_NO_CUDA, so CI structurally cannot run
        # them; this pre-push gate is the only place that can (three VramBudgetReserve tests sat red
        # for three PRs unnoticed, AUDIT B63). DecodeLogitsInvariantToBatchComposition (#1314) is the
        # only assert that a sequence's logits don't depend on its batch neighbours.
        # `*Attention*` matched a renamed-away suite for four months and gtest reported success (zero
        # attention tests ran, #1586); check_verify_filter.sh now fails on any pattern matching nothing.
        # `*Attention*` covers paged decode only, not FMHA prefill; default-path FA2 fixtures
        # (FmhaFA2Prefill: 54 shape x variant rows, the Dense2Cta rows included since the host
        # reference runs one thread per head) are added by name. Left out on purpose (run via
        # make test-gpu): FmhaSm120Test (legacy tier).
        FILTER="TensorTest.*:GgufLoaderTest.*:Tokenizer*:ChatTemplate*:KVCache*:GemmTest.*:FP8GemmTest.*:SamplingTest.*:SoftmaxTest.*:*Attention*:VramBudget*:ForwardPassTest.*:*FmhaFA2Prefill*:FmhaHd512Test.*"
        if "$TESTS_BIN" --gtest_filter="$FILTER" >/tmp/imp_verify_tests.log 2>&1; then
            pass "fast gtest filter"
        else
            fail "gtest (see /tmp/imp_verify_tests.log)"
            tail -30 /tmp/imp_verify_tests.log
        fi
    else
        if "$TESTS_BIN" >/tmp/imp_verify_tests.log 2>&1; then
            pass "full gtest suite"
        else
            fail "gtest (see /tmp/imp_verify_tests.log)"
            grep -E "FAIL|fatal" /tmp/imp_verify_tests.log | head -20
        fi

        # test-e2e unit/gpu lane-split guard (R5/#580): the unit lane is a gtest_filter, so a rename
        # could silently move a CPU test into the GPU lane. Asserts the filter resolves to the frozen
        # CPU set. Fail-open: skips cleanly if the binary or script isn't locatable.
        _E2E_BIN="$(dirname "$TESTS_BIN")/test-e2e"
        # DUPLICATE of _unit_e2e_filter in CMakeLists.txt, kept in sync: can't source CMake variables
        # here (container path has no configured build/ dir). Went stale for nine days after #1795
        # before anything diffed it (AUDIT_ARCH_2026 I-3); check_lane_filter_copy.sh now diffs the two
        # literals in the CPU lane.
        _LANE_FILTER="BatchBuilderTest.*:SchedulerTest.*:RequestTest.*:EndToEndTest.*:StoragePlanner.*:WeightRegistryPreservation.*:StubModelTest.LoadStubModel:StubModelTest.TokenizeStub"
        if [ -x "$_E2E_BIN" ] && [ -x scripts/check_e2e_lane_split.sh ]; then
            if scripts/check_e2e_lane_split.sh "$_E2E_BIN" "$_LANE_FILTER" >/tmp/imp_verify_lane.log 2>&1; then
                pass "e2e unit/gpu lane split"
            else
                fail "e2e lane split (see /tmp/imp_verify_lane.log)"
                cat /tmp/imp_verify_lane.log
            fi
        else
            skip "e2e lane-split guard (test-e2e or guard script not found)"
        fi
    fi
fi

# --------------------------------------------------------------------- 3. perf
section "perf vs baseline"

# Age/provenance of the perf pin (#1624): AGENTS.md/BENCHMARKING.md both say a comparison is
# only meaningful within one session on one host, so a pin measured weeks earlier is comparing
# across a distance the gate can't see. Warning, not a failure: a stale pin still catches a
# 30% regression, and failing on a calendar date would train people to regenerate it just to
# silence the warning.
# 90 days, not 30 (AUDIT_ARCH_2026 H-9): 30 fired on every run for a month and carried nothing.
# The paired arm (make verify-ab) now measures cross-session drift directly; this single arm is
# the coarse net.
if [ -f "$BASELINE" ]; then
    _pin_ts=$(grep -oE '"timestamp"[[:space:]]*:[[:space:]]*"[^"]*"' "$BASELINE" |
              head -1 | sed 's/.*"\([^"]*\)"$/\1/')
    if [ -n "$_pin_ts" ]; then
        _pin_epoch=$(date -u -d "$_pin_ts" +%s 2>/dev/null || echo "")
        _now_epoch=$(date -u +%s)
        if [ -n "$_pin_epoch" ]; then
            _age_days=$(( (_now_epoch - _pin_epoch) / 86400 ))
            _pin_model=$(grep -oE '"model"[[:space:]]*:[[:space:]]*"[^"]*"' "$BASELINE" |
                         head -1 | sed 's/.*"\([^"]*\)"$/\1/')
            echo "  pin: $_pin_ts (${_age_days} days old), model $_pin_model"
            if [ "$_age_days" -gt 90 ]; then
                echo "  WARNING: the baseline is ${_age_days} days old. The measurement contract"
                echo "           (AGENTS.md) is single-session; host drift over that span is larger"
                echo "           than this gate can distinguish from a code change. The paired arm"
                echo "           (make verify-ab) is the instrument for that; re-pin with"
                echo "           scripts/gen_perf_baseline.sh on a day whose numbers are trusted."
            fi
        fi
    fi
fi

if [ "${IMP_VERIFY_SKIP_PERF:-0}" = "1" ]; then
    skip "perf gate (IMP_VERIFY_SKIP_PERF=1)"
elif [ ! -f "$BASELINE" ]; then
    skip "no $BASELINE — run scripts/gen_perf_baseline.sh to create one"
elif [ ! -x "$BIN" ]; then
    fail "$BIN not found"
elif ! command -v jq >/dev/null 2>&1; then
    skip "jq not installed (needed to parse $BASELINE)"
else
    # Detects baseline schema version (R4/#579): all three baselines carry schema_version
    # ("legacy-v1"|"multi-model-v1"). Falls back to the historical numeric .version (multi-model==1)
    # for an older/regenerated file that still lacks schema_version.
    BL_SCHEMA=$(jq -r '.schema_version // empty' "$BASELINE")
    BL_VERSION=$(jq -r '.version // 0' "$BASELINE")

    if [ "$BL_SCHEMA" = "multi-model-v1" ] || [ "$BL_VERSION" = "1" ]; then
        # ---- Multi-model v1 schema ----
        DEC_THR=$(jq -r '.regression_thresholds.decode_pct' "$BASELINE")
        PRE_THR=$(jq -r '.regression_thresholds.prefill_pct' "$BASELINE")
        BL_CHUNK=$(jq -r '.prefill_chunk_size // 0' "$BASELINE")
        REPS=3
        BENCH_CHUNK="${CHUNK_SIZE:-$BL_CHUNK}"
        ANY_MEASURED=0
        # Iterate over every model entry in the JSON
        while IFS= read -r BL_MODEL; do
            BL_TG=$(jq -r ".models[\"$BL_MODEL\"].tg256" "$BASELINE")
            BL_PP=$(jq -r ".models[\"$BL_MODEL\"].pp512" "$BASELINE")
            MODEL_PATH="$MODELS/$BL_MODEL"
            if [ ! -e "$MODEL_PATH" ]; then
                skip "  skip $BL_MODEL (not present)"
                continue
            fi
            ANY_MEASURED=1
            model_gate_ran
            ERR=$(mktemp)
            gpu_sample_start
            OUT=$(mktemp)
            "$BIN" --model "$MODEL_PATH" --bench --bench-pp 512 --bench-reps $REPS \
                  --prefill-chunk-size "$BENCH_CHUNK" --max-tokens 256 --temperature 0 --json \
                  --set speculative.ngram=false >"$OUT" 2>"$ERR"
            BENCH_RC=$?  # non-zero = a failed rep, no JSON (AUDIT_UNCOVERED C-2)
            gpu_sample_stop
            PP=$(jq -er '.prefill_tps // empty' "$OUT" 2>/dev/null || true)
            TG=$(jq -er '.decode_tps // empty' "$OUT" 2>/dev/null || true)
            rm -f "$OUT"
            if [ "$BENCH_RC" -ne 0 ] || [ -z "$PP" ] || [ -z "$TG" ]; then
                fail "$BL_MODEL: bench exited $BENCH_RC, no numbers (see $ERR)"
                tail -10 "$ERR"
            else
                rm -f "$ERR"
                DEC_DELTA=$(awk -v cur="$TG" -v base="$BL_TG" 'BEGIN{printf "%.2f", (cur-base)/base*100}')
                PRE_DELTA=$(awk -v cur="$PP" -v base="$BL_PP" 'BEGIN{printf "%.2f", (cur-base)/base*100}')
                DEC_REG=$(awk -v d="$DEC_DELTA" -v t="$DEC_THR" 'BEGIN{print (-d > t) ? 1 : 0}')
                PRE_REG=$(awk -v d="$PRE_DELTA" -v t="$PRE_THR" 'BEGIN{print (-d > t) ? 1 : 0}')
                printf "  %-42s  tg256=%7.2f (base %7.2f, %+.1f%%)  pp512=%7.1f (base %7.1f, %+.1f%%)\n" \
                    "$BL_MODEL" "$TG" "$BL_TG" "$DEC_DELTA" "$PP" "$BL_PP" "$PRE_DELTA"
                [ -n "${GPU_DRIFT_DESC:-}" ] && echo "    GPU during bench: $GPU_DRIFT_DESC"
                if [ "$DEC_REG" = "1" ]; then
                    decode_regression "$BL_MODEL: decode regression > ${DEC_THR}%"
                else
                    pass "$BL_MODEL: decode within ${DEC_THR}% threshold"
                fi
                if [ "$PRE_REG" = "1" ]; then
                    echo "${YLW}WARN${RST} $BL_MODEL: prefill regression > ${PRE_THR}% (cuBLAS variance is common)"
                fi
            fi
        done < <(jq -r '.models | keys[]' "$BASELINE")
        if [ "$ANY_MEASURED" = "0" ]; then
            skip "no baseline models found in $MODELS/"
        fi
    else
        # ---- Legacy schema (perf_baseline.json) ----
        BL_MODEL=$(jq -r '.model' "$BASELINE")
        BL_TG=$(jq -r '.metrics.decode_tps.tg128' "$BASELINE")
        BL_PP=$(jq -r '.metrics.prefill_tps.pp512' "$BASELINE")
        DEC_THR=$(jq -r '.thresholds.decode_regression_pct' "$BASELINE")
        PRE_THR=$(jq -r '.thresholds.prefill_regression_pct' "$BASELINE")
        MODEL_PATH="$MODELS/$BL_MODEL"

        if [ ! -e "$MODEL_PATH" ]; then
            skip "baseline model $MODEL_PATH not present"
        else
            model_gate_ran
            REPS=3
            ERR=$(mktemp)
            # --prefill-chunk-size 0 forces single-chunk prefill so the baseline stays apples-to-apples.
            # speculative.ngram=false: the bench prompt is self-repetitive (~99.9% draft accept), so
            # spec-ON would measure the batched verify GEMMs instead (restart-volatile, ~11% swing).
            # MEDIAN OVER INDEPENDENT PROCESSES, not one shot: --bench-reps averages WITHIN a process and
            # can't see between-process variance (cuBLASLt heuristic reselection, allocator layout, clock
            # state). Between-process spread measured up to ~4% against a 3% threshold, so a single-shot
            # gate reports its own noise. The median drops single-run outliers but does NOT flatten
            # hours-scale host drift; the spread is printed so a wide one reads as "host moved", not "diff
            # regressed".
            TRIALS="${IMP_VERIFY_TRIALS:-3}"
            TG_ALL=""; PP_ALL=""; BAD_TRIALS=""
            gpu_sample_start
            for _t in $(seq 1 "$TRIALS"); do
                OUT=$(mktemp)
                "$BIN" --model "$MODEL_PATH" --bench --bench-pp 512 --bench-reps $REPS \
                      --prefill-chunk-size "${CHUNK_SIZE}" --max-tokens 128 --temperature 0 --json \
                      --set speculative.ngram=false >"$OUT" 2>"$ERR"
                # A failed rep exits non-zero with no JSON (AUDIT_UNCOVERED C-2): fail, never a smaller median.
                _rc=$?
                if [ "$_rc" -ne 0 ]; then BAD_TRIALS="$BAD_TRIALS $_t:rc=$_rc"; tail -5 "$ERR"; fi
                _tg=$(jq -er '.decode_tps // empty' "$OUT" 2>/dev/null || true)
                _pp=$(jq -er '.prefill_tps // empty' "$OUT" 2>/dev/null || true)
                rm -f "$OUT"
                [ -n "$_tg" ] && TG_ALL="$TG_ALL$_tg\n"
                [ -n "$_pp" ] && PP_ALL="$PP_ALL$_pp\n"
            done
            gpu_sample_stop
            median() { printf '%b' "$1" | grep -v '^$' | sort -n | awk '{a[NR]=$1} END{if(NR==0)exit 1; print (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2}'; }
            spread() { printf '%b' "$1" | grep -v '^$' | sort -n | awk '{a[NR]=$1} END{if(NR<2)exit 0; printf "%.2f", (a[NR]-a[1])/a[1]*100}'; }
            # Numbers come from --bench --json (#1583), not regexed out of the stderr table (whose paren
            # spacing varies with magnitude and was undocumented, load-bearing formatting). An empty
            # capture there used to produce a median over fewer samples than the header claimed.
            PP=$(median "$PP_ALL" || true)
            TG=$(median "$TG_ALL" || true)
            TG_SPREAD=$(spread "$TG_ALL")
            if [ -n "$BAD_TRIALS" ]; then
                fail "bench trial(s) exited non-zero:$BAD_TRIALS (see $ERR)"
            elif [ -z "$PP" ] || [ -z "$TG" ]; then
                fail "could not parse bench output (see $ERR)"
                tail -15 "$ERR"
            else
                rm -f "$ERR"
                DEC_DELTA=$(awk -v cur="$TG" -v base="$BL_TG" 'BEGIN{printf "%.2f", (cur-base)/base*100}')
                PRE_DELTA=$(awk -v cur="$PP" -v base="$BL_PP" 'BEGIN{printf "%.2f", (cur-base)/base*100}')
                DEC_REG=$(awk -v d="$DEC_DELTA" -v t="$DEC_THR" 'BEGIN{print (-d > t) ? 1 : 0}')
                PRE_REG=$(awk -v d="$PRE_DELTA" -v t="$PRE_THR" 'BEGIN{print (-d > t) ? 1 : 0}')

                if [ "$TRIALS" -gt 1 ]; then
                    printf "  perf gate: median of %s independent runs (spread %s%%)\n" "$TRIALS" \
                           "${TG_SPREAD:-n/a}"
                fi
                printf "  decode  tg128 = %7.2f tok/s  (baseline %7.2f, delta %+s%%)\n" "$TG" "$BL_TG" "$DEC_DELTA"
                printf "  prefill pp512 = %7.2f tok/s  (baseline %7.2f, delta %+s%%)\n" "$PP" "$BL_PP" "$PRE_DELTA"
                [ -n "${GPU_DRIFT_DESC:-}" ] && echo "  GPU during bench: $GPU_DRIFT_DESC"

                if [ "$DEC_REG" = "1" ]; then
                    decode_regression "decode regression > ${DEC_THR}%  (if expected: ./scripts/gen_perf_baseline.sh $MODEL_PATH)"
                else
                    pass "decode within ${DEC_THR}% threshold"
                fi
                if [ "$PRE_REG" = "1" ]; then
                    # prefill is noisy (cuBLAS autotuning), warn only
                    echo "${YLW}WARN${RST} prefill regression > ${PRE_THR}% (often cuBLAS variance, not real)"
                else
                    pass "prefill within ${PRE_THR}% threshold"
                fi

                # Long-context prefill (single-chunk FA2), pp4096..pp65536: crosses the cuBLAS->FMHA threshold
                # to exercise the register-resident FA2 kernel (attention.fmha_fa2=on default). Guards the FA2
                # prefill win and the #1022 32K-64K TTFT band. Warn-only: large-context prefill is stable
                # (<0.5% cross-restart at 32K) unlike pp512's cuBLAS-algo jitter. Lengths past model ctx or
                # the
                # 70K bench ceiling have no baseline key and are skipped.
                for PPLEN in 4096 8192 16384 32768 65536; do
                    BL_PP=$(jq -r ".metrics.prefill_tps.pp${PPLEN} // empty" "$BASELINE")
                    [ -z "$BL_PP" ] && continue
                    ERR2=$(mktemp)
                    OUT2=$(mktemp)
                    "$BIN" --model "$MODEL_PATH" --bench --bench-pp "$PPLEN" --bench-reps $REPS \
                          --prefill-chunk-size 0 --max-tokens 1 --temperature 0 --max-seq-len 70000 \
                          --json >"$OUT2" 2>"$ERR2"
                    PP_RC=$?
                    PPTPS=$(jq -er '.prefill_tps // empty' "$OUT2" 2>/dev/null || true)
                    rm -f "$ERR2" "$OUT2"
                    # A length with a baseline key that fails to run is a finding, not a silent skip.
                    if [ "$PP_RC" -ne 0 ]; then warn "long-ctx prefill pp${PPLEN}: bench exited $PP_RC, not evaluated"; continue; fi
                    [ -z "$PPTPS" ] && continue
                    PP_DELTA=$(awk -v cur="$PPTPS" -v base="$BL_PP" 'BEGIN{printf "%.2f", (cur-base)/base*100}')
                    PP_REG=$(awk -v d="$PP_DELTA" -v t="$PRE_THR" 'BEGIN{print (-d > t) ? 1 : 0}')
                    printf "  prefill pp%-5s= %7.2f tok/s  (baseline %7.2f, delta %+s%%, FA2)\n" "$PPLEN" "$PPTPS" "$BL_PP" "$PP_DELTA"
                    if [ "$PP_REG" = "1" ]; then
                        echo "${YLW}WARN${RST} long-ctx prefill (pp${PPLEN}/FA2) regression > ${PRE_THR}% — check attention.fmha_fa2"
                    else
                        pass "long-ctx prefill (pp${PPLEN}/FA2) within ${PRE_THR}% threshold"
                    fi
                done
            fi
        fi
    fi
fi

# Peak-VRAM gate (memory acceptance criterion 8): the baseline carried a memory_mb block and a
# vram_increase_pct threshold that nothing ever read; peak VRAM creeps silently until a model
# stops fitting (#1103, 7x decode cost).
# Gated on own_peak, NOT device peak_used: device-used also carries the CUDA primary context
# (~1.7 GiB) and any neighbour process. own_peak comes from the VRAM audit table every run prints
# at shutdown; its own short bench keeps the perf bench a separate process.
section "peak VRAM vs baseline"
if [ "${IMP_VERIFY_SKIP_VRAM:-0}" = "1" ]; then
    skip "peak-VRAM gate (IMP_VERIFY_SKIP_VRAM=1)"
elif [ ! -f "$BASELINE" ] || ! command -v jq >/dev/null 2>&1; then
    skip "peak-VRAM gate (no baseline or no jq)"
else
    # MODEL_PATH is set inside the perf gate above, which IMP_VERIFY_SKIP_PERF=1 skips entirely;
    # referencing it unguarded killed the script under `set -u`. Resolved here instead so this gate
    # stands on its own regardless of whether the perf gate ran.
    VRAM_MODEL=$(jq -r '.model // empty' "$BASELINE")
    VRAM_MODEL_PATH="$MODELS/$VRAM_MODEL"
    if [ -z "$VRAM_MODEL" ] || [ ! -x "$BIN" ] || [ ! -e "$VRAM_MODEL_PATH" ]; then
        skip "peak-VRAM gate (binary or model missing)"
        BL_VRAM=""
    else
        BL_VRAM=$(jq -r '.metrics.memory_mb.own_peak_mb // empty' "$BASELINE")
    fi
    VRAM_THR=$(jq -r '.thresholds.vram_increase_pct // 10' "$BASELINE")
    if [ -z "$BL_VRAM" ] && [ -n "$VRAM_MODEL" ] && [ -x "$BIN" ] && [ -e "$VRAM_MODEL_PATH" ]; then
        skip "no .metrics.memory_mb.own_peak_mb in $BASELINE — run scripts/gen_perf_baseline.sh"
    elif [ -z "$BL_VRAM" ]; then
        :  # already reported above
    else
        model_gate_ran
        ERR_V=$(mktemp)
        # BOTH streams: imp's INFO logs (VRAM audit table) go to STDOUT, only bench result lines go to
        # stderr. Capturing stderr alone, correct for the perf gate's own numbers, yields nothing here.
        "$BIN" --model "$VRAM_MODEL_PATH" --bench --bench-pp 128 --bench-reps 1 --max-tokens 8 \
              --temperature 0 --set speculative.ngram=false \
              >"$ERR_V" 2>&1
        VRAM_RC=$?
        OWN_PEAK=$(grep -oP 'own_peak=\K[0-9]+' "$ERR_V" | tail -1)
        if [ "$VRAM_RC" -ne 0 ]; then
            fail "VRAM bench exited $VRAM_RC (a failed rep): peak of an aborted run not compared"
            tail -5 "$ERR_V"
        elif [ -z "$OWN_PEAK" ]; then
            warn "could not read own_peak from the VRAM audit table — gate not evaluated"
        else
            DELTA=$(awk -v a="$OWN_PEAK" -v b="$BL_VRAM" 'BEGIN{printf "%.2f", (a-b)/b*100}')
            echo "  own peak VRAM = $OWN_PEAK MiB  (baseline $BL_VRAM, delta ${DELTA}%)"
            OVER=$(awk -v d="$DELTA" -v t="$VRAM_THR" 'BEGIN{print (d>t)?1:0}')
            if [ "$OVER" = "1" ]; then
                fail "peak VRAM grew more than ${VRAM_THR}% over the baseline"
            else
                pass "peak VRAM within ${VRAM_THR}% of baseline"
            fi
        fi
        rm -f "$ERR_V"
    fi
fi

# Quantization / numerics drift gate (roadmap row 45): deterministic teacher-forced PPL of the
# baseline model on tools/analysis/ppl_corpus_45k.txt against the pinned value. Deterministic mode
# makes the NLL bit-stable run to run, so a move beyond thresholds.ppl_drift_pct is a numerics
# change, not noise; an intentional one re-pins via scripts/gen_perf_baseline.sh.
section "PPL drift vs baseline"
DRIFT_CORPUS="tools/analysis/ppl_corpus_45k.txt"
if [ "${IMP_VERIFY_SKIP_DRIFT:-0}" = "1" ]; then
    skip "PPL drift gate (IMP_VERIFY_SKIP_DRIFT=1)"
elif [ ! -f "$BASELINE" ] || ! command -v jq >/dev/null 2>&1 || [ ! -f "$DRIFT_CORPUS" ]; then
    skip "PPL drift gate (no baseline, jq or corpus)"
else
    BL_PPL=$(jq -r '.metrics.quality.ppl_corpus_45k // empty' "$BASELINE")
    PPL_THR=$(jq -r '.thresholds.ppl_drift_pct // 0.5' "$BASELINE")
    DRIFT_MODEL_PATH="$MODELS/$(jq -r '.model // empty' "$BASELINE")"
    if [ -z "$BL_PPL" ]; then
        skip "no .metrics.quality.ppl_corpus_45k in $BASELINE — run scripts/gen_perf_baseline.sh"
    elif [ ! -x "$BIN" ] || [ ! -e "$DRIFT_MODEL_PATH" ]; then
        skip "PPL drift gate (binary or model missing)"
    else
        model_gate_ran
        PPL=$("$BIN" --model "$DRIFT_MODEL_PATH" --perplexity "$DRIFT_CORPUS" --set runtime.deterministic=true \
              2>&1 | grep -oP '^perplexity: \K[0-9.]+' | tail -1)
        if [ -z "$PPL" ]; then
            fail "PPL drift gate: no perplexity line from $BIN"
        else
            DELTA=$(awk -v a="$PPL" -v b="$BL_PPL" 'BEGIN{printf "%.3f", (a-b)/b*100}')
            echo "  PPL ppl_corpus_45k = $PPL  (baseline $BL_PPL, delta ${DELTA}%)"
            if awk -v d="$DELTA" -v t="$PPL_THR" 'BEGIN{exit !(d > t || d < -t)}'; then
                fail "PPL drifted more than ${PPL_THR}% from the baseline"
            else
                pass "PPL within ${PPL_THR}% of baseline"
            fi
        fi
        # runtime.deterministic declines APA, so the gate above never sees it: same corpus with APA on
        # every chunk of >= 256 rows (apa_min_kv 0). Qwen3-8B Q8_0: 10.7489 vs FA2 10.7522.
        APA_PPL=$("$BIN" --model "$DRIFT_MODEL_PATH" --perplexity "$DRIFT_CORPUS" --set attention.apa_min_kv=0 \
                  2>&1 | grep -oP '^perplexity: \K[0-9.]+' | tail -1)
        APA_THR=$(jq -r '.thresholds.apa_ppl_pct // 0.2' "$BASELINE")
        if [ -z "$APA_PPL" ]; then
            fail "APA PPL gate: no perplexity line from $BIN"
        else
            DELTA=$(awk -v a="$APA_PPL" -v b="$BL_PPL" 'BEGIN{printf "%.3f", (a-b)/b*100}')
            echo "  PPL ppl_corpus_45k, APA = $APA_PPL  (baseline $BL_PPL, delta ${DELTA}%)"
            if awk -v d="$DELTA" -v t="$APA_THR" 'BEGIN{exit !(d > t || d < -t)}'; then
                fail "APA PPL differs more than ${APA_THR}% from the baseline"
            else
                pass "APA PPL within ${APA_THR}% of baseline"
            fi
        fi
    fi
fi

# CUDA-graph decode gate: catches a PR that silently breaks graph capture (host sync inside the
# region, malloc on the hot path, an eligibility rule that never captures). Evidence is the replay
# counter imp-cli --bench prints ("tg decode graph replays: N of M steps", Engine::
# decode_graph_replays): graphs ON must serve >= 90 % of the timed decode steps, graphs OFF exactly
# 0 (the counter's control). The ON/OFF tok/s ratio is printed, not gated: launch cost made it
# 2.64x on WSL2/WDDM (v0.34.0), native Linux reads 1.012-1.024x on healthy builds, no floor
# separates that from a full eager fallback (~1.0x). Skipped by IMP_VERIFY_SKIP_GRAPHS=1.
section "graphs decode gate (replay counter)"
if [ "${IMP_VERIFY_SKIP_GRAPHS:-0}" = "1" ]; then
    skip "graphs gate (IMP_VERIFY_SKIP_GRAPHS=1)"
elif [ ! -f "$BIN" ]; then
    skip "graphs gate requires host build artefacts"
else
    GRAPHS_MODEL="${IMP_VERIFY_GRAPHS_MODEL:-Qwen3-8B-NVFP4-cortecs}"
    GRAPHS_MODEL_PATH="$MODELS/$GRAPHS_MODEL"
    if [ ! -e "$GRAPHS_MODEL_PATH" ]; then
        skip "graphs gate model $GRAPHS_MODEL_PATH not present"
    else
        model_gate_ran
        ERR_NG=$(mktemp); ERR_G=$(mktemp)
        "$BIN" --model "$GRAPHS_MODEL_PATH" --bench --bench-pp 256 --bench-reps 2 \
              --max-tokens 256 --temperature 0 --no-cuda-graphs \
              --set speculative.ngram=false >/dev/null 2>"$ERR_NG"
        "$BIN" --model "$GRAPHS_MODEL_PATH" --bench --bench-pp 256 --bench-reps 2 \
              --max-tokens 256 --temperature 0 \
              --set speculative.ngram=false >/dev/null 2>"$ERR_G"
        TG_NG=$(grep -oP '^tg\s+256\s.*\(\s*\K[0-9.]+(?=\s+tok/s)' "$ERR_NG" | head -1)
        TG_G=$(grep -oP '^tg\s+256\s.*\(\s*\K[0-9.]+(?=\s+tok/s)' "$ERR_G" | head -1)
        REP_NG=""; STEPS_NG=""; REP_G=""; STEPS_G=""
        read -r REP_NG STEPS_NG < <(grep -oP '^tg decode graph replays: \K[0-9]+ of [0-9]+' "$ERR_NG" | sed "s/ of / /") || true
        read -r REP_G STEPS_G < <(grep -oP '^tg decode graph replays: \K[0-9]+ of [0-9]+' "$ERR_G" | sed "s/ of / /") || true
        if [ -z "$TG_NG" ] || [ -z "$TG_G" ] || [ -z "$REP_NG" ] || [ -z "$REP_G" ]; then
            fail "could not parse graphs bench output (tg tok/s or replay counter)"
            echo "  no-graphs stderr tail:"; tail -8 "$ERR_NG"
            echo "  graphs stderr tail:";    tail -8 "$ERR_G"
        else
            SPEEDUP=$(awk -v g="$TG_G" -v ng="$TG_NG" 'BEGIN{printf "%.3f", g/ng}')
            printf "  graphs OFF tg256 = %7.2f tok/s, %s of %s steps replayed\n" "$TG_NG" "$REP_NG" "$STEPS_NG"
            printf "  graphs ON  tg256 = %7.2f tok/s, %s of %s steps replayed (%.2fx, info only)\n" \
                   "$TG_G" "$REP_G" "$STEPS_G" "$SPEEDUP"
            CAPTURE_ERR=$(grep -cE 'CudaGraphRunner: (capture failed|forward threw during capture)' "$ERR_G" || true)
            ENOUGH=$(awk -v r="$REP_G" -v s="$STEPS_G" 'BEGIN{print (s > 0 && r * 10 >= s * 9) ? 1 : 0}')
            if [ "$REP_NG" != "0" ]; then
                fail "graphs OFF replayed $REP_NG of $STEPS_NG decode steps: the replay counter is not honest"
            elif [ "$CAPTURE_ERR" != "0" ]; then
                fail "graph capture failed ($CAPTURE_ERR CudaGraphRunner error line(s)), decode fell back to eager"
            elif [ "$ENOUGH" != "1" ]; then
                fail "graph capture broken: graphs ON replayed $REP_G of $STEPS_G decode steps (< 90 %): \
look for new host syncs / cudaMalloc on the decode hot path"
            else
                pass "graphs ON replayed $REP_G of $STEPS_G decode steps, OFF 0"
            fi
        fi
        rm -f "$ERR_NG" "$ERR_G"
    fi
fi

# Server-side throughput gate (roadmap row 44): the perf gate above benches imp-cli; this boots
# imp-server on the baseline model and streams 8 concurrent 128-token chats (scripts/server_bench.sh),
# so a regression in the SSE writer, admission or batched decode shows up per request.
section "server throughput vs baseline"
if [ "${IMP_VERIFY_SKIP_SERVER:-0}" = "1" ]; then
    skip "server gate (IMP_VERIFY_SKIP_SERVER=1)"
elif [ ! -f "$BASELINE" ] || ! command -v jq >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
    skip "server gate (no baseline, jq or curl)"
else
    BL_SRV=$(jq -r '.metrics.server.agg_tps_c8 // empty' "$BASELINE")
    SRV_THR=$(jq -r '.thresholds.server_regression_pct // 8' "$BASELINE")
    SRV_BIN="$(dirname "$BIN")/imp-server"
    SRV_MODEL_PATH="$MODELS/$(jq -r '.model // empty' "$BASELINE")"
    if [ -z "$BL_SRV" ]; then
        skip "no .metrics.server.agg_tps_c8 in $BASELINE — run scripts/gen_perf_baseline.sh"
    elif [ ! -x "$SRV_BIN" ] || [ ! -e "$SRV_MODEL_PATH" ]; then
        skip "server gate (imp-server or model missing)"
    else
        model_gate_ran
        read -r SRV_TPS SRV_MAX_MS < <(bash scripts/server_bench.sh "$SRV_BIN" "$SRV_MODEL_PATH" 8 128 || true)
        if [ -z "${SRV_TPS:-}" ]; then
            fail "server gate: scripts/server_bench.sh returned no number"
        else
            DELTA=$(awk -v a="$SRV_TPS" -v b="$BL_SRV" 'BEGIN{printf "%.2f", (a-b)/b*100}')
            echo "  server c8 = $SRV_TPS tok/s, slowest request $SRV_MAX_MS ms  (baseline $BL_SRV, delta ${DELTA}%)"
            if awk -v d="$DELTA" -v t="$SRV_THR" 'BEGIN{exit !(d < -t)}'; then
                fail "server throughput regressed more than ${SRV_THR}%"
            else
                pass "server throughput within ${SRV_THR}% of baseline"
            fi
        fi
    fi
fi

# ------------------------------------------------- main LLM: Qwen4 answers and decode paths
# The perf and smoke gates run other checkpoints; #3601 shipped wrong Qwen4 one-row decodes in 4 releases.
section "Qwen4 answers (main LLM)"
QWEN4_MODEL="${IMP_VERIFY_QWEN4_MODEL:-Qwen4-35B-A3B-NVFP4}"
QWEN4_DIR=$(model_dir "$QWEN4_MODEL")
if [ "${IMP_VERIFY_SKIP_QWEN4:-0}" = "1" ]; then
    skip "Qwen4 gates (IMP_VERIFY_SKIP_QWEN4=1)"
elif [ -z "$QWEN4_DIR" ]; then
    skip "Qwen4 gates ($QWEN4_MODEL not present)"
else
    model_gate_ran
    E2E_BIN="$(dirname "$TESTS_BIN")/test-e2e"
    if [ ! -x "$E2E_BIN" ]; then
        fail "Qwen4 decode-path parity: $E2E_BIN not found"
    elif IMP_TEST_MODEL_QWEN4="$QWEN4_DIR" "$E2E_BIN" --gtest_filter='Qwen4PipelineParity.*' \
            >/tmp/imp_verify_qwen4_parity.log 2>&1; then
        # A skipped gtest exits 0 too: 1 + 4 scored rows or it measured nothing.
        QWEN4_ROWS=$(grep -c '^\[qwen4-pipeline\]' /tmp/imp_verify_qwen4_parity.log)
        if [ "$QWEN4_ROWS" = 5 ]; then
            pass "Qwen4 decode-path parity (pipelined tokens scored per step, 1 and 4 rows)"
        else
            fail "Qwen4 decode-path parity scored $QWEN4_ROWS rows, want 5 (skipped?)"
        fi
    else
        fail "Qwen4 decode-path parity (see /tmp/imp_verify_qwen4_parity.log)"
        grep -E '\[qwen4-pipeline\]|Failure|trails|mean gap|differs' /tmp/imp_verify_qwen4_parity.log | head -12
    fi
    QWEN4_SRV="$(dirname "$BIN")/imp-server"
    if [ ! -x "$QWEN4_SRV" ]; then
        fail "Qwen4 answers: $QWEN4_SRV not found"
    elif bash scripts/qwen4_answer_gate.sh "$QWEN4_SRV" "$QWEN4_DIR" >/tmp/imp_verify_qwen4_answers.log 2>&1; then
        pass "Qwen4 answers (tool call with thinking, arithmetic; 1 and 4 at once)"
    else
        fail "Qwen4 answers (see /tmp/imp_verify_qwen4_answers.log)"
        grep -E '^FAIL' /tmp/imp_verify_qwen4_answers.log | head -6
    fi
    if [ ! -x "$QWEN4_SRV" ]; then
        fail "Qwen4 MTP == plain: $QWEN4_SRV not found"
    elif bash scripts/qwen4_mtp_equal_gate.sh "$QWEN4_SRV" "$QWEN4_DIR" >/tmp/imp_verify_qwen4_mtp.log 2>&1; then
        pass "Qwen4 mtp_k=2 == default (20 prompts x 256 greedy, md5)"
    else
        fail "Qwen4 mtp_k=2 != default (see /tmp/imp_verify_qwen4_mtp.log)"
        head -120 /tmp/imp_verify_qwen4_mtp.log  # the container and its /tmp are gone after the run
    fi
fi

# ------------------------------------------------------------- 4. smoke prompts
section "smoke prompts (degeneration check)"

# Greedy decode on a known-deterministic prompt. Quality gate: output must contain the
# expected substring AND the last 32 tokens must have >=8 distinct tokens (catches "own own own"
# stuck-token failures). $6 (optional): extra imp-cli arguments. $5 (optional): minimum generated tokens, default 10 with an exception
# for single-word-factual prompts (this gate's own prompt answers in 11 tokens on the 4B model).
# decode_route_parity MODEL [CORPUS]: `--perplexity-decode 64` (per-step decode route, is_prefill off)
# against `--perplexity` (prefill) on rows 64.. of the first 6000 corpus bytes. FAIL above +3 %.
# Sweep over more models: tools/analysis/decode_path_parity.sh.
decode_route_parity() {
    local model="$1" corpus="${2:-$DRIFT_CORPUS}" label="decode-route PPL parity ($1)"
    local dir; dir=$(model_dir "$model")
    if [ -z "$dir" ] || [ ! -f "$corpus" ]; then
        skip "$label (model or $corpus not present)"
        return
    fi
    model_gate_ran
    local text; text=$(mktemp)
    head -c 6000 "$corpus" > "$text"
    local common=(--model "$dir" --perplexity "$text" --set runtime.deterministic=true
                  --set speculative.mtp_k=0)
    local p s
    p=$("$BIN" "${common[@]}" --set diagnostics.ppl_first=64 2>&1 | grep -oP '^perplexity: \K[0-9.]+' | tail -1)
    s=$("$BIN" "${common[@]}" --perplexity-decode 64 2>&1 | grep -oP '^perplexity: \K[0-9.]+' | tail -1)
    rm -f "$text"
    if [ -z "$p" ] || [ -z "$s" ]; then
        fail "$label: no perplexity line (prefill '${p:-}', step '${s:-}')"
        return
    fi
    local delta; delta=$(awk -v p="$p" -v s="$s" 'BEGIN { printf "%.2f", (s / p - 1) * 100 }')
    if awk -v d="$delta" 'BEGIN { exit !(d > 3) }'; then
        fail "$label: prefill $p, step $s (${delta}%, limit +3 %)"
    else
        pass "$label: prefill $p, step $s (${delta}%)"
    fi
}

smoke_prompt() {
    local label="$1" model="$2" prompt="$3" expect="$4" min_toks="${5:-10}" extra="${6:-}"
    local dir; dir=$(model_dir "$model")
    if [ -z "$dir" ]; then
        skip "$label ($model not present)"
        return
    fi
    model_gate_ran
    local ERR; ERR=$(mktemp)
    # --token-trace is load-bearing, not cosmetic: without it imp-cli caps markers at the first
    # ten decode steps (mode_oneshot.cpp), so this gate would read eleven tokens of a 64-token run
    # and call them "the last 32", missing any repetition loop starting at step 11. Also failed the
    # distinct-token count on a correct short answer.
    # shellcheck disable=SC2086 # extra is a list of arguments, split on purpose
    OUT=$("$BIN" --model "$dir" --prompt "$prompt" --token-trace \
          --max-tokens 64 --temperature 0 --chat-template none $extra 2>"$ERR")
    # Token markers '[tok=NNNN ' word']' land on stderr.
    ALL_TOKS=$(grep -oP '\[tok=\K[0-9]+' "$ERR")
    WORDS=$(grep -oP "\[tok=[0-9]+ '\K[^']*" "$ERR" | tr '\n' ' ')
    rm -f "$ERR"

    # NaN/Inf checked first: a different failure from degeneration, and the verdict script only
    # sees ids, not pieces.
    # Herestrings, not `echo ... | grep -q`: grep -q exits at the first match, echo dies of EPIPE,
    # and set -o pipefail turns that into a non-zero pipeline even though grep MATCHED - which
    # would swallow a NaN report here, or fail a correct smoke run where the test is negated.
    if grep -qiE ' (nan|inf|-inf|-nan) ' <<< " $WORDS "; then
        fail "$label — NaN/Inf token in output"
        echo "  words: $WORDS"
        return
    fi

    # Thresholds live in scripts/degen_verdict.sh so the CPU lane can exercise them without a GPU
    # (guard_degen_thresholds). This gate used to judge the eleven markers imp-cli printed and call
    # them "the last 32 tokens".
    local VERDICT
    VERDICT=$(printf '%s\n' "$ALL_TOKS" | bash "$ROOT/scripts/degen_verdict.sh" "$min_toks" 2>&1)
    if [ "${VERDICT#OK}" = "$VERDICT" ]; then
        fail "$label — ${VERDICT#FAIL }"
        # shellcheck disable=SC2086 # split into tokens on purpose
        echo "  tokens: $(printf '%s ' $ALL_TOKS)"
        return
    fi

    # Generated text appears interleaved with logs on stdout — substring match works
    if ! grep -q "$expect" <<< "$OUT$WORDS"; then
        fail "$label — expected '$expect' in output"
        echo "  words: $WORDS"
        return
    fi
    pass "$label (${VERDICT#OK }, contains '$expect')"
}

smoke_prompt "Qwen3-8B NVFP4 (dense)" \
    "Qwen3-8B-NVFP4-cortecs" \
    "The capital of France is" \
    "Paris" \
    5
# One row per model class, 12 checkpoints swept on main 2026-11-20: step arm -5.07 .. +1.13 %.
decode_route_parity "Qwen3-8B-NVFP4-cortecs"  # dense NVFP4: -3.57 %

# Inkling-2-Mini runs its own forward and sequence slots (audit D-4): no other row covers it. #3270
# broke it with every gate green (0 of 9 requests served after a reply past 256 tokens, #3272).
inkling_smoke() {
    local label="Inkling-2-Mini serve smoke (2 slots, 2 replies past 256 tokens, then 9 new requests)"
    local dir; dir=$(model_dir "Inkling-2-Mini")
    local srv; srv="$(dirname "$BIN")/imp-server"
    if [ "${IMP_VERIFY_SKIP_INKLING:-0}" = "1" ]; then
        skip "$label (IMP_VERIFY_SKIP_INKLING=1)"
    elif [ -z "$dir" ] || [ ! -x "$srv" ] || ! command -v jq >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
        skip "$label (model, imp-server, jq or curl missing)"
    else
        model_gate_ran
        local out rc
        out=$(bash "$ROOT/scripts/inkling_smoke.sh" "$srv" "$dir" 2>&1)
        rc=$?
        sed 's/^/  /' <<< "$out"
        if [ "$rc" -eq 0 ]; then pass "$label"; else fail "$label"; fi
    fi
}
inkling_smoke

# The I2 verdict computed on the host at the top (no device allocation while serving).
interpose_row() {
    local label="I2 alloc-interpose (Qwen3.8-27B, 0 / 3 pinned serving allocations in phase A / B)"
    local r="${IMP_VERIFY_INTERPOSE_RESULT:-SKIP (not run: verify.sh started inside a container)}"
    case "$r" in
        PASS*) model_gate_ran; pass "$label ${r#PASS }" ;;
        SKIP*) skip "$label ${r#SKIP }" ;;
        *) model_gate_ran; fail "$label ${r#FAIL }" ;;
    esac
}
interpose_row

if [ "$MODE" = "full" ]; then
    smoke_prompt "Qwen3.8-27B NVFP4 (GDN)" \
        "Qwen3.8-27B-NVFP4-vllm" \
        "The capital of France is" \
        "Paris" \
        5
    # One-row decode on a mixed checkpoint (FP8 attention, NVFP4 MLPs). With the MTP head most
    # steps are verify rows (n > 1): v0.69.1 repeated one token 8 times here, 0 FAIL with the head (#3179).
    smoke_prompt "Qwen3.8-27B NVFP4+FP8 QAD (one-row decode, no MTP)" \
        "Qwen3.8-27B-NVFP4-QAD" \
        "The capital of France is" \
        "Paris" \
        5 \
        "--set speculative.mtp_k=0 --set speculative.ngram=false"
    # Teacher-forced PPL of the per-step decode route against prefill, same rows. With the #3179 fix
    # reverted the step arm read 10.0269 against 5.4632 (+83.5 %); fixed 5.3812 (-1.50 %).
    decode_route_parity "Qwen3.8-27B-NVFP4-QAD"
    decode_route_parity "Qwen3-8B-FP8"                   # dense FP8: -0.14 %
    decode_route_parity "Qwen3.8-27B-NVFP4-vllm"         # GDN hybrid, all NVFP4: -0.92 %
    decode_route_parity "Qwen3-30B-A3B-NVFP4-Modelopt"   # MoE: -2.29 %
    decode_route_parity "Nemotron-3-Nano-30B-A3B-NVFP4"  # Mamba2 + MoE: -0.44 %
    # Gemma scores plain text out of distribution (+14.95 %, #3174): its turn corpus, +1.13 %.
    decode_route_parity "Gemma-4-26B-A4B-it-NVFP4" "tools/analysis/ppl_corpus_gemma4_turn.txt"
fi

# A run in which every model-backed gate skipped measured nothing on the GPU, so it is not a
# pass. A single absent checkpoint still only skips: the gate stays green as long as at least
# one model-backed gate ran.
if [ "$MODEL_GATES_RUN" -eq 0 ]; then
    fail "no model-backed gate ran: perf, peak VRAM, graphs and smoke all skipped"
    echo "  Model directory in use: $MODELS_ABS"
    echo "  None of the checkpoints those gates need are in it, so nothing was measured."
    echo "  Point the gate at the model store: IMP_VERIFY_MODELS=\"\$HOME/models\""
fi

echo
if [ "$FAIL" -eq 0 ]; then
    echo "${GRN}=== verify $MODE: OK ===${RST} (started $VERIFY_T_START, ended $(date -u +%H:%M:%SZ))"
    exit 0
else
    echo "${RED}=== verify $MODE: $FAIL failure(s) ===${RST} (started $VERIFY_T_START, ended $(date -u +%H:%M:%SZ))"
    exit 1
fi
