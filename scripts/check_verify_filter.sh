#!/bin/sh
# Guards verify.sh's 12-pattern gtest filter against silent suite-rename drift (#1586): a
# matchless pattern is gtest success, silently deleting the only coverage some suites have
# (VramBudget*, ForwardPassTest.* are SKIP_IF_NO_CUDA so CI can't run them;
# DecodeLogitsInvariantToBatchComposition is the only cross-batch logit-independence assert, #1314).
# Filter is READ OUT OF verify.sh, not copied.

set -eu

BIN="${1:?usage: check_verify_filter.sh <imp-tests> [verify.sh]}"
VERIFY="${2:-$(dirname "$0")/verify.sh}"

if [ ! -x "$BIN" ]; then
    echo "check_verify_filter: $BIN not executable — skipping" >&2
    exit 0   # fail-open: the GPU test binary is not built in every configuration
fi
if [ ! -f "$VERIFY" ]; then
    echo "check_verify_filter: $VERIFY not found" >&2
    exit 2
fi

FILTER=$(grep -m1 '^ *FILTER="' "$VERIFY" | sed 's/^ *FILTER="//; s/"$//')
if [ -z "$FILTER" ]; then
    echo "check_verify_filter: no FILTER= line in $VERIFY — the gate lost its filter" >&2
    exit 1
fi

. "$(dirname "$0")/gtest_names_lib.sh"
NAMES=$(mktemp)
trap 'rm -f "$NAMES"' EXIT
# One listing of all modules (450 ms); each pattern matches the cached names, no GPU needed.
gtest_names "$BIN" "$NAMES"

# On a host without the CUDA runtime, the binary exits before main and prints nothing, making
# every pattern look empty; report that as "could not measure", not "twelve findings".
if [ ! -s "$NAMES" ]; then
    echo "check_verify_filter: SKIP ($BIN lists no tests at all — no CUDA runtime here?)"
    exit 0
fi

EMPTY=""
PATTERNS=$(printf '%s' "$FILTER" | tr ':' '\n')
for pat in $PATTERNS; do
    [ -z "$pat" ] && continue
    COUNT=$(gtest_count "$NAMES" "$BIN" "$pat")
    if [ "$COUNT" -eq 0 ]; then
        EMPTY="$EMPTY $pat"
    fi
done

if [ -n "$EMPTY" ]; then
    echo "check_verify_filter: FAIL" >&2
    echo "" >&2
    echo "These patterns in the pre-push filter match no test:" >&2
    for pat in $EMPTY; do echo "  $pat" >&2; done
    echo "" >&2
    echo "gtest reports success for a filter that matches nothing, so the suite" >&2
    echo "was not skipped - it was silently dropped from the only gate that runs" >&2
    echo "it. Fix the pattern in scripts/verify.sh, or delete it deliberately." >&2
    exit 1
fi

# scripts/gpu_gates.sh skips this filter (IMP_VERIFY_SKIP_GTEST=1) because its test-gpu row runs the same
# tests: no test of the filter may be in a suite test-gpu leaves out.
MAKEFILE="$(dirname "$VERIFY")/../Makefile"
if [ -f "$MAKEFILE" ]; then
    LEFT_OUT=$(sed -n 's/.*imp-tests --gtest_filter="-\([^"]*\)".*/\1/p' "$MAKEFILE" | head -1)
    if [ -z "$LEFT_OUT" ]; then
        echo "check_verify_filter: FAIL: no imp-tests exclusion list in $MAKEFILE (test-gpu-suite)" >&2
        exit 1
    fi
    FAST=$(mktemp)
    trap 'rm -f "$NAMES" "$FAST"' EXIT
    for pat in $PATTERNS; do gtest_match "$NAMES" "$pat"; done > "$FAST"
    for pat in $(printf '%s' "$LEFT_OUT" | tr ':' '\n'); do
        LOST=$(gtest_match "$FAST" "$pat")
        [ -z "$LOST" ] && continue
        echo "check_verify_filter: FAIL: test-gpu leaves out $pat, gpu_gates.sh would run these nowhere:" >&2
        echo "$LOST" >&2
        exit 1
    done
fi

echo "check_verify_filter: PASS ($(printf '%s' "$PATTERNS" | grep -c .) patterns, all non-empty)"
