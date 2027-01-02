#!/usr/bin/env bash
# shellcheck disable=SC2016,SC2034 # check() evals its condition later; rc is read there
# scripts/gpu_gates.sh: gate choice for 4 diffs, and a non-zero gate rc never posts success.
# Throwaway git repo, make/gh/nvidia-smi stubs on PATH, stub GPU lock scripts: no Docker, no GPU.
# Wired into scripts/ci_static_gates.sh (group gpulock).
set -uo pipefail

cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
SRC="$PWD"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
PASS=0 FAIL=0
ok()  { PASS=$((PASS + 1)); echo "  ok    $1"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }
check() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }

export STUB="$T/s"
mkdir -p "$T/bin" "$STUB"
# make: logs its args, fails when they contain $FAIL_TARGET. gh: logs, answers pr view / pr list.
printf '#!/bin/bash\necho "$*" >> "$STUB/make"\necho "$AB_BASE_REF" > "$STUB/base"\ncase " $* " in *" ${FAIL_TARGET:-none} "*) exit 1;; esac\nexit 0\n' > "$T/bin/make"
printf '#!/bin/bash\necho "$*" >> "$STUB/gh"\ncase "$1 $2" in "pr view") cat "$STUB/pr_head";; "pr list") echo 7;; esac\nexit 0\n' > "$T/bin/gh"
printf '#!/bin/bash\nexit 0\n' > "$T/bin/nvidia-smi"
chmod +x "$T/bin/"*
export PATH="$T/bin:$PATH" TMPDIR="$T" GPU_GATES_SETTLE_S=0

R="$T/repo"
git init -q -b main "$R"
cd "$R" || exit 1
git config user.email t@t; git config user.name t
mkdir -p scripts docs src/model src/exec
cp "$SRC/scripts/gpu_gates.sh" "$SRC/scripts/pre-push.hook" "$SRC/scripts/verify_touches.sh" scripts/
# Refuses from call number $BUSY_FROM on.
printf '#!/bin/bash\necho "free $*" >> "$STUB/lock"\n[ "$(grep -c "^free" "$STUB/lock")" -lt "${BUSY_FROM:-99}" ]\n' > scripts/require_free_gpu.sh
printf '#!/bin/bash\necho "$*" >> "$STUB/lock"\n' > scripts/gpu_lock.sh
printf '#!/bin/bash\n# calls smoke_test.sh\n' > scripts/verify.sh
printf 'project(t)\n' > CMakeLists.txt
echo a > docs/README.md
chmod +x scripts/*
git add -A && git commit -qm base
git update-ref refs/remotes/origin/main main

branch() {  # branch <name> <file>: one commit touching <file>, pushed (origin/<name> = head)
    git switch -q -c "$1" main
    echo "$1" >> "$2"
    git add -A && git commit -qm "$1"
    git update-ref "refs/remotes/origin/$1" "$1"
}
branch docs docs/README.md
branch model src/model/x.cpp
branch exec src/exec/y.cu
branch cmake CMakeLists.txt

reset() { rm -f "$STUB/make" "$STUB/gh" "$STUB/lock"; }
gates() { sed -n 's/^gpu_gates: gates:\([^(]*\).*/\1/p' "$T/out" | xargs; }
run() {  # run <branch> [args...]: switch to <branch>, run the script, rc in $rc, output in $T/out
    local b="$1"; shift
    git switch -q "$b"; reset
    bash scripts/gpu_gates.sh "$@" > "$T/out" 2>&1; rc=$?
}

# --- gate choice, dry-run: nothing runs, nothing posts ---------------------
run docs --dry-run docs
check "docs-only: no gate, would post 'no GPU-relevant paths'" \
    '[ "$(gates)" = none ] && grep -q "state=success -f context=gpu-gates -f \"description=no GPU-relevant paths\"" "$T/out"'
run model --dry-run model
check "src/model: verify-fast (perf off) + test-gpu ($(gates))" \
    '[ "$(gates)" = "verify-fast test-gpu" ] && grep -q "verify-fast: IMP_VERIFY_SKIP_GTEST=1 IMP_VERIFY_SKIP_PERF=1 make -s verify-fast$" "$T/out"'
run exec --dry-run exec
check "src/exec: no speed row without --perf ($(gates))" \
    '[ "$(gates)" = "verify-fast test-gpu" ] && grep -q "verify-fast: IMP_VERIFY_SKIP_GTEST=1 IMP_VERIFY_SKIP_PERF=1 make -s verify-fast$" "$T/out"'
run model --perf --dry-run model
check "--perf src/model: verify-fast (perf on) + test-gpu ($(gates))" \
    '[ "$(gates)" = "verify-fast test-gpu" ] && grep -q "verify-fast: IMP_VERIFY_SKIP_GTEST=1 make -s verify-fast$" "$T/out"'
run exec --perf --dry-run exec
check "--perf src/exec: verify-fast (perf off) + verify-ab + test-gpu ($(gates))" \
    '[ "$(gates)" = "verify-fast verify-ab test-gpu" ] && grep -q "verify-fast: IMP_VERIFY_SKIP_GTEST=1 IMP_VERIFY_SKIP_PERF=1 make -s verify-fast$" "$T/out"'
run cmake --perf --dry-run cmake
check "--perf CMakeLists.txt: verify-fast (perf on) + test-gpu ($(gates))" \
    '[ "$(gates)" = "verify-fast test-gpu" ] && grep -q "verify-fast: IMP_VERIFY_SKIP_GTEST=1 make -s verify-fast$" "$T/out"'
check "dry-run: prints the gh api status call" \
    'grep -q "gh api repos/{owner}/{repo}/statuses/$(git rev-parse cmake) -f state=success|failure -f context=gpu-gates" "$T/out"'
check "dry-runs: no make, no gh, no lock call" '[ ! -e "$STUB/make" ] && [ ! -e "$STUB/gh" ] && [ ! -e "$STUB/lock" ]'
echo "$(git rev-parse exec)" > "$STUB/pr_head"
run exec --perf --dry-run 7
check "PR number resolves the head via gh pr view ($(gates))" '[ "$(gates)" = "verify-fast verify-ab test-gpu" ]'

# --- --select (the CI job's path): the hook's drop list and verify_touches apply ---
sel() { printf '%s\n' "$@" | bash scripts/gpu_gates.sh --select | cut -f1 | xargs; }
check "--select: tests/CLAUDE.md + tools/x.py -> none" '[ -z "$(sel tests/CLAUDE.md tools/x.py)" ]'
check "--select: scripts/x.sh verify.sh never calls -> none" '[ -z "$(sel scripts/x.sh)" ]'
check "--select: scripts/smoke_test.sh verify.sh calls -> gated" '[ "$(sel scripts/smoke_test.sh)" = "verify-fast test-gpu" ]'
check "--select: Dockerfile (CUDA base image, compiler) -> gated" '[ "$(sel Dockerfile)" = "verify-fast test-gpu" ]'
check "--select: .github/workflows/ci.yml -> none" '[ -z "$(sel .github/workflows/ci.yml)" ]'

# --- real runs against the stubs -------------------------------------------
run model model
check "all gates 0: exit 0, success posted to the head sha" \
    '[ $rc -eq 0 ] && grep -q "statuses/$(git rev-parse model) -f state=success -f context=gpu-gates -f description=verify-fast=0 test-gpu=0" "$STUB/gh"'
check "all gates 0: make ran verify-fast then test-gpu" '[ "$(cut -d" " -f2 "$STUB/make" | xargs)" = "verify-fast test-gpu" ]'
check "all gates 0: free check, lock acquire and release" \
    'grep -q "^free gpu_gates" "$STUB/lock" && grep -q "^acquire --pid" "$STUB/lock" && grep -q "^release --pid" "$STUB/lock"'
check "all gates 0: log tails commented on PR 7" 'grep -q "^pr comment 7 --body-file" "$STUB/gh"'

FAIL_TARGET=verify-ab run exec --perf exec
check "verify-ab rc 1: exit 1, failure posted with verify-ab=1" \
    '[ $rc -eq 1 ] && grep -q "state=failure -f context=gpu-gates -f description=verify-fast=0 verify-ab=1 test-gpu=0" "$STUB/gh"'
check "verify-ab rc 1: success never posted" '! grep -q "state=success" "$STUB/gh"'
FAIL_TARGET=test-gpu run cmake cmake
check "test-gpu rc 1: success never posted" '[ $rc -eq 1 ] && ! grep -q "state=success" "$STUB/gh"'

# Calls: 1 start, 2 after verify-fast, 3 after verify-ab, 4 after test-gpu.
BUSY_FROM=2 run exec --perf exec
check "busy after verify-fast: exit 3, error posted, no later gate" \
    '[ $rc -eq 3 ] && grep -q "state=error -f context=gpu-gates -f description=not measured: GPU busy after verify-fast; verify-fast=0" "$STUB/gh" && [ "$(wc -l < "$STUB/make")" -eq 1 ]'
check "busy after verify-fast: no success, lock released" \
    '! grep -q "state=success" "$STUB/gh" && grep -q "^release --pid" "$STUB/lock"'
BUSY_FROM=4 run exec --perf exec
check "busy after the last gate: error, not success" \
    '[ $rc -eq 3 ] && grep -q "state=error" "$STUB/gh" && ! grep -q "state=success" "$STUB/gh"'

git switch -q main; git commit -q --allow-empty -m newer; git update-ref refs/remotes/origin/main main
run exec --perf exec
check "branch behind main: verify-ab compares with the branch's base" \
    '[ $rc -eq 0 ] && [ "$(cat "$STUB/base")" = "$(git merge-base main exec)" ] && [ "$(cat "$STUB/base")" != "$(git rev-parse main)" ]'

run docs docs
check "docs-only run: success 'no GPU-relevant paths', no make, no lock" \
    '[ $rc -eq 0 ] && grep -q "state=success -f context=gpu-gates -f description=no GPU-relevant paths" "$STUB/gh" && [ ! -e "$STUB/make" ] && [ ! -e "$STUB/lock" ]'

git switch -q model; touch stray.txt
run model model
check "untracked file: exit 2, nothing runs or posts" '[ $rc -eq 2 ] && [ ! -e "$STUB/make" ] && [ ! -e "$STUB/gh" ]'
rm -f stray.txt
run model exec
check "HEAD is not the head sha: exit 2, nothing posts" '[ $rc -eq 2 ] && [ ! -e "$STUB/gh" ]'
git update-ref refs/remotes/origin/model main
run model model
check "branch not pushed: exit 2, nothing posts" '[ $rc -eq 2 ] && [ ! -e "$STUB/gh" ]'

echo "test_gpu_gates: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
