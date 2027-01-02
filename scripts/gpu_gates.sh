#!/usr/bin/env bash
# Local GPU gates on a PR head, then commit status "gpu-gates" on that sha (CI has no GPU runner).
# Gate choice = scripts/pre-push.hook's own filters (SOURCE_RE, PERF_RE, drop list, kernel paths),
# read out of the hook, not copied. GPU access as hook_gpu: require_free_gpu.sh, gpu_lock.sh.
# Speed is not gated here: --perf adds the perf gate / verify-ab rows, a release always measures.
# Usage: gpu_gates.sh [--perf] [--dry-run] <pr-number|branch>   run in a clean worktree checked out at the head
#        gpu_gates.sh --select < changed-files            gate<TAB>command lines, none = no GPU gate (CI)
# Exit: 0 success posted, 1 failure posted or GPU refused, 2 usage / tree refused.
set -uo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
HOOK_FILE="$ROOT/scripts/pre-push.hook"
CONTEXT=gpu-gates

die() { echo "gpu_gates: $*" >&2; exit 2; }

SOURCE_RE="$(sed -n "s/^SOURCE_RE='\(.*\)'\$/\1/p" "$HOOK_FILE")"
PERF_RE="$(sed -n "s/^PERF_RE='\(.*\)'\$/\1/p" "$HOOK_FILE")"
DROP_RE="$(grep -m1 -- "grep -vE '\\\\." "$HOOK_FILE" | sed "s/.*grep -vE '//; s/' .*//")"
KERNEL_RE="$(grep -m1 -- '&& NEEDS_ROOFLINE=1' "$HOOK_FILE" | sed "s/.*grep -qE '//; s/' .*//")"
for v in SOURCE_RE PERF_RE DROP_RE KERNEL_RE; do
    [ -n "${!v}" ] || die "$v not found in $HOOK_FILE (hook changed its form?)"
done

PERF=0
# stdin: changed paths. stdout: gate<TAB>command. With PERF=1 the commands pre-push.hook would run.
select_gates() {
    local files perf=0 kernel=0
    files="$(grep -vE "$DROP_RE" || true)"
    files="$(printf '%s\n' "$files" | while read -r f; do
        [ -n "$f" ] || continue
        case "$f" in
            scripts/*.sh) "$ROOT/scripts/verify_touches.sh" "$f" >/dev/null 2>&1 && echo "$f" ;;
            *) echo "$f" ;;
        esac
    done)"
    grep -qE "$SOURCE_RE" <<<"$files" || return 0
    [ "$PERF" -eq 1 ] && grep -qE "$PERF_RE" <<<"$files" && perf=1
    grep -qE "$KERNEL_RE" <<<"$files" && kernel=1
    # test-gpu below runs the fast gtest filter too (check_verify_filter.sh holds that).
    local fast="IMP_VERIFY_SKIP_GTEST=1"
    if [ "$perf" -eq 1 ] && [ "$kernel" -eq 1 ]; then
        printf 'verify-fast\t%s IMP_VERIFY_SKIP_PERF=1 make -s verify-fast\n' "$fast"
        printf 'verify-ab\tmake -s verify-ab\n'
    elif [ "$perf" -eq 1 ]; then
        printf 'verify-fast\t%s make -s verify-fast\n' "$fast"
    else
        printf 'verify-fast\t%s IMP_VERIFY_SKIP_PERF=1 make -s verify-fast\n' "$fast"
    fi
    printf 'test-gpu\tmake -s test-gpu\n'
}

DRY=0
if [ "${1:-}" = --perf ]; then PERF=1; shift; fi
case "${1:-}" in
    --select) select_gates; exit 0 ;;
    --dry-run) DRY=1; shift ;;
    -h | --help | "") sed -n '2,8p' "$0"; exit 2 ;;
esac
ARG="${1:?usage: gpu_gates.sh [--perf] [--dry-run] <pr-number|branch>}"
G=(git -C "$ROOT")

PR=""
if [[ "$ARG" =~ ^[0-9]+$ ]]; then
    PR="$ARG"
    SHA="$(gh pr view "$PR" --json headRefOid -q .headRefOid)" || die "gh pr view $PR failed"
    "${G[@]}" cat-file -e "$SHA^{commit}" 2>/dev/null || die "head $SHA of #$PR not local: git fetch origin"
else
    SHA="$("${G[@]}" rev-parse -q --verify "$ARG^{commit}")" || die "no branch or commit '$ARG'"
    REMOTE_SHA="$("${G[@]}" rev-parse -q --verify "refs/remotes/origin/$ARG" || true)"
    if [ "$REMOTE_SHA" != "$SHA" ]; then
        [ "$DRY" -eq 1 ] || die "origin/$ARG is '${REMOTE_SHA:-missing}', not $SHA: push first"
        echo "gpu_gates: note: origin/$ARG is '${REMOTE_SHA:-missing}', the real run refuses"
    fi
fi

# The status names a sha: the gates must run on exactly that tree.
tree_problem() {
    local head
    head="$("${G[@]}" rev-parse HEAD)"
    [ "$head" = "$SHA" ] || { echo "worktree HEAD is $head, not $SHA (git switch --detach $SHA)"; return; }
    [ -z "$("${G[@]}" status --porcelain)" ] || echo "worktree $ROOT not clean (git status --porcelain)"
}
PROBLEM="$(tree_problem)"
if [ -n "$PROBLEM" ]; then
    [ "$DRY" -eq 1 ] || die "$PROBLEM"
    echo "gpu_gates: note: $PROBLEM, the real run refuses"
else
    echo "gpu_gates: tree clean at $SHA"
fi

BASE="$("${G[@]}" merge-base origin/main "$SHA")" || die "no merge-base of $SHA with origin/main"
mapfile -t ROWS < <("${G[@]}" diff --name-only "$BASE" "$SHA" | select_gates)

post_status() {  # post_status <state> <description>
    local cmd=(gh api "repos/{owner}/{repo}/statuses/$SHA" -f "state=$1" -f "context=$CONTEXT" -f "description=$2")
    if [ "$DRY" -eq 1 ]; then
        echo "gpu_gates: dry-run: gh api repos/{owner}/{repo}/statuses/$SHA -f state=$1 -f context=$CONTEXT -f \"description=$2\""
        return 0
    fi
    "${cmd[@]}" > "$LOGDIR/status.json" 2>&1 || { cat "$LOGDIR/status.json" >&2; die "status post failed"; }
    echo "gpu_gates: posted $CONTEXT=$1 ($2) on $SHA"
}

LOGDIR=""
[ "$DRY" -eq 1 ] || LOGDIR="$(mktemp -d "${TMPDIR:-/tmp}/gpu-gates-${SHA:0:8}.XXXXXX")"

if [ "${#ROWS[@]}" -eq 0 ]; then
    echo "gpu_gates: gates: none (no GPU-relevant paths vs ${BASE:0:8})"
    post_status success "no GPU-relevant paths"
    exit 0
fi

NAMES=""
for r in "${ROWS[@]}"; do NAMES="$NAMES ${r%%$'\t'*}"; done
echo "gpu_gates: gates:$NAMES (diff vs ${BASE:0:8})"
for r in "${ROWS[@]}"; do echo "gpu_gates:   ${r%%$'\t'*}: ${r#*$'\t'}"; done

# A worktree has no models/ symlink farm (building-and-testing Traps).
[ -e "$ROOT/models" ] || export IMP_VERIFY_MODELS="${IMP_VERIFY_MODELS:-$HOME/models}"

if [ "$DRY" -eq 1 ]; then
    echo "gpu_gates: dry-run: $ROOT/scripts/require_free_gpu.sh 'gpu_gates (GPU)'"
    echo "gpu_gates: dry-run: bash $ROOT/scripts/gpu_lock.sh acquire --pid \$\$ gpu_gates"
    for r in "${ROWS[@]}"; do echo "gpu_gates: dry-run: (cd $ROOT && ${r#*$'\t'}) > <log> 2>&1; rc=\$?"; done
    echo "gpu_gates: dry-run: bash $ROOT/scripts/gpu_lock.sh release --pid \$\$"
    post_status "success|failure" "$(for n in $NAMES; do printf '%s=<rc> ' "$n"; done | sed 's/ $//')"
    echo "gpu_gates: dry-run: gh pr comment ${PR:-<PR of $ARG>} --body-file <log tails>"
    exit 0
fi

command -v nvidia-smi >/dev/null 2>&1 || die "no nvidia-smi on this host"
"$ROOT/scripts/require_free_gpu.sh" "gpu_gates (GPU)" || exit 1
bash "$ROOT/scripts/gpu_lock.sh" acquire --pid $$ "gpu_gates ${SHA:0:8}" >/dev/null || exit 1
# shellcheck disable=SC2064 # expand ROOT and $$ now
trap "bash '$ROOT/scripts/gpu_lock.sh' release --pid $$ >/dev/null" EXIT

# A game or job that starts mid-run: the rows beside it judge the host. Post error (not measured), never
# success, and start no further row.
stop_if_busy() {  # stop_if_busy <when>
    sleep "${GPU_GATES_SETTLE_S:-3}"  # the utilization reading trails the row that just ended
    "$ROOT/scripts/require_free_gpu.sh" "gpu_gates ($1)" && return 0
    [ -z "$(tree_problem)" ] || die "GPU busy $1 and the tree moved, nothing posted (logs $LOGDIR)"
    post_status error "not measured: GPU busy $1;${DESC:- no gate finished}"
    echo "gpu_gates: stopped, logs $LOGDIR" >&2
    exit 3
}

# The branch's own base: newer main commits are not this diff's delta.
export AB_BASE_REF="${AB_BASE_REF:-$BASE}"

DESC="" FAILED=0
for r in "${ROWS[@]}"; do
    name="${r%%$'\t'*}" cmd="${r#*$'\t'}"
    echo "gpu_gates: $name: $cmd (log $LOGDIR/$name.log)"
    (cd "$ROOT" && bash -c "$cmd") > "$LOGDIR/$name.log" 2>&1; rc=$?
    echo "gpu_gates: $name exit $rc"
    echo "$rc" > "$LOGDIR/$name.rc"
    DESC="$DESC $name=$rc"
    [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
    stop_if_busy "after $name"  # also the check before the next row
done
DESC="${DESC# }"

# Someone moved the tree mid-run: the logs describe no known sha, post nothing.
PROBLEM="$(tree_problem)"
[ -z "$PROBLEM" ] || die "$PROBLEM after the gates, nothing posted (logs $LOGDIR)"

if [ "$FAILED" -eq 0 ]; then STATE=success; else STATE=failure; fi
post_status "$STATE" "$DESC"

[ -n "$PR" ] || PR="$(gh pr list --head "$ARG" --state open --json number -q '.[0].number' 2>/dev/null || true)"
if [ -n "$PR" ]; then
    {
        echo "## $CONTEXT: $STATE on \`${SHA:0:12}\`"
        echo
        echo "| gate | command | rc |"
        echo "|---|---|---|"
        for r in "${ROWS[@]}"; do
            name="${r%%$'\t'*}"
            echo "| $name | \`${r#*$'\t'}\` | $(cat "$LOGDIR/$name.rc") |"
        done
        for r in "${ROWS[@]}"; do
            name="${r%%$'\t'*}"
            printf '\n<details><summary>%s: last 25 lines</summary>\n\n```\n' "$name"
            tail -25 "$LOGDIR/$name.log"
            printf '```\n</details>\n'
        done
    } > "$LOGDIR/comment.body"
    gh pr comment "$PR" --body-file "$LOGDIR/comment.body" >/dev/null || echo "gpu_gates: PR comment failed" >&2
else
    echo "gpu_gates: no open PR for '$ARG', log tails not commented"
fi
echo "gpu_gates: logs $LOGDIR"
[ "$STATE" = success ]
