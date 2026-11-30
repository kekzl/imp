#!/usr/bin/env bash
# Every published port in docker-compose*.yml binds 127.0.0.1 by default (#1619; the full stack
# published 3 services on every interface, AUDIT_SURFACES S-2). Wired into
# scripts/ci_static_gates.sh (group entrypoint). No Docker, ~0.1 s.
set -uo pipefail

cd "$(dirname "$(readlink -f "$0")")/.." || exit 1

# Prints "file:line: entry" for each `ports:` list entry without a loopback default bind.
open_ports() {
    awk '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        {
            match($0, /^[[:space:]]*/); ind = RLENGTH
            if (inp && ind <= pind) inp = 0
            if (inp && $0 ~ /^[[:space:]]*- /) {
                e = $0; sub(/^[[:space:]]*- /, "", e); gsub(/["\047]/, "", e)
                if (e !~ /^(\$\{[A-Z_]+:-127\.0\.0\.1\}|127\.0\.0\.1):/)
                    printf "%s:%d: %s\n", FILENAME, FNR, e
            }
            if ($0 ~ /^[[:space:]]*ports:[[:space:]]*$/) { inp = 1; pind = ind }
        }' "$@"
}

PASS=0 FAIL=0
ok()  { PASS=$((PASS + 1)); echo "  ok    $1"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

# Selftest: the checker must flag an open entry and pass a bound one.
printf 'services:\n  a:\n    ports:\n      - "${X_PORT:-3000}:8080"\n      - "${X_BIND:-127.0.0.1}:9090:9090"\n    environment:\n      - "A=1:2"\n' > "$T/c.yml"
n=$(open_ports "$T/c.yml" | wc -l)
if [ "$n" -eq 1 ]; then ok "selftest flags 1 of 2 entries"; else bad "selftest flagged $n, want 1"; fi

files=(docker-compose*.yml)
hits=$(open_ports "${files[@]}")
if [ -z "$hits" ]; then
    ok "${#files[@]} compose files: every published port binds 127.0.0.1 by default"
else
    bad "published on every interface by default:"; echo "$hits" | sed 's/^/        /'
fi

# Prometheus lifecycle API (POST /-/quit, /-/reload) has no auth.
if grep -n -- '--web.enable-lifecycle' "${files[@]}"; then bad "Prometheus lifecycle API enabled"; else ok "no Prometheus lifecycle API"; fi

echo "compose bind: $PASS ok, $FAIL failed"
[ "$FAIL" -eq 0 ]
