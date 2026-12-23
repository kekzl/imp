#!/usr/bin/env bash
# Blocking static gates run from two places: as CI's own (advisory) jobs, and as the FIRST
# step of the `Build` job, the only required context under branch ruleset 14716423 (#1523/#1524
# merged over red advisory gates because non-required jobs block nothing). Not `needs:` on
# Build: a needs-skip's effect on required-check merging is unverified.
# Deliberately kept advisory: Lint and Mock API (network installs in a required check),
# Real API (needs the build artifact), alloc-interpose (~15min+GPU, a check-release.sh
# section). clang-tidy blocks as its own `Build` step, not here (needs the configured build/).
# Everything here is cheap, hermetic, deterministic.
set -uo pipefail

# Repo root from this script's own location, not git: the Actions container runs as a
# different user than owns the checkout, so git rev-parse dies with "dubious ownership".
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
FAIL=0
run() {  # run <label> <cmd...>
    local label="$1"; shift
    if "$@"; then
        printf '  ok    %s\n' "$label"
    else
        printf '  FAIL  %s\n' "$label"
        FAIL=$((FAIL + 1))
    fi
}

want() {  # no filter = everything; IMP_GATE_SKIP="a b" drops sections either way
    case " ${IMP_GATE_SKIP:-} " in *" ${1:-} "*) return 1 ;; esac
    [ "$#" -eq 0 ] && return 0
    [ "$SELECT_ALL" = "1" ] && return 0
    case " $SELECTED " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

# Base for the CCN and class-size pin ratchets: IMP_GATE_BASE (CI: PR base sha), else merge-base with
# origin/main. Set but unresolvable fails; no origin/main (tarball checkout) skips with a note.
# $1 = baseline toml, $2 = its checker; both take --base-config.
pins_vs_base() {
    local cfg="$1" checker="$2"
    local base="${IMP_GATE_BASE:-}" tmp rc
    case "$base" in *[!0]*) ;; *) base="" ;; esac  # push of a new ref: before = 000...0
    if [ -z "$base" ]; then
        if ! base="$(git merge-base HEAD origin/main 2>/dev/null)"; then
            echo "        skip: no IMP_GATE_BASE and no origin/main to diff the $cfg pins against"
            return 0
        fi
    fi
    if ! git cat-file -e "$base:$cfg" 2>/dev/null && git cat-file -e "$base" 2>/dev/null; then
        echo "        skip: $cfg is new in this change, nothing to diff against"
        return 0
    fi
    tmp="$(mktemp)"
    if ! git show "$base:$cfg" > "$tmp" 2>/dev/null; then
        echo "        IMP_GATE_BASE=$base: $cfg unreadable at that commit"
        rm -f "$tmp"; return 1
    fi
    python3 "$checker" --base-config "$tmp"; rc=$?
    rm -f "$tmp"; return "$rc"
}

SELECTED="$*"
SELECT_ALL=0
[ -z "$SELECTED" ] && SELECT_ALL=1

if want filesize; then
    echo "== File size =="
    run "hard-review gate + allowlist ceilings" python3 tools/check_filesize.py
    run "that gate still merges #include'd .cu" python3 tools/check_filesize.py --selftest
    run "function bodies over 500 code LOC"     python3 tools/check_function_size.py
    run "that gate still parses what it must"   python3 tools/check_function_size.py --selftest
    run "CCN > 25 ratchet (#2210)"              python3 tools/check_complexity.py
    run "that gate still counts what it must"   python3 tools/check_complexity.py --selftest
    run "CCN pins only shrink vs the base"      pins_vs_base tools/complexity_baseline.toml tools/check_complexity.py
    run "member functions per class ratchet"    python3 tools/check_class_size.py
    run "that gate still counts what it must"   python3 tools/check_class_size.py --selftest
    run "class pins only shrink vs the base"    pins_vs_base tools/class_size_baseline.toml tools/check_class_size.py
    run "tidy findings gate still counts"       python3 tools/check_tidy_findings.py --selftest
    run "tidy lane still maps a header to its TUs" bash scripts/tidy_lane.sh --selftest
    run "deterministic-mode sites vs the doc"   python3 tools/check_determinism_sites.py
    run "that gate still catches its drift"     python3 tools/check_determinism_sites.py --selftest
    run "header-inline definitions with no caller" python3 tools/check_dead_inline_accessors.py
    run "that gate still sees wrapped signatures" python3 tools/check_dead_inline_accessors.py --selftest
    run "FATAL logs that do not stop"           python3 tools/check_log_fatal.py --list
fi

# Own group so its failure carries its own CI check name (2026-08-25: two reds misread as file size).
if want lanes; then
    echo "== Test lanes =="
    run "every test in a ctest lane, none demoted" python3 tools/check_test_lanes.py --report
    run "that gate still catches its cases"     python3 tools/check_test_lanes.py --selftest
    # X-1: a model variable read under tests/ is set by a target or listed with a reason (SETTLED I-1).
    run "X-1 test model env wired or listed"    python3 tools/check_test_model_env.py
    run "that gate still classifies its cases"  python3 tools/check_test_model_env.py --selftest
    # A mutant whose `find` matches != 1 times is refused by tools/mutation/run.py: it tests nothing.
    run "mutation catalogue anchors apply once" python3 tools/check_mutation_catalogue.py
    run "that gate still catches its cases"     python3 tools/check_mutation_catalogue.py --selftest
fi

# The container env -> argv translation. Belongs here on this file's own terms:
# no build, no Docker, no network, ~0.2 s. It ran nowhere at all until
# 2026-08-31, which is how IMP_KV_FP8 kept a name whose meaning had inverted.
if want entrypoint; then
    echo "== Entrypoint =="
    run "docker-entrypoint.sh env -> argv"      bash tests/test_entrypoint.sh
    run "compose ports bind 127.0.0.1"           bash tests/test_compose_bind.sh
    # Same shape: a harness driven against a stub docker on PATH. AUDIT_UNCOVERED E-1, ~0.1 s.
    run "niah_bench: a failed imp-cli run fails the bench" python3 tools/eval/niah/niah_bench_test.py
fi

# GPU lock + per-worktree image tag used by the hooks and make GPU targets. No Docker, no GPU,
# ~3 s (one 1.5 s TTL wait).
if want gpulock; then
    echo "== GPU lock / image tag =="
    run "gpu_lock.sh acquire/release/stale/run"  bash tests/test_gpu_lock.sh
    run "image_tag.sh tag/tree/check"            bash tests/test_image_tag.sh
    run "verify-ab resolves base sha once"       bash tests/test_verify_ab_sha_once.sh
    run "gpu_gates.sh gate choice, no success on rc!=0" bash tests/test_gpu_gates.sh
    # The CI image has no jq: this row blocks in the hooks (lint image).
    if command -v jq >/dev/null; then
        run "GPU gates: a silent server never passes" bash tests/test_gate_liveness.sh
    else
        echo "  skip  GPU gates: a silent server never passes (no jq)"
    fi
fi

# Nothing throws across the C ABI: every `ImpError imp_*()` body in src/api/
# runs under imp::api_guard() or an inline try/catch. Four of 23 had neither
# on 2026-09-05 (AUDIT_ARCH_2026 G-10).
if want api; then
    echo "== C API =="
    run "ImpError entry points guarded"         python3 tools/check_api_guard.py
    run "that gate still classifies its cases"  python3 tools/check_api_guard.py --selftest
fi

# Offline half of the dependency-pin check (cmake/imp-deps.cmake vs Dockerfile ARG defaults,
# textual, no network). Previously ran only as --online inside the advisory Lint job, so a
# drifted pin could merge (AUDIT_ARCH_2026 H-1). Lint still runs --online.
if want deps; then
    echo "== Dependency pins =="
    run "cmake/imp-deps.cmake vs Dockerfile (offline)" bash scripts/check_dep_pins.sh
    run "that gate still names its violations"        bash scripts/check_dep_pins.sh --selftest
fi

# The path rule of verify-fast's Inkling leg (B-142): Inkling and KV/BlockPool/scheduler/memory on, docs off.
if want inkling-leg; then
    echo "== Inkling leg rule =="
    run "verify-fast Inkling leg path rule" bash scripts/inkling_leg.sh --selftest
fi

# The Sanitizers PR path filter reads tools/untrusted_input_sources.txt. As a regex in ci.yml it
# missed 4 parser files on 2026-11-24 (AUDIT_ARCH_2026_11_24 X-5).
if want untrusted; then
    echo "== Untrusted-input surface =="
    run "fuzz sources + tagged parsers in the Sanitizers filter" python3 tools/check_untrusted_sources.py
    run "that gate still names a missing parser"   python3 tools/check_untrusted_sources.py --selftest
fi

if want alloc; then
    echo "== Alloc sites =="
    run "I1 allowlist gate"                     python3 tools/check_alloc_sites.py
    run "allocate/free API pairing"             python3 tools/check_alloc_pairs.py
    # I4: readings of free device memory outside the query layer, against a list that only shrinks.
    run "I4 live VRAM query allowlist"          python3 tools/check_live_vram_queries.py
    run "that gate still classifies its cases"  python3 tools/check_live_vram_queries.py --selftest
    # I3: regrow sites, graph captures that read no generation, unwrapped StableSpan mints; shrinking list.
    run "I3 graph stability allowlist"          python3 tools/check_graph_stability.py
    run "that gate still classifies its cases"  python3 tools/check_graph_stability.py --selftest
    # I5: hand-written release sites and owner-or-view flags outside src/memory/, same shrinking rule.
    run "I5 owning free allowlist"              python3 tools/check_owning_frees.py
    run "that gate still classifies its cases"  python3 tools/check_owning_frees.py --selftest
    # Lazy device statics re-arm across ~Engine / imp_gpu_release (the
    # IMP_REGISTER_CUDA_STATIC_RESET convention). Six TUs had none on
    # 2026-09-05, one of them a use-after-free on the default model-swap path.
    # Per static since 2026-11-25: each name is in the hook, behind a generation check, or listed.
    run "lazy device statics re-arm"            python3 tools/check_static_reset.py
    run "that gate still classifies its cases"  python3 tools/check_static_reset.py --selftest
    # #2213: stream/event create/destroy only in src/core/cuda_raii.h; allowlist 0.
    run "CUDA stream/event sites via cuda_raii.h" python3 tools/check_cuda_raii_sites.py
    run "that gate still matches its cases"     python3 tools/check_cuda_raii_sites.py --selftest
    run "no deref of an owner after .release()" python3 tools/check_released_owner_use.py
    run "that gate still matches its cases"     python3 tools/check_released_owner_use.py --selftest
    run "discarded CUDA/cuBLAS status per file (#2211)" python3 tools/check_cuda_discards.py
    run "that gate still counts its cases"      python3 tools/check_cuda_discards.py --selftest
    run "sync legacy-stream device writes (#2275)" python3 tools/check_sync_device_writes.py
    run "that gate still matches its cases"    python3 tools/check_sync_device_writes.py --selftest
    run "header status bools [[nodiscard]] (#2211)" python3 tools/check_nodiscard_status.py
    run "that gate still matches its cases"     python3 tools/check_nodiscard_status.py --selftest
fi

# Needs a BUILT artifact + cuobjdump (unlike every other gate here, which is source-derived).
# Skips (not fails) when the build is absent, so a fresh checkout still gets the rest of the list.
if want kernels; then
    echo "== Kernel resources =="
    KRES_LIB=""
    [ -f build/libimp.a ] && KRES_LIB=build/libimp.a
    [ -z "$KRES_LIB" ] && [ -f build-dev/libimp.a ] && KRES_LIB=build-dev/libimp.a
    if [ -z "$KRES_LIB" ]; then
        echo "  (skipped: no libimp.a — run 'make dev' or 'make build' first)"
    elif ! command -v cuobjdump >/dev/null 2>&1 && ! docker image inspect "${DEV_IMG:-imp:toolchain}" >/dev/null 2>&1; then
        echo "  (skipped: no cuobjdump and no ${DEV_IMG:-imp:toolchain} image)"
    elif [ -n "$(find src tests -name '*.cu*' -newer "$KRES_LIB" -print -quit)" ]; then
        echo "  (skipped: $KRES_LIB is older than a kernel source - run 'make dev' or 'make build')"
    else
        run "registers + local frame vs the pin" make -s kernel-resources
    fi
fi

if want launchguards; then
    echo "== Launch guards =="
    run "post-launch check gate"                python3 tools/check_launch_guards.py
    run "that gate still sees .cu and .cuh"     python3 tools/check_launch_guards.py --selftest
    # A kernel with pdl_wait() and no pdl::enable_kernel launches serialized, silently; the class
    # recurred 3 times (SETTLED A1-3, A2-2, A2-5; AUDIT_ARCH_2026_11_24 X-6).
    run "pdl_wait kernels registered, register functions called" python3 tools/check_pdl_registration.py
    run "that gate still classifies its cases"  python3 tools/check_pdl_registration.py --selftest
    # #2254: 5 GDN scan kernels read s_reduce[0] and let thread 0 overwrite it with no barrier.
    run "smem reduce slot read behind a barrier" python3 tools/check_smem_reduce_barrier.py
    run "that gate still catches its cases"     python3 tools/check_smem_reduce_barrier.py --selftest
    # B-108: ERROR/WARN line then a bare `return;` in src/exec, src/compute, src/quant; shrinking list.
    run "log-and-return exit allowlist"         python3 tools/check_silent_void_returns.py
    run "that gate still classifies its cases"  python3 tools/check_silent_void_returns.py --selftest
fi

if want docs; then
    echo "== Docs =="
    run "generated perf blocks match baseline"  python3 scripts/sync_docs.py --check
    run "doc lint (layers, provenance, links)"  python3 scripts/docs_lint.py
    # ARCHITECTURE.md named neither src/audio nor src/lora on 2026-11-24 (AUDIT_ARCH_2026_11_24 X-9).
    run "every src/ directory has a row in ARCHITECTURE.md and a layer rank" python3 tools/check_arch_map.py
    run "that gate still sees a directory without a row" python3 tools/check_arch_map.py --selftest
    # imp.conf.reference is the only key catalogue; 31 of 223 bound keys were
    # missing from it on 2026-09-05 (AUDIT_ARCH_2026 J-2). CHANGELOG entries:
    # 19 of the last 26 broke the 3-line rule nothing checked (J-8).
    run "imp.conf.reference lists every bound key, example at its values" python3 tools/check_config_keys.py
    run "that gate still sees a missing key and a drifted example value" python3 tools/check_config_keys.py --selftest
    run "CHANGELOG [Unreleased] entries <= 3 lines, 360 chars" python3 tools/check_changelog_form.py
    run "that gate still counts a long entry"      python3 tools/check_changelog_form.py --selftest
    run "release-cut CHANGELOG generator selftest" python3 tools/changelog_release.py --selftest
fi

# A file:line citation in a living doc dies the moment a TU is split or shrinks (#1782
# scheduler split cost a CI roundtrip on a ROADMAP.md citation pre-push never checked).
# Cheap (<0.5s), covers ROADMAP.md plus every living doc; archive/plans/audit stay excluded.
if want layering; then
    echo "== Layering =="
    # Backward #include edges between src/ layers against tools/layering_pins.txt.
    # 88 lines on 2026-09-05, 24 after AUDIT_ARCH_2026 dispatch #14; the dead
    # runtime/config.h include in exec/ had come back once (#1388) with no gate.
    run "backward layer includes pinned"        python3 tools/check_layering.py
    run "that gate still classifies its cases"  python3 tools/check_layering.py --selftest
    run "make refs still rewrites nvcc for clangd" python3 tools/clangd_refs.py --selftest
    # C-9 / B-129: init resolves into rt_, config_ keeps the operator's (27 writes on 2026-11-27).
    run "Engine::config_ written by no one"     python3 tools/check_engine_config_writes.py
    run "that gate still catches its cases"     python3 tools/check_engine_config_writes.py --selftest
    # X-4 / B-123: no header hands every config section to its includers (gemm.h fan-in 139 -> 95 TUs).
    run "config headers behind a narrow fan-in" python3 tools/check_config_fanin.py
    run "that gate still catches its cases"     python3 tools/check_config_fanin.py --selftest
fi

if want citations; then
    echo "== Doc citations =="
    # Fails only on a gone or ambiguous anchor; line drift is a warning (#2231).
    run "file:line citations in living docs"    python3 scripts/check_doc_citations.py .
    run "that gate still tells drift from dead" python3 scripts/check_doc_citations.py --selftest
fi

if want hygiene; then
    echo "== Release hygiene =="
    run "check-release.sh without the GPU gate" env SKIP_VERIFY=1 bash scripts/check-release.sh
fi

echo
if [ "$FAIL" -ne 0 ]; then
    echo "ci-static-gates: $FAIL gate(s) failed"
    exit 1
fi
echo "ci-static-gates: all selected gates passed"
