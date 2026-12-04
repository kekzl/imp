#!/usr/bin/env python3
"""Mutation-testing harness for imp.

For each mutant in the catalogue: inject a semantically meaningful fault into
one production source file, rebuild incrementally, run the test suite, and
record whether any test noticed. A surviving mutant is a confirmed test gap.

Design notes that matter:

* **Revert is never `git checkout`.** The original bytes are captured before
  the edit and written back afterwards, and a `git status --porcelain` check
  runs after every mutant. `git checkout -- <file>` would also discard any
  unrelated uncommitted work in the tree, and leaving a mutant behind is the
  highest-severity failure mode of this exercise.
* **Cheap-first, then full.** A mutant is declared KILLED as soon as any lane
  fails, so the lane most likely to catch it runs first (`focus`). A mutant is
  only declared SURVIVED after the *complete* suite has run against it —
  a kill from a cheap lane is sound, a survival from one is not.
* **Timeouts are not kills.** A hung suite is recorded as TIMEOUT and excluded
  from the mutation score numerator, because a timeout is not an assertion.

Everything runs inside the toolchain container: the host has no CUDA toolkit.

Usage:
  tools/mutation/run.py --list
  tools/mutation/run.py --catalogue tools/mutation/catalogue.json [--only M01,M02]
  tools/mutation/run.py --baseline-only    # verify the clean tree is green first
  tools/mutation/run.py --print-env        # model env per GPU lane, no build, no GPU
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEV_IMG = os.environ.get('IMP_DEV_IMG', 'imp:toolchain')
DEV_DIR = os.environ.get('IMP_DEV_DIR', 'build-dev')
MODELS = os.environ.get('IMP_MODELS_DIR',
                        os.path.join(os.path.expanduser('~'), 'models'))
BACKUP = Path(os.environ.get('IMP_MUT_BACKUP',
                             os.path.join(tempfile.gettempdir(), 'imp-mutation-backup')))

# Model env for the GPU lanes: var -> (path, what leaving it unset costs). Paths mirror the
# Makefile: `test-e2e` model battery (IMP_TEST_MODEL, _GDN, _GEMMA4, _GEMMA4_NVFP4, MOE_MODEL)
# and `test-vision` (_QWEN3VL); change them there first. A set var naming a missing path FAILS
# (tests/test_models.h require_readable), so lane_env() sets a var only when its path exists.
_SKIP = 'the tests reading it skip'
_FALLBACK = '0 tests skip ({} use /models/Qwen3-8B-NVFP4-cortecs, their in-code default)'
MODEL_ENV = {
    'IMP_TEST_MODEL': ('/models/Qwen3-8B-NVFP4-cortecs', _SKIP),
    'IMP_TEST_MODEL_GDN': ('/models/Qwen3.8-27B-NVFP4-vllm', _SKIP),
    'IMP_TEST_MODEL_GEMMA4': ('/models/Gemma-4-26B-A4B-it-NVFP4', _SKIP),
    'IMP_TEST_MODEL_GEMMA4_NVFP4': ('/models/Gemma-4-26B-A4B-it-NVFP4', _SKIP),
    'IMP_TEST_MOE_MODEL': ('/models/Gemma-4-26B-A4B-it-NVFP4', _SKIP),
    'IMP_TEST_MODEL_QWEN3VL': ('/models/Qwen3-VL-4B-Instruct', _SKIP),
    # Set by no Makefile target: GGUF/mmproj checkpoints that left the store (2026-10-30).
    'IMP_TEST_MODEL_QWEN4B': ('/models/Qwen3-4B-Instruct-2507-Q8_0.gguf',
                              _FALLBACK.format('ChunkedPrefillTest.*')),
    'IMP_TEST_MODEL_LLAMA': ('/models/Llama-3.2-3B-Instruct-Q8_0.gguf',
                             _FALLBACK.format('ChunkedPrefillTest.*, LoraHotSwap.*')),
    'IMP_TEST_MODEL_DEEPSEEK': ('/models/DeepSeek-V2-Lite',
                                '0 tests skip (MLAConfig.* read tests/fixtures/deepseek_v2_lite)'),
    'IMP_TEST_MMPROJ': ('/models/gemma-3-4b-vl/mmproj-F16.gguf',
                        '1 tests skip (VisionGolden.Gemma3SigLIP)'),
    'IMP_TEST_MMPROJ_GEMMA4': ('/models/gemma-3-4b-vl/mmproj-gemma4-26b-bf16.gguf',
                               '1 tests skip (VisionGolden.Gemma4v)'),
    'IMP_VISION_TEST_IMAGE': ('/src/tests/fixtures/vision_test_64.png', _SKIP),
    'IMP_TEST_IMAGE_ALT': ('/src/tests/fixtures/vision_test_green_bar.png', _SKIP),
}
LANE_ENV = {}  # main() fills it from lane_env()


def local_path(path):
    """Where a container path (/models/..., /src/...) sits on this side of the docker mount."""
    for prefix, root in (('/models/', MODELS), ('/src/', str(REPO))):
        if path.startswith(prefix):
            return Path(root) / path[len(prefix):]
    return Path(path)


def lane_env(say=print):
    """MODEL_ENV entries whose path exists; one `say` line per var left unset."""
    env = {}
    for var, (path, cost) in MODEL_ENV.items():
        if local_path(path).exists():
            env[var] = path
        else:
            say(f'run.py: {var} unset, {path} missing, {cost}')
    return env

# Test binaries, cheapest first. `focus` in a mutant entry promotes one of these.
BINARIES = ['test-core', 'test-text', 'test-kv', 'test-quant', 'test-moe-gdn',
            'test-compute', 'test-attention', 'test-e2e']

# CI_UNIT_E2E_FILTER: what `ctest -L unit` actually runs on a PR (test-core, test-text, the
# CPU-only test-e2e slice, no GPU). Recorded separately from the full-suite verdict: "the merge
# gate can't see this mutant" and "nothing in the repo can see it" are different findings.
CI_UNIT_E2E_FILTER = ('BatchBuilderTest.*:SchedulerTest.*:RequestTest.*:'
                      'EndToEndTest.*:StubModelTest.LoadStubModel:'
                      'StubModelTest.TokenizeStub')
CI_LANES = [('test-core', None), ('test-text', None),
            ('test-e2e', ['--gtest_filter=' + CI_UNIT_E2E_FILTER])]


def docker(cmd, workdir='/src', gpus=False, timeout=None, env=None):
    argv = ['docker', 'run', '--rm']
    if gpus:
        argv += ['--gpus', 'all', '-v', f'{MODELS}:/models']
    argv += ['-v', f'{REPO}:/src', '-w', workdir]
    for k, v in (env or {}).items():
        argv += ['-e', f'{k}={v}']
    argv += [DEV_IMG] + cmd
    # One interleaved stream: stdout + stderr appended put the gtest summary mid-log, and the
    # 200 kB tail the lane logs keep held only engine stderr (2026-12-04 test-e2e baseline).
    try:
        p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b'')
        if isinstance(out, bytes):
            out = out.decode(errors='replace')
        return 124, out


def build(timeout=1800):
    """Incremental ninja build inside the toolchain container."""
    rc, out = docker(['ninja', '-C', f'/src/{DEV_DIR}'], timeout=timeout)
    return rc, out


def run_binary(name, timeout=1800, extra_args=None):
    # cwd = repo root, as `make test-vision` runs it: Qwen3VLPipelineTest.* open
    # tests/fixtures/... relatively and failed 5/5 from the build dir.
    rc, out = docker([f'/src/{DEV_DIR}/{name}'] + (extra_args or []),
                     workdir='/src', gpus=True,
                     timeout=timeout, env=LANE_ENV)
    return rc, out


def crashed(rc, output):
    """True when the binary died instead of reporting failures.

    A SIGFPE/SIGSEGV leaves no `[  FAILED  ]` line, so a kill-by-crash reads as
    "no failures" and the mutant is scored SURVIVED. That happened once (M46,
    rc=136 = SIGFPE from `pos_ % 0` after removing the zero-alignment guard) and
    is exactly the shape of a harness that flatters the suite. A run that neither
    exits 0 nor names a failing test did not pass.
    """
    if rc in (0, 124):
        return False
    # No gtest summary line = the binary died, even after naming pre-existing failures.
    return not failing_tests(output) or ' ran. (' not in output


def new_failures(tag, fails, baseline):
    """Failures not already red on the clean tree. A pre-existing red is not a kill, and
    counting one stopped every mutant at the CI lane before any GPU lane ran (2026-12-04:
    4 MLAConfig reds in test-core turned M12, M13, M17 into 13 s SURVIVED)."""
    pre = set((baseline or {}).get(tag, {}).get('failed', []))
    return [f for f in fails if f not in pre]


def failing_tests(output):
    """gtest names reported as FAILED, in order."""
    names = []
    for line in output.splitlines():
        s = line.strip()
        if s.startswith('[  FAILED  ]') and '.' in s:
            n = s[len('[  FAILED  ]'):].strip().split(' ')[0]
            if n and n not in names and not n[0].isdigit():
                names.append(n)
    return names


def apply_mutant(m):
    """Write the mutated file. Returns (path, original_bytes)."""
    path = REPO / m['file']
    original = path.read_bytes()
    text = original.decode()
    find, repl = m['find'], m['replace']
    n = text.count(find)
    if n != 1:
        raise RuntimeError(
            f"{m['id']}: anchor matches {n} times in {m['file']} (need exactly 1)")
    path.write_bytes(text.replace(find, repl, 1).encode())
    return path, original


def restore(path, original):
    path.write_bytes(original)


def tree_clean(allow_prefixes=('tests/', 'loop/', 'docs/audit/', 'tools/mutation/')):
    rc = subprocess.run(['git', 'status', '--porcelain'], cwd=REPO,
                        capture_output=True, text=True)
    dirty = []
    for line in rc.stdout.splitlines():
        f = line[3:].strip()
        if not any(f.startswith(p) for p in allow_prefixes):
            dirty.append(line)
    return (not dirty), dirty


def save_patch(m):
    rc = subprocess.run(['git', 'diff', '--', m['file']], cwd=REPO,
                        capture_output=True, text=True)
    out = REPO / 'loop' / 'mutants' / f"{m['id']}.patch"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# {m['id']} [{m['category']}] {m['file']}\n"
              f"# {m['desc']}\n")
    out.write_text(header + rc.stdout)


def run_one(m, log_dir, full_timeout, ci_only=False, baseline=None):
    """Returns a result dict. Guarantees the file is restored."""
    res = {'id': m['id'], 'category': m['category'], 'file': m['file'],
           'desc': m['desc'], 'status': 'ERROR', 'killed_by': None,
           'lanes': [], 'seconds': 0.0}
    t0 = time.time()
    path = original = None
    try:
        path, original = apply_mutant(m)
        save_patch(m)

        rc, out = build()
        (log_dir / f"{m['id']}-build.log").write_text(out[-40000:])
        if rc != 0:
            # A mutant that does not compile is not a test-suite result; it is a
            # broken mutant. Report it as such rather than counting it killed.
            res['status'] = 'BUILD_FAIL'
            return res

        # CI lane always runs in full (~0.4s), never short-circuited: "would the merge gate have caught
        # it" and "does the repo contain a test that catches it" are different questions, both wanted.
        res['ci_killed_by'] = None
        for b, extra in CI_LANES:
            rc, out = run_binary(b, timeout=full_timeout, extra_args=extra)
            tag = b + ('-ci' if extra else '')
            (log_dir / f"{m['id']}-{tag}.log").write_text(out[-200000:])
            fails = failing_tests(out)
            crash = crashed(rc, out)
            res['lanes'].append({'binary': tag, 'rc': rc, 'failed': fails,
                                 'crashed': crash, 'ci': True})
            new = new_failures(tag, fails, baseline)
            if (new or crash) and res['ci_killed_by'] is None:
                res['ci_killed_by'] = (f"{tag}: " + ', '.join(new[:5])) if new \
                    else f"{tag}: crashed (rc={rc})"

        if res['ci_killed_by']:
            res['status'] = 'KILLED'
            res['killed_by'] = res['ci_killed_by']
            return res

        if ci_only:
            # "Would the merge gate have caught it" on its own. The GPU lanes
            # need a free card and a quiet host; this question does not.
            res['status'] = 'SURVIVED_CI'
            return res

        done = {b for b, _ in CI_LANES if _ is None}
        order = ([m['focus']] if m.get('focus') else []) + \
                [b for b in BINARIES if b != m.get('focus')]
        for b in order:
            if b in done:
                continue
            done.add(b)
            rc, out = run_binary(b, timeout=full_timeout)
            (log_dir / f"{m['id']}-{b}.log").write_text(out[-200000:])
            fails = failing_tests(out)
            crash = crashed(rc, out)
            res['lanes'].append({'binary': b, 'rc': rc, 'failed': fails, 'crashed': crash})
            if rc == 124:
                res['status'] = 'TIMEOUT'
                return res
            new = new_failures(b, fails, baseline)
            if new or crash:
                res['status'] = 'KILLED'
                res['killed_by'] = (f"{b}: " + ', '.join(new[:5])) if new \
                    else f"{b}: crashed (rc={rc})"
                return res
        res['status'] = 'SURVIVED'
        return res
    except Exception as e:  # noqa: BLE001 — must still restore below
        res['status'] = 'ERROR'
        res['error'] = str(e)
        return res
    finally:
        if path is not None and original is not None:
            restore(path, original)
        res['seconds'] = round(time.time() - t0, 1)
        ok, dirty = tree_clean()
        res['tree_clean_after'] = ok
        if not ok:
            res['dirty'] = dirty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--catalogue', default=str(Path(__file__).parent / 'catalogue.json'))
    ap.add_argument('--only', default='')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--baseline-only', action='store_true')
    ap.add_argument('--verify-anchors', action='store_true',
                    help="check every mutant's `find` still matches exactly "
                         "once, without injecting anything. A stale anchor is "
                         "a mutant that silently stopped testing (M50 had one "
                         "on 2026-09-02, its target had been refactored).")
    ap.add_argument('--ci-only', action='store_true',
                    help="only answer 'would `ctest -L unit` have caught it': "
                         "runs the three CI lanes and stops. No GPU, no card "
                         "contention, and the verdict CI actually delivers. "
                         "A mutant surviving here is recorded SURVIVED_CI, "
                         "which is NOT the same as surviving the repo's tests.")
    ap.add_argument('--print-env', action='store_true',
                    help='print the model env each GPU lane gets (paths checked under '
                         'IMP_MODELS_DIR) and exit; no build, no GPU.')
    ap.add_argument('--env-file', default='',
                    help='write that env as docker --env-file lines to this path and exit '
                         '(recheck.sh reads it).')
    ap.add_argument('--timeout', type=int, default=2400)
    ap.add_argument('--out', default=str(REPO / 'loop' / 'evidence' / 'mutation-results.json'))
    args = ap.parse_args()

    catalogue = json.loads(Path(args.catalogue).read_text())['mutants']
    if args.only:
        want = set(args.only.split(','))
        catalogue = [m for m in catalogue if m['id'] in want]

    if args.list:
        for m in catalogue:
            print(f"{m['id']:5s} {m['category']:14s} {m['file']}: {m['desc']}")
        return 0

    if args.verify_anchors:
        bad = 0
        for m in catalogue:
            f = REPO / m['file']
            if not f.exists():
                print(f"  MISSING FILE  {m['id']}  {m['file']}")
                bad += 1
                continue
            n = f.read_text(errors='replace').count(m['find'])
            if n != 1:
                print(f"  ANCHOR x{n}     {m['id']}  {m['file']}: {m['desc'][:70]}")
                bad += 1
        print(f"anchors: {len(catalogue) - bad}/{len(catalogue)} match exactly once")
        return 1 if bad else 0

    lanes = list(CI_LANES) if args.ci_only else \
        ([(b, None) for b in BINARIES] + [(b, e) for b, e in CI_LANES if e is not None])
    # A models dir invisible here reads as "every checkpoint missing": mount it at its host path.
    if not Path(MODELS).is_dir():
        print(f'run.py: models dir {MODELS} not visible here (IMP_MODELS_DIR); '
              'mount it at its host path', file=sys.stderr)
        if not args.print_env:
            return 2
    LANE_ENV.update(lane_env(say=lambda s: print(s, file=sys.stderr)))
    if args.env_file:
        Path(args.env_file).write_text(''.join(f'{k}={v}\n' for k, v in LANE_ENV.items()))
        return 0
    if args.print_env:
        print(f'models dir: {MODELS}')
        for b, extra in lanes:
            tag = b + ('-ci' if extra else '')
            print(f'lane {tag}: ' + ' '.join(f'{k}={v}' for k, v in LANE_ENV.items()))
        print(f'set: {len(LANE_ENV)}, unset: {len(MODEL_ENV) - len(LANE_ENV)}')
        return 0

    ok, dirty = tree_clean()
    if not ok:
        print('REFUSING TO START: production tree is dirty:', file=sys.stderr)
        print('\n'.join(dirty), file=sys.stderr)
        return 2

    log_dir = REPO / 'loop' / 'evidence' / 'mutants'
    log_dir.mkdir(parents=True, exist_ok=True)
    BACKUP.mkdir(parents=True, exist_ok=True)

    print('[baseline] building clean tree ...', flush=True)
    rc, out = build()
    if rc != 0:
        print('baseline build FAILED', file=sys.stderr)
        (log_dir / 'baseline-build.log').write_text(out[-40000:])
        return 2
    baseline = {}
    for b, extra in lanes:
        rc, out = run_binary(b, timeout=args.timeout, extra_args=extra)
        tag = b + ('-ci' if extra else '')
        (log_dir / f'baseline-{tag}.log').write_text(out[-200000:])
        baseline[tag] = {'rc': rc, 'failed': failing_tests(out),
                         'crashed': crashed(rc, out)}
        print(f'  baseline {tag}: rc={rc} failed={baseline[tag]["failed"]}', flush=True)
    (REPO / 'loop' / 'evidence' / 'mutation-baseline.json').write_text(
        json.dumps(baseline, indent=1))
    if args.baseline_only:
        return 0

    results = []
    for i, m in enumerate(catalogue, 1):
        print(f"[{i}/{len(catalogue)}] {m['id']} {m['category']}: {m['desc']}",
              flush=True)
        # run_one discounts baseline reds per lane. The old per-result pass here reverted a kill
        # whenever ANY lane held only pre-existing reds: M12 (70 new reds in test-attention) -> SURVIVED.
        r = run_one(m, log_dir, args.timeout, ci_only=args.ci_only, baseline=baseline)
        print(f"    -> {r['status']} ({r['seconds']}s) {r['killed_by'] or ''}",
              flush=True)
        if not r.get('tree_clean_after', True):
            print('    !! TREE DIRTY AFTER REVERT — STOPPING', file=sys.stderr)
            results.append(r)
            break
        results.append(r)
        Path(args.out).write_text(json.dumps(results, indent=1))

    Path(args.out).write_text(json.dumps(results, indent=1))
    killed = sum(1 for r in results if r['status'] == 'KILLED')
    # SURVIVED_CI belongs in the denominator: it IS a survival, of the only
    # suite the merge gate runs. Leaving it out made a --ci-only run print
    # "15/15 = 100.0%" while five mutants walked through (2026-09-02).
    scored = sum(1 for r in results
                 if r['status'] in ('KILLED', 'SURVIVED', 'SURVIVED_CI'))
    label = 'CI-lane mutation score' if args.ci_only else 'Mutation score'
    other = [f"{s_}={n}" for s_, n in sorted(
        {r['status']: sum(1 for x in results if x['status'] == r['status'])
         for r in results}.items()) if s_ not in ('KILLED', 'SURVIVED', 'SURVIVED_CI')]
    print(f'\n{label}: {killed}/{scored} = '
          f'{100.0 * killed / scored if scored else 0:.1f}%'
          + (f"   (excluded: {', '.join(other)})" if other else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
