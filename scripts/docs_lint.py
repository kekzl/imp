#!/usr/bin/env python3
"""Documentation linter. Six checks fail the build; staleness only warns.

That split was undocumented until #1683, which found the header claiming all
seven were blocking while check 7 appended to `warnings` and the exit code read
`errors` alone. Staleness stays a warning on purpose - a date does not tell you
whether the content moved - but it says so now, and the commit marker it sits
next to is checked and reported (see check 3).

The point of each check is that it catches a class of defect this repo has
actually shipped before, not that it enforces a style:

  1. forbidden tokens  - a datacenter-Blackwell feature named as an imp feature.
                         The delimitation itself is legitimate and lives in ONE
                         allowlisted place.
  2. unprovenanced     - a throughput number without a [PROV: ...] block near
     numbers             it. "decode 287" with no model and no date is how a
                         figure outlives the measurement it came from.
  3. frontmatter       - every in-scope doc declares exactly one layer, so a
                         reader knows whether it may assume CUDA knowledge.
  4. generated drift   - a PERF block hand-edited away from its source.
  5. dead links        - an internal link to a file or `#anchor` that does not exist.
  6. size budgets      - README and the CLAUDE.md hierarchy; docs/ pages, limits in
                         tools/filesize_thresholds.toml [thresholds.docs].
  8. prose             - marketing/filler words (tools/docs_lint.toml) anywhere in scope;
                         a docs/ paragraph over [paragraph] max_sentences.
  7. staleness         - `verified:` older than 180 days is a warning, listed
                         printed as WARN; `--write-stale` alone writes them to
                         docs/audit/docs-rewrite/STALE.md (hooks and CI never do).

Records (archives, append-only ledgers, journals) are EXCLUDED. A record is a
statement about one dated afternoon; demanding a freshness refresh on it would
be demanding that history be rewritten.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import re
import subprocess
import tomllib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# --- scope -----------------------------------------------------------------

EXCLUDED_PREFIXES = (
    "docs/archive/",
    "docs/audit/",
    "docs/plans/",
    "third_party/",
    "build/",
    "build-dev/",
)
EXCLUDED_FILES = {
    "CHANGELOG.md",          # append-only
    "docs/MISSION_JOURNAL.md",  # append-only
    "docs/VRAM_AUDIT.md",    # append-only, says so in its own title
    "AUDIT.md",              # running findings log
    # Verbatim licence text (Apache-2.0 body + upstream notices): not
    # documentation, must not be reworded for a lint rule.
    "THIRD_PARTY_LICENSES.md",
    # ROADMAP.md is a dated research record (a gap list, not a schedule): its numbers narrate how
    # each gap was measured or refuted, so PROV-block stripping would destroy the record.
    # Reader-facing distillation (LIMITATIONS.md/DESIGN_DECISIONS.md/PERF.md) IS linted.
    "docs/ROADMAP.md",
}
EXCLUDED_SUBSTRINGS = (".pytest_cache/", "node_modules/")

# Only ARCHITECTURE.md may spell out what consumer Blackwell lacks (docs/internals/ is
# allowlisted as a whole, but this delimitation must stay maintained in one place).
# L2 docs may derive kernel rationale from it; L0/L1 just link, never repeat it.
DELIMITATION_ALLOWLIST = {"docs/internals/ARCHITECTURE.md"}
DELIMITATION_ALLOWLIST_PREFIXES = ("docs/internals/",)

# Agent-layer files may name the architecture boundary as a guardrail; that is
# their job. They are size-budgeted instead.
AGENT_FILES_ALLOWLIST = {"CLAUDE.md", "AGENTS.md"}

FORBIDDEN = [
    (r"\btcgen05\b", "tcgen05"),
    (r"\bTMEM\b", "TMEM"),
    (r"\bwgmma\b|\bWGMMA\b", "wgmma"),
    (r"\bsm_100\b", "sm_100"),
    (r"\bsm_90a?\b", "sm_90"),
    (r"\bHopper\b", "Hopper"),
    (r"1258\s*tok/s", "the stale 1258 tok/s figure"),
    # (?<![\d.]) so a legitimate ratio like "1.20x behind" is not mistaken for
    # the stale "20x behind vLLM" headline this rule exists to keep out.
    (r"(?<![\d.])20\s*[x×]\s+behind", "the stale '20x behind vLLM' claim"),
]

# A throughput/ratio figure that must carry provenance.
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:k\s*)?(?:tok/s|tokens/s|x faster|x behind)\b")
PROV_RE = re.compile(r"\[PROV:")

# Docs that declare per-row provenance in their own header convention (BENCHMARKS.md,
# GOAL.md, MODELS.md), predating this linter: the rule is "no number without provenance", not
# a specific syntax, so they keep their convention instead of being rewritten into [PROV:] blocks.
PROV_HEADER_ALLOWLIST = {"docs/BENCHMARKS.md", "docs/GOAL.md", "docs/MODELS.md"}
PROV_HEADER_RE = re.compile(r"commit|re-measured|measured", re.I)

# The metadata header is an HTML comment, not YAML frontmatter: GitHub renders YAML
# frontmatter as a visible table, which would open README.md with metadata instead of the project.
# Legacy `---` form is still accepted so a file is never silently unchecked.
FRONTMATTER_RE = re.compile(r"\A(?:<!--\n(.*?)\n-->|---\n(.*?)\n---)\n", re.S)
VALID_LAYERS = {"L0", "L1", "L2", "L3"}

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
ANCHOR_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)#\s]*)#([^)\s]+)\)")

with open(ROOT / "tools" / "docs_lint.toml", "rb") as _f:
    _PROSE = tomllib.load(_f)
with open(ROOT / "tools" / "filesize_thresholds.toml", "rb") as _f:
    _DOCS_LIMITS = tomllib.load(_f)["thresholds"]["docs"]
PROSE_WORDS_RE = re.compile(
    r"\b(?:" + "|".join(w for ws in _PROSE["words"].values() for w in ws) + r")\b", re.I)
MAX_SENTENCES = _PROSE["paragraph"]["max_sentences"]
SENTENCE_END_RE = re.compile(r"[.!?](?=\s)")
ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e|vs|etc|cf|approx|incl|resp|no|Fig|Sec)\.", re.I)
DOCS_MAX_TOKENS = _DOCS_LIMITS["doc_tokens"]
DOCS_MAX_LINE_CHARS = _DOCS_LIMITS["line_chars"]
DOCS_LONG_LINE_PINS = _DOCS_LIMITS.get("long_lines", {})

README_MAX_LINES = _DOCS_LIMITS["readme"]
CLAUDE_ROOT_MAX_TOKENS = 2000
CLAUDE_DIR_MAX_TOKENS = 800
STALE_DAYS = 180
# L3 files (the CLAUDE.md tree, AGENTS.md) load into every agent session, so a verified: date
# the file's own history contradicts is an error, not a warning. Grace covers the gap between
# a PR's authoring day and its squash-merge day.
L3_VERIFIED_GRACE_DAYS = 14
# commit: marker is checked against whether the FILE ITSELF changed since, not a commit count
# (a count threshold is arbitrary; #1683 found a case 133 commits stale that a count would have missed).
_COMMIT_DEPTH_CACHE: dict = {}


def _edits_since(sha: str, path: str):
    """Commits touching `path` after `sha`, minus the commit that wrote the `commit:` line (the
    verification itself; it left every header on main at "edited 1x", 2026-11-28). None if `sha`
    is not an ancestor of HEAD: a squashed branch sha sits in a local clone (CI found 6, local 0)."""
    key = (sha, path)
    if key in _COMMIT_DEPTH_CACHE:
        return _COMMIT_DEPTH_CACHE[key]
    import subprocess
    val = None
    try:
        if subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"],
                          capture_output=True, timeout=10).returncode == 0:
            base = sha
            writer = subprocess.run(
                ["git", "log", "-1", "--format=%H", r"-G^commit:[[:space:]]*[0-9a-f]", "--", path],
                capture_output=True, text=True, timeout=10).stdout.strip()
            if writer and subprocess.run(["git", "merge-base", "--is-ancestor", sha, writer],
                                         capture_output=True, timeout=10).returncode == 0:
                base = writer
            out = subprocess.run(["git", "rev-list", "--count", f"{base}..HEAD", "--", path],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                val = int(out.stdout.strip())
    except Exception:
        val = None
    _COMMIT_DEPTH_CACHE[key] = val
    return val


def _last_edit_date(path: str):
    """Author date of the newest commit touching `path`; None without usable history
    (no git, shallow clone, untracked file)."""
    import subprocess
    try:
        shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"],
                                 capture_output=True, text=True, cwd=ROOT, timeout=10)
        if shallow.returncode != 0 or shallow.stdout.strip() == "true":
            return None
        out = subprocess.run(["git", "log", "-1", "--format=%as", "--", path],
                             capture_output=True, text=True, cwd=ROOT, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return dt.date.fromisoformat(out.stdout.strip())
    except Exception:
        pass
    return None


BASELINE = ROOT / "tests" / "perf_baseline.json"


def _ignored_paths(candidates: list[str]) -> set[str]:
    """The subset of `candidates` that .gitignore excludes (#1663).

    Without this the linter walks whatever happens to be in the tree. A local
    scratch directory - `_audit/` during the 2026-08 audit - produced 160
    errors on every run, and the working answer became `| grep -v '^FAIL
    _audit/'`. A gate whose output has to be filtered by hand is one command
    away from not being read at all.

    `git check-ignore` rather than `git ls-files`: a doc that is written but
    not yet added is still in scope, and would otherwise pass locally and fail
    in CI. Falls back to "nothing is ignored" when git is unavailable, which is
    the old behaviour.
    """
    if not candidates:
        return set()
    try:
        r = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            input="\n".join(candidates),
            capture_output=True, text=True, cwd=ROOT, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    # exit 0 = some paths ignored, 1 = none, 128 = not a git repo
    if r.returncode not in (0, 1):
        return set()
    return {line.strip() for line in r.stdout.splitlines() if line.strip()}


def in_scope(rel: str) -> bool:
    # Dot-directories are agent state, skills and GitHub templates. They are
    # not repository documentation: `.claude/skills/sm120-cuda-expert` names
    # tcgen05 precisely because its job is to stop an agent reaching for it.
    if rel.startswith("."):
        return False
    if rel in EXCLUDED_FILES:
        return False
    if any(s in rel for s in EXCLUDED_SUBSTRINGS):
        return False
    return not rel.startswith(EXCLUDED_PREFIXES)


def approx_tokens(text: str) -> int:
    """Cheap, stable proxy: ~4 chars per token. Exactness is not the point,
    catching a file that doubled in size is."""
    return len(text) // 4


# Layer is a property of the PATH (docs-layers table), not the header: a docs/ file declaring
# L2 would demote its own provenance errors to warnings (AUDIT_ARCH_2026 J-7).
# Paths outside the four homes keep whatever layer they declare.
def _layer_for_path(rel: str):
    if rel == "README.md":
        return "L0"
    if rel.startswith("docs/internals/"):
        return "L2"
    if rel.startswith("docs/") and "/" not in rel[len("docs/"):]:
        return "L1"
    if rel == "AGENTS.md" or rel.endswith("CLAUDE.md"):
        return "L3"
    return None


def check_file(path: pathlib.Path, rel: str, errors: list, warnings: list) -> None:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    layer = None

    # 3. frontmatter
    m = FRONTMATTER_RE.match(text)
    if not m:
        errors.append(f"{rel}: missing frontmatter (needs layer/audience/verified/commit)")
    else:
        fm = m.group(1) or m.group(2)
        # audience: and commit: were declared but read by no line until #1683: 40 docs carried a
        # stale commit: field unnoticed while main moved on past it.
        for field in ("audience", "commit"):
            if not re.search(rf"^{field}:\s*\S+", fm, re.M):
                errors.append(f"{rel}: frontmatter has no `{field}:`")
        cm = re.search(r"^commit:\s*([0-9a-f]{7,40})", fm, re.M)
        if cm:
            edits = _edits_since(cm.group(1), rel)
            if edits is None:
                warnings.append(f"{rel}: commit {cm.group(1)} is not in this history")
            elif edits > 0:
                warnings.append(
                    f"{rel}: edited {edits}x since the commit it says it was verified "
                    f"against ({cm.group(1)})")
        lm = re.search(r"^layer:\s*(\S+)", fm, re.M)
        if not lm:
            errors.append(f"{rel}: frontmatter has no `layer:`")
        elif lm.group(1) not in VALID_LAYERS:
            errors.append(f"{rel}: unknown layer {lm.group(1)!r}, expected one of {sorted(VALID_LAYERS)}")
        else:
            layer = lm.group(1)
            expected = _layer_for_path(rel)
            if expected and layer != expected:
                errors.append(
                    f"{rel}: declares layer {layer} but lives where {expected} files live "
                    f"(the layer follows the path, not the header)")
        # 7. staleness
        vm = re.search(r"^verified:\s*(\d{4}-\d{2}-\d{2})", fm, re.M)
        if vm:
            verified = dt.date.fromisoformat(vm.group(1))
            age = (dt.date.today() - verified).days
            if age > STALE_DAYS:
                warnings.append(f"{rel}: verified {age} days ago")
            if _layer_for_path(rel) == "L3":
                last = _last_edit_date(rel)
                if last is not None and (last - verified).days > L3_VERIFIED_GRACE_DAYS:
                    errors.append(
                        f"{rel}: verified {verified} but last edited {last}; re-read the "
                        f"file and bump `verified:` and `commit:`")

    # 1. forbidden tokens
    if (rel not in DELIMITATION_ALLOWLIST
            and rel not in AGENT_FILES_ALLOWLIST
            and not rel.startswith(DELIMITATION_ALLOWLIST_PREFIXES)):
        for i, line in enumerate(lines, 1):
            for pat, name in FORBIDDEN:
                if re.search(pat, line):
                    errors.append(
                        f"{rel}:{i}: names {name}. The sm_120a delimitation belongs in "
                        f"docs/internals/ARCHITECTURE.md; link there instead of restating it."
                    )
                    break

    # Severity depends on layer: L0/L1 numbers are claims to a reader who can't check them, so
    # must carry a referent or fail. L2 numbers are usually an experiment result the surrounding
    # text describes (often refuted); a hard failure there would push authors to delete rather
    # than document.
    if rel in PROV_HEADER_ALLOWLIST and not PROV_HEADER_RE.search("\n".join(lines[:40])):
        errors.append(
            f"{rel}: is allowlisted for inline provenance but its header no longer "
            f"declares that convention. Either restore the declaration or move to [PROV:] blocks."
        )

    for i, line in enumerate(lines, 1):
        if not NUMBER_RE.search(line):
            continue
        if rel in PROV_HEADER_ALLOWLIST:
            continue
        window = "\n".join(lines[max(0, i - 12): i + 12])
        if PROV_RE.search(window):
            continue
        msg = f"{rel}:{i}: throughput figure with no [PROV: ...] block within 12 lines"
        if layer in ("L2", "L3"):
            warnings.append(msg)
        else:
            errors.append(msg)

    # 5. dead internal links
    for i, line in enumerate(lines, 1):
        for target in LINK_RE.findall(line):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel}:{i}: dead link -> {target}")

    # 5b. dead anchors: `[x](<doc>#a)` and `[x](#a)` must name a heading or an explicit id.
    for i, line in enumerate(lines, 1):
        for target, anchor in ANCHOR_LINK_RE.findall(line):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            dest = path if not target else (path.parent / target).resolve()
            if dest.suffix != ".md" or not dest.exists():
                continue
            if anchor.lower() not in _anchors(dest):
                errors.append(f"{rel}:{i}: dead anchor -> {target}#{anchor}")

    check_prose(rel, lines, errors, warnings)


def _slug(heading: str) -> str:
    """GitHub heading slug: lowercase, drop punctuation except - and _, spaces to -."""
    h = re.sub(r"`|\*\*|\*|\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip()).lower()
    h = re.sub(r"[^\w\- ]", "", h)
    return h.replace(" ", "-")


_ANCHOR_CACHE: dict = {}


def _anchors(p: pathlib.Path) -> set:
    if p not in _ANCHOR_CACHE:
        seen: dict = {}
        out = set()
        fence = False
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.lstrip().startswith("```"):
                fence = not fence
            if fence:
                continue
            m = re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", ln)
            if m:
                s = _slug(m.group(1))
                n = seen.get(s, 0)
                out.add(s if n == 0 else f"{s}-{n}")
                seen[s] = n + 1
            out.update(a.lower() for a in re.findall(r"""(?:id|name)=["']([^"']+)["']""", ln))
        _ANCHOR_CACHE[p] = out
    return _ANCHOR_CACHE[p]


def _is_docs_page(rel: str) -> bool:
    return (rel.startswith("docs/internals/") or
            (rel.startswith("docs/") and "/" not in rel[len("docs/"):]))


def check_prose(rel: str, lines: list, errors: list, warnings: list) -> None:
    """8. prose rules from tools/docs_lint.toml; 9. docs size: page tokens, line length."""
    page = _is_docs_page(rel)
    if page and (t := approx_tokens("\n".join(lines))) > DOCS_MAX_TOKENS:
        errors.append(f"{rel}: ~{t} tokens > {DOCS_MAX_TOKENS}; split it by topic")
    fence = comment = False
    par: list = []
    start = 0
    long_lines: list = []

    def flush():
        text = ABBREV_RE.sub("", " ".join(par))
        n = len(SENTENCE_END_RE.findall(text + " "))
        if _is_docs_page(rel) and n > MAX_SENTENCES:
            errors.append(f"{rel}:{start}: paragraph of {n} sentences > {MAX_SENTENCES}; use a table or list")
        par.clear()

    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if s.startswith("```"):
            fence = not fence
            flush()
            continue
        if fence:
            continue
        if comment or s.startswith("<!--"):
            comment = "-->" not in s
            continue
        if page and len(ln) > DOCS_MAX_LINE_CHARS:
            long_lines.append(i)
        m = PROSE_WORDS_RE.search(re.sub(r"`[^`]*`", "", s))
        if m:
            errors.append(f"{rel}:{i}: '{m.group(0)}' (tools/docs_lint.toml)")
        if not s or re.match(r"(\||#|[-*+] |\d+\. |>|<|!\[|\[[^\]]*\]:)", s):
            flush()
            continue
        if not par:
            start = i
        par.append(s)
    flush()
    pin = DOCS_LONG_LINE_PINS.get(rel, 0)
    if len(long_lines) > pin:
        errors.append(f"{rel}: {len(long_lines)} lines > {DOCS_MAX_LINE_CHARS} chars (pin {pin}), "
                      f"lines {', '.join(map(str, long_lines[:8]))}; link the detail out")
    elif len(long_lines) < pin:
        warnings.append(f"{rel}: {len(long_lines)} lines > {DOCS_MAX_LINE_CHARS} chars, lower the pin "
                        f"{pin} -> {len(long_lines)} (tools/filesize_thresholds.toml)")


def check_generated_blocks(errors: list) -> None:
    """4. The PERF block must match tests/perf_baseline.json."""
    if not BASELINE.exists():
        errors.append("tests/perf_baseline.json missing; cannot verify generated blocks")
        return
    data = json.loads(BASELINE.read_text())
    decode = data["metrics"]["decode_tps"]["tg128"]
    for rel in ("docs/PERF.md",):
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        block = re.search(r"<!-- PERF:BEGIN -->(.*?)<!-- PERF:END -->", text, re.S)
        if not block:
            errors.append(f"{rel}: no <!-- PERF:BEGIN -->/<!-- PERF:END --> block")
            continue
        if str(decode) not in block.group(1):
            errors.append(
                f"{rel}: PERF block drifted from tests/perf_baseline.json "
                f"(expected decode {decode}). Run scripts/sync_docs.py."
            )


def check_refs_generators_listed(errors: list) -> None:
    """7. Every generator in tests/refs/ has a row in tests/refs/README.md.

    That table is the only index of which golden a generator writes and which
    test consumes it, and rule 1 of that README ("every golden value traces to a
    committed generator") is only checkable through it. Two generators had
    drifted out of it - gen_tokenizer_golden.py and gen_chat_goldens.py - which
    is the repo's recurring shape: the artefact exists, nothing references it,
    and its absence reads like absence of the thing itself.
    """
    refs = ROOT / "tests" / "refs"
    readme = refs / "README.md"
    if not refs.is_dir() or not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    missing = sorted(p.name for p in refs.glob("gen_*.py") if p.name not in text)
    if missing:
        errors.append(
            "tests/refs/README.md: generator(s) with no row in the table: "
            + ", ".join(missing)
            + " — add one naming the golden it writes and the test that consumes it"
        )


def check_budgets(errors: list) -> None:
    """6. README and CLAUDE.md size budgets."""
    readme = ROOT / "README.md"
    n = len(readme.read_text(encoding="utf-8").splitlines())
    if n > README_MAX_LINES:
        errors.append(f"README.md: {n} lines > {README_MAX_LINES}")

    root_claude = ROOT / "CLAUDE.md"
    if root_claude.exists():
        t = approx_tokens(root_claude.read_text(encoding="utf-8"))
        if t > CLAUDE_ROOT_MAX_TOKENS:
            errors.append(f"CLAUDE.md: ~{t} tokens > {CLAUDE_ROOT_MAX_TOKENS}")

    claude_files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("CLAUDE.md")]
    ignored = _ignored_paths(claude_files)
    for rel in claude_files:
        p = ROOT / rel
        if rel == "CLAUDE.md" or rel in ignored or rel.startswith(EXCLUDED_PREFIXES):
            continue
        t = approx_tokens(p.read_text(encoding="utf-8"))
        if t > CLAUDE_DIR_MAX_TOKENS:
            errors.append(f"{rel}: ~{t} tokens > {CLAUDE_DIR_MAX_TOKENS}")


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    candidates = [p.relative_to(ROOT).as_posix() for p in sorted(ROOT.rglob("*.md"))]
    ignored = _ignored_paths(candidates)
    for rel in candidates:
        if rel in ignored or not in_scope(rel):
            continue
        check_file(ROOT / rel, rel, errors, warnings)

    check_generated_blocks(errors)
    check_refs_generators_listed(errors)
    check_budgets(errors)

    if warnings:
        if "--write-stale" in sys.argv[1:]:
            stale = ROOT / "docs" / "audit" / "docs-rewrite" / "STALE.md"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_text(
                "# Stale docs\n\nGenerated by scripts/docs_lint.py. "
                f"Threshold {STALE_DAYS} days.\n\n"
                + "".join(f"- {w}\n" for w in warnings),
                encoding="utf-8",
            )
        for w in warnings:
            print(f"WARN  {w}")

    for e in errors:
        print(f"FAIL  {e}")

    if errors:
        print(f"\ndocs_lint: {len(errors)} error(s), {len(warnings)} warning(s)")
        return 1
    print(f"docs_lint: OK ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
