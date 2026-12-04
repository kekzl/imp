#!/usr/bin/env python3
"""Every mutant in tools/mutation/catalogue.json still applies.

tools/mutation/run.py (apply_mutant) and recheck.sh inject a mutant by replacing `find` with
`replace` in `file`, and refuse it unless `find` occurs exactly once in the file's UTF-8 text.
A refactor that rewrites the anchored lines leaves the mutant refused or skipped: it measures
nothing and nobody notices (18 of 66 anchors matched 0 times on 2026-12-04, M50 on 2026-09-02).

Fails on, per entry:
  missing   `file` does not exist
  anchor xN `find` occurs N != 1 times (exact substring, bytes decoded as UTF-8, no stripping)
  no-op     `replace` == `find`, or a required key (id, file, find, replace, desc) is missing
  dup id    two entries share an `id`

Usage:
    python3 tools/check_mutation_catalogue.py [--catalogue PATH]
    python3 tools/check_mutation_catalogue.py --selftest
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
CATALOGUE = REPO / "tools" / "mutation" / "catalogue.json"
KEYS = ("id", "file", "find", "replace", "desc")


def problems(mutants: list[dict], root: pathlib.Path) -> list[str]:
    """One line per entry that run.py would refuse or that injects nothing."""
    out: list[str] = []
    seen: set[str] = set()
    texts: dict[str, str | None] = {}
    for i, m in enumerate(mutants):
        mid = str(m.get("id", f"#{i}"))
        missing = [k for k in KEYS if not isinstance(m.get(k), str) or not m.get(k)]
        if missing:
            out.append(f"no-op     {mid}: missing key(s) {', '.join(missing)}")
            continue
        if mid in seen:
            out.append(f"dup id    {mid}")
        seen.add(mid)
        if m["find"] == m["replace"]:
            out.append(f"no-op     {mid}: replace == find")
        rel = m["file"]
        if rel not in texts:
            path = root / rel
            texts[rel] = path.read_bytes().decode() if path.is_file() else None
        text = texts[rel]
        if text is None:
            out.append(f"missing   {mid}: {rel}")
            continue
        n = text.count(m["find"])
        if n != 1:
            out.append(f"anchor x{n:<2d}{mid}: {rel}: {m['desc'][:70]}")
    return out


def check(catalogue: pathlib.Path, root: pathlib.Path) -> int:
    mutants = json.loads(catalogue.read_text())["mutants"]
    bad = problems(mutants, root)
    for line in bad:
        print(f"  {line}")
    print(f"mutation catalogue: {len(mutants) - len(bad)}/{len(mutants)} entries apply exactly once"
          if not bad else
          f"mutation catalogue: {len(bad)} problem(s) in {len(mutants)} entries; re-point `find` at "
          "the code the mutant breaks (git log -S '<old find>' -- <file>) or delete the entry")
    return 1 if bad else 0


def selftest() -> int:
    src = "int a = 1;\nint b = 2;\nint b = 2;\n"
    ok_entry = {"id": "M1", "file": "x.cpp", "find": "int a = 1;", "replace": "int a = 0;",
                "desc": "d"}
    cases = [
        ("matches once", [ok_entry], 0),
        ("matches 0 times", [dict(ok_entry, find="int c = 3;")], 1),
        ("matches 2 times", [dict(ok_entry, find="int b = 2;")], 1),
        ("whitespace differs", [dict(ok_entry, find="int a  = 1;")], 1),
        ("missing file", [dict(ok_entry, file="gone.cpp")], 1),
        ("replace == find", [dict(ok_entry, replace="int a = 1;")], 1),
        ("missing key", [{k: v for k, v in ok_entry.items() if k != "replace"}], 1),
        ("duplicate id", [ok_entry, dict(ok_entry, find="int a")], 1),
    ]
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "x.cpp").write_text(src)
        for name, mutants, want in cases:
            got = len(problems(mutants, root))
            if got != want:
                print(f"selftest FAIL: {name}: {got} problem(s), wanted {want}")
                fails += 1
    print(f"selftest: {len(cases) - fails}/{len(cases)} cases")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--catalogue", type=pathlib.Path, default=CATALOGUE)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    return check(args.catalogue, REPO)


if __name__ == "__main__":
    sys.exit(main())
