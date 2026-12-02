#!/usr/bin/env python3
"""Class-size ratchet for imp: member functions declared or defined in a class body.

The file and function gates do not see a god class: Engine spread 277 out-of-line definitions
over 37 TUs and GraphExecutor 211 over 46 (2026-12-02), each file under its limit. This gate
counts what the class body declares, so moving a method to another TU or inline changes nothing.

METRIC: member functions in the class body (constructors, operators, overloads each count;
data members, using/typedef/friend, static_assert and ALL_CAPS macro lines do not). Nested
classes are their own entry. Comments, string literals and preprocessor lines are blanked first.

RULE: a class over `threshold` with no pin FAILs; a pinned class FAILs when it grows past its
pin. A pin that shrank or a class that is gone is a NOTE (re-pin with --update). With
--base-config, a pin added or raised vs the base baseline FAILs: pins only shrink.

Usage:
  python3 tools/check_class_size.py                 # blocking gate
  python3 tools/check_class_size.py --stats         # distribution
  python3 tools/check_class_size.py --update        # rewrite [baseline] from the tree
  python3 tools/check_class_size.py --selftest      # plant each case the gate must catch
  python3 tools/check_class_size.py --base-config <base toml>
"""
import argparse
import os
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    sys.stderr.write("check_class_size.py needs Python 3.11+ (tomllib)\n")
    sys.exit(2)

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS)
DEFAULT_CONFIG = os.path.join(TOOLS, "class_size_baseline.toml")
ROOTS = ("src", "tools")
SRC_EXT = (".h", ".hpp", ".cuh", ".cpp", ".cu")
SKIP_DIRS = {"third_party", "build", "build-dev", "__pycache__", "webui"}

CLASS_HEAD = re.compile(r"^(?:typedef\s+)?(class|struct)\b(.*)$", re.S)
NON_MEMBER = re.compile(r"^(using|typedef|friend|static_assert|enum|namespace|template\s*<\s*>)\b")
ACCESS = re.compile(r"^(public|private|protected)\s*:(?!:)\s*")


def blank_noise(text):
    """Comments, string/char literals and preprocessor lines -> spaces; newlines kept."""
    out, i, n = [], 0, len(text)
    line_start = True
    while i < n:
        c = text[i]
        if line_start and c in " \t":
            out.append(c)
            i += 1
            continue
        if line_start and c == "#":
            while i < n:  # directive, with backslash continuations
                if text[i] == "\n" and (i == 0 or text[i - 1] != "\\"):
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        line_start = c == "\n"
        if text.startswith("//", i):
            e = text.find("\n", i)
            e = n if e < 0 else e
            out.append(" " * (e - i))
            i = e
        elif text.startswith("/*", i):
            e = text.find("*/", i + 2)
            e = n if e < 0 else e + 2
            out.append(re.sub(r"[^\n]", " ", text[i:e]))
            i = e
        elif c == "R" and text.startswith('R"', i) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            p = text.find("(", i + 2)
            delim = text[i + 2:p] if p >= 0 else ""
            e = text.find(")" + delim + '"', p) if p >= 0 else -1
            e = n if e < 0 else e + len(delim) + 2
            out.append(re.sub(r"[^\n]", " ", text[i:e]))
            i = e
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * (j - i - 1) + (c if j < n else ""))
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _strip_angles(s):
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"<[^<>()]*>", "", s)
    return s


def _strip_template_prefix(h):
    if not h.startswith("template"):
        return h
    i = h.find("<")
    if i < 0:
        return h
    depth = 0
    for k in range(i, len(h)):
        depth += {"<": 1, ">": -1}.get(h[k], 0)
        if depth == 0:
            return h[k + 1:].strip()
    return h


def _class_name(rest):
    rest = re.sub(r"\[\[.*?\]\]|alignas\s*\([^)]*\)", " ", rest)
    rest = re.split(r"(?<!:):(?!:)", rest, maxsplit=1)[0]
    words = [w for w in re.findall(r"[A-Za-z_]\w*", _strip_angles(rest)) if w != "final"]
    return words[-1] if words else ""


def _is_member_function(h):
    h = _strip_template_prefix(h)
    if not h or NON_MEMBER.match(h):
        return False
    if re.search(r"\boperator\b", h):
        return "=" not in h.split("operator", 1)[0]
    s = _strip_angles(h)
    m = re.search(r"(~?[A-Za-z_]\w*)\s*\(", s)
    if not m or "=" in s[:m.start()]:
        return False
    name = m.group(1).lstrip("~")
    return not (name.isupper() and "_" in name or name in ("alignas", "decltype", "__attribute__"))


def classes_in(text):
    """{qualified class name: (first line, member function count)} for one file."""
    t = blank_noise(text)
    stack = []  # (kind, name) per open brace: kind in ns/class/other
    head, out, head_line = [], {}, 1
    line = 1

    def cur_class():
        return stack[-1][1] if stack and stack[-1][0] == "class" else None

    def norm(parts):
        h = re.sub(r"\s+", " ", "".join(parts)).strip()
        while (m := ACCESS.match(h)):
            h = h[m.end():]
        return h

    for c in t:
        if c == "\n":
            line += 1
        if c in ";{}":
            h = norm(head)
            cls = cur_class()
            if c == "{":
                kind, name = "other", None
                outer_ok = not stack or stack[-1][0] in ("ns", "class")
                th = _strip_template_prefix(h)
                cm = CLASS_HEAD.match(th) if outer_ok else None
                if cls and _is_member_function(h) and not cm:
                    out[cls] = (out[cls][0], out[cls][1] + 1)
                elif cm and "(" not in _strip_angles(cm.group(2)).split(":")[0]:
                    nm = _class_name(cm.group(2))
                    if nm:
                        kind, name = "class", f"{cls}::{nm}" if cls else nm
                        out.setdefault(name, (head_line, 0))
                elif not stack or stack[-1][0] == "ns":
                    if re.match(r"^(inline\s+)?namespace\b|^extern\s*\"?C?\"?\s*$|^extern\b", h):
                        kind = "ns"
                stack.append((kind, name))
            elif c == ";":
                if cls and _is_member_function(h):
                    out[cls] = (out[cls][0], out[cls][1] + 1)
            elif stack:
                stack.pop()
            head = []
            continue
        if not head:
            if c.isspace():
                continue  # leading whitespace: the head starts at its first token
            head_line = line
        head.append(c)
    return out


def scan(root=REPO_ROOT, roots=ROOTS):
    rows = {}
    for r in roots:
        base = os.path.join(root, r)
        for dp, dns, fns in os.walk(base):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
            for fn in sorted(fns):
                if os.path.splitext(fn)[1] not in SRC_EXT:
                    continue
                full = os.path.join(dp, fn)
                rel = os.path.relpath(full, root)
                with open(full, "r", errors="replace") as fh:
                    found = classes_in(fh.read())
                for name, (ln, n) in found.items():
                    rows[f"{rel}::{name}"] = (ln, n)
    return rows


def load(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def check(rows, cfg, base=None):
    thr = cfg["threshold"]
    pins = cfg.get("baseline", {})
    fails, notes = [], []
    for key, (ln, n) in sorted(rows.items()):
        pin = pins.get(key)
        if pin is None and n > thr:
            fails.append(f"FAIL  {key} (line {ln}): {n} member functions > {thr}; move a concern into its own class")
        elif pin is not None and n > pin:
            fails.append(f"FAIL  {key} (line {ln}): {n} member functions > pin {pin}")
        elif pin is not None and n < pin:
            notes.append(f"NOTE  {key}: {n} < pin {pin}")
    for key in sorted(set(pins) - set(rows)):
        notes.append(f"NOTE  {key}: pinned, not found")
    if base is not None:
        bpins = base.get("baseline", {})
        for key, pin in sorted(pins.items()):
            if key not in bpins:
                fails.append(f"FAIL  {key}: pin {pin} added vs the base; pins only shrink")
            elif pin > bpins[key]:
                fails.append(f"FAIL  {key}: pin {bpins[key]} -> {pin} raised vs the base; pins only shrink")
        if cfg["threshold"] > base["threshold"]:
            fails.append(f"FAIL  threshold {base['threshold']} -> {cfg['threshold']} raised vs the base")
    return fails, notes


def update(path, rows, thr):
    with open(path) as f:
        text = f.read()
    head = text.split("\n[baseline]\n")[0].rstrip() + "\n\n[baseline]\n"
    body = "".join(f'"{k}" = {n}\n' for k, (_, n) in sorted(rows.items()) if n > thr)
    with open(path, "w") as f:
        f.write(head + body)


def selftest():
    cases = {
        "plain": ("class A {\npublic:\n  A();\n  ~A();\n  int f(int x) const;\n  void g() { h(); }\n"
                  "  int x_ = 0;\n  std::function<void(int)> cb_;\n  bool operator==(const A&) const;\n"
                  "  static constexpr int kN = compute(3);\n  using T = int;\n  friend void swap(A&, A&);\n"
                  "  IMP_DISALLOW_COPY(A);\n};\n", {"A": 6}),
        "nested+template": ("namespace n {\ntemplate <class T> struct B : public V<T> {\n  struct In { void a(); void b(); };\n"
                            "  template <typename U> U c(U u) { return u; }\n  B() : x_(1), y_{2} {}\n};\n}\n",
                            {"B": 2, "B::In": 2}),
        "noise": ('struct C {\n  // void fake();\n  /* void fake2(); */\n  const char* s = "void f();";\n'
                  "#define X(a) void a();\n  void real();\n};\nenum class E { a, b };\nvoid free_fn(struct C* p) { }\n",
                  {"C": 1}),
    }
    bad = 0
    for name, (src, want) in cases.items():
        got = {k: v[1] for k, v in classes_in(src).items()}
        if got != want:
            print(f"selftest {name}: got {got}, want {want}")
            bad += 1
    if (ln := classes_in("// c\n\nnamespace n {\n\nclass L {\n  void a();\n};\n}\n")["L"][0]) != 5:
        print(f"selftest line: class L reported at line {ln}, want 5")
        bad += 1
    cfg = {"threshold": 2, "baseline": {"p::Big": 5}}
    rows = {"p::Big": (1, 6), "p::New": (1, 3), "p::Ok": (1, 2)}
    fails, _ = check(rows, cfg, base={"threshold": 2, "baseline": {"p::Big": 4}})
    want_fails = ["p::Big (line 1): 6", "p::New (line 1): 3", "p::Big: pin 4 -> 5 raised"]
    for w in want_fails:
        if not any(w in f for f in fails):
            print(f"selftest check: no FAIL containing {w!r} in {fails}")
            bad += 1
    print("selftest:", "OK" if not bad else f"{bad} case(s) failed")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--base-config")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    cfg = load(args.config)
    rows = scan()
    if args.stats:
        counts = sorted((n for _, n in rows.values()), reverse=True)
        print(f"classes={len(counts)} max={counts[0] if counts else 0}")
        for b in (20, 30, 40, 60, 80, 100, 150, 200):
            print(f"  > {b:3d} {sum(1 for c in counts if c > b)}")
        for key, (_, n) in sorted(rows.items(), key=lambda kv: -kv[1][1])[:15]:
            print(f"  {n:4d}  {key}")
        return 0
    if args.update:
        update(args.config, rows, cfg["threshold"])
        print(f"rewrote {args.config}")
        return 0
    base = load(args.base_config) if args.base_config else None
    fails, notes = check(rows, cfg, base)
    for f in fails:
        print(f)
    if notes:
        print(f"NOTE: {len(notes)} pin(s) shrank or are gone; re-pin with --update:")
        for n in notes:
            print("  " + n)
    print(f"class size: {len(rows)} classes, threshold {cfg['threshold']}, "
          f"{len(cfg.get('baseline', {}))} pinned, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
