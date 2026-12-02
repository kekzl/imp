#!/usr/bin/env python3
"""Split map for a large class: which methods and fields group into extractable concerns.

For each member function of CLASS (declared in HEADER, counted like tools/check_class_size.py) it
finds the out-of-line definition under src/, the data members its body touches and the members it
calls. --cluster NAME=REGEX (repeatable, first match wins, matched against the defining file)
groups methods by file; methods with no out-of-line body are the "inline" cluster.

Per cluster: methods, body lines, fields touched, fields no other cluster touches, methods other
clusters call (its interface), and incoming calls per caller cluster.

Usage (imp:lint, repo root):
  python3 tools/analysis/class_split_map.py Engine src/runtime/engine.h \
      --cluster speculation='engine_spec_|engine_dspark' --cluster core='engine\\.cpp'
  ... --json map.json    # raw per-method map
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location("ccs", os.path.join(REPO, "tools", "check_class_size.py"))
ccs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ccs)


def class_members(header, cls):
    """(methods {name: [decl lines]}, fields {name: decl line}) declared directly in the class body."""
    text = ccs.blank_noise(open(header).read())
    m = re.search(rf"^class {cls}\b[^;]*?\{{", text, re.M) or re.search(rf"\b(?:class|struct) {cls}\b[^;]*?\{{", text)
    if not m:
        sys.exit(f"class {cls} not found in {header}")
    depth, i, head, line, hl = 1, m.end(), [], text[:m.end()].count("\n") + 1, 0
    methods, fields = {}, {}
    while depth > 0 and i < len(text):
        c = text[i]
        if c == "\n":
            line += 1
        if c in ";{}":
            h = re.sub(r"\s+", " ", "".join(head)).strip()
            while (a := ccs.ACCESS.match(h)):
                h = h[a.end():]
            if depth == 1 and c in ";{" and h:
                if ccs._is_member_function(h):
                    f = re.search(r"(~?[A-Za-z_]\w*)\s*\(", ccs._strip_angles(ccs._strip_template_prefix(h)))
                    if f:
                        methods.setdefault(f.group(1), []).append(hl)
                elif not ccs.NON_MEMBER.match(h) and not h.startswith(("struct", "class", "enum")):
                    ids = re.findall(r"[A-Za-z_]\w*", re.split(r"\s*(?:=|\{|\[)", h, maxsplit=1)[0])
                    if ids:
                        fields[ids[-1]] = hl
            depth += 1 if c == "{" else -1 if c == "}" else 0
            head = []
        elif head or not c.isspace():
            if not head:
                hl = line
            head.append(c)
        i += 1
    return methods, fields


def definitions(cls, methods, fields):
    """{method: {file, members, calls, loc}} from column-0 `CLS::name(` definitions under src/."""
    pat = re.compile(rf"^[^\s#/].*?\b{cls}::(~?\w+)\s*\(", re.M)
    out = {}
    files = glob.glob(os.path.join(REPO, "src/**/*.cpp"), recursive=True) + \
        glob.glob(os.path.join(REPO, "src/**/*.cu"), recursive=True)
    for path in sorted(files):
        raw = open(path, errors="replace").read()
        if f"{cls}::" not in raw:
            continue
        t = ccs.blank_noise(raw)
        for m in pat.finditer(t):
            b, semi = t.find("{", m.end()), t.find(";", m.end())
            if b < 0 or 0 <= semi < b:
                continue
            d, k = 0, b
            while k < len(t):
                d += {"{": 1, "}": -1}.get(t[k], 0)
                if d == 0:
                    break
                k += 1
            toks = set(re.findall(r"[A-Za-z_]\w*", t[b:k]))
            e = out.setdefault(m.group(1), {"file": os.path.relpath(path, REPO), "members": set(),
                                            "calls": set(), "loc": 0})
            e["members"] |= toks & set(fields)
            e["calls"] |= (toks & set(methods)) - {m.group(1)}
            e["loc"] += t[b:k].count("\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cls")
    ap.add_argument("header")
    ap.add_argument("--cluster", action="append", default=[], help="NAME=REGEX on the defining file")
    ap.add_argument("--json", help="write the per-method map here")
    a = ap.parse_args()
    clusters = [tuple(c.split("=", 1)) for c in a.cluster]
    methods, fields = class_members(a.header, a.cls)
    defs = definitions(a.cls, methods, fields)

    def cluster_of(name):
        if name not in defs:
            return "inline"
        for cname, rx in clusters:
            if re.search(rx, defs[name]["file"]):
                return cname
        return "other"

    cl = {n: cluster_of(n) for n in methods}
    users = defaultdict(set)
    for n, e in defs.items():
        for f in e["members"]:
            users[f].add(cl[n])
    iface, incoming = defaultdict(set), defaultdict(lambda: defaultdict(int))
    for n, e in defs.items():
        for c in e["calls"]:
            if cl[c] != cl[n]:
                iface[cl[c]].add(c)
                incoming[cl[c]][cl[n]] += 1

    n_decl = sum(len(v) for v in methods.values())
    print(f"{a.cls}: {n_decl} member function declarations ({len(methods)} names), {len(fields)} fields, "
          f"{len(methods) - len(set(methods) & set(defs))} without an out-of-line body")
    print(f"fields by number of clusters touching them: "
          f"{dict(sorted(defaultdict(int, {k: sum(1 for u in users.values() if len(u) == k) for k in range(1, 12)}).items()))}"
          f", none: {len(fields) - len(users)}")
    print(f"{'cluster':15} {'meth':>4} {'loc':>5} {'flds':>4} {'own':>4} {'iface':>5}  called from")
    for cname in [c for c, _ in clusters] + ["other", "inline"]:
        ms = [n for n, c in cl.items() if c == cname]
        if not ms:
            continue
        loc = sum(defs[n]["loc"] for n in ms if n in defs)
        fs = set().union(*(defs[n]["members"] for n in ms if n in defs)) if any(n in defs for n in ms) else set()
        own = sum(1 for f in fs if users[f] == {cname})
        ins = ", ".join(f"{k} {v}" for k, v in sorted(incoming[cname].items(), key=lambda kv: -kv[1]))
        print(f"{cname:15} {len(ms):4d} {loc:5d} {len(fs):4d} {own:4d} {len(iface[cname]):5d}  {ins}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({n: {"cluster": cl[n], "decl_lines": methods[n],
                           **({"file": defs[n]["file"], "loc": defs[n]["loc"],
                               "members": sorted(defs[n]["members"]), "calls": sorted(defs[n]["calls"])}
                              if n in defs else {})} for n in methods}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
