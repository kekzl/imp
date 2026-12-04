#!/usr/bin/env python3
"""DoLa A/B on closed-book TriviaQA: greedy vs dola_layers arms against one running imp-server.

Each question goes out once per arm (temperature 0, thinking off, short-answer system prompt); a
hit = any normalized alias inside the normalized answer (TriviaQA normalized_aliases). Prints
accuracy, flips against the base arm (base wrong -> arm right / base right -> arm wrong) and the
mean wall time per request.

Stdlib only.
  python3 tools/analysis/dola_factual_ab.py --fetch 300 --data /w/tqa.jsonl   # datasets-server rows API
  python3 tools/analysis/dola_factual_ab.py --data /w/tqa.jsonl --url http://localhost:8080 [--n 300]
"""

import argparse
import json
import re
import string
import sys
import time
import urllib.request

ARMS = {
    "base": {},
    "low": {"dola_layers": "low"},
    "high": {"dola_layers": "high"},
    "low_norm": {"dola_layers": "low", "dola_layer_norm": True},
    "high_norm": {"dola_layers": "high", "dola_layer_norm": True},
}
SYSTEM = "Answer the trivia question with the answer only: a few words, no sentence, no explanation."


def fetch(n, path):
    rows, off = [], 0
    while len(rows) < n:
        url = ("https://datasets-server.huggingface.co/rows?dataset=mandarjoshi/trivia_qa"
               f"&config=rc.nocontext&split=validation&offset={off}&length=100")
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)["rows"]
        if not page:
            break
        for it in page:
            row = it["row"]
            rows.append({"q": row["question"], "aliases": row["answer"]["normalized_aliases"]})
        off += 100
    with open(path, "w", encoding="utf-8") as f:
        for row in rows[:n]:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {min(n, len(rows))} questions to {path}")


def norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def ask(url, model, q, extra, max_tokens):
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
            "temperature": 0, "max_tokens": max_tokens, "enable_thinking": False}
    body.update(extra)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.load(r)
    dt = time.perf_counter() - t0
    return out["choices"][0]["message"].get("content") or "", out.get("usage", {}).get("completion_tokens", 0), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", type=int, default=0)
    ap.add_argument("--data", required=True)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--model", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--dump", default="")
    ap.add_argument("--extra", action="append", default=[], help='NAME=JSON request fields, e.g. mid={"dola_layers":[16,24]}')
    a = ap.parse_args()
    for e in a.extra:
        name, _, body = e.partition("=")
        ARMS[name] = json.loads(body)
    if a.fetch:
        fetch(a.fetch, a.data)
        return 0
    qs = [json.loads(line) for line in open(a.data, encoding="utf-8")]
    if a.n:
        qs = qs[:a.n]
    arms = a.arms.split(",")
    hits = {k: [] for k in arms}
    toks = {k: 0 for k in arms}
    wall = {k: 0.0 for k in arms}
    dump = open(a.dump, "w", encoding="utf-8") if a.dump else None
    for i, row in enumerate(qs):
        for k in arms:
            ans, nt, dt = ask(a.url, a.model, row["q"], ARMS[k], a.max_tokens)
            na = norm(ans)
            hit = any(al and norm(al) in na for al in row["aliases"])
            hits[k].append(hit)
            toks[k] += nt
            wall[k] += dt
            if dump:
                dump.write(json.dumps({"i": i, "arm": k, "q": row["q"], "a": ans, "hit": hit}) + "\n")
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(qs)} " + " ".join(f"{k}={sum(hits[k])}" for k in arms), flush=True)
    n = len(qs)
    print(f"\n{'arm':<10} {'acc':>7} {'hits':>5} {'+vs base':>8} {'-vs base':>8} {'tok/req':>7} {'s/req':>6}")
    for k in arms:
        up = sum(1 for b, x in zip(hits.get("base", hits[k]), hits[k]) if x and not b)
        dn = sum(1 for b, x in zip(hits.get("base", hits[k]), hits[k]) if b and not x)
        print(f"{k:<10} {100 * sum(hits[k]) / n:6.1f}% {sum(hits[k]):5d} {up:8d} {dn:8d} "
              f"{toks[k] / n:7.1f} {wall[k] / n:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
