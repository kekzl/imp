#!/usr/bin/env python3
"""Checks the web UI chat import caps (index.html importLimitError + #import-file) in headless Chromium, no GPU.

Loads index.html via file://, evaluates importLimitError() at and one past every cap, then imports
files through #import-file: an oversize one must be refused with a toast and add no chat.

    docker run --rm -v "$PWD":/src:ro mcr.microsoft.com/playwright/python:v1.55.0-noble \
        bash -c 'pip install -q playwright==1.55.0 && python /src/tools/imp-server/webui/dev/import_test.py'

Prints PASS/FAIL per case and "FAILS: <n>"; exit code 1 if any case fails.
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

INDEX = Path(__file__).resolve().parent.parent / "index.html"

# JS: one assistant message with n logprob / lens / sae rows; tops per row from the arguments.
HELPERS = """
const tops = (n, mk) => Array.from({ length: n }, (_, i) => mk(i));
const answer = ({ rows = 1, lp = 5, layers = 2, lt = 5, sae = 8, wire = false } = {}) => ({
  role: "assistant", content: "x",
  logprobs: tops(rows, () => ["a", -0.1, tops(lp, (i) => ["t" + i, -1])]),
  lens: tops(rows, () => tops(layers, () => wire ? { rank: 1, logprob: -0.1, entropy: 0.5, top: tops(lt, (i) => ({ token: "t" + i, logprob: -1 })) }
                                                 : [1, -0.1, 0.5, tops(lt, (i) => ["t" + i, -1])])),
  sae: tops(rows, () => wire ? { l0: 3, err: 0.1, features: tops(sae, (i) => ({ id: i, act: 1 })) } : [3, 0.1, tops(sae, (i) => [i, 1])]),
});
const chat = (msgs) => ({ messages: [{ role: "user", content: "hi" }, ...msgs] });
"""

# (name, JS expression for the raw conversation list, True = must be accepted)
CASES = [
    ("own export shape", "[chat([answer()])]", True),
    ("1000 chats", "tops(1000, () => chat([]))", True),
    ("1001 chats", "tops(1001, () => chat([]))", False),
    ("10000 messages", "[{ messages: tops(10000, () => ({ role: 'user', content: 'a' })) }]", True),
    ("10001 messages", "[{ messages: tops(10001, () => ({ role: 'user', content: 'a' })) }]", False),
    ("262144 rows", "[chat([{ role: 'assistant', content: 'x', logprobs: tops(262144, () => ['a', -0.1, []]) }])]", True),
    ("262145 logprob rows", "[chat([{ role: 'assistant', content: 'x', logprobs: tops(262145, () => ['a', -0.1, []]) }])]",
     False),
    ("262145 lens rows", "[chat([{ role: 'assistant', content: 'x', lens: tops(262145, () => null) }])]", False),
    ("262145 sae rows", "[chat([{ role: 'assistant', content: 'x', sae: tops(262145, () => null) }])]", False),
    ("6 top logprobs", "[chat([answer({ lp: 6 })])]", False),
    ("256 lens layers", "[chat([answer({ layers: 256 })])]", True),
    ("257 lens layers", "[chat([answer({ layers: 257 })])]", False),
    ("6 lens tops", "[chat([answer({ lt: 6 })])]", False),
    ("6 lens tops, wire form", "[chat([answer({ lt: 6, wire: true })])]", False),
    ("9 SAE features", "[chat([answer({ sae: 9 })])]", False),
    ("9 SAE features, wire form", "[chat([answer({ sae: 9, wire: true })])]", False),
    ("64 versions of an answer", "[chat([{ ...answer(), alts: [null, ...tops(63, () => [answer()])] }])]", True),
    ("65 versions of an answer", "[chat([{ ...answer(), alts: [null, ...tops(64, () => [answer()])] }])]", False),
    ("10001 messages, hidden in versions", "[chat([{ ...answer(), alts: [null, tops(10000, () => ({ role: 'user', content: 'a' }))] }])]", False),
    ("6 top logprobs inside a version", "[chat([{ ...answer(), alts: [null, [answer({ lp: 6 })]] }])]", False),
    ("100 versions deep", "[chat([tops(100, () => 0).reduce((m) => ({ role: 'assistant', content: 'x', alts: [null, [m]] }), answer())])]", False),
    ("malformed rows pass to sanitizeConv", "[chat([{ role: 'assistant', content: 'x', logprobs: [7, null], lens: [3], sae: ['x'] }])]",
     True),
]

TITLES = '() => [...document.querySelectorAll("#convs .t")].map((t) => t.textContent)'


def main():
    fails = 0

    def check(name, passed, detail=""):
        nonlocal fails
        if not passed:
            fails += 1
        print(("PASS " if passed else "FAIL ") + name + ("" if passed else " :: " + str(detail)))

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(INDEX.as_uri())
        for name, expr, accept in CASES:
            why = page.evaluate(f"() => {{ {HELPERS} return importLimitError({expr}); }}")
            check(name, (why == "") == accept, why or "accepted")

        def import_file(name, payload):
            page.set_input_files("#import-file", files={"name": name, "mimeType": "application/json", "buffer": payload})
            page.wait_for_function("() => document.getElementById('toast').textContent !== ''")
            text = page.evaluate("() => document.getElementById('toast').textContent")
            page.evaluate("() => { document.getElementById('toast').textContent = ''; }")
            return text

        oversize = json.dumps({"format": "imp-webui", "version": 1, "conversations": [
            {"title": "Too big", "messages": [{"role": "user", "content": "hi"},
                          {"role": "assistant", "content": "x", "logprobs": [["a", -0.1, [["t", -1]] * 6]]}]}]})
        text = import_file("big.json", oversize.encode())
        check("oversize file refused with a toast", "big.json not imported" in text and "limit is 5" in text, text)
        check("oversize file adds no chat", "Too big" not in page.evaluate(TITLES), page.evaluate(TITLES))
        ok = json.dumps({"conversations": [
            {"title": "Within caps", "messages": [{"role": "user", "content": "hi"},
                                                  {"role": "assistant", "content": "x",
                                                   "logprobs": [["a", -0.1, [["t", -1]] * 5]]}]}]})
        text = import_file("ok.json", ok.encode())
        check("file within the caps imports", text.startswith("Imported 1 chat"), text)
        # Foreign keys and wrong types inside versions must not reach the page.
        evil = json.dumps({"conversations": [{"title": "Evil", "messages": [
            {"role": "user", "content": "hi", "images": ["https://example.com/track.png"]},
            {"role": "assistant", "content": "<img src=x onerror=alert(1)>", "model": {"a": 1}, "cut": "<b>", "evil": 1,
             "stats": {"tps": "9", "trace": ["x", 1]}, "alts": [7, None, "x", [], [{"role": "system", "content": "x"}]]}]}]})
        import_file("evil.json", evil.encode())
        got = page.evaluate("() => cur.messages[1]")
        check("hostile fields dropped", got is not None and "evil" not in got and "model" not in got and "cut" not in got and "alts" not in got, got)
        check("remote image dropped, markup inert", page.evaluate("() => !log.querySelector('.body img')"))
        browser.close()
    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
