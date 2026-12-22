#!/usr/bin/env python3
"""Behaviour tests of the web UI chat in headless Chromium against its own dev/mock_server.py, no GPU.

Covers what a user loses when it breaks: queued messages, kept versions, stopped and interrupted answers,
two tabs, older localStorage data, backup and restore, the preview sandbox, long chats.

    docker run --rm -v "$PWD":/src:ro mcr.microsoft.com/playwright/python:v1.55.0-noble \
        bash -c 'pip install -q playwright==1.55.0 && python /src/tools/imp-server/webui/dev/chat_test.py'

Prints PASS/FAIL per check and "FAILS: <n>"; exit code 1 if any check fails. An argument filters by case name.
"""
import base64
import json
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
PORT = 9097
URL = f"http://localhost:{PORT}/"
IDLE = "() => !live && /idle|stopped|error|next message/.test(document.getElementById('state').textContent)"
FAILS = 0


def check(name, passed, detail=""):
    global FAILS
    if not passed:
        FAILS += 1
    print(("PASS " if passed else "FAIL ") + name + ("" if passed else " :: " + str(detail)), flush=True)


class Page:
    """One browser context (own localStorage) with the request bodies and errors it produced."""

    def __init__(self, browser, seed=None, **ctx):
        self.ctx = browser.new_context(viewport={"width": 1280, "height": 820}, accept_downloads=True, **ctx)
        self.bodies, self.errors, self.foreign = [], [], []
        if seed is not None:
            self.ctx.add_init_script("if (!localStorage.getItem('seeded')) { localStorage.setItem('seeded', '1');"
                                     + "".join(f"localStorage.setItem({json.dumps(k)}, {json.dumps(v)});" for k, v in seed.items()) + "}")
        self.p = self.tab()

    def tab(self):
        p = self.ctx.new_page()
        p.on("pageerror", lambda e: self.errors.append(str(e)))
        p.on("request", self._request)
        p.goto(URL)
        p.wait_for_function(IDLE)
        return p

    def _request(self, r):
        if not r.url.startswith((URL, "data:", "blob:", "about:")):
            self.foreign.append(r.url)
        if r.method == "POST" and r.url.endswith("/chat/completions"):
            self.bodies.append(json.loads(r.post_data))

    def send(self, text, wait=True):
        self.p.fill("#prompt", text)
        self.p.press("#prompt", "Enter")
        if wait:
            self.idle()

    def idle(self):
        self.p.wait_for_function(IDLE, timeout=30000)

    def writing(self, chars=60):
        self.p.wait_for_function("(n) => (live?.turn.body.textContent.length || 0) > n", arg=chars, timeout=15000)

    def js(self, expr, arg=None):
        return self.p.evaluate(expr, arg)

    def roles(self):
        return self.js("() => cur.messages.map((m) => m.role[0]).join('')")

    def toast(self):
        return self.js("() => document.getElementById('toast').textContent")


def queue(b):
    t = Page(b)
    t.send("nothink long first", wait=False)
    t.writing()
    t.send("nothink second", wait=False)
    check("queue: Enter does not stop the running answer", t.js("() => !!live && !document.getElementById('queue').hidden"))
    t.p.wait_for_function("() => cur.messages.length === 4 && !live", timeout=30000)
    check("queue: the queued message is sent after the answer", t.bodies[-1]["messages"][-1]["content"] == "nothink second", t.bodies[-1])
    check("queue: the first answer is whole", t.js("() => cur.messages[1].finish") == "stop")
    t.send("nothink long third", wait=False)
    t.writing()
    t.send("take me back", wait=False)
    t.p.click("#send")
    t.idle()
    check("queue: stopping hands the queued text back", t.p.input_value("#prompt") == "take me back" and t.roles() == "uauaua", t.roles())


def stop_and_continue(b):
    t = Page(b)
    t.send("nothink long one", wait=False)
    t.writing()
    t.p.keyboard.press("Escape")
    t.idle()
    before = t.js("() => cur.messages[1].content")
    check("stop: the partial answer is kept and marked", bool(before) and t.js("() => cur.messages[1].cut") == "stopped")
    t.p.click(".act-cont")
    t.idle()
    check("continue: goes on inside the same answer",
          t.roles() == "ua" and t.js("() => cur.messages[1].content").startswith(before) and len(t.js("() => cur.messages[1].content")) > len(before))
    check("continue: sent as continue_final_message", t.bodies[-1].get("continue_final_message") is True)
    check("continue: the mark is gone", t.js("() => cur.messages[1].cut") is None)
    t.send("slow nothink", wait=False)
    time.sleep(0.3)
    t.p.keyboard.press("Escape")
    t.idle()
    check("stop before the first token: text back, no dangling turn", t.roles() == "ua" and t.p.input_value("#prompt") == "slow nothink")


def versions(b):
    t = Page(b)
    t.send("nothink question")
    t.js("() => { cur.messages[1].content = 'FIRST VERSION'; }")
    t.p.click(".turn.last .act-regen")
    t.idle()
    check("regenerate: the old answer is kept", t.p.text_content(".turn.last .vers").strip() == "2/2")
    t.p.click(".turn.last .act-prev")
    check("versions: back to the first", t.p.text_content(".turn.last > .body").strip() == "FIRST VERSION")
    t.send("nothink follow up")
    check("versions: only the shown thread is sent", [m["content"] for m in t.bodies[-1]["messages"]][:2] == ["nothink question", "FIRST VERSION"])
    t.p.hover(".turn.is-user >> nth=0")
    t.p.click(".turn.is-user >> nth=0 >> .act-edit")
    t.p.fill(".edit-box textarea", "nothink edited")
    t.p.press(".edit-box textarea", "Enter")
    t.idle()
    check("edit: starts a new thread", t.roles() == "ua" and t.js("() => cur.messages[0].content") == "nothink edited")
    t.p.click(".turn.is-user .act-prev")
    check("edit: the old thread comes back whole", t.roles() == "uaua" and t.js("() => cur.messages[1].content") == "FIRST VERSION", t.roles())
    t.p.reload()
    t.p.wait_for_function(IDLE)
    check("versions survive a reload", t.js("() => [cur.messages[0].alts.length, cur.messages[1].alts.length, cur.messages.length]") == [2, 2, 4])
    # A failing second attempt must leave the first answer where it was.
    t.p.route("**/v1/chat/completions", lambda r: r.fulfill(status=500, body='{"error":{"message":"boom"}}'))
    keep = t.js("() => JSON.stringify(cur.messages)")
    t.p.click(".turn.last .act-regen")
    t.idle()
    check("regenerate failed: nothing lost", t.js("() => JSON.stringify(cur.messages)") == keep)
    check("regenerate failed: the reason is shown", "boom" in t.p.text_content(".fault"))
    t.p.click(".turn.is-user >> nth=0 >> .act-edit")
    t.p.fill(".edit-box textarea", "doomed edit")
    t.p.press(".edit-box textarea", "Enter")
    t.p.wait_for_selector(".edit-box textarea")
    check("edit failed: thread restored, edit still open",
          t.js("() => JSON.stringify(cur.messages)") == keep and t.p.input_value(".edit-box textarea") == "doomed edit")
    check("versions: no script errors", not t.errors, t.errors)


def failures(b):
    t = Page(b)
    t.send("fail400 please")
    check("failed send: text back in the box, no dangling turn", t.p.input_value("#prompt") == "fail400 please" and t.roles() == "")
    t.send("nothink failmid")
    check("dropped connection: partial kept, Continue offered", t.js("() => cur.messages[1]?.cut") == "broken" and t.p.is_visible(".act-cont"))
    t.send("nothink empty")
    check("empty answer: says so, no dangling turn", "without any text" in t.p.text_content(".fault") and t.roles() == "ua", t.roles())
    t.p.fill("#prompt", "")
    t.ctx.set_offline(True)
    t.send("nothink offline", wait=False)
    t.p.wait_for_selector(".fault")
    check("server gone: says so and waits", "did not answer" in t.p.text_content(".fault") and "waiting" in t.p.text_content("#state"))
    t.ctx.set_offline(False)
    t.p.wait_for_function(IDLE, timeout=15000)
    t.p.press("#prompt", "Enter")
    t.idle()
    check("server back: works without a reload", t.roles() == "uaua", t.roles())


def two_chats(b):
    t = Page(b)
    t.send("nothink long alpha", wait=False)
    t.writing()
    t.p.click("#newchat")
    check("other chat: opens while an answer runs", t.js("() => !!live && cur.messages.length === 0"))
    t.send("beta", wait=False)
    check("other chat: one answer at a time, text stays", t.p.input_value("#prompt") == "beta" and "still writing" in t.toast())
    t.p.wait_for_function("() => !live", timeout=30000)
    check("other chat: the answer lands where it was asked",
          t.js("() => convs.find((c) => titleOf(c).includes('alpha')).messages.length") == 2 and t.roles() == "")
    t.p.click("#toast button")
    check("other chat: Show opens it", t.roles() == "ua")


def interrupted(b):
    t = Page(b)
    t.send("nothink long page closes", wait=False)
    t.writing()
    t.p.reload()
    t.p.wait_for_function(IDLE)
    check("reload mid-answer: the text so far is saved", t.js("() => cur.messages[1]?.cut") == "closed" and len(t.js("() => cur.messages[1].content")) > 50)
    t.send("slow nothink unanswered", wait=False)
    time.sleep(0.4)
    t.p.reload()
    t.p.wait_for_function(IDLE)
    check("reload before the first token: Get an answer offered", t.p.is_visible(".act-retry"))
    t.p.click(".act-retry")
    t.idle()
    check("Get an answer answers", t.roles() == "uaua")


def two_tabs(b):
    t = Page(b)
    t.send("nothink from tab one")
    other = t.tab()
    other.keyboard.press("Control+Shift+O")
    other.fill("#prompt", "nothink from tab two")
    other.press("#prompt", "Enter")
    other.wait_for_function("() => cur.messages.length === 2 && !live", timeout=20000)
    time.sleep(0.6)
    t.send("nothink more in tab one")
    time.sleep(0.6)
    saved = t.js("() => JSON.parse(localStorage.getItem('imp.ui.convs')).map((c) => c.messages.length).sort()")
    check("two tabs: neither erases the other's chats", saved == [2, 4], saved)


OLD = [{"id": "old1", "title": "", "created": 1.7e12, "updated": 1.7e12, "system": "Be brief.", "messages": [
    {"role": "user", "content": "old question", "images": ["data:image/png;base64,iVBORw0KGgo="]},
    {"role": "assistant", "content": "old **answer**", "reasoning": "hm", "finish": "length",
     "stats": {"count": 12, "tps": 81.3, "ttft": 550, "wall": 900, "cached": 0, "joules": 20.5, "watts": 268, "used": 95, "prompt": 83,
               "reasoning": 4, "evicted": 0, "maxTokens": 12}, "logprobs": [["old", -0.1, [["old", -0.1], ["new", -2.5]]]]},
    {"role": "user", "content": "Continue exactly where your previous answer stopped. Do not repeat anything and do not add a preamble.", "hidden": True},
    {"role": "assistant", "content": "the rest", "cont": True, "finish": "stop", "branchAt": 3}]},
    {"id": "old2", "title": "Renamed", "created": 1.6e12, "updated": 1.6e12, "system": "", "messages": [{"role": "user", "content": "x"}]}]


def old_data(b):
    seed = {"imp.ui.convs": json.dumps(OLD), "imp.ui.current": "old1", "imp.ui.theme": "light",
            "imp.ui.params": json.dumps({"temp": "0.3", "maxtok": "999", "topk": "40", "thinking": False, "bans": "delve"})}
    t = Page(b, seed)
    check("old data: every chat and message loads", t.js("() => convs.map((c) => c.messages.length)") == [4, 1], t.js("() => convs.map((c) => c.messages.length)"))
    check("old data: settings, theme and system prompt",
          t.js("() => [el('temp').value, el('maxtok').value, el('topk').value, el('thinking').checked, el('bans').value, el('system').value, isLight()]")
          == ["0.3", "999", "40", False, "delve", "Be brief.", True])
    check("old data: renders", t.p.text_content(".turn.is-model >> nth=0 >> css=> .body") == "old answer" and t.p.is_visible(".thumbs-row img"))
    t.js("() => flushConvs()")
    kept = json.loads(t.js("() => localStorage.getItem('imp.ui.convs')"))
    check("old data: saved again without loss", kept == OLD, kept)


def backup(b):
    t = Page(b)
    t.send("nothink one")
    t.p.click(".turn.last .act-regen")
    t.idle()
    t.p.keyboard.press("Control+Shift+O")
    t.send("nothink two")
    t.p.click("#chats-menu")
    with t.p.expect_download() as d:
        t.p.click("text=Back up all chats")
    raw = Path(d.value.path()).read_bytes()
    fresh = Page(b)
    fresh.p.set_input_files("#import-file", files={"name": "all.json", "mimeType": "application/json", "buffer": raw})
    fresh.p.wait_for_function("() => /Imported 2 chats/.test(el('toast').textContent)")
    check("backup: all chats come back with their versions",
          sorted(fresh.js("() => convs.map((c) => c.messages.at(-1).alts?.length ?? 1)")) == [1, 2])


def delete_undo(b):
    t = Page(b)
    t.send("nothink precious")
    t.p.click("#convs .conv-more")
    t.p.click(".menu .danger")
    gone = t.js("() => convs.some((c) => c.messages.length)")
    t.p.click("#toast button")
    check("delete: undo brings the chat back", gone is False and t.roles() == "ua")


def attach(b):
    t = Page(b)
    code = "def f():\n    '''\n    ```\n    x\n    ```\n    '''\n"
    t.p.set_input_files("#attach-file", files=[{"name": "tool.py", "mimeType": "text/x-python", "buffer": code.encode()},
                                               {"name": "blob.bin", "mimeType": "application/octet-stream", "buffer": b"\x00\x01\xff"}])
    t.p.wait_for_selector(".thumb .file")
    check("attach: a binary file is refused", "not a text file" in t.toast() and t.js("() => files.length") == 1)
    t.send("nothink review this")
    sent = t.bodies[-1]["messages"][-1]["content"]
    check("attach: the file travels in a fence longer than its own", sent.startswith("nothink review this\n\ntool.py:\n````py\n") and sent.endswith("\n````"), sent)
    check("attach: shown as one code block", t.js("() => document.querySelectorAll('.is-user pre').length") == 1)


HITS = []


class Leak(BaseHTTPRequestHandler):
    """What really reaches another origin: the browser also reports requests its CSP blocked."""

    def do_GET(self):  # noqa: N802
        HITS.append(self.path)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_):
        pass


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def image(b):
    t = Page(b)
    t.p.set_input_files("#attach-file", files={"name": "imp.png", "mimeType": "image/png", "buffer": base64.b64decode(PNG)})
    t.p.wait_for_selector(".thumb img")
    t.send("nothink what is this")
    parts = t.bodies[-1]["messages"][-1]["content"]
    check("image: sent as image_url", isinstance(parts, list) and parts[-1]["image_url"]["url"].startswith("data:image/"), parts)
    t.p.click(".act-zoom")
    check("image: opens large", t.p.is_visible("#light img"))
    t.p.keyboard.press("Escape")
    t.p.click("#model")
    t.p.click(".menu >> text=Llama")
    t.send("nothink swap")
    t.p.wait_for_function("() => models.find((m) => m.loaded)?.id.startsWith('Llama')")
    t.p.set_input_files("#attach-file", files={"name": "imp.png", "mimeType": "image/png", "buffer": base64.b64decode(PNG)})
    t.p.wait_for_function("() => /cannot read images/.test(el('toast').textContent)")
    check("image: refused for a text-only model", t.p.is_hidden("#thumbs"))


def preview(b):
    leak = HTTPServer(("localhost", 0), Leak)
    threading.Thread(target=leak.serve_forever, daemon=True).start()
    away = f"http://localhost:{leak.server_port}"
    t = Page(b)
    t.ctx.request.get(away + "/control")
    check("preview: the leak listener hears requests", HITS == ["/control"], HITS)
    HITS.clear()
    page = ("```html\n<p id=o>no</p><script>let r = []; try { r.push(parent.document.title) } catch { r.push('parent blocked') }"
            "try { localStorage.x = 1; r.push('storage') } catch { r.push('storage blocked') }"
            f"fetch('{URL}v1/models').then(() => r.push('net')).catch(() => r.push('net blocked')).finally(() => {{ o.textContent = r.join(', ') }})</script>"
            f"<img src='{away}/leak.png'>\n```")
    t.js("(s) => { cur.messages.push({ role: 'user', content: 'x' }, { role: 'assistant', content: s }); showConversation(); }", page)
    check("preview: nothing runs before the click", t.js("() => !document.querySelector('iframe')"))
    t.p.click(".preview-code")
    time.sleep(0.8)
    out = t.p.frames[-1].text_content("#o")
    check("preview: runs, cut off from page, storage and network", out == "parent blocked, storage blocked, net blocked", out)
    t.p.frames[-1].evaluate("(u) => { location.href = u + '/?q=leak'; }", away)
    time.sleep(0.4)
    check("preview: no request leaves, also not by navigation", not HITS, HITS)
    leak.shutdown()
    t.p.keyboard.press("Escape")
    try:
        t.p.wait_for_function("() => !document.querySelector('iframe')", timeout=2000)
        check("preview: closing ends the frame", True)
    except Exception:  # noqa: BLE001
        check("preview: closing ends the frame", False, t.js("() => document.activeElement.outerHTML.slice(0, 200)"))


def model_limits(b):
    t = Page(b)
    t.p.click("#open-panel")
    t.p.fill("#bans", "delve")
    t.p.click("#model")
    t.p.click(".menu >> text=gemma")
    check("picker: says when the model loads", "loads with your next message" in t.p.text_content("#state"))
    t.send("nothink swap")
    t.p.wait_for_function("() => models.find((m) => m.loaded)?.id.startsWith('gemma')")
    check("limits: the request names the picked model", t.bodies[-1]["model"].startswith("gemma"))
    t.send("nothink again")
    check("limits: a refused field is switched off and not sent", t.p.is_disabled("#bans") and "banned_strings" not in t.bodies[-1])
    check("answers name their model", "gemma" in t.p.text_content(".turn.last .who-name"))
    t.p.select_option("#spec", "off")
    t.send("nothink plain")
    check("speculation off is sent", t.bodies[-1].get("speculative") is False)


def speculation(b):
    t = Page(b)
    t.send("nothink spec run")
    t.p.click(".turn.last .act-stats")
    check("speculation: accepted share shown", "%" in t.p.text_content("#p-acc") and t.p.is_visible("#spec-box"))
    check("pace: every answer keeps its trace", t.js("() => cur.messages[1].stats.trace.length") == 48)


def palette(b):
    t = Page(b)
    t.send("nothink where is the zebra")
    for i in range(3):
        t.send(f"nothink filler {i}")
    t.p.keyboard.press("Control+Shift+O")
    t.p.keyboard.press("Control+k")
    t.p.fill("#pal-q", "filler 1")
    t.p.keyboard.press("Enter")
    check("palette: opens the chat at the message", t.js("() => { const r = log.querySelector('[data-idx=\"4\"]').getBoundingClientRect(); return cur.messages.length === 8 && r.top > 0 && r.bottom < innerHeight; }"))
    t.p.keyboard.press("Control+k")
    t.p.fill("#pal-q", "dashboard")
    t.p.keyboard.press("Enter")
    check("palette: runs a command", t.p.is_visible("#dash"))


def streaming_equals_final(b):
    t = Page(b)
    for word in ("rich", "clock", "plain"):
        t.send(f"nothink {word}", wait=False)
        t.writing(20)
        t.js("() => { const n = live.turn.body; window.last = ''; window.ob = new MutationObserver(() => { const c = n.cloneNode(true); c.querySelector('.caret')?.remove(); window.last = [...c.children].map((x) => x.innerHTML).join(''); }); window.ob.observe(n, { childList: true, subtree: true }); }")
        t.idle()
        same = t.js("() => { ob.disconnect(); const d = document.createElement('div'); d.innerHTML = markup(cur.messages.at(-1).content); const whole = d.innerHTML; const m = cur.messages.at(-1).content;"
                    " let at = 0, parts = ''; for (let i = 1; i <= m.length; i++) { const c = stableCut(m.slice(0, i), at); if (c > at) { parts += markup(m.slice(at, c)); at = c; } } d.innerHTML = parts + markup(m.slice(at)); return d.innerHTML === whole && at > 0; }")
        check(f"streaming: block by block equals the whole ({word})", same)


def long_chat(b):
    para = "Some prose with **bold** and `code`.\n\n```python\nfor i in range(10):\n    print(i)\n```\n\n- a\n- b\n\n"
    msgs = [m for i in range(300) for m in ({"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": para * 3})]
    t = Page(b, {"imp.ui.convs": json.dumps([{"id": "big", "title": "Big", "messages": msgs}]), "imp.ui.current": "big"})
    ms = t.js("() => { const a = performance.now(); renderTranscript(); void log.offsetHeight; return performance.now() - a; }")
    check("long chat: a repaint of 600 turns stays under 50 ms", ms < 50, f"{ms:.1f} ms")
    check("long chat: opens at the end", t.js("() => atBottom()"))
    t.send("nothink next")
    check("long chat: follows the answer", t.js("() => atBottom()") and t.roles()[-2:] == "ua")
    t.js("() => { log.scrollTop = 0; }")
    t.p.wait_for_selector("#jump:not([hidden])")
    t.p.click("#jump")
    t.p.wait_for_function("() => atBottom()")
    check("long chat: Latest jumps down", True)


def access(b):
    for width in (1280, 390):
        t = Page(b)
        t.p.set_viewport_size({"width": width, "height": 800})
        t.send("rich")
        bad = t.js("""() => [...document.querySelectorAll('button, input:not([type=file]), select, textarea')].filter((n) => {
            const name = n.getAttribute('aria-label') || n.textContent.trim() || n.title || (n.labels && [...n.labels].map((l) => l.textContent.trim()).join(''));
            return !name; }).map((n) => n.outerHTML.slice(0, 90))""")
        check(f"every control has a name ({width}px)", not bad, bad)
        check(f"no sideways scrolling ({width}px)", t.js("() => document.documentElement.scrollWidth <= innerWidth && log.scrollWidth <= log.clientWidth"))
        check(f"no script errors, no foreign requests ({width}px)", not t.errors and not t.foreign, t.errors + t.foreign)


CASES = [queue, stop_and_continue, versions, failures, two_chats, interrupted, two_tabs, old_data, backup, delete_undo, attach, image,
         preview, model_limits, speculation, palette, streaming_equals_final, long_chat, access]


def main():
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    mock = subprocess.Popen([sys.executable, str(HERE / "mock_server.py"), "--port", str(PORT), "--itl", "6", "--swap-delay", "0.3"],
                            stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(URL + "health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.1)
        with sync_playwright() as pw:
            for case in CASES:
                if want not in case.__name__:
                    continue
                browser = pw.chromium.launch()  # one per case: the mock's loaded model is the only shared state
                try:
                    case(browser)
                except Exception as e:  # noqa: BLE001
                    check(case.__name__ + " ran to its end", False, str(e).split("\n")[0])
                browser.close()
    finally:
        mock.terminate()
    print("FAILS:", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
