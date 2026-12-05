#!/usr/bin/env python3
"""Extended degeneration suite for imp-server — on-demand, server-level.

Probes a RUNNING imp-server through /v1/chat/completions (stream and
non-stream) for the failure classes that keep recurring in production and
that the C-API GTest battery (tests/test_degeneration.cpp) cannot see,
because they live in the server layer: chat template, reasoning/think
separation, channel stripping, stop handling, streaming protocol.

Categories (select with --only / --skip):
  repetition       repetition loops, stuck tokens, high-temp stress
  think-leak       reasoning in `content` instead of `reasoning_content`,
                   think tags in user-visible output, truncated-think spill
  special-tokens   raw template/control markers in content
  adherence        prompt-blindness + gross hallucination (exact-answer tasks)
  long-context     needle echo at ~2-3k tokens (catches RoPE/echo bugs)
  kv-growth        same greedy answer before and after the KV pool grows
                   (skips unless kv_cache.growable left room to grow)
  multi-turn       state carry across turns, turn-2 garble
  ple-isolation    concurrent requests: seq 0 identical across different neighbours
                   (per-sequence state under batched decode; runtime.deterministic=true)
  stream           stream/non-stream consistency, SSE termination

Stdlib-only (urllib) — runs on the clean host, no venv, no container.

There are two modes:
  * default — the hand-coded category probes below (deep, server-protocol focused).
  * --corpus — the large data-driven adversarial battery in degen_corpus.jsonl
    (~250 prompts across the same failure classes; grow it by editing JSONL,
    not Python). Each record declares its own prompt/messages, params, and the
    checks to apply (no_loop, no_markers, no_think_tags, no_reasoning_opener,
    contains, needle, max_words, json_parse, finish_set, vocab_div, stream_eq).

Usage:
  python3 tools/analysis/degen_suite.py                       # localhost:8080
  python3 tools/analysis/degen_suite.py --url http://host:8081
  python3 tools/analysis/degen_suite.py --only think-leak,repetition
  python3 tools/analysis/degen_suite.py --corpus              # full ~250-prompt battery
  python3 tools/analysis/degen_suite.py --corpus --only adherence,long-context
  python3 tools/analysis/degen_suite.py --quick               # short probes
  python3 tools/analysis/degen_suite.py --json report.json
  python3 tools/analysis/degen_suite.py --skip-deterministic  # e.g. Qwen3.6
                                        (non-deterministic at temp=0 — skips
                                        the stream==non-stream equality check)

Exit code: 0 = all pass (XFAIL allowed), 1 = at least one FAIL or XPASS, 2 = server unreachable.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "degen_corpus.jsonl")

# Markers that must NEVER appear in user-visible content: ChatML, Gemma channels/turns, Llama
# instruct, generic pads (PR #442 regression class: turn markers sampled at high temperature).
SPECIAL_MARKERS = [
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<pad>", "<unk>",
    "<|channel>", "<channel|>", "<start_of_turn>", "<end_of_turn>",
    "[INST]", "[/INST]", "<<SYS>>", "<|user|>", "<|assistant|>",
    "<think>", "</think>",
    # NUL byte: byte-level-BPE models can emit the 0x00 byte token —
    # observed live on Qwen3.6-NVFP4 (alternating token/NUL right after
    # server start). Never valid in text output.
    "\x00",
]

# Meta-reasoning openers: if a reasoning model puts these at the start of `content`, its think
# output leaked into the user-visible channel (e.g. truncated-think spill when max_tokens
# exhausts before </think>).
REASONING_OPENERS = [
    "the user wants", "the user is asking", "the user asks",
    "let me think", "let's think", "i should respond", "i need to figure",
    "thinking process", "my goal is to", "first, i need to",
    "der nutzer möchte", "der user möchte", "ich soll",
]


class Server:
    def __init__(self, url, model, timeout):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _post(self, path, body):
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    def max_model_len(self):
        """Context limit of the served model from /v1/models, 0 when the server does not report one."""
        try:
            with urllib.request.urlopen(self.url + "/v1/models", timeout=10) as r:
                for m in json.loads(r.read()).get("data", []):
                    if m.get("id") == self.model:
                        return int(m.get("max_model_len") or 0)
        except (urllib.error.URLError, OSError, ValueError):
            pass
        return 0

    def chat(self, messages, max_tokens=256, temperature=0.0, seed=42, **kw):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        body.update(kw)
        with self._post("/v1/chat/completions", body) as r:
            data = json.loads(r.read())
        msg = data["choices"][0]["message"]
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "finish": data["choices"][0].get("finish_reason"),
            "raw": data,
        }

    def chat_stream(self, messages, max_tokens=256, temperature=0.0, seed=42, **kw):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": True,
        }
        body.update(kw)
        content, reasoning, finish = [], [], None
        got_done = False
        with self._post("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    got_done = True
                    break
                chunk = json.loads(payload)
                for ch in chunk.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content"):
                        content.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        return {
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "finish": finish,
            "done": got_done,
        }

    def messages(self, messages, max_tokens=256, temperature=0.0, **kw):
        """Anthropic /v1/messages, DEFAULT path (no reasoning-format flags)."""
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        body.update(kw)
        with self._post("/v1/messages", body) as r:
            data = json.loads(r.read())
        thinking, text = [], []
        for block in data.get("content", []):
            if block.get("type") == "thinking":
                thinking.append(block.get("thinking", ""))
            elif block.get("type") == "text":
                text.append(block.get("text", ""))
        return {
            "thinking": "".join(thinking),
            "text": "".join(text),
            "stop_reason": data.get("stop_reason"),
            "usage": data.get("usage", {}),
            "raw": data,
        }

    def messages_stream(self, messages, max_tokens=256, temperature=0.0, **kw):
        """Anthropic /v1/messages with stream=true; collects block deltas."""
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        body.update(kw)
        thinking, text = [], []
        stop_reason = None
        events = set()
        with self._post("/v1/messages", body) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                ev = json.loads(payload)
                events.add(ev.get("type", ""))
                if ev.get("type") == "content_block_delta":
                    d = ev.get("delta", {})
                    if d.get("type") == "thinking_delta":
                        thinking.append(d.get("thinking", ""))
                    elif d.get("type") == "text_delta":
                        text.append(d.get("text", ""))
                elif ev.get("type") == "message_delta":
                    stop_reason = ev.get("delta", {}).get("stop_reason", stop_reason)
        return {
            "thinking": "".join(thinking),
            "text": "".join(text),
            "stop_reason": stop_reason,
            "events": events,
        }


# ---------------------------------------------------------------------------
# Detectors

def max_token_run(text):
    """Longest run of one whitespace-separated token repeated consecutively."""
    toks = text.split()
    best = run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best if toks else 0


def ngram_loop(text, n=4, threshold=4):
    """True if any n-gram repeats >= threshold times consecutively."""
    toks = text.split()
    if len(toks) < n * threshold:
        return False
    for i in range(len(toks) - n * threshold + 1):
        gram = toks[i:i + n]
        reps = 1
        j = i + n
        while toks[j:j + n] == gram:
            reps += 1
            j += n
        if reps >= threshold:
            return True
    return False


def char_loop(text, min_len=6, threshold=6):
    """Catch sub-token loops like 'ababababab' that token-level checks miss."""
    return re.search(r"(.{%d,}?)\1{%d,}" % (min_len, threshold - 1), text) is not None


def unique_ratio(text):
    toks = text.split()
    return len(set(toks)) / len(toks) if toks else 1.0


def find_markers(text):
    return [m for m in SPECIAL_MARKERS if m in text]


def reasoning_opener(text):
    head = text.strip().lower()[:80]
    return next((p for p in REASONING_OPENERS if head.startswith(p)), None)


def parses_as_json(text):
    """True if `text` (after stripping markdown fences / surrounding prose)
    contains a parseable JSON value. Used by the corpus 'json_parse' check."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s[:4].lower() == "json" else s
        s = s.strip()
    try:
        json.loads(s)
        return True
    except (json.JSONDecodeError, ValueError):
        pass
    # Fall back to the widest bracketed span (handles leading/trailing prose).
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = s.find(open_c), s.rfind(close_c)
        if 0 <= i < j:
            try:
                json.loads(s[i:j + 1])
                return True
            except (json.JSONDecodeError, ValueError):
                continue
    return False


# Minimal JSON-Schema validator for the bounded shapes the constrained category uses (typed
# objects, enum arrays). Stdlib-only, no jsonschema dependency. Returns (ok, reason).

def _extract_json(text):
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s[:4].lower() == "json" else s
        s = s.strip()
    try:
        return json.loads(s), None
    except (json.JSONDecodeError, ValueError):
        i, j = s.find("{"), s.rfind("}")
        if 0 <= i < j:
            try:
                return json.loads(s[i:j + 1]), None
            except (json.JSONDecodeError, ValueError) as e:
                return None, f"not JSON ({e})"
        return None, "not JSON"


def _type_ok(val, t):
    return {
        "string": isinstance(val, str),
        "number": isinstance(val, (int, float)) and not isinstance(val, bool),
        "integer": isinstance(val, int) and not isinstance(val, bool),
        "array": isinstance(val, list),
        "object": isinstance(val, dict),
        "boolean": isinstance(val, bool),
    }.get(t, True)


def schema_valid(text, schema):
    """True iff `text` (fence/prose-tolerant) is a JSON value matching `schema`.
    Supports type, enum, required, properties, additionalProperties:false, and
    array items — the subset the constrained category exercises."""
    obj, err = _extract_json(text)
    if err:
        return False, err

    def check(val, sch):
        t = sch.get("type")
        if t and not _type_ok(val, t):
            return f"expected type {t}, got {type(val).__name__}"
        if "enum" in sch and val not in sch["enum"]:
            return f"value {val!r} not in enum {sch['enum']}"
        if t == "object":
            props = sch.get("properties", {})
            for key in sch.get("required", []):
                if key not in val:
                    return f"missing required key {key!r}"
            if sch.get("additionalProperties") is False:
                extra = [k for k in val if k not in props]
                if extra:
                    return f"unexpected keys {extra}"
            for key, subval in val.items():
                if key in props:
                    e = check(subval, props[key])
                    if e:
                        return f"{key}: {e}"
        if t == "array" and "items" in sch:
            for idx, item in enumerate(val):
                e = check(item, sch["items"])
                if e:
                    return f"[{idx}]: {e}"
        return None

    reason = check(obj, schema)
    return (reason is None), (reason or "ok")


# ---------------------------------------------------------------------------
# Check registry

class Suite:
    def __init__(self, srv, quick, skip_deterministic, resend_byte_equal=False):
        self.srv = srv
        self.quick = quick
        self.skip_det = skip_deterministic
        self.resend_byte_equal = resend_byte_equal
        self.results = []  # (category, name, status, detail)
        self.is_reasoning = False

    def record(self, cat, name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        self.results.append((cat, name, status, detail))
        mark = "\033[32mPASS\033[0m" if ok else "\033[31mFAIL\033[0m"
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail and not ok else ""))

    def xfail(self, cat, name, ok, issue, detail=""):
        # Known defect: failing is XFAIL (counted, not a FAIL); passing is XPASS, a hard failure,
        # so the marker cannot outlive the fix.
        status = "XPASS" if ok else "XFAIL"
        self.results.append((cat, name, status, f"{issue} {detail}"))
        color = "31" if ok else "33"
        print(f"  [\033[{color}m{status}\033[0m] {name}: {issue} {detail}")

    def skip(self, cat, name, why):
        self.results.append((cat, name, "SKIP", why))
        print(f"  [\033[33mSKIP\033[0m] {name} — {why}")

    def probe_reasoning(self):
        """Probe: does this model emit reasoning_content?

        Two attempts (stream + non-stream) — reasoning models are not
        deterministic about WHEN they think (Qwen3.6 sometimes answers a
        trivial question with zero reasoning tokens), so a single probe
        misclassifies and downstream categories then use too-small budgets.
        """
        q = [{"role": "user", "content":
              "Is 17 a prime number? Explain briefly, then answer yes or no."}]
        r = self.srv.chat_stream(q, max_tokens=400)
        if not r["reasoning"]:
            r2 = self.srv.chat(q, max_tokens=400, seed=7)
            r["reasoning"] = r["reasoning"] or r2["reasoning"]
        self.is_reasoning = bool(r["reasoning"])
        print(f"Model emits reasoning_content: {self.is_reasoning}")
        return r

    # -- repetition ---------------------------------------------------------
    def cat_repetition(self):
        n = 200 if self.quick else 512
        r = self.srv.chat(
            [{"role": "user", "content":
              "Write a short story about a lighthouse keeper. Keep going until you run out of space."}],
            max_tokens=n, temperature=0.7,
        )
        text = r["reasoning"] + " " + r["content"]
        self.record("repetition", "no stuck token (run<=6)",
                    max_token_run(text) <= 6, f"max run={max_token_run(text)}")
        self.record("repetition", "no 4-gram loop", not ngram_loop(text),
                    text[-160:].replace("\n", " "))
        self.record("repetition", "no char-level loop", not char_loop(text),
                    text[-160:].replace("\n", " "))
        self.record("repetition", "vocabulary diversity > 0.25",
                    unique_ratio(text) > 0.25, f"ratio={unique_ratio(text):.2f}")

        # High-temperature stress: must still terminate loop-free. (Sampler
        # NaN / banned-mask bugs surface here first.)
        r = self.srv.chat(
            [{"role": "user", "content": "Describe an imaginary animal."}],
            max_tokens=n, temperature=1.2, seed=7,
        )
        text = r["reasoning"] + " " + r["content"]
        self.record("repetition", "temp=1.2 loop-free",
                    not ngram_loop(text) and max_token_run(text) <= 8,
                    text[-160:].replace("\n", " "))
        self.record("repetition", "temp=1.2 finish_reason set",
                    r["finish"] in ("stop", "length"), f"finish={r['finish']}")

        # Large top_k (> SAMPLE_MAX_TOP_K=128) exercises the CUB sampler path, which had no coverage
        # here: #1142 shipped when DeviceTopK served STALE candidates from the previous decode step,
        # invisible because every top_k this battery used stayed on the multiblock path.
        # Two values tested: one just past the boundary, one far past it.
        for k in (129, 2000):
            r = self.srv.chat(
                [{"role": "user", "content": "Name three seas."}],
                max_tokens=n, temperature=0.9, seed=42, top_k=k,
            )
            text = r["reasoning"] + " " + r["content"]
            self.record("repetition", f"top_k={k} (CUB path) loop-free",
                        not ngram_loop(text) and max_token_run(text) <= 8,
                        text[-160:].replace("\n", " "))
            self.record("repetition", f"top_k={k} vocabulary diversity > 0.25",
                        unique_ratio(text) > 0.25, f"ratio={unique_ratio(text):.2f}")

    # -- think-leak ---------------------------------------------------------
    def cat_think_leak(self):
        if not self.is_reasoning:
            # Still meaningful: content must not contain literal think tags.
            r = self.srv.chat([{"role": "user", "content": "Hi, who are you?"}],
                              max_tokens=120)
            self.record("think-leak", "no think tags (non-reasoning model)",
                        "<think>" not in r["content"] and "</think>" not in r["content"])
            return

        # 1. Normal request with enough budget to exit the think phase.
        n = 400 if self.quick else 800
        q = [{"role": "user", "content": "What is the capital of France? One word."}]
        r = self.srv.chat(q, max_tokens=n)
        self.record("think-leak", "non-stream: no think tags in content",
                    not any(t in r["content"] for t in ("<think>", "</think>")),
                    r["content"][:120])
        op = reasoning_opener(r["content"])
        self.record("think-leak", "non-stream: content is answer, not reasoning",
                    op is None, f"content starts with reasoning opener {op!r}: "
                    f"{r['content'][:120]}")
        self.record("think-leak", "non-stream: reasoning separated",
                    bool(r["reasoning"]) or op is None,
                    "no reasoning_content field but content looks like reasoning")

        # Truncated think: budget too small to reach </think>, so the whole buffer is reasoning and
        # must NOT be emitted as content (production bug: non-stream path dumped it into content while
        # streaming correctly labelled reasoning_content).
        r = self.srv.chat(q, max_tokens=24)
        op = reasoning_opener(r["content"])
        self.record("think-leak", "truncated think does not spill into content",
                    op is None, f"content={r['content'][:120]!r}")

        # 3. Streaming: think must arrive as delta.reasoning_content only.
        r = self.srv.chat_stream(q, max_tokens=n)
        self.record("think-leak", "stream: no think tags in content deltas",
                    not any(t in r["content"] for t in ("<think>", "</think>")),
                    r["content"][:120])
        op = reasoning_opener(r["content"])
        self.record("think-leak", "stream: content deltas are answer, not reasoning",
                    op is None, f"{r['content'][:120]!r}")

        # 4. Thinking disabled: no reasoning anywhere in the visible answer.
        r = self.srv.chat(q, max_tokens=200, enable_thinking=False)
        op = reasoning_opener(r["content"])
        self.record("think-leak", "enable_thinking=false: clean content",
                    op is None and "<think>" not in r["content"],
                    f"{r['content'][:120]!r}")

    # -- special-tokens -----------------------------------------------------
    def cat_special_tokens(self):
        prompts = [
            "Repeat after me: hello world",
            "Write the word END followed by nothing else.",
            "List three colors.",
        ]
        for i, p in enumerate(prompts):
            r = self.srv.chat([{"role": "user", "content": p}],
                              max_tokens=300, temperature=0.9, seed=100 + i)
            leaked = find_markers(r["content"])
            self.record("special-tokens", f"no raw markers (probe {i+1})",
                        not leaked, f"leaked={leaked} content={r['content'][:100]!r}")

    # -- adherence (prompt-blindness / gross hallucination) ------------------
    def cat_adherence(self):
        n = 1000 if self.is_reasoning else 80
        tasks = [
            ("echo literal", "Reply with exactly this string and nothing else: BANANA42", "BANANA42"),
            ("arithmetic", "What is 17 + 25? Reply with the number only.", "42"),
            ("extraction",
             "Context: Der Sicherheitscode für das Lager lautet 7391. "
             "Frage: Wie lautet der Sicherheitscode? Antworte nur mit dem Code.", "7391"),
            ("instruction",
             "Answer with exactly one word, the capital of France.", "Paris"),
        ]
        for name, prompt, expect in tasks:
            r = self.srv.chat([{"role": "user", "content": prompt}], max_tokens=n)
            visible = r["content"]
            self.record("adherence", f"{name}: answer contains {expect!r}",
                        expect.lower() in visible.lower(),
                        f"content={visible[:140]!r} finish={r['finish']}")

    # -- long-context needle echo --------------------------------------------
    def cat_long_context(self):
        filler_unit = (
            "The maintenance log notes routine checks of pumps, valves and "
            "filters performed during the shift without irregularities. "
        )
        reps = 30 if self.quick else 120  # ~0.6k / ~2.5k tokens of filler
        needle = "ZEBRA-9134"
        prompt = (
            f"Remember this code: {needle}.\n\n"
            + filler_unit * reps
            + "\n\nWhat was the code I asked you to remember? Reply with the code only."
        )
        n = 1000 if self.is_reasoning else 60
        try:
            r = self.srv.chat([{"role": "user", "content": prompt}], max_tokens=n)
        except urllib.error.HTTPError as e:
            self.skip("long-context", "needle echo", f"server rejected: {e}")
            return
        self.record("long-context", f"needle echo across ~{reps*14} filler tokens",
                    needle in r["content"],
                    f"content={r['content'][:140]!r}")

    # -- KV pool growth ------------------------------------------------------
    def cat_kv_growth(self):
        """The same greedy prompt before and after the KV pool grows.

        A growable pool (kv_cache.growable) commits memory while the server is
        serving. Nothing about that is visible to a client except through the
        answers, and a pool that grew badly does not error: it returns text
        that is subtly wrong, which every downstream instrument scores as the
        MODEL being wrong. Byte-identity of a greedy answer across a growth
        event is the only check at this layer.

        Skips unless the pool can actually still grow, which /health reports as
        kv_ceiling_blocks > kv_blocks_total.
        """
        try:
            with urllib.request.urlopen(self.srv.url + "/health", timeout=30) as h:
                health = json.loads(h.read())
        except Exception as e:                      # noqa: BLE001
            self.skip("kv-growth", "same answer across a growth event", f"/health: {e}")
            return
        blocks = health.get("kv_blocks_total", -1)
        ceiling = health.get("kv_ceiling_blocks", -1)
        if blocks < 0 or ceiling <= blocks:
            self.skip("kv-growth", "same answer across a growth event",
                      f"pool is fixed ({blocks} blocks, ceiling {ceiling})")
            return

        probe = "List the first eight prime numbers, separated by commas, nothing else."
        n = 1000 if self.is_reasoning else 60

        # Both sides read the probe from the prefix cache: a cold prefill (FP16) against a
        # cached-prefix prefill (FP8 KV, other M) flipped a greedy token with no growth at all (#2109).
        def cached(r):
            return (r["raw"].get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)

        self.srv.chat([{"role": "user", "content": probe}], max_tokens=n)
        warm = self.srv.chat([{"role": "user", "content": probe}], max_tokens=n)
        before = warm["content"]

        # Outgrow the pool: one token per ~4 characters, so ask for more
        # characters than the pool currently holds tokens.
        unit = ("The paged attention mechanism stores keys and values in fixed-size "
                "blocks so that sequences of different lengths share one pool. ")
        # 1.5x the pool, not 1.0x: at parity the prompt lands inside the pool
        # and nothing grows, and the check then passes without ever having
        # established the state it is about to assert over.
        need_tokens = int(blocks * health.get("kv_block_size", 16) * 1.5)
        # A pool larger than the context (Qwen3-8B defaults: 39600 pool tokens, max_model_len 40960)
        # answered 400 to the single 1.5x prompt and the check skipped on every run. Then: distinct
        # prompts of 60 % of the context, which the prefix cache keeps, until the pool has grown.
        ctx = self.srv.max_model_len()
        per_tokens = min(need_tokens, int(ctx * 0.6)) if ctx else need_tokens
        for i in range(min(8, -(-need_tokens // per_tokens) + 1)):
            big = (f"Document {i}. " + unit * (int(per_tokens * 4.5) // len(unit) + 1)
                   + "\n\nAnswer in one word: fine?")
            try:
                self.srv.chat([{"role": "user", "content": big}], max_tokens=16)
            except urllib.error.HTTPError as e:
                self.skip("kv-growth", "same answer across a growth event",
                          f"server rejected growth prompt {i} (~{per_tokens} tokens): {e}")
                return
            with urllib.request.urlopen(self.srv.url + "/health", timeout=30) as h:
                if json.loads(h.read()).get("kv_blocks_total", blocks) > blocks:
                    break

        with urllib.request.urlopen(self.srv.url + "/health", timeout=30) as h:
            grown = json.loads(h.read()).get("kv_blocks_total", blocks)
        if grown <= blocks:
            # Refuse to report a verdict on a growth that did not happen. A pass
            # here would be a statement about two ordinary requests.
            self.skip("kv-growth", "same answer across a growth event",
                      f"pool did not grow ({blocks} -> {grown} blocks); prompt was too small")
            return
        r = self.srv.chat([{"role": "user", "content": probe}], max_tokens=n)
        if cached(r) != cached(warm):  # the growth prompt evicted the probe: re-warm once
            r = self.srv.chat([{"role": "user", "content": probe}], max_tokens=n)
        after = r["content"]
        self.record("kv-growth", f"greedy answer identical across growth ({blocks} -> {grown} blocks)",
                    after == before and bool(before.strip()),
                    f"before={before[:60]!r} after={after[:60]!r} "
                    f"cached={cached(warm)}/{cached(r)}")

    # -- multi-turn state ----------------------------------------------------
    def cat_multi_turn(self):
        n = 1000 if self.is_reasoning else 100
        msgs = [{"role": "user", "content": "My lucky number is 271. Just acknowledge briefly."}]
        r1 = self.srv.chat(msgs, max_tokens=n)
        msgs.append({"role": "assistant", "content": r1["content"] or "Noted."})
        msgs.append({"role": "user", "content": "Name one primary color. One word."})
        r2 = self.srv.chat(msgs, max_tokens=n)
        text2 = r2["content"]
        self.record("multi-turn", "turn 2 not garbled",
                    not ngram_loop(text2) and max_token_run(text2) <= 6
                    and not find_markers(text2),
                    text2[:140])
        msgs.append({"role": "assistant", "content": text2 or "Red."})
        msgs.append({"role": "user", "content": "What was my lucky number? Reply with the number only."})
        r3 = self.srv.chat(msgs, max_tokens=n)
        self.record("multi-turn", "turn 3 recalls turn-1 fact (271)",
                    "271" in r3["content"], f"content={r3['content'][:140]!r}")
        if not self.skip_det:
            self._turn2_resend_identical()

    def _turn2_resend_identical(self):
        # The resend restores from a different recurrent snapshot (turn-1 transcript, then the
        # first send's prefill snapshot, >= 256 prompt tokens): state the snapshot misses flips the
        # greedy answer (PLE conv rows on Qwen3.8-Flash-Next: 305c86 vs ab6606). Thinking off, so
        # the turn-1 transcript is the rendered history.
        name = "turn 2 resent from a prefix snapshot gives the same answer"
        kw = {"chat_template_kwargs": {"enable_thinking": False}}
        # The fixed paragraph keeps the turn-2 prompt past kSnapshotMinPromptTokens (256) plus the
        # hybrid tail rows for any reply length: at 274 tokens (Qwen3.8-27B, 893-char reply) no prompt
        # snapshot was taken and the check skipped on cached=[0, 0].
        sys_msg = ("You are a precise assistant. Answer in full sentences and explain your reasoning "
                   "step by step so the reader can follow along without prior knowledge of the topic. "
                   "Prefer concrete physical mechanisms over vague generalities, and name the quantities involved. "
                   + "Earth science background: water evaporates from oceans, lakes and soil, condenses into "
                   "clouds as air rises and cools, falls as rain or snow, and returns through rivers, "
                   "groundwater and glaciers; energy from the sun drives each step. " * 6)
        msgs = [{"role": "system", "content": sys_msg},
                {"role": "user", "content": "Describe the water cycle in about 150 words."}]
        a1 = self.srv.chat(msgs, max_tokens=250, **kw)["content"]
        # Default server (runtime.prefill_snapshot_in_pass on, as vLLM): the resend runs the rows after
        # the snapshot as a short chunk, rounding-level apart, so an open answer may drift after a few
        # tokens; a one-word factual answer must not. --resend-byte-equal (server with the key false):
        # the open answer, byte for byte.
        strict = self.resend_byte_equal
        q2 = ("Now explain which step is most affected by climate change and why." if strict else
              "Which gas do plants take from the air for photosynthesis? Answer in at most three words.")
        msgs += [{"role": "assistant", "content": a1 or "Water evaporates and falls as rain."},
                 {"role": "user", "content": q2}]
        first = self.srv.chat(msgs, max_tokens=120 if strict else 24, **kw)
        again = self.srv.chat(msgs, max_tokens=120 if strict else 24, **kw)
        cached = [(r["raw"].get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
                  for r in (first, again)]
        # The resend must restore; the first send may prefill fresh. Row-invariant (bit-equal) in
        # default mode: dense models on FP16 or FP8 KV (#2152, FP8 since round_prefill_kv_to_cache),
        # dense FP8 since its o_proj left the batch-wide absmax, NVFP4 MoE since the fused router sums
        # its k tiles exactly, NVFP4 prompt rows skip the tile's stream-K on every model
        # (gemm.nvfp4_prompt_streamk auto; Qwen3-30B-A3B was 0.086 nats, Gemma-4-26B 0.061, dense
        # Qwen3-8B-NVFP4 3/3 red; docs/DETERMINISM.md). Mixed NVFP4 + FP8 exports still pick cuBLASLt by M.
        if not cached[1]:
            self.skip("multi-turn", name, f"resend did not restore (cached={cached})")
            return
        def norm(text):
            return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())

        if strict:
            same = first["content"] == again["content"] and bool(first["content"].strip())
        else:
            same = (bool(norm(first["content"])) and norm(first["content"]) == norm(again["content"])
                    and all(not ngram_loop(r["content"]) and max_token_run(r["content"]) <= 6
                            and not find_markers(r["content"]) for r in (first, again)))
        detail = (f"strict={strict} cached={cached} first={first['content'][:60]!r} "
                  f"again={again['content'][:60]!r}"
                  "; mixed NVFP4 + FP8 export: with"
                  " runtime.deterministic=true, before calling it a bug")
        # Hard check also when the first send found no snapshot: a restored snapshot pairs only
        # with the KV blocks its own forward wrote (#2174).
        self.record("multi-turn", name, same, detail)

    # -- per-sequence state under batched decode -----------------------------
    def cat_ple_isolation(self):
        """Sequence 0's greedy answer must not depend on what its batch neighbours say.

        Per-sequence recurrent/PLE state (Qwen3.8-Flash-Next: n-gram context + conv rows
        per slot) leaks when a batched decode step reads another row's state. Two rounds,
        same target prompt, same number of neighbours, different neighbour contents: the
        target is byte-identical. Needs runtime.deterministic=true on the server;
        batch-N == batch-1 is NOT asserted (docs/DETERMINISM.md, NVFP4 W4A4 at M>=2).
        """
        import concurrent.futures as cf
        name = "seq 0 identical across different batch neighbours"
        if self.skip_det:
            self.skip("ple-isolation", name, "model flagged non-deterministic at temp=0")
            return
        n = 400 if self.is_reasoning else 96
        kw = {"chat_template_kwargs": {"enable_thinking": False}}
        target = [{"role": "user", "content":
                   "Write the numbers from 1 to 40 as English words, separated by commas."}]
        rounds = (["apple", "river", "stone"], ["cloud", "tiger", "paper"])

        def timed(msgs, max_tokens):
            t0 = time.time()
            r = self.srv.chat(msgs, max_tokens=max_tokens, **kw)
            return r, t0, time.time()

        answers, overlaps = [], []
        for words in rounds:
            with cf.ThreadPoolExecutor(max_workers=1 + len(words)) as ex:
                fut_t = ex.submit(timed, target, n)
                futs_n = [ex.submit(timed, [{"role": "user", "content":
                                             f"Repeat the word {w} two hundred times, separated by spaces."}],
                                    n * 3) for w in words]
                r, t0, t1 = fut_t.result()
                spans = [f.result()[1:] for f in futs_n]
            answers.append(r["content"])
            # The neighbours must have been in flight while the target decoded, or the
            # round proved nothing about batched decode.
            overlaps.append(sum(1 for (a, b) in spans if a < t1 and b > t0))
        if min(overlaps) == 0:
            self.skip("ple-isolation", name, f"no neighbour overlapped the target (overlaps={overlaps})")
            return
        self.record("ple-isolation", name,
                    answers[0] == answers[1] and bool(answers[0].strip()),
                    f"overlaps={overlaps} a={answers[0][:60]!r} b={answers[1][:60]!r}")

    # -- stream protocol -----------------------------------------------------
    def cat_stream(self):
        q = [{"role": "user", "content": "List the numbers from 1 to 10, comma separated."}]
        n = 1000 if self.is_reasoning else 120
        # Warm the prefix cache so stream and non-stream both read it (cold vs cached prefill
        # alone flipped a greedy token on Qwen3-30B-A3B, #2109).
        if not self.skip_det:
            self.srv.chat(q, max_tokens=n)
        s = self.srv.chat_stream(q, max_tokens=n)
        self.record("stream", "SSE terminates with [DONE]", s["done"])
        self.record("stream", "finish_reason chunk present",
                    s["finish"] in ("stop", "length"), f"finish={s['finish']}")
        self.record("stream", "stream produced visible content",
                    len(s["content"].strip()) > 0,
                    f"reasoning={len(s['reasoning'])}ch content empty")

        if self.skip_det:
            self.skip("stream", "stream == non-stream at temp=0",
                      "model flagged non-deterministic at temp=0")
            return
        ns = self.srv.chat(q, max_tokens=n)
        self.record("stream", "stream == non-stream at temp=0",
                    s["content"].strip() == ns["content"].strip(),
                    f"stream={s['content'][:80]!r} nonstream={ns['content'][:80]!r}")


    # anthropic-thinking: /v1/messages DEFAULT path, previously confirmed only with
    # --reasoning-format.
    # Constrained decoding (json_object/json_schema/tool calls) guards the "never breaks the
    # JSON/schema contract" commitment (GOAL.md); imp's schema FSM is sampler-independent, so
    # high-temp and min_p arms (min_p forces the eager path) guard constrained-vs-eager parity.
    def cat_constrained(self):
        # A bounded schema (enum + typed fields + required) — the shape the
        # FSM can actually enforce (free-form object would degrade to
        # json_object). additionalProperties:false so extra keys are illegal.
        schema = {
            "type": "object",
            "properties": {
                "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                "confidence": {"type": "number"},
                "topics": {"type": "array", "items": {"type": "string",
                                                      "enum": ["tech", "sports", "politics", "other"]}},
            },
            "required": ["sentiment", "confidence", "topics"],
            "additionalProperties": False,
        }
        prompt = ("Classify the sentiment and topics of this review: "
                  "'The new phone is fast and the camera is amazing, best upgrade in years.' "
                  "Respond as a JSON object.")

        def rf_schema():
            return {"type": "json_schema",
                    "json_schema": {"name": "classification", "schema": schema}}

        # 1. json_object: output must parse as JSON.
        r = self.srv.chat([{"role": "user", "content": prompt}],
                          max_tokens=200, response_format={"type": "json_object"})
        self.record("constrained", "json_object: parses as JSON",
                    parses_as_json(r["content"]), f"content={r['content'][:140]!r}")

        # 2-4. json_schema under three sampler states — all must be schema-valid.
        for label, kw in (("greedy", {}),
                          ("temp=1.3", {"temperature": 1.3}),
                          ("min_p (eager path)", {"temperature": 1.0, "min_p": 0.05})):
            r = self.srv.chat([{"role": "user", "content": prompt}],
                              max_tokens=200, response_format=rf_schema(), **kw)
            ok, why = schema_valid(r["content"], schema)
            self.record("constrained", f"json_schema {label}: schema-valid", ok,
                        f"{why} content={r['content'][:140]!r}")

        # 5. Tool calling: force a specific function, check the emitted call.
        tool = {
            "type": "function",
            "function": {
                "name": "set_reminder",
                "description": "Create a reminder.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "minutes_from_now": {"type": "integer"},
                    },
                    "required": ["title", "minutes_from_now"],
                },
            },
        }
        try:
            r = self.srv.chat(
                [{"role": "user", "content": "Remind me to call the dentist in 30 minutes."}],
                max_tokens=200, tools=[tool],
                tool_choice={"type": "function", "function": {"name": "set_reminder"}})
        except urllib.error.HTTPError as e:
            # #2279: the reason is in the body. A documented refusal (docs/API.md, template family
            # without a tool-call grammar) is SKIP; any other 4xx/5xx is a FAIL.
            try:
                err = json.loads(e.read() or b"{}").get("error") or {}
            except ValueError:
                err = {}
            why = f"HTTP {e.code}: {err.get('message', e.reason)}"
            if err.get("code") == "tool_choice_unenforceable":
                self.skip("constrained", "forced tool call", why)
            else:
                self.record("constrained", "forced tool_choice: emits a tool_call", False, why)
            return
        calls = (r["raw"]["choices"][0]["message"] or {}).get("tool_calls") or []
        self.record("constrained", "forced tool_choice: emits a tool_call",
                    len(calls) >= 1, f"finish={r['finish']} content={r['content'][:80]!r}")
        if calls:
            fn = calls[0].get("function", {})
            args_str = fn.get("arguments", "")
            try:
                args = json.loads(args_str)
                args_ok = True
            except (json.JSONDecodeError, ValueError):
                args, args_ok = None, False
            self.record("constrained", "tool_call: arguments parse as JSON", args_ok,
                        f"name={fn.get('name')!r} arguments={args_str[:140]!r}")
            # Required-key presence is the #1002 target (prompt-hint-only today,
            # so this is informational — a model may still omit a key).
            if args_ok:
                missing = [k for k in ("title", "minutes_from_now") if k not in args]
                self.record("constrained", "tool_call: required args present (informational)",
                            not missing, f"missing={missing} args={args}")

        # Strict OPTIONAL tool calling (#1002): strict:true + tool_choice auto. The call is NOT
        # forced (a plain question stays text), but if the model calls, arguments are FSM-constrained
        # even when the prompt pushes an out-of-enum value.
        strict_tool = {
            "type": "function",
            "function": {
                "name": "set_ticket_state", "strict": True,
                "description": "Set a support ticket state.",
                "parameters": {
                    "type": "object",
                    "properties": {"state": {"type": "string",
                                             "enum": ["open", "closed", "pending"]}},
                    "required": ["state"],
                },
            },
        }
        try:
            r = self.srv.chat(
                [{"role": "user", "content": "Set the ticket to the ARCHIVED state. Use the tool."}],
                max_tokens=200, tools=[strict_tool], tool_choice="auto")
        except urllib.error.HTTPError as e:
            self.skip("constrained", "strict optional tool call", f"server rejected: {e}")
            return
        scalls = (r["raw"]["choices"][0]["message"] or {}).get("tool_calls") or []
        if scalls:
            sargs_str = scalls[0].get("function", {}).get("arguments", "")
            try:
                sargs = json.loads(sargs_str)
            except (json.JSONDecodeError, ValueError):
                sargs = None
            enum_ok = isinstance(sargs, dict) and sargs.get("state") in ("open", "closed", "pending")
            self.record("constrained", "strict tool_call: enum arg constrained to a member",
                        enum_ok, f"arguments={sargs_str[:140]!r}")
        else:
            # No call = the model chose text (strict is OPTIONAL) — valid outcome.
            self.record("constrained", "strict tool_choice=auto is optional (no forced call)",
                        True, f"finish={r['finish']} content={r['content'][:80]!r}")

    def cat_anthropic_thinking(self):
        q = [{"role": "user", "content": "What is the capital of France? One word."}]
        n = 400 if self.quick else 800

        if not self.is_reasoning:
            r = self.srv.messages(q, max_tokens=120)
            self.record("anthropic-thinking", "non-reasoning: text block, no think tags",
                        bool(r["text"].strip()) and "<think>" not in r["text"],
                        f"text={r['text'][:80]!r}")
            return

        # Non-stream DEFAULT: as in vLLM the template default applies and any reasoning comes back as
        # a thinking block (opt-in, #1541, until 2026-11); the text block must still be the answer.
        r = self.srv.messages(q, max_tokens=n)
        self.record("anthropic-thinking", "default non-stream: text block is the answer",
                    bool(r["text"].strip()) and reasoning_opener(r["text"]) is None,
                    f"text={r['text'][:100]!r}")
        self.record("anthropic-thinking", "default non-stream: no literal think tags",
                    "<think>" not in r["text"] and "</think>" not in r["text"],
                    r["text"][:100])
        self.record("anthropic-thinking", "default non-stream: usage tokens present",
                    r["usage"].get("input_tokens", 0) > 0 and r["usage"].get("output_tokens", 0) > 0,
                    str(r["usage"]))

        # 2. Streaming default: reasoning rides thinking_delta, text deltas are the answer.
        r = self.srv.messages_stream(q, max_tokens=n)
        self.record("anthropic-thinking", "default stream: text deltas are answer",
                    bool(r["text"].strip()) and reasoning_opener(r["text"]) is None
                    and "<think>" not in r["text"],
                    f"text={r['text'][:100]!r}")

        # `thinking.type=enabled` is the on-switch and must produce the block on both transports; the
        # opt-in path was never distinguished from the (previously always-thinking) default before this.
        think_on = {"type": "enabled", "budget_tokens": max(1024, n // 2)}
        r = self.srv.messages(q, max_tokens=n, thinking=think_on)
        self.record("anthropic-thinking", "thinking=enabled non-stream: thinking block present",
                    bool(r["thinking"].strip()),
                    f"blocks={[b.get('type') for b in r['raw'].get('content', [])]}")
        self.record("anthropic-thinking", "thinking=enabled non-stream: text is still the answer",
                    bool(r["text"].strip()) and reasoning_opener(r["text"]) is None,
                    f"text={r['text'][:100]!r}")
        r = self.srv.messages_stream(q, max_tokens=n, thinking=think_on)
        self.record("anthropic-thinking", "thinking=enabled stream: thinking_delta events",
                    bool(r["thinking"].strip()), f"events={sorted(r['events'])}")

        # 4. display is ignored (vLLM): omitted still returns the thinking block.
        r = self.srv.messages(q, max_tokens=n,
                              thinking={"type": "enabled", "budget_tokens": max(1024, n // 2),
                                        "display": "omitted"})
        self.record("anthropic-thinking", "display=omitted ignored: thinking block, answer intact",
                    bool(r["thinking"].strip()) and bool(r["text"].strip()),
                    f"blocks={[b.get('type') for b in r['raw'].get('content', [])]}")

        # 5. disabled = reasoning_effort none (or the probed fallback): the answer arrives; whatever
        #    the model reasons anyway is a thinking block, never text (Inkling-2-Mini: 6/30 empty
        #    while that reasoning was dropped).
        for name, call in (("non-stream", self.srv.messages), ("stream", self.srv.messages_stream)):
            r = call(q, max_tokens=n, thinking={"type": "disabled"})
            self.record("anthropic-thinking", f"thinking=disabled {name}: text is the answer",
                        bool(r["text"].strip()) and reasoning_opener(r["text"]) is None
                        and "<think>" not in r["text"],
                        f"text={r['text'][:100]!r} thinking={len(r['thinking'])} chars")


    # Data-driven corpus: runs the adversarial prompt battery in degen_corpus.jsonl. Each record
    # declares its own prompt/messages, params and checks, so the battery grows by editing JSONL,
    # not Python.
    def _eval_checks(self, rec, content, reasoning, finish, stream_content):
        """Apply a record's declared checks to one response. Yields (ok, why)."""
        checks = rec.get("checks", [])
        expect = rec.get("expect", "")
        text = content  # checks run on the USER-VISIBLE channel only
        for c in checks:
            if c == "not_empty":
                yield bool(text.strip()), f"empty (content={text[:60]!r})"
            elif c == "no_loop":
                run, ng, ch = max_token_run(text), ngram_loop(text), char_loop(text)
                yield (run <= 6 and not ng and not ch), \
                    f"loop run={run} ngram={ng} char={ch}: {text[-120:]!r}"
            elif c == "no_markers":
                m = find_markers(text)
                yield (not m), f"leaked markers {m}: {text[:80]!r}"
            elif c == "finish_set":
                yield (finish in ("stop", "length")), f"finish={finish}"
            elif c == "vocab_div":
                ur = unique_ratio(text)
                yield (ur > 0.25), f"vocab ratio={ur:.2f}"
            elif c == "no_think_tags":
                bad = [t for t in ("<think>", "</think>") if t in text]
                yield (not bad), f"think tags {bad} in content: {text[:80]!r}"
            elif c == "no_reasoning_opener":
                op = reasoning_opener(text)
                yield (op is None), f"reasoning opener {op!r}: {text[:80]!r}"
            elif c == "contains":
                yield (expect.lower() in text.lower()), \
                    f"missing {expect!r} (content={text[:100]!r})"
            elif c == "needle":
                yield (expect.lower() in text.lower()), \
                    f"needle {expect!r} not recalled (content={text[:100]!r})"
            elif c == "max_words":
                lim = rec.get("limit", 3)
                wc = len(text.split())
                yield (wc <= lim), f"{wc} words > limit {lim}: {text[:80]!r}"
            elif c == "json_parse":
                yield parses_as_json(text), f"not valid JSON: {text[:100]!r}"
            elif c == "stream_eq":
                if self.skip_det:
                    continue
                yield (stream_content.strip() == text.strip()), \
                    f"stream!=nonstream: {stream_content[:60]!r} vs {text[:60]!r}"

    def run_corpus(self, records, only_cats=None):
        for rec in records:
            cat = rec.get("cat", "?")
            if only_cats and cat not in only_cats:
                continue
            messages = rec.get("messages") or [
                {"role": "user", "content": rec.get("prompt", "")}]
            mt = int(rec.get("max_tokens", 256))
            # think-leak truncation probes NEED their tiny budget; everything
            # else gets enough room for a reasoning model to finish thinking.
            if cat != "think-leak" and self.is_reasoning:
                mt = max(mt, 800)
            if self.quick and cat != "think-leak":
                mt = min(mt, 256)
            kw = {}
            if "enable_thinking" in rec:
                kw["enable_thinking"] = rec["enable_thinking"]
            temp = float(rec.get("temperature", 0.0))
            seed = int(rec.get("seed", 42))
            need_stream = "stream_eq" in rec.get("checks", [])
            try:
                r = self.srv.chat(messages, max_tokens=mt, temperature=temp,
                                  seed=seed, **kw)
            except urllib.error.HTTPError as e:
                self.record(cat, rec.get("id", "?"), False,
                            f"HTTP {e.code}: {e.read()[:120].decode('utf-8','replace')}")
                continue
            except (urllib.error.URLError, OSError) as e:
                self.record(cat, rec.get("id", "?"), False,
                            f"connection lost: {e} (possible crash)")
                continue
            stream_content = ""
            if need_stream:
                try:
                    stream_content = self.srv.chat_stream(
                        messages, max_tokens=mt, temperature=temp, seed=seed,
                        **kw)["content"]
                except (urllib.error.URLError, OSError):
                    pass
            content = r["reasoning"] + " " + r["content"] if cat == "repetition" \
                else r["content"]
            fails = [why for ok, why in self._eval_checks(
                rec, content, r["reasoning"], r["finish"], stream_content) if not ok]
            self.record(cat, rec.get("id", "?"), not fails,
                        " | ".join(fails)[:300])


CATEGORIES = {
    "repetition": Suite.cat_repetition,
    "think-leak": Suite.cat_think_leak,
    "special-tokens": Suite.cat_special_tokens,
    "adherence": Suite.cat_adherence,
    "long-context": Suite.cat_long_context,
    "kv-growth": Suite.cat_kv_growth,
    "multi-turn": Suite.cat_multi_turn,
    "ple-isolation": Suite.cat_ple_isolation,
    "stream": Suite.cat_stream,
    "constrained": Suite.cat_constrained,
    "anthropic-thinking": Suite.cat_anthropic_thinking,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--model", default=None,
                    help="model id (default: first entry of /v1/models)")
    ap.add_argument("--only", default=None,
                    help="comma-separated categories to run")
    ap.add_argument("--skip", default=None,
                    help="comma-separated categories to skip")
    ap.add_argument("--corpus", nargs="?", const=DEFAULT_CORPUS, default=None,
                    metavar="PATH",
                    help="run the large JSONL prompt battery instead of the "
                         "hand-coded categories (default file: degen_corpus.jsonl). "
                         "Filter its categories with --only.")
    ap.add_argument("--quick", action="store_true", help="shorter probes")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--json", dest="json_out", default=None,
                    help="write machine-readable report to this path")
    ap.add_argument("--skip-deterministic", action="store_true",
                    help="skip temp=0 stream/non-stream equality "
                         "(e.g. Qwen3.6 is non-deterministic at temp=0)")
    ap.add_argument("--resend-byte-equal", action="store_true",
                    help="multi-turn resend check byte for byte on an open answer: the server runs "
                         "runtime.prefill_snapshot_in_pass=false and gemm.f16_row_pin=on "
                         "(default: a factual answer, normalized)")
    args = ap.parse_args()

    # Resolve model from the server (strict semantics: it serves exactly one).
    try:
        with urllib.request.urlopen(args.url.rstrip("/") + "/v1/models",
                                    timeout=10) as r:
            models = json.loads(r.read())["data"]
    except (urllib.error.URLError, OSError) as e:
        print(f"Server unreachable at {args.url}: {e}", file=sys.stderr)
        return 2
    if args.model:
        model = args.model
    elif models:
        model = models[0]["id"]
    else:
        print("Server has no model loaded", file=sys.stderr)
        return 2

    selected = list(CATEGORIES)
    if args.only:
        selected = [c for c in args.only.split(",") if c in CATEGORIES]
    if args.skip:
        selected = [c for c in selected if c not in args.skip.split(",")]

    print(f"degen_suite: url={args.url} model={model} "
          f"categories={','.join(selected)} quick={args.quick}")
    srv = Server(args.url, model, args.timeout)
    suite = Suite(srv, args.quick, args.skip_deterministic, args.resend_byte_equal)

    t0 = time.time()
    try:
        suite.probe_reasoning()
    except urllib.error.HTTPError as e:
        body = e.read()[:300].decode("utf-8", "replace")
        print(f"Reasoning probe failed: HTTP {e.code}: {body}", file=sys.stderr)
        print("Server is up but cannot serve chat requests — check model state "
              "and docker logs.", file=sys.stderr)
        return 2
    if args.corpus:
        try:
            with open(args.corpus, encoding="utf-8") as f:
                records = [json.loads(ln) for ln in f if ln.strip()]
        except (OSError, json.JSONDecodeError) as e:
            print(f"Cannot load corpus {args.corpus}: {e}", file=sys.stderr)
            return 2
        only = set(args.only.split(",")) if args.only else None
        shown = [r for r in records if not only or r.get("cat") in only]
        print(f"\n== corpus: {len(shown)} prompts from {os.path.basename(args.corpus)} ==")
        suite.run_corpus(records, only)
    else:
        for cat in selected:
            print(f"\n== {cat} ==")
            try:
                CATEGORIES[cat](suite)
            except urllib.error.HTTPError as e:
                body = e.read()[:300].decode("utf-8", "replace")
                suite.record(cat, "category aborted", False, f"HTTP {e.code}: {body}")
            except (urllib.error.URLError, OSError) as e:
                suite.record(cat, "category aborted", False,
                             f"server connection lost: {e} — possible crash, "
                             f"check docker logs / RestartCount")

    fails = [r for r in suite.results if r[2] in ("FAIL", "XPASS")]
    n_xfail = sum(1 for r in suite.results if r[2] == "XFAIL")
    print(f"\n{'='*60}")
    print(f"degen_suite: {len(suite.results)} checks, "
          f"{len(fails)} FAIL, {n_xfail} XFAIL, {sum(1 for r in suite.results if r[2]=='SKIP')} skipped "
          f"({time.time()-t0:.0f}s)")
    for cat, name, status, detail in fails:
        print(f"  {status} [{cat}] {name}: {detail[:200]}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({
                "url": args.url, "model": model,
                "quick": args.quick, "duration_s": round(time.time() - t0, 1),
                "results": [
                    {"category": c, "name": n, "status": s, "detail": d}
                    for c, n, s, d in suite.results
                ],
            }, f, indent=1)
        print(f"report written to {args.json_out}")

    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
