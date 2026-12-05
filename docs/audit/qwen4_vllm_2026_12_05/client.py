#!/usr/bin/env python3
# Qwen4 prefill/decode/greedy client. Usage: client.py URL OUT_PREFIX
# Prefill: 3789-token prompt (filler 16500 chars, unique salt), TTFT, 3 runs after 1 warm.
# Decode: 256 tokens ignore_eos, 3 runs. Greedy: 5 prompts x 96 tokens, text to OUT_PREFIX.greedy.json.
import json
import statistics
import sys
import time
import urllib.request

URL, OUT = sys.argv[1:3]


def model_id():
    with urllib.request.urlopen(f"{URL}/v1/models", timeout=30) as r:
        d = json.load(r)["data"]
    return next(m["id"] for m in d if m.get("loaded", True))


MODEL = model_id()


def chat(content, max_tokens, ignore_eos=False):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "stream": True,
            "stream_options": {"include_usage": True}}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    usage, text = None, []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                dl = ch.get("delta", {})
                piece = (dl.get("reasoning_content") or "") + (dl.get("content") or "")
                if piece:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    text.append(piece)
    return {"usage": usage, "ttft": t_first - t0, "t_first": t_first, "t_last": t_last, "text": "".join(text)}


def filler(n_chars, salt):
    raw = open("/repo/tools/eval/niah/data/filler.txt", encoding="utf-8", errors="replace").read()
    return f"Document id {salt}.\n\n" + (raw * (n_chars // len(raw) + 2))[:n_chars]


GREEDY = ["What is the capital of Australia? Explain in two sentences.",
          "Write a Python function that returns the n-th Fibonacci number iteratively.",
          "List three causes of the French Revolution.",
          "Translate to German: The weather is nice today and we are going to the lake.",
          "Explain what a hash table is to a ten year old."]
DECODE = ("Write a detailed essay about the history of the Hanseatic League, its trade routes, its decline, "
          "and its legacy in northern European cities.")

lines = []
c = chat(filler(16500, f"cold-{time.time_ns()}"), 2)
lines.append(f"prefill cold prompt_tokens {c['usage']['prompt_tokens']} ttft_ms {c['ttft'] * 1e3:.1f} "
             f"tok/s {c['usage']['prompt_tokens'] / c['ttft']:.1f}")
pre = []
for i in range(3):
    d = chat(filler(16500, f"run{i}-{time.time_ns()}"), 2)
    pt = d["usage"]["prompt_tokens"]
    pre.append(pt / d["ttft"])
    lines.append(f"prefill run{i} prompt_tokens {pt} ttft_ms {d['ttft'] * 1e3:.1f} tok/s {pre[-1]:.1f}")
dec = []
chat(DECODE, 32, ignore_eos=True)
for i in range(3):
    d = chat(DECODE, 256, ignore_eos=True)
    n = d["usage"]["completion_tokens"]
    dec.append((n - 1) / (d["t_last"] - d["t_first"]))
    lines.append(f"decode run{i} tokens {n} tok/s {dec[-1]:.2f}")
greedy = [chat(p, 96)["text"] for p in GREEDY]
json.dump(greedy, open(f"{OUT}.greedy.json", "w"), indent=1, ensure_ascii=False)
lines.append(f"MEDIAN prefill {statistics.median(pre):.1f} decode {statistics.median(dec):.2f}")
open(f"{OUT}.perf.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
