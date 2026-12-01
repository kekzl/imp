#!/usr/bin/env python3
# Client half of tools/analysis/decode_gate.sh against one running imp-server (stdlib only).
#   tasks PORT TAG: 30 arithmetic problems + 20 calls with a named tool_choice, greedy; prints
#                   "TAG tasks math A/30 tools B/20" (a tool call counts when name and arguments match).
#   speed PORT TAG: 10 prompts x GEN (300) tokens, ignore_eos, one at a time, streamed; per request
#                   decode tok/s = (completion_tokens - 1) / (last delta - first delta); prints the mean.
import json
import os
import re
import statistics
import sys
import time
import urllib.request

PORT = int(sys.argv[2])
TAG = sys.argv[3] if len(sys.argv) > 3 else "x"
BASE = f"http://127.0.0.1:{PORT}"


def model_id():
    with urllib.request.urlopen(f"{BASE}/v1/models", timeout=30) as r:
        return next(m["id"] for m in json.load(r)["data"] if m.get("loaded", True))


MODEL = model_id()


def chat(body):
    body = dict(body, model=MODEL, temperature=0)
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


# (a, op, b): fixed, mixed difficulty.
MATH = [(17, "+", 58), (243, "-", 89), (12, "*", 13), (144, "/", 12), (999, "+", 1), (1024, "-", 513),
        (37, "*", 48), (729, "/", 27), (56, "+", 389), (5000, "-", 1234), (23, "*", 47), (882, "/", 14),
        (4321, "+", 1234), (300, "-", 456), (99, "*", 99), (1001, "/", 7), (75, "+", 25), (64, "-", 128),
        (125, "*", 8), (3600, "/", 45), (13579, "+", 24680), (10000, "-", 1), (19, "*", 21), (2048, "/", 64),
        (808, "+", 192), (777, "-", 333), (250, "*", 40), (6561, "/", 81), (48, "*", 52), (1500, "/", 25)]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount of money.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string",
                    "description": "ISO code"}, "to": {"type": "string", "description": "ISO code"}},
                    "required": ["amount", "from", "to"]}}},
    {"type": "function", "function": {"name": "set_timer", "description": "Start a countdown timer.",
     "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}}, "required": ["minutes"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}},
                    "required": ["to", "subject"]}}},
    {"type": "function", "function": {"name": "search_flights", "description": "Search flights.",
     "parameters": {"type": "object", "properties": {"origin": {"type": "string", "description": "IATA code"},
                    "destination": {"type": "string", "description": "IATA code"}},
                    "required": ["origin", "destination"]}}},
]

# (prompt, tool, expected arguments; strings compare case-insensitively, numbers by value)
TOOL_CASES = [
    ("What's the weather like in Lisbon right now?", "get_weather", {"city": "Lisbon"}),
    ("Is it raining in Tokyo?", "get_weather", {"city": "Tokyo"}),
    ("I'm flying to Nairobi tomorrow, how warm is it there?", "get_weather", {"city": "Nairobi"}),
    ("Check the weather in Buenos Aires for me.", "get_weather", {"city": "Buenos Aires"}),
    ("How much is 250 US dollars in euros?", "convert_currency", {"amount": 250, "from": "USD", "to": "EUR"}),
    ("Convert 1000 Japanese yen to British pounds.", "convert_currency", {"amount": 1000, "from": "JPY", "to": "GBP"}),
    ("I have 75 Swiss francs, what are they in US dollars?", "convert_currency",
     {"amount": 75, "from": "CHF", "to": "USD"}),
    ("Change 12.5 euros into Canadian dollars.", "convert_currency", {"amount": 12.5, "from": "EUR", "to": "CAD"}),
    ("Set a timer for 15 minutes.", "set_timer", {"minutes": 15}),
    ("Remind me in 45 minutes that the pizza is ready.", "set_timer", {"minutes": 45}),
    ("Start a countdown of two hours.", "set_timer", {"minutes": 120}),
    ("Timer, 3 minutes, for my tea.", "set_timer", {"minutes": 3}),
    ("Email anna@example.com with the subject 'Quarterly report'.", "send_email",
     {"to": "anna@example.com", "subject": "Quarterly report"}),
    ("Send bob@example.org an email titled Lunch tomorrow.", "send_email",
     {"to": "bob@example.org", "subject": "Lunch tomorrow"}),
    ("Write to team@example.net, subject: Release v2.0.", "send_email",
     {"to": "team@example.net", "subject": "Release v2.0"}),
    ("Mail carol@example.com about 'Invoice 4711'.", "send_email",
     {"to": "carol@example.com", "subject": "Invoice 4711"}),
    ("Find flights from JFK to LHR.", "search_flights", {"origin": "JFK", "destination": "LHR"}),
    ("Any flights from SFO to NRT next week?", "search_flights", {"origin": "SFO", "destination": "NRT"}),
    ("Search flights Frankfurt (FRA) to Singapore (SIN).", "search_flights", {"origin": "FRA", "destination": "SIN"}),
    ("I need to get from CDG to MAD, look up flights.", "search_flights", {"origin": "CDG", "destination": "MAD"}),
]


def math_ok(a, op, b):
    want = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
    word = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}[op]
    r = chat({"messages": [{"role": "user", "content": f"What is {a} {word} {b}? Reply with only the number."}],
              "max_tokens": 512})
    nums = re.findall(r"-?\d[\d,]*", r["choices"][0]["message"].get("content") or "")
    return bool(nums) and int(nums[-1].replace(",", "")) == want


def arg_eq(got, want):
    if isinstance(want, (int, float)):
        try:
            return float(got) == float(want)
        except (TypeError, ValueError):
            return False
    return isinstance(got, str) and got.strip().lower() == want.lower()


def tool_ok(prompt, name, want):
    r = chat({"messages": [{"role": "user", "content": prompt}], "tools": TOOLS, "max_tokens": 256,
              "tool_choice": {"type": "function", "function": {"name": name}}})
    calls = r["choices"][0]["message"].get("tool_calls") or []
    if not calls or calls[0]["function"]["name"] != name:
        return False
    try:
        args = json.loads(calls[0]["function"]["arguments"])
    except json.JSONDecodeError:
        return False
    return all(arg_eq(args.get(k), v) for k, v in want.items())


SPEED_PROMPTS = [
    "Write a detailed essay about the history of the Hanseatic League and its legacy.",
    "Implement a lock-free single-producer single-consumer ring buffer in C++20 and explain it.",
    "Plan a 5 day trip to Japan in November for two people who like food and hiking.",
    "Prove that there are infinitely many primes of the form 4k+3.",
    "My Python asyncio service leaks memory under load. Walk me through finding the leak.",
    "Explain how a paged KV cache works in an LLM inference server.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Compare PostgreSQL and SQLite for a small web app, with concrete trade-offs.",
    "Explain the causes of the French Revolution to a high-school student.",
    "Write a bash script that backs up a directory with rotation and explain each line.",
]


def speed_one(prompt, gen):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": gen,
            "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t_first = t_last = None
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    t_last = time.perf_counter()
                    t_first = t_first or t_last
    n = usage["completion_tokens"]
    return n, (n - 1) / (t_last - t_first)


def main():
    if sys.argv[1] == "tasks":
        m = sum(math_ok(*p) for p in MATH)
        t = sum(tool_ok(*c) for c in TOOL_CASES)
        print(f"{TAG} tasks math {m}/{len(MATH)} tools {t}/{len(TOOL_CASES)}", flush=True)
    elif sys.argv[1] == "speed":
        gen = int(os.environ.get("GEN", "300"))
        rates = []
        for p in SPEED_PROMPTS:
            n, r = speed_one(p, gen)
            rates.append(r)
            print(f"{TAG} tokens {n} decode {r:.2f} tok/s", flush=True)
        print(f"{TAG} speed mean {statistics.mean(rates):.2f} tok/s (min {min(rates):.2f} max {max(rates):.2f}) "
              f"n={len(rates)}", flush=True)
    else:
        sys.exit(f"unknown mode {sys.argv[1]}")


if __name__ == "__main__":
    main()
