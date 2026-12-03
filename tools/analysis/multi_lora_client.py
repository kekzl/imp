#!/usr/bin/env python3
"""Client of tools/analysis/multi_lora_bench.sh (roadmap row 129): one concurrent wave of chat requests,
each naming its LoRA adapter, then (--alone) every request again one at a time.

  python3 -I multi_lora_client.py PORT ADAPTERS OUT.json [--alone]

ADAPTERS: comma list, one entry per stream ("a1,a1,a2,..."; "" entry = base model). Greedy, ignore_eos,
GEN tokens each (env GEN, default 256). Prints one line `WAVE streams=N tok_s=X wall_s=Y` (completion tokens
of the wave / its wall time) and with --alone `IDENTITY identical=I of N`: byte equality of each stream's
content in the wave against the same request sent alone. Stdlib only, run with `python -I` in a container.
"""

import json
import os
import sys
import threading
import time
import urllib.request

TOPICS = ("a lighthouse", "a glacier", "a violin maker", "a night train", "a desert well", "a beekeeper",
          "a chess club", "a paper mill", "a rooftop garden", "a ferry pilot", "a clock tower", "a salt marsh",
          "a radio operator", "a bakery at dawn", "a mountain hut", "a lost map")


def post(port: int, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def body_for(i: int, adapter: str, gen: int, model: str) -> dict:
    b = {
        "model": model,
        "messages": [{"role": "user", "content": f"Write a detailed story about {TOPICS[i % len(TOPICS)]}. "
                                                 f"Story number {i}."}],
        "max_tokens": gen,
        "temperature": 0,
        "ignore_eos": True,
        "stream": False,
    }
    if adapter:
        b["lora"] = adapter
    return b


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    port, adapters, out = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3]
    alone = "--alone" in sys.argv[4:]
    gen = int(os.environ.get("GEN", "256"))
    model = os.environ.get("MODEL_NAME", "")
    if not model:  # the loaded model's id: another name would ask server.model_swap for a swap
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
            model = json.loads(r.read())["data"][0]["id"]
    n = len(adapters)
    results: list = [None] * n

    def worker(i: int) -> None:
        try:
            results[i] = post(port, body_for(i, adapters[i], gen, model))
        except Exception as e:  # noqa: BLE001 - reported per stream below
            results[i] = {"error": str(e)}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    errors = [i for i, r in enumerate(results) if not r or "error" in r]
    tokens = sum(r.get("usage", {}).get("completion_tokens", 0) for r in results if r and "error" not in r)
    print(f"WAVE streams={n} tok_s={tokens / wall:.2f} wall_s={wall:.3f} tokens={tokens} errors={len(errors)}")
    for i in errors[:3]:
        print(f"  stream {i}: {results[i]}")

    record = {"adapters": adapters, "wave": [r.get("choices", [{}])[0].get("message", {}).get("content")
                                             if r and "error" not in r else None for r in results]}
    if alone:
        same = 0
        record["alone"] = []
        for i in range(n):
            r = post(port, body_for(i, adapters[i], gen, model))
            content = r.get("choices", [{}])[0].get("message", {}).get("content")
            record["alone"].append(content)
            same += int(content is not None and content == record["wave"][i])
        print(f"IDENTITY identical={same} of {n}")
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
