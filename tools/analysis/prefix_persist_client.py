"""One streamed greedy chat turn for tools/analysis/prefix_persist_e2e.sh (roadmap row 126).

Sends the first --chars characters of --prompt-file plus a fixed question, temperature 0, and prints one
JSON line: ttft_ms (first content or reasoning delta), wall_ms, prompt_tokens, cached_tokens, the
generated text and its sha256. Standard library only; run it in a container with `python -I`.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="", help="served model id; default: /v1/models data[0].id")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--chars", type=int, default=84000)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()

    model = a.model
    if not model:
        # imp-server answers 404 for any other name; the loaded model is data[0].
        with urllib.request.urlopen(a.url + "/v1/models", timeout=30) as resp:
            model = json.load(resp)["data"][0]["id"]
    with open(a.prompt_file, encoding="utf-8", errors="replace") as f:
        text = f.read()[: a.chars]
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": text + "\n\nSummarize the text above in three sentences. /no_think"}
        ],
        "max_tokens": a.max_tokens,
        "temperature": 0,
        "seed": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        a.url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    out = []
    usage = {}
    with urllib.request.urlopen(req, timeout=a.timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if piece:
                    if ttft is None:
                        ttft = (time.monotonic() - t0) * 1000.0
                    out.append(piece)
    wall = (time.monotonic() - t0) * 1000.0
    gen = "".join(out)
    details = usage.get("prompt_tokens_details") or {}
    print(
        json.dumps(
            {
                "model": model,
                "ttft_ms": round(ttft, 1) if ttft is not None else None,
                "wall_ms": round(wall, 1),
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": details.get("cached_tokens", 0),
                "completion_tokens": usage.get("completion_tokens"),
                "sha256": hashlib.sha256(gen.encode()).hexdigest(),
                "text": gen,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
