"""
A prompt the KV pool cannot hold is one answer on every transport: 503 capacity_error, code
context_length_exceeded, JSON body. A streamed request is held before its 200 until admission, so it
gets the same status and body, never HTTP 200 with finish_reason "length" (tests/test_stream_refusal.cpp).

What it tests:   status, content type and error body of the refusal, stream=true vs stream=false.
What it does NOT test: the engine path (the GPU repro forces it with a growth-capped pool).
External state:  Own mock server (--kv-capacity-tokens), like the OOM tests.
"""

import time

import httpx
import pytest

from mock_server import MOCK_MODEL_ID, run_server

CAP_TOKENS = 8
LONG_TEXT = "word " * 64  # 64 mock tokens (4 chars each), over CAP_TOKENS


@pytest.fixture(scope="module")
def kv_server():
    # Port 0: the kernel picks a free port, never the real lane's 9098 (#2220).
    server = run_server(port=0, latency_ms=1, kv_capacity_tokens=CAP_TOKENS)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                break
        except httpx.ConnectError:
            time.sleep(0.1)
    yield url
    server.shutdown()


def _post(url, path, stream, text):
    if path == "/v1/chat/completions":
        body = {"model": MOCK_MODEL_ID, "messages": [{"role": "user", "content": text}], "max_tokens": 8}
    else:
        body = {"model": MOCK_MODEL_ID, "prompt": text, "max_tokens": 8}
    body["stream"] = stream
    return httpx.post(f"{url}{path}", json=body, timeout=10)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_stream_and_nonstream_refusal_are_one_answer(kv_server, path):
    plain = _post(kv_server, path, False, LONG_TEXT)
    streamed = _post(kv_server, path, True, LONG_TEXT)
    for r in (plain, streamed):
        assert r.status_code == 503, r.text
        assert r.headers["content-type"].startswith("application/json"), r.headers
        err = r.json()["error"]
        assert err["type"] == "capacity_error"
        assert err["code"] == "context_length_exceeded"
    assert streamed.json() == plain.json()
    assert "finish_reason" not in streamed.text


def test_prompt_under_capacity_streams(kv_server):
    # Chat only: the mock answers stream=true on /v1/completions with one JSON body.
    r = _post(kv_server, "/v1/chat/completions", True, "Hi")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.rstrip().endswith("data: [DONE]")
