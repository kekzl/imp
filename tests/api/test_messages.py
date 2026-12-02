"""
Tests for the /v1/messages endpoint (Anthropic Messages API).

What it tests:   The Anthropic dialect on the wire — status codes, the error
                 envelope (top-level `type: error`, not the OpenAI shape), the
                 response shape and the SSE event order.
What it does NOT test: transform internals (tests/test_anthropic_transform.cpp
                 covers `anthropic_to_openai_body()` as a unit) or model quality.
External state:  Running imp-server. The validation half is marked `nomodel`
                 and runs in CI against the shipping binary started without a
                 model (#1302); it never reaches generation, because the server
                 validates before it looks for weights. Skipped against the
                 Python mock, which does not implement this endpoint at all —
                 that gap is #1329.
"""

import json

import httpx
import pytest

import conftest


@pytest.fixture(autouse=True)
def _skip_on_mock(is_mock):
    if is_mock:
        pytest.skip("mock server does not implement /v1/messages (#1329)")


def _msg(**kw):
    body = {"max_tokens": 4, "messages": [{"role": "user", "content": "Hi"}]}
    body.update(kw)
    return body


def _thinking_signature(text: str) -> str:
    """The server's digest of a thinking block (anthropic.cpp thinking_signature):
    FNV-1a 64 over the text, `imp_sig_<16 hex>`."""
    h = 1469598103934665603
    for b in text.encode():
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"imp_sig_{h:016x}"


@pytest.mark.nomodel
class TestThinkingSignature:
    """A prior-turn thinking block that carries a signature must match it
    (AUDIT_ARCH_2026 E-8): the field used to be emitted and never read, so an
    edited chain of thought was replayed as the model's own. Reached in the
    body transform, before the server looks for a model."""

    def _history(self, thinking, signature):
        return [
            {"role": "user", "content": "Think about it."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": thinking, "signature": signature},
                {"type": "text", "text": "Done."},
            ]},
            {"role": "user", "content": "And now?"},
        ]

    def test_edited_thinking_block_is_refused(self, client, model):
        r = client.post("/v1/messages", json=_msg(
            model=model, messages=self._history("I reasoned this way.", _thinking_signature("Something else."))))
        _assert_anthropic_error(r, 400)
        assert "signature" in r.json()["error"]["message"]

    def test_unedited_thinking_block_passes_the_check(self, client, model):
        text = "I reasoned this way."
        r = client.post("/v1/messages", json=_msg(
            model=model, messages=self._history(text, _thinking_signature(text))))
        # Model-less, the request goes on to fail for want of weights, never
        # on the signature.
        assert "signature" not in r.json().get("error", {}).get("message", "")


def _assert_anthropic_error(r, status, err_type="invalid_request_error"):
    """Every error on this endpoint must arrive in the Anthropic envelope.

    An Anthropic SDK reads the top-level `type` first; the OpenAI shape used two
    files away in handlers.cpp has no such key, so a client would see an
    unrecognised body instead of a reason.
    """
    assert r.status_code == status, r.text
    body = r.json()
    assert body.get("type") == "error", body
    assert body["error"]["type"] == err_type, body
    assert body["error"]["message"], body


# A decodable image: with weights loaded, the "AA" placeholder reached the vision decoder and
# came back 400 "Failed to process image", which read as the allowlist refusing the block.
_PNG_1X1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def _not_refused_by_allowlist(r):
    # A remote image URL passes the allowlist and is refused later by the fetch policy
    # (--allow-remote-images); that 400 is not the one these tests guard against.
    return r.status_code != 400 or "remote URLs are disabled" in r.text


@pytest.mark.nomodel
class TestMessagesValidation:
    """Rejections. Reached before the server resolves a model, hence `nomodel`."""

    @pytest.mark.parametrize("max_tokens", [0, -1])
    def test_max_tokens_below_one(self, client, model, max_tokens):
        r = client.post("/v1/messages", json=_msg(model=model, max_tokens=max_tokens))
        _assert_anthropic_error(r, 400)
        assert "max_tokens" in r.json()["error"]["message"]

    def test_missing_messages(self, client, model):
        r = client.post("/v1/messages", json={"model": model, "max_tokens": 4})
        _assert_anthropic_error(r, 400)

    def test_empty_messages(self, client, model):
        r = client.post("/v1/messages", json=_msg(model=model, messages=[]))
        _assert_anthropic_error(r, 400)

    def test_messages_not_an_array(self, client, model):
        r = client.post("/v1/messages", json=_msg(model=model, messages="nope"))
        _assert_anthropic_error(r, 400)

    def test_missing_model(self, client):
        r = client.post("/v1/messages", json=_msg())
        _assert_anthropic_error(r, 400)
        assert "model" in r.json()["error"]["message"]

    # imp `speculative` extension passes through verbatim, validated once by the shared OpenAI
    # parser; the Anthropic surface only owns the error ENVELOPE shape, not the validation.
    @pytest.mark.parametrize("value", ["yes", 1, {"mtp_k": -1}, {"mtp_k": 99}, {"mtp_k": "2"}])
    def test_speculative_field_rejected_in_the_anthropic_envelope(self, client, model, value):
        r = client.post("/v1/messages", json=_msg(model=model, speculative=value))
        _assert_anthropic_error(r, 400)
        assert "speculative" in r.json()["error"]["message"]

    def test_speculative_depth_error_names_the_range(self, client, model):
        r = client.post("/v1/messages", json=_msg(model=model, speculative={"mtp_k": 99}))
        _assert_anthropic_error(r, 400)
        assert "0.." in r.json()["error"]["message"]

    @pytest.mark.parametrize("value", [True, False, {}, {"mtp_k": 0}, {"mtp_k": 2}])
    def test_speculative_field_accepted_shapes(self, client, model, value):
        r = client.post("/v1/messages", json=_msg(model=model, speculative=value))
        assert r.status_code != 400, r.text

    # B-171: no output slot on this route = 400 unsupported_feature, not 200 without the field.
    @pytest.mark.parametrize("field,value", [("logprobs", True), ("top_logprobs", 3), ("n", 2),
                                             ("prediction", {"type": "content", "content": "abc"})])
    def test_chat_only_field_is_refused(self, client, model, field, value):
        r = client.post("/v1/messages", json=_msg(model=model, **{field: value}))
        _assert_anthropic_error(r, 400)
        assert r.json()["error"].get("code") == "unsupported_feature", r.text
        assert r.json()["error"].get("param") == field, r.text

    # B-171: the imp sampling fields reach the shared parser, so its range check fires here too.
    def test_sampling_field_out_of_range(self, client, model):
        r = client.post("/v1/messages", json=_msg(model=model, min_p=1.5))
        _assert_anthropic_error(r, 400)
        assert "min_p" in r.json()["error"]["message"]

    @pytest.mark.parametrize("temperature", [-0.1, 2.5])
    def test_temperature_out_of_range(self, client, model, temperature):
        """imp validates [0,2] here, not Anthropic's [0,1] — the OpenAI bound is
        shared by both endpoints. Pinned so the leniency is a decision, not an
        accident (#1329)."""
        r = client.post("/v1/messages", json=_msg(model=model, temperature=temperature))
        _assert_anthropic_error(r, 400)
        assert "temperature" in r.json()["error"]["message"]

    def test_top_p_out_of_range(self, client, model):
        r = client.post("/v1/messages", json=_msg(model=model, top_p=1.5))
        _assert_anthropic_error(r, 400)
        assert "top_p" in r.json()["error"]["message"]

    @pytest.mark.parametrize("raw", ["not json{{{", "", "[1,2,3]", "42"])
    def test_unparseable_body_keeps_the_anthropic_envelope(self, client, raw):
        """The parse-error path is the one most likely to fall back to the
        OpenAI shape: it runs before any Anthropic-specific code."""
        r = client.post(
            "/v1/messages",
            content=raw,
            headers={"content-type": "application/json"},
        )
        _assert_anthropic_error(r, 400)

    def test_unknown_subpath_is_a_not_found_error(self, client):
        r = client.post("/v1/messages/nope", json={})
        _assert_anthropic_error(r, 404, err_type="not_found_error")

    # anthropic_to_openai_body's block loop has no `else`: an unreadable content block (e.g.
    # input_audio) was silently dropped and the OpenAI-side check saw a clean body, reaching
    # generation instead of the expected 400.
    @pytest.mark.parametrize("block", [
        {"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}},
        {"type": "video_url", "video_url": {"url": "x"}},
        {"type": "document", "source": {"type": "base64", "data": "x"}},
        # The image branch drops one level down: any source but base64/url
        # converted to nothing at all.
        {"type": "image", "source": {"type": "file", "file_id": "f1"}},
        {"type": "image"},
        # tool_result.content is itself an array the converter reads only `text`
        # and `image` from. An unreadable block there left the tool body EMPTY,
        # so the model was told the tool returned nothing and answered on it.
        {"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "document", "source": {"type": "base64", "data": "x"}}]},
        # And the image-source hole one level down, which used to inject
        # "[1 image(s) ... follow]" into the prompt with no image following.
        {"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "image", "source": {"type": "file", "file_id": "f1"}}]},
    ])
    def test_unreadable_content_block_is_refused(self, client, model, block):
        r = client.post("/v1/messages", json=_msg(
            model=model,
            messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}, block]}],
        ))
        _assert_anthropic_error(r, 400)

    # The other edge: the allowlist is exactly what the converter handles, so a
    # legitimate replay must not start getting refused. Not a 400 - these reach
    # the model lookup, which is a 404/503 on a server with no weights.
    @pytest.mark.parametrize("block", [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG_1X1}},
        {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}},
        {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
        {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
        {"type": "tool_result", "tool_use_id": "t1",
         "content": [{"type": "text", "text": "42"}]},
        {"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png", "data": _PNG_1X1}}]},
        {"type": "thinking", "thinking": "hm"},
        {"type": "redacted_thinking", "data": "zz"},
    ])
    def test_convertible_block_is_not_refused(self, client, model, block):
        r = client.post("/v1/messages", json=_msg(
            model=model,
            messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}, block]}],
        ))
        assert _not_refused_by_allowlist(r), r.text

    # The `system` field sat outside the block walk entirely, so every shape
    # flatten_system cannot fold reached the model and the system prompt was
    # gone. A LEADING role:"system" message goes through the same fold.
    @pytest.mark.parametrize("body", [
        {"system": {"type": "text", "text": "s"}},
        {"system": 42},
        {"system": [{"type": "image",
                     "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}]},
        {"messages": [{"role": "system", "content": [
            {"type": "text", "text": "s"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}]},
            {"role": "user", "content": "hi"}]},
    ])
    def test_unfoldable_system_is_refused(self, client, model, body):
        r = client.post("/v1/messages", json=_msg(model=model, **body))
        _assert_anthropic_error(r, 400)

    # Everything flatten_system can fold must still pass, including the
    # cache_control marker (#1046) and a system message that is NOT leading,
    # which keeps its images through push_user_turn.
    @pytest.mark.parametrize("body", [
        {"system": "you are terse"},
        {"system": [{"type": "text", "text": "s"}]},
        {"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]},
        {"messages": [{"role": "system", "content": "be terse"},
                      {"role": "user", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "hi"},
                      {"role": "system", "content": [
                          {"type": "text", "text": "s"},
                          {"type": "image",
                           "source": {"type": "base64", "media_type": "image/png", "data": _PNG_1X1}}]}]},
    ])
    def test_foldable_system_is_not_refused(self, client, model, body):
        r = client.post("/v1/messages", json=_msg(model=model, **body))
        assert r.status_code != 400, r.text

@pytest.mark.nomodel
class TestMessagesLeniency:
    """Places imp deliberately accepts what the upstream API rejects.

    These are not 400s, so they are pinned by what they are NOT: a client that
    omits `max_tokens` must not be rejected — imp supplies the server default
    (handlers_messages.cpp). Written as "not a 400" so the assertion holds both
    model-less (503) and with weights (200).
    """

    def test_max_tokens_may_be_omitted(self, client, model):
        r = client.post("/v1/messages", json={
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
        })
        assert r.status_code != 400, r.text

    def test_max_tokens_null_is_treated_as_absent(self, client, model):
        r = client.post("/v1/messages", json=_msg(model=model, max_tokens=None))
        assert r.status_code != 400, r.text


class TestMessagesGeneration:
    """Needs weights: not `nomodel`, so it stays out of the CPU-only CI lane."""

    def test_non_stream_response_shape(self, model):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            r = c.post("/v1/messages", json={
                "model": model,
                "max_tokens": 24,
                "temperature": 0,
                "messages": [{"role": "user", "content": "Say hello. /no_think"}],
            })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        assert body["model"]
        assert body["id"]
        assert isinstance(body["content"], list) and body["content"]
        assert body["content"][0]["type"] == "text"
        assert body["content"][0]["text"]
        assert body["stop_reason"] in ("end_turn", "max_tokens", "stop_sequence")
        assert body["usage"]["input_tokens"] > 0
        assert body["usage"]["output_tokens"] > 0

    def test_max_tokens_is_honoured_and_reported(self, model):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            r = c.post("/v1/messages", json={
                "model": model,
                "max_tokens": 3,
                "temperature": 0,
                "messages": [{"role": "user", "content": "Count from one to fifty."}],
            })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["stop_reason"] == "max_tokens"
        assert body["usage"]["output_tokens"] <= 3

    def test_stream_event_order(self, model):
        """The documented Anthropic SSE sequence, in order, with a real
        per-token stream (#754) — not a replay of a finished completion."""
        events = []
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            with c.stream("POST", "/v1/messages", json={
                "model": model,
                "max_tokens": 24,
                "temperature": 0,
                "stream": True,
                "messages": [{"role": "user", "content": "Say hello. /no_think"}],
            }) as r:
                assert r.status_code == 200
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))

        types = [e["type"] for e in events]
        assert types[0] == "message_start", types[:5]
        assert types[-1] == "message_stop", types[-5:]
        for expected in ("content_block_start", "content_block_delta",
                         "content_block_stop", "message_delta"):
            assert expected in types, (expected, types)
        assert types.index("content_block_start") < types.index("content_block_delta")
        assert types.index("content_block_delta") < types.index("content_block_stop")
        assert types.index("content_block_stop") < types.index("message_delta")

        start = events[0]["message"]
        assert start["type"] == "message"
        assert start["role"] == "assistant"
        text = "".join(e["delta"]["text"] for e in events
                       if e["type"] == "content_block_delta" and "text" in e.get("delta", {}))
        assert text.strip()

    def test_count_tokens(self, model):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            short = c.post("/v1/messages/count_tokens", json={
                "model": model,
                "messages": [{"role": "user", "content": "Hi"}],
            })
            long = c.post("/v1/messages/count_tokens", json={
                "model": model,
                "messages": [{"role": "user", "content": "Hi " * 200}],
            })
        assert short.status_code == 200, short.text
        assert long.status_code == 200, long.text
        n_short = short.json()["input_tokens"]
        n_long = long.json()["input_tokens"]
        assert n_short > 0
        # Compare against a baseline count, not an absolute: tokenizer/template-specific, but 200
        # word repetitions must add >=150 tokens on any tokenizer. A ratio breaks on template inflation.
        assert n_long > n_short + 150, (n_short, n_long)
