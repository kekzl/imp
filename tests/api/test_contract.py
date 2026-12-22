"""
Tests for OpenAI API contract compliance.

Tests HTTP status codes, JSON response schema, and endpoint behavior
against both mock and real server. Every test validates structure, not
model output quality.

What it tests:   HTTP contract, response schema, Content-Type headers.
What it does NOT test: Model correctness, token quality, numerical precision.
External state:  Running imp-server or mock server.
"""

import json
import pytest


@pytest.mark.nomodel
class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_has_status_ok(self, client):
        r = client.get("/health")
        body = r.json()
        assert body["status"] == "ok"

    def test_health_has_model_loaded(self, client):
        r = client.get("/health")
        body = r.json()
        assert "model_loaded" in body
        assert isinstance(body["model_loaded"], bool)

    def test_health_has_queue_depth(self, client):
        r = client.get("/health")
        body = r.json()
        assert "queue_depth" in body
        assert isinstance(body["queue_depth"], int)


@pytest.mark.nomodel
class TestModelsEndpoint:
    def test_models_returns_200(self, client):
        r = client.get("/v1/models")
        assert r.status_code == 200

    def test_models_has_list_object(self, client):
        r = client.get("/v1/models")
        body = r.json()
        assert body["object"] == "list"

    def test_models_data_is_array(self, client):
        r = client.get("/v1/models")
        body = r.json()
        assert isinstance(body["data"], list)

    def test_models_entries_have_required_fields(self, client):
        r = client.get("/v1/models")
        body = r.json()
        if body["data"]:
            entry = body["data"][0]
            assert "id" in entry
            assert "object" in entry
            assert entry["object"] == "model"

    def test_models_exposes_context_length(self, client):
        # Context window is auto-detected by clients via vLLM's max_model_len
        # and llama.cpp's meta.n_ctx_train on the model object.
        r = client.get("/v1/models")
        body = r.json()
        if body["data"]:
            entry = body["data"][0]
            assert entry["max_model_len"] > 0
            assert entry["meta"]["n_ctx_train"] == entry["max_model_len"]

    def test_models_reasoning_effort_shape(self, client):
        # meta.reasoning_effort is present only when the loaded chat template names its list.
        for entry in client.get("/v1/models").json()["data"]:
            effort = entry.get("meta", {}).get("reasoning_effort")
            if effort is None:
                continue
            assert entry.get("loaded", True)
            assert effort["values"] and all(isinstance(v, str) and v for v in effort["values"])
            assert effort["default"] in effort["values"]

    def test_models_anthropic_capabilities(self, client):
        # Anthropic Models API shape on the same objects: client.models.retrieve(id) reads
        # capabilities["image_input"]["supported"] to decide whether to send an image block.
        body = client.get("/v1/models").json()
        assert body["has_more"] is False
        if body["data"]:
            assert body["first_id"] == body["data"][0]["id"]
            assert body["last_id"] == body["data"][-1]["id"]
        for entry in body["data"]:
            assert entry["type"] == "model"
            assert entry["display_name"] == entry["id"]
            assert entry["created_at"].endswith("Z")
            if not entry.get("loaded"):
                assert "capabilities" not in entry  # nothing is known about weights not loaded
                continue
            assert entry["max_input_tokens"] == entry["max_model_len"]
            assert entry["max_tokens"] > 0
            caps = entry["capabilities"]
            for leaf in ("image_input", "pdf_input", "structured_outputs"):
                assert isinstance(caps[leaf]["supported"], bool)
            think = caps["thinking"]
            assert think["types"]["adaptive"]["supported"] == think["supported"]
            effort = caps.get("effort")
            listed = entry.get("meta", {}).get("reasoning_effort", {}).get("values")
            if effort is not None and listed is not None:
                assert effort["supported"] is True
                assert all(effort[v]["supported"] for v in listed)


class TestContextProbes:
    """Context-window auto-detection endpoints for OpenAI-compatible clients."""

    def test_props_returns_n_ctx(self, client):
        # llama.cpp shape: /props with n_ctx (top-level + generation settings).
        r = client.get("/props")
        assert r.status_code == 200
        body = r.json()
        assert body["n_ctx"] > 0
        assert body["default_generation_settings"]["n_ctx"] == body["n_ctx"]

    def test_info_returns_total_tokens(self, client):
        # TGI shape: /info with max_total_tokens >= max_input_tokens.
        r = client.get("/info")
        assert r.status_code == 200
        body = r.json()
        assert body["max_total_tokens"] > 0
        assert body["max_input_tokens"] < body["max_total_tokens"]

    def test_probes_agree_on_context_length(self, client):
        # All three conventions must report the same window.
        models = client.get("/v1/models").json()["data"]
        if not models:
            # `return` here made this a silent pass on a model-less server -
            # indistinguishable from three probes that agreed (#1600).
            pytest.skip("no model loaded: nothing to compare the three probes against")
        max_model_len = models[0]["max_model_len"]
        assert client.get("/props").json()["n_ctx"] == max_model_len
        assert client.get("/info").json()["max_total_tokens"] == max_model_len


class TestChatCompletionsSchema:
    """Verify response JSON matches the OpenAI chat completions schema."""

    def test_non_stream_full_schema(self, client, model):
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            "temperature": 0,
        })
        assert r.status_code == 200
        body = r.json()

        # Top-level fields
        assert isinstance(body["id"], str)
        assert body["object"] == "chat.completion"
        assert isinstance(body["created"], int)
        assert body["model"] == model

        # Choices
        choices = body["choices"]
        assert isinstance(choices, list)
        assert len(choices) == 1
        c = choices[0]
        assert c["index"] == 0
        assert c["message"]["role"] == "assistant"
        assert isinstance(c["message"]["content"], str)
        assert c["finish_reason"] in ("stop", "length")

        # Usage
        usage = body["usage"]
        assert isinstance(usage["prompt_tokens"], int)
        assert usage["prompt_tokens"] > 0
        assert isinstance(usage["completion_tokens"], int)
        assert usage["completion_tokens"] > 0
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    # Holds model-less too: the error envelope is JSON by invariant (#1600).
    @pytest.mark.nomodel
    def test_content_type_json(self, client, model):
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
        })
        assert "application/json" in r.headers.get("content-type", "")

    def test_content_type_sse_when_streaming(self, client, model):
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4,
            "stream": True,
        })
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")


class TestStreamingSchema:
    """Verify SSE streaming chunks match the OpenAI streaming schema."""

    def _get_events(self, client, model, max_tokens=8):
        from conftest import parse_sse
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        })
        assert r.status_code == 200
        return parse_sse(r.text), r.text

    def test_chunks_are_valid_json(self, client, model):
        _, raw = self._get_events(client, model)
        for line in raw.splitlines():
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                json.loads(line[6:])  # must not raise

    def test_chunk_object_type(self, client, model):
        events, _ = self._get_events(client, model)
        for ev in events:
            assert ev["object"] == "chat.completion.chunk"

    def test_chunk_has_id_and_created(self, client, model):
        events, _ = self._get_events(client, model)
        for ev in events:
            assert "id" in ev
            assert "created" in ev

    def test_done_sentinel_present(self, client, model):
        _, raw = self._get_events(client, model)
        assert "data: [DONE]" in raw

    def test_last_chunk_has_finish_reason(self, client, model):
        events, _ = self._get_events(client, model)
        last = events[-1]
        assert last["choices"][0]["finish_reason"] in ("stop", "length")

    def test_non_last_chunks_have_null_finish_reason(self, client, model):
        events, _ = self._get_events(client, model)
        for ev in events[:-1]:
            if ev["choices"]:  # skip usage-only chunks
                assert ev["choices"][0]["finish_reason"] is None

    def test_stream_usage_when_requested(self, client, model):
        from conftest import parse_sse
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        events = parse_sse(r.text)
        usage_events = [e for e in events if e.get("usage")]
        assert len(usage_events) >= 1
        u = usage_events[-1]["usage"]
        assert u["prompt_tokens"] > 0
        assert u["completion_tokens"] > 0
        assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]


@pytest.mark.nomodel
class TestRequestIdEcho:
    """X-Request-Id propagation: a client-sent id comes back on every
    response (post-routing echo), including refusals, sanitized against
    header injection."""

    def test_echoed_on_health(self, client):
        r = client.get("/health", headers={"X-Request-Id": "trace-abc-123"})
        assert r.headers.get("x-request-id") == "trace-abc-123"

    def test_echoed_on_unknown_endpoint(self, client):
        r = client.get("/nonexistent", headers={"X-Request-Id": "trace-404"})
        assert r.status_code == 404
        assert r.headers.get("x-request-id") == "trace-404"

    def test_echoed_on_chat_route(self, client):
        # Model-less real server refuses this request, the mock answers it;
        # the id comes back either way - that is the contract under test.
        r = client.post(
            "/v1/chat/completions",
            json={"model": "none", "messages": [{"role": "user", "content": "x"}]},
            headers={"X-Request-Id": "trace-chat-1"},
        )
        assert r.headers.get("x-request-id") == "trace-chat-1"

    def test_absent_header_adds_nothing_on_health(self, client):
        r = client.get("/health")
        assert "x-request-id" not in r.headers

    def test_long_id_is_truncated(self, client):
        r = client.get("/health", headers={"X-Request-Id": "a" * 300})
        echoed = r.headers.get("x-request-id", "")
        # sanitize_for_echo caps at 128 chars + "..." marker
        assert echoed == "a" * 128 + "..."


@pytest.mark.nomodel
class TestMetricsEndpoint:
    def test_metrics_returns_200(self, client):
        r = client.get("/metrics")
        assert r.status_code == 200

    def test_metrics_content_type(self, client):
        r = client.get("/metrics")
        ct = r.headers.get("content-type", "")
        assert "text/plain" in ct

    def test_metrics_has_required_counters(self, client):
        r = client.get("/metrics")
        text = r.text
        assert "imp_requests_total" in text
        assert "imp_requests_failed_total" in text

    def test_probe_503_is_not_a_failed_request(self, client):
        """Docs dashboard capture read "failed 57" beside 10 requests: /ready polls during the model load."""

        def failed():
            line = next(x for x in client.get("/metrics").text.splitlines()
                        if x.startswith("imp_requests_failed_total "))
            return int(line.split()[1])

        before = failed()
        for _ in range(3):
            assert client.get("/ready").status_code in (200, 503)
        assert failed() == before

    def test_metrics_has_model_loaded(self, client):
        r = client.get("/metrics")
        assert "imp_model_loaded" in r.text

    def test_metrics_series_carry_the_endpoint_label(self, client):
        # AUDIT_ARCH_2026 E-7: one TTFT/duration ladder for every dialect meant
        # a dashboard could not tell /v1/messages from /v1/completions. The
        # per-endpoint series are emitted at zero, so both lanes carry them.
        text = client.get("/metrics").text
        for ep in ("chat_completions", "completions", "messages", "responses", "embeddings", "rerank"):
            assert f'imp_endpoint_requests_total{{endpoint="{ep}"}}' in text, ep
        assert 'imp_endpoint_ttft_seconds_bucket{endpoint="chat_completions",le=' in text
        assert 'imp_model_loaded{model="' in text

    def test_metrics_has_preemption_and_batch_series(self, client):
        # Emitted with or without a model (zeros), so the model-less lane and
        # the mock both carry them: the preemption rates that used to be log
        # lines, and the sequences decoding together right now.
        text = client.get("/metrics").text
        for name in ("imp_streaming_kv_auto_enables_total", "imp_prefix_cache_evictions_total",
                     "imp_decode_batch_last_rows"):
            assert name in text, name

    def test_metrics_split_speculation_by_draft_source(self, client):
        # Aggregate imp_spec_* counters cannot isolate the MTP head's rate from n-gram/prompt/recycling.
        # Per-source series report head acceptance rate and verify cost instead.
        # Both gated behind one guard in metrics_memory.cpp; publishing only one is the defect caught.
        text = client.get("/metrics").text
        if "imp_spec_drafted_total" not in text:
            pytest.skip("no engine: this server publishes no speculation counters at all")
        for src in ("mtp", "ngram"):
            for m in ("verify_steps_total", "drafted_total", "accepted_total",
                      "emitted_total", "verify_wall_ms_total"):
                assert f"imp_spec_{src}_{m}" in text, f"imp_spec_{src}_{m}"

class TestReasoningBudgetContract:
    """The reasoning budget's report on the wire, same shape on both transports.

    Two facts this pins, both of which used to hold only on the streaming path:
    `usage.completion_tokens_details.reasoning_tokens` (the non-streaming path
    reported nothing, so /v1/responses non-stream always said 0), and an
    explicit exhaustion signal when the budget left no room for the answer
    (before it, an empty `content` and a completed answer were the same wire
    bytes and only the server log said which). `finish_reason` is deliberately
    unchanged: the OpenAI enum has no member for this, so the detail rides
    beside it as the imp-namespaced `imp_finish_detail`.

    Lane-agnostic: a server whose model does not reason for this prompt reports
    no reasoning channel, and the test then asserts only that the shape is
    absent rather than wrong.
    """

    def test_non_stream_reports_reasoning_tokens(self, client, model):
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "low",
        })
        assert r.status_code == 200
        body = r.json()
        choice = body["choices"][0]
        reasoning = choice["message"].get("reasoning_content") or ""
        details = body["usage"].get("completion_tokens_details", {})
        if not reasoning:
            assert "reasoning_tokens" not in details
            return
        assert isinstance(details.get("reasoning_tokens"), int)
        assert details["reasoning_tokens"] > 0
        assert details["reasoning_tokens"] <= body["usage"]["completion_tokens"]
        # When budget reached the answer, imp_finish_detail must be absent - unconditional emission
        # would mislead every well-served client into thinking its reply was truncated.
        if choice["message"].get("content"):
            assert "imp_finish_detail" not in choice

    def test_non_stream_signals_an_exhausted_budget(self, client, model):
        # A budget too small to reach the answer: everything generated stays
        # inside the think block, so `content` is empty and `reasoning_content`
        # is not. That is the case the signal exists for.
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            "temperature": 0,
            "reasoning_effort": "low",
        })
        assert r.status_code == 200
        body = r.json()
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        reasoning = choice["message"].get("reasoning_content") or ""
        if content or not reasoning:
            assert "imp_finish_detail" not in choice
            return
        assert choice["imp_finish_detail"] == "reasoning_budget_exhausted"
        # finish_reason stays inside the OpenAI enum (client compatibility).
        assert choice["finish_reason"] in ("stop", "length")

    def test_stream_reports_the_same_two_facts(self, client, model):
        from conftest import parse_sse
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            "temperature": 0,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert r.status_code == 200
        events = parse_sse(r.text)
        reasoning = "".join(
            (e["choices"][0]["delta"].get("reasoning_content") or "")
            for e in events if e.get("choices")
        )
        content = "".join(
            (e["choices"][0]["delta"].get("content") or "")
            for e in events if e.get("choices")
        )
        usage_events = [e for e in events if e.get("usage")]
        assert usage_events, "include_usage requested but no usage chunk arrived"
        details = usage_events[-1]["usage"].get("completion_tokens_details", {})
        if not reasoning:
            assert "reasoning_tokens" not in details
            return
        assert details.get("reasoning_tokens", 0) > 0
        details_seen = [
            e["choices"][0].get("imp_finish_detail")
            for e in events if e.get("choices") and e["choices"][0].get("imp_finish_detail")
        ]
        if content:
            assert not details_seen
        else:
            assert details_seen == ["reasoning_budget_exhausted"]

    def test_stream_omits_the_detail_when_the_answer_arrived(self, client, model):
        # The same stream, with room for an answer. The max_tokens 8 arm above
        # can only ever see the positive branch, so its `if content` half is
        # dead: this arm is the one that fails on an unconditional emission.
        from conftest import parse_sse
        r = client.post("/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert r.status_code == 200
        events = parse_sse(r.text)
        content = "".join(
            (e["choices"][0]["delta"].get("content") or "")
            for e in events if e.get("choices")
        )
        if not content:
            pytest.skip("the model produced no content at max_tokens 64")
        for e in events:
            if e.get("choices"):
                assert "imp_finish_detail" not in e["choices"][0]
