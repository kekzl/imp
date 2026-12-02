"""
Tests for the /v1/responses endpoint (OpenAI Responses API — the Agents SDK /
Codex dialect).

What it tests:   Request/response shapes, output items, streaming event
                 sequence. Store / previous_response_id: test_responses_store.py.
What it does NOT test: model quality; transform internals (covered by
                 tests/test_responses_transform.cpp).
External state:  Running imp-server (skipped against the mock server, whose
                 /v1/responses serves only the store contract).
"""

import json

import httpx
import pytest

import conftest


@pytest.fixture(autouse=True)
def _skip_on_mock(is_mock):
    if is_mock:
        pytest.skip("mock /v1/responses serves only the store contract")


class TestResponsesNonStream:
    def test_string_input_text_output(self, model):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            r = c.post("/v1/responses", json={
                "model": model,
                "input": "What is the capital of France? One word. /no_think",
                "max_output_tokens": 30,
                "temperature": 0,
            })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "response"
        assert body["id"].startswith("resp_")
        assert body["status"] in ("completed", "incomplete")
        msgs = [it for it in body["output"] if it["type"] == "message"]
        assert msgs, body["output"]
        text = "".join(p["text"] for p in msgs[0]["content"] if p["type"] == "output_text")
        assert "Paris" in text
        assert body["usage"]["input_tokens"] > 0
        assert body["usage"]["output_tokens"] > 0

    def test_function_call_item(self, model):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            r = c.post("/v1/responses", json={
                "model": model,
                "input": "What is the weather in Paris? Use the tool. /no_think",
                "tools": [{"type": "function", "name": "get_weather",
                           "description": "Get weather for a city",
                           "parameters": {"type": "object",
                                          "properties": {"city": {"type": "string"}},
                                          "required": ["city"]}}],
                "max_output_tokens": 200,
                "temperature": 0,
            })
        assert r.status_code == 200, r.text
        body = r.json()
        calls = [it for it in body["output"] if it["type"] == "function_call"]
        assert calls, body["output"]
        fc = calls[0]
        assert fc["name"] == "get_weather"
        assert fc["call_id"]
        args = json.loads(fc["arguments"])
        assert isinstance(args, dict)

    # The transform used to write nothing for a field it could not map, so the
    # chat parser's own 400 never saw it and the reply came back at 200 with the
    # constraint or the forced call quietly gone. Model-less, like the above.
    @pytest.mark.nomodel
    @pytest.mark.parametrize("body", [
        {"text": {"format": {"type": "nonsense_value"}}},
        {"tool_choice": {"type": "allowed_tools", "mode": "required",
                         "tools": [{"type": "function", "name": "f"}]},
         "tools": [{"type": "function", "name": "f",
                    "parameters": {"type": "object", "properties": {}}}]},
        {"tool_choice": {"type": "mcp", "server_label": "s"}},
        # #2807 follow-up: tool_kinds reads namespace names; a wrongly typed one is a 400, not a throw.
        {"tools": [{"type": "namespace", "name": 5,
                    "tools": [{"type": "function", "name": "f",
                               "parameters": {"type": "object", "properties": {}}}]}]},
    ])
    def test_unmappable_field_is_refused(self, model, body):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses", json={"model": model, "input": "x", **body})
            assert r.status_code == 400, r.text

    # The imp `speculative` extension reaches the shared OpenAI parser through
    # this shim too, so its refusals and its accepted shapes must hold here.
    # Model-less, like the two above.
    @pytest.mark.nomodel
    @pytest.mark.parametrize("value", ["yes", 1, {"mtp_k": -1}, {"mtp_k": 99}, {"mtp_k": "2"}])
    def test_speculative_field_rejected(self, model, value):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses",
                       json={"model": model, "input": "x", "speculative": value})
            assert r.status_code == 400, r.text
            assert "speculative" in r.json()["error"]["message"]

    @pytest.mark.nomodel
    @pytest.mark.parametrize("value", [True, False, {}, {"mtp_k": 0}, {"mtp_k": 2}])
    def test_speculative_field_accepted_shapes(self, model, value):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses",
                       json={"model": model, "input": "x", "speculative": value})
            assert r.status_code != 400, r.text

    # B-171: no output slot on this route = 400 unsupported_feature, not 200 without the field.
    @pytest.mark.nomodel
    @pytest.mark.parametrize("field,value", [("logprobs", True), ("top_logprobs", 3), ("n", 2),
                                             ("prediction", {"type": "content", "content": "abc"})])
    def test_chat_only_field_is_refused(self, model, field, value):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses", json={"model": model, "input": "x", field: value})
            assert r.status_code == 400, r.text
            assert r.json()["error"].get("code") == "unsupported_feature", r.text
            assert r.json()["error"].get("param") == field, r.text

    # B-171: top_k and the imp sampling fields reach the shared parser, so its range check fires here too.
    @pytest.mark.nomodel
    @pytest.mark.parametrize("field,value", [("min_p", 1.5), ("top_k", "x")])
    def test_sampling_field_reaches_the_parser(self, model, field, value):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses", json={"model": model, "input": "x", field: value})
            assert r.status_code == 400, r.text
            assert field in r.json()["error"]["message"], r.text

    # regex and grammar (this PR's additions) must reach model lookup (404/503 on a weightless
    # server), same as /v1/chat/completions already accepts them.
    @pytest.mark.nomodel
    @pytest.mark.parametrize("body", [
        {"text": {"format": {"type": "text"}}},
        {"text": {"format": {"type": "json_object"}}},
        {"text": {"format": {"type": "regex", "regex": "a+"}}},
        {"text": {"format": {"type": "grammar", "grammar": 'root ::= "a"'}}},
        {"tool_choice": "required",
         "tools": [{"type": "function", "name": "f",
                    "parameters": {"type": "object", "properties": {}}}]},
        {"tool_choice": {"type": "function", "name": "f"},
         "tools": [{"type": "function", "name": "f",
                    "parameters": {"type": "object", "properties": {}}}]},
    ])
    def test_mappable_field_is_not_refused(self, model, body):
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses", json={"model": model, "input": "x", **body})
            assert r.status_code != 400, r.text

    # #2807: the request shape of Codex CLI 0.163.0 (captured): custom apply_patch with a Lark
    # grammar, a namespace, the client tool_search, the hosted web_search, Codex's extra top-level
    # fields; local_shell (#3056) is the API reference's shape.
    # The released server answered 400 "unsupported tool type: custom (only function tools)".
    @pytest.mark.nomodel
    def test_codex_request_is_not_refused(self, model):
        body = {
            "model": model,
            "instructions": "You are Codex.",
            "input": [
                {"type": "message", "role": "developer",
                 "content": [{"type": "input_text", "text": "sandbox: workspace-write"}]},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "create hello.txt"}]},
                {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch",
                 "input": "*** Begin Patch\n*** End Patch"},
                {"type": "custom_tool_call_output", "call_id": "call_1", "output": "Done"},
            ],
            "tools": [
                {"type": "function", "name": "exec_command", "description": "Runs a command",
                 "strict": False,
                 "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                                "required": ["cmd"]}},
                {"type": "custom", "name": "apply_patch", "description": "Edit files.",
                 "format": {"type": "grammar", "syntax": "lark",
                            "definition": "start: begin_patch hunk+ end_patch"}},
                {"type": "namespace", "name": "multi_agent_v1", "description": "Agents.",
                 "tools": [{"type": "function", "name": "spawn_agent", "description": "Spawn",
                            "strict": False, "parameters": {"type": "object", "properties": {}}}]},
                {"type": "tool_search", "execution": "client", "description": "Tool discovery"},
                {"type": "local_shell"},
                {"type": "web_search", "external_web_access": False},
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning": {"effort": "medium", "summary": "auto"},
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "01a15380-4e85-7730-b31a-45a691795e47",
            "text": {"verbosity": "low"},
        }
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses", json=body)
            assert r.status_code != 400, r.text

    # #3056: the items Codex 0.166.0 replays after a tool_search call (captured), and local_shell's.
    @pytest.mark.nomodel
    def test_codex_replay_items_are_not_refused(self, model):
        body = {
            "model": model,
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "go"}]},
                {"type": "tool_search_call", "id": "tsc_1", "call_id": "s1", "status": "completed",
                 "execution": "client", "arguments": {"query": "terminal", "limit": 8}},
                {"type": "tool_search_output", "id": "tso_1", "call_id": "s1", "status": "completed",
                 "execution": "client",
                 "tools": [{"type": "namespace", "name": "mcp__t", "description": "Tools.",
                            "tools": [{"type": "function", "name": "run", "strict": False,
                                       "defer_loading": True,
                                       "parameters": {"type": "object", "properties": {}}}]}]},
                {"type": "local_shell_call", "id": "lsc_1", "call_id": "l1", "status": "completed",
                 "action": {"type": "exec", "command": ["ls"], "env": {}}},
                {"type": "local_shell_call_output", "id": "l1", "output": "a.txt"},
            ],
            "tools": [{"type": "tool_search", "execution": "client", "description": "Tool discovery"},
                      {"type": "local_shell"}],
        }
        with httpx.Client(base_url=conftest.BASE_URL, timeout=30.0) as c:
            r = c.post("/v1/responses", json=body)
            assert r.status_code != 400, r.text


class TestResponsesStream:
    def test_event_sequence(self, model):
        events = []
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            with c.stream("POST", "/v1/responses", json={
                "model": model,
                "input": "Say hello in five words. /no_think",
                "max_output_tokens": 40,
                "temperature": 0,
                "stream": True,
            }) as r:
                assert r.status_code == 200
                for line in r.iter_lines():
                    if line.startswith("event: "):
                        events.append(line[len("event: "):])
        assert events[0] == "response.created"
        assert events[1] == "response.in_progress"
        assert events[-1] in ("response.completed", "response.incomplete")
        assert "response.output_item.added" in events
        assert "response.output_text.delta" in events
        assert "response.output_text.done" in events
        assert "response.output_item.done" in events

    def test_sequence_numbers_monotonic(self, model):
        seqs = []
        with httpx.Client(base_url=conftest.BASE_URL, timeout=120.0) as c:
            with c.stream("POST", "/v1/responses", json={
                "model": model, "input": "Count to three. /no_think",
                "max_output_tokens": 30, "temperature": 0, "stream": True,
            }) as r:
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        seqs.append(json.loads(line[6:])["sequence_number"])
        # Assert seqs non-empty first: [] == sorted([]) passes vacuously on an empty SSE stream (#1600).
        assert seqs, "no SSE data frames arrived — nothing to check monotonicity on"
        assert seqs == sorted(seqs)
        assert len(set(seqs)) == len(seqs)

    def test_streaming_function_call_arguments(self, model):
        """function_call items stream: item.added carries the name, then
        function_call_arguments.delta events whose concatenation equals the
        arguments in ..._arguments.done (incremental for JSON tool dialects,
        single-delta for buffered dialects — both shapes are valid)."""
        added_names, deltas, done_args = [], [], None
        with httpx.Client(base_url=conftest.BASE_URL, timeout=180.0) as c:
            with c.stream("POST", "/v1/responses", json={
                "model": model,
                "input": "Call write_file to create /tmp/x.txt with a short poem. /no_think",
                "tools": [{"type": "function", "name": "write_file",
                           "parameters": {"type": "object",
                                          "properties": {"path": {"type": "string"},
                                                         "content": {"type": "string"}},
                                          "required": ["path", "content"]}}],
                "max_output_tokens": 300, "temperature": 0, "stream": True,
            }) as r:
                for line in r.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    d = json.loads(line[6:])
                    t = d.get("type")
                    if t == "response.output_item.added" and d["item"]["type"] == "function_call":
                        added_names.append(d["item"]["name"])
                    elif t == "response.function_call_arguments.delta":
                        deltas.append(d["delta"])
                    elif t == "response.function_call_arguments.done":
                        done_args = d["arguments"]
        assert added_names == ["write_file"]
        assert done_args is not None
        if deltas:  # incremental dialect
            assert "".join(deltas) == done_args
        args = json.loads(done_args)
        assert "path" in args and "content" in args
