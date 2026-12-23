// OpenAI Responses API (/v1/responses, OpenAI Agents SDK / Codex CLI default dialect).
// Non-streaming shims through the chat-completions path (responses.h); streaming drives the
// shared token loop and emits native Responses events for real TTFT and incremental tool-call args.

#include "handlers.h"
#include "handlers_internal.h"
#include "request_field_types.h"
#include "ignored_body_keys.h"
#include "spec_usage_keys.h"
#include "stream_driver.h"
#include "utils.h"
#include "tool_call.h"
#include "responses.h"
#include "anthropic.h"

#include "runtime/request.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <string>

namespace rsp = imp_server::responses;

namespace {

// Responses SSE event writer: "event: <type>\ndata: {...}\n\n" with the
// monotonically increasing sequence_number every event carries.
struct ResponsesSSE {
    httplib::DataSink& sink;
    uint64_t seq = 0;
    std::string hot_buf{};  // reused by emit_delta, never by emit

    bool emit(const char* type, json payload) {
        payload["type"] = type;
        payload["sequence_number"] = seq++;
        std::string buf = "event: ";
        buf += type;
        buf += "\ndata: ";
        buf += dump_safe(payload);
        buf += "\n\n";
        return sink.write(buf.data(), buf.size());
    }

    // #1657: builds the SSE prefix once per item (up to "sequence_number":") and reopens only for
    // the delta value - avoids dumping a full json object per token (see id 581).
    bool emit_delta(const std::string& prefix, const char* mid, const std::string& text) {
        hot_buf.clear();
        hot_buf += prefix;
        hot_buf += std::to_string(seq++);
        hot_buf += mid;
        json_escape_into(hot_buf, text.data(), text.size());
        hot_buf += "\"}\n\n";
        return sink.write(hot_buf.data(), hot_buf.size());
    }
};

// The constant half of a delta frame, up to and including `"sequence_number":`.
inline std::string rsp_delta_prefix(const char* event, const std::string& item_id, int output_index) {
    std::string p = "event: ";
    p += event;
    p += "\ndata: {\"type\":\"";
    p += event;
    p += "\",\"item_id\":\"";
    json_escape_into(p, item_id.data(), item_id.size());
    p += "\",\"output_index\":";
    p += std::to_string(output_index);
    p += ",\"content_index\":0,\"sequence_number\":";
    return p;
}
inline constexpr const char* kRspDeltaMid = ",\"delta\":\"";

// Which output item is currently open in the stream.
enum class RspItem { NONE, REASONING, MESSAGE, FUNCTION_CALL };

// Per-request store state (#2206). input_items is the full conversation the model saw; only
// read when `store` is set.
struct RspStoreCtx {
    bool store = false;
    std::string previous_response_id;
    json input_items;
    json request_echo;  // the request's tool fields, which every response object repeats
};

json tool_fields_echo(const json& body) {
    const auto field = [&](const char* key, json fallback) {
        const auto it = body.find(key);
        return it == body.end() || it->is_null() ? fallback : *it;
    };
    return {{"parallel_tool_calls", field("parallel_tool_calls", true)},
            {"tool_choice", field("tool_choice", "auto")},
            {"tools", field("tools", json::array())}};
}

void annotate_store_fields(json& response, const RspStoreCtx& sc) {
    response["store"] = sc.store;
    response["previous_response_id"] =
        sc.previous_response_id.empty() ? json(nullptr) : json(sc.previous_response_id);
    response.update(sc.request_echo);
}

// Skeleton `response` object used by response.created/in_progress/completed.
json response_skeleton(const std::string& response_id, const std::string& model,
                       const char* status, const RspStoreCtx& sc) {
    json r = {{"id", response_id},
              {"object", "response"},
              {"created_at", static_cast<int64_t>(time(nullptr))},
              {"model", model},
              {"status", status},
              {"error", nullptr},
              {"incomplete_details", nullptr},
              {"output", json::array()}};
    annotate_store_fields(r, sc);
    return r;
}

// Keeps a finished response for previous_response_id / GET. Called after the last byte went out.
void store_response(ServerState& state, const std::string& response_id, const RspStoreCtx& sc,
                    const json& response, const std::string& model) {
    if (!sc.store)
        return;
    rsp::StoredResponse e;
    e.input_items = sc.input_items;
    e.output_items = response.value("output", json::array());
    e.response = response;
    e.model = model;
    e.created_at = response.value("created_at", static_cast<int64_t>(0));
    if (!state.response_store.put(response_id, std::move(e)))
        fprintf(stderr, "[responses] %s not stored: larger than --responses-store-max-mib\n",
                response_id.c_str());
}

void send_response_not_found(httplib::Response& res, const std::string& id, const char* what,
                             const char* param) {
    send_json_error(res, 404, "invalid_request_error",
                    std::string(what) + " with id '" + sanitize_for_echo(id, 128) + "' not found.",
                    param, "response_not_found");
}

// Resolves `store` and `previous_response_id` in place, before the transform and before any model
// lookup (a model-less server answers the same). False: `res` holds the 400/404.
bool resolve_store_fields(json& body, ServerState& state, httplib::Response& res, RspStoreCtx& sc) {
    // Absent `store` means true (OpenAI default); on a disabled store it means stateless.
    const bool enabled = state.response_store.enabled();
    sc.store = enabled;
    if (body.contains("store")) {
        if (!body["store"].is_boolean()) {
            send_json_error(res, 400, "invalid_request_error", "\"store\" must be a boolean", "store");
            return false;
        }
        sc.store = body["store"].get<bool>();
        body.erase("store");
    }
    if (sc.store && !enabled) {
        send_json_error(res, 400, "invalid_request_error",
                        "store=true is disabled on this server (a --responses-store-* limit is 0); "
                        "use store=false and resend the transcript in `input`",
                        "store");
        return false;
    }
    if (body.contains("previous_response_id")) {
        const json& p = body["previous_response_id"];
        if (!p.is_string() || p.get<std::string>().empty()) {
            send_json_error(res, 400, "invalid_request_error",
                            "\"previous_response_id\" must be a non-empty string", "previous_response_id");
            return false;
        }
        sc.previous_response_id = p.get<std::string>();
        auto prev = state.response_store.get(sc.previous_response_id);
        if (!prev) {
            send_response_not_found(res, sc.previous_response_id, "Previous response",
                                    "previous_response_id");
            return false;
        }
        body["input"] = rsp::continue_conversation(prev->input_items, prev->output_items,
                                                   body.contains("input") ? body["input"] : json());
        body.erase("previous_response_id");
    }
    if (sc.store)
        sc.input_items = rsp::normalize_input_items(body.contains("input") ? body["input"] : json());
    return true;
}

}  // anonymous namespace

// Responses dialect adapter: reasoning -> reasoning_summary_text.delta, content ->
// output_text.delta, tool call -> function_call_arguments.delta (incremental for JSON layouts).
static bool run_responses_stream_(httplib::DataSink& sink, ChatRequestContext& ctx, ServerState& state,
                                  const std::shared_ptr<ServerRequest>& server_req,
                                  const std::string& req_model, const std::string& response_id,
                                  const RspStoreCtx& store_ctx, const rsp::ToolKinds& kinds) {
    ResponsesSSE out{sink};
    auto active_req = server_req->request;
    int n_prompt_tokens = ctx.snap.n_prompt_tokens;

    const std::string model_name = req_model.empty() ? ctx.snap.model_name : req_model;

    // ---- response.created / response.in_progress ---------------------------
    if (!out.emit("response.created",
                  json{{"response", response_skeleton(response_id, model_name, "in_progress", store_ctx)}}))
        return false;
    if (!out.emit("response.in_progress",
                  json{{"response", response_skeleton(response_id, model_name, "in_progress", store_ctx)}}))
        return false;

    int output_index = -1;
    // Rebuilt when the message item opens; constant for every token in it.
    std::string text_delta_prefix_;
    RspItem open_item = RspItem::NONE;
    uint64_t item_counter = 0;
    std::string cur_item_id;

    // Loop result — declared before the item lambdas so stop_item can read the
    // current tool call (the driver appends to lres.tool_calls live).
    StreamLoopResult lres;

    // Accumulators for the final `response` object.
    std::string acc_text, acc_reasoning;
    json final_output = json::array();

    // Only function calls stream JSON argument deltas. A custom tool's input is one string, sent
    // whole at the close; local_shell_call and tool_search_call carry theirs in output_item.done.
    rsp::CallShape cur_shape = rsp::CallShape::kFunction;
    auto close_call_args = [&](const ParsedToolCall& tc) -> bool {
        if (cur_shape == rsp::CallShape::kFunction)
            return out.emit("response.function_call_arguments.done", json{{"item_id", cur_item_id},
                                                                          {"output_index", output_index},
                                                                          {"arguments", tc.arguments}});
        if (cur_shape != rsp::CallShape::kCustom)
            return true;
        const std::string input = rsp::custom_tool_input(tc.arguments);
        return out.emit("response.custom_tool_call_input.delta",
                        json{{"item_id", cur_item_id}, {"output_index", output_index}, {"delta", input}}) &&
               out.emit("response.custom_tool_call_input.done",
                        json{{"item_id", cur_item_id}, {"output_index", output_index}, {"input", input}});
    };

    auto stop_item = [&]() -> bool {
        if (open_item == RspItem::NONE)
            return true;
        bool ok = true;
        if (open_item == RspItem::MESSAGE) {
            ok = out.emit("response.output_text.done",
                          json{{"item_id", cur_item_id},
                               {"output_index", output_index},
                               {"content_index", 0},
                               {"text", acc_text}}) &&
                 out.emit("response.content_part.done",
                          json{{"item_id", cur_item_id},
                               {"output_index", output_index},
                               {"content_index", 0},
                               {"part", {{"type", "output_text"},
                                         {"text", acc_text},
                                         {"annotations", json::array()}}}});
            json item = {{"type", "message"},
                         {"id", cur_item_id},
                         {"status", "completed"},
                         {"role", "assistant"},
                         {"content", json::array({{{"type", "output_text"},
                                                   {"text", acc_text},
                                                   {"annotations", json::array()}}})}};
            ok = ok && out.emit("response.output_item.done",
                                json{{"output_index", output_index}, {"item", item}});
            final_output.push_back(std::move(item));
        } else if (open_item == RspItem::REASONING) {
            ok = out.emit("response.reasoning_summary_text.done",
                          json{{"item_id", cur_item_id},
                               {"output_index", output_index},
                               {"summary_index", 0},
                               {"text", acc_reasoning}});
            json item = {{"type", "reasoning"},
                         {"id", cur_item_id},
                         {"summary", json::array({{{"type", "summary_text"},
                                                   {"text", acc_reasoning}}})}};
            ok = ok && out.emit("response.output_item.done",
                                json{{"output_index", output_index}, {"item", item}});
            final_output.push_back(std::move(item));
        } else if (open_item == RspItem::FUNCTION_CALL) {
            const auto& tc = lres.tool_calls.back();
            ok = close_call_args(tc);
            json item = rsp::tool_call_item(kinds, cur_item_id, tc.id, tc.name, tc.arguments, "completed");
            ok = ok && out.emit("response.output_item.done",
                                json{{"output_index", output_index}, {"item", item}});
            final_output.push_back(std::move(item));
        }
        open_item = RspItem::NONE;
        return ok;
    };
    auto start_message_item = [&]() -> bool {
        if (open_item == RspItem::MESSAGE)
            return true;
        if (!stop_item())
            return false;
        ++output_index;
        open_item = RspItem::MESSAGE;
        acc_text.clear();
        cur_item_id = rsp::make_item_id("msg", item_counter++);
        text_delta_prefix_ = rsp_delta_prefix("response.output_text.delta", cur_item_id, output_index);
        json item = {{"type", "message"},
                     {"id", cur_item_id},
                     {"status", "in_progress"},
                     {"role", "assistant"},
                     {"content", json::array()}};
        return out.emit("response.output_item.added",
                        json{{"output_index", output_index}, {"item", item}}) &&
               out.emit("response.content_part.added",
                        json{{"item_id", cur_item_id},
                             {"output_index", output_index},
                             {"content_index", 0},
                             {"part", {{"type", "output_text"},
                                       {"text", ""},
                                       {"annotations", json::array()}}}});
    };
    auto start_reasoning_item = [&]() -> bool {
        if (open_item == RspItem::REASONING)
            return true;
        if (!stop_item())
            return false;
        ++output_index;
        open_item = RspItem::REASONING;
        acc_reasoning.clear();
        cur_item_id = rsp::make_item_id("rs", item_counter++);
        json item = {{"type", "reasoning"}, {"id", cur_item_id}, {"summary", json::array()}};
        return out.emit("response.output_item.added",
                        json{{"output_index", output_index}, {"item", item}}) &&
               out.emit("response.reasoning_summary_part.added",
                        json{{"item_id", cur_item_id},
                             {"output_index", output_index},
                             {"summary_index", 0},
                             {"part", {{"type", "summary_text"}, {"text", ""}}}});
    };
    auto emit_text = [&](const std::string& text) -> bool {
        if (text.empty())
            return true;
        if (!start_message_item())
            return false;
        acc_text += text;
        // #1657: same per-token json object and dump() the Anthropic dialect
        // had. The frame is constant for the item, so it is built when the item
        // opens and the token is only escaped between the halves.
        return out.emit_delta(text_delta_prefix_, kRspDeltaMid, text);
    };
    auto emit_thinking = [&](const std::string& text) -> bool {
        if (text.empty())
            return true;
        if (!start_reasoning_item())
            return false;
        acc_reasoning += text;
        return out.emit("response.reasoning_summary_text.delta",
                        json{{"item_id", cur_item_id},
                             {"output_index", output_index},
                             {"summary_index", 0},
                             {"delta", text}});
    };
    // Open a function_call item; arguments follow as incremental deltas.
    auto open_function_call_item = [&](const ParsedToolCall& tc) -> bool {
        if (!stop_item())
            return false;
        ++output_index;
        open_item = RspItem::FUNCTION_CALL;
        cur_item_id = rsp::make_item_id("fc", item_counter++);
        cur_shape = kinds.shape(tc.name);
        json item = rsp::tool_call_item(kinds, cur_item_id, tc.id, tc.name, "", "in_progress");
        return out.emit("response.output_item.added",
                        json{{"output_index", output_index}, {"item", item}});
    };
    auto emit_args_delta = [&](const std::string& partial) -> bool {
        if (cur_shape != rsp::CallShape::kFunction)
            return true;  // whole at the close
        return out.emit("response.function_call_arguments.delta",
                        json{{"item_id", cur_item_id},
                             {"output_index", output_index},
                             {"delta", partial}});
    };

    StreamDialect dialect;
    dialect.emit_text = emit_text;
    dialect.emit_reasoning = emit_thinking;
    dialect.emit_content_token = [&](const std::string& t, int) { return emit_text(t); };
    dialect.keepalive = [&]() -> bool {
        // SSE comment lines are spec-compliant and ignored by SSE parsers —
        // same cadence as the chat stream (#941).
        static constexpr char kKeepalive[] = ": keepalive\n\n";
        return sink.write(kKeepalive, sizeof(kKeepalive) - 1);
    };
    dialect.on_call_begin = [&](const ParsedToolCall& tc) -> bool {
        return open_function_call_item(tc);
    };
    dialect.on_call_args_delta = emit_args_delta;
    dialect.on_call_end = [&](ParsedToolCall*) -> bool { return stop_item(); };
    dialect.on_call_buffered = [&](ParsedToolCall& tc) -> bool {
        // Buffered call (non-JSON layouts): open the item, emit the whole
        // arguments as one delta, close (stop_item reads the call the driver
        // just recorded in lres.tool_calls).
        if (!open_function_call_item(tc))
            return false;
        if (!tc.arguments.empty() && !emit_args_delta(tc.arguments))
            return false;
        return stop_item();
    };

    if (!run_stream_loop_(sink, ctx, state, server_req, dialect, lres))
        return false;

    stop_item();

    // A KV drop or failed step after the 200: response.failed with the non-streaming error (code, message),
    // not response.completed with an empty output. Not stored: nothing to continue from.
    if (lres.error.status) {
        json response = response_skeleton(response_id, model_name, "failed", store_ctx);
        const json& e = lres.error.envelope["error"];
        response["error"] = {{"code", e.value("code", "server_error")}, {"message", e.value("message", "")}};
        response["output"] = std::move(final_output);
        out.emit("response.failed", json{{"response", std::move(response)}});
        sink.done();
        finish_stream_accounting_(state, ctx, active_req, lres, response_id, "responses stream: ");
        return true;
    }

    // ---- response.completed / response.incomplete --------------------------
    const bool incomplete =
        (strcmp(lres.finish, "length") == 0 || strcmp(lres.finish, "cancelled") == 0);
    json response = response_skeleton(response_id, model_name,
                                      incomplete ? "incomplete" : "completed", store_ctx);
    response["output"] = std::move(final_output);
    if (incomplete)
        response["incomplete_details"] = {{"reason", "max_output_tokens"}};
    int cached = (active_req && active_req->cached_tokens > 0) ? active_req->cached_tokens : 0;
    json in_details = {{"cached_tokens", cached}};
    // Context lost to StreamingLLM eviction — see prompt_tokens_details_().
    if (active_req && active_req->evicted_kv_tokens > 0)
        in_details["evicted_tokens"] = active_req->evicted_kv_tokens;
    response["usage"] = {{"input_tokens", n_prompt_tokens},
                         {"output_tokens", lres.n_output_tokens},
                         {"total_tokens", n_prompt_tokens + lres.n_output_tokens},
                         {"input_tokens_details", std::move(in_details)},
                         {"output_tokens_details", {{"reasoning_tokens", lres.n_reasoning_tokens}}}};
    json spec = json::object();
    add_spec_usage_(spec, active_req);
    if (spec.contains("completion_tokens_details"))
        imp_server::copy_spec_usage_keys(spec["completion_tokens_details"],
                                         response["usage"]["output_tokens_details"]);
    if (reasoning_finish_detail(lres.tool_calls_emitted, !lres.content_emitted, lres.n_reasoning_tokens > 0))
        state.metrics.requests_reasoning_exhausted++;
    const char* const final_event = incomplete ? "response.incomplete" : "response.completed";
    if (store_ctx.store) {
        // Stored: emit a copy, keep `response` for the store.
        const bool emitted = out.emit(final_event, json{{"response", response}});
        sink.done();
        if (emitted)
            store_response(state, response_id, store_ctx, response, model_name);
    } else {
        out.emit(final_event, json{{"response", std::move(response)}});
        sink.done();
    }

    finish_stream_accounting_(state, ctx, active_req, lres, response_id, "responses stream: ");
    return true;
}

// POST /v1/responses
void handle_responses(const httplib::Request& req, httplib::Response& res, ServerState& state) {
    const auto t_log_start = std::chrono::system_clock::now();
    const std::string log_endpoint = req.path;
    // Same key the rate limiter uses (#1614, S-7): an untrusted X-Forwarded-For is not an identity.
    const std::string log_client_ip = state.client_key(req);
    const std::string log_client_request_id =
        sanitize_for_echo(req.get_header_value("X-Request-Id"), 128);
    const std::string log_raw_body = req.body;

    // #1607: bound the nesting before any recursive parser sees it.
    if (reject_body_too_deep(req, res))
        return;

    json body;
    try {
        body = json::parse(req.body);
        drop_null_fields(body);
    } catch (const std::exception& e) {
        send_json_error(res, 400, "invalid_request_error", std::string("Invalid JSON: ") + e.what());
        return;
    }
    if (!body.is_object()) {
        send_json_error(res, 400, "invalid_request_error", "Request body must be a JSON object");
        return;
    }
    log_ignored_body_keys(body, BodyDialect::Responses, req.path);

    RspStoreCtx store_ctx;
    if (!resolve_store_fields(body, state, res, store_ctx))
        return;

    store_ctx.request_echo = tool_fields_echo(body);

    const std::string req_model = body.value("model", "");
    const bool want_stream = body.value("stream", false);

    const rsp::ToolKinds kinds = rsp::tool_kinds(body);
    json oai_body;
    try {
        oai_body = rsp::responses_to_openai_body(body);
    } catch (const RouteUnsupported& e) {
        send_json_error(res, 400, "invalid_request_error", e.what(), e.field, "unsupported_feature");
        return;
    } catch (const std::exception& e) {
        const std::string field = wrong_field_type_message(req.body);
        send_json_error(res, 400, "invalid_request_error", field.empty() ? std::string(e.what()) : field);
        return;
    }
    // reasoning.effort onto the loaded template's level list, as /v1/messages output_config.effort.
    if (oai_body.contains("reasoning_effort") && oai_body["reasoning_effort"].is_string()) {
        std::vector<std::string> values;
        if (std::unique_lock<std::timed_mutex> lock(state.mtx, kObservabilityLockTimeout); lock.owns_lock())
            values = state.chat_tpl.reasoning_effort_values();
        oai_body["reasoning_effort"] = imp_server::anthropic::nearest_reasoning_effort(
            oai_body["reasoning_effort"].get<std::string>(), values);
    }

    const std::string response_id =
        rsp::make_response_id(static_cast<uint64_t>(state.next_id.fetch_add(1)));

    // ---- Streaming: native Responses SSE ------------------------------------
    if (want_stream) {
        httplib::Request shim_req = req;
        json shim_body = oai_body;
        shim_body["stream"] = true;
        shim_req.body = dump_safe(shim_body);
        shim_req.headers.erase("Content-Length");
        shim_req.headers.erase("content-length");

        ChatRequestContext ctx;
        const bool ok = [&] {
            const ShimScope shim;  // suppress the inner request log
            return parse_chat_request_params(shim_req, res, state, ctx) &&
                   snapshot_state_and_tokenize_(res, state, ctx);
        }();
        if (!ok)
            return;  // parse/snapshot set an OpenAI-shaped error (same envelope)
        ctx.queued_lease = admit_queued_tokens(req.path, res, state.queued_tokens, ctx.snap.n_prompt_tokens,
                                               state.max_queued_tokens);
        if (!ctx.queued_lease)
            return;

        ctx.log_skip = false;
        ctx.log_endpoint = log_endpoint;
        ctx.log_client_ip = log_client_ip;
        ctx.log_client_request_id = log_client_request_id;
        ctx.log_raw_body = log_raw_body;
        ctx.t_log_start = t_log_start;

        // Streaming stays on per-step decode for real per-token SSE (#754).
        auto imp_req = build_imp_request_(ctx, ctx.snap.tokens, /*completion_idx=*/0,
                                          /*stream=*/true);

        auto server_req = std::make_shared<ServerRequest>();
        server_req->request = std::move(imp_req);
        server_req->queued_lease = ctx.queued_lease;
        server_req->public_ids = {response_id, log_client_request_id};  // end_thinking (#2420)
        if (!submit_for_lease(state, ctx.snap.lease, server_req)) {
            send_model_busy(res, "Inference engine not ready. Please retry.");
            return;
        }

        ctx.t_start = std::chrono::high_resolution_clock::now();
        // A refusal before admission answers like non-streaming (503 + the same envelope).
        if (answer_refusal_before_stream_(res, state, *server_req,
                                          [&req] { return req.is_connection_closed(); }))
            return;
        res.status = 200;
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider("text/event-stream",
                                         [stream_ctx = std::move(ctx), &state, server_req, req_model,
                                          response_id, store_ctx = std::move(store_ctx),
                                          kinds](size_t /*offset*/, httplib::DataSink& sink) mutable -> bool {
                                             return run_responses_stream_(sink, stream_ctx, state, server_req,
                                                                          req_model, response_id, store_ctx,
                                                                          kinds);
                                         });
        return;
    }

    // ---- Non-streaming: reuse the OpenAI handler via a shim -----------------
    httplib::Request shim_req = req;
    json shim_body = oai_body;
    shim_body["stream"] = false;
    shim_req.body = dump_safe(shim_body);
    shim_req.headers.erase("Content-Length");
    shim_req.headers.erase("content-length");

    httplib::Response shim_res;
    {
        const ShimScope shim;
        handle_chat_completions(shim_req, shim_res, state);
    }

    if (shim_res.status >= 400) {
        // Same error envelope — forward as-is.
        res.status = shim_res.status;
        if (shim_res.has_header("Retry-After"))
            res.set_header("Retry-After", shim_res.get_header_value("Retry-After"));
        res.set_content(shim_res.body, "application/json");
        return;
    }

    json oai_response;
    try {
        oai_response = json::parse(shim_res.body);
    } catch (const std::exception& e) {
        send_json_error(res, 500, "server_error", std::string("Upstream returned non-JSON: ") + e.what());
        return;
    }

    json response = rsp::openai_to_responses_response(oai_response, req_model, response_id, kinds);
    annotate_store_fields(response, store_ctx);

    {
        auto t_end = std::chrono::system_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t_end - t_log_start).count();
        int prompt_t = oai_response.value("usage", json::object()).value("prompt_tokens", 0);
        int completion_t =
            oai_response.value("usage", json::object()).value("completion_tokens", 0);
        std::string status = response.value("status", "");
        res.set_header("X-Request-Id",
                       log_client_request_id.empty() ? response_id : log_client_request_id);
        RequestSpan trace;
        trace.traceparent = traceparent_header(req);
        trace.model = req_model;
        trace.cached_tokens = response.value("usage", json::object())
                                  .value("input_tokens_details", json::object())
                                  .value("cached_tokens", 0);
        {
            const json d =
                response.value("usage", json::object()).value("output_tokens_details", json::object());
            if (d.contains("imp_spec_verify_steps"))
                trace.set_spec(d.value("imp_spec_drafted", 0LL), d.value("imp_spec_accepted", 0LL),
                               d.value("imp_spec_verify_steps", 0));
        }
        log_request_jsonl(state, /*skip=*/false, t_log_start, response_id, log_endpoint,
                          log_client_ip, log_raw_body, ms, prompt_t, completion_t,
                          status.empty() ? nullptr : status.c_str(), response,
                          log_client_request_id, &trace);
    }

    res.status = 200;
    res.set_content(dump_safe(response), "application/json");
    store_response(state, response_id, store_ctx, response, req_model);
}

// GET /v1/responses/{id}: the stored response object, 404 response_not_found when unknown/expired.
void handle_responses_get(const httplib::Request& req, httplib::Response& res, ServerState& state) {
    const std::string id = req.matches[1];
    auto e = state.response_store.get(id);
    if (!e) {
        send_response_not_found(res, id, "Response", nullptr);
        return;
    }
    res.status = 200;
    res.set_content(dump_safe(e->response), "application/json");
}

// DELETE /v1/responses/{id}: OpenAI shape {id, object: "response.deleted", deleted: true}.
void handle_responses_delete(const httplib::Request& req, httplib::Response& res, ServerState& state) {
    const std::string id = req.matches[1];
    if (!state.response_store.erase(id)) {
        send_response_not_found(res, id, "Response", nullptr);
        return;
    }
    res.status = 200;
    res.set_content(dump_safe(json{{"id", id}, {"object", "response.deleted"}, {"deleted", true}}),
                    "application/json");
}
