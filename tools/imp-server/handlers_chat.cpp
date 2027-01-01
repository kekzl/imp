// AUTO-SPLIT from handlers.cpp. OpenAI chat endpoint: handle_chat_completions
// (/v1/chat/completions), Anthropic handle_count_tokens. /v1/completions: handlers_completions.cpp.
// handle_messages lives in handlers_messages.cpp; stream machinery in handlers_chat_core/stream.cpp.

#include "runtime/engine.h"
#include "handlers.h"
#include "handlers_internal.h"
#include "request_field_types.h"
#include "utils.h"
#include "completion_prompt.h"
#include "tool_call.h"
#include "anthropic.h"
#include "stream_pipeline.h"
#include "reasoning_split.h"

#include "api/imp_internal.h"
#include "vision/image_processor.h"
#include "core/logging.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"
#include "memory/kv_cache.h"
#include "model/hf_hub.h"
#include "runtime/config.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <vector>

#include <cuda_runtime.h>

void handle_chat_completions(const httplib::Request& req, httplib::Response& res, ServerState& state) {
    ChatRequestContext ctx;
    if (!parse_chat_request_params(req, res, state, ctx))
        return;
    if (!snapshot_state_and_tokenize_(res, state, ctx))
        return;
    // req.path keeps /v1/messages through the shim, so the refusal is already in its dialect.
    ctx.queued_lease = admit_queued_tokens(req.path, res, state.queued_tokens, ctx.snap.n_prompt_tokens,
                                           state.max_queued_tokens);
    if (!ctx.queued_lease)
        return;

    // Save input tokens for potential reuse with n > 1
    std::vector<int32_t> saved_tokens = ctx.snap.tokens;

    // Create first request
    auto imp_req = build_imp_request_(ctx, saved_tokens, /*completion_idx=*/0, ctx.params.stream);

    // Create a ServerRequest wrapper and submit to the batching engine
    auto server_req = std::make_shared<ServerRequest>();
    server_req->request = imp_req;
    server_req->queued_lease = ctx.queued_lease;
    server_req->public_ids = {ctx.req_id, ctx.log_client_request_id};  // end_thinking (#2420)

    // Vision requests are now per-request (req->images, encoded by the worker on
    // admission) and flow through the normal batching path below — no blocking
    // C-API fallback, no engine pause.

    // Submit to batching engine for continuous batching
    if (!submit_for_lease(state, ctx.snap.lease, server_req)) {
        send_model_busy(res, "Inference engine not ready. Please retry.");
        return;
    }

    std::string comp_id = ctx.req_id;
    int64_t created = unix_timestamp();

    if (ctx.params.stream) {
        if (answer_refusal_before_stream_(res, state, *server_req,
                                          [&req] { return req.is_connection_closed(); }))
            return;
        stream_chat_response_(res, state, ctx, server_req);
    } else {
        nonstream_chat_response_(res, state, ctx, imp_req, server_req, saved_tokens, comp_id, created);
    }
}


// POST /v1/messages/count_tokens: runs the real request chain (convert, parse, snapshot,
// tokenize) without submitting to the engine; returns {"input_tokens": N}. Used by Claude Code
// for context tracking/auto-compaction.
json capacity_error_envelope_(const ServerState& state, bool recurrent) {
    // floored: the pool fell back to its rescue floor (a few hundred tokens) - "shorten the prompt"
    // is not actionable there, it's a startup fault. Name which situation this is.
    const bool floored = state.ctx && state.ctx->engine &&
                         state.ctx->engine->metrics_snapshot().kv_pool_floored;
    const char* msg =
        recurrent ? "No recurrent-state slot could be committed for this request: the card has no VRAM left "
                    "above the allocator headroom (a lazily loaded vision tower or another tenant took it). "
                    "Retry after other requests finish, or give the server more VRAM; the prompt length is "
                    "not the cause."
        : floored ? "The KV pool fell back to its rescue floor at startup, so it holds only "
                    "a few hundred tokens. This lasts as long as the process and retrying "
                    "will not help: restart the server on a free card. GET /health reports "
                    "code kv_pool_floored and the exact capacity."
                  : "Request does not fit the KV cache: the prompt needs more blocks than "
                    "the pool can hold. Shorten the prompt, lower --max-seq-len, or give "
                    "the server more VRAM (see the engine log for the exact block counts).";
    return json{{"error",
                 {{"message", msg},
                  {"type", "capacity_error"},
                  {"code", recurrent ? "recurrent_state_unavailable"
                           : floored ? "kv_pool_floored"
                                     : "context_length_exceeded"}}}};
}

void send_capacity_error_(httplib::Response& res, const ServerState& state, bool recurrent) {
    send_engine_finish_error_(res, {503, capacity_error_envelope_(state, recurrent)});
}

EngineFinishError engine_finish_error_(const ServerState& state, const imp::Request* req,
                                       const char* finish) {
    if (!finish)
        return {};
    if (std::strcmp(finish, "capacity") == 0)
        return {503, capacity_error_envelope_(state, req && req->cancel_reason ==
                                                                imp::CancelReason::RecurrentCapacity)};
    if (std::strcmp(finish, "internal_error") == 0) {
        // The worker cancelled the request from inside a failed step (host throw or device fault, D-1).
        const bool faulted = state.batching && state.batching->faulted();
        return {500,
                json{{"error",
                      {{"message", faulted ? "The engine faulted (CUDA context poisoned) and this process "
                                             "cannot recover: restart it. GET /health reports code "
                                             "engine_faulted."
                                           : "The engine step failed and this request was cancelled; retry."},
                       {"type", "internal_error"},
                       {"code", faulted ? "engine_faulted" : "engine_step_failed"}}}}};
    }
    // Refused by the worker at admission, no token was generated.
    const auto refused = [&](int status, const char* message, const char* type, const char* code) {
        return EngineFinishError{status,
                                 json{{"error", {{"message", message}, {"type", type}, {"code", code}}}}};
    };
    if (std::strcmp(finish, "lora_unavailable") == 0)
        return refused(404, "The LoRA adapter of this request is not loaded any more.",
                       "invalid_request_error", "lora_not_found");
    if (std::strcmp(finish, "control_vector_unavailable") == 0)
        return refused(404, "The control vector of this request is not loaded any more.",
                       "invalid_request_error", "control_vector_not_loaded");
    if (std::strcmp(finish, "image_encode_failed") == 0)
        return refused(500, "An image of this request could not be encoded; see the engine log.",
                       "internal_error", "image_encode_failed");
    if (std::strcmp(finish, "audio_encode_failed") == 0)
        return refused(500, "An audio clip of this request could not be encoded; see the engine log.",
                       "internal_error", "audio_encode_failed");
    return {};
}

void send_engine_finish_error_(httplib::Response& res, const EngineFinishError& err) {
    res.status = err.status;
    res.set_content(dump_safe(err.envelope), "application/json");
}

// Scheduler::kKvGrowWaitMs decides a short-VRAM refusal; 5 s covers the steps around it.
static_assert(kStreamCommitHoldMs == imp::Scheduler::kKvGrowWaitMs + 5000);

bool answer_refusal_before_stream_(httplib::Response& res, const ServerState& state, ServerRequest& sr,
                                   const std::function<bool()>& client_gone, int hold_ms) {
    const char* finish = sr.await_admission(hold_ms, client_gone);
    const EngineFinishError err = engine_finish_error_(state, sr.request.get(), finish);
    if (!err.status)
        return false;
    IMP_LOG_WARN("streaming request refused before its first byte (finish=%s): HTTP %d, as non-streaming",
                 finish, err.status);
    send_engine_finish_error_(res, err);
    return true;
}

void map_anthropic_effort_(ServerState& state, const json& anth_body, json& oai_body) {
    namespace anth = imp_server::anthropic;
    if (!oai_body.contains("reasoning_effort") || !oai_body["reasoning_effort"].is_string())
        return;
    std::vector<std::string> values;
    std::string disabled = "low";
    bool muse = false;
    if (std::unique_lock<std::timed_mutex> lock(state.mtx, kObservabilityLockTimeout); lock.owns_lock()) {
        values = state.chat_tpl.reasoning_effort_values();
        disabled = state.disabled_thinking_effort;
        muse = state.have_template && state.chat_tpl.family() == imp::ChatTemplateFamily::MUSE;
    }
    // Muse without calls skips reasoning (handlers_chat_core.cpp); the conversation's effort stays.
    if (muse && anth::thinking_disabled(anth_body) &&
        (oai_body.value("tools", json::array()).empty() ||
         oai_body.value("tool_choice", json("auto")) == "none")) {
        oai_body["enable_thinking"] = false;
        const std::string effort = anth::requested_effort(anth_body);
        if (effort.empty())
            oai_body.erase("reasoning_effort");
        else
            oai_body["reasoning_effort"] = anth::nearest_reasoning_effort(effort, values);
        return;
    }
    oai_body["reasoning_effort"] =
        anth::thinking_disabled(anth_body)
            ? disabled
            : anth::nearest_reasoning_effort(oai_body["reasoning_effort"].get<std::string>(), values);
}

void handle_count_tokens(const httplib::Request& req, httplib::Response& res, ServerState& state) {
    namespace anth = imp_server::anthropic;

    const std::string request_id = make_request_id(state);
    res.set_header("request-id", request_id);
    auto refuse = [&](const std::string& message) {
        send_anthropic_error(res, 400, "invalid_request_error", message, request_id);
    };

    // #1607: bound the nesting before any recursive parser sees it.
    if (reject_body_too_deep(req, res))
        return;

    json anth_body;
    try {
        anth_body = json::parse(req.body);
        drop_null_fields(anth_body);
    } catch (const std::exception& e) {
        refuse(std::string("Invalid JSON: ") + e.what());
        return;
    }
    if (!anth_body.is_object()) {
        refuse("Request body must be a JSON object");
        return;
    }

    json oai_body;
    try {
        oai_body = anth::anthropic_to_openai_body(anth_body);
    } catch (const RouteUnsupported& e) {
        send_anthropic_error(res, 400, "invalid_request_error", e.what(), request_id, e.field,
                             "unsupported_feature");
        return;
    } catch (const std::exception& e) {
        const std::string field = wrong_field_type_message(req.body);
        refuse(field.empty() ? std::string("Failed to transform Anthropic body: ") + e.what() : field);
        return;
    }
    map_anthropic_effort_(state, anth_body, oai_body);

    // Reuse the chat parsing + tokenize chain via a shim request; the inner
    // handlers write OpenAI-shaped errors into shim_res, re-wrapped below.
    httplib::Request shim_req = req;
    shim_req.body = dump_safe(oai_body);
    shim_req.headers.erase("Content-Length");
    shim_req.headers.erase("content-length");

    ChatRequestContext ctx;
    httplib::Response shim_res;
    const bool ok = [&] {
        const ShimScope shim;  // suppress the inner request log
        return parse_chat_request_params(shim_req, shim_res, state, ctx) &&
               snapshot_state_and_tokenize_(shim_res, state, ctx);
    }();

    if (!ok) {
        // Tokenization itself may have succeeded with only a post-tokenize
        // limit check failing (context window / --max-input-tokens). Counting
        // is exactly what such callers need — report the count anyway.
        if (ctx.snap.n_prompt_tokens > 0) {
            res.status = 200;
            res.set_content(dump_safe(json{{"input_tokens", ctx.snap.n_prompt_tokens}}),
                            "application/json");
            return;
        }
        forward_as_anthropic_error(shim_res, res, request_id);
        return;
    }

    res.status = 200;
    res.set_content(dump_safe(json{{"input_tokens", ctx.snap.n_prompt_tokens}}), "application/json");
}
