// OpenAI chat-completions non-streaming response builder (nonstream_chat_response_): the n-loop
// over independent generations, stop/reasoning/tool-call extraction, usage and the JSON body.
// Split from handlers_chat_core.cpp (800-LOC hard gate), mirrors handlers_chat_stream.cpp.

#include "handlers.h"
#include "handlers_internal.h"
#include "muse_reply.h"
#include "output_markers.h"
#include "request_timing_log.h"
#include "stream_pipeline.h"
#include "tool_call.h"
#include "tool_stream_filter.h"  // parse_tool_calls_at_finish
#include "utils.h"
#include "core/logging.h"

#include "runtime/request.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

// A reply that ended in an engine error counts and logs like a streamed one. A shim request is logged here
// too (its outer handler only forwards the error), with the translated body.
void account_failed_(ServerState& state, ChatRequestContext& ctx, const ServerRequest& sr,
                     const std::string& comp_id, const char* finish, const EngineFinishError& err,
                     int n_output_tokens, double ttft_ms) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() -
                                                                ctx.t_start)
                          .count();
    const int cached = sr.request ? std::max(0, sr.request->cached_tokens) : 0;
    state.metrics.record_completion(ctx.log_endpoint, ms, ttft_ms, ctx.snap.n_prompt_tokens, n_output_tokens,
                                    cached);
    ctx.trace.model = ctx.snap.model_name;
    ctx.trace.stream = false;
    ctx.trace.queue_ms = sr.queue_ms.load(std::memory_order_relaxed);
    ctx.trace.cached_tokens = cached;
    if (sr.request)
        ctx.trace.set_spec(sr.request->spec_drafted, sr.request->spec_accepted, sr.request->spec_verifies);
    log_request_jsonl(state, /*skip=*/false, ctx.t_log_start, comp_id, ctx.log_endpoint, ctx.log_client_ip,
                      ctx.log_raw_body, ms, ctx.snap.n_prompt_tokens, n_output_tokens, finish, err.envelope,
                      ctx.log_client_request_id, &ctx.trace);
}

}  // namespace

// Runs n_completions independent generations sequentially via the batching engine, then sends
// one JSON response with the combined choices array.
void nonstream_chat_response_(httplib::Response& res, ServerState& state, ChatRequestContext& ctx,
                              std::shared_ptr<imp::Request>& imp_req,
                              std::shared_ptr<ServerRequest>& server_req,
                              const std::vector<int32_t>& saved_tokens, const std::string& comp_id,
                              int64_t created) {
    // Non-streaming: decode all tokens, return complete response
    // For n > 1, run multiple independent generations sequentially
    json choices = json::array();
    int total_output_tokens = 0;
    int total_reasoning_tokens = 0;
    double ttft_ms = -1.0;  // first token of the FIRST completion (#1578)
    g_shim_stop_sequence.clear();

    for (int ci = 0; ci < ctx.params.n_completions; ci++) {
        // For subsequent completions, create a new request and submit it
        if (ci > 0) {
            imp_req = build_imp_request_(ctx, saved_tokens, ci, /*stream=*/false);
            server_req = std::make_shared<ServerRequest>();
            server_req->request = imp_req;
            server_req->public_ids = {ctx.req_id, ctx.log_client_request_id};
            if (!submit_for_lease(state, ctx.snap.lease, server_req))
                break;
        }

        auto active_req = server_req->request;
        const ServerRequestLeave leave(*server_req);
        std::vector<int32_t> output_ids;
        std::vector<size_t> output_pos;  // of output_ids, for their logprobs
        int n_eos_counted = 0;  // EOS / stop tokens counted under ignore_eos
        const char* finish = nullptr;
        std::string output_text;  // accumulated output for stop matching
        // The prompt ends on the thinking opener when thinking is on (settle_thinking_from_prompt_).
        const bool starts_thinking = ctx.snap.enable_thinking && !ctx.params.continue_final;
        OutputMarkerState marker_state;
        if (starts_thinking)
            open_thinking(marker_state, ctx.snap.output_aliases);
        std::string matched_stop;  // which stop sequence ended it, for the Anthropic shim (#1550)
        // Stop sequences match the answer only, as on the streaming path (same splitter): matched on raw
        // output they ended Qwen3.8 inside its reasoning with empty content. Cut after extraction below.
        const bool stops_skip_reasoning = stops_skip_reasoning_(ctx, state);
        auto stop_split = make_think_splitter_(ctx, /*use_reasoning=*/stops_skip_reasoning);
        std::string stop_content;  // answer text seen so far, when stops_skip_reasoning
        imp::server::AnswerOutsideCalls answer(ctx.params.has_tools, ctx.snap.tpl_family);
        auto channels = make_channel_splitter_(ctx, state);
        imp::server::ChannelSplitter::Result channel_text;  // Gemma-4 reply, split per token
        std::optional<imp::server::MuseReply> muse;  // the streaming path's demux, fed per token
        if (ctx.snap.tpl_family == imp::ChatTemplateFamily::MUSE)
            muse.emplace(*ctx.snap.tok, saved_tokens, ctx.params.has_tools);

        auto ns_request_start = std::chrono::steady_clock::now();
        auto t_prev_token = std::chrono::high_resolution_clock::now();  // last delivered token (ITL)
        for (;;) {
            // Request timeout, or the client hung up (no sink here to fail a write on).
            finish = nonstream_should_stop_(state, *server_req, ns_request_start, ctx.client_gone);
            if (finish)
                break;

            // Read next token from the batching engine
            TokenEvent evt{};
            if (!server_req->pop_token(evt)) {
                continue;  // timeout — loop back to check request timeout
            }

            if (evt.token_id < 0) {
                finish = evt.finish_reason ? evt.finish_reason : "stop";
                break;
            }

            int32_t token = evt.token_id;

            // Drops structural stop tokens that slip through: the engine's think-block implicit-close passes
            // one EOS-like token to recover from empty thinking, which must never reach user-visible content.
            const bool is_structural_stop = structural_stop_(ctx, token);
            // ignore_eos (vLLM semantics): EOS and stop tokens count as
            // output tokens and carry no text; only max_tokens ends the
            // request.
            if (ctx.params.ignore_eos && is_structural_stop && !think_opener_kept_(state, ctx, token)) {
                n_eos_counted++;
                if (evt.is_last) {
                    finish = evt.finish_reason ? evt.finish_reason : "length";
                    break;
                }
                continue;
            }
            if (!evt.is_last && is_structural_stop && !think_opener_kept_(state, ctx, token))
                continue;

            // Check stop conditions
            if (evt.is_last) {
                if (ctx.snap.tok->is_eos(token)) {
                    finish = evt.finish_reason ? evt.finish_reason : "stop";
                    break;
                }
                bool is_stop = false;
                if (ctx.snap.have_template) {
                    for (int32_t stop_id : ctx.snap.stop_token_ids) {
                        if (token == stop_id) {
                            is_stop = true;
                            break;
                        }
                    }
                }
                if (is_stop) {
                    finish = evt.finish_reason ? evt.finish_reason : "stop";
                    break;
                }
                finish = evt.finish_reason ? evt.finish_reason : "length";
            }

            // TTFT was recorded on the streaming path only, while this one
            // still incremented requests_total - so the histogram described
            // half the traffic and said nothing about which half (#1578).
            const auto t_tok = std::chrono::high_resolution_clock::now();
            if (output_ids.empty() && ttft_ms < 0.0) {
                ttft_ms = std::chrono::duration<double, std::milli>(t_tok - ctx.t_start).count();
                // Same point as the streaming path: by the first token the
                // worker has admitted the request, so queue_ms is final
                // (#1580).
                const double q = server_req->queue_ms.load(std::memory_order_relaxed);
                if (q >= 0.0)
                    state.metrics.record_queue_wait(ctx.log_endpoint, q / 1000.0);
            } else if (!output_ids.empty()) {
                // ITL was observed on the streaming path only (#1577); this loop adds it for non-streaming
                // too.
                // Per completion: the first token of a second (n>1) completion is not a gap.
                state.metrics.record_inter_token(ctx.log_endpoint,
                                                 std::chrono::duration<double>(t_tok - t_prev_token).count());
            }
            t_prev_token = t_tok;
            output_ids.push_back(token);
            output_pos.push_back(evt.pos);
            if (muse)
                muse->feed(token, ctx.snap.tok->decode_token(token));
            if (channels.splits()) {
                auto ch = channels.feed(ctx.snap.tok->decode_token(token), token);
                channel_text.content += ch.content;
                channel_text.reasoning += ch.reasoning;
            }

            // Check text-level stop sequences
            if (!ctx.params.stop_sequences.empty()) {
                const std::string piece = decode_chat_piece(*ctx.snap.tok, ctx.snap.output_aliases, token,
                                                            &marker_state);
                output_text += piece;
                if (muse)
                    stop_content = muse->content;
                else if (channels.splits())
                    stop_content = channel_text.content;
                else if (stops_skip_reasoning && ctx.snap.tpl_family == imp::ChatTemplateFamily::HARMONY)
                    stop_content = split_harmony_channels(output_text, ctx.snap.suppress_thinking).content;
                else if (stops_skip_reasoning)
                    stop_content += stop_split.feed(piece, token).content;
                // Earliest occurrence and which entry matched (#1550), the streaming path's matcher.
                const auto hd = imp::stream::holdback_decision(answer.outside_calls(stops_skip_reasoning
                                                                                        ? stop_content
                                                                                        : output_text),
                                                               0, ctx.params.stop_sequences);
                if (hd.complete_match) {
                    matched_stop = ctx.params.stop_sequences[static_cast<size_t>(hd.matched_index)];
                    if (!stops_skip_reasoning)
                        answer.cut_at(output_text, matched_stop);
                    finish = "stop";
                    server_req->end_answered();
                    break;
                }
            }

            // Break after processing the last non-EOS token
            if (finish)
                break;
        }

        // SCAN never decided (a short reply with tools): its text is the answer and met no stop check yet.
        if (stops_skip_reasoning && matched_stop.empty() && !muse && !channels.splits() &&
            ctx.snap.tpl_family != imp::ChatTemplateFamily::HARMONY) {
            const auto hd = imp::stream::holdback_decision(answer.outside_calls(stop_content +
                                                                                stop_split.finish().content),
                                                           0, ctx.params.stop_sequences);
            if (hd.complete_match) {
                matched_stop = ctx.params.stop_sequences[static_cast<size_t>(hd.matched_index)];
                finish = "stop";
            }
        }
        g_shim_stop_sequence = ctx.params.implicit_stops ? std::string() : matched_stop;

        if (!finish)
            finish = "length";

        // Admission refusal (invariant I6) = 503, failed step = 500: a 200 with an empty completion read
        // as "the model chose to say nothing". Same envelope as the streamed refusal (engine_finish_error_).
        if (const EngineFinishError err = engine_finish_error_(state, active_req.get(), finish); err.status) {
            send_engine_finish_error_(res, err);
            account_failed_(state, ctx, *server_req, comp_id, finish, err,
                            total_output_tokens + static_cast<int>(output_ids.size()) + n_eos_counted,
                            ttft_ms);
            return;
        }

        int n_output_tokens = static_cast<int>(output_ids.size()) + n_eos_counted;
        total_output_tokens += n_output_tokens;
        std::string content = !ctx.params.stop_sequences.empty()
                                  ? output_text
                                  : decode_chat_output(*ctx.snap.tok, ctx.snap.output_aliases, output_ids,
                                                       starts_thinking);
        // max_tokens can stop mid-codepoint; the streaming path holds those
        // bytes back, so this one must drop them or the two transports return
        // different text for the same request (#1310).
        drop_incomplete_utf8_tail(content);

        // Extracts reasoning_content (DeepSeek marker format) or strips think blocks. enable_thinking
        // also covers text-level thinkers (Nemotron): is_think_model is false but output is reasoning
        // until the literal "</think>".
        std::string reasoning_content;
        // harmony_raw: kept because gpt-oss's tool call IS a Harmony channel and the split below consumes
        // channels. The tool-call parser runs later on `content`, where the markup is already gone
        // (#1716 survived a green unit test of the parser alone).
        std::string harmony_raw;
        if (ctx.snap.tpl_family == imp::ChatTemplateFamily::HARMONY) {
            harmony_raw = content;
            // gpt-oss Harmony: splits <|channel|>analysis|final<|message|>... into reasoning_content
            // (analysis) and content (final); without this the raw markup leaks verbatim (#760).
            auto segs = split_harmony_channels(content, /*starts_in_final=*/ctx.snap.suppress_thinking);
            content = std::move(segs.content);
            if (state.default_args.reasoning_format != "none" && !ctx.snap.hide_reasoning)
                reasoning_content = std::move(segs.reasoning);
        } else if (muse) {
            muse->finish(finish);
            content = std::move(muse->content);
            if (state.default_args.reasoning_format != "none" && !ctx.snap.hide_reasoning)
                reasoning_content = std::move(muse->reasoning);
        } else if ((ctx.snap.is_think_model || ctx.snap.enable_thinking) &&
                   state.default_args.reasoning_format == "deepseek") {
            // If generation started inside an injected <think> prefix and never reached </think> (budget
            // exhausted, or stopped mid-think), the WHOLE text is reasoning - extract_reasoning() cannot
            // tell that from text alone (streaming path handles it via its state machine).
            if (ctx.snap.enable_thinking && !content.contains("</think>") && !content.contains("<think>")) {
                reasoning_content = std::move(content);
                content.clear();
            } else {
                auto [reasoning, cleaned] = extract_reasoning(content);
                reasoning_content = reasoning;
                content = cleaned;
            }
        } else if (ctx.snap.is_think_model && state.default_args.reasoning_format != "none") {
            strip_think_block(content);
        }
        if (channels.splits()) {
            content = std::move(channel_text.content);
            reasoning_content = std::move(channel_text.reasoning);
            for (std::string* s : {&content, &reasoning_content}) {
                drop_incomplete_utf8_tail(*s);
                s->resize(s->find_last_not_of("\n\r\t ") + 1);
            }
        } else if (channels.active()) {
            strip_channel_headers(content);
        }
        if (stops_skip_reasoning && !matched_stop.empty())
            answer.cut_at(content, matched_stop);

        // completion_tokens_details.reasoning_tokens: streaming has reported this since #1593; without
        // it here the same request answered different numbers depending on transport, and non-stream
        // /v1/responses always said 0. Counting rule lives in utils.h.
        total_reasoning_tokens +=
            muse ? muse->filter.reasoning_tokens()
            : channels.splits()
                ? channels.reasoning_tokens()
                : nonstream_reasoning_tokens(output_ids, ctx.snap.think_start_id, ctx.snap.think_end_id,
                                             active_req && active_req->started_in_think,
                                             reasoning_content.size(), [&ctx](int32_t id) {
                                                 return ctx.snap.tok ? ctx.snap.tok->decode_token(id).size()
                                                                     : 0u;
                                             });

        // Build logprobs object if requested
        // Chat shape here; /v1/completions builds the other one (#1589). Both
        // come out of utils.cpp now, so the two cannot drift apart again.
        json logprobs_obj = nullptr;
        if (ctx.params.req_logprobs && active_req) {
            const DeliveredExtras ex = server_req->delivered_extras(output_pos);
            logprobs_obj = chat_logprobs_json(ex.lps, output_ids.size(),
                                              ctx.params.logit_lens > 0 ? &ex.lens : nullptr,
                                              ctx.params.sae_features > 0 ? &ex.sae : nullptr);
        }

        // Tool-call parsing runs even on finish=length: a complete tool_call then budget exhaustion, or a
        // call cut by max_tokens (closed parameters, finish stays "length", as on the stream).
        std::vector<ParsedToolCall> tool_calls;
        std::string tool_validation_error;
        if (ctx.params.has_tools) {
            auto [pre_content, parsed_calls,
                  call_finish] = muse ? muse->take_calls(content, finish, state.next_tool_call_id)
                                      : imp::server::parse_tool_calls_at_finish(
                                            ctx.snap.tpl_family, harmony_raw.empty() ? content : harmony_raw,
                                            finish, !harmony_raw.empty(), state.next_tool_call_id,
                                            tool_names_from_request(ctx.params.tools));
            if (!parsed_calls.empty()) {
                tool_calls = std::move(parsed_calls);
                // OpenAI parallel_tool_calls=false: emit at most one call.
                if (!ctx.params.parallel_tool_calls && tool_calls.size() > 1)
                    tool_calls.resize(1);
                content = pre_content;
                finish = call_finish;
                // Validate parsed arguments against each tool's input schema.
                // A failure means the model hallucinated/garbled the call —
                // surface it rather than silently shipping bad arguments.
                for (auto& tc : tool_calls) {
                    validate_tool_call(tc, ctx.params.tools);
                    if (const std::string fault = tool_call_fault(tc, ctx.params.tools, state.tool_fault_raw);
                        !fault.empty())
                        IMP_LOG_INFO("[%s] tool-call arg validation failed: %s", ctx.req_id.c_str(),
                                     fault.c_str());
                    if (!tc.valid) {
                        if (!tool_validation_error.empty())
                            tool_validation_error += "; ";
                        tool_validation_error += tc.name + ": " + tc.error;
                    }
                }
            }
        }

        json msg = {{"role", "assistant"}};
        if (!tool_calls.empty()) {
            // content is null when only tool calls (no preceding text)
            msg["content"] = content.empty() ? json(nullptr) : json(content);
            json tc_array = json::array();
            for (const auto& tc : tool_calls) {
                json tc_json = {{"id", tc.id},
                                {"type", "function"},
                                {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}};
                if (!tc.valid)
                    tc_json["invalid_arguments"] = tc.error;
                tc_array.push_back(std::move(tc_json));
            }
            msg["tool_calls"] = tc_array;
        } else {
            msg["content"] = content;
        }
        if (!reasoning_content.empty()) {
            msg["reasoning_content"] = reasoning_content;
        }
        // Detection + WARN live beside the predicate in utils.cpp.
        const bool budget_exhausted = report_answer_lost_to_reasoning(!tool_calls.empty(), content,
                                                                      reasoning_content, finish);
        if (budget_exhausted)
            state.metrics.requests_reasoning_exhausted++;
        if (!tool_validation_error.empty()) {
            msg["tool_call_validation_error"] = tool_validation_error;
        }

        json choice = {{"index", ci}, {"message", msg}, {"finish_reason", openai_finish_reason(finish)}};
        // finish_reason stays "stop"/"length" for SDK compatibility (an unknown enum value breaks strict
        // SDKs); the imp-namespaced detail beside it is the machine-readable half a caller can act on.
        // Decision and write both live in utils.h, reachable from a CPU test.
        attach_reasoning_finish_detail(choice, !tool_calls.empty(), content.empty(),
                                       !reasoning_content.empty());
        if (!logprobs_obj.is_null()) {
            choice["logprobs"] = logprobs_obj;
        }

        choices.push_back(choice);

        // Log each completion
        IMP_LOG_INFO("[%s] completion %d/%d: %d tokens", comp_id.c_str(), ci + 1, ctx.params.n_completions,
                     n_output_tokens);
    }

    // Log aggregate request
    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - ctx.t_start).count();
    const double queue_ms = server_req ? server_req->queue_ms.load(std::memory_order_relaxed) : -1.0;
    IMP_LOG_INFO("[%s] %d prompt + %d completion tokens (%d choices), %.1f ms (%s)", comp_id.c_str(),
                 ctx.snap.n_prompt_tokens, total_output_tokens, ctx.params.n_completions, ms,
                 imp_server::request_timing_fields(
                     ttft_ms, queue_ms, imp_req && imp_req->cached_tokens > 0 ? imp_req->cached_tokens : 0,
                     ctx.log_client_request_id)
                     .c_str());
    state.metrics.record_completion(ctx.log_endpoint, ms, ttft_ms, ctx.snap.n_prompt_tokens,
                                    total_output_tokens);

    json usage = {{"prompt_tokens", ctx.snap.n_prompt_tokens},
                  {"completion_tokens", total_output_tokens},
                  {"total_tokens", ctx.snap.n_prompt_tokens + total_output_tokens}};
    // Prefix-cache reporting (OpenAI prompt_tokens_details; the Anthropic
    // converter maps these to cache_read/cache_creation_input_tokens).
    // Also carries `evicted_tokens` when StreamingLLM dropped context mid-run.
    if (json details = prompt_tokens_details_(imp_req, ctx.snap.n_prompt_tokens); !details.is_null())
        usage["prompt_tokens_details"] = std::move(details);
    if (imp_req && (imp_req->cached_tokens > 0 || imp_req->pin_kv_prefix))
        state.metrics.tokens_cached_total += imp_req->cached_tokens;
    // Predicted Outputs accounting (only when the request carried a
    // prediction): accepted/rejected draft tokens whose draft came from the
    // prediction region of the n-gram corpus.
    if (total_reasoning_tokens > 0)
        usage["completion_tokens_details"]["reasoning_tokens"] = total_reasoning_tokens;
    if (imp_req && !imp_req->prediction_tokens.empty()) {
        // Element assignment, not whole-object: reasoning_tokens is already in
        // there and a replacing assignment would drop it.
        usage["completion_tokens_details"]["accepted_prediction_tokens"] = imp_req->pred_accepted;
        usage["completion_tokens_details"]["rejected_prediction_tokens"] = imp_req->pred_rejected;
    }
    add_spec_usage_(usage, imp_req);

    json response = {{"id", comp_id},
                     {"object", "chat.completion"},
                     {"created", created},
                     {"model", ctx.snap.model_name},
                     {"system_fingerprint", system_fingerprint(ctx.snap.model_name)},
                     {"choices", choices},
                     {"usage", usage}};

    // Pull the final finish_reason from choice 0 for log correlation;
    // multi-completion requests still record only the aggregate.
    const char* nonstream_finish = nullptr;
    if (!choices.empty() && choices[0].contains("finish_reason") && choices[0]["finish_reason"].is_string()) {
        nonstream_finish = choices[0]["finish_reason"].get_ref<const std::string&>().c_str();
    }
    ctx.trace.model = ctx.snap.model_name;
    ctx.trace.stream = false;
    // The request objects are the parameters (the last completion's for
    // n > 1), not context fields: nothing ever assigned those.
    if (server_req)
        ctx.trace.queue_ms = server_req->queue_ms.load(std::memory_order_relaxed);
    if (imp_req && imp_req->cached_tokens > 0)
        ctx.trace.cached_tokens = imp_req->cached_tokens;
    if (imp_req)
        ctx.trace.set_spec(imp_req->spec_drafted, imp_req->spec_accepted, imp_req->spec_verifies);
    log_request_jsonl(state, ctx.log_skip, ctx.t_log_start, comp_id, ctx.log_endpoint, ctx.log_client_ip,
                      ctx.log_raw_body, ms, ctx.snap.n_prompt_tokens, total_output_tokens, nonstream_finish,
                      response, ctx.log_client_request_id, &ctx.trace);

    res.set_content(dump_safe(response), "application/json");
}
