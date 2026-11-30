// AUTO-SPLIT from handlers.cpp. Shared chat-completion machinery: request-log, snapshot+tokenize,
// non-streaming response builder. Body parsing split into handlers_chat_params.cpp
// (800-LOC hard gate). Used by OpenAI chat and Anthropic messages endpoints.

#include "runtime/engine.h"
#include "handlers.h"
#include "handlers_internal.h"
#include "vision_parts.h"
#include "vision_inline.h"

#include <algorithm>
#include <tuple>
#include "model/image_placeholders.h"
#include "utils.h"
#include "tool_call.h"
#include "tool_call_dialect.h"
#include "tool_stream_filter.h"  // parse_tool_calls_at_finish
#include "anthropic.h"
#include "stream_pipeline.h"
#include "reasoning_split.h"

#include "api/imp_internal.h"
#include "vision/image_processor.h"
#include "runtime/request.h"
#include "runtime/cfg_guidance.h"
#include "memory/kv_cache.h"
#include "model/hf_hub.h"
#include "runtime/config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <vector>

#include <cuda_runtime.h>

// Set true on the calling thread when handle_messages is delegating to
// handle_chat_completions via a shim — suppresses inner request-log entries
// so the Anthropic call only logs once at the outer handler.
thread_local bool g_in_anthropic_shim = false;

// g_shim_stop_sequence: the stop sequence that ended the last non-stream generation on this
// thread. OpenAI's finish_reason "stop" doesn't distinguish natural end from a stop-sequence
// match; Anthropic does (#1550), so this travels beside the JSON body.
thread_local std::string g_shim_stop_sequence;

// Writes one JSONL request-log line: timing, endpoint, raw client body, token counts, finish
// reason, and (non-streaming only) the response body.
void log_request_jsonl(ServerState& state, bool skip, const std::chrono::system_clock::time_point& t_start,
                       const std::string& req_id, const std::string& endpoint, const std::string& client_ip,
                       const std::string& raw_body, double latency_ms, int prompt_tokens,
                                              int completion_tokens, const char* finish_reason, const json& response_body,
                       const std::string& client_request_id, const RequestSpan* trace) {
    if (skip)
        return;
    // The span first: it does not depend on the JSONL being on.
    std::string trace_id, span_id;
    if (state.tracer.enabled()) {
        RequestSpan sp = trace ? *trace : RequestSpan{};
        sp.endpoint = endpoint;
        sp.req_id = req_id;
        sp.client_request_id = client_request_id;
        sp.t_start = t_start;
        sp.latency_ms = latency_ms;
        sp.prompt_tokens = prompt_tokens;
        sp.completion_tokens = completion_tokens;
        sp.finish_reason = finish_reason ? finish_reason : "";
        std::tie(trace_id, span_id) = state.tracer.record(sp);
    }
    if (!state.request_logger.enabled)
        return;
    json record;
    if (!trace_id.empty()) {
        record["trace_id"] = trace_id;
        record["span_id"] = span_id;
    }
    record["ts_ms"] =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_start.time_since_epoch()).count();
    record["req_id"] = req_id;
    if (!client_request_id.empty())
        record["client_request_id"] = client_request_id;
    record["endpoint"] = endpoint;
    record["client_ip"] = client_ip;
    record["latency_ms"] = latency_ms;
    record["prompt_tokens"] = prompt_tokens;
    record["completion_tokens"] = completion_tokens;
    record["finish_reason"] = finish_reason ? finish_reason : "";
    try {
        record["request"] = json::parse(raw_body);
    } catch (...) {
        record["request"] = raw_body;
    }
    record["response"] = response_body;
    state.request_logger.log(record);
}

// The dialect's native call token is in the vocab (Gemma-4 <|tool_call>; gemma-3 shares the GEMMA family
// without it).
static bool native_tool_token_(const ChatRequestContext& ctx) {
    const char* native = tool_call_dialect(ctx.snap.tpl_family).native_token;
    return native != nullptr && ctx.snap.tok && ctx.snap.tok->find_token(native) >= 0;
}

// Enforced tool calling (#1002): derives the FSM constraint from the POST-snapshot template
// (family+dialect), run after ensure_model_loaded so an auto-loaded/switched model gets its own
// template's grammar rather than the parse-time guess.
static void collect_tool_enforcement_(ChatRequestContext& ctx) {
    if (!ctx.params.has_tools)
        return;
    const ToolCallDialect& dialect = tool_call_dialect(ctx.snap.tpl_family);
    // tool_choice=required / forced function on a JSON-envelope dialect (ChatML <tool_call>).
    // Empty result = prompt-hint fallback.
    ctx.params.tool_constraint_tools = collect_tool_constraint(ctx.snap.tpl_family, ctx.params.tools,
                                                               ctx.params.tool_choice);
    if (!ctx.params.tool_constraint_tools.empty()) {
        ctx.params.tool_envelope_open = dialect.json_envelope_open;
        ctx.params.tool_envelope_close = dialect.json_envelope_close;
    } else {
        // No forced/required constraint — try strict optional (OpenAI
        // strict:true with a model-chosen call): the envelope is not forced,
        // the body FSM engages only if the model opens a tool call (#1002).
        ctx.params.tool_constraint_tools = collect_strict_tool_constraint(ctx.snap.tpl_family,
                                                                          ctx.params.tools,
                                                                          ctx.params.tool_choice);
        if (!ctx.params.tool_constraint_tools.empty()) {
            ctx.params.tool_constraint_optional = true;
            ctx.params.tool_envelope_open = dialect.json_envelope_open;
            ctx.params.tool_envelope_close = dialect.json_envelope_close;
        }
    }
    // Qwen-Coder/Qwen3.6 XML templates share the <tool_call> envelope but the BODY grammar is XML
    // (<function=NAME><parameter=KEY>, raw-text values): flag it so the engine builds the XML FSM,
    // not the JSON one, which masks newlines and mangles multi-line arguments.
    if (!ctx.params.tool_constraint_tools.empty() && dialect.xml_body && ctx.snap.have_template &&
        ctx.snap.chat_tpl.tool_xml_dialect())
        ctx.params.tool_constraint_xml = true;
    // Llama3 / Harmony forced function: the envelope names the function, the bare
    // parameter schema is constrained between its literals (#1002, #2279). Only when the ChatML
    // paths above found nothing (different family).
    if (ctx.params.tool_constraint_tools.empty()) {
        ForcedToolEnvelope env = collect_forced_bare_args_tool(ctx.snap.tpl_family, ctx.params.tools,
                                                               ctx.params.tool_choice,
                                                               native_tool_token_(ctx));
        if (!env.name.empty()) {
            ctx.params.tool_constraint_tools = {{env.name, env.params}};
            ctx.params.tool_constraint_bare_args = true;
            ctx.params.tool_envelope_open = std::move(env.open);
            ctx.params.tool_envelope_close = std::move(env.close);
        }
    }
}

// Text-form tool definitions onto the system turn of `msgs`. True: it had none and got one.
static bool append_tool_prompt_(const ChatRequestContext& ctx, std::vector<imp::ChatMessage>& msgs) {
    const std::string tool_prompt = build_tool_prompt(ctx.snap.tpl_family, ctx.params.tools,
                                                      ctx.params.tool_choice);
    if (tool_prompt.empty())
        return false;
    for (auto& m : msgs)
        if (m.role == "system") {
            m.content += tool_prompt;
            return false;
        }
    std::string sys = ctx.snap.chat_tpl.default_system_message();
    if (sys.empty())
        sys = "You are a helpful assistant.";
    msgs.insert(msgs.begin(), {"system", sys + tool_prompt});
    return true;
}

bool snapshot_state_and_tokenize_(httplib::Response& res, ServerState& state, ChatRequestContext& ctx) {
    // model_has_vision: whether the LOADED model can see images at all. Without this check, a
    // request carrying images for a model with no vision tower answered as if nothing had been
    // sent (#1198).
    bool model_has_vision = false;
    // Snapshot all state fields needed for request processing under lock.
    // This protects against concurrent model load/unload invalidating pointers.
    {
        std::lock_guard<std::timed_mutex> lock(state.mtx);
        if (!ensure_model_loaded(state, ctx.params.requested_model, res))
            return false;
        // The lease pins tok and the engine until the last copy of ctx.snap is gone (C-2).
        ctx.snap.lease = lease_model_locked(state, res);
        if (!ctx.snap.lease)
            return false;
        // Adapter name -> engine id under mtx: /admin/lora/{load,unload} edit the table (#2199).
        // -1 = named but not loaded, refused below.
        if (!ctx.params.lora_name.empty()) {
            auto it = state.loras.find(ctx.params.lora_name);
            ctx.snap.lora_id = it == state.loras.end() ? -1 : it->second.engine_id;
        }
        if (!ctx.params.cvec_name.empty()) {
            auto it = state.control_vectors.find(ctx.params.cvec_name);
            ctx.snap.cvec_id = it == state.control_vectors.end() ? -1 : it->second.engine_id;
        }
        ctx.snap.tok = state.tok;
        ctx.snap.chat_tpl = state.chat_tpl;
        ctx.snap.have_template = state.have_template;
        ctx.snap.model_name = state.model_name;
        ctx.snap.is_think_model = state.is_think_model;
        ctx.snap.think_start_id = state.think_start_id;
        ctx.snap.think_end_id = state.think_end_id;
        ctx.snap.output_aliases = state.output_aliases;
        ctx.params.apply_model_defaults(state.sampling_defaults);
        ctx.snap.channel_open_id = state.channel_open_id;
        ctx.snap.channel_close_id = state.channel_close_id;
        ctx.snap.channel_newline_id = state.channel_newline_id;
        ctx.snap.max_seq_len = state.max_seq_len;
        snapshot_mtp_state_(state, ctx.snap);
        ctx.snap.tpl_family = ctx.snap.have_template ? ctx.snap.chat_tpl.family()
                                                     : imp::ChatTemplateFamily::CHATML;
        if (ctx.snap.have_template)
            ctx.snap.stop_token_ids = ctx.snap.chat_tpl.stop_token_ids();
        // Provisionally add <think> as a stop token. Removed below if the
        // request enables thinking. Without this, think-trained models at high
        // temp can hallucinate phantom turns ("Human\n<think>...").
        if (state.think_start_id >= 0) {
            ctx.snap.stop_token_ids.push_back(state.think_start_id);
        }
        model_has_vision = state.ctx && state.ctx->engine->has_vision();
        ctx.snap.has_vision_request = (!ctx.params.images.empty() || !ctx.params.videos.empty()) &&
                                      model_has_vision;
    }
    if (!ctx.params.videos.empty() && !(state.ctx && state.ctx->engine->has_qwen_vision())) {
        send_json_error(
            res, 400, "invalid_request_error",
            "This model cannot take video parts: video input needs a Qwen3-VL or InternVL checkpoint.",
            nullptr, "vision_unavailable");
        return false;
    }

    // Refuse (not silently drop) images when the loaded model has no vision tower: a fluent
    // text-only answer about a picture the model never received is indistinguishable from a real
    // one. The load-time WARN never reaches the client.
    if (!ctx.params.images.empty() && !model_has_vision) {
        send_json_error(res, 400, "invalid_request_error",
                        "This model cannot see images — it is loaded without a vision tower, so the " +
                            std::to_string(ctx.params.images.size()) +
                            " image part(s) in this request would be ignored. Vision needs either a "
                            "Qwen3-VL checkpoint or a GGUF started with --mmproj; a multimodal "
                            "SafeTensors checkpoint of any other family loads text-only (the load log "
                            "says so). Send text only, or load a model that can see.",
                        nullptr, "vision_unavailable");
        return false;
    }
    // Audio (vision_parts.h): refuse, not drop, without a tower; log-mel on this thread so every
    // clip's placeholder count is known before the prompt renders.
    if (!prepare_audio_parts(res, state.ctx ? state.ctx->engine.get() : nullptr, ctx.params, ctx.snap))
        return false;
    if (const std::string err = logit_bias_vocab_error(ctx.params.logit_bias, ctx.snap.tok->vocab_size());
        !err.empty()) {
        send_json_error(res, 400, "invalid_request_error", err, "logit_bias");
        return false;
    }
    if (const ExtensionError e = extension_error(ctx); !e.message.empty()) {
        send_json_error(res, 400, "invalid_request_error", e.message, e.param, e.code);
        return false;
    }

    // Called after ensure_model_loaded (#1002): the request may have auto-loaded or switched the
    // model, so the grammar must derive from the template that actually renders this prompt, not
    // the parse-time family guess.
    collect_tool_enforcement_(ctx);

    // #1592: refuse (400) tool_choice "required"/named-function when the family's template has no
    // tool-call grammar, rather than degrade to a prose hint with 200. Measured 0/40 across
    // gemma-3/gemma-4/gpt-oss (no grammar) vs 10/10 on Qwen3-4B ChatML (has one); "auto" is untouched.
    // Gemma-4 "required" / named run as "auto" (B-143: its native call is sampleable since the ban-list fix).
    if (ctx.params.has_tools &&
        !tool_choice_is_enforceable(ctx.snap.tpl_family, ctx.params.tool_choice, native_tool_token_(ctx)) &&
        !tool_choice_runs_as_auto(ctx.snap.tpl_family, ctx.params.tool_choice, native_tool_token_(ctx))) {
        const char* fam = imp::chat_template_family_name(ctx.snap.tpl_family);
        const bool named = ctx.params.tool_choice.is_object();
        res.status = 400;
        json error = {
            {"error",
             {{"message", std::string("\"tool_choice\": ") + (named ? "a named function" : "\"required\"") +
                              " cannot be enforced on this model's chat template family (" + fam +
                              "). \"required\" is enforced on chatml; a named function on chatml, llama3, "
                              "harmony (gpt-oss); gemma with the <|tool_call> token (Gemma-4) runs both as "
                              "\"auto\" (vLLM's behavior). On every "
                              "other family it would degrade to a prompt hint and the model answers with "
                              "prose instead of calling the tool. Send \"tool_choice\": \"auto\", or load a "
                              "model whose template this server can constrain."},
              {"type", "invalid_request_error"},
              {"param", "tool_choice"},
              {"code", "tool_choice_unenforceable"}}}};
        res.set_content(dump_safe(error), "application/json");
        return false;
    }

    // Channel models (Gemma-4) degenerate more easily on casual prompts under default sampling;
    // tighten the default when the caller doesn't specify a sampler param. Other models keep the
    // arch preset (apply_model_defaults above).
    if (ctx.snap.channel_open_id >= 0) {
        if (!ctx.params.top_p_explicit)
            ctx.params.top_p = 0.9f;
        if (!ctx.params.top_k_explicit)
            ctx.params.top_k = 20;
        if (!ctx.params.rep_pen_explicit)
            ctx.params.repetition_penalty = 1.05f;
    }

    // Build tool definitions for Jinja2-native tool calling
    if (ctx.params.has_tools && ctx.snap.have_template && ctx.snap.chat_tpl.supports_tools()) {
        for (const auto& t : ctx.params.tools) {
            if (t.contains("function") && t["function"].is_object()) {
                imp::ToolFunction tf;
                tf.name = t["function"].value("name", "");
                tf.description = t["function"].value("description", "");
                if (t["function"].contains("parameters")) {
                    tf.parameters_json = dump_safe(t["function"]["parameters"]);
                }
                ctx.snap.tool_defs.push_back(std::move(tf));
            }
        }
    }
    // tools_via_jinja tracks whether we'll attempt the Jinja2 tools path
    ctx.snap.tools_via_jinja = !ctx.snap.tool_defs.empty();

    // Vision (per-request, F-A5): CPU-preprocess into ctx.snap.vision_images, no engine pause and no
    // global image state. Batch worker encodes+binds per-request on admission so vision batches like text.
    if (ctx.snap.has_vision_request) {
        auto fail = [&](const std::string& why) {
            res.status = 400;
            json error = {{"error", {{"message", why}, {"type", "invalid_request_error"}}}};
            res.set_content(dump_safe(error), "application/json");
            return false;
        };
        // An image_url that could not be read is fatal, not skipped: dropping
        // one would slide every later picture onto the wrong placeholder.
        if (!ctx.params.image_error.empty())
            return fail(ctx.params.image_error);
        // The raw-text render places no image token: every picture was encoded, then ignored.
        if (!ctx.snap.have_template)
            return fail(
                "image and video parts need a chat template: this server renders raw text "
                "(--chat-template none, or a model without one), which has no place for a picture");
        // Salts the prefix cache so a hit needs the same pictures and frames, not just the same
        // token ids (every image token shares one id). Folded in content order.
        ctx.snap.vision_content_hash = vision_parts_hash(ctx.params, state.ctx->engine.get(),
                                                         &ctx.snap.vision_part_hashes);
        if (state.ctx->engine->has_qwen_vision()) {
            // Dynamic resolution: patchify now (CPU only) so each placeholder expands to its own
            // picture's (or frame pair's) token count before the prompt is tokenized.
            if (const std::string err = qwen_preprocess_vision_parts(*state.ctx->engine, ctx.params,
                                                                     ctx.snap);
                !err.empty())
                return fail(err);
        } else if (const std::string err = mmproj_preprocess_images(*state.ctx->engine, ctx.params, ctx.snap);
                   !err.empty()) {
            return fail(err);
        }
    }

    // Thinking defaults ON for think-trained models in plain chat (avoids reasoning leaking into
    // content); OFF for json_mode/tool-calls. Explicit enable_thinking always wins. Flips OFF only
    // when the Jinja template itself never mentions thinking (guards e.g. Qwen3-Instruct-2507).
    const bool template_think_evidence = !ctx.snap.have_template || !ctx.snap.chat_tpl.has_jinja() ||
                                         ctx.snap.chat_tpl.mentions_thinking();
    // #1431: any structured-output constraint (regex/grammar/json_schema) covers the WHOLE reply, so
    // thinking must be disabled - the constrainer would hold the mask open through reasoning. On a
    // model whose </think> is multi-token BPE the block never closed in text (0/8 wrong vs 10/10 fixed).
    const bool thinking_default =
        ctx.snap.is_think_model && template_think_evidence &&
        !imp::server::structured_output_excludes_thinking(
            ctx.params.json_mode, ctx.params.has_tools, !ctx.params.json_schema_str.empty(),
            !ctx.params.regex_pattern.empty(), !ctx.params.grammar.empty());
    // vLLM: reasoning_effort "none" stamps enable_thinking=false when the request sets neither; not an
    // explicit off below, so what the model reasons anyway still comes back (Anthropic disabled).
    const bool effort_none = ctx.params.reasoning_effort == "none";
    const bool want_thinking = ctx.params.enable_thinking_set ? ctx.params.enable_thinking_requested
                                                              : thinking_default && !effort_none;
    // think_budget<=0 disables thinking entirely (folded into enable_thinking): budget=0 used to
    // leave thinking ON without arming the force-close, so the model reasoned to max_tokens with
    // empty content (#752).
    const bool budget_disables_thinking = ctx.params.think_budget <= 0.0f;
    ctx.snap.enable_thinking = ctx.snap.is_think_model && ctx.snap.think_start_id >= 0 && want_thinking &&
                               !budget_disables_thinking;
    // Suppressing thinking means stamping enable_thinking=false into the Jinja context: an unstamped
    // template falls back to its own default, and e.g. Qwen3.8 defaults to an OPEN <think> block,
    // which the reconcile step below would then read as reasoning that never closes.
    ctx.snap.suppress_thinking = imp::server::should_stamp_thinking_off(
        ctx.snap.is_think_model, ctx.snap.enable_thinking, budget_disables_thinking, want_thinking);
    // Text-level thinkers (Nemotron: <think> is a plain token, is_think_model false) reason by template
    // default and the #1431 constraint then engaged mid-reasoning: Nemotron-3-Nano at temp 0.7 returned
    // no JSON in 5/10 json_object and 8/10 json_schema replies. Their template gets thinking off too.
    if (!ctx.snap.is_think_model && ctx.snap.have_template && ctx.snap.chat_tpl.mentions_thinking() &&
        !(ctx.params.enable_thinking_set && ctx.params.enable_thinking_requested) &&
        (ctx.params.json_mode || !ctx.params.json_schema_str.empty() || !ctx.params.regex_pattern.empty() ||
         !ctx.params.grammar.empty()))
        ctx.snap.suppress_thinking = true;
    // Harmony: suppress_thinking makes the template end on <|channel|>final<|message|>, only for a
    // whole-reply constraint. gpt-oss cannot skip analysis: prefilled final, it wrote its reasoning
    // into content (3/18 replies vs 0/18 at effort low). Thinking off = effort low, reasoning dropped.
    if (ctx.snap.tpl_family == imp::ChatTemplateFamily::HARMONY) {
        ctx.snap.suppress_thinking = harmony_final_only(ctx);
        ctx.snap.hide_reasoning =
            (ctx.params.enable_thinking_set && !ctx.params.enable_thinking_requested) || budget_disables_thinking;
        if (ctx.snap.hide_reasoning && ctx.params.reasoning_effort.empty())
            ctx.params.reasoning_effort = "low";
    }
    // Marker-protocol thinkers (Inkling2) open the thinking block themselves, at effort "none" too (42
    // vs 43 reasoning tokens), and with the marker banned they wrote the answer twice: an explicit
    // off drops the block from the reply, as Harmony does above.
    (void)silence_marker_thinking(ctx.snap.output_aliases,
                                  (ctx.params.enable_thinking_set && !ctx.params.enable_thinking_requested) ||
                                      budget_disables_thinking);
    ctx.snap.reasoning_effort = ctx.params.reasoning_effort;
    // A level-map template (Inkling2) raises on an unknown level and would render an empty effort line.
    if (const std::string why = ctx.snap.chat_tpl.reasoning_effort_error(ctx.snap.reasoning_effort);
        ctx.snap.have_template && !why.empty()) {
        send_json_error(res, 400, "invalid_request_error", why, "reasoning_effort");
        return false;
    }

    // If thinking IS enabled, remove the provisional <think> stop token.
    if (ctx.snap.enable_thinking && ctx.snap.think_start_id >= 0) {
        auto& ids = ctx.snap.stop_token_ids;
        ids.erase(std::remove(ids.begin(), ids.end(), ctx.snap.think_start_id), ids.end());
    }

    // Injects an implicit stop on hallucinated turn boundaries ("Human\n") that thinking models emit
    // at high temperature, only when the caller supplied no stop sequences. Skipped under ignore_eos
    // (a benchmark run past EOS would stop early).
    if (ctx.snap.is_think_model && ctx.params.stop_sequences.empty() && !ctx.params.ignore_eos) {
        ctx.params.stop_sequences.emplace_back("\nHuman");
    }

    // force_thinking stamps enable_thinking=true into the Jinja render so a template defaulting to a
    // pre-closed block (Qwen3.5-4B) actually opens thinking when the caller explicitly asks - an
    // explicit enable_thinking:true was otherwise a silent no-op on such templates.
    const bool force_thinking = ctx.params.enable_thinking_set && ctx.params.enable_thinking_requested &&
                                ctx.snap.enable_thinking;

    // The byte bound before any render or merge walk: --max-input-tokens is
    // checked on the token count below, which exists only after the cost has
    // been paid (AUDIT_ARCH_2026 F2-9). count_tokens takes this path too.
    size_t prompt_bytes = 0;
    for (const auto& m : ctx.params.chat_msgs)
        prompt_bytes += m.content.size();
    if (!prompt_within_input_budget(res, prompt_bytes, state.max_input_tokens, "messages"))
        return false;

    // Tokenize with chat template (with image tokens if vision is active)
    ctx.snap.chat_tpl.set_continue_final(ctx.params.continue_final);
    const bool qwen_vision_prompt = ctx.snap.have_template && !ctx.snap.qwen_patches.empty();
    // mmproj (Gemma GGUF) takes the same marked-copy render: the hard-coded image turn dropped
    // tools and thinking controls and moved every picture to the first user turn (audit V-4).
    const bool mmproj_vision_prompt = ctx.snap.have_template && !ctx.snap.vision_images.empty();
    std::vector<imp::ChatMessage> vision_msgs;  // the marked copy; every other render sees none
    if (qwen_vision_prompt || mmproj_vision_prompt)
        vision_msgs = ctx.params.chat_msgs;
    if (!ctx.params.vision_order.empty())
        imp::server::strip_vision_marks(ctx.params.chat_msgs);
    if (qwen_vision_prompt || mmproj_vision_prompt) {
        // One image pad per picture at its part's place (sizes come after smart_resize);
        // expand_vision_prompt then gives every placeholder its real token count.
        auto& msgs = vision_msgs;
        const imp::MmprojImageTokens mm = mmproj_vision_prompt ? state.ctx->engine->mmproj_image_tokens()
                                                               : imp::MmprojImageTokens{};
        if (qwen_vision_prompt)
            place_qwen_vision_blocks(ctx.params, ctx.snap, msgs);
        else if (const std::string err = place_mmproj_vision_blocks(*ctx.snap.tok, mm,
                                                                    ctx.snap.vision_images.size(), msgs);
                 !err.empty()) {
            send_json_error(res, 400, "invalid_request_error", err, "messages");
            return false;
        }
        // Tools render as in a text request: a screenshot turn dropped all 25 definitions of an
        // agent's prompt (17325 tokens with and without tools, 22575 for the same turns as text).
        if (ctx.snap.tools_via_jinja)
            ctx.snap.tokens = ctx.snap.chat_tpl.apply_with_tools(
                *ctx.snap.tok, msgs, ctx.snap.tool_defs,
                ctx.params.tool_choice.is_string() ? ctx.params.tool_choice.get<std::string>() : "auto",
                ctx.snap.suppress_thinking, force_thinking, ctx.snap.reasoning_effort);
        else
            ctx.snap.tokens.clear();
        if (ctx.snap.tokens.empty()) {
            if (ctx.params.has_tools)
                append_tool_prompt_(ctx, msgs);
            ctx.snap.tokens = ctx.snap.chat_tpl.apply(*ctx.snap.tok, msgs, ctx.snap.suppress_thinking,
                                                      force_thinking, ctx.snap.reasoning_effort);
        }
        const auto expanded = qwen_vision_prompt
                                  ? imp::expand_vision_prompt(ctx.snap.vision_family, ctx.snap.tokens,
                                                              *ctx.snap.tok, ctx.snap.qwen_image_tokens,
                                                              ctx.snap.qwen_video_layouts)
                                  : imp::expand_mmproj_image_placeholders(ctx.snap.tokens, mm,
                                                                          static_cast<int>(
                                                                              ctx.snap.vision_images.size()));
        if (!expanded) {
            res.status = 400;
            json error = {{"error", {{"message", expanded.error()}, {"type", "invalid_request_error"}}}};
            res.set_content(dump_safe(error), "application/json");
            return false;
        }
    } else if (ctx.snap.have_template && ctx.snap.tools_via_jinja) {
        std::string tc_str = ctx.params.tool_choice.is_string() ? ctx.params.tool_choice.get<std::string>()
                                                                : "auto";
        ctx.snap.tokens = ctx.snap.chat_tpl.apply_with_tools(*ctx.snap.tok, ctx.params.chat_msgs,
                                                             ctx.snap.tool_defs, tc_str,
                                                             ctx.snap.suppress_thinking, force_thinking,
                                                             ctx.snap.reasoning_effort);
        // If Jinja2 tools render failed, fall back to text-based tool prompt injection
        if (ctx.snap.tokens.empty()) {
            IMP_LOG_INFO("Jinja2 tools path failed, falling back to text-based tool prompt");
            // Text-fallback hint advertises the ChatML JSON body; when an XML tool constraint is armed, drop
            // to the hint (not the JSON FSM) so an XML-finetuned model isn't fought with the wrong grammar.
            if (ctx.params.tool_constraint_xml) {
                ctx.params.tool_constraint_xml = false;
                ctx.params.tool_constraint_tools.clear();
                ctx.params.tool_envelope_open.clear();
                ctx.params.tool_envelope_close.clear();
                ctx.params.tool_constraint_optional = false;
            }
            if (append_tool_prompt_(ctx, ctx.params.chat_msgs) && ctx.params.cache_prefix_messages >= 0)
                ctx.params.cache_prefix_messages++;  // boundary shifts with the inserted system turn
            ctx.snap.tokens = ctx.snap.chat_tpl.apply(*ctx.snap.tok, ctx.params.chat_msgs,
                                                      ctx.snap.suppress_thinking, force_thinking,
                                                      ctx.snap.reasoning_effort);
        }
    } else if (ctx.snap.have_template) {
        // No tools, or no Jinja2 support — inject text-based tool prompt if tools present
        if (ctx.params.has_tools) {
            if (append_tool_prompt_(ctx, ctx.params.chat_msgs) && ctx.params.cache_prefix_messages >= 0)
                ctx.params.cache_prefix_messages++;  // boundary shifts with the inserted system turn
        }
        ctx.snap.tokens = ctx.snap.chat_tpl.apply(*ctx.snap.tok, ctx.params.chat_msgs,
                                                  ctx.snap.suppress_thinking, force_thinking,
                                                  ctx.snap.reasoning_effort);
    } else {
        // Concatenate all message content as raw text
        std::string raw;
        for (const auto& m : ctx.params.chat_msgs)
            raw += m.content + "\n";
        if (ctx.params.continue_final)
            raw.pop_back();  // the prefix continues on its own line
        ctx.snap.tokens = ctx.snap.tok->encode(raw);
    }
    if (!expand_audio_parts(res, state.ctx ? state.ctx->engine.get() : nullptr, ctx.snap))
        return false;
    cfg_render_negative(ctx, force_thinking);     // guidance shadow prompt (row 117), same template state
    ctx.snap.chat_tpl.set_continue_final(false);  // the cache_control prefix renders closed turns

    // cache_control breakpoint (#1046): re-render leading messages up to the marked block and count
    // tokens; engine pins that many tokens (rounded down to full KV blocks) against eviction.
    // Approximate is fine - pins are eviction protection, not correctness state.
    if (ctx.params.cache_prompt && ctx.params.cache_prefix_messages > 0 &&
        ctx.params.cache_prefix_messages < static_cast<int>(ctx.params.chat_msgs.size()) &&
        ctx.snap.have_template) {
        std::vector<imp::ChatMessage> prefix_msgs(
            ctx.params.chat_msgs.begin(),
            ctx.params.chat_msgs.begin() + ctx.params.cache_prefix_messages);
        ctx.snap.pin_prefix_tokens = static_cast<int>(
            ctx.snap.chat_tpl
                .apply(*ctx.snap.tok, prefix_msgs, ctx.snap.suppress_thinking, force_thinking,
                       ctx.snap.reasoning_effort)
                .size());
    }

    settle_thinking_from_prompt_(ctx);

    ctx.snap.n_prompt_tokens = static_cast<int>(ctx.snap.tokens.size());

    // Predicted Outputs: tokenize `prediction.content` (plain encode, no template/specials) to seed
    // the n-gram draft corpus only - never forwarded as output. Clamped to model context.
    if (!ctx.params.prediction_text.empty()) {
        ctx.snap.prediction_tokens = ctx.snap.tok->encode(ctx.params.prediction_text);
        if (ctx.snap.max_seq_len > 0 &&
            ctx.snap.prediction_tokens.size() > static_cast<size_t>(ctx.snap.max_seq_len))
            ctx.snap.prediction_tokens.resize(ctx.snap.max_seq_len);
    }

    // Server-side input-token limit (--max-input-tokens). Reject before
    // prefill so an oversized prompt never reaches the engine.
    if (state.max_input_tokens > 0 && ctx.snap.n_prompt_tokens > state.max_input_tokens) {
        send_json_error(res, 400, "invalid_request_error",
                        "Prompt exceeds max input tokens (" + std::to_string(ctx.snap.n_prompt_tokens) +
                            " > " + std::to_string(state.max_input_tokens) + ")",
                        "messages", "context_length_exceeded");
        return false;
    }

    // Validate prompt length against context window
    if (ctx.snap.n_prompt_tokens >= ctx.snap.max_seq_len) {
        send_json_error(res, 400, "invalid_request_error",
                        "Prompt exceeds context window (" + std::to_string(ctx.snap.n_prompt_tokens) +
                            " tokens >= " + std::to_string(ctx.snap.max_seq_len) + " max)",
                        "messages", "context_length_exceeded");
        return false;
    }

    // Per-request LoRA selection (#522): name resolved here; batching worker switches the
    // engine-global adapter at admission once nothing of another adapter is in flight
    // (AUDIT_ARCH_2026 E-1). One adapter active at a time; others queue behind the barrier.
    if (ctx.snap.lora_id < 0) {
        send_json_error(res, 400, "invalid_request_error",
                        "LoRA adapter '" + ctx.params.lora_name +
                            "' is not loaded (POST /admin/lora/load, or --lora NAME=PATH at startup)",
                        "lora", "lora_not_loaded");
        return false;
    }
    if (ctx.params.cvec_bad || !std::isfinite(ctx.params.cvec_scale)) {
        send_json_error(res, 400, "invalid_request_error",
                        "control_vector must be a name or {\"name\": string, \"scale\": finite number}",
                        "control_vector", "invalid_control_vector");
        return false;
    }
    if (ctx.snap.cvec_id < 0) {
        send_json_error(res, 400, "invalid_request_error",
                        "control vector '" + ctx.params.cvec_name +
                            "' is not loaded (--control-vector NAME=PATH at startup)",
                        "control_vector", "control_vector_not_loaded");
        return false;
    }

    // max_tokens <= 0 (no field, no --max-tokens) = the remaining context, as OpenAI and vLLM do;
    // a larger request value is clamped to it.
    int remaining = ctx.snap.max_seq_len - ctx.snap.n_prompt_tokens;
    if (ctx.params.max_tokens <= 0)
        ctx.params.plan_tokens = kAutoMaxTokensPlan;
    if (ctx.params.max_tokens <= 0 || ctx.params.max_tokens > remaining)
        ctx.params.max_tokens = remaining;

    // Start timing
    ctx.t_start = std::chrono::high_resolution_clock::now();

    return true;
}

// Single params->request mapping for the ctx-based submission sites (see
// handlers_internal.h).
std::shared_ptr<imp::Request> build_imp_request_(const ChatRequestContext& ctx,
                                                 const std::vector<int32_t>& input_tokens, int completion_idx,
                                                 bool stream) {
    auto req = std::make_shared<imp::Request>();
    // The id the client sees, carried into the engine so its log lines can be
    // joined to this HTTP request (#1582). With n>1 several engine requests
    // share one completion id, which is what the response says too.
    req->trace_id = ctx.req_id;
    bind_vision_parts(*req, ctx.snap);  // per-request vision (empty for text)
    req->lora_id = ctx.snap.lora_id;
    req->cvec_id = ctx.snap.cvec_id;
    req->cvec_scale = ctx.snap.cvec_id > 0 ? ctx.params.cvec_scale : 0.0f;
    req->input_tokens = input_tokens;
    req->max_tokens = ctx.params.max_tokens;
    req->plan_tokens = ctx.params.plan_tokens;
    ctx.params.apply_to(*req);
    req->seed = (ctx.params.seed != -1) ? ctx.params.seed + completion_idx : -1;
    req->pin_kv_prefix_tokens = ctx.snap.pin_prefix_tokens;
    // Per-request speculation: the override, the MTP depth, and the reason a
    // decline happened, resolved by the same pure rule the engine uses
    // (spec_request.h) so the two cannot disagree about one request.
    apply_spec_contract_(*req, ctx.params.spec_override, ctx.params.spec_mtp_k, ctx.snap.mtp_armed_k,
                         ctx.snap.mtp_head_present, ctx.snap.mtp_head_loaded);
    req->prediction_tokens = ctx.snap.prediction_tokens;
    req->logprobs = ctx.params.req_logprobs;
    req->top_logprobs = ctx.params.top_logprobs;
    req->logit_lens = ctx.params.logit_lens;
    req->json_mode = ctx.params.json_mode;
    req->json_schema = ctx.params.json_schema_str;
    req->regex_pattern = ctx.params.regex_pattern;
    req->grammar = ctx.params.grammar;
    req->has_tools = ctx.params.has_tools;
    req->tool_constraint_tools = ctx.params.tool_constraint_tools;
    req->tool_envelope_open = ctx.params.tool_envelope_open;
    req->tool_envelope_close = ctx.params.tool_envelope_close;
    req->tool_constraint_optional = ctx.params.tool_constraint_optional;
    req->tool_constraint_parallel = ctx.params.parallel_tool_calls;
    req->tool_constraint_bare_args = ctx.params.tool_constraint_bare_args;
    req->tool_constraint_xml = ctx.params.tool_constraint_xml;
    req->tool_gate = tool_call_gate(ctx.snap.tpl_family);
    req->logit_bias = ctx.params.logit_bias;
    apply_rewind_and_sae(*req, ctx.params);  // banned_strings / banned_regex (row 118), SAE (row 116)
    if (ctx.params.cfg_scale > 1.0f) {  // classifier-free guidance (row 117): the engine runs the shadow
        auto shadow = std::make_shared<imp::Request>();
        shadow->input_tokens = ctx.snap.cfg_tokens;
        req->cfg = std::make_shared<imp::CfgState>();
        req->cfg->scale = ctx.params.cfg_scale - 1.0f;  // l_b + s (l_a - l_b) = l_a + (s - 1)(l_a - l_b)
        req->cfg->shadow = std::move(shadow);
    }
    // req->started_in_think = enable_thinking: without it the engine's think-budget enforcement
    // never sees an opener in the output and lets the model reason to max_tokens (content empty).
    req->started_in_think = ctx.snap.enable_thinking;
    req->in_think_block = ctx.snap.enable_thinking;
    // Stream requests stay on per-step decode for real per-token SSE (#754).
    req->stream = stream;
    req->status = imp::RequestStatus::PENDING;
    return req;
}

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
        std::vector<int32_t> output_ids;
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
            if (ctx.params.ignore_eos && is_structural_stop) {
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
                    state.metrics.queue_time.observe(q / 1000.0);
            } else if (!output_ids.empty()) {
                // ITL was observed on the streaming path only (#1577); this loop adds it for non-streaming
                // too.
                // Per completion: the first token of a second (n>1) completion is not a gap.
                state.metrics.inter_token.observe(
                    std::chrono::duration<double>(t_tok - t_prev_token).count());
            }
            t_prev_token = t_tok;
            output_ids.push_back(token);

            // Check text-level stop sequences
            if (!ctx.params.stop_sequences.empty()) {
                const std::string piece = decode_chat_piece(*ctx.snap.tok, ctx.snap.output_aliases, token,
                                                            &marker_state);
                output_text += piece;
                if (stops_skip_reasoning && ctx.snap.tpl_family == imp::ChatTemplateFamily::HARMONY)
                    stop_content = split_harmony_channels(output_text, ctx.snap.suppress_thinking).content;
                else if (stops_skip_reasoning)
                    stop_content += stop_split.feed(piece, token).content;
                // Earliest occurrence and which entry matched (#1550), the streaming path's matcher.
                const auto hd = imp::stream::holdback_decision(stops_skip_reasoning ? stop_content : output_text,
                                                               0, ctx.params.stop_sequences);
                if (hd.complete_match) {
                    matched_stop = ctx.params.stop_sequences[static_cast<size_t>(hd.matched_index)];
                    if (!stops_skip_reasoning)
                        output_text.resize(hd.flush_len);
                    finish = "stop";
                    g_shim_stop_sequence = matched_stop;
                    break;
                }
            }

            // Break after processing the last non-EOS token
            if (finish)
                break;
        }

        if (!finish)
            finish = "length";

        // Admission refusal (invariant I6) = 503, failed step = 500: a 200 with an empty completion read
        // as "the model chose to say nothing". Same envelope as the streamed refusal (engine_finish_error_).
        if (const EngineFinishError err = engine_finish_error_(state, active_req.get(), finish); err.status) {
            send_engine_finish_error_(res, err);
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
        if (stops_skip_reasoning && !matched_stop.empty())
            content.resize(std::min(content.size(), content.find(matched_stop)));

        // Gemma-4 channel headers "<|channel>NAME[<channel|>]..." wrap both CoT and answer: "thought"
        // goes to reasoning_content, "final" stays in content. Falls back to strip-only for
        // reasoning_format=none.
        if (ctx.snap.channel_open_id >= 0) {
            if (state.default_args.reasoning_format == "none") {
                strip_channel_headers(content);
            } else {
                auto segs = split_channel_segments(content);
                if (!segs.reasoning.empty() && reasoning_content.empty()) {
                    reasoning_content = std::move(segs.reasoning);
                }
                content = std::move(segs.content);
            }
        }

        // completion_tokens_details.reasoning_tokens: streaming has reported this since #1593; without
        // it here the same request answered different numbers depending on transport, and non-stream
        // /v1/responses always said 0. Counting rule lives in utils.h.
        total_reasoning_tokens += nonstream_reasoning_tokens(
            output_ids, ctx.snap.think_start_id, ctx.snap.think_end_id,
            active_req && active_req->started_in_think, reasoning_content.size(),
            [&ctx](int32_t id) { return ctx.snap.tok ? ctx.snap.tok->decode_token(id).size() : 0u; });

        // Build logprobs object if requested
        // Chat shape here; /v1/completions builds the other one (#1589). Both
        // come out of utils.cpp now, so the two cannot drift apart again.
        json logprobs_obj = nullptr;
        if (ctx.params.req_logprobs && active_req) {
            logprobs_obj = chat_logprobs_json(active_req->output_logprobs, output_ids.size(),
                                              ctx.params.logit_lens > 0 ? &active_req->output_lens : nullptr,
                                              ctx.params.sae_features > 0 ? &active_req->output_sae
                                                                          : nullptr);
        }

        // Tool-call parsing runs even on finish=length: a complete tool_call then budget exhaustion, or a
        // call cut by max_tokens (closed parameters, finish stays "length", as on the stream).
        std::vector<ParsedToolCall> tool_calls;
        std::string tool_validation_error;
        if (ctx.params.has_tools) {
            auto [pre_content, parsed_calls, call_finish] = imp::server::parse_tool_calls_at_finish(
                ctx.snap.tpl_family, harmony_raw.empty() ? content : harmony_raw, finish,
                !harmony_raw.empty(), state.next_tool_call_id, tool_names_from_request(ctx.params.tools));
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
    IMP_LOG_INFO("[%s] %d prompt + %d completion tokens (%d choices), %.1f ms", comp_id.c_str(),
                 ctx.snap.n_prompt_tokens, total_output_tokens, ctx.params.n_completions, ms);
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
