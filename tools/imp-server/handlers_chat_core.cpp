// AUTO-SPLIT from handlers.cpp. Shared chat-completion machinery: request-log, tool enforcement,
// snapshot+tokenize, request build. Body parsing split into handlers_chat_params.cpp, the
// non-streaming response builder into handlers_chat_nonstream.cpp (800-LOC hard gate). Used by
// OpenAI chat and Anthropic messages endpoints.

#include "runtime/engine.h"
#include "handlers.h"
#include "handlers_internal.h"
#include "vision_parts.h"
#include "vision_inline.h"

#include <algorithm>
#include <mutex>
#include <tuple>
#include "model/image_placeholders.h"
#include "utils.h"
#include "tool_call.h"
#include "tool_call_dialect.h"
#include "tool_stream_filter.h"  // parse_tool_calls_at_finish
#include "anthropic.h"
#include "stream_pipeline.h"
#include "reasoning_split.h"
#include "compute/regex_constrain.h"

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
    const bool free_choice = parse_tool_choice(ctx.params.tool_choice).kind == ToolChoice::Kind::kAuto;
    if (free_choice && (!ctx.params.regex_pattern.empty() || !ctx.params.grammar.empty())) {
        // The pattern masks from the first token (as vLLM): no call fits unless it spells one.
        static std::once_flag once;
        std::call_once(once, [] {
            IMP_LOG_WARN(
                "tools beside a regex / grammar: the whole reply follows the pattern, so the model "
                "can call a tool only if the pattern allows it (logged once)");
        });
        return;
    }
    if (free_choice && (ctx.params.json_mode || !ctx.params.json_schema_str.empty()) &&
        !strict_tool_under_auto(ctx.params.tools, ctx.params.tool_choice)) {
        static std::once_flag once;
        std::call_once(once, [] {
            IMP_LOG_WARN(
                "tools beside response_format JSON and no tool with \"strict\": true: the reply is that "
                "JSON and the model cannot call a tool, as in vLLM (logged once)");
        });
    }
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
        ctx.snap.chat_tpl.tool_xml_dialect()) {
        ctx.params.tool_constraint_xml = true;
        if (ctx.params.tool_constraint_optional)
            bind_loose_tools_xml(ctx.params.tool_constraint_tools, ctx.params.tools);
    }
    if (strict_tool_under_auto(ctx.params.tools, ctx.params.tool_choice) &&
        (!ctx.params.tool_constraint_optional ||
         !unbuildable_tool_constraint(ctx.params.tool_constraint_tools, ctx.params.tool_constraint_xml, false)
              .empty())) {
        static std::once_flag once;
        std::call_once(once, [&] {
            IMP_LOG_WARN("\"strict\": true is not enforced for this request: %s (logged once)",
                         ctx.params.tool_constraint_optional
                             ? "a non-strict tool without declared parameters is in the list"
                             : "this model's tool-call syntax is constrained only when a call is forced");
        });
    }
    // Llama3 / Harmony forced function: the envelope names the function, the bare
    // parameter schema is constrained between its literals (#1002, #2279). Only when the ChatML
    // paths above found nothing (different family).
    if (ctx.params.tool_constraint_tools.empty()) {
        ForcedToolEnvelope env = collect_forced_bare_args_tool(ctx.snap.tpl_family, ctx.params.tools,
                                                               ctx.params.tool_choice);
        if (!env.name.empty()) {
            ctx.params.tool_constraint_tools = {{env.name, env.params}};
            ctx.params.tool_constraint_bare_args = true;
            ctx.params.tool_envelope_open = std::move(env.open);
            ctx.params.tool_envelope_close = std::move(env.close);
        }
    }
    // Muse: a forced call is a regex over the whole reply, header included.
    if (dialect.forced_pattern != nullptr && parse_tool_choice(ctx.params.tool_choice).forces())
        ctx.params.regex_pattern = dialect.forced_pattern(ctx.params.tools, ctx.params.tool_choice);
}

// Muse: the constraint engines mask from the first token, so with tools offered a whole-reply constraint
// would mask the tool-call header too. "" = fine; also names a forced call the engine cannot compile.
static std::string channel_constraint_error_(const ChatRequestContext& ctx, bool whole_reply_constraint) {
    if (ctx.snap.tpl_family != imp::ChatTemplateFamily::MUSE || !ctx.params.has_tools)
        return {};
    if (whole_reply_constraint)
        return "\"response_format\" / regex / grammar cannot be combined with tools on this model's chat "
               "template "
               "(muse): send one of them, or \"tool_choice\": \"none\"";
    if (!parse_tool_choice(ctx.params.tool_choice).forces())
        return {};
    imp::RegexConstrainer check;
    if (!check.init_pattern_only(ctx.params.regex_pattern))
        return "\"tool_choice\" cannot be enforced: no offered tool matches it, or its schema is too large "
               "to "
               "constrain. Send \"tool_choice\": \"auto\"";
    return {};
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
        ctx.snap.lease = lease_generator_locked(state, res);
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
        (ctx.snap.chat_tpl = state.chat_tpl).set_template_kwargs(ctx.params.chat_template_kwargs);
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
        model_has_vision = state.ctx && state.ctx->engine->media().has_vision();
        ctx.snap.has_vision_request = (!ctx.params.images.empty() || !ctx.params.videos.empty()) &&
                                      model_has_vision;
    }
    if (!ctx.params.videos.empty() && !(state.ctx && state.ctx->engine->media().has_qwen_vision())) {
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
                            " image part(s) in this request would be ignored. Vision needs a "
                            "checkpoint with a supported tower (docs/MODELS.md#vision) or a GGUF started "
                            "with --mmproj; a multimodal "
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
    // Before collect_tool_enforcement_, which may put a forced call into regex_pattern.
    const bool whole_reply = ctx.params.constrains_whole_reply();
    collect_tool_enforcement_(ctx);
    if (const std::string why = channel_constraint_error_(ctx, whole_reply); !why.empty()) {
        send_json_error(res, 400, "invalid_request_error", why,
                        whole_reply ? "response_format" : "tool_choice");
        return false;
    }

    // #1592: refuse (400) tool_choice "required"/named-function when the family's template has no
    // tool-call grammar, rather than degrade to a prose hint with 200. Measured 0/40 across
    // gemma-3/gemma-4/gpt-oss (no grammar) vs 10/10 on Qwen3-4B ChatML (has one); "auto" is untouched.
    // Gemma-4 "required" / named run as "auto" (B-143: its native call is sampleable since the ban-list fix).
    if (ctx.params.has_tools && !tool_choice_is_enforceable(ctx.snap.tpl_family, ctx.params.tool_choice) &&
        !tool_choice_runs_as_auto(ctx.snap.tpl_family, ctx.params.tool_choice, native_tool_token_(ctx))) {
        const char* fam = imp::chat_template_family_name(ctx.snap.tpl_family);
        const bool named = parse_tool_choice(ctx.params.tool_choice).kind == ToolChoice::Kind::kNamed;
        res.status = 400;
        json error = {
            {"error",
             {{"message", std::string("\"tool_choice\": ") + (named ? "a named function" : "\"required\"") +
                              " cannot be enforced on this model's chat template family (" + fam +
                              "). \"required\" is enforced on chatml and muse; a named function on chatml, "
                              "llama3, muse, harmony (gpt-oss); gemma with the <|tool_call> token (Gemma-4) "
                              "runs both as "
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
    // B-179: the engine builds the same schema; a null build there ran a forced call as a prompt hint (200).
    if (!ctx.params.tool_constraint_tools.empty() && !ctx.params.tool_constraint_optional) {
        const std::string bad = unbuildable_tool_constraint(ctx.params.tool_constraint_tools,
                                                            ctx.params.tool_constraint_xml,
                                                            ctx.params.tool_constraint_bare_args);
        if (!bad.empty()) {
            send_json_error(
                res, 400, "invalid_request_error",
                "\"tool_choice\" cannot be enforced: the parameters of tool \"" + bad +
                    "\" are not a JSON Schema this server can constrain (or the name / a key cannot "
                    "be written in this model's tool-call syntax). Fix the schema or send "
                    "\"tool_choice\": \"auto\".");
            return false;
        }
    }
    if (ctx.params.tool_constraint_optional) {
        const std::string bad = unenforceable_strict_tool(ctx.params.tool_constraint_tools,
                                                          ctx.params.tool_constraint_xml);
        if (!bad.empty()) {
            send_json_error(res, 400, "invalid_request_error",
                            "\"strict\": true cannot be enforced: the parameters of tool \"" + bad +
                                "\" are not a JSON Schema this server can constrain (or the name / a key "
                                "cannot be written in this model's tool-call syntax). Fix the schema or drop "
                                "\"strict\".",
                            "tools");
            return false;
        }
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

    if (!ctx.params.has_tools && ctx.params.cfg_scale > 1.0f)
        ctx.params.tools.clear();  // the guidance shadow prompt renders without tools
    // Build tool definitions for Jinja2-native tool calling. tool_choice "none" renders them too (vLLM's
    // default): without them an agent's side request shared 6704 of 84782 prompt tokens with its chat.
    if (ctx.snap.have_template && ctx.snap.chat_tpl.supports_tools()) {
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
            send_json_error(res, 400, "invalid_request_error", why);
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
        fold_audio_hashes(ctx.snap);  // Gemma-4 clips beside the pictures keep their salt (B-176)
        if (state.ctx->engine->media().has_qwen_vision()) {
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
    // A forced call (collect_tool_enforcement_ above) constrains from the first token; tool_choice auto
    // leaves the template default.
    const bool forced_call = imp::server::tools_force_call(ctx.params.has_tools,
                                                           !ctx.params.tool_constraint_tools.empty(),
                                                           ctx.params.tool_constraint_optional);
    const bool thinking_default =
        ctx.snap.is_think_model && template_think_evidence &&
        !imp::server::structured_output_excludes_thinking(ctx.params.constrains_whole_reply(), forced_call);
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
        ctx.params.constrains_whole_reply())
        ctx.snap.suppress_thinking = true;
    // B-178: Gemma-4 with tools rendered thinking on for enable_thinking:false (377 tokens both arms).
    const int tpl_switch = imp::server::template_thinking_switch(
        ctx.snap.is_think_model, ctx.snap.have_template && ctx.snap.chat_tpl.mentions_thinking(),
        imp::server::channel_protocol(ctx.snap.tpl_family), ctx.params.enable_thinking_set,
        ctx.params.enable_thinking_requested);
    ctx.snap.suppress_thinking = ctx.snap.suppress_thinking || tpl_switch < 0;
    // Harmony: suppress_thinking makes the template end on <|channel|>final<|message|>, only for a
    // whole-reply constraint. gpt-oss cannot skip analysis: prefilled final, it wrote its reasoning
    // into content (3/18 replies vs 0/18 at effort low). Thinking off = effort low, reasoning dropped.
    // Muse Glimmer with tools the same way: its template has no off, "low" is the least it can ask for.
    if (imp::server::channel_protocol(ctx.snap.tpl_family)) {
        ctx.snap.hide_reasoning =
            (ctx.params.enable_thinking_set && !ctx.params.enable_thinking_requested) || budget_disables_thinking;
        // Muse without calls answers from "to=user" on. The effort line sits before the conversation: a reply
        // that skips reasoning renders the one of the other turns, or the whole chat misses the prefix cache.
        const bool effort_off = effort_none || ctx.params.reasoning_effort == "off";
        const bool muse_off = ctx.snap.tpl_family == imp::ChatTemplateFamily::MUSE && !ctx.params.has_tools &&
                              (ctx.snap.hide_reasoning || effort_off);
        if (muse_off && effort_off)
            ctx.params.reasoning_effort.clear();
        ctx.snap.suppress_thinking = harmony_final_only(ctx) || muse_off;
        if (ctx.snap.hide_reasoning && !ctx.snap.suppress_thinking && ctx.params.reasoning_effort.empty())
            ctx.params.reasoning_effort = "low";
    }
    // Marker-protocol thinkers (Inkling2) open the thinking block themselves, at effort "none" too (42
    // vs 43 reasoning tokens), and with the marker banned they wrote the answer twice: an explicit
    // off drops the block from the reply, as Harmony does above.
    (void)silence_marker_thinking(ctx.snap.output_aliases,
                                  (ctx.params.enable_thinking_set && !ctx.params.enable_thinking_requested) ||
                                      budget_disables_thinking);
    ctx.snap.reasoning_effort = ctx.snap.have_template ? ctx.snap.chat_tpl.effective_reasoning_effort(
                                                             ctx.params.reasoning_effort)
                                                       : ctx.params.reasoning_effort;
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

    // Injects an implicit stop on hallucinated turn boundaries that thinking models emit at high
    // temperature (the whole marker: "\nHuman" alone cut "Human rights ..."), only when the caller supplied
    // no stop sequences. Skipped under ignore_eos (a benchmark run past EOS would stop early).
    if (ctx.snap.is_think_model && ctx.params.stop_sequences.empty() && !ctx.params.ignore_eos) {
        ctx.params.stop_sequences = {"\nHuman:", "\nHuman\n"};
        ctx.params.implicit_stops = true;
    }

    // force_thinking stamps enable_thinking=true into the Jinja render so a template defaulting to a
    // pre-closed block (Qwen3.5-4B) actually opens thinking when the caller explicitly asks - an
    // explicit enable_thinking:true was otherwise a silent no-op on such templates.
    const bool force_thinking = tpl_switch > 0 ||
                                (ctx.params.enable_thinking_set && ctx.params.enable_thinking_requested &&
                                 ctx.snap.enable_thinking);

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
    ctx.snap.chat_tpl.set_response_schema(ctx.params.json_schema_str);
    imp::server::VisionPromptRoute route{};  // kTemplate (Gemma-4 SafeTensors): renders as text below
    if (!route_vision_prompt(res, state.ctx ? state.ctx->engine.get() : nullptr, ctx.params, ctx.snap, route))
        return false;
    const bool qwen_vision_prompt = route == imp::server::VisionPromptRoute::kQwen;
    const bool mmproj_vision_prompt = route == imp::server::VisionPromptRoute::kMmproj;
    std::string mmproj_error = mmproj_vision_prompt ? mmproj_request_error(ctx.params) : std::string{};
    std::vector<imp::ChatMessage> vision_msgs;  // the marked copy; every other render sees none
    if (qwen_vision_prompt)
        vision_msgs = ctx.params.chat_msgs;
    if (!ctx.params.vision_order.empty())
        imp::server::strip_vision_marks(ctx.params.chat_msgs);
    if (qwen_vision_prompt) {
        // One image pad per picture at its part's place (sizes come after smart_resize);
        // expand_vision_prompt then gives every placeholder its real token count.
        auto& msgs = vision_msgs;
        place_qwen_vision_blocks(ctx.params, ctx.snap, msgs);
        // Tools render as in a text request: a screenshot turn dropped all 25 definitions of an
        // agent's prompt (17325 tokens with and without tools, 22575 for the same turns as text).
        if (ctx.snap.tools_via_jinja)
            ctx.snap.tokens = ctx.snap.chat_tpl.apply_with_tools(
                *ctx.snap.tok, msgs, ctx.snap.tool_defs,
                parse_tool_choice(ctx.params.tool_choice).template_value(), ctx.snap.suppress_thinking,
                force_thinking, ctx.snap.reasoning_effort);
        else
            ctx.snap.tokens.clear();
        if (ctx.snap.tokens.empty()) {
            append_tool_prompt_(ctx, msgs);
            ctx.snap.tokens = ctx.snap.chat_tpl.apply(*ctx.snap.tok, msgs, ctx.snap.suppress_thinking,
                                                      force_thinking, ctx.snap.reasoning_effort);
        }
        const auto expanded = imp::expand_vision_prompt(ctx.snap.vision_family, ctx.snap.tokens,
                                                        *ctx.snap.tok, ctx.snap.qwen_image_tokens,
                                                        ctx.snap.qwen_video_layouts);
        if (!expanded) {
            send_json_error(res, 400, "invalid_request_error", expanded.error());
            return false;
        }
    } else if (mmproj_vision_prompt) {
        if (mmproj_error.empty())
            mmproj_error = render_mmproj_prompt(*state.ctx->engine, ctx.params, ctx.snap, force_thinking);
        if (!mmproj_error.empty()) {
            send_json_error(res, 400, "invalid_request_error", mmproj_error, "messages");
            return false;
        }
    } else if (ctx.snap.have_template && ctx.snap.tools_via_jinja) {
        const std::string tc_str = parse_tool_choice(ctx.params.tool_choice).template_value();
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
        if (append_tool_prompt_(ctx, ctx.params.chat_msgs) && ctx.params.cache_prefix_messages >= 0)
            ctx.params.cache_prefix_messages++;  // boundary shifts with the inserted system turn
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
    if (!expand_media_parts(res, state.ctx ? state.ctx->engine.get() : nullptr, ctx.snap, route))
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
    req->seed = completion_seed(ctx.params.seed, completion_idx);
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
    // A forced call wins over the response format, as vLLM (Gemma-4 runs "required" as auto).
    if (!ctx.params.has_tools || !parse_tool_choice(ctx.params.tool_choice).forces()) {
        req->json_mode = ctx.params.json_mode;
        req->json_schema = ctx.params.json_schema_str;
    }
    req->regex_pattern = ctx.params.regex_pattern;
    req->grammar = ctx.params.grammar;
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
