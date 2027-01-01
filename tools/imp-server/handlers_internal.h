#pragma once

// Internal (server-private) declarations shared across the handlers.cpp split (chat core/stream/
// endpoints, Anthropic messages, misc). NOT the public handler API - that is handlers.h.

#include "handlers.h"
#include "logit_bias.h"
#include "channel_split.h"
#include "reasoning_split.h"
#include "sampling_fields.h"
#include "spec_usage_keys.h"

#include "api/imp_internal.h"
#include "model/image_placeholders.h"
#include "audio/audio_features.h"
#include "vision/image_processor.h"
#include "vision/video_evs.h"
#include "vision/vision_family.h"
#include "runtime/engine_capabilities.h"
#include "runtime/request.h"
#include "runtime/spec_request.h"
#include "memory/kv_cache.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Chat completion context (bundles state for handle_chat_completions phases)
// ---------------------------------------------------------------------------

// Body-parsed input parameters (no lock needed to populate).
// One `video` content part: encoded frame images and the second each frame sits at.
struct ChatVideoInput {
    std::vector<std::vector<uint8_t>> frames;
    std::vector<double> seconds;
    double pruning_rate = -1.0;  // EVS rate from the part's "pruning_rate"; < 0 = runtime.video_pruning_rate
};

// input_audio parts one request may carry; each decodes to up to 30 s of features on a handler thread.
inline constexpr size_t kMaxAudioPartsPerRequest = 8;

// Sampling fields (temperature, penalties, priority, stream, ...): SamplingFields, sampling_fields.h.
struct ChatRequestParams : SamplingFields {
    int max_tokens = 0, n_completions = 1, top_logprobs = 0;
    int plan_tokens = 0;  // > 0: max_tokens was filled with the remaining context (imp::Request::plan_tokens)
    bool json_mode = false, req_logprobs = false, include_usage = false;
    int logit_lens = 0;  // top-N per layer (row 115), 0 = off
    int sae_features = 0;                              // row 116: top-N SAE features per token, 0 = off
    std::vector<std::pair<int32_t, float>> sae_clamp;  // row 116: (feature, value) at every position
    std::vector<std::string> banned_strings;  // row 118: a completed phrase is rewound and banned
    std::vector<std::shared_ptr<const imp::PhraseRegex>> banned_regex;  // same for a pattern match
    float cfg_scale = 1.0f;                   // row 117: classifier-free guidance weight (> 1 guides)
    std::string cfg_negative_prompt;          // row 117: system message of the shadow prompt ("" = none)
    // cache_prefix_messages: leading chat-message count forming the cacheable prefix (-1 = whole
    // prompt). Set by anthropic_to_openai_body; shifted when a system message is injected in front
    // (tool-prompt fallback).
    int cache_prefix_messages = -1;
    // spec_override: per-request n-gram speculation tri-state (-1 server default, 0 off, 1 on) from
    // the "speculative" bool body field.
    int spec_override = -1;
    // spec_mtp_k: per-request MTP chain depth from {"speculative":{"mtp_k":N}} (-1 = server
    // default). Orthogonal to spec_override - addresses the head only. Resolved against the
    // process-armed depth (src/runtime/spec_request.h); a request can lower it, never raise it.
    int spec_mtp_k = -1;
    // prediction_text: OpenAI Predicted Outputs "prediction" body field (concatenated text).
    // Tokenized in the snapshot stage and fed to the n-gram draft corpus; never forwarded as output.
    std::string prediction_text;
    bool enable_thinking_requested = false;  // enable_thinking, or chat_template_kwargs.enable_thinking
    // reasoning_effort: passed to the chat template verbatim (empty = template default). Legal
    // values are the template's business - Qwen3.8 takes xhigh/medium/low, OpenAI low/medium/high.
    std::string reasoning_effort;
    // chat_template_kwargs as JSON object text, handed to the template (vLLM form); "" = none.
    std::string chat_template_kwargs;
    std::string lora_name;                   // "lora" body field (empty = base model)
    std::string cvec_name;                   // "control_vector" name (empty = none)
    float cvec_scale = 1.0f;                 // "control_vector.scale"
    bool cvec_bad = false;                   // "control_vector" present but not a name or {name, scale}
    bool enable_thinking_set = false;        // true iff either carried a boolean
    // continue_final: the last message is an assistant prefix the reply continues ("continue_final_message",
    // or a trailing assistant turn on /v1/messages).
    bool continue_final = false;
    // Stop sequences
    std::vector<std::string> stop_sequences;
    bool implicit_stops = false;  // stop_sequences are the server's turn markers, not the client's
    size_t max_stop_len = 0;
    // Logit bias / format
    std::vector<std::pair<int32_t, float>> logit_bias;
    std::string json_schema_str;
    // Constrain the whole reply to this regex (empty = off). Set via
    // response_format {"type":"regex","regex":...} or vLLM's guided_regex.
    std::string regex_pattern;
    // Constrain the whole reply to this GBNF grammar (empty = off). Set via
    // response_format {"type":"grammar","grammar":...}, llama.cpp's top-level
    // "grammar", or vLLM's guided_grammar.
    std::string grammar;
    // The decode FSM masks from the first token to the last.
    [[nodiscard]] bool constrains_whole_reply() const {
        return json_mode || !json_schema_str.empty() || !regex_pattern.empty() || !grammar.empty();
    }
    // Tools
    nlohmann::ordered_json tools;
    nlohmann::ordered_json tool_choice;
    bool has_tools = false;  // calls allowed: tools given and tool_choice not "none" (the prompt has both)
    bool parallel_tool_calls = true;  // OpenAI: false → emit at most one tool call
    // Enforced tool calling (#1002): filled for tool_choice=required / forced
    // function on the <tool_call>-JSON dialect; empty = prompt hint only.
    std::vector<std::pair<std::string, std::string>> tool_constraint_tools;
    std::string tool_envelope_open;
    std::string tool_envelope_close;
    // Strict OPTIONAL tool call (OpenAI strict:true, tool_choice=auto): the
    // envelope is not forced; the body FSM engages only if the model calls.
    bool tool_constraint_optional = false;
    // Llama3 `<function=NAME>{args}</function>` forced call: the constraint root
    // is the bare parameter schema (the body is the arguments object), not a
    // TOOL_CALL {"name","arguments"} wrapper.
    bool tool_constraint_bare_args = false;
    // Qwen-Coder XML dialect (template teaches <function=/<parameter= bodies):
    // enforce with the XML grammar, never the JSON body FSM.
    bool tool_constraint_xml = false;
    // Messages + image
    std::vector<imp::ChatMessage> chat_msgs;
    // Every `image_url` part in the request, in prompt order. A vector because
    // one buffer meant the last picture silently overwrote the rest: the
    // request named several, the model saw one, and nothing said so.
    std::vector<std::vector<uint8_t>> images;
    // Set when an `image_url` could not be resolved. Fatal rather than skipped:
    // dropping one image would shift every later picture onto the wrong
    // placeholder, which reads as a coherent answer about the wrong thing.
    std::string image_error;
    // Every `input_audio` part (WAV bytes), in prompt order; audio_error set when one did not decode.
    std::vector<std::vector<uint8_t>> audios;
    std::string audio_error;
    // Every `video` part, in prompt order (frames sampled by the client).
    std::vector<ChatVideoInput> videos;
    // Vision parts in content order: 'i' = next image, 'v' = next video.
    std::string vision_order;
    std::string requested_model;
};

// Lock-acquired engine state (populated under state.mtx).
struct ChatStateSnapshot {
    // MTP head facts of the load this request was admitted against, so the
    // per-request speculation contract resolves against a consistent picture
    // even if a model swap lands mid-request (spec_request.h).
    int mtp_armed_k = 0;
    bool mtp_head_present = false;
    bool mtp_head_loaded = false;
    imp::EngineCapabilities caps;  // the load's capability table (C-6)
    int sae_width = 0;
    std::vector<int32_t> cfg_tokens;  // row 117: the shadow prompt, cfg_render_negative
    imp::Tokenizer* tok = nullptr;
    // Keeps `tok` and the engine alive: no swap/suspend frees them while a copy of this lives (C-2).
    std::shared_ptr<ModelLease> lease;
    imp::ChatTemplate chat_tpl;
    bool have_template = false;
    std::string model_name;
    bool is_think_model = false;
    int32_t think_start_id = -1, think_end_id = -1;
    OutputMarkerAliases output_aliases;  // chat-path decode aliases (output_markers.h)
    int32_t channel_open_id = -1, channel_close_id = -1, channel_newline_id = -1;
    int max_seq_len = 0;
    bool has_vision_request = false;
    // Per-request vision (F-A5): CPU-preprocessed image pixels in content order, copied to
    // req->images at every request-build site. The batch worker encodes + binds them
    // per-request (no engine pause). Empty for text-only requests.
    std::vector<std::shared_ptr<imp::ImageData>> vision_images;
    // Gemma-4 audio clips (log-mel features), prompt order, copied to req->audios like images.
    std::vector<std::shared_ptr<imp::AudioFeatures>> audio_inputs;
    // Qwen3-VL: dynamic-resolution images are patchified CPU-side before tokenizing (token counts
    // must be known up front to reserve exact placeholder counts per image, hence a list).
    std::vector<std::shared_ptr<imp::QwenPatches>> qwen_patches;
    // Token count per image, in prompt order — the k-th placeholder expands to
    // the k-th entry, so this must stay parallel to `qwen_patches`.
    std::vector<int> qwen_image_tokens;
    // One layout per video part, in prompt order; its frame pairs sit in `qwen_patches` at the
    // video's position among the images.
    std::vector<imp::VideoPlaceholderLayout> qwen_video_layouts;
    // EVS-pruned videos (keep < all tokens), copied to imp::Request::qwen_video_evs.
    std::vector<imp::VideoEvsPlan> qwen_video_evs;
    // Frames per video part (a frame_label family encodes each frame as an image).
    std::vector<int> video_frame_counts;
    // Prompt layout of the loaded tower (imp::vision_prompt_layout).
    imp::VisionFamily vision_family = imp::VisionFamily::None;
    size_t vision_content_hash = 0;
    std::vector<size_t> vision_part_hashes;  // per picture/clip, prompt order (Request::vision_part_hashes)
    std::vector<int32_t> stop_token_ids;
    imp::ChatTemplateFamily tpl_family = imp::ChatTemplateFamily::CHATML;
    std::vector<imp::ToolFunction> tool_defs;
    bool tools_via_jinja = false;
    bool enable_thinking = false, suppress_thinking = false;
    bool hide_reasoning = false;   // channel protocol, thinking off: it runs, reasoning_content is dropped
    std::string reasoning_effort;  // copied from params; stamped into the Jinja context
    std::vector<int32_t> tokens;
    int n_prompt_tokens = 0;
    // Tokenized Predicted-Outputs text (params.prediction_text) — encoded here
    // because the tokenizer only exists inside the snapshot stage.
    std::vector<int32_t> prediction_tokens;
    // pin_prefix_tokens: cache_control breakpoint in tokens (#1046). -1 = pin whole prompt; >=0 =
    // pin only the first N tokens' full KV blocks. Computed by re-rendering the leading
    // cache_prefix_messages messages.
    int pin_prefix_tokens = -1;
    // Engine adapter id the request named via `lora` (0 = base). Resolved
    // here, switched by the batching worker at admission (E-1).
    int lora_id = 0;
    // Engine control-vector id named by `control_vector` (0 = none, -1 = named but not loaded).
    int cvec_id = 0;
};

// Top-level context bundling params + snap + transients.
struct ChatRequestContext {
    ChatRequestParams params;
    ChatStateSnapshot snap;
    // httplib's per-connection probe (req.is_connection_closed): the non-streaming loop has no sink
    // to fail a write on, so a client that hung up kept its generation running to max_tokens.
    std::function<bool()> client_gone;
    std::string req_id;
    std::string comp_id;
    int64_t created = 0;
    std::chrono::high_resolution_clock::time_point t_start;
    std::chrono::system_clock::time_point t_log_start;
    std::string log_endpoint, log_client_ip, log_raw_body;
    // Client-sent X-Request-Id (sanitized; empty = none). Echoed on the
    // response and written to the request JSONL, so an external trace joins
    // the server's req_id.
        std::string log_client_request_id;
    // Tracing: the incoming traceparent plus the timing the span needs
    // (queue, first token); filled where the numbers become known.
    RequestSpan trace;
    bool log_skip = false;
    // --max-queued-tokens reservation (#2408), shared with the ServerRequest it is submitted as.
    std::shared_ptr<QueuedTokenLease> queued_lease;
};

// gpt-oss, Muse: a whole-reply constraint starts in the answer's channel (harmony_skip_analysis).
inline bool harmony_final_only(const ChatRequestContext& ctx) {
    const auto& p = ctx.params;
    return imp::server::harmony_skip_analysis(imp::server::channel_protocol(ctx.snap.tpl_family),
                                              p.constrains_whole_reply(), p.has_tools);
}

// cache_creation_input_tokens (Anthropic): full prompt blocks newly written
// and pinned by this request — block-rounded prompt minus prefix-cache hits.
inline int cache_creation_tokens_(const std::shared_ptr<imp::Request>& req, int n_prompt_tokens) {
    if (!req || !req->pin_kv_prefix)
        return 0;
    int rounded = (n_prompt_tokens / imp::kKVBlockSize) * imp::kKVBlockSize;
    int creation = rounded - req->cached_tokens;
    return creation > 0 ? creation : 0;
}

// usage.prompt_tokens_details.evicted_tokens: context lost to StreamingLLM eviction mid-
// generation (roadmap gap 6), else only a WARN the caller never sees. Null when nothing to report.
// add_spec_usage_ (AUDIT_ARCH_2026 C-6): per-request speculation counters, vendor-prefixed keys
// in completion_tokens_details, present only when a verify ran or mtp_k=auto declined the head.
inline void add_spec_usage_(nlohmann::ordered_json& usage, const std::shared_ptr<imp::Request>& req) {
    if (!req)
        return;
    const bool declined = imp::spec_decline_is_reportable(req->spec_decline);
    if (!declined && req->spec_verifies == 0 && req->spec_drafted == 0)
        return;
    auto& d = usage["completion_tokens_details"];
    d["imp_spec_drafted"] = req->spec_drafted;
    d["imp_spec_accepted"] = req->spec_accepted;
    d["imp_spec_emitted"] = req->spec_emitted;
    d["imp_spec_verify_steps"] = req->spec_verifies;
    if (declined) {
        d["imp_spec_declined"] = imp::spec_decline_name(req->spec_decline);
        d["imp_spec_declined_detail"] = imp::spec_decline_detail(req->spec_decline);
    }
}

// SpecFieldParse: "speculative" body field, true/false (every drafter on/off) or {"mtp_k":N}
// (0<=N<=armed, head only). armed_mtp_k bounds the accepted range (0 = no head); without a
// model loaded the bound is the device chain cap, so this is testable model-less.
struct SpecFieldParse {
    bool ok = true;
    int spec_override = -1;
    int mtp_k = -1;
    std::string error;
};

// The three MTP facts the contract below needs, read once per request off the
// server atomics (a model swap can move them mid-request).
template <typename State, typename Snap>
inline void snapshot_mtp_state_(const State& state, Snap& snap) {
    snap.mtp_armed_k = state.armed_mtp_k.load(std::memory_order_relaxed);
    snap.mtp_head_present = state.mtp_head_present.load(std::memory_order_relaxed);
    snap.caps = imp::EngineCapabilities::from_bits(state.caps_bits.load(std::memory_order_relaxed));
    snap.sae_width = state.sae_width.load(std::memory_order_relaxed);
    snap.mtp_head_loaded = state.mtp_head_loaded.load(std::memory_order_relaxed);
}

// Resolve the per-request speculation contract onto an engine Request. One
// helper so the three submission sites (chat core, /v1/completions, and the
// dialect shims through the first) cannot resolve it three ways.
inline void apply_spec_contract_(imp::Request& req, int spec_override, int spec_mtp_k, int armed_k,
                                 bool head_present, bool head_loaded) {
    req.spec_override = spec_override;
    req.spec_mtp_k = spec_mtp_k;
    imp::MtpRequestState ms;
    ms.requested_k = spec_mtp_k;
    ms.armed_k = armed_k;
    ms.head_present = head_present;
    ms.head_loaded = head_loaded;
    ms.forced_off = spec_override == 0;
    req.spec_decline = imp::mtp_resolve_request(ms).reason;
}

inline SpecFieldParse parse_spec_field_(const nlohmann::ordered_json& body, int armed_mtp_k) {
    SpecFieldParse out;
    if (!body.contains("speculative"))
        return out;
    const auto& sp = body["speculative"];
    if (sp.is_boolean()) {
        out.spec_override = sp.get<bool>() ? 1 : 0;
        return out;
    }
    if (!sp.is_object()) {
        out.ok = false;
        out.error = "\"speculative\" must be a boolean or an object of the form {\"mtp_k\": N}";
        return out;
    }
    if (!sp.contains("mtp_k"))
        return out;  // an empty object asks for nothing
    const auto& k = sp["mtp_k"];
    const int ceiling = armed_mtp_k > 0 ? armed_mtp_k : imp::kSpecRequestMaxMtpK;
    if (!k.is_number_integer()) {
        out.ok = false;
        out.error = "\"speculative.mtp_k\" must be an integer in 0.." + std::to_string(ceiling);
        return out;
    }
    const int v = k.get<int>();
    if (v < 0 || v > ceiling) {
        out.ok = false;
        out.error = "\"speculative.mtp_k\" is " + std::to_string(v) + ", outside the accepted range 0.." +
                    std::to_string(ceiling) +
                    (armed_mtp_k > 0 ? " (the MTP chain depth this server armed)"
                                     : " (no MTP head is armed; the bound is the device chain cap)");
        return out;
    }
    out.mtp_k = v;
    return out;
}

inline nlohmann::ordered_json prompt_tokens_details_(const std::shared_ptr<imp::Request>& req,
                                                     int n_prompt_tokens) {
    if (!req)
        return nlohmann::ordered_json();
    // cached_tokens is always present, 0 on a miss: OpenAI sends the field with
    // 0 and a client probing once at startup reads "absent" as "unsupported" (#1980).
    nlohmann::ordered_json details = {{"cached_tokens", std::max(0, req->cached_tokens)}};
    if (req->cached_tokens > 0 || req->pin_kv_prefix) {
        const int creation = cache_creation_tokens_(req, n_prompt_tokens);
        if (creation > 0)
            details["cache_creation_tokens"] = creation;
    }
    if (req->evicted_kv_tokens > 0)
        details["evicted_tokens"] = req->evicted_kv_tokens;
    return details;
}

// g_in_anthropic_shim: set when a shim handler (messages/responses/count_tokens) delegates to
// handle_chat_completions, suppressing the inner request-log entry so the call logs once.
extern thread_local bool g_in_anthropic_shim;

// Sets it for a scope: a throw out of the inner handler (a bad_alloc, a parser) must not leave the thread
// silent.
struct ShimScope {
    ShimScope() { g_in_anthropic_shim = true; }
    ~ShimScope() { g_in_anthropic_shim = false; }
    ShimScope(const ShimScope&) = delete;
    ShimScope& operator=(const ShimScope&) = delete;
};

// Set by the non-streaming path to the stop sequence that ended the
// generation, empty otherwise. Read by the Anthropic shim, which cannot
// recover it from the OpenAI body (#1550).
extern thread_local std::string g_shim_stop_sequence;

// ---------------------------------------------------------------------------
// Shared server-private helpers (definitions split across handlers_*.cpp).
// ---------------------------------------------------------------------------

// Defined in handlers.cpp.
bool ensure_model_loaded(ServerState& state, const std::string& requested_model, httplib::Response& res);

// Retry-After on every "swap or suspend pending" 503: 1 s, the smallest whole value.
inline constexpr int kModelBusyRetryAfterSeconds = 1;
// 503 + Retry-After, OpenAI envelope (the /v1/messages shims re-wrap it).
void send_model_busy(httplib::Response& res, const std::string& message);

// Caller holds state.mtx. A lease on the loaded model, or null with the 503 set on `res` while a
// swap/suspend is pending. Take it with every snapshot of state.tok / state.model / state.ctx.
std::shared_ptr<ModelLease> lease_model_locked(ServerState& state, httplib::Response& res);
// The same for a route that decodes or scores: 400 for an encoder-only model, which has no scheduler or KV.
std::shared_ptr<ModelLease> lease_generator_locked(ServerState& state, httplib::Response& res);
// Takes state.mtx itself: idle resume, then the lease and the model pointer it pins (tokenize routes).
std::shared_ptr<ModelLease> lease_model_snapshot(ServerState& state, httplib::Response& res, ImpModel& model,
                                                 int* max_seq_len = nullptr);

// /metrics (C-13): the loaded engine pinned by a lease, or null (none loaded, swap pending). Never
// waits on state.mtx (#889). Read the engine only via metrics_snapshot() and its locked allocator.
struct EngineScrape {
    std::shared_ptr<ModelLease> lease;
    imp::Engine* engine = nullptr;
};
EngineScrape lease_engine_for_scrape(ServerState& state);

// Takes state.mtx and submits when the engine runs AND `lease` is of the current load epoch.
// False = nothing submitted, the caller answers 503 + Retry-After.
bool submit_for_lease(ServerState& state, const std::shared_ptr<ModelLease>& lease,
                      const std::shared_ptr<ServerRequest>& req);

// The one wait before state.model / state.ctx are freed (swap, suspend, idle unload). Caller holds
// state.mtx: released while other handlers' leases drain (server.model_swap_drain_ms), re-held
// after. New requests get 503 from the first line to the destructor; on a timeout nothing changed.
class ModelExclusiveScope {
public:
    explicit ModelExclusiveScope(ServerState& state);
    ~ModelExclusiveScope();
    ModelExclusiveScope(const ModelExclusiveScope&) = delete;
    ModelExclusiveScope& operator=(const ModelExclusiveScope&) = delete;
    bool acquired() const { return result_ == ModelLifetimeGate::Exclusive::Acquired; }
    // Why not: another swap/suspend is pending, or N handlers outlived the budget.
    std::string refusal() const;
    // What is left of the budget for BatchingEngine::pause(), never under 1000 ms.
    int pause_budget_ms() const;

private:
    ServerState& state_;
    ModelLifetimeGate::Exclusive result_;
    int budget_ms_ = 0;
    int waited_ms_ = 0;
    int readers_left_ = 0;
};
// max_n: --max-n, the only cap on `n` (0 = none).
bool validate_sampling_params(const json& body, httplib::Response& res, int max_n);

// Rejects a constraint imp cannot compile with 400 instead of answering
// unconstrained (#1256). Called from validate_sampling_params.
bool validate_constraints(const json& body, httplib::Response& res);

// Rejects a content part this server cannot read (video_url, a malformed
// image_url part) instead of answering as if it had been understood.
bool validate_content_parts(const json& body, httplib::Response& res);

// Same content-part rule as validate_content_parts, for the Anthropic body, run BEFORE
// anthropic_to_openai_body deletes an unreadable block and leaves nothing to find downstream.
bool anthropic_unreadable_block(const json& body, std::string& why);

// Rejects a tool_choice that contradicts the request (names a tool that is not
// there, or demands a call with no tools).
bool validate_tool_choice(const json& body, httplib::Response& res);

// client_request_id: sanitized client X-Request-Id (empty = none), written as
// "client_request_id" so an external trace joins the server req_id. trace carries the
// OTLP timing/traceparent from the same accounting point.
void log_request_jsonl(ServerState& state, bool skip, const std::chrono::system_clock::time_point& t_start,
                       const std::string& req_id, const std::string& endpoint, const std::string& client_ip,
                       const std::string& raw_body, double latency_ms, int prompt_tokens,
                       int completion_tokens, const char* finish_reason, const json& response_body,
                                              const std::string& client_request_id = "", const RequestSpan* trace = nullptr);
bool parse_chat_request_params(const httplib::Request& req, httplib::Response& res, ServerState& state,
                               ChatRequestContext& ctx);
bool snapshot_state_and_tokenize_(httplib::Response& res, ServerState& state, ChatRequestContext& ctx);

// imp extensions this load or this request cannot honour (logit_lens, banned_strings): the 400 message
// and its field, or an empty message. chat_extensions.cpp.
struct ExtensionError {
    std::string message;
    const char* param = nullptr;
    const char* code = nullptr;  // "unsupported_feature": the load's forward lacks it (C-6)
};
ExtensionError extension_error(const ChatRequestContext& ctx);
// The first request field asking for a feature c says this load lacks, or nullptr (C-6).
const char* unsupported_feature_field(const ChatRequestParams& p, const imp::EngineCapabilities& c);
// Classifier-free guidance (row 117): "cfg_scale" in [1, 10], "cfg_negative_prompt"; "" or the 400 message.
std::string parse_cfg_fields(const nlohmann::ordered_json& body, ChatRequestParams& p);
// SAE (row 116): "sae_features" 0..kSaeMaxTopN, "sae_clamp" {"id": value}; "" or the 400 message for *field.
std::string parse_sae_fields(const nlohmann::ordered_json& body, ChatRequestParams& p, const char** field);
// Copies the rewind (banned_strings, banned_regex) and SAE fields of p onto req.
void apply_rewind_and_sae(imp::Request& req, const ChatRequestParams& p);
// The shadow prompt into ctx.snap.cfg_tokens: the messages with the system message replaced by
// cfg_negative_prompt (dropped when empty), rendered like the main prompt. No-op without guidance.
void cfg_render_negative(ChatRequestContext& ctx, bool force_thinking);

// Reply thinking state from the rendered prompt tail; appends <think>\n when it opens
// (handlers_chat_thinking.cpp).
void settle_thinking_from_prompt_(ChatRequestContext& ctx);
// EOS, or a template stop id: the reply carries no text for it (handlers_chat_thinking.cpp).
bool structural_stop_(const ChatRequestContext& ctx, int32_t token);
// stream_driver.cpp's think_opener rule for the non-stream reply: <think> stays when reasoning is split.
bool think_opener_kept_(const ServerState& state, const ChatRequestContext& ctx, int32_t token);
// build_imp_request_: single params->request mapping for all four ctx-based submission sites
// (chat stream/non-stream, /v1/messages stream, /v1/responses stream) - was hand-copied per
// site and drifted (#941). completion_idx offsets the seed for n>1; stream forces per-step decode (#754).
std::shared_ptr<imp::Request> build_imp_request_(const ChatRequestContext& ctx,
                                                 const std::vector<int32_t>& input_tokens, int completion_idx,
                                                 bool stream);
// 503 for an admission refusal (handlers_chat.cpp): recurrent = no recurrent-state slot could be
// committed, which read as "prompt needs more KV blocks" and sent the caller to shorten it.
void send_capacity_error_(httplib::Response& res, const ServerState& state, bool recurrent);
json capacity_error_envelope_(const ServerState& state, bool recurrent);
// The one answer for an engine finish that is a refusal or a fault, on every transport (non-stream body,
// pre-commit stream refusal, streamed error frame): "capacity" 503 capacity_error, "internal_error" and a
// failed image or audio encode 500, an adapter or control vector unloaded while the request waited 404.
struct EngineFinishError {
    int status = 0;  // 0 = the finish is not an error
    json envelope;   // {"error": {...}}, the OpenAI-dialect body
};
EngineFinishError engine_finish_error_(const ServerState& state, const imp::Request* req, const char* finish);
void send_engine_finish_error_(httplib::Response& res, const EngineFinishError& err);
// Streaming handlers hold the 200 + SSE headers until admission or the first event, at most this long
// (Scheduler::kKvGrowWaitMs 10000 + 5000): a refusal inside it answers like non-streaming, true = answered.
inline constexpr int kStreamCommitHoldMs = 15000;
bool answer_refusal_before_stream_(httplib::Response& res, const ServerState& state, ServerRequest& sr,
                                   const std::function<bool()>& client_gone,
                                   int hold_ms = kStreamCommitHoldMs);
// The reasoning/content splitter both transports run (stream_driver.cpp). use_reasoning allows
// SCAN (the model decides); ctx.snap.enable_thinking starts in REASONING.
imp::server::StreamReasoningSplitter make_think_splitter_(const ChatRequestContext& ctx, bool use_reasoning);
imp::server::ChannelSplitter make_channel_splitter_(const ChatRequestContext& ctx, const ServerState& state);
// Non-streaming stop sequences match the answer only when the request has stops and a reasoning
// split applies: Harmony (final channel) or deepseek (that splitter).
bool stops_skip_reasoning_(const ChatRequestContext& ctx, const ServerState& state);
// Non-streaming wait loops (chat and /v1/completions): the finish reason that ends the request
// before its next token, or nullptr. --request-timeout -> "length" (#1590); a client that hung up
// -> "cancelled", as streaming reports it. Either cancels the engine request and counts it.
const char* nonstream_should_stop_(ServerState& state, ServerRequest& sr,
                                   std::chrono::steady_clock::time_point start,
                                   const std::function<bool()>& client_gone);
// Defined in handlers_chat_nonstream.cpp.
void nonstream_chat_response_(httplib::Response& res, ServerState& state, ChatRequestContext& ctx,
                              std::shared_ptr<imp::Request>& imp_req,
                              std::shared_ptr<ServerRequest>& server_req,
                              const std::vector<int32_t>& saved_tokens, const std::string& comp_id,
                              int64_t created);

// Defined in handlers_chat_stream.cpp.
void stream_chat_response_(httplib::Response& res, ServerState& state, ChatRequestContext& ctx,
                           const std::shared_ptr<ServerRequest>& server_req);
bool run_chat_stream_(httplib::DataSink& sink, ChatRequestContext& ctx, ServerState& state,
                      const std::shared_ptr<ServerRequest>& server_req);

// Defined in handlers_messages.cpp.
// output_config.effort onto the template's list; thinking disabled -> state.disabled_thinking_effort.
void map_anthropic_effort_(ServerState& state, const json& anth_body, json& oai_body);
bool run_anthropic_stream_(httplib::DataSink& sink, ChatRequestContext& ctx, ServerState& state,
                           const std::shared_ptr<ServerRequest>& server_req, const std::string& anth_model,
                           const std::string& msg_id);
