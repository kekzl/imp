#pragma once
#include "tracing.h"

#include <map>

#include "args.h"
#include "batching_engine.h"
#include "output_markers.h"
#include "model/chat_template.h"
#include "model/tokenizer.h"
#include "runtime/presets.h"

#include <imp/imp.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include "model_lifetime.h"
#include "rate_limit.h"
#include "responses_store.h"

#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace imp {
struct RuntimeConfig;  // runtime/config.h, included by the TUs that read it (audit X-4)
}  // namespace imp

using json = nlohmann::ordered_json;

// /health, /metrics, /v1/models take state.mtx with this bounded timeout, never unbounded: a
// long /v1/embeddings call holds the lock for its whole computation (#889).
inline constexpr std::chrono::milliseconds kObservabilityLockTimeout{250};

// Per-request JSONL logger. Opt-in via --log-requests <path>; appends one
// line per chat/completions or messages call with the raw client body, basic
// metadata, and (for non-streaming) the assistant response. Thread-safe.
struct RequestLogger {
    std::ofstream file;
    std::mutex mtx;
    bool enabled = false;

    // Creates the file 0600 (S-13); false when it cannot be opened.
    bool open(const std::string& path);

    void log(const json& record) {
        if (!enabled)
            return;
        std::lock_guard<std::mutex> lock(mtx);
        // replace: the record echoes raw client bodies / decoded model text,
        // which can contain ill-formed UTF-8 — a plain dump() would throw
        // (json::type_error.316) and take down the request mid-log.
        file << record.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
        file.flush();
    }
};

// Prometheus-style cumulative-bucket histogram, lock-free (each observation bumps buckets+sum+count).
// Ladder is per-instance (#1577): ITL is single-digit ms, request duration/TTFT is sub-second-to-minutes.
struct LatencyHistogram {
    static constexpr int kNumBuckets = 11;
    // Sub-second-to-minutes: request duration, TTFT.
    static constexpr double kSecondsBounds[kNumBuckets] = {0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
                                                           0.5,   1.0,  2.5,   5.0,  10.0};
    // Milliseconds: inter-token latency. 400 tok/s is 2.5 ms, so the ladder
    // has to resolve either side of that; the top end covers a stalled or
    // heavily batched step.
    static constexpr double kItlBounds[kNumBuckets] = {0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075,
                                                       0.01,   0.025, 0.05,  0.1,   0.5};

    const double* bounds = kSecondsBounds;  // set once at construction
    std::atomic<int64_t> buckets[kNumBuckets] = {};
    std::atomic<int64_t> count{0};
    // Sum of observed seconds, stored as micros to keep an integer atomic.
    std::atomic<int64_t> sum_us{0};

    LatencyHistogram() = default;
    explicit LatencyHistogram(const double* ladder) : bounds(ladder) {}

    void observe(double seconds) {
        if (seconds < 0)
            seconds = 0;
        for (int i = 0; i < kNumBuckets; ++i) {
            if (seconds <= bounds[i])
                buckets[i].fetch_add(1, std::memory_order_relaxed);
        }
        count.fetch_add(1, std::memory_order_relaxed);
        sum_us.fetch_add(static_cast<int64_t>(seconds * 1e6), std::memory_order_relaxed);
    }
};

// Server-wide metrics (atomics for lock-free reads from /metrics endpoint)
struct ServerMetrics {
    // Per-endpoint request/latency series (AUDIT_ARCH_2026 E-7): imp_endpoint_*{endpoint="..."}
    // so a dashboard can separate error rate per dialect. Unlabelled totals kept for existing panels.
    enum Endpoint { kChat = 0, kCompletions, kMessages, kResponses, kEmbeddings, kRerank, kEndpointCount };
    static const char* endpoint_name(int e) {
        static const char* const names[kEndpointCount] = {"chat_completions", "completions", "messages",
                                                          "responses",        "embeddings",  "rerank"};
        return (e >= 0 && e < kEndpointCount) ? names[e] : "other";
    }
    // -1 for a path that is not a generation route (count_tokens, tokenize).
    static int endpoint_index(const std::string& path) {
        if (path == "/v1/chat/completions")
            return kChat;
        if (path == "/v1/completions")
            return kCompletions;
        if (path == "/v1/messages")
            return kMessages;
        if (path == "/v1/responses")
            return kResponses;
        if (path == "/v1/embeddings")
            return kEmbeddings;
        if (path == "/v1/rerank" || path == "/rerank")
            return kRerank;
        return -1;
    }
    struct EndpointSeries {
        std::atomic<int64_t> requests_total{0};
        LatencyHistogram request_duration;
        LatencyHistogram ttft;
        LatencyHistogram queue_time;
        LatencyHistogram inter_token{LatencyHistogram::kItlBounds};
    };
    EndpointSeries endpoint_series[kEndpointCount];
    EndpointSeries& series(Endpoint e) { return endpoint_series[e]; }
    // nullptr for a path that is not a generation route.
    EndpointSeries* series_for(const std::string& path) {
        const int i = endpoint_index(path);
        return i < 0 ? nullptr : &endpoint_series[i];
    }
    // One completed generation: the totals and the endpoint's own series.
    // ttft_ms < 0 means no token was produced. The six handler sites used to
    // spell the same nine lines each.
    void record_completion(const std::string& endpoint_path, double ms, double ttft_ms, int prompt_tokens,
                           int completion_tokens, int cached = 0) {
        requests_total++;
        tokens_prompt_total += prompt_tokens;
        tokens_completion_total += completion_tokens;
        tokens_cached_total += cached;
        last_request_duration_ms = static_cast<int64_t>(ms);
        request_duration.observe(ms / 1000.0);
        auto* es = series_for(endpoint_path);
        if (es) {
            es->requests_total++;
            es->request_duration.observe(ms / 1000.0);
        }
        if (ttft_ms >= 0.0) {
            last_ttft_ms = static_cast<int64_t>(ttft_ms);
            ttft.observe(ttft_ms / 1000.0);
            if (es)
                es->ttft.observe(ttft_ms / 1000.0);
        }
    }
    void record_queue_wait(const std::string& endpoint_path, double seconds) {
        queue_time.observe(seconds);
        if (auto* es = series_for(endpoint_path))
            es->queue_time.observe(seconds);
    }
    void record_inter_token(const std::string& endpoint_path, double seconds) {
        inter_token.observe(seconds);
        if (auto* es = series_for(endpoint_path))
            es->inter_token.observe(seconds);
    }

    std::atomic<int64_t> requests_total{0};
    std::atomic<int64_t> requests_failed{0};
    std::atomic<int64_t> tokens_prompt_total{0};
    std::atomic<int64_t> tokens_completion_total{0};
    std::atomic<int64_t> tokens_cached_total{0};  // Prefix cache hits
    std::atomic<int64_t> requests_cancelled{0};   // Client-disconnect cancellations
    // Requests flagged by POST /v1/requests/{id}/end_thinking (#2420).
    std::atomic<int64_t> think_end_requests{0};
    // requests_timed_out: server-initiated --request-timeout, distinct from requests_cancelled
    // (client gone). Without this counter a timeout was invisible (finish_reason "length" either way, #1640).
    std::atomic<int64_t> requests_timed_out{0};
    // requests_reasoning_exhausted: empty content beside a non-empty reasoning channel (budget spent
    // thinking). Same blind-spot class as requests_timed_out; per-request detail is imp_finish_detail.
    std::atomic<int64_t> requests_reasoning_exhausted{0};
    // constrained_eager_fallback: json_schema/json_mode/enforced-tools requests that also ask for
    // logprobs drop the ConstrainedPipeline fast path for eager decode (~102 vs ~235 tok/s, 8B ref, #1006).
    std::atomic<int64_t> constrained_eager_fallback{0};
    std::atomic<int64_t> last_request_duration_ms{0};
    std::atomic<int64_t> last_ttft_ms{0};  // Time to first token (ms)
    std::atomic<int64_t> model_loads_total{0};
    LatencyHistogram request_duration;  // end-to-end request latency
    LatencyHistogram ttft;              // time to first token
    // inter_token: per-TOKEN latency on a millisecond ladder, not a per-request mean on the
    // request-duration ladder (#1577), which cannot answer "how does it vary".
    LatencyHistogram inter_token{LatencyHistogram::kItlBounds};
    // Time from admission to the first decode step, i.e. how long a request
    // waited behind others. Nothing measured queueing before (#1580).
    LatencyHistogram queue_time;
    // Queue wait for a request given up on (client gone, or --request-timeout) before admission:
    // otherwise wait is only closed at first token, so a timed-out request reads as 0 in
    // imp_queue_time_seconds.
    void observe_unadmitted_queue_wait(std::chrono::steady_clock::time_point t_submit, double queue_ms) {
        if (queue_ms >= 0.0 || t_submit == std::chrono::steady_clock::time_point{})
            return;
        queue_time.observe(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_submit).count());
    }
    // requests_rejected counts 4xx refusals separately from requests_failed (5xx only, #1579):
    // "the server broke" and "the server refused" are different alerts.
    std::atomic<int64_t> requests_rejected{0};
    std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
};

struct ServerState {
    ServerState();  // handlers.cpp: owns the RuntimeConfig, so this header needs no runtime/config.h
    ~ServerState();
    ServerState(const ServerState&) = delete;
    ServerState& operator=(const ServerState&) = delete;

    ImpModel model = nullptr;
    // OTLP span exporter (server.otlp_endpoint); one span set per request.
    Tracer tracer;
    ImpContext ctx = nullptr;
    // LoRA adapters (--lora NAME=PATH or POST /admin/lora/load): name -> entry. Per-request "lora"
    // selects by name. `id` is the server's, stable across suspend/resume; `engine_id` is the
    // context's (0 while suspended). Guarded by mtx.
    struct LoraEntry {
        int32_t id = 0;
        int32_t engine_id = 0;
        std::string path;
    };
    std::map<std::string, LoraEntry> loras;
    int32_t next_lora_id = 1;
    // Control vectors (--control-vector NAME=PATH): name -> engine id (0 while suspended) + path,
    // re-loaded on resume, dropped on a model swap like LoRA. Guarded by mtx.
    struct ControlVectorEntry {
        int32_t engine_id = 0;
        std::string path;
    };
    std::map<std::string, ControlVectorEntry> control_vectors;
    // SAE (--sae DIR, row 116): re-loaded on resume, dropped on a model swap; width 0 = none loaded.
    std::string sae_path;
    std::atomic<int> sae_width{0};
    imp::Tokenizer* tok = nullptr;
    imp::ChatTemplate chat_tpl;
    bool have_template = false;
    std::string model_name;
    // Loaded once at startup (imp.conf + --set overrides). load_model_into_state
    // re-stashes this via set_pending_runtime_config() before each Engine
    // construction (server may swap models at runtime via /v1/models POST).
    std::unique_ptr<imp::RuntimeConfig> runtime_config_owner;
    imp::RuntimeConfig& runtime_config;  // = *runtime_config_owner, bound in ServerState()
    // runtime_config as the first load found it: each load resolves speculative.mtp_k=auto against this,
    // not against the keys the previous load resolved (mtp_auto_restore_startup). Null: no load yet.
    std::unique_ptr<imp::RuntimeConfig> startup_runtime_config;
    std::timed_mutex mtx;
    int default_max_tokens = 0;  // 0 = the request's remaining context (--max-tokens sets a fixed default)
    std::atomic<int> max_seq_len{0};  // written by a load, read without state.mtx (/v1/models, /props)
    // resolved_max_batch_size: the CURRENT load's resolved batch size. Feeds speculative.mtp_k=auto
    // and /health's decline reason; both read the raw CLI flag before 2026-08-29 (see id 465).
    int resolved_max_batch_size = 0;
    // Why speculative.mtp_k=auto declined the head at the CURRENT load (a static string from
    // mtp_auto_finalize), nullptr = it did not. Atomic: /health reads it without state.mtx (#888).
    std::atomic<const char*> mtp_auto_declined{nullptr};
    // armed_mtp_k: MTP depth armed by the CURRENT load (engine.spec().mtp().k()), read lock-free
    // so /health and per-request validation avoid state.mtx (#888). Written once per load under the swap
    // lock.
    std::atomic<int> armed_mtp_k{0};            // engine.spec().mtp().k()
    std::atomic<bool> mtp_head_present{false};  // checkpoint ships MTP tensors
    std::atomic<bool> mtp_head_loaded{false};   // ... and this process uploaded them
    std::atomic<uint32_t> caps_bits{0};         // Engine::capabilities().bits() of this load (C-6)
    std::atomic<bool> vision_ok{false};         // a vision encoder is loaded: image blocks are served
    std::atomic<int> next_id{0};
    std::atomic<int> next_tool_call_id{0};
    ServerArgs default_args;
    std::string models_dir;       // directory to scan for available .gguf files
    std::string api_key;          // if non-empty, require Bearer token auth
    std::vector<std::string> cors_origins;  // --cors-origins, empty = no CORS headers (#2402)
    std::string bind_host;                  // --host, accepted as a Host header name (S-3)
    std::vector<std::string> allowed_hosts;  // default_allowed_hosts(--host, --allowed-hosts)
    std::string lora_dir;                    // --lora-dir, else models_dir; empty = no runtime load (S-4)
    // --metrics-require-auth: gate /metrics behind api_key too (#1207). Default
    // off — the Prometheus scrape in monitoring/ is unauthenticated — but the
    // endpoint discloses model name, d_model and cumulative token counts.
    bool metrics_require_auth = false;
    std::atomic<bool> is_think_model{
        false};  // read without state.mtx too; model has <think> token (DeepSeek R1 etc.)
    // Anthropic thinking.type disabled -> this reasoning_effort, probed at load (vLLM resolver).
    std::string disabled_thinking_effort = "low";
    int32_t think_start_id = -1;  // <think> token ID (-1 if not present)
    int32_t think_end_id = -1;    // </think> token ID (-1 if not present)
    OutputMarkerAliases output_aliases;  // Cohere2 control tokens decoded as <think>/<tool_call> (chat path)
    // Gemma-4 emits reasoning/answer structure as "<|channel>NAME...<channel|>" (NAME: thought,
    // analysis, final, ...; closing tag often omitted on short answers). Routed out of user content
    // by the state-machine filter in handlers.cpp.
    int32_t channel_open_id = -1;       // <|channel>  (-1 if not a channel model)
    int32_t channel_close_id = -1;      // <channel|>
    int32_t channel_newline_id = -1;    // '\n' used to terminate a channel header
    float default_think_budget = 0.5f;  // fraction of max_tokens for reasoning (0=disabled, 0.5=50%)
    bool tool_fault_raw = false;        // diagnostics.tool_fault_raw
    imp::SamplingDefaults sampling_defaults;  // loaded model (#2462): imp::resolve_sampling_defaults
    ServerMetrics metrics;

    // Continuous batching engine: runs inference in a background thread,
    // allowing multiple concurrent requests to be processed together.
    std::unique_ptr<BatchingEngine> batching;

    // suspended: true while /admin/suspend has torn down model+engine (VRAM freed, weights in host
    // snapshot); inference endpoints answer 503. Atomic so /health reads it lock-free; writes hold state.mtx.
    std::atomic<bool> suspended{false};
    // --idle-unload-seconds (#2199): 0 = off. idle_suspended marks a suspend the idle timer made;
    // only that kind resumes on the next request. last_activity_ms: steady_clock ms.
    std::atomic<int> idle_unload_seconds{0};
    std::atomic<bool> idle_suspended{false};
    std::atomic<int64_t> last_activity_ms{0};
    void touch_activity() {
        last_activity_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count(),
                               std::memory_order_relaxed);
    }
    // True while load_model_into_state() runs (startup load, auto-load, swap):
    // the old engine is gone and the new one is not up. GET /ready reads it
    // without the mutex, which the swap holds for the whole load.
    std::atomic<bool> swapping{false};
    std::string loaded_model_path;             // resolved path of the loaded model
    ImpWeightSnapshot weight_snapshot = nullptr;

    // Server limits
    int max_concurrent = 64;
    int request_timeout = 1800;
    int max_input_tokens = 0;  // reject prompts longer than this many tokens (0=disabled)
    // --max-queued-tokens (#2408): prompt tokens admitted and not yet prefilled (0=off).
    int64_t max_queued_tokens = 0;
    int max_n = 4;              // cap on `n` completions (0=unlimited)
    int max_batch_items = 512;  // cap on rerank documents / embeddings input (0=unlimited)
    int max_logit_bias = 1024;  // cap on logit_bias entries (0=unlimited)
    int max_images = 8;         // cap on image parts per request (0=unlimited)
    int max_video_frames = 768;  // cap on video frames per request, all parts together (0=unlimited)

    // Rate limiting lives in its own unit so the CPU lane can test it
    // (#1614); ServerState cannot be constructed there.
    RateLimiter rate_limiter;
    // Admitted inference handlers right now (E-2); entered in pre-routing,
    // left in post-routing.
    InflightGate inflight;
    // Leases on the loaded model (C-2): taken with the snapshot under mtx, held until the handler
    // and its stream body are done. Every path that frees model/ctx drains it first.
    ModelLifetimeGate lifetime;
    // Prompt tokens of admitted requests until their first output token (#2408).
    QueuedTokenGate queued_tokens;

    // Rate-limit bucket and request-log identity of one request: X-Forwarded-For only via a
    // --trusted-proxy peer (#1614). Every handler logs this, never the raw header (S-7).
    std::string client_key(const httplib::Request& req) const {
        return rate_limiter.key(req.remote_addr, req.get_header_value("X-Forwarded-For"));
    }
    bool check_rate_limit(const std::string& ip) { return rate_limiter.allow(ip); }

    // Per-request JSONL logger (opt-in via --log-requests).
    RequestLogger request_logger;

    // Responses API store (#2206): store=true / previous_response_id. Own mutex, never state.mtx.
    imp_server::responses::ResponseStore response_store;

    bool model_loaded() const { return ctx != nullptr; }

    // obs_mtx guards a {loaded, model_name} snapshot for observability endpoints, held only for a
    // trivial copy (never across inference, #889). Published under state.mtx at every (un)load.
    std::mutex obs_mtx;
    bool obs_loaded = false;
    std::string obs_model_name;
    imp::Engine* obs_engine = nullptr;  // dereference only under a model lease (C-13)
    struct ObsStatus {
        bool loaded;
        std::string model_name;
        imp::Engine* engine;
    };
    void publish_model_status(bool loaded, const std::string& name, imp::Engine* engine = nullptr) {
        std::lock_guard<std::mutex> lk(obs_mtx);
        obs_loaded = loaded;
        obs_model_name = name;
        obs_engine = engine;
    }
    ObsStatus model_status_snapshot() {
        std::lock_guard<std::mutex> lk(obs_mtx);
        return {obs_loaded, obs_model_name, obs_engine};
    }

};

// Graceful shutdown
extern std::atomic<httplib::Server*> g_server;
// BatchingEngine::pause budgets. Even an idle worker needs a moment to wake and park, so 0 ms never succeeds:
// draining requests gets server.model_swap_drain_ms minus the time already waited, at least 1 s.
int drain_park_budget_ms(const ServerState& state, int waited_ms = 0);
// No request in flight (start-up, resume): only the worker's current background tick (Qwen4 warm-up) to end.
inline constexpr int kIdleParkBudgetMs = 60000;

// g_draining: set by the signal handler before the listener stops. Already-accepted requests get
// 503 instead of being served into teardown; main() then drains in-flight work
// (server.model_swap_drain_ms) before stopping the batching engine (AUDIT_ARCH_2026 E-6).
extern std::atomic<bool> g_draining;

void signal_handler(int sig);
std::string make_completion_id(ServerState& state);

// A `req_imp_...` id for one HTTP request: set as the `request-id` response
// header and echoed in Anthropic error bodies (#1561).
std::string make_request_id(ServerState& state);
int64_t unix_timestamp();

std::string find_model_path(const ServerState& state, const std::string& name);

// resolve_max_batch_size: --max-batch > [runtime] max_batch_size (imp.conf) > 0 (auto). One
// function because multiple callers must agree (AUDIT_ARCH_2026 G-12 removed a dead per-load
// JSON overrides object: 11 keys parsed, no request body ever populated it).
int resolve_max_batch_size(const ServerArgs& args, const imp::RuntimeConfig& runtime_cfg);

ImpConfig build_config(const ServerArgs& args, const imp::RuntimeConfig& runtime_cfg,
                       const std::string& model_path = {});
std::string load_model_into_state(ServerState& state, const std::string& path);
// The three channel_*_id of this load from its tokenizer; -1 each without the pair (C-3).
void detect_channel_markers(ServerState& state, const imp::Tokenizer& tok);

void handle_health(const httplib::Request& req, httplib::Response& res, ServerState& state);
// Readiness (AUDIT_ARCH_2026 E-5): 200 only when an inference request would be
// taken right now; 503 with a stable `code` (no_model, suspended, swapping,
// draining) otherwise. /health stays liveness and answers 200 in all four.
void handle_ready(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_models(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_model_retrieve(const httplib::Request& req, httplib::Response& res, ServerState& state,
                           const std::string& model_id);
// Context-window auto-detect probes: /props (llama.cpp n_ctx), /info (TGI max_total_tokens /
// max_input_tokens), /v1/models (vLLM max_model_len + llama.cpp meta.n_ctx_train).
void handle_props(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_info(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_chat_completions(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_completions(const httplib::Request& req, httplib::Response& res, ServerState& state);
// POST /infill: llama.cpp fill-in-the-middle over the /v1/completions path (#2201).
void handle_infill(const httplib::Request& req, httplib::Response& res, ServerState& state);
// Anthropic-compatible Messages API. Non-streaming requests are a thin shim
// over handle_chat_completions; streaming requests drive the real per-token
// batching-engine loop and emit native Anthropic SSE events incrementally.
void handle_messages(const httplib::Request& req, httplib::Response& res, ServerState& state);

// POST /v1/responses — OpenAI Responses API (Agents SDK / Codex dialect);
// reuses the chat-completions path via the transform shim (responses.h).
void handle_responses(const httplib::Request& req, httplib::Response& res, ServerState& state);
// GET / DELETE /v1/responses/{id} (#2206).
void handle_responses_get(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_responses_delete(const httplib::Request& req, httplib::Response& res, ServerState& state);
// Anthropic /v1/messages/count_tokens: same body transform + tokenize chain as
// handle_messages, but never submits to the engine; returns {"input_tokens":N}.
void handle_count_tokens(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_tokenize(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_detokenize(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_metrics(const httplib::Request& req, httplib::Response& res, ServerState& state);

// Appends the per-tier memory gauges (I7) to a /metrics body. Lives in
// metrics_memory.cpp. `engine` is leased (lease_engine_for_scrape) or null; `es` its snapshot.
namespace imp {
struct EngineMetricsSnapshot;
}  // namespace imp
void append_memory_metrics(std::string& out, imp::Engine* engine, const imp::EngineMetricsSnapshot& es);
// imp_gpu_power_watts / imp_gpu_energy_joules_total; nothing when NVML is absent. Energy counts
// from start_power_metrics() (server start).
void start_power_metrics();
void append_power_metrics(std::string& out);
// imp_fallback_total{site=...}: hits of every designed fallback (core/fallback_site.h, B-108).
void append_fallback_metrics(std::string& out);
void handle_embeddings(const httplib::Request& req, httplib::Response& res, ServerState& state);

// POST /v1/rerank (also /rerank) — Cohere/Jina/vLLM-compatible reranking.
// Scores each document against the query with a cross-encoder reranker, jointly
// in one forward. Requires a reranker model to be loaded; see handlers_rerank.cpp.
void handle_rerank(const httplib::Request& req, httplib::Response& res, ServerState& state);

// POST /v1/decide (SemIf letter scoring) and POST /v1/score (caller-given candidate tokens), #2198.
// One prefill per item, softmax over candidate logits at the last position; handlers_decide.cpp.
void handle_decide(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_score(const httplib::Request& req, httplib::Response& res, ServerState& state);

// POST /admin/suspend: snapshot weights to host RAM, tear down model/engine, free VRAM.
// POST /admin/resume: reload with the snapshot armed (warm restore). Both idempotent; standard
// api-key auth applies.
void handle_suspend(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_resume(const httplib::Request& req, httplib::Response& res, ServerState& state);

// Suspend/resume bodies without the HTTP wrapper. Caller holds state.mtx; returns the HTTP
// status (200 = done) and fills `body` (response or error envelope).
int suspend_locked(ServerState& state, json& body);
int resume_locked(ServerState& state, json& body);
// Resumes an idle (not an operator) suspend; caller holds state.mtx. False = 503 already in res.
bool resume_if_idle_locked(ServerState& state, httplib::Response& res);

// --idle-unload-seconds timer tick (#2199): suspends when no request arrived for N s and the
// engine is empty. Never blocks on state.mtx. Returns true when it suspended.
bool idle_unload_tick(ServerState& state);
// Runs beside the listener: ends the in-flight requests once the shutdown drain budget is spent.
void shutdown_drain_watch(ServerState& state, const std::atomic<bool>& served);

// POST /admin/lora/load {"path", "name"?} -> {"id", "name", "path"};
// POST /admin/lora/unload {"id"} or {"name"}. Both drain in-flight work first (#2199).
void handle_lora_load(const httplib::Request& req, httplib::Response& res, ServerState& state);
void handle_lora_unload(const httplib::Request& req, httplib::Response& res, ServerState& state);

// POST /v1/sessions/{id}/close (#2407): releases the session_id prefix pin. Idempotent, 200 for any
// valid id (unknown included); 400 when the id breaks the session_id rule.
void handle_session_close(const httplib::Request& req, httplib::Response& res, ServerState& state);

// POST /v1/requests/{id}/end_thinking (#2420): forces the reasoning closer of a pending or running
// request named by its completion/message/response id or X-Request-Id. 200 status "ending" or
// "already_closed" (idempotent), 404 unknown/finished, 409 model without a closer token.
void handle_end_thinking(const httplib::Request& req, httplib::Response& res, ServerState& state);
