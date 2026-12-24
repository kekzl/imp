#include "args.h"
#include "common/exit_codes.h"
#include "handlers.h"
#include "client_error_log.h"
#include "cors.h"
#include "trust_boundary.h"
#include "utils.h"
#include "webui_asset.h"  // generated: IMP_WEBUI_HTML
#include "model/hf_fetch.h"
#include "model/hf_hub.h"
#include "runtime/config.h"
#include "core/process_diag.h"
#include "runtime/process_diag_install.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include "request_field_types.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <utility>

using json = nlohmann::ordered_json;

// is_inference_endpoint: routes gated by --max-concurrent admission control. /v1/messages and
// /v1/embeddings were once omitted, silently bypassing it (non-stream /v1/messages calls
// handle_chat_completions() directly, without re-entering pre-routing).
static bool is_inference_endpoint(const std::string& path) {
    return path == "/v1/chat/completions" || path == "/v1/completions" || path == "/infill" ||
           path == "/v1/responses" || path == "/v1/messages" || path == "/v1/embeddings" ||
           path == "/v1/rerank" || path == "/rerank" || path == "/v1/decide" || path == "/v1/score";
}

// Set by the pre-routing hook when it entered the in-flight gate for this
// request, cleared by the post-routing hook; httplib runs both on the worker
// thread that serves the request (AUDIT_ARCH_2026 E-2).
static thread_local bool t_inflight_entered = false;

// is_rate_limited_endpoint: a WIDER set than --max-concurrent (which protects the engine) -
// --rate-limit stops a client hammering the process itself. #1615: tokenization (BPE walk on a
// server thread) and /admin/suspend (global state) were reachable at any rate; exemptions here are
// deliberate.
static bool is_rate_limited_endpoint(const std::string& path) {
    if (path == "/health" || path == "/metrics")
        return false;
    return true;
}

// --lora, --control-vector, --sae: attached once to the loaded model. False = refused, message on stderr.
static bool attach_startup_adapters(ServerState& state, const ServerArgs& args) {
    // --lora NAME=PATH: load PEFT adapters once; requests select by name.
    // An adapter needs its base model resident, so this combination is refused
    // at startup rather than silently dropping the adapters.
    if (!args.loras.empty() && !state.model_loaded()) {
        fprintf(stderr, "Error: --lora requires --model (adapters attach to a loaded base model)\n");
        return false;
    }
    // The worker already runs and its idle tick steps the engine: parked while adapters attach.
    const bool attach = !args.loras.empty() || !args.control_vectors.empty() || !args.sae_dir.empty();
    if (attach && state.batching && !state.batching->pause(state.runtime_config.server.model_swap_drain_ms)) {
        fprintf(stderr, "Error: the engine did not park for the adapter load\n");
        return false;
    }
    for (const auto& [name, path] : args.loras) {
        int32_t id = 0;
        if (imp_lora_load(state.ctx, path.c_str(), &id) != IMP_SUCCESS) {
            fprintf(stderr, "Failed to load LoRA adapter '%s' from %s\n", name.c_str(), path.c_str());
            return false;
        }
        const int32_t server_id = state.next_lora_id++;
        state.loras[name] = ServerState::LoraEntry{server_id, id, path};
        printf("LoRA adapter loaded: %s (id=%d) from %s\n", name.c_str(), server_id, path.c_str());
    }

    // --control-vector NAME=PATH: llama.cpp cvector GGUF, selected per request by name.
    if (!args.control_vectors.empty() && !state.model_loaded()) {
        fprintf(stderr, "Error: --control-vector requires --model (vectors are shaped for one model)\n");
        return false;
    }
    for (const auto& [name, path] : args.control_vectors) {
        int32_t id = 0;
        if (imp_control_vector_load(state.ctx, path.c_str(), &id) != IMP_SUCCESS) {
            fprintf(stderr, "Failed to load control vector '%s' from %s\n", name.c_str(), path.c_str());
            return false;
        }
        state.control_vectors[name] = ServerState::ControlVectorEntry{id, path};
        printf("Control vector loaded: %s (id=%d) from %s\n", name.c_str(), id, path.c_str());
    }

    // --sae DIR (row 116): one SAE for the loaded model.
    if (!args.sae_dir.empty()) {
        int32_t width = 0;
        if (!state.model_loaded() || imp_sae_load(state.ctx, args.sae_dir.c_str(), &width) != IMP_SUCCESS) {
            fprintf(stderr, "Error: --sae %s needs --model and an SAE shaped for it\n", args.sae_dir.c_str());
            return false;
        }
        state.sae_path = args.sae_dir;
        state.sae_width.store(width, std::memory_order_relaxed);
        printf("SAE loaded: %s (%d features)\n", args.sae_dir.c_str(), width);
    }
    if (attach && state.batching)
        state.batching->resume();
    return true;
}

static int run_server(int argc, char** argv) {
    ServerArgs args = parse_server_args(argc, argv);

    printf("IMP Server %s\n", imp_version());

    ServerState state;
    state.default_max_tokens = args.max_tokens_set ? args.max_tokens : 0;  // 0 = remaining context
    state.default_think_budget = args.think_budget;
    state.default_args = args;

    // Loads imp.conf + --set overrides, stashed for Engine::init (replaces the RuntimeConfig::install
    // process-wide singleton). load_model_into_state re-stashes the same snapshot before each Engine
    // construction, since the server may load/swap models at runtime.
    std::vector<std::string> rejected_overrides;
    state.runtime_config = imp::RuntimeConfig::load(args.config_path, args.config_overrides, &rejected_overrides);
    if (!rejected_overrides.empty()) {
        // Serving with a configuration the operator did not ask for is worse
        // than refusing to start.
        for (const auto& bad : rejected_overrides)
            fprintf(stderr, "Error: --set %s\n", bad.c_str());
        fprintf(stderr, "See imp.conf.reference for the key names.\n");
        return 1;
    }
        imp::process_diag_install(state.runtime_config);
        state.tracer.init(state.runtime_config.server.otlp_endpoint,
                          state.runtime_config.server.otlp_service_name, imp_version());
        imp::set_pending_runtime_config(state.runtime_config);

        // --model is optional: model-less start still answers /health, /v1/models, /metrics, and the
        // first request naming a model in --models-dir auto-loads it (ensure_model_loaded); an
        // unresolvable name is 503, never a silent success. Lets CI run the shipping binary GPU-less (#1302).
        ImpModelFormat resolved_format = IMP_FORMAT_GGUF;
        std::string resolved_model;
        if (imp::hf::is_hf_uri(args.model_path)) {
            // hf://org/repo[:file]: download into the HF cache (container side), then load from disk.
            const std::string fetched = imp::hf::fetch_model(args.model_path, args.revision);
            if (fetched.empty()) {
                fprintf(stderr, "Failed to fetch model: %s\n", args.model_path.c_str());
                return 1;
            }
            args.model_path = fetched;
        }
        if (!args.model_path.empty()) {
            resolved_model = imp::resolve_model_auto(args.model_path, resolved_format, args.revision);
            if (resolved_model.empty()) {
                fprintf(stderr, "Failed to resolve model: %s\n", args.model_path.c_str());
                return 1;
            }
            if (resolved_model != args.model_path) {
                printf("Resolved model: %s -> %s (%s)\n", args.model_path.c_str(), resolved_model.c_str(),
                       resolved_format == IMP_FORMAT_SAFETENSORS ? "SafeTensors" : "GGUF");
            }
    }

    // Models directory: explicit --models-dir overrides, else the resolved model's parent.
    if (!args.models_dir.empty()) {
        state.models_dir = args.models_dir;
    } else if (!resolved_model.empty()) {
        auto parent = std::filesystem::path(resolved_model).parent_path().string();
        if (!parent.empty())
            state.models_dir = parent;
    }
    if (!state.models_dir.empty()) {
        printf("Models directory: %s\n", state.models_dir.c_str());
    }

    // Binds the listen socket before the (slow) model load so a port conflict fails in <1s (#760),
    // not after a full load. Routes register once the model is ready; listen_after_bind() then
    // starts accepting.
    httplib::Server svr;
    if (svr.bind_to_port(args.host, args.port) == 0) {
        fprintf(stderr, "Failed to start server on %s:%d: port already in use\n", args.host.c_str(),
                args.port);
        return 1;
    }

    if (resolved_model.empty()) {
        if (state.models_dir.empty()) {
            printf(
                "No model: started model-less and no --models-dir to auto-load from — "
                "inference endpoints answer 503.\n");
        } else {
            printf(
                "No model: started model-less — the first request naming a model in %s "
                "loads it.\n",
                state.models_dir.c_str());
        }
    } else {
        printf("Loading model: %s\n", resolved_model.c_str());
        std::string error = load_model_into_state(state, resolved_model);
        if (!error.empty()) {
            fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
    }

    if (!attach_startup_adapters(state, args))
        return 1;

    // (svr was created + bound to the port above, before the model load.)

    // Limit request body size to 100 MiB (prevents DoS via large base64 images)
    svr.set_payload_max_length(static_cast<size_t>(100) * 1024 * 1024);

    // Connection-level limits (#1622): previously whatever cpp-httplib's build-time defaults were
    // (unreadable - the library is fetched at a pinned tag, not vendored). Write timeout (600s) is
    // deliberately asymmetric to the 60s read timeout: a streamed completion writes as long as it generates.
    svr.set_read_timeout(args.read_timeout, 0);
    svr.set_write_timeout(args.write_timeout, 0);
    svr.set_keep_alive_max_count(args.keep_alive_max);
    // Disables Nagle on accepted sockets (cpp-httplib defaults it OFF): the streaming path writes one
    // small SSE frame per token, and Nagle would delay it behind the peer's ACK (~40ms), adding ITL a
    // network client observes. Loopback and throughput are unaffected either way.
    svr.set_tcp_nodelay(true);
    // Worker pool sized to COVER CONCURRENT STREAMS, not cores: a streamed completion holds its
    // worker for the whole generation, and the httplib default (max(8,cores-1)) queued the tail
    // of a 32-stream burst 4-7s late (2026-08-25). +8 covers health/admin while every stream slot is held.
    // Task queue is bounded at exactly one pool's worth; past that httplib closes the connection at
    // once (AUDIT_ARCH_2026 E-2: an unbounded queue hung 9/10 requests with no timer instead of 429).
    svr.new_task_queue = [&args] {
        const size_t workers = static_cast<size_t>(args.max_concurrent) + 8;
        return new httplib::ThreadPool(workers, /*max_n=*/0, /*mqr=*/workers);
    };

    // Store API key and limits in state
    state.api_key = args.api_key;
    state.cors_origins = parse_cors_origins(args.cors_origins);
    if (!state.cors_origins.empty())
        printf("CORS: %zu allowed origin(s) (--cors-origins %s)\n", state.cors_origins.size(),
               args.cors_origins.c_str());
    state.bind_host = args.host;
    state.allowed_hosts = imp_server::default_allowed_hosts(args.host,
                                                            parse_cors_origins(args.allowed_hosts));
    if (state.allowed_hosts.empty())
        printf("Host check: loopback names only (bound to %s; --allowed-hosts adds names)\n",
               args.host.c_str());
    state.lora_dir = args.lora_dir.empty() ? state.models_dir : args.lora_dir;
    state.metrics_require_auth = args.metrics_require_auth;
    state.max_concurrent = args.max_concurrent;
    state.request_timeout = args.request_timeout;
    state.rate_limiter.limit = args.rate_limit;
    state.idle_unload_seconds.store(args.idle_unload_seconds);
    state.touch_activity();

    // --max-input-tokens <n>: reject prompts whose tokenized length exceeds
    // <n> with HTTP 400 before prefill (0 = disabled).
    state.max_input_tokens = args.max_input_tokens;
    state.max_queued_tokens = args.max_queued_tokens;
    state.max_n = args.max_n;
    state.max_batch_items = args.max_batch_items;
    state.max_logit_bias = args.max_logit_bias;
    state.max_images = args.max_images;
    state.max_video_frames = args.max_video_frames;
    {
        imp_server::responses::ResponseStoreLimits lim;
        lim.ttl_seconds = args.responses_store_ttl;
        lim.max_entries = static_cast<size_t>(args.responses_store_max_entries);
        lim.max_bytes = static_cast<size_t>(args.responses_store_max_mib) << 20;
        state.response_store.set_limits(lim);
    }

    // --trusted-proxy a,b,c
    {
        const std::string& tp = args.trusted_proxies;
        size_t pos = 0;
        while (pos < tp.size()) {
            size_t comma = tp.find(',', pos);
            if (comma == std::string::npos)
                comma = tp.size();
            std::string one = tp.substr(pos, comma - pos);
            const size_t b = one.find_first_not_of(" \t");
            const size_t e = one.find_last_not_of(" \t");
            if (b != std::string::npos)
                state.rate_limiter.trusted_proxies.insert(one.substr(b, e - b + 1));
            pos = comma + 1;
        }
        if (!state.rate_limiter.trusted_proxies.empty())
            printf("Trusted proxies: %zu (X-Forwarded-For believed from these peers)\n",
                   state.rate_limiter.trusted_proxies.size());
    }
    if (!args.log_requests_path.empty()) {
        if (state.request_logger.open(args.log_requests_path)) {
            printf("Request logging: appending JSONL to %s\n", args.log_requests_path.c_str());
        }
    }

    // CORS headers + API key auth on every response
    svr.set_pre_routing_handler([&state](const httplib::Request& req, httplib::Response& res) {
        // No CORS headers unless --cors-origins allows the Origin (#2402); the web UI is same-origin.
        const std::string acao = cors_allow_origin(state.cors_origins, req.get_header_value("Origin"));
        if (!acao.empty()) {
            res.set_header("Access-Control-Allow-Origin", acao);
            res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
            res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
        }
        if (!state.cors_origins.empty() && acao != "*")
            res.set_header("Vary", "Origin");

        // Trust boundary (S-3), every route incl. /health: a rebound DNS name reads nothing, a
        // cross-site page changes nothing, /admin/* refuses form and text/plain bodies.
        if (!imp_server::host_allowed(req.get_header_value("Host"), state.bind_host, state.allowed_hosts)) {
            send_dialect_error(res, req.path, 403, "permission_error", "permission_error",
                               "Host header not allowed: add the name to --allowed-hosts");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!imp_server::origin_allowed(req.method, req.get_header_value("Origin"),
                                        req.get_header_value("Host"), state.cors_origins)) {
            send_dialect_error(res, req.path, 403, "permission_error", "permission_error",
                               "cross-origin request refused: add the Origin to --cors-origins");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (req.path.starts_with("/admin/") &&
            !imp_server::admin_content_type_ok(req.get_header_value("Content-Type"))) {
            send_dialect_error(res, req.path, 415, "invalid_request_error", "invalid_request_error",
                               "/admin/* takes Content-Type: application/json (or no body)");
            return httplib::Server::HandlerResponse::Handled;
        }

        // /metrics is exempt from auth/limits by default (stock Prometheus scrape works out of the box),
        // but leaks model name, d_model, and cumulative token counts - --metrics-require-auth folds it
        // back under the api_key check (#1207).
        const bool metrics_exempt = (req.path == "/metrics" && !state.metrics_require_auth);
        if (req.path == "/health" || req.path == "/ready" || metrics_exempt || req.method == "OPTIONS")
            return httplib::Server::HandlerResponse::Unhandled;

        // Shutting down: a request httplib accepted before the listener stopped
        // is refused rather than started into the teardown (AUDIT_ARCH_2026 E-6).
        if (g_draining.load(std::memory_order_relaxed) && is_inference_endpoint(req.path)) {
            send_dialect_error(res, req.path, 503, "server_error", "overloaded_error",
                               "Server is shutting down");
            return httplib::Server::HandlerResponse::Handled;
        }

        // API-key enforcement uses a constant-time compare (api_key_matches/bearer_token_matches,
        // utils.cpp, unit-tested in test-core). Accepts both OpenAI `Authorization: Bearer` and
        // Anthropic `x-api-key` so either SDK works unmodified. Before admission (S-16): an
        // unauthenticated flood takes no rate budget or in-flight slot and never sees a 429.
        if (!state.api_key.empty()) {
            std::string auth = req.get_header_value("Authorization");
            std::string xkey = req.get_header_value("x-api-key");
            if (!api_key_matches(auth, xkey, state.api_key)) {
                send_dialect_error(res, req.path, 401, "invalid_request_error", "authentication_error",
                                   "Invalid API key");
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        // Rate limiting (per-peer, everything but /health and /metrics)
        if (state.rate_limiter.limit > 0 && is_rate_limited_endpoint(req.path)) {
            const std::string ip = state.client_key(req);
            if (!state.check_rate_limit(ip)) {
                // Both dialects call this rate_limit_error; only the envelope
                // differs, and this site shipped the OpenAI one to every
                // endpoint (#1551).
                send_dialect_error(res, req.path, 429, "rate_limit_error", "rate_limit_error",
                                   "Rate limit exceeded");
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        // The in-flight depth read takes state.mtx, which a model swap or /admin/suspend can hold for
        // minutes: a blocking acquire here parked every arriving worker inside the load-shedding guard
        // until the thread pool was gone (AUDIT_ARCH_2026 F2-3). A lock timeout means "engine busy", 503.
        if (state.max_concurrent > 0 && is_inference_endpoint(req.path)) {
            // A swap or suspend holds `mtx` for its whole duration and says so in an atomic, so
            // the one case worth shedding for is readable without touching the lock. An idle
            // suspend is let through: the handler resumes it (#2199).
            if (state.swapping.load() || (state.suspended.load() && !state.idle_suspended.load())) {
                // A swap ends on its own (bounded by server.model_swap_drain_ms + the load).
                if (state.swapping.load())
                    res.set_header("Retry-After", "1");
                send_dialect_error(res, req.path, 503, "server_error", "overloaded_error",
                                   "Server busy (model swap or suspend in progress), retry shortly");
                return httplib::Server::HandlerResponse::Handled;
            }
            int queue = 0;
            {
                std::unique_lock<std::timed_mutex> lock(state.mtx, kObservabilityLockTimeout);
                // Timing out here is ordinary contention between request threads, which answering
                // 503 turned into a failure: a concurrent burst on Qwen3.8-Flash-Next lost 5 of 8
                // requests to it, all blaming a model swap that was not happening. The depth read
                // is a pre-check anyway; inflight.try_enter below is the gate that decides.
                if (lock.owns_lock() && state.batching)
                    queue = state.batching->queue_depth();
            }
            if (queue >= state.max_concurrent) {
                // Anthropic's name for "too many in flight right now" is
                // overloaded_error (529 upstream; the status here stays 429,
                // which is what this server's own docs and clients expect).
                send_dialect_error(res, req.path, 429, "rate_limit_error", "overloaded_error",
                                   "Server overloaded, too many concurrent requests");
                return httplib::Server::HandlerResponse::Handled;
            }
            // The depth read above is check-then-submit (a race let N workers all read "63 in flight" and
            // all get admitted, AUDIT_ARCH_2026 E-2). This gate counts admitted handlers atomically instead;
            // the post-routing hook on the same thread releases it.
            if (!state.inflight.try_enter(state.max_concurrent)) {
                send_dialect_error(res, req.path, 429, "rate_limit_error", "overloaded_error",
                                   "Server overloaded, too many concurrent requests");
                return httplib::Server::HandlerResponse::Handled;
            }
            t_inflight_entered = true;
        }

        // Idle clock (#2199): every admitted POST except /admin/* counts as activity.
        if (req.method == "POST" && !req.path.starts_with("/admin/"))
            state.touch_activity();

        return httplib::Server::HandlerResponse::Unhandled;
    });

    // CORS preflight
    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) { res.status = 204; });

    // Web UI — embedded at build time (see cmake/embed_webui.cmake), so the
    // server has no asset directory to locate.
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(IMP_WEBUI_HTML, "text/html; charset=utf-8");
    });

    svr.Get("/health", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_health(req, res, state);
    });

    svr.Get("/ready",
            [&state](const httplib::Request& req, httplib::Response& res) { handle_ready(req, res, state); });

    svr.Get("/v1/models", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res, state);
    });

    // The only path-parameter route in this server (#1599). A model id can
    // contain a slash (a HuggingFace repo id), so the pattern is greedy.
    svr.Get(R"(/v1/models/(.+))", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_model_retrieve(req, res, state, req.matches[1].str());
    });

    // /props (llama.cpp shape), /info (TGI shape), and /v1/models (vLLM max_model_len) all expose
    // context length so a client written for any of the three auto-detects it without a hardcoded table.
    svr.Get("/props", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_props(req, res, state);
    });

    svr.Get("/info", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_info(req, res, state);
    });

    svr.Post("/v1/chat/completions", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_chat_completions(req, res, state);
    });

    svr.Post("/v1/responses", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res, state);
    });
    svr.Get(R"(/v1/responses/([^/]+))", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_responses_get(req, res, state);
    });
    svr.Delete(R"(/v1/responses/([^/]+))", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_responses_delete(req, res, state);
    });

    svr.Post("/v1/completions", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_completions(req, res, state);
    });
    // llama.cpp fill-in-the-middle; /v1/completions takes `suffix` for the same prompt (#2201).
    svr.Post("/infill", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_infill(req, res, state);
    });

    // Anthropic-compatible Messages API. Supports both non-streaming and
    // native incremental SSE streaming (real per-token, not synthetic replay).
    svr.Post("/v1/messages", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_messages(req, res, state);
    });

    // Anthropic token counting (Claude Code uses it for context tracking /
    // auto-compaction). Tokenizes exactly like a real request, no generation.
    svr.Post("/v1/messages/count_tokens", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_count_tokens(req, res, state);
    });

    svr.Post("/v1/rerank", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_rerank(req, res, state);
    });
    // Cohere and TEI clients post to the unversioned path; vLLM serves both.
    svr.Post("/rerank", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_rerank(req, res, state);
    });
    svr.Post("/v1/decide", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_decide(req, res, state);
    });
    svr.Post("/v1/score", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_score(req, res, state);
    });
    svr.Post("/v1/embeddings", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_embeddings(req, res, state);
    });

    svr.Post("/tokenize", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_tokenize(req, res, state);
    });

    svr.Post("/detokenize", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_detokenize(req, res, state);
    });

    svr.Post("/admin/suspend", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_suspend(req, res, state);
    });

    svr.Post("/admin/resume", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_resume(req, res, state);
    });

    svr.Post("/admin/lora/load", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_lora_load(req, res, state);
    });

    svr.Post("/admin/lora/unload", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_lora_unload(req, res, state);
    });

    svr.Post(R"(/v1/sessions/([^/]+)/close)", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_session_close(req, res, state);
    });

    svr.Post(R"(/v1/requests/([^/]+)/end_thinking)",
             [&state](const httplib::Request& req, httplib::Response& res) {
                 handle_end_thinking(req, res, state);
             });

    svr.Get("/metrics", [&state](const httplib::Request& req, httplib::Response& res) {
        handle_metrics(req, res, state);
    });

    // Global exception handler: every escaping exception becomes a JSON error envelope, never a bare
    // "500 Internal Server Error". json::exception (parse_error, or type_error.316 echoing bad bytes)
    // maps to 400; everything else is a genuine 500, still JSON. dump_safe cannot throw on bad bytes.
    svr.set_exception_handler([](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
        try {
            std::rethrow_exception(std::move(ep));
        } catch (const nlohmann::ordered_json::exception& e) {
            const std::string field = wrong_field_type_message(req.body);
            send_dialect_error(res, req.path, 400, "invalid_request_error", "invalid_request_error",
                               field.empty() ? std::string(e.what()) : field);
        } catch (const std::exception& e) {
            send_dialect_error(res, req.path, 500, "server_error", "api_error", e.what());
        } catch (...) {
            send_dialect_error(res, req.path, 500, "server_error", "api_error", "unknown internal error");
        }
    });

    // Wraps any >=400 response that would go out with an EMPTY body (e.g. an unmatched route's bare
    // httplib 404) in the standard JSON error envelope - a client doing
    // r.json()["error"]["message"] got a parse error instead (#1302). A body already present is untouched.
    // #2279: one WARN line per 4xx with the reason sent. Here, not in post-routing: httplib calls this
    // for every status >= 400 before it compresses the body.
    auto log_client_error = [](const httplib::Request& req, const httplib::Response& res) {
        if (res.status >= 400 && res.status < 500)
            IMP_LOG_WARN("%s", client_error_log_line(res.status, req.method, req.path, res.body).c_str());
    };
    svr.set_error_handler([log_client_error](const httplib::Request& req, httplib::Response& res) {
        if (!res.body.empty()) {
            log_client_error(req, res);
            return httplib::Server::HandlerResponse::Unhandled;
        }
        const bool not_found = res.status == 404;
        // Echoes method+path sanitized and truncated (#1618): raw client bytes fed straight into
        // .dump() threw json::type_error.316 on ill-formed UTF-8, so a 404 for a bad path produced a 500
        // with an empty body instead.
        const std::string msg = not_found ? "Unknown endpoint: " + sanitize_for_echo(req.method, 16) + " " +
                                                sanitize_for_echo(req.path, 128)
                                          : "Request failed with status " + std::to_string(res.status);
        // api_error, not server_error: the latter is not an Anthropic error
        // type (#1556).
        const char* anthropic_type = not_found           ? "not_found_error"
                                     : res.status >= 500 ? "api_error"
                                                         : "invalid_request_error";
        const char* openai_type = res.status >= 500 ? "server_error" : "invalid_request_error";
        const int status = res.status;
        send_dialect_error(res, req.path, status, openai_type, anthropic_type, msg);
        log_client_error(req, res);
        return httplib::Server::HandlerResponse::Handled;
    });

    // Track failed requests via post-routing
    svr.set_post_routing_handler([&state](const httplib::Request& req, httplib::Response& res) {
        // Leave the in-flight gate the pre-routing hook entered on this
        // thread (E-2). Conditional on the flag, not on the path: a request
        // the hook refused before entering must not be counted out.
        if (t_inflight_entered) {
            t_inflight_entered = false;
            state.inflight.leave();
        }
        // X-Request-Id is echoed on EVERY response, including refusals, so a client can join its trace
        // (has_header avoids double-setting it when a generation handler already did). sanitize_for_echo
        // turns CR/LF into '.' as the header-injection guard.
        if (!res.has_header("X-Request-Id")) {
            const std::string cid = req.get_header_value("X-Request-Id");
            if (!cid.empty())
                res.set_header("X-Request-Id", sanitize_for_echo(cid, 128));
        }
        // A probe's 503 while the model loads is its answer, not a failed request.
        const bool probe = req.path == "/ready" || req.path == "/health";
        if (res.status >= 500)
            state.metrics.requests_failed += probe ? 0 : 1;
        // 4xx is where this server puts every refusal it is designed to make (tools/imp-server/CLAUDE.md);
        // counting only 5xx left that whole surface invisible (#1579). Separate series: "the server
        // broke" and "the server refused" want different alerts.
        else if (res.status >= 400)
            state.metrics.requests_rejected++;
    });

    // Graceful shutdown on SIGINT/SIGTERM
    g_server.store(&svr, std::memory_order_relaxed);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (!state.api_key.empty())
        printf("API key: enabled\n");
    if (state.max_concurrent > 0)
        printf("Max concurrent: %d\n", state.max_concurrent);
    if (state.request_timeout > 0)
        printf("Request timeout: %ds\n", state.request_timeout);
    if (state.rate_limiter.limit > 0)
        printf("Rate limit: %d req/min per peer\n", state.rate_limiter.limit);
    if (state.max_input_tokens > 0)
        printf("Max input tokens: %d\n", state.max_input_tokens);
    if (state.max_queued_tokens > 0)
        printf("Max queued tokens: %lld\n", static_cast<long long>(state.max_queued_tokens));
    if (state.idle_unload_seconds.load() > 0)
        printf("Idle unload: suspend after %d s idle, resume on next request\n",
               state.idle_unload_seconds.load());

    // Idle timer (#2199): 1 s poll, so the suspend starts at most 1 s past the TTL.
    std::atomic<bool> idle_stop{false};
    std::thread idle_thread;
    if (state.idle_unload_seconds.load() > 0) {
        idle_thread = std::thread([&state, &idle_stop] {
            while (!idle_stop.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 10 && !idle_stop.load(std::memory_order_relaxed); ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (!idle_stop.load(std::memory_order_relaxed))
                    idle_unload_tick(state);
            }
        });
    }

    {
        const auto lim = state.response_store.limits();
        if (lim.enabled())
            printf("Responses store: ttl %llds, max %zu entries, %zu MiB (LRU)\n",
                   static_cast<long long>(lim.ttl_seconds), lim.max_entries, lim.max_bytes >> 20);
        else
            printf("Responses store: off (explicit store=true answers 400)\n");
    }
    start_power_metrics();
    printf("Server listening on http://%s:%d\n", args.host.c_str(), args.port);
    printf("Endpoints:\n");
    printf("  GET    /                    web UI — open this in a browser\n");
    printf("  GET    /health\n");
    printf("  GET    /v1/models            (vLLM max_model_len + llama.cpp meta.n_ctx_train)\n");
    printf("  GET    /props               llama.cpp-compatible context probe (n_ctx)\n");
    printf("  GET    /info                TGI-compatible context probe (max_total_tokens)\n");
    printf("  POST   /v1/chat/completions\n");
    printf("  POST   /v1/responses          OpenAI Responses API (Agents SDK / Codex dialect)\n");
    printf("  GET    /v1/responses/{id}     stored response (store=true); DELETE removes it\n");
    printf("  POST   /v1/completions       `suffix` = fill-in-the-middle\n");
    printf("  POST   /infill               llama.cpp fill-in-the-middle\n");
    printf("  POST   /v1/messages          Anthropic-compatible (streaming + non-streaming)\n");
    printf("  POST   /v1/messages/count_tokens\n");
    printf("  POST   /v1/embeddings\n");
    printf("  POST   /v1/rerank            (also /rerank) cross-encoder reranking\n");
    printf("  POST   /v1/decide            closed-choice letter scoring, no decoding\n");
    printf("  POST   /v1/score             softmax over candidate tokens at the last position\n");
    printf("  POST   /tokenize\n");
    printf("  POST   /detokenize\n");
    printf("  POST   /admin/suspend       Park weights in host RAM, free the GPU\n");
    printf("  POST   /admin/resume        Restore weights, serve again\n");
    printf("  POST   /admin/lora/load     Load a PEFT LoRA adapter {path, name?}\n");
    printf("  POST   /admin/lora/unload   Unload a LoRA adapter {id} or {name}\n");
    printf("  POST   /v1/sessions/{id}/close  release a session_id prefix pin\n");
    printf("  POST   /v1/requests/{id}/end_thinking  end a running request's think block\n");
    printf("  GET    /metrics             Prometheus metrics\n");
    fflush(stdout);

    // listen_after_bind() returns false both on stop() and on a listen failure, and both used to exit
    // 0 - a supervisor restarting on non-zero never restarted a server that failed to listen (#1584).
    // g_server (nulled by the signal handler) distinguishes "asked to stop" from "could not serve".
    int exit_status = 0;
    // listen_after_bind() returns once every handler has: only a second thread can bound that wait.
    std::atomic<bool> served{false};
    std::thread drain_watch([&state, &served] { shutdown_drain_watch(state, served); });
    if (!svr.listen_after_bind()) {
        if (!g_server.load(std::memory_order_relaxed)) {
            // Server was nulled by signal — clean shutdown
        } else {
            fprintf(stderr, "Failed to start server on %s:%d\n", args.host.c_str(), args.port);
            exit_status = imp::tools::exit_code_for(IMP_ERROR_INTERNAL);
        }
    }

    g_server.store(nullptr, std::memory_order_relaxed);
    g_draining.store(true, std::memory_order_relaxed);
    served.store(true, std::memory_order_relaxed);
    drain_watch.join();
    idle_stop.store(true, std::memory_order_relaxed);
    if (idle_thread.joinable())
        idle_thread.join();
    if (state.batching) {
        // No handler is left here (shutdown_drain_watch bounded them); this parks the worker for teardown.
        // docker-compose.yml's stop_grace_period must cover both, or `docker stop` SIGKILLs the drain.
        {
            std::unique_lock<std::timed_mutex> lock(state.mtx, std::chrono::seconds(5));
            if (lock.owns_lock()) {
                const int drain_ms = state.runtime_config.server.model_swap_drain_ms;
                if (!state.batching->pause(drain_ms))
                    fprintf(stderr, "shutdown: in-flight requests did not drain within %d ms, cancelling\n",
                            drain_ms);
            }
        }
        state.batching->stop();
        state.batching.reset();
    }
    imp_context_free(state.ctx);
    imp_model_free(state.model);
    imp_weights_snapshot_free(state.weight_snapshot);  // non-null only when suspended
    return exit_status;
}

// An exception escaping run_server ends the process with a message and exit 1, not std::terminate.
int main(int argc, char** argv) {
    try {
        return run_server(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "imp-server: fatal: uncaught exception: %s\n", e.what());
    } catch (...) {
        fprintf(stderr, "imp-server: fatal: uncaught non-standard exception\n");
    }
    return 1;
}
