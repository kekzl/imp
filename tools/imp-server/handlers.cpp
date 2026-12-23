#include "runtime/engine.h"
#include "handlers.h"
#include "handlers_internal.h"
#include "model_name_policy.h"
#include "model_context.h"
#include "model_scan.h"
#include "request_field_types.h"
#include "utils.h"
#include "tool_call.h"
#include "anthropic.h"
#include "stream_pipeline.h"

#include "api/imp_internal.h"
#include "common/mtp_auto.h"
#include "vision/image_processor.h"
#include "runtime/request.h"
#include "memory/kv_cache.h"
#include "model/hf_hub.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "runtime/think_stop_logic.h"
#include "model/mtp_head.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <random>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <cuda_runtime.h>

// Graceful shutdown
std::atomic<httplib::Server*> g_server{nullptr};
std::atomic<bool> g_draining{false};

void signal_handler(int /*sig*/) {
    fprintf(stderr, "\nShutting down...\n");
    // Order matters: the flag first, so a request that httplib accepted before
    // stop() lands gets a 503 from pre-routing rather than a generation that
    // the teardown below will cancel.
    g_draining.store(true, std::memory_order_relaxed);
    if (auto* svr = g_server.exchange(nullptr, std::memory_order_relaxed))
        svr->stop();
}

ServerState::ServerState()
    : runtime_config_owner(std::make_unique<imp::RuntimeConfig>()), runtime_config(*runtime_config_owner) {}
ServerState::~ServerState() = default;

std::string make_completion_id(ServerState& state) {
    // Counter + 64 random bits (S-10): "imp-N" alone let any client name another client's request
    // in POST /v1/requests/{id}/end_thinking. random_device = getrandom, as make_response_id.
    std::random_device rd;
    const uint64_t rnd = (static_cast<uint64_t>(rd()) << 32) ^ rd();
    return std::format("imp-{}-{:016x}", state.next_id.fetch_add(1), rnd);
}

// Request id: ties a response/error body to its JSONL request-log line (#1561). Shares the
// completion-id counter so the two ids cannot collide.
std::string make_request_id(ServerState& state) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "req_imp_%016llx",
                  static_cast<unsigned long long>(state.next_id.fetch_add(1)));
    return std::string(buf);
}

int64_t unix_timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void handle_health(const httplib::Request& /*req*/, httplib::Response& res, ServerState& state) {
    // Never block unbounded on state.mtx (a long /v1/embeddings call holds it, #889): use a short
    // timeout and fall back to the lock-free status snapshot on contention.
    bool loaded = false;
    int queue = -1;
    bool faulted = false;
    bool kv_floored = false;
    bool warming = false;
    int kv_blocks = -1;
    int kv_block_size = -1;
    int kv_ceiling = -1;
    bool kv_growable = false;
    double kv_bandwidth = 0.0;
    std::unique_lock<std::timed_mutex> lock(state.mtx, kObservabilityLockTimeout);
    if (lock.owns_lock()) {
        loaded = state.model_loaded();
        if (state.batching) {
            queue = state.batching->queue_depth();
            faulted = state.batching->faulted();
            warming = state.batching->warming();
        }
        // Reports KV capacity, not occupancy (invariant I7): callers need it before sending a long
        // prompt; harnesses need it to refuse measuring a clamped server.
        if (state.ctx && state.ctx->engine) {
            kv_floored = state.ctx->engine->metrics_snapshot().kv_pool_floored;
            if (const auto* kv = state.ctx->engine->kv_cache()) {
                kv_blocks = kv->total_blocks();
                kv_block_size = kv->block_size();
                kv_ceiling = kv->ceiling_blocks();
                kv_growable = kv->growable();
                kv_bandwidth = kv->residency_gbps();
            }
        }
        lock.unlock();
    } else {
        loaded = state.model_status_snapshot().loaded;  // queue_depth stays -1 (unknown)
    }
    // can_grow: a growable pool below its ceiling heals as the card frees (wait, do not restart);
    // distinguish from a pool stuck at its ceiling, which never will.
    const bool can_grow = kv_ceiling > kv_blocks;
    const std::string unservable = health_unservable_reason(faulted, kv_floored && !can_grow, kv_blocks,
                                                            kv_block_size);
    json body = {{"status", unservable.empty() ? "ok" : "unhealthy"},
                 {"model_loaded", loaded},
                 {"queue_depth", queue},
                 // Suspended is HEALTHY (deliberate operator state, HTTP 200):
                 // the model is parked in host RAM, POST /admin/resume serves again.
                 {"suspended", state.suspended.load()},
                 // idle_suspended: the next request resumes it (#2199). 0 = idle unload off.
                 {"idle_suspended", state.idle_suspended.load()},
                 {"idle_unload_seconds", state.idle_unload_seconds.load()},
                 // Liveness stays 200; /ready answers 503 "warming" meanwhile (requests are served).
                 {"warming", warming}};
    if (kv_blocks >= 0) {
        body["kv_blocks_total"] = kv_blocks;
        body["kv_block_size"] = kv_block_size;
        body["kv_capacity_tokens"] = static_cast<long long>(kv_blocks) * kv_block_size;
        // The ceiling a growable pool may still reach. Equal to the total for a
        // fixed pool, so a caller can compare the two rather than test a flag.
        body["kv_ceiling_blocks"] = kv_ceiling;
        // kv_pool_growable disambiguates ceiling==total: a fixed pool at capacity vs a growable pool
        // already at its ceiling look identical otherwise, and only one of them ever heals.
        body["kv_pool_growable"] = kv_growable;
        // kv_pool_bandwidth_gbps, GB/s measured at pool init (read+write). ~1500 = resident on this
        // card, ~240 = WDDM-spilled to host memory at that fraction of throughput. 0 = not measured.
        body["kv_pool_bandwidth_gbps"] = kv_bandwidth;
    }
    // #1537: name why an MTP head this checkpoint ships was declined at load (mtp_k=auto is a
    // per-server regime decision) - a container operator never sees the startup log.
    // From the atomics: a swap frees the model while this probe runs without the lock.
    if (loaded && state.mtp_head_present.load(std::memory_order_relaxed) &&
        !state.mtp_head_loaded.load(std::memory_order_relaxed)) {
        body["mtp_head_available"] = true;
        const char* declined = state.mtp_auto_declined.load(std::memory_order_relaxed);
        body["mtp_head_hint"] =
            declined != nullptr
                ? std::string(
                      "this checkpoint ships an MTP head; speculative.mtp_k=auto left it unloaded: ") +
                      declined + ". --set speculative.mtp_k=2 --set speculative.ngram=false forces it."
                : "this checkpoint ships an MTP head that is not loaded "
                  "(speculative.mtp_k=0). --set speculative.mtp_k=2 --set "
                  "speculative.ngram=false measured +27-30% single-stream decode on "
                  "Qwen3.8-27B-NVFP4 thinking chats (2026-08-27, adaptive chain "
                  "depth), for the head's VRAM (0.79 GiB).";
    }

    if (!unservable.empty()) {
        // A client has to tell a permanent 503 from a transient one, or it
        // retries a condition retrying cannot fix and burns its budget doing
        // it. The code is the stable half; the detail is for the operator.
        body["code"] = health_unservable_code(faulted, kv_floored && !can_grow);
        body["detail"] = unservable;
        res.status = 503;  // let orchestrators restart a wedged server (#874)
    }
    res.set_content(dump_safe(body), "application/json");
}

// Readiness must be a status code, not a JSON field: an orchestrator keyed on the code got
// traffic during model-less/suspend/swap states because /health said 200 for all three
// (AUDIT_ARCH_2026 E-5). No mutex: the swap holds it for the whole load, when this must answer.
void handle_ready(const httplib::Request& /*req*/, httplib::Response& res, ServerState& state) {
    const char* code = nullptr;
    // A swap or suspend destroys the worker object: read it under a lease only, null while one is pending.
    const auto lease = state.swapping.load() ? nullptr : acquire_model_lease(state.lifetime);
    const BatchingEngine* worker = lease ? state.batching.get() : nullptr;
    if (g_draining.load(std::memory_order_relaxed))
        code = "draining";
    else if (worker && worker->faulted())
        code = "engine_faulted";  // process-wide CUDA context, a swap does not clear it
    else if (state.swapping.load())
        code = "swapping";
    else if (state.suspended.load()) {
        // An idle suspend is ready: the next request resumes it (#2199).
        if (!state.idle_suspended.load())
            code = "suspended";
    } else if (!state.model_status_snapshot().loaded)
        code = "no_model";
    else if (worker && worker->warming())
        code = "warming";  // PLE device n-gram copy, then its flip and graph prewarm (Engine::warming)
    json body = {{"ready", code == nullptr},
                 {"model_loaded", state.model_status_snapshot().loaded},
                 {"suspended", state.suspended.load()},
                 {"idle_suspended", state.idle_suspended.load()}};
    if (code) {
        body["code"] = code;
        res.status = 503;
    }
    res.set_content(dump_safe(body), "application/json");
}

using imp_server::scan_model_files;

namespace {

// What the two model routes report about the loaded model, read once under the bounded lock (#889).
struct LoadedModelView {
    bool loaded = false;
    std::string name;
    int max_seq_len = 0;  // min(plan, KV pool), same number as /props and /info (#1542)
    bool vision = false;
    bool thinking = false;
    imp::EngineCapabilities caps;  // what the chat dialects refuse with 400 (C-6)
    bool effort_known = false;  // false on lock contention: the template list is read under the lock only
    std::vector<std::string> effort_values;
    std::string effort_default;
};

LoadedModelView loaded_model_view(ServerState& state) {
    LoadedModelView v;
    // kv_capacity_tokens = what the pool can actually hold, not max_seq_len (the plan); they can
    // differ hugely on a tight card (#1542). Growable pools report their ceiling, not current commit.
    long long kv_capacity_tokens = -1;
    {
        std::unique_lock<std::timed_mutex> lock(state.mtx, kObservabilityLockTimeout);
        if (lock.owns_lock()) {
            v.loaded = state.model_loaded();
            v.name = state.model_name;
            v.effort_values = state.chat_tpl.reasoning_effort_values();
            v.effort_default = state.chat_tpl.reasoning_effort_default();
            v.effort_known = true;
            if (state.ctx && state.ctx->engine) {
                if (const auto* kv = state.ctx->engine->kv_cache())
                    kv_capacity_tokens = kv_capacity_ceiling_tokens(kv->total_blocks(), kv->ceiling_blocks(),
                                                                    kv->block_size());
            }
        } else {
            ServerState::ObsStatus snap = state.model_status_snapshot();
            v.loaded = snap.loaded;
            v.name = snap.model_name;
        }
    }
    // Set once per load, read without the lock like max_seq_len.
    v.max_seq_len = servable_context_tokens(state.max_seq_len, kv_capacity_tokens);
    v.vision = state.vision_ok.load(std::memory_order_relaxed);
    v.caps = imp::EngineCapabilities::from_bits(state.caps_bits.load(std::memory_order_relaxed));
    v.thinking = state.is_think_model;
    return v;
}

json supported(bool yes) { return {{"supported", yes}}; }

// Anthropic Models API identity fields, beside the OpenAI ones on the same object.
json model_entry(const std::string& id, bool loaded) {
    const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
    return {{"id", id},
            {"object", "model"},
            {"type", "model"},
            {"display_name", id},
            {"created", unix_timestamp()},
            {"created_at", std::format("{:%FT%TZ}", now)},
            {"owned_by", "imp"},
            {"loaded", loaded}};
}

// Anthropic `capabilities` tree for what /v1/messages serves on THIS load: image_input follows the
// loaded vision encoder, thinking the tokenizer's think tokens, effort the template's own list.
json capabilities_json(const LoadedModelView& v) {
    json caps = {{"image_input", supported(v.vision)},
                 {"pdf_input", supported(false)},
                 {"citations", supported(false)},
                 {"batch", supported(false)},
                 {"code_execution", supported(false)},
                 {"structured_outputs", supported(false)},
                 {"context_management", supported(false)},
                 {"thinking",
                  {{"supported", v.thinking},
                   {"types", {{"enabled", supported(v.thinking)}, {"adaptive", supported(v.thinking)}}}}}};
    if (v.effort_known) {
        json effort = supported(!v.effort_values.empty());
        for (const char* level : {"low", "medium", "high", "xhigh", "max"})
            effort[level] = supported(std::ranges::find(v.effort_values, level) != v.effort_values.end());
        for (const auto& level : v.effort_values)
            effort[level] = supported(true);
        caps["effort"] = std::move(effort);
    }
    json& ext = caps["imp_extensions"] = json::object();  // the table the 400 reads (C-6)
    for (const auto& [name, flag] : imp::kCapabilityNames)
        ext[name] = supported(v.caps.*flag);
    return caps;
}

void set_context_fields(json& model, int tokens) {
    if (tokens <= 0)
        return;
    model["max_model_len"] = tokens;            // vLLM convention
    model["meta"] = {{"n_ctx_train", tokens}};  // llama.cpp convention
    model["max_input_tokens"] = tokens;         // Anthropic: the context window
    model["max_tokens"] = tokens;               // Anthropic: output cap, bounded by the window
}

// A model on disk this server would swap in: its context ceiling (model_context.h), without a
// null max_model_len that left clients sending prompts no load could take.
json unloaded_model_json(const std::string& id, const std::string& path, const ServerState& state) {
    json model = model_entry(id, false);
    const imp_server::DeclaredContext d = imp_server::declared_context(path);
    set_context_fields(model, imp_server::advertised_context_tokens(d.tokens,
                                                                    state.runtime_config.runtime.max_seq_len,
                                                                    d.arch_cap));
    return model;
}

json loaded_model_json(const LoadedModelView& v) {
    json model = model_entry(v.name, true);
    set_context_fields(model, v.max_seq_len);
    if (!v.effort_values.empty())
        model["meta"]["reasoning_effort"] = {{"values", v.effort_values}, {"default", v.effort_default}};
    model["capabilities"] = capabilities_json(v);
    return model;
}

}  // namespace

void handle_models(const httplib::Request& /*req*/, httplib::Response& res, ServerState& state) {
    json data = json::array();
    const LoadedModelView v = loaded_model_view(state);

    // Lists every model in the models dir (not just the loaded one) now that server.model_swap
    // makes swap-in-flight safe. Loaded model first with its servable window; others their ceiling.
    if (v.loaded)
        data.push_back(loaded_model_json(v));

    if (state.runtime_config.server.model_swap) {
        for (const auto& [fname, fpath] : scan_model_files(state.models_dir)) {
            if (v.loaded && fname == v.name)
                continue;
            data.push_back(unloaded_model_json(fname, fpath, state));
        }
    }

    // has_more / first_id / last_id: Anthropic list envelope, one page.
    json body = {{"object", "list"}, {"data", data}, {"has_more", false}};
    body["first_id"] = data.empty() ? json(nullptr) : data.front()["id"];
    body["last_id"] = data.empty() ? json(nullptr) : data.back()["id"];
    res.set_content(dump_safe(body), "application/json");
}

// GET /v1/models/{id}: client.models.retrieve(...) 404'd for lack of a path-param route (#1599).
void handle_model_retrieve(const httplib::Request&, httplib::Response& res, ServerState& state,
                           const std::string& model_id) {
    const LoadedModelView v = loaded_model_view(state);

    if (v.loaded && model_id == v.name) {
        res.set_content(dump_safe(loaded_model_json(v)), "application/json");
        return;
    }

    // A model on disk that this server would swap in. Same answer the list
    // endpoint gives for it, so the two cannot disagree.
    if (state.runtime_config.server.model_swap) {
        for (const auto& [fname, fpath] : scan_model_files(state.models_dir)) {
            if (fname != model_id)
                continue;
            res.set_content(dump_safe(unloaded_model_json(fname, fpath, state)), "application/json");
            return;
        }
    }

    // OpenAI answers a missing model with 404 and a typed envelope naming the
    // parameter, not the generic unmatched-route body.
    res.status = 404;
    json err = {{"error",
                 {{"message", "The model '" + sanitize_for_echo(model_id, 128) + "' does not exist"},
                  {"type", "invalid_request_error"},
                  {"param", "model"},
                  {"code", "model_not_found"}}}};
    res.set_content(dump_safe(err), "application/json");
}

// Snapshot {loaded, model_name, max_seq_len} for the context-length probes
// below, using the same bounded-lock / fall-back-to-snapshot discipline as the
// other observability endpoints (#889).
static void snapshot_ctx(ServerState& state, bool& loaded, std::string& model_name,
                         int& max_seq_len) {
    long long kv_capacity_tokens = -1;
    std::unique_lock<std::timed_mutex> lock(state.mtx, kObservabilityLockTimeout);
    if (lock.owns_lock()) {
        loaded = state.model_loaded();
        model_name = state.model_name;
        if (state.ctx && state.ctx->engine) {
            if (const auto* kv = state.ctx->engine->kv_cache())
                kv_capacity_tokens = kv_capacity_ceiling_tokens(kv->total_blocks(), kv->ceiling_blocks(),
                                                                kv->block_size());
        }
    } else {
        ServerState::ObsStatus snap = state.model_status_snapshot();
        loaded = snap.loaded;
        model_name = snap.model_name;
    }
    max_seq_len = state.max_seq_len;  // plain int, set once at load
    // All three probes must answer the same question with the same number
    // (docs/DEPLOYMENT.md says so), so the pool clamp applies here too (#1542).
    max_seq_len = servable_context_tokens(max_seq_len, kv_capacity_tokens);
}

// GET /props (llama.cpp-compatible): mirrors default_generation_settings.n_ctx and top-level
// n_ctx so llama.cpp auto-detect clients work unchanged against imp.
void handle_props(const httplib::Request& /*req*/, httplib::Response& res, ServerState& state) {
    bool loaded = false;
    std::string model_name;
    int max_seq_len = 0;
    snapshot_ctx(state, loaded, model_name, max_seq_len);

    json body = {{"model_path", model_name},
                 {"total_slots", state.max_concurrent},
                 {"n_ctx", max_seq_len},
                 {"default_generation_settings", {{"n_ctx", max_seq_len}}}};
    res.set_content(dump_safe(body), "application/json");
}

// GET /info — Text-Generation-Inference-compatible context probe. TGI clients
// read `max_total_tokens` (context window) and `max_input_tokens` (largest
// prompt). We expose both so a TGI-shaped auto-detect path works against imp.
void handle_info(const httplib::Request& /*req*/, httplib::Response& res, ServerState& state) {
    bool loaded = false;
    std::string model_name;
    int max_seq_len = 0;
    snapshot_ctx(state, loaded, model_name, max_seq_len);

    // TGI's max_input_tokens is the prompt cap; if the operator pinned one via
    // --max-input-tokens, honor it, otherwise it is (context - 1) to leave room
    // for at least one generated token.
    int max_input = state.max_input_tokens > 0 ? state.max_input_tokens
                    : max_seq_len > 0          ? max_seq_len - 1
                                               : 0;
    json body = {{"model_id", model_name},
                 {"max_total_tokens", max_seq_len},
                 {"max_input_tokens", max_input}};
    res.set_content(dump_safe(body), "application/json");
}

// find_model_path: name resolves only as a models_dir basename or HF cache id, never as a raw
// filesystem path (AUDIT_ARCH_2026 F2-1: {"model":"/any/x.gguf"} loaded and evicted the resident model).
std::string find_model_path(const ServerState& state, const std::string& name) {
    using imp_server::ModelNameKind;
    switch (imp_server::classify_model_name(name)) {
        case ModelNameKind::Basename: {
            auto available = scan_model_files(state.models_dir);
            for (const auto& [fname, fpath] : available) {
                if (fname == name)
                    return fpath;
            }
            return "";
        }
        case ModelNameKind::HfRepoId: {
            const std::string cache = imp::hf_cache_dir();
            if (cache.empty())
                return "";
            ImpModelFormat fmt;
            std::string resolved = imp::resolve_model_auto(name, fmt);
            // resolve_model_path() tries the id as a local path first; a
            // relative "org/repo" directory under the CWD would satisfy it.
            if (resolved.empty() || !imp_server::path_within(cache, resolved))
                return "";
            return resolved;
        }
        case ModelNameKind::Rejected:
            return "";
    }
    return "";
}

// ensure_model_loaded: resolves/loads/swaps as needed. server.model_swap (default on) drains
// in-flight generations before teardown and restores the prior model on a failed load. Unknown
// names 404 without loading anything. Caller must hold state.mtx; a swap releases and re-takes it
// while it waits for the other handlers (ModelExclusiveScope).
bool ensure_model_loaded(ServerState& state, const std::string& requested_model, httplib::Response& res) {
    // A swap/suspend waiting for its handlers released state.mtx: answer, do not queue behind it (C-2).
    if (state.lifetime.exclusive_pending()) {
        send_model_busy(res, "Server busy (model swap or suspend in progress), retry shortly");
        return false;
    }
    // Idle suspend (--idle-unload-seconds): warm resume from the snapshot, then serve (#2199).
    if (!resume_if_idle_locked(state, res))
        return false;
    // Suspended (/admin/suspend): the GPU is deliberately free — do NOT
    // auto-load a cold copy. Inference waits for POST /admin/resume.
    if (state.suspended.load()) {
        res.status = 503;
        json err = {{"error",
                     {{"message", "server suspended (weights parked in host RAM); POST /admin/resume "
                                  "to serve again"},
                      {"type", "server_error"}}}};
        res.set_content(dump_safe(err), "application/json");
        return false;
    }
    if (!state.model_loaded()) {
        // No model loaded — try to load the requested one
        std::string path = find_model_path(state, requested_model);
        if (path.empty()) {
            res.status = 503;
            json err = {
                {"error",
                 {{"message", "No model loaded and '" + requested_model + "' not found in models directory"},
                  {"type", "server_error"}}}};
            res.set_content(dump_safe(err), "application/json");
            return false;
        }
        printf("[auto-load] Loading %s...\n", requested_model.c_str());
        fflush(stdout);
        std::string error = load_model_into_state(state, path);
        if (!error.empty()) {
            res.status = 500;
            json err = {{"error", {{"message", "Auto-load failed: " + error}, {"type", "server_error"}}}};
            res.set_content(dump_safe(err), "application/json");
            return false;
        }
        printf("[auto-load] %s loaded successfully\n", requested_model.c_str());
        fflush(stdout);
        return true;
    }

    if (requested_model == state.model_name) {
        return true;  // Already loaded
    }

    // A different resolvable model triggers a swap rather than a refusal (agent harnesses run a big
    // model beside a small one); an unresolvable name falls through to 404, never a load.
    if (state.runtime_config.server.model_swap) {
        std::string path = find_model_path(state, requested_model);
        if (!path.empty()) {
            // Every other handler finishes first (never cancelled, same contract as /admin/suspend):
            // state.mtx is released for that wait only. On a timeout nothing is torn down and the
            // current model keeps serving (C-2).
            ModelExclusiveScope exclusive(state);
            if (!exclusive.acquired()) {
                send_model_busy(res, "model swap to '" + requested_model + "' not started: " +
                                         exclusive.refusal() + "; still serving '" + state.model_name + "'");
                return false;
            }
            const int drain_ms = exclusive.pause_budget_ms();
            if (state.batching && !state.batching->pause(drain_ms)) {
                state.batching->resume();
                send_model_busy(res, "model swap to '" + requested_model +
                                         "' aborted: in-flight requests did not drain within " +
                                         std::to_string(drain_ms) + "ms; still serving '" + state.model_name +
                                         "'");
                return false;
            }
            const std::string previous = state.model_name;
            const std::string previous_path = state.loaded_model_path;
            printf("[model-swap] %s -> %s\n", previous.c_str(), requested_model.c_str());
            // Adapters are shaped for the old model. Engine owns their device memory, freed by the
            // imp_context_free in load_model_into_state. Drop the ids: a request naming one is a 400.
            for (const auto& [name, entry] : state.loras)
                printf("[model-swap] dropped LoRA adapter '%s' (id=%d, path=%s): model swapped\n",
                       name.c_str(), entry.id, entry.path.c_str());
            state.loras.clear();
            for (const auto& [name, entry] : state.control_vectors)
                printf("[model-swap] dropped control vector '%s' (path=%s): model swapped\n", name.c_str(),
                       entry.path.c_str());
            state.control_vectors.clear();
            if (!state.sae_path.empty())
                printf("[model-swap] dropped SAE %s: model swapped\n", state.sae_path.c_str());
            state.sae_path.clear();
            state.sae_width.store(0, std::memory_order_relaxed);
            fflush(stdout);
            // load_model_into_state owns the teardown of the previous model and
            // builds a fresh batching engine, so the paused worker goes with it.
            std::string error = load_model_into_state(state, path);
            if (!error.empty()) {
                // The previous model is already gone at this point. Put it back,
                // or the server is left serving nothing — that (not the swap
                // itself) is what made the historical auto-swap unsafe.
                std::string restore = "not attempted";
                if (!previous_path.empty()) {
                    std::string rerr = load_model_into_state(state, previous_path);
                    restore = rerr.empty() ? "previous model restored" : "restore ALSO failed: " + rerr;
                }
                printf("[model-swap] failed: %s (%s)\n", error.c_str(), restore.c_str());
                fflush(stdout);
                res.status = 503;
                json err = {{"error",
                             {{"message", "model swap to '" + requested_model + "' failed: " + error +
                                              " — " + restore},
                              {"type", "server_error"}}}};
                res.set_content(dump_safe(err), "application/json");
                return false;
            }
            printf("[model-swap] now serving %s\n", requested_model.c_str());
            fflush(stdout);
            return true;
        }
    }

    res.status = 404;
    json err = {{"error",
                 {{"message",
                   "The model '" + requested_model + "' is not available; this server is serving '" +
                       state.model_name + "'" +
                       (state.runtime_config.server.model_swap
                            ? " and '" + requested_model + "' was not found in the models directory"
                            : " and model swapping is disabled (server.model_swap=false)")},
                  {"type", "invalid_request_error"},
                  {"param", "model"},
                  {"code", "model_not_found"}}}};
    res.set_content(dump_safe(err), "application/json");
    return false;
}

int resolve_max_batch_size(const ServerArgs& args, const imp::RuntimeConfig& runtime_cfg) {
    return args.max_batch_size > 0 ? args.max_batch_size : runtime_cfg.runtime.max_batch_size;
}

// Build ImpConfig from the server args + imp.conf.
// Engine auto-detects max_seq_len, max_batch_size, KV dtype, FP8 prefill, NVFP4 decode.
ImpConfig build_config(const ServerArgs& args, const imp::RuntimeConfig& runtime_cfg,
                       const std::string& model_path) {
    (void)model_path;
    ImpConfig config = imp_config_default();


    // max_batch_size precedence: --max-batch CLI > [runtime] max_batch_size (imp.conf) > 0 (engine
    // auto-sizes from weight footprint; >20 GiB MoE auto-picks 1). All paths must resolve here.
    config.max_batch_size = resolve_max_batch_size(args, runtime_cfg);

    // Hard per-process VRAM cap for multi-server-per-GPU deployments.
    // Precedence: --vram-budget CLI flag > [runtime] vram_budget_mb from
    // imp.conf (the engine bridges the imp.conf key itself when this is 0).
    if (args.vram_budget_mb > 0)
        config.vram_budget_mb = args.vram_budget_mb;

    config.gpu_layers = args.gpu_layers;
    if (args.ssm_fp16)
        config.ssm_state_dtype = IMP_DTYPE_FP16;
    if (args.no_cuda_graphs)
        config.enable_cuda_graphs = 0;

    // KV cache dtype: explicit CLI pins only (engine resolves `auto` itself)
    if (args.kv_fp8)
        config.kv_cache_dtype = IMP_DTYPE_FP8_E4M3;
    if (args.kv_int8)
        config.kv_cache_dtype = IMP_DTYPE_INT8;
    if (args.kv_int4)
        config.kv_cache_dtype = IMP_DTYPE_INT4;
    if (args.kv_nvfp4)
        config.kv_cache_dtype = IMP_DTYPE_NVFP4;
    if (args.kv_mxfp4)
        config.kv_cache_dtype = IMP_DTYPE_MXFP4_KV;

    // Default chunk = -1 → engine resolver picks per-arch default (512 for
    // full-attention + FP16/FP8 KV, 0 for Gemma-4 / hybrid / sub-byte KV).
    // Pass 0 via --prefill-chunk-size 0 to force single-chunk for all archs.
    config.prefill_chunk_size = args.prefill_chunk_size;

    config.use_nvfp4_decode = args.decode_nvfp4;

    if (args.dual_path_quant)
        config.dual_path_quant = 1;
    if (args.min_kv_tokens > 0)
        config.min_kv_tokens = args.min_kv_tokens;

    if (!args.mmproj_path.empty())
        config.mmproj_path = args.mmproj_path.c_str();

    // [server] prefix_cache defaults ON since the #536/#538 stale-block-table fix; PrefixCacheE2ETest
    // is the ship gate. Auto-disabled for recurrent (SSM/GDN) models in the engine.
    config.use_prefix_caching = runtime_cfg.server.prefix_cache ? 1 : 0;
    config.prefix_pin_budget_pct = runtime_cfg.server.prefix_pin_budget_pct;

    if (!args.prefix_cache_path.empty()) {
        snprintf(config.prefix_cache_path, sizeof(config.prefix_cache_path), "%s",
                 args.prefix_cache_path.c_str());
    }

    return config;
}

// Detect Gemma-4 channel model: has <|channel> and <channel|> as dedicated tokens.
// These wrap reasoning/answer headers like "<|channel>thought\n...<channel|>\n".
// We strip the headers from the user-facing content stream.
void detect_channel_markers(ServerState& state, const imp::Tokenizer& tok) {
    int32_t co = tok.find_token("<|channel>");
    int32_t cc = tok.find_token("<channel|>");
    int32_t nl = tok.find_token("\n");
    // A swap to a model without the pair must not keep the previous model's ids.
    state.channel_open_id = state.channel_close_id = state.channel_newline_id = -1;
    if (co >= 0 && cc >= 0) {
        state.channel_open_id = co;
        state.channel_close_id = cc;
        state.channel_newline_id = nl;
        printf("Channel model: <|channel>=%d, <channel|>=%d, \\n=%d\n", co, cc, nl);
    }
}

// Load a model into ServerState. Caller must hold state.mtx.
// Returns error message on failure, empty string on success.
std::string load_model_into_state(ServerState& state, const std::string& path) {
    // GET /ready answers 503 "swapping" for the whole of this function: the
    // resident engine goes away on the next lines and the new one is not up
    // until the last. Cleared on every exit path.
    state.swapping.store(true);
    struct SwapScope {
        std::atomic<bool>& flag;
        ~SwapScope() { flag.store(false); }
    } swap_scope{state.swapping};
    // Every load starts a new epoch: a snapshot of the old one is refused at submit (C-2). With a
    // model loaded the caller holds a ModelExclusiveScope, so no lease is alive below this line.
    state.lifetime.bump_epoch();

    // Stop batching engine before freeing context
    if (state.batching) {
        state.batching->stop();
        state.batching.reset();
    }

    // Publish "not loaded" for the whole load window, before the engine pointer it carries is freed;
    // republished as loaded once the context is up and the name is set (#889, C-13).
    state.publish_model_status(false, "");

    // Free existing model/context
    const bool swapping = state.ctx != nullptr || state.model != nullptr;
    if (state.ctx) {
        imp_context_free(state.ctx);
        state.ctx = nullptr;
    }
    if (state.model) {
        imp_model_free(state.model);
        state.model = nullptr;
    }
    // A swap returns the old model's VRAM before the new one plans: without the reset WDDM kept it and
    // every swap shrank the next plan (suspend.device_reset, same as /admin/suspend).
    if (swapping)
        imp_gpu_release(state.runtime_config.suspend.device_reset ? 1 : 0);
    state.tok = nullptr;
    state.have_template = false;
    state.model_name.clear();

    // Auto-detect format from path
    ImpModelFormat format = imp::is_safetensors_dir(path) ? IMP_FORMAT_SAFETENSORS : IMP_FORMAT_GGUF;

    // speculative.mtp_k=auto engages only for a single-stream server: read the RESOLVED batch size
    // (imp.conf/--set/--max-batch all count), not the raw CLI flag, or auto declines wrongly
    // (2026-08-29: cost 88.1 -> 117.2 tok/s on such a config).
    imp::tools::mtp_auto_restore_startup(state.runtime_config, state.startup_runtime_config);
    state.resolved_max_batch_size = resolve_max_batch_size(state.default_args, state.runtime_config);
    int mtp_k = imp::tools::mtp_auto_request_k(state.runtime_config);
    ImpError err = imp_model_load_ex(path.c_str(), format, /*load_mtp_head=*/mtp_k > 0 ? 1 : 0,
                                     &state.model);
    if (err != IMP_SUCCESS) {
        std::string msg = std::string("Failed to load model: ") + imp_error_string(err);
        state.model = nullptr;
        return msg;
    }
    imp::tools::mtp_attach_external_head(*state.model->model, state.runtime_config, mtp_k);
    // Resolve the pair against what the load produced, BEFORE the pending
    // config is stashed for Engine::init below.
    const imp::ModelProfile prof = imp::derive_model_profile(*state.model->model,
                                                             state.model->model->config());
    const bool gdn_hybrid = prof.is_gdn && prof.is_hybrid && !prof.has_pure_ssm;
    const bool head_loaded = state.model->model->mtp_ && state.model->model->mtp_->loaded;
    const int head_k_cap = state.model->model->mtp_ ? imp::mtp_auto_k_cap(*state.model->model->mtp_) : 0;
    // A one-chat GDN hybrid takes engine batch 2 for the bound verify; resolved_max_batch_size stays 1.
    const int engine_batch = imp::tools::mtp_auto_engine_batch(state.runtime_config,
                                                               state.resolved_max_batch_size, gdn_hybrid,
                                                               mtp_k, head_loaded, head_k_cap);
    state.mtp_auto_declined.store(
        imp::tools::mtp_auto_finalize(state.runtime_config, mtp_k, head_loaded, head_k_cap,
                                      imp::tools::mtp_auto_serving(engine_batch, gdn_hybrid)),
        std::memory_order_relaxed);
    // The enable call below takes the RESOLVED depth, not the requested one.
    mtp_k = state.runtime_config.speculative->mtp_k;
    if (mtp_k <= 0)
        state.model->model->decline_mtp_head();

    // Re-stash the runtime config before each Engine construction so take_pending_runtime_config()
    // picks it up: a runtime model load rebuilds the Engine and consumes the pending slot.
    imp::set_pending_runtime_config(state.runtime_config);
    ImpConfig config = build_config(state.default_args, state.runtime_config, path);
    config.max_batch_size = engine_batch;
    err = imp_context_create(state.model, &config, &state.ctx);
    if (err != IMP_SUCCESS) {
        std::string msg = std::string("Failed to create context: ") + imp_error_string(err);
        imp_model_free(state.model);
        state.model = nullptr;
        return msg;
    }

    // MTP drafting for the verify loop (speculative.mtp_k). Best-effort: a
    // model without a loadable head just runs without MTP drafts.
    if (mtp_k > 0) {
        ImpError mtp_err = imp_enable_mtp_spec_decode(state.ctx, mtp_k);
        if (mtp_err != IMP_SUCCESS)
            fprintf(stderr, "Warning: speculative.mtp_k=%d requested but MTP enable failed (%s); "
                            "continuing without MTP drafts\n",
                    mtp_k, imp_error_string(mtp_err));
    }
    // head_present: true when the checkpoint ships MTP tensors this load declined to upload, so a
    // concurrency-driven decline is distinguishable from "no head at all".
    state.armed_mtp_k.store(state.ctx ? state.ctx->engine->spec().mtp().k() : 0, std::memory_order_relaxed);
    state.mtp_head_loaded.store(state.model->model->mtp_ && state.model->model->mtp_->loaded,
                                std::memory_order_relaxed);
    state.mtp_head_present.store(state.mtp_head_loaded.load(std::memory_order_relaxed) ||
                                     state.model->model->mtp_head_available_unloaded_,
                                 std::memory_order_relaxed);
    // idle_unload_tick() turns itself off for a model that cannot be suspended, not for its successors.
    state.idle_unload_seconds.store(state.default_args.idle_unload_seconds);
    state.caps_bits.store(state.ctx ? state.ctx->engine->capabilities().bits() : 0u,
                          std::memory_order_relaxed);
    state.vision_ok.store(state.ctx && state.ctx->engine->media().has_vision(), std::memory_order_relaxed);

    // A trailing "/" still yields a non-empty id (#756); an HF cache snapshot dir is listed as
    // <org>/<name>, so a client sending the repo id matches instead of swapping (model_id_for_path).
    state.model_name = imp_server::model_id_for_path(path);
    state.loaded_model_path = path;  // remembered for /admin/resume
    state.publish_model_status(true, state.model_name, state.ctx->engine.get());

    // Set up tokenizer and chat template
    state.tok = state.model->model->tokenizer();
    const imp::ChatTemplate& engine_tpl = state.ctx->engine->chat_template();

    std::string chat_tpl_name = state.default_args.chat_template;
    if (chat_tpl_name == "none") {
        // No template
    } else if (chat_tpl_name != "auto") {
        auto family = imp::ChatTemplate::parse_family(chat_tpl_name);
        if (family != imp::ChatTemplateFamily::RAW) {
            state.have_template = state.chat_tpl.init(family, *state.tok);
        }
    } else {
        if (!engine_tpl.is_raw()) {
            state.chat_tpl = engine_tpl;
            state.have_template = true;
        }
    }

    // Gate prompt length on the engine's EFFECTIVE allocated context, not the model's declared max:
    // the engine VRAM-auto-sizes lower, and gating on the model max let an over-long prompt overrun
    // the KV/position buffers (SIGSEGV instead of a 400).
    state.max_seq_len = imp_context_max_seq_len(state.ctx);
    if (state.max_seq_len <= 0)
        state.max_seq_len = imp_model_max_seq_len(state.model);
    if (state.max_seq_len <= 0)
        state.max_seq_len = config.max_seq_len;

    state.tool_fault_raw = state.ctx->engine->runtime_config().diagnostics->tool_fault_raw;
    state.sampling_defaults = imp::resolve_sampling_defaults(state.model->model->config().arch,
                                                             state.model->model->generation_config());

    // Think model: <think> is a control/added token, not a plain text piece. Same predicate as the
    // engine (think_stop_logic.h): the 99 % vocab band alone missed MiniCPM5 (<think> = id 8).
    {
        int32_t ts = state.tok->find_token("<think>");
        int32_t te = state.tok->find_token("</think>");
        const bool types = state.tok->has_token_types();
        bool is_special = imp::think_logic::accept_think_token(ts, types,
                                                               types && state.tok->is_special_token(ts),
                                                               state.tok->is_added_token(ts),
                                                               state.tok->vocab_size());
        state.think_start_id = is_special ? ts : -1;
        state.think_end_id = is_special ? te : -1;
        state.is_think_model = is_special;
        // Cohere2: <|START_THINKING|>/<|END_THINKING|> sit below the 99 % band; the alias table
        // decodes them as <think>/</think> on the chat path.
        state.output_aliases = cohere_output_aliases(*state.tok);
        if (!is_special && !state.output_aliases.empty()) {
            state.think_start_id = state.output_aliases[0].id;
            state.think_end_id = state.output_aliases[1].id;
            state.is_think_model = true;
        }
        // Inkling2: <|content_thinking|> ... <|end_message|>, the closer shared with every content kind.
        if (state.output_aliases.empty()) {
            int32_t its = -1, ite = -1;
            state.output_aliases = inkling_output_aliases(*state.tok, its, ite);
            if (!state.output_aliases.empty()) {
                state.think_start_id = its;
                state.think_end_id = ite;
                state.is_think_model = true;
            }
        }
        if (state.is_think_model) {
            printf("Reasoning model: <think>=%d, </think>=%d\n", state.think_start_id, state.think_end_id);
        }
    }

    detect_channel_markers(state, *state.tok);

    // vLLM DisabledThinkingEffortResolver: render(none) with enable_thinking=false vs each effort with
    // it true (vLLM injects both); a template that ignores both gets "low". Renders on a copy: the
    // first render latches an auto-detected stop id into its template (Inkling: <|content_text|>,
    // every answer came back empty).
    state.disabled_thinking_effort = "low";
    if (state.have_template) {
        const imp::ChatTemplate tpl = state.chat_tpl;
        const std::vector<imp::ChatMessage> probe{{"user", "Hi"}};
        state.disabled_thinking_effort = imp_server::anthropic::disabled_thinking_effort(
            imp::server::channel_protocol(tpl.family()), [&](const std::string& effort) {
                if (!tpl.reasoning_effort_error(effort).empty())
                    return std::vector<int32_t>{};
                try {
                    const bool off = effort == "none";
                    return tpl.apply(*state.tok, probe, off, !off, effort);
                } catch (const std::exception&) {
                    return std::vector<int32_t>{};
                }
            });
        printf("Anthropic thinking disabled -> reasoning_effort %s\n",
               state.disabled_thinking_effort.c_str());
    }

    if (state.have_template) {
        printf("Chat template: %s\n", imp::chat_template_family_name(state.chat_tpl.family()));
    } else {
        printf("No chat template (raw mode)\n");
    }

    // Start the continuous batching engine
    state.batching = std::make_unique<BatchingEngine>();
    state.batching->start(state.ctx);
    printf("Continuous batching: started\n");

    state.metrics.model_loads_total++;
    return "";
}

bool RequestLogger::open(const std::string& path) {
    if (path.empty())
        return true;
    // 0600 (S-13): records hold full prompts and answers; ofstream applies the umask to 0666
    // (0644 under umask 022). An existing file keeps its mode.
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd >= 0)
        ::close(fd);
    file.open(path, std::ios::app);
    if (!file.is_open()) {
        fprintf(stderr, "warning: --log-requests: failed to open %s\n", path.c_str());
        return false;
    }
    enabled = true;
    return true;
}

// Validate common sampling parameters. Returns false and sets error response if invalid.
bool validate_sampling_params(const json& body, httplib::Response& res, int max_n) {
    // messages must be an array (for chat completions)
    if (body.contains("messages") && !body["messages"].is_null() && !body["messages"].is_array()) {
        res.status = 400;
        json err = {
            {"error", {{"message", "\"messages\" must be an array"}, {"type", "invalid_request_error"}}}};
        res.set_content(dump_safe(err), "application/json");
        return false;
    }

    if (body.contains("temperature")) {
        float t = body["temperature"].get<float>();
        if (t < 0.0f || t > 2.0f) {
            res.status = 400;
            json err = {{"error",
                         {{"message", "\"temperature\" must be between 0 and 2"},
                          {"type", "invalid_request_error"}}}};
            res.set_content(dump_safe(err), "application/json");
            return false;
        }
    }

    if (body.contains("top_p")) {
        float p = body["top_p"].get<float>();
        if (p < 0.0f || p > 1.0f) {
            res.status = 400;
            json err = {
                {"error",
                 {{"message", "\"top_p\" must be between 0 and 1"}, {"type", "invalid_request_error"}}}};
            res.set_content(dump_safe(err), "application/json");
            return false;
        }
    }

    // Range-checked before any get<int>() (S-15): a float outside int range is UB in that cast.
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    for (const char* key : {"max_tokens", "max_completion_tokens", "n"}) {
        // type_error.302 like the old get<int>(); main.cpp names the dialect's own field (bool included).
        if (body.contains(key) && !body[key].is_null() && !body[key].is_number())
            (void)body[key].get<int64_t>();
    }
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
        if (const std::string msg = int_field_message(body, key, 1, kIntMax); !msg.empty()) {
            send_json_error(res, 400, "invalid_request_error", msg);
            return false;
        }
    }
    const std::string n_range = max_n > 0 ? "\"n\" must be between 1 and " + std::to_string(max_n) + "." : "";
    if (const std::string msg = int_field_message(body, "n", 1, max_n > 0 ? max_n : kIntMax,
                                                  n_range.empty() ? nullptr : n_range.c_str());
        !msg.empty()) {
        send_json_error(res, 400, "invalid_request_error", msg);
        return false;
    }

    if (const std::string wrong = constraint_type_message(body); !wrong.empty()) {
        send_json_error(res, 400, "invalid_request_error", wrong);
        return false;
    }
    // The int fields of SamplingFields; a seed may be any integer (fold_seed).
    for (const auto& k : kSamplingKeys) {
        if (!std::holds_alternative<int SamplingFields::*>(k.member) || std::string_view(k.key) == "seed")
            continue;
        if (const std::string msg = int_field_message(body, k.key, std::numeric_limits<int>::min(), kIntMax);
            !msg.empty()) {
            send_json_error(res, 400, "invalid_request_error", msg);
            return false;
        }
    }
    if (const auto m = body.find("mirostat"); m != body.end() && m->is_number() && *m != 0 && *m != 2) {
        send_json_error(res, 400, "invalid_request_error", "\"mirostat\" must be 0 (off) or 2 (Mirostat v2)");
        return false;
    }

    if (const std::string range = out_of_range_message(body); !range.empty()) {
        send_json_error(res, 400, "invalid_request_error", range);
        return false;
    }

    if (!validate_constraints(body, res))
        return false;

    if (!validate_content_parts(body, res))
        return false;

    if (!validate_tool_choice(body, res))
        return false;

    return true;
}
