#include "runtime/engine.h"
#include "runtime/config.h"
#include "lora/lora_batch.h"
#include "runtime/steering/request_steering.h"
#include "core/config/diagnostics.h"
#include "runtime/scheduler.h"
#include "batching_engine.h"
#include <pthread.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "core/cuda_errors.h"
#include "core/logging.h"
#include "model/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cuda_runtime_api.h>
#include <exception>
#include <stdexcept>

BatchingEngine::~BatchingEngine() { stop(); }

void BatchingEngine::start(ImpContext ctx) {
    if (running_.load()) {
        stop();
    }
    ctx_ = ctx;
    stop_requested_.store(false);
    faulted_.store(false);
    warming_.store(ctx != nullptr && ctx->engine && ctx->engine->warming(), std::memory_order_relaxed);
    pause_requested_.store(false);
    paused_.store(false);
    running_.store(true);
    worker_thread_ = std::thread(&BatchingEngine::worker_loop, this);
    notify_thread_ = std::thread(&BatchingEngine::notify_loop_, this);
}

void BatchingEngine::stop() {
    if (!running_.load())
        return;
    stop_requested_.store(true);
    queue_cv_.notify_all();
    pause_cv_.notify_all();  // wake the worker if it is parked in pause()
    nq_cv_.notify_all();
    if (notify_thread_.joinable())
        notify_thread_.join();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    running_.store(false);

    // Cancel any remaining pending requests
    refuse_pending_("cancelled");

    // Cancel active requests
    for (auto& sr : active_requests_) {
        sr->push_finish("cancelled");
    }
    active_requests_.clear();
    active_count_.store(0, std::memory_order_relaxed);
}

bool BatchingEngine::pause(int timeout_ms) {
    if (!running_.load())
        return true;  // nothing running → caller already has exclusive access
    pause_requested_.store(true);
    queue_cv_.notify_all();  // wake the worker if it is idle-waiting
    std::unique_lock<std::mutex> lock(pause_mutex_);
    bool ok = pause_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] {
        return paused_.load() || !running_.load() || stop_requested_.load();
    });
    if (!ok) {
        // Timed out waiting for the worker to drain in-flight work. Do NOT
        // proceed (driving engine->step() while the worker is live would race);
        // clear the request so the worker keeps running normally.
        pause_requested_.store(false);
        queue_cv_.notify_all();
        return false;
    }
    return true;
}

void BatchingEngine::resume() {
    pause_requested_.store(false);
    pause_cv_.notify_all();
    queue_cv_.notify_all();
}

void BatchingEngine::submit(std::shared_ptr<ServerRequest> req) { submit_all({std::move(req)}); }

void BatchingEngine::submit_all(const std::vector<std::shared_ptr<ServerRequest>>& reqs) {
    const auto now = std::chrono::steady_clock::now();
    for (const auto& r : reqs) {
        r->t_submit = now;
        register_ids_(r);
    }
    enqueue_(reqs);
}

// After a device fault or stop() nothing pops the queue: answer now, not at --request-timeout. The flags are
// read under queue_mutex_, which refuse_pending_ takes after they are set, so no request slips in between.
void BatchingEngine::enqueue_(const std::vector<std::shared_ptr<ServerRequest>>& reqs) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!faulted_.load(std::memory_order_relaxed) && !stop_requested_.load(std::memory_order_relaxed)) {
            pending_queue_.insert(pending_queue_.end(), reqs.begin(), reqs.end());
            queue_cv_.notify_one();
            return;
        }
    }
    for (const auto& r : reqs)
        r->push_finish("internal_error");
}

void BatchingEngine::refuse_pending_(const char* reason) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    for (auto& sr : pending_queue_)
        sr->push_finish(reason);
    pending_queue_.clear();
}

void BatchingEngine::fault_and_refuse_pending() {
    faulted_.store(true, std::memory_order_relaxed);
    stop_requested_.store(true, std::memory_order_relaxed);
    refuse_pending_("internal_error");
}

void finish_answered(imp::Request& r) {
    r.max_tokens = std::min(r.max_tokens, static_cast<int>(r.output_tokens.size()) + 1);
    r.recurrent_slab_ahead = true;
}

void BatchingEngine::register_ids_(const std::shared_ptr<ServerRequest>& sr) {
    if (sr->public_ids.empty())
        return;
    std::lock_guard<std::mutex> lock(ids_mutex_);
    // Paths that finish without retire_ids_ (stop, fault, LoRA/image refusal) leave expired entries.
    if (by_public_id_.size() >= 1024) {
        std::erase_if(by_public_id_, [](const auto& kv) {
            const auto p = kv.second.lock();
            return !p || p->think_phase.load(std::memory_order_acquire) == ServerRequest::kThinkDone;
        });
    }
    for (const auto& id : sr->public_ids) {
        if (id.empty())
            continue;
        // A live owner keeps its id (S-10): a second request sending the same X-Request-Id must not
        // take over the end_thinking mapping. An owner nobody reads any more is replaced: with n > 1 the
        // next completion starts while the answered one still runs to its next token.
        auto& slot = by_public_id_[id];
        const auto owner = slot.lock();
        if (!owner || owner->think_phase.load(std::memory_order_acquire) == ServerRequest::kThinkDone ||
            owner->answered.load(std::memory_order_acquire) || owner->is_cancelled())
            slot = sr;
    }
}

void BatchingEngine::retire_ids_(const std::shared_ptr<ServerRequest>& sr) {
    sr->think_phase.store(ServerRequest::kThinkDone, std::memory_order_release);
    if (sr->public_ids.empty())
        return;
    std::lock_guard<std::mutex> lock(ids_mutex_);
    for (const auto& id : sr->public_ids) {
        const auto it = by_public_id_.find(id);
        if (it == by_public_id_.end())
            continue;
        const auto p = it->second.lock();
        if (!p || p == sr)
            by_public_id_.erase(it);
    }
}

BatchingEngine::EndThinking BatchingEngine::end_thinking(const std::string& id, bool* first_call) {
    std::shared_ptr<ServerRequest> sr;
    {
        std::lock_guard<std::mutex> lock(ids_mutex_);
        const auto it = by_public_id_.find(id);
        if (it == by_public_id_.end())
            return EndThinking::NotFound;
        sr = it->second.lock();
        if (!sr) {
            by_public_id_.erase(it);
            return EndThinking::NotFound;
        }
    }
    switch (sr->think_phase.load(std::memory_order_acquire)) {
        case ServerRequest::kThinkDone:
            return EndThinking::NotFound;
        case ServerRequest::kThinkOff:
            return EndThinking::AlreadyClosed;
        case ServerRequest::kThinkNoCloser:
            return EndThinking::NoCloser;
        default:
            break;  // in a think block, or not admitted yet: the worker applies the flag
    }
    const bool was_set = sr->end_thinking.exchange(true, std::memory_order_acq_rel);
    if (first_call)
        *first_call = !was_set;
    return EndThinking::Ending;
}

void BatchingEngine::close_session(std::string session_id) {
    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        session_closes_.push_back(std::move(session_id));
    }
    queue_cv_.notify_one();
}

void BatchingEngine::apply_session_ops_(imp::KVCacheManager* kv, int ttl_s) {
    std::vector<std::string> closes;
    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        closes.swap(session_closes_);
    }
    if (kv == nullptr)  // encoder-only model: no KV, no pins
        return;
    for (const auto& id : closes)
        (void)kv->pins().close_session(id);
    const auto now = std::chrono::steady_clock::now();
    if (ttl_s <= 0 || now < next_session_sweep_)
        return;
    next_session_sweep_ = now + std::chrono::seconds(1);
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    (void)kv->pins().expire_sessions(now_ms, static_cast<int64_t>(ttl_s) * 1000);
}

int BatchingEngine::queue_depth() const {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    return static_cast<int>(pending_queue_.size()) + active_count_.load(std::memory_order_relaxed);
}

void BatchingEngine::notify_loop_() {
    std::vector<PendingDelivery> batch;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(nq_mutex_);
            nq_cv_.wait(lock, [this] {
                return !nq_.empty() || stop_requested_.load(std::memory_order_relaxed);
            });
            if (nq_.empty() && stop_requested_.load(std::memory_order_relaxed))
                return;
            batch.swap(nq_);
        }
        for (auto& d : batch) {
            if (d.finish_only)
                d.sr->push_finish(d.reason);
            else
                d.sr->push_token(d.token_id, d.is_last, d.reason, d.pos, std::move(d.extras));
        }
        batch.clear();
    }
}

std::shared_ptr<const TokenExtras> token_extras(const imp::Request& r, size_t i) {
    if (!r.logprobs || i >= r.output_logprobs.size())
        return nullptr;
    auto ex = std::make_shared<TokenExtras>();
    ex->lp = r.output_logprobs[i];
    if (i < r.output_lens.size())
        ex->lens = r.output_lens[i];
    if (r.sae_top > 0 && i < r.output_sae.size())
        ex->sae = r.output_sae[i];
    return ex;
}

namespace {
// Worker-side phase attribution (companion to diagnostics.step_timing): admission (steps
// 0-2), engine->step(), delivery staging (step 4). Enabled by diagnostics.worker_timing
// (IMP_WORKER_TIMING=1 seeds it); logs every 256 loops.
struct WorkerTiming {
    double admit = 0, step = 0, stage = 0;
    int n = 0;
    bool enabled = false;
    bool init_done = false;
};
WorkerTiming g_wt;

// Idle tick: a landed PLE device copy flips and prewarms here, off any request. Empty = no throw.
std::string poll_engine_background(imp::Engine& engine) {
    try {
        engine.poll_background(/*idle=*/true);
    } catch (const std::exception& e) {
        return std::string("engine->poll_background() threw ") + e.what();
    } catch (...) {
        return "engine->poll_background() threw a non-std exception";
    }
    return {};
}

// An engine call outside step(): a throw (VRAM short for an image, a device fault) is that call's failure.
// Uncaught on the worker thread it ends the process.
template <class Fn>
bool engine_call_ok(const char* what, const Fn& fn) {
    try {
        return fn();
    } catch (const std::exception& e) {
        IMP_LOG_ERROR("BatchingEngine: %s threw %s", what, e.what());
    } catch (...) {
        IMP_LOG_ERROR("BatchingEngine: %s threw a non-std exception", what);
    }
    return false;
}
}  // namespace

bool BatchingEngine::cancel_left_requests_() {
    const bool all = cancel_all_.load(std::memory_order_acquire);
    return engine_call_ok("cancel_request", [&] {
        for (auto& sr : active_requests_) {
            if (all)
                sr->cancel();
            if (sr->is_cancelled() && sr->request->status != imp::RequestStatus::FINISHED &&
                sr->request->status != imp::RequestStatus::CANCELLED &&
                !ctx_->engine->cancel_request(sr->request))
                sr->request->status = imp::RequestStatus::CANCELLED;  // the engine holds nothing for it
        }
        return true;
    });
}

void BatchingEngine::fail_active_requests_(const std::string& why, cudaError_t observed) {
    imp::Engine* engine = ctx_->engine.get();
    IMP_LOG_ERROR("BatchingEngine: %s - cancelling %zu active request(s)", why.c_str(),
                  active_requests_.size());
    for (auto& sr : active_requests_) {
        // Abandon: the device may be poisoned, no lane is waited on; invalidate_graphs() below
        // drops them. False = the engine holds nothing for it, only the status is left to set.
        if (sr->request->status != imp::RequestStatus::FINISHED &&
            sr->request->status != imp::RequestStatus::CANCELLED &&
            !engine->cancel_request(sr->request, imp::CancelLanes::Abandon))
            sr->request->status = imp::RequestStatus::CANCELLED;
        sr->push_finish("internal_error");
    }
    // Distinguishes a host-side throw (device clean: recover) from a CUDA fault that poisoned the
    // shared context (no recovery without a restart). Without this, a poisoned context is silently
    // cleared at the next forward() and the server returns garbage on every request.
    const cudaError_t sync_err = cudaDeviceSynchronize();
    const cudaError_t sticky = cudaGetLastError();
    if (imp::cuda_error_is_unrecoverable(observed) || imp::cuda_error_is_unrecoverable(sync_err) ||
        imp::cuda_error_is_unrecoverable(sticky)) {
        IMP_LOG_ERROR(
            "BatchingEngine: CUDA context poisoned (%s / %s / %s) - stopping the worker; "
            "the server must be restarted.",
            cudaGetErrorString(observed), cudaGetErrorString(sync_err), cudaGetErrorString(sticky));
        fault_and_refuse_pending();
    }
    // Reset engine-level transient state so the next request starts clean.
    engine->invalidate_graphs();
    engine->reset_batch_pool_cache();
    active_requests_.clear();
    active_count_.store(0, std::memory_order_relaxed);
}

void BatchingEngine::worker_loop() {
    // Best-effort scheduling boost for the ONE thread driving the GPU: token delivery at 32
    // streams wakes up to 32 SSE handler threads that detokenise/write between steps, and the OS
    // preempts this thread among them (measured 6.4ms/step, 19% of the period, outside the
    // engine). Higher priority keeps the GPU driver loop scheduled; EPERM (no CAP_SYS_NICE) is
    // silently accepted.
    {
        sched_param sp{};
        sp.sched_priority = 10;
        if (pthread_setschedparam(pthread_self(), SCHED_RR, &sp) != 0) {
            errno = 0;
            if (setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), -10) == 0)
                IMP_LOG_INFO("BatchingEngine: worker niced to -10");
        } else {
            IMP_LOG_INFO("BatchingEngine: worker on SCHED_RR prio 10");
        }
    }
    imp::Engine* engine = ctx_->engine.get();
    imp::KVCacheManager* kv_mgr = engine->kv_manager();
    if (!g_wt.init_done) {
        g_wt.enabled = engine->runtime_config().diagnostics->worker_timing;
        g_wt.init_done = true;
    }

    while (!stop_requested_.load(std::memory_order_relaxed)) {
        auto wt0 = std::chrono::steady_clock::now();
        warming_.store(engine->warming(), std::memory_order_relaxed);  // mirrored for /ready, /health
        // Graceful pause handshake: when a caller wants exclusive engine access (embeddings/blocking
        // vision) via pause(), in-flight generations are NOT cancelled - stepping continues until
        // active work drains, then parks here until resume(). New pending requests stay queued
        // (not admitted, not cancelled) so they run after resume; the caller holds state.mtx so no new
        // chat can be submitted while parked.
        if (pause_requested_.load(std::memory_order_relaxed) && active_requests_.empty()) {
            std::unique_lock<std::mutex> lock(pause_mutex_);
            paused_.store(true);
            pause_cv_.notify_all();
            pause_cv_.wait(lock, [this] {
                return !pause_requested_.load(std::memory_order_relaxed) ||
                       stop_requested_.load(std::memory_order_relaxed);
            });
            paused_.store(false);
            continue;
        }

        // 1. Drain incoming queue and add new requests to the scheduler
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);

            // If no active work, wait for new requests (with timeout to check
            // stop / pause). When a pause is pending we still need to wake so
            // step 0 can park, hence the predicate also watches pause_requested_.
            if (active_requests_.empty() && pending_queue_.empty()) {
                queue_cv_.wait_for(lock, std::chrono::milliseconds(10), [this] {
                    return !pending_queue_.empty() ||
                           stop_requested_.load(std::memory_order_relaxed) ||
                           pause_requested_.load(std::memory_order_relaxed);
                });
                if (stop_requested_.load(std::memory_order_relaxed))
                    break;
            }

            // While a pause is pending, do not admit new pending requests —
            // let active work drain so step 0 can park. Leaving them queued
            // preserves them for after resume().
            if (!pause_requested_.load(std::memory_order_relaxed)) {
                // Move all pending requests to active
                while (!pending_queue_.empty()) {
                    // Per-request LoRA (AUDIT_ARCH_2026 E-1, lora/lora_batch.h). Single-adapter engine: the
                    // adapter is engine-global (executor pointer, decode graphs), so a request naming a
                    // different one waits until in-flight requests drain, then this thread switches and
                    // admits it. FIFO barrier: nothing behind it admits meanwhile, so it can't starve behind
                    // same-adapter traffic. Mixed engine (server.lora_batch_adapters > 1, roadmap row 129):
                    // any loaded adapter batches with the requests in flight.
                    const int want_lora = pending_queue_.front()->request->lora_id;
                    const auto& st = engine->steering();
                    const imp::LoraGate gate = imp::lora_gate(st.lora_mixed(), want_lora, st.active_lora(),
                                                              st.lora_loaded(want_lora),
                                                              !active_requests_.empty());
                    if (gate == imp::LoraGate::kWait)
                        break;
                    if (gate == imp::LoraGate::kRefuse ||
                        (gate == imp::LoraGate::kSwitch &&
                         !engine_call_ok("lora_set", [&] { return engine->lora_set(want_lora); }))) {
                        auto sr = std::move(pending_queue_.front());
                        pending_queue_.pop_front();
                        sr->request->status = imp::RequestStatus::CANCELLED;
                        sr->push_finish("lora_unavailable");
                        continue;
                    }
                    // Control vector (roadmap row 114): engine-global like the adapter, same barrier.
                    const auto& want_req = *pending_queue_.front()->request;
                    if (want_req.cvec_id != engine->steering().active_control_vector() ||
                        (want_req.cvec_id != 0 &&
                         want_req.cvec_scale != engine->steering().active_control_vector_scale())) {
                        if (!active_requests_.empty())
                            break;
                        if (!engine_call_ok("control_vector_set", [&] {
                                return engine->control_vector_set(want_req.cvec_id, want_req.cvec_scale);
                            })) {
                            auto sr = std::move(pending_queue_.front());
                            pending_queue_.pop_front();
                            sr->request->status = imp::RequestStatus::CANCELLED;
                            sr->push_finish("control_vector_unavailable");
                            continue;
                        }
                    }
                    auto sr = std::move(pending_queue_.front());
                    pending_queue_.pop_front();

                    // Per-request vision: encode the image on THIS worker thread (serialized, shares the
                    // encoder
                    // workspace, must not run concurrently with step()). Result lands in request->vision_emb;
                    // the
                    // request then batches with text like any other, no engine pause.
                    if (!sr->request->images.empty() && !engine_call_ok("image encode", [&] {
                            return engine->media().encode_image_for(*sr->request);
                        })) {
                        sr->request->status = imp::RequestStatus::CANCELLED;
                        sr->push_finish("image_encode_failed");
                        continue;
                    }
                    // Audio clips: same worker, same splice buffer (vision_emb at the audio token).
                    if (!sr->request->audios.empty() && !engine_call_ok("audio encode", [&] {
                            return engine->media().encode_audio_for(*sr->request);
                        })) {
                        sr->request->status = imp::RequestStatus::CANCELLED;
                        sr->push_finish("audio_encode_failed");
                        continue;
                    }

                    sr->notified_count = sr->request->output_tokens.size();
                    // queue_ms is closed when the scheduler puts the request into its first batch
                    // (Request::t_scheduled), not here: this queue drains every loop, so a stamp here would
                    // measure loop latency, never the wait behind max_batch_size and KV admission
                    // (AUDIT_ARCH_2026 C-5).
                    engine->add_request(sr->request);
                    active_requests_.push_back(std::move(sr));
                }
            }
            active_count_.store(static_cast<int>(active_requests_.size()), std::memory_order_relaxed);
        }
        apply_session_ops_(kv_mgr, engine->runtime_config().server.session_ttl_s);

        if (active_requests_.empty()) {
            // Idle tick (every 10 ms wait): session ops, cancels and resets since the last step
            // reach /metrics without a step (C-13).
            if (const std::string why = poll_engine_background(*engine); !why.empty()) {
                fail_active_requests_(why, cudaSuccess);
                continue;
            }
            engine->publish_metrics_snapshot();
            decode_batch_last.store(0, std::memory_order_relaxed);
            // The split below runs only while something is active: idle, imp_queue_running kept the
            // last batch's count (1 after every single request).
            queue_running.store(0, std::memory_order_relaxed);
            continue;
        }

        // Queue split for /metrics (C-5): what the engine holds behind
        // max_batch_size / KV admission versus what is in a batch.
        {
            imp::Scheduler* sch = engine->scheduler();
            const int running = sch ? sch->active_count() : 0;
            const int held = sch ? sch->pending_count() : 0;
            std::lock_guard<std::mutex> lock(queue_mutex_);
            queue_waiting.store(static_cast<int64_t>(pending_queue_.size()) + held,
                                std::memory_order_relaxed);
            queue_running.store(running, std::memory_order_relaxed);
        }

        // Cancelled requests before stepping, through the engine's 1 cancel entry point: it collects
        // every lane that still writes the sequence's KV (pipelined step, graph burst, constrained
        // forward) before the blocks and the slot go. A request that finished in that collect stays FINISHED.
        if (!cancel_left_requests_()) {
            fail_active_requests_("cancelling a request threw", cudaSuccess);
            continue;
        }

        // Run one engine step. Wrapped in try/catch: a bug in any model/quant/cuda path that throws
        // mid-forward used to call std::terminate and kill the container, taking every other in-flight
        // request with it. Now cancels all active requests with a clear reason and keeps the worker alive.
        // Client end-of-think (#2420): the engine reads request->end_thinking only on this thread.
        for (auto& sr : active_requests_) {
            if (!sr->request->end_thinking && sr->end_thinking.load(std::memory_order_acquire))
                sr->request->end_thinking = true;
            if (sr->answered.load(std::memory_order_acquire))
                finish_answered(*sr->request);
        }

        {
            // What the engine is about to run together (#1580). Counted here rather than inside the
            // engine because the server already knows the set here, keeping the metric out of the
            // runtime's headers.
            int rows = 0;
            for (const auto& sr : active_requests_) {
                if (sr->request->status != imp::RequestStatus::FINISHED &&
                    sr->request->status != imp::RequestStatus::CANCELLED)
                    rows++;
            }
            decode_batch_last.store(rows, std::memory_order_relaxed);
            if (rows > 0) {
                decode_steps.fetch_add(1, std::memory_order_relaxed);
                decode_rows.fetch_add(rows, std::memory_order_relaxed);
                int64_t prev = decode_batch_max.load(std::memory_order_relaxed);
                while (rows > prev &&
                       !decode_batch_max.compare_exchange_weak(prev, rows, std::memory_order_relaxed)) {}
            }
        }
        auto wt1 = std::chrono::steady_clock::now();
        try {
            (void)engine->step();
        } catch (const std::exception& e) {
            fail_active_requests_(std::string("engine->step() threw ") + e.what(), cudaSuccess);
            continue;
        } catch (...) {
            fail_active_requests_("engine->step() threw a non-std exception", cudaSuccess);
            continue;
        }
        // A device fault no guard promoted to a throw (every IMP_CUDA_CHECK_* in the hot path is
        // log-only) is still in this thread's error slot. Probed before the tokens go out: a step that
        // faulted wrote no new tokens, so delivering its buffer would replay the previous step's
        // (AUDIT_ARCH_2026 D-1).
        if (const cudaError_t probe = cudaPeekAtLastError(); imp::cuda_error_is_unrecoverable(probe)) {
            fail_active_requests_(std::string("engine->step() left a sticky CUDA error: ") +
                                      cudaGetErrorString(probe),
                                  probe);
            continue;
        }

        auto wt2 = std::chrono::steady_clock::now();
        // Deliver new tokens and check for completion. Events are staged and handed to notify_loop_
        // in ONE batch: a direct push_token here would wake the SSE handler before the worker can start
        // the next GPU step.
        std::vector<PendingDelivery> staged;
        imp::Tokenizer* tok = engine->model()->tokenizer();
        const auto& stop_ids = engine->chat_template().stop_token_ids();

        auto it = active_requests_.begin();
        while (it != active_requests_.end()) {
            auto& sr = *it;
            auto& req = sr->request;
            // A pipelined row marked FINISHED publishes its KV hashes and recurrent
            // snapshot at the next drain: hold its tail until then, or a client that
            // resends the transcript at once misses the reply's cache (turn-2 cached 0
            // with every block cached, 5 of 8 sessions in one probe run).
            if (req->release_pending) {
                ++it;
                continue;
            }
            size_t current_count = req->deliverable_tokens();  // banned phrases hold back a tail
            bool is_done = (req->status == imp::RequestStatus::FINISHED ||
                            req->status == imp::RequestStatus::CANCELLED);
            bool had_new_tokens = (current_count > sr->notified_count);
            // First step after the scheduler batched it: close the queue
            // wait (submit -> first prefill batch), see t_scheduled.
            if (sr->queue_ms.load(std::memory_order_relaxed) < 0.0 &&
                req->t_scheduled.time_since_epoch().count() != 0) {
                sr->queue_ms.store(
                    std::chrono::duration<double, std::milli>(req->t_scheduled - sr->t_submit).count(),
                    std::memory_order_relaxed);
                sr->mark_admitted();  // a streaming handler commits its 200 now
            }
            // Prefill done (first token) or finished: the prompt is no longer queued work (#2408).
            if ((had_new_tokens || is_done) && sr->queued_lease)
                sr->queued_lease->release();

            // Deliver new tokens
            for (size_t i = sr->notified_count; i < current_count; i++) {
                int32_t token = req->output_tokens[i];
                bool is_last_token = is_done && (i == current_count - 1);

                if (is_last_token) {
                    // Determine finish reason
                    const char* reason = "length";
                    bool is_stop_token = false;
                    if (req->status == imp::RequestStatus::CANCELLED) {
                        // "capacity" rather than "cancelled" when the pool can never hold this prompt: the
                        // caller
                        // can act on that (shorter prompt, more VRAM), and the handler maps it to 503 instead
                        // of a
                        // silent empty completion (I6).
                        const bool capacity =
                            req->cancel_reason == imp::CancelReason::KvCapacity ||
                            req->cancel_reason == imp::CancelReason::RecurrentCapacity;
                        reason = capacity ? "capacity" : "cancelled";
                    } else if (req->ignore_eos) {
                        // ignore_eos: the engine ran to max_tokens; a final
                        // EOS / stop token is an output token like any other
                        // (the handlers count it and drop its text).
                        reason = "length";
                    } else {
                        if (tok->is_eos(token)) {  // every EOS id, incl. generation_config extras
                            reason = "stop";
                            is_stop_token = true;
                        } else {
                            for (int32_t sid : stop_ids) {
                                if (token == sid) {
                                    reason = "stop";
                                    is_stop_token = true;
                                    break;
                                }
                            }
                        }
                        // Banned tokens (e.g. <pad>) that triggered stop
                        if (!is_stop_token) {
                            for (int32_t bid : engine->stop_snapshot().vocab().banned_ids) {
                                if (token == bid) {
                                    reason = "stop";
                                    is_stop_token = true;
                                    break;
                                }
                            }
                        }
                    }
                    // The reply's ids as generated, BEFORE the client can see the finish: a
                    // follow-up turn that resends the reply then tokenizes to the same ids
                    // (transcript token reuse). The engine's own finish-time release runs
                    // a step later under the pipeline, after a fast client already sent turn 2.
                    if (req->status == imp::RequestStatus::FINISHED && !req->ignore_eos &&
                        req->n_vision_tokens == 0 && req->images.empty() && !req->vision_emb) {
                        if (const auto& store = engine->chat_template().transcript_store()) {
                            std::vector<int32_t> ids(req->input_tokens);
                            ids.insert(ids.end(), req->output_tokens.begin(), req->output_tokens.end());
                            store->remember_forwarded(*tok, stop_ids, ids);
                        }
                    }
                    if (is_stop_token) {
                        // Don't include stop/banned tokens in output text
                        staged.push_back({sr, -1, true, reason, /*finish_only=*/true});
                    } else {
                        staged.push_back({sr, token, true, reason, false, i, token_extras(*req, i)});
                    }
                } else {
                    staged.push_back({sr, token, false, nullptr, false, i, token_extras(*req, i)});
                }
            }
            // Never down: a hybrid phrase rewind shrinks output while it replays kept tokens.
            sr->notified_count = std::max(sr->notified_count, current_count);

            if (is_done) {
                // If we didn't push a finish event via the token loop
                // (request ended with no new tokens this step), push one now.
                if (!had_new_tokens) {
                    const bool capacity =
                        req->cancel_reason == imp::CancelReason::KvCapacity ||
                        req->cancel_reason == imp::CancelReason::RecurrentCapacity;
                    const char* reason = (req->status != imp::RequestStatus::CANCELLED) ? "length"
                                         : capacity                                     ? "capacity"
                                                                                        : "cancelled";
                    if (!req->output_tokens.empty() && !req->ignore_eos) {
                        int32_t last = req->output_tokens.back();
                        if (tok->is_eos(last))
                            reason = "stop";
                        for (int32_t sid : stop_ids) {
                            if (last == sid) {
                                reason = "stop";
                                break;
                            }
                        }
                    }
                    staged.push_back({sr, -1, true, reason, /*finish_only=*/true});
                }
                retire_ids_(sr);
                it = active_requests_.erase(it);
            } else {
                sr->think_phase.store(!req->in_think_block ? ServerRequest::kThinkOff
                                      : engine->stop_snapshot().think_closer_available()
                                          ? ServerRequest::kThinkOn
                                          : ServerRequest::kThinkNoCloser,
                                      std::memory_order_release);
                ++it;
            }
        }
        active_count_.store(static_cast<int>(active_requests_.size()), std::memory_order_relaxed);
        if (!staged.empty()) {
            {
                std::lock_guard<std::mutex> lock(nq_mutex_);
                nq_.insert(nq_.end(), std::make_move_iterator(staged.begin()),
                           std::make_move_iterator(staged.end()));
            }
            nq_cv_.notify_one();
        }
        if (g_wt.enabled) {
            auto wt3 = std::chrono::steady_clock::now();
            auto us = [](auto a, auto b) {
                return std::chrono::duration<double, std::micro>(b - a).count();
            };
            g_wt.admit += us(wt0, wt1);
            g_wt.step += us(wt1, wt2);
            g_wt.stage += us(wt2, wt3);
            if (++g_wt.n >= 256) {
                const double inv = 1.0 / g_wt.n;
                IMP_LOG_INFO("worker-timing (n=%d): admit %.0f us, engine-step %.0f, stage %.0f",
                             g_wt.n, g_wt.admit * inv, g_wt.step * inv, g_wt.stage * inv);
                g_wt = {};
                g_wt.enabled = true;
                g_wt.init_done = true;
            }
        }
    }
}
