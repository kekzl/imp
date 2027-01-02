// Request teardown (was Engine::finish_request, finish_request_release_, cancel_sequence_,
// release_request_tables_, held_request_ in engine.cpp): one table list for finish and cancel (C-4).

#include "runtime/teardown/request_teardown.h"

#include "core/logging.h"
#include "exec/executor.h"
#include "exec/inkling_forward.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "runtime/config.h"
#include "runtime/decode_graph/decode_graph_runner.h"
#include "runtime/inkling/inkling_serving.h"
#include "runtime/output/output_capture.h"
#include "runtime/prefill/serial_prefill.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec_batch_verify_state.h"
#include "runtime/steering/request_steering.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/suffix_draft.h"

#include <chrono>
#include <vector>

namespace imp {

void RequestTeardown::release_tables(Request& req, bool finished) {
    // The 6 rows behind a device or a foreign owner; the 3 host containers go in by reference.
    if (tables_.empty())
        tables_ = make_request_table_list(EngineRequestTables<SuffixDraftIndex>{
            .kv_sequence = {.name = "kv_sequence",
                            .holds = [this](int id) { return !svc_.kv_manager->block_table(id).empty(); },
                            .release = [this](int id,
                                              const Request*) { svc_.kv_manager->free_sequence(id); }},
            .verify_spare_of = spec_.verifier().bv().spare_of,
            .verify_spare_free = spec_.verifier().bv().free,
            .phrase_ban_state = {.name = "phrase_ban_state",
                                 .holds = [this](int id) { return stop_.phrase_holds(id); },
                                 .release = [this](int id, const Request*) { stop_.phrase_release(id); }},
            .snapshot_protection = {.name = "snapshot_protection",
                                    .holds = {},
                                    .release =
                                        [this](int id, const Request*) {
                                            if (svc_.recurrent_snapshots)
                                                svc_.recurrent_snapshots->unprotect(id);
                                        }},
            .recurrent_slot_of = svc_.recurrent_slot_of,
            .recurrent_slot_free = stop_.free_slots(),
            .mtp_bind = {
                .name = "mtp_bind",
                .holds = [this](int id) { return mtp_bound(spec_.mtp().active(), spec_.mtp().pool(), id); },
                .release =
                    [this](int id, const Request* fin) {
                        // Finish only: the slot's history covers the whole answer for the next turn.
                        if (fin != nullptr)
                            spec_.mtp().carry_flush(*fin);
                        spec_.mtp().release(id);
                    }},
            .spec_suffix_index = spec_.suffix_indexes(),
            .dspark_context = {.name = "dspark_context",
                               .holds = [this](int id) { return spec_.dspark_bound(id); },
                               .release = [this](int id, const Request*) { spec_.dspark_release(id); }},
            .inkling_slot = {.name = "inkling_slot",
                             .holds =
                                 [this](int id) {
                                     const InklingSlotTable* t = svc_.executor
                                                                     ? svc_.executor->inkling_slots()
                                                                     : nullptr;
                                     return t && t->find(id) >= 0;
                                 },
                             .release =
                                 [this](int id, const Request*) {
                                     if (InklingSlotTable* t = svc_.executor ? svc_.executor->inkling_slots()
                                                                             : nullptr)
                                         t->release(id);
                                 }},
        });
    tables_.release_all(req.id, finished ? &req : nullptr);
    if (const char* left = tables_.first_holding(req.id))
        IMP_LOG_ERROR("request %d: table %s still holds an entry after its teardown", req.id, left);
    // State on the request itself: snapshot buffers, the swapped KV copy, the grammar.
    req.recurrent_restore.reset();
    req.swa_restore.reset();
    req.kv_swap.reset();
    if (req.constraints)
        output_.constraints_return(std::move(req.constraints));
}

std::shared_ptr<Request> RequestTeardown::held(int id) const {
    const auto live = [id](const std::shared_ptr<Request>& r) {
        return r && r->id == id && r->status != RequestStatus::FINISHED &&
               r->status != RequestStatus::CANCELLED;
    };
    if (scheduler_)
        if (auto r = scheduler_->find(id); live(r))
            return r;
    if (auto r = steering_.cfg_find(live))  // guidance: owners held, shadows
        return r;
    for (const auto* lane : {&graph_.loop().req, &graph_.constrained().req})
        if (live(*lane))
            return *lane;
    return nullptr;
}

void RequestTeardown::finish(std::shared_ptr<Request>& req) {
    // CANCELLED is terminal: its tables were released by the cancel, a late harvest finishes nothing.
    if (req->status == RequestStatus::CANCELLED)
        return;
    req->status = RequestStatus::FINISHED;
    release(req);
}

// KV/slot release half of finish(), split out so pipelined batched
// decode can mark a row FINISHED while deferring the KV free until the
// in-flight chained step (which still writes this row's next slot) completes
// (graph_.pipe().deferred_release).
void RequestTeardown::release(std::shared_ptr<Request>& req) {
    // Publish under the salt the prefill looked these blocks up with (image
    // hash, adapter); an image request without a hash was refused the cache
    // at prefill and must not enter it here either.
    const bool had_image = req->n_vision_tokens > 0 || !req->images.empty() || req->vision_emb;
    if (svc_.kv_manager->prefix_caching_enabled() && (!had_image || req->vision_content_hash != 0)) {
        // Register input AND generated tokens, minus the final sampled token
        // (never forwarded, no KV entry; the spec-verify bonus token is the
        // same). Hashing the live reply KV turns the next agent turn's resend
        // into a prefix-cache hit instead of a full re-prefill. runtime.deterministic: prompt only, the
        // reply's KV and state came from the decode kernels and a hit on them differs from a prefill.
        if (req->output_tokens.size() > 1 && !svc_.rc.runtime.deterministic) {
            // Pipelined rows: a chained step forwarded the final token too, so its KV row and state
            // are there and the span includes it.
            const size_t keep = graph_.pipe().release_includes_final ? 0 : 1;
            // Cache keys of the forwarded span (pictures keyed by content, Request::key_tokens).
            const auto keys = req->key_tokens();
            std::vector<int32_t> forwarded;
            forwarded.reserve(keys.size() + req->output_tokens.size() - keep);
            forwarded.insert(forwarded.end(), keys.begin(), keys.end());
            forwarded.insert(forwarded.end(), req->output_tokens.begin(), req->output_tokens.end() - keep);
            svc_.kv_manager->register_block_hashes(req->id, forwarded, req->prefix_salt);
            // SWA window snapshot over the SAME span: without it the hashed
            // generated blocks are unusable under SWA sizing (reuse limit stops
            // at the last snapshot boundary). Must run before free_sequence
            // recycles the blocks; hard_sync because they're re-allocatable the moment it returns.
            stop_.maybe_save_swa_snapshot_span(req->id, forwarded, req->prefix_salt, svc_.decode_stream,
                                               /*hard_sync=*/true);
            // Hybrid twin: the recurrent state over the same span, so the next
            // turn restores at the end of this reply instead of at the prompt boundary.
            stop_.maybe_save_transcript_snapshot(*req, forwarded, svc_.decode_stream,
                                                 serial_.snapshot_inputs());
            inkling_.save_snapshot(*req, forwarded, svc_.decode_stream);
        } else {
            svc_.kv_manager->register_block_hashes(req->id, req->key_tokens(), req->prefix_salt);
            inkling_.save_snapshot(*req, req->key_tokens(), svc_.decode_stream);
        }
        // cache_control / cache_prompt: protect the prompt's full blocks from
        // eviction (must run before free_sequence, pinning needs the live block
        // table). A breakpoint boundary (#1046) caps the pin at the last cache_control marker.
        if (req->pin_kv_prefix) {
            int pin_tokens = static_cast<int>(req->input_tokens.size());
            if (req->pin_kv_prefix_tokens >= 0 && req->pin_kv_prefix_tokens < pin_tokens)
                pin_tokens = req->pin_kv_prefix_tokens;
            int full_blocks = pin_tokens / svc_.kv_manager->kv_cache()->block_size();
            if (full_blocks > 0)
                svc_.kv_manager->pin_prefix(req->id, full_blocks);
        }
        // session_id (#2407): the prompt's full blocks become the session's pin. Pin budget 0 = off.
        if (!req->session_id.empty() &&
            config_.prefix_pin_budget_pct.value_or(kPrefixPinBudgetPctDefault) > 0) {
            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count();
            svc_.kv_manager->pin_session(req->session_id, req->id,
                                         static_cast<int>(req->input_tokens.size()) /
                                             svc_.kv_manager->kv_cache()->block_size(),
                                         now_ms);
        }
    }
    release_tables(*req, /*finished=*/true);
    // Server visibility: the engine outlives requests, so cumulative
    // speculation telemetry is logged per request end (no-op when idle).
    if (spec_.any_drafter_enabled(*req))
        spec_.log_stats();
}

void RequestTeardown::cancel_sequence(const std::shared_ptr<Request>& req) {
    // Same list as finish (#1632). Finish-only steps stay there: block hashes, prefix
    // pins, transcript snapshot, MTP carry flush, speculation telemetry.
    release_tables(*req, /*finished=*/false);
}

}  // namespace imp
