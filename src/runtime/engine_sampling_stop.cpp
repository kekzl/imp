// Engine glue over StopAndSnapshot (runtime/stop/): the decisions live there, the request
// lifecycle here. decode_append_row_: one decode row's token (append, phrase check, think state,
// FSM, finish). decode_kv_exhausted_: the cancel when a live row finds no KV block.
// phrase_after_append_: the pipeline drain before a phrase rewind. snapshot_inputs_: the Engine
// state the snapshot decisions read.

#include "runtime/engine.h"
#include "runtime/config.h"
#include "runtime/constraint_manager.h"
#include "runtime/engine_internal.h"
#include "runtime/prompt_tail.h"
#include "core/logging.h"

namespace imp {

SnapshotInputs Engine::snapshot_inputs_() const {
    SnapshotInputs in;
    in.chunked_prefill = supports_chunked_prefill_();
    in.vision_input = media_.has_vision_input();
    // resolve_prefill_chunk_size_ logs only when chunking is unsupported: computed only when it is.
    if (in.chunked_prefill && executor_) {
        const int bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
        in.prefill_grid = base_prefill_chunk(resolve_prefill_chunk_size_(), executor_->max_tokens(), bs);
    }
    return in;
}

bool Engine::phrase_after_append_(Request& req, cudaStream_t stream) {
    const auto pos = stop_.phrase_after_append(req, stream);
    if (!pos)
        return false;
    drain_decode_pipeline();
    for (auto& hs : penalty_hist_.state)  // the device history holds the dropped tokens
        if (hs.req_id == req.id)
            hs.synced = -1;
    stop_.phrase_rewind(req, *pos, stream);
    return *pos > 0;  // position 0 was resampled in place: the caller goes on with the new token
}

// decode_prepare_kv_'s exhaustion branch: append_block found neither a free nor a reclaimable
// block for a live row. Cancels the row, returns false (the caller skips it).
bool Engine::decode_kv_exhausted_(std::shared_ptr<Request>& req, int blocks_needed, int blocks_have,
                                  int ctx_len) {
    // Admission reserved an expected length (#2486): overrun swaps to host, not cancel.
    if (kv_pressure_.swap_out(*req))
        return false;
    // KV exhausted: append_block already reclaimed cached blocks, so
    // the free pool AND all reclaimable cached blocks are empty.
    // Reject-newest, not LRU eviction: every lru_order_ entry is LIVE
    // and imp has no recompute path, so evicting one (a current-batch
    // member, or a still-active sequence beyond max_batch_size) is a
    // use-after-free once it runs. Cancel THIS sequence and leave the
    // others' KV intact; StreamingLLM auto-enable (above) already
    // handles the graceful case before we reach here. Log
    // loudly: a silent cancel here surfaces as a bare API "internal
    // error" that is expensive to attribute.
    int pool_blocks = kv_cache_raw_ ? kv_cache_raw_->total_blocks() : 0;
    IMP_LOG_ERROR(
        "KV pool exhausted at decode: seq %d needs block %d but the %d-block pool has "
        "0 free/reclaimable — cancelling this sequence (others keep their KV). The "
        "pool was VRAM-clamped below the requested context; free VRAM, lower "
        "max_seq_len, or halve KV with kv_cache.dtype=fp8 (--kv-fp8).",
        req->id, blocks_needed, pool_blocks);
    const auto st = kv_manager_->stats();
    IMP_LOG_ERROR(
        "KV pool exhausted at decode, seq %d: %d live sequences hold %d blocks (scheduler active %d), "
        "cached %d (reclaimable %d, pinned %d), free %d, outstanding reservations %d; this seq holds %d, "
        "ctx %d, out %zu of max_tokens %d (#2361)",
        req->id, st.active_sequences, st.total_blocks, scheduler_->active_count(), st.cached_blocks,
        kv_manager_->num_reclaimable_cached_blocks(), st.pinned_blocks, st.free_blocks,
        kv_manager_->outstanding_reserved_blocks(), blocks_have, ctx_len, req->output_tokens.size(),
        req->max_tokens);
    kv_pressure_rejections_.fetch_add(1, std::memory_order_relaxed);
    req->cancel_reason = CancelReason::KvCapacity;
    cancel_sequence_(req);
    req->status = RequestStatus::CANCELLED;
    return false;
}

// One decode row's sampled token: append, think state, FSM, finish.
void Engine::decode_append_row_(std::shared_ptr<Request>& req, int32_t next_token, Tokenizer* tok,
                                cudaStream_t stream) {
    if (req->phrase)  // hybrid rewind: re-forwards a kept token
        next_token = req->phrase->emit(next_token);
    req->output_tokens.push_back(next_token);
    if (phrase_after_append_(*req, stream))
        return;  // banned phrase completed: rewound to its first token, the next step resamples there
    stop_.track_think_state(*req, next_token);

    IMP_LOG_DEBUG("Decode step %d (ctx=%d, pos=%d): id=%d [%s]", (int)req->output_tokens.size(),
                  req->context_len(), req->context_len() - 1, next_token,
                  tok->decode_token(next_token).c_str());

    // Advance the FSM before finish_request: finishing returns the
    // request's ConstraintManager to the engine pool.
    if (req->constraints)
        req->constraints->update(next_token);

    if (stop_.should_stop(*req, next_token) ||
        static_cast<int>(req->output_tokens.size()) >= req->max_tokens) {
        if (graph_.pipe().in_flight) {
            // A chained step is in flight and still WRITES this row's
            // next KV slot: mark FINISHED (stream delivery proceeds)
            // but defer the KV/slot release to the pipeline drain.
            req->status = RequestStatus::FINISHED;
            req->release_pending = true;
            graph_.pipe().deferred_release.push_back(req);
        } else {
            finish_request(req);
        }
    }

    kv_manager_->touch(req->id);
}

}  // namespace imp
