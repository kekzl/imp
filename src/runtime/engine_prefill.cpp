// Engine prefill glue: the step_prefill driver (pacing, token budget, rotor, serial vs ragged) and
// step_prefill_one, which runs SerialPrefill's phases (prefill/serial_prefill.h) after the Inkling slot
// resume and applies their Outcome (cancel, finish) in the original order.

#include "runtime/prompt_tail.h"
#include "runtime/engine.h"
#include "runtime/engine_internal.h"
#include "runtime/prefill_pacing.h"
#include "runtime/config.h"
#include "memory/kv_cache.h"
#include "core/logging.h"

#include <algorithm>
#include <vector>

namespace imp {

namespace {
// Hybrid riders wait on the whole chunk forward: min(cap, 512). Qwen3.8-27B-NVFP4, 31 riders + a
// 4151-token ingest: their ITL max 105-107 -> 68-69 ms, ingest TTFT 458-475 -> 532-539 ms.
constexpr int kPrefillChunkDecodeCapHybrid = 512;
// MoE hybrids prefill a row several times cheaper: Qwen4-35B-A3B-NVFP4, 8 streams x 3.8k prompts, 3 trials:
// cap 512 vs 1024 TTFT p50 285-570 vs 377-445 ms, output 644-649 vs 667-669 tok/s, ITL p99 50 vs 60 ms.
// MoE hybrids take 1.25 x the cap, at most 1280: same model, 8 x 4k prompts, 2 runs each: 1024 / 1280 / 2048
// TTFT p50 381 / 343 / 321 ms, ITL p99 64.8 / 66.2-66.5 / 90.4 ms (vLLM 375 / 76.9).
constexpr int kPrefillChunkDecodeCapHybridMoe = 1280;
// A resumed prompt with at most this many rows left runs alone (plus riders): its first token.
constexpr int kResumeTailRows = 128;
int step_decode_cap(int cap, bool hybrid, bool moe, size_t n_riders) {
    if (!hybrid || n_riders == 0 || cap <= 0)
        return cap;
    return moe ? std::min(cap + (cap / 4), kPrefillChunkDecodeCapHybridMoe)
               : std::min(cap, kPrefillChunkDecodeCapHybrid);
}

// This step's service order over the batch (prefill_service_order: resumed prompt, then FCFS by id).
std::vector<size_t> service_order_of(const std::vector<std::shared_ptr<Request>>& batch, int resume_id,
                                     int last_id) {
    std::vector<int> ids;
    ids.reserve(batch.size());
    for (const auto& r : batch)
        ids.push_back(r->id);
    return prefill_service_order(ids, resume_id, last_id);
}

// Rows of this step's ragged forward: a resumed prompt down to its tail (the rows after a recurrent
// snapshot) runs in a short forward of its own (plus riders); packed into a full chunk its first token
// waited that whole forward.
int ragged_row_budget(int rows, const std::vector<std::shared_ptr<Request>>& batch,
                      const std::vector<size_t>& order, int resume_id) {
    const size_t start = order.empty() ? batch.size() : order[0];
    if (start >= batch.size() || batch[start]->id != resume_id)
        return rows;
    const int left = static_cast<int>(batch[start]->input_tokens.size()) - batch[start]->prefill_offset;
    return left <= kResumeTailRows ? std::min(rows, left) : rows;
}

// First request of `served` (service order) still prefilling, -1 if none.
int first_partial_prefill(const std::vector<Request*>& served) {
    for (const Request* r : served)
        if (r->status == RequestStatus::PREFILLING &&
            r->prefill_offset < static_cast<int>(r->input_tokens.size()))
            return r->id;
    return -1;
}
}  // namespace

void Engine::step_prefill(cudaStream_t stream) {
    // Hard cap: chunk size must never exceed the executor's max_tokens (itself
    // capped to 2048 for SSM/GDN hybrids, executor_workspace.cu:240). Without
    // this a server-side prefill_chunk_size default overflows the workspace
    // (`n_tokens (X) exceeds max_tokens (Y)` -> reshape numel mismatch).
    int effective_chunk = base_prefill_chunk(serial_.chunk_size(), executor_->max_tokens(),
                                             kv_manager_ ? kv_manager_->kv_cache()->block_size() : 0);

    // Decode-aware chunking: prefill and decode share one CUDA stream, so
    // every chunk forward inserts its latency (~40-80 ms at 2048) between two
    // decode steps of concurrently DECODING sessions. Caps the chunk while
    // decoders are active; full chunk returns once nobody decodes.
    // kPrefillCapFairness = W scales the cap by W x waiting/decoding
    // (prefill_pacing.h), so a burst's waiters aren't paced behind its first finishers. 0 when nobody
    // decodes.

    // Mixed step: the decoders ride this step's ragged forward
    // as one-row members, so their rows come off the same row cap and no decode forward runs.
    const bool ragged_mode = ragged_.enabled(output_.perplexity_active(), media_.has_vision_input());
    std::vector<std::shared_ptr<Request>> riders;
    if (ragged_mode)
        mixed_collect_riders_(riders);
    const int configured_cap = step_decode_cap(runtime_config_.runtime.prefill_chunk_decode_cap,
                                               ssm_state_ != nullptr, model_->profile().is_moe,
                                               riders.size());
    const int decode_cap = paced_prefill_cap(configured_cap, effective_chunk,
                                             static_cast<int>(sched_prefill_batch_.size()),
                                             static_cast<int>(sched_decode_batch_.size()),
                                             kPrefillCapFairness);
    if (decode_cap > configured_cap)
        IMP_LOG_DEBUG("Prefill pacing: %zu waiting / %zu decoding, cap %d -> %d", sched_prefill_batch_.size(),
                      sched_decode_batch_.size(), configured_cap, decode_cap);
    if (decode_cap > 0 && effective_chunk > decode_cap) {
        int capped = decode_cap;
        if (kv_manager_) {
            int bs = kv_manager_->kv_cache()->block_size();
            if (capped > bs)
                capped = (capped / bs) * bs;
        }
        effective_chunk = capped;
    }

    // Decode-aware batching: bounds how much prefill runs per step before
    // decoders get their turn (#1643). TOKEN-charged, not forward-counted: a
    // count cap starves many small concurrent prompts to one per step (a short
    // forward is launch-bound, not token-bound, hence the
    // kPrefillForwardFloorTokens charge per forward).
    // Starting index rotates so the ingests skipped this step are the ones that ran last step.
    const size_t n_prefill = sched_prefill_batch_.size();
    constexpr int kPrefillForwardFloorTokens = 256;
    // decode_cap is already 0 when nobody decodes (paced_prefill_cap).
    const bool budgeted = decode_cap > 0;
    int token_budget = budgeted ? std::max(decode_cap, kPrefillForwardFloorTokens) : 0;

    // Rotation is by request ID, not by index: requests LEAVE the batch as
    // their prefill completes, so an index-based rotor drifts over the
    // shrunken list and systematically starves a moving cohort. The rotor
    // remembers the last-served id and serves ids ascending from just past it (ids are admission-ordered).
    const std::vector<size_t> order = service_order_of(sched_prefill_batch_, sched_prefill_resume_id_,
                                                       sched_prefill_last_id_);
    size_t ran = 0;
    // Cross-sequence ragged prefill (runtime.prefill_batch): eligible requests
    // run as ONE ragged forward after the loop; ineligible ones keep the serial
    // path. Selection order, budget accounting and the rotor are identical
    // either way, except the 256-token launch-cost floor is charged once per
    // FORWARD, so ragged members charge their real chunk tokens instead.
    std::vector<std::shared_ptr<Request>> ragged_batch;
    bool ragged_floor_charged = false;
    // Rows the ragged forward can still take this step. step_prefill_ragged_
    // packs members up to effective_chunk rows total, clamping each to what is
    // left, so a member is charged the rows it will get, not its full chunk.
    std::vector<Request*> served;  // in service order, for the resume pick after the forwards
    const int ragged_rows = std::min(effective_chunk, executor_->max_tokens()) -
                            static_cast<int>(riders.size());
    int ragged_rows_left = ragged_row_budget(ragged_rows, sched_prefill_batch_, order,
                                             sched_prefill_resume_id_);
    bool ragged_first_token = false;  // a member finishes its prompt in this forward
    for (size_t i = 0; i < n_prefill; i++) {
        auto& req = sched_prefill_batch_[order[i]];
        // Charge from the PRE-call remaining: step_prefill_one advances
        // prefill_offset, so reading it afterwards undercharges any chunk
        // that does not finish the prompt.
        const int remaining = static_cast<int>(req->input_tokens.size()) - req->prefill_offset;
        const int chunk_tokens = std::min(std::max(remaining, 0), effective_chunk);
        const bool rides_ragged = ragged_mode &&
                                  ragged_.member_ok(*req, static_cast<int>(sched_prefill_batch_.size()));
        int charge;
        int rows = chunk_tokens;
        if (rides_ragged) {
            rows = std::min(chunk_tokens, ragged_rows_left);
            if (ran > 0 && rows <= 0)
                break;  // the ragged forward is full
            if (first_token_forward_full(ragged_rows - ragged_rows_left, ragged_first_token))
                break;
            charge = (ragged_floor_charged || rows >= kPrefillForwardFloorTokens)
                         ? rows
                         : kPrefillForwardFloorTokens;
        } else {
            charge = std::max(kPrefillForwardFloorTokens, chunk_tokens);
        }
        // `budgeted`, not `token_budget > 0`: an exhausted budget must break,
        // not disarm the check (a zero budget must still stop the loop).
        // A member joining an existing ragged group is bounded by the rows the
        // forward has left, not by the token budget - the group's first member already paid the launch floor.
        const bool joins_group = rides_ragged && !ragged_batch.empty();
        if (budgeted && ran > 0 && !joins_group && charge > token_budget)
            break;
        if (rides_ragged) {
            ragged_batch.push_back(req);
            ragged_floor_charged = true;
            ragged_rows_left -= rows;
            ragged_first_token |= rows >= remaining;
        } else {
            step_prefill_one(req, effective_chunk, stream);
        }
        kv_manager_->touch(req->id);
        ran++;
        sched_prefill_last_id_ = req->id;
        served.push_back(req.get());
        if (budgeted)
            token_budget -= charge;
    }
    // Riders need the ragged forward even behind a single prefill member;
    // without a prefill member they decode on the separate step as usual
    // (DecodeStep::prepare_kv is idempotent, the block is already there).
    if (!riders.empty() && !ragged_batch.empty())
        step_prefill_ragged_(ragged_batch, effective_chunk, stream, &riders);
    else if (ragged_batch.size() == 1)
        step_prefill_one(ragged_batch[0], effective_chunk, stream);
    else if (!ragged_batch.empty())
        step_prefill_ragged_(ragged_batch, effective_chunk, stream);
    if (ran >= n_prefill)
        sched_prefill_last_id_ = -1;
    // The first prompt this step left partly prefilled (row cap, or the recurrent-snapshot split that
    // defers a prompt's last rows) is resumed first next step (vLLM FCFS): rotating past it sent every
    // tail to one last forward (Qwen4-35B-A3B, 8 x 5.7k prompts: all first tokens at 1.78 s).
    sched_prefill_resume_id_ = first_partial_prefill(served);
}

bool Engine::prefill_outcome_(std::shared_ptr<Request>& req, SerialPrefill::Outcome o) {
    using Outcome = SerialPrefill::Outcome;
    switch (o) {
        case Outcome::Continue:
            return true;
        case Outcome::Finish:
            teardown_.finish(req);
            return true;
        case Outcome::KvRefused:
            kv_pressure_rejections_.fetch_add(1, std::memory_order_relaxed);
            req->cancel_reason = CancelReason::KvCapacity;
            [[fallthrough]];
        case Outcome::CancelSequence:
            teardown_.cancel_sequence(req);
            req->status = RequestStatus::CANCELLED;
            return false;
        case Outcome::Cancelled:
            break;
    }
    return false;
}

void Engine::step_prefill_one(std::shared_ptr<Request>& req, int effective_chunk, cudaStream_t pf_stream) {
    const int offset = inkling_.resume(*req, req->prefill_offset, pf_stream,
                                       [this](int id) { return teardown_.held(id); });
    if (offset < 0) {  // Inkling: no sequence slot for it, or its pictures failed to encode
        req->status = RequestStatus::CANCELLED;
        teardown_.cancel_sequence(req);
        return;
    }
    using Outcome = SerialPrefill::Outcome;
    const SnapshotInputs snap_in = serial_.snapshot_inputs();
    SerialPrefill::Chunk c;
    Outcome o = serial_.plan(*req, offset, effective_chunk, snap_in, pf_stream, c);
    if (o == Outcome::Continue)
        o = serial_.allocate_kv(*req, snap_in, c.kv_bs, c.total, c.eff, c.offset, c.chunk_len, c.is_last,
                                c.ctx_len, pf_stream);
    if (o == Outcome::Continue)
        o = serial_.run(req, c, pf_stream);
    if (!prefill_outcome_(req, o))
        return;

    // Free the window blocks this chunk left behind now, not on the sequence's next step: the
    // SWA group charges the chunk once per pool. Safe on enqueue: SWA sizing is off under green
    // contexts and ragged prefill, so every reuse is ordered behind this chunk on one stream.
    if (swa_sizing_active_)
        kv_manager_->swa().trim(req->id, c.ctx_len);
}

}  // namespace imp
