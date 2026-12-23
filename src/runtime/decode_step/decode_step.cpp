// Decode step driver (was Engine::step_decode in engine_scheduler.cpp): per-row KV and the >90 % valve,
// speculative verify routing (#1003 round-robin), hybrid slice rotation, the batch cap.
//
// Decode chain:
//   step_decode -> decode_build_inference_state_ -> step_decode_forward (decode_step_forward.cpp)
//               -> step_decode_process_outputs (decode_step_sample.cpp)

#include "runtime/decode_step/decode_step.h"

#include "core/config/speculative.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/kv_pool_growth.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/graph_eligibility.h"
#include "runtime/kv_pressure/kv_pressure.h"
#include "runtime/prefill/serial_prefill.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec/spec_verify_driver.h"
#include "runtime/spec_gates.h"
#include "runtime/steering/request_steering.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/teardown/request_teardown.h"

#include <algorithm>
#include <climits>
#include <utility>
#include <vector>

namespace imp {

DecodeStep::DecodeStep(EngineServices svc, const Wiring& w)
    : svc_(svc),
      sched_decode_batch_(w.decode_batch),
      sched_prefill_batch_(w.prefill_batch),
      scheduler_(w.scheduler),
      decode_batch_pool_(w.batch_pool),
      decode_graph_pool_(w.graph_pool),
      d_ssm_seq_slots_(w.d_ssm_seq_slots),
      h_ssm_seq_slots_(w.h_ssm_seq_slots),
      penalty_hist_(w.penalty_hist),
      kv_pressure_rejections_(w.kv_pressure_rejections),
      kv_ahead_tokens_(w.kv_ahead_tokens),
      swa_burst_cap_(w.swa_burst_cap),
      experts_on_host_(w.experts_on_host),
      runtime_config_(w.runtime_config),
      graphs_(w.graphs),
      graph_(w.graph),
      spec_(w.spec),
      spec_verify_(w.spec_verify),
      stop_(w.stop),
      steering_(w.steering),
      mrope_(w.mrope),
      output_(w.output),
      kv_pressure_(w.kv_pressure),
      serial_(w.serial),
      teardown_(w.teardown) {}

// step_decode sub-phase, one decoder: allocate the KV block this step's
// token needs (growable-pool retry, exhaustion cancel), keep the SWA window
// prepared, run the StreamingLLM valves. False = the request was cancelled
// and must not decode this step. Shared with the mixed prefill+decode step
// (engine_prefill_ragged.cpp), so the two paths cannot drift.
bool DecodeStep::prepare_kv(std::shared_ptr<Request>& req, int kv_bs) {
    // Retired since the schedule (drain_pipeline finished it and freed its KV):
    // append_block on a freed sequence returns -1, which read as exhaustion (#2361).
    if (decode_row_retired(req->status, req->output_tokens.size(), req->max_tokens)) {
        IMP_LOG_INFO(
            "decode: seq %d retired since the schedule (%s, out %zu of %d, %zu KV blocks held) - skipped",
            req->id, request_status_name(req->status), req->output_tokens.size(), req->max_tokens,
            svc_.kv_manager->block_table(req->id).size());
        return false;
    }
    int ctx_len = req->context_len();
    // kv_ahead_tokens_: rows past the step's own (Inkling lookahead), freed with the sequence.
    int blocks_needed = (ctx_len + kv_ahead_tokens_ + kv_bs - 1) / kv_bs;
    const auto& block_table = svc_.kv_manager->block_table(req->id);
    int blocks_have = static_cast<int>(block_table.size());

    for (; blocks_needed > blocks_have; ++blocks_have) {
        int new_block = svc_.kv_manager->append_block(req->id);
        if (new_block < 0 && svc_.kv_cache != nullptr) {
            // A growable pool gets one chance to answer with memory before
            // the sequence is cancelled. Admission alone is not enough: a
            // generation that was admitted can still outgrow the pool block
            // by block, and without this a pool that started small cancelled
            // every long generation mid-decode. Grown in coarse steps rather
            // than one block at a time: the cost is per driver mapping call,
            // not per byte.
            const int have = svc_.kv_cache->total_blocks();
            if (svc_.kv_cache->ceiling_blocks() > have) {
                KVPoolGrowth& growth = svc_.kv_cache->growth();
                growth.try_grow_to_now(have + growth.decode_grow_step(have));
                new_block = svc_.kv_manager->append_block(req->id);
            }
        }
        // An idle pin is an eviction hint: it goes before live context is evicted, swapped or cancelled.
        if (new_block < 0 && svc_.kv_manager->release_idle_pins() > 0)
            new_block = svc_.kv_manager->append_block(req->id);
        // A step that crosses a block boundary on a full pool (a speculative verify can fill it to the
        // last row) reaches here before the valve below ran: arm it and evict first, cancel only
        // if that frees nothing (int17: 24-block FP8 pool, ctx 385, cancelled with the valve unarmed).
        if (new_block < 0 && kv_valve_rescues_(*req, kv_bs))
            new_block = svc_.kv_manager->append_block(req->id);
        if (new_block < 0) {
            return decode_kv_exhausted_(req, blocks_needed, blocks_have, ctx_len);
        }
    }

    // SWA-aware sizing: keep the trailing window live for this step's
    // write + reads; retire blocks that fell out of the window.
    if (svc_.swa_sizing_active) {
        svc_.kv_manager->swa().trim(req->id, ctx_len);
        if (!svc_.kv_manager->swa().prepare(req->id, ctx_len)) {
            IMP_LOG_ERROR(
                "SWA KV sizing failed at decode: seq %d could not prepare its window at "
                "ctx_len=%d — cancelling this sequence (see kv_cache.swa_sizing).",
                req->id, ctx_len);
            kv_pressure_rejections_.fetch_add(1, std::memory_order_relaxed);
            req->cancel_reason = CancelReason::KvCapacity;
            teardown_.cancel_sequence(req);
            req->status = RequestStatus::CANCELLED;
            return false;
        }
    }

    kv_valve_check_();
    kv_pressure_.streaming_evict(*req, kv_bs);
    return true;
}

bool DecodeStep::kv_valve_rescues_(Request& req, int kv_bs) {
    if (!svc_.rt.streaming_kv)
        kv_valve_check_();
    return svc_.rt.streaming_kv && kv_pressure_.streaming_evict(req, kv_bs) > 0;
}

void DecodeStep::kv_valve_check_() {
    switch (kv_pressure_.valve_check(*scheduler_,
                                     graphs_.reason() == GraphDemotionReason::StreamingKvKvPressure)) {
        case KvPressure::ValveAction::Armed:
            graphs_.demote(GraphDemotionReason::StreamingKvKvPressure);
            break;
        case KvPressure::ValveAction::Lifted:
            graphs_.promote();
            break;
        case KvPressure::ValveAction::None:
            break;
    }
}

void DecodeStep::step_decode(cudaStream_t dec_stream) {
    auto& decode_batch = sched_decode_batch_;
    const int kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;

    // Pipelined batched decode: a chained step is in flight — enqueue its
    // successor (composition permitting) and collect it. This IS this
    // call's decode step; the spec/SSM/KV logic below belongs to the
    // per-step path and runs again once the pipeline drains.
    if (graph_.pipe().in_flight) {
        step_decode_pipeline_(dec_stream);
        return;
    }

    // Speculation: when a draft is available, the verify step replaces this
    // decode step entirely (it allocates its own KV blocks and emits accepted
    // tokens). Falls through to the normal path on a draft miss or when any
    // gate fails. The draft may come from the n-gram/suffix matcher, the MTP
    // head or token recycling, so the entry gate asks whether ANY drafter is
    // enabled — gating this on the n-gram flag alone left MTP unreachable.
    // Batched verify on the hybrid (speculative.batch_verify): every decoding
    // request forwards its last token and one draft in a single step; the
    // step emits for every row and replaces the batched decode below. Any
    // gate failure (a non-greedy row, no spare slot, no draft anywhere) takes
    // the plain path this step. A batch of one only as a lone bound request
    // (the solo bound verify): paged decode attention instead of the verify chunk's FA2.
    if (svc_.ssm_state && spec_verify_.batch_refusal(decode_batch) == nullptr) {
        if (step_spec_verify_batched_(decode_batch, dec_stream))
            return;
    }
    if (decode_batch.size() == 1 && spec_.any_drafter_enabled(*decode_batch[0])) {
        spec_.maybe_rearm(*decode_batch[0]);
        if (spec_verify_.gates_ok(*decode_batch[0])) {
            if (step_spec_verify_(decode_batch[0], dec_stream))
                return;
        } else if (decode_batch[0]->spec_ngram_given_up && spec_verify_.burst_launch_ok(*decode_batch[0])) {
            // Given-up request: hand it straight to the loop (no eager probe
            // step). Doomed = acceptance verdict final → run unbounded;
            // otherwise bounded so SpecDecoder::maybe_rearm can re-probe later.
            auto& sreq = decode_batch[0];
            const int lim = sreq->spec_acceptance_doomed ? 0 : cfg::kSpecBurst;
            if (graph_.launch_loop(sreq, sreq->output_tokens.back(), dec_stream, lim, launch_inputs_()))
                return;
        } else if (decode_batch[0]->think_budget > 0.0f && decode_batch[0]->in_think_block &&
                   // An MTP-bound request must stay on the eager path: the
                   // per-step chain feed below needs host hiddens for every
                   // token, and one device-side burst desyncs the MTP cache
                   // for the rest of the generation (the sync gate then skips
                   // feeding forever, #847). This think-burst was the one loop
                   // site missing the MTP exclusion the process_outputs
                   // launch has.
                   !spec_.mtp().holds_eager(*decode_batch[0]) &&
                   spec_verify_.gates_ok(*decode_batch[0], /*ignore_think=*/true) &&
                   spec_verify_.burst_launch_ok(*decode_batch[0]) &&
                   // Budget exhausted → the EAGER step must run: it forces
                   // the </think> token. Launching the loop here instead
                   // produced 1-token budget-stopped loops with a full
                   // recapture each, and </think> was never forced.
                   !stop_.think_end_due(*decode_batch[0])) {
            // Budgeted think interior: the loop handles the budget device-
            // side in bounded bursts so the host catches the think→answer
            // transition and resumes verification in the draft-rich answer
            // region. Fixed burst (the miss counter stays untouched: these
            // are not draft misses, and inflating it would instantly trip
            // give-up on the first real probe after </think>).
            auto& sreq = decode_batch[0];
            constexpr int think_burst = std::min(32, cfg::kSpecBurst);
            if (graph_.launch_loop(sreq, sreq->output_tokens.back(), dec_stream, think_burst,
                                   launch_inputs_()))
                return;
        } else {
            // One-time diagnosis: say WHY speculation is inactive (gates are
            // silent otherwise and a misconfigured request looks identical
            // to a draft-poor one). Once per engine.
            if (!log_latch_.spec_gate && !decode_batch[0]->spec_ngram_given_up) {
                log_latch_.spec_gate = true;
                const auto& r = *decode_batch[0];
                // Name the gate. The field dump below stays because a reader
                // usually wants the neighbouring values too, but it is no
                // longer the only thing to go on (#1538, #1539).
                const char* why = spec_verify_.gate_refusal(r);
                IMP_LOG_INFO(
                    "spec-ngram: gates failed, refused by '%s' (temp=%.2f top_k=%d rep_pen=%.2f freq=%.2f "
                    "pres=%.2f dry=%.2f mirostat=%d bias=%zu logprobs=%d json=%d schema=%d "
                    "think_budget=%.2f ssm=%d moe=%d moe_nvfp4=%d spec_moe=%d mtp=%d "
                    "chunked_prefill=%d)",
                    why ? why : "nothing (raced)", r.temperature, r.top_k, r.repetition_penalty,
                    r.frequency_penalty, r.presence_penalty, r.dry_multiplier, r.mirostat,
                    r.logit_bias.size(), (int)r.logprobs, (int)r.json_mode, (int)!r.json_schema.empty(),
                    r.think_budget, (int)(svc_.ssm_state != nullptr), (int)svc_.model->profile().is_moe,
                    (int)svc_.model->profile().moe_experts_nvfp4, (int)svc_.rc.speculative->moe,
                    (int)spec_.mtp().enabled(), (int)serial_.chunked_supported());
            }
        }
    }

    // #1003 stage 1: at batch > 1 (dense, non-recurrent), ONE request per
    // step may run its spec verify while the rest decode batched below,
    // round-robin in cyclic id order, so every eligible request gets verify
    // turns. The verify emits that request's tokens for this step; it is
    // removed from this step's batched decode and rejoins next step.
    // The entry question is "is there a draft source", not "is the n-gram
    // matcher on": demanding speculative.ngram here breaks the MTP recipe
    // (`speculative.mtp_k=2` paired with `speculative.ngram=false`,
    // docs/MODELS.md).
    const SpecBatchRrState rr_state{svc_.ssm_state != nullptr, static_cast<int>(decode_batch.size()),
                                    std::any_of(decode_batch.begin(), decode_batch.end(),
                                                [this](const auto& r) {
                                                    return spec_.any_drafter_enabled(*r);
                                                })};
    if (spec_batch_rr_active(rr_state)) {
        int cand = -1;
        int best_id = INT_MAX, wrap_id = INT_MAX, wrap_idx = -1;
        for (size_t i = 0; i < decode_batch.size(); ++i) {
            auto& r = decode_batch[i];
            // Same widening per row: a request whose only drafter is the MTP
            // head must be an eligible candidate here.
            if (!spec_.any_drafter_enabled(*r))
                continue;
            spec_.maybe_rearm(*r);
            if (!spec_verify_.gates_ok(*r))
                continue;
            const int id = r->id;
            if (id > spec_rr_last_id_ && id < best_id) {
                best_id = id;
                cand = static_cast<int>(i);
            }
            if (id < wrap_id) {
                wrap_id = id;
                wrap_idx = static_cast<int>(i);
            }
        }
        if (cand < 0)
            cand = wrap_idx;  // wrap around (or stay -1: none eligible)
        bool verified = false;
        if (cand >= 0) {
            auto holder = decode_batch[cand];
            // Depth floor ~2x batch: the verify must plausibly emit more
            // tokens than the batch-wide stall it costs (see min_draft).
            const int min_draft = 2 * static_cast<int>(decode_batch.size());
            if (step_spec_verify_(holder, dec_stream, min_draft)) {
                verified = true;
                spec_rr_last_id_ = holder->id;
                decode_batch.erase(decode_batch.begin() + cand);
            }
        }
        // Adaptive yield cadence: empty turns (shallow drafts / no candidate)
        // back the pipeline-break interval off exponentially, since fruitless
        // chain breaks cost a draft-poor batch real throughput.
        spec_rr_yield_interval_ = verified ? 8 : std::min(spec_rr_yield_interval_ * 2, 64);
        if (verified && decode_batch.empty())
            return;
        // fall through: the remaining rows decode batched this step
    }

    // SSM/GDN: the recurrent scan kernels are single-sequence, so decode one
    // sequence per step. Rotate the slice holder round-robin every
    // kHybridDecodeQuantum tokens (keeping one active request every step
    // would serialize concurrent sessions head-of-line); the decode graphs
    // re-capture for the new sequence's state slot on rotation, which the
    // quantum amortizes.
    hybrid_decode_waiting_ = false;
    // Batched GDN decode runs all of them in one step; the rotation below is
    // the fallback for when it is unavailable (no slot table).
    const bool gdn_batch_ok = static_cast<bool>(d_ssm_seq_slots_);
    if (svc_.ssm_state && decode_batch.size() > 1 && !gdn_batch_ok) {
        int cur = -1;
        for (size_t i = 0; i < decode_batch.size(); ++i) {
            if (decode_batch[i]->id == hybrid_active_req_) {
                cur = static_cast<int>(i);
                break;
            }
        }
        bool rotate = (cur < 0) ||
                      (static_cast<int>(decode_batch[cur]->output_tokens.size()) - hybrid_slice_start_ >=
                       kHybridDecodeQuantum);
        if (rotate) {
            // Next request in cyclic id order after the current holder:
            // ids are monotonically increasing, so this is admission
            // round-robin.
            int next = 0;
            int best_id = INT_MAX, best_wrap_id = INT_MAX;
            int next_wrap = 0;
            for (size_t i = 0; i < decode_batch.size(); ++i) {
                int id = decode_batch[i]->id;
                if (id > hybrid_active_req_ && id < best_id) {
                    best_id = id;
                    next = static_cast<int>(i);
                }
                if (id < best_wrap_id) {
                    best_wrap_id = id;
                    next_wrap = static_cast<int>(i);
                }
            }
            cur = (best_id != INT_MAX) ? next : next_wrap;
            hybrid_active_req_ = decode_batch[cur]->id;
            hybrid_slice_start_ = static_cast<int>(decode_batch[cur]->output_tokens.size());
        }
        if (cur > 0)
            std::swap(decode_batch[0], decode_batch[cur]);
        // Others are waiting: bound the async graph-loop burst to the
        // slice remainder (step_decode_process_outputs) so rotation
        // actually gets a chance to run.
        hybrid_decode_waiting_ = true;
        decode_batch.resize(1);
    }

    // Cap at configured max batch size
    const int max_bs = svc_.rc.runtime.max_batch_size;
    if (max_bs > 0 && static_cast<int>(decode_batch.size()) > max_bs) {
        decode_batch.resize(max_bs);
    }

    // Allocate new KV blocks where needed
    valid_decode_.clear();
    auto& valid_decode = valid_decode_;

    for (auto& req : decode_batch) {
        if (!prepare_kv(req, kv_bs))
            continue;
        valid_decode.push_back(req);
    }
    steering_.cfg_pair_rows(valid_decode);  // guidance pairs run together or not at all (row 117)

    if (!valid_decode.empty()) {
        step_decode_forward(valid_decode, dec_stream);
    }
}

// Speculative verify glue over spec_verify_ (spec/spec_verify_driver.h): a hard stop in the accept loop is
// finished here, between the loop and the settle, the order the drivers had inline.
bool DecodeStep::step_spec_verify_(std::shared_ptr<Request>& req, cudaStream_t stream, int min_draft) {
    SpecVerifyDriver::Step st;
    switch (spec_verify_.verify(st, req, stream, min_draft)) {
        case SpecVerifyDriver::Verdict::kDeclined:
            return false;
        case SpecVerifyDriver::Verdict::kBurst:  // no draft: true = the bounded loop burst took the step
            return graph_.launch_loop(req, req->output_tokens.back(), stream,
                                      spec_.effective_miss_burst(*req), launch_inputs_());
        case SpecVerifyDriver::Verdict::kFinish:
            teardown_.finish(req);
            break;
        case SpecVerifyDriver::Verdict::kAccepted:
            break;
    }
    spec_verify_.settle(st, req, !sched_prefill_batch_.empty() || sched_decode_batch_.size() > 1, stream);
    return true;
}

bool DecodeStep::step_spec_verify_batched_(std::vector<std::shared_ptr<Request>>& batch,
                                           cudaStream_t stream) {
    SpecVerifyDriver::Batch b;
    if (!spec_verify_.batch_begin(b, batch, runtime_config_.speculative->mtp_batch_verify_k, stream))
        return false;
    for (int g = 0; g < b.n; ++g) {
        if (spec_verify_.batch_accept(b, g, stream))
            teardown_.finish(b.reqs[g]);
        spec_verify_.batch_settle(b, g, stream);
    }
    spec_verify_.batch_end(b, stream);
    return true;
}

// prepare_kv's exhaustion branch: append_block found neither a free nor a reclaimable
// block for a live row. Cancels the row, returns false (the caller skips it).
bool DecodeStep::decode_kv_exhausted_(std::shared_ptr<Request>& req, int blocks_needed, int blocks_have,
                                      int ctx_len) {
    // A guidance pair never waits half swapped: the partner idles on its blocks, so the swap-in may never
    // fit and holds all admission. The shadow ends, its owner goes on unguided (cfg_pair_rows).
    if (const auto shadow = RequestSteering::cfg_live_shadow(req)) {
        IMP_LOG_WARN("cfg: KV pool dry at decode, shadow req %d ends and frees %zu blocks", shadow->id,
                     svc_.kv_manager->block_table(shadow->id).size());
        shadow->cancel_reason = CancelReason::KvCapacity;
        teardown_.cancel_sequence(shadow);
        shadow->status = RequestStatus::CANCELLED;
        return false;
    }
    // Admission reserved an expected length (#2486): overrun swaps to host, not cancel.
    if (kv_pressure_.swap_out(*req))
        return false;
    // KV exhausted: append_block already reclaimed cached blocks, so
    // the free pool AND all reclaimable cached blocks are empty.
    // Reject-newest: every other sequence is LIVE and imp has no
    // recompute path, so evicting one (a current-batch
    // member, or a still-active sequence beyond max_batch_size) is a
    // use-after-free once it runs. Cancel THIS sequence and leave the
    // others' KV intact; StreamingLLM auto-enable (above) already
    // handles the graceful case before we reach here. Log
    // loudly: a silent cancel here surfaces as a bare API "internal
    // error" that is expensive to attribute.
    int pool_blocks = svc_.kv_cache ? svc_.kv_cache->total_blocks() : 0;
    IMP_LOG_ERROR(
        "KV pool exhausted at decode: seq %d needs block %d but the %d-block pool has "
        "0 free/reclaimable — cancelling this sequence (others keep their KV). The "
        "pool was VRAM-clamped below the requested context; free VRAM, lower "
        "max_seq_len, or halve KV with kv_cache.dtype=fp8 (--kv-fp8).",
        req->id, blocks_needed, pool_blocks);
    const auto st = svc_.kv_manager->stats();
    IMP_LOG_ERROR(
        "KV pool exhausted at decode, seq %d: %d live sequences hold %d blocks (scheduler active %d), "
        "cached %d (reclaimable %d, pinned %d), free %d, outstanding reservations %d; this seq holds %d, "
        "ctx %d, out %zu of max_tokens %d (#2361)",
        req->id, st.active_sequences, st.total_blocks, scheduler_->active_count(), st.cached_blocks,
        svc_.kv_manager->num_reclaimable_cached_blocks(), st.pinned_blocks, st.free_blocks,
        svc_.kv_manager->outstanding_reserved_blocks(), blocks_have, ctx_len, req->output_tokens.size(),
        req->max_tokens);
    kv_pressure_rejections_.fetch_add(1, std::memory_order_relaxed);
    req->cancel_reason = CancelReason::KvCapacity;
    teardown_.cancel_sequence(req);
    req->status = RequestStatus::CANCELLED;
    return false;
}

}  // namespace imp
