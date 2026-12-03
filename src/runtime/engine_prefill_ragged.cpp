// Ragged prefill and mixed-step glue: RaggedPrefill (prefill/ragged_prefill.h) plans, uploads and
// forwards the wave; Engine allocates KV, cancels, finishes and samples the riders in the original order.

#include "runtime/engine.h"
#include "runtime/engine_internal.h"
#include "memory/kv_cache.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <vector>

namespace imp {

void Engine::mixed_collect_riders_(std::vector<std::shared_ptr<Request>>& riders) {
    riders.clear();
    if (!ragged_.riders_admitted(sched_decode_batch_, graph_.pipe().in_flight, graph_.constrained().active))
        return;
    const int kv_bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    for (auto& r : sched_decode_batch_) {
        if (!decode_prepare_kv_(r, kv_bs))
            continue;  // cancelled, exactly as step_decode would have
        riders.push_back(r);
    }
}

void Engine::step_prefill_ragged_(std::vector<std::shared_ptr<Request>>& reqs, int effective_chunk,
                                  cudaStream_t stream, std::vector<std::shared_ptr<Request>>* riders) {
    const int kv_bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    RaggedPrefill::Wave w;
    ragged_.begin(w, reqs.size(), riders, effective_chunk, kv_bs);
    const SnapshotInputs snap_in = snapshot_inputs_();
    for (auto& req : reqs) {
        RaggedPrefill::Chunk c;
        if (!ragged_.plan_chunk(w, *req, snap_in, c))
            continue;
        if (!prefill_outcome_(req, serial_.allocate_kv(*req, snap_in, kv_bs, c.total, c.eff, c.offset,
                                                       c.chunk_len, c.is_last, c.ctx_len, stream)))
            continue;  // cancelled; req->status already set
        if (!ragged_.admit_chunk(w, req, c, stream)) {
            cancel_sequence_(req);
            req->status = RequestStatus::CANCELLED;
        }
    }

    // Without a prefill member the riders decode on the separate step (the
    // caller's decode step runs when mixed_served_this_step_ stays false).
    if (w.geoms.empty())
        return;
    ragged_.add_riders(w, riders);
    if (w.geoms.size() == 1) {
        // A single survivor gains nothing from the ragged plumbing: run it
        // through the serial path (the KV alloc and state reset above are
        // idempotent for the re-entry).
        step_prefill_one(w.geoms[0].req, effective_chunk, stream);
        return;
    }

    Tensor logits_out;
    if (!ragged_.forward(w, logits_out, stream)) {
        for (auto& g : w.geoms) {
            cancel_sequence_(g.req);
            g.req->status = RequestStatus::CANCELLED;
        }
        return;
    }
    for (int s = 0; s < w.n_pf; ++s)
        if (ragged_.finish_row(w, s, logits_out, stream))
            finish_request(w.geoms[s].req);

    // Riders: each one's single row is its sequence's last row, so logits
    // rows [n_pf, n_seq) are theirs in order. Sampled and delivered by the
    // decode path (per-request sampler, penalty histories, stop logic,
    // streaming) so a mixed step is indistinguishable from prefill followed
    // by decode.
    if (w.n_riders > 0) {
        InferenceState dstate = ragged_.rider_state(*riders);
        Tensor rider_logits = logits_out.slice(w.n_pf, w.n_pf + w.n_riders);
        auto tokens = sample_decode_rows_(dstate, *riders, rider_logits, stream);
        // No async-loop launch from here: the loop would hold the engine on
        // one decoder for a burst while the prompts this step is for wait.
        step_decode_process_outputs(*riders, tokens, Tensor(), /*needs_logprobs=*/false,
                                    /*needs_constrained=*/false, stream, /*allow_loop=*/false);
        mixed_served_this_step_ = true;
        ragged_.note_mixed_step();
    }

    if (w.deferred > 0)
        IMP_LOG_DEBUG("Ragged prefill: %zu requests deferred to the next step (row cap)", w.deferred);
}

}  // namespace imp
