// Ragged prefill and mixed-step glue: RaggedPrefill (prefill/ragged_prefill.h) plans, uploads and
// forwards the wave; Engine allocates KV, cancels, finishes and samples the riders in the original order.

#include "runtime/engine.h"
#include "runtime/engine_internal.h"
#include "memory/kv_cache.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <vector>

namespace imp {

namespace {

// DSpark context of one ragged forward: the bound member's chunk, else the newest member at its prompt start
// binds (as a serial prefill would) unless the bound request rides along with a larger token budget left,
// the one likelier to decode alone last; then the bound rider's decode row. Without it a request admitted
// beside a decoding one never drafted (Qwen4-35B-A3B + DFlash2: 2048-token reply 264.3 -> 292.9 tok/s).
void dspark_feed_wave(SpecDecoder& spec, const RaggedPrefill::Wave& w, cudaStream_t stream) {
    if (!spec.dspark_on())
        return;
    int pick = -1;
    for (int s = 0; s < w.n_pf; ++s) {
        const auto& g = w.geoms[static_cast<size_t>(s)];
        if (g.req->id == spec.dspark_bound()) {
            pick = s;
            break;
        }
        if (g.offset == 0 && (pick < 0 || g.req->id > w.geoms[static_cast<size_t>(pick)].req->id))
            pick = s;
    }
    const auto left = [](const Request& r) {
        return static_cast<long long>(r.max_tokens) - static_cast<long long>(r.output_tokens.size());
    };
    for (size_t s = static_cast<size_t>(w.n_pf); pick >= 0 && s < w.geoms.size(); ++s) {
        const Request& r = *w.geoms[s].req;
        if (r.id == spec.dspark_bound() && left(r) >= left(*w.geoms[static_cast<size_t>(pick)].req))
            pick = -1;  // the bound rider keeps the drafter
    }
    if (pick >= 0) {
        const auto& g = w.geoms[static_cast<size_t>(pick)];
        spec.dspark_prefill_feed(*g.req, g.offset, g.chunk_len, w.h_soff[static_cast<size_t>(pick)]);
    }
    for (size_t s = static_cast<size_t>(w.n_pf); s < w.geoms.size(); ++s)
        spec.dspark_stash_at(*w.geoms[s].req, static_cast<size_t>(w.h_soff[s]), 0, stream);
}

}  // namespace

void Engine::mixed_collect_riders_(std::vector<std::shared_ptr<Request>>& riders) {
    riders.clear();
    if (!ragged_.riders_admitted(sched_decode_batch_, graph_.pipe().in_flight, graph_.constrained().active))
        return;
    const int kv_bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    for (auto& r : sched_decode_batch_) {
        if (!decode_.prepare_kv(r, kv_bs))
            continue;  // cancelled, exactly as step_decode would have
        riders.push_back(r);
    }
}

void Engine::step_prefill_ragged_(std::vector<std::shared_ptr<Request>>& reqs, int effective_chunk,
                                  cudaStream_t stream, std::vector<std::shared_ptr<Request>>* riders) {
    const int kv_bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    RaggedPrefill::Wave w;
    ragged_.begin(w, reqs.size(), riders, effective_chunk, kv_bs);
    const SnapshotInputs snap_in = serial_.snapshot_inputs();
    for (auto& req : reqs) {
        RaggedPrefill::Chunk c;
        if (!ragged_.plan_chunk(w, *req, snap_in, c)) {
            if (req->status == RequestStatus::CANCELLED)
                teardown_.cancel_sequence(req);  // admission already took its KV blocks
            continue;
        }
        if (!prefill_outcome_(req, serial_.allocate_kv(*req, snap_in, kv_bs, c.total, c.eff, c.offset,
                                                       c.chunk_len, c.is_last, c.ctx_len, stream)))
            continue;  // cancelled; req->status already set
        if (!ragged_.admit_chunk(w, req, c, stream)) {
            teardown_.cancel_sequence(req);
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
            teardown_.cancel_sequence(g.req);
            g.req->status = RequestStatus::CANCELLED;
        }
        return;
    }
    dspark_feed_wave(spec_, w, stream);
    for (int s = 0; s < w.n_pf; ++s)
        if (ragged_.finish_row(w, s, logits_out, stream))
            teardown_.finish(w.geoms[s].req);

    // Riders: each one's single row is its sequence's last row, so logits
    // rows [n_pf, n_seq) are theirs in order; the decode path samples and delivers them.
    if (w.n_riders > 0) {
        InferenceState dstate = ragged_.rider_state(*riders);
        Tensor rider_logits = logits_out.slice(w.n_pf, w.n_pf + w.n_riders);
        decode_.deliver_riders(dstate, *riders, rider_logits, stream);
        mixed_served_this_step_ = true;
        ragged_.note_mixed_step();
    }

    if (w.deferred > 0)
        IMP_LOG_DEBUG("Ragged prefill: %zu requests deferred to the next step (row cap)", w.deferred);
}

}  // namespace imp
