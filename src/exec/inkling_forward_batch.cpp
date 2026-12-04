// Inkling2-Loop decode across slots (InklingForward::run_peers): one call with one row per sequence. Row r's
// conv state, sliding rings, position and block table come from SeqRows (compute/inkling_ops.h); every
// other kernel of the step is row-wise. The weights are read once per call instead of once per slot: one
// row 3.91 ms, two rows of one sequence 4.92 ms (InklingRows.DISABLED_CallCostCurveBench).

#include "exec/inkling_forward.h"

#include "compute/inkling_ops.h"
#include "core/logging.h"

#include <algorithm>

namespace imp {

using namespace inkling;

bool InklingForward::serves(int pos, int32_t tok) const {
    return look_.on() && !tap && pos == pos_ && look_.stored(pos, tok) > 0;
}

// Same weights, slab layout, adapter and dense copies; the sequence at pos with room for one row. The
// full-attention K/V in the same pool, the sliding rings as far from this forward's as the conv state.
bool InklingForward::peer_fits_(const InklingForward& p, int pos) const {
    const bool same = p.w_ == w_ && p.max_tokens_ == max_tokens_ && p.ring_ == ring_ && p.seg_ == seg_ &&
                      p.conv_state_floats_ == conv_state_floats_ && p.lora_ == lora_ && p.dense8_ == dense8_;
    const bool ready = !p.tap && p.ok_ && p.kv_.bound() && p.conv_all_ && pos >= 1 && pos == p.pos_ &&
                       pos + 1 <= p.max_ctx_ && pos + 1 <= p.kv_.rows();
    // A peer's draft gets its rows from this forward's feature planes.
    const bool draft = !p.look_.hooks().on_rows || (look_.feat() && p.look_.taps() == look_.taps());
    const intptr_t off = reinterpret_cast<intptr_t>(p.conv_all_) - reinterpret_cast<intptr_t>(conv_all_);
    return same && ready && draft && kv_.follows(p.kv_, off);
}

bool InklingForward::peers_fit_(std::span<half* const> rows, std::span<InklingForward* const> peers,
                                const int* pos) const {
    const size_t n = peers.size();
    if (n < 2 || n > static_cast<size_t>(kGraphRows) || rows.size() != n || !pos || tap || !ok_ || !d_seq_ ||
        !conv_all_)
        return false;
    for (size_t r = 0; r < n; ++r) {
        if (!peers[r] || !rows[r] || !peer_fits_(*peers[r], pos[r]))
            return false;
        for (size_t q = 0; q < r; ++q)
            if (peers[q] == peers[r])
                return false;
    }
    return true;
}

// rows <-> dec_h_ (in: into dec_h_): one copy when the rows lie back to back.
void InklingForward::peer_rows_(std::span<half* const> rows, bool in, cudaStream_t s) {
    const size_t n = rows.size(), H = static_cast<size_t>(w_->cfg.hidden), hb = H * sizeof(half);
    bool packed = true;
    for (size_t r = 1; r < n; ++r)
        packed = packed && rows[r] == rows[0] + r * H;
    for (size_t r = 0; r < (packed ? 1 : n); ++r) {
        half* d = dec_h_ + r * H;
        const size_t b = packed ? hb * n : hb;
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(in ? d : rows[r], in ? rows[r] : d, b, cudaMemcpyDeviceToDevice, s));
    }
}

// What run() does before a one-row call without drafts: the history, the stored lookahead call settled,
// the step counted as a plain one by the draft policy.
void InklingForward::peer_begin_(int32_t tok, cudaStream_t s) {
    ck_.disarm();
    look_.unserve();
    ck_.record(pos_, &tok, 1);
    if (look_.on())
        (void)look_.due(pos_ + kGraphRows <= std::min(max_ctx_, kv_.rows()), /*ask=*/false);
    look_.settle(pos_, conv_all_, s);
}

// What segment_ does after a one-row call: position, checkpoint on the grid, the draft's feature rows.
void InklingForward::peer_end_(const float* feat, int cap, cudaStream_t s) {
    const int pos = pos_++;
    ck_.wrote(pos_);
    if (pos_ % kGrid == 0)
        ck_.store(pos_ / kGrid, s, conv_all_);
    if (look_.hooks().on_rows)
        look_.hooks().on_rows(feat, cap, 1, pos, s);
}

bool InklingForward::run_peers(std::span<half* const> rows, std::span<InklingForward* const> peers,
                               const int32_t* ids, const int* pos, cudaStream_t s) {
    const int n = static_cast<int>(peers.size());
    if (!ids || !s || !peers_fit_(rows, peers, pos))
        return false;
    drop_stale_graphs_(s);
    if (decode_graph_ok_ && !peer_exec_[n - 1].get())
        capture_decode_(n, s, /*peers=*/true);
    const bool graph = decode_graph_ok_ && peer_exec_[n - 1].get();
    SeqRow host[kGraphRows];
    for (int r = 0; r < n; ++r) {
        InklingForward& p = *peers[r];
        host[r].off = reinterpret_cast<intptr_t>(p.conv_all_) - reinterpret_cast<intptr_t>(conv_all_);
        host[r].table = p.kv_.table();
        host[r].pos = pos[r];
        p.peer_begin_(ids[r], s);
    }
    // A copy from pageable memory has read host before it returns.
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(d_seq_, host, static_cast<size_t>(n) * sizeof(SeqRow), cudaMemcpyHostToDevice, s));
    peer_rows_(rows, /*in=*/true, s);
    marks_n_ = 0;
    if (graph) {
        if (cudaGraphLaunch(peer_exec_[n - 1].get(), s) != cudaSuccess)
            return false;
    } else {
        peer_eager_(n, s);
    }
    peer_rows_(rows, /*in=*/false, s);
    const size_t H = static_cast<size_t>(w_->cfg.hidden);
    for (int r = 0; r < n; ++r)
        peers[r]->peer_end_(look_.feat() ? look_.feat() + static_cast<size_t>(r) * H : nullptr, seg_, s);
    return ok_;
}

// The step of run_peers without its graph (a capture failed): seq_ set while it runs.
void InklingForward::peer_eager_(int n, cudaStream_t s) {
    const size_t e = static_cast<size_t>(n) * static_cast<size_t>(w_->cfg.hidden);
    seq_ = SeqRows{d_seq_, n};
    try {
        f16_to_f32(dec_h_, h_, e, s);
        layers_(n, s);
        f32_to_f16(mix_[0], dec_h_, e, s);
    } catch (...) {
        seq_ = {};
        throw;
    }
    seq_ = {};
}

}  // namespace imp
