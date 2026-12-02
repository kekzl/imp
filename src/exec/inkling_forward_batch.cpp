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
    const int j = look_pos0_ >= 0 ? pos - look_pos0_ : 0;
    return static_cast<bool>(spec_.propose) && !tap && pos == pos_ && j >= 1 && j < look_n_ &&
           tok == look_tok_[j];
}

// The full-attention K/V in the same pool, the sliding rings as far from this forward's as the conv state.
bool InklingForward::kv_follows_(const InklingForward& p) const {
    const InklingConfig& c = w_->cfg;
    const auto at = [](const void* x) { return reinterpret_cast<intptr_t>(x); };
    const intptr_t off = at(p.conv_all_) - at(conv_all_);
    for (size_t a = 0; a < k_.size(); ++a) {
        const intptr_t want = c.global[static_cast<size_t>(c.app_layer(static_cast<int>(a)))] ? 0 : off;
        if (!k_[a] || !v_[a] || at(p.k_[a]) - at(k_[a]) != want || at(p.v_[a]) - at(v_[a]) != want)
            return false;
    }
    return true;
}

// Same weights, slab layout, adapter and dense copies; the sequence at pos with room for one row.
bool InklingForward::peer_fits_(const InklingForward& p, int pos) const {
    const bool same = p.w_ == w_ && p.max_tokens_ == max_tokens_ && p.ring_ == ring_ && p.seg_ == seg_ &&
                      p.conv_state_floats_ == conv_state_floats_ && p.lora_ == lora_ &&
                      p.dense8_ == dense8_ && p.k_.size() == k_.size();
    const bool ready = !p.tap && p.ok_ && p.kv_bound_ && p.conv_all_ && pos >= 1 && pos == p.pos_ &&
                       pos + 1 <= p.max_ctx_ && pos + 1 <= p.table_rows_;
    // A peer's draft gets its rows from this forward's feature planes.
    const bool draft = !p.spec_.on_rows || (feat_ && p.taps_ == taps_);
    return same && ready && draft && kv_follows_(p);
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
    armed_ = false;
    look_row_ = -1;
    if (static_cast<size_t>(pos_) >= hist_.size())
        hist_.push_back(tok);
    if (spec_.propose) {
        (void)draft_due_();
        drafted_ = false;
    }
    settle_(s);
}

// What segment_ does after a one-row call: position, checkpoint on the grid, the draft's feature rows.
void InklingForward::peer_end_(const float* feat, int cap, cudaStream_t s) {
    const int pos = pos_++;
    hw_ = std::max(hw_, pos_);
    if (pos_ % kGrid == 0)
        checkpoint_(s, conv_all_);
    if (spec_.on_rows)
        spec_.on_rows(feat, cap, 1, pos, s);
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
        host[r].table = p.blocks_;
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
        peers[r]->peer_end_(feat_ ? feat_ + static_cast<size_t>(r) * H : nullptr, seg_, s);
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
