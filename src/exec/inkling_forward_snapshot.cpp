// InklingForward's prefix reuse (inkling_forward.h): its own sequence resumed at a conv-state checkpoint
// (rewind, InklingCheckpoints) and the cross-slot snapshots another slot resumes from, the lookahead
// draft's rows with them (B-111 S4). Host code: copies and bookkeeping.

#include "exec/inkling_draft.h"
#include "exec/inkling_forward.h"
#include "core/logging.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace imp {

int InklingForward::match(std::span<const int32_t> tokens) const {
    // The last row is always computed: its logits start the reply.
    return ck_.find(tokens, tokens.empty() ? 0 : tokens.size() - 1, pos_);
}

int InklingForward::rewind(std::span<const int32_t> tokens, cudaStream_t s, int limit) {
    int g = std::min(match(tokens), std::max(limit, 0)) / kGrid;
    if (g > 0 && (!ck_.holds(g) || cudaMemcpyAsync(conv_all_, ck_.at(g), conv_state_bytes(),
                                                   cudaMemcpyHostToDevice, s) != cudaSuccess))
        g = 0;
    ck_.arm(tokens);
    look_.drop();  // the restored (or reset) conv state replaces a lookahead call's
    if (g == 0)
        return 0;  // run() at position 0 resets
    ck_.resume(g);
    pos_ = g * kGrid;
    look_.restart(pos_);
    return pos_;
}

void InklingForward::conv_snapshot(float* dst, cudaStream_t s) {
    if (look_.confirmed(pos_, dst, s))  // conv_all_ holds the stored call's draft rows too
        return;
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(dst, conv_all_, conv_state_bytes(), cudaMemcpyDeviceToDevice, s));
}

bool InklingForward::reaches(int pos) const { return conv_all_ && ck_.reaches(pos, pos_); }

bool InklingForward::seek(int pos, const float* conv, cudaStream_t s) {
    if (!conv || !reaches(pos) ||
        cudaMemcpyAsync(conv_all_, conv, conv_state_bytes(), cudaMemcpyDefault, s) != cudaSuccess)
        return false;
    // Rows from pos on are void: the stored lookahead call, the history and checkpoints past pos, the
    // draft's.
    look_.cut();
    ck_.cut(pos);
    pos_ = pos;
    look_.restart(pos);
    return true;
}

void InklingForward::set_snapshot_draft(const InklingDraftConfig* d) {
    if (w_)
        snap_ = inkling_snap_layout(layout_, w_->cfg.window, d);
}

int InklingForward::snapshot_pos(std::span<const int32_t> tokens) const {
    return ck_.find(tokens, tokens.size(), pos_);
}

bool InklingForward::snapshot_pieces(int pos, std::vector<SnapshotPiece>& out, cudaStream_t s) {
    out.clear();
    if (pos <= 0 || pos % kGrid != 0 || !conv_all_ || !ck_.holds(pos / kGrid))
        return false;
    out.push_back({ck_.at(pos / kGrid), 0, conv_state_floats_ * conv_state_.size() * sizeof(float)});
    std::vector<InklingSnapCopy> rings;
    inkling_snap_ring_copies(layout_, w_->cfg.window, pos, rings);
    const std::byte* base = reinterpret_cast<const std::byte*>(conv_all_);
    for (const InklingSnapCopy& c : rings)
        out.push_back({base + c.slot_off, c.entry_off, c.bytes});
    // The draft's rows, or none: a restore of this entry into a slot with a draft must not read a window.
    if (snapshot_has_draft() && !look_.hooks().save(pos, snap_.draft_off, out, s)) {
        out.clear();
        return false;
    }
    return true;
}

bool InklingForward::restore(std::span<const int32_t> tokens, const void* entry, int pos, cudaStream_t s,
                             bool with_draft) {
    const int g = pos / kGrid;
    const InklingSpecHooks& hooks = look_.hooks();
    if (!entry || !conv_all_ || ck_.slots() < 1 || pos <= 0 || pos % kGrid != 0 || pos > max_ctx_ ||
        static_cast<size_t>(pos) >= tokens.size() || (hooks.load && !(with_draft && snap_.draft_bytes > 0)))
        return false;
    std::vector<InklingSnapCopy> rings;
    inkling_snap_ring_copies(layout_, w_->cfg.window, pos, rings);
    const std::byte* src = static_cast<const std::byte*>(entry);
    std::byte* base = reinterpret_cast<std::byte*>(conv_all_);
    bool ok = cudaMemcpyAsync(conv_all_, src, conv_state_floats_ * conv_state_.size() * sizeof(float),
                              cudaMemcpyDefault, s) == cudaSuccess;
    for (const InklingSnapCopy& c : rings)
        ok = ok && cudaMemcpyAsync(base + c.slot_off, src + c.entry_off, c.bytes, cudaMemcpyDefault, s) ==
                       cudaSuccess;
    // rewind() at a checkpoint of its own, every earlier checkpoint and ring row another sequence's; the
    // draft takes its window from the entry and keeps no row of the slot's last sequence.
    ck_.adopt(tokens, g);
    look_.drop();
    pos_ = pos;
    if (hooks.load)
        ok = ok && hooks.load(pos, src, snap_.draft_off, s);
    if (ok)
        ck_.store(g, s, conv_all_);
    if (ok && ck_.last() == g)
        return true;
    reset(s);
    (void)cudaStreamSynchronize(s);  // the caller may drop entry once this returns
    return false;
}

bool InklingDraft::snapshot_pieces(int pos, size_t off, std::vector<SnapshotPiece>& out, cudaStream_t s) {
    const InklingDraftConfig& c = w_->cfg;
    if (!ok_ || !bound_ || pos <= 0)
        return false;
    flush_(s);
    // Every row before pos fed in this sequence and converted; a ring row of the window not written over.
    if (kept_pos0_ + kept_ < pos || (ring_ > 0 && hw_ > pos - c.window + ring_))
        return false;
    const size_t row = static_cast<size_t>(c.kv_heads) * c.head_dim * sizeof(half);
    std::vector<InklingSnapCopy> cp;
    for (int i = 0; i < c.layers; ++i) {
        if (!c.local[static_cast<size_t>(i)])
            continue;
        for (const half* ring : {k_[static_cast<size_t>(i)], v_[static_cast<size_t>(i)]}) {
            cp.clear();
            inkling_ring_window_copies(0, ring_, row, c.window, pos, off, cp);
            for (const InklingSnapCopy& x : cp)
                out.push_back({reinterpret_cast<const std::byte*>(ring) + x.slot_off, x.entry_off, x.bytes});
            off += static_cast<size_t>(c.window) * row;
        }
    }
    return true;
}

bool InklingDraft::load(int pos, const std::byte* entry, size_t off, cudaStream_t s) {
    const InklingDraftConfig& c = w_->cfg;
    if (!ok_ || !bound_ || pos <= 0 || !entry)
        return false;
    const size_t row = static_cast<size_t>(c.kv_heads) * c.head_dim * sizeof(half);
    std::vector<InklingSnapCopy> cp;
    bool ok = true;
    for (int i = 0; i < c.layers; ++i) {
        if (!c.local[static_cast<size_t>(i)])
            continue;
        for (half* ring : {k_[static_cast<size_t>(i)], v_[static_cast<size_t>(i)]}) {
            cp.clear();
            inkling_ring_window_copies(0, ring_, row, c.window, pos, off, cp);
            // A ring keeps every row twice (rows r and r + ring): the block reads its window in one stretch.
            for (const InklingSnapCopy& x : cp)
                for (size_t twice = 0; twice < (ring_ > 0 ? 2u : 1u); ++twice)
                    ok = ok &&
                         cudaMemcpyAsync(reinterpret_cast<std::byte*>(ring) + x.slot_off +
                                             twice * static_cast<size_t>(ring_) * row,
                                         entry + x.entry_off, x.bytes, cudaMemcpyDefault, s) == cudaSuccess;
            off += static_cast<size_t>(c.window) * row;
        }
    }
    // Nothing of the slot's last sequence is kept: the feature rows from pos on arrive with the prefill.
    kept_pos0_ = pos, kept_ = 0, done_ = 0;
    drafted_pos_ = -1;
    hw_ = pos;
    return ok;
}

}  // namespace imp
