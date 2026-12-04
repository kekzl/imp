// Conv-state checkpoints of one Inkling slot's sequence (inkling_checkpoints.h). Host code: copies and
// bookkeeping.

#include "exec/inkling_checkpoints.h"

#include "core/logging.h"

#include <algorithm>

namespace imp {

void InklingCheckpoints::plan(const InklingSlabLayout& sl, int window, int seg, int n_apps) {
    floats_ = sl.conv_app_floats * static_cast<size_t>(n_apps);
    ring_ = sl.ring;
    window_ = window;
    seg_ = seg;
    // 30 checkpoints of 3.66 MiB at a 1024-row segment: 109.7 MiB pinned per slot, none taken later.
    n_ = inkling_checkpoint_slots(sl, window, seg, kGrid);
    const size_t ckpt_bytes = static_cast<size_t>(n_) * floats_ * sizeof(float);
    host_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(), ckpt_bytes);
    if (!host_) {
        IMP_LOG_WARN("inkling: %d conv-state checkpoints (%.1f MiB pinned) not allocated, no prefix reuse",
                     n_, static_cast<double>(ckpt_bytes) / 1048576.0);
        n_ = 0;
    }
}

float* InklingCheckpoints::at(int g) const {
    if (g < 1 || n_ < 1)
        return nullptr;
    return host_.as<float>() + static_cast<size_t>((g - 1) % n_) * floats_;
}

bool InklingCheckpoints::holds(int g) const {
    // Sliding K/V of [g * kGrid - window, g * kGrid) must not have been overwritten by positions up to hw_.
    return g >= 1 && g >= lo_ && g <= valid_ && g > free_ && hw_ - g * kGrid <= ring_ - window_ &&
           at(g) != nullptr;
}

int InklingCheckpoints::held() const { return std::max(valid_ - std::max(free_, lo_ - 1), 0); }

const float* InklingCheckpoints::state(int pos) const {
    return pos > 0 && pos % kGrid == 0 && holds(pos / kGrid) ? at(pos / kGrid) : nullptr;
}

void InklingCheckpoints::store(int g, cudaStream_t s, const float* state) {
    float* dst = at(g);
    const bool ok = dst &&
                    cudaMemcpyAsync(dst, state, floats_ * sizeof(float), cudaMemcpyDeviceToHost, s) ==
                        cudaSuccess &&
                    cudaStreamSynchronize(s) == cudaSuccess;
    valid_ = ok ? g : std::min(valid_, g - 1);
    // The ring slot held checkpoint g - n_. find() resumes at checkpoint c only while
    // hw_ - c * kGrid <= ring_ - window, and hw_ never falls within a sequence: older checkpoints are dead.
    // A segment stores its checkpoints before hw_ moves, hence the seg_ of margin.
    free_ = std::max(free_, g - n_);
    const int dead_below = std::max(hw_, g * kGrid) - (ring_ - window_) - seg_;
    while ((free_ + 1) * kGrid < dead_below)
        ++free_;
}

int InklingCheckpoints::agree(std::span<const int32_t> tokens, size_t lim, int pos) const {
    lim = std::min({hist_.size(), static_cast<size_t>(pos), lim, tokens.size()});
    size_t d = 0;
    while (d < lim && hist_[d] == tokens[d])
        ++d;
    return static_cast<int>(d);
}

int InklingCheckpoints::find(std::span<const int32_t> tokens, size_t lim, int pos) const {
    const int g = std::min(agree(tokens, lim, pos) / kGrid, valid_);
    return g > 0 && holds(g) ? g * kGrid : 0;
}

bool InklingCheckpoints::reaches(int p, int pos) const {
    // Ring rows of [p - window, p) are intact while no position from p - window + ring_ on was written;
    // after a cross-slot restore at checkpoint lo_ the rows before it are another sequence's.
    return p >= 0 && p <= pos && p >= (lo_ > 1 ? lo_ * kGrid : 0) && hw_ - p <= ring_ - window_;
}

void InklingCheckpoints::clear() {
    hw_ = valid_ = free_ = 0;  // no checkpoint is valid any more
    lo_ = 1;
    if (!armed_)
        hist_.clear();
    armed_ = false;
}

void InklingCheckpoints::arm(std::span<const int32_t> tokens) {
    hist_.assign(tokens.begin(), tokens.end());
    armed_ = true;
}

void InklingCheckpoints::resume(int g) {
    armed_ = false;
    valid_ = g;
}

void InklingCheckpoints::adopt(std::span<const int32_t> tokens, int g) {
    hist_.assign(tokens.begin(), tokens.end());
    armed_ = false;
    hw_ = g * kGrid;
    valid_ = 0;
    free_ = g - 1;
    lo_ = g;
}

void InklingCheckpoints::cut(int pos) {
    armed_ = false;
    if (hist_.size() > static_cast<size_t>(pos))
        hist_.resize(static_cast<size_t>(pos));
    valid_ = std::min(valid_, pos / kGrid);
}

void InklingCheckpoints::record(int pos0, const int32_t* ids, int T) {
    for (int i = 0; i < T; ++i)
        if (static_cast<size_t>(pos0) + static_cast<size_t>(i) >= hist_.size())
            hist_.push_back(ids ? ids[i] : -1);
}

}  // namespace imp
