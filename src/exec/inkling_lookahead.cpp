// Decode lookahead of one Inkling slot (inkling_lookahead.h): the draft's pay-off, the stored multi-row call
// and the conv state behind it.

#include "exec/inkling_lookahead.h"

#include "compute/inkling_ops.h"
#include "core/logging.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace imp {

using namespace inkling;

void InklingLookahead::place(const Planes& p, const Dims& d) {
    d_ = d;
    feat_ = p.feat;
    conv_pre_ = p.conv_pre;
    conv_tmp_ = p.conv_tmp;
    conv_log_ = p.conv_log;
    look_h_ = p.look_h;
    d_ids_ = p.ids;
}

void InklingLookahead::bind(InklingSpecHooks hooks, std::vector<int> taps, const half* embed) {
    taps_ = std::move(taps);
    embed_ = embed;
    hooks_ = std::move(hooks);
}

void InklingLookahead::conv_at(int row, float* dst, cudaStream_t s) const {
    conv_state_at(conv_pre_, conv_log_, dst, row, d_.n_apps, d_.kd, d_.hidden, kRows, s);
}

int InklingLookahead::stored(int pos, int32_t tok) const {
    const int j = pos0_ >= 0 ? pos - pos0_ : 0;
    return j >= 1 && j < n_ && tok == tok_[j] ? j : 0;
}

void InklingLookahead::serve(int j, half* h, cudaStream_t s) {
    const size_t Hd = static_cast<size_t>(d_.hidden);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h, look_h_ + static_cast<size_t>(j) * Hd, Hd * sizeof(half),
                                       cudaMemcpyDeviceToDevice, s));
    row_ = j;
    ++stats_.accepted;
    ++hits_;
}

const float* InklingLookahead::row_state(int row, cudaStream_t s) {
    conv_at(row, conv_tmp_, s);
    return conv_tmp_;
}

// Pay-off of the draft, called at every step that is not served from a stored row; true = ask it.
// In confirmed rows (each saves about 4 ms): the draft call costs 0.33 (1.3 ms), a draft row 0.22 (0.89 ms).
// A step pays while its confirmed rows exceed that, judged over a running mean after kProbe steps; a draft
// that does not pay rests for kRest tokens (24 / 96 at mix 0.1 rested 1721 of 3584 steps, 48 / 48 at 0.03
// with the calibrated row choice 1128 of 6656: 197.8 -> 222.7 tok/s).
bool InklingLookahead::due(bool room, bool ask) {
    constexpr float kDraftCost = 0.33f, kRowCost = 0.22f, kMix = 0.03f;
    constexpr int kProbe = 48, kRest = 48;
    if (drafted_) {
        const float rows = pos0_ >= 0 ? static_cast<float>(n_ - 1) : 0.0f;
        mean_hits_ += kMix * (static_cast<float>(hits_) - mean_hits_);
        mean_rows_ += kMix * (rows - mean_rows_);
        if (++tried_ >= kProbe && mean_hits_ < kDraftCost + kRowCost * mean_rows_) {
            pause_ = kRest;
            tried_ = 0;
        }
    }
    if (pos0_ >= 0)
        ++stats_.confirmed[hits_];
    hits_ = 0;
    const bool due = pause_ == 0 && room;
    if (pause_ > 0) {
        ++stats_.paused;
        if (--pause_ == 0)
            mean_hits_ = 1.0f, mean_rows_ = 2.0f;  // a fresh probe starts from a paying guess
    }
    drafted_ = ask && due;
    return drafted_;
}

int InklingLookahead::propose(int32_t anchor, const half* d_emb, int pos, int32_t* out, cudaStream_t s) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = hooks_.propose(anchor, d_emb, pos, out, s);
    stats_.propose_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++stats_.proposals;
    return n;
}

void InklingLookahead::stage(const int32_t* drafts, int n, float* tmp, half* dst, const float* conv,
                             cudaStream_t s) {
    const size_t Hd = static_cast<size_t>(d_.hidden);
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(d_ids_, drafts, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    embed_rows(embed_, d_ids_, tmp, n, d_.hidden, s);
    f32_to_f16(tmp, dst + Hd, static_cast<size_t>(n) * Hd, s);
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(conv_pre_, conv, d_.conv_floats * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

void InklingLookahead::store(int pos, int32_t tok, const int32_t* drafts, int n, const half* rows,
                             cudaStream_t s) {
    const size_t hb = static_cast<size_t>(d_.hidden) * sizeof(half);
    pos0_ = -1;
    if (n > 0) {
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(look_h_, rows, hb * static_cast<size_t>(n + 1), cudaMemcpyDeviceToDevice, s));
        pos0_ = pos;
        row_ = 0;
        n_ = n + 1;
        tok_[0] = tok;
        std::copy(drafts, drafts + n, tok_ + 1);
    }
    ++stats_.steps;
    stats_.drafted += n;
    if (stats_.steps % 512 == 0)
        IMP_LOG_INFO(
            "inkling: lookahead %ld steps (%ld paused), %ld of %ld draft rows confirmed (%.2f tokens "
            "per step), draft call %.2f ms, steps by confirmed rows 0..7: %ld %ld %ld %ld %ld %ld %ld %ld",
            stats_.steps, stats_.paused, stats_.accepted, stats_.drafted,
            1.0 + static_cast<double>(stats_.accepted) / static_cast<double>(stats_.steps),
            stats_.propose_ms / static_cast<double>(std::max(stats_.proposals, 1L)), stats_.confirmed[0],
            stats_.confirmed[1], stats_.confirmed[2], stats_.confirmed[3], stats_.confirmed[4],
            stats_.confirmed[5], stats_.confirmed[6], stats_.confirmed[7]);
}

// The conv state holds every row of the stored lookahead call: the last confirmed one is row pos - 1 - pos0_.
bool InklingLookahead::confirmed(int pos, float* dst, cudaStream_t s) const {
    if (pos0_ < 0)
        return false;
    const int last = pos - 1 - pos0_;
    if (last >= n_ - 1)
        return false;
    conv_at(last, dst, s);
    return true;
}

void InklingLookahead::settle(int pos, float* conv, cudaStream_t s) {
    (void)confirmed(pos, conv, s);
    pos0_ = -1;
}

// A request starts from the same draft policy state whatever the slot served before: the same prompt
// then drafts at the same steps (a resend at temperature 0 gave two texts otherwise).
void InklingLookahead::drop() {
    pos0_ = -1;
    mean_hits_ = mean_rows_ = 0.0f, tried_ = pause_ = 0, drafted_ = false;
}

void InklingLookahead::restart(int keep) const {
    if (hooks_.restart)
        hooks_.restart(keep);
}

// Calls of 2..kRows rows log their conv inputs: a lookahead call may be cut short later.
InklingLookahead::ConvLog InklingLookahead::log_at(size_t app, int T, bool seq) const {
    if (!conv_log_ || T < 2 || T > kRows || seq)
        return {};
    const size_t R = kRows, KD = static_cast<size_t>(d_.kd), H = static_cast<size_t>(d_.hidden);
    float* base = conv_log_ + app * R * (2 * KD + 2 * H);
    return {base, base + R * KD, base + 2 * R * KD, base + 2 * R * KD + R * H};
}

bool InklingLookahead::taps_visit(int visit) const {
    for (size_t k = 0; feat_ && k + 1 < taps_.size(); ++k)
        if (taps_[k] == visit)
            return true;
    return false;
}

// Feature plane k: the stream the next visit starts from.
void InklingLookahead::tap(int visit, const float* h, int T, cudaStream_t s) {
    const size_t H = static_cast<size_t>(d_.hidden);
    for (size_t k = 0; feat_ && k + 1 < taps_.size(); ++k)
        if (taps_[k] == visit)
            add_f32(h, nullptr, feat_ + k * static_cast<size_t>(d_.seg) * H, static_cast<size_t>(T) * H, s);
}

float* InklingLookahead::final_plane() const {
    if (!feat_)
        return nullptr;
    return feat_ + (taps_.size() - 1) * static_cast<size_t>(d_.seg) * static_cast<size_t>(d_.hidden);
}

}  // namespace imp
