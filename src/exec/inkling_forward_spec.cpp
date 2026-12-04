// Inkling2-Loop decode lookahead (inkling_forward.h): the planes of the lookahead state (inkling_lookahead.h)
// and the one-row step that serves a stored row or runs anchor + drafts as one call.

#include "exec/inkling_forward.h"

#include "compute/inkling_ops.h"
#include "core/logging.h"
#include "core/cuda_raii.h"

#include <algorithm>
#include <utility>

namespace imp {

using namespace inkling;

bool InklingForward::enable_lookahead(InklingSpecHooks hooks, std::vector<int> taps, const half* embed,
                                      const InklingLookRegion& look) {
    const InklingConfig& c = w_->cfg;
    const size_t H = static_cast<size_t>(c.hidden), n = conv_state_floats_ * conv_state_.size();
    if (taps.size() < 2 || !embed || !ok_)
        return false;
    if (look && (look.l->taps != static_cast<int>(taps.size()) || look.l->seg != seg_)) {
        IMP_LOG_WARN("inkling: lookahead region planned for %d taps x %d rows, not %zu x %d", look.l->taps,
                     look.l->seg, taps.size(), seg_);
        return false;
    }
    // Planes in the slab's region (inkling_look_layout), or allocated here (a standalone forward).
    const InklingLookLayout* l = look.l;
    InklingLookahead::Planes p;
    p.feat = look ? look.at<float>(l->feat) : arena_.f32(taps.size() * static_cast<size_t>(seg_) * H);
    p.conv_pre = look ? look.at<float>(l->conv_pre) : arena_.f32(n);
    p.conv_tmp = look ? look.at<float>(l->conv_tmp) : arena_.f32(n);
    p.conv_log = look ? look.at<float>(l->conv_log) : arena_.f32(n / 3 * kGraphRows);
    p.look_h = look ? look.at<half>(l->look_h) : arena_.f16(H * kGraphRows);
    p.ids = look ? look.at<int32_t>(l->ids)
                 : static_cast<int32_t*>(arena_.alloc(kGraphRows * sizeof(int32_t)));
    InklingLookahead::Dims d;
    d.n_apps = static_cast<int>(conv_state_.size());
    d.kd = c.n_kv_heads * c.head_dim;
    d.hidden = c.hidden;
    d.seg = seg_;
    d.conv_floats = n;
    look_.place(p, d);
    if (!ok_)
        return false;
    look_.bind(std::move(hooks), std::move(taps), embed);
    // The small-call graphs were captured without the feature planes and the conv log.
    for (int i = 0; i < kGraphRows; ++i) {
        decode_exec_[i].reset(nullptr);
        decode_graph_[i].reset(nullptr);
        peer_exec_[i].reset(nullptr);
        peer_graph_[i].reset(nullptr);
    }
    return true;
}

bool InklingForward::step_spec_(half* h, int32_t tok, cudaStream_t s) {
    const size_t Hd = static_cast<size_t>(w_->cfg.hidden), hb = Hd * sizeof(half);
    const int pos = pos_;
    // A stored row for this position whose token is the one fed: serve it.
    if (const int j = look_.stored(pos, tok); j > 0) {
        look_.serve(j, h, s);
        ++pos_;
        if (pos_ % kGrid == 0)
            ck_.store(pos_ / kGrid, s, look_.row_state(j, s));
        return ok_;
    }
    const bool drafted = look_.due(pos_ + kGraphRows <= std::min(max_ctx_, kv_.rows()), /*ask=*/true);
    look_.settle(pos_, conv_all_, s);
    int32_t drafts[kGraphRows] = {};
    int n = 0;
    if (drafted)
        n = look_.propose(tok, h, pos, drafts, s);
    n = std::clamp(n, 0, kGraphRows - 1);
    const int rows = n + 1;
    drop_stale_graphs_(s);
    if (decode_graph_ok_ && !decode_exec_[rows - 1].get())
        capture_decode_(rows, s);
    if (!decode_graph_ok_ || !decode_exec_[rows - 1].get()) {
        IMP_LOG_ERROR("inkling: lookahead needs the %d-row graph", rows);
        return false;
    }
    // Rows: the anchor's embedding as given, then the drafts' from the table.
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(dec_h_, h, hb, cudaMemcpyDeviceToDevice, s));
    if (n > 0)
        look_.stage(drafts, n, mix_[1], dec_h_, conv_all_, s);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_pos_, &pos, sizeof(int), cudaMemcpyHostToDevice, s));
    if (cudaGraphLaunch(decode_exec_[rows - 1].get(), s) != cudaSuccess)
        return false;
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h, dec_h_, hb, cudaMemcpyDeviceToDevice, s));
    look_.store(pos, tok, drafts, n, dec_h_, s);
    pos_ = pos + 1;
    ck_.wrote(pos + rows);
    if (pos_ % kGrid == 0) {
        // After row 0 of a logged call, or simply the state of a one-row call.
        ck_.store(pos_ / kGrid, s, n > 0 ? look_.row_state(0, s) : conv_all_);
    }
    look_.hooks().on_rows(look_.feat(), seg_, rows, pos, s);
    return ok_;
}

}  // namespace imp
