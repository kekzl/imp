#include "exec/attention/vision_bidir_rerun.h"

#include "compute/attention.h"
#include "exec/inference_state.h"
#include "model/vision_spans.h"

#include <span>
#include <stdexcept>
#include <string>

namespace imp {

void rerun_vision_bidir_rows(const Fa2PrefillArgs& a, const InferenceState& state, int pos) {
    if (state.n_image_spans <= 0 || a.sliding_window <= 0)
        return;
    const std::span<const TokenSpan> spans(state.image_spans, static_cast<size_t>(state.n_image_spans));
    const auto reruns = vision_bidir_reruns(spans, pos, a.n, a.q_offset);
    if (!reruns)
        throw std::runtime_error("vision bidir rerun: " + reruns.error());
    const size_t q_row = static_cast<size_t>(a.nh) * a.hd * dtype_size(a.q->qtype);
    for (const BidirRerun& r : *reruns) {
        if (r.kv_end > a.kv_len)
            throw std::runtime_error("vision bidir rerun: picture keys end at " + std::to_string(r.kv_end) +
                                     " past the " + std::to_string(a.kv_len) + " K rows");
        const int64_t qs[4] = {1, r.q_end - r.q_begin, a.nh, a.hd};
        const int64_t ks[4] = {1, r.kv_end, a.nkv, a.hd};
        Tensor q(static_cast<char*>(a.q->data) + (r.q_begin * q_row), a.q->qtype, 4, qs, true);
        Tensor o(static_cast<char*>(a.o->data) + (r.q_begin * q_row), a.o->qtype, 4, qs, true);
        Tensor k(a.k->data, a.k->qtype, 4, ks, true);
        Tensor v(a.v->data, a.v->qtype, 4, ks, true);
        attention_prefill_dispatch(q, k, v, o, a.scale, /*causal=*/false, a.sliding_window, a.softcap,
                                   a.stream, *a.rcfg, r.q_offset);
    }
}

}  // namespace imp
