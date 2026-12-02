// M-RoPE position binding (B-172 step 3), moved out of engine_qwen3vl.cpp.

#include "runtime/qwen3vl/mrope_binder.h"

#include "core/logging.h"
#include "memory/buffer.h"
#include "exec/inference_state.h"
#include "memory/vram_allocator.h"
#include "model/model.h"
#include "runtime/request.h"

#include <algorithm>

namespace imp {

void MropeBinder::bind_(InferenceState& state, int n_tokens, VramOwned<int32_t>& buf, int& cap, bool fixed,
                        cudaStream_t stream) {
    const ModelConfig& mc = svc_.model->config();
    if (!mc.has_mrope() || n_tokens <= 0)
        return;

    // `cap` is the ALLOCATED capacity, so a null buffer always allocates:
    // setting a capacity before the memory exists would memcpy into nothing.
    if (!buf || n_tokens > cap) {
        if (buf && fixed) {
            // The decode buffer is baked into captured graphs; moving it would
            // leave them reading freed memory. Refuse this step's M-RoPE rather
            // than relocate underneath a replay.
            IMP_LOG_ERROR("M-RoPE: decode batch of %d exceeds the %d it was sized for", n_tokens, cap);
            state.mrope = MRopeParams{};
            return;
        }
        // A fixed buffer is sized once, to the batch ceiling, not to this step.
        const int want = fixed ? std::max(n_tokens, std::max(1, svc_.rt.max_batch_size)) : n_tokens;
        buf.reset();  // before the allocation: old and new never coexist
        buf = VramOwned<int32_t>(svc_.vram, static_cast<size_t>(3) * want, "mrope_positions");
        if (!buf) {
            IMP_LOG_ERROR("M-RoPE: could not allocate %d positions — falling back to single-axis", want);
            cap = 0;
            state.mrope = MRopeParams{};
            return;
        }
        cap = want;
    }

    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(buf.get(), scratch_.data(), scratch_.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
    state.mrope.positions = buf.get();
    state.mrope.stride = n_tokens;
    state.mrope.sec_t = mc.mrope_section[0];
    state.mrope.sec_h = mc.mrope_section[1];
    state.mrope.sec_w = mc.mrope_section[2];
    state.mrope.interleaved = mc.mrope_interleaved;
}

void MropeBinder::bind_prefill(InferenceState& state, const Request& req, int offset, int chunk_len,
                               cudaStream_t stream) {
    const ModelConfig& mc = svc_.model->config();
    if (!mc.has_mrope() || chunk_len <= 0)
        return;

    const size_t n_prompt = req.input_tokens.size();
    scratch_.assign(static_cast<size_t>(3) * chunk_len, 0);
    if (req.mrope_positions.size() == 3 * n_prompt && offset + chunk_len <= static_cast<int>(n_prompt)) {
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < chunk_len; ++i)
                scratch_[(static_cast<size_t>(a) * chunk_len) + i] =
                    req.mrope_positions[(static_cast<size_t>(a) * n_prompt) + offset + i];
    } else {
        // No image (or a prompt this engine did not lay out): plain ascending
        // positions on all three axes, which is what the single-axis path does.
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < chunk_len; ++i)
                scratch_[(static_cast<size_t>(a) * chunk_len) + i] = offset + i;
    }
    bind_(state, chunk_len, d_prefill_, prefill_cap_, /*fixed=*/false, stream);
}

void MropeBinder::bind_prefill_ragged(InferenceState& state,
                                      const std::vector<std::shared_ptr<Request>>& reqs,
                                      const std::vector<int>& offsets, const std::vector<int>& lens,
                                      int total_rows, cudaStream_t stream) {
    const ModelConfig& mc = svc_.model->config();
    if (!mc.has_mrope() || total_rows <= 0)
        return;

    // Axis-major [3, total_rows]: each request's chunk contributes its rows
    // at the same column range on all three axes. Vision requests are
    // excluded from ragged assembly, so every request takes the
    // plain-ascending branch of bind_prefill, replicated per sub-range.
    scratch_.assign(static_cast<size_t>(3) * total_rows, 0);
    int col = 0;
    for (size_t r = 0; r < reqs.size(); ++r) {
        const Request& req = *reqs[r];
        const int offset = offsets[r];
        const int chunk_len = lens[r];
        const size_t n_prompt = req.input_tokens.size();
        const bool laid_out = req.mrope_positions.size() == 3 * n_prompt &&
                              offset + chunk_len <= static_cast<int>(n_prompt);
        for (int a = 0; a < 3; ++a) {
            for (int i = 0; i < chunk_len; ++i) {
                scratch_[(static_cast<size_t>(a) * total_rows) + col + i] =
                    laid_out ? req.mrope_positions[(static_cast<size_t>(a) * n_prompt) + offset + i]
                             : offset + i;
            }
        }
        col += chunk_len;
    }
    bind_(state, total_rows, d_prefill_, prefill_cap_, /*fixed=*/false, stream);
}

void MropeBinder::bind_single(InferenceState& state, const Request& req) const {
    const ModelConfig& mc = svc_.model->config();
    // No delta buffer means no image, and a zero offset: what the unbound
    // path already computes, bit for bit.
    if (!mc.has_mrope() || !req.mrope_delta_dev)
        return;
    state.mrope.pos_delta = static_cast<const int*>(req.mrope_delta_dev->ptr());
    state.mrope.sec_t = mc.mrope_section[0];
    state.mrope.sec_h = mc.mrope_section[1];
    state.mrope.sec_w = mc.mrope_section[2];
    state.mrope.interleaved = mc.mrope_interleaved;
}

void MropeBinder::bind_decode(InferenceState& state, const std::vector<std::shared_ptr<Request>>& reqs,
                              cudaStream_t stream) {
    const ModelConfig& mc = svc_.model->config();
    if (!mc.has_mrope() || reqs.empty())
        return;

    // One offset per token, because a batch mixes an image request (negative
    // offset) with text requests (zero). The kernel adds it to the device
    // `positions` it already reads, so this path and the single-sequence one
    // compute the same number from the same source. Bound on every step, all-text
    // batches too: a pool graph captured without the pointer replays images at text positions.
    const int n = static_cast<int>(reqs.size());
    scratch_.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i)
        scratch_[static_cast<size_t>(i)] = reqs[i]->mrope_pos_delta;

    if (!d_decode_ || n > decode_cap_) {
        if (d_decode_ && decode_cap_ > 0) {
            // Sized once; a captured graph holds this pointer.
            IMP_LOG_ERROR("M-RoPE: decode batch of %d exceeds the %d it was sized for", n, decode_cap_);
            return;
        }
        const int want = std::max(n, std::max(1, svc_.rt.max_batch_size));
        d_decode_ = VramOwned<int32_t>(svc_.vram, static_cast<size_t>(want), "mrope_delta");
        if (!d_decode_)
            return;
        decode_cap_ = want;
    }
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_decode_.get(), scratch_.data(),
                                       static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
    state.mrope.pos_delta = d_decode_.get();
    state.mrope.stride = n;
    state.mrope.sec_t = mc.mrope_section[0];
    state.mrope.sec_h = mc.mrope_section[1];
    state.mrope.sec_w = mc.mrope_section[2];
    state.mrope.interleaved = mc.mrope_interleaved;
}

void MropeBinder::free_buffers() {
    d_prefill_.reset();
    d_decode_.reset();
    prefill_cap_ = 0;
    decode_cap_ = 0;
}

void MropeBinder::reserve(int prefill_rows, int decode_rows) {
    d_prefill_ = VramOwned<int32_t>(svc_.vram, static_cast<size_t>(3) * prefill_rows, "mrope_positions");
    prefill_cap_ = d_prefill_ ? prefill_rows : 0;
    d_decode_ = VramOwned<int32_t>(svc_.vram, static_cast<size_t>(decode_rows), "mrope_delta");
    decode_cap_ = d_decode_ ? decode_rows : 0;
}

}  // namespace imp
