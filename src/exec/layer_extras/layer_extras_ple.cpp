// Qwen4Exp PLE (layer 1): host n-gram hash + gather from the mmapped F8 table, then key/value
// projections, the stream gate and the dilated depthwise conv on the device. Math in compute/ple.h.
//
// Scratch: everything between the previous block's hc_write_ and this layer's hc_read_ is free,
// so the projections and gates live in the hc_* buffers (ple_embed_dim == d_model is checked at
// alloc). Only the pinned staging row block is PLE-owned.
//
// Sequence state is per sequence: the 9 conv rows are the SSM slab tail of the sequence's slot
// (SSMState::extra_state; reset, snapshots and spec rollback move them with the slab), the
// n-gram context is the sequence's tokens at pos0-2, pos0-1 (InferenceState::ple_hist_*).

#include "compute/gated_residual.h"
#include "compute/gemm.h"
#include "compute/ple.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "exec/executor_helpers.h"
#include "exec/layer_extras/layer_extras.h"
#include "model/model.h"
#include "model/ngram_table.h"
#include "memory/ssm_state.h"


namespace imp {

namespace {
// Snapshots of the conv rows beside the GDN state. Verify chunk: row 0 (spec_snap_slab) and rows 1 ..
// spec_snap_count - 1 (spec_snap2_off apart, k accepted drafts adopt slab k instead of replaying the
// chunk). Prompt chunk: the rows as of prefill_snap_row (in-pass prefix snapshot). Null when absent.
struct PleSnaps {
    void* snap = nullptr;
    void* snap2 = nullptr;
    int rows = 0;  // host row count of the in-pass snapshot, 0 = d_snap_n
};
PleSnaps ple_snaps(const InferenceState& state, SSMState* ss, bool batched) {
    if (ss == nullptr || batched)
        return {};
    if (state.spec_snap_slab == nullptr)
        return state.prefill_snap_slab == nullptr
                   ? PleSnaps{}
                   : PleSnaps{ss->extra_state_in(state.prefill_snap_slab), nullptr, state.prefill_snap_row};
    void* snap2 = state.spec_snap2_off == 0
                      ? nullptr
                      : ss->extra_state_in(static_cast<char*>(state.spec_snap_slab) + state.spec_snap2_off);
    return {ss->extra_state_in(state.spec_snap_slab), snap2, 0};
}

// PLE projection out = emb x w^T. Verify rows (2..4): the M = 1 GEMM per row, each row with the step's bits.
void ple_proj(const InferenceState& state, const Tensor& emb, const Tensor& w, Tensor& out, int n,
              cudaStream_t stream) {
    if (!state.spec_verify_chunk || n < 2 || n > kSpecVerifyA16MaxRows) {
        gemm(emb, w, out, 1.0f, 0.0f, stream);
        return;
    }
    for (int r = 0; r < n; ++r) {
        Tensor out_r = out.slice(r, r + 1);
        gemm(emb.slice(r, r + 1), w, out_r, 1.0f, 0.0f, stream);
    }
}
}  // namespace

bool LayerExtras::ple_alloc_(int max_tokens) {
    const NGramTable* tab = svc_.model->ngram_table();
    if (tab == nullptr)
        return true;
    const auto& cfg = svc_.model->config();
    const int hc = cfg.hc_count;
    const int d = cfg.d_model;
    if (tab->embed_dim() != d || svc_.compute_dtype != QType::F16) {
        IMP_LOG_ERROR("PLE: embed_dim %d must equal d_model %d and compute dtype must be FP16",
                      tab->embed_dim(), d);
        return false;
    }
    int layer = -1;
    for (int i = 0; i < cfg.n_layers; i++) {
        if (svc_.model->layer(i).ple_key_proj.data != nullptr)
            layer = i;
    }
    const Tensor& conv = svc_.model->layer(layer).ple_conv1d;
    const int channels = hc * d;
    const int kernel = static_cast<int>(conv.numel() / channels);
    const int state_len = (kernel - 1) * tab->ngram_size();
    // Raw E4M3 rows cross PCIe (half the FP16 bytes) and are expanded on the device.
    const size_t raw_bytes = static_cast<size_t>(max_tokens) * d;
    ple_host_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(), raw_bytes);
    if (!ple_host_) {
        IMP_LOG_ERROR("PLE: pinned staging for %d tokens failed", max_tokens);
        return false;
    }
    const size_t emb_bytes = align256(raw_bytes * 2);
    const size_t lut_bytes = align256(256 * sizeof(uint16_t));
    const size_t ctx_bytes = static_cast<size_t>(max_tokens) * tab->context_len() * sizeof(int32_t);
    ple_emb_buf_ = DeviceOwned<void>::allocate(svc_.vram,
                                               emb_bytes + align256(raw_bytes) + lut_bytes + ctx_bytes,
                                               "ple_emb");
    char* pe = static_cast<char*>(ple_emb_buf_.get());
    if (pe == nullptr)
        return false;
    const int64_t emb_shape[2] = {max_tokens, d};
    ple_emb_dev_ = Tensor(pe, QType::F16, 2, emb_shape, true);
    ple_raw_dev_ = reinterpret_cast<uint8_t*>(pe + emb_bytes);
    ple_lut_dev_ = reinterpret_cast<uint16_t*>(pe + emb_bytes + align256(raw_bytes));
    ple_ctx_dev_ = reinterpret_cast<int32_t*>(pe + emb_bytes + align256(raw_bytes) + lut_bytes);
    ple_ctx_rows_ = max_tokens;
    for (int b = 0; b < 256; b++)
        ple_lut_host_[b] = ngram_fp8_to_half(static_cast<uint8_t>(b), tab->scale());
    ple_lut_uploaded_ = false;  // first ple_prepare_host_ copies it on its stream
    IMP_CUDA_CHECK_LOG(ple_h2d_done_.try_create(cudaEventDisableTiming));
    IMP_CUDA_CHECK_LOG(ple_rb_done_.try_create(cudaEventDisableTiming));
    ple_ids_.resize(static_cast<size_t>(max_tokens) * tab->n_heads());
    IMP_LOG_INFO(
        "PLE: layer %d, conv kernel %d dilation %d (state %d rows x %d per SSM slot), "
        "%.1f MiB pinned staging",
        layer, kernel, tab->ngram_size(), state_len, channels,
        static_cast<double>(raw_bytes) / (1024.0 * 1024.0));
    return true;
}

void LayerExtras::ple_free_() {
    ple_host_.reset();
    ple_emb_buf_.reset();
    ple_emb_dev_.data = nullptr;
    ple_raw_dev_ = nullptr;
    ple_lut_dev_ = nullptr;
    ple_ctx_dev_ = nullptr;
    ple_ctx_rows_ = 0;
    ple_device_live_ = false;
    ple_h2d_done_.reset();
    ple_rb_done_.reset();
    ple_rb_pending_n_ = 0;
}

bool LayerExtras::ple_device_poll(cudaStream_t stream) {
    const NGramTable* tab = svc_.model->ngram_table();
    if (ple_device_live_ || tab == nullptr || ple_ctx_dev_ == nullptr || tab->device_table() == nullptr)
        return false;
    if (!ple_lut_uploaded_) {  // the device gather expands through the table without a host stage first
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ple_lut_dev_, ple_lut_host_.data(), sizeof(ple_lut_host_),
                                           cudaMemcpyHostToDevice, stream));
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        ple_lut_uploaded_ = true;
    }
    ple_device_live_ = true;
    IMP_LOG_INFO("PLE: batched decode gathers its n-gram rows on the device (decode pipeline eligible)");
    return true;
}

bool LayerExtras::ple_stage_decode_ctx(const int32_t* ple_ctx, int n_seq, cudaStream_t stream) {
    if (!ple_device_live_ || ple_ctx == nullptr || n_seq <= 0 || n_seq > ple_ctx_rows_)
        return false;
    const size_t bytes = static_cast<size_t>(n_seq) * ple_context_len() * sizeof(int32_t);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ple_ctx_dev_, ple_ctx, bytes, cudaMemcpyHostToDevice, stream));
    return true;
}

void LayerExtras::ple_readback_begin_(const InferenceState& state, int n, cudaStream_t stream) {
    ple_rb_pending_n_ = 0;
    if (svc_.model->ngram_table() == nullptr || state.ple_host_ready || state.ple_device_ctx || n <= 0 ||
        !ple_rb_done_)
        return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
        return;
    const size_t rb_bytes = static_cast<size_t>(n + 1) * sizeof(int32_t);
    if (ple_readback_.bytes() < rb_bytes)
        ple_readback_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(), rb_bytes);
    int32_t* rb = ple_readback_.as<int32_t>();
    if (!rb)
        return;
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(rb, state.token_ids, n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(rb + n, state.positions, sizeof(int), cudaMemcpyDeviceToHost, stream));
    IMP_CUDA_CHECK_LOG(cudaEventRecord(ple_rb_done_, stream));
    ple_rb_pending_n_ = n;
}

const int32_t* LayerExtras::ple_readback_wait_(const InferenceState& state, int n, cudaStream_t stream,
                                               std::vector<int32_t>& fallback) {
    const bool queued = ple_rb_pending_n_ == n;
    ple_rb_pending_n_ = 0;
    if (queued) {  // queued at forward start: only that copy is waited for, layer 0 keeps the GPU busy
        IMP_CUDA_CHECK_LOG(cudaEventSynchronize(ple_rb_done_));
        return ple_readback_.as<int32_t>();
    }
    const size_t rb_bytes = static_cast<size_t>(n + 1) * sizeof(int32_t);
    if (ple_readback_.bytes() < rb_bytes)
        ple_readback_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(), rb_bytes);
    int32_t* rb = ple_readback_.as<int32_t>();
    if (!rb) {
        fallback.resize(static_cast<size_t>(n) + 1);
        rb = fallback.data();
    }
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(rb, state.token_ids, n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(rb + n, state.positions, sizeof(int), cudaMemcpyDeviceToHost, stream));
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    return rb;
}

int LayerExtras::ple_context_len() const {
    const NGramTable* tab = svc_.model->ngram_table();
    return tab ? tab->context_len() : 0;
}

// A ragged prefill is served only with its rows staged before the forward (RaggedPrefill::stage_ple_).
static bool ple_ragged_served(const InferenceState& state, int n) {
    return state.ple_host_ready && state.h_ssm_slots != nullptr && state.h_seq_q_offsets != nullptr &&
           state.h_seq_offsets[state.n_sequences] == n;
}

void LayerExtras::ple_stage_eager_(const InferenceState& state, int n, void* conv_state,
                                   cudaStream_t stream) {
    // Eager path (prefill, or a decode step the engine did not stage): read the ids and
    // the chunk's first position back, take the context from the token history. Pinned
    // landing zone: a D2H into pageable memory is a staged copy (245 us on WSL2).
    const auto& cfg = svc_.model->config();
    const int ctx_len = svc_.model->ngram_table()->context_len();
    std::vector<int32_t> rb_fallback;
    const int32_t* rb = ple_readback_wait_(state, n, stream, rb_fallback);
    const int pos0 = rb[n];
    int32_t ctx[8];
    const bool known = ctx_len <= 8 &&
                       ngram_context_at(state.ple_hist_in, state.ple_hist_in_n, state.ple_hist_out,
                                        state.ple_hist_out_n, pos0, ctx_len, cfg.ple_eos_token_id, ctx);
    // Position == history index (R3): the history must hold ids[0] at pos0 when it reaches it.
    int32_t at_pos0 = 0;
    const bool in_hist = ngram_context_at(state.ple_hist_in, state.ple_hist_in_n, state.ple_hist_out,
                                          state.ple_hist_out_n, pos0 + 1, 1, cfg.ple_eos_token_id, &at_pos0);
    if (!known || (in_hist && at_pos0 != rb[0])) {
        static LogOnce warned_ctx;
        if (warned_ctx.first()) {
            IMP_LOG_ERROR(
                "PLE: token history does not cover position %d (history %d+%d, token %d vs %d); "
                "n-gram context is wrong",
                pos0, state.ple_hist_in_n, state.ple_hist_out_n, in_hist ? at_pos0 : -1, rb[0]);
        }
    }
    if (pos0 == 0)
        IMP_CUDA_CHECK_LOG(cudaMemsetAsync(conv_state, 0, svc_.model->ple_state_bytes(), stream));
    ple_prepare_host_(rb, n, 1, ctx, stream);
}

void LayerExtras::ple_conv_ragged_(const InferenceState& state, const Tensor& gv, const Tensor& gvn,
                                   Tensor& hw, const Tensor& w, int channels, int kernel,
                                   cudaStream_t stream) {
    // One conv per member over its rows and its slot; a member at position 0 starts from zero rows.
    // Its prefix snapshot is the slot copy after the forward (ragged chunks end at snapshot boundaries).
    SSMState* ss = state.ssm_state;
    for (int s = 0; s < state.n_sequences; s++) {
        const int r0 = state.h_seq_offsets[s];
        const int r1 = state.h_seq_offsets[s + 1];
        if (r1 <= r0)
            continue;
        void* st = ss->extra_state(state.h_ssm_slots[s]);
        if (state.h_seq_q_offsets[s] == 0)
            IMP_CUDA_CHECK_LOG(cudaMemsetAsync(st, 0, svc_.model->ple_state_bytes(), stream));
        const Tensor gv_s = gv.slice(r0, r1);
        const Tensor gvn_s = gvn.slice(r0, r1);
        Tensor hw_s = hw.slice(r0, r1);
        ple_conv_add({.gv = &gv_s,
                      .gvn = &gvn_s,
                      .w = &w,
                      .conv_state = st,
                      .n_seq = 1,
                      .hidden = &hw_s,
                      .channels = channels,
                      .kernel = kernel,
                      .dilation = svc_.model->ngram_table()->ngram_size(),
                      .stream = stream});
    }
}

void LayerExtras::ple_run_(const InferenceState& state, int layer, int n, cudaStream_t stream) {
    const NGramTable* tab = svc_.model->ngram_table();
    const auto& cfg = svc_.model->config();
    const auto& L = svc_.model->layer(layer);
    const int hc = cfg.hc_count;
    const int d = cfg.d_model;

    // Batched decode: one row per sequence, conv rows addressed through the slot table.
    const bool batched = !state.is_prefill && state.ssm_n_seq > 1 && state.ssm_seq_slots != nullptr;
    const int n_seq = batched ? state.ssm_n_seq : 1;
    SSMState* ss = state.ssm_state;
    void* conv_state = ss ? ss->extra_state(batched ? 0 : state.ssm_seq_id) : nullptr;
    // A prefill-mode chunk is one sequence even when attention splits its rows (#964).
    const bool ragged = state.ragged_prefill();
    // Device gather: one row per sequence, rows hashed from token_ids and ple_ctx_dev_ inside the forward.
    const bool device = batched && state.ple_device_ctx && ple_device_live_ && n == n_seq;
    const bool served = conv_state != nullptr && !state.ssm_grouped_chunk() &&
                        (ragged    ? ple_ragged_served(state, n)
                         : batched ? (n == n_seq && (state.ple_host_ready || device))
                                   : (state.is_prefill || state.n_sequences == 1));
    if (!served) {
        ple_rb_pending_n_ = 0;
        static LogOnce warned;
        if (warned.first()) {
            IMP_LOG_ERROR(
                "PLE: forward shape not served (rows %d, sequences %d, slots %d, prefill %d, "
                "staged %d, slab tail %d); PLE block skipped, output is wrong",
                n, state.n_sequences, state.ssm_n_seq, (int)state.is_prefill, (int)state.ple_host_ready,
                (int)(conv_state != nullptr));
        }
        return;
    }

    if (device) {
        ple_ngram_gather_device(*tab->device_table(), state.token_ids, ple_ctx_dev_, n, ple_raw_dev_, stream);
        ple_fp8_lut_expand(ple_raw_dev_, ple_lut_dev_, static_cast<uint16_t*>(ple_emb_dev_.data),
                           static_cast<int64_t>(n) * d, stream);
    } else if (!state.ple_host_ready) {
        ple_stage_eager_(state, n, conv_state, stream);
    }

    Tensor emb = svc_.view_tokens(ple_emb_dev_, n);     // [n, d] the gathered n-gram embedding
    Tensor key = svc_.view_tokens(svc_.hc_mixw, n);     // [n, hc*d]: key_proj, then q, then gv (in place)
    Tensor keyn = svc_.view_tokens(svc_.hc_normed, n);  // [n, hc*d]: normed key, then normed gv
    Tensor value = svc_.view_tokens(svc_.hc_mixed, n);  // [n, d]
    Tensor hw = svc_.view_tokens(svc_.hc_hidden, n);
    ple_proj(state, emb, L.ple_key_proj, key, n, stream);  // [n, d] x [hc*d, d]^T
    hc_grouped_rmsnorm(key, L.ple_norm_key, keyn, hc, d, cfg.rms_norm_eps, stream);
    ple_proj(state, emb, L.ple_value_proj, value, n, stream);  // [n, d] x [d, d]^T
    hc_grouped_rmsnorm(hw, L.ple_norm_query, key, hc, d, cfg.rms_norm_eps, stream);
    ple_gate_value(keyn, key, value, hc, d, stream);
    hc_grouped_rmsnorm(key, L.ple_norm_conv, keyn, hc, d, cfg.rms_norm_eps, stream);
    const int channels = hc * d;
    const int kernel = static_cast<int>(L.ple_conv1d.numel() / channels);
    if (ragged) {
        ple_conv_ragged_(state, key, keyn, hw, L.ple_conv1d, channels, kernel, stream);
        return;
    }
    const int64_t slot_stride = batched ? static_cast<int64_t>(ss->slot_stride_bytes() / sizeof(uint16_t))
                                        : 0;
    const PleSnaps snaps = ple_snaps(state, ss, batched);
    ple_conv_add({.gv = &key,
                  .gvn = &keyn,
                  .w = &L.ple_conv1d,
                  .conv_state = conv_state,
                  .slot_stride = slot_stride,
                  .slots = batched ? state.ssm_seq_slots : nullptr,
                  .n_seq = n_seq,
                  .hidden = &hw,
                  .channels = channels,
                  .kernel = kernel,
                  .dilation = tab->ngram_size(),
                  .stream = stream,
                  .snap_state = snaps.snap,
                  .d_snap_n = state.d_snap_n,
                  .d_real_n = batched ? nullptr : state.d_chunk_len,
                  .snap2_state = snaps.snap2,
                  .snap_rows = snaps.rows,
                  .snap_count = state.spec_snap_count});
}

void LayerExtras::ple_prepare_host_(const int32_t* ids, int n, int n_seq, const int32_t* ctx,
                                    cudaStream_t stream, const int* h_offsets) {
    const NGramTable* tab = svc_.model->ngram_table();
    const int d = svc_.model->config().d_model;
    const int ctx_len = tab->context_len();
    const int rows = n / n_seq;
    for (int s = 0; s < n_seq; s++) {
        const int r0 = h_offsets ? h_offsets[s] : s * rows;
        const int nr = h_offsets ? h_offsets[s + 1] - r0 : rows;
        tab->hash(ctx + (static_cast<size_t>(s) * ctx_len), ids + r0, nr,
                  ple_ids_.data() + (static_cast<size_t>(r0) * tab->n_heads()));
    }
    // The previous chunk's H2D must have drained before the staging rows are rewritten.
    IMP_CUDA_CHECK_LOG(cudaEventSynchronize(ple_h2d_done_));
    const size_t raw_bytes = static_cast<size_t>(n) * d;
    tab->gather_raw(ple_ids_.data(), n, ple_host_.as<uint8_t>());
    if (!ple_lut_uploaded_) {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ple_lut_dev_, ple_lut_host_.data(), sizeof(ple_lut_host_),
                                           cudaMemcpyHostToDevice, stream));
        ple_lut_uploaded_ = true;
    }
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(ple_raw_dev_, ple_host_.data(), raw_bytes, cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaEventRecord(ple_h2d_done_, stream));
    ple_fp8_lut_expand(ple_raw_dev_, ple_lut_dev_, static_cast<uint16_t*>(ple_emb_dev_.data),
                       static_cast<int64_t>(raw_bytes), stream);
}

bool LayerExtras::ple_stage_decode_step(const int32_t* ids, int n, int n_seq, const int32_t* ple_ctx,
                                        cudaStream_t stream) {
    if (svc_.model->ngram_table() == nullptr || n <= 0 || n_seq <= 0 || n % n_seq != 0 ||
        ple_ctx == nullptr || n > static_cast<int>(ple_emb_dev_.shape[0]))
        return false;
    ple_prepare_host_(ids, n, n_seq, ple_ctx, stream);
    return true;
}

bool LayerExtras::ple_stage_ragged(const int32_t* ids, const int* h_offsets, int n_seq,
                                   const int32_t* ple_ctx, cudaStream_t stream) {
    if (svc_.model->ngram_table() == nullptr || n_seq <= 0 || h_offsets == nullptr || ple_ctx == nullptr)
        return false;
    const int n = h_offsets[n_seq];
    if (n <= 0 || n > static_cast<int>(ple_emb_dev_.shape[0]))
        return false;
    ple_prepare_host_(ids, n, n_seq, ple_ctx, stream, h_offsets);
    return true;
}

}  // namespace imp
