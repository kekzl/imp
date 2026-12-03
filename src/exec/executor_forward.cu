#include "core/cuda_raii.h"
#include "core/dispatch_policy.h"
#include "exec/executor_forward_diag.h"
#include "exec/forward_profile.h"
#include "exec/executor.h"
#include "lora/control_vector.h"
#include "vision/deepstack_inject.h"
#include "exec/executor_gemv_helpers.h"
#include "exec/executor_kernels.h"
#include "exec/executor_kernels.cuh"
#include "exec/executor_helpers.h"
#include "exec/executor_debug.h"
#include "exec/gemm_context.h"
#include "exec/lm_head_route.h"
#include <cstdio>
#include <stdexcept>
#include "compute/embedding.h"
#include "compute/gated_residual.h"
#include "compute/layernorm.h"
#include "compute/rope.h"
#include "compute/gemm.h"
#include "compute/gemm_grouped.h"
#include "compute/gemm_moe_fused.h"
#include "compute/gemm_moe_fused_tc.h"
#include "compute/gemm_q6k.h"
#include "compute/nvfp4_sfatom_owned.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "core/process_diag.h"
#include "quant/nvfp4_gemm_tile.h"
#include "compute/activation.h"
#include "compute/attention.h"
#include "compute/attention_cublas.h"
#include "compute/attention_paged.h"
#include "compute/moe_routing.h"
#include "compute/sampling.h"
#include "compute/ssm.h"
#include "compute/gdn.h"
#include "exec/executor_kernels.h"
#include "quant/quant_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_quant.h"
#include "quant/mxfp4_gemm.h"
#include "compute/hadamard.h"
#include "core/cuda_errors.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "exec/sparse_attn_select.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

namespace imp {

// Quant type dispatch helpers. Shared helpers: executor_helpers.h
// (get_kv_layer, vram_alloc, etc.). Layer methods: executor_attention.cu,
// executor_ffn.cu, executor_ssm_gdn.cu.


// Gemma 4: per-layer output scale. Multiplies all elements of `data` by the
// scalar half stored at `scale_ptr` (device memory). Used at end of each layer
// to keep the residual stream bounded.
__global__ __launch_bounds__(256) void scale_fp16_by_fp16ptr_kernel(half* __restrict__ data,
                                                                    const half* __restrict__ scale_ptr,
                                                                    int64_t n) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    int64_t n2 = n / 2;
    if (idx < n2) {
        half2 s2 = __half2half2(*scale_ptr);
        half2* d2 = reinterpret_cast<half2*>(data);
        d2[idx] = __hmul2(d2[idx], s2);
    }
}

__global__ __launch_bounds__(256) void scale_fp32_by_fp16ptr_kernel(float* __restrict__ data,
                                                                    const half* __restrict__ scale_ptr,
                                                                    int64_t n) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx < n) {
        float s = __half2float(*scale_ptr);
        data[idx] *= s;
    }
}

// write_kv_cache: moved to executor_kv_write.cu

// ---------------------------------------------------------------------------
// Forward pass diagnostics (diagnostics.debug_forward config flag; was IMP_DEBUG_FORWARD env)
// ---------------------------------------------------------------------------

// debug_forward_enabled, debug_tensor_stats: shared via executor_debug.h

// Print top-k logits with token IDs
void debug_top_logits(const Tensor& logits, cudaStream_t stream, int topk = 10) {
    if (!debug_forward_enabled())
        return;
    int vocab = static_cast<int>(logits.shape[logits.ndim - 1]);
    int nrows = (logits.ndim >= 2) ? static_cast<int>(logits.shape[0]) : 1;
    // Dump the LAST row (the one that actually gets sampled from for the next token).
    int row = nrows - 1;
    int64_t row_stride = (logits.ndim >= 2 && logits.stride[0] > 0) ? logits.stride[0] : vocab;
    const size_t elem_sz = (logits.qtype == QType::F32) ? sizeof(float) : sizeof(half);
    const char* src = static_cast<const char*>(logits.data) + ((int64_t)row * row_stride * elem_sz);
    std::vector<float> host(vocab);

    if (logits.qtype == QType::F32) {
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(host.data(), src, vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
    } else if (logits.qtype == QType::F16) {
        std::vector<half> tmp(vocab);
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(tmp.data(), src, vocab * sizeof(half), cudaMemcpyDeviceToHost, stream));
        if (!debug_cuda_ok(cudaStreamSynchronize(stream), "debug_top_logits"))
            return;
        for (int i = 0; i < vocab; i++)
            host[i] = __half2float(tmp[i]);
    }
    if (!debug_cuda_ok(cudaStreamSynchronize(stream), "debug_top_logits"))
        return;
    // Also print min/max/L2 over the dumped row for cross-impl comparison.
    float mn = host[0], mx = host[0];
    double ss = 0.0;
    for (int i = 0; i < vocab; i++) {
        mn = std::min(mn, host[i]);
        mx = std::max(mx, host[i]);
        ss += (double)host[i] * host[i];
    }
    IMP_LOG_DEBUG("[DEBUG_FWD] logits row=%d/%d  min=%+.4f max=%+.4f L2=%.4f", row, nrows, mn, mx,
                  std::sqrt(ss));

    // Find top-k by partial sort
    std::vector<std::pair<float, int>> scored(vocab);
    for (int i = 0; i < vocab; i++)
        scored[i] = {host[i], i};
    std::partial_sort(scored.begin(), scored.begin() + std::min(topk, vocab), scored.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
    IMP_LOG_DEBUG("[DEBUG_FWD] Top-%d logits:", topk);
    for (int i = 0; i < std::min(topk, vocab); i++) {
        IMP_LOG_DEBUG("  [%2d] token_id=%6d  logit=%+.6f", i, scored[i].second, scored[i].first);
    }
}

// Defined in vision/vision_encoder.cu; declared at namespace scope (a block-scope extern inside the
// anonymous namespace below would name an undefined internal function).
void launch_replace_vision_embeddings(half* hidden, const int32_t* token_ids, const half* vision_emb,
                                      int vision_token_id, int n_tokens, int d_model, int n_vision_tokens,
                                      int emb_offset, cudaStream_t stream);

namespace {
// forward_logits phases, in call order. File-static: GraphExecutor's member count is pinned. Private
// state comes in by reference; a view of a private buffer comes in as a callable, so view_tokens'
// buffer-stamp touch happens exactly where the inline code made it.

void check_forward_rows(bool initialized, int n, int max_tokens) {
    if (!initialized)
        throw_runtime_error("GraphExecutor::forward_logits called before init() (n_tokens %d)", n);
    if (n <= 0)
        throw_runtime_error("GraphExecutor::forward_logits: n_tokens must be positive, got %d", n);
    if (n > max_tokens) {
        // Throwing here lets BatchingEngine's try/catch cancel the request with
        // HTTP 500 instead of returning an uninitialized logits tensor that later
        // reshapes to a numel mismatch and terminates the worker thread (used to kill the whole imp-server
        // container).
        char msg[128];
        snprintf(msg, sizeof(msg), "GraphExecutor::forward_logits: n_tokens (%d) exceeds max_tokens (%d)", n,
                 max_tokens);
        IMP_LOG_ERROR("%s", msg);
        throw std::invalid_argument(msg);
    }
}

// Decode step counter for debug dump tagging. Shared with GDN path via
// debug_decode_step() so run_gdn can tag its dumps with the same step.
int next_decode_step(int n) {
    int& s_decode_step = debug_decode_step();
    if (n == 1)
        s_decode_step++;
    return (n == 1) ? s_decode_step : 0;
}

int fp8x8_min_rows_for(const DispatchPolicy& dp, int n, bool is_prefill) {
    return 2 -
           static_cast<int>(n == 1 && !is_prefill && dp.gemm.fp8_smallm_m1 && dp.gemm.fp8_smallm_max_m >= 1);
}

// Clears any stale CUDA error before the forward pass. A class that
// cannot be cleared (device fault) throws instead of warning: the
// previous step's tokens are already stale and every launch below would fail the same way
// (AUDIT_ARCH_2026 D-1).
void clear_stale_cuda_error() {
    cudaError_t e_ = cuda_clear_or_throw("forward");
    if (e_ != cudaSuccess)
        IMP_LOG_WARN("Cleared stale error before forward: %s", cudaGetErrorString(e_));
}

// ---- Step 1: Embedding lookup ----
//    For Q8_0/Q6_K embeddings, dequantizes only the needed rows on the fly.
void embed_tokens(const Model& model, const WeightRegistry& registry, const InferenceState& state, int n,
                  Tensor& h, cudaStream_t stream) {
    const auto& cfg = model.config();
    // Native MXFP4 table: unpacked in place, scales in its cache entry (without one the MXFP4 overload
    // throws).
    const MxFP4SfAtomCacheEntry* emb_mx = model.tok_emb_id != kInvalidTensorID
                                              ? registry.handle(model.tok_emb_id).entries.mxfp4_sfatom
                                              : nullptr;
    if (model.tok_emb_.qtype == QType::MXFP4 && emb_mx != nullptr)
        embedding_lookup_mxfp4(emb_mx->data, emb_mx->linear_scales, state.token_ids, n, h, stream);
    else
        embedding_lookup(model.token_embedding(), state.token_ids, n, h, model.tok_emb_.qtype, stream);

    // Gemma: scale embeddings by sqrt(d_model)
    if (cfg.embed_scale > 0.0f && h.qtype == QType::F16) {
        int64_t total = static_cast<int64_t>(n) * cfg.d_model;
        int threads = 256;
        int blocks = static_cast<int>(((total / 2) + threads - 1) / threads);
        scale_fp16_kernel<<<blocks, threads, 0, stream>>>(static_cast<half*>(h.data),
                                                          __float2half(cfg.embed_scale), total);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Replace vision token positions with vision embeddings (multimodal)
    if (state.vision_embeddings && state.vision_token_id >= 0 && state.n_vision_tokens > 0) {
        launch_replace_vision_embeddings(static_cast<half*>(h.data), state.token_ids, state.vision_embeddings,
                                         state.vision_token_id, n, cfg.d_model, state.n_vision_tokens,
                                         state.vision_emb_offset, stream);
    }
}

// Initialize FP32 residual accumulator from FP16 embedding (post-norm models only).
template <class Fp32View>
void init_fp32_residual(bool fp32_accum, const Tensor& h, int n, int d_model, int decode_step,
                        const Fp32View& fp32_view, cudaStream_t stream) {
    if (fp32_accum) {
        int64_t total = static_cast<int64_t>(n) * d_model;
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        fp16_to_fp32_kernel<<<blocks, threads, 0, stream>>>(static_cast<const half*>(h.data),
                                                            static_cast<float*>(fp32_view().data), total);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Dump FP32 accumulator for decode debugging
    if (fp32_accum && n == 1 && debug_forward_enabled()) {
        float tmp[4];
        if (debug_d2h_async(tmp, fp32_view().data, 4 * sizeof(float), stream, "fp32_accum_init"))
            IMP_LOG_DEBUG("[DEBUG_FWD] [step=%d] fp32_accum_init: [%.4f %.4f %.4f %.4f]", decode_step, tmp[0],
                          tmp[1], tmp[2], tmp[3]);
    }
}

// Layers the loop runs: state.exit_layer caps loop_layers when set.
int layer_limit(const InferenceState& state, int loop_layers) {
    return (state.exit_layer > 0) ? std::min(state.exit_layer, loop_layers) : loop_layers;
}

// Layer skipping: skip layers in [skip_start, skip_end)
bool layer_skipped(const InferenceState& state, int i) {
    const int skip_start = state.skip_layer_start;
    const int skip_end = state.skip_layer_end;
    return skip_start >= 0 && skip_end > skip_start && i >= skip_start && i < skip_end;
}

// Gemma 4: per-layer output scale (a scalar weight). llama.cpp's
// gemma4-iswa.cpp:215-218 multiplies the layer output by this BEFORE the
// next layer reads it. Without it, the residual stream grows unbounded.
template <class Fp32View>
void apply_layer_out_scale(const GraphExecutor& ex, const Model& model, int i, int n, const Tensor& h,
                           int decode_step, int& fp32_tail_layer, bool fp32_accum, const Fp32View& fp32_view,
                           cudaStream_t stream) {
    const auto& cfg = model.config();
    const auto& ly = model.layer(i);
    // fp32_tail_fused_ applied the scale to both views already.
    const bool scale_fused = fp32_tail_layer == i;
    fp32_tail_layer = -1;
    if (ly.layer_out_scale.data != nullptr && ly.layer_out_scale.on_device && h.qtype == QType::F16 &&
        !scale_fused) {
        int64_t total = static_cast<int64_t>(n) * cfg.d_model;
        int threads = 256;
        int blocks = static_cast<int>(((total / 2) + threads - 1) / threads);
        scale_fp16_by_fp16ptr_kernel<<<blocks, threads, 0, stream>>>(
            static_cast<half*>(h.data), static_cast<const half*>(ly.layer_out_scale.data), total);
        IMP_CUDA_CHECK_LAUNCH();
        // Also scales the FP32 residual accumulator so the next layer's attention
        // sees the correctly-scaled residual stream; without this the FP32 accum
        // grows unbounded (layer_out_scale compensates residual growth, per llama's gemma4-iswa).
        if (fp32_accum && model.profile().fp32_residual_norms) {
            int blocks_f32 = static_cast<int>((total + threads - 1) / threads);
            scale_fp32_by_fp16ptr_kernel<<<blocks_f32, threads, 0, stream>>>(
                static_cast<float*>(fp32_view().data), static_cast<const half*>(ly.layer_out_scale.data),
                total);
            IMP_CUDA_CHECK_LAUNCH();
        }
        if (debug_forward_enabled())
            forward_diag::debug_layer_out_scale(ex, ly.layer_out_scale, i, n, decode_step, stream);
    }
    if (debug_forward_enabled()) {
        char buf[64];
        snprintf(buf, sizeof(buf), "[step=%d] L%02d_after_out_scale", decode_step, i);
        debug_tensor_stats_all(buf, ex.view_hidden(n), stream);
        {
            char rbuf[64];
            snprintf(rbuf, sizeof(rbuf), "[step=%d] l_out-%d", decode_step, i);
            debug_tensor_rows(rbuf, ex.view_hidden(n), stream);
        }
    }
}

// Control vector (row 114) / SAE (row 116) armed for layer i.
bool cvec_on_layer(const ControlVectorDevice* cvec, int i) { return cvec != nullptr && cvec->layer_mask[i]; }
bool sae_on_layer(const SaeDevice* sae, int i, bool armed) {
    return sae != nullptr && i == sae->layer && armed;
}

// Layer-diff dump: Snapshot C — end-of-layer state (input to next layer).
// Captures the final hidden state after attention, FFN/MoE, residuals,
// layer_out_scale (Gemma-4), and any FP16→FP32 sync.
template <class Fp32View>
void dump_layer_end(const GraphExecutor& ex, int i, int n, int decode_step, bool fp32_accum,
                    const Fp32View& fp32_view, cudaStream_t stream) {
    dump_tensor_npy("C_post_layer", ex.view_hidden(n), stream, i, decode_step);
    // Also dump the FP32 shadow so we can diff FP32-truth vs FP16-view vs llama.cpp.
    if (fp32_accum) {
        dump_tensor_npy("C_fp32_shadow", fp32_view(), stream, i, decode_step);
    }
}

// DeepStack: adds vision taps into the hidden state after the first
// n_deepstack layers, at image-token positions only. Taps came from vision
// blocks 5/11/17 but land at layers 0/1/2 here (a different index space).
// is_prefill gates it (not an optimization): image tokens only exist in
// the prompt, and a captured decode graph would otherwise bake the add
// into every replay. Speculative decoding relies on this too (#1207): the
// verify chunk forwards with is_prefill=false, so it never re-injects; if
// this branch is ever extended to decode, add a vision reject to the spec gate first.
void inject_deepstack(const InferenceState& state, int i, int n, const Tensor& h, int d_model,
                      cudaStream_t stream) {
    if (state.is_prefill && i < state.n_deepstack && state.deepstack_embeddings[i] &&
        state.n_vision_tokens > 0 && state.vision_token_id >= 0 && h.qtype == QType::F16) {
        launch_add_vision_embeddings(static_cast<half*>(h.data), state.token_ids,
                                     state.deepstack_embeddings[i], state.vision_token_id, n, d_model,
                                     state.n_vision_tokens, state.vision_emb_offset, stream);
    }
}

// Final FP32→FP16 conversion for the tokens that need LM head projection.
// run_attention/run_ffn already keep hidden_ in sync with fp32_hidden_,
// but this ensures the final state is clean (no stale data from earlier layers).
template <class Fp32View>
void final_fp32_to_fp16(const GraphExecutor& ex, bool fp32_accum, const Tensor& h, int n, int d_model,
                        const Fp32View& fp32_view, cudaStream_t stream) {
    if (debug_forward_enabled() && fp32_accum) {
        // Compare FP32 accum vs FP16 hidden for last token before final conversion
        Tensor h_view = ex.view_hidden(n);
        Tensor fp32_view_t = fp32_view();
        debug_tensor_stats("pre_final_conv_fp16", h_view, stream);
        debug_tensor_stats("pre_final_conv_fp32", fp32_view_t, stream);
    }
    if (fp32_accum) {
        fp32_to_fp16_rowscale_kernel<<<n, 256, 256 * sizeof(float), stream>>>(
            static_cast<const float*>(fp32_view().data), static_cast<half*>(h.data), n, d_model);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

// Registry handle for LM head — replaces wcache_ probe per call (Task 3.5).
const WeightHandle* lm_head_handle(const Model& model, const WeightRegistry& registry) {
    return (model.out_proj_id != kInvalidTensorID) ? &registry.handle(model.out_proj_id) : nullptr;
}

// L2 streaming hint for the LM head projection (QW3, #604): output_proj is
// huge and touched once per forward, so it pollutes L2 normally; marking
// it evict-on-touch keeps L2 available for KV-cache reuse. num_bytes is
// clamped to cudaDevAttrMaxAccessPolicyWindowSize (128 MiB on 5090): the
// first 128 MiB matters most since mid-decode the vocab row exits L2 before reread anyway.
void stream_lm_head_through_l2(const Model& model, cudaStream_t stream) {
    const Tensor& w = model.output_proj();
    if (w.data && w.nbytes() > 0 && !w.dropped_source)
        set_l2_streaming(stream, w.data, w.nbytes());
}

// Ragged cross-sequence prefill: every sequence needs ITS last row through
// the LM head, not just row n-1. Forward-compacts the K last rows into
// [0,K) of hidden_ (safe: dst row s < any later distinct source row), then
// runs the batched decode-style LM head with n=K. Logits row s belongs to sequence s.
bool compact_ragged_lm_rows(const InferenceState& state, const Tensor& hidden, int d_model, int& n,
                            cudaStream_t stream) {
    const bool ragged_lm = state.ragged_prefill() && !state.all_logits;
    if (ragged_lm) {
        const size_t row_bytes = static_cast<size_t>(d_model) * dtype_size(hidden.qtype);
        char* hbase = static_cast<char*>(hidden.data);
        for (int s = 0; s < state.n_sequences; ++s) {
            const int src = state.h_seq_offsets[s + 1] - 1;
            if (src != s) {
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(hbase + (static_cast<size_t>(s) * row_bytes),
                                                   hbase + (static_cast<size_t>(src) * row_bytes), row_bytes,
                                                   cudaMemcpyDeviceToDevice, stream));
            }
        }
        n = state.n_sequences;
    }
    return ragged_lm;
}

// Prefill without all_logits: only the last row goes through the LM head.
bool lm_head_last_row_only(const InferenceState& state, bool ragged_lm) {
    return state.is_prefill && !state.all_logits && !ragged_lm;
}

// What every LM-head route body reads.
struct LmHeadArgs {
    const DispatchPolicy& dp;
    const Model& model;
    const WeightHandle* lm_h;
    QuantScratch& qs;
    float norm_w_off;
    cudaStream_t stream;
};

// Routes Mxfp4Gemv (Hadamard-rotated MXFP4 GEMV) and Fp8Cache (cuBLASLt on the FP8 cache) on one
// normed row. false = neither route.
template <class NormView>
bool lm_head_cached_row(const LmHeadArgs& a, LmHeadRoute route, const Tensor& h_rows, Tensor& lg,
                        const NormView& norm_view) {
    const auto& cfg = a.model.config();
    const cudaStream_t stream = a.stream;
    if (route == LmHeadRoute::Mxfp4Gemv) {
        Tensor no_last = norm_view(1);
        rmsnorm(h_rows, a.model.output_norm(), no_last, cfg.rms_norm_eps, stream, a.norm_w_off);
        int hbs = a.lm_h->payload.mxfp4.hadamard_bs;
        if (hbs > 0 && hadamard_block_size_valid(hbs))
            hadamard_transform_fp16(static_cast<const half*>(no_last.data), static_cast<half*>(no_last.data),
                                    1, cfg.d_model, hbs, stream);
        MxFP4SfAtomWeight mxfp4_lm_w{};
        mxfp4_lm_w.data = a.lm_h->payload.mxfp4.weight;
        mxfp4_lm_w.scale_factors = a.lm_h->payload.mxfp4.scales;
        mxfp4_lm_w.linear_scales = a.lm_h->payload.mxfp4.linear_scales;
        mxfp4_lm_w.hadamard_bs = a.lm_h->payload.mxfp4.hadamard_bs;
        gemv_mxfp4_kpar_fp32(mxfp4_lm_w, static_cast<const half*>(no_last.data), static_cast<float*>(lg.data),
                             cfg.vocab_size, cfg.d_model, stream);
        return true;
    }
    if (route == LmHeadRoute::Fp8Cache) {
        Tensor no_last = norm_view(1);
        rmsnorm(h_rows, a.model.output_norm(), no_last, cfg.rms_norm_eps, stream, a.norm_w_off);
        const FP8CacheEntry& lm_fp8 = *a.lm_h->entries.fp8;  // route Fp8Cache: lm_facts.fp8_cache
        int64_t wshape[2] = {static_cast<int64_t>(cfg.vocab_size), static_cast<int64_t>(cfg.d_model)};
        Tensor fp8_w(lm_fp8.weight.data, QType::FP8_E4M3, 2, wshape, true);
        gemm_cublaslt(no_last, fp8_w, lg, 1.0f, 0.0f, nullptr, lm_fp8.d_scale, stream);
        return true;
    }
    return false;
}

// NVFP4 GEMV head on one row (route Nvfp4); the final norm folds into the GEMV when it can.
void lm_head_nvfp4_row(GraphExecutor& ex, const LmHeadArgs& a, const NvFP4QuantResult& nvfp4_lm_r,
                       const Tensor& h_row, Tensor& lg, const GemmMode& mode) {
    const auto& cfg = a.model.config();
    Tensor no_last = ex.block_norm_view_(1);
    const NvFP4NormFoldIn lm_fold = ex.norm_fold_or_norm_(true, h_row, a.model.output_norm(), no_last,
                                                          kInvalidTensorID, 1, cfg.rms_norm_eps, mode,
                                                          a.stream);
    debug_tensor_stats("after_final_rmsnorm", no_last, a.stream);
    gemv_nvfp4_kpar_fp32(nvfp4_lm_r, static_cast<const half*>(no_last.data), static_cast<float*>(lg.data),
                         cfg.vocab_size, cfg.d_model, a.stream, lm_fold);
}

// Fused rmsnorm_quantize_q8_1 + dp4a GEMV with FP32 output for one row (Q8_0/Q6_K head).
void lm_head_q8_gemv(const LmHeadArgs& a, const Tensor& h_row, float* lg) {
    const auto& cfg = a.model.config();
    auto* q8 = a.qs.q8_1_buf.data();
    rmsnorm_quantize_q8_1(static_cast<const half*>(h_row.data),
                          static_cast<const half*>(a.model.output_norm().data), q8, a.qs.d8_buf.data(),
                          nullptr, cfg.d_model, cfg.rms_norm_eps, a.stream, a.norm_w_off);
    dispatch_gemv_fp32(a.model.out_proj_.qtype, a.model.output_proj().data, q8, a.qs.d8_buf.data(), lg,
                       cfg.vocab_size, cfg.d_model, a.stream);
}

// Bisect kept as diagnostics.lm_dequant_fp16 (AUDIT_ARCH_2026 A2-9):
// bypasses the fused rmsnorm_quantize_q8_1+dp4a GEMV, dequants output_proj
// to FP16, runs cuBLAS FP16 into FP32 logits. A llama-matching top logit
// here isolates the dp4a path as wrong; the same wrong logit implicates the hidden state or
// output_norm instead.
void lm_head_dequant_fp16(const LmHeadArgs& a, const Tensor& h_last, Tensor no_last, Tensor& lg) {
    const auto& cfg = a.model.config();
    const cudaStream_t stream = a.stream;
    rmsnorm(h_last, a.model.output_norm(), no_last, cfg.rms_norm_eps, stream, a.norm_w_off);
    int N = cfg.vocab_size;
    int K = cfg.d_model;
    void* w_fp16_raw = nullptr;
    size_t fp16_bytes = static_cast<size_t>(N) * K * sizeof(half);
    cuda_alloc_or_throw(device_alloc_all_async(stream, dev_req(w_fp16_raw, fp16_bytes)),
                        "lm_dequant_fp16 LM head");
    DeviceOwned<void> w_fp16_dev;  // I5: released on `stream`
    w_fp16_dev.adopt_async(w_fp16_raw, fp16_bytes, stream);
    dequant_gpu(a.model.output_proj().data, w_fp16_dev.get(), a.model.out_proj_.qtype, N, K, stream);
    int64_t w_shape[2] = {N, K};
    Tensor w_fp16(w_fp16_dev.get(), QType::F16, 2, w_shape, true);
    gemm(no_last, w_fp16, lg, 1.0f, 0.0f, stream);
    w_fp16_dev.reset();  // stream-ordered, behind the GEMM above
    IMP_LOG_DEBUG("[DEBUG_FWD] LM head via dequant->FP16->cuBLAS path");
}

// Prefill last row, route Dp4a.
template <class NormView>
void lm_head_dp4a_last_row(const LmHeadArgs& a, const Tensor& h_last, Tensor& lg, const NormView& norm_view) {
    const auto& cfg = a.model.config();
    const cudaStream_t stream = a.stream;
    if (debug_forward_enabled()) {
        Tensor no_last = norm_view(1);
        debug_tensor_stats("before_final_rmsnorm", h_last, stream);
        debug_tensor_stats("W_output_norm", a.model.output_norm(), stream);
        rmsnorm(h_last, a.model.output_norm(), no_last, cfg.rms_norm_eps, stream, a.norm_w_off);
        debug_tensor_stats("after_final_rmsnorm", no_last, stream);
        debug_tensor_rows("after_final_rmsnorm_row", no_last, stream);
        debug_tensor_rows("h_last_row", h_last, stream);
    }
    if (a.dp.diagnostics.lm_dequant_fp16)
        lm_head_dequant_fp16(a, h_last, norm_view(1), lg);
    else
        lm_head_q8_gemv(a, h_last, static_cast<float*>(lg.data));
}

// Batched-M NVFP4 GEMV LM head for batched decode: reads the ~389 MiB
// LM-head matrix from HBM ONCE and reuses it across all rows, replacing a
// per-sequence M=1 GEMV loop that re-read it once per row (the #2 decode GPU consumer at
// batch>1).
void lm_head_nvfp4_batched(GraphExecutor& ex, const LmHeadArgs& a, const NvFP4QuantResult& nvfp4_lm_r,
                           const Tensor& h_final, Tensor no_final, Tensor& lg, int n,
                           bool lm_head_sfatom_ready) {
    const auto& cfg = a.model.config();
    const cudaStream_t stream = a.stream;
    bool lm_done = false;
    bool normed = false;
    // Small-M path first (n<=32, gemm.nvfp4_lm_head_smallm): the smallm v2
    // kernel streams the LM-head weight once at one stripe and writes FP32
    // logits straight from its accumulators; the final norm fuses the
    // activation quantize. Declines fall through to the tile GEMM / GEMV chain.
    if (a.dp.gemm.nvfp4_lm_head_smallm && n <= 32 && (cfg.d_model % 256) == 0 && (cfg.vocab_size % 64) == 0) {
        const int K = cfg.d_model;
        const size_t xq_need = ((size_t)32 * (K / 2)) + ((size_t)32 * (K / 16));
        ex.gemm_router().ensure_smallm_xq_(xq_need, stream);
        if (ex.gemm_router().smallm_xq_bytes_ >= xq_need) {
            uint8_t* xq_packed = static_cast<uint8_t*>(ex.gemm_router().smallm_xq_.get());
            uint8_t* xq_scales = xq_packed + ((size_t)32 * (K / 2));
            if (!rmsnorm_nvfp4(h_final, a.model.output_norm(), no_final, xq_packed, xq_scales,
                               cfg.rms_norm_eps, stream, a.norm_w_off)) {
                rmsnorm(h_final, a.model.output_norm(), no_final, cfg.rms_norm_eps, stream, a.norm_w_off);
                quantize_fp16_to_nvfp4_into(no_final.data, n, K, xq_packed, xq_scales,
                                            /*tensor_scale=*/1.0f, stream);
            }
            normed = true;
            // The scratch now holds the final-norm rows, not a layer input.
            ex.smallm_xq_tag_.clear();
            NvFP4QuantResult xq;
            xq.packed_data = xq_packed;
            xq.micro_scales = xq_scales;
            xq.tensor_scale = 1.0f;
            xq.N = n;
            xq.K = K;
            lm_done = gemm_nvfp4_smallm_v2_a4_f32(nvfp4_lm_r, xq, static_cast<float*>(lg.data), n,
                                                  cfg.vocab_size, K, stream);
        }
    }
    if (!normed)
        rmsnorm(h_final, a.model.output_norm(), no_final, cfg.rms_norm_eps, stream, a.norm_w_off);
    // Tensor-core path: one NVFP4 tile GEMM (M=n, gemm_nvfp4_tile_f32) reads the
    // LM-head weight ONCE vs ceil(n/4)x for the batched GEMV. FP32 output (samplers read
    // float logits). Falls back to the GEMV if disabled or the kernel declines the shape.
    if (!lm_done && lm_head_sfatom_ready && a.qs.tile_act_data.get() != nullptr &&
        a.qs.tile_act_sf.get() != nullptr) {
        quantize_fp16_to_nvfp4_sfatom(no_final.data, a.qs.tile_act_data.get(), a.qs.tile_act_sf.get(), n,
                                      cfg.d_model, stream);
        lm_done = ex.lm_head_nvfp4_gemm_f32_(n, static_cast<float*>(lg.data), stream);
    }
    if (!lm_done) {
        gemv_nvfp4_kpar_batched_fp32(nvfp4_lm_r, static_cast<const half*>(no_final.data),
                                     static_cast<float*>(lg.data), cfg.vocab_size, cfg.d_model, n, stream);
    }
}

// Decode rows, route Nvfp4: one row on the norm-folded GEMV, n > 1 on the batched head.
template <class NormView>
void lm_head_nvfp4_rows(GraphExecutor& ex, const LmHeadArgs& a, const NvFP4QuantResult& nvfp4_lm_r,
                        const Tensor& h_final, Tensor& lg, int n, const GemmMode& mode,
                        bool lm_head_sfatom_ready, const NormView& norm_view) {
    if (n == 1) {
        lm_head_nvfp4_row(ex, a, nvfp4_lm_r, h_final, lg, mode);
        return;
    }
    lm_head_nvfp4_batched(ex, a, nvfp4_lm_r, h_final, norm_view(n), lg, n, lm_head_sfatom_ready);
}

// Decode rows, route Dp4a: one row fused; n > 1 runs the per-row Q8_1 GEMV LM head (quantized
// weights (Q8_0/Q6_K) cannot go to cuBLAS directly; an FP16-tier copy routes to Handle).
template <class NormView>
void lm_head_dp4a_rows(const LmHeadArgs& a, const Tensor& h_final, Tensor& lg, int n,
                       const NormView& norm_view) {
    const auto& cfg = a.model.config();
    if (n == 1) {
        if (debug_forward_enabled()) {
            Tensor no_final = norm_view(1);
            rmsnorm(h_final, a.model.output_norm(), no_final, cfg.rms_norm_eps, a.stream, a.norm_w_off);
            debug_tensor_stats("after_final_rmsnorm", no_final, a.stream);
        }
        lm_head_q8_gemv(a, h_final, static_cast<float*>(lg.data));
        return;
    }
    for (int row = 0; row < n; ++row) {
        Tensor h_row = h_final.slice(row, row + 1);
        Tensor lg_row = lg.slice(row, row + 1);
        int64_t lg_flat[1] = {static_cast<int64_t>(cfg.vocab_size)};
        Tensor lg_1d = lg_row.reshape(1, lg_flat);
        lm_head_q8_gemv(a, h_row, static_cast<float*>(lg_1d.data));
    }
}

// Prefill last row after the FP8 head declined: cached, Nvfp4 or Dp4a route; false = generic head.
// nvfp4_w: lm_head_nvfp4_(), read only on route Nvfp4.
template <class NormView, class Nvfp4Weight>
bool lm_head_quant_last_row(GraphExecutor& ex, const LmHeadArgs& a, LmHeadRoute route, const Tensor& h_last,
                            Tensor& lg, const GemmMode& mode, const NormView& norm_view,
                            const Nvfp4Weight& nvfp4_w) {
    if (lm_head_cached_row(a, route, h_last, lg, norm_view)) {
    } else if (route == LmHeadRoute::Nvfp4) {
        lm_head_nvfp4_row(ex, a, nvfp4_w(), h_last, lg, mode);
    } else if (route == LmHeadRoute::Dp4a) {
        lm_head_dp4a_last_row(a, h_last, lg, norm_view);
    } else {
        return false;
    }
    return true;
}

// Decode rows after the FP8 head declined: cached, Nvfp4 or Dp4a route; false = generic head.
template <class NormView, class Nvfp4Weight>
bool lm_head_quant_rows(GraphExecutor& ex, const LmHeadArgs& a, LmHeadRoute route, const Tensor& h_final,
                        Tensor& lg, int n, const GemmMode& mode, bool lm_head_sfatom_ready,
                        const NormView& norm_view, const Nvfp4Weight& nvfp4_w) {
    if (lm_head_cached_row(a, route, h_final, lg, norm_view)) {
    } else if (n > 0 && route == LmHeadRoute::Nvfp4) {
        lm_head_nvfp4_rows(ex, a, nvfp4_w(), h_final, lg, n, mode, lm_head_sfatom_ready, norm_view);
    } else if (n > 0 && route == LmHeadRoute::Dp4a) {
        lm_head_dp4a_rows(a, h_final, lg, n, norm_view);
    } else {
        return false;
    }
    return true;
}

// Snapshot after the last layer (debug_forward only).
void debug_after_last_layer(int i, int max_layer, const Tensor& h, cudaStream_t stream) {
    if (i == max_layer - 1) {
        debug_tensor_stats("after_last_layer", h, stream);
    }
}

}  // namespace

// run_attention: moved to executor_attention.cu

// run_ffn: moved to executor_ffn.cu

// run_ssm, run_gdn: moved to executor_ssm_gdn.cu

// ---------------------------------------------------------------------------
// Full forward pass
// ---------------------------------------------------------------------------

void GraphExecutor::build_lm_head_sfatom_(cudaStream_t stream) {
    if (lm_head_sfatom_ready_)
        return;
    // Opt-in (gemm.nvfp4_lm_head_cutlass). Only batched decode (n>1) uses it;
    // single-stream (n==1) keeps the weight-bound M=1 GEMV.
    if (!dispatch_policy().gemm.nvfp4_lm_head_cutlass)
        return;
    // No handle = no head data (Phase 4 registers every non-null tensor).
    if (model_->out_proj_id == kInvalidTensorID)
        return;
    const WeightCacheRefs& lm_e = registry_.handle(model_->out_proj_id).entries;
    if (lm_e.nvfp4 == nullptr)
        return;  // LM head is not in the NVFP4 decode cache (nvfp4_lm_head off / GDN)
    // Phase 3b's prefill cache may already hold the head's SfAtom: borrow it (both freed in
    // free_buffers). Qwen3-14B-NVFP4, gemm.nvfp4_lm_head=on: 46.4 MiB not built twice.
    if (const NvFP4SfAtomCacheEntry* ct = lm_e.nvfp4_sfatom; ct != nullptr && ct->scale_factors != nullptr) {
        NvFP4SfAtomWeight view = *ct;  // NOLINT(cppcoreguidelines-slicing): a sliced entry is a view
        lm_head_sfatom_ = NvFP4SfAtomCacheEntry(std::move(view));
        lm_head_sfatom_ready_ = lm_head_sfatom_.data != nullptr;
        IMP_LOG_INFO("LM head: batched-decode W4A4 GEMM borrows the prefill SfAtom (%zu KiB not duplicated)",
                     lm_head_sfatom_.sf_bytes / 1024);
        return;
    }
    // Borrows the FP4 data from the decode cache; allocates only the SfAtom scales.
    NvFP4SfAtomOwned built;
    convert_nvfp4_to_sfatom(*lm_e.nvfp4, built, stream);
    lm_head_sfatom_ = NvFP4SfAtomCacheEntry(std::move(built));  // owns the SfAtom scales
    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
        IMP_LOG_WARN("LM head: SfAtom conversion failed (%s), GEMV path stays", cudaGetErrorString(err));
        lm_head_sfatom_ = NvFP4SfAtomCacheEntry{};
        return;
    }
    lm_head_sfatom_ready_ = (lm_head_sfatom_.data != nullptr && lm_head_sfatom_.scale_factors != nullptr);
    if (lm_head_sfatom_ready_)
        IMP_LOG_INFO(
            "LM head: NVFP4 tile GEMM enabled for batched decode "
            "(N=%lld K=%lld, +%zu KiB SfAtom scales)",
            static_cast<long long>(lm_head_sfatom_.N), static_cast<long long>(lm_head_sfatom_.K),
            lm_head_sfatom_.sf_bytes / 1024);
}

bool GraphExecutor::lm_head_nvfp4_gemm_f32_(int rows, float* logits, cudaStream_t stream) {
    const auto& cfg = model_->config();
    void* const ws = process_diag_deterministic() ? nullptr : qscratch_.tile_workspace.get();
    return gemm_nvfp4_tile_f32(qscratch_.tile_act_data.get(), qscratch_.tile_act_sf.get(),
                               lm_head_sfatom_.data, lm_head_sfatom_.scale_factors,
                               lm_head_sfatom_.tensor_scale, logits, rows, cfg.vocab_size, cfg.d_model,
                               stream, ws, qscratch_.tile_workspace_size);
}

void GraphExecutor::forward_logits(const InferenceState& state, Tensor& logits_out, cudaStream_t stream) {
    check_forward_rows(initialized_, state.n_tokens, max_tokens_);

    const auto& cfg = model_->config();
    int n = state.n_tokens;

    // Store for use by run_ffn (which doesn't receive the InferenceState).
    cur_n_tokens_ = n;
    norm_fold_begin_(n, stream);
    const int decode_step = next_decode_step(n);
    cur_decode_step_ = decode_step;
    cur_mode_ = GemmMode{.force_fp16 = state.force_fp16_gemm,
                         .spec_verify = state.spec_verify_chunk,
                         .verify_smallm = state.spec_verify_smallm,
                         .decode_rows = gemm_decode_rows(n, state.is_prefill, state.spec_verify_chunk)};
    fp8x8_min_rows_ = fp8x8_min_rows_for(dispatch_policy(), n, state.is_prefill);
    cur_per_row_lm_ = state.per_row_lm_head;
    ffn_graph_rows_ = ffn_graph_begin_(state, n, stream);

    clear_stale_cuda_error();

    forward_diag::ForwardProfile prof;
    prof.begin(dispatch_policy(), cfg.n_layers, stream);

    // All member tensors are [max_tokens_, cols]. view_tokens creates [n, cols]
    // views on the fly without modifying the members.
    forward_diag::debug_dump_inputs(state, n, decode_step);
    Tensor h = view_tokens(hidden_, n);
    embed_tokens(*model_, registry_, state, n, h, stream);

    // Gemma-4 E-variant per-layer inputs: from the embedding after the vision rows (HF projects the
    // merged inputs_embeds).
    pli_inputs_run_(state, n, stream);
    debug_tensor_stats("after_embedding", h, stream);
    debug_tensor_stats_all("after_embedding_all", view_tokens(h, n), stream);
    if (model_->profile().gated_residual) {
        // Qwen4Exp: the residual stream is hc copies of the embedding (hidden.repeat(hc)); hidden_
        // is per-block scratch from here on, hc_hidden_ carries the state across layers.
        Tensor hw = view_tokens(hc_hidden_, n);
        hc_repeat(h, hw, cfg.hc_count, cfg.d_model, stream);
    }

    const bool fp32_accum = fp32_accum_buf_.get() != nullptr;
    auto fp32_view = [&] { return view_tokens(fp32_hidden_, n); };
    init_fp32_residual(fp32_accum, h, n, cfg.d_model, decode_step, fp32_view, stream);
    forward_diag::dump_embedding_bin(dispatch_policy(), h, n, cfg.d_model, decode_step, stream);
    prof.emb_done(stream);

    // ---- Step 2: Transformer/Hybrid layers ----
    const int loop_layers = run_inkling_(state, h, n, stream);  // 0: the Inkling2 branch ran every layer
    const int max_layer = layer_limit(state, loop_layers);
    for (int i = 0; i < max_layer; ++i) {
        if (layer_skipped(state, i))
            continue;
        gemm_.offload_enter_(i, cfg.n_layers, stream);  // --gpu-layers: slot copy, prefetch next layer

        cur_layer_ = i;  // keys activation-calibration entries in gemm_via_handle_
        looped_before_layer_(i, n, stream);  // Looped Qwen3.8 pass hooks, no-op otherwise

        // Layer-diff dump: Snapshot A — pre-attention layer input.
        dump_tensor_npy("A_pre_attn", view_tokens(h, n), stream, i, decode_step);
        if (model_->profile().gated_residual) {
            // Qwen4Exp: hidden_[n] becomes this block's mixed input; the block's own pre-norm is
            // the identity (attn_norm is null) and its residual add lands on top of that input.
            const auto& hly = model_->layer(i);
            if (hly.ple_key_proj.data != nullptr)
                ple_run_(state, i, n, stream);
            hc_read_(hly.hc_attn_norm, hly.hc_attn_down, hly.hc_attn_up, &hly.hc_attn_inject, n, stream);
        }

        parallel_block_step_(0, n, stream);
        // Attention, GDN, or SSM (mutually exclusive per layer).
        // GDN check first: GDN layers have ssm_in (from attn_qkv) but use delta rule.
        if (layer_has_gdn(i)) {
            run_recurrent_mixer_(i, state, stream);
        } else if (layer_has_ssm(i)) {
            run_ssm_layer_(i, state, stream);
        } else if (layer_has_attention(i)) {
            run_attention(i, state, stream);
        }
        // Layer-diff dump: Snapshot B — post-attention residual-added state (input to FFN).
        dump_tensor_npy("B_post_attn", view_tokens(h, n), stream, i, decode_step);
        forward_diag::debug_after_mixer(*this, i, n, decode_step, layer_has_gdn(i), layer_has_ssm(i),
                                        layer_has_attention(i), stream);
        prof.attn_done(i, stream);

        if (model_->profile().gated_residual) {
            const auto& hly = model_->layer(i);
            hc_write_(n, stream);
            hc_read_(hly.hc_mlp_norm, hly.hc_mlp_down, hly.hc_mlp_up, &hly.hc_mlp_inject, n, stream);
        }
        // FFN: MoE, dense, or none (attention-only layers may have no FFN)
        parallel_block_step_(1, n, stream);
        run_ffn_phase_(i, stream);  // graph-replayed on eligible prefills (executor_ffn_graph.cpp)
        parallel_block_step_(2, n, stream);
        if (model_->profile().gated_residual)
            hc_write_(n, stream);
        forward_diag::debug_after_ffn(*this, i, n, decode_step, layer_has_moe(i), layer_has_dense_ffn(i),
                                      cfg.d_model, stream);

        // Gemma-4 E-variant: per-layer input branch after the FFN residual, before layer_out_scale.
        pli_layer_run_(i, n, stream);
        apply_layer_out_scale(*this, *model_, i, n, h, decode_step, fp32_tail_layer_, fp32_accum, fp32_view,
                              stream);

        // Control vector (row 114): after every residual and layer_out_scale, before the snapshot.
        if (cvec_on_layer(cvec_, i))
            steering_.control_vector_add_(i, n, stream);
        // SAE (row 116): features of the residual after its layer, clamps edited in before the lens.
        if (sae_on_layer(steering_.sae(), i, !sae_rows_.empty()))
            steering_.sae_apply_(n, stream);
        // Logit lens (row 115) and the DSpark feature tap: the residual the next layer reads.
        steering_.post_layer_taps_(i, n, stream);

        dump_layer_end(*this, i, n, decode_step, fp32_accum, fp32_view, stream);
        inject_deepstack(state, i, n, h, cfg.d_model, stream);

        debug_after_last_layer(i, max_layer, h, stream);
        prof.ffn_done(i, stream);

        gemm_.offload_leave_(i, stream);  // --gpu-layers: host pointers back, slot free after this layer
    }
    cur_layer_ = -1;  // past the layers: the LM head is not a calibration target

    forward_diag::update_sparse_key_minmax(state, stream);

    join_expert_prefetch_(stream);  // a skipped or exited layer left its prefetch unconsumed
    if (model_->profile().gated_residual) {
        // Qwen4Exp: fold the hc streams back to d_model for the final norm + LM head (mixer has no
        // inject weight; hidden_[n] is the mixed stream afterwards).
        hc_read_(model_->hc_mixer_norm(), model_->hc_mixer_down(), model_->hc_mixer_up(), nullptr, n, stream);
    }
    final_fp32_to_fp16(*this, fp32_accum, h, n, cfg.d_model, fp32_view, stream);

    // Final RMSNorm + LM head: only project tokens that need sampling
    // (prefill: last token only; decode: all tokens, one per sequence). Raw
    // Q6_K/Q8_0 output projection at n=1 uses fused RMSNorm->Q8_1 + dp4a GEMV
    // with FP32 output (reads quantized weights directly, saves bandwidth vs cuBLAS FP16).
    // The route is lm_head_route() (exec/lm_head_route.h), shared with perplexity and logprobs.
    const LmHeadFacts lm_facts = gemm_.lm_head_facts_();

    // GemmContext for LM head GEMM dispatches.
    auto ctx = gemm_.gemm_ctx_(stream, /*verify_small_m_routes=*/false);

    const WeightHandle* lm_h = lm_head_handle(*model_, registry_);
    const StorageTier lm_tier = lm_facts.tier;
    stream_lm_head_through_l2(*model_, stream);
    const bool ragged_lm = compact_ragged_lm_rows(state, hidden_, cfg.d_model, n, stream);

    const LmHeadArgs lm{.dp = dispatch_policy(),
                        .model = *model_,
                        .lm_h = lm_h,
                        .qs = qscratch_,
                        .norm_w_off = norm_w_off_,
                        .stream = stream};
    auto norm_view = [&](int rows) { return view_tokens(norm_out_, rows); };
    auto nvfp4_w = [this] { return gemm_.lm_head_nvfp4_(); };
    if (state.skip_lm_head) {
        logits_out = Tensor{};  // verify: greedy_argmax_all projects every chunk row itself
    } else if (lm_head_last_row_only(state, ragged_lm)) {
        Tensor h_last = view_tokens(hidden_, n).slice(n - 1, n);
        Tensor lg = view_tokens(logits_, 1);

        const LmHeadRoute route = lm_head_route(lm_facts, LmHeadUse::ServeRow);
        if (lm_head_fp8_(h_last, lg, stream)) {
        } else if (lm_head_quant_last_row(*this, lm, route, h_last, lg, ctx.mode, norm_view, nvfp4_w)) {
        } else {
            Tensor no_last = view_tokens(norm_out_, 1);
            debug_tensor_stats("before_final_rmsnorm", h_last, stream);
            debug_tensor_stats("W_output_norm", model_->output_norm(), stream);
            rmsnorm(h_last, model_->output_norm(), no_last, cfg.rms_norm_eps, stream, norm_w_off_);
            debug_tensor_stats("after_final_rmsnorm", no_last, stream);
            gemm_.gemm_via_handle_(model_->out_proj_id, no_last, lg, ctx);
        }
        logits_out = lg;
        debug_top_logits(lg, stream);
    } else {
        Tensor h_final = view_tokens(hidden_, n);
        Tensor lg = view_tokens(logits_, n);

        const LmHeadRoute route = lm_head_route(lm_facts,
                                                n == 1 ? LmHeadUse::ServeRow : LmHeadUse::ServeBatch);
        if (lm_head_fp8_(h_final, lg, stream)) {
        } else if (lm_head_quant_rows(*this, lm, route, h_final, lg, n, ctx.mode, lm_head_sfatom_ready_,
                                      norm_view, nvfp4_w)) {
        } else {
            Tensor no_final = view_tokens(norm_out_, n);
            debug_tensor_stats("before_final_rmsnorm", h_final, stream);
            debug_tensor_stats("W_output_norm", model_->output_norm(), stream);
            rmsnorm(h_final, model_->output_norm(), no_final, cfg.rms_norm_eps, stream, norm_w_off_);
            debug_tensor_stats("after_final_rmsnorm", no_final, stream);

            // For n>1 decode with quantized output weights, use FP8 GEMM or FP16 cache.
            // Raw gemm() can't handle Q8_0/Q6_K weights with cuBLAS.
            if (lm_tier != StorageTier::FP8 || !gemm_.lm_head_fp8_tier_(*lm_h, no_final, lg, stream))
                gemm_.gemm_via_handle_(model_->out_proj_id, no_final, lg, ctx);
        }
        logits_out = lg;
        debug_top_logits(lg, stream);
    }

    finalize_logits_(logits_out, n, stream);
    forward_diag::dump_gdn_state(dispatch_policy(), state, n, stream);
    prof.report(cfg.n_layers, stream);
}

// Post-LM-head logits: Gemma soft-cap, then the diagnostics.dump_final_logits_dir dump (n = input rows).
void GraphExecutor::finalize_logits_(Tensor& logits_out, int n, cudaStream_t stream) {
    const auto& cfg = model_->config();
    // ---- Final logit soft-capping (Gemma-2/3/4, cap=30) ----
    if (cfg.final_logit_softcap > 0.0f && logits_out.data) {
        int64_t n_logits = static_cast<int64_t>(logits_out.shape[0]) * cfg.vocab_size;
        int threads = 256;
        int blocks = static_cast<int>((n_logits + threads - 1) / threads);
        logit_softcap_fp32_kernel<<<blocks, threads, 0, stream>>>(static_cast<float*>(logits_out.data),
                                                                  cfg.final_logit_softcap,
                                                                  1.0f / cfg.final_logit_softcap, n_logits);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Final-logit dump (reference parity): what the sampler sees, post
    // soft-cap, as FP32 .npy, one file per forward pass. The only way to
    // compare imp's logits value-for-value against an independent
    // implementation (top_logprobs settles order, not values; the hidden dump
    // stops before the final norm and LM head). Skipped under CUDA graph
    // capture (the sync + D2H copy are illegal there); the uncaptured prefill pass still lands.
    if (!dispatch_policy().diagnostics.dump_final_logits_dir.empty() && logits_out.data != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess)
            cap = cudaStreamCaptureStatusNone;
        if (cap != cudaStreamCaptureStatusNone) {
            static LogOnce warned;
            if (warned.first()) {
                IMP_LOG_INFO(
                    "[DUMP_LOGITS] skipping passes captured into a CUDA graph; the prefill pass "
                    "is dumped. Set runtime.cuda_graphs=never to capture decode steps too.");
            }
            return;
        }
        const std::string& dir = dispatch_policy().diagnostics.dump_final_logits_dir;
        static int dump_pass = 0;
        const int rows = static_cast<int>(logits_out.shape[0]);
        const int vocab = cfg.vocab_size;
        std::vector<float> host(static_cast<size_t>(rows) * vocab);
        if (!debug_sync_d2h(host.data(), logits_out.data, host.size() * sizeof(float), stream, "DUMP_LOGITS"))
            return;  // pass not written, dump_pass not advanced
        char fname[512];
        // The INPUT token count goes in the filename, not just the output row
        // count: with all_logits off, a prefill and every engine warm-up pass both
        // emit one row, so `rows` alone can't tell them apart; warm-up passes carry dummy input and come
        // first.
        snprintf(fname, sizeof(fname), "%s/imp_logits_pass%03d_in%d_n%d.npy", dir.c_str(), dump_pass, n,
                 rows);
        write_npy_fp32(fname, host.data(), rows, vocab);
        IMP_LOG_INFO("[DUMP_LOGITS] %s (in=%d rows=%d vocab=%d)", fname, n, rows, vocab);
        dump_pass++;
    }
}

}  // namespace imp
