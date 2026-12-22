#include "vision/muse_encoder.h"

#include "compute/attention_fmha_sm120.h"
#include "compute/gemm_lt_ex.h"
#include "compute/gemm_mxfp8_f16_tile.h"
#include "compute/gemm_nvfp4_f16_tile.h"
#include "core/cublas_check.h"
#include "core/logging.h"
#include "memory/engine_arena.h"
#include "vision/internvl_encoder_kernels.h"
#include "vision/muse_encoder_kernels.h"
#include "vision/qwen3vl_encoder.h"
#include "vision/qwen3vl_encoder_kernels.h"

#include <algorithm>
#include <cmath>

namespace imp {

namespace {

// proj / fc2 write their FP16 output divided by this: fc2 of block 49 adds up to 1.9e5 to the residual.
constexpr float kResidualScale = 16.0f;

const half* hp(const Tensor& t) { return static_cast<const half*>(t.data); }

// C[M, N] = A[M, K] W[N, K]^T, FP16 weights (adapter, projection, patch embedding), FP32 accumulation.
void dense(const half* A, const half* W, half* C, int M, int N, int K, cudaStream_t stream) {
    const float one = 1.0f, zero = 0.0f;
    IMP_CUBLAS_CHECK_LOG(lt_gemm_ex({.transa = CUBLAS_OP_T,
                                     .transb = CUBLAS_OP_N,
                                     .m = N,
                                     .n = M,
                                     .k = K,
                                     .alpha = &one,
                                     .A = W,
                                     .a_type = CUDA_R_16F,
                                     .lda = K,
                                     .B = A,
                                     .b_type = CUDA_R_16F,
                                     .ldb = K,
                                     .beta = &zero,
                                     .C = C,
                                     .c_type = CUDA_R_16F,
                                     .ldc = N,
                                     .compute = CUBLAS_COMPUTE_32F,
                                     .stream = stream}));
}

// The bytes one buffer set takes: init() and demand_bytes() walk the same list.
template <class Fn>
void each_buffer(const VisionConfig& c, int64_t n, const Fn& fn) {
    const int64_t H = c.hidden_size;
    const int64_t padded = n * c.num_heads * Qwen3VLEncoder::attn_width(c.head_dim);
    fn("hidden", n * H, sizeof(float));
    fn("normed", n * H, sizeof(half));
    fn("proj", n * H, sizeof(half));
    fn("qkv", 3 * n * H, sizeof(half));
    fn("q", padded, sizeof(half));
    fn("k", padded, sizeof(half));
    fn("v", padded, sizeof(half));
    fn("attn", padded, sizeof(half));
    fn("ffn", std::max(n * c.intermediate_size, n / 4 * 2 * c.adapter_hidden_size), sizeof(half));
    fn("src", n, sizeof(int32_t));
    fn("row", n, sizeof(int32_t));
    fn("col", n, sizeof(int32_t));
    fn("merge_src", n, sizeof(int32_t));
    fn("taps", n * kMusePosTaps, sizeof(int32_t));
    fn("weights", n * kMusePosTaps, sizeof(float));
}

template <class T>
void upload(StableSpan<T>& dst, const std::vector<T>& src, cudaStream_t stream) {
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

}  // namespace

size_t MuseVisionEncoder::demand_bytes(const VisionConfig& c, int max_patches) {
    size_t total = 0;
    each_buffer(c, max_patches,
                [&](const char*, int64_t elems, size_t size) { total += static_cast<size_t>(elems) * size; });
    return total;
}

bool MuseVisionEncoder::init(const VisionModel& model, int max_patches) {
    const VisionConfig& c = model.config;
    if (!c.is_muse || max_patches <= 0 || max_patches % 4 != 0 ||
        Qwen3VLEncoder::attn_width(c.head_dim) == 0) {
        IMP_LOG_ERROR(
            "Muse vision encoder: needs a parsed config, a patch budget divisible by 4 (%d) and a head "
            "width FA2 has (%d)",
            max_patches, c.head_dim);
        return false;
    }
    std::vector<StableSpan<std::byte>> slabs;
    taken_bytes_ = 0;
    bool ok = true;
    each_buffer(c, max_patches, [&](const char* tag, int64_t elems, size_t size) {
        if (!ok)
            return;
        const size_t bytes = static_cast<size_t>(elems) * size;
        StableSpan<std::byte> slab = engine_arena().take_bytes(bytes);
        ok = !slab.empty();
        slabs.push_back(slab);
        if (!ok)
            IMP_LOG_ERROR("Muse vision encoder: engine arena exhausted for %s (%zu bytes)", tag, bytes);
        taken_bytes_ += bytes;
    });
    if (!ok)
        return false;
    size_t i = 0;  // each_buffer order
    d_hidden_ = slabs[i++].as<float>();
    for (StableSpan<half>* s : {&d_normed_, &d_proj_, &d_qkv_, &d_q_, &d_k_, &d_v_, &d_attn_, &d_ffn_})
        *s = slabs[i++].as<half>();
    for (StableSpan<int32_t>* s : {&d_src_, &d_row_, &d_col_, &d_merge_src_, &d_taps_})
        *s = slabs[i++].as<int32_t>();
    d_weights_ = slabs[i].as<float>();
    model_ = &model;
    max_patches_ = max_patches;
    return true;
}

bool MuseVisionEncoder::attention(bool windowed, const MuseVisionGrid& grid, cudaStream_t stream) {
    const VisionConfig& c = model_->config;
    const int width = Qwen3VLEncoder::attn_width(c.head_dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    const auto run = [&](const MuseVisionGrid::Run& w) {
        const int64_t shape[4] = {w.count, w.len, c.num_heads, width};
        const int64_t at = static_cast<int64_t>(w.start) * c.num_heads * width;
        const Tensor q(d_q_.data() + at, QType::F16, 4, shape, true);
        const Tensor k(d_k_.data() + at, QType::F16, 4, shape, true);
        const Tensor v(d_v_.data() + at, QType::F16, 4, shape, true);
        Tensor o(d_attn_.data() + at, QType::F16, 4, shape, true);
        const bool ok = fmha_sm120_fa2_prefill(q, k, v, o, scale, /*causal=*/false, /*sliding_window=*/0,
                                               /*softcap=*/0.0f, stream, /*q_offset=*/0, /*d_kv_len=*/nullptr,
                                               /*sinks=*/nullptr, /*f32_acc=*/true);
        if (!ok)
            IMP_LOG_ERROR("Muse vision encoder: FA2 declined %d x %d tokens", w.count, w.len);
        return ok;
    };
    return windowed ? std::ranges::all_of(grid.windows, run) : run({0, 1, grid.tokens});
}

bool MuseVisionEncoder::block(int l, const MuseVisionGrid& grid, cudaStream_t stream) {
    const VisionConfig& c = model_->config;
    const VisionLayerWeights& L = model_->layers[static_cast<size_t>(l)];
    const int n = grid.tokens, H = c.hidden_size, I = c.intermediate_size;
    const int width = Qwen3VLEncoder::attn_width(c.head_dim);
    const int64_t plane = static_cast<int64_t>(n) * H;
    const auto mxfp8 = [&](MuseLinear k, const Tensor& w, const half* in, half* out, int N, int K,
                           float alpha, float beta) {
        return gemm_mxfp8_f16_tile(in, w.data, L.quant_scale[k].data, L.mx_max_exp[k], out, n, N, K, alpha,
                                   beta, /*acc_fp16=*/false, stream);
    };

    launch_muse_layernorm(d_hidden_.data(), hp(L.ln1_w), hp(L.ln1_b), d_normed_.data(), n, H,
                          c.layer_norm_eps, stream);
    // The bias goes in as beta * D, so q/k/v round to FP16 once.
    launch_internvl_fill_rows(d_qkv_.data(), hp(L.bq), n, H, stream);
    launch_internvl_fill_rows(d_qkv_.data() + plane, hp(L.bk), n, H, stream);
    launch_internvl_fill_rows(d_qkv_.data() + (2 * plane), hp(L.bv), n, H, stream);
    bool ok = mxfp8(kMuseQ, L.wq, d_normed_.data(), d_qkv_.data(), H, H, 1.0f, 1.0f) &&
              mxfp8(kMuseK, L.wk, d_normed_.data(), d_qkv_.data() + plane, H, H, 1.0f, 1.0f) &&
              mxfp8(kMuseV, L.wv, d_normed_.data(), d_qkv_.data() + (2 * plane), H, H, 1.0f, 1.0f);
    // The kernel's first axis is its "row" argument: Muse rotates by the column first.
    launch_qwen3vl_split_qkv_rope(d_qkv_.data(), d_col_.data(), d_row_.data(), d_q_.data(), d_k_.data(),
                                  d_v_.data(), n, c.num_heads, c.head_dim, width, c.rope_theta, stream,
                                  QkvLayout{.token_stride = H, .part_stride = plane});
    ok = ok && attention(c.window_layers[static_cast<size_t>(l)] != 0, grid, stream);
    launch_qwen3vl_unpad_heads(d_attn_.data(), d_normed_.data(), n, c.num_heads, c.head_dim, width, stream);
    ok = ok && mxfp8(kMuseO, L.wo, d_normed_.data(), d_proj_.data(), H, H, 1.0f / kResidualScale, 0.0f);
    launch_muse_residual(d_hidden_.data(), d_proj_.data(), hp(L.bo), kResidualScale, n, H, stream);

    launch_muse_layernorm(d_hidden_.data(), hp(L.ln2_w), hp(L.ln2_b), d_normed_.data(), n, H,
                          c.layer_norm_eps, stream);
    launch_internvl_fill_rows(d_ffn_.data(), hp(L.ffn_up_b), n, I, stream);
    ok = ok && gemm_nvfp4_f16_tile(d_normed_.data(), L.ffn_up_w.data, L.quant_scale[kMuseFc1].data,
                                   d_ffn_.data(), n, I, H, L.ffn_up_w.tensor_scale * 256.0f, 1.0f,
                                   /*acc_fp16=*/false, stream);
    launch_qwen3vl_gelu_erf(d_ffn_.data(), static_cast<int64_t>(n) * I, stream);
    ok = ok &&
         mxfp8(kMuseFc2, L.ffn_down_w, d_ffn_.data(), d_proj_.data(), H, I, 1.0f / kResidualScale, 0.0f);
    launch_muse_residual(d_hidden_.data(), d_proj_.data(), hp(L.ffn_down_b), kResidualScale, n, H, stream);
    if (!ok)
        IMP_LOG_ERROR("Muse vision encoder: block %d refused by a kernel (%d patches)", l, n);
    return ok;
}

bool MuseVisionEncoder::encode(const half* d_patches, const MuseVisionGrid& grid, half* d_out,
                               cudaStream_t stream) {
    if (!model_ || grid.tokens <= 0 || grid.tokens > max_patches_) {
        IMP_LOG_ERROR("Muse vision encoder: %d patches, budget %d", grid.tokens, max_patches_);
        return false;
    }
    const VisionModel& M = *model_;
    const VisionConfig& c = M.config;
    const int n = grid.tokens, m = n / 4, H = c.hidden_size, A = c.adapter_hidden_size;
    upload(d_src_, grid.src, stream);
    upload(d_row_, grid.row, stream);
    upload(d_col_, grid.col, stream);
    upload(d_merge_src_, grid.merge_src, stream);
    upload(d_taps_, grid.pos_taps, stream);
    upload(d_weights_, grid.pos_weights, stream);

    dense(d_patches, hp(M.patch_embd_w), d_normed_.data(), n, H, static_cast<int>(M.patch_embd_w.shape[1]),
          stream);
    launch_muse_embed(d_normed_.data(), d_src_.data(), hp(M.position_embd), d_taps_.data(), d_weights_.data(),
                      d_hidden_.data(), n, H, kMusePosTaps, stream);
    launch_muse_layernorm(d_hidden_.data(), hp(M.pre_norm_w), hp(M.pre_norm_b), d_hidden_.data(), n, H,
                          c.layer_norm_eps, stream);
    for (int l = 0; l < c.num_layers; ++l)
        if (!block(l, grid, stream))
            return false;
    launch_muse_layernorm(d_hidden_.data(), hp(M.post_norm_w), hp(M.post_norm_b), d_normed_.data(), n, H,
                          c.layer_norm_eps, stream);

    launch_muse_pixel_shuffle(d_normed_.data(), d_merge_src_.data(), d_proj_.data(), m, H, stream);
    half* fc1 = d_ffn_.data();
    half* fc2 = fc1 + (static_cast<int64_t>(m) * A);
    dense(d_proj_.data(), hp(M.merger.fc1_w), fc1, m, A, 4 * H, stream);
    launch_qwen3vl_gelu_erf(fc1, static_cast<int64_t>(m) * A, stream);
    dense(fc1, hp(M.merger.fc2_w), fc2, m, A, A, stream);
    launch_qwen3vl_gelu_erf(fc2, static_cast<int64_t>(m) * A, stream);
    dense(fc2, hp(M.mm_proj_w), d_out, m, c.out_hidden_size, A, stream);
    launch_muse_rmsnorm(d_out, m, c.out_hidden_size, c.projector_norm_eps, stream);
    return true;
}

}  // namespace imp
