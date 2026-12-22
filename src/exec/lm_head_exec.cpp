// LM-head execution for forward_logits, moved out of executor_forward.cu (host-only, 0 kernel launches).
// norm_view(rows) and nvfp4_w() were lambdas there: a.svc.view_tokens(a.norm_out, rows) and
// ex.gemm_router().lm_head_nvfp4_() are the same calls at the same points.
#include "exec/lm_head_exec.h"

#include "compute/gemm.h"
#include "compute/hadamard.h"
#include "compute/layernorm.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "core/cuda_errors.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"
#include "core/tensor.h"
#include "core/weight_handle.h"
#include "exec/exec_services.h"
#include "exec/executor.h"
#include "exec/executor_debug.h"
#include "exec/executor_gemv_helpers.h"
#include "exec/executor_helpers.h"
#include "exec/executor_sampling_internal.h"
#include "exec/gemm/gemm_router.h"
#include "exec/gemm/norm_fold.h"
#include "exec/gemm_mode.h"
#include "exec/inference_state.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "memory/device_alloc_all.h"
#include "memory/device_owned.h"
#include "model/model.h"
#include "quant/dequant_gpu.h"
#include "quant/mxfp4_gemm.h"
#include "quant/mxfp4_sfatom_weight.h"
#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace imp::lm_head_exec {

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
    const bool ragged_lm = state.ragged_prefill();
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

// A non-ragged prefill: only the last row goes through the LM head.
bool lm_head_last_row_only(const InferenceState& state, bool ragged_lm) {
    return state.is_prefill && !ragged_lm;
}

std::function<void(float*)> argmax_bans(const InferenceState& state, int vocab, cudaStream_t stream) {
    if (!state.lm_head_argmax_only)
        return {};
    return [&state, vocab, stream](float* lp) {
        if (state.d_banned_tokens && state.n_d_banned_tokens > 0)
            launch_ban_logits(lp, state.d_banned_tokens, state.n_d_banned_tokens, vocab, stream);
        if (state.d_stop_mask_tokens && state.n_d_stop_mask_tokens > 0 && state.d_stop_mask_active)
            launch_ban_logits_if(lp, state.d_stop_mask_tokens, state.n_d_stop_mask_tokens, vocab,
                                 state.d_stop_mask_active, stream);
    };
}

namespace {

// [rows, d_model] view of norm_out_ (was forward_logits' norm_view lambda).
Tensor norm_view(const LmHeadArgs& a, int rows) { return a.svc.view_tokens(a.norm_out, rows); }

// Routes Mxfp4Gemv (Hadamard-rotated MXFP4 GEMV) and Fp8Cache (cuBLASLt on the FP8 cache) on one
// normed row. false = neither route.
bool lm_head_cached_row(const LmHeadArgs& a, LmHeadRoute route, const Tensor& h_rows, Tensor& lg) {
    const auto& cfg = a.model.config();
    const cudaStream_t stream = a.stream;
    if (route == LmHeadRoute::Mxfp4Gemv) {
        Tensor no_last = norm_view(a, 1);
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
        Tensor no_last = norm_view(a, 1);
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
    Tensor no_last = a.svc.block_norm_view(1);
    const NvFP4NormFoldIn lm_fold = ex.norm_fold().norm_fold_or_norm_(true, h_row, a.model.output_norm(),
                                                                      no_last, kInvalidTensorID, 1,
                                                                      cfg.rms_norm_eps, mode, a.stream);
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
void lm_head_dp4a_last_row(const LmHeadArgs& a, const Tensor& h_last, Tensor& lg) {
    const auto& cfg = a.model.config();
    const cudaStream_t stream = a.stream;
    if (debug_forward_enabled()) {
        Tensor no_last = norm_view(a, 1);
        debug_tensor_stats("before_final_rmsnorm", h_last, stream);
        debug_tensor_stats("W_output_norm", a.model.output_norm(), stream);
        rmsnorm(h_last, a.model.output_norm(), no_last, cfg.rms_norm_eps, stream, a.norm_w_off);
        debug_tensor_stats("after_final_rmsnorm", no_last, stream);
        debug_tensor_rows("after_final_rmsnorm_row", no_last, stream);
        debug_tensor_rows("h_last_row", h_last, stream);
    }
    if (a.dp.diagnostics.lm_dequant_fp16)
        lm_head_dequant_fp16(a, h_last, norm_view(a, 1), lg);
    else
        lm_head_q8_gemv(a, h_last, static_cast<float*>(lg.data));
}

constexpr int kLmHeadGemvRows = 4;  // gemv_nvfp4_kpar_batched_fp32: rows one weight pass serves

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
    // LM-head weight ONCE vs ceil(n/4)x for the batched GEMV; up to 4 rows the GEMV reads it once too. FP32
    // output (samplers read float logits). Falls back to the GEMV if disabled or the kernel declines the
    // shape.
    if (!lm_done && n > kLmHeadGemvRows && lm_head_sfatom_ready && a.qs.tile_act_data.get() != nullptr &&
        a.qs.tile_act_sf.get() != nullptr) {
        quantize_fp16_to_nvfp4_sfatom(no_final.data, a.qs.tile_act_data.get(), a.qs.tile_act_sf.get(), n,
                                      cfg.d_model, stream);
        lm_done = ex.gemm_router().lm_head_nvfp4_gemm_f32_(n, static_cast<float*>(lg.data), stream);
    }
    if (!lm_done) {
        gemv_nvfp4_kpar_batched_fp32(nvfp4_lm_r, static_cast<const half*>(no_final.data),
                                     static_cast<float*>(lg.data), cfg.vocab_size, cfg.d_model, n, stream);
    }
}

// Decode rows, route Nvfp4: one row on the norm-folded GEMV, n > 1 on the batched head.
void lm_head_nvfp4_rows(GraphExecutor& ex, const LmHeadArgs& a, const NvFP4QuantResult& nvfp4_lm_r,
                        const Tensor& h_final, Tensor& lg, int n, const GemmMode& mode,
                        bool lm_head_sfatom_ready) {
    if (n == 1) {
        lm_head_nvfp4_row(ex, a, nvfp4_lm_r, h_final, lg, mode);
        return;
    }
    lm_head_nvfp4_batched(ex, a, nvfp4_lm_r, h_final, norm_view(a, n), lg, n, lm_head_sfatom_ready);
}

// Decode rows, route Dp4a: one row fused; n > 1 runs the per-row Q8_1 GEMV LM head (quantized
// weights (Q8_0/Q6_K) cannot go to cuBLAS directly; an FP16-tier copy routes to Handle).
void lm_head_dp4a_rows(const LmHeadArgs& a, const Tensor& h_final, Tensor& lg, int n) {
    const auto& cfg = a.model.config();
    if (n == 1) {
        if (debug_forward_enabled()) {
            Tensor no_final = norm_view(a, 1);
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

}  // namespace

bool lm_head_quant_last_row(GraphExecutor& ex, const LmHeadArgs& a, LmHeadRoute route, const Tensor& h_last,
                            Tensor& lg, const GemmMode& mode) {
    if (lm_head_cached_row(a, route, h_last, lg)) {
    } else if (route == LmHeadRoute::Nvfp4) {
        lm_head_nvfp4_row(ex, a, ex.gemm_router().lm_head_nvfp4_(), h_last, lg, mode);
    } else if (route == LmHeadRoute::Dp4a) {
        lm_head_dp4a_last_row(a, h_last, lg);
    } else {
        return false;
    }
    return true;
}

bool lm_head_quant_rows(GraphExecutor& ex, const LmHeadArgs& a, LmHeadRoute route, const Tensor& h_final,
                        Tensor& lg, int n, const GemmMode& mode, bool lm_head_sfatom_ready) {
    if (lm_head_cached_row(a, route, h_final, lg)) {
    } else if (n > 0 && route == LmHeadRoute::Nvfp4) {
        lm_head_nvfp4_rows(ex, a, ex.gemm_router().lm_head_nvfp4_(), h_final, lg, n, mode,
                           lm_head_sfatom_ready);
    } else if (n > 0 && route == LmHeadRoute::Dp4a) {
        lm_head_dp4a_rows(a, h_final, lg, n);
    } else {
        return false;
    }
    return true;
}

}  // namespace imp::lm_head_exec
