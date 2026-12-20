#pragma once

#include "compute/moe_group_limit.h"
#include "core/tensor.h"
#include "memory/device_owned.h"
#include <cuda_runtime.h>
#include <utility>
#include <vector>

namespace imp {

class VRAMAllocator;

struct MoeRoutingResult {
    Tensor expert_indices;                 // [n_tokens, top_k] int32
    Tensor expert_weights;                 // [n_tokens, top_k] float
    Tensor sorted_token_ids;               // tokens sorted by expert
    Tensor expert_offsets;                 // [n_experts+1] scan offsets
    int32_t* token_to_expanded = nullptr;  // [n_tokens * top_k] inverse map: flat_idx -> expanded row
};

// The allocating moe_topk_gating's result (MEMORY.md I5): the view as the base, its four buffers as
// owners (plain family). Move-only; a moved-from owner holds no address, a sliced copy is a view.
struct MoeRoutingOwned : MoeRoutingResult {
    DeviceOwned<void> indices_owned;
    DeviceOwned<void> weights_owned;
    DeviceOwned<void> sorted_owned;
    DeviceOwned<void> offsets_owned;

    MoeRoutingOwned() = default;
    MoeRoutingOwned(MoeRoutingOwned&& o) noexcept
        : MoeRoutingResult(std::exchange(static_cast<MoeRoutingResult&>(o), MoeRoutingResult{})),
          indices_owned(std::move(o.indices_owned)),
          weights_owned(std::move(o.weights_owned)),
          sorted_owned(std::move(o.sorted_owned)),
          offsets_owned(std::move(o.offsets_owned)) {}
    MoeRoutingOwned& operator=(MoeRoutingOwned&& o) noexcept {
        if (this != &o) {
            MoeRoutingResult::operator=(std::exchange(static_cast<MoeRoutingResult&>(o), MoeRoutingResult{}));
            indices_owned = std::move(o.indices_owned);
            weights_owned = std::move(o.weights_owned);
            sorted_owned = std::move(o.sorted_owned);
            offsets_owned = std::move(o.offsets_owned);
        }
        return *this;
    }
    ~MoeRoutingOwned() = default;
};

// Pre-allocated buffer pool for MoE routing temporaries.
// Eliminates per-call cudaMalloc during moe_topk_gating.
struct MoeRoutingBuffers {
    void* pool = nullptr;  // view of pool_own_ (null = not allocated)
    size_t pool_size = 0;

    // Pointers into pool
    int32_t* expert_indices = nullptr;     // [max_tokens * top_k]
    float* expert_weights = nullptr;       // [max_tokens * top_k]
    int32_t* sorted_token_ids = nullptr;   // [max_tokens * top_k * 2] (includes flat_idx)
    int32_t* expert_offsets = nullptr;     // [max_experts + 1]
    int32_t* permute_scratch = nullptr;    // [moe_permute_scratch_ints(max_experts)] tile histograms
    int32_t* token_to_expanded = nullptr;  // [max_tokens * top_k] inverse map
    float* gate_logits = nullptr;          // [max_experts] moe_gate_topk_fused: multi-block gate GEMV output

    int max_tokens = 0;
    int max_experts = 0;
    int top_k = 0;

    // false (pool null, ERROR logged) when the allocation fails. va: the allocator the pool comes from
    // and returns to (tag moe_routing); null takes it from the driver.
    [[nodiscard]] bool allocate(int max_tokens, int max_experts, int top_k, VRAMAllocator* va = nullptr);
    VRAMAllocator* va_ = nullptr;
    DeviceOwned<void> pool_own_;  // the allocation `pool` views; releases through va_ or the driver
    void free();
    MoeRoutingBuffers() = default;
    // Owns pool: no copies (a copy double-frees, H-018); a move takes the pool and empties the source.
    MoeRoutingBuffers(const MoeRoutingBuffers&) = delete;
    MoeRoutingBuffers& operator=(const MoeRoutingBuffers&) = delete;
    MoeRoutingBuffers(MoeRoutingBuffers&& o) noexcept { *this = std::move(o); }
    MoeRoutingBuffers& operator=(MoeRoutingBuffers&& o) noexcept;
    ~MoeRoutingBuffers();
};

// Stable token permute (#1546, #2465): flat idx i of expert e lands at expert_offsets[e] + rank of i
// among earlier flat indices of e. Multi-CTA with scratch of moe_permute_scratch_ints(n_experts)
// int32 (0 above 1024 experts); scratch == nullptr runs the single-CTA kernel, same layout.
size_t moe_permute_scratch_ints(int n_experts);
void moe_permute(const int32_t* expert_indices, int n_tokens, int top_k, int n_experts,
                 int32_t* sorted_token_ids, int32_t* sorted_flat_idx, int32_t* expert_offsets,
                 int32_t* token_to_expanded, int32_t* scratch, cudaStream_t stream = nullptr);

// Allocates the four routing buffers into result's owners. grp: group-limited selection
// (moe_group_limit.h) on the (biased) selection scores; a geometry the kernel cannot serve throws.
void moe_topk_gating(const Tensor& gate_logits, int top_k, MoeRoutingOwned& result,
                     cudaStream_t stream = nullptr, bool use_sigmoid = false, bool normalize_weights = true,
                     const void* score_bias = nullptr, MoeGroupLimit grp = {});

// Router softmax / sigmoid + top-k for n_tokens rows of logits: expert_indices / expert_weights
// [n_tokens, top_k]. Up to 256 experts without a group limit run one warp per row (same bits);
// block_form forces the block kernel (tests).
struct TopkGatingLaunch {
    const void* logits;  // [n_tokens, n_experts], FP16 or FP32
    bool logits_f16;
    int n_tokens, n_experts, top_k;
    int32_t* expert_indices;
    float* expert_weights;
    bool use_sigmoid, normalize_weights;
    const void* score_bias;  // FP16 [n_experts] or null
    MoeGroupLimit grp;
};
void topk_gating_launch(const TopkGatingLaunch& a, cudaStream_t stream, bool block_form = false);

// Variant using pre-allocated buffers (no cudaMalloc inside).
// skip_sorting: when true, only runs the top-k gating kernel and skips
// count/scan/scatter (useful for n=1 decode where gather/scatter is skipped).
void moe_topk_gating(const Tensor& gate_logits, int top_k, MoeRoutingBuffers& buffers,
                     MoeRoutingResult& result, cudaStream_t stream = nullptr, bool use_sigmoid = false,
                     bool normalize_weights = true, const void* score_bias = nullptr,
                     bool skip_sorting = false, MoeGroupLimit grp = {});

// Tail of the buffers variant: expert ids / weights already in buffers (moe_router_fused or the
// gating kernel); runs the permute unless skip_sorting and fills result.
void moe_topk_finish(int n_tokens, int n_experts, int top_k, MoeRoutingBuffers& buffers,
                     MoeRoutingResult& result, cudaStream_t stream, bool skip_sorting);

// gpt-oss router bias (#547): linear bias on gate LOGITS added BEFORE softmax/top-k
// (affects selection AND weights). Distinct from DeepSeek-style score_bias (selection only).
// logits_f32[n,ne] FP32 mutated in place; bias[ne] FP16 device.
void moe_add_logit_bias(float* logits_f32, const void* bias_fp16, int n, int ne,
                        cudaStream_t stream = nullptr);

// gpt-oss per-expert output biases (issue #547).
// indexed: row r belongs to expert expert_indices[r] (decode [top_k, dim] layout).
void moe_add_expert_bias_indexed(void* buf_fp16, const void* bias_fp16, const int32_t* expert_indices,
                                 int n_rows, int dim, cudaStream_t stream = nullptr);
// sorted: rows grouped by expert per expert_offsets[ne+1] (prefill expanded layout).
void moe_add_expert_bias_sorted(void* buf_fp16, const void* bias_fp16, const int32_t* expert_offsets,
                                int ne, int n_rows, int dim, cudaStream_t stream = nullptr);

void moe_gather(const Tensor& input, const MoeRoutingResult& routing, Tensor& gathered,
                cudaStream_t stream = nullptr);

void moe_scatter(const Tensor& expert_output, const MoeRoutingResult& routing, Tensor& output,
                 cudaStream_t stream = nullptr);

// Fused token-centric scatter + FP32->FP16 + residual add (prefill); replaces
// moe_scatter + fp32_to_fp16_kernel + elementwise_add via token_to_expanded inverse map
// (avoids atomicAdd contention).
// expert_output[expanded,d_model] FP16; residual[n_tokens,d_model] FP16 or null;
// output[n_tokens,d_model] FP16. expert_bias [ne,d_model] FP16 (gpt-oss down bias, #2466) is added
// per row before weighting; needs expert_indices [n_tokens*top_k].
void moe_scatter_fused_residual(const void* expert_output, const int32_t* token_to_expanded,
                                const float* expert_weights, const void* residual, void* output, int n_tokens,
                                int d_model, int top_k, cudaStream_t stream = nullptr,
                                const void* expert_bias = nullptr, const int32_t* expert_indices = nullptr);

// Fused weighted sum + FP16 output + optional residual add, used by run_moe_ffn.
// expert_outputs: [top_k, d_model] FP16. expert_weights: [top_k] FP32 on device.
// residual: [d_model] FP16 (or nullptr to skip). output: [d_model] FP16.
// n_rows > 1: every tensor gains a leading row dimension, rows are independent (same bits as n_rows 1).
void moe_weighted_sum_residual(const void* expert_outputs, const float* expert_weights, const void* residual,
                               void* output, int d_model, int top_k, cudaStream_t stream = nullptr,
                               int n_rows = 1);

// Fused gate GEMV + softmax/sigmoid + top-k (decode M=1); replaces gemv_gate_fp32 +
// moe_topk_gating(skip_sorting=true). W_gate[n_experts,d_model] FP16, x[d_model] FP16.
// Writes directly to buffers.expert_indices / expert_weights.
void moe_gate_topk_fused(const void* W_gate, const void* x, int n_experts, int d_model, int top_k,
                         MoeRoutingBuffers& buffers, MoeRoutingResult& result, cudaStream_t stream = nullptr,
                         bool use_sigmoid = false, bool normalize_weights = true,
                         const void* score_bias = nullptr);

}  // namespace imp
