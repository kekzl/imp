#include "compute/moe_routing.h"
#include "compute/moe_group_limit.h"
#include "compute/moe_routing_internal.cuh"
#include "compute/moe_topk_block.cuh"
#include "compute/warp_reduce.cuh"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"
#include "memory/device_alloc_all.h"
#include "memory/vram_allocator.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace imp {

// One warp per expert: gate logits of one decode row, FP32 to global.
__global__ void gate_logits_warp_kernel(const half* __restrict__ W_gate, const half* __restrict__ x,
                                        int n_experts, int d_model, float* __restrict__ logits) {
    const int e = (blockIdx.x * (blockDim.x / WARP_SIZE)) + (threadIdx.x / WARP_SIZE);
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (e >= n_experts)
        return;
    const int K2 = d_model / 2;
    const half2* x2 = reinterpret_cast<const half2*>(x);
    const half2* W2 = reinterpret_cast<const half2*>(W_gate + (static_cast<size_t>(e) * d_model));
    float sum = 0.0f;
    for (int i = lane_id; i < K2; i += WARP_SIZE) {
        half2 w = W2[i];
        half2 v = x2[i];
        sum += __half2float(w.x) * __half2float(v.x);
        sum += __half2float(w.y) * __half2float(v.y);
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    if (lane_id == 0)
        logits[e] = sum;
}

// ============================================================================
// Helper to set up a Tensor descriptor
// ============================================================================

static Tensor make_tensor_1d(void* data, QType dtype, int64_t size, bool on_device) {
    Tensor t;
    t.data = data;
    t.qtype = dtype;
    t.ndim = 1;
    t.shape[0] = size;
    t.shape[1] = 0;
    t.shape[2] = 0;
    t.shape[3] = 0;
    t.stride[0] = 1;
    t.stride[1] = 0;
    t.stride[2] = 0;
    t.stride[3] = 0;
    t.on_device = on_device;
    return t;
}

static Tensor make_tensor_2d(void* data, QType dtype, int64_t d0, int64_t d1, bool on_device) {
    Tensor t;
    t.data = data;
    t.qtype = dtype;
    t.ndim = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.shape[2] = 0;
    t.shape[3] = 0;
    t.stride[0] = d1;
    t.stride[1] = 1;
    t.stride[2] = 0;
    t.stride[3] = 0;
    t.on_device = on_device;
    return t;
}

// ============================================================================
// Public API: moe_topk_gating
// ============================================================================

// A group geometry the kernel cannot serve fails loud instead of routing ungrouped.
static void check_group_limit(int n_experts, MoeGroupLimit grp) {
    if (!grp.active())
        return;
    if (grp.n_group > kMoeMaxGroups || n_experts % grp.n_group != 0 || n_experts / grp.n_group < 2)
        throw std::runtime_error("moe_topk_gating: n_group " + std::to_string(grp.n_group) +
                                 " does not split " + std::to_string(n_experts) +
                                 " experts into groups of >= 2");
}

void moe_topk_gating(const Tensor& gate_logits, int top_k, MoeRoutingOwned& result, cudaStream_t stream,
                     bool use_sigmoid, bool normalize_weights, const void* score_bias, MoeGroupLimit grp) {
    const int n_tokens = static_cast<int>(gate_logits.shape[0]);
    const int n_experts = static_cast<int>(gate_logits.shape[1]);
    check_group_limit(n_experts, grp);
    const float* d_logits = static_cast<const float*>(gate_logits.data);
    const int total_assignments = n_tokens * top_k;

    // ---- Allocate result tensors ----

    auto check_alloc = [](cudaError_t err, const char* name) -> bool {
        if (err != cudaSuccess) {
            IMP_LOG_ERROR("moe_topk_gating: cudaMalloc failed for %s: %s", name, cudaGetErrorString(err));
            return false;
        }
        return true;
    };

    // expert_indices and expert_weights [n_tokens, top_k]; sorted_token_ids [total_assignments] with a
    // parallel sorted_flat_idx array behind it; expert_offsets [n_experts + 1], then the permute's tile
    // histograms (freed with it). All four or none.
    int32_t* d_expert_indices = nullptr;
    float* d_expert_weights = nullptr;
    int32_t* d_sorted_token_ids = nullptr;
    int32_t* d_expert_offsets = nullptr;
    const size_t offsets_ints = static_cast<size_t>(n_experts) + 1 + moe_permute_scratch_ints(n_experts);
    if (!check_alloc(device_alloc_all(
                         dev_req(d_expert_indices, static_cast<size_t>(total_assignments) * sizeof(int32_t)),
                         dev_req(d_expert_weights, static_cast<size_t>(total_assignments) * sizeof(float)),
                         dev_req(d_sorted_token_ids,
                                 static_cast<size_t>(total_assignments) * 2 * sizeof(int32_t)),
                         dev_req(d_expert_offsets, offsets_ints * sizeof(int32_t))),
                     "routing result"))
        return;
    result.indices_owned.adopt(d_expert_indices, static_cast<size_t>(total_assignments) * sizeof(int32_t),
                               nullptr);
    result.weights_owned.adopt(d_expert_weights, static_cast<size_t>(total_assignments) * sizeof(float),
                               nullptr);
    result.sorted_owned.adopt(d_sorted_token_ids,
                              static_cast<size_t>(total_assignments) * 2 * sizeof(int32_t), nullptr);
    result.offsets_owned.adopt(d_expert_offsets, offsets_ints * sizeof(int32_t), nullptr);
    int32_t* d_sorted_flat_idx = d_sorted_token_ids + total_assignments;

    // ---- Kernel 1: Softmax + top-k selection per token ----
    topk_gating_launch({d_logits, false, n_tokens, n_experts, top_k, d_expert_indices, d_expert_weights,
                        use_sigmoid, normalize_weights, score_bias, grp},
                       stream);

    // ---- Stable count + scan + scatter ----
    int32_t* d_permute_scratch = moe_permute_scratch_ints(n_experts) ? d_expert_offsets + n_experts + 1
                                                                     : nullptr;
    moe_permute(d_expert_indices, n_tokens, top_k, n_experts, d_sorted_token_ids, d_sorted_flat_idx,
                d_expert_offsets, nullptr, d_permute_scratch, stream);

    // ---- Fill result struct ----
    result.expert_indices = make_tensor_2d(d_expert_indices, QType::INT32, n_tokens, top_k, true);
    result.expert_weights = make_tensor_2d(d_expert_weights, QType::F32, n_tokens, top_k, true);
    // sorted_token_ids: we expose the full allocation (includes flat_idx)
    // but the tensor shape only covers the token IDs part.
    result.sorted_token_ids = make_tensor_1d(d_sorted_token_ids, QType::INT32, total_assignments, true);
    result.expert_offsets = make_tensor_1d(d_expert_offsets, QType::INT32, n_experts + 1, true);
}

// ============================================================================
// MoeRoutingBuffers -- pre-allocated pool
// ============================================================================

MoeRoutingBuffers::~MoeRoutingBuffers() { free(); }

bool MoeRoutingBuffers::allocate(int max_tok, int max_exp, int top_k_val, VRAMAllocator* va) {
    free();
    va_ = va;
    max_tokens = max_tok;
    max_experts = max_exp;
    top_k = top_k_val;

    int total_assignments = max_tokens * top_k;
    auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };

    size_t indices_sz = align256(static_cast<size_t>(total_assignments) * sizeof(int32_t));
    size_t weights_sz = align256(static_cast<size_t>(total_assignments) * sizeof(float));
    size_t sorted_sz = align256(static_cast<size_t>(total_assignments) * 2 * sizeof(int32_t));
    size_t offsets_sz = align256(static_cast<size_t>(max_experts + 1) * sizeof(int32_t));
    size_t scratch_sz = align256(moe_permute_scratch_ints(max_experts) * sizeof(int32_t));
    size_t t2e_sz = align256(static_cast<size_t>(total_assignments) * sizeof(int32_t));
    size_t logits_sz = align256(static_cast<size_t>(max_experts) * sizeof(float));

    pool_size = indices_sz + weights_sz + sorted_sz + offsets_sz + scratch_sz + t2e_sz + logits_sz;
    cudaError_t err = cudaSuccess;
    if (va_)
        pool = va_->allocate(pool_size, "moe_routing");
    else
        err = device_alloc_all(dev_req(pool, pool_size));
    if (pool == nullptr) {
        IMP_LOG_ERROR("MoE routing pool: cudaMalloc of %zu bytes failed (%d tokens x top-%d, %d experts): %s",
                      pool_size, max_tokens, top_k, max_experts, cudaGetErrorString(err));
        pool = nullptr;
        pool_size = 0;
        return false;
    }
    pool_own_.adopt(pool, pool_size, va_);

    char* ptr = static_cast<char*>(pool);
    expert_indices = reinterpret_cast<int32_t*>(ptr);
    ptr += indices_sz;
    expert_weights = reinterpret_cast<float*>(ptr);
    ptr += weights_sz;
    sorted_token_ids = reinterpret_cast<int32_t*>(ptr);
    ptr += sorted_sz;
    expert_offsets = reinterpret_cast<int32_t*>(ptr);
    ptr += offsets_sz;
    permute_scratch = scratch_sz ? reinterpret_cast<int32_t*>(ptr) : nullptr;
    ptr += scratch_sz;
    token_to_expanded = reinterpret_cast<int32_t*>(ptr);
    ptr += t2e_sz;
    gate_logits = reinterpret_cast<float*>(ptr);
    ptr += logits_sz;
    return true;
}

MoeRoutingBuffers& MoeRoutingBuffers::operator=(MoeRoutingBuffers&& o) noexcept {
    if (this == &o)
        return *this;
    free();
    pool_own_ = std::move(o.pool_own_);
    pool = std::exchange(o.pool, nullptr);
    va_ = std::exchange(o.va_, nullptr);
    pool_size = std::exchange(o.pool_size, 0);
    expert_indices = std::exchange(o.expert_indices, nullptr);
    expert_weights = std::exchange(o.expert_weights, nullptr);
    sorted_token_ids = std::exchange(o.sorted_token_ids, nullptr);
    expert_offsets = std::exchange(o.expert_offsets, nullptr);
    permute_scratch = std::exchange(o.permute_scratch, nullptr);
    token_to_expanded = std::exchange(o.token_to_expanded, nullptr);
    gate_logits = std::exchange(o.gate_logits, nullptr);
    max_tokens = std::exchange(o.max_tokens, 0);
    max_experts = std::exchange(o.max_experts, 0);
    top_k = std::exchange(o.top_k, 0);
    return *this;
}

void MoeRoutingBuffers::free() {
    pool_own_.reset();
    pool = nullptr;
    pool_size = 0;
    expert_indices = nullptr;
    expert_weights = nullptr;
    sorted_token_ids = nullptr;
    expert_offsets = nullptr;
    permute_scratch = nullptr;
    token_to_expanded = nullptr;
    gate_logits = nullptr;
}

// ============================================================================
// moe_topk_gating with pre-allocated buffers
// ============================================================================

void moe_topk_gating(const Tensor& gate_logits, int top_k, MoeRoutingBuffers& buffers,
                     MoeRoutingResult& result, cudaStream_t stream, bool use_sigmoid, bool normalize_weights,
                     const void* score_bias, bool skip_sorting, MoeGroupLimit grp) {
    const int n_tokens = static_cast<int>(gate_logits.shape[0]);
    const int n_experts = static_cast<int>(gate_logits.shape[1]);
    check_group_limit(n_experts, grp);
    int32_t* d_expert_indices = buffers.expert_indices;
    float* d_expert_weights = buffers.expert_weights;

    // Kernel 1: Softmax + top-k selection per token. F16 logits: the cuBLAS router output read directly,
    // one fp16_to_fp32 launch less (gating_logit).
    topk_gating_launch({gate_logits.data, gate_logits.qtype == QType::F16, n_tokens, n_experts, top_k,
                        d_expert_indices, d_expert_weights, use_sigmoid, normalize_weights, score_bias, grp},
                       stream);
    moe_topk_finish(n_tokens, n_experts, top_k, buffers, result, stream, skip_sorting);
}

void moe_topk_finish(int n_tokens, int n_experts, int top_k, MoeRoutingBuffers& buffers,
                     MoeRoutingResult& result, cudaStream_t stream, bool skip_sorting) {
    const int total_assignments = n_tokens * top_k;
    int32_t* d_expert_indices = buffers.expert_indices;
    float* d_expert_weights = buffers.expert_weights;
    int32_t* d_sorted_token_ids = buffers.sorted_token_ids;
    int32_t* d_expert_offsets = buffers.expert_offsets;
    if (!skip_sorting) {
        int32_t* d_sorted_flat_idx = d_sorted_token_ids + total_assignments;
        // Scratch is sized for buffers.max_experts; a wider router takes the single-CTA kernel.
        int32_t* scratch = n_experts <= buffers.max_experts ? buffers.permute_scratch : nullptr;
        moe_permute(d_expert_indices, n_tokens, top_k, n_experts, d_sorted_token_ids, d_sorted_flat_idx,
                    d_expert_offsets, buffers.token_to_expanded, scratch, stream);
    }

    // Fill result struct (no ownership -- memory belongs to buffers)
    result.token_to_expanded = buffers.token_to_expanded;
    result.expert_indices = make_tensor_2d(d_expert_indices, QType::INT32, n_tokens, top_k, true);
    result.expert_weights = make_tensor_2d(d_expert_weights, QType::F32, n_tokens, top_k, true);
    result.sorted_token_ids = make_tensor_1d(d_sorted_token_ids, QType::INT32, total_assignments, true);
    result.expert_offsets = make_tensor_1d(d_expert_offsets, QType::INT32, n_experts + 1, true);
}

// ============================================================================
// Fused gate GEMV + topk routing launcher
// ============================================================================

void moe_gate_topk_fused(const void* W_gate, const void* x, int n_experts, int d_model, int top_k,
                         MoeRoutingBuffers& buffers, MoeRoutingResult& result, cudaStream_t stream,
                         bool use_sigmoid, bool normalize_weights, const void* score_bias) {
    // One warp per expert over several blocks: one block reading 256 x 2048 halves took 93 us (Qwen4-35B-A3B
    // MTP head).
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    IMP_CHECK(buffers.gate_logits != nullptr && n_experts <= buffers.max_experts,
              "moe_gate_topk_fused: %d experts, routing buffers hold %d", n_experts, buffers.max_experts);
    gate_logits_warp_kernel<<<(n_experts + NUM_WARPS - 1) / NUM_WARPS, BLOCK_SIZE, 0, stream>>>(
        static_cast<const half*>(W_gate), static_cast<const half*>(x), n_experts, d_model,
        buffers.gate_logits);
    IMP_CUDA_CHECK_LAUNCH();
    topk_gating_launch({buffers.gate_logits,
                        false,
                        1,
                        n_experts,
                        top_k,
                        buffers.expert_indices,
                        buffers.expert_weights,
                        use_sigmoid,
                        normalize_weights,
                        score_bias,
                        {}},
                       stream);
    // Fill result struct (no ownership — memory belongs to buffers)
    result.expert_indices = make_tensor_2d(buffers.expert_indices, QType::INT32, 1, top_k, true);
    result.expert_weights = make_tensor_2d(buffers.expert_weights, QType::F32, 1, top_k, true);
    result.sorted_token_ids = make_tensor_1d(buffers.sorted_token_ids, QType::INT32, top_k, true);
    result.expert_offsets = make_tensor_1d(buffers.expert_offsets, QType::INT32, n_experts + 1, true);
}

}  // namespace imp
