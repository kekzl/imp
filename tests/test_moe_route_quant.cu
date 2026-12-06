// moe_route_permute_quant + the fp16-logit top-k against the chain they replace on MoE decode rows
// (fp16 -> fp32 logits, moe_topk_gating + moe_permute, moe_imbalance_kernel, compute_M_per_and_sfa_offsets,
// quantize_fp16_to_nvfp4_sfatom_moe_gather): every buffer a later kernel reads, byte for byte, with ties.
#include "compute/moe_route_quant.h"
#include "compute/moe_routing.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/quantize_fp16_nvfp4_moe_native.h"
#include "exec/moe/moe_imbalance.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace imp {
namespace {

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n, int fill = 0) {
        EXPECT_EQ(cudaMalloc(&p, n), cudaSuccess);
        EXPECT_EQ(cudaMemset(p, fill, n), cudaSuccess);
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

template <typename T>
std::vector<T> to_host(const void* d, size_t n) {
    std::vector<T> h(n);
    EXPECT_EQ(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return h;
}

constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kK = 2048;
constexpr int kLayers = 3;
constexpr int kLayer = 1;

// One path's outputs: routing pool, imbalance counters, SFA scan, packed rows, SfAtom slabs.
struct PathBufs {
    MoeRoutingBuffers rb;
    Dev acc{kLayers * 4 * sizeof(unsigned int)};
    Dev m_per{kExperts * sizeof(int32_t), 0x5a};
    Dev sfa_off{(kExperts + 1) * sizeof(int64_t), 0x5a};
    Dev bases{kExperts * sizeof(uint8_t*), 0x5a};
    Dev packed;
    Dev sf;
    PathBufs(int n, size_t sf_bytes)
        : packed(static_cast<size_t>(n) * kTopK * (kK / 2), 0xa5), sf(sf_bytes, 0xa5) {
        EXPECT_TRUE(rb.allocate(64, kExperts, kTopK));
    }
};

void run_old(PathBufs& b, const std::vector<half>& logits16, const half* d_x, int n, float act_scale) {
    std::vector<float> logits32(logits16.size());
    for (size_t i = 0; i < logits16.size(); ++i)
        logits32[i] = __half2float(logits16[i]);  // fp16_to_fp32_kernel
    Dev d_l(logits32.size() * sizeof(float));
    cudaMemcpy(d_l.p, logits32.data(), logits32.size() * sizeof(float), cudaMemcpyHostToDevice);
    const int64_t shape[2] = {n, kExperts};
    Tensor t(d_l.p, QType::F32, 2, shape, true);
    MoeRoutingResult r;
    moe_topk_gating(t, kTopK, b.rb, r, nullptr, false, true, nullptr, /*skip_sorting=*/false);
    moe_imbalance_kernel<<<1, 256>>>(b.rb.expert_offsets, b.acc.as<unsigned int>(), kExperts, kLayer);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    compute_M_per_and_sfa_offsets_device(b.rb.expert_offsets, b.m_per.as<int32_t>(), b.sfa_off.as<int64_t>(),
                                         kExperts, kK, nullptr, b.bases.as<uint8_t*>(), b.sf.p);
    quantize_fp16_to_nvfp4_sfatom_moe_gather(d_x, b.rb.sorted_token_ids, b.packed.p, b.bases.as<uint8_t*>(),
                                             b.rb.expert_offsets, n * kTopK, kK, kExperts, nullptr,
                                             act_scale);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

void run_fused(PathBufs& b, const std::vector<half>& logits16, const half* d_x, int n, float act_scale) {
    Dev d_l(logits16.size() * sizeof(half));
    cudaMemcpy(d_l.p, logits16.data(), logits16.size() * sizeof(half), cudaMemcpyHostToDevice);
    const int64_t shape[2] = {n, kExperts};
    Tensor t(d_l.p, QType::F16, 2, shape, true);
    MoeRoutingResult r;
    moe_topk_gating(t, kTopK, b.rb, r, nullptr, false, true, nullptr, /*skip_sorting=*/true);
    MoeRoutePermuteArgs a;
    a.expert_indices = b.rb.expert_indices;
    a.n_tokens = n;
    a.top_k = kTopK;
    a.n_experts = kExperts;
    a.sorted_token_ids = b.rb.sorted_token_ids;
    a.sorted_flat_idx = b.rb.sorted_token_ids + (n * kTopK);
    a.expert_offsets = b.rb.expert_offsets;
    a.token_to_expanded = b.rb.token_to_expanded;
    a.imb_slot = b.acc.as<unsigned int>() + (kLayer * 4);
    a.q.x = d_x;
    a.q.packed = b.packed.as<uint8_t>();
    a.q.sf_base = b.sf.as<uint8_t>();
    a.q.sfa_bases = b.bases.as<uint8_t*>();
    a.q.M_per = b.m_per.as<int32_t>();
    a.q.sfa_offsets = b.sfa_off.as<int64_t>();
    a.q.K = kK;
    a.q.act_scale = act_scale;
    ASSERT_TRUE(moe_route_permute_quant(a, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// SFA base pointers as byte offsets from their slab, comparable across the two allocations.
std::vector<int64_t> base_offsets(const PathBufs& b) {
    const auto p = to_host<uint8_t*>(b.bases.p, kExperts);
    std::vector<int64_t> o(kExperts);
    for (int e = 0; e < kExperts; ++e)
        o[e] = p[e] - b.sf.as<uint8_t>();
    return o;
}

// Ties: logits from 6 levels, so every row has equal scores across the top-8 boundary.
std::vector<half> make_logits(int n, uint32_t seed, bool ties) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> lvl(0, 5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<half> l(static_cast<size_t>(n) * kExperts);
    for (auto& v : l)
        v = __float2half(ties ? 0.5f * lvl(rng) : nd(rng));
    return l;
}

void check_case(int n, bool ties, float act_scale) {
    SCOPED_TRACE(::testing::Message() << "n=" << n << " ties=" << ties << " act_scale=" << act_scale);
    ASSERT_TRUE(moe_route_permute_quant_supported(n, kTopK, kExperts, kK));
    const auto logits = make_logits(n, 0x3565u + n, ties);
    std::mt19937 rng(0x51u + n);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<half> x(static_cast<size_t>(n) * kK);
    for (auto& v : x)
        v = __float2half(nd(rng));
    Dev d_x(x.size() * sizeof(half));
    cudaMemcpy(d_x.p, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice);
    // SfAtom slabs: one 128-row tile per used expert at most (n <= 64 rows per expert).
    const size_t sf_bytes = static_cast<size_t>(std::min(n * kTopK, kExperts)) * nvfp4_sfatom_size(128, kK);
    PathBufs old_b(n, sf_bytes), new_b(n, sf_bytes);
    run_old(old_b, logits, d_x.as<half>(), n, act_scale);
    run_fused(new_b, logits, d_x.as<half>(), n, act_scale);
    const size_t total = static_cast<size_t>(n) * kTopK;

    const auto ids = to_host<int32_t>(old_b.rb.expert_indices, total);
    EXPECT_EQ(to_host<int32_t>(new_b.rb.expert_indices, total), ids);
    const auto w_old = to_host<uint32_t>(old_b.rb.expert_weights, total);
    EXPECT_EQ(to_host<uint32_t>(new_b.rb.expert_weights, total), w_old);
    EXPECT_EQ(to_host<int32_t>(new_b.rb.sorted_token_ids, 2 * total),
              to_host<int32_t>(old_b.rb.sorted_token_ids, 2 * total));
    EXPECT_EQ(to_host<int32_t>(new_b.rb.token_to_expanded, total),
              to_host<int32_t>(old_b.rb.token_to_expanded, total));
    EXPECT_EQ(to_host<int32_t>(new_b.rb.expert_offsets, kExperts + 1),
              to_host<int32_t>(old_b.rb.expert_offsets, kExperts + 1));
    EXPECT_EQ(to_host<unsigned int>(new_b.acc.p, kLayers * 4),
              to_host<unsigned int>(old_b.acc.p, kLayers * 4));
    EXPECT_EQ(to_host<int32_t>(new_b.m_per.p, kExperts), to_host<int32_t>(old_b.m_per.p, kExperts));
    EXPECT_EQ(to_host<int64_t>(new_b.sfa_off.p, kExperts + 1),
              to_host<int64_t>(old_b.sfa_off.p, kExperts + 1));
    EXPECT_EQ(base_offsets(new_b), base_offsets(old_b));
    EXPECT_EQ(to_host<uint8_t>(new_b.packed.p, total * (kK / 2)),
              to_host<uint8_t>(old_b.packed.p, total * (kK / 2)));
    EXPECT_EQ(to_host<uint8_t>(new_b.sf.p, sf_bytes), to_host<uint8_t>(old_b.sf.p, sf_bytes));

    // The comparison saw what it claims: imbalance recorded once on layer 1, ties inside the selection.
    const auto acc = to_host<unsigned int>(new_b.acc.p, kLayers * 4);
    EXPECT_EQ(acc[(kLayer * 4) + 3], 1u);
    EXPECT_EQ(acc[(kLayer * 4) + 2], static_cast<unsigned int>(total));
    if (ties) {
        int tied_rows = 0;
        for (int t = 0; t < n; ++t) {
            std::vector<uint32_t> row(w_old.begin() + (t * kTopK), w_old.begin() + ((t + 1) * kTopK));
            std::sort(row.begin(), row.end());
            tied_rows += std::adjacent_find(row.begin(), row.end()) != row.end() ? 1 : 0;
        }
        EXPECT_EQ(tied_rows, n);
    }
}

TEST(MoeRoutePermuteQuant, MatchesTheKernelChainByteExactWithTies) {
    for (int n : {2, 8, 16, 32, 64})
        check_case(n, /*ties=*/true, n % 16 == 0 ? 0.37f : 1.0f);
}

TEST(MoeRoutePermuteQuant, MatchesTheKernelChainByteExactOnRandomLogits) {
    for (int n : {2, 8, 16, 32})
        check_case(n, /*ties=*/false, 1.0f);
}

TEST(MoeRoutePermuteQuant, RefusesWhatTheSmemPermuteCannotHold) {
    EXPECT_FALSE(moe_route_permute_quant_supported(129, kTopK, kExperts, kK));  // 1032 assignments
    EXPECT_FALSE(moe_route_permute_quant_supported(32, kTopK, 513, kK));
    EXPECT_FALSE(moe_route_permute_quant_supported(32, kTopK, kExperts, 2040));  // K % 16
    MoeRoutePermuteArgs a;  // null buffers: refused before any launch
    a.n_tokens = 2;
    a.top_k = kTopK;
    a.n_experts = kExperts;
    a.q.K = kK;
    EXPECT_FALSE(moe_route_permute_quant(a, nullptr));
}

}  // namespace
}  // namespace imp
