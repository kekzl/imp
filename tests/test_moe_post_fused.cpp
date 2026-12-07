// moe_post_fused (Qwen4Exp MoE decode tail) against the launches it replaces, bit for bit:
// moe_scatter_fused_residual(residual = null) -> elementwise_add(h, shared) -> elementwise_add(h, r)
// -> hc_write(hc_hidden, h, mixed, inj).

#include <gtest/gtest.h>
#include "compute/gated_residual.h"
#include "compute/moe_post_fused.h"
#include "compute/moe_routing.h"
#include "core/tensor.h"
#include "exec/executor_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace imp {
namespace {

constexpr int kD = 2048;
constexpr int kTopK = 8;
constexpr int kHc = 4;

struct Dev {
    void* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t bytes) : n(bytes) { EXPECT_EQ(cudaMalloc(&p, bytes), cudaSuccess); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <class T>
    void put(const std::vector<T>& h) {
        ASSERT_EQ(h.size() * sizeof(T), n);
        ASSERT_EQ(cudaMemcpy(p, h.data(), n, cudaMemcpyHostToDevice), cudaSuccess);
    }
    std::vector<uint16_t> get() const {
        std::vector<uint16_t> h(n / 2);
        EXPECT_EQ(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost), cudaSuccess);
        return h;
    }
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

std::vector<half> rand_half(std::mt19937& g, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<half> v(n);
    for (auto& x : v)
        x = __float2half(u(g));
    return v;
}

size_t count_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i)
        d += a[i] != b[i];
    return d;
}

// identity: token_to_expanded null, routed rows token-major, reference moe_weighted_sum_residual (host
// decode).
void run_case(int n, bool with_hc, bool identity = false) {
    std::mt19937 g(0x3565u + (static_cast<unsigned>(n) * 7u) + (with_hc ? 1u : 0u));
    const int expanded = n * kTopK;
    // Expanded rows shuffled, as the expert-sorted layout scatters a token's top_k rows.
    std::vector<int32_t> t2e(expanded);
    std::iota(t2e.begin(), t2e.end(), 0);
    std::shuffle(t2e.begin(), t2e.end(), g);
    std::uniform_real_distribution<float> uw(0.01f, 1.0f);
    std::vector<float> w(expanded);
    for (int t = 0; t < n; ++t) {
        float s = 0.0f;
        for (int k = 0; k < kTopK; ++k)
            s += (w[(t * kTopK) + k] = uw(g));
        for (int k = 0; k < kTopK; ++k)
            w[(t * kTopK) + k] /= s;
    }
    const size_t nd = static_cast<size_t>(n) * kD;
    Dev d_eo(static_cast<size_t>(expanded) * kD * 2), d_t2e(expanded * 4), d_w(expanded * 4);
    Dev d_sh(nd * 2), d_r(nd * 2), d_mixed(nd * 2), d_inj(static_cast<size_t>(n) * kHc * 2);
    Dev d_h_ref(nd * 2), d_h(nd * 2), d_hw_ref(nd * kHc * 2), d_hw(nd * kHc * 2);
    d_eo.put(rand_half(g, static_cast<size_t>(expanded) * kD, -6.0f, 6.0f));
    d_t2e.put(t2e);
    d_w.put(w);
    d_sh.put(rand_half(g, nd, -3.0f, 3.0f));
    d_r.put(rand_half(g, nd, -40.0f, 40.0f));
    d_mixed.put(rand_half(g, nd, -40.0f, 40.0f));
    d_inj.put(rand_half(g, static_cast<size_t>(n) * kHc, 0.0f, 2.0f));
    const auto hw0 = rand_half(g, nd * kHc, -60.0f, 60.0f);
    d_hw_ref.put(hw0);
    d_hw.put(hw0);
    const std::vector<half> junk(nd, __float2half(123.0f));  // out is fully overwritten
    d_h_ref.put(junk);
    d_h.put(junk);

    // Reference: the old launch sequence.
    const int64_t shp[2] = {n, kD}, shp_hw[2] = {n, static_cast<int64_t>(kHc) * kD}, shp_inj[2] = {n, kHc};
    if (identity)
        moe_weighted_sum_residual(d_eo.p, d_w.as<float>(), nullptr, d_h_ref.p, kD, kTopK, nullptr, n);
    else
        moe_scatter_fused_residual(d_eo.p, d_t2e.as<int32_t>(), d_w.as<float>(), nullptr, d_h_ref.p, n, kD,
                                   kTopK, nullptr);
    Tensor h_ref(d_h_ref.p, QType::F16, 2, shp, true), sh(d_sh.p, QType::F16, 2, shp, true),
        r(d_r.p, QType::F16, 2, shp, true), mixed(d_mixed.p, QType::F16, 2, shp, true),
        inj(d_inj.p, QType::F16, 2, shp_inj, true), hw_ref(d_hw_ref.p, QType::F16, 2, shp_hw, true);
    elementwise_add(h_ref, sh, nullptr);
    elementwise_add(h_ref, r, nullptr);
    if (with_hc)
        hc_write(hw_ref, h_ref, mixed, inj, kHc, kD, nullptr);

    MoePostFusedArgs a;
    a.expert_output = d_eo.as<const half>();
    a.token_to_expanded = identity ? nullptr : d_t2e.as<const int32_t>();
    a.expert_weights = d_w.as<const float>();
    a.shared = d_sh.as<const half>();
    a.residual = d_r.as<const half>();
    a.out = d_h.as<half>();
    if (with_hc) {
        a.hc_hidden = d_hw.as<half>();
        a.hc_mixed = d_mixed.as<const half>();
        a.hc_inj = d_inj.as<const half>();
        a.hc = kHc;
    }
    a.n = n;
    a.d = kD;
    a.top_k = kTopK;
    ASSERT_TRUE(moe_post_fused_supported(a));
    moe_post_fused(a, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ref_h = d_h_ref.get();
    EXPECT_EQ(count_diff(d_h.get(), ref_h), 0u) << "h, n " << n << " of " << nd;
    EXPECT_EQ(std::count(ref_h.begin(), ref_h.end(), static_cast<uint16_t>(0x57b0)), 0)
        << "ref h not written";
    const auto ref_hw = d_hw_ref.get();
    EXPECT_EQ(count_diff(d_hw.get(), ref_hw), 0u) << "hc_hidden, n " << n;
    if (with_hc) {
        std::vector<uint16_t> init(nd * kHc);
        std::memcpy(init.data(), hw0.data(), init.size() * 2);
        EXPECT_GT(count_diff(ref_hw, init), nd * kHc / 2) << "hc_write changed too little to test";
    }
}

TEST(MoePostFused, BitIdenticalToScatterAddAddHcWrite) {
    for (int n : {2, 8, 32})
        run_case(n, /*with_hc=*/true);
}

TEST(MoePostFused, BitIdenticalToScatterAddAddWithoutHc) {
    for (int n : {2, 8, 32})
        run_case(n, /*with_hc=*/false);
}

TEST(MoePostFused, IdentityRowsBitIdenticalToWeightedSumAddAddHcWrite) {
    for (int n : {1, 3, 8}) {
        run_case(n, /*with_hc=*/true, /*identity=*/true);
        run_case(n, /*with_hc=*/false, /*identity=*/true);
    }
}

TEST(MoePostFused, DeclinesUnsupportedShapes) {
    MoePostFusedArgs a;
    alignas(16) static half buf[64];
    static int32_t idx[8];
    static float wt[8];
    a.expert_output = a.shared = a.residual = buf;
    a.out = buf;
    a.token_to_expanded = idx;
    a.expert_weights = wt;
    a.n = 1;
    a.d = 16;
    a.top_k = 8;
    EXPECT_TRUE(moe_post_fused_supported(a));
    a.top_k = 9;
    EXPECT_FALSE(moe_post_fused_supported(a));
    a.top_k = 8;
    a.d = 12;
    EXPECT_FALSE(moe_post_fused_supported(a));
    a.d = 16;
    a.hc_hidden = buf;  // hc pointers all or none
    EXPECT_FALSE(moe_post_fused_supported(a));
    a.shared = buf + 1;
    a.hc_hidden = nullptr;
    EXPECT_FALSE(moe_post_fused_supported(a));
}

}  // namespace
}  // namespace imp
