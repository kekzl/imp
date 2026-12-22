// moe_router_decode against the path it replaces (gemv_gate_fp32 + moe_topk_gating): logits, expert ids
// and weights bit-identical over repeated launches (ticket re-arm), with and without selection bias;
// refusals.
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "compute/moe_router_decode.h"
#include "compute/moe_routing.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace imp {
namespace {

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { cudaMalloc(&p, n); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

template <typename T>
std::vector<T> to_host(const void* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void run_case(int ne, int K, int top_k, bool bias, bool normalize, int launches) {
    std::mt19937 rng(ne * 131 + K + top_k + (bias ? 7 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<half> w(static_cast<size_t>(ne) * K), b(ne);
    for (auto& v : w)
        v = __float2half(nd(rng) * 0.05f);
    for (auto& v : b)
        v = __float2half(nd(rng) * 0.1f);
    Dev dw(w.size() * sizeof(half)), dx(K * sizeof(half)), db(ne * sizeof(half));
    Dev ref_logits(ne * sizeof(float)), new_logits(ne * sizeof(float));
    Dev ids(top_k * sizeof(int32_t)), wts(top_k * sizeof(float)), ticket(sizeof(unsigned int));
    cudaMemcpy(dw.p, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(db.p, b.data(), b.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemset(ticket.p, 0, sizeof(unsigned int));
    for (int l = 0; l < launches; ++l) {
        std::vector<half> x(K);
        for (auto& v : x)
            v = __float2half(nd(rng));
        cudaMemcpy(dx.p, x.data(), K * sizeof(half), cudaMemcpyHostToDevice);
        const half* bias_p = bias ? static_cast<const half*>(db.p) : nullptr;

        gemv_gate_fp32(static_cast<const half*>(dw.p), static_cast<const half*>(dx.p),
                       static_cast<float*>(ref_logits.p), ne, K);
        int64_t shape[2] = {1, ne};
        Tensor t(ref_logits.p, QType::F32, 2, shape, true);
        MoeRoutingOwned r;
        moe_topk_gating(t, top_k, r, nullptr, /*use_sigmoid=*/true, normalize, bias_p);

        MoeRouterDecodeArgs a{static_cast<const half*>(dw.p),
                              static_cast<const half*>(dx.p),
                              static_cast<float*>(new_logits.p),
                              ne,
                              K,
                              top_k,
                              normalize,
                              bias_p,
                              static_cast<int32_t*>(ids.p),
                              static_cast<float*>(wts.p),
                              static_cast<unsigned int*>(ticket.p)};
        ASSERT_TRUE(moe_router_decode(a, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto lr = to_host<float>(ref_logits.p, ne), ln = to_host<float>(new_logits.p, ne);
        EXPECT_EQ(std::memcmp(lr.data(), ln.data(), ne * sizeof(float)), 0) << "logits, launch " << l;
        const auto ir = to_host<int32_t>(r.expert_indices.data, top_k), in = to_host<int32_t>(ids.p, top_k);
        const auto wr = to_host<float>(r.expert_weights.data, top_k), wn = to_host<float>(wts.p, top_k);
        for (int k = 0; k < top_k; ++k) {
            EXPECT_EQ(ir[k], in[k]) << "slot " << k << " launch " << l;
            EXPECT_EQ(std::memcmp(&wr[k], &wn[k], sizeof(float)), 0) << "weight " << k << " launch " << l;
        }
        EXPECT_EQ(to_host<unsigned int>(ticket.p, 1)[0], 0U) << "ticket not re-armed";
    }
}

TEST(MoeRouterDecode, FlintShapeMatchesGemvPlusTopk) { run_case(256, 2048, 6, false, true, 8); }
TEST(MoeRouterDecode, SelectionBiasMatches) { run_case(256, 2048, 8, true, true, 4); }
TEST(MoeRouterDecode, WideRouterUnnormalisedMatches) { run_case(512, 4096, 10, false, false, 3); }
TEST(MoeRouterDecode, OddRowCountMatches) { run_case(130, 1024, 4, true, true, 3); }

TEST(MoeRouterDecode, RefusesShapesItCannotServe) {
    Dev buf(1 << 20);
    auto* h = static_cast<const half*>(buf.p);
    auto* f = static_cast<float*>(buf.p);
    auto* i = static_cast<int32_t*>(buf.p);
    auto* u = static_cast<unsigned int*>(buf.p);
    EXPECT_FALSE(moe_router_decode({h, h, f, 513, 2048, 6, true, nullptr, i, f, u}, nullptr));  // ne > 512
    EXPECT_FALSE(
        moe_router_decode({h, h, f, 256, 2560, 6, true, nullptr, i, f, u}, nullptr));  // K not served
    EXPECT_FALSE(moe_router_decode({h, h, f, 256, 8192, 6, true, nullptr, i, f, u}, nullptr));   // K > 4096
    EXPECT_FALSE(moe_router_decode({h, h, f, 256, 2048, 17, true, nullptr, i, f, u}, nullptr));  // top_k > 16
    EXPECT_FALSE(
        moe_router_decode({h, h, f, 256, 2048, 6, true, nullptr, i, f, nullptr}, nullptr));  // no ticket
}

// The FP32-input router GEMV (Gemma-4 decode) issues 8 iterations' loads before their adds: bit-identical to
// the one-at-a-time kernel, K with a pipelined part plus tail (2816, 2830), K below one pipelined step; the
// register form at 2816 and 2048 (odd row count included).
TEST(MoeRouterDecode, Fp32InputGemvPipelinedBitIdentical) {
    for (const auto& [K, ne] : {std::pair{2816, 128}, std::pair{2830, 128}, std::pair{300, 128},
                                std::pair{2048, 256}, std::pair{2816, 129}}) {
        std::mt19937 rng(K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<half> w(static_cast<size_t>(ne) * K);
        std::vector<float> x(K);
        for (auto& v : w)
            v = __float2half(nd(rng) * 0.05f);
        for (auto& v : x)
            v = nd(rng);
        Dev dw(w.size() * sizeof(half)), dx(K * sizeof(float)), yr(ne * sizeof(float)),
            yn(ne * sizeof(float));
        cudaMemcpy(dw.p, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dx.p, x.data(), K * sizeof(float), cudaMemcpyHostToDevice);
        gemv_gate_fp32_fp32input(static_cast<const half*>(dw.p), static_cast<const float*>(dx.p),
                                 static_cast<float*>(yr.p), ne, K, nullptr, /*reference=*/true);
        gemv_gate_fp32_fp32input(static_cast<const half*>(dw.p), static_cast<const float*>(dx.p),
                                 static_cast<float*>(yn.p), ne, K, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto r = to_host<float>(yr.p, ne), n = to_host<float>(yn.p, ne);
        EXPECT_EQ(std::memcmp(r.data(), n.data(), ne * sizeof(float)), 0) << "K " << K;
    }
}

// The FP16-input gate GEMV (Nemotron-3-Nano decode router, 128 x 2688): the pipelined kernel adds in the
// reference kernel's per-lane order, so the logits match it bit for bit.
TEST(MoeRouterDecode, Fp16InputGemvPipelinedBitIdentical) {
    for (const auto& [K, ne] : {std::pair{2688, 128}, std::pair{2830, 128}, std::pair{300, 128},
                                std::pair{2048, 256}, std::pair{2304, 256}, std::pair{2048, 129}}) {
        std::mt19937 rng(K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<half> w(static_cast<size_t>(ne) * K), x(K);
        for (auto& v : w)
            v = __float2half(nd(rng) * 0.05f);
        for (auto& v : x)
            v = __float2half(nd(rng));
        Dev dw(w.size() * sizeof(half)), dx(K * sizeof(half)), yr(ne * sizeof(float)), yn(ne * sizeof(float));
        cudaMemcpy(dw.p, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dx.p, x.data(), K * sizeof(half), cudaMemcpyHostToDevice);
        gemv_gate_fp32(static_cast<const half*>(dw.p), static_cast<const half*>(dx.p),
                       static_cast<float*>(yr.p), ne, K, nullptr, /*reference=*/true);
        gemv_gate_fp32(static_cast<const half*>(dw.p), static_cast<const half*>(dx.p),
                       static_cast<float*>(yn.p), ne, K, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto r = to_host<float>(yr.p, ne), n = to_host<float>(yn.p, ne);
        EXPECT_EQ(std::memcmp(r.data(), n.data(), ne * sizeof(float)), 0) << "K " << K;
    }
}

// The Gemma-4 router norm folds the 1/sqrt(d) scale into the rmsnorm kernel: every output is the unscaled
// norm output times the scale, rounded once (what the separate scale_fp32 launch computed).
TEST(MoeRouterDecode, Fp32RouterNormPostScaleBitIdentical) {
    const int d = 2816;
    std::mt19937 rng(d);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(d);
    std::vector<half> w(d);
    for (auto& v : x)
        v = nd(rng) * 3.0f;
    for (auto& v : w)
        v = __float2half(1.0f + (nd(rng) * 0.2f));
    Dev dx(d * sizeof(float)), dw(d * sizeof(half)), y1(d * sizeof(float)), ys(d * sizeof(float));
    cudaMemcpy(dx.p, x.data(), d * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw.p, w.data(), d * sizeof(half), cudaMemcpyHostToDevice);
    int64_t xs[2] = {1, d}, ws[1] = {d};
    Tensor tx(dx.p, QType::F32, 2, xs, true), tw(dw.p, QType::F16, 1, ws, true);
    const float s = 1.0f / std::sqrt(static_cast<float>(d));
    rmsnorm_fp32_to_fp32(tx, tw, static_cast<float*>(y1.p), 1, d, 1e-6f, nullptr, 0.0f, 1.0f);
    rmsnorm_fp32_to_fp32(tx, tw, static_cast<float*>(ys.p), 1, d, 1e-6f, nullptr, 0.0f, s);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto ref = to_host<float>(y1.p, d);
    for (auto& v : ref)
        v *= s;
    const auto got = to_host<float>(ys.p, d);
    EXPECT_EQ(std::memcmp(ref.data(), got.data(), d * sizeof(float)), 0);
}

// d_model <= 4096 runs the register form of the router norm: bit-identical to the two-pass kernel, 64 rows.
TEST(MoeRouterDecode, Fp32RouterNormRegisterFormBitIdentical) {
    for (const int d : {2816, 4096, 300}) {
        std::mt19937 rng(d + 1);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int rows = 64;
        std::vector<float> x(static_cast<size_t>(rows) * d);
        std::vector<half> w(d);
        for (auto& v : x)
            v = nd(rng) * 3.0f;
        for (auto& v : w)
            v = __float2half(1.0f + (nd(rng) * 0.2f));
        const size_t n = static_cast<size_t>(rows) * d;
        Dev dx(n * sizeof(float)), dw(d * sizeof(half)), yr(n * sizeof(float)), yn(n * sizeof(float));
        cudaMemcpy(dx.p, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dw.p, w.data(), d * sizeof(half), cudaMemcpyHostToDevice);
        int64_t xs[2] = {rows, d}, ws[1] = {d};
        Tensor tx(dx.p, QType::F32, 2, xs, true), tw(dw.p, QType::F16, 1, ws, true);
        const float s = 1.0f / std::sqrt(static_cast<float>(d));
        rmsnorm_fp32_to_fp32(tx, tw, static_cast<float*>(yr.p), rows, d, 1e-6f, nullptr, 0.0f, s,
                             /*reference=*/true);
        rmsnorm_fp32_to_fp32(tx, tw, static_cast<float*>(yn.p), rows, d, 1e-6f, nullptr, 0.0f, s);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto r = to_host<float>(yr.p, n), g = to_host<float>(yn.p, n);
        EXPECT_EQ(std::memcmp(r.data(), g.data(), n * sizeof(float)), 0) << "d " << d;
    }
}

}  // namespace
}  // namespace imp
