// Hot/cold timing of the I8B32 decode projection (B-137) on the Gemma-4-26B-A4B q/k/v/o shapes: instances
// of compute/gemv_i8b32_kernel.cuh against the shipped gemv_i8b32_multi_f16, memcmp first. 400 launches per
// arm captured in one CUDA graph (the decode step is a graph), cold = rotating over > 400 MB of copies.
// GPU-ONLY bench, disabled by default: test-bench --gtest_also_run_disabled_tests
// --gtest_filter='*I8b32ProjHotCold*'

#include <gtest/gtest.h>

#include "compute/gemv_i8b32.h"
#include "compute/gemv_i8b32_kernel.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using imp::i8b32::ProjSet;

struct Mat {
    const int8_t* q;
    const half* sc;
    half* y;
    int M;
};

using Launch = void (*)(const Mat*, int, const half*, int, cudaStream_t);

template <int kNT, int kS, int S, bool kXRing, bool kPdl>
void launch_set(const ProjSet& set, int blocks, const half* x, int K, cudaStream_t s) {
    auto* fn = imp::i8b32::i8_proj_kernel<1, kNT, kS, S, kXRing, kPdl>;
    const int smem = imp::i8b32::smem_bytes<kNT, kS, S, kXRing>(K);
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(imp::i8b32::kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cfg.attrs = &attr;
    cfg.numAttrs = kPdl ? 1 : 0;
    (void)cudaLaunchKernelEx(&cfg, fn, set, x, K, 1);
}

// n matrices of one K: kFuse = one launch over all, else one launch each.
template <int kS64, int kS128, bool kXRing, bool kPdl, bool kFuse, int kNT = 1>
void launch_v(const Mat* m, int n, const half* x, int K, cudaStream_t s) {
    auto one = [&](const Mat* mm, int nn) {
        ProjSet set{};
        int blocks = 0;
        for (int i = 0; i < nn; ++i) {
            set.W[i] = reinterpret_cast<const uint8_t*>(mm[i].q);
            set.scales[i] = mm[i].sc;
            set.y[i] = mm[i].y;
            set.M[i] = mm[i].M;
            blocks += (mm[i].M + (8 * kNT) - 1) / (8 * kNT);
            set.blk_end[i] = blocks;
        }
        set.n = nn;
        if (K % 512 == 0)
            launch_set<kNT, kS128, 128, kXRing, kPdl>(set, blocks, x, K, s);
        else
            launch_set<kNT, kS64, 64, kXRing, kPdl>(set, blocks, x, K, s);
    };
    if (kFuse)
        one(m, n);
    else
        for (int i = 0; i < n; ++i)
            one(m + i, 1);
}

// The shipped call: one gemv_i8b32_multi_f16 launch over the group.
void launch_shipped(const Mat* m, int n, const half* x, int K, cudaStream_t s) {
    imp::I8B32Proj p[3];
    for (int i = 0; i < n; ++i)
        p[i] = {m[i].q, m[i].sc, m[i].y, m[i].M};
    (void)imp::gemv_i8b32_multi_f16(p, n, x, K, 1, s);
}

struct Variant {
    const char* tag;
    Launch fn;
};

// Graph of kIters launch groups, copy c = i % copies (copies = 1: hot).
float time_graph(Launch fn, const std::vector<std::vector<Mat>>& ring, int copies, const half* x, int K,
                 int n, cudaStream_t s, int iters) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < iters; ++i)
        fn(ring[i % copies].data(), n, x, K, s);
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaGraphLaunch(ge, s);  // upload + warm
    cudaStreamSynchronize(s);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, s);
    cudaGraphLaunch(ge, s);
    cudaEventRecord(t1, s);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1000.0f / static_cast<float>(iters);
}

}  // namespace

TEST(I8b32ProjHotCold, DISABLED_Bench) {
    struct Shape {
        const char* tag;
        int K;
        std::vector<int> Ms;  // one launch group: projections of one activation
    };
    const Shape shapes[] = {{"q-swa", 2816, {4096}},
                            {"kv-swa", 2816, {2048}},
                            {"o-swa", 4096, {2816}},
                            {"o-glb", 8192, {2816}},
                            {"qkv-swa", 2816, {4096, 2048, 2048}},
                            {"qk-glb", 2816, {8192, 1024}},
                            {"ink-proj", 2304, {4096}},
                            {"ink-o", 3072, {2304}}};
    // nN = N x 8 weight rows per CTA, xring = x rides in the cp.async ring (else __ldcg one stage ahead),
    // pdl = programmatic launch, fuse = one launch per group, rS = S ring slots.
    const Variant vars[] = {
        {"shipped", launch_shipped},
        {"n1-r2-xring", launch_v<2, 2, true, false, false>},
        {"n1-r2-xring-pdl", launch_v<2, 2, true, true, false>},
        {"n1-r2-ldcg-pdl-fuse", launch_v<2, 2, false, true, true>},
        {"n1-r2-xring-pdl-fuse", launch_v<2, 2, true, true, true>},
        {"n2-r2-xring-pdl-fuse", launch_v<2, 2, true, true, true, 2>},
        {"n1-r6-xring-pdl", launch_v<6, 6, true, true, false>},
    };
    constexpr int kVars = static_cast<int>(sizeof(vars) / sizeof(vars[0]));
    cudaStream_t s;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess);
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(1e-4f, 4e-3f);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (const auto& sh : shapes) {
        const int n = static_cast<int>(sh.Ms.size());
        size_t bytes = 0;
        for (const int M : sh.Ms)
            bytes += static_cast<size_t>(M) * sh.K * 17 / 16;
        const int copies = static_cast<int>((size_t(400) << 20) / bytes) + 2;
        std::vector<std::vector<Mat>> ring(copies);
        std::vector<void*> allocs;
        half* d_x = nullptr;
        ASSERT_EQ(cudaMalloc(&d_x, sh.K * sizeof(half)), cudaSuccess);
        std::vector<half> xh(sh.K);
        for (auto& h : xh)
            h = __float2half(xd(rng));
        cudaMemcpy(d_x, xh.data(), sh.K * sizeof(half), cudaMemcpyHostToDevice);
        std::vector<half*> ys(n), ys_ref(n);
        for (int i = 0; i < n; ++i) {
            ASSERT_EQ(cudaMalloc(&ys[i], sh.Ms[i] * sizeof(half)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&ys_ref[i], sh.Ms[i] * sizeof(half)), cudaSuccess);
            allocs.push_back(ys[i]);
            allocs.push_back(ys_ref[i]);
        }
        for (int i = 0; i < n; ++i) {
            const size_t nq = static_cast<size_t>(sh.Ms[i]) * sh.K;
            std::vector<int8_t> qh(nq);
            std::vector<half> sch(nq / 32);
            for (auto& v : qh)
                v = static_cast<int8_t>(qd(rng));
            for (auto& v : sch)
                v = __float2half(sd(rng));
            for (int c = 0; c < copies; ++c) {
                int8_t* q = nullptr;
                half* sc = nullptr;
                ASSERT_EQ(cudaMalloc(&q, nq), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&sc, nq / 16), cudaSuccess);
                cudaMemcpy(q, qh.data(), nq, cudaMemcpyHostToDevice);
                cudaMemcpy(sc, sch.data(), nq / 16, cudaMemcpyHostToDevice);
                allocs.push_back(q);
                allocs.push_back(sc);
                ring[c].push_back(Mat{q, sc, ys[i], sh.Ms[i]});
            }
        }
        // Bits: every variant against the shipped kernel.
        std::vector<Mat> ref = ring[0];
        for (int i = 0; i < n; ++i)
            ref[i].y = ys_ref[i];
        launch_shipped(ref.data(), n, d_x, sh.K, s);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        for (const auto& v : vars) {
            for (int i = 0; i < n; ++i)
                cudaMemsetAsync(ys[i], 0xff, sh.Ms[i] * sizeof(half), s);
            v.fn(ring[0].data(), n, d_x, sh.K, s);
            ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess) << v.tag;
            for (int i = 0; i < n; ++i) {
                std::vector<half> a(sh.Ms[i]), b(sh.Ms[i]);
                cudaMemcpy(a.data(), ys_ref[i], sh.Ms[i] * sizeof(half), cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), ys[i], sh.Ms[i] * sizeof(half), cudaMemcpyDeviceToHost);
                EXPECT_EQ(std::memcmp(a.data(), b.data(), sh.Ms[i] * sizeof(half)), 0)
                    << sh.tag << " " << v.tag;
            }
        }
        // Clocks up: > 1 s cold.
        for (int i = 0; i < 20; ++i)
            (void)time_graph(launch_shipped, ring, copies, d_x, sh.K, n, s, 400);
        constexpr int kIters = 400;
        constexpr int kRounds = 7;
        std::vector<float> hot(kVars * kRounds), cold(kVars * kRounds);
        for (int round = 0; round < kRounds; ++round)
            for (int vi = 0; vi < kVars; ++vi) {
                hot[(vi * kRounds) + round] = time_graph(vars[vi].fn, ring, 1, d_x, sh.K, n, s, kIters);
                cold[(vi * kRounds) + round] = time_graph(vars[vi].fn, ring, copies, d_x, sh.K, n, s, kIters);
            }
        for (int vi = 0; vi < kVars; ++vi) {
            float* h = &hot[vi * kRounds];
            float* c = &cold[vi * kRounds];
            std::sort(h, h + kRounds);
            std::sort(c, c + kRounds);
            printf(
                "%-8s K=%-5d %-18s hot min/med %7.2f %7.2f us  cold min/med/max %7.2f %7.2f %7.2f us  "
                "%6.0f GB/s (%4.1f %% of 1792)\n",
                sh.tag, sh.K, vars[vi].tag, h[0], h[kRounds / 2], c[0], c[kRounds / 2], c[kRounds - 1],
                bytes / c[kRounds / 2] / 1e3, 100.0 * bytes / c[kRounds / 2] / 1e3 / 1792.0);
        }
        for (void* p : allocs)
            cudaFree(p);
        cudaFree(d_x);
    }
    cudaStreamDestroy(s);
}
