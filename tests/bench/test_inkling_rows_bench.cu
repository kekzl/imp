// Cost of one InklingForward::run over T rows of one sequence at about 600..2000 positions of context:
// the curve that prices a decode call shared by several slots (T = slots x rows each). Graph replay for
// T <= kGraphRows, eager above; fp16 and I8B32 dense projections. Needs IMP_TEST_MODEL_INKLING.
// Run: build-dev/test-bench --gtest_also_run_disabled_tests --gtest_filter='InklingRows.*'

#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../inkling_fixture.h"
#include "exec/inkling_forward.h"
#include "exec/inkling_kv_layout.h"
#include "exec/inkling_slab_layout.h"
#include "model/inkling_weights.h"

using namespace imp;
using namespace imp::inkling_test;

TEST(InklingRows, DISABLED_CallCostCurveBench) {
    const char* model = std::getenv("IMP_TEST_MODEL_INKLING");
    if (!model)
        GTEST_SKIP() << "IMP_TEST_MODEL_INKLING not set";
    Fixture& fx = fixture();
    if (!fx.loaded)
        ASSERT_TRUE(fx.load(model));
    const int H = fx.w.cfg.hidden, kPrompt = 600, kReps = 15, kMaxT = 16;
    InklingDense8 d8;
    ASSERT_TRUE(build_inkling_dense8(fx.w, fx.va, d8));
    cudaStream_t s = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess);
    std::vector<int32_t> ids(kPrompt);
    for (int i = 0; i < kPrompt; ++i)
        ids[static_cast<size_t>(i)] = 1000 + (i * 37) % 5000;
    int32_t* d_ids = nullptr;
    half *d_h = nullptr, *d_src = nullptr;
    ASSERT_EQ(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_h, static_cast<size_t>(kMaxT) * H * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_src, static_cast<size_t>(kMaxT) * H * sizeof(half)), cudaSuccess);
    cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    // Embedding rows of kMaxT distinct tokens: real activations, so the router picks realistic experts.
    for (int r = 0; r < kMaxT; ++r)
        cudaMemcpy(d_src + static_cast<size_t>(r) * H, fx.w.embed + static_cast<size_t>(3000 + 211 * r) * H,
                   H * sizeof(half), cudaMemcpyDeviceToDevice);
    cudaEvent_t a = nullptr, b = nullptr;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (const bool dense8 : {false, true}) {
        InklingForward f;
        ASSERT_TRUE(f.init(fx.w, fx.va, 1024, 8192));
        if (dense8)
            f.set_dense8(&d8);
        ASSERT_TRUE(f.forward(d_ids, kPrompt, nullptr, s));
        std::vector<int32_t> row_ids(kMaxT, 1234);
        for (const int T : {1, 2, 3, 4, 6, 8, 12, 16}) {
            std::vector<float> ms;
            for (int rep = 0; rep < kReps + 3; ++rep) {
                cudaMemcpyAsync(d_h, d_src, static_cast<size_t>(T) * H * sizeof(half),
                                cudaMemcpyDeviceToDevice, s);
                cudaEventRecord(a, s);
                ASSERT_TRUE(f.run(d_h, T, f.position(), s, row_ids.data()));
                cudaEventRecord(b, s);
                ASSERT_EQ(cudaEventSynchronize(b), cudaSuccess);
                float t = 0.0f;
                cudaEventElapsedTime(&t, a, b);
                if (rep >= 3)  // the first calls of a row count capture their graph
                    ms.push_back(t);
            }
            std::sort(ms.begin(), ms.end());
            std::printf("[rows] dense %s T=%2d: min %.3f ms, median %.3f ms, per row %.3f ms (ctx %d)\n",
                        dense8 ? "i8b32" : "fp16 ", T, ms.front(), ms[ms.size() / 2], ms[ms.size() / 2] / T,
                        f.position());
        }
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(d_ids);
    cudaFree(d_h);
    cudaFree(d_src);
    cudaStreamDestroy(s);
}

// Decode across slots: one run_peers call of N rows of N sequences (600..2000 positions each, one slab, one
// K/V pool, I8B32 dense projections) against N one-row run() calls, one per slot. Graph replay both ways.
TEST(InklingRows, DISABLED_SlotBatchCostBench) {
    const char* model = std::getenv("IMP_TEST_MODEL_INKLING");
    if (!model)
        GTEST_SKIP() << "IMP_TEST_MODEL_INKLING not set";
    Fixture& fx = fixture();
    if (!fx.loaded)
        ASSERT_TRUE(fx.load(model));
    const int H = fx.w.cfg.hidden, kSlots = 4, kPrompt = 600, kReps = 15, ctx = 8192;
    InklingDense8 d8;
    ASSERT_TRUE(build_inkling_dense8(fx.w, fx.va, d8));
    cudaStream_t s = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess);
    std::vector<void*> owned;
    const auto alloc = [&](size_t bytes) {
        void* d = nullptr;
        EXPECT_EQ(cudaMalloc(&d, bytes), cudaSuccess);
        cudaMemset(d, 0, bytes);
        owned.push_back(d);
        return d;
    };
    const InklingSlabLayout sl = inkling_slab_layout(fx.w.cfg, 1024);
    auto* slab = static_cast<std::byte*>(alloc(sl.slot_bytes * kSlots));
    cudaEvent_t a = nullptr, b = nullptr;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    {
        std::vector<InklingForward> f(kSlots);
        for (int i = 0; i < kSlots; ++i) {
            ASSERT_TRUE(f[static_cast<size_t>(i)].init(fx.w, fx.va, 1024, ctx, i ? &f[0] : nullptr, false,
                                                       slab + sl.slot_bytes * static_cast<size_t>(i)));
            f[static_cast<size_t>(i)].set_dense8(&d8);
        }
        const int nb = f[0].table_cap();
        const InklingKvLayout l = inkling_kv_apps(fx.w.cfg, false);
        const size_t KD = static_cast<size_t>(fx.w.cfg.n_kv_heads) * fx.w.cfg.head_dim;
        std::vector<half*> k, v;
        for (int i = 0; i < 2 * l.n_global; ++i)
            (i % 2 ? v : k)
                .push_back(static_cast<half*>(alloc(static_cast<size_t>(kSlots) * nb * 16 * KD * 2)));
        std::vector<int> tbl(static_cast<size_t>(kSlots) * nb);
        for (size_t i = 0; i < tbl.size(); ++i)
            tbl[i] = static_cast<int>(i);
        int* d_tbl = static_cast<int*>(alloc(tbl.size() * sizeof(int)));
        cudaMemcpy(d_tbl, tbl.data(), tbl.size() * sizeof(int), cudaMemcpyHostToDevice);
        int32_t* d_ids = static_cast<int32_t*>(alloc(kPrompt * sizeof(int32_t)));
        half* d_h = static_cast<half*>(alloc(static_cast<size_t>(kSlots) * H * sizeof(half)));
        half* d_src = static_cast<half*>(alloc(static_cast<size_t>(kSlots) * H * sizeof(half)));
        for (int r = 0; r < kSlots; ++r)
            cudaMemcpy(d_src + static_cast<size_t>(r) * H,
                       fx.w.embed + static_cast<size_t>(3000 + 211 * r) * H, H * sizeof(half),
                       cudaMemcpyDeviceToDevice);
        for (int i = 0; i < kSlots; ++i) {
            InklingForward& g = f[static_cast<size_t>(i)];
            ASSERT_TRUE(g.bind_kv(k, v));
            g.set_table(d_tbl + static_cast<size_t>(i) * nb, nb, s);
            std::vector<int32_t> ids(kPrompt);
            for (int j = 0; j < kPrompt; ++j)
                ids[static_cast<size_t>(j)] = 1000 + 30000 * i + (j * 37) % 5000;
            cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            ASSERT_TRUE(g.forward(d_ids, kPrompt, nullptr, s));
        }
        for (const int N : {2, 3, 4}) {
            std::vector<float> ms[2];
            for (int rep = 0; rep < kReps + 3; ++rep)
                for (int mode = 0; mode < 2; ++mode) {
                    std::vector<InklingForward*> p;
                    std::vector<half*> rows;
                    std::vector<int32_t> tok(static_cast<size_t>(N), 1234);
                    std::vector<int> pos;
                    for (int r = 0; r < N; ++r) {
                        p.push_back(&f[static_cast<size_t>(r)]);
                        rows.push_back(d_h + static_cast<size_t>(r) * H);
                        pos.push_back(f[static_cast<size_t>(r)].position());
                    }
                    cudaMemcpyAsync(d_h, d_src, static_cast<size_t>(N) * H * sizeof(half),
                                    cudaMemcpyDeviceToDevice, s);
                    cudaEventRecord(a, s);
                    if (mode == 0) {
                        ASSERT_TRUE(f[0].run_peers(rows, p, tok.data(), pos.data(), s));
                    } else {
                        for (int r = 0; r < N; ++r)
                            ASSERT_TRUE(p[static_cast<size_t>(r)]->run(rows[static_cast<size_t>(r)], 1,
                                                                       pos[static_cast<size_t>(r)], s,
                                                                       &tok[0]));
                    }
                    cudaEventRecord(b, s);
                    ASSERT_EQ(cudaEventSynchronize(b), cudaSuccess);
                    float t = 0.0f;
                    cudaEventElapsedTime(&t, a, b);
                    if (rep >= 3)
                        ms[mode].push_back(t);
                }
            for (auto& m : ms)
                std::sort(m.begin(), m.end());
            std::printf(
                "[slots] N=%d: one call of N sequences min %.3f median %.3f ms, N one-row calls min %.3f "
                "median %.3f ms (ctx %d)\n",
                N, ms[0].front(), ms[0][ms[0].size() / 2], ms[1].front(), ms[1][ms[1].size() / 2],
                f[0].position());
        }
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    for (void* d : owned)
        cudaFree(d);
    cudaStreamDestroy(s);
}
