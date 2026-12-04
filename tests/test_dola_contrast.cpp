// GPU test for the DoLa contrast kernel (compute/dola_contrast.cu) against a double CPU reference of HF
// transformers' _dola_select_contrast + _relative_top_filter (v4.49): JS in kl_div(log p, M) form, first
// argmax, mask below max + log(0.1).

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include "compute/dola_contrast.h"

#include <cmath>
#include <random>
#include <vector>

namespace imp {
namespace {

std::vector<double> log_softmax(const float* x, int V) {
    double mx = -1e300;
    for (int i = 0; i < V; ++i)
        mx = std::max(mx, static_cast<double>(x[i]));
    double s = 0.0;
    for (int i = 0; i < V; ++i)
        s += std::exp(x[i] - mx);
    std::vector<double> out(V);
    for (int i = 0; i < V; ++i)
        out[i] = x[i] - mx - std::log(s);
    return out;
}

struct Ref {
    int sel = 0;
    std::vector<double> out;  // -inf = masked
};

Ref reference(const std::vector<float>& fin, const std::vector<float>& prem, int C, int V) {
    const auto lf = log_softmax(fin.data(), V);
    Ref r;
    if (C > 1) {
        double best = -1.0;
        for (int c = 0; c < C; ++c) {
            const auto lc = log_softmax(prem.data() + (static_cast<size_t>(c) * V), V);
            double js = 0.0;
            for (int i = 0; i < V; ++i) {
                const double m = 0.5 * (std::exp(lf[i]) + std::exp(lc[i]));
                if (m > 0.0)
                    js += m * (std::log(m) - lf[i]) + m * (std::log(m) - lc[i]);
            }
            if (js > best) {
                best = js;
                r.sel = c;
            }
        }
    }
    const auto lp = log_softmax(prem.data() + (static_cast<size_t>(r.sel) * V), V);
    double mx = -1e300;
    for (int i = 0; i < V; ++i)
        mx = std::max(mx, lf[i]);
    r.out.resize(V);
    for (int i = 0; i < V; ++i)
        r.out[i] = lf[i] < mx + std::log(0.1) ? -INFINITY : lf[i] - lp[i];
    return r;
}

void run_case(int C, int V, unsigned seed, int planted) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> fin(V), prem(static_cast<size_t>(C) * V);
    for (auto& x : fin)
        x = nd(rng);
    for (int c = 0; c < C; ++c)
        for (int i = 0; i < V; ++i)  // candidates near the final row, one planted far away
            prem[(static_cast<size_t>(c) * V) + i] = c == planted ? nd(rng) : fin[i] + (0.1f * nd(rng));
    const Ref ref = reference(fin, prem, C, V);

    float *d_fin = nullptr, *d_prem = nullptr, *d_work = nullptr;
    int* d_sel = nullptr;
    ASSERT_EQ(cudaMalloc(&d_fin, V * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_prem, prem.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_work, 3 * (C + 1) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_sel, sizeof(int)), cudaSuccess);
    cudaMemcpy(d_fin, fin.data(), V * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_prem, prem.data(), prem.size() * sizeof(float), cudaMemcpyHostToDevice);
    dola_contrast(d_fin, d_prem, C, V, 0.1f, d_work, d_sel, nullptr);
    std::vector<float> out(V);
    int sel = -1;
    cudaMemcpy(out.data(), d_fin, V * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&sel, d_sel, sizeof(int), cudaMemcpyDeviceToHost);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaFree(d_fin);
    cudaFree(d_prem);
    cudaFree(d_work);
    cudaFree(d_sel);

    EXPECT_EQ(sel, ref.sel);
    if (C > 1 && planted >= 0)
        EXPECT_EQ(sel, planted);
    int kept = 0;
    for (int i = 0; i < V; ++i) {
        if (std::isinf(ref.out[i])) {
            EXPECT_LE(out[i], -1e29f) << i;
        } else {
            ++kept;
            EXPECT_NEAR(out[i], ref.out[i], 2e-4) << i;
        }
    }
    EXPECT_GE(kept, 1);
}

TEST(DolaContrast, SingleCandidateMatchesReference) { run_case(1, 4096, 1, -1); }

TEST(DolaContrast, PicksTheFarthestCandidate) { run_case(8, 32000, 2, 5); }

TEST(DolaContrast, WideVocabMatchesReference) { run_case(10, 151936, 3, 0); }

}  // namespace
}  // namespace imp
