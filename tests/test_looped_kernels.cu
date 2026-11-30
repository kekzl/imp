// Looped Qwen3.8 hook kernels against a double-precision CPU transcription of the reference
// (vllm_looped_qwen38/layers.py PreFoldedWorkspaceEntry / PreFoldedCrossPassMixer, loop_guards.py
// outlier_guarded_loopcd_hidden at outlier threshold 0, thinking on).
#include <gtest/gtest.h>
#include "compute/looped_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <random>
#include <vector>

namespace imp {
namespace {

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t bytes) { EXPECT_EQ(cudaMalloc(&p, bytes), cudaSuccess); }
    ~Dev() { cudaFree(p); }
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

std::vector<float> rnd(size_t n, float scale, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v)
        x = d(g);
    return v;
}

std::vector<half> to_half(const std::vector<float>& v) {
    std::vector<half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        h[i] = __float2half(v[i]);
    return h;
}

std::vector<float> from_half(const std::vector<half>& h) {
    std::vector<float> v(h.size());
    for (size_t i = 0; i < h.size(); ++i)
        v[i] = __half2float(h[i]);
    return v;
}

template <class T>
void up(const Dev& d, const std::vector<T>& v) {
    ASSERT_EQ(cudaMemcpy(d.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
}

// B [d, r] -> Bt [r, d], the device layout.
std::vector<float> transpose(const std::vector<float>& b, int d, int r) {
    std::vector<float> t(b.size());
    for (int c = 0; c < d; ++c)
        for (int j = 0; j < r; ++j)
            t[(static_cast<size_t>(j) * d) + c] = b[(static_cast<size_t>(c) * r) + j];
    return t;
}

double rms(const double* x, int d, double eps) {
    double s = 0;
    for (int i = 0; i < d; ++i)
        s += x[i] * x[i];
    return std::sqrt((s / d) + eps);
}

// Max |gpu - ref| relative to max |ref|.
double rel_err(const std::vector<float>& gpu, const std::vector<double>& ref) {
    double mx = 0, ma = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::abs(gpu[i] - ref[i]));
        ma = std::max(ma, std::abs(ref[i]));
    }
    return mx / ma;
}

class LoopedKernels : public ::testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(LoopedKernels, EntryMatchesReference) {
    const auto [n, d, r] = GetParam();
    const auto a = rnd(static_cast<size_t>(n) * d, 1.0f, 1), s = rnd(static_cast<size_t>(n) * d, 2.0f, 2);
    const auto ws = rnd(d, 0.2f, 3), wa = rnd(d, 0.2f, 4);
    const auto A = rnd(static_cast<size_t>(r) * 2 * d, 0.02f, 5),
               B = rnd(static_cast<size_t>(d) * r, 0.05f, 6);
    const auto gs = rnd(d, 0.3f, 7), gm = rnd(d, 0.3f, 8);
    const auto ah = to_half(a), sh = to_half(s);
    Dev da(ah.size() * 2), ds(sh.size() * 2), dws(d * 4), dwa(d * 4), dA(A.size() * 4), dB(B.size() * 4),
        dgs(d * 4), dgm(d * 4), dout(ah.size() * 2), dscr(looped_scratch_floats(n, d, r) * 4);
    up(da, ah), up(ds, sh), up(dws, ws), up(dwa, wa), up(dA, A), up(dB, transpose(B, d, r)), up(dgs, gs),
        up(dgm, gm);
    const LoopedScratch scr = looped_scratch_carve(dscr.as<float>(), n, d, r);
    LoopedEntryArgs args{da.as<half>(),
                         ds.as<half>(),
                         dws.as<float>(),
                         dwa.as<float>(),
                         dA.as<float>(),
                         dB.as<float>(),
                         dgs.as<float>(),
                         dgm.as<float>(),
                         n,
                         d,
                         r,
                         dout.as<half>()};
    looped_entry(args, scr, nullptr);
    std::vector<half> oh(ah.size());
    ASSERT_EQ(cudaMemcpy(oh.data(), dout.p, oh.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);

    std::vector<double> ref(oh.size());
    for (int i = 0; i < n; ++i) {
        std::vector<double> af(d), sf(d), ns(d), na(d), cat(2 * d), t(r, 0.0);
        for (int c = 0; c < d; ++c) {
            af[c] = __half2float(ah[(static_cast<size_t>(i) * d) + c]);
            sf[c] = __half2float(sh[(static_cast<size_t>(i) * d) + c]);
        }
        const double rs = rms(sf.data(), d, 1e-5), ra = rms(af.data(), d, 1e-5);
        for (int c = 0; c < d; ++c) {
            ns[c] = sf[c] / rs * ws[c];
            na[c] = af[c] / ra * wa[c];
            cat[c] = ns[c], cat[d + c] = na[c];
        }
        const double scale = rms(af.data(), d, 1e-6) / rms(ns.data(), d, 1e-6);
        for (int j = 0; j < r; ++j)
            for (int k = 0; k < 2 * d; ++k)
                t[j] += cat[k] * A[(static_cast<size_t>(j) * 2 * d) + k];
        for (int c = 0; c < d; ++c) {
            double delta = 0;
            for (int j = 0; j < r; ++j)
                delta += t[j] * B[(static_cast<size_t>(c) * r) + j];
            ref[(static_cast<size_t>(i) * d) + c] = af[c] + gs[c] * (ns[c] * scale - af[c]) + gm[c] * delta;
        }
    }
    EXPECT_LT(rel_err(from_half(oh), ref), 2e-3) << "n=" << n << " d=" << d << " r=" << r;
}

TEST_P(LoopedKernels, MixerMatchesReference) {
    const auto [n, d, r] = GetParam();
    const auto x = rnd(static_cast<size_t>(n) * d, 1.0f, 11), m = rnd(static_cast<size_t>(n) * d, 3.0f, 12);
    const auto w = rnd(d, 0.2f, 13), A = rnd(static_cast<size_t>(r) * d, 0.02f, 14);
    const auto B = rnd(static_cast<size_t>(d) * r, 0.05f, 15), g = rnd(d, 0.3f, 16), dk = rnd(d, 0.1f, 17);
    const auto xh = to_half(x), mh = to_half(m);
    Dev dx(xh.size() * 2), dm(mh.size() * 2), dw(d * 4), dA(A.size() * 4), dB(B.size() * 4), dg(d * 4),
        ddk(d * 4), dscr(looped_scratch_floats(n, d, r) * 4);
    up(dx, xh), up(dm, mh), up(dw, w), up(dA, A), up(dB, transpose(B, d, r)), up(dg, g), up(ddk, dk);
    const LoopedScratch scr = looped_scratch_carve(dscr.as<float>(), n, d, r);
    LoopedMixerArgs args{dx.as<half>(),
                         dm.as<half>(),
                         dw.as<float>(),
                         dA.as<float>(),
                         dB.as<float>(),
                         dg.as<float>(),
                         ddk.as<float>(),
                         n,
                         d,
                         r};
    looped_mixer(args, scr, nullptr);
    std::vector<half> oh(xh.size());
    ASSERT_EQ(cudaMemcpy(oh.data(), dx.p, oh.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);

    std::vector<double> ref(oh.size());
    for (int i = 0; i < n; ++i) {
        std::vector<double> mf(d), u(d), t(r, 0.0);
        for (int c = 0; c < d; ++c)
            mf[c] = __half2float(mh[(static_cast<size_t>(i) * d) + c]);
        const double rm = rms(mf.data(), d, 1e-5);
        for (int c = 0; c < d; ++c)
            u[c] = mf[c] / rm * w[c];
        for (int j = 0; j < r; ++j)
            for (int k = 0; k < d; ++k)
                t[j] += u[k] * A[(static_cast<size_t>(j) * d) + k];
        for (int c = 0; c < d; ++c) {
            double delta = 0;
            for (int j = 0; j < r; ++j)
                delta += t[j] * B[(static_cast<size_t>(c) * r) + j];
            const double xv = __half2float(xh[(static_cast<size_t>(i) * d) + c]);
            ref[(static_cast<size_t>(i) * d) + c] = xv + dk[c] * xv + g[c] * delta;
        }
    }
    EXPECT_LT(rel_err(from_half(oh), ref), 2e-3) << "n=" << n << " d=" << d << " r=" << r;
}

TEST_P(LoopedKernels, LoopCdMatchesReference) {
    const auto [n, d, r] = GetParam();
    (void)r;
    const auto m = rnd(static_cast<size_t>(n) * d, 2.0f, 21),
               ref_in = rnd(static_cast<size_t>(n) * d, 2.0f, 22);
    const auto mh = to_half(m), rh = to_half(ref_in);
    Dev dm(mh.size() * 2), dr(rh.size() * 2);
    up(dm, mh), up(dr, rh);
    looped_cd(dm.as<half>(), dr.as<half>(), 0.15f, n, d, nullptr);
    std::vector<half> oh(mh.size());
    ASSERT_EQ(cudaMemcpy(oh.data(), dm.p, oh.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<double> ref(oh.size());
    for (int i = 0; i < n; ++i) {
        std::vector<double> mf(d), hf(d);
        for (int c = 0; c < d; ++c) {
            const size_t o = (static_cast<size_t>(i) * d) + c;
            mf[c] = __half2float(mh[o]);
            hf[c] = mf[c] + 0.15 * (mf[c] - static_cast<double>(__half2float(rh[o])));
        }
        const double scale = rms(mf.data(), d, 1e-6) / rms(hf.data(), d, 1e-6);
        for (int c = 0; c < d; ++c)
            ref[(static_cast<size_t>(i) * d) + c] = hf[c] * scale;
    }
    EXPECT_LT(rel_err(from_half(oh), ref), 2e-3) << "n=" << n << " d=" << d;
}

// Qwen3.8-27B width (5120, rank 128) at decode rows 1 / 9 (past one 8-row block) and a small prefill shape.
INSTANTIATE_TEST_SUITE_P(Shapes, LoopedKernels,
                         ::testing::Values(std::make_tuple(1, 5120, 128), std::make_tuple(9, 5120, 128),
                                           std::make_tuple(37, 640, 16)));

}  // namespace
}  // namespace imp
