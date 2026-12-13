// hc_read_decode / hc_write / hc_mix(out2) against the unfused Qwen4Exp gated-residual kernels:
// bit-identical outputs at n = 1 (Flash-Next shape hc=4, d=2560, lowrank=320) and refusal paths.

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/gated_residual.h"
#include "compute/gemm.h"
#include "core/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace imp;

namespace {

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { cudaMalloc(&p, bytes); }
    ~DevBuf() {
        if (p)
            cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

std::vector<__half> rand_half(size_t n, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-scale, scale);
    std::vector<__half> v(n);
    for (auto& e : v)
        e = __float2half(u(rng));
    return v;
}

void upload(DevBuf& b, const std::vector<__half>& v) {
    cudaMemcpy(b.p, v.data(), v.size() * sizeof(__half), cudaMemcpyHostToDevice);
}

std::vector<uint16_t> download(const DevBuf& b, size_t n) {
    std::vector<uint16_t> v(n);
    cudaMemcpy(v.data(), b.p, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    return v;
}

Tensor t2(const DevBuf& b, int64_t r, int64_t c) {
    const int64_t s[2] = {r, c};
    return Tensor(b.p, QType::F16, 2, s, true);
}

void check_read(int hc, int d, int lowrank, bool with_inject, bool prefetch = false) {
    const int K = hc * d;
    const float eps = 1e-6f;
    DevBuf x(K * 2), w(K * 2), down(static_cast<size_t>(lowrank) * K * 2),
        inj_w(static_cast<size_t>(hc) * K * 2);
    DevBuf normed_ref(K * 2), low_ref(lowrank * 2), inj_ref(hc * 2);
    DevBuf normed(K * 2), low(lowrank * 2), inj(hc * 2);
    upload(x, rand_half(K, 2.0f, 1));
    upload(w, rand_half(K, 0.5f, 2));
    upload(down, rand_half(static_cast<size_t>(lowrank) * K, 0.02f, 3));
    upload(inj_w, rand_half(static_cast<size_t>(hc) * K, 0.02f, 4));
    cudaMemset(inj_ref.p, 0, hc * 2);
    cudaMemset(inj.p, 0, hc * 2);

    const int64_t w_shape[1] = {K};
    Tensor tx = t2(x, 1, K), tw(w.p, QType::F16, 1, w_shape, true), tdown = t2(down, lowrank, K),
           tinj_w = t2(inj_w, hc, K);
    Tensor tn_ref = t2(normed_ref, 1, K), tl_ref = t2(low_ref, 1, lowrank), ti_ref = t2(inj_ref, 1, hc);
    Tensor tn = t2(normed, 1, K), tl = t2(low, 1, lowrank), ti = t2(inj, 1, hc);

    hc_grouped_rmsnorm(tx, tw, tn_ref, hc, d, eps, nullptr);
    gemm(tn_ref, tdown, tl_ref, 1.0f, 0.0f, nullptr);
    hc_silu_div(tl_ref, hc, nullptr);
    if (with_inject) {
        gemm(tn_ref, tinj_w, ti_ref, 1.0f, 0.0f, nullptr);
        hc_inject_weights(ti_ref, hc, nullptr);
    }
    ASSERT_TRUE(hc_read_decode(tx, tw, tdown, with_inject ? &tinj_w : nullptr, tn, tl, ti, hc, d, eps,
                               nullptr, prefetch ? &tdown : nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(download(normed, K), download(normed_ref, K));
    EXPECT_EQ(download(low, lowrank), download(low_ref, lowrank));
    EXPECT_EQ(download(inj, hc), download(inj_ref, hc));
}

}  // namespace

TEST(GatedResidualDecode, ReadBitIdenticalFlashNextShape) { check_read(4, 2560, 320, true); }

TEST(GatedResidualDecode, ReadBitIdenticalNoInject) { check_read(4, 2560, 320, false); }

TEST(GatedResidualDecode, ReadBitIdenticalSmallShape) { check_read(2, 1024, 64, true); }

// Qwen4-35B-A3B (256 + 4 rows); 61 + 2 rows leave a one-row tail block.
TEST(GatedResidualDecode, ReadBitIdenticalQwen4Shape) { check_read(4, 2048, 256, true); }

// The L2 prefetch of the next kernel's weights changes no bit.
TEST(GatedResidualDecode, ReadBitIdenticalQwen4ShapeWithPrefetch) { check_read(4, 2048, 256, true, true); }

TEST(GatedResidualDecode, ReadBitIdenticalOddRowTail) { check_read(2, 1024, 61, true); }

TEST(GatedResidualDecode, ReadRefusesUnsupported) {
    const int hc = 4, d = 2560, K = hc * d, lowrank = 320;
    DevBuf x(2 * K * 2), w(K * 2), down(static_cast<size_t>(lowrank) * K * 2), o(2 * K * 2),
        l(2 * lowrank * 2), i(2 * hc * 2);
    const int64_t w_shape[1] = {K};
    Tensor tw(w.p, QType::F16, 1, w_shape, true), tdown = t2(down, lowrank, K);
    Tensor tx2 = t2(x, 2, K), tn = t2(o, 2, K), tl = t2(l, 2, lowrank), ti = t2(i, 2, hc);
    EXPECT_FALSE(hc_read_decode(tx2, tw, tdown, nullptr, tn, tl, ti, hc, d, 1e-6f, nullptr));  // n = 2
    Tensor tx1 = t2(x, 1, K);
    EXPECT_FALSE(hc_read_decode(tx1, tw, tdown, nullptr, tn, tl, ti, 9, K / 9, 1e-6f, nullptr));  // hc > 8
}

TEST(GatedResidualDecode, WriteAndMixMatchUnfused) {
    const int n = 3, hc = 4, d = 2560, K = hc * d;
    DevBuf hid_ref(n * K * 2), hid(n * K * 2), h(n * d * 2), mixed(n * d * 2), inj(n * hc * 2),
        out(n * d * 2);
    const auto hid0 = rand_half(static_cast<size_t>(n) * K, 1.0f, 5);
    upload(hid_ref, hid0);
    upload(hid, hid0);
    upload(h, rand_half(static_cast<size_t>(n) * d, 1.0f, 6));
    upload(mixed, rand_half(static_cast<size_t>(n) * d, 1.0f, 7));
    upload(inj, rand_half(static_cast<size_t>(n) * hc, 2.0f, 8));
    Tensor thr = t2(hid_ref, n, K), th = t2(hid, n, K), tH = t2(h, n, d), tm = t2(mixed, n, d),
           ti = t2(inj, n, hc), to = t2(out, n, d);
    hc_sub(tH, tm, to, nullptr);
    hc_inject_add(thr, to, ti, hc, d, nullptr);
    hc_write(th, tH, tm, ti, hc, d, nullptr);

    DevBuf mixw(n * K * 2), normed(n * K * 2), m1(n * d * 2), m2(n * d * 2);
    upload(mixw, rand_half(static_cast<size_t>(n) * K, 3.0f, 9));
    upload(normed, rand_half(static_cast<size_t>(n) * K, 1.0f, 10));
    Tensor tmw = t2(mixw, n, K), tno = t2(normed, n, K), tm1 = t2(m1, n, d), tm2 = t2(m2, n, d);
    hc_mix(tmw, tno, tm1, hc, d, nullptr, &tm2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(download(hid, static_cast<size_t>(n) * K), download(hid_ref, static_cast<size_t>(n) * K));
    EXPECT_EQ(download(m2, static_cast<size_t>(n) * d), download(m1, static_cast<size_t>(n) * d));
}

namespace {

float h2f(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half2float(__half(r));
}

// Max |a - b| over max |ref|.
float rel_max_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& ref) {
    float dmax = 0.0f, rmax = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dmax = std::max(dmax, std::fabs(h2f(a[i]) - h2f(ref[i])));
        rmax = std::max(rmax, std::fabs(h2f(ref[i])));
    }
    return rmax > 0.0f ? dmax / rmax : dmax;
}

void check_up_mix_decode(int d, int lowrank) {
    const int hc = 4, K = hc * d;
    DevBuf low(lowrank * 2), up(static_cast<size_t>(K) * lowrank * 2), normed(K * 2), mixw(K * 2);
    DevBuf ref(d * 2), ref2(d * 2), out(d * 2), out2(d * 2);
    upload(low, rand_half(lowrank, 1.0f, 11));
    upload(up, rand_half(static_cast<size_t>(K) * lowrank, 0.1f, 12));
    upload(normed, rand_half(K, 2.0f, 13));
    Tensor tl = t2(low, 1, lowrank), tu = t2(up, K, lowrank), tn = t2(normed, 1, K), tmw = t2(mixw, 1, K);
    Tensor tr = t2(ref, 1, d), tr2 = t2(ref2, 1, d), to = t2(out, 1, d), to2 = t2(out2, 1, d);
    gemm(tl, tu, tmw, 1.0f, 0.0f, nullptr);
    hc_mix(tmw, tn, tr, hc, d, nullptr, &tr2);
    ASSERT_TRUE(hc_up_mix_decode(tl, tu, tn, to, hc, d, nullptr, &to2));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(download(out, d), download(ref, d));
    EXPECT_EQ(download(out2, d), download(ref, d));
}

}  // namespace

TEST(GatedResidualDecode, UpMixBitIdenticalQwen4Shape) { check_up_mix_decode(2048, 256); }

TEST(GatedResidualDecode, UpMixBitIdenticalFlashNextShape) { check_up_mix_decode(2560, 320); }

// Prefill rows: normed bit-identical to hc_grouped_rmsnorm, inj within FP16 rounding of the GEMM path.
TEST(GatedResidualPrefill, NormInjectMatchesUnfused) {
    for (const auto& [d, n] :
         {std::pair{2048, 37}, std::pair{2560, 37}, std::pair{2048, 600}}) {  // 1 and 4 rows per block
        const int hc = 4, K = hc * d;
        const float eps = 1e-6f;
        DevBuf x(static_cast<size_t>(n) * K * 2), w(K * 2), inj_w(static_cast<size_t>(hc) * K * 2);
        DevBuf nr(static_cast<size_t>(n) * K * 2), ir(n * hc * 2), no(static_cast<size_t>(n) * K * 2),
            io(n * hc * 2);
        upload(x, rand_half(static_cast<size_t>(n) * K, 2.0f, 21));
        upload(w, rand_half(K, 0.5f, 22));
        upload(inj_w, rand_half(static_cast<size_t>(hc) * K, 0.02f, 23));
        const int64_t w_shape[1] = {K};
        Tensor tx = t2(x, n, K), tw(w.p, QType::F16, 1, w_shape, true), tiw = t2(inj_w, hc, K);
        Tensor tnr = t2(nr, n, K), tir = t2(ir, n, hc), tno = t2(no, n, K), tio = t2(io, n, hc);
        hc_grouped_rmsnorm(tx, tw, tnr, hc, d, eps, nullptr);
        gemm(tnr, tiw, tir, 1.0f, 0.0f, nullptr);
        hc_inject_weights(tir, hc, nullptr);
        ASSERT_TRUE(hc_norm_inject(tx, tw, &tiw, tno, tio, hc, d, eps, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(download(no, static_cast<size_t>(n) * K), download(nr, static_cast<size_t>(n) * K))
            << d << " n=" << n;
        EXPECT_LT(rel_max_diff(download(io, n * hc), download(ir, n * hc)), 2e-3f) << d;
        // No inject: normed only.
        ASSERT_TRUE(hc_norm_inject(tx, tw, nullptr, tno, tio, hc, d, eps, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(download(no, static_cast<size_t>(n) * K), download(nr, static_cast<size_t>(n) * K))
            << d << " n=" << n;

        // hc_write first: x and normed bit-identical to hc_write + hc_grouped_rmsnorm.
        DevBuf x2(static_cast<size_t>(n) * K * 2), h(static_cast<size_t>(n) * d * 2),
            mixed(static_cast<size_t>(n) * d * 2), g(n * hc * 2), g2(n * hc * 2);
        const auto x0 = rand_half(static_cast<size_t>(n) * K, 2.0f, 24);
        upload(x, x0);
        upload(x2, x0);
        upload(h, rand_half(static_cast<size_t>(n) * d, 1.0f, 25));
        upload(mixed, rand_half(static_cast<size_t>(n) * d, 1.0f, 26));
        const auto g0 = rand_half(static_cast<size_t>(n) * hc, 2.0f, 27);
        upload(g, g0);
        upload(g2, g0);
        Tensor tx2 = t2(x2, n, K), th = t2(h, n, d), tm = t2(mixed, n, d), tg = t2(g, n, hc),
               tg2 = t2(g2, n, hc);
        hc_write(tx, th, tm, tg, hc, d, nullptr);
        hc_grouped_rmsnorm(tx, tw, tnr, hc, d, eps, nullptr);
        ASSERT_TRUE(hc_norm_inject(tx2, tw, &tiw, tno, tg2, hc, d, eps, nullptr, &th, &tm));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(download(x2, static_cast<size_t>(n) * K), download(x, static_cast<size_t>(n) * K)) << d;
        EXPECT_EQ(download(no, static_cast<size_t>(n) * K), download(nr, static_cast<size_t>(n) * K))
            << d << " n=" << n;
        EXPECT_FALSE(
            hc_norm_inject(tx2, tw, nullptr, tno, tg2, hc, d, eps, nullptr, &th, &tm));  // needs inject
    }
}

// Prefill rows: up GEMM + mix against gemm + hc_mix (FP32 accumulate), every row count class.
TEST(GatedResidualPrefill, UpMixMatchesUnfused) {
    const int hc = 4, d = 2048, lowrank = 256, K = hc * d;
    for (const int n : {2, 64, 131}) {
        DevBuf low(static_cast<size_t>(n) * lowrank * 2), up(static_cast<size_t>(K) * lowrank * 2),
            normed(static_cast<size_t>(n) * K * 2), mixw(static_cast<size_t>(n) * K * 2);
        DevBuf ref(static_cast<size_t>(n) * d * 2), out(static_cast<size_t>(n) * d * 2),
            out2(static_cast<size_t>(n) * d * 2);
        upload(low, rand_half(static_cast<size_t>(n) * lowrank, 1.0f, 31));
        upload(up, rand_half(static_cast<size_t>(K) * lowrank, 0.1f, 32));
        upload(normed, rand_half(static_cast<size_t>(n) * K, 2.0f, 33));
        Tensor tl = t2(low, n, lowrank), tu = t2(up, K, lowrank), tn = t2(normed, n, K), tmw = t2(mixw, n, K);
        Tensor tr = t2(ref, n, d), to = t2(out, n, d), to2 = t2(out2, n, d);
        gemm(tl, tu, tmw, 1.0f, 0.0f, nullptr);
        hc_mix(tmw, tn, tr, hc, d, nullptr);
        ASSERT_TRUE(hc_up_mix(tl, tu, tn, to, hc, d, nullptr, &to2));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto o = download(out, static_cast<size_t>(n) * d);
        EXPECT_LT(rel_max_diff(o, download(ref, static_cast<size_t>(n) * d)), 2e-3f) << n;
        EXPECT_EQ(download(out2, static_cast<size_t>(n) * d), o) << n;
    }
    DevBuf b(64);
    Tensor bad = t2(b, 2, 100);  // lowrank % 64
    Tensor up_bad = t2(b, K, 100);
    Tensor o = t2(b, 2, d);
    EXPECT_FALSE(hc_up_mix(bad, up_bad, o, o, hc, d, nullptr));
}
