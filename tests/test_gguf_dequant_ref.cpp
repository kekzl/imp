// TEST_AUDIT(retired) Phase 2.6 risk #8: every GGUF dequant kernel + dp4a/MMVQ GEMVs vs the
// format-derived fp64 reference in gguf_format_ref.h - the class-A anchor (test_mmvq.cpp
// compares imp's MMVQ against imp's dp4a, a class-B tautology). Six formats had no reference
// until AUDIT_ARCH_2026 D-5; Q3_K turned out to read the wrong high-bit plane in both kernels.
// Independence: gguf_format_ref.h owns both halves; edge cases (d=0, all-63/all-0 6-bit
// scales, max-magnitude scale halfs, NaN d-half) come from its ScaleMode set, hard no-NaN/Inf
// guard.
// Tolerances (per path, audit SS4 policy): dequant kernel (fp32 compute, one f16 round) <=
// 1e-3 rel; fp16-dequant GEMV (fp32 dot, fp64-vs-fp32 error + f16 round) <= 1e-2 rel; dp4a/
// MMVQ GEMV (also Q8_1-quantizes activations, ~0.4% RMS/elem, does not fully average) <=
// 2.5e-2 rel, measured and printed per test.

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "compute/gemm.h"
#include "compute/gemv_dp4a_rows.h"
#include "compute/ggml_mmvq.h"
#include "compute/gemm_q8_0_dense.h"
#include "compute/gemm_q4k.h"
#include "quant/dequant_gpu.h"
#include "gguf_format_ref.h"

namespace imp {
namespace {

using namespace gguf_ref;  // Lcg, ScaleMode, ref_dequant_*, build_*, kFormats, format_spec

// -----------------------------------------------------------------------------
// GPU helpers
// -----------------------------------------------------------------------------
void* to_device(const std::vector<uint8_t>& h) {
    void* d = nullptr;
    cudaMalloc(&d, h.size());
    cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice);
    return d;
}

half* random_x(int K, Lcg& g, std::vector<half>& host) {
    host.resize(K);
    for (int i = 0; i < K; ++i)
        host[i] = __float2half(g.unit() * 2.0f);  // ~[-2,2]
    half* d = nullptr;
    cudaMalloc(&d, K * sizeof(half));
    cudaMemcpy(d, host.data(), K * sizeof(half), cudaMemcpyHostToDevice);
    return d;
}

bool any_nan_inf(const std::vector<half>& v) {
    for (half h : v) {
        float f = __half2float(h);
        if (std::isnan(f) || std::isinf(f))
            return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// (1) DEQUANT KERNEL vs fp64 reference. Tolerance: f16-rounding only (1e-3 rel).
// -----------------------------------------------------------------------------
void check_dequant(const char* name, QType qt, int N, int K, ScaleMode mode, double rel_tol,
                   int dst_off = 0) {
    Lcg g(0xC0FFEEu + static_cast<uint32_t>(qt) * 131 + mode * 977);
    std::vector<uint8_t> buf;
    format_spec(qt).build(buf, N, K, g, mode);

    void* dW = to_device(buf);
    half* dOut = nullptr;
    cudaMalloc(&dOut, ((size_t)N * K + dst_off) * sizeof(half));
    dequant_gpu(dW, dOut + dst_off, qt, N, K, nullptr);
    cudaDeviceSynchronize();

    std::vector<half> hOut((size_t)N * K);
    cudaMemcpy(hOut.data(), dOut + dst_off, (size_t)N * K * sizeof(half), cudaMemcpyDeviceToHost);

    std::vector<double> ref;
    ref_dequant_all(buf, N, K, qt, ref);

    // No-NaN/Inf guard: NORMAL/ZERO_D weights can never overflow f16, so GPU output must be
    // all-finite. MAXMAG (d=65504 * full quant range) DELIBERATELY overflows f16 - there a finite
    // output would be WRONG; checks GPU is non-finite exactly where the fp64 reference is.
    // NAN_D injects a NaN scale half: only asserts no crash/UB, no compare.
    if (mode == NORMAL || mode == ZERO_D) {
        ASSERT_FALSE(any_nan_inf(hOut)) << name << ": dequant produced NaN/Inf on finite weights";
    }

    double max_rel = 0.0, max_abs = 0.0;
    int worst = 0;
    int classify_mismatch = 0;
    for (size_t i = 0; i < hOut.size(); ++i) {
        double r = ref[i];
        double g16 = static_cast<double>(__half2float(hOut[i]));
        // Round the fp64 reference to f16 the same way the kernel rounds, so we
        // only measure arithmetic divergence, not the unavoidable f16 step.
        float r16f = float2half_then_float(static_cast<float>(r));
        double r16 = static_cast<double>(r16f);
        bool g_fin = std::isfinite(g16);
        bool r_fin = std::isfinite(r16);
        if (mode == NAN_D)
            continue;  // reference NaN — characterize only, no metric/classify
        if (g_fin != r_fin) {
            ++classify_mismatch;  // GPU and ref disagree on finite/overflow
            continue;
        }
        if (!g_fin)
            continue;  // both overflowed identically (MAXMAG): correct
        double a = std::fabs(g16 - r16);
        double rel = std::fabs(r16) > 1e-4 ? a / std::fabs(r16) : a;
        if (rel > max_rel) {
            max_rel = rel;
            max_abs = a;
            worst = static_cast<int>(i);
        }
    }
    printf(
        "[dequant %-6s mode=%d] N=%d K=%d max_rel=%.3e max_abs=%.3e classify_mismatch=%d (idx=%d "
        "gpu=%.5f ref=%.5f)\n",
        name, mode, N, K, max_rel, max_abs, classify_mismatch, worst, __half2float(hOut[worst]), ref[worst]);

    if (mode != NAN_D) {
        EXPECT_EQ(classify_mismatch, 0)
            << name << " mode=" << mode << ": GPU/ref disagree on f16 overflow classification";
        EXPECT_LT(max_rel, rel_tol) << name << " mode=" << mode << ": dequant rel error too large";
    }

    cudaFree(dW);
    cudaFree(dOut);
}

// -----------------------------------------------------------------------------
// fp64 reference GEMV: y[r] = sum_k dequant(W)[r,k] * (f16)x[k].
// -----------------------------------------------------------------------------
void ref_gemv(const std::vector<double>& wref, const std::vector<half>& x, int N, int K,
              std::vector<double>& y) {
    y.assign(N, 0.0);
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k)
            acc += wref[(size_t)r * K + k] * static_cast<double>(__half2float(x[k]));
        y[r] = acc;
    }
}

struct GemvStats {
    double max_rel_scaled;  // max |gpu-ref| / rms(ref)  — cancellation-robust
    double rms_rel;         // sqrt(mean(err^2)) / rms(ref)
    double max_abs;
    double ref_rms;
    int worst;
};

// Per-element relative error is the wrong metric for a dot product: sign cancellation drives
// some ref outputs near 0, where absolute noise explodes the ratio (measured 5x-30x on the
// q8_1 path). Normalize by rms(ref) instead - error relative to a typical output magnitude,
// which is what matters for argmax/softmax downstream.
GemvStats gemv_eval(const std::vector<half>& gpu, const std::vector<double>& ref) {
    GemvStats s{};
    double sum_sq = 0.0, sum_err_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i)
        sum_sq += ref[i] * ref[i];
    double ref_rms = std::sqrt(sum_sq / ref.size());
    double inv = ref_rms > 1e-9 ? 1.0 / ref_rms : 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double gf = static_cast<double>(__half2float(gpu[i]));
        double a = std::fabs(gf - ref[i]);
        sum_err_sq += a * a;
        double rel = a * inv;
        if (rel > s.max_rel_scaled) {
            s.max_rel_scaled = rel;
            s.max_abs = a;
            s.worst = static_cast<int>(i);
        }
    }
    s.rms_rel = std::sqrt(sum_err_sq / ref.size()) * inv;
    s.ref_rms = ref_rms;
    return s;
}

}  // namespace

// TYPED_TEST over GGUF block formats (R8): one shared skeleton (build synthetic blocks, run
// dequant_gpu, compare to fp64 ref over 4 scale modes) dispatches on QType; only the
// per-format fp64 reference differs and stays in its own function.
namespace {
template <QType QT>
struct QTypeTag {
    static constexpr QType value = QT;
};

template <typename T>
class GgufDequant : public ::testing::Test {};

}  // namespace

// Every QType dequant_gpu_supported() accepts; six (Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q8_K)
// shipped with no numerical check at any level until AUDIT_ARCH_2026 D-5.
// DequantSupportedFormatsAllHaveAReference fails if a seventh is ever accepted with none.
using GgufDequantFormats = ::testing::Types<
    QTypeTag<QType::Q8_0>, QTypeTag<QType::Q4_0>, QTypeTag<QType::Q4_1>, QTypeTag<QType::Q5_0>,
    QTypeTag<QType::Q5_1>, QTypeTag<QType::Q2_K>, QTypeTag<QType::Q3_K>, QTypeTag<QType::Q4_K>,
    QTypeTag<QType::Q5_K>, QTypeTag<QType::Q6_K>, QTypeTag<QType::Q8_K>, QTypeTag<QType::IQ4_NL>,
    QTypeTag<QType::IQ4_XS>, QTypeTag<QType::IQ3_S>>;

inline const char* qtype_name(QType qt) { return format_spec(qt).name; }

TYPED_TEST_SUITE(GgufDequant, GgufDequantFormats);

TYPED_TEST(GgufDequant, AllScaleModes) {
    constexpr QType qt = TypeParam::value;
    const char* name = qtype_name(qt);
    // K=512 covers both layouts: 16 blocks/row for the 32-block formats and
    // 2 super-blocks/row for the 256-block K-quants. N chosen non-round so a
    // row-stride bug surfaces.
    check_dequant(name, qt, 37, 512, NORMAL, 1e-3);
    check_dequant(name, qt, 16, 256, ZERO_D, 1e-3);
    check_dequant(name, qt, 16, 256, MAXMAG, 1e-3);
    check_dequant(name, qt, 8, 256, NAN_D, 1e-3);  // no-crash / UB guard
}

// Q3_K / Q4_K / Q5_K run 8 super-blocks per CTA with uint4 stores: 74 blocks leave a 2-block tail
// CTA, a 2-B offset dst takes the element kernel.
TEST(GgufDequantKQuants, TailCtaAndUnalignedDst) {
    for (QType qt : {QType::Q3_K, QType::Q4_K, QType::Q5_K}) {
        check_dequant(qtype_name(qt), qt, 37, 512, NORMAL, 1e-3, 8);
        check_dequant(qtype_name(qt), qt, 37, 512, NORMAL, 1e-3, 1);
    }
}

// Two-way: the typed suite covers exactly the formats dequant_gpu serves. A format with no
// reference is how six shipped unchecked (D-5); a reference for a format the loader no
// longer accepts is dead test weight. Both directions fail here.
TEST(GgufDequantCoverage, EverySupportedFormatHasAReference) {
    // Every wire-stable QType, whether or not imp dequantizes it.
    const QType kAllWireTypes[] = {QType::F32,    QType::F16,   QType::Q4_0, QType::Q4_1, QType::Q5_0,
                                   QType::Q5_1,   QType::Q8_0,  QType::Q8_1, QType::Q2_K, QType::Q3_K,
                                   QType::Q4_K,   QType::Q5_K,  QType::Q6_K, QType::Q8_K, QType::IQ4_NL,
                                   QType::IQ4_XS, QType::IQ3_S, QType::BF16, QType::MXFP4};
    for (QType qt : kAllWireTypes) {
        bool has_ref = false;
        for (const FormatSpec& f : kFormats)
            if (f.qt == qt)
                has_ref = true;
        EXPECT_EQ(dequant_gpu_supported(qt), has_ref)
            << "QType " << static_cast<unsigned>(qt)
            << ": dequant_gpu_supported=" << dequant_gpu_supported(qt) << " but reference=" << has_ref
            << ". A dequant path without an independent reference is untested "
               "numerics (AUDIT_ARCH_2026 D-5); a reference without a path is dead weight.";
    }
}

// fp16-dequant GEMV (gemv_q8_0/gemv_q6k: fp32 dot, no q8_1 act quant). Tolerance: fp16-class
// 1e-2 rel.
TEST(GgufRef, Q8_0_GemvFp16) {
    const int N = 256, K = 1024;
    Lcg g(0x5151u);
    std::vector<uint8_t> buf;
    build_q8_0(buf, N, K, g, NORMAL);
    void* dW = to_device(buf);
    std::vector<half> hx;
    half* dx = random_x(K, g, hx);
    half* dy = nullptr;
    cudaMalloc(&dy, N * sizeof(half));
    gemv_q8_0(dW, dx, dy, N, K, nullptr);
    cudaDeviceSynchronize();
    std::vector<half> hy(N);
    cudaMemcpy(hy.data(), dy, N * sizeof(half), cudaMemcpyDeviceToHost);
    ASSERT_FALSE(any_nan_inf(hy));

    std::vector<double> wref, yref;
    ref_dequant_all(buf, N, K, QType::Q8_0, wref);
    ref_gemv(wref, hx, N, K, yref);
    GemvStats s = gemv_eval(hy, yref);
    printf(
        "[gemv Q8_0  fp16] N=%d K=%d max_rel=%.3e rms_rel=%.3e max_abs=%.3e ref_rms=%.3e (idx=%d "
        "gpu=%.4f ref=%.4f)\n",
        N, K, s.max_rel_scaled, s.rms_rel, s.max_abs, s.ref_rms, s.worst, __half2float(hy[s.worst]),
        yref[s.worst]);
    EXPECT_LT(s.max_rel_scaled, 1e-2) << "gemv_q8_0 fp16 error too large";
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
}

TEST(GgufRef, Q6_K_GemvFp16) {
    const int N = 256, K = 1024;
    Lcg g(0x6161u);
    std::vector<uint8_t> buf;
    build_q6_k(buf, N, K, g, NORMAL);
    void* dW = to_device(buf);
    std::vector<half> hx;
    half* dx = random_x(K, g, hx);
    half* dy = nullptr;
    cudaMalloc(&dy, N * sizeof(half));
    gemv_q6k(dW, dx, dy, N, K, nullptr);
    cudaDeviceSynchronize();
    std::vector<half> hy(N);
    cudaMemcpy(hy.data(), dy, N * sizeof(half), cudaMemcpyDeviceToHost);
    ASSERT_FALSE(any_nan_inf(hy));

    std::vector<double> wref, yref;
    ref_dequant_all(buf, N, K, QType::Q6_K, wref);
    ref_gemv(wref, hx, N, K, yref);
    GemvStats s = gemv_eval(hy, yref);
    printf(
        "[gemv Q6_K  fp16] N=%d K=%d max_rel=%.3e rms_rel=%.3e max_abs=%.3e ref_rms=%.3e (idx=%d "
        "gpu=%.4f ref=%.4f)\n",
        N, K, s.max_rel_scaled, s.rms_rel, s.max_abs, s.ref_rms, s.worst, __half2float(hy[s.worst]),
        yref[s.worst]);
    EXPECT_LT(s.max_rel_scaled, 1e-2) << "gemv_q6k fp16 error too large";
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
}

// dp4a/MMVQ GEMV: quantizes activations to Q8_1 (amax/127). Tolerance: q8_1-activation band
// ~1-2%, asserted at 2.5e-2, MEASURED below.
namespace {

using namespace gguf_ref;  // Lcg, ScaleMode, ref_dequant_*, build_*, kFormats, format_spec
void run_dp4a_gemv(const char* name, QType qt, int N, int K,
                   void (*dp4a_fn)(const void*, const block_q8_1*, const float*, half*, int, int,
                                   cudaStream_t)) {
    Lcg g(0xD4A0u + static_cast<uint32_t>(qt));
    std::vector<uint8_t> buf;
    format_spec(qt).build(buf, N, K, g, NORMAL);
    void* dW = to_device(buf);
    std::vector<half> hx;
    half* dx = random_x(K, g, hx);

    int padded_blocks = ((K + 255) / 256) * 8;
    block_q8_1* q8 = nullptr;
    float* d8 = nullptr;
    cudaMalloc(&q8, padded_blocks * sizeof(block_q8_1));
    cudaMalloc(&d8, padded_blocks * sizeof(float));
    cudaMemset(q8, 0, padded_blocks * sizeof(block_q8_1));
    cudaMemset(d8, 0, padded_blocks * sizeof(float));
    quantize_fp16_to_q8_1(dx, q8, d8, K, nullptr);

    half* dy = nullptr;
    cudaMalloc(&dy, N * sizeof(half));
    dp4a_fn(dW, q8, d8, dy, N, K, nullptr);
    cudaDeviceSynchronize();
    std::vector<half> hy(N);
    cudaMemcpy(hy.data(), dy, N * sizeof(half), cudaMemcpyDeviceToHost);
    ASSERT_FALSE(any_nan_inf(hy)) << name;

    std::vector<double> wref, yref;
    ref_dequant_all(buf, N, K, qt, wref);
    ref_gemv(wref, hx, N, K, yref);
    GemvStats s = gemv_eval(hy, yref);
    printf(
        "[gemv %-5s dp4a] N=%d K=%d max_rel=%.3e rms_rel=%.3e max_abs=%.3e ref_rms=%.3e (idx=%d "
        "gpu=%.4f ref=%.4f)\n",
        name, N, K, s.max_rel_scaled, s.rms_rel, s.max_abs, s.ref_rms, s.worst, __half2float(hy[s.worst]),
        yref[s.worst]);
    // q8_1 activation quant (amax/127 per 32-block) adds ~0.4% RMS/element; over a K-dot it does
    // not fully cancel (correlated within a block), so typical-magnitude-normalized RMS is
    // bounded at 1.5% and the single worst element at 5% (cancellation tail), both MEASURED.
    EXPECT_LT(s.rms_rel, 1.5e-2) << name << ": dp4a gemv RMS outside q8_1-activation band";
    EXPECT_LT(s.max_rel_scaled, 5e-2) << name << ": dp4a gemv worst element outside band";

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(q8);
    cudaFree(d8);
}

// gemv_dp4a_rows: 3 activation rows in one pass, beta 0 then the beta=1 add onto the beta-0 result
// (expect 2x the reference). Same q8_1 band as run_dp4a_gemv.
void run_dp4a_rows(const char* name, QType qt, int N, int K) {
    constexpr int kR = 3;
    Lcg g(0x5A40u + static_cast<uint32_t>(qt));
    std::vector<uint8_t> buf;
    format_spec(qt).build(buf, N, K, g, NORMAL);
    void* dW = to_device(buf);
    std::vector<half> hx[kR];
    half* dxr[kR];
    for (int r = 0; r < kR; ++r)
        dxr[r] = random_x(K, g, hx[r]);
    half* dx = nullptr;
    cudaMalloc(&dx, static_cast<size_t>(kR) * K * sizeof(half));
    for (int r = 0; r < kR; ++r)
        cudaMemcpy(dx + (static_cast<size_t>(r) * K), dxr[r], K * sizeof(half), cudaMemcpyDeviceToDevice);
    const int blocks = kR * (K / 32);
    block_q8_1* q8 = nullptr;
    float* d8 = nullptr;
    half* dy = nullptr;
    cudaMalloc(&q8, blocks * sizeof(block_q8_1));
    cudaMalloc(&d8, blocks * sizeof(float));
    cudaMalloc(&dy, static_cast<size_t>(kR) * N * sizeof(half));
    quantize_fp16_to_q8_1(dx, q8, d8, kR * K, nullptr);
    ASSERT_TRUE(gemv_dp4a_rows(qt, dW, q8, d8, dy, N, K, kR, false, nullptr)) << name;
    std::vector<double> wref;
    ref_dequant_all(buf, N, K, qt, wref);
    for (int pass = 1; pass <= 2; ++pass) {
        if (pass == 2) {
            ASSERT_TRUE(gemv_dp4a_rows(qt, dW, q8, d8, dy, N, K, kR, true, nullptr)) << name;
        }
        cudaDeviceSynchronize();
        for (int r = 0; r < kR; ++r) {
            std::vector<half> hy(N);
            cudaMemcpy(hy.data(), dy + (static_cast<size_t>(r) * N), N * sizeof(half),
                       cudaMemcpyDeviceToHost);
            std::vector<double> yref;
            ref_gemv(wref, hx[r], N, K, yref);
            for (auto& v : yref)
                v *= pass;
            GemvStats s = gemv_eval(hy, yref);
            EXPECT_LT(s.rms_rel, 1.5e-2) << name << " row " << r << " pass " << pass;
            EXPECT_LT(s.max_rel_scaled, 5e-2) << name << " row " << r << " pass " << pass;
        }
    }
    for (half* p : dxr)
        cudaFree(p);
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(q8);
    cudaFree(d8);
}

void run_mmvq_gemv(const char* name, QType qt, int N, int K,
                   void (*mmvq_fn)(const void*, const half*, half*, int, int, int, void*, size_t,
                                   cudaStream_t)) {
    Lcg g(0x33CCu + static_cast<uint32_t>(qt));
    std::vector<uint8_t> buf;
    format_spec(qt).build(buf, N, K, g, NORMAL);
    void* dW = to_device(buf);
    std::vector<half> hx;
    half* dx = random_x(K, g, hx);

    int q8_blocks = (K + 31) / 32;
    size_t scratch_size = (size_t)q8_blocks * 36 * 2;
    void* scratch = nullptr;
    cudaMalloc(&scratch, scratch_size);
    half* dy = nullptr;
    cudaMalloc(&dy, N * sizeof(half));
    mmvq_fn(dW, dx, dy, 1, N, K, scratch, scratch_size, nullptr);
    cudaDeviceSynchronize();
    std::vector<half> hy(N);
    cudaMemcpy(hy.data(), dy, N * sizeof(half), cudaMemcpyDeviceToHost);
    ASSERT_FALSE(any_nan_inf(hy)) << name;

    std::vector<double> wref, yref;
    ref_dequant_all(buf, N, K, qt, wref);
    ref_gemv(wref, hx, N, K, yref);
    GemvStats s = gemv_eval(hy, yref);
    printf(
        "[mmvq %-5s    ] N=%d K=%d max_rel=%.3e rms_rel=%.3e max_abs=%.3e ref_rms=%.3e (idx=%d "
        "gpu=%.4f ref=%.4f)\n",
        name, N, K, s.max_rel_scaled, s.rms_rel, s.max_abs, s.ref_rms, s.worst, __half2float(hy[s.worst]),
        yref[s.worst]);
    // Same q8_1-activation band as the dp4a path (MMVQ quantizes x to Q8_1 too).
    EXPECT_LT(s.rms_rel, 1.5e-2) << name << ": mmvq gemv RMS outside q8_1-activation band";
    EXPECT_LT(s.max_rel_scaled, 5e-2) << name << ": mmvq gemv worst element outside band";

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(scratch);
}

// Q5_1 dp4a has only the MoE decode launcher: one expert (index 0), top_k 1.
void q5_1_moe_single_expert(const void* W, const block_q8_1* q8, const float* d8, half* y, int N, int K,
                            cudaStream_t stream) {
    int32_t* d_idx = nullptr;
    cudaMalloc(&d_idx, sizeof(int32_t));
    cudaMemset(d_idx, 0, sizeof(int32_t));
    gemv_q5_1_q8_1_moe_decode(W, d_idx, q8, d8, y, N, K, static_cast<size_t>(N) * (K / 32) * 24, 0, 0, 1,
                              stream);
    cudaDeviceSynchronize();
    cudaFree(d_idx);
}
}  // namespace

TEST(GgufRef, Q5_1_GemvDp4aMoe) { run_dp4a_gemv("Q5_1", QType::Q5_1, 256, 1024, q5_1_moe_single_expert); }

// #2444: the MoE decode dispatch picked the Q8_0 kernel for Q5_1 gate/up. Runs the kernels the
// selectors return (decode for gate and up, fused gate+up) on 3 experts, top_k 2, ids {2, 0}.
namespace {
struct MoeExperts {
    std::vector<std::vector<uint8_t>> host;  // one buffer per expert
    void* dev = nullptr;                     // experts back to back
    size_t stride = 0;
};

MoeExperts build_experts(QType qt, int E, int N, int K, Lcg& g) {
    MoeExperts m;
    std::vector<uint8_t> all;
    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> buf;
        format_spec(qt).build(buf, N, K, g, NORMAL);
        m.stride = buf.size();
        all.insert(all.end(), buf.begin(), buf.end());
        m.host.push_back(std::move(buf));
    }
    m.dev = to_device(all);
    return m;
}

void expect_moe_slot(const char* name, const std::vector<half>& y, int slot, const MoeExperts& m, int expert,
                     QType qt, const std::vector<half>& hx, int N, int K) {
    const auto first = y.begin() + static_cast<ptrdiff_t>(slot) * N;
    std::vector<half> hy(first, first + N);
    ASSERT_FALSE(any_nan_inf(hy)) << name;
    std::vector<double> wref, yref;
    ref_dequant_all(m.host[expert], N, K, qt, wref);
    ref_gemv(wref, hx, N, K, yref);
    GemvStats s = gemv_eval(hy, yref);
    printf("[moe %-12s slot %d expert %d] N=%d K=%d max_rel=%.3e rms_rel=%.3e\n", name, slot, expert, N, K,
           s.max_rel_scaled, s.rms_rel);
    // Same q8_1-activation band as run_dp4a_gemv.
    EXPECT_LT(s.rms_rel, 1.5e-2) << name << " slot " << slot;
    EXPECT_LT(s.max_rel_scaled, 5e-2) << name << " slot " << slot;
}
}  // namespace

TEST(GgufRef, Q5_1_MoeDecodeDispatchGateUp) {
    constexpr int E = 3, N = 256, K = 1024, TOP_K = 2;
    const QType qt = QType::Q5_1;
    ASSERT_TRUE(moe_dp4a_decode_supported(qt));
    Lcg g(0x51E0u);
    MoeExperts gate = build_experts(qt, E, N, K, g);
    MoeExperts up = build_experts(qt, E, N, K, g);
    std::vector<half> hx;
    half* dx = random_x(K, g, hx);

    const int32_t h_idx[TOP_K] = {2, 0};
    int32_t* d_idx = nullptr;
    cudaMalloc(&d_idx, sizeof(h_idx));
    cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice);
    const int q8_blocks = ((K + 255) / 256) * 8;
    block_q8_1* q8 = nullptr;
    float* d8 = nullptr;
    cudaMalloc(&q8, q8_blocks * sizeof(block_q8_1));
    cudaMalloc(&d8, q8_blocks * sizeof(float));
    quantize_fp16_to_q8_1(dx, q8, d8, K, nullptr);
    half *y_gate = nullptr, *y_up = nullptr;
    cudaMalloc(&y_gate, TOP_K * N * sizeof(half));
    cudaMalloc(&y_up, TOP_K * N * sizeof(half));
    std::vector<half> hg(TOP_K * N), hu(TOP_K * N);
    auto fetch = [&] {
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaMemcpy(hg.data(), y_gate, hg.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(hu.data(), y_up, hu.size() * sizeof(half), cudaMemcpyDeviceToHost);
    };

    // Separate decodes (pool-addressed and mixed-qtype route).
    moe_dp4a_decode_kernel(qt)(gate.dev, d_idx, q8, d8, y_gate, N, K, gate.stride, 0, 0, TOP_K, nullptr);
    moe_dp4a_decode_kernel(qt)(up.dev, d_idx, q8, d8, y_up, N, K, up.stride, 0, 0, TOP_K, nullptr);
    fetch();
    for (int s = 0; s < TOP_K; ++s) {
        expect_moe_slot("decode gate", hg, s, gate, h_idx[s], qt, hx, N, K);
        expect_moe_slot("decode up", hu, s, up, h_idx[s], qt, hx, N, K);
    }

    // Fused gate+up (device-resident route).
    cudaMemset(y_gate, 0, TOP_K * N * sizeof(half));
    cudaMemset(y_up, 0, TOP_K * N * sizeof(half));
    moe_dp4a_gate_up_kernel(qt)({.gate_weights = gate.dev,
                                 .up_weights = up.dev,
                                 .expert_indices = d_idx,
                                 .q8_1 = q8,
                                 .d8 = d8,
                                 .y_gate = y_gate,
                                 .y_up = y_up,
                                 .rows = N,
                                 .K = K,
                                 .gate_stride_bytes = gate.stride,
                                 .up_stride_bytes = up.stride,
                                 .q8_1_stride = 0,
                                 .d8_stride = 0,
                                 .top_k = TOP_K,
                                 .stream = nullptr});
    fetch();
    for (int s = 0; s < TOP_K; ++s) {
        expect_moe_slot("fused gate", hg, s, gate, h_idx[s], qt, hx, N, K);
        expect_moe_slot("fused up", hu, s, up, h_idx[s], qt, hx, N, K);
    }

    cudaFree(gate.dev);
    cudaFree(up.dev);
    cudaFree(dx);
    cudaFree(d_idx);
    cudaFree(q8);
    cudaFree(d8);
    cudaFree(y_gate);
    cudaFree(y_up);
}

// #2444: a qtype without an arm is refused, never routed to a default kernel.
TEST(GgufRef, MoeDecodeDispatchRefusesUnsupportedQType) {
    for (QType qt : {QType::Q5_0, QType::Q4_1, QType::NVFP4, QType::F16}) {
        EXPECT_FALSE(moe_dp4a_decode_supported(qt)) << qtype_name(qt);
        EXPECT_THROW(moe_dp4a_decode_kernel(qt), std::invalid_argument) << qtype_name(qt);
        EXPECT_THROW(moe_dp4a_gate_up_kernel(qt), std::invalid_argument) << qtype_name(qt);
    }
    for (QType qt : {QType::Q5_1, QType::Q4_K, QType::Q4_0}) {
        EXPECT_FALSE(moe_fp16_decode_supported(qt)) << qtype_name(qt);
        EXPECT_THROW(moe_fp16_decode_kernel(qt), std::invalid_argument) << qtype_name(qt);
        EXPECT_THROW(moe_fp16_gate_up_kernel(qt), std::invalid_argument) << qtype_name(qt);
    }
}
// F16 experts (BF16 checkpoints packed at load): the table arms take a BYTE stride and convert it.
TEST(GgufRef, F16_MoeDecodeDispatchGateUpAndDown) {
    constexpr int E = 4, N = 96, K = 1536, TOP_K = 3;
    ASSERT_TRUE(moe_fp16_decode_supported(QType::F16));
    ASSERT_FALSE(moe_dp4a_decode_supported(QType::F16));
    Lcg g(0xF16Eu);
    auto rnd = [&](size_t n) {
        std::vector<half> v(n);
        for (auto& h : v)
            h = __float2half(0.5f * g.unit());
        return v;
    };
    const std::vector<half> hg = rnd(static_cast<size_t>(E) * N * K), hu = rnd(hg.size());
    const std::vector<half> hx = rnd(static_cast<size_t>(TOP_K) * K);  // per-slot rows for the down case
    const int32_t h_idx[TOP_K] = {3, 0, 2};
    half *dg = nullptr, *du = nullptr, *dx = nullptr, *yg = nullptr, *yu = nullptr;
    int32_t* d_idx = nullptr;
    ASSERT_EQ(cudaMalloc(&dg, hg.size() * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&du, hu.size() * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dx, hx.size() * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&yg, TOP_K * N * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&yu, TOP_K * N * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_idx, sizeof(h_idx)), cudaSuccess);
    cudaMemcpy(dg, hg.data(), hg.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(du, hu.data(), hu.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice);

    const size_t stride_bytes = static_cast<size_t>(N) * K * sizeof(half);
    auto check = [&](const char* name, const half* dy, const std::vector<half>& w, int x_stride) {
        std::vector<half> hy(static_cast<size_t>(TOP_K) * N);
        ASSERT_EQ(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(half), cudaMemcpyDeviceToHost), cudaSuccess);
        for (int s = 0; s < TOP_K; ++s)
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                const size_t wrow = ((static_cast<size_t>(h_idx[s]) * N) + r) * K;
                for (int k = 0; k < K; ++k)
                    ref += static_cast<double>(__half2float(w[wrow + k])) *
                           __half2float(hx[(static_cast<size_t>(s) * x_stride) + k]);
                ASSERT_NEAR(__half2float(hy[(static_cast<size_t>(s) * N) + r]), ref,
                            2e-2 + (2e-3 * std::fabs(ref)))
                    << name << " slot " << s << " row " << r;
            }
    };
    moe_fp16_gate_up_kernel(QType::F16)(dg, du, d_idx, dx, yg, yu, N, K, stride_bytes, stride_bytes,
                                        /*x_stride=*/0, TOP_K, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    check("gate", yg, hg, 0);
    check("up", yu, hu, 0);
    moe_fp16_decode_kernel(QType::F16)(du, d_idx, dx, yg, N, K, stride_bytes, /*x_stride=*/K, TOP_K, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    check("down", yg, hu, K);
    for (void* p : {static_cast<void*>(dg), static_cast<void*>(du), static_cast<void*>(dx),
                    static_cast<void*>(yg), static_cast<void*>(yu), static_cast<void*>(d_idx)})
        cudaFree(p);
}

TEST(GgufRef, Q8_0_GemvDp4a) { run_dp4a_gemv("Q8_0", QType::Q8_0, 256, 1024, gemv_q8_0_q8_1); }
// Q4_0 dp4a-GEMV vs fp64 reference surfaced AUDIT.md F1: Q4_0_Traits::dp4a_block read
// nibbles INTERLEAVED (2k=low,2k+1=high) while standard ggml Q4_0 is SPLIT (e=low,e+16=high),
// mispairing weights with natural-order Q8_1 activations (~6x off). Fixed to the split
// extraction the Q4_K path already uses.
TEST(GgufRef, Q4_0_GemvDp4a) { run_dp4a_gemv("Q4_0", QType::Q4_0, 256, 1024, gemv_q4_0_q8_1); }
TEST(GgufRef, Q6_K_GemvDp4a) { run_dp4a_gemv("Q6_K", QType::Q6_K, 256, 1024, gemv_q6k_q8_1); }
TEST(GgufRef, Q4_K_GemvDp4a) { run_dp4a_gemv("Q4_K", QType::Q4_K, 256, 1024, gemv_q4_k_q8_1); }
TEST(GgufRef, Q5_K_GemvDp4a) { run_dp4a_gemv("Q5_K", QType::Q5_K, 256, 1024, gemv_q5_k_q8_1); }
// The two decode kernels D-5 found with no reference on either side: their
// dequant sibling and their dp4a trait share the same layout reading, so
// "dispatch == direct" would have agreed while both were wrong (Q3_K was).
TEST(GgufRef, Q2_K_GemvDp4a) { run_dp4a_gemv("Q2_K", QType::Q2_K, 256, 1024, gemv_q2_k_q8_1); }
TEST(GgufRef, Q3_K_GemvDp4a) { run_dp4a_gemv("Q3_K", QType::Q3_K, 256, 1024, gemv_q3_k_q8_1); }
// IQ types prefer K-parallel: kpar_is_better() picks it at every N (kpar warps >= row-par warps).
TEST(GgufRef, IQ4_NL_GemvDp4a) {
    run_dp4a_gemv("IQ4NL", QType::IQ4_NL, 256, 1024, gemv_iq4_nl_q8_1);
    run_dp4a_gemv("IQ4NL", QType::IQ4_NL, 8192, 1056, gemv_iq4_nl_q8_1);
}
TEST(GgufRef, IQ4_XS_GemvDp4a) {
    run_dp4a_gemv("IQ4XS", QType::IQ4_XS, 256, 1024, gemv_iq4_xs_q8_1);
    run_dp4a_gemv("IQ4XS", QType::IQ4_XS, 8192, 1280, gemv_iq4_xs_q8_1);
}
// IQ3_S: K 1280 = 5 super-blocks, odd rows start 2 mod 4 (aligned-word loads).
TEST(GgufRef, IQ3_S_GemvDp4a) {
    run_dp4a_gemv("IQ3S", QType::IQ3_S, 256, 1024, gemv_iq3_s_q8_1);
    run_dp4a_gemv("IQ3S", QType::IQ3_S, 8192, 1280, gemv_iq3_s_q8_1);
}
// Multi-row GEMV (MTP verify rows): every dp4a family.
TEST(GgufRef, DenseRowsDp4aAllTypes) {
    for (QType qt : {QType::Q8_0, QType::Q4_0, QType::Q2_K, QType::Q3_K, QType::Q4_K, QType::Q5_K,
                     QType::Q6_K, QType::IQ4_NL, QType::IQ4_XS, QType::IQ3_S})
        run_dp4a_rows(qtype_name(qt), qt, 384, 1024);
    // 110-B blocks: K 1280 starts odd rows at 2 mod 4.
    for (QType qt : {QType::Q3_K, QType::IQ3_S})
        run_dp4a_rows(qtype_name(qt), qt, 384, 1280);
    // K >= 8192: 4 weight rows per block, N=386 leaves a 2-row tail.
    for (QType qt : {QType::Q8_0, QType::Q4_K, QType::IQ4_XS, QType::Q3_K, QType::IQ3_S})
        run_dp4a_rows(qtype_name(qt), qt, 386, 8448);
}

TEST(GgufRef, Q8_0_GemvMmvq) { run_mmvq_gemv("Q8_0", QType::Q8_0, 256, 1024, ggml_mmvq_q8_0); }
TEST(GgufRef, Q4_K_GemvMmvq) { run_mmvq_gemv("Q4_K", QType::Q4_K, 256, 1024, ggml_mmvq_q4k); }
// Q5_1 / Q5_K MMVQ had no reference (the Q5_1 dp4a trait read its nibbles interleaved, #2101).
TEST(GgufRef, Q5_1_GemvMmvq) { run_mmvq_gemv("Q5_1", QType::Q5_1, 256, 1024, ggml_mmvq_q5_1); }
TEST(GgufRef, Q5_K_GemvMmvq) { run_mmvq_gemv("Q5_K", QType::Q5_K, 256, 1024, ggml_mmvq_q5k); }

// Dense Q8_0 dp4a at decode M (#2688): every row against the fp64 reference, across the three
// row tiles (K 1024 -> 16, 6144 -> 8, 12288 -> 4), a ragged last tile and the beta=1 residual add.
using DenseRowsFn = bool (*)(const void*, const half*, half*, void*, float*, int, int, int, float,
                             cudaStream_t);
static void run_dense_rows(QType qt, DenseRowsFn fn, int M, int N, int K, float beta) {
    Lcg g(0x51u + static_cast<uint32_t>(M * 131 + K));
    std::vector<uint8_t> buf;
    format_spec(qt).build(buf, N, K, g, NORMAL);
    void* dW = to_device(buf);
    std::vector<half> hx;
    half* dx = random_x(M * K, g, hx);
    std::vector<half> hinit(static_cast<size_t>(M) * N);
    for (auto& v : hinit)
        v = __float2half(beta == 1.0f ? g.unit() : 0.0f);
    half* dy = nullptr;
    cudaMalloc(&dy, hinit.size() * sizeof(half));
    cudaMemcpy(dy, hinit.data(), hinit.size() * sizeof(half), cudaMemcpyHostToDevice);
    const size_t blocks = static_cast<size_t>(M) * (K / 32);
    void* dq8 = nullptr;
    float* dd8 = nullptr;
    cudaMalloc(&dq8, blocks * sizeof(block_q8_1));
    cudaMalloc(&dd8, blocks * sizeof(float));
    ASSERT_TRUE(fn(dW, dx, dy, dq8, dd8, M, N, K, beta, nullptr));
    cudaDeviceSynchronize();
    std::vector<half> hy(hinit.size());
    cudaMemcpy(hy.data(), dy, hy.size() * sizeof(half), cudaMemcpyDeviceToHost);
    ASSERT_FALSE(any_nan_inf(hy));

    std::vector<double> wref;
    ref_dequant_all(buf, N, K, qt, wref);
    for (int m = 0; m < M; ++m) {
        std::vector<half> xr(hx.begin() + static_cast<ptrdiff_t>(m) * K,
                             hx.begin() + static_cast<ptrdiff_t>(m + 1) * K);
        std::vector<double> yref;
        ref_gemv(wref, xr, N, K, yref);
        std::vector<half> yr(N);
        for (int n = 0; n < N; ++n)
            yr[n] = __float2half(__half2float(hy[static_cast<size_t>(m) * N + n]) -
                                 __half2float(hinit[static_cast<size_t>(m) * N + n]));
        GemvStats s = gemv_eval(yr, yref);
        EXPECT_LT(s.rms_rel, 1.5e-2) << "M=" << M << " K=" << K << " beta=" << beta << " row " << m;
        EXPECT_LT(s.max_rel_scaled, 5e-2) << "M=" << M << " K=" << K << " beta=" << beta << " row " << m;
    }
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dq8);
    cudaFree(dd8);
}

TEST(GgufRef, Q8_0_DenseDp4aDecodeRows) {
    for (int K : {1024, 6144, 12288})
        for (int M : {2, 7, 21})
            run_dense_rows(QType::Q8_0, gemm_q8_0_dp4a_dense, M, 264, K, 0.0f);
    run_dense_rows(QType::Q8_0, gemm_q8_0_dp4a_dense, 7, 264, 6144, 1.0f);
    EXPECT_EQ(gemm_q8_0_dp4a_dense_tile_m(1024), 16);
    EXPECT_EQ(gemm_q8_0_dp4a_dense_tile_m(6144), 8);
    EXPECT_EQ(gemm_q8_0_dp4a_dense_tile_m(12288), 4);
}

// Q4_K decode rows (#2688): K 1024 / 6144 / 17408 = tiles 16 / 8 / 4 (17408 = Qwen3.8 d_ff, ffn_down).
TEST(GgufRef, Q4_K_DenseDp4aDecodeRows) {
    for (int K : {1024, 6144, 17408})
        for (int M : {2, 7, 21})
            run_dense_rows(QType::Q4_K, gemm_q4k_dp4a_dense_rows, M, 264, K, 0.0f);
    run_dense_rows(QType::Q4_K, gemm_q4k_dp4a_dense_rows, 7, 264, 17408, 1.0f);
}

}  // namespace imp
