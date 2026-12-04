// Windowed chunked-prefill K/V (compute/fa2_kv_window.h): FA2 carrying its online-softmax state across KV
// windows must give the bits of one FA2 call over the whole gathered K/V, for every HD=256 FA2 instance and
// every paged KV dtype the chunked path gathers.

#include "compute/attention_fmha_sm120.h"
#include "compute/fa2_kv_window.h"
#include "compute/fa2_kv_window_plan.h"
#include "compute/kv_gather.h"
#include "core/process_diag.h"
#include "core/tensor.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace imp {
namespace {

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t bytes) { EXPECT_EQ(cudaMalloc(&p, std::max<size_t>(bytes, 16)), cudaSuccess); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

template <typename T>
void upload(const Dev& d, const std::vector<T>& h) {
    ASSERT_EQ(cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
}

std::vector<half> rand_half(size_t n, uint32_t seed, float amp) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-amp, amp);
    std::vector<half> v(n);
    for (auto& x : v)
        x = __float2half(u(g));
    return v;
}

std::vector<uint8_t> rand_bytes(size_t n, uint32_t seed, int lo, int hi) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> u(lo, hi);
    std::vector<uint8_t> v(n);
    for (auto& x : v)
        x = static_cast<uint8_t>(u(g));
    return v;
}

// Bits of O after the stream drains; mismatching halves counted.
size_t count_diff(const Dev& a, const Dev& b, size_t n_half) {
    std::vector<uint16_t> ha(n_half), hb(n_half);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ha.data(), a.p, n_half * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hb.data(), b.p, n_half * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    size_t d = 0;
    for (size_t i = 0; i < n_half; ++i)
        d += ha[i] != hb[i];
    return d;
}

bool any_nonzero(const Dev& a, size_t n_half) {
    std::vector<uint16_t> h(n_half);
    EXPECT_EQ(cudaMemcpy(h.data(), a.p, n_half * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    return std::any_of(h.begin(), h.end(), [](uint16_t x) { return (x & 0x7FFF) != 0; });
}

struct Fa2Case {
    int hd, nh, nkv, att_off, n, window, sw;
    float softcap;
    bool sinks;
};

std::string name(const Fa2Case& c) {
    return "hd" + std::to_string(c.hd) + " nh" + std::to_string(c.nh) + "/" + std::to_string(c.nkv) +
           " past " + std::to_string(c.att_off) + " n " + std::to_string(c.n) + " window " +
           std::to_string(c.window) + " sw " + std::to_string(c.sw) + " softcap " +
           std::to_string(c.softcap) + " sinks " + std::to_string(c.sinks);
}

// One FA2 call over the whole flat K/V vs the windowed run gathering rows of the same K/V.
void expect_windowed_equals_single(const Fa2Case& c) {
    const int ctx = c.att_off + c.n;
    const size_t q_elems = (size_t)c.n * c.nh * c.hd, row = (size_t)c.nkv * c.hd;
    Dev q(q_elems * 2), k(ctx * row * 2), v(ctx * row * 2), o_ref(q_elems * 2), o_win(q_elems * 2);
    upload(q, rand_half(q_elems, 11, 1.0f));
    upload(k, rand_half(ctx * row, 12, 1.0f));
    upload(v, rand_half(ctx * row, 13, 1.0f));
    Dev sinks(c.nh * 2);
    upload(sinks, rand_half(c.nh, 14, 2.0f));
    const half* sk = c.sinks ? sinks.as<half>() : nullptr;
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.hd));

    const int64_t qs[4] = {1, c.n, c.nh, c.hd}, ks[4] = {1, ctx, c.nkv, c.hd}, q2[2] = {c.n, c.nh * c.hd};
    Tensor q4(q.p, QType::F16, 4, qs, true), k4(k.p, QType::F16, 4, ks, true),
        v4(v.p, QType::F16, 4, ks, true);
    Tensor oref4(o_ref.p, QType::F16, 4, qs, true);
    ASSERT_TRUE(fmha_sm120_fa2_prefill(q4, k4, v4, oref4, scale, true, c.sw, c.softcap, nullptr, c.att_off,
                                       nullptr, sk))
        << name(c);

    const int rows = kv_window_scratch_rows(c.att_off, c.n, c.window);
    Dev ksc(rows * row * 2), vsc(rows * row * 2), state(fmha_sm120_fa2_state_bytes(c.n, 1, c.nh, c.hd));
    Tensor q2t(q.p, QType::F16, 2, q2, true), o2t(o_win.p, QType::F16, 2, q2, true);
    int gathers = 0;
    const bool ok = fa2_prefill_kv_windowed({.q = &q2t,
                                             .o = &o2t,
                                             .k_chunk = k.as<half>() + (c.att_off * row),
                                             .v_chunk = v.as<half>() + (c.att_off * row),
                                             .n = c.n,
                                             .att_off = c.att_off,
                                             .nh = c.nh,
                                             .nkv = c.nkv,
                                             .hd = c.hd,
                                             .scale = scale,
                                             .sliding_window = c.sw,
                                             .softcap = c.softcap,
                                             .sinks = sk,
                                             .window = c.window,
                                             .k_scratch = ksc.as<half>(),
                                             .v_scratch = vsc.as<half>(),
                                             .state = state.p,
                                             .stream = nullptr},
                                            [&](int row0, int n_rows, half* kd, half* vd) {
                                                ++gathers;
                                                ASSERT_LE(row0 + n_rows, c.att_off);
                                                cudaMemcpyAsync(kd, k.as<half>() + (row0 * row),
                                                                n_rows * row * 2, cudaMemcpyDeviceToDevice);
                                                cudaMemcpyAsync(vd, v.as<half>() + (row0 * row),
                                                                n_rows * row * 2, cudaMemcpyDeviceToDevice);
                                            });
    ASSERT_TRUE(ok) << name(c);
    EXPECT_EQ(gathers, (c.att_off / c.window) + (c.att_off % c.window != 0 ? 1 : 0)) << name(c);
    EXPECT_TRUE(any_nonzero(o_ref, q_elems)) << name(c);
    EXPECT_EQ(count_diff(o_ref, o_win, q_elems), 0u) << name(c);
}

struct Fa2Variant {
    bool f16acc, pv_f16, dense_2cta;
};

class Fa2KvWindowTest : public ::testing::Test {
protected:
    void TearDown() override { set({true, true, true}); }
    static void set(const Fa2Variant& v) {
        process_diag_set_fa2_f16acc(v.f16acc);
        process_diag_set_fa2_pv_f16acc(v.pv_f16);
        process_diag_set_fa2_dense_2cta(v.dense_2cta);
        process_diag_set_fa2_hd256(true);
    }
};

// Every HD=256 FA2 instance (f16 PV, f16 QK with f32 PV, f32 both), windows of 64..1024 rows, the causal
// edge inside and outside the last window, sinks, softcap, sliding window (windows with no tile in range).
TEST_F(Fa2KvWindowTest, WindowedEqualsOneCallBitExact) {
    for (const Fa2Variant var :
         {Fa2Variant{true, true, true}, Fa2Variant{true, false, false}, Fa2Variant{false, false, false}}) {
        set(var);
        for (const Fa2Case& c : {
                 Fa2Case{256, 16, 2, 3000, 257, 512, 0, 0.0f, false},    // Qwen4-35B-A3B geometry
                 Fa2Case{256, 24, 4, 1100, 700, 256, 0, 0.0f, false},    // Qwen3.8-27B geometry
                 Fa2Case{256, 16, 2, 4096, 64, 1024, 0, 0.0f, false},    // past on a window bound
                 Fa2Case{256, 16, 2, 2500, 2048, 64, 0, 0.0f, false},    // 64-row windows, a 2048-row chunk
                 Fa2Case{256, 8, 8, 999, 33, 320, 0, 0.0f, false},       // small grid
                 Fa2Case{256, 16, 4, 2000, 300, 256, 700, 0.0f, false},  // sliding window skips windows
                 Fa2Case{256, 16, 4, 2000, 300, 256, 0, 30.0f, false},   // softcap
                 Fa2Case{256, 16, 4, 1800, 1000, 448, 0, 0.0f, true},    // sinks
             }) {
            SCOPED_TRACE(std::to_string(var.f16acc) + std::to_string(var.pv_f16) +
                         std::to_string(var.dense_2cta));
            expect_windowed_equals_single(c);
        }
    }
}

// HD 64 / 128 instances compile without the window code: the windowed run declines before gathering, the
// caller keeps the whole-context gather.
TEST_F(Fa2KvWindowTest, OtherHeadDimsDecline) {
    for (const int hd : {64, 128}) {
        EXPECT_EQ(fmha_sm120_fa2_state_bytes(512, 1, 16, hd), 0u) << hd;
        const int64_t q2[2] = {512, 16 * hd};
        Tensor q2t(nullptr, QType::F16, 2, q2, true), o2t(nullptr, QType::F16, 2, q2, true);
        EXPECT_FALSE(fa2_prefill_kv_windowed({.q = &q2t,
                                              .o = &o2t,
                                              .n = 512,
                                              .att_off = 4096,
                                              .nh = 16,
                                              .nkv = 2,
                                              .hd = hd,
                                              .scale = 0.1f,
                                              .window = 1024},
                                             [](int, int, half*, half*) {
                                                 FAIL() << "gathered for a declined head_dim";
                                             }));
    }
    EXPECT_GT(fmha_sm120_fa2_state_bytes(512, 1, 16, 256), 0u);
}

// Paged KV of each dtype: the windowed run gathers windows through offset block tables; the old path
// gathers the whole past and appends the chunk. Same O bits.
enum class Kv { F16, FP8, NVFP4, MXFP4, INT8, INT4 };

struct PagedCache {
    std::vector<uint8_t> data, scales;
};

PagedCache make_cache(Kv t, int blocks, int bs, int nkv, int hd, uint32_t seed) {
    const size_t slots = (size_t)blocks * bs * nkv;
    PagedCache c;
    switch (t) {
        case Kv::F16: {
            const auto h = rand_half(slots * hd, seed, 1.0f);
            c.data.resize(h.size() * 2);
            std::memcpy(c.data.data(), h.data(), c.data.size());
            break;
        }
        case Kv::FP8:
            c.data = rand_bytes(slots * hd, seed, 0, 255);
            for (auto& b : c.data)
                if ((b & 0x7F) == 0x7F)
                    b ^= 1;  // E4M3 NaN
            break;
        case Kv::NVFP4:
            c.data = rand_bytes(slots * hd / 2, seed, 0, 255);
            c.scales = rand_bytes(slots * hd / 16, seed + 1, 0x20, 0x3C);  // UE4M3 ~ 1/32 .. 1
            break;
        case Kv::MXFP4:
            c.data = rand_bytes(slots * hd / 2, seed, 0, 255);
            c.scales = rand_bytes(slots * hd / 16, seed + 1, 122, 127);  // UE8M0 2^-5 .. 1
            break;
        case Kv::INT8:
        case Kv::INT4: {
            c.data = rand_bytes(t == Kv::INT8 ? slots * hd : slots * hd / 2, seed, 0, 255);
            const auto s = rand_half(slots, seed + 1, 1.0f);
            c.scales.resize(slots * 2);
            for (size_t i = 0; i < slots; ++i) {
                const half a = __float2half(0.002f + std::fabs(__half2float(s[i])) * 0.02f);
                std::memcpy(c.scales.data() + (2 * i), &a, 2);
            }
            break;
        }
    }
    return c;
}

void gather(Kv t, half* dst, const Dev& data, const Dev& scales, const int* bt, int rows, int bs, int nkv,
            int hd) {
    switch (t) {
        case Kv::F16:
            paged_kv_gather_fp16(dst, data.as<half>(), bt, rows, bs, nkv, hd, nullptr);
            break;
        case Kv::FP8:
            paged_kv_gather_fp8_to_fp16(dst, data.as<__nv_fp8_e4m3>(), bt, 0.37f, rows, bs, nkv, hd, nullptr);
            break;
        case Kv::NVFP4:
            paged_kv_gather_nvfp4_to_fp16(dst, data.as<uint8_t>(), scales.as<uint8_t>(), bt, rows, bs, nkv,
                                          hd, nullptr);
            break;
        case Kv::MXFP4:
            paged_kv_gather_mxfp4_kv_to_fp16(dst, data.as<uint8_t>(), scales.as<uint8_t>(), bt, rows, bs, nkv,
                                             hd, nullptr);
            break;
        case Kv::INT8:
            paged_kv_gather_int8_to_fp16(dst, data.as<int8_t>(), scales.as<half>(), bt, rows, bs, nkv, hd,
                                         nullptr);
            break;
        case Kv::INT4:
            paged_kv_gather_int4_to_fp16(dst, data.as<uint8_t>(), scales.as<half>(), bt, rows, bs, nkv, hd,
                                         nullptr);
            break;
    }
}

TEST_F(Fa2KvWindowTest, PagedDtypesWindowedEqualsFullGather) {
    constexpr int kBs = 16;
    struct Shape {
        int nh, nkv, hd, att_off, n, window;
    };
    for (const Shape s : {Shape{16, 2, 256, 3013, 257, 512}, Shape{24, 4, 256, 2048, 512, 1024},
                          Shape{8, 8, 256, 1700, 300, 192}}) {
        const int ctx = s.att_off + s.n, blocks = (ctx + kBs - 1) / kBs;
        const size_t row = (size_t)s.nkv * s.hd, q_elems = (size_t)s.n * s.nh * s.hd;
        std::vector<int> bt(blocks);
        std::iota(bt.begin(), bt.end(), 0);
        std::shuffle(bt.begin(), bt.end(), std::mt19937(5));
        Dev d_bt(blocks * sizeof(int));
        upload(d_bt, bt);
        Dev q(q_elems * 2), kc(s.n * row * 2), vc(s.n * row * 2);
        upload(q, rand_half(q_elems, 21, 1.0f));
        upload(kc, rand_half(s.n * row, 22, 1.0f));
        upload(vc, rand_half(s.n * row, 23, 1.0f));
        const float scale = 1.0f / std::sqrt(static_cast<float>(s.hd));
        for (const Kv t : {Kv::F16, Kv::FP8, Kv::NVFP4, Kv::MXFP4, Kv::INT8, Kv::INT4}) {
            SCOPED_TRACE("dtype " + std::to_string(static_cast<int>(t)) + " hd " + std::to_string(s.hd));
            const PagedCache hk = make_cache(t, blocks, kBs, s.nkv, s.hd, 31);
            const PagedCache hv = make_cache(t, blocks, kBs, s.nkv, s.hd, 41);
            Dev kd(hk.data.size()), ks(hk.scales.size()), vd(hv.data.size()), vs(hv.scales.size());
            upload(kd, hk.data);
            upload(vd, hv.data);
            if (!hk.scales.empty()) {
                upload(ks, hk.scales);
                upload(vs, hv.scales);
            }
            // Old path: the whole past gathered, the chunk appended, one FA2 call.
            Dev kf(ctx * row * 2), vf(ctx * row * 2), o_ref(q_elems * 2), o_win(q_elems * 2);
            gather(t, kf.as<half>(), kd, ks, d_bt.as<int>(), s.att_off, kBs, s.nkv, s.hd);
            gather(t, vf.as<half>(), vd, vs, d_bt.as<int>(), s.att_off, kBs, s.nkv, s.hd);
            cudaMemcpyAsync(kf.as<half>() + (s.att_off * row), kc.p, s.n * row * 2, cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(vf.as<half>() + (s.att_off * row), vc.p, s.n * row * 2, cudaMemcpyDeviceToDevice);
            const int64_t qs[4] = {1, s.n, s.nh, s.hd}, kvs[4] = {1, ctx, s.nkv, s.hd},
                          q2[2] = {s.n, s.nh * s.hd};
            Tensor q4(q.p, QType::F16, 4, qs, true), oref4(o_ref.p, QType::F16, 4, qs, true);
            Tensor k4(kf.p, QType::F16, 4, kvs, true), v4(vf.p, QType::F16, 4, kvs, true);
            ASSERT_TRUE(fmha_sm120_fa2_prefill(q4, k4, v4, oref4, scale, true, 0, 0.0f, nullptr, s.att_off));
            // Windowed: windows through offset block tables.
            const int rows = kv_window_scratch_rows(s.att_off, s.n, s.window);
            Dev ksc(rows * row * 2), vsc(rows * row * 2),
                state(fmha_sm120_fa2_state_bytes(s.n, 1, s.nh, s.hd));
            Tensor q2t(q.p, QType::F16, 2, q2, true), o2t(o_win.p, QType::F16, 2, q2, true);
            ASSERT_TRUE(fa2_prefill_kv_windowed({.q = &q2t,
                                                 .o = &o2t,
                                                 .k_chunk = kc.as<half>(),
                                                 .v_chunk = vc.as<half>(),
                                                 .n = s.n,
                                                 .att_off = s.att_off,
                                                 .nh = s.nh,
                                                 .nkv = s.nkv,
                                                 .hd = s.hd,
                                                 .scale = scale,
                                                 .window = s.window,
                                                 .k_scratch = ksc.as<half>(),
                                                 .v_scratch = vsc.as<half>(),
                                                 .state = state.p,
                                                 .stream = nullptr},
                                                [&](int row0, int n_rows, half* k, half* v) {
                                                    gather(t, k, kd, ks, d_bt.as<int>() + (row0 / kBs),
                                                           n_rows, kBs, s.nkv, s.hd);
                                                    gather(t, v, vd, vs, d_bt.as<int>() + (row0 / kBs),
                                                           n_rows, kBs, s.nkv, s.hd);
                                                }));
            EXPECT_TRUE(any_nonzero(o_ref, q_elems));
            EXPECT_EQ(count_diff(o_ref, o_win, q_elems), 0u);
        }
    }
}

// One window (past below the window): the plain FA2 launch, no state needed.
TEST_F(Fa2KvWindowTest, OneWindowNeedsNoState) {
    const Fa2Case c{256, 16, 2, 1000, 200, 4096, 0, 0.0f, false};
    const int ctx = c.att_off + c.n;
    const size_t row = (size_t)c.nkv * c.hd, q_elems = (size_t)c.n * c.nh * c.hd;
    Dev q(q_elems * 2), k(ctx * row * 2), v(ctx * row * 2), o(q_elems * 2);
    upload(q, rand_half(q_elems, 1, 1.0f));
    upload(k, rand_half(ctx * row, 2, 1.0f));
    upload(v, rand_half(ctx * row, 3, 1.0f));
    const int64_t q2[2] = {c.n, c.nh * c.hd};
    Tensor q2t(q.p, QType::F16, 2, q2, true), o2t(o.p, QType::F16, 2, q2, true);
    Dev ksc(ctx * row * 2), vsc(ctx * row * 2);
    EXPECT_TRUE(fa2_prefill_kv_windowed({.q = &q2t,
                                         .o = &o2t,
                                         .k_chunk = k.as<half>() + (c.att_off * row),
                                         .v_chunk = v.as<half>() + (c.att_off * row),
                                         .n = c.n,
                                         .att_off = c.att_off,
                                         .nh = c.nh,
                                         .nkv = c.nkv,
                                         .hd = c.hd,
                                         .scale = 0.0625f,
                                         .window = c.window,
                                         .k_scratch = ksc.as<half>(),
                                         .v_scratch = vsc.as<half>(),
                                         .state = nullptr,
                                         .stream = nullptr},
                                        [&](int row0, int n_rows, half* kd, half* vd) {
                                            cudaMemcpyAsync(kd, k.as<half>() + (row0 * row), n_rows * row * 2,
                                                            cudaMemcpyDeviceToDevice);
                                            cudaMemcpyAsync(vd, v.as<half>() + (row0 * row), n_rows * row * 2,
                                                            cudaMemcpyDeviceToDevice);
                                        }));
    // Two windows without a state buffer: declined before anything runs.
    EXPECT_FALSE(
        fa2_prefill_kv_windowed({.q = &q2t,
                                 .o = &o2t,
                                 .n = c.n,
                                 .att_off = c.att_off,
                                 .nh = c.nh,
                                 .nkv = c.nkv,
                                 .hd = c.hd,
                                 .scale = 0.0625f,
                                 .window = 512,
                                 .state = nullptr},
                                [](int, int, half*, half*) { FAIL() << "gathered without a state buffer"; }));
}

}  // namespace
}  // namespace imp
