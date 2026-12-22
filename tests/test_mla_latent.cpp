// Attention over the paged latent KV (compute/mla_latent.h) against a double-precision reference that
// materializes K = [rope key | W_UK latent] and V = W_UV latent per head.

#include "compute/mla_latent.h"
#include "test_cuda_skip.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using imp::MlaLatentShape;
constexpr MlaLatentShape kShape{.n_heads = 32, .rope_dim = 64, .nope_dim = 128, .v_dim = 128, .kv_lora = 512};
constexpr int kBlock = 16, kHd = 192;

std::vector<half> noise(size_t n, float amp, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, amp);
    std::vector<half> v(n);
    for (half& x : v)
        x = __float2half(d(rng));
    return v;
}

template <class T>
struct Gpu {
    T* p = nullptr;
    explicit Gpu(size_t n) { EXPECT_EQ(cudaMalloc(&p, n * sizeof(T)), cudaSuccess); }
    explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) {
        EXPECT_EQ(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    }
    ~Gpu() { cudaFree(p); }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
};

struct Case {
    std::vector<int> ctx;
    int rows, max_ctx, max_blocks;
    std::vector<int> tables;
    std::vector<half> latent, rope, q, kv_b;  // latent, rope: [rows][max_ctx][..]

    explicit Case(std::vector<int> c)
        : ctx(std::move(c)),
          rows(static_cast<int>(ctx.size())),
          max_ctx(*std::max_element(ctx.begin(), ctx.end())),
          max_blocks((max_ctx + kBlock - 1) / kBlock) {
        tables.resize(static_cast<size_t>(rows) * max_blocks);
        for (size_t i = 0; i < tables.size(); ++i)
            tables[i] = static_cast<int>(i);
        std::shuffle(tables.begin(), tables.end(), std::mt19937(5));
        latent = noise(static_cast<size_t>(rows) * max_ctx * 512, 1.0f, 1);
        rope = noise(static_cast<size_t>(rows) * max_ctx * 64, 1.0f, 2);
        q = noise(static_cast<size_t>(rows) * 32 * kHd, 1.0f, 3);
        kv_b = noise(static_cast<size_t>(32) * 256 * 512, 0.05f, 4);
    }
};

// Writes every row's history through mla_latent_write, then runs the decode.
struct Loaded {
    Gpu<half> k, v, q, kv_b, out;
    Gpu<int> tables, ctx;
    Gpu<char> scratch;
    imp::MlaLatentDecodeArgs a;

    explicit Loaded(const Case& c)
        : k(c.tables.size() * kBlock * 288),
          v(c.tables.size() * kBlock * 288),
          q(c.q),
          kv_b(c.kv_b),
          out(static_cast<size_t>(c.rows) * 32 * 128),
          tables(c.tables),
          ctx(c.ctx),
          scratch(imp::mla_latent_scratch_bytes(c.rows, kShape)) {
        std::vector<int> pos(c.max_ctx);
        for (int i = 0; i < c.max_ctx; ++i)
            pos[i] = i;
        const Gpu<int> dpos(pos);
        const Gpu<half> lat(c.latent), rope(c.rope);
        for (int r = 0; r < c.rows; ++r) {
            const imp::MlaLatentCacheView one{k.p, v.p, tables.p + (static_cast<size_t>(r) * c.max_blocks),
                                              c.max_blocks, kBlock};
            imp::mla_latent_write(lat.p + (static_cast<size_t>(r) * c.max_ctx * 512),
                                  rope.p + (static_cast<size_t>(r) * c.max_ctx * 64), 64, dpos.p, c.max_ctx,
                                  false, kShape, one, nullptr);
        }
        cudaDeviceSynchronize();
        a = {.q = q.p,
             .kv_b = kv_b.p,
             .cache = {k.p, v.p, tables.p, c.max_blocks, kBlock},
             .context_lens = ctx.p,
             .rows = c.rows,
             .max_context = c.max_ctx,
             .scale = 0.0721688f,
             .out = out.p,
             .scratch = scratch.p};
    }
};

double rel_err(const Case& c, const std::vector<half>& got) {
    double e2 = 0, n2 = 0;
    for (int r = 0; r < c.rows; ++r)
        for (int h = 0; h < 32; h += 7) {
            const half* w = c.kv_b.data() + (static_cast<size_t>(h) * 256 * 512);
            const half* qh = c.q.data() + ((static_cast<size_t>(r) * 32 + h) * kHd);
            std::vector<double> s(c.ctx[r]);
            double m = -1e300;
            for (int t = 0; t < c.ctx[r]; ++t) {
                const half* l = c.latent.data() + ((static_cast<size_t>(r) * c.max_ctx + t) * 512);
                const half* pe = c.rope.data() + ((static_cast<size_t>(r) * c.max_ctx + t) * 64);
                double x = 0;
                for (int i = 0; i < 64; ++i)
                    x += double(__half2float(qh[i])) * __half2float(pe[i]);
                for (int d = 0; d < 128; ++d) {
                    double key = 0;
                    for (int i = 0; i < 512; ++i)
                        key += double(__half2float(w[(d * 512) + i])) * __half2float(l[i]);
                    x += key * __half2float(qh[64 + d]);
                }
                s[t] = x * 0.0721688f;
                m = std::max(m, s[t]);
            }
            double den = 0;
            std::vector<double> lat(512, 0.0);
            for (int t = 0; t < c.ctx[r]; ++t) {
                const double p = std::exp(s[t] - m);
                den += p;
                const half* l = c.latent.data() + ((static_cast<size_t>(r) * c.max_ctx + t) * 512);
                for (int i = 0; i < 512; ++i)
                    lat[i] += p * __half2float(l[i]);
            }
            for (int d = 0; d < 128; ++d) {
                double want = 0;
                for (int i = 0; i < 512; ++i)
                    want += double(__half2float(w[((128 + d) * 512) + i])) * lat[i] / den;
                const double g = __half2float(got[((static_cast<size_t>(r) * 32 + h) * 128) + d]);
                e2 += (g - want) * (g - want);
                n2 += want * want;
            }
        }
    return std::sqrt(e2 / n2);
}

TEST(MlaLatentKernel, DecodeMatchesTheMaterializedReference) {
    SKIP_IF_NO_CUDA();
    for (const std::vector<int>& ctx :
         {std::vector<int>{1}, {33, 1, 700}, {1025}, {2000, 15, 16, 17, 1999}}) {
        const Case c(ctx);
        Loaded run(c);
        imp::mla_latent_decode(run.a, kShape);
        std::vector<half> got(static_cast<size_t>(c.rows) * 32 * 128);
        ASSERT_EQ(cudaMemcpy(got.data(), run.out.p, got.size() * sizeof(half), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_LT(rel_err(c, got), 1e-3) << c.rows << " rows, " << c.max_ctx << " tokens";
    }
}

// What a prefill chunk reads back is the bits the write stored, also from the middle of a block.
TEST(MlaLatentKernel, GatherReturnsTheWrittenRows) {
    SKIP_IF_NO_CUDA();
    const Case c({77});
    const Loaded g(c);
    constexpr int kFirst = 21;
    const int n = 77 - kFirst;
    const Gpu<half> lat(static_cast<size_t>(n) * 512), rope(static_cast<size_t>(n) * 64);
    imp::mla_latent_gather(g.a.cache, kFirst, n, lat.p, rope.p, kShape, nullptr);
    std::vector<half> l(static_cast<size_t>(n) * 512), r(static_cast<size_t>(n) * 64);
    ASSERT_EQ(cudaMemcpy(l.data(), lat.p, l.size() * sizeof(half), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(r.data(), rope.p, r.size() * sizeof(half), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(std::memcmp(l.data(), c.latent.data() + (kFirst * 512), l.size() * sizeof(half)), 0);
    EXPECT_EQ(std::memcmp(r.data(), c.rope.data() + (kFirst * 64), r.size() * sizeof(half)), 0);
}

TEST(MlaLatentKernel, OtherGeometriesAreRefused) {
    MlaLatentShape s = kShape;
    EXPECT_TRUE(imp::mla_latent_supported(s));
    s.kv_lora = 256;
    EXPECT_FALSE(imp::mla_latent_supported(s));
}

TEST(MlaLatentKernel, DISABLED_Bench) {
    SKIP_IF_NO_CUDA();
    for (const auto& [rows, ctx] : {std::pair{1, 512}, {1, 4096}, {1, 16384}, {8, 512}, {8, 4096}}) {
        const Case c(std::vector<int>(rows, ctx));
        Loaded run(c);
        for (int round = 0; round < 3; ++round) {
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 300; ++i)
                imp::mla_latent_decode(run.a, kShape);
            cudaDeviceSynchronize();
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            std::printf("rows %d ctx %d splits %d: %.1f us per layer\n", rows, ctx,
                        imp::mla_latent_splits(rows, ctx), us / 300);
        }
    }
}

}  // namespace
