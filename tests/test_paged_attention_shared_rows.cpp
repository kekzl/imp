// One K/V walk for all rows of a verify chunk (attention_paged_shared_rows.cu) against an fp64 softmax.

#include <gtest/gtest.h>

#include "compute/attention_paged.h"
#include "core/tensor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "test_attention_paged_oracle_util.cuh"

namespace imp {
namespace {

constexpr int HD = 128;

struct Case {
    int rows, heads, kv_heads, base, window, block_size, pads;
    float softcap;
    bool holes;  // blocks below every window are -1 (window-only KV)
    bool tree = false;  // each row attends base and its own ancestors
};

// NVFP4 KV row codes and their values. The scale byte is E4M3 0x30..0x3F = 0.25 .. 1.875.
float e4m3_value(uint8_t s) { return std::ldexp(1.0f + (static_cast<float>(s & 7) / 8.0f), (s >> 3) - 7); }
float e2m1_value(uint8_t c) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8) != 0 ? -kMag[c & 7] : kMag[c & 7];
}

struct Kv {
    std::vector<float> val;  // [slots][kv_heads][HD]
    std::vector<half> f16;
    std::vector<uint8_t> fp4, scale;
};

Kv make_kv(size_t slots, int kv_heads, uint32_t seed, bool nvfp4) {
    Kv kv;
    const size_t n = slots * kv_heads * HD;
    kv.val.resize(n);
    if (!nvfp4) {
        kv.f16.resize(n);
        lcg_fill(kv.f16, seed, 1.0f);
        for (size_t i = 0; i < n; ++i)
            kv.val[i] = __half2float(kv.f16[i]);
        return kv;
    }
    kv.fp4.resize(n / 2);
    kv.scale.resize(n / 16);
    uint32_t s = seed;
    const auto next = [&s] { return static_cast<uint8_t>((s = s * 1664525u + 1013904223u) >> 24); };
    for (auto& b : kv.fp4)
        b = next();
    for (auto& b : kv.scale)
        b = static_cast<uint8_t>(0x20 + (next() & 0x0F));
    for (size_t i = 0; i < n; ++i)
        kv.val[i] = e2m1_value((kv.fp4[i / 2] >> ((i & 1) * 4)) & 15) * e4m3_value(kv.scale[i / 16]);
    return kv;
}

// Largest |kernel - fp64| over the real rows.
float worst_error(const Case& c, bool nvfp4) {
    const int real = c.rows - c.pads, ctx = c.base + real;
    const int blocks = (c.base + c.rows + c.block_size - 1) / c.block_size;
    const size_t slots = static_cast<size_t>(blocks) * c.block_size;
    const Kv k = make_kv(slots, c.kv_heads, 0x51u, nvfp4), v = make_kv(slots, c.kv_heads, 0x77u, nvfp4);
    std::vector<half> q(static_cast<size_t>(c.rows) * c.heads * HD);
    lcg_fill(q, 0x1F16u, 4.0f);
    // Block i sits at a permuted place: a table read off by one shows.
    std::vector<int> place(blocks);
    std::iota(place.begin(), place.end(), 0);
    std::reverse(place.begin(), place.end());
    const int lo = c.window > 0 ? std::max(c.base + 1 - c.window, 0) : 0;
    std::vector<int> row_table(blocks), table, lens;
    for (int b = 0; b < blocks; ++b)
        row_table[b] = (c.holes && (b + 1) * c.block_size <= lo) ? -1 : place[b];
    for (int r = 0; r < c.rows; ++r) {
        table.insert(table.end(), row_table.begin(), row_table.end());
        lens.push_back(r < real ? c.base + r + 1 : 1);
    }
    std::vector<int> tree{c.base, 1};
    for (int r = 1; r < c.rows; ++r) {
        const auto parent = (static_cast<uint32_t>(r) * 7919u / 5u) % static_cast<uint32_t>(r);
        tree.push_back(static_cast<int>(static_cast<uint32_t>(tree[1 + parent]) | (1u << (r & 31))));
    }
    const auto scatter = [&](const auto& src, size_t per_slot) {
        auto out = src;
        const size_t per_block = per_slot * c.block_size;
        for (int b = 0; b < blocks; ++b)
            std::copy_n(src.begin() + static_cast<ptrdiff_t>(b * per_block), per_block,
                        out.begin() + static_cast<ptrdiff_t>(place[b] * per_block));
        return out;
    };
    const size_t slot_vals = static_cast<size_t>(c.kv_heads) * HD;
    const auto upload = [&](const Kv& kv) {
        if (!nvfp4)
            return up(scatter(kv.f16, slot_vals).data(), kv.f16.size() * sizeof(half));
        return up(scatter(kv.fp4, slot_vals / 2).data(), kv.fp4.size());
    };
    void *d_k = upload(k), *d_v = upload(v), *d_ks = nullptr, *d_vs = nullptr;
    if (nvfp4) {
        d_ks = up(scatter(k.scale, slot_vals / 16).data(), k.scale.size());
        d_vs = up(scatter(v.scale, slot_vals / 16).data(), v.scale.size());
    }
    void *d_q = up(q.data(), q.size() * sizeof(half)), *d_o = up(q.data(), q.size() * sizeof(half));
    void *d_bt = up(table.data(), table.size() * sizeof(int)),
         *d_lens = up(lens.data(), lens.size() * sizeof(int)),
         *d_tree = up(tree.data(), tree.size() * sizeof(int));
    constexpr size_t kScratch = 64u << 20;
    void* scratch = nullptr;
    cudaMalloc(&scratch, kScratch);
    Tensor Q = f16_tensor(d_q, {c.rows, 1, c.heads, HD}), O = f16_tensor(d_o, {c.rows, 1, c.heads, HD});
    const QType qt = nvfp4 ? QType::NVFP4 : QType::F16;
    Tensor K = raw_tensor(d_k, qt, {blocks, c.block_size, c.kv_heads, HD});
    Tensor V = raw_tensor(d_v, qt, {blocks, c.block_size, c.kv_heads, HD});
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const bool served = paged_attention_decode_shared_rows({.Q = &Q,
                                                            .K_cache = &K,
                                                            .V_cache = &V,
                                                            .O = &O,
                                                            .K_scales = d_ks,
                                                            .V_scales = d_vs,
                                                            .block_tables = static_cast<int*>(d_bt),
                                                            .context_lens = static_cast<int*>(d_lens),
                                                            .block_size = c.block_size,
                                                            .scale = scale,
                                                            .max_context_len = ctx,
                                                            .sliding_window = c.window,
                                                            .softcap = c.softcap,
                                                            .max_blocks_per_seq = blocks,
                                                            .splitk = {.ptr = scratch, .size = kScratch},
                                                            .tree = c.tree ? static_cast<int*>(d_tree)
                                                                           : nullptr},
                                                           nvfp4);
    EXPECT_TRUE(served);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> got = read_o(d_o, q.size());
    const int n_q = c.heads / c.kv_heads;
    float worst = 0.0f;
    for (int r = 0; r < real; ++r)
        for (int h = 0; h < c.heads; ++h) {
            const size_t qo = ((static_cast<size_t>(r) * c.heads) + h) * HD;
            std::vector<int> slots;
            for (int s = 0; s < lens[r]; ++s)
                if (!c.tree || s < c.base || ((static_cast<uint32_t>(tree[1 + r]) >> (s - c.base)) & 1u) != 0)
                    slots.push_back(s);
            if (c.window > 0 && static_cast<int>(slots.size()) > c.window)
                slots.erase(slots.begin(), slots.end() - c.window);
            const auto row = [&](const Kv& kv, int s) {
                return &kv.val[((static_cast<size_t>(s) * c.kv_heads) + (h / n_q)) * HD];
            };
            std::vector<double> x(lens[r]);
            double mx = -1e300;
            for (const int s : slots) {
                double d = 0;
                for (int e = 0; e < HD; ++e)
                    d += static_cast<double>(__half2float(q[qo + e])) * row(k, s)[e];
                d *= scale;
                x[s] = c.softcap > 0 ? c.softcap * std::tanh(d / c.softcap) : d;
                mx = std::max(mx, x[s]);
            }
            double l = 0;
            std::vector<double> o(HD);
            for (const int s : slots) {
                const double p = std::exp(x[s] - mx);
                l += p;
                for (int e = 0; e < HD; ++e)
                    o[e] += p * row(v, s)[e];
            }
            for (int e = 0; e < HD; ++e) {
                const float err = std::abs(static_cast<float>(o[e] / l) - got[qo + e]);
                worst = std::isfinite(err) ? std::max(worst, err) : INFINITY;
            }
        }
    for (void* p : {d_k, d_v, d_ks, d_vs, d_q, d_o, d_bt, d_lens, d_tree, scratch})
        cudaFree(p);
    return worst;
}

// Rows 2 / 5 / 9 / 17 / 33 cover both tile sizes, warp pairs and 1 to 3 row groups of 32/2 heads.
constexpr Case kCases[] = {
    {2, 32, 2, 700, 0, 16, 0, 0.0f, false},         {5, 32, 2, 1, 0, 16, 0, 0.0f, false},
    {5, 32, 2, 3001, 0, 16, 0, 0.0f, false},        {9, 32, 2, 3001, 0, 16, 3, 0.0f, false},
    {9, 32, 2, 3001, 500, 16, 3, 0.0f, true},       {17, 32, 2, 2500, 300, 16, 0, 20.0f, true},
    {33, 32, 2, 1500, 0, 32, 4, 20.0f, false},      {33, 32, 2, 1500, 200, 32, 4, 0.0f, true},
    {9, 32, 8, 2000, 0, 16, 1, 0.0f, false},        {17, 32, 32, 900, 0, 16, 0, 0.0f, false},
    {32, 32, 2, 2005, 0, 16, 0, 0.0f, false, true}, {32, 32, 2, 2005, 500, 16, 3, 0.0f, true, true},
    {32, 32, 2, 11, 20, 16, 0, 20.0f, false, true}, {2, 32, 32, 700, 0, 16, 0, 0.0f, false, true},
};

TEST(PagedSharedRows, F16RowsMatchReference) {
    for (const Case& c : kCases)
        EXPECT_LT(worst_error(c, false), 2e-3f)
            << c.rows << " rows, base " << c.base << " window " << c.window;
}

TEST(PagedSharedRows, Nvfp4RowsMatchReference) {
    for (const Case& c : kCases)
        EXPECT_LT(worst_error(c, true), 4e-3f)
            << c.rows << " rows, base " << c.base << " window " << c.window;
}

}  // namespace
}  // namespace imp
