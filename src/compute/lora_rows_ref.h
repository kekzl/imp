#pragma once

// Host twin of lora_delta_rows_gathered (compute/lora_rows.h, roadmap row 129): the kernels' summation
// order per row (256 thread partials over 16-byte chunks, warp butterfly, warps 0..7 in order), fp16 as
// raw bits so the CPU lane links it. Products accumulate with fma where nvcc contracts them (--fmad=true).

#include "core/fp_bits.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace imp {

struct LoraSlotPairHost {
    const uint16_t* A = nullptr;  // [r, K]
    const uint16_t* B = nullptr;  // [N, r]
    int r = 0;
    float scale = 1.0f;
};

namespace lora_ref_detail {

inline constexpr int kThreads = 256;
inline constexpr int kInFlight = 4;

// One rank entry: dot(A[j, :], x) in the A kernel's order. vec: K and ldx multiples of 8 (and 16-byte
// aligned device buffers, which every adapter upload and activation buffer is).
inline float a_dot(const uint16_t* arow, const uint16_t* xrow, int K, bool vec) {
    std::array<float, kThreads> part{};
    for (int tid = 0; tid < kThreads; ++tid) {
        float acc = 0.0f;
        if (vec) {
            const int n8 = K / 8;
            for (int base = tid; base < n8; base += kInFlight * kThreads)
                for (int u = 0; u < kInFlight; ++u) {
                    const int i = base + (u * kThreads);
                    float s = 0.0f;
                    if (i < n8)
                        for (int e = 0; e < 8; ++e)
                            s = std::fma(half_to_float(arow[(8 * i) + e]), half_to_float(xrow[(8 * i) + e]),
                                         s);
                    acc += s;
                }
        } else {
            for (int k = tid; k < K; k += kThreads)
                acc = std::fma(half_to_float(arow[k]), half_to_float(xrow[k]), acc);
        }
        part[static_cast<size_t>(tid)] = acc;
    }
    float total = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) {
        std::array<float, 32> v{};
        for (int l = 0; l < 32; ++l)
            v[static_cast<size_t>(l)] = part[(static_cast<size_t>(w) * 32) + static_cast<size_t>(l)];
        for (int o = 16; o > 0; o >>= 1) {
            std::array<float, 32> nv{};
            for (int l = 0; l < 32; ++l)
                nv[static_cast<size_t>(l)] = v[static_cast<size_t>(l)] + v[static_cast<size_t>(l ^ o)];
            v = nv;
        }
        total += v[0];
    }
    return total;
}

}  // namespace lora_ref_detail

// y[i] += table[row_slot[i]] delta for every row with a slot >= 0 and a pair; other rows stay unchanged.
inline void lora_gather_rows_host(std::span<const LoraSlotPairHost> table, std::span<const int> row_slot,
                                  int K, int N, const uint16_t* x, int ldx, uint16_t* y, int ldy) {
    const bool vec = K % 8 == 0 && ldx % 8 == 0;
    std::vector<float> t;
    for (size_t row = 0; row < row_slot.size(); ++row) {
        const int slot = row_slot[row];
        if (slot < 0 || static_cast<size_t>(slot) >= table.size())
            continue;
        const LoraSlotPairHost& p = table[static_cast<size_t>(slot)];
        if (p.A == nullptr || p.B == nullptr || p.r <= 0)
            continue;
        const uint16_t* xrow = x + (row * static_cast<size_t>(ldx));
        t.assign(static_cast<size_t>(p.r), 0.0f);
        for (int j = 0; j < p.r; ++j)
            t[static_cast<size_t>(j)] = lora_ref_detail::a_dot(p.A + (static_cast<size_t>(j) * K), xrow, K,
                                                               vec);
        uint16_t* yrow = y + (row * static_cast<size_t>(ldy));
        for (int i = 0; i < N; ++i) {
            const uint16_t* brow = p.B + (static_cast<size_t>(i) * p.r);
            float acc = 0.0f;
            for (int k = 0; k < p.r; ++k)
                acc = std::fma(half_to_float(brow[k]), t[static_cast<size_t>(k)], acc);
            yrow[i] = float_to_half(std::fma(p.scale, acc, half_to_float(yrow[i])));
        }
    }
}

}  // namespace imp
