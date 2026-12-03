#include "model/fp8_block_widen.h"
#include "core/fp_bits.h"
#include "core/logging.h"
#include "memory/weight_snapshot.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <thread>

namespace imp {

namespace {

constexpr int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

const std::string kWeight = ".weight";
const std::string kScaleInv = "_scale_inv";

bool is_mtp_name(const std::string& name) {
    return name.starts_with("mtp.") || name.starts_with("model.mtp.");
}

float scale_at(const Tensor& s, int64_t i) {
    if (s.qtype == QType::F32)
        return static_cast<const float*>(s.data)[i];
    if (s.qtype == QType::F16)
        return half_to_float(static_cast<const uint16_t*>(s.data)[i]);
    return bf16_to_float(static_cast<const uint16_t*>(s.data)[i]);
}

// Rows [r0, r1) of one weight: dst = e4m3 * scale of the row's tile, BF16 round-to-nearest-even.
void widen_rows(const uint8_t* q, const Tensor& s, int64_t k, int b, int64_t r0, int64_t r1, uint16_t* dst,
                const std::array<float, 256>& lut) {
    const int64_t sc = s.shape[1];
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t srow = (r / b) * sc;
        for (int64_t c = 0; c < k; ++c)
            dst[(r * k) + c] = float_to_bf16(lut[q[(r * k) + c]] * scale_at(s, srow + (c / b)));
    }
}

}  // namespace

int derive_fp8_block_edge(int64_t n, int64_t k, int64_t scale_rows, int64_t scale_cols) {
    if (n <= 0 || k <= 0 || scale_rows <= 0 || scale_cols <= 0)
        return 0;
    auto explains = [&](int64_t b) {
        return b > 0 && ceil_div(n, b) == scale_rows && ceil_div(k, b) == scale_cols;
    };
    if (const int64_t from_rows = ceil_div(n, scale_rows); explains(from_rows))
        return static_cast<int>(from_rows);
    // A dimension that is not a multiple leaves B underdetermined: only the edges quantizers use.
    for (const int64_t b : {128, 64, 256, 32, 512}) {
        if (explains(b))
            return static_cast<int>(b);
    }
    return 0;
}

namespace {

struct Pair {
    Tensor* w;
    const std::string* grid;
    int b;
};

bool is_grid_dtype(QType t) { return t == QType::BF16 || t == QType::F32 || t == QType::F16; }

// Every non-MTP `.weight` with a `.weight_scale_inv` beside it; `bytes` = their BF16 size.
std::vector<Pair> collect_pairs(std::unordered_map<std::string, Tensor>& map, size_t& bytes) {
    std::vector<Pair> pairs;
    for (auto& [name, w] : map) {
        if (!name.ends_with(kWeight) || is_mtp_name(name))
            continue;
        const auto it = map.find(name + kScaleInv);
        if (it == map.end())
            continue;
        const Tensor& s = it->second;
        if (w.qtype != QType::FP8_E4M3 || w.ndim != 2 || s.ndim != 2 || w.on_device || s.on_device ||
            !is_grid_dtype(s.qtype))
            throw std::runtime_error("FP8 block scale " + it->first +
                                     ": weight or grid of unexpected dtype / rank");
        const int b = derive_fp8_block_edge(w.shape[0], w.shape[1], s.shape[0], s.shape[1]);
        if (b == 0)
            throw std::runtime_error("FP8 block scale " + it->first + ": no block edge explains the grid");
        pairs.push_back({&w, &it->first, b});
        bytes += static_cast<size_t>(w.shape[0] * w.shape[1]) * sizeof(uint16_t);
    }
    return pairs;
}

// One weight, rows split over `threads`; the BF16 copy replaces the E4M3 tensor in place.
void widen_one(const Pair& p, const Tensor& s, int threads, const std::array<float, 256>& lut,
               std::vector<void*>& owned) {
    Tensor& w = *p.w;
    const int64_t n = w.shape[0];
    const int64_t k = w.shape[1];
    auto* dst = static_cast<uint16_t*>(std::malloc(static_cast<size_t>(n * k) * sizeof(uint16_t)));
    if (dst == nullptr)
        throw std::bad_alloc();
    owned.push_back(dst);
    const auto* q = static_cast<const uint8_t*>(w.data);
    std::vector<std::thread> pool;
    const int64_t step = ceil_div(n, threads);
    for (int64_t r0 = 0; r0 < n; r0 += step)
        pool.emplace_back(widen_rows, q, std::cref(s), k, p.b, r0, std::min(n, r0 + step), dst,
                          std::cref(lut));
    for (auto& t : pool)
        t.join();
    const int64_t shape[2] = {n, k};
    w = Tensor(dst, QType::BF16, 2, shape, /*on_device=*/false);
}

}  // namespace

int widen_fp8_block_pairs(std::unordered_map<std::string, Tensor>& map, std::vector<void*>& owned,
                          size_t* extra_bytes) {
    size_t bytes = 0;
    const std::vector<Pair> pairs = collect_pairs(map, bytes);
    // BF16 is twice the checkpoint: a 27B FP8 release widens to 51.75 GiB of host RAM.
    if (!pairs.empty() && !host_ram_spares(bytes))
        throw std::runtime_error(
            "FP8 block scales: widening " + std::to_string(pairs.size()) + " weights needs " +
            std::to_string(bytes >> 20) +
            " MiB of host RAM, more than is free; quantize it with imp-quantize instead");
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i)
        lut[i] = e4m3_to_float(static_cast<uint8_t>(i));
    const int threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 32u));
    for (const Pair& p : pairs)
        widen_one(p, map.at(*p.grid), threads, lut, owned);
    for (const Pair& p : pairs)
        map.erase(map.find(*p.grid));  // by iterator: the key string lives in the node
    for (const auto& [name, t] : map) {
        if (name.ends_with(kWeight + kScaleInv) && !is_mtp_name(name))
            throw std::runtime_error("FP8 block scale " + name + " has no E4M3 weight beside it");
    }
    if (extra_bytes != nullptr)
        *extra_bytes += bytes / 2;
    if (!pairs.empty())
        IMP_LOG_INFO("FP8 block scales: %zu weights widened to BF16 at load", pairs.size());
    return static_cast<int>(pairs.size());
}

}  // namespace imp
