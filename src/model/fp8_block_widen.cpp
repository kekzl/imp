#include "model/fp8_block_widen.h"
#include "core/fp_bits.h"
#include "core/logging.h"
#include "quant/fp8_row_quant.h"
#include "memory/weight_snapshot.h"
#include "model/multimodal_wrapper.h"

#include <algorithm>
#include <array>
#include <cmath>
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
    bool widen;  // MoE expert: BF16 (the expert paths are not checked on per-tensor FP8)
};

bool is_grid_dtype(QType t) { return t == QType::BF16 || t == QType::F32 || t == QType::F16; }

// MXFP8 vision tower (Muse Glimmer: U8 E8M0 grid): not loaded with the language model, stays as it is.
bool is_vision_mxfp8_grid(const std::string& name, const Tensor& grid) {
    return !is_grid_dtype(grid.qtype) && is_wrapper_vision_name(name);
}

// Every non-MTP `.weight` with a `.weight_scale_inv` beside it; `bytes` = host bytes of the results.
std::vector<Pair> collect_pairs(std::unordered_map<std::string, Tensor>& map, size_t& bytes) {
    std::vector<Pair> pairs;
    for (auto& [name, w] : map) {
        if (!name.ends_with(kWeight) || is_mtp_name(name))
            continue;
        const auto it = map.find(name + kScaleInv);
        if (it == map.end())
            continue;
        const Tensor& s = it->second;
        if (is_vision_mxfp8_grid(it->first, s))
            continue;
        if (w.qtype != QType::FP8_E4M3 || w.ndim != 2 || s.ndim != 2 || w.on_device || s.on_device ||
            !is_grid_dtype(s.qtype))
            throw std::runtime_error("FP8 block scale " + it->first +
                                     ": weight or grid of unexpected dtype / rank");
        const int b = derive_fp8_block_edge(w.shape[0], w.shape[1], s.shape[0], s.shape[1]);
        if (b == 0)
            throw std::runtime_error("FP8 block scale " + it->first + ": no block edge explains the grid");
        if (map.contains(name + "_scale"))
            throw std::runtime_error("FP8 block scale " + it->first + " beside a .weight_scale");
        const bool widen = name.find(".experts.") != std::string::npos;
        pairs.push_back({&w, &it->first, b, widen});
        bytes += static_cast<size_t>(w.shape[0] * w.shape[1]) * (widen ? sizeof(uint16_t) : 1);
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

// Rows [r0, r1): the largest |e4m3 * tile scale|.
void amax_rows(const uint8_t* q, const Tensor& s, int64_t k, int b, int64_t r0, int64_t r1,
               const std::array<float, 256>& lut, float* out) {
    const int64_t sc = s.shape[1];
    float m = 0.0f;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t srow = (r / b) * sc;
        for (int64_t c = 0; c < k; ++c)
            m = std::max(m, std::fabs(lut[q[(r * k) + c]] * scale_at(s, srow + (c / b))));
    }
    *out = m;
}

// Rows [r0, r1): dst = E4M3 RNE-satfinite(e4m3 * tile scale * inv).
void requant_rows(const uint8_t* q, const Tensor& s, int64_t k, int b, int64_t r0, int64_t r1, float inv,
                  uint8_t* dst, const std::array<float, 256>& lut) {
    const int64_t sc = s.shape[1];
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t srow = (r / b) * sc;
        for (int64_t c = 0; c < k; ++c)
            dst[(r * k) + c] = fp8_rows::encode(lut[q[(r * k) + c]] * scale_at(s, srow + (c / b)), inv);
    }
}

// One weight to E4M3 with one F32 scale (amax / 448): the Modelopt per-tensor form, whose native FP8
// prefill and decode kernels then serve it at 1 byte per element. The scale lands as `<m>.weight_scale`.
void requant_one(const Pair& p, const Tensor& s, int threads, const std::array<float, 256>& lut,
                 std::vector<void*>& owned, std::unordered_map<std::string, Tensor>& map) {
    Tensor& w = *p.w;
    const int64_t n = w.shape[0];
    const int64_t k = w.shape[1];
    const auto* q = static_cast<const uint8_t*>(w.data);
    const int64_t step = ceil_div(n, threads);
    std::vector<float> part(static_cast<size_t>(ceil_div(n, step)), 0.0f);
    std::vector<std::thread> pool;
    for (int64_t r0 = 0, i = 0; r0 < n; r0 += step, ++i)
        pool.emplace_back(amax_rows, q, std::cref(s), k, p.b, r0, std::min(n, r0 + step), std::cref(lut),
                          &part[static_cast<size_t>(i)]);
    for (auto& t : pool)
        t.join();
    const float scale = fp8_rows::row_scale(*std::max_element(part.begin(), part.end()));
    auto* dst = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(n * k)));
    auto* sdst = static_cast<float*>(std::malloc(sizeof(float)));
    if (dst == nullptr || sdst == nullptr) {
        std::free(dst);
        std::free(sdst);
        throw std::bad_alloc();
    }
    owned.push_back(dst);
    owned.push_back(sdst);
    *sdst = scale;
    pool.clear();
    for (int64_t r0 = 0; r0 < n; r0 += step)
        pool.emplace_back(requant_rows, q, std::cref(s), k, p.b, r0, std::min(n, r0 + step), 1.0f / scale,
                          dst, std::cref(lut));
    for (auto& t : pool)
        t.join();
    const int64_t shape[2] = {n, k};
    w = Tensor(dst, QType::FP8_E4M3, 2, shape, /*on_device=*/false);
    const int64_t one[1] = {1};
    const std::string& grid = *p.grid;
    map[grid.substr(0, grid.size() - kScaleInv.size()) + "_scale"] = Tensor(sdst, QType::F32, 1, one,
                                                                            /*on_device=*/false);
}

}  // namespace

Fp8BlockCounts convert_fp8_block_pairs(std::unordered_map<std::string, Tensor>& map,
                                       std::vector<void*>& owned) {
    size_t bytes = 0;
    const std::vector<Pair> pairs = collect_pairs(map, bytes);
    // A converted copy is host RAM on top of the mmap: a 27B FP8 release takes 25.87 GiB, 51.75 as BF16.
    if (!pairs.empty() && !host_ram_spares(bytes))
        throw std::runtime_error(
            "FP8 block scales: converting " + std::to_string(pairs.size()) + " weights needs " +
            std::to_string(bytes >> 20) +
            " MiB of host RAM, more than is free; quantize it with imp-quantize instead");
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i)
        lut[i] = e4m3_to_float(static_cast<uint8_t>(i));
    const int threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 32u));
    Fp8BlockCounts c;
    for (const Pair& p : pairs) {
        if (p.widen) {
            widen_one(p, map.at(*p.grid), threads, lut, owned);
            ++c.widened;
            c.widened_extra_bytes += static_cast<size_t>(p.w->shape[0] * p.w->shape[1]);
        } else {
            requant_one(p, map.at(*p.grid), threads, lut, owned, map);
            ++c.requantized;
        }
    }
    for (const Pair& p : pairs)
        map.erase(map.find(*p.grid));  // by iterator: the key string lives in the node
    for (const auto& [name, t] : map) {
        if (name.ends_with(kWeight + kScaleInv) && !is_mtp_name(name) && !is_vision_mxfp8_grid(name, t))
            throw std::runtime_error("FP8 block scale " + name + " has no E4M3 weight beside it");
    }
    if (!pairs.empty())
        IMP_LOG_INFO("FP8 block scales: %d weights requantized to per-tensor FP8, %d experts widened to BF16",
                     c.requantized, c.widened);
    return c;
}

void quantize_bf16_fp8_blocks(const uint16_t* src, int64_t rows, int64_t cols, int b, uint8_t* dst,
                              float* scales) {
    const int64_t tiles = cols / b;
    std::vector<float> inv(static_cast<size_t>(tiles));
    for (int64_t r0 = 0; r0 < rows; r0 += b) {
        float* srow = scales + ((r0 / b) * tiles);
        std::fill(srow, srow + tiles, 0.0f);
        for (int64_t r = r0; r < r0 + b; ++r)
            for (int64_t c = 0; c < cols; ++c)
                srow[c / b] = std::max(srow[c / b], std::fabs(bf16_to_float(src[(r * cols) + c])));
        for (int64_t t = 0; t < tiles; ++t) {
            srow[t] = fp8_rows::row_scale(srow[t]);
            inv[static_cast<size_t>(t)] = 1.0f / srow[t];
        }
        for (int64_t r = r0; r < r0 + b; ++r)
            for (int64_t c = 0; c < cols; ++c)
                dst[(r * cols) + c] = fp8_rows::encode(bf16_to_float(src[(r * cols) + c]), inv[c / b]);
    }
}

}  // namespace imp
