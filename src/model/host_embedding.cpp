#include "model/host_embedding.h"

#include "core/fp_bits.h"
#include "core/logging.h"
#include "model/weight_upload_traits.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>

namespace imp {

namespace {

// The device upload's rounding (stage_bf16 / F32 staging), so both placements hold the same bits.
uint16_t to_half_bits(float f) { return wupload::float_to_fp16(f); }

void convert_range(const void* src, QType q, size_t lo, size_t hi, uint16_t* dst) {
    if (q == QType::F16) {
        std::memcpy(dst + lo, static_cast<const uint16_t*>(src) + lo, (hi - lo) * sizeof(uint16_t));
    } else if (q == QType::BF16) {
        const auto* s = static_cast<const uint16_t*>(src);
        for (size_t i = lo; i < hi; ++i)
            dst[i] = to_half_bits(bf16_to_float(s[i]));
    } else {
        const auto* s = static_cast<const float*>(src);
        for (size_t i = lo; i < hi; ++i)
            dst[i] = to_half_bits(s[i]);
    }
}

// Rows [lo, hi) of an NVFP4 table, then the RMS norm in FP32.
void nvfp4_rows_to_fp16(const Tensor& emb, float rms_eps, int64_t lo, int64_t hi, uint16_t* dst) {
    const int64_t packed = emb.shape[1], k = 2 * packed;
    std::vector<float> x(static_cast<size_t>(k));
    for (int64_t r = lo; r < hi; ++r) {
        nvfp4_row_to_float(static_cast<const uint8_t*>(emb.data) + (r * packed),
                           static_cast<const uint8_t*>(emb.scales) + (r * (packed / 8)), emb.tensor_scale, k,
                           x.data());
        double ssq = 0.0;
        for (const float v : x)
            ssq += static_cast<double>(v) * v;
        const double ms = ssq / static_cast<double>(k);
        const float inv = rms_eps > 0.0f ? static_cast<float>(1.0 / std::sqrt(ms + rms_eps)) : 1.0f;
        for (int64_t i = 0; i < k; ++i)
            dst[(r * k) + i] = to_half_bits(x[static_cast<size_t>(i)] * inv);
    }
}

}  // namespace

void nvfp4_row_to_float(const uint8_t* packed, const uint8_t* scales, float tensor_scale, int64_t k,
                        float* out) {
    static constexpr float kFp4[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    for (int64_t b = 0; b < k / 2; ++b) {
        const float scale = e4m3_to_float(scales[b / 8]) * tensor_scale;
        out[2 * b] = kFp4[packed[b] & 0xF] * scale;
        out[(2 * b) + 1] = kFp4[packed[b] >> 4] * scale;
    }
}

bool host_embedding_supported(QType q) {
    return q == QType::F32 || q == QType::F16 || q == QType::BF16 || q == QType::Q8_0 || q == QType::Q6_K;
}

void embedding_to_fp16(const void* src, QType q, size_t n, uint16_t* dst, unsigned threads) {
    threads = std::max(1u, threads);
    const size_t chunk = (n + threads - 1) / threads;
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads && t * chunk < n; ++t)
        pool.emplace_back(convert_range, src, q, t * chunk, std::min(n, (t + 1) * chunk), dst);
    convert_range(src, q, 0, std::min(n, chunk), dst);
    for (auto& th : pool)
        th.join();
}

void nvfp4_embedding_to_fp16(const Tensor& emb, float rms_eps, uint16_t* dst, unsigned threads) {
    const int64_t rows = emb.shape[0], packed = emb.shape[1];
    threads = std::max(1u, threads);
    const int64_t chunk = (rows + threads - 1) / threads;
    std::vector<std::thread> pool;
    for (int64_t lo = chunk; lo < rows; lo += chunk)
        pool.emplace_back(nvfp4_rows_to_fp16, std::cref(emb), rms_eps, lo, std::min(rows, lo + chunk), dst);
    nvfp4_rows_to_fp16(emb, rms_eps, 0, std::min(rows, chunk), dst);
    for (auto& th : pool)
        th.join();
    IMP_LOG_DEBUG("token embedding: %lld NVFP4 rows of %lld decoded", static_cast<long long>(rows),
                  static_cast<long long>(2 * packed));
}

bool place_embedding_on_host(Tensor& emb, std::vector<PinnedBuffer>& pins, float rms_eps) {
    const bool nvfp4 = emb.qtype == QType::NVFP4 && emb.scales != nullptr && emb.shape[1] % 8 == 0;
    if (!emb.data || emb.on_device || emb.ndim != 2 || !(nvfp4 || host_embedding_supported(emb.qtype)))
        return false;
    if (rms_eps > 0.0f && !nvfp4)
        return false;  // the caller refuses the load: no other table is normalized here
    const bool raw = emb.qtype == QType::Q8_0 || emb.qtype == QType::Q6_K;
    const int64_t cols = nvfp4 ? 2 * emb.shape[1] : emb.shape[1];
    const size_t n = static_cast<size_t>(emb.shape[0]) * static_cast<size_t>(cols);
    const size_t bytes = raw ? qtype_row_bytes(emb.qtype, emb.shape[1]) * static_cast<size_t>(emb.shape[0])
                             : n * sizeof(uint16_t);
    PinnedBuffer buf = PinnedBuffer::acquire_filled(bytes, HostPinnedKind::Mapped, [&](void* host) {
        const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        if (raw)
            std::memcpy(host, emb.data, bytes);
        else if (nvfp4)
            nvfp4_embedding_to_fp16(emb, rms_eps, static_cast<uint16_t*>(host), threads);
        else
            embedding_to_fp16(emb.data, emb.qtype, n, static_cast<uint16_t*>(host), threads);
    });
    if (!buf || !buf.device()) {
        IMP_LOG_WARN("token embedding: %.1f MiB mapped pinned allocation failed%s", bytes / (1024.0 * 1024.0),
                     nvfp4 ? "" : ", keeping it in VRAM");
        return false;
    }
    emb.data = buf.device();
    if (nvfp4) {
        emb.shape[1] = cols;
        emb.scales = nullptr;
        emb.tensor_scale = 1.0f;
    }
    if (!raw)
        emb.qtype = QType::F16;
    emb.on_device = true;
    emb.compute_strides();
    IMP_LOG_INFO("token embedding: [%lld x %lld] %s in mapped pinned host memory (%.1f MiB off the device)",
                 static_cast<long long>(emb.shape[0]), static_cast<long long>(emb.shape[1]),
                 qtype_name(emb.qtype), bytes / (1024.0 * 1024.0));
    pins.push_back(std::move(buf));
    return true;
}

}  // namespace imp
