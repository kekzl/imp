#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include "vision/image_processor.h"
#include "vision/image_decode.h"
#include "vision/gemma4v_geometry.h"
#include "core/logging.h"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <utility>

namespace imp {

namespace {

// Python's round(): ties go to the EVEN integer. std::round ties away from
// zero, which differs at exact .5 and would silently shift the token count.
int64_t round_half_to_even(double v) {
    const double r = std::nearbyint(v);  // honours the default FE_TONEAREST = ties-to-even
    return static_cast<int64_t>(r);
}

int64_t round_to_factor(double v, int factor) { return round_half_to_even(v / factor) * factor; }

}  // namespace

SmartResize qwen_smart_resize(int height, int width, int factor, int64_t min_pixels, int64_t max_pixels) {
    SmartResize out;
    if (height <= 0 || width <= 0 || factor <= 0)
        return out;
    const int lo = std::min(height, width), hi = std::max(height, width);
    if (static_cast<double>(hi) / static_cast<double>(lo) > 200.0) {
        IMP_LOG_WARN("smart_resize: aspect ratio %d:%d exceeds the 200:1 limit", hi, lo);
        return out;
    }

    int64_t h_bar = round_to_factor(height, factor);
    int64_t w_bar = round_to_factor(width, factor);
    const double area = static_cast<double>(height) * static_cast<double>(width);

    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(area / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        // Deliberately no max(factor, ...) guard here — upstream has none, and
        // ceil() cannot land below one factor for a positive input anyway.
        const double beta = std::sqrt(static_cast<double>(min_pixels) / area);
        h_bar = static_cast<int64_t>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(width * beta / factor)) * factor;
    }

    out.height = static_cast<int>(h_bar);
    out.width = static_cast<int>(w_bar);
    out.ok = (out.height > 0 && out.width > 0);
    return out;
}

// [h, w, 3] u8 -> [3, h, w] FP16, (px / 255 - mean) / std.
static void normalize_to_chw(const uint8_t* rgb, int w, int h, const float mean[3], const float std[3],
                             ImageData& out) {
    out.width = w;
    out.height = h;
    const int n_pixels = w * h;
    out.pixels.resize(static_cast<size_t>(3) * n_pixels);
    for (int c = 0; c < 3; c++) {
        float inv_std = 1.0f / std[c];
        for (int i = 0; i < n_pixels; i++) {
            float val = static_cast<float>(rgb[(static_cast<size_t>(i) * 3) + c]) / 255.0f;
            val = (val - mean[c]) * inv_std;
            out.pixels[(static_cast<size_t>(c) * n_pixels) + i] = __float2half(val);
        }
    }
}

static bool preprocess_pixels(const uint8_t* rgb, int w, int h, int target_size, const float mean[3],
                              const float std[3], ImageData& out) {
    // Square resize, stb default filters: Mitchell down, Catmull-Rom up (HF resamples bilinear, V-9).
    // A failed resize fails the image (a 400) instead of encoding the zero-filled buffer.
    if (target_size <= 0)
        return false;
    // Already the target square: copied, not filtered (Mitchell at scale 1 is not the identity; PIL's
    // resize to the same size is, and HF Gemma4ImageProcessor skips it).
    std::vector<uint8_t> resized(static_cast<size_t>(target_size) * target_size * 3);
    if (w == target_size && h == target_size)
        std::copy_n(rgb, resized.size(), resized.begin());
    else if (!stbir_resize_uint8_linear(rgb, w, h, w * 3, resized.data(), target_size, target_size,
                                        target_size * 3, STBIR_RGB)) {
        IMP_LOG_ERROR("image resize %dx%d -> %dx%d failed", w, h, target_size, target_size);
        return false;
    }
    normalize_to_chw(resized.data(), target_size, target_size, mean, std, out);
    return true;
}

namespace {

// Upstream resamples with PIL BICUBIC; Catmull-Rom is the closest filter stb offers. Not
// bit-identical, and doesn't need to be: the resampling difference is far below what the
// encoder is sensitive to. A frame already at the target size passes through unchanged.
bool resize_rgb(const uint8_t* rgb, int width, int height, const SmartResize& rs, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(rs.height) * rs.width * 3);
    return stbir_resize(rgb, width, height, width * 3, out.data(), rs.width, rs.height, rs.width * 3,
                        STBIR_RGB, STBIR_TYPE_UINT8, STBIR_EDGE_CLAMP, STBIR_FILTER_CATMULLROM) != nullptr;
}

// temporal[t] is the resized [h, w, 3] frame on temporal slot t (cfg.temporal_patch_size slots).
void patchify_resized(std::span<const uint8_t* const> temporal, const SmartResize& rs,
                      const QwenPatchifyConfig& cfg, QwenPatches& out) {
    const int P = cfg.patch_size, M = cfg.merge_size, T = cfg.temporal_patch_size;
    const int gh = rs.height / P, gw = rs.width / P;
    const int C = 3;
    out.grid_h = gh;
    out.grid_w = gw;
    out.tokens = gh * gw;
    out.features = C * T * P * P;
    out.data.assign(static_cast<size_t>(out.tokens) * out.features, __float2half(0.0f));

    // A u8 channel value has 256 normalised halves: one table per channel, the same expression as
    // per pixel (bit-identical), instead of a divide and a host float->half for each of 6.1M values.
    std::array<std::array<half, 256>, 3> lut;
    for (int c = 0; c < C; ++c)
        for (int raw = 0; raw < 256; ++raw)
            lut[static_cast<size_t>(c)][static_cast<size_t>(raw)] = __float2half(
                ((static_cast<uint8_t>(raw) / 255.0f) - cfg.mean[c]) / cfg.std[c]);

    // Token index follows (gh/M, gw/M, M, M); inside a token, (C, T, ph, pw).
    size_t tok = 0;
    for (int bh = 0; bh < gh / M; ++bh) {
        for (int bw = 0; bw < gw / M; ++bw) {
            for (int mh = 0; mh < M; ++mh) {
                for (int mw = 0; mw < M; ++mw, ++tok) {
                    const int patch_row = (bh * M) + mh;
                    const int patch_col = (bw * M) + mw;
                    half* dst = out.data.data() + (tok * out.features);
                    for (int c = 0; c < C; ++c) {
                        for (int t = 0; t < T; ++t) {
                            const uint8_t* frame = temporal[static_cast<size_t>(t)];
                            const std::array<half, 256>& to_half = lut[static_cast<size_t>(c)];
                            for (int ph = 0; ph < P; ++ph) {
                                const int y = (patch_row * P) + ph;
                                const size_t px = (static_cast<size_t>(y) * rs.width) +
                                                  (static_cast<size_t>(patch_col) * P);
                                const uint8_t* src = frame + (px * 3) + c;
                                half* row = dst + (((((static_cast<size_t>(c) * T) + t) * P) + ph) * P);
                                for (int pw = 0; pw < P; ++pw)
                                    row[pw] = to_half[src[static_cast<size_t>(pw) * 3]];
                            }
                        }
                    }
                }
            }
        }
    }
}

bool patchify_config_ok(const QwenPatchifyConfig& cfg) {
    return cfg.patch_size > 0 && cfg.merge_size > 0 && cfg.temporal_patch_size > 0;
}

}  // namespace

bool qwen_patchify(const uint8_t* rgb, int width, int height, const QwenPatchifyConfig& cfg,
                   QwenPatches& out) {
    if (!rgb || width <= 0 || height <= 0 || !patchify_config_ok(cfg))
        return false;

    const int factor = cfg.patch_size * cfg.merge_size;
    const SmartResize rs = qwen_smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels);
    if (!rs.ok)
        return false;

    std::vector<uint8_t> resized;
    if (!resize_rgb(rgb, width, height, rs, resized))
        return false;
    // Still image: every temporal slot is the same frame.
    const std::vector<const uint8_t*> temporal(static_cast<size_t>(cfg.temporal_patch_size), resized.data());
    patchify_resized(temporal, rs, cfg, out);
    return true;
}

SmartResize qwen_video_smart_resize(int num_frames, int height, int width, int temporal_factor, int factor,
                                    int64_t min_pixels, int64_t max_pixels) {
    SmartResize out;
    if (num_frames <= 0 || height <= 0 || width <= 0 || factor <= 0 || temporal_factor <= 0 ||
        num_frames < temporal_factor)
        return out;
    double h = height, w = width;
    if (height < factor || width < factor) {
        const double scale = std::max(static_cast<double>(factor) / height,
                                      static_cast<double>(factor) / width);
        h = std::trunc(height * scale);
        w = std::trunc(width * scale);
    }
    if (std::max(h, w) / std::min(h, w) > 200.0) {
        IMP_LOG_WARN("video smart_resize: aspect ratio %.0f:%.0f exceeds the 200:1 limit", std::max(h, w),
                     std::min(h, w));
        return out;
    }

    int64_t h_bar = round_to_factor(h, factor);
    int64_t w_bar = round_to_factor(w, factor);
    const int64_t t_bar = round_to_factor(num_frames, temporal_factor);
    const double volume = static_cast<double>(num_frames) * h * w;

    if (t_bar * h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(volume / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(h / beta / factor)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(w / beta / factor)) * factor);
    } else if (t_bar * h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / volume);
        h_bar = static_cast<int64_t>(std::ceil(h * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(w * beta / factor)) * factor;
    }

    out.height = static_cast<int>(h_bar);
    out.width = static_cast<int>(w_bar);
    out.ok = (out.height > 0 && out.width > 0);
    return out;
}

int64_t qwen_video_max_pixels(int num_frames, int temporal_factor, int64_t pair_max_pixels) {
    if (num_frames <= 0 || temporal_factor <= 0)
        return 0;
    // No shrink: t_bar*h*w <= bound. Shrink: h*w <= bound / num_frames.
    const int64_t t_bar = round_to_factor(num_frames, temporal_factor);
    return std::min<int64_t>(num_frames, t_bar) * pair_max_pixels;
}

QwenPatchifyConfig qwen_video_patchify_config() {
    QwenPatchifyConfig cfg;
    cfg.min_pixels = 4096;
    cfg.max_pixels = 25165824;
    return cfg;
}

bool qwen_patchify_video_from(size_t num_frames, int width, int height, const VideoFrameSource& frame,
                              const QwenPatchifyConfig& cfg, std::vector<QwenPatches>& out) {
    out.clear();
    if (num_frames == 0 || num_frames > static_cast<size_t>(INT_MAX) || width <= 0 || height <= 0 || !frame ||
        !patchify_config_ok(cfg))
        return false;

    const int T = cfg.temporal_patch_size;
    const int factor = cfg.patch_size * cfg.merge_size;
    const SmartResize rs = qwen_video_smart_resize(static_cast<int>(num_frames), height, width, T, factor,
                                                   cfg.min_pixels, cfg.max_pixels);
    if (!rs.ok)
        return false;

    std::vector<std::vector<uint8_t>> resized(num_frames);
    for (size_t f = 0; f < num_frames; ++f) {
        const uint8_t* src = frame(f);
        if (!src || !resize_rgb(src, width, height, rs, resized[f]))
            return false;
    }

    // Odd tail: HF pads with copies of the last frame up to a multiple of T.
    const size_t groups = (num_frames + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    out.resize(groups);
    std::vector<const uint8_t*> temporal(static_cast<size_t>(T));
    for (size_t g = 0; g < groups; ++g) {
        for (int t = 0; t < T; ++t)
            temporal[static_cast<size_t>(t)] =
                resized[std::min((g * static_cast<size_t>(T)) + static_cast<size_t>(t), num_frames - 1)]
                    .data();
        patchify_resized(temporal, rs, cfg, out[g]);
    }
    return true;
}

bool qwen_patchify_video(std::span<const uint8_t* const> frames, int width, int height,
                         const QwenPatchifyConfig& cfg, std::vector<QwenPatches>& out) {
    out.clear();
    for (const uint8_t* f : frames)
        if (!f)
            return false;
    return qwen_patchify_video_from(
        frames.size(), width, height, [&](size_t f) { return frames[f]; }, cfg, out);
}

bool qwen_patchify_encoded_video(std::span<const std::span<const uint8_t>> frames,
                                 const QwenPatchifyConfig& cfg, std::vector<QwenPatches>& out) {
    out.clear();
    DecodedImage cur;  // the one full-size frame; decode_image frees it before the next decode
    if (frames.empty() || !decode_image(frames[0], cur)) {
        IMP_LOG_ERROR("Qwen video: could not decode video frame 0 (%zu bytes)",
                      frames.empty() ? 0 : frames[0].size());
        return false;
    }
    const int w0 = cur.width, h0 = cur.height;
    const auto source = [&](size_t f) -> const uint8_t* {
        if (f > 0 && !decode_image(frames[f], cur)) {
            IMP_LOG_ERROR("Qwen video: could not decode video frame %zu (%zu bytes)", f, frames[f].size());
            return nullptr;
        }
        if (cur.width != w0 || cur.height != h0) {
            IMP_LOG_ERROR("Qwen video: frame %zu is %dx%d, frame 0 is %dx%d", f, cur.width, cur.height, w0,
                          h0);
            return nullptr;
        }
        return cur.rgb.data();
    };
    return qwen_patchify_video_from(frames.size(), w0, h0, source, cfg, out);
}

namespace {

// Pillow ImagingResample, BICUBIC (a = -0.5) or LANCZOS, 8 bpc: separable, horizontal pass first, the
// intermediate rounded and clamped to u8, 22-bit fixed-point weights. torchvision's uint8
// antialiased bicubic (what GotOcr2 runs) is a port of the same code; a float resampler differs
// by up to 18/255 at hard edges because it never clamps the intermediate.
struct ResampleTaps {
    std::vector<int> start, count;
    std::vector<int32_t> weights;  // [out, ksize]
    int ksize = 0;
};

double bicubic_filter(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0)
        return ((((a + 2.0) * x) - (a + 3.0)) * x * x) + 1.0;
    if (x < 2.0)
        return (((((x - 5.0) * x) + 8.0) * x) - 4.0) * a;
    return 0.0;
}

double lanczos_filter(double x) {
    const auto sinc = [](double v) {
        v *= std::numbers::pi;
        return v == 0.0 ? 1.0 : std::sin(v) / v;
    };
    return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

struct ResampleFilter {
    double (*fn)(double);
    double support;
};
constexpr ResampleFilter kBicubic{bicubic_filter, 2.0};
constexpr ResampleFilter kLanczos{lanczos_filter, 3.0};

ResampleTaps resample_taps(int in_size, int out_size, const ResampleFilter& filter) {
    constexpr int kPrecisionBits = 32 - 8 - 2;
    ResampleTaps t;
    const double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = filter.support * filterscale;
    t.ksize = (static_cast<int>(std::ceil(support)) * 2) + 1;
    t.start.resize(static_cast<size_t>(out_size));
    t.count.resize(static_cast<size_t>(out_size));
    t.weights.assign(static_cast<size_t>(out_size) * t.ksize, 0);
    std::vector<double> k(static_cast<size_t>(t.ksize));
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        // Truncating casts on purpose: Pillow does (int)(center -/+ support + 0.5); lround differs below 0.
        // NOLINTNEXTLINE(bugprone-incorrect-roundings)
        const int xmin = std::max(static_cast<int>(center - support + 0.5), 0);
        // NOLINTNEXTLINE(bugprone-incorrect-roundings)
        const int xmax = std::min(static_cast<int>(center + support + 0.5), in_size) - xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            k[x] = filter.fn((x + xmin - center + 0.5) / filterscale);
            ww += k[x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double w = ww != 0.0 ? k[x] / ww : k[x];
            t.weights[(static_cast<size_t>(xx) * t.ksize) + x] = static_cast<int32_t>(
                (w * (1 << kPrecisionBits)) + (w < 0.0 ? -0.5 : 0.5));
        }
        t.start[xx] = xmin;
        t.count[xx] = xmax;
    }
    return t;
}

uint8_t clip8(int64_t ss) {
    constexpr int kPrecisionBits = 32 - 8 - 2;
    const int64_t v = ss >> kPrecisionBits;
    return static_cast<uint8_t>(std::clamp<int64_t>(v, 0, 255));
}

// [h, w, 3] u8 -> [oh, ow, 3] u8.
void pil_resize_u8(const uint8_t* in, int w, int h, uint8_t* out, int ow, int oh,
                   const ResampleFilter& filter) {
    constexpr int kPrecisionBits = 32 - 8 - 2;
    const int64_t half = int64_t{1} << (kPrecisionBits - 1);
    const ResampleTaps th = resample_taps(w, ow, filter), tv = resample_taps(h, oh, filter);
    std::vector<uint8_t> mid(static_cast<size_t>(h) * ow * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                int64_t ss = half;
                const int32_t* k = &th.weights[static_cast<size_t>(x) * th.ksize];
                for (int i = 0; i < th.count[x]; ++i)
                    ss += static_cast<int64_t>(
                              in[(((static_cast<size_t>(y) * w) + th.start[x] + i) * 3) + c]) *
                          k[i];
                mid[(((static_cast<size_t>(y) * ow) + x) * 3) + c] = clip8(ss);
            }
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                int64_t ss = half;
                const int32_t* k = &tv.weights[static_cast<size_t>(y) * tv.ksize];
                for (int i = 0; i < tv.count[y]; ++i)
                    ss += static_cast<int64_t>(
                              mid[(((static_cast<size_t>(tv.start[y] + i) * ow) + x) * 3) + c]) *
                          k[i];
                out[(((static_cast<size_t>(y) * ow) + x) * 3) + c] = clip8(ss);
            }
}

}  // namespace

bool internvl_preprocess(const uint8_t* rgb, int width, int height, const InternVLPreprocessConfig& cfg,
                         std::vector<half>& patches, std::vector<uint8_t>* resized) {
    const int S = cfg.image_size, P = cfg.patch_size;
    if (!rgb || width <= 0 || height <= 0 || S <= 0 || P <= 0 || S % P != 0)
        return false;
    std::vector<uint8_t> tile(static_cast<size_t>(S) * S * 3);
    pil_resize_u8(rgb, width, height, tile.data(), S, S, kBicubic);
    const int side = S / P, features = 3 * P * P;
    patches.assign(static_cast<size_t>(side) * side * features, __float2half(0.0f));
    for (int pi = 0; pi < side * side; ++pi)
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < P; ++y)
                for (int x = 0; x < P; ++x) {
                    const int py = ((pi / side) * P) + y, px = ((pi % side) * P) + x;
                    const float v = ((tile[(((static_cast<size_t>(py) * S) + px) * 3) + c] / 255.0f) -
                                     cfg.mean[c]) /
                                    cfg.std[c];
                    patches[(static_cast<size_t>(pi) * features) + (((static_cast<size_t>(c) * P) + y) * P) +
                            x] = __float2half(v);
                }
    if (resized)
        *resized = std::move(tile);
    return true;
}

namespace {

// Iteration order of CPython's set() over the reference's candidate grids: min() keeps the first of equals,
// and for a square picture (floor, floor) and (ceil, ceil) are equal. Tuple hash = xxHash of the two ints, a
// set of up to 4 entries is an 8-slot table with perturbed probing. Slot -> grid, {-1, -1} = empty.
std::array<std::pair<int64_t, int64_t>, 8> python_set_order(
    std::span<const std::pair<int64_t, int64_t>> grids) {
    constexpr uint64_t kP1 = 11400714785074694791ULL, kP2 = 14029467366897019727ULL,
                       kP5 = 2870177450012600261ULL;
    std::array<std::pair<int64_t, int64_t>, 8> slots;
    slots.fill({-1, -1});
    for (const auto& g : grids) {
        uint64_t h = kP5;
        for (const int64_t v : {g.first, g.second})
            h = std::rotl(h + (static_cast<uint64_t>(v) * kP2), 31) * kP1;
        h += 2 ^ (kP5 ^ 3527539ULL);
        size_t i = h & 7;
        for (uint64_t perturb = h; slots[i].first >= 0 && slots[i] != g;) {
            perturb >>= 5;
            i = ((i * 5) + 1 + perturb) & 7;
        }
        slots[i] = g;
    }
    return slots;
}

}  // namespace

SmartResize muse_smart_resize(int height, int width, int cell, int max_tokens) {
    if (height <= 0 || width <= 0 || cell <= 0 || max_tokens <= 0)
        return {};
    double h = static_cast<double>(height) / cell, w = static_cast<double>(width) / cell;
    if (h * w > max_tokens) {
        const double ratio = w / h;
        h = std::sqrt(max_tokens / ratio);
        w = h * ratio;
    }
    const double want = static_cast<double>(height) / width;
    double best = std::numeric_limits<double>::infinity();
    int64_t gh = 0, gw = 0;
    const auto lo_h = static_cast<int64_t>(std::floor(h)), hi_h = static_cast<int64_t>(std::ceil(h)),
               lo_w = static_cast<int64_t>(std::floor(w)), hi_w = static_cast<int64_t>(std::ceil(w));
    const std::array<std::pair<int64_t, int64_t>, 4> grids = {
        {{lo_h, lo_w}, {lo_h, hi_w}, {hi_h, lo_w}, {hi_h, hi_w}}};
    for (const auto& [ch, cw] : python_set_order(grids)) {
        if (ch < 1 || cw < 1 || ch * cw > max_tokens)
            continue;
        const double off = std::fabs((static_cast<double>(ch) / static_cast<double>(cw)) - want);
        if (off < best) {
            best = off;
            gh = ch;
            gw = cw;
        }
    }
    if (gh == 0) {  // a sliver past max_tokens : 1: the reference's fallback, held to the budget
        gh = std::clamp<int64_t>(std::llrint(h), 1, max_tokens);
        gw = std::clamp<int64_t>(std::llrint(w), 1, max_tokens / gh);
    }
    return {.height = static_cast<int>(gh * cell), .width = static_cast<int>(gw * cell), .ok = true};
}

bool muse_patchify(const uint8_t* rgb, int width, int height, int patch_size, int max_tokens,
                   QwenPatches& out) {
    const int P = patch_size;
    const SmartResize rs = muse_smart_resize(height, width, 2 * P, max_tokens);
    if (!rgb || !rs.ok)
        return false;
    std::vector<uint8_t> px(static_cast<size_t>(rs.height) * rs.width * 3);
    if (rs.height == height && rs.width == width)
        std::copy_n(rgb, px.size(), px.data());
    else
        pil_resize_u8(rgb, width, height, px.data(), rs.width, rs.height, kLanczos);
    out.grid_h = rs.height / P;
    out.grid_w = rs.width / P;
    out.tokens = out.grid_h * out.grid_w;
    out.features = 2 * 3 * P * P;
    out.data.resize(static_cast<size_t>(out.tokens) * out.features);
    std::array<half, 256> lut;
    for (int v = 0; v < 256; ++v)
        lut[static_cast<size_t>(v)] = __float2half(((static_cast<float>(v) / 255.0f) - 0.5f) / 0.5f);
    const size_t still = static_cast<size_t>(3) * P * P;
    for (int t = 0; t < out.tokens; ++t) {
        half* dst = out.data.data() + (static_cast<size_t>(t) * out.features);
        half* at = dst;
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < P; ++y) {
                const size_t row = (static_cast<size_t>(t / out.grid_w) * P) + y;
                const uint8_t* src = px.data() +
                                     (((row * rs.width) + (static_cast<size_t>(t % out.grid_w) * P)) * 3) + c;
                for (int x = 0; x < P; ++x)
                    *at++ = lut[src[static_cast<size_t>(x) * 3]];
            }
        std::copy_n(dst, still, dst + still);  // a still image fills both temporal slots
    }
    return true;
}

bool gemma4v_preprocess(const uint8_t* rgb, int width, int height, const Gemma4vPreprocessConfig& cfg,
                        ImageData& out) {
    if (!rgb || cfg.patch <= 0 || cfg.pooling <= 0)
        return false;
    const auto g = gemma4v_aspect_grid(height, width, cfg.patch, cfg.max_soft, cfg.pooling);
    if (!g) {
        IMP_LOG_ERROR("Vision: %s", g.error().c_str());
        return false;
    }
    if (width == height) {  // HF's square target for every square picture: the fixed-square path
        if (!preprocess_pixels(rgb, width, height, cfg.square, cfg.mean, cfg.std, out))
            return false;
    } else if (g->px_w == width && g->px_h == height) {
        normalize_to_chw(rgb, width, height, cfg.mean, cfg.std, out);
    } else {
        std::vector<uint8_t> resized(static_cast<size_t>(g->px_h) * g->px_w * 3);
        pil_resize_u8(rgb, width, height, resized.data(), g->px_w, g->px_h, kBicubic);
        normalize_to_chw(resized.data(), g->px_w, g->px_h, cfg.mean, cfg.std, out);
    }
    out.grid_h = out.height / cfg.patch;
    out.grid_w = out.width / cfg.patch;
    out.tokens = (out.grid_h / cfg.pooling) * (out.grid_w / cfg.pooling);
    return true;
}

bool load_and_preprocess_image(const std::string& path, int target_size, const float mean[3],
                               const float std[3], ImageData& out) {
    DecodedImage img;
    if (!decode_image_file(path, img)) {
        IMP_LOG_ERROR("Vision: failed to load image: %s", path.c_str());
        return false;
    }

    IMP_LOG_INFO("Vision: loaded image %dx%d from %s", img.width, img.height, path.c_str());

    return preprocess_pixels(img.rgb.data(), img.width, img.height, target_size, mean, std, out);
}

bool load_and_preprocess_image_from_memory(std::span<const uint8_t> data, int target_size,
                                           const float mean[3], const float std[3], ImageData& out) {
    DecodedImage img;
    if (!decode_image(data, img)) {
        IMP_LOG_ERROR("Vision: failed to decode image from memory (%zu bytes)", data.size());
        return false;
    }

    IMP_LOG_INFO("Vision: decoded image %dx%d from memory (%zu bytes)", img.width, img.height, data.size());

    return preprocess_pixels(img.rgb.data(), img.width, img.height, target_size, mean, std, out);
}

}  // namespace imp
