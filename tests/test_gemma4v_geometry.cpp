// Gemma-4 aspect-preserving image geometry (vision/gemma4v_geometry.h). Oracle: HF transformers 5.25.1
// image_processing_gemma4.get_aspect_ratio_preserving_size(h, w, 16, max_soft * 9, 3), every
// supported max_soft_tokens, printed by a CPU container run (B-175). gemma4v_preprocess vs HF
// Gemma4ImageProcessorPil on a committed PNG.

#include "vision/gemma4v_geometry.h"
#include "vision/image_decode.h"
#include "vision/image_processor.h"

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace imp {
namespace {

struct HfCase {
    int max_soft, h, w, th, tw, tokens;
};

// {max_soft_tokens, height, width, HF target height, HF target width, soft tokens}
// clang-format off: one HF case per line
constexpr HfCase kHf[] = {
    {280, 768, 768, 768, 768, 256},
    {280, 480, 640, 672, 912, 266},
    {280, 640, 480, 912, 672, 266},
    {280, 1080, 1920, 576, 1056, 264},
    {280, 1920, 1080, 1056, 576, 264},
    {280, 100, 3000, 144, 4368, 273},
    {280, 3000, 100, 4368, 144, 273},
    {280, 1, 1, 768, 768, 256},
    {280, 50, 50, 768, 768, 256},
    {280, 300, 2000, 288, 2064, 258},
    {280, 2000, 300, 2064, 288, 258},
    {280, 777, 1234, 624, 1008, 273},
    {280, 4032, 3024, 912, 672, 266},
    {280, 17, 9000, 48, 13440, 280},
    {280, 9000, 17, 13440, 48, 280},
    {280, 512, 512, 768, 768, 256},
    {280, 1024, 768, 912, 672, 266},
    {280, 48, 48, 768, 768, 256},
    {280, 720, 1280, 576, 1056, 264},
    {280, 1000, 1001, 768, 768, 256},
    {70, 768, 768, 384, 384, 64},
    {70, 480, 640, 336, 432, 63},
    {70, 640, 480, 432, 336, 63},
    {70, 1080, 1920, 288, 528, 66},
    {70, 1920, 1080, 528, 288, 66},
    {70, 100, 3000, 48, 2160, 45},
    {70, 3000, 100, 2160, 48, 45},
    {70, 1, 1, 384, 384, 64},
    {70, 50, 50, 384, 384, 64},
    {70, 300, 2000, 144, 1008, 63},
    {70, 2000, 300, 1008, 144, 63},
    {70, 777, 1234, 288, 480, 60},
    {70, 4032, 3024, 432, 336, 63},
    {70, 17, 9000, 48, 3360, 70},
    {70, 9000, 17, 3360, 48, 70},
    {70, 512, 512, 384, 384, 64},
    {70, 1024, 768, 432, 336, 63},
    {70, 48, 48, 384, 384, 64},
    {70, 720, 1280, 288, 528, 66},
    {70, 1000, 1001, 384, 384, 64},
    {140, 768, 768, 528, 528, 121},
    {140, 480, 640, 480, 624, 130},
    {140, 640, 480, 624, 480, 130},
    {140, 1080, 1920, 384, 720, 120},
    {140, 1920, 1080, 720, 384, 120},
    {140, 100, 3000, 96, 3072, 128},
    {140, 3000, 100, 3072, 96, 128},
    {140, 1, 1, 528, 528, 121},
    {140, 50, 50, 528, 528, 121},
    {140, 300, 2000, 192, 1440, 120},
    {140, 2000, 300, 1440, 192, 120},
    {140, 777, 1234, 432, 672, 126},
    {140, 4032, 3024, 624, 480, 130},
    {140, 17, 9000, 48, 6720, 140},
    {140, 9000, 17, 6720, 48, 140},
    {140, 512, 512, 528, 528, 121},
    {140, 1024, 768, 624, 480, 130},
    {140, 48, 48, 528, 528, 121},
    {140, 720, 1280, 384, 720, 120},
    {140, 1000, 1001, 528, 528, 121},
    {560, 768, 768, 1104, 1104, 529},
    {560, 480, 640, 960, 1296, 540},
    {560, 640, 480, 1296, 960, 540},
    {560, 1080, 1920, 816, 1488, 527},
    {560, 1920, 1080, 1488, 816, 527},
    {560, 100, 3000, 192, 6192, 516},
    {560, 3000, 100, 6192, 192, 516},
    {560, 1, 1, 1104, 1104, 529},
    {560, 50, 50, 1104, 1104, 529},
    {560, 300, 2000, 432, 2928, 549},
    {560, 2000, 300, 2928, 432, 549},
    {560, 777, 1234, 864, 1392, 522},
    {560, 4032, 3024, 1296, 960, 540},
    {560, 17, 9000, 48, 26112, 544},
    {560, 9000, 17, 26112, 48, 544},
    {560, 512, 512, 1104, 1104, 529},
    {560, 1024, 768, 1296, 960, 540},
    {560, 48, 48, 1104, 1104, 529},
    {560, 720, 1280, 816, 1488, 527},
    {560, 1000, 1001, 1104, 1104, 529},
    {1120, 768, 768, 1584, 1584, 1089},
    {1120, 480, 640, 1344, 1824, 1064},
    {1120, 640, 480, 1824, 1344, 1064},
    {1120, 1080, 1920, 1200, 2112, 1100},
    {1120, 1920, 1080, 2112, 1200, 1100},
    {1120, 100, 3000, 288, 8784, 1098},
    {1120, 3000, 100, 8784, 288, 1098},
    {1120, 1, 1, 1584, 1584, 1089},
    {1120, 50, 50, 1584, 1584, 1089},
    {1120, 300, 2000, 576, 4128, 1032},
    {1120, 2000, 300, 4128, 576, 1032},
    {1120, 777, 1234, 1248, 2016, 1092},
    {1120, 4032, 3024, 1824, 1344, 1064},
    {1120, 17, 9000, 48, 36960, 770},
    {1120, 9000, 17, 36960, 48, 770},
    {1120, 512, 512, 1584, 1584, 1089},
    {1120, 1024, 768, 1824, 1344, 1064},
    {1120, 48, 48, 1584, 1584, 1089},
    {1120, 720, 1280, 1200, 2112, 1100},
    {1120, 1000, 1001, 1584, 1584, 1089},
};
// clang-format on

TEST(Gemma4vGeometry, MatchesHfAspectRatioPreservingSize) {
    for (const HfCase& c : kHf) {
        const auto g = gemma4v_aspect_grid(c.h, c.w, 16, c.max_soft, 3);
        ASSERT_TRUE(g) << c.h << "x" << c.w << " @" << c.max_soft << ": " << g.error();
        EXPECT_EQ(g->px_h, c.th) << c.h << "x" << c.w << " @" << c.max_soft;
        EXPECT_EQ(g->px_w, c.tw) << c.h << "x" << c.w << " @" << c.max_soft;
        EXPECT_EQ(g->tokens, c.tokens) << c.h << "x" << c.w << " @" << c.max_soft;
        EXPECT_EQ(g->grid_h * 16, g->px_h);
        EXPECT_EQ(g->grid_w * 16, g->px_w);
        EXPECT_LE(g->tokens, c.max_soft);
    }
}

TEST(Gemma4vGeometry, SquareIsTheOldFixedSquare) {
    // The square imp fed before B-175: floor(sqrt(280)) = 16 cells a side, 768 px, 256 tokens.
    const auto g = gemma4v_aspect_grid(1000, 1000, 16, 280, 3);
    ASSERT_TRUE(g);
    EXPECT_EQ(g->px_h, 768);
    EXPECT_EQ(g->px_w, 768);
    EXPECT_EQ(g->tokens, 256);
}

TEST(Gemma4vGeometry, RefusesNonPositiveInput) {
    EXPECT_FALSE(gemma4v_aspect_grid(0, 10, 16, 280, 3));
    EXPECT_FALSE(gemma4v_aspect_grid(10, -1, 16, 280, 3));
    EXPECT_FALSE(gemma4v_aspect_grid(10, 10, 0, 280, 3));
    EXPECT_FALSE(gemma4v_aspect_grid(10, 10, 16, 0, 3));
    EXPECT_FALSE(gemma4v_aspect_grid(10, 10, 16, 280, 0));
}

// Gemma-4-26B-A4B / E4B processor defaults: 768 px square, patch 16, pool 3, 280 soft tokens,
// pixels (px / 255 - 0.5) / 0.5.
Gemma4vPreprocessConfig tower_config() { return {}; }

// [3, h, w] FP16 back to [h, w, 3] u8: (v + 1) * 127.5, exact (FP16 steps < 1 / 255 on [-1, 1]).
std::vector<int> to_u8_hwc(const ImageData& img) {
    const size_t n = static_cast<size_t>(img.width) * img.height;
    std::vector<int> out(n * 3);
    for (size_t c = 0; c < 3; ++c)
        for (size_t i = 0; i < n; ++i)
            out[(i * 3) + c] = static_cast<int>(
                std::lrint((__half2float(img.pixels[(c * n) + i]) + 1.0) * 127.5));
    return out;
}

// HF Gemma4ImageProcessorPil (transformers 5.22.1, CPU container) on internvl/synth_300x200.png
// (200 wide, 300 high): 960 x 624 px, 60 x 39 patches, 260 soft tokens; its pixel_values are PIL bicubic
// of that size, byte sum 226246238, sum of byte * (HWC index % 251) 28280966266.
TEST(Gemma4vPreprocess, TallPictureMatchesHfPil) {
    DecodedImage raw;
    ASSERT_TRUE(decode_image_file(std::string(IMP_TEST_FIXTURES_DIR) + "/internvl/synth_300x200.png", raw));
    ASSERT_EQ(raw.width, 200);
    ASSERT_EQ(raw.height, 300);
    ImageData img;
    ASSERT_TRUE(gemma4v_preprocess(raw.rgb.data(), raw.width, raw.height, tower_config(), img));
    EXPECT_EQ(img.height, 960);
    EXPECT_EQ(img.width, 624);
    EXPECT_EQ(img.grid_h, 60);
    EXPECT_EQ(img.grid_w, 39);
    EXPECT_EQ(img.tokens, 260);
    EXPECT_EQ(img.soft_tokens(256), 260);
    const std::vector<int> u8 = to_u8_hwc(img);
    int64_t sum = 0, wsum = 0;
    for (size_t i = 0; i < u8.size(); ++i) {
        sum += u8[i];
        wsum += static_cast<int64_t>(u8[i]) * static_cast<int64_t>(i % 251);
    }
    EXPECT_EQ(sum, 226246238);
    EXPECT_EQ(wsum, 28280966266);
}

// A square picture keeps the pre-B-175 path byte for byte: 768 x 768, 256 tokens.
TEST(Gemma4vPreprocess, SquareKeepsTheFixedSquarePath) {
    const std::string png = std::string(IMP_TEST_FIXTURES_DIR) + "/vision_test_64.png";
    const Gemma4vPreprocessConfig cfg = tower_config();
    ImageData before;
    ASSERT_TRUE(load_and_preprocess_image(png, cfg.square, cfg.mean, cfg.std, before));
    DecodedImage raw;
    ASSERT_TRUE(decode_image_file(png, raw));
    ASSERT_EQ(raw.width, raw.height);
    ImageData now;
    ASSERT_TRUE(gemma4v_preprocess(raw.rgb.data(), raw.width, raw.height, cfg, now));
    EXPECT_EQ(now.width, 768);
    EXPECT_EQ(now.height, 768);
    EXPECT_EQ(now.grid_h, 48);
    EXPECT_EQ(now.grid_w, 48);
    EXPECT_EQ(now.tokens, 256);
    ASSERT_EQ(now.pixels.size(), before.pixels.size());
    EXPECT_EQ(std::memcmp(now.pixels.data(), before.pixels.data(), now.pixels.size() * sizeof(half)), 0);
}

// Already HF's target size: no resize (HF skips it too). 576 x 1056 -> 36 x 66 patches, 264 tokens.
TEST(Gemma4vPreprocess, TargetSizeIsNotResampled) {
    const int h = 576, w = 1056;
    std::vector<uint8_t> rgb(static_cast<size_t>(h) * w * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = static_cast<uint8_t>((i * 7) % 256);
    ImageData img;
    ASSERT_TRUE(gemma4v_preprocess(rgb.data(), w, h, tower_config(), img));
    EXPECT_EQ(img.grid_h, 36);
    EXPECT_EQ(img.grid_w, 66);
    EXPECT_EQ(img.tokens, 264);
    const std::vector<int> u8 = to_u8_hwc(img);
    ASSERT_EQ(u8.size(), rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i)
        ASSERT_EQ(u8[i], rgb[i]) << i;
}

}  // namespace
}  // namespace imp
