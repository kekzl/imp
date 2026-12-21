// Block-scaled FP8 weights (Qwen3 FP8 releases, `weight_scale_inv`) at load: dense weights requantized to
// per-tensor FP8, MoE experts widened to BF16; BF16 -> block-128 FP8 for the Qwen4 MTP experts.
#include "model/fp8_block_widen.h"
#include "core/fp_bits.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

float bf16_to_float(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
uint16_t float_to_bf16_exact(float f) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16); }

// [4, 6] weight, B = 2: grid [2, 3]; every value 1.0 (0x38) times its tile's scale, -2.0 in tile (1, 2).
constexpr float kWant[4][6] = {{1, 1, 2, 2, 4, 4},
                               {1, 1, 2, 2, 4, 4},
                               {0.5f, 0.5f, 0.25f, 0.25f, 8, 8},
                               {0.5f, 0.5f, 0.25f, 0.25f, 8, -16}};

struct Block {
    std::vector<uint8_t> q = std::vector<uint8_t>(4 * 6, 0x38);
    std::vector<uint16_t> s;
    Block() {
        q[(3 * 6) + 5] = 0xC0;
        for (float v : {1.0f, 2.0f, 4.0f, 0.5f, 0.25f, 8.0f})
            s.push_back(float_to_bf16_exact(v));
    }
    void put(std::unordered_map<std::string, imp::Tensor>& map, const std::string& m) {
        const int64_t ws[2] = {4, 6}, ss[2] = {2, 3};
        map[m + ".weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
        map[m + ".weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::BF16, 2, ss, false);
    }
};

void free_all(std::vector<void*>& owned) {
    for (void* p : owned)
        std::free(p);
}

}  // namespace

TEST(Fp8BlockWiden, DerivedEdge) {
    EXPECT_EQ(imp::derive_fp8_block_edge(2560, 9728, 20, 76), 128);  // Qwen3-4B down_proj
    EXPECT_EQ(imp::derive_fp8_block_edge(1024, 2560, 8, 20), 128);   // Qwen3-4B k_proj
    EXPECT_EQ(imp::derive_fp8_block_edge(300, 256, 3, 2), 128);      // a ragged edge: the quantizer set
    EXPECT_EQ(imp::derive_fp8_block_edge(300, 256, 7, 2), 0);        // nothing explains it
}

// amax 16 -> scale 16/448; every value times 28 is an exact E4M3 code (28, 56, 112, 14, 7, 224, -448).
TEST(Fp8BlockWiden, DenseWeightBecomesPerTensorFp8) {
    Block blk;
    std::unordered_map<std::string, imp::Tensor> map;
    blk.put(map, "model.layers.0.mlp.up_proj");
    std::vector<void*> owned;
    const imp::Fp8BlockCounts c = imp::convert_fp8_block_pairs(map, owned);
    EXPECT_EQ(c.requantized, 1);
    EXPECT_EQ(c.widened, 0);
    EXPECT_EQ(c.widened_extra_bytes, 0U);
    EXPECT_EQ(map.count("model.layers.0.mlp.up_proj.weight_scale_inv"), 0U);
    const auto& w = map.at("model.layers.0.mlp.up_proj.weight");
    ASSERT_EQ(w.qtype, imp::QType::FP8_E4M3);
    const auto& sc = map.at("model.layers.0.mlp.up_proj.weight_scale");
    ASSERT_EQ(sc.qtype, imp::QType::F32);
    ASSERT_EQ(sc.numel(), 1);
    EXPECT_FLOAT_EQ(*static_cast<const float*>(sc.data), 16.0f / 448.0f);
    const auto* d = static_cast<const uint8_t*>(w.data);
    for (int r = 0; r < 4; ++r)
        for (int c2 = 0; c2 < 6; ++c2)
            EXPECT_EQ(imp::e4m3_to_float(d[(r * 6) + c2]), kWant[r][c2] * 28.0f) << r << "," << c2;
    free_all(owned);
}

TEST(Fp8BlockWiden, ExpertWeightBecomesBf16) {
    Block blk;
    std::unordered_map<std::string, imp::Tensor> map;
    blk.put(map, "model.layers.0.mlp.experts.3.up_proj");
    std::vector<void*> owned;
    const imp::Fp8BlockCounts c = imp::convert_fp8_block_pairs(map, owned);
    EXPECT_EQ(c.widened, 1);
    EXPECT_EQ(c.requantized, 0);
    EXPECT_EQ(c.widened_extra_bytes, 24U);
    EXPECT_EQ(map.count("model.layers.0.mlp.experts.3.up_proj.weight_scale"), 0U);
    const auto& w = map.at("model.layers.0.mlp.experts.3.up_proj.weight");
    ASSERT_EQ(w.qtype, imp::QType::BF16);
    const auto* d = static_cast<const uint16_t*>(w.data);
    for (int r = 0; r < 4; ++r)
        for (int c2 = 0; c2 < 6; ++c2)
            EXPECT_EQ(bf16_to_float(d[(r * 6) + c2]), kWant[r][c2]) << r << "," << c2;
    free_all(owned);
}

TEST(Fp8BlockWiden, F32GridAndMtpStays) {
    std::vector<uint8_t> q(2 * 2, 0x38);
    std::vector<float> s = {3.0f};
    const int64_t ws[2] = {2, 2}, ss[2] = {1, 1};
    std::unordered_map<std::string, imp::Tensor> map;
    map["a.weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
    map["a.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, ss, false);
    map["mtp.layers.0.mlp.experts.0.up_proj.weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws,
                                                                   false);
    map["mtp.layers.0.mlp.experts.0.up_proj.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, ss,
                                                                             false);
    std::vector<void*> owned;
    EXPECT_EQ(imp::convert_fp8_block_pairs(map, owned).requantized, 1);
    EXPECT_FLOAT_EQ(*static_cast<const float*>(map.at("a.weight_scale").data), 3.0f / 448.0f);
    EXPECT_EQ(imp::e4m3_to_float(static_cast<const uint8_t*>(map.at("a.weight").data)[3]), 448.0f);
    EXPECT_EQ(map.at("mtp.layers.0.mlp.experts.0.up_proj.weight").qtype, imp::QType::FP8_E4M3);
    EXPECT_EQ(map.count("mtp.layers.0.mlp.experts.0.up_proj.weight_scale_inv"), 1U);
    free_all(owned);
}

// [512, 256] BF16 = a packed gate|up [2 x 256, 256] stack, B = 128: grid [4, 2]. Tile (t, u) holds values
// up to 2^(t - u) with its amax at the tile's first element; tile (3, 1) is all zero.
TEST(Fp8BlockWiden, Bf16ToBlockFp8ScalesPerTileAndSplitsPackedRows) {
    constexpr int kRows = 512, kCols = 256, kB = 128;
    std::vector<uint16_t> src(static_cast<size_t>(kRows) * kCols);
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            const int t = r / kB, u = c / kB;
            const float mag = static_cast<float>(1 << t) / static_cast<float>(1 << u);
            const bool first = r % kB == 0 && c % kB == 0;
            const float v = first ? mag : mag * (static_cast<float>(((r * 7) + (c * 3)) % 97) / 97.0f - 0.5f);
            src[(static_cast<size_t>(r) * kCols) + c] = t == 3 && u == 1 ? 0 : imp::float_to_bf16(v);
        }
    std::vector<uint8_t> q(src.size());
    std::vector<float> s(8);
    imp::quantize_bf16_fp8_blocks(src.data(), kRows, kCols, kB, q.data(), s.data());
    for (int t = 0; t < 4; ++t)
        for (int u = 0; u < 2; ++u) {
            const float amax = static_cast<float>(1 << t) / static_cast<float>(1 << u);
            EXPECT_FLOAT_EQ(s[(t * 2) + u], t == 3 && u == 1 ? 1.0f : amax / 448.0f) << t << "," << u;
            if (t != 3 || u != 1) {  // amax encodes to the top code
                EXPECT_EQ(q[(static_cast<size_t>(t) * kB * kCols) + (u * kB)], 0x7E) << t << "," << u;
            }
        }
    // Dequant within half an E4M3 step: 2^-4 relative on normals, 2^-10 x scale absolute on subnormals.
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            const size_t i = (static_cast<size_t>(r) * kCols) + c;
            const float sc = s[((r / kB) * 2) + (c / kB)];
            const float want = imp::bf16_to_float(src[i]);
            const float got = imp::e4m3_to_float(q[i]) * sc;
            EXPECT_LE(std::fabs(got - want), (std::fabs(want) * 0.0625f) + (sc * 0x1p-10f)) << r << "," << c;
        }
    // The packed [2 x 256, 256] stack quantized whole = gate and up quantized apart: the upload's gate|up
    // pointer pair and scale halves are slices of the one call.
    std::vector<uint8_t> qg(src.size() / 2), qu(src.size() / 2);
    std::vector<float> sg(4), su(4);
    imp::quantize_bf16_fp8_blocks(src.data(), kRows / 2, kCols, kB, qg.data(), sg.data());
    imp::quantize_bf16_fp8_blocks(src.data() + (src.size() / 2), kRows / 2, kCols, kB, qu.data(), su.data());
    EXPECT_TRUE(std::equal(qg.begin(), qg.end(), q.begin()));
    EXPECT_TRUE(std::equal(qu.begin(), qu.end(), q.begin() + static_cast<std::ptrdiff_t>(qg.size())));
    EXPECT_TRUE(std::equal(sg.begin(), sg.end(), s.begin()));
    EXPECT_TRUE(std::equal(su.begin(), su.end(), s.begin() + 4));
}

TEST(Fp8BlockWiden, VisionMxfp8GridStaysTextOneIsRefused) {
    std::vector<uint8_t> q(4, 0x38), e8m0(2, 127);
    const int64_t ws[2] = {2, 2}, ss[2] = {2, 1};
    for (const char* base : {"model.vision_tower.layers.0.attn.q_proj", "model.layers.0.self_attn.q_proj"}) {
        std::unordered_map<std::string, imp::Tensor> map;
        const std::string w = std::string(base) + ".weight";
        map[w] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
        map[w + "_scale_inv"] = imp::Tensor(e8m0.data(), imp::QType::INT8, 2, ss, false);
        std::vector<void*> owned;
        if (w.contains("vision")) {
            EXPECT_EQ(imp::convert_fp8_block_pairs(map, owned).requantized, 0);
            EXPECT_EQ(map.size(), 2u);
        } else {
            EXPECT_THROW((void)imp::convert_fp8_block_pairs(map, owned), std::runtime_error);
        }
    }
}

TEST(Fp8BlockWiden, OrphanUnexplainedAndDoubleScaledGridsAreRefused) {
    std::vector<uint8_t> q(4, 0x38);
    std::vector<float> s = {1.0f, 1.0f, 1.0f};
    const int64_t ws[2] = {2, 2}, ss[2] = {1, 1}, bad[2] = {3, 1}, one[1] = {1};
    {
        std::unordered_map<std::string, imp::Tensor> map;
        map["b.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, ss, false);
        std::vector<void*> owned;
        EXPECT_THROW((void)imp::convert_fp8_block_pairs(map, owned), std::runtime_error);
    }
    {
        std::unordered_map<std::string, imp::Tensor> map;
        map["c.weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
        map["c.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, bad, false);
        std::vector<void*> owned;
        EXPECT_THROW((void)imp::convert_fp8_block_pairs(map, owned), std::runtime_error);
    }
    {
        std::unordered_map<std::string, imp::Tensor> map;
        map["d.weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
        map["d.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, ss, false);
        map["d.weight_scale"] = imp::Tensor(s.data(), imp::QType::F32, 1, one, false);
        std::vector<void*> owned;
        EXPECT_THROW((void)imp::convert_fp8_block_pairs(map, owned), std::runtime_error);
    }
}
