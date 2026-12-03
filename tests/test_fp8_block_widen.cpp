// Block-scaled FP8 weights (Qwen3 FP8 releases, `weight_scale_inv`) widened to BF16 at load.
#include "model/fp8_block_widen.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

float bf16_to_float(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
uint16_t float_to_bf16_exact(float f) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16); }

}  // namespace

TEST(Fp8BlockWiden, DerivedEdge) {
    EXPECT_EQ(imp::derive_fp8_block_edge(2560, 9728, 20, 76), 128);  // Qwen3-4B down_proj
    EXPECT_EQ(imp::derive_fp8_block_edge(1024, 2560, 8, 20), 128);   // Qwen3-4B k_proj
    EXPECT_EQ(imp::derive_fp8_block_edge(300, 256, 3, 2), 128);      // a ragged edge: the quantizer set
    EXPECT_EQ(imp::derive_fp8_block_edge(300, 256, 7, 2), 0);        // nothing explains it
}

// [4, 6] weight, B = 2: grid [2, 3]; every value 1.0 (0x38) times its tile's scale.
TEST(Fp8BlockWiden, PairBecomesBf16AndTheGridIsConsumed) {
    std::vector<uint8_t> q(4 * 6, 0x38);
    q[(3 * 6) + 5] = 0xC0;  // -2.0 in tile (1, 2)
    std::vector<uint16_t> s;
    for (float v : {1.0f, 2.0f, 4.0f, 0.5f, 0.25f, 8.0f})
        s.push_back(float_to_bf16_exact(v));
    const int64_t ws[2] = {4, 6}, ss[2] = {2, 3};
    std::unordered_map<std::string, imp::Tensor> map;
    map["model.layers.0.mlp.up_proj.weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
    map["model.layers.0.mlp.up_proj.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::BF16, 2, ss,
                                                                     false);
    std::vector<void*> owned;
    EXPECT_EQ(imp::widen_fp8_block_pairs(map, owned), 1);
    EXPECT_EQ(map.count("model.layers.0.mlp.up_proj.weight_scale_inv"), 0U);
    const auto& w = map.at("model.layers.0.mlp.up_proj.weight");
    ASSERT_EQ(w.qtype, imp::QType::BF16);
    const auto* d = static_cast<const uint16_t*>(w.data);
    const float want[4][6] = {{1, 1, 2, 2, 4, 4},
                              {1, 1, 2, 2, 4, 4},
                              {0.5f, 0.5f, 0.25f, 0.25f, 8, 8},
                              {0.5f, 0.5f, 0.25f, 0.25f, 8, -16}};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 6; ++c)
            EXPECT_EQ(bf16_to_float(d[(r * 6) + c]), want[r][c]) << r << "," << c;
    for (void* p : owned)
        std::free(p);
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
    EXPECT_EQ(imp::widen_fp8_block_pairs(map, owned), 1);
    EXPECT_EQ(bf16_to_float(static_cast<const uint16_t*>(map.at("a.weight").data)[3]), 3.0f);
    EXPECT_EQ(map.at("mtp.layers.0.mlp.experts.0.up_proj.weight").qtype, imp::QType::FP8_E4M3);
    EXPECT_EQ(map.count("mtp.layers.0.mlp.experts.0.up_proj.weight_scale_inv"), 1U);
    for (void* p : owned)
        std::free(p);
}

TEST(Fp8BlockWiden, OrphanGridAndUnexplainedGridAreRefused) {
    std::vector<uint8_t> q(4, 0x38);
    std::vector<float> s = {1.0f, 1.0f, 1.0f};
    const int64_t ws[2] = {2, 2}, ss[2] = {1, 1}, bad[2] = {3, 1};
    {
        std::unordered_map<std::string, imp::Tensor> map;
        map["b.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, ss, false);
        std::vector<void*> owned;
        EXPECT_THROW(imp::widen_fp8_block_pairs(map, owned), std::runtime_error);
    }
    {
        std::unordered_map<std::string, imp::Tensor> map;
        map["c.weight"] = imp::Tensor(q.data(), imp::QType::FP8_E4M3, 2, ws, false);
        map["c.weight_scale_inv"] = imp::Tensor(s.data(), imp::QType::F32, 2, bad, false);
        std::vector<void*> owned;
        EXPECT_THROW(imp::widen_fp8_block_pairs(map, owned), std::runtime_error);
    }
}
