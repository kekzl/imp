// Muse Glimmer 1.5 (text): config.json -> ModelConfig / ModelProfile, the tensor-map rewrite, the NVFP4
// embedding table with its row norm. No checkpoint, no GPU.
#include <gtest/gtest.h>

#include "core/fp_bits.h"
#include "exec/smallm_policy.h"
#include "model/hf_config_loader.h"
#include "model/host_embedding.h"
#include "model/model.h"
#include "model/model_arch.h"
#include "model/model_config.h"
#include "model/model_profile.h"
#include "model/multimodal_wrapper.h"
#include "model/weight_map_arch.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using imp::ModelArch;
using imp::QType;
using imp::Tensor;

// The shipped config.json cut to 4 layers.
constexpr const char* kConfig = R"({
    "architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
    "text_config": {
        "model_type": "muse_glimmer_text", "hidden_size": 6656, "intermediate_size": 19968,
        "num_hidden_layers": 4, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "hidden_activation": "silu", "vocab_size": 202048, "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-05, "post_norm_eps": 1e-08, "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0, "sliding_window": 2048,
        "tie_word_embeddings": false, "attention_bias": false,
        "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}
    }
})";

class MuseGlimmerConfigTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = std::filesystem::temp_directory_path() /
               ("imp_muse_" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }
    void write(const std::string& json, const char* file = "config.json") const {
        std::ofstream(dir_ / file) << json;
    }
    static std::string replaced(std::string s, const std::string& from, const std::string& to) {
        const size_t at = s.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        return s.replace(at, from.size(), to);
    }
    std::filesystem::path dir_;
};

TEST_F(MuseGlimmerConfigTest, LayerMapNormsAndLogits) {
    write(kConfig);
    imp::ModelConfig cfg;
    ASSERT_TRUE(imp::HFConfigLoader::load_config(dir_.string(), cfg));
    imp::apply_arch_defaults(cfg);
    EXPECT_EQ(cfg.arch, ModelArch::MUSE_GLIMMER);
    EXPECT_EQ(cfg.swa_layers, (std::vector<uint8_t>{1, 1, 1, 0}));
    EXPECT_EQ(cfg.nope_layers, (std::vector<uint8_t>{0, 0, 0, 1}));
    EXPECT_EQ(cfg.sliding_window, 2048) << "the current token and 2047 before it";
    EXPECT_FLOAT_EQ(cfg.rope_theta, 500000.0f);
    EXPECT_TRUE(cfg.rope_neox) << "HF rotate_half";
    EXPECT_FLOAT_EQ(cfg.rms_norm_eps, 1e-5f);
    EXPECT_FLOAT_EQ(cfg.output_norm_eps(), 1e-8f);
    EXPECT_FLOAT_EQ(cfg.embed_rms_norm_eps, 1e-5f);
    EXPECT_FLOAT_EQ(cfg.qk_scale_factor, 3.87f);
    EXPECT_FLOAT_EQ(cfg.output_multiplier, 0.19611613513818404f);
    EXPECT_FLOAT_EQ(cfg.final_logit_softcap, 20.0f);
    EXPECT_EQ(cfg.norm_placement, imp::NormPlacement::POST_NORM) << "takes the FP32 residual accumulator";
    EXPECT_EQ(cfg.ffn_activation, imp::FFNActivation::SWIGLU);

    imp::Model model;
    const imp::ModelProfile p = imp::derive_model_profile(model, cfg);
    EXPECT_EQ(imp::layer_swa_window(cfg, p, 2), 2048);
    EXPECT_EQ(imp::layer_swa_window(cfg, p, 3), 0) << "the full layers see the whole context";
}

TEST(MuseGlimmerConfig, OutputNormEpsFallsBackToTheBlockEps) {
    imp::ModelConfig cfg;
    cfg.rms_norm_eps = 3e-6f;
    EXPECT_FLOAT_EQ(cfg.output_norm_eps(), 3e-6f) << "every other arch keeps one eps";
}

TEST_F(MuseGlimmerConfigTest, RefusesWhatTheBuildCannotServe) {
    imp::ModelConfig cfg;
    write(replaced(kConfig, "500000.0, 0]", "10000.0, 0]"));
    EXPECT_FALSE(imp::HFConfigLoader::load_config(dir_.string(), cfg)) << "a second RoPE base";
    write(replaced(kConfig, "500000.0, 0]", "0]"));
    EXPECT_FALSE(imp::HFConfigLoader::load_config(dir_.string(), cfg)) << "layer_rope_theta too short";
    write(replaced(kConfig, "\"full_attention\"", "\"global\""));
    EXPECT_FALSE(imp::HFConfigLoader::load_config(dir_.string(), cfg)) << "unknown layer type";
    write(replaced(kConfig, "\"sliding_window\": 2048", "\"sliding_window\": 0"));
    EXPECT_FALSE(imp::HFConfigLoader::load_config(dir_.string(), cfg)) << "sliding layers without a window";
    write(replaced(kConfig, "\"qk_scale_factor\": 3.87", "\"qk_scale_factor\": 0"));
    EXPECT_FALSE(imp::HFConfigLoader::load_config(dir_.string(), cfg));
}

// hf_quant_config.json: attention W4A16, MLP W4A4.
TEST_F(MuseGlimmerConfigTest, CountsTheAttentionActivationWidths) {
    write(R"({"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {
        "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.layers.0.self_attn.o_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.layers.0.mlp.up_proj": {"quant_algo": "NVFP4", "group_size": 16}}}})",
          "hf_quant_config.json");
    imp::HFConfigLoader::NvFP4Config q;
    ASSERT_TRUE(imp::HFConfigLoader::load_nvfp4_config(dir_.string(), q));
    EXPECT_EQ(q.n_nvfp4_tensors, 3);
    EXPECT_EQ(q.n_a16_attn_tensors, 2);
    EXPECT_EQ(q.n_a4_attn_tensors, 0);
}

// The declared W4A16 attention never rounds its activations to 4 bit, at any row count; the MLP does.
TEST(MuseGlimmerRouting, DeclaredAttentionKeepsFp16Activations) {
    imp::ModelConfig cfg;
    imp::WeightHandle q, up;
    q.kind = imp::TensorKind::WQ;
    up.kind = imp::TensorKind::W_UP;
    EXPECT_TRUE(imp::smallm_a4_for(q, cfg, true)) << "undeclared: the config key decides";
    EXPECT_EQ(imp::prompt_a16_min_rows(q, cfg, true), 33);
    EXPECT_EQ(imp::prompt_a16_min_rows(q, cfg, false), 0);
    cfg.nvfp4_attn_a16 = true;
    EXPECT_FALSE(imp::smallm_a4_for(q, cfg, true));
    EXPECT_EQ(imp::prompt_a16_min_rows(q, cfg, false), 2) << "verify chunks of 5-32 rows";
    EXPECT_TRUE(imp::smallm_a4_for(up, cfg, true));
    EXPECT_EQ(imp::prompt_a16_min_rows(up, cfg, true), 0);
}

// ---- tensor-map rewrite ----

struct RewriteFixture {
    static constexpr int kHeads = 2, kHd = 4, kDim = 32;  // q rows 8, packed row 16 bytes, 2 scale groups
    imp::ModelConfig cfg;
    std::unordered_map<std::string, Tensor> map;
    std::vector<void*> owned;
    std::list<std::vector<uint8_t>> bytes;

    RewriteFixture() {
        cfg.arch = ModelArch::MUSE_GLIMMER;
        cfg.n_layers = 1;
        cfg.n_heads = kHeads;
        cfg.n_kv_heads = 1;
        cfg.head_dim = kHd;
        cfg.d_model = kDim;
        cfg.qk_scale_factor = 3.87f;
        cfg.output_multiplier = 0.25f;
        const std::string l = "model.language_model.layers.0.";
        for (const auto& [proj, base] : {std::pair{"q_proj", 0}, std::pair{"gate_proj", 100}}) {
            const std::string p = l + "self_attn." + proj;
            add(p + ".weight", QType::INT8, {kHeads * kHd, kDim / 2}, base);
            add(p + ".weight_scale", QType::FP8_E4M3, {kHeads * kHd, kDim / 16}, base);
            add_f32(p + ".weight_scale_2", {0.5f});
        }
        add(l + "mlp.gate_proj.weight", QType::INT8, {4, kDim / 2}, 7);
        for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                              "post_feedforward_layernorm"})
            add_f32(l + n + ".weight", std::vector<float>(kDim, 0.25f));
        add_f32("model.language_model.norm.weight", std::vector<float>(kDim, 0.25f));
        add("model.language_model.embed_tokens.weight", QType::INT8, {3, kDim / 2}, 1);
        add("model.language_model.embed_tokens.weight_scale", QType::FP8_E4M3, {3, kDim / 16}, 0x38);
        add_f32("model.language_model.embed_tokens.weight_scale_2", {0.125f});
        add_f32("lm_head.weight_scale_2", {8.0f});
    }
    ~RewriteFixture() {
        for (void* p : owned)
            std::free(p);
    }
    RewriteFixture(const RewriteFixture&) = delete;
    RewriteFixture& operator=(const RewriteFixture&) = delete;

    // Row r of the tensor holds the byte base + r.
    void add(const std::string& name, QType q, std::vector<int64_t> shape, int base) {
        auto& b = bytes.emplace_back(static_cast<size_t>(shape[0] * shape[1]));
        for (int64_t i = 0; i < shape[0] * shape[1]; ++i)
            b[static_cast<size_t>(i)] = static_cast<uint8_t>(base + (i / shape[1]));
        shape.resize(imp::kMaxDims);
        map[name] = Tensor(b.data(), q, 2, shape.data(), false);
    }
    void add_f32(const std::string& name, const std::vector<float>& v) {
        auto& b = bytes.emplace_back(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        const int64_t shape[imp::kMaxDims] = {static_cast<int64_t>(v.size())};
        map[name] = Tensor(b.data(), QType::F32, 1, shape, false);
    }
    float f32(const std::string& name, size_t i = 0) const {
        return static_cast<const float*>(map.at(name).data)[i];
    }
    void rewrite() { imp::arch_prepare_tensor_map(cfg, map, owned); }
};

TEST(MuseGlimmerTensors, QAndGateInterleavePerHead) {
    RewriteFixture f;
    f.rewrite();
    for (const auto& [suffix, cols] : {std::pair{"weight", 16}, std::pair{"weight_scale", 2}}) {
        const Tensor& t = f.map.at(std::string("model.layers.0.self_attn.q_proj.") + suffix);
        ASSERT_EQ(t.shape[0], 16);
        ASSERT_EQ(t.shape[1], cols);
        const uint8_t want[16] = {0, 1, 2, 3, 100, 101, 102, 103, 4, 5, 6, 7, 104, 105, 106, 107};
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < cols; ++c)
                ASSERT_EQ(static_cast<const uint8_t*>(t.data)[(r * cols) + c], want[r])
                    << suffix << " row " << r;
    }
    EXPECT_FLOAT_EQ(f.f32("model.layers.0.self_attn.q_proj.weight_scale_2"), 0.5f);
    for (const auto& [name, t] : f.map)
        EXPECT_FALSE(name.contains("self_attn.gate_proj")) << name;
    EXPECT_TRUE(f.map.contains("model.layers.0.mlp.gate_proj.weight")) << "the FFN gate is another tensor";
}

TEST(MuseGlimmerTensors, NormsQkScaleAndLogitMultiplier) {
    RewriteFixture f;
    f.rewrite();
    for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                          "post_feedforward_layernorm"})
        EXPECT_FLOAT_EQ(f.f32(std::string("model.layers.0.") + n + ".weight", 31), 1.25f) << n;
    EXPECT_FLOAT_EQ(f.f32("model.norm.weight", 31), 0.25f) << "the final norm is stored direct";
    EXPECT_FLOAT_EQ(f.f32("model.layers.0.self_attn.q_norm.weight", 3), 3.87f);
    EXPECT_FLOAT_EQ(f.f32("model.layers.0.self_attn.k_norm.weight", 3), 1.0f);
    EXPECT_FLOAT_EQ(f.f32("lm_head.weight_scale_2"), 2.0f) << "8 x output_multiplier 0.25";
}

TEST(MuseGlimmerTensors, EmbeddingCarriesItsScales) {
    RewriteFixture f;
    f.rewrite();
    const Tensor& e = f.map.at("model.embed_tokens.weight");
    EXPECT_EQ(e.qtype, QType::NVFP4);
    EXPECT_NE(e.scales, nullptr);
    EXPECT_FLOAT_EQ(e.tensor_scale, 0.125f);
    EXPECT_FALSE(f.map.contains("model.embed_tokens.weight_scale"));
    EXPECT_FALSE(f.map.contains("model.embed_tokens.weight_scale_2"));
}

TEST(MuseGlimmerTensors, RefusesHalvesItCannotFuse) {
    {
        RewriteFixture f;
        f.add_f32("model.language_model.layers.0.self_attn.gate_proj.weight_scale_2", {0.75f});
        EXPECT_THROW(f.rewrite(), std::runtime_error) << "one global scale per fused weight";
    }
    {
        RewriteFixture f;
        f.map.erase("model.language_model.layers.0.self_attn.gate_proj.weight");
        EXPECT_THROW(f.rewrite(), std::runtime_error);
    }
    {
        RewriteFixture f;
        f.map.erase("lm_head.weight_scale_2");
        EXPECT_THROW(f.rewrite(), std::runtime_error) << "output_multiplier has nowhere to go";
    }
}

TEST(MuseGlimmerTensors, VisionAdapterIsAVisionName) {
    EXPECT_TRUE(imp::is_wrapper_vision_name("model.vision_adapter.fc1.weight"));
    EXPECT_TRUE(imp::is_wrapper_vision_name("model.vision_projection.weight"));
    EXPECT_FALSE(imp::is_wrapper_vision_name("model.language_model.layers.0.mlp.up_proj.weight"));
}

// ---- embedding table ----

TEST(MuseGlimmerEmbedding, DecodesNibblesScalesAndNormalizesRows) {
    constexpr int64_t kRows = 5, kCols = 32;
    std::vector<uint8_t> codes(static_cast<size_t>(kRows * kCols / 2));
    std::vector<uint8_t> scales(static_cast<size_t>(kRows * kCols / 16));
    for (size_t i = 0; i < codes.size(); ++i)
        codes[i] = static_cast<uint8_t>(i * 37);
    for (size_t i = 0; i < scales.size(); ++i)
        scales[i] = static_cast<uint8_t>(0x30 + i);
    const int64_t shape[imp::kMaxDims] = {kRows, kCols / 2};
    Tensor t(codes.data(), QType::NVFP4, 2, shape, false);
    t.scales = scales.data();
    t.tensor_scale = 0.01f;
    constexpr float kFp4[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (const float eps : {0.0f, 1e-5f}) {
        std::vector<uint16_t> got(static_cast<size_t>(kRows * kCols)), one(got.size());
        imp::nvfp4_embedding_to_fp16(t, eps, got.data(), 3);
        imp::nvfp4_embedding_to_fp16(t, eps, one.data(), 1);
        EXPECT_EQ(got, one) << "the worker split changes nothing";
        for (int64_t r = 0; r < kRows; ++r) {
            std::vector<double> x(kCols);
            double ssq = 0.0;
            for (int64_t c = 0; c < kCols; ++c) {
                const uint8_t b = codes[static_cast<size_t>((r * kCols / 2) + (c / 2))];
                const int code = (c % 2) == 0 ? (b & 0xF) : (b >> 4);  // low nibble = even column
                x[static_cast<size_t>(c)] = ((code & 8) ? -1.0 : 1.0) * kFp4[code & 7] *
                                            imp::e4m3_to_float(
                                                scales[static_cast<size_t>((r * kCols / 16) + (c / 16))]) *
                                            0.01f;
                ssq += x[static_cast<size_t>(c)] * x[static_cast<size_t>(c)];
            }
            const double inv = eps > 0.0f ? 1.0 / std::sqrt((ssq / kCols) + eps) : 1.0;
            for (int64_t c = 0; c < kCols; ++c) {
                const double want = x[static_cast<size_t>(c)] * inv;
                EXPECT_NEAR(imp::half_to_float(got[static_cast<size_t>((r * kCols) + c)]), want,
                            (std::abs(want) * 1e-3) + 1e-6)
                    << "eps " << eps << " row " << r << " col " << c;
            }
        }
    }
}

}  // namespace
