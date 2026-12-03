// Mixed NVFP4 + FP8 exports (roadmap row 101): which weights a unit names, how a budget picks
// units, and that the MIXED_PRECISION table the writer declares is what the loader counts. Each
// fails silently when wrong: a unit splitting q from k/v, or a table the loader reads as plain NVFP4.

#include "../tools/imp-quantize/checkpoint_out.h"
#include "../tools/imp-quantize/fp8_keep.h"
#include "../tools/imp-quantize/tensor_policy.h"

#include "model/hf_config_loader.h"

#include <gtest/gtest.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace imp::quantize {
namespace {

TEST(Fp8Keep, UnitOfNamesTheFusedGroup) {
    EXPECT_EQ(fp8_unit_of("model.layers.0.self_attn.q_proj.weight"), "0.qkv");
    EXPECT_EQ(fp8_unit_of("model.layers.0.self_attn.k_proj.weight"), "0.qkv");
    EXPECT_EQ(fp8_unit_of("model.layers.0.self_attn.v_proj.weight"), "0.qkv");
    EXPECT_EQ(fp8_unit_of("model.layers.12.self_attn.o_proj.weight"), "12.o");
    EXPECT_EQ(fp8_unit_of("model.layers.27.mlp.gate_proj.weight"), "27.gate_up");
    EXPECT_EQ(fp8_unit_of("model.layers.27.mlp.up_proj.weight"), "27.gate_up");
    EXPECT_EQ(fp8_unit_of("model.layers.27.mlp.down_proj.weight"), "27.down");
    EXPECT_EQ(fp8_unit_of("model.language_model.layers.3.mlp.down_proj.weight"), "3.down");
}

TEST(Fp8Keep, UnitOfRefusesEverythingElse) {
    for (const char* n :
         {"model.layers.3.mlp.shared_expert.down_proj.weight",
          "model.layers.3.mlp.shared_experts.up_proj.weight", "model.layers.3.mlp.gate.weight",
          "model.layers.3.mlp.experts.7.down_proj.weight_scale",
          "model.layers.3.mlp.experts.x.down_proj.weight", "model.layers.3.mlp.experts.7.w1.weight",
          "model.layers.3.block.mlp.experts.7.down_proj.weight", "model.layers.3.linear_attn.conv1d.weight",
          "model.layers.3.linear_attn.norm.weight", "model.layers.3.linear_attn.A_log",
          "model.layers.3.input_layernorm.weight", "model.layers.3.self_attn.q_norm.weight",
          "model.layers.3.mlp.down_proj.weight_scale", "model.embed_tokens.weight", "lm_head.weight",
          "model.layers.x.mlp.down_proj.weight", "mtp.layers.0.self_attn.q_proj.weight",
          "mtp.layers.0.mlp.down_proj.weight"})
        EXPECT_EQ(fp8_unit_of(n), "") << n;
}

// Row 132: Qwen3.8-27B-NVFP4-QAD keeps in_proj_qkv, in_proj_z and out_proj of 10 GDN layers in FP8.
// qkv and z share one NVFP4 tensor scale (kFusedSets in_proj_qkvz), so they are one unit; a and b
// share another.
TEST(Fp8Keep, UnitOfNamesGdnGroups) {
    const std::string p = "model.language_model.layers.4.linear_attn.";
    EXPECT_EQ(fp8_unit_of(p + "in_proj_qkv.weight"), "4.gdn_in");
    EXPECT_EQ(fp8_unit_of(p + "in_proj_z.weight"), "4.gdn_in");
    EXPECT_EQ(fp8_unit_of(p + "in_proj_qkvz.weight"), "4.gdn_in");
    EXPECT_EQ(fp8_unit_of(p + "in_proj_a.weight"), "4.gdn_ba");
    EXPECT_EQ(fp8_unit_of(p + "in_proj_b.weight"), "4.gdn_ba");
    EXPECT_EQ(fp8_unit_of(p + "in_proj_ba.weight"), "4.gdn_ba");
    EXPECT_EQ(fp8_unit_of(p + "out_proj.weight"), "4.gdn_out");
    EXPECT_EQ(fp8_unit_of("backbone.layers.9.mixer.in_proj.weight"), "9.gdn_in");
    EXPECT_EQ(fp8_unit_of("backbone.layers.9.mixer.out_proj.weight"), "9.gdn_out");
}

// Every routed expert of a layer is one unit: the native MoE cache packs a layer's experts into one
// buffer per projection and skips a layer whose gate/up/down disagree.
TEST(Fp8Keep, UnitOfNamesTheLayersExperts) {
    EXPECT_EQ(fp8_unit_of("model.layers.5.mlp.experts.0.gate_proj.weight"), "5.experts");
    EXPECT_EQ(fp8_unit_of("model.layers.5.mlp.experts.127.up_proj.weight"), "5.experts");
    EXPECT_EQ(fp8_unit_of("model.layers.5.mlp.experts.31.down_proj.weight"), "5.experts");
    EXPECT_EQ(fp8_unit_of("model.language_model.layers.2.experts.3.down_proj.weight"), "2.experts");
    EXPECT_EQ(fp8_unit_of("backbone.layers.1.mixer.experts.0.up_proj.weight"), "1.experts");
}

TEST(Fp8Keep, UnitClasses) {
    EXPECT_EQ(fp8_unit_class("3.qkv"), "dense");
    EXPECT_EQ(fp8_unit_class("3.down"), "dense");
    EXPECT_EQ(fp8_unit_class("3.gdn_in"), "gdn");
    EXPECT_EQ(fp8_unit_class("3.gdn_ba"), "gdn");
    EXPECT_EQ(fp8_unit_class("3.gdn_out"), "gdn");
    EXPECT_EQ(fp8_unit_class("3.experts"), "experts");
    EXPECT_EQ(fp8_unit_class("3.gdn_x"), "");
    EXPECT_EQ(fp8_unit_class("3"), "");
    std::set<std::string> c;
    std::string err;
    ASSERT_TRUE(parse_fp8_unit_classes(kFp8UnitsDefault, c, err)) << err;
    EXPECT_EQ(c, (std::set<std::string>{"dense", "gdn"}));
    c.clear();
    ASSERT_TRUE(parse_fp8_unit_classes("experts", c, err)) << err;
    EXPECT_EQ(c, (std::set<std::string>{"experts"}));
    for (const char* bad : {"", "dense,", "gdn,moe", "Dense"}) {
        std::set<std::string> b;
        EXPECT_FALSE(parse_fp8_unit_classes(bad, b, err)) << bad;
    }
}

TEST(Fp8Keep, KeepListTakesTheNewGroups) {
    std::vector<std::string> list;
    std::string err;
    ASSERT_TRUE(parse_fp8_keep_list("*.gdn_in,*.gdn_out,3.experts,7.gdn_ba", list, err)) << err;
    EXPECT_TRUE(fp8_keep_list_matches(list, "0.gdn_in"));
    EXPECT_TRUE(fp8_keep_list_matches(list, "62.gdn_out"));
    EXPECT_TRUE(fp8_keep_list_matches(list, "3.experts"));
    EXPECT_FALSE(fp8_keep_list_matches(list, "4.experts"));
    EXPECT_FALSE(fp8_keep_list_matches(list, "6.gdn_ba"));
    std::map<std::string, double> s;
    ASSERT_TRUE(parse_fp8_rank_text("4.gdn_in 2.5\n5.experts 1\n", s, err)) << err;
    EXPECT_DOUBLE_EQ(s["4.gdn_in"], 2.5);
    for (const char* bad : {"*.gdn", "3.expert", "3.gdn_z"}) {
        std::vector<std::string> l;
        EXPECT_FALSE(parse_fp8_keep_list(bad, l, err)) << bad;
    }
}

TEST(Fp8Keep, BudgetParsesPercentOrSize) {
    double pct = 0, mib = 0;
    std::string err;
    ASSERT_TRUE(parse_fp8_budget("6.65", pct, mib, err)) << err;
    EXPECT_DOUBLE_EQ(pct, 6.65);
    EXPECT_LT(mib, 0.0);
    ASSERT_TRUE(parse_fp8_budget("1181.25MiB", pct, mib, err)) << err;
    EXPECT_LT(pct, 0.0);
    EXPECT_DOUBLE_EQ(mib, 1181.25);
    ASSERT_TRUE(parse_fp8_budget("2GiB", pct, mib, err)) << err;
    EXPECT_DOUBLE_EQ(mib, 2048.0);
    ASSERT_TRUE(parse_fp8_budget("0", pct, mib, err)) << err;
    EXPECT_DOUBLE_EQ(pct, 0.0);
    for (const char* bad : {"", "MiB", "-1", "5%", "1.5 MiB", "nan", "inf", "3MB", "x"}) {
        double a = 0, b = 0;
        EXPECT_FALSE(parse_fp8_budget(bad, a, b, err)) << bad;
    }
    // Bytes: a size wins as given, a percent is of the pure export.
    EXPECT_EQ(fp8_budget_bytes(1000, 10.0, -1.0), 100u);
    EXPECT_EQ(fp8_budget_bytes(1000, -1.0, 1181.25), size_t{1238630400});
    EXPECT_EQ(fp8_budget_bytes(1000, -1.0, -1.0), 0u);
}

// QAD's FP8 set measured from its safetensors headers: 10 GDN layers x (qkv [10240,5120] + z
// [6144,5120] + out [5120,6144]) and 16 attention layers x (q [12288,5120] + k, v [1024,5120] +
// o [5120,6144]) cost 1238630400 bytes over NVFP4 = 1181.25 MiB: the --fp8-budget of row 132.
TEST(Fp8Keep, QadFp8SetExtraBytes) {
    const size_t gdn = fp8_extra_bytes(10240, 5120) + fp8_extra_bytes(6144, 5120) +
                       fp8_extra_bytes(5120, 6144);
    const size_t attn = fp8_extra_bytes(12288, 5120) + (2 * fp8_extra_bytes(1024, 5120)) +
                        fp8_extra_bytes(5120, 6144);
    EXPECT_EQ((10 * gdn) + (16 * attn), size_t{1238630400});
    EXPECT_EQ(fp8_budget_bytes(0, -1.0, 1181.25), (10 * gdn) + (16 * attn));
}

TEST(Fp8Keep, BudgetRanksGdnAgainstDense) {
    // A GDN unit with more gain per byte goes first; the budget then fits the dense o only.
    const std::vector<Fp8Unit> u = {{"4.gdn_in", 90, 300}, {"3.o", 20, 100}, {"5.gdn_out", 10, 200}};
    EXPECT_EQ(select_fp8_units(u, 400), (std::set<std::string>{"4.gdn_in", "3.o"}));
    EXPECT_EQ(select_fp8_units(u, 600), (std::set<std::string>{"4.gdn_in", "3.o", "5.gdn_out"}));
}

TEST(Fp8Keep, CalibKindsPerWeight) {
    using V = std::vector<std::string>;
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.self_attn.k_proj.weight"), (V{"WQ", "WK", "WV"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.self_attn.o_proj.weight"), (V{"WO"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.mlp.up_proj.weight"), (V{"W_GATE", "W_UP"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.mlp.down_proj.weight"), (V{"W_DOWN"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.linear_attn.in_proj_z.weight"),
              (V{"SSM_IN", "GDN_GATE", "GDN_INPUT_PACKED"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.linear_attn.in_proj_b.weight"),
              (V{"GDN_ALPHA", "GDN_BETA", "GDN_ALPHA_BETA_PACKED"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.linear_attn.out_proj.weight"), (V{"SSM_OUT"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.mlp.experts.9.gate_proj.weight"), (V{"EXPERT_UP"}));
    EXPECT_EQ(fp8_calib_kinds("model.layers.1.mlp.experts.9.down_proj.weight"), (V{"EXPERT_DOWN.9"}));
    EXPECT_EQ(fp8_calib_kinds("model.embed_tokens.weight"), V{});
}

CalibrationEntry entry(int layer, const std::string& kind, uint64_t rows, std::vector<float> mean_sq) {
    CalibrationEntry e;
    e.layer = layer;
    e.kind = kind;
    e.rows = rows;
    e.mean_abs.assign(mean_sq.size(), 1.0f);
    e.mean_sq = std::move(mean_sq);
    return e;
}

TEST(Fp8Keep, DiagWeightsFromMeanSq) {
    CalibrationStats s;
    s.entries = {entry(2, "SSM_IN", 100, {1.0f, 4.0f}), entry(2, "SSM_OUT", 100, {2.0f, 3.0f, 5.0f}),
                 entry(2, "GDN_ALPHA", 100, {7.0f, 7.0f})};
    const std::string p = "model.layers.2.linear_attn.";
    EXPECT_EQ(fp8_diag_weights(s, p + "in_proj_z.weight", 2), (std::vector<float>{1.0f, 4.0f}));
    EXPECT_EQ(fp8_diag_weights(s, p + "out_proj.weight", 3), (std::vector<float>{2.0f, 3.0f, 5.0f}));
    EXPECT_EQ(fp8_diag_weights(s, p + "in_proj_b.weight", 2), (std::vector<float>{7.0f, 7.0f}));
    EXPECT_TRUE(fp8_diag_weights(s, p + "out_proj.weight", 2).empty());  // width mismatch
    EXPECT_TRUE(fp8_diag_weights(s, "model.layers.3.linear_attn.out_proj.weight", 3).empty());
    // IMPCAL01 entries carry no mean_sq: no weight rather than mean_abs^2 guessed.
    CalibrationStats old;
    old.entries = {entry(2, "SSM_IN", 100, {})};
    old.entries[0].mean_abs = {1.0f, 1.0f};
    EXPECT_TRUE(fp8_diag_weights(old, p + "in_proj_qkv.weight", 2).empty());
}

TEST(Fp8Keep, DiagWeightsScaleAnExpertByItsTokenShare) {
    CalibrationStats s;
    // 200 tokens through layer 1 (WQ rows), expert 3 saw 50 of them, expert 4 none.
    s.entries = {entry(1, "WQ", 200, {1.0f, 1.0f}), entry(1, "EXPERT_UP", 1600, {2.0f, 8.0f}),
                 entry(1, "EXPERT_DOWN.3", 50, {4.0f, 12.0f, 20.0f})};
    const std::string e = "model.layers.1.mlp.experts.";
    EXPECT_EQ(fp8_diag_weights(s, e + "3.up_proj.weight", 2), (std::vector<float>{0.5f, 2.0f}));
    EXPECT_EQ(fp8_diag_weights(s, e + "3.down_proj.weight", 3), (std::vector<float>{1.0f, 3.0f, 5.0f}));
    EXPECT_EQ(fp8_diag_weights(s, e + "4.gate_proj.weight", 2), (std::vector<float>{0.0f, 0.0f}));
    EXPECT_TRUE(fp8_diag_weights(s, e + "4.down_proj.weight", 3).empty());
}

TEST(Fp8Keep, DiagLossIsWeightedSquaredError) {
    // err [2,2] = {{1,2},{3,0}}, w = {1,4}: 1*1 + 4*4 + 9*1 + 0 = 26.
    const std::vector<float> err = {1.0f, 2.0f, 3.0f, 0.0f};
    EXPECT_DOUBLE_EQ(diag_output_loss(err, {1.0f, 4.0f}, {}, 2, 2), 26.0);
    // AWQ column scale s = {1, 2}: channel 1 weight 4 / 4 = 1 -> 1 + 4 + 9 = 14.
    EXPECT_DOUBLE_EQ(diag_output_loss(err, {1.0f, 4.0f}, {1.0f, 2.0f}, 2, 2), 14.0);
    EXPECT_DOUBLE_EQ(diag_output_loss(err, {1.0f}, {}, 2, 2), -1.0);
    EXPECT_DOUBLE_EQ(diag_output_loss(err, {1.0f, 4.0f}, {1.0f}, 2, 2), -1.0);
    EXPECT_DOUBLE_EQ(diag_output_loss(err, {1.0f, 4.0f}, {}, 1, 2), -1.0);
}

TEST(Fp8Keep, KeepListParsesAndMatches) {
    std::vector<std::string> list;
    std::string err;
    ASSERT_TRUE(parse_fp8_keep_list("*.down,27.gate_up", list, err)) << err;
    EXPECT_TRUE(fp8_keep_list_matches(list, "0.down"));
    EXPECT_TRUE(fp8_keep_list_matches(list, "27.gate_up"));
    EXPECT_FALSE(fp8_keep_list_matches(list, "26.gate_up"));
    EXPECT_FALSE(fp8_keep_list_matches(list, "27.qkv"));
    EXPECT_FALSE(fp8_keep_list_matches(list, ""));
    for (const char* bad : {"", "27", "27.ffn", "a.down", ".down", "27.down,", "27.q"}) {
        std::vector<std::string> l;
        EXPECT_FALSE(parse_fp8_keep_list(bad, l, err)) << bad;
    }
}

TEST(Fp8Keep, RankTextParses) {
    std::map<std::string, double> s;
    std::string err;
    ASSERT_TRUE(parse_fp8_rank_text("# unit score\n27.down 0.5\n\n3.qkv -1e-2  # worse\n", s, err)) << err;
    ASSERT_EQ(s.size(), 2u);
    EXPECT_DOUBLE_EQ(s["27.down"], 0.5);
    EXPECT_DOUBLE_EQ(s["3.qkv"], -0.01);
    for (const char* bad :
         {"27.down\n", "27.down x\n", "*.down 1\n", "27.down 1 2\n", "27.ffn 1\n", "# none\n"}) {
        std::map<std::string, double> t;
        EXPECT_FALSE(parse_fp8_rank_text(bad, t, err)) << bad;
    }
}

TEST(Fp8Keep, ByteMath) {
    EXPECT_EQ(fp8_output_bytes(2, 16), 2u * 16u + 4u);
    // NVFP4 [2,16] = 16 nibble bytes + 2 micro-scales + 4.
    EXPECT_EQ(nvfp4_output_bytes(2, 16), 22u);
    EXPECT_EQ(fp8_extra_bytes(2, 16), 14u);
    EXPECT_EQ(fp8_output_bytes(0, 16), 0u);
}

TEST(Fp8Keep, BudgetPicksByScorePerByte) {
    // density: a 10/100 = 0.1, b 30/200 = 0.15, c 1/10 = 0.1, d 0, e < 0
    const std::vector<Fp8Unit> u = {
        {"0.qkv", 10, 100}, {"0.down", 30, 200}, {"1.o", 1, 10}, {"1.down", 0, 5}, {"2.down", -1, 5}};
    EXPECT_EQ(select_fp8_units(u, 0), (std::set<std::string>{}));
    EXPECT_EQ(select_fp8_units(u, 200), (std::set<std::string>{"0.down"}));
    // 0.down (200) first, 0.qkv (100) does not fit in 250, 1.o (10) still does.
    EXPECT_EQ(select_fp8_units(u, 250), (std::set<std::string>{"0.down", "1.o"}));
    EXPECT_EQ(select_fp8_units(u, 1000), (std::set<std::string>{"0.down", "0.qkv", "1.o"}));
}

TEST(Fp8Keep, OutputsAreModeloptFp8) {
    const uint8_t codes[4] = {1, 2, 3, 4};
    const float scale = 0.5f;
    const auto o = fp8_weight_outputs("model.layers.1.mlp.down_proj.weight", 2, 2, codes, &scale);
    ASSERT_EQ(o.size(), 2u);
    EXPECT_EQ(o[0].name, "model.layers.1.mlp.down_proj.weight");
    EXPECT_EQ(o[0].dtype, "F8_E4M3");
    EXPECT_EQ(o[0].shape, (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(o[0].nbytes, 4u);
    EXPECT_EQ(o[1].name, "model.layers.1.mlp.down_proj.weight_scale");
    EXPECT_EQ(o[1].dtype, "F32");
    EXPECT_EQ(o[1].nbytes, sizeof(float));
}

TEST(Fp8Keep, InputScaleIsTheScaledActivationMax) {
    // x' = x / s: channel 1 has max 8 but s 4 -> 2; channel 0 max 3, s 1 -> 3 wins.
    EXPECT_FLOAT_EQ(fp8_input_scale({3.0f, 8.0f}, {1.0f, 4.0f}, 2), 3.0f / 448.0f);
    EXPECT_FLOAT_EQ(fp8_input_scale({3.0f, 8.0f}, {}, 2), 8.0f / 448.0f);
    EXPECT_EQ(fp8_input_scale({3.0f}, {}, 2), 0.0f);  // wrong K: none rather than a guess
    EXPECT_EQ(fp8_input_scale({0.0f, 0.0f}, {}, 2), 0.0f);
    const uint8_t codes[1] = {0};
    const float s = 1.0f, in_s = 0.25f;
    const auto o = fp8_weight_outputs("model.layers.0.self_attn.o_proj.weight", 1, 1, codes, &s, &in_s);
    ASSERT_EQ(o.size(), 3u);
    EXPECT_EQ(o[2].name, "model.layers.0.self_attn.o_proj.input_scale");
    EXPECT_EQ(o[2].data, &in_s);
}

struct TempDir {
    std::string path;
    TempDir() {
        path = (std::filesystem::temp_directory_path() / ("fp8keep_" + std::to_string(::getpid()))).string();
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string read(const std::string& name) const {
        std::ifstream f(path + "/" + name);
        return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    }
};

TEST(Fp8Keep, LoaderCountsTheMixedPrecisionTable) {
    TempDir d;
    const std::string layers = mixed_precision_layers_json({"model.layers.0.self_attn.q_proj",
                                                            "model.layers.0.mlp.down_proj"},
                                                           {"model.layers.1.mlp.down_proj"}, "    ");
    ASSERT_TRUE(write_modelopt_quant_config(d.path, {"lm_head"}, true, true, "{}", layers));
    imp::HFConfigLoader::NvFP4Config cfg;
    ASSERT_TRUE(imp::HFConfigLoader::load_nvfp4_config(d.path, cfg)) << d.read("hf_quant_config.json");
    EXPECT_TRUE(cfg.mixed_precision);
    EXPECT_EQ(cfg.n_nvfp4_tensors, 2);
    EXPECT_EQ(cfg.n_fp8_tensors, 1);
    EXPECT_EQ(cfg.n_other_tensors, 0);
    EXPECT_EQ(cfg.group_size, 16);
    EXPECT_EQ(cfg.kv_cache_quant_algo, "FP8");
    ASSERT_EQ(cfg.exclude_modules.size(), 1u);

    // No FP8 unit: the declaration stays plain NVFP4.
    imp::HFConfigLoader::NvFP4Config plain;
    ASSERT_TRUE(write_modelopt_quant_config(d.path, {}, true, false, "{}"));
    ASSERT_TRUE(imp::HFConfigLoader::load_nvfp4_config(d.path, plain));
    EXPECT_FALSE(plain.mixed_precision);
    EXPECT_EQ(plain.n_fp8_tensors, 0);
}

}  // namespace
}  // namespace imp::quantize
