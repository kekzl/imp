// Every rule here fails SILENTLY (checkpoint writes, loads, generates): a reciprocal written
// backwards scales every weight by amax^2/36; a fused group without a shared tensor scale
// dequantizes two of three matrices against the third's; a config.json with two
// quantization_config keys reads as unquantized (parsers keep the last one).

#include "../tools/imp-quantize/checkpoint_out.h"
#include "../tools/imp-quantize/fp8_head.h"

#include "core/config/lm_head_mode.h"
#include "model/weight_upload_traits.h"

#include "model/hf_config_loader.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace imp::quantize;

// ---- format selection ----------------------------------------------------

TEST(QuantizeCheckpointOut, ParsesFormatNames) {
    OutputFormat f = OutputFormat::CompressedTensors;
    ASSERT_TRUE(parse_output_format("modelopt", f));
    EXPECT_EQ(f, OutputFormat::Modelopt);

    // All three spellings reach the same layout; `vllm` exists because that is
    // what a caller is actually after.
    for (const char* name : {"vllm", "compressed-tensors", "compressed_tensors"}) {
        f = OutputFormat::Modelopt;
        ASSERT_TRUE(parse_output_format(name, f)) << name;
        EXPECT_EQ(f, OutputFormat::CompressedTensors) << name;
    }
    EXPECT_FALSE(parse_output_format("nvfp4", f));
    EXPECT_FALSE(parse_output_format("", f));
}

// ---- tensor names --------------------------------------------------------

TEST(QuantizeCheckpointOut, OnlyThePlainFileNameLoadsWithoutAnIndex) {
    EXPECT_FALSE(needs_shard_index({"in/model.safetensors"}));
    EXPECT_TRUE(needs_shard_index({"in/model-00001-of-00001.safetensors"}));
    EXPECT_TRUE(
        needs_shard_index({"in/model-00001-of-00002.safetensors", "in/model-00002-of-00002.safetensors"}));
}

TEST(QuantizeCheckpointOut, TensorNamesPerFormat) {
    const auto mo = quant_tensor_names("model.layers.0.self_attn.q_proj", OutputFormat::Modelopt);
    EXPECT_EQ(mo.packed, "model.layers.0.self_attn.q_proj.weight");
    EXPECT_EQ(mo.micro_scale, "model.layers.0.self_attn.q_proj.weight_scale");
    EXPECT_EQ(mo.global_scale, "model.layers.0.self_attn.q_proj.weight_scale_2");

    const auto ct = quant_tensor_names("model.layers.0.self_attn.q_proj", OutputFormat::CompressedTensors);
    EXPECT_EQ(ct.packed, "model.layers.0.self_attn.q_proj.weight_packed");
    EXPECT_EQ(ct.micro_scale, "model.layers.0.self_attn.q_proj.weight_scale");
    EXPECT_EQ(ct.global_scale, "model.layers.0.self_attn.q_proj.weight_global_scale");
}

// The direction of this is the whole point: Modelopt multiplies by the stored
// number, compressed-tensors divides by it (vLLM: "CT stores as divisors").
TEST(QuantizeCheckpointOut, GlobalScaleIsReciprocalOnlyForCompressedTensors) {
    EXPECT_FLOAT_EQ(global_scale_value(0.25f, OutputFormat::Modelopt), 0.25f);
    EXPECT_FLOAT_EQ(global_scale_value(0.25f, OutputFormat::CompressedTensors), 4.0f);

    // Round trip: what the reader computes must come back to the scale used.
    const float scale = 1.0f / 3.0f;
    EXPECT_NEAR(1.0f / global_scale_value(scale, OutputFormat::CompressedTensors), scale, 1e-9f);
}

TEST(QuantizeCheckpointOut, ZeroScaleDoesNotBecomeInfinity) {
    // An all-zero weight yields no scale. Writing 1/0 would put an infinity in
    // the checkpoint, which contaminates the layer's whole hidden state rather
    // than nulling it.
    EXPECT_FLOAT_EQ(global_scale_value(0.0f, OutputFormat::CompressedTensors), 0.0f);
    EXPECT_FLOAT_EQ(global_scale_value(0.0f, OutputFormat::Modelopt), 0.0f);
}

// ---- fused groups --------------------------------------------------------

TEST(QuantizeCheckpointOut, FusedGroupsMatchEngineMerges) {
    const std::string p = "model.layers.3.self_attn.";
    const std::string q = fusion_group_key(p + "q_proj.weight");
    EXPECT_FALSE(q.empty());
    EXPECT_EQ(q, fusion_group_key(p + "k_proj.weight"));
    EXPECT_EQ(q, fusion_group_key(p + "v_proj.weight"));
    // o_proj is its own linear in every engine — grouping it would force an
    // unrelated scale onto it.
    EXPECT_EQ(fusion_group_key(p + "o_proj.weight"), "");

    const std::string m = "model.layers.3.mlp.";
    const std::string g = fusion_group_key(m + "gate_proj.weight");
    EXPECT_FALSE(g.empty());
    EXPECT_EQ(g, fusion_group_key(m + "up_proj.weight"));
    EXPECT_EQ(fusion_group_key(m + "down_proj.weight"), "");
    EXPECT_NE(g, q);

    // GDN / linear attention, from the same packed_modules_mapping.
    const std::string l = "model.layers.4.linear_attn.";
    EXPECT_EQ(fusion_group_key(l + "in_proj_qkv.weight"), fusion_group_key(l + "in_proj_z.weight"));
    EXPECT_EQ(fusion_group_key(l + "in_proj_b.weight"), fusion_group_key(l + "in_proj_a.weight"));
    // The two GDN groups are separate merges and must not share a scale.
    EXPECT_NE(fusion_group_key(l + "in_proj_qkv.weight"), fusion_group_key(l + "in_proj_b.weight"));
}

TEST(QuantizeCheckpointOut, FusedGroupsAreKeyedPerLayerAndPerExpert) {
    EXPECT_NE(fusion_group_key("model.layers.0.self_attn.q_proj.weight"),
              fusion_group_key("model.layers.1.self_attn.q_proj.weight"));
    // Per-expert MoE: expert 0's gate/up pair is a different merge from
    // expert 1's, so one loud expert must not set the other's scale.
    EXPECT_NE(fusion_group_key("model.layers.0.mlp.experts.0.gate_proj.weight"),
              fusion_group_key("model.layers.0.mlp.experts.1.gate_proj.weight"));
    EXPECT_EQ(fusion_group_key("model.layers.0.mlp.experts.7.gate_proj.weight"),
              fusion_group_key("model.layers.0.mlp.experts.7.up_proj.weight"));
}

TEST(QuantizeCheckpointOut, NonWeightsAndBareNamesHaveNoGroup) {
    EXPECT_EQ(fusion_group_key("model.layers.0.self_attn.q_proj.weight_scale"), "");
    EXPECT_EQ(fusion_group_key("model.layers.0.input_layernorm.weight"), "");
    EXPECT_EQ(fusion_group_key("q_proj.weight"), "");  // no parent prefix to key on
    EXPECT_EQ(fusion_group_key(""), "");
}

// ---- scales --------------------------------------------------------------

TEST(QuantizeCheckpointOut, ExportScalePutsLoudestBlockAtOne) {
    // Micro-scale = local_absmax/(tensor_scale*6), so the block holding the tensor peak sits at
    // exactly 1.0. Pinned against the obvious "improvement" of scaling by 448 to fill FP8's
    // range: measures 31.05 vs 29.47 PPL on Qwen3-0.6B (checkpoint_out.h).
    const float absmax = 3.5f;
    const float scale = export_tensor_scale(absmax);
    EXPECT_NEAR(absmax / (scale * 6.0f), 1.0f, 1e-5f);
}

TEST(QuantizeCheckpointOut, ExportScaleOfAnAllZeroTensorStaysUsable) {
    // Not 0: the kernel divides every value by this.
    EXPECT_GT(export_tensor_scale(0.0f), 0.0f);
    EXPECT_TRUE(std::isfinite(export_tensor_scale(0.0f)));
}

TEST(QuantizeCheckpointOut, Fp16AbsmaxIgnoresSignAndNonFinites) {
    // 1.0, -2.0, 0.5
    const uint16_t vals[] = {0x3C00, 0xC000, 0x3800};
    EXPECT_FLOAT_EQ(fp16_absmax(vals, 3), 2.0f);

    // A BF16 source can hold values FP16 cannot; the widened tensor then carries
    // an infinity. Letting it set the scale would zero the entire tensor.
    const uint16_t with_inf[] = {0x3C00, 0x7C00, 0xFC00, 0x7E00};  // 1.0, +inf, -inf, NaN
    EXPECT_FLOAT_EQ(fp16_absmax(with_inf, 4), 1.0f);

    const uint16_t zeros[] = {0x0000, 0x8000};
    EXPECT_FLOAT_EQ(fp16_absmax(zeros, 2), 0.0f);
    EXPECT_FLOAT_EQ(fp16_absmax(nullptr, 0), 0.0f);
}

TEST(QuantizeCheckpointOut, Fp16AbsmaxDecodesSubnormals) {
    const uint16_t sub[] = {0x0001};  // smallest positive subnormal, 2^-24
    EXPECT_FLOAT_EQ(fp16_absmax(sub, 1), std::ldexp(1.0f, -24));
}

// ---- the quantization_config ---------------------------------------------

TEST(QuantizeCheckpointOut, CompressedTensorsConfigCarriesWhatVllmTestsFor) {
    const std::string s = compressed_tensors_quant_config({"lm_head", "model.visual.merger.linear_fc1"},
                                                          /*calibrated=*/false);
    // vLLM's _is_nvfp4_format() reads exactly these five fields; any one of them
    // different and it silently selects another scheme.
    EXPECT_NE(s.find("\"strategy\": \"tensor_group\""), std::string::npos);
    EXPECT_NE(s.find("\"group_size\": 16"), std::string::npos);
    EXPECT_NE(s.find("\"num_bits\": 4"), std::string::npos);
    EXPECT_NE(s.find("\"type\": \"float\""), std::string::npos);
    EXPECT_NE(s.find("\"symmetric\": true"), std::string::npos);
    EXPECT_NE(s.find("\"format\": \"nvfp4-pack-quantized\""), std::string::npos);
    EXPECT_NE(s.find("\"quant_method\": \"compressed-tensors\""), std::string::npos);
    // Weight-only. Declaring activation quantization we never measured would
    // make vLLM quantize activations at runtime against absent scales.
    EXPECT_NE(s.find("\"input_activations\": null"), std::string::npos);
    EXPECT_NE(s.find("\"lm_head\""), std::string::npos);
    EXPECT_NE(s.find("\"model.visual.merger.linear_fc1\""), std::string::npos);
}

TEST(QuantizeCheckpointOut, EmptyIgnoreListStaysValidJson) {
    const std::string s = compressed_tensors_quant_config({}, false);
    EXPECT_NE(s.find("\"ignore\": []"), std::string::npos);
}

// ---- config.json patching ------------------------------------------------

TEST(QuantizeCheckpointOut, ReplacesAnExistingQuantizationConfig) {
    // Qwen3.8-27B ships `"quantization_config": null`. Prepending a second key
    // of the same name is legal JSON that most readers resolve to the LAST one,
    // so the checkpoint would announce itself as unquantized.
    const std::string src = R"({
  "model_type": "qwen3_5",
  "quantization_config": null,
  "vocab_size": 151936
})";
    const auto patched = patch_config_json(src, "{\"quant_method\": \"compressed-tensors\"}");
    ASSERT_TRUE(patched) << patched.error();
    const std::string& out = *patched;
    EXPECT_EQ(out.find("quantization_config"), out.rfind("quantization_config"));
    EXPECT_NE(out.find("\"quant_method\": \"compressed-tensors\""), std::string::npos);
    EXPECT_EQ(out.find("null"), std::string::npos);
    // Every other byte is untouched.
    EXPECT_NE(out.find("\"model_type\": \"qwen3_5\""), std::string::npos);
    EXPECT_NE(out.find("\"vocab_size\": 151936"), std::string::npos);
}

TEST(QuantizeCheckpointOut, ReplacesAnObjectValuedQuantizationConfig) {
    const std::string src = R"({"a": 1, "quantization_config": {"nested": {"x": [1,2]}}, "b": 2})";
    const auto patched = patch_config_json(src, "{\"new\": true}");
    ASSERT_TRUE(patched) << patched.error();
    const std::string& out = *patched;
    EXPECT_EQ(out, R"({"a": 1, "quantization_config": {"new": true}, "b": 2})");
}

TEST(QuantizeCheckpointOut, InsertsWhenAbsent) {
    const std::string src = "{\n  \"model_type\": \"qwen3\"\n}\n";
    const auto patched = patch_config_json(src, "{\"q\": 1}");
    ASSERT_TRUE(patched) << patched.error();
    const std::string& out = *patched;
    EXPECT_NE(out.find("\"quantization_config\": {\"q\": 1},"), std::string::npos);
    EXPECT_NE(out.find("\"model_type\": \"qwen3\""), std::string::npos);
}

TEST(QuantizeCheckpointOut, InsertsIntoAnEmptyObjectWithoutATrailingComma) {
    const auto patched = patch_config_json("{}", "{\"q\": 1}");
    ASSERT_TRUE(patched) << patched.error();
    const std::string& out = *patched;
    EXPECT_EQ(out.find(','), std::string::npos);
    const auto ws_patched = patch_config_json("{  \n }", "{\"q\": 1}");
    ASSERT_TRUE(ws_patched) << ws_patched.error();
    EXPECT_EQ(ws_patched->find(','), std::string::npos);
}

TEST(QuantizeCheckpointOut, DoesNotMatchTheKeyInsideANestedObjectOrAString) {
    // A nested `quantization_config` belongs to something else, and the same
    // word in a string value is not a key at all. Either one replaced instead
    // of the top-level key would leave the real declaration absent.
    const std::string src =
        R"({"text_config": {"quantization_config": "inner"}, "note": "quantization_config", "z": 0})";
    const auto patched = patch_config_json(src, "{\"q\": 1}");
    ASSERT_TRUE(patched) << patched.error();
    const std::string& out = *patched;
    EXPECT_NE(out.find("\"text_config\": {\"quantization_config\": \"inner\"}"), std::string::npos);
    EXPECT_NE(out.find("\"note\": \"quantization_config\""), std::string::npos);
    EXPECT_NE(out.find("\"quantization_config\": {\"q\": 1},"), std::string::npos);
}

// Checks the writer against the loader that reads it back: imp detected compressed-tensors
// from recipe.yaml alone, so a checkpoint this tool wrote correctly but without a recipe was
// read as Modelopt and dequantized by the reciprocal of its own scales - PPL 31.05 -> 1.2e47,
// nothing failed.
TEST(QuantizeCheckpointOut, WhatTheWriterDeclaresIsWhatTheLoaderDetects) {
    const std::string dir =
        (std::filesystem::temp_directory_path() / ("ckpt_out_" + std::to_string(::getpid()))).string();
    std::filesystem::create_directories(dir);

    // A config.json shaped like a real source, patched exactly as the writer
    // patches it — not a hand-written stand-in, so the two cannot drift.
    const std::string src = R"({
  "architectures": ["Qwen3ForCausalLM"],
  "model_type": "qwen3",
  "quantization_config": null,
  "vocab_size": 151936
})";
    const auto patched = patch_config_json(src,
                                           compressed_tensors_quant_config({"lm_head", "model.embed_tokens"},
                                                                           false));
    ASSERT_TRUE(patched) << patched.error();
    std::ofstream(dir + "/config.json") << *patched;

    imp::HFConfigLoader::NvFP4Config cfg;
    ASSERT_TRUE(imp::HFConfigLoader::load_nvfp4_config(dir, cfg))
        << "loader did not recognise the checkpoint the writer just declared";
    // LLM_COMPRESSOR is what selects the divide-by-scale convention downstream.
    // MODELOPT here means every weight comes back scaled by amax^2/36.
    EXPECT_EQ(cfg.format, imp::HFConfigLoader::NvFP4Format::LLM_COMPRESSOR);
    EXPECT_EQ(cfg.group_size, 16);
    EXPECT_EQ(cfg.exclude_modules.size(), 2u);

    // The recipe.yaml written beside it must say the same thing, because a
    // reader that predates config.json detection consults only that file — and
    // reading this checkpoint as Modelopt inverts every scale in silence.
    const auto recipe = write_recipe_yaml(dir, {"lm_head", "model.embed_tokens"});
    ASSERT_TRUE(recipe) << recipe.error();
    std::filesystem::remove(dir + "/config.json");
    imp::HFConfigLoader::NvFP4Config from_recipe;
    ASSERT_TRUE(imp::HFConfigLoader::load_nvfp4_config(dir, from_recipe));
    EXPECT_EQ(from_recipe.format, cfg.format);
    EXPECT_EQ(from_recipe.group_size, cfg.group_size);
    EXPECT_EQ(from_recipe.exclude_modules, cfg.exclude_modules);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(QuantizeCheckpointOut, SurvivesEscapesAndRejectsNonObjects) {
    // A key whose string contains an escaped quote must not end the scan early.
    const std::string src = R"({"chat_template": "say \"hi\"", "quantization_config": 1})";
    const auto patched = patch_config_json(src, "{\"q\": 1}");
    ASSERT_TRUE(patched) << patched.error();
    const std::string& out = *patched;
    EXPECT_NE(out.find("\"quantization_config\": {\"q\": 1}"), std::string::npos);

    EXPECT_FALSE(patch_config_json("[1,2]", "{}").has_value());
    EXPECT_FALSE(patch_config_json("", "{}").has_value());
    EXPECT_FALSE(patch_config_json("{\"a\"", "{}").has_value());
}

// The refusal has to be reachable before the conversion, not at the copy step
// where the file is finally needed — on a 27B source that is 25 minutes of work
// thrown away, and the modelopt path must not be caught by it at all.
TEST(QuantizeCheckpointOut, RefusesCompressedTensorsWithoutAConfigJson) {
    const std::string dir =
        (std::filesystem::temp_directory_path() / ("ckpt_noconf_" + std::to_string(::getpid()))).string();
    std::filesystem::create_directories(dir);

    const auto refused = can_declare_quantization(dir, OutputFormat::CompressedTensors);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("config.json"), std::string::npos);
    // Modelopt declares itself in a file it writes itself, so it is unaffected.
    EXPECT_TRUE(can_declare_quantization(dir, OutputFormat::Modelopt).has_value());

    std::ofstream(dir + "/config.json") << "{}";
    EXPECT_TRUE(can_declare_quantization(dir, OutputFormat::CompressedTensors).has_value());

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// vLLM refuses lm_head.weight_global_scale outright; imp reads it fine (byte-identical
// greedy, since its own default already quantizes a native head at load: +0.99% PPL for
// +10.4% decode, docs/QUANTIZATION.md). Defensible for an imp-only checkpoint, useless for a
// portable one; the caller must be warned before conversion, not after.
TEST(QuantizeCheckpointOut, WarnsOnlyWhenLmHeadMeetsCompressedTensors) {
    EXPECT_NE(portability_warning(OutputFormat::CompressedTensors, /*quantize_lm_head=*/true), nullptr);
    EXPECT_EQ(portability_warning(OutputFormat::CompressedTensors, false), nullptr);
    EXPECT_EQ(portability_warning(OutputFormat::Modelopt, true), nullptr);
    EXPECT_EQ(portability_warning(OutputFormat::Modelopt, false), nullptr);

    const std::string w = portability_warning(OutputFormat::CompressedTensors, true);
    // Names the flag, the format and the symptom, so the reader can act on it.
    EXPECT_NE(w.find("--lm-head"), std::string::npos);
    EXPECT_NE(w.find("lm_head.weight_global_scale"), std::string::npos);
    EXPECT_NE(w.find("modelopt"), std::string::npos);
}

// A sharded checkpoint is unreadable without an index, and the index can't be copied from
// the source (quantizing one weight makes three tensors). A wrong index fails at load with
// the misleading "No .gguf file found in directory".

namespace {
struct TempDir {
    std::string path;
    TempDir() {
        path = (std::filesystem::temp_directory_path() /
                ("ckpt_w_" + std::to_string(::getpid()) + "_" + std::to_string(counter()++)))
                   .string();
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    static int& counter() {
        static int n = 0;
        return n;
    }
    std::string read(const std::string& name) const {
        std::ifstream f(path + "/" + name);
        return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    }
};
}  // namespace

TEST(QuantizeCheckpointOut, ShardIndexMapsEveryTensorAndTotalsTheBytes) {
    TempDir d;
    const auto indexed =
        write_shard_index(d.path,
                          {{"model.layers.0.q.weight_packed", "model-00001-of-00002.safetensors"},
                           {"model.layers.0.q.weight_scale", "model-00001-of-00002.safetensors"},
                           {"lm_head.weight", "model-00002-of-00002.safetensors"}},
                          4242);
    ASSERT_TRUE(indexed) << indexed.error();
    const std::string s = d.read("model.safetensors.index.json");
    EXPECT_NE(s.find("\"total_size\": 4242"), std::string::npos);
    EXPECT_NE(s.find("\"model.layers.0.q.weight_packed\": \"model-00001-of-00002.safetensors\""),
              std::string::npos);
    EXPECT_NE(s.find("\"lm_head.weight\": \"model-00002-of-00002.safetensors\""), std::string::npos);
    // Valid JSON: no trailing comma after the last entry.
    EXPECT_EQ(s.find(",\n  }"), std::string::npos);
    EXPECT_EQ(s.find(",\n}"), std::string::npos);
}

TEST(QuantizeCheckpointOut, CompressedTensorsCopyPatchesTheConfigItCopies) {
    TempDir src, dst;
    std::ofstream(src.path + "/config.json") << R"({"model_type": "qwen3", "vocab_size": 151936})";
    std::ofstream(src.path + "/tokenizer.json") << R"({"version": "1.0"})";
    // A file imp never reads but other loaders do: it must travel, or the
    // output stops loading elsewhere for a reason nobody can see here.
    std::ofstream(src.path + "/preprocessor_config.json") << R"({"image_mean": [0.5]})";

    const auto copied = copy_aux_files(src.path, dst.path, OutputFormat::CompressedTensors, {"lm_head"},
                                       /*calibrated=*/false);
    ASSERT_TRUE(copied) << copied.error();
    const std::string cfg = dst.read("config.json");
    EXPECT_NE(cfg.find("\"quant_method\": \"compressed-tensors\""), std::string::npos);
    EXPECT_NE(cfg.find("\"vocab_size\": 151936"), std::string::npos) << "source fields must survive";
    EXPECT_NE(cfg.find("\"lm_head\""), std::string::npos) << "the ignore list must be written";
    EXPECT_FALSE(dst.read("tokenizer.json").empty());
    EXPECT_FALSE(dst.read("preprocessor_config.json").empty()) << "*_config.json travels by pattern";
}

TEST(QuantizeCheckpointOut, ModeloptCopyLeavesTheConfigAlone) {
    TempDir src, dst;
    const std::string original = R"({"model_type": "qwen3", "quantization_config": null})";
    std::ofstream(src.path + "/config.json") << original;

    const auto copied = copy_aux_files(src.path, dst.path, OutputFormat::Modelopt, {"lm_head"}, false);
    ASSERT_TRUE(copied) << copied.error();
    // Modelopt declares itself in hf_quant_config.json; touching config.json
    // here would put two disagreeing declarations in one checkpoint.
    EXPECT_EQ(dst.read("config.json"), original);
}

TEST(QuantizeCheckpointOut, RecipeSaysTheSameSchemeTheConfigDoes) {
    TempDir d;
    const auto recipe = write_recipe_yaml(d.path, {"lm_head", "re:.*router"});
    ASSERT_TRUE(recipe) << recipe.error();
    const std::string y = d.read("recipe.yaml");
    EXPECT_NE(y.find("scheme: NVFP4"), std::string::npos);
    EXPECT_NE(y.find("targets: [Linear]"), std::string::npos);
    // Quoted: a bare re:... entry parses as a YAML mapping key, not a string.
    EXPECT_NE(y.find("'re:.*router'"), std::string::npos);
}

// ---- LM head export (#2479) ----------------------------------------------

TEST(QuantizeFp8Head, ParsesModesAndDefaultsPerFormat) {
    LmHeadExport h = LmHeadExport::Source;
    ASSERT_TRUE(parse_lm_head_export("fp8", h));
    EXPECT_EQ(h, LmHeadExport::Fp8);
    ASSERT_TRUE(parse_lm_head_export("nvfp4", h));
    EXPECT_EQ(h, LmHeadExport::Nvfp4);
    ASSERT_TRUE(parse_lm_head_export("source", h));
    EXPECT_EQ(h, LmHeadExport::Source);
    EXPECT_FALSE(parse_lm_head_export("bf16", h));
    EXPECT_EQ(h, LmHeadExport::Source);  // a refused name leaves the value alone
    EXPECT_STREQ(lm_head_export_name(LmHeadExport::Fp8), "fp8");
    // vLLM's ParallelLMHead takes no scales: the portable layout keeps the source head.
    EXPECT_EQ(default_lm_head_export(OutputFormat::Modelopt), LmHeadExport::Fp8);
    EXPECT_EQ(default_lm_head_export(OutputFormat::CompressedTensors), LmHeadExport::Source);
}

TEST(QuantizeFp8Head, WritableOnlyForTheTopLevelHeadTheGemvServes) {
    uint16_t dummy = 0;
    std::string why;
    imp::RawTensor t{"lm_head.weight", "BF16", {151936, 5120}, &dummy, 0};
    EXPECT_TRUE(fp8_head_writable(t, why)) << why;
    t.dtype = "F16";
    EXPECT_TRUE(fp8_head_writable(t, why)) << why;
    t.shape = {151936, 1536};  // 1536 % 256 == 0
    EXPECT_TRUE(fp8_head_writable(t, why)) << why;
    t.shape = {151936, 2880};  // gpt-oss: 45 chunks of 64
    EXPECT_TRUE(fp8_head_writable(t, why)) << why;
    t.shape = {151936, 2688};  // Nemotron-3-Nano: 42 chunks
    EXPECT_TRUE(fp8_head_writable(t, why)) << why;
    t.shape = {151936, 2720};  // not a GEMV row width
    EXPECT_FALSE(fp8_head_writable(t, why));
    EXPECT_NE(why.find("2720"), std::string::npos);
    t.shape = {151936, 5120};
    t.dtype = "F8_E4M3";
    EXPECT_FALSE(fp8_head_writable(t, why));
    t.dtype = "BF16";
    t.name = "mtp.lm_head.weight";  // the runtime maps only lm_head.weight to out_proj
    EXPECT_FALSE(fp8_head_writable(t, why));
}

TEST(QuantizeFp8Head, StagesTheBitsTheLoaderUploads) {
    // 1.0, -2.5, BF16 max finite (-> FP16 inf), an FP16 subnormal, 0x0001 (underflow), 65520
    const std::vector<uint16_t> bf16 = {0x3F80, 0xC020, 0x7F7F, 0x3800, 0x0001, 0x4780};
    imp::RawTensor t{"lm_head.weight", "BF16", {2, 3}, bf16.data(), bf16.size() * 2};
    const std::vector<uint16_t> got = head_fp16_as_loaded(t);

    const int64_t shape[2] = {2, 3};
    imp::Tensor w(const_cast<uint16_t*>(bf16.data()), imp::QType::BF16, 2, shape, false);
    imp::wupload::StagePlan p;
    ASSERT_TRUE(imp::wupload::Bf16Fmt::stage(w, imp::QType::BF16, false, 0.0f, p));
    EXPECT_EQ(got, p.h16);  // the out_proj upload path, offset 0
    EXPECT_EQ(got[0], 0x3C00);
    EXPECT_EQ(got[1], 0xC100);

    const std::vector<uint16_t> f16 = {0x3C00, 0x8001, 0x7BFF, 0x0000};
    imp::RawTensor h{"lm_head.weight", "F16", {1, 4}, f16.data(), f16.size() * 2};
    EXPECT_EQ(head_fp16_as_loaded(h), f16);  // F16 goes up as is

    const std::vector<float> f32 = {1.0f, -0.5f, 3.0e-6f, 70000.0f};
    imp::RawTensor f{"lm_head.weight", "F32", {1, 4}, f32.data(), f32.size() * 4};
    const std::vector<uint16_t> f32_got = head_fp16_as_loaded(f);
    ASSERT_EQ(f32_got.size(), 4u);
    for (size_t i = 0; i < f32.size(); i++)
        EXPECT_EQ(f32_got[i], imp::wupload::float_to_fp16(f32[i])) << i;
}

TEST(QuantizeFp8Head, WritesCodesAndRowScalesUnderTheLoaderNames) {
    const std::vector<uint8_t> codes(4 * 256, 0x38);
    const std::vector<float> scales = {0.5f, 0.25f, 1.0f, 2.0f};
    const auto outs = fp8_head_outputs(4, 256, codes.data(), scales.data());
    EXPECT_EQ(outs[0].name, "lm_head.weight");
    EXPECT_EQ(outs[0].dtype, "F8_E4M3");
    EXPECT_EQ(outs[0].shape, (std::vector<int64_t>{4, 256}));
    EXPECT_EQ(outs[0].data, codes.data());
    EXPECT_EQ(outs[0].nbytes, 4u * 256u);
    // weight_map.cpp routes exactly this name to out_proj_row_scales_.
    EXPECT_EQ(outs[1].name, imp::kLmHeadRowScaleTensor);
    EXPECT_EQ(outs[1].dtype, "F32");
    EXPECT_EQ(outs[1].shape, (std::vector<int64_t>{4}));
    EXPECT_EQ(outs[1].data, scales.data());
    EXPECT_EQ(outs[1].nbytes, 16u);
    EXPECT_EQ(outs[0].nbytes + outs[1].nbytes, fp8_head_bytes(4, 256));
}

// The loader serves exactly what the writer emits, and refuses codes it cannot pair with scales.
TEST(QuantizeFp8Head, LoaderAcceptsTheWrittenHeadOnly) {
    uint8_t byte = 0;
    const int64_t hs[2] = {4, 256}, ss[1] = {4}, bad_ss[1] = {3}, ns[1] = {256}, narrow[2] = {4, 128};
    const imp::Tensor head(&byte, imp::QType::FP8_E4M3, 2, hs, true);
    const imp::Tensor sc(&byte, imp::QType::F32, 1, ss, false);
    const imp::Tensor norm(&byte, imp::QType::F16, 1, ns, true);
    EXPECT_TRUE(imp::wupload::lm_head_row_scales_ok(head, norm, sc));
    EXPECT_FALSE(imp::wupload::lm_head_row_scales_ok(head, norm,
                                                     imp::Tensor(&byte, imp::QType::F32, 1, bad_ss, false)));
    EXPECT_FALSE(
        imp::wupload::lm_head_row_scales_ok(head, norm, imp::Tensor(&byte, imp::QType::F16, 1, ss, false)));
    EXPECT_FALSE(
        imp::wupload::lm_head_row_scales_ok(imp::Tensor(&byte, imp::QType::BF16, 2, hs, true), norm, sc));
    EXPECT_FALSE(
        imp::wupload::lm_head_row_scales_ok(imp::Tensor(&byte, imp::QType::FP8_E4M3, 2, narrow, true), norm,
                                            sc));
    EXPECT_FALSE(
        imp::wupload::lm_head_row_scales_ok(head, imp::Tensor(&byte, imp::QType::BF16, 1, ns, true), sc));
}

TEST(QuantizeFp8Head, Qwen38HeadIsHalfTheBf16Bytes) {
    // docs/ROADMAP.md row 104: 248320 x 5120, BF16 2425.0 MiB -> 1213.4 MiB.
    const size_t fp8 = fp8_head_bytes(248320, 5120);
    EXPECT_EQ(fp8, 1272391680u);
    EXPECT_NEAR(fp8 / 1048576.0, 1213.4, 0.05);
    EXPECT_NEAR(248320.0 * 5120 * 2 / 1048576.0, 2425.0, 0.05);
}

// ---- FP8 KV hint (#2480) -------------------------------------------------

TEST(QuantizeKvHint, AllowlistIsTheMeasuredFamiliesOnly) {
    EXPECT_TRUE(kv_fp8_hint_allowlisted("qwen3"));      // Qwen3-14B +1.07 %
    EXPECT_TRUE(kv_fp8_hint_allowlisted("qwen3_moe"));  // Qwen3-30B-A3B neutral
    for (const char* mt : {"", "llama", "qwen2", "qwen3_5", "qwen3_next", "deepseek_v2", "gemma3", "gpt_oss"})
        EXPECT_FALSE(kv_fp8_hint_allowlisted(mt)) << mt;

    KvHint h = KvHint::None;
    ASSERT_TRUE(parse_kv_hint("auto", h));
    EXPECT_EQ(h, KvHint::Auto);
    ASSERT_TRUE(parse_kv_hint("fp8", h));
    EXPECT_EQ(h, KvHint::Fp8);
    ASSERT_TRUE(parse_kv_hint("none", h));
    EXPECT_EQ(h, KvHint::None);
    EXPECT_FALSE(parse_kv_hint("FP8", h));

    EXPECT_TRUE(kv_fp8_hint_on(KvHint::Auto, "qwen3"));
    EXPECT_FALSE(kv_fp8_hint_on(KvHint::Auto, "llama"));
    EXPECT_TRUE(kv_fp8_hint_on(KvHint::Fp8, "llama"));
    EXPECT_FALSE(kv_fp8_hint_on(KvHint::None, "qwen3"));

    // compressed-tensors has no field imp reads the hint from: never declared there.
    EXPECT_TRUE(kv_fp8_for_export(KvHint::Auto, OutputFormat::Modelopt, "qwen3_moe"));
    EXPECT_FALSE(kv_fp8_for_export(KvHint::Auto, OutputFormat::CompressedTensors, "qwen3_moe"));
    EXPECT_FALSE(kv_fp8_for_export(KvHint::Fp8, OutputFormat::CompressedTensors, "qwen3"));
    EXPECT_STREQ(kv_hint_name(KvHint::None), "none");
}

TEST(QuantizeKvHint, LoaderReadsTheHintTheWriterDeclares) {
    for (const bool kv_fp8 : {true, false}) {
        TempDir d;
        const auto wrote = write_modelopt_quant_config(d.path, {"lm_head"}, /*calibrated=*/false, kv_fp8,
                                                       "{}");
        ASSERT_TRUE(wrote) << wrote.error();
        imp::HFConfigLoader::NvFP4Config cfg;
        ASSERT_TRUE(imp::HFConfigLoader::load_nvfp4_config(d.path, cfg)) << d.read("hf_quant_config.json");
        // runtime/init/init_resolver.cpp compares against exactly "FP8"; null reads as empty.
        EXPECT_EQ(cfg.kv_cache_quant_algo, kv_fp8 ? "FP8" : "") << d.read("hf_quant_config.json");
        ASSERT_EQ(cfg.exclude_modules.size(), 1u);
        EXPECT_EQ(cfg.exclude_modules[0], "lm_head");
    }
}

// What vLLM keys a ModelOpt checkpoint on (config.json quantization_config, quant_method modelopt): without
// it vLLM 0.33.0 loaded an NVFP4 Flint as unquantized and ran out of memory.
TEST(QuantizeCheckpointOut, ModeloptConfigJsonBlockDeclaresTheAlgorithm) {
    const std::vector<std::string> excluded = {"lm_head", "model.layers.0.mlp.gate"};
    const std::string a4 = modelopt_config_json_block(excluded, /*kv_fp8=*/true, /*act_a16=*/false);
    EXPECT_NE(a4.find("\"quant_method\": \"modelopt\""), std::string::npos);
    EXPECT_NE(a4.find("\"quant_algo\": \"NVFP4\""), std::string::npos);
    // Q-15: no input_scale tensor is written; a declared activation scheme sends vLLM's W4A4 path to an
    // input_scale it never loads, null routes NVFP4 to W4A16 (vLLM 0.31 ModelOptNvFp4Config).
    EXPECT_NE(a4.find("\"input_activations\": null"), std::string::npos);
    EXPECT_EQ(a4.find("\"input_activations\": {"), std::string::npos);
    EXPECT_NE(a4.find("\"kv_cache_scheme\""), std::string::npos);
    EXPECT_NE(a4.find("\"ignore\": [\"lm_head\", \"model.layers.0.mlp.gate\"]"), std::string::npos);
    const std::string a16 = modelopt_config_json_block(excluded, false, true);
    EXPECT_NE(a16.find("\"quant_algo\": \"W4A16_NVFP4\""), std::string::npos);
    EXPECT_NE(a16.find("\"input_activations\": null"), std::string::npos) << "weights only";
    EXPECT_EQ(a16.find("\"kv_cache_scheme\""), std::string::npos);
    const auto patched = patch_config_json("{\"model_type\": \"flint\", \"hidden_size\": 2048}", a16);
    ASSERT_TRUE(patched.has_value()) << patched.error();
    EXPECT_NE(patched->find("\"quantization_config\""), std::string::npos);
    EXPECT_NE(patched->find("\"hidden_size\": 2048"), std::string::npos);
}

TEST(QuantizeCheckpointOut, ModeloptDeclarationOnlyForOneAlgorithm) {
    const std::string none = "/nonexistent-imp-quantize-out";
    EXPECT_TRUE(declare_modelopt_in_config_json(none, {}, false, false, /*modelopt=*/false, /*mixed=*/false));
    EXPECT_TRUE(declare_modelopt_in_config_json(none, {}, false, false, true, /*mixed=*/true))
        << "a mixed checkpoint keeps hf_quant_config.json alone";
    EXPECT_FALSE(
        declare_modelopt_in_config_json(none, {}, false, /*act_a16=*/true, /*modelopt=*/false, false))
        << "--act a16 with the compressed-tensors format";
    EXPECT_FALSE(declare_modelopt_in_config_json(none, {}, false, true, true, /*mixed=*/true))
        << "--act a16 with an FP8 lm_head";
    EXPECT_TRUE(declare_modelopt_in_config_json(none, {}, false, true, true, false))
        << "no config.json to declare in is not an error";
}
