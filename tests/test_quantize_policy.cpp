// Which tensors imp-quantize touches/refuses. Already wrong once in the ship-a-working-
// looking-model direction: #1159 quantized MLA latent projections and MoE routers because
// they are 2-D and K-aligned, producing a checkpoint that loaded and emitted garbage.

#include "../tools/imp-quantize/tensor_policy.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace imp::quantize {
namespace {

RawTensor tensor(const std::string& name, std::vector<int64_t> shape, const std::string& dtype = "BF16") {
    RawTensor t;
    t.name = name;
    t.dtype = dtype;
    t.shape = std::move(shape);
    return t;
}

bool quantizes(const RawTensor& t, bool lm_head = false) {
    std::string why;
    return should_quantize(t, lm_head, why);
}

std::string reason(const RawTensor& t, bool lm_head = false) {
    std::string why;
    should_quantize(t, lm_head, why);
    return why;
}

TEST(QuantizePolicy, TakesOrdinaryLinearWeights) {
    EXPECT_TRUE(quantizes(tensor("model.layers.0.self_attn.q_proj.weight", {4096, 4096})));
    EXPECT_TRUE(quantizes(tensor("model.layers.0.mlp.down_proj.weight", {4096, 11008})));
    EXPECT_TRUE(quantizes(tensor("model.layers.0.mlp.experts.7.gate_proj.weight", {1408, 2048})))
        << "per-expert 2-D is the supported MoE layout";
}

// The two roles from #1159. Both are 2-D and K-aligned, so only the name
// distinguishes them from a weight that must be quantized.
TEST(QuantizePolicy, RefusesMlaLatentProjectionsAndTheRouter) {
    EXPECT_FALSE(quantizes(tensor("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", {576, 2048})));
    EXPECT_FALSE(quantizes(tensor("model.layers.0.self_attn.kv_b_proj.weight", {4096, 512})));
    EXPECT_FALSE(quantizes(tensor("model.layers.0.mlp.gate.weight", {64, 2048})));
    EXPECT_FALSE(quantizes(tensor("model.layers.0.mlp.router.weight", {64, 2048})));
    // Gemma-4 spelling; the reference NVFP4 export keeps it BF16.
    EXPECT_FALSE(quantizes(tensor("model.language_model.layers.0.router.proj.weight", {128, 2816})));
}

// The loaders read these as F16/BF16/F32; as NVFP4 the export lost its image or audio input.
TEST(QuantizePolicy, RefusesMultimodalProjectorsAndTheAudioTower) {
    EXPECT_FALSE(quantizes(tensor("model.embed_vision.embedding_projection.weight", {2816, 1152})));
    EXPECT_FALSE(quantizes(tensor("model.embed_audio.embedding_projection.weight", {2048, 1536})));
    EXPECT_FALSE(quantizes(
        tensor("model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight", {4096, 1024})));
    EXPECT_FALSE(quantizes(tensor("multi_modal_projector.linear_1.weight", {2048, 4096})));
    EXPECT_FALSE(quantizes(tensor("model.vision_adapter.fc1.weight", {4096, 6144})));
    EXPECT_FALSE(quantizes(tensor("model.vision_projection.weight", {6656, 4096})));
}

// `_gate.weight` is not `.gate.weight`: the [1, hidden] shared-expert gate passed the router
// suffix test and was written as NVFP4, which the loader uploads as F32.
TEST(QuantizePolicy, RefusesTheSharedExpertGate) {
    EXPECT_FALSE(quantizes(tensor("model.layers.0.mlp.shared_expert_gate.weight", {1, 2048})));
    EXPECT_FALSE(quantizes(tensor("model.language_model.layers.0.mlp.shared_expert_gate.weight", {1, 2560})));
    // The shared expert's own projections stay quantized.
    EXPECT_TRUE(quantizes(tensor("model.layers.0.mlp.shared_expert.gate_proj.weight", {512, 2048})));
}

// `gate_proj` is an expert projection, `gate` is the router. A substring test
// instead of a suffix test would silently stop quantizing every expert.
TEST(QuantizePolicy, GateProjIsNotTheRouter) {
    EXPECT_TRUE(quantizes(tensor("model.layers.0.mlp.experts.0.gate_proj.weight", {1408, 2048})));
    EXPECT_TRUE(quantizes(tensor("model.layers.0.mlp.gate_proj.weight", {11008, 4096})));
}

TEST(QuantizePolicy, LeavesEmbeddingsNormsAndBiasesAlone) {
    EXPECT_FALSE(quantizes(tensor("model.embed_tokens.weight", {151936, 4096})));
    EXPECT_FALSE(quantizes(tensor("model.layers.0.input_layernorm.weight", {4096})));
    EXPECT_FALSE(quantizes(tensor("model.layers.0.self_attn.q_proj.bias", {4096})));
}

TEST(QuantizePolicy, LmHeadNeedsTheFlag) {
    const auto t = tensor("lm_head.weight", {151936, 4096});
    EXPECT_FALSE(quantizes(t, /*lm_head=*/false));
    EXPECT_TRUE(quantizes(t, /*lm_head=*/true));
}

// Q-14 (#3409): an NVFP4 input wrote every shard as a copy, then exited 1 on n_quantized == 0.
// The pre-write count asks this per tensor: an NVFP4 checkpoint answers false for every tensor.
TEST(QuantizePolicy, WriterQuantizesNothingOfAnNvfp4Checkpoint) {
    const std::string m = "model.layers.0.mlp.up_proj.";
    const std::vector<RawTensor> nvfp4 = {tensor(m + "weight", {4096, 2048}, "U8"),
                                          tensor(m + "weight_scale", {4096, 256}, "F8_E4M3"),
                                          tensor(m + "weight_scale_2", {}, "F32"),
                                          tensor("model.norm.weight", {4096})};
    for (const auto& t : nvfp4)
        EXPECT_FALSE(writer_quantizes(t, {})) << t.name;
    EXPECT_TRUE(writer_quantizes(tensor(m + "weight", {4096, 4096}), {}));
    QuantizeContext gated, fp8, stacked;
    gated.gated = true;
    fp8.fp8_paired = true;
    stacked.stacked = true;
    EXPECT_FALSE(writer_quantizes(tensor(m + "weight", {4096, 4096}), gated));
    EXPECT_TRUE(writer_quantizes(tensor(m + "weight", {4096, 4096}, "F8_E4M3"), fp8));
    EXPECT_TRUE(writer_quantizes(tensor("model.layers.0.mlp.experts.gate_up_proj", {8, 64, 64}), stacked));
}

TEST(QuantizePolicy, RefusesMisalignedKAndNonFloatDtypes) {
    EXPECT_FALSE(quantizes(tensor("model.layers.0.mlp.up_proj.weight", {4096, 100})))
        << "K must be a multiple of the 16-value micro-block";
    EXPECT_FALSE(quantizes(tensor("model.layers.0.mlp.up_proj.weight", {4096, 4096}, "U8")));
}

// Rank check must come BEFORE the name check: in the other order a stacked tensor was
// diagnosed as "not a .weight tensor" (no SKIP line, no counter, no exclusion) and was
// copied through silently. Real stacked checkpoints never use the .weight suffix.
TEST(QuantizePolicy, DiagnosesAStackWhateverItIsNamed) {
    EXPECT_NE(reason(tensor("model.layers.0.mlp.experts.gate_up_proj", {128, 1408, 2048})).find("3-D"),
              std::string::npos);
    EXPECT_NE(reason(tensor("model.layers.0.mlp.experts.gate_up_proj_blocks", {32, 5760, 90})).find("3-D"),
              std::string::npos);
    EXPECT_NE(reason(tensor("model.layers.0.mlp.experts.down_proj.weight", {128, 2048, 1408})).find("3-D"),
              std::string::npos)
        << "and still a stack when it does end in .weight";
}

TEST(StackedExperts, FindsThemUnderEveryRealNamingConvention) {
    const std::vector<RawTensor> tensors = {
        tensor("model.layers.0.mlp.experts.gate_up_proj", {128, 1408, 2048}),   // Gemma-4 style
        tensor("model.layers.0.mlp.experts.down_proj_blocks", {32, 5760, 90}),  // gpt-oss style
        tensor("model.layers.0.self_attn.q_proj.weight", {4096, 4096}),         // ordinary 2-D
        tensor("model.embed_tokens.weight", {151936, 4096}),
    };
    const auto found = find_stacked_expert_tensors(tensors);
    ASSERT_EQ(found.size(), 2u);
    EXPECT_EQ(found[0]->name, "model.layers.0.mlp.experts.gate_up_proj");
    EXPECT_EQ(found[1]->name, "model.layers.0.mlp.experts.down_proj_blocks");
}

// Rank 3 on its own is not a reason to refuse a checkpoint — a vision tower has
// plenty of 3-D tensors that have nothing to do with MoE.
TEST(StackedExperts, IgnoresThreeDTensorsThatAreNotExperts) {
    const std::vector<RawTensor> tensors = {
        tensor("model.vision.patch_embed.proj.weight", {1024, 3, 16}),
        tensor("model.layers.0.conv1d.weight", {4096, 1, 4}),
        tensor("model.vision.pos_embed", {1, 2304, 1024}),
    };
    EXPECT_TRUE(find_stacked_expert_tensors(tensors).empty());
}

// Already-quantized stacks are somebody else's export, not an input this tool
// would have mangled — it refuses them on dtype long before rank matters.
TEST(StackedExperts, IgnoresNonFloatStacks) {
    const std::vector<RawTensor> tensors = {
        tensor("model.layers.0.mlp.experts.gate_up_proj_blocks", {32, 5760, 90}, "U8"),
    };
    EXPECT_TRUE(find_stacked_expert_tensors(tensors).empty());
}

// #1273 root cause: a Qwen3.5/Qwen3-Next attn_output_gate layer emits Q and the sigmoid gate
// from ONE q_proj, two roles with very different NVFP4 sensitivity. Detected by shape: a
// gated q_proj emits twice what the layer's o_proj consumes.

// A gated hybrid attention layer: 16 heads x 256, so o_proj consumes 4096 and
// q_proj emits 8192 (Q + gate). Matches Qwen3.6-35B-A3B.
std::vector<RawTensor> gated_layer(const std::string& prefix) {
    return {tensor(prefix + ".self_attn.q_proj.weight", {8192, 2048}),
            tensor(prefix + ".self_attn.k_proj.weight", {512, 2048}),
            tensor(prefix + ".self_attn.v_proj.weight", {512, 2048}),
            tensor(prefix + ".self_attn.o_proj.weight", {2048, 4096})};
}

// A dense attention layer: q_proj emits exactly what o_proj consumes.
std::vector<RawTensor> plain_layer(const std::string& prefix) {
    return {tensor(prefix + ".self_attn.q_proj.weight", {4096, 4096}),
            tensor(prefix + ".self_attn.o_proj.weight", {4096, 4096})};
}

TEST(FusedGateQProj, FindsTheGatedProjectionAndLeavesADenseOneAlone) {
    std::vector<RawTensor> ts = gated_layer("model.layers.3");
    const auto found = find_fused_gate_q_projections(ts);
    ASSERT_EQ(found.size(), 1u) << "a q_proj emitting 2x the o_proj input carries a gate";
    EXPECT_EQ(found[0]->name, "model.layers.3.self_attn.q_proj.weight");

    std::vector<RawTensor> dense = plain_layer("model.layers.3");
    EXPECT_TRUE(find_fused_gate_q_projections(dense).empty()) << "a dense q_proj must not match";
}

TEST(FusedGateQProj, MatchesPerLayerRatherThanAcrossTheCheckpoint) {
    // Two gated layers with different head counts (16x256 -> o_proj 4096, 24x256 -> o_proj
    // 6144): pairing a q_proj against another layer's o_proj finds only one. Written after a
    // mutation run: a gated+dense pairing let "any o_proj" pass both the right and wrong rule.
    std::vector<RawTensor> ts = gated_layer("model.layers.3");
    ts.push_back(tensor("model.layers.7.self_attn.q_proj.weight", {12288, 2048}));
    ts.push_back(tensor("model.layers.7.self_attn.o_proj.weight", {2048, 6144}));

    const auto found = find_fused_gate_q_projections(ts);
    ASSERT_EQ(found.size(), 2u) << "each q_proj must be compared against its OWN layer's o_proj";
    EXPECT_EQ(found[0]->name, "model.layers.3.self_attn.q_proj.weight");
    EXPECT_EQ(found[1]->name, "model.layers.7.self_attn.q_proj.weight");
}

TEST(FusedGateQProj, FindsThemUnderTheNestedLanguageModelPrefix) {
    // The staged NVFP4 hybrids name them model.language_model.layers.N.*
    std::vector<RawTensor> ts = gated_layer("model.language_model.layers.31");
    const auto found = find_fused_gate_q_projections(ts);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0]->name, "model.language_model.layers.31.self_attn.q_proj.weight");
}

// The MTP draft head. Its loader takes `mtp.*.weight` by name and never looks
// for the scale companions, so quantizing it yields a head that loads, drafts,
// and has every draft rejected. Measured: 81% acceptance to 0 of 24.
TEST(ShouldQuantize, LeavesTheMtpDraftHeadAlone) {
    EXPECT_FALSE(quantizes(tensor("mtp.fc.weight", {5120, 10240})));
    EXPECT_FALSE(quantizes(tensor("mtp.layers.0.mlp.down_proj.weight", {5120, 17408})));
    EXPECT_FALSE(quantizes(tensor("mtp.layers.0.self_attn.q_proj.weight", {12288, 5120})));

    // Anchored at the start, so a main-model tensor whose name merely contains
    // the letters is unaffected. Nothing should widen this by accident.
    EXPECT_TRUE(quantizes(tensor("model.layers.0.mtp_like.weight", {5120, 5120})));
}

TEST(FusedGateQProj, DoesNotGuessWhenTheLayerHasNoOProj) {
    // Without the o_proj there is nothing to compare against, and a bare
    // "shape[0] is even" heuristic would flag every ordinary projection.
    std::vector<RawTensor> ts = {tensor("model.layers.3.self_attn.q_proj.weight", {8192, 2048})};
    EXPECT_TRUE(find_fused_gate_q_projections(ts).empty()) << "no reference — must not guess";
}

// Q-8 (#3409): a sharded checkpoint can put a layer's q_proj and o_proj in different files;
// a per-shard call never sees the pair and --keep-attn-gate quantized the gate silently.
TEST(FusedGateQProj, PairsQProjAndOProjAcrossShards) {
    const std::vector<RawTensor> shard1 = {tensor("model.layers.3.self_attn.q_proj.weight", {8192, 2048})};
    const std::vector<RawTensor> shard2 = {tensor("model.layers.3.self_attn.o_proj.weight", {2048, 4096})};
    const auto found = find_fused_gate_q_projections(
        std::vector<const std::vector<RawTensor>*>{&shard1, &shard2});
    ASSERT_EQ(found.size(), 1u) << "q_proj in shard 1, o_proj in shard 2: still one gated layer";
    EXPECT_EQ(found[0], &shard1[0]);
}

// Q-11 (#3409): the source index decides the shard set. A Mistral repo ships
// consolidated.safetensors next to model-0000N-of-0000M; globbing read both.
namespace fs = std::filesystem;

fs::path shard_dir(const char* stem) {
    const fs::path p = fs::temp_directory_path() /
                       (std::string("imp_qshard_") + stem + "_" + std::to_string(getpid()));
    fs::remove_all(p);
    fs::create_directories(p);
    for (const char* f :
         {"consolidated.safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"})
        std::ofstream(p / f) << "x";
    return p;
}

void write_index(const fs::path& dir, const std::string& weight_map) {
    std::ofstream(dir / "model.safetensors.index.json")
        << R"({"metadata":{},"weight_map":)" << weight_map << "}";
}

TEST(SourceShardFiles, TakesExactlyTheIndexedFilesAndIgnoresAStrayShard) {
    const fs::path dir = shard_dir("indexed");
    write_index(
        dir,
        R"({"a.weight":"model-00002-of-00002.safetensors","b.weight":"model-00001-of-00002.safetensors",)"
        R"("c.weight":"model-00001-of-00002.safetensors"})");
    const auto got = source_shard_files(dir);
    ASSERT_TRUE(got.has_value()) << got.error();
    ASSERT_EQ(got->size(), 2u) << "consolidated.safetensors is not in the index";
    EXPECT_EQ((*got)[0], dir / "model-00001-of-00002.safetensors");
    EXPECT_EQ((*got)[1], dir / "model-00002-of-00002.safetensors");
    fs::remove_all(dir);
}

TEST(SourceShardFiles, GlobsWithoutAnIndexAndRefusesABadOne) {
    const fs::path dir = shard_dir("glob");
    auto got = source_shard_files(dir);
    ASSERT_TRUE(got.has_value()) << got.error();
    EXPECT_EQ(got->size(), 3u) << "no index: every *.safetensors, as before";

    write_index(dir, R"({"a.weight":"model-00003-of-00003.safetensors"})");
    EXPECT_FALSE(source_shard_files(dir).has_value()) << "an index naming a missing shard";
    write_index(dir, R"({"a.weight":"../model-00001-of-00002.safetensors"})");
    EXPECT_FALSE(source_shard_files(dir).has_value()) << "a shard name escaping the directory";
    write_index(dir, R"([1,2])");
    EXPECT_FALSE(source_shard_files(dir).has_value()) << "a weight_map that is not an object";
    fs::remove_all(dir);
}

// The --dry-run size forecast is this arithmetic, and the writing path asserts
// its real buffers against it. Pinning the three components separately means a
// layout change breaks the test that explains the layout, not just a total.
TEST(Nvfp4OutputBytes, CountsPackedNibblesMicroScalesAndTensorScale) {
    // A real Qwen3.8 projection: [17408, 5120].
    const int64_t N = 17408, K = 5120;
    const size_t packed = size_t(N) * K / 2;   // two 4-bit values per byte
    const size_t micro = size_t(N) * K / 16;   // one FP8 scale per 16 values
    EXPECT_EQ(nvfp4_output_bytes(N, K), packed + micro + sizeof(float));

    // The point of quantizing: 2 bytes per value become 0.5 + 0.0625.
    const double ratio = double(size_t(N) * K * 2) / double(nvfp4_output_bytes(N, K));
    EXPECT_NEAR(ratio, 32.0 / 9.0, 0.01) << "BF16 against packed+micro is 2 / (0.5 + 0.0625)";
}

// An FP8 source pairs each E4M3 weight with a block-scale grid consumed regardless of the
// weight; "leave alone" cannot mean "copy raw bytes" since E4M3 without its scales is still
// valid E4M3 meaning something else. Every refusal here must be a widen.
TEST(GdnProjection, NamesTheQwen36RecipeSetAndNothingElse) {
    // The five modules Qwen3.6-35B-A3B-NVFP4 lists in `ignore` per GDN layer, plus the
    // Qwen3-Next spellings; norm / conv1d / A_log / dt_bias and attention layers stay out.
    for (const char* leaf :
         {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "in_proj_qkvz", "in_proj_ba", "out_proj"})
        EXPECT_TRUE(
            is_gdn_projection("model.language_model.layers.3.linear_attn." + std::string(leaf) + ".weight"))
            << leaf;
    EXPECT_FALSE(is_gdn_projection("model.language_model.layers.3.linear_attn.norm.weight"));
    EXPECT_FALSE(is_gdn_projection("model.language_model.layers.3.linear_attn.conv1d.weight"));
    EXPECT_FALSE(is_gdn_projection("model.language_model.layers.3.linear_attn.A_log"));
    EXPECT_FALSE(is_gdn_projection("model.language_model.layers.3.linear_attn.dt_bias"));
    EXPECT_FALSE(is_gdn_projection("model.language_model.layers.3.linear_attn.out_proj.bias"));
    EXPECT_FALSE(is_gdn_projection("model.layers.3.self_attn.o_proj.weight"));
    EXPECT_FALSE(is_gdn_projection("model.layers.3.mlp.experts.0.up_proj.weight"));
    EXPECT_TRUE(
        quantizes(tensor("model.language_model.layers.3.linear_attn.in_proj_qkv.weight", {10240, 5120})))
        << "without --keep-gdn-proj the policy itself still quantizes a GDN projection";
}

TEST(GdnProjection, RolesFollowTheRuntimeFlagVocabulary) {
    const std::string p = "model.language_model.layers.3.linear_attn.";
    EXPECT_EQ(gdn_projection_role(p + "in_proj_qkv.weight"), "in");
    EXPECT_EQ(gdn_projection_role(p + "in_proj_qkvz.weight"), "in");
    EXPECT_EQ(gdn_projection_role(p + "in_proj_a.weight"), "in");
    EXPECT_EQ(gdn_projection_role(p + "in_proj_b.weight"), "in");
    EXPECT_EQ(gdn_projection_role(p + "in_proj_z.weight"), "gate");
    EXPECT_EQ(gdn_projection_role(p + "out_proj.weight"), "out");
    EXPECT_EQ(gdn_projection_role(p + "norm.weight"), "");
    EXPECT_EQ(gdn_projection_role("model.layers.3.self_attn.o_proj.weight"), "");
    // Mamba-2 mixer (Nemotron-H): in/out projections; its attention and expert leaves are not.
    EXPECT_EQ(gdn_projection_role("backbone.layers.0.mixer.in_proj.weight"), "in");
    EXPECT_EQ(gdn_projection_role("backbone.layers.0.mixer.out_proj.weight"), "out");
    EXPECT_EQ(gdn_projection_role("backbone.layers.5.mixer.o_proj.weight"), "");
    EXPECT_EQ(gdn_projection_role("backbone.layers.1.mixer.experts.0.up_proj.weight"), "");
    EXPECT_EQ(gdn_projection_role("backbone.layers.0.mixer.in_proj.bias"), "");

    EXPECT_TRUE(keep_gdn_projection(p + "out_proj.weight", "all"));
    EXPECT_TRUE(keep_gdn_projection(p + "in_proj_qkv.weight", "in"));
    EXPECT_TRUE(keep_gdn_projection(p + "in_proj_a.weight", "in"));
    EXPECT_FALSE(keep_gdn_projection(p + "in_proj_z.weight", "in"));
    EXPECT_FALSE(keep_gdn_projection(p + "out_proj.weight", "in"));
    EXPECT_TRUE(keep_gdn_projection(p + "in_proj_z.weight", "in,gate"));
    EXPECT_FALSE(keep_gdn_projection(p + "in_proj_qkv.weight", ""));
    EXPECT_FALSE(keep_gdn_projection("model.layers.3.self_attn.o_proj.weight", "all"));

    EXPECT_TRUE(valid_keep_gdn_proj_selection("all"));
    EXPECT_TRUE(valid_keep_gdn_proj_selection("in,gate,out"));
    EXPECT_TRUE(valid_keep_gdn_proj_selection(""));
    EXPECT_FALSE(valid_keep_gdn_proj_selection("in,z"));
    EXPECT_FALSE(valid_keep_gdn_proj_selection("in,"));
}

TEST(Fp8SourceAction, RefusedWeightsAreWidenedRatherThanCopiedRaw) {
    std::string why;
    const RawTensor lm_head = tensor("lm_head.weight", {248320, 5120}, "F8_E4M3");
    EXPECT_EQ(fp8_source_action(lm_head, false, false, why), Fp8SourceAction::WidenToFullPrecision);
    EXPECT_NE(why.find("lm_head"), std::string::npos) << "the byte report prints this reason";

    // The #1159 roles, in the dtype the family that needs them ships in:
    // DeepSeek-V3 stores its MLA latent projections as block-scaled E4M3.
    EXPECT_EQ(fp8_source_action(tensor("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", {576, 2048},
                                       "F8_E4M3"),
                                false, false, why),
              Fp8SourceAction::WidenToFullPrecision);
    EXPECT_EQ(fp8_source_action(tensor("model.layers.0.mlp.gate.weight", {64, 2048}, "F8_E4M3"), false, false,
                                why),
              Fp8SourceAction::WidenToFullPrecision);
}

// The caller knows this and the policy cannot: a q_proj carrying a fused output
// gate needs its layer's o_proj to be recognised.
TEST(Fp8SourceAction, TakesTheGatedFlagFromTheCaller) {
    std::string why;
    const RawTensor q = tensor("model.layers.0.self_attn.q_proj.weight", {8192, 2048}, "F8_E4M3");
    EXPECT_EQ(fp8_source_action(q, false, false, why), Fp8SourceAction::Quantize);
    EXPECT_EQ(fp8_source_action(q, true, false, why), Fp8SourceAction::WidenToFullPrecision);
    EXPECT_NE(why.find("gate"), std::string::npos);
}

// The dtype gate in should_quantize refuses every FP8 tensor as "already
// quantized". Asking it directly, rather than about the widened form, would
// widen the entire checkpoint and quantize nothing.
TEST(Fp8SourceAction, AsksAboutTheWidenedFormNotTheStoredDtype) {
    std::string why;
    const RawTensor proj = tensor("model.layers.0.mlp.down_proj.weight", {5120, 17408}, "F8_E4M3");
    EXPECT_EQ(fp8_source_action(proj, false, false, why), Fp8SourceAction::Quantize);
    EXPECT_FALSE(quantizes(proj)) << "the stored dtype alone says no, which is why this call exists";
}

// `--lm-head` has to reach the FP8 path too, or the flag silently does nothing
// on an FP8 source while working on a BF16 one.
TEST(Fp8SourceAction, HonoursTheLmHeadFlag) {
    std::string why;
    const RawTensor lm_head = tensor("lm_head.weight", {248320, 5120}, "F8_E4M3");
    EXPECT_EQ(fp8_source_action(lm_head, false, true, why), Fp8SourceAction::Quantize);
}

TEST(Nvfp4OutputBytes, RefusesToInventBytesForAnEmptyMatrix) {
    // Guards the forecast against a degenerate shape adding a phantom 4 bytes
    // per tensor, which on a 1000-tensor checkpoint is a visible drift.
    EXPECT_EQ(nvfp4_output_bytes(0, 5120), 0u);
    EXPECT_EQ(nvfp4_output_bytes(17408, 0), 0u);
    EXPECT_EQ(nvfp4_output_bytes(-1, 5120), 0u);
}

}  // namespace
}  // namespace imp::quantize
