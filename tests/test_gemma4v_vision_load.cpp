// Gemma-4 vision tower from SafeTensors (gemma4v_vision_load.h) without the checkpoint: config.json
// vision_config and processor_config.json parse, refusals, and the tensor map incl. the patch
// projection re-layout. Oracle: the Gemma-4-26B-A4B-it-NVFP4 config and processor files.

#include "vision/gemma4v_vision_load.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace imp {
namespace {

JValue parse(std::string_view text) {
    JsonParser p(text);
    JValue v = p.parse();
    EXPECT_TRUE(p.ok());
    return v;
}

// config.json of Gemma-4-26B-A4B-it-NVFP4: the root keys this loader reads + vision_config verbatim.
constexpr std::string_view k26bConfig = R"({
  "boi_token_id": 255999, "eoi_token_id": 258882, "image_token_id": 258880,
  "vision_soft_tokens_per_image": 280,
  "vision_config": {
    "_name_or_path": "", "architectures": null, "attention_bias": false, "attention_dropout": 0.0,
    "chunk_size_feed_forward": 0, "default_output_length": 280, "dtype": "bfloat16", "global_head_dim": 72,
    "head_dim": 72, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1152,
    "id2label": {"0": "LABEL_0", "1": "LABEL_1"}, "initializer_range": 0.02, "intermediate_size": 4304,
    "is_encoder_decoder": false, "label2id": {"LABEL_0": 0, "LABEL_1": 1}, "max_position_embeddings": 131072,
    "model_type": "gemma4_vision", "num_attention_heads": 16, "num_hidden_layers": 27, "num_key_value_heads": 16,
    "output_attentions": false, "output_hidden_states": false, "patch_size": 16, "pooling_kernel_size": 3,
    "position_embedding_size": 10240, "problem_type": null, "return_dict": true, "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}, "standardize": true,
    "use_clipped_linears": false
  }
})";

// processor_config.json image_processor of the same checkpoint.
constexpr std::string_view k26bImageProcessor = R"({
  "do_convert_rgb": true, "do_normalize": false, "do_rescale": true, "do_resize": true,
  "image_mean": [0.0, 0.0, 0.0], "image_processor_type": "Gemma4ImageProcessor", "image_seq_length": 280,
  "image_std": [1.0, 1.0, 1.0], "max_soft_tokens": 280, "patch_size": 16, "pooling_kernel_size": 3,
  "resample": 3, "rescale_factor": 0.00392156862745098
})";

std::string with_vision_key(std::string_view key, std::string_view value) {
    std::string s(k26bConfig);
    const std::string from = "\"" + std::string(key) + "\": ";
    const size_t at = s.find(from, s.find("\"vision_config\""));
    const size_t end = s.find_first_of(",\n}", at + from.size());
    s.replace(at + from.size(), end - at - from.size(), value);
    return s;
}

TEST(Gemma4vVisionConfig, Parses26bAndLeavesOnlyIrrelevantKeysUnread) {
    const JValue root = parse(k26bConfig);
    (void)jobj_find(*jobj_find(root, "vision_config"), "model_type");  // multimodal_wrapper reads it
    const auto c = parse_gemma4v_vision_config(root);
    ASSERT_TRUE(c) << c.error();
    EXPECT_TRUE(c->is_gemma4v);
    EXPECT_EQ(c->num_layers, 27);
    EXPECT_EQ(c->hidden_size, 1152);
    EXPECT_EQ(c->num_heads, 16);
    EXPECT_EQ(c->head_dim, 72);
    EXPECT_EQ(c->intermediate_size, 4304);
    EXPECT_EQ(c->patch_size, 16);
    EXPECT_EQ(c->n_merge, 3);
    EXPECT_EQ(c->pos_embed_grid, 10240);
    EXPECT_FLOAT_EQ(c->rope_theta, 100.0f);
    EXPECT_TRUE(c->gemma4v_standardize);
    EXPECT_EQ(c->image_token_id, 258880);
    EXPECT_EQ(c->boi_token_id, 255999);
    EXPECT_EQ(c->eoi_token_id, 258882);
    EXPECT_EQ(c->num_image_tokens, 280);  // provisional: vision_soft_tokens_per_image
    EXPECT_EQ(c->image_size, 0);
    const auto lines = unread_key_lines("config.json", "root", root);
    std::string vision_line;
    for (const auto& l : lines)
        if (l.contains("[vision_config]"))
            vision_line = l;
    EXPECT_EQ(
        vision_line,
        "config.json [vision_config]: 16 keys not read: _name_or_path, architectures, attention_dropout, "
        "chunk_size_feed_forward, default_output_length, dtype, global_head_dim, id2label, "
        "initializer_range, is_encoder_decoder, label2id, max_position_embeddings, output_attentions, "
        "output_hidden_states, problem_type, return_dict");
}

// gemma-4-E4B-it vision_config differs in width and depth, standardize and use_clipped_linears.
TEST(Gemma4vVisionConfig, ParsesTheClippedE4bTower) {
    std::string e4b = with_vision_key("use_clipped_linears", "true");
    for (const auto& [k, v] : {std::pair<const char*, const char*>{"hidden_size", "768"},
                               {"intermediate_size", "3072"},
                               {"num_attention_heads", "12"},
                               {"num_key_value_heads", "12"},
                               {"head_dim", "64"},
                               {"num_hidden_layers", "16"},
                               {"standardize", "false"}}) {
        const std::string from = std::string("\"") + k + "\": ";
        const size_t at = e4b.find(from, e4b.find("\"vision_config\""));
        const size_t end = e4b.find_first_of(",\n}", at + from.size());
        e4b.replace(at + from.size(), end - at - from.size(), v);
    }
    const auto c = parse_gemma4v_vision_config(parse(e4b));
    ASSERT_TRUE(c) << c.error();
    EXPECT_TRUE(c->gemma4v_clipped);
    EXPECT_FALSE(c->gemma4v_standardize);
    EXPECT_EQ(c->hidden_size, 768);
    EXPECT_EQ(c->num_layers, 16);
    const auto c26 = parse_gemma4v_vision_config(parse(k26bConfig));
    ASSERT_TRUE(c26);
    EXPECT_FALSE(c26->gemma4v_clipped);
}

TEST(Gemma4vVisionConfig, RefusesWhatTheEncoderDoesNotImplement) {
    const std::pair<std::string_view, std::string_view> cases[] = {
        {"attention_bias", "true"},         //
        {"num_key_value_heads", "8"},       // GQA
        {"head_dim", "64"},                 // heads * head_dim != hidden
        {"hidden_activation", "\"gelu\""},  //
        {"rms_norm_eps", "1e-05"},          //
        {"num_hidden_layers", "0"},         //
    };
    for (const auto& [key, value] : cases) {
        const JValue root = parse(with_vision_key(key, value));
        const auto c = parse_gemma4v_vision_config(root);
        EXPECT_FALSE(c) << key << "=" << value;
    }
    EXPECT_FALSE(parse_gemma4v_vision_config(parse(R"({"vision_config": 1})")));
}

TEST(Gemma4vProcessorConfig, SquareGeometryAndPixelAffine) {
    auto c = parse_gemma4v_vision_config(parse(k26bConfig));
    ASSERT_TRUE(c);
    const JValue ip = parse(k26bImageProcessor);
    ASSERT_TRUE(apply_gemma4v_processor_config(&ip, *c));
    // HF get_aspect_ratio_preserving_size(768, 768, 16, 2520, 3) = 768 x 768: 48 x 48 patches, 16 x 16
    // tokens.
    EXPECT_EQ(c->image_size, 768);
    EXPECT_EQ(c->num_patches, 48 * 48);
    EXPECT_EQ(c->num_image_tokens, 256);
    // Every other picture keeps its aspect ratio: workspace for the 280-token budget, 2520 patches.
    EXPECT_EQ(c->gemma4v_max_soft, 280);
    EXPECT_EQ(c->max_patches(), 2520);
    EXPECT_EQ(c->max_image_tokens(), 280);
    EXPECT_EQ(c->max_pixels(), 2520 * 16 * 16);
    // px / 255, no normalize, then 2 * (v - 0.5): (px / 255 - 0.5) / 0.5.
    for (int ch = 0; ch < 3; ++ch) {
        EXPECT_NEAR(c->image_mean[ch], 0.5f, 1e-6f);
        EXPECT_NEAR(c->image_std[ch], 0.5f, 1e-6f);
    }
    EXPECT_TRUE(unread_key_lines("p.json", "image_processor", ip).empty());  // every key read: no line

    // 70 soft tokens: floor(sqrt(70)) = 8 cells a side -> 384 px, 64 tokens.
    auto c70 = parse_gemma4v_vision_config(parse(k26bConfig));
    const JValue ip70 = parse(R"({"max_soft_tokens": 70, "image_seq_length": 70})");
    ASSERT_TRUE(apply_gemma4v_processor_config(&ip70, *c70));
    EXPECT_EQ(c70->image_size, 384);
    EXPECT_EQ(c70->num_image_tokens, 64);

    // do_normalize with mean 0.5 / std 0.5 folds into mean 0.75, std 0.25 on px / 255.
    auto cn = parse_gemma4v_vision_config(parse(k26bConfig));
    const JValue ipn = parse(
        R"({"do_normalize": true, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]})");
    ASSERT_TRUE(apply_gemma4v_processor_config(&ipn, *cn));
    EXPECT_NEAR(cn->image_mean[0], 0.75f, 1e-6f);
    EXPECT_NEAR(cn->image_std[0], 0.25f, 1e-6f);

    // No processor_config.json: vision_soft_tokens_per_image (280) gives the same square.
    auto cf = parse_gemma4v_vision_config(parse(k26bConfig));
    ASSERT_TRUE(apply_gemma4v_processor_config(nullptr, *cf));
    EXPECT_EQ(cf->image_size, 768);
    EXPECT_EQ(cf->num_image_tokens, 256);
}

// The last case: a thin picture of 3414 cells needs 10242 patch positions, the table holds 10240.
TEST(Gemma4vProcessorConfig, RefusesAContradiction) {
    for (const char* bad : {R"({"patch_size": 14})", R"({"pooling_kernel_size": 2})",
                            R"({"max_soft_tokens": 280, "image_seq_length": 256})", R"({"do_resize": false})",
                            R"({"image_processor_type": "SiglipImageProcessor"})",
                            R"({"max_soft_tokens": 3414, "image_seq_length": 3414})"}) {  // 10242-patch side
        auto c = parse_gemma4v_vision_config(parse(k26bConfig));
        const JValue ip = parse(bad);
        EXPECT_FALSE(apply_gemma4v_processor_config(&ip, *c)) << bad;
    }
}

// Tiny tower: hidden 8, 2 heads of 4, ff 12, 2 layers, patch 2, 16 positions, LM width 5.
struct TinyCheckpoint {
    std::vector<std::vector<float>> data;
    std::unordered_map<std::string, Tensor> map;

    void add(const std::string& name, std::vector<int64_t> shape) {
        int64_t n = 1;
        for (int64_t d : shape)
            n *= d;
        auto& buf = data.emplace_back(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            buf[static_cast<size_t>(i)] = static_cast<float>(i);
        Tensor t;
        t.data = buf.data();
        t.qtype = QType::F32;
        t.ndim = static_cast<int>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i)
            t.shape[i] = shape[i];
        t.compute_strides();
        map[name] = t;
    }
};

VisionConfig tiny_config() {
    VisionConfig c;
    c.is_gemma4v = true;
    c.gemma4v_standardize = true;
    c.hidden_size = 8;
    c.num_heads = 2;
    c.head_dim = 4;
    c.intermediate_size = 12;
    c.num_layers = 2;
    c.patch_size = 2;
    c.n_merge = 3;
    c.pos_embed_grid = 16;
    return c;
}

TinyCheckpoint tiny_checkpoint() {
    TinyCheckpoint ck;
    const std::string t = "model.vision_tower.";
    ck.add(t + "patch_embedder.input_proj.weight", {8, 12});
    ck.add(t + "patch_embedder.position_embedding_table", {2, 16, 8});
    ck.add(t + "std_bias", {8});
    ck.add(t + "std_scale", {8});
    ck.add("model.embed_vision.embedding_projection.weight", {5, 8});
    for (int i = 0; i < 2; ++i) {
        const std::string p = t + "encoder.layers." + std::to_string(i) + ".";
        for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                              "post_feedforward_layernorm"})
            ck.add(p + n + ".weight", {8});
        for (const char* n : {"q", "k", "v", "o"})
            ck.add(p + "self_attn." + n + "_proj.linear.weight", {8, 8});
        ck.add(p + "self_attn.q_norm.weight", {4});
        ck.add(p + "self_attn.k_norm.weight", {4});
        ck.add(p + "mlp.gate_proj.linear.weight", {12, 8});
        ck.add(p + "mlp.up_proj.linear.weight", {12, 8});
        ck.add(p + "mlp.down_proj.linear.weight", {8, 12});
    }
    return ck;
}

TEST(Gemma4vVisionLoad, MapsEverySlotAndRelaysThePatchProjection) {
    TinyCheckpoint ck = tiny_checkpoint();
    ck.add("model.vision_tower.encoder.layers.0.self_attn.extra.weight", {8});  // no slot takes it
    VisionModel tower;
    tower.config = tiny_config();
    const auto st = load_gemma4v_vision_tensors(ck.map, tower);
    ASSERT_TRUE(st) << st.error();
    EXPECT_EQ(st->assigned, 5 + (2 * 13));
    EXPECT_EQ(st->unknown, 1);
    EXPECT_EQ(tower.lm_d_model, 5);
    ASSERT_EQ(tower.layers.size(), 2u);
    EXPECT_EQ(tower.layers[1].ffn_down_w.shape[1], 12);
    EXPECT_EQ(tower.position_embd.shape[1], 16);
    // HF column (row * 2 + col) * 3 + ch -> encoder column ch * 4 + (row * 2 + col); value = flat HF index.
    const auto* w = static_cast<const float*>(tower.patch_embd_w.data);
    for (int o = 0; o < 8; ++o)
        for (int ch = 0; ch < 3; ++ch)
            for (int k = 0; k < 4; ++k)
                ASSERT_EQ(w[(o * 12) + (ch * 4) + k], static_cast<float>((o * 12) + (k * 3) + ch));
    int64_t numel = 0;
    gemma4v_visit_vision_tensors(tower, [&](Tensor& t, const std::string&) { numel += t.numel(); });
    EXPECT_EQ(gemma4v_vision_tower_device_bytes(tower), static_cast<size_t>(numel) * 2);
}

TEST(Gemma4vVisionLoad, RefusesAMissingSlotOrAWrongShape) {
    {
        TinyCheckpoint ck = tiny_checkpoint();
        ck.map.erase("model.vision_tower.encoder.layers.1.self_attn.k_norm.weight");
        VisionModel tower;
        tower.config = tiny_config();
        const auto st = load_gemma4v_vision_tensors(ck.map, tower);
        ASSERT_FALSE(st);
        EXPECT_NE(st.error().find("layers.1.self_attn.k_norm"), std::string::npos) << st.error();
    }
    {
        TinyCheckpoint ck = tiny_checkpoint();
        ck.add("model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight", {8, 12});  // transposed
        VisionModel tower;
        tower.config = tiny_config();
        EXPECT_FALSE(load_gemma4v_vision_tensors(ck.map, tower));
    }
    {
        // standardize false: std_bias / std_scale are not slots, so they count as unknown.
        TinyCheckpoint ck = tiny_checkpoint();
        VisionModel tower;
        tower.config = tiny_config();
        tower.config.gemma4v_standardize = false;
        const auto st = load_gemma4v_vision_tensors(ck.map, tower);
        ASSERT_TRUE(st);
        EXPECT_EQ(st->unknown, 2);
    }
}

// use_clipped_linears: 4 scalar bounds ([] in the checkpoint) per linear, 7 linears a layer.
void add_clip_bounds(TinyCheckpoint& ck) {
    for (int i = 0; i < 2; ++i) {
        const std::string p = "model.vision_tower.encoder.layers." + std::to_string(i) + ".";
        int l = 0;
        for (const char* lin : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
            const float base = static_cast<float>((i * 10) + l++);
            for (const auto& [b, v] : {std::pair<const char*, float>{".input_min", -base - 1.0f},
                                       {".input_max", base + 1.0f},
                                       {".output_min", -base - 2.0f},
                                       {".output_max", base + 2.0f}}) {
                ck.add(p + lin + b, {});
                ck.data.back()[0] = v;
            }
        }
    }
}

TEST(Gemma4vVisionLoad, ClippedTowerReadsEveryBound) {
    TinyCheckpoint ck = tiny_checkpoint();
    add_clip_bounds(ck);
    VisionModel tower;
    tower.config = tiny_config();
    tower.config.gemma4v_clipped = true;
    const auto st = load_gemma4v_vision_tensors(ck.map, tower);
    ASSERT_TRUE(st) << st.error();
    EXPECT_EQ(st->unknown, 0);  // the 56 bounds are taken, not left over
    const ClipBounds& q0 = tower.layers[0].clip[kG4vQ];
    EXPECT_FLOAT_EQ(q0.in_min, -1.0f);
    EXPECT_FLOAT_EQ(q0.out_max, 2.0f);
    const ClipBounds& down1 = tower.layers[1].clip[kG4vDown];
    EXPECT_FLOAT_EQ(down1.in_max, 17.0f);
    EXPECT_FLOAT_EQ(down1.out_min, -18.0f);

    // The same checkpoint on an unclipped config: the bounds are nobody's slot.
    VisionModel plain;
    plain.config = tiny_config();
    const auto sp = load_gemma4v_vision_tensors(ck.map, plain);
    ASSERT_TRUE(sp);
    EXPECT_EQ(sp->unknown, 2 * 7 * 4);
    EXPECT_TRUE(std::isinf(plain.layers[0].clip[kG4vQ].in_max));
}

TEST(Gemma4vVisionLoad, ClippedTowerRefusesAMissingOrInvertedBound) {
    {
        TinyCheckpoint ck = tiny_checkpoint();
        add_clip_bounds(ck);
        ck.map.erase("model.vision_tower.encoder.layers.1.mlp.up_proj.output_max");
        VisionModel tower;
        tower.config = tiny_config();
        tower.config.gemma4v_clipped = true;
        const auto st = load_gemma4v_vision_tensors(ck.map, tower);
        ASSERT_FALSE(st);
        EXPECT_NE(st.error().find("layers.1.mlp.up_proj.output_max"), std::string::npos) << st.error();
    }
    {
        TinyCheckpoint ck = tiny_checkpoint();
        add_clip_bounds(ck);
        *static_cast<float*>(
            ck.map.at("model.vision_tower.encoder.layers.0.self_attn.o_proj.input_min").data) = 100.0f;
        VisionModel tower;
        tower.config = tiny_config();
        tower.config.gemma4v_clipped = true;
        EXPECT_FALSE(load_gemma4v_vision_tensors(ck.map, tower));
    }
}

}  // namespace
}  // namespace imp
