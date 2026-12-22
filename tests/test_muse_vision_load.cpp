// Muse Glimmer 1.5 vision without a GPU or the checkpoint: config parse, tensor load, patch grid, picture
// preprocessing against Pillow (tests/fixtures/muse_vision), prompt expansion through the model's template.
// Expected grids and weights: tools/analysis/muse_vision_reference.py, which equals transformers'
// MuseGlimmerVisionModel to relL2 1.4e-4 on the fixture.

#include "model/chat_template.h"
#include "model/image_placeholders.h"
#include "muse_fixture.h"
#include "refs/chat_template_goldens.h"
#include "vision/image_decode.h"
#include "vision/image_processor.h"
#include "vision/muse_vision.h"
#include "vision/qwen3vl_pipeline.h"
#include "vision/qwen3vl_vision_load.h"
#include "vision/vision_family.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <numeric>
#include <string>

namespace imp {
namespace {

const std::string kConfig = R"({
  "out_hidden_size": 256, "projector_hidden_act": "gelu", "projector_hidden_size": 32,
  "text_config": {"hidden_size": 48, "rms_norm_eps": 1e-05},
  "vision_config": {"hidden_act": "gelu", "hidden_size": 64, "intermediate_size": 128, "layer_norm_eps": 1e-05,
    "layer_types": ["window_attention", "full_attention"], "max_position_embeddings": 1024, "merge_size": 2,
    "model_type": "muse_glimmer_vision", "num_attention_heads": 2, "num_hidden_layers": 2, "patch_size": 14,
    "patch_temporal": 2, "pos_emb_height": 32, "pos_emb_width": 32, "rope_parameters": {"rope_theta": 10000.0},
    "use_ij_pos_encoding": true}})";

std::expected<VisionConfig, std::string> parse(std::string text, const std::string& from = "",
                                               const std::string& to = "") {
    if (!from.empty()) {
        const size_t at = text.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        text.replace(at, from.size(), to);
    }
    JsonParser p(text);
    const JValue root = p.parse();
    EXPECT_TRUE(p.ok());
    return parse_muse_vision_config(root);
}

TEST(MuseVisionConfig, ReadsTowerAndProjector) {
    const auto c = parse(kConfig);
    ASSERT_TRUE(c) << c.error();
    EXPECT_TRUE(c->is_muse);
    EXPECT_EQ(c->head_dim, 32);
    EXPECT_EQ(c->adapter_hidden_size, 32);
    EXPECT_EQ(c->out_hidden_size, 48);
    EXPECT_EQ(c->pos_embed_grid, 32);
    EXPECT_FLOAT_EQ(c->layer_norm_eps, 1e-5f);
    EXPECT_EQ(c->window_layers, (std::vector<uint8_t>{1, 0}));
}

TEST(MuseVisionConfig, RefusesWhatTheEncoderDoesNotDo) {
    EXPECT_FALSE(parse(kConfig, "\"use_ij_pos_encoding\": true", "\"use_ij_pos_encoding\": false"));
    EXPECT_FALSE(parse(kConfig, "\"full_attention\"]", "\"sparse_attention\"]"));
    EXPECT_FALSE(parse(kConfig, "\"window_attention\", ", ""));
    EXPECT_FALSE(parse(kConfig, "\"hidden_act\": \"gelu\"", "\"hidden_act\": \"silu\""));
    EXPECT_FALSE(parse(kConfig, "\"patch_temporal\": 2", "\"patch_temporal\": 1"));
    EXPECT_FALSE(parse(kConfig, "\"pos_emb_width\": 32", "\"pos_emb_width\": 16"));
}

// A two-layer tower in host memory under the checkpoint's names.
struct FakeTower {
    std::unordered_map<std::string, Tensor> map;
    std::deque<std::vector<uint8_t>> bytes;

    void add(const std::string& name, QType q, int64_t d0, int64_t d1 = 0) {
        const int64_t shape[2] = {d0, d1};
        const size_t n = static_cast<size_t>(d0) * std::max<int64_t>(d1, 1) * qtype_elem_bytes(q);
        bytes.emplace_back(n, uint8_t{120});
        map[name] = Tensor(bytes.back().data(), q, d1 > 0 ? 2 : 1, shape, false);
    }
    FakeTower() {
        const std::string t = "model.vision_tower.";
        add(t + "patch_embedder.patch_embedding.weight", QType::BF16, 64, 1176);
        add(t + "patch_embedder.position_embedding_table.weight", QType::BF16, 1024, 64);
        for (const char* n : {"ln_pre", "ln_post"})
            for (const char* s : {".weight", ".bias"})
                add(t + n + s, QType::BF16, 64);
        for (int l = 0; l < 2; ++l) {
            const std::string p = t + "layers." + std::to_string(l) + ".";
            for (const char* n : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"})
                add(p + n, QType::BF16, 64);
            for (const char* n : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2"}) {
                const int64_t k = std::string_view(n) == "mlp.fc2" ? 128 : 64;
                add(p + n + ".weight", QType::FP8_E4M3, 64, k);
                add(p + n + ".weight_scale_inv", QType::INT8, 64, k / 32);
                add(p + n + ".bias", QType::BF16, 64);
            }
            add(p + "mlp.fc1.weight", QType::INT8, 128, 32);
            add(p + "mlp.fc1.weight_scale", QType::FP8_E4M3, 128, 4);
            add(p + "mlp.fc1.weight_scale_2", QType::F32, 1);
            const float g = 0.25f;
            std::memcpy(map[p + "mlp.fc1.weight_scale_2"].data, &g, 4);
            add(p + "mlp.fc1.bias", QType::BF16, 128);
        }
        add("model.vision_adapter.fc1.weight", QType::BF16, 32, 256);
        add("model.vision_adapter.fc2.weight", QType::BF16, 32, 32);
        add("model.vision_projection.weight", QType::BF16, 48, 32);
        add("model.language_model.norm.weight", QType::BF16, 48);
    }
    std::expected<int, std::string> load(VisionModel& m) const {
        m.config = *parse(kConfig);
        return load_muse_vision_tensors(map, m);
    }
};

TEST(MuseVisionLoad, KeepsQuantizedBytesAndScales) {
    FakeTower f;
    auto& grid = f.map["model.vision_tower.layers.1.mlp.fc2.weight_scale_inv"];
    static_cast<uint8_t*>(grid.data)[77] = 131;
    VisionModel m;
    const auto used = f.load(m);
    ASSERT_TRUE(used) << used.error();
    EXPECT_EQ(static_cast<size_t>(*used), f.map.size() - 1);
    EXPECT_FLOAT_EQ(m.layers[1].ffn_up_w.tensor_scale, 0.25f);
    muse_scan_exponents(m);
    EXPECT_EQ(m.layers[1].mx_max_exp[kMuseFc2], 131);
    EXPECT_EQ(m.layers[1].mx_max_exp[kMuseQ], 120);

    size_t want = 0;  // quantized slots as stored, everything else FP16; the tensor scale stays on the host
    for (const auto& [name, t] : f.map)
        if (name != "model.language_model.norm.weight" && !name.ends_with("weight_scale_2"))
            want += t.nbytes();
    EXPECT_EQ(qwen3vl_vision_tower_device_bytes(m), want);
    EXPECT_EQ(Qwen3VLPipeline::patch_budget(m, 0), 4096);
    EXPECT_GT(qwen3vl_vision_arena_bytes(m, 0), want);
}

TEST(MuseVisionLoad, RefusesMissingUnknownAndMistypedTensors) {
    VisionModel m;
    FakeTower gone;
    gone.map.erase("model.vision_tower.layers.0.attn.proj.weight_scale_inv");
    EXPECT_FALSE(gone.load(m));
    FakeTower extra;
    extra.add("model.vision_tower.layers.2.norm1.weight", QType::BF16, 64);
    EXPECT_FALSE(extra.load(m));
    FakeTower wide;  // an FP16 weight in an MXFP8 slot
    wide.add("model.vision_tower.layers.0.attn.q_proj.weight", QType::BF16, 64, 64);
    EXPECT_FALSE(wide.load(m));
}

TEST(MuseVisionGrid, WindowsAreConsecutiveAndCoverThePicture) {
    const int gh = 70, gw = 46;
    const auto g = muse_build_vision_grid(gh, gw, 32);
    ASSERT_TRUE(g) << g.error();
    ASSERT_EQ(g->src.size(), static_cast<size_t>(gh) * gw);
    // 2 full windows, 2 right (32 x 14), 1 bottom (6 x 32), 1 corner (6 x 14).
    const std::vector<std::array<int, 3>> want = {{0, 2, 1024},
                                                  {2048, 2, 448},
                                                  {2944, 1, 192},
                                                  {3136, 1, 84}};
    ASSERT_EQ(g->windows.size(), want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        const auto& w = g->windows[i];
        EXPECT_EQ((std::array<int, 3>{w.start, w.count, w.len}), want[i]);
        for (int k = 0; k < w.count * w.len; ++k) {
            const int first = g->src[w.start + (k / w.len * w.len)], at = g->src[w.start + k];
            EXPECT_EQ(at / gw / 32, first / gw / 32);
            EXPECT_EQ(at % gw / 32, first % gw / 32);
        }
    }
    auto sorted = g->src;
    std::ranges::sort(sorted);
    for (int i = 0; i < gh * gw; ++i)
        ASSERT_EQ(sorted[i], i);
    for (int i = 0; i < gh * gw; ++i) {
        ASSERT_EQ(g->row[i], (g->src[i] / gw) + 1);  // RoPE positions count from 1
        ASSERT_EQ(g->col[i], (g->src[i] % gw) + 1);
    }
    // Merged token 24 is block (1, 1) of the 23-wide merged grid.
    const std::vector<int> block = {(2 * gw) + 2, (2 * gw) + 3, (3 * gw) + 2, (3 * gw) + 3};
    for (int b = 0; b < 4; ++b)
        EXPECT_EQ(g->src[g->merge_src[(24 * 4) + b]], block[b]);
    EXPECT_FALSE(muse_build_vision_grid(7, 4, 32));
}

TEST(MuseVisionGrid, PositionTableIsSampledRowMajorWithZeroPadding) {
    const auto same = muse_build_vision_grid(32, 32, 32);
    ASSERT_TRUE(same);
    for (int i = 0; i < 1024; ++i) {  // the table's own size: one tap of weight 1 at the patch
        ASSERT_EQ(same->pos_taps[4 * i], same->src[i]);
        ASSERT_FLOAT_EQ(same->pos_weights[4 * i], 1.0f);
    }
    // 64 rows: row 0 samples at -0.25, so a quarter of its weight falls outside the table.
    const auto tall = muse_build_vision_grid(64, 32, 32);
    ASSERT_TRUE(tall);
    EXPECT_FLOAT_EQ(std::accumulate(tall->pos_weights.begin(), tall->pos_weights.begin() + 4, 0.0f), 0.75f);
    const auto& src = tall->src;
    const size_t at = 4 * static_cast<size_t>(std::ranges::find(src, (3 * 32) + 5) - src.begin());
    EXPECT_EQ(tall->pos_taps[at], (1 * 32) + 5);  // row 3 -> 1.25
    EXPECT_EQ(tall->pos_taps[at + 2], (2 * 32) + 5);
    EXPECT_FLOAT_EQ(tall->pos_weights[at], 0.75f);
    EXPECT_FLOAT_EQ(tall->pos_weights[at + 2], 0.25f);
}

TEST(MuseVisionPreprocess, SmartResizeMatchesTheReference) {
    struct Case {
        int h, w, max_tokens, gh, gw;
    };
    // grid cells from the reference's smart_resize (HF MuseGlimmerImageProcessor).
    for (const Case& c :
         {Case{302, 500, 4096, 11, 18}, Case{480, 640, 4096, 17, 23}, Case{640, 586, 4096, 23, 21},
          Case{900, 1440, 4096, 32, 51}, Case{10, 10, 4096, 1, 1}, Case{28, 56, 4096, 1, 2},
          Case{256, 256, 4096, 10, 10}, Case{612, 612, 4096, 21, 21}}) {
        const SmartResize r = muse_smart_resize(c.h, c.w, 28, c.max_tokens);
        ASSERT_TRUE(r.ok);
        EXPECT_EQ(r.height, c.gh * 28) << c.h << "x" << c.w;
        EXPECT_EQ(r.width, c.gw * 28) << c.h << "x" << c.w;
    }
    // Hash of the reference's grids over 41310 sizes and every square, ties included.
    uint64_t acc = 0;
    const auto add = [&](int h, int w, int max_tokens) {
        const SmartResize r = muse_smart_resize(h, w, 28, max_tokens);
        acc = (acc * 1000003) + (static_cast<uint64_t>(r.height / 28) * 4099) + (r.width / 28);
    };
    for (int h = 20; h < 1800; h += 7)
        for (int w = 20; w < 1800; w += 11)
            add(h, w, 1024);
    for (int n = 20; n < 2500; ++n)
        add(n, n, 4096);
    EXPECT_EQ(acc, 0xf48126acefbb36b7ULL);
    for (const auto& [h, w] : {std::pair{4000, 3000}, {900, 1440}, {5000, 7}, {7, 5000}, {3000, 3000}}) {
        const SmartResize r = muse_smart_resize(h, w, 28, 1024);
        ASSERT_TRUE(r.ok);
        EXPECT_LE((r.height / 28) * (r.width / 28), 1024) << h << "x" << w;
        EXPECT_GE(std::min(r.height, r.width), 28);
    }
}

DecodedImage picture(const std::string& name) {
    std::ifstream f(std::string(IMP_TEST_FIXTURES_DIR) + "/muse_vision/" + name, std::ios::binary);
    const std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    DecodedImage img;
    EXPECT_TRUE(decode_image(b, img)) << name;
    return img;
}

TEST(MuseVisionPreprocess, PatchesAreThePillowLanczosPicture) {
    const DecodedImage in = picture("strip.png"), want = picture("strip_resized.png");
    QwenPatches p;
    ASSERT_TRUE(muse_patchify(in.rgb.data(), in.width, in.height, 14, 1024, p));
    ASSERT_EQ(p.grid_h, 6);
    ASSERT_EQ(p.grid_w, 50);
    ASSERT_EQ(want.width, p.grid_w * 14);
    ASSERT_EQ(want.height, p.grid_h * 14);
    ASSERT_EQ(p.data.size(), static_cast<size_t>(p.tokens) * 1176);
    size_t off = 0;
    for (int t = 0; t < p.tokens; ++t)
        for (int i = 0; i < 1176; ++i) {
            const int f = i % 588, c = f / 196, y = (t / p.grid_w * 14) + (f % 196 / 14),
                      x = (t % p.grid_w * 14) + (f % 14);
            const float px = want.rgb[(((static_cast<size_t>(y) * want.width) + x) * 3) + c];
            const float got = (__half2float(p.data[(static_cast<size_t>(t) * 1176) + i]) + 1.0f) * 127.5f;
            off += std::fabs(got - px) > 0.1f ? 1 : 0;
        }
    EXPECT_EQ(off, 0u) << "patch values differ from Pillow's LANCZOS";
}

TEST(MuseVisionPrompt, EachPictureGetsItsOwnCountInPlace) {
    const Tokenizer& tok = muse_fixture::tokenizer();
    const int32_t patch = tok.find_token("<|patch|>"), start = tok.find_token("<|image_start|>"),
                  end = tok.find_token("<|image_end|>");
    ASSERT_GE(std::min({patch, start, end}), 0) << "the fixture tokenizer lacks the image tokens";
    const VisionFamily fam = vision_family_of("muse_glimmer_vision");
    EXPECT_EQ(fam, VisionFamily::Muse);
    EXPECT_TRUE(vision_family_loadable(fam));
    std::vector<int32_t> ids = {5, patch, 6, patch};
    ASSERT_TRUE(expand_vision_prompt(fam, ids, tok, {2, 1}, {}));
    EXPECT_EQ(ids, (std::vector<int32_t>{5, start, patch, patch, end, 6, start, patch, end}));
    EXPECT_FALSE(expand_vision_prompt(fam, ids, tok, {2, 1}, {}));  // 3 pads, 2 pictures
}

TEST(MuseVisionPrompt, TemplateRendersThePictureBetweenItsTexts) {
    const Tokenizer& tok = muse_fixture::tokenizer();
    ChatTemplate t;
    ASSERT_TRUE(t.init(ChatTemplateFamily::MUSE, tok, chat_goldens::k_muse_template));
    const std::string img = vision_prompt_blocks(VisionFamily::Muse, "i");
    const auto user = [&](const std::string& content) {
        const std::string all = t.render_jinja(tok, {{"user", content}}, false);
        const size_t at = all.find("<|start|>user");
        EXPECT_NE(at, std::string::npos) << all;
        return at == std::string::npos ? all : all.substr(at);
    };
    // Typed placeholders stay text ("< |"), only the server's marks become image parts.
    EXPECT_EQ(user("a " + img + " b <|patch|>" + img),
              "<|start|>user<|message|>a <|patch|> b < |patch|><|patch|><|eot|>");
    EXPECT_EQ(user(img), "<|start|>user<|message|><|patch|><|eot|>");
    EXPECT_EQ(user("plain <|patch|>"), "<|start|>user<|message|>plain < |patch|><|eot|>");

    const int32_t patch = tok.find_token("<|patch|>");
    std::vector<int32_t> ids = t.apply(tok, {{"user", img + "x <|patch|>"}});
    EXPECT_EQ(std::ranges::count(ids, patch), 1);
    ASSERT_TRUE(expand_vision_prompt(VisionFamily::Muse, ids, tok, {7}, {}));
    EXPECT_EQ(std::ranges::count(ids, patch), 7);
}

}  // namespace
}  // namespace imp
