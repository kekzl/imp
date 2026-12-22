#include "vision/muse_vision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <string_view>

namespace imp {

namespace {

constexpr std::string_view kTower = "model.vision_tower.";
constexpr std::string_view kAdapter = "model.vision_adapter.";
constexpr std::string_view kProjection = "model.vision_projection.";

int int_or(const JValue& v, const char* key, int fallback) {
    const JValue* f = jobj_find(v, key);
    return f && f->type == JType::NUMBER ? static_cast<int>(f->as_int()) : fallback;
}

double num_or(const JValue& v, const char* key, double fallback) {
    const JValue* f = jobj_find(v, key);
    return f && f->type == JType::NUMBER ? f->num_val : fallback;
}

std::string str(const JValue& v, const char* key) {
    std::string s;
    jobj_opt_string(v, key, s);
    return s;
}

// layer_types -> 1 per windowed layer; empty = a type this build does not know, or a wrong count.
std::vector<uint8_t> window_layers(const JValue& vc, int depth) {
    const JValue* lt = jobj_find(vc, "layer_types");
    if (!lt || lt->type != JType::ARRAY || lt->arr.size() != static_cast<size_t>(depth))
        return {};
    std::vector<uint8_t> out;
    for (const JValue& t : lt->arr) {
        if (t.str_val != "window_attention" && t.str_val != "full_attention")
            return {};
        out.push_back(t.str_val == "window_attention" ? 1 : 0);
    }
    return out;
}

std::string unsupported_features(const JValue& root, const JValue& vc) {
    if (str(vc, "hidden_act") != "gelu" || str(root, "projector_hidden_act") != "gelu")
        return "hidden_act and projector_hidden_act must be gelu";
    if (num_or(vc, "use_ij_pos_encoding", 0) == 0)
        return "use_ij_pos_encoding false (Muse Glimmer 1.0) samples the position table column-major, not "
               "implemented";
    if (int_or(vc, "patch_temporal", 0) != 2 || int_or(vc, "merge_size", 0) != 2)
        return "patch_temporal and merge_size must be 2";
    const int side = int_or(vc, "pos_emb_height", 0);
    if (side <= 0 || side % 2 != 0 || int_or(vc, "pos_emb_width", 0) != side ||
        int_or(vc, "max_position_embeddings", side * side) != side * side)
        return "the position table must be square with an even side";
    return {};
}

}  // namespace

std::expected<VisionConfig, std::string> parse_muse_vision_config(const JValue& root) {
    const JValue* vc = jobj_find(root, "vision_config");
    const JValue* tc = jobj_find(root, "text_config");
    if (!vc || vc->type != JType::OBJECT || !tc || tc->type != JType::OBJECT)
        return std::unexpected("vision_config and text_config objects required");
    VisionConfig c;
    c.is_muse = true;
    c.hidden_size = int_or(*vc, "hidden_size", 0);
    c.num_heads = int_or(*vc, "num_attention_heads", 0);
    c.intermediate_size = int_or(*vc, "intermediate_size", 0);
    c.num_layers = int_or(*vc, "num_hidden_layers", 0);
    c.patch_size = int_or(*vc, "patch_size", 0);
    c.adapter_hidden_size = int_or(root, "projector_hidden_size", 0);
    c.out_hidden_size = int_or(*tc, "hidden_size", 0);
    for (const int v : {c.hidden_size, c.num_heads, c.intermediate_size, c.num_layers, c.patch_size,
                        c.adapter_hidden_size, c.out_hidden_size})
        if (v <= 0)
            return std::unexpected(
                "missing hidden_size, num_attention_heads, intermediate_size, num_hidden_layers, patch_size, "
                "projector_hidden_size or text_config.hidden_size");
    if (const std::string why = unsupported_features(root, *vc); !why.empty())
        return std::unexpected(why);
    // The tile GEMMs take K % 64 == 0; RoPE gives each axis a quarter of the head.
    if (c.num_heads < 1 || c.hidden_size % c.num_heads != 0 || c.hidden_size % 64 != 0 ||
        c.intermediate_size % 64 != 0 || c.hidden_size / c.num_heads % 4 != 0)
        return std::unexpected("hidden_size and intermediate_size must be multiples of 64, head_dim of 4");
    if (int_or(root, "out_hidden_size", 4 * c.hidden_size) != 4 * c.hidden_size)
        return std::unexpected("out_hidden_size must be 4 x vision hidden_size");
    c.head_dim = c.hidden_size / c.num_heads;
    c.merge_size = c.temporal_patch_size = 2;
    c.pos_embed_grid = int_or(*vc, "pos_emb_height", 0);
    c.n_merge = 1;
    c.layer_norm_eps = static_cast<float>(num_or(*vc, "layer_norm_eps", 1e-5));
    c.projector_norm_eps = static_cast<float>(num_or(*tc, "rms_norm_eps", 1e-5));
    const JValue* rope = jobj_find(*vc, "rope_parameters");
    c.rope_theta = rope && rope->type == JType::OBJECT
                       ? static_cast<float>(num_or(*rope, "rope_theta", 10000.0))
                       : 10000.0f;
    c.window_layers = window_layers(*vc, c.num_layers);
    if (c.window_layers.empty())
        return std::unexpected("layer_types must name window_attention or full_attention per layer");
    return c;
}

std::expected<void, std::string> apply_muse_processor_config(const JValue& ip, VisionConfig& cfg) {
    if (int_or(ip, "patch_size", cfg.patch_size) != cfg.patch_size ||
        int_or(ip, "merge_size", cfg.merge_size) != cfg.merge_size ||
        int_or(ip, "temporal_patch_size", cfg.temporal_patch_size) != cfg.temporal_patch_size)
        return std::unexpected("image_processor patch geometry differs from vision_config");
    if (int_or(ip, "resample", 1) != 1)
        return std::unexpected("image_processor resample must be 1 (Lanczos)");
    for (const char* key : {"image_mean", "image_std"}) {
        const JValue* a = jobj_find(ip, key);
        if (a && (a->arr.size() != 3 ||
                  std::ranges::any_of(a->arr, [](const JValue& x) { return x.num_val != 0.5; })))
            return std::unexpected(std::string("image_processor ") + key + " must be 0.5");
    }
    cfg.max_tokens_per_image = int_or(ip, "max_image_tokens", cfg.max_tokens_per_image);
    return cfg.max_tokens_per_image > 0
               ? std::expected<void, std::string>{}
               : std::unexpected(std::string("image_processor max_image_tokens <= 0"));
}

namespace {

constexpr const char* kLinearNames[kMuseLinears] = {"attn.q_proj", "attn.k_proj", "attn.v_proj",
                                                    "attn.proj",   "mlp.fc1",     "mlp.fc2"};

std::array<Tensor*, kMuseLinears> weights_of(VisionLayerWeights& L) {
    return {&L.wq, &L.wk, &L.wv, &L.wo, &L.ffn_up_w, &L.ffn_down_w};
}
std::array<Tensor*, kMuseLinears> biases_of(VisionLayerWeights& L) {
    return {&L.bq, &L.bk, &L.bv, &L.bo, &L.ffn_up_b, &L.ffn_down_b};
}

// Reads slots out of the shard map; the first problem wins, `used` counts what was read.
struct SlotReader {
    const std::unordered_map<std::string, Tensor>& tensors;
    int used = 0;
    std::string err;

    void fail(const std::string& why) {
        if (err.empty())
            err = why;
    }
    const Tensor* find(const std::string& name) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            fail("missing '" + name + "'");
            return nullptr;
        }
        ++used;
        return &it->second;
    }
    // d1 == 0: 1-D. `want` NONE = any float type.
    void put(Tensor& slot, const std::string& name, int64_t d0, int64_t d1, QType want = QType::NONE) {
        const Tensor* t = find(name);
        if (!t)
            return;
        const bool shape_ok = t->ndim == (d1 > 0 ? 2 : 1) && t->shape[0] == d0 &&
                              (d1 == 0 || t->shape[1] == d1);
        const bool type_ok = want == QType::NONE
                                 ? t->qtype == QType::BF16 || t->qtype == QType::F16 || t->qtype == QType::F32
                                 : t->qtype == want;
        if (!shape_ok || !type_ok) {
            fail("'" + name + "' is " + qtype_name(t->qtype) + " [" + std::to_string(t->shape[0]) + ", " +
                 std::to_string(t->shape[1]) + "], expected [" + std::to_string(d0) + ", " +
                 std::to_string(d1) + "]" + (want == QType::NONE ? "" : std::string(" ") + qtype_name(want)));
            return;
        }
        slot = *t;
    }
    float scalar(const std::string& name) {
        const Tensor* t = find(name);
        if (!t || t->qtype != QType::F32 || t->numel() != 1) {
            fail("'" + name + "' is not one F32");
            return 0.0f;
        }
        float v = 0.0f;
        std::memcpy(&v, t->data, sizeof(v));
        return v;
    }
};

}  // namespace

std::expected<int, std::string> load_muse_vision_tensors(
    const std::unordered_map<std::string, Tensor>& tensors, VisionModel& out) {
    const VisionConfig& c = out.config;
    if (!c.is_muse || c.num_layers <= 0)
        return std::unexpected("vision config was not parsed before loading tensors");
    const int64_t H = c.hidden_size, I = c.intermediate_size, A = c.adapter_hidden_size;
    const int64_t grid = static_cast<int64_t>(c.pos_embed_grid) * c.pos_embed_grid;
    const std::string t(kTower);
    SlotReader r{.tensors = tensors, .err = {}};
    r.put(out.patch_embd_w, t + "patch_embedder.patch_embedding.weight", H,
          int64_t{3} * c.temporal_patch_size * c.patch_size * c.patch_size);
    r.put(out.position_embd, t + "patch_embedder.position_embedding_table.weight", grid, H);
    r.put(out.pre_norm_w, t + "ln_pre.weight", H, 0);
    r.put(out.pre_norm_b, t + "ln_pre.bias", H, 0);
    r.put(out.post_norm_w, t + "ln_post.weight", H, 0);
    r.put(out.post_norm_b, t + "ln_post.bias", H, 0);
    out.layers.assign(static_cast<size_t>(c.num_layers), VisionLayerWeights{});
    for (int l = 0; l < c.num_layers; ++l) {
        VisionLayerWeights& L = out.layers[static_cast<size_t>(l)];
        const std::string p = t + "layers." + std::to_string(l) + ".";
        r.put(L.ln1_w, p + "norm1.weight", H, 0);
        r.put(L.ln1_b, p + "norm1.bias", H, 0);
        r.put(L.ln2_w, p + "norm2.weight", H, 0);
        r.put(L.ln2_b, p + "norm2.bias", H, 0);
        const auto w = weights_of(L), b = biases_of(L);
        for (int k = 0; k < kMuseLinears; ++k) {
            const std::string n = p + kLinearNames[k];
            const int64_t rows = k == kMuseFc1 ? I : H, cols = k == kMuseFc2 ? I : H;
            r.put(*b[k], n + ".bias", rows, 0);
            if (k == kMuseFc1) {  // NVFP4, packed two per byte (U8 maps to INT8)
                r.put(*w[k], n + ".weight", rows, cols / 2, QType::INT8);
                r.put(L.quant_scale[k], n + ".weight_scale", rows, cols / 16, QType::FP8_E4M3);
                w[k]->tensor_scale = r.scalar(n + ".weight_scale_2");
            } else {  // MXFP8
                r.put(*w[k], n + ".weight", rows, cols, QType::FP8_E4M3);
                r.put(L.quant_scale[k], n + ".weight_scale_inv", rows, cols / 32, QType::INT8);
            }
        }
    }
    r.put(out.merger.fc1_w, std::string(kAdapter) + "fc1.weight", A, 4 * H);
    r.put(out.merger.fc2_w, std::string(kAdapter) + "fc2.weight", A, A);
    r.put(out.mm_proj_w, std::string(kProjection) + "weight", c.out_hidden_size, A);
    if (!r.err.empty())
        return std::unexpected(r.err);
    const auto names = std::ranges::count_if(tensors, [](const auto& kv) {
        return kv.first.starts_with(kTower) || kv.first.starts_with(kAdapter) ||
               kv.first.starts_with(kProjection);
    });
    if (names != r.used)
        return std::unexpected("checkpoint holds " + std::to_string(names) + " vision tensors, loader read " +
                               std::to_string(r.used));
    return r.used;
}

void muse_visit_vision_tensors(VisionModel& model,
                               const std::function<void(Tensor&, const std::string&)>& fn) {
    fn(model.patch_embd_w, "patch_embedder.patch_embedding.weight");
    fn(model.position_embd, "patch_embedder.position_embedding_table.weight");
    fn(model.pre_norm_w, "ln_pre.weight");
    fn(model.pre_norm_b, "ln_pre.bias");
    for (size_t i = 0; i < model.layers.size(); ++i) {
        VisionLayerWeights& L = model.layers[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        fn(L.ln1_w, p + "norm1.weight");
        fn(L.ln1_b, p + "norm1.bias");
        fn(L.ln2_w, p + "norm2.weight");
        fn(L.ln2_b, p + "norm2.bias");
        const auto w = weights_of(L), b = biases_of(L);
        for (int k = 0; k < kMuseLinears; ++k) {
            fn(*w[k], p + kLinearNames[k] + ".weight");
            fn(L.quant_scale[k], p + kLinearNames[k] + " scales");
            fn(*b[k], p + kLinearNames[k] + ".bias");
        }
    }
    fn(model.post_norm_w, "ln_post.weight");
    fn(model.post_norm_b, "ln_post.bias");
    fn(model.merger.fc1_w, "vision_adapter.fc1.weight");
    fn(model.merger.fc2_w, "vision_adapter.fc2.weight");
    fn(model.mm_proj_w, "vision_projection.weight");
}

void muse_scan_exponents(VisionModel& model) {
    for (VisionLayerWeights& L : model.layers)
        for (int k = 0; k < kMuseLinears; ++k) {
            const Tensor& s = L.quant_scale[k];
            if (k == kMuseFc1 || !s.data || s.on_device)
                continue;
            const auto* e = static_cast<const uint8_t*>(s.data);
            L.mx_max_exp[k] = *std::max_element(e, e + s.numel());
        }
}

std::expected<MuseVisionGrid, std::string> muse_build_vision_grid(int gh, int gw, int side) {
    if (gh <= 0 || gw <= 0 || gh % 2 != 0 || gw % 2 != 0 || side <= 0)
        return std::unexpected("patch grid " + std::to_string(gh) + "x" + std::to_string(gw) +
                               " must be positive and even");
    MuseVisionGrid g;
    const size_t n = static_cast<size_t>(gh) * gw;
    g.tokens = static_cast<int>(n);
    // grid_sample(align_corners=False, padding zeros) at the patch centres, per axis.
    struct Axis {
        std::array<int, 2> tap;
        std::array<float, 2> w;
    };
    const auto axis = [side](int i, int count) {
        const float at = ((static_cast<float>(i) + 0.5f) *
                          (static_cast<float>(side) / static_cast<float>(count))) -
                         0.5f;
        const float lo = std::floor(at);
        Axis a{.tap = {static_cast<int>(lo), static_cast<int>(lo) + 1}, .w = {1.0f - (at - lo), at - lo}};
        for (int k = 0; k < 2; ++k)
            if (a.tap[k] < 0 || a.tap[k] >= side)
                a.tap[k] = 0, a.w[k] = 0.0f;
        return a;
    };
    std::vector<int32_t> at(n);  // raster index -> token
    const auto emit_window = [&](int r0, int c0, int h, int w) {
        for (int r = r0; r < r0 + h; ++r)
            for (int c = c0; c < c0 + w; ++c) {
                const size_t raster = (static_cast<size_t>(r) * gw) + c;
                at[raster] = static_cast<int32_t>(g.src.size());
                g.src.push_back(static_cast<int32_t>(raster));
                g.row.push_back(r + 1);
                g.col.push_back(c + 1);
                const Axis y = axis(r, gh), x = axis(c, gw);
                for (int k = 0; k < kMusePosTaps; ++k) {
                    g.pos_taps.push_back((y.tap[k >> 1] * side) + x.tap[k & 1]);
                    g.pos_weights.push_back(y.w[k >> 1] * x.w[k & 1]);
                }
            }
    };
    const int fh = gh / side, fw = gw / side, rh = gh % side, rw = gw % side;
    const auto emit_run = [&](int r_first, int r_count, int c_first, int c_count, int h, int w) {
        if (r_count * c_count * h * w == 0)
            return;
        g.windows.push_back({static_cast<int>(g.src.size()), r_count * c_count, h * w});
        for (int r = 0; r < r_count; ++r)
            for (int c = 0; c < c_count; ++c)
                emit_window((r_first + r) * side, (c_first + c) * side, h, w);
    };
    emit_run(0, fh, 0, fw, side, side);
    emit_run(0, fh, fw, 1, side, rw);
    emit_run(fh, 1, 0, fw, rh, side);
    emit_run(fh, 1, fw, 1, rh, rw);
    g.merge_src.reserve(n);
    for (int r = 0; r < gh; r += 2)
        for (int c = 0; c < gw; c += 2)
            for (int b = 0; b < 4; ++b)
                g.merge_src.push_back(at[(static_cast<size_t>(r + (b >> 1)) * gw) + c + (b & 1)]);
    return g;
}

}  // namespace imp
