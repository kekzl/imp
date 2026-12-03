#include "vision/gemma4v_vision_load.h"

#include "core/fp_bits.h"
#include "core/logging.h"
#include "model/model_limits.h"
#include "vision/gemma4v_geometry.h"
#include "vision/vision_pipeline.h"

#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <unordered_set>
#include <vector>

namespace imp {

namespace {

constexpr const char* kTower = "model.vision_tower.";
constexpr const char* kEmbed = "model.embed_vision.";

std::optional<int> get_pos_int(const JValue& o, const char* key) {
    const JValue* v = jobj_find(o, key);
    if (!v || v->type != JType::NUMBER || v->num_val <= 0 || v->num_val > 1e9)
        return std::nullopt;
    return static_cast<int>(v->as_int());
}

// Bools parse as NUMBER 0/1; absent = `def`.
bool get_bool(const JValue& o, const char* key, bool def) {
    const JValue* v = jobj_find(o, key);
    return (v && v->type == JType::NUMBER) ? v->num_val != 0.0 : def;
}

int32_t get_id(const JValue& o, const char* key) {
    const JValue* v = jobj_find(o, key);
    return (v && v->type == JType::NUMBER && v->num_val >= 0) ? static_cast<int32_t>(v->as_int()) : -1;
}

bool get_triple(const JValue& o, const char* key, float out[3]) {
    const JValue* v = jobj_find(o, key);
    if (!v || v->type != JType::ARRAY || v->arr.size() != 3)
        return false;
    for (int c = 0; c < 3; ++c) {
        if (v->arr[c].type != JType::NUMBER)
            return false;
        out[c] = static_cast<float>(v->arr[c].num_val);
    }
    return true;
}

struct Shape {
    int ndim = 0;
    int64_t d[3] = {0, 0, 0};  // 0 = any (the projection's LM width)
};

// One slot: where it lives in the VisionModel, its checkpoint name, its shape from the config.
void walk(VisionModel& m, const std::function<void(Tensor&, const std::string&, const Shape&)>& fn) {
    const VisionConfig& c = m.config;
    const int64_t h = c.hidden_size, f = c.intermediate_size, hd = c.head_dim;
    const int64_t pin = int64_t(3) * c.patch_size * c.patch_size;
    const std::string t = kTower;
    fn(m.patch_embd_w, t + "patch_embedder.input_proj.weight", {2, {h, pin}});
    fn(m.position_embd, t + "patch_embedder.position_embedding_table", {3, {2, c.pos_embed_grid, h}});
    if (c.gemma4v_standardize) {
        fn(m.std_bias, t + "std_bias", {1, {h}});
        fn(m.std_scale, t + "std_scale", {1, {h}});
    }
    fn(m.mm_proj_w, std::string(kEmbed) + "embedding_projection.weight", {2, {0, h}});
    for (size_t i = 0; i < m.layers.size(); ++i) {
        VisionLayerWeights& l = m.layers[i];
        const std::string p = t + "encoder.layers." + std::to_string(i) + ".";
        fn(l.ln1_w, p + "input_layernorm.weight", {1, {h}});
        fn(l.wq, p + "self_attn.q_proj.linear.weight", {2, {h, h}});
        fn(l.wk, p + "self_attn.k_proj.linear.weight", {2, {h, h}});
        fn(l.wv, p + "self_attn.v_proj.linear.weight", {2, {h, h}});
        fn(l.wo, p + "self_attn.o_proj.linear.weight", {2, {h, h}});
        fn(l.q_norm, p + "self_attn.q_norm.weight", {1, {hd}});
        fn(l.k_norm, p + "self_attn.k_norm.weight", {1, {hd}});
        fn(l.attn_post_norm, p + "post_attention_layernorm.weight", {1, {h}});
        fn(l.ln2_w, p + "pre_feedforward_layernorm.weight", {1, {h}});
        fn(l.ffn_post_norm, p + "post_feedforward_layernorm.weight", {1, {h}});
        fn(l.ffn_gate_w, p + "mlp.gate_proj.linear.weight", {2, {f, h}});
        fn(l.ffn_up_w, p + "mlp.up_proj.linear.weight", {2, {f, h}});
        fn(l.ffn_down_w, p + "mlp.down_proj.linear.weight", {2, {h, f}});
    }
}

// A clip bound: a scalar (shape [], or [1]) of BF16 / F16 / F32 on the host.
std::optional<float> scalar_of(const Tensor& t) {
    if (t.data == nullptr || t.on_device || (t.ndim != 0 && t.numel() != 1))
        return std::nullopt;
    uint16_t h = 0;
    switch (t.qtype) {
        case QType::F32: {
            float f = 0.0f;
            std::memcpy(&f, t.data, sizeof(f));
            return f;
        }
        case QType::BF16:
            std::memcpy(&h, t.data, sizeof(h));
            return bf16_to_float(h);
        case QType::F16:
            std::memcpy(&h, t.data, sizeof(h));
            return half_to_float(h);
        default:
            return std::nullopt;
    }
}

// use_clipped_linears: the four bounds of each of the 7 linears per layer, in G4vLinear order.
std::string load_clip_bounds(const std::unordered_map<std::string, Tensor>& tensors, VisionModel& tower,
                             std::unordered_set<std::string>& taken) {
    static constexpr std::array<const char*, kG4vLinears> kBase = {"self_attn.q_proj", "self_attn.k_proj",
                                                                   "self_attn.v_proj", "self_attn.o_proj",
                                                                   "mlp.gate_proj",    "mlp.up_proj",
                                                                   "mlp.down_proj"};
    static constexpr std::array<const char*, 4> kBound = {".input_min", ".input_max", ".output_min",
                                                          ".output_max"};
    for (size_t i = 0; i < tower.layers.size(); ++i) {
        const std::string p = std::string(kTower) + "encoder.layers." + std::to_string(i) + ".";
        for (int l = 0; l < kG4vLinears; ++l) {
            ClipBounds& b = tower.layers[i].clip[static_cast<size_t>(l)];
            float* dst[4] = {&b.in_min, &b.in_max, &b.out_min, &b.out_max};
            for (size_t k = 0; k < kBound.size(); ++k) {
                const std::string name = p + kBase[static_cast<size_t>(l)] + kBound[k];
                const auto it = tensors.find(name);
                const std::optional<float> v = it == tensors.end() ? std::nullopt : scalar_of(it->second);
                if (!v || std::isnan(*v))
                    return "use_clipped_linears: " + name + " missing or not a scalar";
                *dst[k] = *v;
                taken.insert(name);
            }
            if (b.in_min > b.in_max || b.out_min > b.out_max)
                return "use_clipped_linears: " + p + kBase[static_cast<size_t>(l)] + " has min > max";
        }
    }
    return {};
}

std::string shape_str(const Tensor& t) {
    std::string s = "[";
    for (int i = 0; i < t.ndim; ++i)
        s += (i ? "," : "") + std::to_string(t.shape[i]);
    return s + "]";
}

bool shape_ok(const Tensor& t, const Shape& want) {
    if (t.ndim != want.ndim)
        return false;
    for (int i = 0; i < want.ndim; ++i)
        if (want.d[i] != 0 && t.shape[i] != want.d[i])
            return false;
    return true;
}

}  // namespace

std::expected<VisionConfig, std::string> parse_gemma4v_vision_config(const JValue& root) {
    const JValue* vc = jobj_find(root, "vision_config");
    if (!vc || vc->type != JType::OBJECT)
        return std::unexpected("no vision_config object");
    VisionConfig c;
    struct Field {
        const char* key;
        int* dst;
    };
    int kv_heads = 0, pos_size = 0;
    const Field required[] = {
        {"hidden_size", &c.hidden_size},        {"intermediate_size", &c.intermediate_size},
        {"num_hidden_layers", &c.num_layers},   {"num_attention_heads", &c.num_heads},
        {"num_key_value_heads", &kv_heads},     {"head_dim", &c.head_dim},
        {"patch_size", &c.patch_size},          {"pooling_kernel_size", &c.n_merge},
        {"position_embedding_size", &pos_size},
    };
    for (const Field& f : required) {
        const std::optional<int> v = get_pos_int(*vc, f.key);
        if (!v)
            return std::unexpected(std::string("vision_config: missing or non-positive '") + f.key + "'");
        *f.dst = *v;
    }
    if (c.num_layers > kMaxModelLayers)
        return std::unexpected("vision_config: num_hidden_layers " + std::to_string(c.num_layers) + " > " +
                               std::to_string(kMaxModelLayers));
    // The encoder's q/k/v/o are hidden x hidden and RoPE halves the head: no GQA, no other width.
    if (kv_heads != c.num_heads)
        return std::unexpected("vision_config: num_key_value_heads != num_attention_heads (GQA tower)");
    if (c.head_dim * c.num_heads != c.hidden_size || c.head_dim % 4 != 0)
        return std::unexpected(
            "vision_config: head_dim * num_attention_heads != hidden_size or head_dim % 4");
    std::string act = "gelu_pytorch_tanh";
    jobj_opt_string(*vc, "hidden_activation", act);
    if (act != "gelu_pytorch_tanh")
        return std::unexpected("vision_config: hidden_activation '" + act + "' (the encoder runs tanh GELU)");
    if (get_bool(*vc, "attention_bias", false))
        return std::unexpected("vision_config: attention_bias (the gemma4v encoder has no q/k/v/o bias)");
    c.gemma4v_clipped = get_bool(*vc, "use_clipped_linears", false);
    float eps = 1e-6f;
    jobj_opt_float(*vc, "rms_norm_eps", eps);
    if (std::fabs(eps - 1e-6f) > 1e-9f)
        return std::unexpected("vision_config: rms_norm_eps " + std::to_string(eps) +
                               " (the encoder uses 1e-6)");
    c.layer_norm_eps = eps;
    c.rope_theta = 100.0f;  // HF Gemma4VisionConfig default_theta
    if (const JValue* rp = jobj_find(*vc, "rope_parameters"); rp && rp->type == JType::OBJECT) {
        jobj_opt_float(*rp, "rope_theta", c.rope_theta);
        std::string type = "axial";
        jobj_opt_string(*rp, "rope_type", type);
        // "default" in the 2026-11 exports names the same 2-D axial RoPE (HF default_rope_type axial).
        if (type != "axial" && type != "default")
            return std::unexpected("vision_config: rope_type '" + type +
                                   "' (the encoder runs 2-D axial RoPE)");
    }
    c.gemma4v_standardize = get_bool(*vc, "standardize", false);
    c.is_gemma4v = true;
    c.pos_embed_grid = pos_size;
    // Pixels: HF Gemma4ImageProcessor class defaults until the processor config says otherwise.
    c.image_mean[0] = c.image_mean[1] = c.image_mean[2] = 0.5f;
    c.image_std[0] = c.image_std[1] = c.image_std[2] = 0.5f;
    c.num_image_tokens = get_pos_int(root, "vision_soft_tokens_per_image").value_or(0);
    c.image_size = c.num_patches = 0;
    c.image_token_id = get_id(root, "image_token_id");
    c.boi_token_id = get_id(root, "boi_token_id");
    c.eoi_token_id = get_id(root, "eoi_token_id");
    return c;
}

std::expected<void, std::string> apply_gemma4v_processor_config(const JValue* ip, VisionConfig& c) {
    int max_soft = c.num_image_tokens;  // vision_soft_tokens_per_image when the file is absent
    bool do_rescale = true, do_normalize = false;
    float rescale = 1.0f / 255.0f;
    float mean[3] = {0.0f, 0.0f, 0.0f}, stdv[3] = {1.0f, 1.0f, 1.0f};
    if (ip) {
        if (ip->type != JType::OBJECT)
            return std::unexpected("processor_config.json: image_processor is not an object");
        std::string type;
        jobj_opt_string(*ip, "image_processor_type", type);
        if (!type.empty() && type != "Gemma4ImageProcessor" && type != "Gemma4ImageProcessorPil")
            return std::unexpected("processor_config.json: image_processor_type '" + type + "'");
        if (const auto p = get_pos_int(*ip, "patch_size"); p && *p != c.patch_size)
            return std::unexpected("processor_config.json: patch_size " + std::to_string(*p) +
                                   " != vision_config " + std::to_string(c.patch_size));
        if (const auto k = get_pos_int(*ip, "pooling_kernel_size"); k && *k != c.n_merge)
            return std::unexpected("processor_config.json: pooling_kernel_size " + std::to_string(*k) +
                                   " != vision_config " + std::to_string(c.n_merge));
        if (const auto m = get_pos_int(*ip, "max_soft_tokens"))
            max_soft = *m;
        if (const auto s = get_pos_int(*ip, "image_seq_length"); s && *s != max_soft)
            return std::unexpected("processor_config.json: image_seq_length " + std::to_string(*s) +
                                   " != max_soft_tokens " + std::to_string(max_soft));
        if (!get_bool(*ip, "do_resize", true))
            return std::unexpected("processor_config.json: do_resize false (unbounded patch count)");
        (void)get_bool(*ip, "do_convert_rgb", true);  // imp decodes to RGB either way
        int resample = 3;
        jobj_opt_int(*ip, "resample", resample);
        if (resample != 3)
            IMP_LOG_WARN("Gemma-4 vision: processor resample %d, imp resizes with PIL bicubic", resample);
        do_rescale = get_bool(*ip, "do_rescale", true);
        jobj_opt_float(*ip, "rescale_factor", rescale);
        do_normalize = get_bool(*ip, "do_normalize", false);
        (void)get_triple(*ip, "image_mean", mean);
        (void)get_triple(*ip, "image_std", stdv);
    }
    if (max_soft <= 0)
        return std::unexpected("no max_soft_tokens (processor_config.json) or vision_soft_tokens_per_image");
    // imp's pixels are px / 255; HF: v = px * rescale, then (v - mean) / std, then the tower's
    // 2 * (v - 0.5). Folded: (px / 255 - m') / s' with s = 255 * rescale.
    const float r = do_rescale ? rescale * 255.0f : 255.0f;
    for (int ch = 0; ch < 3; ++ch) {
        const float m = do_normalize ? mean[ch] : 0.0f, s = do_normalize ? stdv[ch] : 1.0f;
        if (s <= 0.0f || r <= 0.0f)
            return std::unexpected("processor_config.json: non-positive image_std or rescale_factor");
        c.image_mean[ch] = (m + (0.5f * s)) / r;
        c.image_std[ch] = (0.5f * s) / r;
    }
    // HF get_aspect_ratio_preserving_size on a square (any square picture): floor(sqrt(max_soft)) cells a
    // side. Other pictures keep their aspect ratio; the widest is max_soft cells on one side.
    const auto sq = gemma4v_aspect_grid(1, 1, c.patch_size, max_soft, c.n_merge);
    const int64_t widest = static_cast<int64_t>(max_soft) * c.n_merge;
    if (!sq || widest > c.pos_embed_grid)
        return std::unexpected("max_soft_tokens " + std::to_string(max_soft) + " allows a " +
                               std::to_string(widest) + "-patch side past position_embedding_size " +
                               std::to_string(c.pos_embed_grid));
    c.image_size = sq->px_h;
    c.num_patches = sq->grid_h * sq->grid_w;
    c.num_image_tokens = sq->tokens;
    c.gemma4v_max_soft = max_soft;
    return {};
}

void gemma4v_visit_vision_tensors(VisionModel& model,
                                  const std::function<void(Tensor&, const std::string&)>& fn) {
    walk(model, [&](Tensor& t, const std::string& name, const Shape&) { fn(t, name); });
}

std::expected<Gemma4vLoadStats, std::string> load_gemma4v_vision_tensors(
    const std::unordered_map<std::string, Tensor>& tensors, VisionModel& tower) {
    tower.layers.assign(static_cast<size_t>(tower.config.num_layers), VisionLayerWeights{});
    Gemma4vLoadStats st;
    std::string err;
    std::unordered_set<std::string> taken;
    walk(tower, [&](Tensor& slot, const std::string& name, const Shape& want) {
        if (!err.empty())
            return;
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = "missing " + name;
            return;
        }
        const Tensor& src = it->second;
        if (src.qtype != QType::BF16 && src.qtype != QType::F16 && src.qtype != QType::F32) {
            err = name + ": dtype " + qtype_name(src.qtype) + " (BF16 / F16 / F32 only)";
            return;
        }
        if (!shape_ok(src, want)) {
            err = name + ": shape " + shape_str(src) + " contradicts the config";
            return;
        }
        slot = src;
        taken.insert(name);
        ++st.assigned;
    });
    if (err.empty() && tower.config.gemma4v_clipped)
        err = load_clip_bounds(tensors, tower, taken);
    if (!err.empty())
        return std::unexpected(err);
    for (const auto& [name, t] : tensors)
        if ((name.starts_with(kTower) || name.starts_with(kEmbed)) && !taken.contains(name))
            ++st.unknown;

    // HF patchifies (row, col, channel); extract_patches_kernel lays a patch out (channel, row, col).
    Tensor& pw = tower.patch_embd_w;
    const size_t es = dtype_size(pw.qtype);
    const int pp = tower.config.patch_size * tower.config.patch_size;
    const int64_t rows = pw.shape[0], cols = pw.shape[1];
    std::vector<uint8_t>& buf = tower.host_owned.emplace_back(static_cast<size_t>(rows * cols) * es);
    const auto* src = static_cast<const uint8_t*>(pw.data);
    for (int64_t o = 0; o < rows; ++o)
        for (int64_t ch = 0; ch < 3; ++ch)
            for (int64_t k = 0; k < pp; ++k)
                std::memcpy(&buf[static_cast<size_t>((o * cols) + (ch * pp) + k) * es],
                            &src[static_cast<size_t>((o * cols) + (k * 3) + ch) * es], es);
    pw.data = buf.data();
    tower.lm_d_model = static_cast<int>(tower.mm_proj_w.shape[0]);
    return st;
}

size_t gemma4v_vision_tower_device_bytes(VisionModel& tower) {
    size_t bytes = 0;
    walk(tower, [&](Tensor& t, const std::string&, const Shape&) {
        bytes += static_cast<size_t>(t.numel()) * sizeof(uint16_t);  // uploaded as FP16
    });
    return bytes;
}

size_t gemma4v_vision_arena_bytes(VisionModel& tower) {
    return gemma4v_vision_tower_device_bytes(tower) +
           VisionPipeline::demand_bytes(tower.config, tower.lm_d_model);
}

}  // namespace imp
