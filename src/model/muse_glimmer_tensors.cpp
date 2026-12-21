#include "core/fp_bits.h"
#include "core/logging.h"
#include "model/model_limits.h"
#include "model/multimodal_wrapper.h"
#include "model/weight_map_arch.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace imp {

namespace {

using TensorMap = std::unordered_map<std::string, Tensor>;

template <typename T>
T* own(size_t count, std::vector<void*>& owned, const char* what) {
    void* p = std::malloc(count * sizeof(T));
    if (!p)
        throw std::runtime_error(std::string("muse_glimmer: out of host memory for ") + what);
    owned.push_back(p);
    return static_cast<T*>(p);
}

Tensor f32_vector(float* data, int64_t n) {
    const int64_t shape[kMaxDims] = {n};
    return Tensor(data, QType::F32, 1, shape, /*on_device=*/false);
}

float norm_value(const Tensor& t, int64_t i) {
    return t.qtype == QType::BF16  ? bf16_to_float(static_cast<const uint16_t*>(t.data)[i])
           : t.qtype == QType::F16 ? half_to_float(static_cast<const uint16_t*>(t.data)[i])
                                   : static_cast<const float*>(t.data)[i];
}

// The four block norms store W with gamma = 1 + W; the final norm stores gamma.
Tensor centered_norm(const Tensor& w, const ModelConfig& cfg, const std::string& name,
                     std::vector<void*>& owned) {
    const bool dense = w.qtype == QType::BF16 || w.qtype == QType::F16 || w.qtype == QType::F32;
    if (!dense || w.ndim != 1 || w.shape[0] != cfg.d_model)
        throw std::runtime_error("muse_glimmer: " + name + " is not a dense [d_model] vector");
    float* g = own<float>(static_cast<size_t>(w.shape[0]), owned, "block norms");
    for (int64_t i = 0; i < w.shape[0]; ++i)
        g[i] = 1.0f + norm_value(w, i);
    return f32_vector(g, w.shape[0]);
}

// Rows of q and gate as [q_h (hd), gate_h (hd)] per head, the fused Q+gate layout
// (attn_gate_split_interleaved).
Tensor interleave_heads(const Tensor& q, const Tensor& gate, const ModelConfig& cfg, const std::string& name,
                        std::vector<void*>& owned) {
    const int64_t rows = static_cast<int64_t>(cfg.n_heads) * cfg.head_dim;
    if (q.ndim != 2 || gate.ndim != 2 || q.qtype != gate.qtype || q.shape[0] != rows ||
        gate.shape[0] != rows || q.shape[1] != gate.shape[1])
        throw std::runtime_error("muse_glimmer: " + name +
                                 " and its gate_proj twin differ in shape or dtype");
    const size_t row = q.nbytes() / static_cast<size_t>(rows);
    const size_t head = row * static_cast<size_t>(cfg.head_dim);
    char* dst = own<char>(2 * q.nbytes(), owned, "q_proj + gate_proj");
    for (int h = 0; h < cfg.n_heads; ++h) {
        const size_t at = static_cast<size_t>(h) * head;
        std::memcpy(dst + (2 * at), static_cast<const char*>(q.data) + at, head);
        std::memcpy(dst + (2 * at) + head, static_cast<const char*>(gate.data) + at, head);
    }
    Tensor out = q;
    out.data = dst;
    out.shape[0] = 2 * rows;
    out.compute_strides();
    return out;
}

float scalar_value(const Tensor& t, const std::string& name) {
    if (t.numel() != 1 || t.qtype != QType::F32)
        throw std::runtime_error("muse_glimmer: " + name + " is not one F32 value");
    float v = 0.0f;
    std::memcpy(&v, t.data, sizeof v);
    return v;
}

using Pieces = std::map<std::string, const Tensor*>;  // suffix ("weight", "weight_scale", ...) -> tensor

// One layer's q_proj.* + gate_proj.* -> a single q_proj.* of twice the rows.
void emit_q_gate(int layer, const Pieces& q, const Pieces& gate, const ModelConfig& cfg, TensorMap& out,
                 std::vector<void*>& owned) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".self_attn.q_proj.";
    if (!q.contains("weight") || !gate.contains("weight") || q.size() != gate.size())
        throw std::runtime_error("muse_glimmer: layer " + std::to_string(layer) +
                                 " lacks q_proj or gate_proj tensors");
    for (const auto& [suffix, t] : q) {
        const auto g = gate.find(suffix);
        if (g == gate.end())
            throw std::runtime_error("muse_glimmer: gate_proj lacks " + prefix + suffix);
        if (suffix == "weight" || suffix == "weight_scale") {
            out.emplace(prefix + suffix, interleave_heads(*t, *g->second, cfg, prefix + suffix, owned));
            continue;
        }
        // The fused weight has one global scale: both halves must state the same.
        if (scalar_value(*t, prefix + suffix) != scalar_value(*g->second, prefix + suffix))
            throw std::runtime_error("muse_glimmer: " + prefix + suffix + " differs from gate_proj's");
        out.emplace(prefix + suffix, *t);
    }
}

void emit_qk_norms(const ModelConfig& cfg, TensorMap& out, std::vector<void*>& owned) {
    const int64_t hd = cfg.head_dim;
    float* v = own<float>(2 * static_cast<size_t>(hd), owned, "QK norms");
    for (int64_t i = 0; i < hd; ++i) {
        v[i] = cfg.qk_scale_factor;
        v[hd + i] = 1.0f;
    }
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string prefix = "model.layers." + std::to_string(l) + ".self_attn.";
        out.emplace(prefix + "q_norm.weight", f32_vector(v, hd));
        out.emplace(prefix + "k_norm.weight", f32_vector(v + hd, hd));
    }
}

// embed_tokens NVFP4: the scales move onto the weight's sidecars; place_embedding_on_host decodes it.
void attach_embedding_scales(TensorMap& out) {
    const std::string base = "model.embed_tokens.weight";
    const auto w = out.find(base), s = out.find(base + "_scale"), s2 = out.find(base + "_scale_2");
    if (w == out.end())
        throw std::runtime_error("muse_glimmer: no embed_tokens.weight");
    if (s == out.end() && s2 == out.end())
        return;  // a dense table
    if (s == out.end() || s2 == out.end() || w->second.ndim != 2 || s->second.ndim != 2 ||
        s->second.qtype != QType::FP8_E4M3 || s->second.shape[0] != w->second.shape[0] ||
        s->second.shape[1] * 8 != w->second.shape[1])
        throw std::runtime_error("muse_glimmer: embed_tokens is not an NVFP4 table with 16-wide groups");
    w->second.qtype = QType::NVFP4;
    w->second.scales = s->second.data;
    w->second.tensor_scale = scalar_value(s2->second, s2->first);
    out.erase(s);
    out.erase(base + "_scale_2");
}

// logits = cap * tanh(output_multiplier * z / cap): the multiplier folds into the head's global scale.
void fold_output_multiplier(const ModelConfig& cfg, TensorMap& out, std::vector<void*>& owned) {
    if (cfg.output_multiplier == 1.0f)
        return;
    const auto s2 = out.find("lm_head.weight_scale_2");
    if (s2 == out.end())
        throw std::runtime_error("muse_glimmer: output_multiplier needs an NVFP4 lm_head");
    float* v = own<float>(1, owned, "lm_head scale");
    *v = scalar_value(s2->second, s2->first) * cfg.output_multiplier;
    s2->second.data = v;
}

bool is_centered_norm(std::string_view rest) {
    static constexpr std::array<std::string_view, 4> kNorms = {"input_layernorm.weight",
                                                               "post_attention_layernorm.weight",
                                                               "pre_feedforward_layernorm.weight",
                                                               "post_feedforward_layernorm.weight"};
    for (const std::string_view n : kNorms)
        if (rest == n)
            return true;
    return false;
}

}  // namespace

void muse_glimmer_prepare_tensor_map(const ModelConfig& cfg, TensorMap& tensors, std::vector<void*>& owned) {
    constexpr std::string_view kLayers = "model.layers.";
    constexpr std::string_view kQ = "self_attn.q_proj.", kGate = "self_attn.gate_proj.";
    TensorMap out;
    out.reserve(tensors.size() + (2 * static_cast<size_t>(cfg.n_layers)));
    std::vector<Pieces> q(static_cast<size_t>(cfg.n_layers)), gate(static_cast<size_t>(cfg.n_layers));
    for (const auto& [raw, t] : tensors) {
        const std::string name = strip_wrapper_lm_prefix(raw);
        const size_t dot = name.starts_with(kLayers) ? name.find('.', kLayers.size()) : std::string::npos;
        if (dot == std::string::npos) {
            out.emplace(name, t);
            continue;
        }
        const int layer = parse_index(name.substr(kLayers.size(), dot - kLayers.size()));
        if (layer < 0 || layer >= cfg.n_layers)
            throw std::runtime_error("muse_glimmer: tensor " + name + " names no declared layer");
        const std::string_view rest = std::string_view(name).substr(dot + 1);
        if (rest.starts_with(kQ))
            q[static_cast<size_t>(layer)].emplace(rest.substr(kQ.size()), &t);
        else if (rest.starts_with(kGate))
            gate[static_cast<size_t>(layer)].emplace(rest.substr(kGate.size()), &t);
        else
            out.emplace(name, is_centered_norm(rest) ? centered_norm(t, cfg, name, owned) : t);
    }
    for (int l = 0; l < cfg.n_layers; ++l)
        emit_q_gate(l, q[static_cast<size_t>(l)], gate[static_cast<size_t>(l)], cfg, out, owned);
    emit_qk_norms(cfg, out, owned);
    attach_embedding_scales(out);
    fold_output_multiplier(cfg, out, owned);
    IMP_LOG_INFO("muse_glimmer: %d layers with q_proj | gate_proj interleaved per head, block norms as 1 + W",
                 cfg.n_layers);
    tensors.swap(out);
}

}  // namespace imp
