#pragma once

// LoRA adapter (PEFT format) for runtime low-rank deltas (#522). Design: NO weight
// patching; the adapter contributes an activation-path delta
// y += (alpha/r) * (x . A^T) . B^T per adapted projection, quant-path-agnostic by
// construction; hot-swap = swapping the adapter pointer (plus a decode-graph
// re-capture).
// Loads HF PEFT dirs: adapter_config.json (r, lora_alpha, use_rslora, target_modules),
// adapter_model.safetensors (...layers.N.<proj>.lora_{A,B}.weight). A is [r,K], B is
// [N,r]; F32/F16/BF16 accepted, stored F16 on device.

#include "memory/device_owned.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <utility>

namespace imp {

// GDN_*: Qwen3.5 / 3.8 linear_attn.{in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj}.
enum class LoraProj : uint8_t {
    Q = 0,
    K,
    V,
    O,
    GATE,
    UP,
    DOWN,
    GDN_QKV,
    GDN_Z,
    GDN_B,
    GDN_A,
    GDN_OUT,
    COUNT
};

struct LoraWeights {
    void* A = nullptr;  // device F16 [r, K]
    void* B = nullptr;  // device F16 [N, r]
    int r = 0;
    int K = 0;
    int N = 0;
};

// Base-model widths an adapter's declared shapes are held against at load
// (AUDIT_ARCH_2026 F1-6): K is read from the projection input, N is written
// to its output, so a wrong pair is an out-of-bounds kernel, not a bad answer.
struct LoraDims {
    int d_model = 0;  // input of q/k/v/gate/up, output of o/down
    int q_out = 0;    // n_heads * head_dim
    int kv_out = 0;   // n_kv_heads * head_dim
    int d_ff = 0;     // dense FFN width; 0 = the model has no dense FFN
    // q_proj rows when they carry a per-head output gate (Qwen3.5: 12288 = 24 x [q 256 | gate 256]);
    // 0 = q_out. The delta lands on the projection output before the q / gate split.
    int q_proj_out = 0;
    int gdn_qkv = 0;    // GDN in_proj_qkv rows (conv channels, 10240); 0 = no GDN layers
    int gdn_inner = 0;  // GDN in_proj_z rows and out_proj input (6144)
    int gdn_heads = 0;  // GDN in_proj_b / in_proj_a rows (48)
};

// Expected [K, N] of one projection's adapter; false when the model has no
// such projection (an FFN target on a model without a dense FFN).
[[nodiscard]] inline bool lora_proj_expected(LoraProj p, const LoraDims& d, int* K, int* N) {
    switch (p) {
        case LoraProj::Q:
            *K = d.d_model, *N = d.q_proj_out > 0 ? d.q_proj_out : d.q_out;
            return true;
        case LoraProj::K:
        case LoraProj::V:
            *K = d.d_model, *N = d.kv_out;
            return true;
        case LoraProj::O:
            *K = d.q_out, *N = d.d_model;
            return true;
        case LoraProj::GATE:
        case LoraProj::UP:
            *K = d.d_model, *N = d.d_ff;
            return d.d_ff > 0;
        case LoraProj::DOWN:
            *K = d.d_ff, *N = d.d_model;
            return d.d_ff > 0;
        case LoraProj::GDN_QKV:
            *K = d.d_model, *N = d.gdn_qkv;
            return d.gdn_qkv > 0;
        case LoraProj::GDN_Z:
            *K = d.d_model, *N = d.gdn_inner;
            return d.gdn_inner > 0;
        case LoraProj::GDN_B:
        case LoraProj::GDN_A:
            *K = d.d_model, *N = d.gdn_heads;
            return d.gdn_heads > 0;
        case LoraProj::GDN_OUT:
            *K = d.gdn_inner, *N = d.d_model;
            return d.gdn_inner > 0;
        default:
            return false;
    }
}

// PEFT key "...layers.{i}.<proj>.lora_{A,B}..." -> (layer, proj, is_A); false for keys that
// are not per-layer pairs. A malformed i ("x", "3x", overflow) yields layer -1: load() refuses.
// <proj>: self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj, linear_attn.{in_proj_qkv,in_proj_z,
// in_proj_b,in_proj_a,out_proj}, Inkling attn.{wq_du,wk_dv,wv_dv,wo_ud}.
[[nodiscard]] bool lora_parse_key(const std::string& key, int* layer, LoraProj* proj, bool* is_A);

[[nodiscard]] constexpr uint16_t lora_proj_bit(LoraProj p) {
    return static_cast<uint16_t>(1u << std::to_underlying(p));
}

// The projections a forward applies an adapter to. strict: a lora tensor outside them refuses the
// load (Inkling); otherwise an unmapped tensor is skipped with a WARN (#522 v1).
struct LoraTargets {
    uint16_t mask = 0x0FFF;  // every LoraProj
    bool strict = false;
};

// Why load() refuses this safetensors key under t; empty = loaded, skipped or not a lora tensor.
[[nodiscard]] std::string lora_key_refusal(const std::string& key, const LoraTargets& t);

// One adapter tensor as the safetensors header declares it; offsets are relative to the payload.
struct LoraTensorRef {
    std::string key;
    int layer = -1;
    LoraProj proj{};
    bool is_A = false;
    std::string dtype;
    int64_t rows = 0, cols = 0;
    uint64_t off0 = 0, off1 = 0;
};

// Every header check of load(), before one payload byte is read (AUDIT_SURFACES S-4): >= 1 per-layer
// lora_A/lora_B tensor, dtype x shape == declared bytes, inside payload_bytes, sum <= payload_bytes.
// "" = ok and `out` holds the tensors to read; else the refusal.
[[nodiscard]] std::string lora_plan_tensors(const std::string& header_json, uint64_t payload_bytes,
                                            int n_layers, const LoraTargets& t,
                                            std::vector<LoraTensorRef>* out);

class LoraAdapter {
public:
    LoraAdapter() = default;
    ~LoraAdapter();
    LoraAdapter(const LoraAdapter&) = delete;
    LoraAdapter& operator=(const LoraAdapter&) = delete;

    // Load a PEFT adapter directory (or a bare .safetensors file, in which
    // case alpha/r fall back to the tensor shapes with scale=1). Returns
    // false with a logged reason on any parse/shape problem.
    [[nodiscard]] bool load(const std::string& path, int n_layers);
    // Built in code instead of loaded (Looped Qwen3.8 folds its own pairs): n_layers empty slots at
    // scale 1, then one F32 pair per call (A [r, K], B [N, r], uploaded F16). False on a bad pair.
    void init_empty(int n_layers, std::string name);
    [[nodiscard]] bool add_f32(int layer, LoraProj p, const float* A, const float* B, int r, int K, int N);
    // Non-owning union of other adapters (exec/steering/lora_batch_device.h, roadmap row 129): view_set
    // points (layer, p) at another adapter's device pair; the largest rank wins. No device memory.
    void view_reset(int n_layers);
    void view_set(int layer, LoraProj p, const LoraWeights& w);
    // Before load(): a key lora_key_refusal names under t refuses the load before any device upload.
    void set_targets(const LoraTargets& t) { targets_ = t; }
    // Every loaded pair must match the base model's widths; `why` names the
    // first mismatch. Call after load(), before the adapter can be selected.
    [[nodiscard]] bool check_dims(const LoraDims& d, std::string* why) const;

    const LoraWeights* get(int layer, LoraProj p) const {
        if (layer < 0 || layer >= static_cast<int>(layers_.size()))
            return nullptr;
        const LoraWeights& w = layers_[layer].proj[static_cast<int>(p)];
        return (w.A && w.B) ? &w : nullptr;
    }
    bool has_qkv(int layer) const {
        return get(layer, LoraProj::Q) || get(layer, LoraProj::K) || get(layer, LoraProj::V);
    }
    bool has_any() const { return n_tensors_ > 0; }
    float scale() const { return scale_; }
    int max_rank() const { return max_rank_; }
    const std::string& name() const { return name_; }
    // Payload bytes the last load() read from disk: only the planned tensors' ranges (S-4).
    uint64_t payload_bytes_read() const { return payload_bytes_read_; }

private:
    struct LayerSlots {
        LoraWeights proj[std::to_underlying(LoraProj::COUNT)];
    };
    std::vector<LayerSlots> layers_;
    std::vector<DeviceOwned<void>> device_allocs_;  // plain family, released in ~LoraAdapter
    LoraTargets targets_;
    float scale_ = 1.0f;
    int max_rank_ = 0;
    int n_tensors_ = 0;
    uint64_t payload_bytes_read_ = 0;
    std::string name_;
};

}  // namespace imp
