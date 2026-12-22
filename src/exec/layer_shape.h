#pragma once

// Layer-shape predicates on a TransformerLayer's weights, shared by GraphExecutor and its components.

#include "compute/mla_latent_shape.h"
#include "model/model_config.h"

namespace imp {

// Olmo-3 block: no pre-norms, h += post_attn_norm(attn(h)); h += post_ffn_norm(mlp(h)).
[[nodiscard]] inline bool post_norm_only(const TransformerLayer& ly) {
    return ly.attn_norm.data == nullptr && ly.ffn_norm.data == nullptr && ly.post_attn_norm.data != nullptr &&
           ly.post_ffn_norm.data != nullptr;
}
[[nodiscard]] inline MlaLatentShape mla_shape_of(const ModelConfig& cfg) {
    return {.n_heads = cfg.n_heads,
            .rope_dim = cfg.qk_rope_head_dim,
            .nope_dim = cfg.qk_nope_head_dim,
            .v_dim = cfg.v_head_dim,
            .kv_lora = cfg.kv_lora_rank};
}

// post_attn_norm applied to the attention output (Gemma sandwich, Olmo-3), not as the FFN input norm.
[[nodiscard]] inline bool attn_post_norm(const TransformerLayer& ly) {
    return ly.post_attn_norm.data != nullptr && (ly.ffn_norm.data != nullptr || post_norm_only(ly));
}

// Model-wide layer facts GraphExecutor::init derives from the layer list; workspace sizing and the phase
// carvers read them. Per-layer kinds stay the predicates below: Model::expand_loop grows the list after init.
struct LayerFacts {
    bool has_moe = false;
    bool has_ssm = false;
    bool has_gdn = false;  // set after the hybrid max_tokens cap read it as false (init order, AUDIT B18)
    bool has_dense_ffn = false;
    int max_expert_eff = 0;  // widest packed expert FFN; may differ from cfg.expert_d_ff
    int ssm_z_cols = 0;      // exec_ssm_z_cols, cached: configure_ssm_workspace runs per recurrent layer
};

// Mixer and FFN kind of a layer, evaluated on the live layer list.
[[nodiscard]] inline bool layer_is_attention(const TransformerLayer& ly) { return ly.wq.data != nullptr; }
[[nodiscard]] inline bool layer_is_ssm(const TransformerLayer& ly) { return ly.ssm_in.data != nullptr; }
[[nodiscard]] inline bool layer_is_gdn(const TransformerLayer& ly) { return ly.gdn_gate.data != nullptr; }
[[nodiscard]] inline bool layer_is_moe(const TransformerLayer& ly) { return ly.moe_gate.data != nullptr; }
[[nodiscard]] inline bool layer_is_dense_ffn(const TransformerLayer& ly) {
    return ly.w_up.data != nullptr && ly.moe_gate.data == nullptr;
}

// Pre-FFN norm weight; Qwen3.5+ carries post_attn_norm instead of ffn_norm; null = identity.
[[nodiscard]] inline const Tensor& ffn_norm_weight(const TransformerLayer& ly) {
    if (ly.ffn_norm.data != nullptr || post_norm_only(ly))
        return ly.ffn_norm;
    return ly.post_attn_norm.data != nullptr ? ly.post_attn_norm : ly.attn_norm;
}

}  // namespace imp
