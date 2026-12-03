#pragma once

// Layer-shape predicates on a TransformerLayer's weights, shared by GraphExecutor and its components.

#include "model/model_config.h"

namespace imp {

// Olmo-3 block: no pre-norms, h += post_attn_norm(attn(h)); h += post_ffn_norm(mlp(h)).
[[nodiscard]] inline bool post_norm_only(const TransformerLayer& ly) {
    return ly.attn_norm.data == nullptr && ly.ffn_norm.data == nullptr && ly.post_attn_norm.data != nullptr &&
           ly.post_ffn_norm.data != nullptr;
}
// post_attn_norm applied to the attention output (Gemma sandwich, Olmo-3), not as the FFN input norm.
[[nodiscard]] inline bool attn_post_norm(const TransformerLayer& ly) {
    return ly.post_attn_norm.data != nullptr && (ly.ffn_norm.data != nullptr || post_norm_only(ly));
}

// Mixer and FFN kind of a layer (GraphExecutor::layer_has_* reads these).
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
