#include "model/model_profile.h"

#include "model/model.h"

namespace imp {

namespace {
// BF16 q/k/v/o decode from the I8B32 copy (B-137, docs/audit/PERF_LOG.md): Gemma-4-26B-A4B NVFP4 216.6 ->
// 245.6 tok/s, top-1 99.33 %; all-BF16 E4B 136.7 -> 147.0, top-1 99.75 %; Nemotron-3-Nano NVFP4 399.4 ->
// 411.1, top-1 99.22 % (its FP8 per-row copy failed at 98.55 %).
bool i8_attn_proj_auto(bool is_gemma4, const ModelConfig& cfg) {
    return is_gemma4 || (cfg.arch == ModelArch::NEMOTRON_H_MOE && cfg.is_nvfp4_prequant);
}
// The dense FFN trio from the I8B32 copy too, 16-bit Gemma-4 only: E4B (q/k/v/o already i8) decode 149.8 ->
// 212.1 tok/s, top-1 99.63 %. Gemma-4-26B NVFP4 keeps its FP8 FFN copy: i8 there gave top-1 98.92 %, 245.0
// vs 255.9 tok/s.
bool i8_ffn_proj_auto(bool is_gemma4, const ModelConfig& cfg) { return is_gemma4 && !cfg.is_nvfp4_prequant; }
// FP8 per-row decode sidecars. Gemma-4 NVFP4 FFN (26B-A4B leaves the dense MLP BF16): decode +7.0 %, top-1
// 99.06 %, not the all-BF16 E4B (top-1 98.25 %, B-141). Flash-Next q/k/v/o: decode 143.50 -> 149.87 tok/s,
// decode-path PPL 5.0246 -> 5.0285.
bool fp8_ffn_proj_auto(bool is_gemma4, const ModelConfig& cfg) { return is_gemma4 && cfg.is_nvfp4_prequant; }
bool fp8_attn_proj_full(bool is_gpt_oss, const ModelConfig& cfg) {
    return is_gpt_oss || cfg.arch == ModelArch::QWEN4_EXP;
}
}  // namespace

ModelProfile derive_model_profile(const Model& model, const ModelConfig& cfg) {
    ModelProfile p;

    p.is_moe = cfg.n_experts > 0;
    p.is_dense = !p.is_moe;

    // Recurrent / hybrid classification: scan the layers ONCE here (the ≥6 sites
    // that re-derive this — init/init_resolver, engine_kv_cache_init,
    // vram_budget, engine_weight_upload — read these flags instead).
    bool any_gdn = false, any_ssm = false, any_attn = false, any_pure_ssm = false, any_hc = false;
    const int n = model.n_layers();
    for (int i = 0; i < n; i++) {
        const auto& L = model.layer(i);
        const bool has_gdn = L.gdn_gate.data != nullptr;
        const bool has_ssm = L.ssm_in.data != nullptr;
        if (has_gdn)
            any_gdn = true;
        if (has_ssm)
            any_ssm = true;
        if (has_ssm && !has_gdn)
            any_pure_ssm = true;
        if (L.wq.data != nullptr)
            any_attn = true;
        if (L.hc_attn_norm.data != nullptr)
            any_hc = true;
    }
    p.gated_residual = any_hc;
    // NVFP4-prequant checkpoints get the contiguous native NVFP4 expert cache
    // (pre_dequant_phase3_moe.cpp keys the cache build on this same flag), so
    // batched multi-token MoE forwards read quantized weights directly.
    p.moe_experts_nvfp4 = p.is_moe && cfg.is_nvfp4_prequant;
    p.is_gdn = any_gdn;
    p.is_ssm = any_ssm;
    p.has_pure_ssm = any_pure_ssm;
    p.is_hybrid = (any_gdn || any_ssm) && any_attn;

    // Architecture identity: the single mapping from the arch enum to the
    // kernel/norm-selection booleans the executors read.
    p.is_gemma3 = cfg.arch == ModelArch::GEMMA3;
    p.is_llama4 = cfg.arch == ModelArch::LLAMA4;
    const bool is_gemma4 = cfg.arch == ModelArch::GEMMA4;
    const bool is_gpt_oss = cfg.arch == ModelArch::GPT_OSS;

    p.sandwich_norms = is_gemma4;
    p.fp32_residual_norms = is_gemma4;
    p.sanitize_ffn_fp16 = is_gemma4;
    p.scaled_router_norm = is_gemma4;
    p.router_bias_is_expert_scale = is_gemma4;
    p.expert_out_scale = is_gemma4;
    p.per_layer_head_shapes = is_gemma4;
    p.k_as_v_without_wv = is_gemma4;
    p.v_rmsnorm = is_gemma4;
    p.rope_full_head_dim = is_gemma4;
    p.unit_softmax_scale = is_gemma4;
    p.outlier_sensitive_logits = is_gemma4;
    p.fp8_ffn_proj_auto = fp8_ffn_proj_auto(is_gemma4, cfg);
    p.i8_attn_proj_auto = i8_attn_proj_auto(is_gemma4, cfg);
    p.i8_ffn_proj_auto = i8_ffn_proj_auto(is_gemma4, cfg);

    p.learned_attn_sinks = is_gpt_oss || cfg.arch == ModelArch::FLINT;
    p.swa_snapshot_default_mb = cfg.arch == ModelArch::FLINT          ? 256
                                : cfg.arch == ModelArch::MUSE_GLIMMER ? 512
                                                                      : 0;
    p.moe_expert_bias_glu = is_gpt_oss;
    p.moe_router_logit_bias = is_gpt_oss;
    p.experts_convert_at_predequant = is_gpt_oss;
    p.fp8_attn_proj_full = fp8_attn_proj_full(is_gpt_oss, cfg);
    p.residual_rescale_in_scales = is_gpt_oss;

    p.deny_cublas_fp16_acc = p.is_gemma3 || is_gemma4 || is_gpt_oss;
    p.is_encoder = cfg.arch == ModelArch::NOMIC_BERT;

    // Attention variant: MLA and NoPE are mutually exclusive with SWA patterns. MLA checked
    // first (DeepSeek-V2/V3 has neither SWA nor rope_attn_disabled); NoPE wins over SWA
    // (Nemotron-H has no arch SWA). SWA variants gate on populated swa_layers, same as the
    // old inline checks.
    if (cfg.is_mla())
        p.attn_variant = ModelProfile::AttnVariant::MLA;
    else if (cfg.rope_attn_disabled)
        p.attn_variant = ModelProfile::AttnVariant::NOPE;
    else if (is_gemma4 && !cfg.swa_layers.empty())
        p.attn_variant = ModelProfile::AttnVariant::GEMMA4_SWA;
    else if ((is_gpt_oss || cfg.arch == ModelArch::COHERE2 || cfg.arch == ModelArch::FLINT ||
              cfg.arch == ModelArch::MUSE_GLIMMER) &&
             !cfg.swa_layers.empty())
        p.attn_variant = ModelProfile::AttnVariant::GPTOSS_SWA;
    else
        p.attn_variant = ModelProfile::AttnVariant::STANDARD;

    return p;
}

int layer_swa_window(const ModelConfig& cfg, const ModelProfile& prof, int layer) {
    if (cfg.sliding_window <= 0)
        return 0;
    switch (prof.attn_variant) {
        case ModelProfile::AttnVariant::GEMMA4_SWA:
        case ModelProfile::AttnVariant::GPTOSS_SWA: {
            // Per-layer SWA mask in cfg.swa_layers (1 = sliding, 0 = global).
            bool is_swa = (layer < static_cast<int>(cfg.swa_layers.size()) && cfg.swa_layers[layer]);
            return is_swa ? cfg.sliding_window : 0;
        }
        case ModelProfile::AttnVariant::MLA:
        case ModelProfile::AttnVariant::NOPE:
            return 0;
        case ModelProfile::AttnVariant::STANDARD:
            break;
    }
    if (cfg.sliding_window_pattern > 0) {
        // Gemma-3: every sliding_window_pattern-th layer is global.
        bool is_global = (layer % cfg.sliding_window_pattern) == (cfg.sliding_window_pattern - 1);
        return is_global ? 0 : cfg.sliding_window;
    }
    // Plain sliding_window (Mistral/Qwen3 style): every layer is windowed.
    return cfg.sliding_window;
}

}  // namespace imp
