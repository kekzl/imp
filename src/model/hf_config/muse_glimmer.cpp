#include "core/logging.h"
#include "model/hf_config_hooks.h"
#include "model/json_util.h"
#include "model/model_config.h"

#include <cmath>
#include <string>

namespace imp {

namespace {

// layer_types (sliding window or full attention) and layer_rope_theta (0 = NoPE, else rope_theta).
bool parse_layer_map(const JValue& eff, ModelConfig& cfg, int& n_swa, int& n_nope) {
    const JValue* lt = jobj_find(eff, "layer_types");
    const JValue* th = jobj_find(eff, "layer_rope_theta");
    const size_t n = static_cast<size_t>(cfg.n_layers);
    if (!lt || lt->type != JType::ARRAY || lt->arr.size() != n || !th || th->type != JType::ARRAY ||
        th->arr.size() != n) {
        IMP_LOG_ERROR("config.json: Muse Glimmer needs layer_types and layer_rope_theta for all %d layers",
                      cfg.n_layers);
        return false;
    }
    cfg.swa_layers.assign(n, 0);
    cfg.nope_layers.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const std::string& type = lt->arr[i].str_val;
        const float theta = th->arr[i].type == JType::NUMBER ? static_cast<float>(th->arr[i].num_val) : -1.0f;
        if (type != "sliding_attention" && type != "full_attention") {
            IMP_LOG_ERROR("config.json: Muse Glimmer layer %zu has layer_types \"%s\"", i, type.c_str());
            return false;
        }
        if (theta != 0.0f && theta != cfg.rope_theta) {
            IMP_LOG_ERROR("config.json: Muse Glimmer layer_rope_theta[%zu]=%g is neither 0 nor rope_theta %g",
                          i, theta, cfg.rope_theta);
            return false;
        }
        cfg.swa_layers[i] = type == "sliding_attention" ? 1 : 0;
        cfg.nope_layers[i] = theta == 0.0f ? 1 : 0;
        n_swa += cfg.swa_layers[i];
        n_nope += cfg.nope_layers[i];
    }
    if (n_swa > 0 && cfg.sliding_window <= 0) {
        IMP_LOG_ERROR("config.json: Muse Glimmer has %d sliding layers but no sliding_window", n_swa);
        return false;
    }
    return true;
}

}  // namespace

// Muse Glimmer 1.5 text model (HF modeling_muse_glimmer.py): Gemma-3 sandwich block with post_norm_eps on the
// two output norms, attention output gate, weightless QK-norm (Q x qk_scale_factor), embedding RMS norm,
// logits = cap * tanh(output_multiplier * z / cap).
bool parse_muse_glimmer_config(const JValue& /*root*/, const JValue& eff, ModelConfig& cfg) {
    int n_swa = 0, n_nope = 0;
    if (!parse_layer_map(eff, cfg, n_swa, n_nope))
        return false;
    cfg.qk_scale_factor = 1.0f;
    jobj_opt_float(eff, "qk_scale_factor", cfg.qk_scale_factor);
    jobj_opt_float(eff, "output_multiplier", cfg.output_multiplier);
    jobj_opt_float(eff, "post_norm_eps", cfg.post_norm_eps);
    cfg.embed_rms_norm_eps = cfg.rms_norm_eps;
    for (const float v :
         {cfg.qk_scale_factor, cfg.output_multiplier, cfg.post_norm_eps, cfg.embed_rms_norm_eps}) {
        if (!std::isfinite(v) || v <= 0.0f) {
            IMP_LOG_ERROR(
                "config.json: Muse Glimmer qk_scale_factor %g, output_multiplier %g, post_norm_eps %g, "
                "rms_norm_eps %g must be positive",
                cfg.qk_scale_factor, cfg.output_multiplier, cfg.post_norm_eps, cfg.embed_rms_norm_eps);
            return false;
        }
    }
    IMP_LOG_INFO(
        "  Muse Glimmer: %d SWA + %d full layers, window %d, %d NoPE layers, qk scale %.4g, logits x %.6g, "
        "softcap %.4g, post-norm eps %.1e",
        n_swa, cfg.n_layers - n_swa, cfg.sliding_window, n_nope, cfg.qk_scale_factor, cfg.output_multiplier,
        cfg.final_logit_softcap, cfg.post_norm_eps);
    return true;
}

}  // namespace imp
