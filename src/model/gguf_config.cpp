// STATUS: LEGACY/MAINTENANCE MODE (see gguf_loader.cpp). GGUF metadata -> ModelConfig, split out of
// load_gguf in call order; every step reads the arch-prefixed key first, then the bare one.

#include "core/logging.h"
#include "model/gguf_loader_internal.h"
#include "model/model_arch.h"
#include "model/model_limits.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace imp {

namespace {

// Metadata lookup with the arch prefix: "<arch>.<key>", then "<key>".
struct GgufMeta {
    const std::unordered_map<std::string, GGUFValue>& md;
    const std::string& arch;

    const GGUFValue* find(const std::string& key) const {
        auto it = md.find(arch + "." + key);
        if (it == md.end())
            it = md.find(key);
        return it == md.end() ? nullptr : &it->second;
    }
    uint64_t u(const std::string& key, uint64_t def = 0) const {
        const GGUFValue* v = find(key);
        return v ? val_uint(*v) : def;
    }
    double f(const std::string& key, double def = 0.0) const {
        const GGUFValue* v = find(key);
        return v ? val_float(*v) : def;
    }
};

// general.architecture ("llama" when absent) -> cfg.arch; throws for an arch GGUF cannot serve.
std::string gguf_resolve_arch(ModelConfig& cfg, const std::unordered_map<std::string, GGUFValue>& metadata) {
    auto it_arch = metadata.find("general.architecture");
    std::string arch_str = (it_arch != metadata.end()) ? it_arch->second.str_val : "llama";
    cfg.arch = parse_model_arch(arch_str);

    // Encoder-only models (BERT-family, e.g. nomic-bert) fall through to the decoder path and
    // hit a CUDA IMA on first request (#818) if not rejected at load. nomic-bert has a dedicated
    // encoder path (#836); other encoder archs stay rejected until implemented.
    if (is_encoder_only_arch(arch_str) && cfg.arch != ModelArch::NOMIC_BERT) {
        throw std::runtime_error("encoder-only architecture '" + arch_str +
                                 "' is not supported (imp runs causal decoder LMs; "
                                 "embedding encoders need pooling support — only "
                                 "nomic-bert is wired, #836)");
    }
    // SafeTensors-only archs (8): the refusal text is the row's gguf column in kArchRegistry (model.cpp).
    if (const char* why = gguf_refusal(cfg.arch))
        throw std::runtime_error(why);

    IMP_LOG_INFO("Architecture: %s -> %s", arch_str.c_str(), model_arch_name(cfg.arch));
    return arch_str;
}

// Decoder layer count and Granite multipliers, validated before anything is sized from them.
bool gguf_read_layer_count(ModelConfig& cfg, const GgufMeta& meta) {
    // block_count includes the MTP (nextn) blocks after the decoder stack; run as a decoder
    // layer, Qwen3.8-27B UD-Q4_K_M read PPL 4.94 vs 4.32 in llama.cpp.
    const uint64_t block_count = meta.u("block_count");
    const uint64_t decoder_layers = gguf_decoder_layers(block_count, meta.u("nextn_predict_layers", 0));
    if (decoder_layers != block_count)
        IMP_LOG_INFO("GGUF: %llu MTP (nextn) block(s) after the decoder stack not run: %llu decoder layers",
                     static_cast<unsigned long long>(block_count - decoder_layers),
                     static_cast<unsigned long long>(decoder_layers));
    cfg.n_layers = static_cast<int>(decoder_layers);
    // #2412, before the validator below
    set_granite_multipliers_gguf(cfg, [&meta](const std::string& k, double d) { return meta.f(k, d); });
    // block_count is the file's claim about itself; capped here before per-layer arrays
    // (swa_layers, head_dim_per_layer) are sized from it. Expert count gets the same check
    // once read, before anything is sized from it.
    std::string dim_err;
    if (!validate_declared_dimensions(cfg, &dim_err)) {
        IMP_LOG_ERROR("GGUF: %s", dim_err.c_str());
        return false;
    }
    return true;
}

void gguf_read_core_dims(ModelConfig& cfg, const GgufMeta& meta) {
    cfg.d_model = static_cast<int>(meta.u("embedding_length"));
    cfg.d_ff = static_cast<int>(meta.u("feed_forward_length"));
    cfg.n_heads = static_cast<int>(meta.u("attention.head_count"));
    cfg.n_kv_heads = static_cast<int>(meta.u("attention.head_count_kv", cfg.n_heads));
    cfg.head_dim = static_cast<int>(meta.u("attention.key_length", 0));
    if (cfg.head_dim == 0 && cfg.n_heads > 0) {
        cfg.head_dim = cfg.d_model / cfg.n_heads;
    }
    cfg.max_seq_len = static_cast<int>(meta.u("context_length", 4096));
    cfg.vocab_size = static_cast<int>(meta.u("vocab_size", 0));
    cfg.rope_theta = static_cast<float>(meta.f("rope.freq_base", 10000.0));
    cfg.rms_norm_eps = static_cast<float>(meta.f("attention.layer_norm_rms_epsilon", 1e-5));

    // RoPE frequency scaling (linear: divide frequencies by factor)
    cfg.rope_freq_scale = static_cast<float>(meta.f("rope.scaling.factor", 1.0));
    // Fallback: try legacy key
    if (cfg.rope_freq_scale == 1.0f) {
        float legacy_scale = static_cast<float>(meta.f("rope.scale_linear", 0.0));
        if (legacy_scale > 0.0f)
            cfg.rope_freq_scale = legacy_scale;
    }
}

// LongRoPE per-dimension frequency scaling (Phi-4)
void gguf_read_longrope(ModelConfig& cfg, const GgufMeta& meta) {
    if (const GGUFValue* sf = meta.find("rope.scaling.short_factor"))
        cfg.rope_short_factor = sf->float_array;
    if (const GGUFValue* lf = meta.find("rope.scaling.long_factor"))
        cfg.rope_long_factor = lf->float_array;

    cfg.rope_scaling_orig_max_pos = static_cast<int>(
        meta.u("rope.scaling.original_max_position_embeddings", 0));

    IMP_LOG_INFO("LongRoPE: short_factor[%zu], long_factor[%zu], orig_max_pos=%d",
                 cfg.rope_short_factor.size(), cfg.rope_long_factor.size(), cfg.rope_scaling_orig_max_pos);
}

// YaRN / Dynamic NTK RoPE scaling
void gguf_read_rope_scaling(ModelConfig& cfg, const GgufMeta& meta) {
    std::string rope_type_str;
    const GGUFValue* type_v = meta.find("rope.scaling.type");
    if (type_v && type_v->type == GGUFValueType::STRING)
        rope_type_str = type_v->str_val;

    cfg.rope_n_ctx_orig = static_cast<int>(meta.u("rope.scaling.original_context_length", 0));
    cfg.yarn_beta_fast = static_cast<float>(meta.f("rope.scaling.yarn_beta_fast", 32.0));
    cfg.yarn_beta_slow = static_cast<float>(meta.f("rope.scaling.yarn_beta_slow", 1.0));
    cfg.yarn_attn_factor = static_cast<float>(meta.f("rope.scaling.yarn_attn_factor", 1.0));
    // Also try the generic attn_factor key
    if (cfg.yarn_attn_factor == 1.0f)
        cfg.yarn_attn_factor = static_cast<float>(meta.f("rope.scaling.attn_factor", 1.0));

    float yarn_ext = static_cast<float>(meta.f("rope.scaling.yarn_ext_factor", -1.0));
    if (rope_type_str == "yarn") {
        cfg.yarn_ext_factor = (yarn_ext < 0.0f) ? 1.0f : yarn_ext;
    } else {
        cfg.yarn_ext_factor = (yarn_ext < 0.0f) ? 0.0f : yarn_ext;
    }

    if (rope_type_str == "longrope")
        gguf_read_longrope(cfg, meta);

    // yarn_log_multiplier, temperature_scale (#2411)
    set_yarn_extras_gguf(cfg, [&meta](const std::string& k, double d) { return meta.f(k, d); });
}

// Gemma-specific: per-layer sliding window and local RoPE (metadata-dependent)
// Note: embed_scale, ffn_activation, norm_placement are set by apply_arch_defaults().
void gguf_read_gemma_swa(ModelConfig& cfg, const GgufMeta& meta) {
    // Per-layer sliding window pattern: every Nth layer is global (no window)
    // Gemma-3 uses pattern=6 (5 local + 1 global)
    cfg.sliding_window_pattern = static_cast<int>(meta.u("attention.sliding_window_pattern", 0));
    if (cfg.sliding_window_pattern == 0 && meta.arch == "gemma3") {
        cfg.sliding_window_pattern = 6;  // Gemma-3 default: 5 local + 1 global
    }

    // Local RoPE theta (used for sliding window layers; global layers use rope_theta)
    cfg.rope_local_theta = static_cast<float>(meta.f("rope.local.freq_base", 0.0));
    if (cfg.rope_local_theta == 0.0f && cfg.sliding_window_pattern > 0) {
        cfg.rope_local_theta = 10000.0f;  // Gemma-3 default local theta
    }
}

// Gemma 4 per-layer SWA bool array: 1 = sliding-window attention, 0 = full/global attention.
void gguf_read_gemma4_swa_layers(ModelConfig& cfg, const GgufMeta& meta) {
    const GGUFValue* pattern = meta.find("attention.sliding_window_pattern");
    if (pattern && !pattern->int_array.empty()) {
        cfg.swa_layers.reserve(pattern->int_array.size());
        for (auto v : pattern->int_array)
            cfg.swa_layers.push_back(v ? 1 : 0);
    }
    // Default: 5:1 SWA:full pattern (matches google/gemma-4-26B-A4B-it)
    if (cfg.swa_layers.empty()) {
        cfg.swa_layers.resize(cfg.n_layers, 0);
        for (int i = 0; i < cfg.n_layers; i++)
            cfg.swa_layers[i] = ((i % 6) == 5) ? 0 : 1;  // every 6th is full
    }
}

// Gemma 4 per-layer head_dim from swa_layers (key_length / key_length_swa); scalar head_dim = max.
void gguf_gemma4_head_dims(ModelConfig& cfg, int key_len, int key_len_swa) {
    // Build per-layer head_dim and n_kv_heads from swa_layers.
    // The GGUF may already supply per-layer arrays for head_count_kv; if not,
    // we derive from swa_layers using key_length / key_length_swa.
    if (cfg.head_dim_per_layer.empty() && key_len > 0 && key_len_swa > 0) {
        cfg.head_dim_per_layer.resize(cfg.n_layers);
        // swa_layers has the FILE's array length when the pattern key is
        // present; a layer past it is full attention, like every other
        // reader of this array (executor_attention.cu, model_profile.cpp).
        for (int i = 0; i < cfg.n_layers; i++) {
            const bool swa = static_cast<size_t>(i) < cfg.swa_layers.size() && cfg.swa_layers[i];
            cfg.head_dim_per_layer[i] = swa ? key_len_swa : key_len;
        }
    }
    // scalar head_dim = max for buffer sizing
    if (!cfg.head_dim_per_layer.empty()) {
        int max_hd = 0;
        for (int v : cfg.head_dim_per_layer)
            max_hd = std::max(max_hd, v);
        cfg.head_dim = max_hd;
        IMP_LOG_INFO("Gemma 4 per-layer head_dim: max=%d", max_hd);
    }
}

// Gemma 4: per-layer SWA pattern (array), SWA-specific head dims, RoPE base.
void gguf_read_gemma4(ModelConfig& cfg, const GgufMeta& meta) {
    gguf_read_gemma4_swa_layers(cfg, meta);

    // SWA-specific attention dims (full attention uses key_length/value_length)
    int key_len = static_cast<int>(meta.u("attention.key_length", 0));
    int val_len = static_cast<int>(meta.u("attention.value_length", 0));
    int key_len_swa = static_cast<int>(meta.u("attention.key_length_swa", key_len));
    int val_len_swa = static_cast<int>(meta.u("attention.value_length_swa", val_len));
    (void)val_len;
    (void)val_len_swa;  // V head_dim assumed == K head_dim

    cfg.sliding_window = static_cast<int>(meta.u("attention.sliding_window", 0));
    cfg.rope_local_theta = static_cast<float>(meta.f("rope.freq_base_swa", 0.0));
    if (cfg.rope_local_theta == 0.0f)
        cfg.rope_local_theta = 10000.0f;
    cfg.rope_theta_swa = cfg.rope_local_theta;

    gguf_gemma4_head_dims(cfg, key_len, key_len_swa);

    IMP_LOG_INFO("Gemma 4: SWA layers=%zu (of %d), rope_theta_swa=%.0f, key_len=%d, key_len_swa=%d",
                 std::count(cfg.swa_layers.begin(), cfg.swa_layers.end(), uint8_t(1)), cfg.n_layers,
                 cfg.rope_theta_swa, key_len, key_len_swa);
    // Per-layer head_dim/n_kv_heads detection happens at runtime in run_attention
    // by reading wq.shape[0] / hd and wk.shape[0] / hd. Authoritative source =
    // the loaded tensor shapes, not GGUF metadata.
}

// gpt-oss: alternating attention, even layers sliding-window(128), odd layers full. HF
// encodes this via layer_types[]; GGUF only has a scalar attention.sliding_window, so derive
// the pattern here. Without swa_layers every layer runs full attention (PPL ~3000 vs ~4.7).
void gguf_derive_gpt_oss_swa(ModelConfig& cfg, const GgufMeta& meta) {
    if (cfg.sliding_window <= 0)
        cfg.sliding_window = static_cast<int>(meta.u("attention.sliding_window", 128));
    if (cfg.sliding_window <= 0)
        cfg.sliding_window = 128;
    if (cfg.swa_layers.empty()) {
        cfg.swa_layers.resize(cfg.n_layers, 0);
        for (int i = 0; i < cfg.n_layers; i++)
            cfg.swa_layers[i] = ((i % 2) == 0) ? 1 : 0;  // even = sliding_attention
    }
    IMP_LOG_INFO("gpt-oss: SWA pattern derived — %zu/%d sliding (even layers, window=%d), rest full",
                 std::count(cfg.swa_layers.begin(), cfg.swa_layers.end(), uint8_t(1)), cfg.n_layers,
                 cfg.sliding_window);
}

// Softcaps, MXFP4 Hadamard block sizes, sliding window, expert counts.
void gguf_read_softcap_and_experts(ModelConfig& cfg, const GgufMeta& meta) {
    // Attention logit softcapping (Gemma-2/3: tanh(score/cap)*cap)
    cfg.attn_logit_softcap = static_cast<float>(meta.f("attn_logit_softcapping", 0.0));
    if (cfg.attn_logit_softcap == 0.0f)
        cfg.attn_logit_softcap = static_cast<float>(meta.f("attention.logit_softcapping", 0.0));
    cfg.final_logit_softcap = static_cast<float>(meta.f("final_logit_softcapping", 0.0));

    // MXFP4 Hadamard rotation metadata
    cfg.mxfp4_hadamard_attn = static_cast<int>(meta.u("mxfp4.hadamard_block_size_attn", 0));
    cfg.mxfp4_hadamard_ffn = static_cast<int>(meta.u("mxfp4.hadamard_block_size_ffn", 0));
    if (cfg.mxfp4_hadamard_attn > 0 || cfg.mxfp4_hadamard_ffn > 0)
        IMP_LOG_INFO("MXFP4 Hadamard: attn_bs=%d ffn_bs=%d", cfg.mxfp4_hadamard_attn, cfg.mxfp4_hadamard_ffn);

    cfg.sliding_window = static_cast<int>(meta.u("attention.sliding_window", 0));

    cfg.n_experts = static_cast<int>(meta.u("expert_count", 0));
    cfg.n_experts_active = static_cast<int>(meta.u("expert_used_count", 0));
    cfg.expert_d_ff = static_cast<int>(meta.u("expert_feed_forward_length", cfg.d_ff));
}

std::vector<int> gguf_int_array(const GgufMeta& meta, const std::string& key) {
    const GGUFValue* v = meta.find(key);
    if (!v || v->int_array.empty())
        return {};
    std::vector<int> result;
    result.reserve(v->int_array.size());
    for (auto x : v->int_array)
        result.push_back(static_cast<int>(x));
    return result;
}

// Per-layer arrays (Nemotron hybrid: head_count_kv and feed_forward_length are arrays)
void gguf_read_per_layer_arrays(ModelConfig& cfg, const GgufMeta& meta) {
    cfg.n_kv_heads_per_layer = gguf_int_array(meta, "attention.head_count_kv");
    cfg.d_ff_per_layer = gguf_int_array(meta, "feed_forward_length");

    // If we got per-layer arrays, set the scalar config to max values (for buffer sizing)
    if (!cfg.n_kv_heads_per_layer.empty()) {
        int max_kv = 0;
        for (int v : cfg.n_kv_heads_per_layer)
            max_kv = std::max(max_kv, v);
        cfg.n_kv_heads = max_kv;
        IMP_LOG_INFO("Per-layer KV heads: %zu layers, max=%d", cfg.n_kv_heads_per_layer.size(), max_kv);
    }
    if (!cfg.d_ff_per_layer.empty()) {
        int max_ff = 0;
        for (int v : cfg.d_ff_per_layer)
            max_ff = std::max(max_ff, v);
        cfg.d_ff = max_ff;
        IMP_LOG_INFO("Per-layer d_ff: %zu layers, max=%d", cfg.d_ff_per_layer.size(), max_ff);
    }
}

// Mamba2 SSM, partial RoPE and extended MoE config.
void gguf_read_ssm_and_moe(ModelConfig& cfg, const GgufMeta& meta) {
    // Mamba2 SSM config
    cfg.ssm_conv_kernel = static_cast<int>(meta.u("ssm.conv_kernel", 0));
    cfg.ssm_state_size = static_cast<int>(meta.u("ssm.state_size", 0));
    cfg.ssm_group_count = static_cast<int>(meta.u("ssm.group_count", 0));
    cfg.ssm_inner_size = static_cast<int>(meta.u("ssm.inner_size", 0));
    cfg.ssm_dt_rank = static_cast<int>(meta.u("ssm.time_step_rank", 0));

    // Partial RoPE
    cfg.rope_dim = static_cast<int>(meta.u("rope.dimension_count", 0));

    // Extended MoE config
    cfg.n_experts_shared = static_cast<int>(meta.u("expert_shared_count", 0));
    cfg.expert_shared_d_ff = static_cast<int>(meta.u("expert_shared_feed_forward_length", 0));
    cfg.expert_weights_scale = static_cast<float>(meta.f("expert_weights_scale", 1.0));
    cfg.expert_weights_norm = (meta.u("expert_weights_norm", 0) != 0);
}

void log_gguf_attention_config(const ModelConfig& cfg) {
    if (cfg.sliding_window > 0) {
        IMP_LOG_INFO("Sliding window attention: %d tokens", cfg.sliding_window);
        if (cfg.sliding_window_pattern > 0) {
            IMP_LOG_INFO("Sliding window pattern: every %dth layer is global, local_theta=%.1f",
                         cfg.sliding_window_pattern, cfg.rope_local_theta);
        }
    }
    if (cfg.ffn_activation != FFNActivation::SWIGLU) {
        const char* act_name = (cfg.ffn_activation == FFNActivation::GEGLU) ? "GeGLU" : "ReLU²";
        IMP_LOG_INFO("FFN activation: %s", act_name);
    }
    if (cfg.norm_placement == NormPlacement::POST_NORM)
        IMP_LOG_INFO("Norm placement: post-norm (residual after norm)");
    if (cfg.attn_logit_softcap > 0.0f)
        IMP_LOG_INFO("Attention logit softcap: %.1f", cfg.attn_logit_softcap);
    if (cfg.final_logit_softcap > 0.0f)
        IMP_LOG_INFO("Final logit softcap: %.1f", cfg.final_logit_softcap);
}

void log_gguf_config(const ModelConfig& cfg) {
    IMP_LOG_INFO("Config: layers=%d d_model=%d d_ff=%d heads=%d kv_heads=%d head_dim=%d vocab=%d ctx=%d",
                 cfg.n_layers, cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                 cfg.vocab_size, cfg.max_seq_len);
    IMP_LOG_INFO("RoPE: theta=%.1f, rope_dim=%d, neox=%d, freq_scale=%.1f, eps=%.2e", cfg.rope_theta,
                 cfg.rope_dim, cfg.rope_neox ? 1 : 0, cfg.rope_freq_scale, cfg.rms_norm_eps);
    if (cfg.yarn_ext_factor > 0.0f)
        IMP_LOG_INFO("YaRN: ext_factor=%.1f, attn_factor=%.3f, beta_fast=%.1f, beta_slow=%.1f, n_ctx_orig=%d",
                     cfg.yarn_ext_factor, cfg.yarn_attn_factor, cfg.yarn_beta_fast, cfg.yarn_beta_slow,
                     cfg.rope_n_ctx_orig);
    if (cfg.embed_scale > 0.0f)
        IMP_LOG_INFO("Embedding scale: %.2f (sqrt(d_model))", cfg.embed_scale);

    log_gguf_attention_config(cfg);

    if (cfg.n_experts > 0) {
        IMP_LOG_INFO(
            "MoE: %d experts, %d active, expert_d_ff=%d, shared=%d (shared_d_ff=%d), "
            "norm_weights=%d",
            cfg.n_experts, cfg.n_experts_active, cfg.expert_d_ff, cfg.n_experts_shared,
            cfg.expert_shared_d_ff, cfg.expert_weights_norm ? 1 : 0);
    }

    if (cfg.ssm_inner_size > 0) {
        IMP_LOG_INFO("SSM: conv_kernel=%d state_size=%d groups=%d inner=%d dt_rank=%d", cfg.ssm_conv_kernel,
                     cfg.ssm_state_size, cfg.ssm_group_count, cfg.ssm_inner_size, cfg.ssm_dt_rank);
    }

    if (cfg.rope_dim > 0) {
        IMP_LOG_INFO("Partial RoPE: rope_dim=%d (full head_dim=%d)", cfg.rope_dim, cfg.head_dim);
    }
}

}  // namespace

bool gguf_read_config(ModelConfig& cfg, const std::unordered_map<std::string, GGUFValue>& metadata) {
    const std::string arch_str = gguf_resolve_arch(cfg, metadata);
    const GgufMeta meta{metadata, arch_str};

    if (!gguf_read_layer_count(cfg, meta))
        return false;
    gguf_read_core_dims(cfg, meta);
    gguf_read_rope_scaling(cfg, meta);
    if (arch_str == "gemma" || arch_str == "gemma2" || arch_str == "gemma3")
        gguf_read_gemma_swa(cfg, meta);
    if (arch_str == "gemma4")
        gguf_read_gemma4(cfg, meta);
    if (cfg.arch == ModelArch::GPT_OSS)
        gguf_derive_gpt_oss_swa(cfg, meta);
    gguf_read_softcap_and_experts(cfg, meta);
    gguf_read_per_layer_arrays(cfg, meta);
    gguf_read_ssm_and_moe(cfg, meta);
    // Apply arch-specific config defaults (e.g. sigmoid gating for Nemotron)
    apply_arch_defaults(cfg);
    log_gguf_config(cfg);
    return true;
}

}  // namespace imp
