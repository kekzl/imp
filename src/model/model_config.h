#pragma once

#include "core/tensor.h"
#include "model/model_arch.h"
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace imp {

// FFN activation function type
// GPT_OSS_GLU (gpt-oss): gate/up clamped to ±limit (gate only from above),
// glu = gate·sigmoid(1.702·gate), out = (up + 1)·glu — plus per-expert biases.
enum class FFNActivation { SWIGLU, GEGLU, RELU_SQR, GPT_OSS_GLU };

// Norm placement relative to residual connection
enum class NormPlacement { PRE_NORM, POST_NORM };

struct ModelConfig {
    ModelArch arch = ModelArch::GENERIC;
    int n_layers = 0, n_heads = 0, n_kv_heads = 0;
    int d_model = 0, d_ff = 0, vocab_size = 0, max_seq_len = 0;
    int head_dim = 0;  // 0 = infer as d_model / n_heads
    float rope_theta = 10000.0f, rms_norm_eps = 1e-5f, rope_freq_scale = 1.0f;
    float embed_scale = 0.0f;         // >0 = multiply embeddings by this (e.g. sqrt(d_model) for Gemma)
    float attn_scale = 0.0f;          // >0 replaces 1/sqrt(head_dim) (Granite attention_multiplier)
    float logits_scaling = 1.0f;      // Granite: logits / this; only 1.0 is served (model_limits.h)
    float output_multiplier =
        1.0f;  // Muse Glimmer: logits x this before the softcap, folded into the LM head scale
    float qk_scale_factor =
        1.0f;                    // Muse Glimmer: weightless QK-norm, Q x this (its synthesized q_norm weight)
    float post_norm_eps = 0.0f;  // eps of post_attn_norm / post_ffn_norm; 0 = rms_norm_eps
    float embed_rms_norm_eps =
        0.0f;  // >0: weightless RMSNorm of the embedding rows, baked into the host table
    float norm_weight_offset = 0.0f;  // Gemma: 1.0 (norms use w+1 instead of w)
    int n_experts = 0, n_experts_active = 0, expert_d_ff = 0;

    // Per-layer config (empty for standard transformers)
    std::vector<int> n_kv_heads_per_layer;  // 0 = no attention this layer
    std::vector<int> d_ff_per_layer;        // 0 = no dense FFN (SSM or attention-only)
    std::vector<int> head_dim_per_layer;    // Gemma 4: different head_dim per layer type
    std::vector<int> n_heads_per_layer;     // Gemma 4: per-layer Q head count
    std::vector<uint8_t> swa_layers;        // Gemma 4: 1 = SWA layer, 0 = full attention
    std::vector<uint8_t> nope_layers;       // Cohere2: 1 = no RoPE on this layer (full-attention layers)
    bool parallel_block = false;            // Cohere2: h + attn(norm(h)) + mlp(norm(h)), one shared norm
    // eps of the attention and FFN output norms (post_attn_norm, post_ffn_norm).
    [[nodiscard]] float output_norm_eps() const {
        return post_norm_eps > 0.0f ? post_norm_eps : rms_norm_eps;
    }
    [[nodiscard]] bool layer_nope(int layer) const {
        return layer >= 0 && layer < static_cast<int>(nope_layers.size()) &&
               nope_layers[static_cast<size_t>(layer)] != 0;
    }
    float rope_theta_swa = 0.0f;            // Gemma 4: RoPE theta for SWA layers (default: rope_local_theta)
    // Gemma 4 HF: full_attention inv freqs [global hd/2]; empty = plain theta RoPE.
    std::vector<float> rope_inv_freqs_global;
    // Gemma-4 E-variants, per-layer inputs (PLE): hidden_size_per_layer_input (E4B 256, 0 = off)
    // and vocab_size_per_layer_input (rows of the [vocab, n_layers * pli_dim] table).
    int pli_dim = 0;
    int pli_vocab = 0;
    // text_config.pad_token_id: PLE token-identity row for image/audio placeholder positions (HF).
    int pli_pad_id = 0;
    // Gemma-4 KV sharing (num_kv_shared_layers): kv_source_layer[l] = layer whose K/V layer l
    // reads, -1 = own K/V. Empty = no sharing. E4B: layers 24..41 read 22 (sliding) or 23 (full).
    std::vector<int> kv_source_layer;
    [[nodiscard]] int kv_source(int layer) const {
        return (layer >= 0 && layer < static_cast<int>(kv_source_layer.size()))
                   ? kv_source_layer[static_cast<size_t>(layer)]
                   : -1;
    }
    [[nodiscard]] bool layer_kv_shared(int layer) const { return kv_source(layer) >= 0; }

    // Mamba2 SSM config
    int ssm_conv_kernel = 0;  // 4
    int ssm_state_size = 0;   // 128
    int ssm_group_count = 0;  // 8
    int ssm_inner_size = 0;   // 4096
    int ssm_dt_rank = 0;      // 64
    // Conv1d channel count (xBC width: x plus the B/C group states). Derived,
    // not stored — the single source for what used to be hand-derived at
    // every SSM sizing/upload/assign site. 0 on non-SSM models.
    int ssm_conv_channels() const { return ssm_inner_size + (2 * ssm_group_count * ssm_state_size); }
    // LFM2 short conv: in_proj emits [B | C | x] (3 x inner), conv over inner channels, no scan state.
    bool ssm_short_conv = false;
    // ssm_in output width: the shared sizing of ssm_proj_buf_ and the dequant scratch.
    int ssm_proj_dim() const {
        return ssm_short_conv ? 3 * ssm_inner_size : ssm_inner_size + ssm_conv_channels() + ssm_dt_rank;
    }
    // Asymmetric-head GDN (n_v_heads > n_k_heads) head storage layout.
    //   false (default): tiled order, h % n_groups gives group_id (GGUF Qwen3.5/3.6).
    //   true: grouped order, h / n_v_per_k gives group_id (HF SafeTensors Qwen3.5/3.6).
    bool gdn_grouped_head_layout = false;
    // Qwen4Exp gated residual: hc_count streams of d_model, mixed through an hc_lowrank bottleneck.
    int hc_count = 0;    // 0 = plain residual
    int hc_lowrank = 0;
    int ple_eos_token_id = -1;  // Qwen4Exp PLE: config.eos_token_id, the n-gram segment boundary
    // GDN output gate activation: Qwen3.5/3.6 use SiLU (hidden_act); Qwen4Exp sets
    // output_gate_type=sigmoid on its gated RMSNorm.
    bool gdn_gate_sigmoid = false;
    // Kimi Delta Attention (Ling-3.0 bailing_hybrid): GDN layer whose decay is per key channel,
    // gdn_alpha = f_proj [H*K], ssm_dt_b = dt_bias [H*K]; compute/kda.h. kda_lower_bound < 0.
    bool gdn_kda = false;
    float kda_lower_bound = -5.0f;
    // Kimi-Linear KDA: decay -exp(A_log) * softplus(f + dt_bias) (no bound); f and the output gate are
    // rank-kda_lora_rank LoRA pairs (kda_f_a -> gdn_alpha, kda_g_a -> gdn_gate). 0 = direct projections.
    bool kda_softplus_gate = false;
    int kda_lora_rank = 0;
    std::vector<uint8_t> kda_layers;    // Kimi-Linear: 1 = KDA layer (linear_attn_config.kda_layers, 0-based)
    int rope_dim = 0;                   // 0 = full head_dim, 84 = partial
    int qsa_budget = 0, qsa_ratio = 0;  // Qwen4Exp indexer_budget / indexer_compress_ratio (0 = no indexer)
    // Qwen4Exp indexer_n_heads / indexer_head_dim / indexer_kv_heads, checked against index_qk_proj
    // and the kernel (attention_runner_qsa.cpp). 0 = undeclared.
    int qsa_n_heads = 0, qsa_head_dim = 0, qsa_kv_heads = 0;
    // Qwen4Exp PLE / MTP layout as config.json declares it; checked against the tensors at load
    // (model/qwen4_declared.h). 0 / -1 = undeclared.
    struct Qwen4Declared {
        int ngram_size = 0, heads_per_ngram = 0, split_ngram_parts = 0;
        int ple_layer = -1;  // 0-based: ple_layer_ids holds layer_idx + 1
        int ple_conv_kernel = 0, ple_embed_dim = 0;
        int64_t ngram_vocab_base = 0;
        int ngram_rows_multiple = 0;  // make_ngram_vocab_size_divisible_by
        float mtp_rope_theta = 0.0f;  // mtp.rope_theta; 0 = the target's
        std::string mtp_refusal;      // non-empty: the declared MTP layer is not the one imp runs
    } q4;
    bool rope_neox = true;  // true = NeoX/split (i, i+d/2), false = interleaved (2i, 2i+1)

    // M-RoPE (Qwen-VL): rotary pairs split across 3 position axes (text/time, image height,
    // width). Half-counts sum to rope_dim/2 (Qwen3-VL: [24,20,20] for rope_dim 128). All zero
    // = no M-RoPE, every pair follows the single text position (also what text-only reduces to).
    int mrope_section[3] = {0, 0, 0};
    // Qwen3-VL interleaves the 3 axes across the frequency spectrum (T,H,W,T,H,W,... then T
    // tail) instead of 3 contiguous blocks. The two layouts rotate different dims by different
    // angles; not cosmetic.
    bool mrope_interleaved = false;
    bool has_mrope() const { return mrope_section[1] > 0 || mrope_section[2] > 0; }

    // MLA (DeepSeek-V2/V3). kv_lora_rank > 0 selects the MLA path.
    int kv_lora_rank = 0;      // 512 (V2-Lite) / 1024 (V3)
    int q_lora_rank = 0;       // 0 = full Q projection (V2-Lite); >0 = Q down/up LoRA (V3)
    int qk_rope_head_dim = 0;  // 64  — decoupled RoPE key dims
    int qk_nope_head_dim = 0;  // 128 — non-RoPE key dims
    int v_head_dim = 0;        // 128 — value head dim
    // YaRN mscale used for the softmax attention-scale adjustment.
    // Stores rope_scaling.mscale_all_dim if present, else rope_scaling.mscale.
    // For DeepSeek-V2-Lite both are 0.707; the distinction matters for V3.
    float mla_mscale = 1.0f;
    // Raw rope_scaling.mscale, the numerator of the RoPE cos/sin scale. HF DeepseekV2 scales
    // cos/sin by the RATIO yarn_get_mscale(factor,mscale)/yarn_get_mscale(factor,mscale_all_dim),
    // which is 1.0 for V2-Lite (both 0.707). Kept separate from mla_mscale (mscale_all_dim) so
    // this ratio isn't double-applied.
    float mla_mscale_num = 1.0f;
    bool is_mla() const { return kv_lora_rank > 0; }
    // Settled at init (resolve_mla_latent_kv): the KV pool keeps [latent | RoPE key], half of it per plane.
    bool mla_latent_kv = false;
    // One token's row in each plane (K, V) of the KV pool.
    int kv_pool_heads() const { return mla_latent_kv ? 1 : n_kv_heads; }
    int kv_pool_head_dim() const {
        if (mla_latent_kv)
            return (kv_lora_rank + qk_rope_head_dim) / 2;
        return head_dim > 0 ? head_dim : (n_heads > 0 ? d_model / n_heads : 0);
    }
    // FP16 K + V a prefill chunk expands per past token beside a latent pool (one layer at a time).
    size_t mla_expand_bytes_per_token() const {
        return mla_latent_kv ? size_t{4} * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim) : 0;
    }
    int first_k_dense_replace = 0;  // layers [0, k) use dense FFN even in a MoE model
    // NoPE attention (Nemotron-H family): attention layers use NO rotary
    // embedding — position is carried by the recurrent (Mamba) layers.
    bool rope_attn_disabled = false;

    // YaRN / Dynamic NTK RoPE scaling
    float yarn_ext_factor = 0.0f;   // 0 = linear/none, 1.0 = YaRN blending
    float yarn_attn_factor = 1.0f;  // mscale: attention factor (pre-compensated)
    float yarn_beta_fast = 32.0f;   // wavelength threshold for fast-rotating dims
    float yarn_beta_slow = 1.0f;    // wavelength threshold for slow-rotating dims
    int rope_n_ctx_orig = 0;        // original training context length (0 = use max_seq_len)
    // Llama-4 query temperature (Ministral 3 llama_4_scaling_beta / GGUF attention.temperature_scale):
    // q *= 1 + attn_temp_scale * ln(1 + floor(pos / attn_temp_floor)) after RoPE; 0 = off.
    float attn_temp_scale = 0.0f;
    int attn_temp_floor = 0;

    // LongRoPE per-dimension frequency scaling (Phi-4)
    std::vector<float> rope_short_factor;  // [rope_pairs] short-context factors
    std::vector<float> rope_long_factor;   // [rope_pairs] long-context factors
    int rope_scaling_orig_max_pos = 0;     // threshold: short if seqlen <= this, else long
    int sliding_window = 0;                // 0 = disabled, >0 = window size (Qwen3, Mistral)
    int sliding_window_pattern = 0;        // Gemma-3: 6 = every 6th layer is global (no window)
    // Gemma-4 use_bidirectional_attention "vision": one picture's tokens see each other on the
    // sliding-window layers (model/vision_spans.h); null (E2B / E4B) keeps every layer causal.
    bool vision_bidir_sliding = false;
    float rope_local_theta = 0.0f;         // Gemma-3: RoPE theta for local/sliding layers (10000)
    FFNActivation ffn_activation = FFNActivation::SWIGLU;
    NormPlacement norm_placement = NormPlacement::PRE_NORM;

    // Extended MoE config
    int n_experts_shared = 0;           // 1
    int expert_shared_d_ff = 0;         // 3712
    float expert_weights_scale = 1.0f;  // 2.5
    bool expert_weights_norm = false;
    bool expert_weights_norm_off =
        false;                         // config.json says false: beats the arch default (apply_arch_defaults)
    bool moe_sigmoid_gating = false;   // Nemotron-H uses sigmoid instead of softmax
    // Group-limited routing (DeepSeek-V3 / Ling n_group, topk_group): 1 / 0 = ungrouped.
    int moe_n_group = 1;
    int moe_topk_group = 0;
    float attn_logit_softcap = 0.0f;   // Gemma-2/3: tanh(score/cap)*cap before softmax (0=disabled)
    float final_logit_softcap = 0.0f;  // Gemma-2/3: tanh(logit/cap)*cap on output logits (0=disabled)

    // MXFP4 Hadamard rotation (set by converter via GGUF metadata)
    int mxfp4_hadamard_attn = 0;  // block size for attention weights (0=disabled)
    int mxfp4_hadamard_ffn = 0;   // block size for FFN weights (0=disabled)

    // Checkpoint is a multimodal wrapper: config nests text hyperparameters under text_config,
    // tensors live under model.language_model.* plus a separate vision tower. Flag rather than
    // an arch list, since the TEXT model of such a checkpoint is an ordinary one (Qwen3-VL's
    // is plain Qwen3).
    bool multimodal_wrapper = false;

    // /v1/embeddings pools the final-norm hidden state of the LAST token instead of the mean
    // over all tokens: sentence-transformers 1_Pooling/config.json pooling_mode_lasttoken
    // (Qwen3-Embedding). Mean pooling there gives a different vector than the model trained on.
    bool embed_last_token_pool = false;
    // Token the HF tokenizer's TemplateProcessing appends to a single sequence (Qwen3-Embedding:
    // <|endoftext|>); the last-token pool reads it. -1 = none. imp's encode() does not apply it.
    int32_t embed_append_token = -1;

    // Checkpoint declares an audio encoder (gemma4_audio loads via audio/gemma4_audio_model.h
    // when the tower tensors are present). Read from audio_config being a JSON OBJECT, not key presence:
    // Gemma-4-26B writes audio_config:null with no audio tensor, Gemma-4-12B writes the object.
    bool has_audio_config = false;

    // Checkpoint declared a rope_scaling.type this loader doesn't implement: no scaling
    // applied, model rotates unscaled while reporting its declared context. Not set for
    // "default"/"none", which mean exactly that.
    bool rope_scaling_unhandled = false;

    bool is_nvfp4_prequant = false;
    // Every quantized self_attn projection is declared W4A16_NVFP4 (hf_quant_config.json quantized_layers):
    // its activations stay FP16 at every row count, whatever gemm.nvfp4_prompt_a16_attn / nvfp4_smallm_a4
    // say.
    bool nvfp4_attn_a16 = false;
    int nvfp4_group_size = 16;
    // llm-compressor NVFP4 format: weight_global_scale is a divisor, not a multiplier.
    // Reconstruction: val = fp4 * weight_scale_fp8 / weight_global_scale
    // (Modelopt: val = fp4 * weight_scale_fp8 * weight_scale_2)
    bool is_llm_compressor_nvfp4 = false;
    // quantization_config.ignore: modules the author kept at source precision. With
    // targets:["Linear"] this is a COMPLETE partition of the checkpoint's Linears, letting the
    // loader tell "author kept this in BF16" from "imp lost this module's weight_scale" (#1960).
    std::vector<std::string> nvfp4_exclude_modules;

    // MXFP4 pre-quantized model (e.g. GPT-OSS). Only metadata is recognised on the SafeTensors
    // path; the decode path is GGUF-only (QType::MXFP4). Surfaces the format so it warns
    // instead of silently falling through to FP16.
    bool is_mxfp4_prequant = false;
    int mxfp4_block_size = 32;  // E8M0 scale per 32 elements is standard

    // AWQ pre-quantized model: 4-bit GEMM layout with zero points dequantizes to FP16 at upload
    // (#2205); every other AWQ variant is refused at load (#2196).
    bool is_awq_prequant = false;
    int awq_group_size = 128;

    // Author-declared KV-cache quant hint from Modelopt's hf_quant_config.json
    // kv_cache_quant_algo (any quant_algo). kv_cache.dtype=auto honors "FP8" only for
    // kv_fp8_hint_default_safe archs: FP8 KV breaks some families even with author opt-in.
    std::string kv_cache_quant_hint;

    // tri-state config flags (-1 = unset, 0 = false, 1 = true).
    // Cross-checked against actual tensor presence after load.
    int tie_word_embeddings = -1;
    int attention_bias = -1;
    int mlp_bias = -1;

    // True when load_config() couldn't identify the architecture and fell back to
    // ModelArch::GENERIC. Downstream loaders can gate tensor-name heuristics on it; higher
    // layers can warn the user explicitly.
    bool arch_inferred_fallback = false;

    // Model-specific runtime knobs formerly on the global RuntimeConfig singleton (Phase 5
    // Track A). Only writer is runtime/init/init_resolver.cpp for GEMMA4; no config surface. Six
    // bring-up bisect flags with no writer since #319 were deleted with their branches
    // (AUDIT_ARCH_2026 G-7).
    struct Overrides {
        struct Gemma4 {
            bool force_mmvq = false;
        } gemma4;
    } overrides;
};

// YaRN mscale attention-scale multiplier for MLA (DeepSeek-V2/V3):
//   mscale_adj = 0.1*mscale_all_dim*ln(factor)+1.0  (factor = rope_freq_scale)
//   attention_scale = (1/sqrt(head_dim)) * mscale_adj^2
// Returns mscale_adj^2 when YaRN factor>1 on an MLA model, else 1.0.
inline float mla_attention_scale_multiplier(const ModelConfig& cfg) {
    if (!cfg.is_mla() || cfg.rope_freq_scale <= 1.0f)
        return 1.0f;
    const float mscale_adj = (0.1f * cfg.mla_mscale * std::log(cfg.rope_freq_scale)) + 1.0f;
    return mscale_adj * mscale_adj;
}

// Granite embedding_multiplier / residual_multiplier as one embedding scale: RMSNorm is
// scale-invariant, so a stream run at 1/residual with the plain add equals x + residual * out.
// 0 (no scale) when both are 1.0 or residual is not positive.
inline float residual_stream_embed_scale(float embedding, float residual) {
    if (residual <= 0.0f || (embedding == 1.0f && residual == 1.0f))
        return 0.0f;
    return embedding / residual;
}

// Granite multipliers as the config fields the forward reads (HF config.json and GGUF share it).
// Loaders call it before validate_declared_dimensions, so an unservable logits_scaling is refused.
inline void set_granite_multipliers(ModelConfig& cfg, double attention, double embedding, double residual,
                                    double logits) {
    cfg.attn_scale = static_cast<float>(attention);
    cfg.logits_scaling = static_cast<float>(logits);
    if (const float s = residual_stream_embed_scale(static_cast<float>(embedding),
                                                    static_cast<float>(residual));
        s > 0.0f)
        cfg.embed_scale = s;
}

// GGUF spelling (llama.cpp keys); `get(key, default)` reads the arch-prefixed metadata float.
template <typename Get>
void set_granite_multipliers_gguf(ModelConfig& cfg, const Get& get) {
    set_granite_multipliers(cfg, get("attention.scale", 0.0), get("embedding_scale", 1.0),
                            get("residual_scale", 1.0), get("logit_scale", 1.0));
}

// YaRN cos/sin factor when the checkpoint names mscale and mscale_all_dim (HF
// _compute_yarn_parameters, llama.cpp yarn_log_multiplier): get_mscale(f, mscale) /
// get_mscale(f, mscale_all_dim), divided by the 1 + 0.1 ln f the rope_yarn kernel applies itself.
// Ministral 3 (1, 1) -> 1 / 1.387 at f 48. MLA keeps its own rule (hf_config_loader.cpp).
inline void set_yarn_mscale_ratio(ModelConfig& cfg, float mscale, float mscale_all_dim) {
    const float f = cfg.rope_freq_scale;
    if (cfg.yarn_ext_factor <= 0.0f || f <= 1.0f || mscale <= 0.0f || mscale_all_dim <= 0.0f ||
        cfg.arch == ModelArch::DEEPSEEK)
        return;
    auto get_mscale = [f](float m) { return (0.1f * m * std::log(f)) + 1.0f; };
    cfg.yarn_attn_factor = get_mscale(mscale) / get_mscale(mscale_all_dim) / get_mscale(1.0f);
}

// GGUF: yarn_log_multiplier (= mscale_all_dim, mscale 1 as llama.cpp assumes) and the Ministral 3
// query temperature (attention.temperature_scale, floor = original context). After the YaRN keys.
template <typename Get>
void set_yarn_extras_gguf(ModelConfig& cfg, const Get& get) {
    set_yarn_mscale_ratio(cfg, 1.0f, static_cast<float>(get("rope.scaling.yarn_log_multiplier", 0.0)));
    cfg.attn_temp_scale = static_cast<float>(get("attention.temperature_scale", 0.0));
    cfg.attn_temp_floor = cfg.rope_n_ctx_orig;
}

// Softmax scale for QK^T: config override (Granite attention_multiplier, 1/128 on 4.2), else
// 1/sqrt(head_dim), 1.0 with unit_scale (Gemma 4: Q/K-norm absorbs it); MLA times mscale_adj^2.
inline float attention_softmax_scale(const ModelConfig& cfg, bool unit_scale, int head_dim) {
    if (cfg.attn_scale > 0.0f)
        return cfg.attn_scale;
    const float base = unit_scale ? 1.0f : 1.0f / std::sqrt(static_cast<float>(head_dim));
    return base * mla_attention_scale_multiplier(cfg);
}

// Forward declaration — full definition in quant/nvfp4_quant.h.
// Used by nvfp4_moe_*_ptr borrowed pointers below.
struct NvFP4MoEQuantResult;

// Pre-quantized NVFP4 weights (Model Optimizer / llm-compressor SafeTensors), live only on
// Model::nvfp4_scratch_ until Phase 0 promotes them onto the weight's .scales/.tensor_scale.
//   weight_scale   [N, K/group_size] FP8 E4M3 micro-scales
//   weight_scale_2 [1] FP32 tensor-scale (may be missing for some Modelopt variants)
//   input_scale    [1] FP32 activation scale (optional)
// valid() requires only weight_scale.
struct NvFP4PreQuantWeight {
    Tensor weight_scale;
    Tensor weight_scale_2;
    Tensor input_scale;
    bool valid() const { return weight_scale.data != nullptr; }
};

struct TransformerLayer {
    Tensor wq, wk, wv, wo, attn_norm;
    // MLA projections (DeepSeek-V2/V3): kv_a_proj_with_mqa packs latent(512)+rope(64)
    // down-proj; kv_a_layernorm is RMSNorm on the 512-dim latent (never quantized); kv_b_proj
    // up-projects to 16*(128+128)=4096.
    Tensor kv_a_proj, kv_a_layernorm, kv_b_proj;
    Tensor q_a_proj, q_a_layernorm;  // MLA q_lora_rank > 0 (V3, GLM): Q = wq(rmsnorm(q_a_proj(x)))
    Tensor attn_head_gate;           // [n_heads, d_model] head-wise sigmoid output gate (Ling-3.0 MLA g_proj)
    Tensor q_bias, k_bias, v_bias;  // Attention biases (Qwen2)
    Tensor o_bias;                  // Output-projection bias (gpt-oss)
    Tensor attn_sinks;              // Per-head sink logits [n_heads] (gpt-oss)
    Tensor router_bias;             // Router logits bias [n_experts] (gpt-oss)
    Tensor expert_gate_bias;        // Per-expert gate bias [ne, d_ff] (gpt-oss, de-interleaved)
    Tensor expert_up_bias;          // Per-expert up bias [ne, d_ff] (gpt-oss, de-interleaved)
    Tensor expert_down_bias;        // Per-expert down bias [ne, d_model] (gpt-oss)
    // gpt-oss raw checkpoint slots (HF MXFP4 layout, consumed at upload):
    Tensor expert_gate_up_packed_blocks;   // U8 [ne, 2*d_ff, K/32, 16] e2m1, rows interleaved g0,u0,g1,...
    Tensor expert_gate_up_packed_scales;   // U8 [ne, 2*d_ff, K/32] ue8m0
    Tensor expert_gate_up_bias_fused;      // BF16 [ne, 2*d_ff] interleaved
    Tensor expert_down_packed_blocks;      // U8 [ne, d_model, d_ff/32, 16]
    Tensor expert_down_packed_scales;      // U8 [ne, d_model, d_ff/32]
    Tensor attn_q_norm, attn_k_norm;       // QK-norm (Qwen3-style per-head RMSNorm)
    // Qwen4Exp gated residual (hyper-connections): the residual stream is hc_count x d_model wide;
    // each block reads a d_model mix of the streams and writes back through hc_count scalar gates.
    // hc_*_norm [hc*d] grouped RMSNorm (1+w), down [lowrank, hc*d], up [hc*d, lowrank], inject [hc, hc*d].
    Tensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    Tensor hc_mlp_norm, hc_mlp_down, hc_mlp_up, hc_mlp_inject;
    // Qwen4Exp PLE (n-gram per-layer embedding, layer 1 only): key_proj [hc*d, ple_d], value_proj
    // [d, ple_d], depthwise conv1d [hc*d, 1, k] (dilation ngram_size), three grouped norms over
    // hc*d. The F8 table shards, the I64 hash buffers and the table scale live in Model::ngram_table().
    Tensor ple_key_proj, ple_value_proj, ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv;
    // Gemma-4 E-variant per-layer input: per_layer_input_gate [pli_dim, d], per_layer_projection
    // [d, pli_dim], post_per_layer_input_norm [d] (plain w, no offset).
    Tensor pli_gate, pli_proj, pli_norm;
    // Qwen4Exp QSA indexer (attention layers): index_qk_proj [(q_heads + kv_heads) * idx_dim, d],
    // per-head RMSNorm (1+w) weights [idx_dim] for the query and the pooled block key.
    Tensor qsa_index_qk, qsa_index_q_norm, qsa_index_k_norm;
    Tensor post_attn_norm, post_ffn_norm;  // Post-layer norms (Gemma-3)
    // Encoder post-LN biases (#836, nomic-bert): true LayerNorm with bias,
    // applied AFTER the residual add (weights live in post_attn/ffn_norm).
    Tensor post_attn_norm_bias, post_ffn_norm_bias;
    // Gemma 4 extras
    Tensor ffn_pre_norm_2;      // pre-norm for expert branch (operates on attn_out)
    Tensor ffn_post_norm_1;     // post-norm for shared MLP branch
    Tensor ffn_post_norm_2;     // post-norm for expert branch
    Tensor ffn_gate_inp_scale;  // router input scale [d_model]
    Tensor layer_out_scale;     // per-layer output scalar (optional)
    Tensor rope_freqs;          // per-layer RoPE frequency factors (full-attn layers only)
    // Provenance for the fused-projection scale split (src/exec/nvfp4_merged_scale_guard.h).
    // Set only by weight_map.cpp when splitting a fused qkv_proj/gate_up_proj tensor. Required
    // by the loader's scale fix-up: on a separate-tensor checkpoint this arm is
    // indistinguishable from a promotion failure, and firing then misroutes a sibling's scales.
    bool qkv_split_from_fused = false;
    bool gate_up_split_from_fused = false;
    // Checkpoint FP8 KV dequant scales (self_attn.{k_proj.,}k_scale / v_scale), 0 = absent.
    // Read only under kv_cache.fp8_scale=checkpoint (src/core/kv_fp8_scale.h).
    float kv_ckpt_k_scale = 0.0f;
    float kv_ckpt_v_scale = 0.0f;
    Tensor w_gate, w_up, w_down, ffn_norm;
    Tensor moe_gate;
    std::vector<Tensor> expert_w_gate, expert_w_up, expert_w_down;

    // Packed expert tensors (3D: [n_experts, rows, cols]) loaded from GGUF *_exps
    // These are temporary: weight_upload slices them into the per-expert vectors above.
    Tensor expert_gate_packed, expert_up_packed, expert_down_packed;

    // Shared expert (always-active, e.g. Nemotron/DeepSeek)
    Tensor w_up_shared, w_down_shared, w_gate_shared;

    // Qwen3-Next/Qwen3.6 shared-expert input gate: [d_model] FP32 projection whose sigmoid
    // produces a per-token scalar gating the shared expert output before adding to the MoE
    // output. GGUF: blk.{i}.ffn_gate_inp_shexp.weight. Absent for Qwen2-MoE/Qwen3 MoE.
    Tensor shared_expert_gate_inp;

    // Per-group scales ride on each tensor's .scales field (core/tensor.h); legacy *_scales
    // mirror fields were removed in Stage F, qtype mirrors removed in Stage G.

    // WeightRegistry indices (populated by pre_dequant_weights, Phase 2+).
    // kInvalidTensorID means the corresponding Tensor is absent on this layer
    // (e.g. ssm_in_id is kInvalidTensorID on attention-only layers).
    TensorID wq_id = kInvalidTensorID;
    TensorID wk_id = kInvalidTensorID;
    TensorID wv_id = kInvalidTensorID;
    TensorID wo_id = kInvalidTensorID;
    // MLA WeightRegistry indices
    TensorID kv_a_proj_id = kInvalidTensorID;
    TensorID q_a_proj_id = kInvalidTensorID;
    TensorID kv_a_norm_id = kInvalidTensorID;
    TensorID kv_b_proj_id = kInvalidTensorID;
    TensorID w_gate_id = kInvalidTensorID;
    TensorID w_up_id = kInvalidTensorID;
    TensorID w_down_id = kInvalidTensorID;
    // Shared-expert FFN (Nemotron / DeepSeek / Qwen3.5-MoE). kInvalidTensorID
    // when the layer has no shared expert branch.
    TensorID w_gate_shared_id = kInvalidTensorID;
    TensorID w_up_shared_id = kInvalidTensorID;
    TensorID w_down_shared_id = kInvalidTensorID;
    TensorID ssm_in_id = kInvalidTensorID;
    TensorID ssm_out_id = kInvalidTensorID;
    TensorID gdn_gate_id = kInvalidTensorID;
    TensorID gdn_alpha_id = kInvalidTensorID;
    TensorID gdn_beta_id = kInvalidTensorID;
    TensorID gdn_alpha_beta_packed_id = kInvalidTensorID;
    TensorID gdn_input_packed_id = kInvalidTensorID;
    // Kimi-Linear KDA: NVFP4 k / v projections (q stays ssm_in) and the LoRA down-projections of f and the
    // output gate (their up-projections are gdn_alpha / gdn_gate).
    TensorID kda_k_proj_id = kInvalidTensorID;
    TensorID kda_v_proj_id = kInvalidTensorID;
    TensorID kda_f_a_id = kInvalidTensorID;
    TensorID kda_g_a_id = kInvalidTensorID;
    // Fused KV / gate+up handles. Populated when the runtime decides to build
    // a fused weight pair for strided batched prefill GEMM. kInvalidTensorID
    // means no fused weight was built for this layer (per-layer dispatch path).
    TensorID fused_kv_id = kInvalidTensorID;
    TensorID fused_gate_up_id = kInvalidTensorID;

    // Per-expert WeightRegistry indices (populated by pre_dequant_weights, Task 3.4).
    // Parallel to expert_w_gate / expert_w_up / expert_w_down vectors.
    std::vector<TensorID> expert_gate_ids;
    std::vector<TensorID> expert_up_ids;
    std::vector<TensorID> expert_down_ids;
    // Router and shared-expert gate projections
    TensorID moe_gate_id = kInvalidTensorID;
    TensorID shared_expert_gate_id = kInvalidTensorID;

    // Borrowed pointers into wcache_.nvfp4_moe (packed 3D expert NVFP4 cache).
    // Set by pre_dequant_weights when the packed expert tensors are NVFP4-cached.
    // Null means the nvfp4_moe path is unavailable for this layer.
    const NvFP4MoEQuantResult* nvfp4_moe_gate_ptr = nullptr;
    const NvFP4MoEQuantResult* nvfp4_moe_up_ptr = nullptr;
    const NvFP4MoEQuantResult* nvfp4_moe_down_ptr = nullptr;

    // Borrowed pointers into wcache_.fp16 for packed expert tensors.
    // Set by pre_dequant_weights when the entire packed expert tensor has a
    // pre-dequantised FP16 entry (contiguous [n_experts*rows, cols] layout).
    const Tensor* fp16_packed_gate_cache = nullptr;
    const Tensor* fp16_packed_up_cache = nullptr;
    const Tensor* fp16_packed_down_cache = nullptr;

    // Mamba2 SSM weights
    Tensor ssm_in, ssm_out;             // Projections
    Tensor ssm_conv1d_w, ssm_conv1d_b;  // Conv1d weight + bias
    Tensor ssm_dt_b;                    // dt bias
    Tensor ssm_a, ssm_d;                // A (log) and D (skip connection)
    Tensor ssm_norm_w;                  // Group RMSNorm weight

    // Gated DeltaNet (GDN) weights (Qwen3.5 hybrid)
    Tensor gdn_gate;   // [d_model, inner_size] output gating projection
    Tensor gdn_alpha;  // [d_model, n_gdn_heads] delta rule decay
    Tensor gdn_beta;   // [d_model, n_gdn_heads] delta rule learning rate
    // Kimi-Linear KDA (kimi_linear_tensors.cpp): NVFP4 q/k/v keep three global scales, so q is ssm_in
    // [H*K, d] and k / v sit here; ssm_in is the q|k|v concat only on dense checkpoints.
    Tensor kda_k_proj, kda_v_proj;  // [H*K, d_model]
    Tensor kda_f_a, kda_g_a;        // [lora_rank, d_model]; up-projections gdn_alpha / gdn_gate [H*K, rank]

    // Decode-only fused weight: gdn_alpha/gdn_beta interleaved along N as
    // [d_model, 2*n_gdn_heads], firing the M=1 path as one GEMV instead of two. Built at load
    // time when both are FP16/BF16 + same shape; null on GGUF/MXFP4 (falls back to two-call
    // path). Superseded by gdn_input_packed when the full 4-way fusion fires.
    Tensor gdn_alpha_beta_packed;

    // Full GDN input fusion: stacks ssm_in+gdn_gate+gdn_alpha+gdn_beta along N into one
    // [total_out, d_model] weight (total_out = conv_channels+inner+2*n_heads). One GEMV
    // produces all four outputs; run_gdn slices:
    //   [0, conv_channels)                         -> xBC (conv1d input)
    //   [conv_channels, conv_channels+inner)       -> z / gate_out
    //   [conv_channels+inner, ...+n_heads)         -> alpha
    //   [conv_channels+inner+n_heads, total_out)   -> beta
    // A copy: ssm_in/gdn_gate/gdn_alpha/gdn_beta stay live (prefill reads them). Phase 4b frees
    // this pack once its FP8 sidecar exists (only n == 1 reads it); .data stays as the cache key.
    Tensor gdn_input_packed;
    int gdn_packed_conv_channels = 0;
    int gdn_packed_inner = 0;
    int gdn_packed_n_heads = 0;

    // Router bias (Nemotron MoE)
    Tensor moe_router_bias;

    // Per-expert output scale (Gemma 4): one scalar per expert, applied to each
    // expert's down-projection output BEFORE the routing weighted sum. Loaded
    // from `blk.X.ffn_down_exps.scale` (shape [n_expert]).
    Tensor expert_down_scale;

    // GPTQ quantized weights (temporary — dequantized to FP16 during upload)
    struct GPTQWeight {
        Tensor qweight;  // packed INT32
        Tensor qzeros;   // zero points
        Tensor scales;   // per-group scales (FP16)
        Tensor g_idx;    // group index (optional, for desc_act)
        int bits = 0;
        int group_size = 128;
        bool desc_act = false;  // config-declared activation reordering
        bool awq_gemm = false;  // AWQ GEMM layout (qweight [K, N/8]), dequant via dequant_awq4
        int zero_offset = -1;   // gptq::ZeroFormat: 1 = gptq v1, 0 = gptq_v2, -1 = unchecked (refused)
    };
    GPTQWeight gptq_q, gptq_k, gptq_v, gptq_o;
    GPTQWeight gptq_gate, gptq_up, gptq_down;
};

}  // namespace imp
