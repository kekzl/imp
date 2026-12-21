#pragma once

#include <string>

#include "core/qtype.h"

namespace imp {

enum class ModelArch {
    LLAMA,
    MISTRAL,
    MIXTRAL,
    DEEPSEEK,
    NEMOTRON_H_MOE,
    QWEN3,
    QWEN3_MOE,
    QWEN35,
    QWEN35_MOE,
    QWEN36_MOE,
    QWEN4_EXP,  // Qwen3.8-Flash-Next (model_type qwen4_exp): GDN + QSA hybrid, 512-expert MoE,
                // gated residual, n-gram PLE. Loader + experts land first; the new blocks follow.
                // Qwen4-35B-A3B (model_type qwen4_moe) loads here too: same modeling code.
    GPT_OSS,
    GEMMA3,
    GEMMA4,
    LLAMA4,
    NOMIC_BERT,  // encoder-only embedder (#836): bidirectional, post-LN, mean-pool
    GRANITE,     // GraniteForCausalLM: Llama block + attention/embedding/residual multipliers (#2412)
    QWEN3_NEXT,  // Qwen3NextForCausalLM (Qwen3-Coder-Next): the QWEN36_MOE block, fused qkvz/ba GDN inputs
    OLMO3,       // Olmo3ForCausalLM: post-norm-only block, full-width QK-norm, 3:1 sliding/full layers
    LFM2,        // Lfm2(Moe)ForCausalLM: gated short-conv layers (conv state in the SSM pool) + GQA layers
    COHERE2,     // Cohere2MoeForCausalLM: parallel block, 3:1 SWA (RoPE) / full (NoPE) layers, sigmoid MoE
    BAILING_HYBRID,  // BailingMoeV3ForCausalLM (Ling-3.0): 3:1 KDA (gdn_kda) / MLA layers, grouped sigmoid
                     // MoE
    KIMI_LINEAR,  // KimiLinearForCausalLM: 3:1 KDA (softplus gate, LoRA f/g) / MLA NoPE layers, sigmoid MoE
    FLINT,  // FlintForCausalLM: Qwen3-MoE block + learned sinks, SWA (RoPE) / full (NoPE) layers, sigmoid MoE
    INKLING2,      // Inkling2LoopForConditionalGeneration: loop core (3 passes), distance-bias attention with
                   // per-token sinks, short convs, 128-expert MoE; own forward (exec/inkling_forward.h)
    MUSE_GLIMMER,  // MuseGlimmerForConditionalGeneration (text): sandwich norms, 3:1 SWA (RoPE) / full (NoPE)
                   // layers, attention output gate, scaled weightless QK-norm (muse_glimmer_tensors.cpp)
    GENERIC,       // stays last: tests/test_model_profile_table.cpp walks 0..GENERIC
};

const char* model_arch_name(ModelArch arch);

// Loader traits, one column each in kArchRegistry (model.cpp); a row must state all three (B-120).
// SafeTensors block norms store W with gamma = 1 + W (5 Qwen GDN-family archs); GGUF bakes the +1 in.
[[nodiscard]] bool norm_gamma_is_delta(ModelArch arch);
// SafeTensors forces rope_neox: the row's interleaved default relies on GGUF's Q/K pre-permutation (#503).
[[nodiscard]] bool safetensors_forces_neox_rope(ModelArch arch);
// The error load_gguf throws for a SafeTensors-only arch (9 today); nullptr = GGUF loads.
[[nodiscard]] const char* gguf_refusal(ModelArch arch);

// True iff this arch family is empirically verified safe to honor a kv_cache_quant_algo=FP8
// hint by default. Long-context quality gate for kv_cache.dtype=auto; see model.cpp for
// per-family evidence. Keep conservative.
[[nodiscard]] bool kv_fp8_hint_default_safe(ModelArch arch);

// True iff safe for default FP8 KV with no checkpoint hint (GGUF never carries one).
// Stricter bar than the hint list: the family must gate ~neutral, not merely <=1.5%. See
// model.cpp for per-family evidence and exclusions.
[[nodiscard]] bool kv_fp8_no_hint_default_safe(ModelArch arch);

// True iff measured safe for default NVFP4 KV. A capacity gate, not a speed one: on a GDN
// hybrid only attention layers hold a KV cache, so the dtype decides how much context fits.
// See model.cpp for per-family measurements.
[[nodiscard]] bool kv_nvfp4_default_safe(ModelArch arch);

// Auto max_seq_len ceiling for this family, 0 = the runtime default (kAutoMaxSeqLenCap).
// kLongContextAutoCap for families with NIAH past 131072 tokens (model.cpp); the model's declared
// context and the card's VRAM still bound it, so a 96 GB card reaches it where a 32 GB one may not.
inline constexpr int kLongContextAutoCap = 262144;
// No family ceiling: the model's declared context and the card's KV room decide (QWEN4_EXP).
inline constexpr int kModelWindowAutoCap = 0x7fffffff;
[[nodiscard]] int auto_max_seq_len_cap(ModelArch arch);

// attention.sparse_topk_tokens / sparse_prefill_topk_tokens = -1 (auto): budget in tokens
// for this family, 0 = stays dense. Only families that passed NIAH + PPL + tok/s on every
// hero model get a budget (#2405, #2406; per-family numbers in model.cpp).
[[nodiscard]] int sparse_decode_default_tokens(ModelArch arch);
[[nodiscard]] int sparse_prefill_default_tokens(ModelArch arch);

// How many times the auto default's KV bytes/token an explicit dtype pin costs; 0 or 1 =
// free. Only families whose auto default is NVFP4 can lose here. A pin can invert without
// the config changing: e.g. IMP_KV_FP8=1 doubled bytes/token once the default flipped to
// NVFP4 (docs/archive/plans/2026-08-29-qwen38-long-context-posture.md, trap 1).
int kv_pin_context_cost_factor(ModelArch arch, QType pinned);

// True when the KV dtype was CHOSEN rather than auto-resolved: a CLI flag sets the engine
// enum directly, imp.conf sets a string the resolver reads. Answers only "did the operator
// pick this"; whether the pick costs anything is kv_pin_context_cost_factor's question.
[[nodiscard]] bool kv_dtype_is_explicit_pin(QType cli_dtype, const std::string& conf_dtype);

// max_seq_len from its two operator surfaces: preset (--max-seq-len/C-API) and file_key
// (runtime.max_seq_len). Rule: preset>0 wins, else file_key, else 0 (auto) - CLI beats
// file (AUDIT_ARCH_2026 G-5, the resolver used to let the file key overwrite the flag).
int max_seq_len_operator_value(int preset, int file_key);

// C API enum value for this architecture.
int model_arch_c_api_id(ModelArch arch);

// Sampling defaults from registry.
struct SamplingDefaults;
void model_arch_sampling_defaults(ModelArch arch, float& temperature, float& top_p, int& top_k);

// Parse architecture string (e.g. from GGUF "general.architecture")
ModelArch parse_model_arch(const std::string& s);

// True for encoder-only (BERT-style) architecture strings (bge/e5/nomic/jina GGUF ids). No
// causal LM head, need pooling; the generic-decoder fallback "succeeds" then hits a CUDA
// IMA on first request (#818). Loaders must reject with a clear error instead.
bool is_encoder_only_arch(const std::string& s);

// Apply arch-specific config defaults (call after loading metadata)
struct ModelConfig;
void apply_arch_defaults(ModelConfig& cfg);

}  // namespace imp
