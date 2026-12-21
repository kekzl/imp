#pragma once

#include "model/generation_config.h"
#include "model/model_config.h"
#include "model/model_arch.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace imp {

struct VisionModel;  // vision/vision_model.h — only a pointer is needed here

// HF "proportional" RoPE (Gemma 4 full_attention): pair p < int(factor*hd/2) gets
// theta^(-2p/hd), every other pair 0 (unrotated). hd=512, factor 0.25: 64 of 256 pairs.
std::vector<float> proportional_rope_inv_freqs(float theta, int head_dim, float partial_factor);

// Gemma-4 num_kv_shared_layers: the last n_shared layers read the K/V of the last earlier layer of
// the same type (HF Gemma4TextAttention store_full_length_kv). [l] = source or -1; empty when
// n_shared <= 0 or a type has no earlier layer. E4B (42 layers, 18 shared): 24..41 -> 22 / 23.
std::vector<int> gemma4_kv_source_layers(const std::vector<uint8_t>& swa_layers, int n_shared);

struct HFConfigLoader {
    // Loads config.json, populates ModelConfig; only overwrites fields present in the JSON.
    // out_vision_tower, when non-null and the checkpoint carries a supported vision tower,
    // receives a VisionModel with only its config filled; weights are weight_map's half.
    [[nodiscard]] static bool load_config(const std::string& model_dir, ModelConfig& cfg,
                            std::unique_ptr<VisionModel>* out_vision_tower = nullptr);

    // Defined in model/generation_config.h; model.h holds it by value without this header.
    using GenerationConfig = imp::GenerationConfig;

    // Load generation_config.json. Returns true if file found and parsed.
    // Only fields present in the JSON are populated; the rest stay at sentinel.
    [[nodiscard]] static bool load_generation_config(const std::string& model_dir, GenerationConfig& cfg);

    // Load chat_template string from tokenizer_config.json, else chat_template.jinja, else
    // tokenizer-compat/chat_template.jinja. Returns empty string if not found.
    static std::string load_chat_template(const std::string& model_dir);

    // tokenizer.json to load: <dir>/tokenizer.json, else <dir>/tokenizer-compat/tokenizer.json
    // (Qwen4 ships tiktoken.model at the top, the HF tokenizer there), else "".
    static std::string tokenizer_json_path(const std::string& model_dir);

    // Authoritative special-token declarations from special_tokens_map.json. tokenizer.json's
    // special:true flag is normally a faithful copy but conversions can drop it; cross-checking
    // patches the gap before the engine builds its banned-token list.
    struct SpecialTokensMap {
        std::vector<std::string> additional_special_tokens;
        std::string bos_token;  // empty if not specified
        std::string eos_token;
        std::string pad_token;
        std::string unk_token;
    };
    [[nodiscard]] static bool load_special_tokens_map(const std::string& model_dir, SpecialTokensMap& out);

    // Tokenizer-side flags from tokenizer_config.json; GGUF equivalent is
    // tokenizer.ggml.add_bos_token / add_space_prefix. Sentinel -1=absent, 0=false, 1=true.
    // Caller default matches GGUF: gpt2-style tokenizers default add_bos=false, else true.
    struct TokenizerFlags {
        int add_bos_token = -1;
        int add_eos_token = -1;
        int add_prefix_space = -1;
        // use_default_system_prompt:false means the chat-template apply path must NOT auto-fill
        // the template's hardcoded default system message (Mistral-Small-3.2's 600-token default).
        int use_default_system_prompt = -1;
        // BOS/EOS token strings from tokenizer_config.json (plain string or AddedToken object).
        // Empty if absent; resolves the BOS/EOS id for models whose BOS string isn't in the
        // hardcoded detection list.
        std::string bos_token;
        std::string eos_token;
        // tokenizer_class (Qwen4Tokenizer: plain message data), split_special_tokens (-1 unset),
        // pretokenize_regex (Qwen4: the reference encoder's tiktoken pattern).
        std::string tokenizer_class;
        int split_special_tokens = -1;
        std::string pretokenize_regex;
    };
    [[nodiscard]] static bool load_tokenizer_flags(const std::string& model_dir, TokenizerFlags& out);

    // GPTQ quantization config: quantize_config.json, else config.json quantization_config
    // with quant_method gptq. checkpoint_format from "checkpoint_format" or "format" (GPTQModel).
    struct GPTQConfig {
        int bits = 0;  // 4 or 8
        int group_size = 128;
        bool desc_act = false;
        std::string checkpoint_format;  // "" = unspecified (AutoGPTQ default: gptq v1)
    };
    [[nodiscard]] static bool load_gptq_config(const std::string& model_dir, GPTQConfig& cfg);

    // Source format of NVFP4 quantization metadata.
    enum class NvFP4Format {
        MODELOPT,        // hf_quant_config.json from NVIDIA Model Optimizer
        LLM_COMPRESSOR,  // recipe.yaml from vllm-project/llm-compressor
    };

    // NVFP4 quantization config. Sourced from hf_quant_config.json (modelopt)
    // or recipe.yaml (llm-compressor) — see `format` field for which.
    struct NvFP4Config {
        int group_size = 16;                       // micro-scale group (default: 16 for NVFP4)
        std::string kv_cache_quant_algo;           // "FP8" or empty (modelopt only, any quant_algo)
        std::vector<std::string> exclude_modules;  // e.g. ["lm_head"]
        NvFP4Format format = NvFP4Format::MODELOPT;
        // Modelopt quant_algo:MIXED_PRECISION: a per-tensor quantized_layers table instead of one
        // global algorithm (Nemotron-3.5: Mamba in/out on FP8, MoE experts on NVFP4). Only counts
        // are kept; storage tier is decided from each tensor's actual dtype at load.
        bool mixed_precision = false;
        int n_nvfp4_tensors = 0;
        int n_fp8_tensors = 0;
        int n_other_tensors = 0;  // an algorithm this build does not recognise
        int n_a16_attn_tensors = 0;  // self_attn.* entries declared W4A16_NVFP4
        int n_a4_attn_tensors = 0;   // self_attn.* entries declared NVFP4 (4-bit activations)
    };
    // True: an NVFP4 checkpoint. False on a Modelopt file with another quant_algo (FP8) still fills
    // kv_cache_quant_algo: the KV hint is the file's, not the weight format's.
    [[nodiscard]] static bool load_nvfp4_config(const std::string& model_dir, NvFP4Config& cfg);

    // True if config.json declares a vision_config this build can build a tower from. Must
    // run before load_config(): shards are mapped first and a dropped shard cannot be
    // recovered. Only answers "worth keeping tensors for"; geometry is validated by load_config().
    [[nodiscard]] static bool probe_vision_tower(const std::string& model_dir);

    // MXFP4 quantization config (e.g. GPT-OSS): config.json quantization_config,
    // quant_method=="mxfp4". Only metadata is parsed; the SafeTensors decode path is not
    // implemented (use GGUF for MXFP4 inference).
    struct MxFP4Config {
        int block_size = 32;  // E8M0 scale per 32 elements is the standard
    };
    [[nodiscard]] static bool load_mxfp4_config(const std::string& model_dir, MxFP4Config& cfg);

    // AWQ (Activation-aware Weight Quantization) config. Sourced from
    // `quantization_config` in `config.json` or a separate `quant_config.json`.
    // 4-bit GEMM with zero points dequantizes (#2205); load_safetensors refuses the rest.
    struct AWQConfig {
        int bits = 4;            // typically 4
        int group_size = 128;    // typical AWQ group_size
        bool zero_point = true;  // AWQ uses zero-points by default
        std::string version;     // "gemm", "gemv", "marlin", or empty
    };
    [[nodiscard]] static bool load_awq_config(const std::string& model_dir, AWQConfig& cfg);

    // Map HF architecture class name to imp ModelArch.
    static ModelArch map_architecture(const std::string& hf_arch);
};

}  // namespace imp
