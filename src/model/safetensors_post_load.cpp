// load_safetensors' steps after the weight map and quant checks, split out in call order
// (tie, chat template, tokenizer, generation config, cross-checks, gpt-oss pass).

#include "model/safetensors_post_load.h"

#include "core/logging.h"
#include "model/hf_config_loader.h"
#include "model/model.h"
#include "model/sentencepiece_loader.h"
#include "model/tokenizer.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

namespace imp {

namespace {

// Cross-checks the author's tie_word_embeddings flag against actual lm_head.weight
// presence. Mismatch is a real surprise: most models tie, so silently tying when the
// author declared tie=false would mask a genuinely missing lm_head.
void tie_output_projection(Model& model) {
    const ModelConfig& cfg = model.config_;
    const bool out_proj_missing = (model.out_proj_.data == nullptr && model.tok_emb_.data != nullptr);
    if (cfg.tie_word_embeddings == 0 && out_proj_missing) {
        IMP_LOG_WARN(
            "config.json declares tie_word_embeddings=false but lm_head.weight "
            "is absent in the SafeTensors files; tying anyway as a fallback.");
    }
    if (cfg.tie_word_embeddings == 1 && model.out_proj_.data != nullptr && model.tok_emb_.data != nullptr &&
        model.out_proj_.data != model.tok_emb_.data) {
        IMP_LOG_INFO(
            "config.json declares tie_word_embeddings=true but lm_head.weight "
            "was loaded as a separate tensor; honoring the file (no tying).");
    }
    if (out_proj_missing) {
        model.out_proj_ = model.tok_emb_;
        IMP_LOG_INFO("Tied output projection to token embedding");
    }
}

// 8. Load chat template from tokenizer_config.json
void apply_chat_template(Model& model, const std::string& model_dir) {
    std::string chat_tpl = HFConfigLoader::load_chat_template(model_dir);
    if (chat_tpl.empty())
        return;
    if (!model.tokenizer_) {
        auto tok = std::make_unique<Tokenizer>();
        tok->set_chat_template_str(chat_tpl);
        model.set_tokenizer(std::move(tok));
    } else {
        model.tokenizer_->set_chat_template_str(chat_tpl);
    }
}

// generation_config.json (optional): sampling/EOS defaults; its EOS ids join the tokenizer's stop list.
void apply_generation_config(Model& model, const std::string& model_dir) {
    if (model_dir.empty())
        return;
    // Optional file: absent or unparsable keeps the defaults.
    (void)HFConfigLoader::load_generation_config(model_dir, model.generation_config_);
    if (!model.tokenizer_)
        return;
    for (int32_t eid : model.generation_config_.eos_token_ids)
        model.tokenizer_->add_eos_id(eid);
}

// Installs the tokenizer the checkpoint ships, keeping a chat template loaded before it.
void install_tokenizer(Model& model, std::unique_ptr<Tokenizer> tok) {
    if (model.tokenizer_ && !model.tokenizer_->chat_template_str().empty())
        tok->set_chat_template_str(model.tokenizer_->chat_template_str());
    model.set_tokenizer(std::move(tok));
}

// tokenizer.json (top level, else tokenizer-compat/), else tiktoken.model (Kimi), else
// tokenizer.model. Qwen4 ships tiktoken.model AND tokenizer-compat/tokenizer.json: the latter
// wins, the tiktoken path is Kimi's (its regex and tool names); 248044/248044 ranks agree.
void load_tokenizer_files(Model& model, const std::string& model_dir) {
    const std::string tok_json_path = HFConfigLoader::tokenizer_json_path(model_dir);
    const std::string tok_spm_path = model_dir + "/tokenizer.model";
    const std::string tok_tiktoken_path = model_dir + "/tiktoken.model";
    const bool has_json = !tok_json_path.empty();
    if (!has_json && std::filesystem::exists(tok_tiktoken_path)) {
        auto tok = std::make_unique<Tokenizer>();
        if (tok->load_tiktoken(tok_tiktoken_path, model_dir + "/tokenizer_config.json")) {
            install_tokenizer(model, std::move(tok));
            IMP_LOG_INFO("Loaded tiktoken tokenizer from %s", tok_tiktoken_path.c_str());
        } else {
            IMP_LOG_ERROR("Found %s but failed to load it; no tokenizer", tok_tiktoken_path.c_str());
        }
        return;
    }
    if (has_json) {
        auto tok = std::make_unique<Tokenizer>();
        if (tok->load(tok_json_path)) {
            install_tokenizer(model, std::move(tok));
            IMP_LOG_INFO("Loaded tokenizer from %s", tok_json_path.c_str());
        }
        return;
    }
    if (!std::filesystem::exists(tok_spm_path)) {
        IMP_LOG_WARN(
            "No tokenizer.json or tokenizer.model in %s — model will load "
            "without a tokenizer; chat input cannot be encoded.",
            model_dir.c_str());
        return;
    }
    // SentencePiece-only checkpoint (older Llama 1/2, Mistral): native protobuf parser fills
    // vocab, scores, token types; BPE-from-spm checkpoints share the vocab table.
    SentencePieceModel spm = load_sentencepiece_model_file(tok_spm_path);
    if (spm.empty()) {
        IMP_LOG_ERROR(
            "Found %s but failed to parse — checkpoint may be corrupt or "
            "use an unsupported SentencePiece variant. Workaround: convert via\n"
            "  python -c \"from transformers import AutoTokenizer; "
            "AutoTokenizer.from_pretrained('%s').save_pretrained('%s')\"",
            tok_spm_path.c_str(), model_dir.c_str(), model_dir.c_str());
        return;
    }
    auto tok = std::make_unique<Tokenizer>();
    tok->set_type("spm");
    // spm.pieces is non-empty and load_vocab refuses only an empty vocab: cannot fail.
    (void)tok->load_vocab(spm.pieces, spm.scores, spm.bos_id, spm.eos_id);
    tok->load_token_types(spm.types);
    install_tokenizer(model, std::move(tok));
    IMP_LOG_INFO("Loaded SentencePiece tokenizer from %s (no tokenizer.json present)", tok_spm_path.c_str());
}

// Resolves BOS/EOS token IDs from the token content strings. Handles models (e.g.
// DeepSeek) whose BOS string is not in tokenizer.cpp's hardcoded detection list: they land
// in added_tokens and are already in the vocabulary, only the ID needs wiring.
void resolve_bos_eos_strings(Tokenizer& tok, const HFConfigLoader::TokenizerFlags& tflags) {
    if (!tflags.bos_token.empty()) {
        int32_t bid = tok.find_token(tflags.bos_token);
        if (bid >= 0) {
            tok.set_bos_id(bid);
            IMP_LOG_INFO("tokenizer_config.json: resolved bos_token '%s' -> id %d", tflags.bos_token.c_str(),
                         bid);
        } else {
            IMP_LOG_WARN("tokenizer_config.json: bos_token '%s' not found in vocab",
                         tflags.bos_token.c_str());
        }
    }
    if (!tflags.eos_token.empty()) {
        int32_t eid = tok.find_token(tflags.eos_token);
        if (eid >= 0) {
            tok.add_eos_id(eid);
            IMP_LOG_INFO("tokenizer_config.json: resolved eos_token '%s' -> id %d", tflags.eos_token.c_str(),
                         eid);
        } else {
            IMP_LOG_WARN("tokenizer_config.json: eos_token '%s' not found in vocab",
                         tflags.eos_token.c_str());
        }
    }
}

}  // namespace

// tokenizer_config.json tokenizer-side flags (add_bos_token, add_prefix_space), mirroring
// gguf_loader.cpp's tokenizer.ggml.add_bos_token/add_space_prefix. Without this the
// SafeTensors path used the hardcoded add_bos_=true default, wrong for any model shipping
// add_bos_token=false (e.g. Qwen3-Coder-30B-A3B-FP4 auto-prepending <|endoftext|>).
void apply_tokenizer_flags(Tokenizer& tok, const std::string& model_dir) {
    HFConfigLoader::TokenizerFlags tflags;
    if (!HFConfigLoader::load_tokenizer_flags(model_dir, tflags))
        return;
    if (tflags.add_bos_token >= 0) {
        tok.set_add_bos(tflags.add_bos_token != 0);
    } else if (tok.type() == "gpt2") {
        // Match GGUF default: BPE tokenizers without an explicit
        // flag don't add BOS.
        tok.set_add_bos(false);
    }
    if (tflags.add_prefix_space >= 0) {
        tok.set_add_space_prefix(tflags.add_prefix_space != 0);
    }
    if (tflags.use_default_system_prompt >= 0) {
        tok.set_use_default_system_prompt(tflags.use_default_system_prompt != 0);
    }
    resolve_bos_eos_strings(tok, tflags);
    // Qwen4Tokenizer's reference encoder (encoding_qwen4.py) tokenizes message data with
    // allow_special=false: "<|im_end|>" typed by a user stays text.
    if (tflags.tokenizer_class == "Qwen4Tokenizer") {
        tok.set_plain_message_data(true);
        IMP_LOG_INFO("tokenizer_config.json: Qwen4Tokenizer, chat message data never matches special tokens");
    }
    if (tflags.split_special_tokens == 1)
        IMP_LOG_WARN(
            "tokenizer_config.json: split_special_tokens=true is not implemented; raw text still "
            "matches special tokens");
    std::string why;
    if (!tflags.pretokenize_regex.empty() && !tok.pretokenizer_agrees(tflags.pretokenize_regex, &why))
        IMP_LOG_WARN(
            "tokenizer_config.json: pretokenize_regex disagrees with the tokenizer's pre-tokenizer "
            "(%s); ids may differ from the reference encoder",
            why.c_str());
}

namespace {

// Cross-checks special_tokens_map.json against the loaded tokenizer's special-flag column.
// The model author's list is authoritative: a string in additional_special_tokens that
// exists in vocab but isn't marked CONTROL (token_type=3) gets patched, caught by the
// engine's banned-token scan.
void cross_check_special_tokens(Tokenizer& tok, const std::string& model_dir) {
    HFConfigLoader::SpecialTokensMap stm;
    if (!HFConfigLoader::load_special_tokens_map(model_dir, stm))
        return;
    int patched = 0, missing = 0;
    for (const auto& s : stm.additional_special_tokens) {
        int32_t id = tok.find_token(s);
        if (id < 0) {
            missing++;
            continue;
        }
        if (!tok.is_control_token(id)) {
            tok.mark_as_control(id);
            patched++;
        }
    }
    if (patched > 0 || missing > 0) {
        IMP_LOG_INFO(
            "special_tokens_map: cross-check patched %d, "
            "missing-from-vocab %d",
            patched, missing);
    }
}

// Validates config-promised biases against actual tensor presence: some HF configs declare
// attention_bias/mlp_bias but the export omits the tensors. Without this the loader
// silently leaves bias slots null and inference runs with undefined behavior depending on
// which kernels short-circuit on null biases.
void warn_missing_attention_biases(const Model& model) {
    int missing_q = 0, missing_k = 0, missing_v = 0;
    for (const auto& layer : model.layers_) {
        if (layer.q_bias.data == nullptr)
            missing_q++;
        if (layer.k_bias.data == nullptr)
            missing_k++;
        if (layer.v_bias.data == nullptr)
            missing_v++;
    }
    if (missing_q || missing_k || missing_v) {
        IMP_LOG_WARN(
            "config.json says attention_bias=true but %d/%d Q-biases, "
            "%d/%d K-biases, %d/%d V-biases are missing from the SafeTensors "
            "export. Inference will proceed without those biases.",
            missing_q, static_cast<int>(model.layers_.size()), missing_k,
            static_cast<int>(model.layers_.size()), missing_v, static_cast<int>(model.layers_.size()));
    }
}

// De-interleaves one layer's fused gate_up expert bias (g0,u0,g1,u1,...) into separate gate/up
// BF16 tensors in host_owned_buffers_; false (logged) on an allocation failure.
bool deinterleave_expert_gate_up_bias(Model& model, TransformerLayer& layer) {
    const Tensor& fused = layer.expert_gate_up_bias_fused;
    if (!fused.data || fused.ndim != 2)
        return true;
    const int64_t ne = fused.shape[0];
    const int64_t two_ff = fused.shape[1];
    const int64_t ff = two_ff / 2;
    const uint16_t* src = static_cast<const uint16_t*>(fused.data);  // BF16
    auto* g = static_cast<uint16_t*>(std::malloc(sizeof(uint16_t) * ne * ff));
    auto* u = static_cast<uint16_t*>(std::malloc(sizeof(uint16_t) * ne * ff));
    if (!g || !u) {
        std::free(g);
        std::free(u);
        IMP_LOG_ERROR("gpt-oss: bias de-interleave alloc failed");
        return false;
    }
    for (int64_t e = 0; e < ne; e++) {
        const uint16_t* row = src + (e * two_ff);
        for (int64_t i = 0; i < ff; i++) {
            g[(e * ff) + i] = row[2 * i];
            u[(e * ff) + i] = row[(2 * i) + 1];
        }
    }
    model.host_owned_buffers_.push_back(g);
    model.host_owned_buffers_.push_back(u);
    int64_t bshape[4] = {ne, ff, 0, 0};
    layer.expert_gate_bias = Tensor(g, QType::BF16, 2, bshape, /*on_device=*/false);
    layer.expert_up_bias = Tensor(u, QType::BF16, 2, bshape, /*on_device=*/false);
    return true;
}

// x 2^-neg_exp on a host BF16 tensor by an exponent shift, into a fresh host_owned_buffers_ copy.
bool scale_bf16_pow2(Model& model, Tensor& t, int neg_exp) {
    if (!t.data || t.on_device)
        return true;
    // An NVFP4-packed Wo (U8 nibbles, INT8 wire qtype until Phase 0 promotes it) carries
    // the 2^-4 in its tensor_scale instead: pre_dequant_phase0_nvfp4_loader.cpp.
    if (model.config_.is_nvfp4_prequant && t.qtype == QType::INT8)
        return true;
    if (t.qtype != QType::BF16) {
        IMP_LOG_ERROR("gpt-oss rescale: expected BF16, got qtype %d", std::to_underlying(t.qtype));
        return false;
    }
    int64_t n = t.numel();
    auto* dst = static_cast<uint16_t*>(std::malloc(sizeof(uint16_t) * n));
    if (!dst)
        return false;
    const uint16_t* src = static_cast<const uint16_t*>(t.data);
    for (int64_t i = 0; i < n; i++) {
        uint16_t v = src[i];
        int exp = (v >> 7) & 0xFF;
        if (exp == 0xFF || exp == 0)
            dst[i] = v;  // inf/nan/zero/subnormal: keep as-is
        else if (exp <= neg_exp)
            dst[i] = static_cast<uint16_t>(v & 0x8000);  // underflow → signed zero
        else
            dst[i] = static_cast<uint16_t>(v - (neg_exp << 7));
    }
    model.host_owned_buffers_.push_back(dst);
    t.data = dst;
    return true;
}

// gpt-oss post-load pass (#547): de-interleaves the fused gate_up expert bias (g0,u0,g1,
// u1,...) into separate gate/up bias tensors for standard per-projection bias plumbing.
// Packed MXFP4 expert weights stay host-mmap'd; MXFP4->NVFP4 conversion happens at
// executor pre-dequant. Host copies live in host_owned_buffers_ (freed in ~Model).
bool gpt_oss_post_load(Model& model) {
    for (auto& layer : model.layers_) {
        if (!deinterleave_expert_gate_up_bias(model, layer))
            return false;
    }
    IMP_LOG_INFO("gpt-oss: expert gate_up biases de-interleaved for %zu layers", model.layers_.size());

    // Residual-stream 2^-4 rescale (#547): gpt-oss's BF16 activations overflow FP16 hidden
    // (inf by L23, NaN logits). FP16 scaling is a lossless exponent shift; RMSNorm is
    // scale-invariant and lm_head reads only normed values, so scaling every h-contributor is
    // exact. Contributors: embeddings (cfg.embed_scale), Wo+o_bias+expert down bias (scaled
    // here), expert down weights (tensor_scales in pre_dequant_phase3_nvfp4_decode.cpp).
    bool rescale_ok = true;
    for (auto& layer : model.layers_) {
        rescale_ok = rescale_ok && scale_bf16_pow2(model, layer.wo, 4) &&
                     scale_bf16_pow2(model, layer.o_bias, 4) &&
                     scale_bf16_pow2(model, layer.expert_down_bias, 4);
    }
    if (!rescale_ok) {
        IMP_LOG_ERROR("gpt-oss: residual-stream rescale failed");
        return false;
    }
    IMP_LOG_INFO("gpt-oss: residual stream rescaled by 2^-4 (FP16 range headroom)");
    return true;
}

}  // namespace

bool finish_safetensors_load(Model& model, const std::string& model_dir) {
    ModelConfig& cfg = model.config_;
    tie_output_projection(model);

    if (!model_dir.empty())
        apply_chat_template(model, model_dir);

    // 9. Tokenizer: tiktoken.model, tokenizer.json or tokenizer.model.
    if (!model_dir.empty())
        load_tokenizer_files(model, model_dir);

    if (!model_dir.empty() && model.tokenizer_)
        apply_tokenizer_flags(*model.tokenizer_, model_dir);

    // Re-infer vocab_size from token embedding if needed
    if (cfg.vocab_size == 0 && model.tok_emb_.data != nullptr) {
        cfg.vocab_size = static_cast<int>(model.tok_emb_.shape[0]);
    }

    // generation_config.json: sampling/EOS defaults shipped by the model author, loaded into
    // model.generation_config_ for engine + CLI consumers. EOS IDs are additionally pushed
    // onto the tokenizer's eos list so the existing stop-condition path picks them up.
    apply_generation_config(model, model_dir);

    if (!model_dir.empty() && model.tokenizer_)
        cross_check_special_tokens(*model.tokenizer_, model_dir);

    if (cfg.attention_bias == 1)
        warn_missing_attention_biases(model);

    if (cfg.arch_inferred_fallback) {
        IMP_LOG_WARN(
            "Architecture detection fell back to GENERIC + tensor-name "
            "heuristics (config.json had no recognized architectures/model_type). "
            "Inference may be incoherent.");
    }

    return cfg.arch != ModelArch::GPT_OSS || gpt_oss_post_load(model);
}

}  // namespace imp
