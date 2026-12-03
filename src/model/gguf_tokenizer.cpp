// STATUS: LEGACY/MAINTENANCE MODE (see gguf_loader.cpp). GGUF tokenizer.ggml.* metadata -> Tokenizer,
// split out of load_gguf in call order.

#include "core/logging.h"
#include "model/fim.h"
#include "model/gguf_loader_internal.h"
#include "model/tokenizer.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace imp {

namespace {

using GgufMetadata = std::unordered_map<std::string, GGUFValue>;

// FIM ids (#2201): current keys, then the older prefix/suffix/middle names; out-of-vocab ids dropped.
void load_fim_meta_ids(const GgufMetadata& metadata, Tokenizer& tok, int64_t n_vocab) {
    const std::pair<int, const char*> fim_keys[] = {
        {kFimPre, "tokenizer.ggml.fim_pre_token_id"}, {kFimSuf, "tokenizer.ggml.fim_suf_token_id"},
        {kFimMid, "tokenizer.ggml.fim_mid_token_id"}, {kFimPad, "tokenizer.ggml.fim_pad_token_id"},
        {kFimRep, "tokenizer.ggml.fim_rep_token_id"}, {kFimSep, "tokenizer.ggml.fim_sep_token_id"},
        {kFimPre, "tokenizer.ggml.prefix_token_id"},  {kFimSuf, "tokenizer.ggml.suffix_token_id"},
        {kFimMid, "tokenizer.ggml.middle_token_id"}};
    for (const auto& [role, key] : fim_keys) {
        auto it = metadata.find(key);
        if (it == metadata.end() || tok.fim_meta_id(role) >= 0)
            continue;
        const auto id = static_cast<int64_t>(val_uint(it->second));
        if (id >= 0 && id < n_vocab)
            tok.set_fim_meta_id(role, static_cast<int32_t>(id));
    }
}

// Detect tokenizer type (default: SentencePiece)
std::string gguf_tokenizer_type(const GgufMetadata& metadata) {
    auto it_tok_model = metadata.find("tokenizer.ggml.model");
    std::string tok_type = "spm";
    if (it_tok_model != metadata.end()) {
        const std::string& tm = it_tok_model->second.str_val;
        if (tm == "gpt2")
            tok_type = "gpt2";
        // Gemma-4 uses SPM-style BPE: ▁ for spaces + BPE merge ranks.
        else if (tm == "gemma4")
            tok_type = "gemma4";
        // BERT WordPiece (#836, nomic-bert embedder).
        else if (tm == "bert")
            tok_type = "bert";
    }
    return tok_type;
}

// Pre-tokenizer, NFC, add_bos and add_space_prefix flags.
void gguf_tokenizer_flags(Tokenizer& tok, const GgufMetadata& metadata, const std::string& tok_type) {
    // Pre-tokenizer type (e.g. "default", "llama3", "deepseek-llm", "qwen2")
    auto it_pre = metadata.find("tokenizer.ggml.pre");
    const bool has_pre = it_pre != metadata.end() && !it_pre->second.str_val.empty();
    if (has_pre) {
        tok.set_pre_tokenizer(it_pre->second.str_val);
        IMP_LOG_INFO("Tokenizer pre-tokenizer: %s", it_pre->second.str_val.c_str());
    }
    // GGUF drops tokenizer.json's normalizer; of the HF sources only Qwen's declares NFC. No pre key
    // (Gemma-4) is not Qwen: NFC there composed "e" + U+0301 that HF keeps apart.
    if (tok_type != "bert")
        tok.set_nfc(has_pre && (tok.pre_tokenizer() == "qwen2" || tok.pre_tokenizer() == "qwen35"));

    // add_bos_token flag (Qwen3: 0, LLaMA: 1)
    auto it_add_bos = metadata.find("tokenizer.ggml.add_bos_token");
    if (it_add_bos != metadata.end()) {
        tok.set_add_bos(val_uint(it_add_bos->second) != 0);
    } else if (tok_type == "gpt2") {
        // No add_bos_token key: BOS only for the Llama 3 family, as llama.cpp does (#2520).
        tok.set_add_bos(gguf_default_add_bos(tok.pre_tokenizer()));
    }

    // Gemma-4: always add BOS regardless of GGUF metadata.
    // Some GGUF converters (ggml-org) set add_bos=false incorrectly.
    // llama.cpp forces add_bos=true for Gemma-4 (see llama-vocab.cpp "override").
    if (tok_type == "gemma4") {
        tok.set_add_bos(true);
    }

    // add_space_prefix flag (Gemma: false, LLaMA: true/default)
    auto it_add_sp = metadata.find("tokenizer.ggml.add_space_prefix");
    if (it_add_sp != metadata.end()) {
        tok.set_add_space_prefix(val_uint(it_add_sp->second) != 0);
    }
}

int gguf_token_id(const GgufMetadata& metadata, const char* key, int def) {
    auto it = metadata.find(key);
    return it != metadata.end() ? static_cast<int>(val_uint(it->second)) : def;
}

// Merges, token types, chat template and extra EOS ids, after the vocab.
void gguf_tokenizer_extras(Tokenizer& tok, const GgufMetadata& metadata, const std::string& tok_type) {
    // Load BPE merge rules (for GPT2-style tokenizers and gemma4)
    if (tok_type == "gpt2" || tok_type == "gemma4") {
        auto it_merges = metadata.find("tokenizer.ggml.merges");
        if (it_merges != metadata.end() && !it_merges->second.str_array.empty()) {
            tok.load_merges(it_merges->second.str_array);
            IMP_LOG_INFO("Tokenizer: loaded %zu BPE merge rules", it_merges->second.str_array.size());
        }
    }

    // Load per-token type metadata (NORMAL=1, CONTROL=3, etc.)
    auto it_types = metadata.find("tokenizer.ggml.token_type");
    if (it_types != metadata.end() && !it_types->second.int_array.empty()) {
        tok.load_token_types(it_types->second.int_array);
    }

    // Extract chat template string (Jinja2) for template family detection
    auto it_tpl = metadata.find("tokenizer.chat_template");
    if (it_tpl != metadata.end() && !it_tpl->second.str_val.empty()) {
        tok.set_chat_template_str(it_tpl->second.str_val);
        IMP_LOG_INFO("Chat template: %zu chars", it_tpl->second.str_val.size());
    }

    // Load additional EOS-like token IDs (EOT, end-of-generation, etc.)
    // Some models define multiple stop tokens beyond the primary eos_token_id.
    for (const char* key : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eog_token_id"}) {
        auto it_extra = metadata.find(key);
        if (it_extra != metadata.end()) {
            int32_t extra_id = static_cast<int32_t>(val_uint(it_extra->second));
            if (extra_id >= 0) {
                tok.add_eos_id(extra_id);
                IMP_LOG_INFO("Tokenizer: additional EOS from %s: %d", key, extra_id);
            }
        }
    }
}

// Vocab, scores and special ids from tokenizer.ggml.tokens; false (logged) when BOS/EOS is out of vocab.
bool gguf_tokenizer_vocab(Tokenizer& tok, const GgufMetadata& metadata, const std::string& tok_type,
                          const std::vector<std::string>& tokens) {
    // Scores (optional, used for SentencePiece BPE merge priority)
    std::vector<float> scores;
    auto it_scores = metadata.find("tokenizer.ggml.scores");
    if (it_scores != metadata.end()) {
        scores = it_scores->second.float_array;
    }
    scores.resize(tokens.size(), 0.0f);

    // Special token IDs
    const int bos_id = gguf_token_id(metadata, "tokenizer.ggml.bos_token_id", 1);
    const int eos_id = gguf_token_id(metadata, "tokenizer.ggml.eos_token_id", 2);
    // Both ids land in the embedding gather as a row index with no clamp
    // between here and the kernel (AUDIT_ARCH_2026 F1-7): out of the vocab
    // is a device illegal-memory-access, so it is refused at load.
    const auto n_vocab = static_cast<int64_t>(tokens.size());
    if (bos_id < 0 || bos_id >= n_vocab || eos_id < 0 || eos_id >= n_vocab) {
        IMP_LOG_ERROR(
            "GGUF: tokenizer.ggml.bos_token_id=%d / eos_token_id=%d outside the %lld-entry "
            "vocab (broken or hostile checkpoint)",
            bos_id, eos_id, static_cast<long long>(n_vocab));
        return false;
    }

    // tokens is non-empty (caller) and load_vocab refuses only an empty vocab: cannot fail.
    (void)tok.load_vocab(tokens, scores, bos_id, eos_id);

    gguf_tokenizer_extras(tok, metadata, tok_type);
    load_fim_meta_ids(metadata, tok, n_vocab);

    IMP_LOG_INFO("Tokenizer: type=%s, %d tokens, bos=%d, eos=%d (%zu total), add_bos=%d", tok_type.c_str(),
                 tok.vocab_size(), bos_id, eos_id, tok.eos_ids().size(), tok.add_bos() ? 1 : 0);
    return true;
}

}  // namespace

std::unique_ptr<Tokenizer> gguf_load_tokenizer(const std::unordered_map<std::string, GGUFValue>& metadata) {
    auto tokenizer = std::make_unique<Tokenizer>();
    const std::string tok_type = gguf_tokenizer_type(metadata);
    tokenizer->set_type(tok_type);
    gguf_tokenizer_flags(*tokenizer, metadata, tok_type);

    auto it_tokens = metadata.find("tokenizer.ggml.tokens");
    if (it_tokens != metadata.end() && !it_tokens->second.str_array.empty()) {
        if (!gguf_tokenizer_vocab(*tokenizer, metadata, tok_type, it_tokens->second.str_array))
            return nullptr;
    } else {
        IMP_LOG_WARN("No tokenizer data found in GGUF metadata");
    }
    return tokenizer;
}

}  // namespace imp
