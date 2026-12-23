// Tokenizer::load: tokenizer.json (HF tokenizers) -> vocab, merges, added tokens, normalizer and
// pre-tokenizer type; the encode/decode side stays in tokenizer.cpp.

#include "core/logging.h"
#include "model/json_util.h"
#include "model/tokenizer.h"
#include "model/tokenizer_regex.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace imp {

namespace {

bool jnum_true(const JValue* v) { return v && v->type == JType::NUMBER && v->num_val != 0.0; }

// tokenizer.json added_tokens `lstrip` (bit 0) / `rstrip` (bit 1).
uint8_t added_token_strip(const JValue& tok) {
    return static_cast<uint8_t>((jnum_true(jobj_find(tok, "lstrip")) ? 1 : 0) |
                                (jnum_true(jobj_find(tok, "rstrip")) ? 2 : 0));
}

// "pre=<n> regex steps|gpt2 ignore_merges=<bool>" for the load log line.
std::string pretok_summary(const RegexPretokenizer* rp, bool ignore_merges) {
    const std::string pre = rp ? std::to_string(rp->n_steps()) + " regex steps" : std::string("gpt2");
    return "pre=" + pre + (ignore_merges ? " ignore_merges=true" : " ignore_merges=false");
}

// The whole file into `out`; false on open, stat or a short read.
bool read_whole_file(const std::string& path, std::string& out) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        return false;
    }
    std::string file_data(st.st_size, '\0');
    ssize_t n = ::read(fd, file_data.data(), st.st_size);
    close(fd);
    if (n != st.st_size)
        return false;
    out = std::move(file_data);
    return true;
}

// model.vocab as an object {token: id}; an id outside [0, kMaxTokenId] is dropped (#1606).
void read_vocab_object(const JValue& vocab, const std::string& model_type,
                       std::vector<std::string>& vocab_out, std::vector<float>& scores,
                       std::unordered_map<std::string, int32_t>& token_to_id) {
    // #1606: an id arrives as a JSON double narrowed to int, so it can be negative or absurd.
    // max_id only ever grew, so a negative id never widened the vector and vocab_[id] indexed
    // at size_t(-1), a heap write before inference on any checkpoint. max_id+1 in int also wraps
    // at INT_MAX, and 2^31-1 alone asks for a 2.1-billion-element vector<string>.
    int64_t max_id = -1;
    size_t n_dropped_id = 0;
    for (const auto& [token, val] : vocab.obj) {
        if (val.type == JType::NUMBER) {
            int64_t id = static_cast<int64_t>(val.num_val);
            if (id < 0 || id > kMaxTokenId) {
                n_dropped_id++;
                continue;
            }
            max_id = std::max(max_id, id);
        }
    }
    vocab_out.resize(static_cast<size_t>(max_id + 1));
    scores.resize(static_cast<size_t>(max_id + 1), 0.0f);

    token_to_id.clear();
    token_to_id.reserve(vocab.obj.size());
    for (const auto& [token, val] : vocab.obj) {
        if (val.type != JType::NUMBER)
            continue;
        int64_t id = static_cast<int64_t>(val.num_val);
        if (id < 0 || id > max_id)
            continue;
        vocab_out[static_cast<size_t>(id)] = token;
        token_to_id[token] = static_cast<int>(id);
    }

    if (n_dropped_id > 0) {
        IMP_LOG_WARN("tokenizer.json: dropped %zu vocab entries with an out-of-range id (< 0 or > %lld)",
                     n_dropped_id, static_cast<long long>(kMaxTokenId));
    }
    IMP_LOG_INFO("tokenizer.json: loaded %zu vocab entries (type=%s)", vocab.obj.size(), model_type.c_str());
}

// model.merges in file order; supports both string format ("a b") and array format (["a", "b"]).
std::vector<std::string> merge_strings(const JValue& merges) {
    std::vector<std::string> merge_strs;
    merge_strs.reserve(merges.arr.size());
    for (const auto& m : merges.arr) {
        if (m.type == JType::STRING) {
            merge_strs.push_back(m.str_val);
        } else if (m.type == JType::ARRAY && m.arr.size() == 2 && m.arr[0].type == JType::STRING &&
                   m.arr[1].type == JType::STRING) {
            merge_strs.push_back(m.arr[0].str_val + " " + m.arr[1].str_val);
        }
    }
    return merge_strs;
}

// added_tokens contents detected as BOS / EOS (5 EOS spellings).
bool is_json_bos_marker(const std::string& content) {
    return content == "<s>" || content == "<|begin_of_text|>" || content == "<|startoftext|>";
}
bool is_json_eos_marker(const std::string& content) {
    return content == "</s>" || content == "<|end_of_text|>" || content == "<|endoftext|>" ||
           content == "<|eot_id|>" || content == "<｜end▁of▁sentence｜>";
}

// HF composes only under an NFC normalizer, alone or inside a Sequence; null / absent /
// Replace (Gemma-4) pass NFD input through.
bool normalizer_composes_nfc(const JValue& root) {
    bool nfc = false;
    if (const JValue* norm = jobj_find(root, "normalizer"); norm && norm->type == JType::OBJECT) {
        std::string nt;
        jobj_opt_string(*norm, "type", nt);
        nfc = nt == "NFC";
        const JValue* seq = nt == "Sequence" ? jobj_find(*norm, "normalizers") : nullptr;
        if (seq && seq->type == JType::ARRAY) {
            for (const auto& entry : seq->arr) {
                std::string inner;
                if (entry.type == JType::OBJECT && jobj_get_string(entry, "type", inner) && inner == "NFC")
                    nfc = true;
            }
        }
    }
    return nfc;
}

// ByteLevel -> gpt2 (add_prefix_space, else false), Metaspace -> spm (add_prefix_space when
// given); false for any other step type, leaving both untouched.
bool apply_pretok_step(const JValue& pt, const std::string& step_type, std::string& type,
                       bool& add_space_prefix) {
    if (step_type == "ByteLevel") {
        type = "gpt2";
        const JValue* prefix = jobj_find(pt, "add_prefix_space");
        if (prefix && prefix->type == JType::NUMBER)
            add_space_prefix = (prefix->num_val != 0.0);
        else
            add_space_prefix = false;
        return true;
    }
    if (step_type == "Metaspace") {
        type = "spm";
        const JValue* prefix = jobj_find(pt, "add_prefix_space");
        std::string scheme;  // newer spelling: "always", "first", "never"
        if (jobj_get_string(pt, "prepend_scheme", scheme))
            add_space_prefix = scheme != "never";
        else if (prefix && prefix->type == JType::NUMBER)
            add_space_prefix = (prefix->num_val != 0.0);
        return true;
    }
    return false;
}

// Encode type from pre_tokenizer (a Sequence: its first ByteLevel or Metaspace step), else from
// model.type: BPE -> gpt2, Unigram -> spm.
void apply_pre_tokenizer_type(const JValue* pre_tok, const std::string& model_type, std::string& type,
                              bool& add_space_prefix) {
    if (pre_tok && pre_tok->type == JType::OBJECT) {
        std::string pt_type;
        jobj_opt_string(*pre_tok, "type", pt_type);
        if (apply_pretok_step(*pre_tok, pt_type, type, add_space_prefix) || pt_type != "Sequence")
            return;
        // The encode type from the inner ByteLevel or Metaspace; the split steps themselves run
        // in regex_pretok_ (install_regex_pretok_).
        const JValue* pretoks = jobj_find(*pre_tok, "pretokenizers");
        if (!pretoks || pretoks->type != JType::ARRAY)
            return;
        for (const auto& pt : pretoks->arr) {
            if (pt.type != JType::OBJECT)
                continue;
            std::string inner_type;
            jobj_opt_string(pt, "type", inner_type);
            if (apply_pretok_step(pt, inner_type, type, add_space_prefix))
                break;
        }
    } else if (model_type == "BPE") {
        // No pre_tokenizer specified but model is BPE: default to gpt2
        type = "gpt2";
        add_space_prefix = false;
    } else if (model_type == "Unigram") {
        type = "spm";
    }
}

// Gemma-4: BPE on raw UTF-8 with a Replace(" " -> "▁") normalizer and no ByteLevel step is
// the GGUF "gemma4" tokenizer. As "spm" it got score-based merges and a ▁ prefix.
bool normalizer_replaces_space_with_metaspace(const JValue& root) {
    const JValue* norm = jobj_find(root, "normalizer");
    std::string nt, from, to;
    if (norm && norm->type == JType::OBJECT && jobj_get_string(*norm, "type", nt) && nt == "Replace") {
        const JValue* pat = jobj_find(*norm, "pattern");
        if (pat && pat->type == JType::OBJECT)
            jobj_opt_string(*pat, "String", from);
        jobj_opt_string(*norm, "content", to);
    }
    return from == " " && to == "\xe2\x96\x81";
}

// encode_spm merges by token score. A BPE vocab carries none: the merge rank is the score, as in the
// SentencePiece model these files were converted from. All 0, pairs merged left to right.
std::vector<float> merge_rank_scores(size_t vocab_size,
                                     const std::unordered_map<std::string, int>& merge_ranks,
                                     const std::unordered_map<std::string, int32_t>& token_to_id) {
    std::vector<float> scores(vocab_size, std::numeric_limits<float>::lowest());
    for (const auto& [key, rank] : merge_ranks) {
        const size_t sp = key.find(' ');
        if (sp == std::string::npos)
            continue;
        if (const auto it = token_to_id.find(key.substr(0, sp) + key.substr(sp + 1));
            it != token_to_id.end()) {
            float& score = scores[static_cast<size_t>(it->second)];
            score = std::max(score, -static_cast<float>(rank));
        }
    }
    return scores;
}

// Llama-2 / Mistral-7B-v0.1 layout: no pre_tokenizer, normalizer Sequence[Prepend "▁", Replace " " -> "▁"].
bool normalizer_prepends_metaspace(const JValue& root) {
    const JValue* norm = jobj_find(root, "normalizer");
    const JValue* steps = norm && norm->type == JType::OBJECT ? jobj_find(*norm, "normalizers") : nullptr;
    if (!steps || steps->type != JType::ARRAY)
        return false;
    bool prepends = false;
    for (const auto& step : steps->arr) {
        std::string type, text;
        if (step.type == JType::OBJECT && jobj_get_string(step, "type", type) && type == "Prepend" &&
            jobj_get_string(step, "prepend", text) && text == "\xe2\x96\x81")
            prepends = true;
    }
    return prepends;
}

// Unigram model.vocab as an array of [token, score], index = id.
void read_unigram_vocab(const JValue& uni_vocab, std::vector<std::string>& vocab, std::vector<float>& scores,
                        std::unordered_map<std::string, int32_t>& token_to_id) {
    int max_id = static_cast<int>(uni_vocab.arr.size()) - 1;
    vocab.resize(max_id + 1);
    scores.resize(max_id + 1, 0.0f);
    token_to_id.clear();
    token_to_id.reserve(uni_vocab.arr.size());
    for (size_t i = 0; i < uni_vocab.arr.size(); i++) {
        const auto& entry = uni_vocab.arr[i];
        if (entry.type == JType::ARRAY && entry.arr.size() >= 2) {
            vocab[i] = entry.arr[0].str_val;
            scores[i] = static_cast<float>(entry.arr[1].num_val);
            token_to_id[vocab[i]] = static_cast<int32_t>(i);
        }
    }
    IMP_LOG_INFO("tokenizer.json: loaded %zu Unigram vocab entries", uni_vocab.arr.size());
}

// BPE whose normalizer writes U+2581: Gemma-4 (Replace only) or Llama-2 (Prepend + Replace, no
// pre_tokenizer).
void apply_metaspace_normalizer(const JValue& root, std::string& type, bool& add_space_prefix,
                                bool& prefix_every_piece) {
    if (type != "gpt2" && normalizer_replaces_space_with_metaspace(root)) {
        type = "gemma4";
        add_space_prefix = false;
    } else if (type == "gpt2" && normalizer_prepends_metaspace(root)) {
        type = "spm";
        add_space_prefix = true;
        prefix_every_piece = true;  // a normalizer runs on each text between special tokens
    }
}

}  // namespace

// ---- Load vocabulary ----

bool Tokenizer::load(const std::string& path) {
    std::string file_data;
    if (!read_whole_file(path, file_data))
        return false;

    // Parse JSON
    JsonParser parser(file_data);
    JValue root = parser.parse();
    if (!parser.ok() || root.type != JType::OBJECT) {
        IMP_LOG_WARN("failed to parse tokenizer.json: %s", path.c_str());
        return false;
    }

    // Extract model object
    const JValue* model = jobj_find(root, "model");
    if (!model || model->type != JType::OBJECT) {
        IMP_LOG_WARN("tokenizer.json missing 'model' object");
        return false;
    }

    // Model type
    std::string model_type;
    jobj_opt_string(*model, "type", model_type);

    // Extract vocabulary from model.vocab
    const JValue* vocab = jobj_find(*model, "vocab");
    if (vocab && vocab->type == JType::OBJECT)
        read_vocab_object(*vocab, model_type, vocab_, scores_, token_to_id_);

    // Extract merges (BPE only)
    const JValue* merges = jobj_find(*model, "merges");
    ignore_merges_ = jnum_true(jobj_find(*model, "ignore_merges"));
    if (merges && merges->type == JType::ARRAY) {
        const std::vector<std::string> merge_strs = merge_strings(*merges);
        load_merges(merge_strs, false);  // pairs built once at the end of load()
        IMP_LOG_INFO("tokenizer.json: loaded %zu merges", merge_strs.size());
    }

    // Extract added_tokens: may extend vocab and mark special tokens
    const JValue* added = jobj_find(root, "added_tokens");
    if (added && added->type == JType::ARRAY) {
        token_types_.resize(vocab_.size(), 1);  // default NORMAL=1
        added_token_ids_.resize(vocab_.size(), false);
        for (const auto& tok : added->arr)
            add_json_added_token_(tok);
        build_special_pieces();
    }

    nfc_ = normalizer_composes_nfc(root);

    // Detect pre-tokenizer type
    const JValue* pre_tok = jobj_find(root, "pre_tokenizer");
    apply_pre_tokenizer_type(pre_tok, model_type, type_, add_space_prefix_);

    if (model_type == "BPE") {
        apply_metaspace_normalizer(root, type_, add_space_prefix_, prefix_every_piece_);
        if (type_ == "spm")
            scores_ = merge_rank_scores(vocab_.size(), merge_ranks_, token_to_id_);
    }

    // For Unigram models, populate scores from model.vocab (array of [token, score])
    // Some Unigram tokenizer.json have vocab as array instead of object
    if (model_type == "Unigram") {
        const JValue* uni_vocab = jobj_find(*model, "vocab");
        if (uni_vocab && uni_vocab->type == JType::ARRAY)
            read_unigram_vocab(*uni_vocab, vocab_, scores_, token_to_id_);
    }

    install_regex_pretok_(pre_tok);
    build_merge_pairs();  // after added_tokens, which may extend token_to_id_
    IMP_LOG_INFO("tokenizer.json: type=%s vocab_size=%d bos=%d eos=%d add_prefix=%s %s", type_.c_str(),
                 static_cast<int>(vocab_.size()), bos_id_, eos_ids_.empty() ? -1 : eos_ids_[0],
                 add_space_prefix_ ? "true" : "false",
                 pretok_summary(regex_pretok_.get(), ignore_merges_).c_str());
    log_unread_keys(path, "root", root);
    return true;
}

void Tokenizer::add_json_added_token_(const JValue& tok) {
    if (tok.type != JType::OBJECT)
        return;
    const JValue* id_v = jobj_find(tok, "id");
    const JValue* content_v = jobj_find(tok, "content");
    const JValue* special_v = jobj_find(tok, "special");

    if (!id_v || !content_v)
        return;
    if (id_v->type != JType::NUMBER || content_v->type != JType::STRING)
        return;
    // #1606: same unchecked narrowing as the vocab loop (read_vocab_object). The ">=" resize guard below
    // lets a negative id pass without resizing, landing a write at a negative index, including a
    // vector<bool> proxy write into added_token_ids_.
    int64_t id64 = static_cast<int64_t>(id_v->num_val);
    if (id64 < 0 || id64 > kMaxTokenId) {
        IMP_LOG_WARN("tokenizer.json: added_token with out-of-range id %lld dropped",
                     static_cast<long long>(id64));
        return;
    }
    int id = static_cast<int>(id64);
    const std::string& content = content_v->str_val;
    bool is_special = special_v && special_v->type == JType::NUMBER && special_v->num_val != 0.0;
    // HF semantics: an added token with normalized=false is matched ATOMICALLY against raw
    // input regardless of `special` (which only governs decode-skipping). Keying atomic
    // matching on `special` alone let Qwen3's non-special markers (<think>, <tool_call>,
    // <|fim_*|>) get BPE-split, breaking the think-stop-token guard and mis-tokenising tool
    // calls. Promote them to USER_DEFINED so build_special_pieces() pre-splits atomically while
    // staying visible in decode (special=false).
    const JValue* normalized_v = jobj_find(tok, "normalized");
    bool is_normalized_false = normalized_v && normalized_v->type == JType::NUMBER &&
                               normalized_v->num_val == 0.0;

    // Ensure vectors are large enough
    if (id >= static_cast<int>(vocab_.size())) {
        vocab_.resize(id + 1);
        scores_.resize(id + 1, 0.0f);
        token_types_.resize(id + 1, 1);
    }
    if (id >= static_cast<int>(added_token_ids_.size()))
        added_token_ids_.resize(id + 1, false);

    vocab_[id] = content;
    token_to_id_[content] = id;
    added_token_ids_[id] = true;
    const uint8_t strip = added_token_strip(tok);
    if (strip) {
        if (id >= static_cast<int>(strip_flags_.size()))
            strip_flags_.resize(id + 1, 0);
        strip_flags_[id] = strip;
    }
    if (is_special)
        token_types_[id] = 3;  // CONTROL (atomic-match + decode-skippable)
    else if (is_normalized_false)
        token_types_[id] = 4;  // USER_DEFINED (atomic-match, decode-visible)

    // Detect BOS/EOS tokens
    if (is_json_bos_marker(content))
        bos_id_ = id;
    if (is_json_eos_marker(content))
        add_eos_id(static_cast<int32_t>(id));  // the first one replaces the {2} placeholder
}

}  // namespace imp
