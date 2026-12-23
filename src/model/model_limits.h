#pragma once

// Structural limits on what a checkpoint may declare about itself: every count that sizes
// a container comes from the file (SafeTensors header, config.json, GGUF metadata, tensor
// name) and needs a ceiling before a resize. A declared count (config.json/GGUF metadata)
// is refused outright; an index parsed from a tensor NAME is dropped with a counted warning.

#include "model/model_config.h"

#include <charconv>
#include <string>

namespace imp {

inline constexpr int kMaxModelLayers = 1024;
inline constexpr int kMaxModelExperts = 4096;
// Per-dimension ceilings (AUDIT_ARCH_2026 F1-10): head_dim sizes RoPE factor tables,
// others size scratch/vocab. Largest today: head_dim 512 (Gemma-4), hidden 16384
// (Llama-3.1-405B), intermediate 53248, vocab 262144 (Gemma), 128 heads.
inline constexpr int kMaxHeadDim = 4096;
inline constexpr int kMaxModelDim = 1 << 17;
inline constexpr int kMaxFfnDim = 1 << 20;
inline constexpr int kMaxVocabSize = 1 << 22;
inline constexpr int kMaxHeads = 4096;

// A non-negative decimal index from a tensor-name component; -1 for empty, sign, non-digit,
// or overflow. std::atoi is unfit here: UB on overflow, stops at the first non-digit instead
// of rejecting it ("3x" -> 3, "x" -> 0).
inline int parse_index(const std::string& s) {
    if (s.empty())
        return -1;
    int value = 0;
    const char* begin = s.data();
    const char* end = begin + s.size();
    auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || value < 0)
        return -1;
    return value;
}

// Check the counts a checkpoint declares about itself, before anything is
// sized from them. Returns false and fills `err` when a count is impossible;
// the caller refuses the load.
inline bool validate_declared_dimensions(const ModelConfig& cfg, std::string* err) {
    auto fail = [err](const char* what, int got, int limit) {
        if (err)
            *err = std::string(what) + " is " + std::to_string(got) + ", which exceeds the limit of " +
                   std::to_string(limit) + " (broken or hostile checkpoint)";
        return false;
    };
    struct Bound {
        const char* what;
        int got;
        int limit;
    };
    // 0 is "not declared, infer later" for every field but the layer and expert counts.
    const Bound bounds[] = {
        {"declared layer count", cfg.n_layers, kMaxModelLayers},
        {"declared expert count", cfg.n_experts, kMaxModelExperts},
        {"declared active expert count", cfg.n_experts > 0 ? cfg.n_experts_active : 0, cfg.n_experts},
        {"declared head count", cfg.n_heads, kMaxHeads},
        {"declared KV head count", cfg.n_kv_heads, kMaxHeads},
        {"declared head_dim", cfg.head_dim, kMaxHeadDim},
        {"declared rope_dim", cfg.rope_dim, kMaxHeadDim},
        {"declared hidden size", cfg.d_model, kMaxModelDim},
        {"declared intermediate size", cfg.d_ff, kMaxFfnDim},
        {"declared expert intermediate size", cfg.expert_d_ff, kMaxFfnDim},
        {"declared vocab size", cfg.vocab_size, kMaxVocabSize},
    };
    for (const Bound& b : bounds)
        if (b.got < 0 || b.got > b.limit)
            return fail(b.what, b.got, b.limit);
    // Granite 3.x logits_scaling (e.g. 8.0): no logit divide on the output path, refused rather than
    // served with every logit scaled wrong. Granite 4.2 declares 1.0.
    if (cfg.logits_scaling != 1.0f) {
        if (err)
            *err = "logits_scaling " + std::to_string(cfg.logits_scaling) + " is not supported (only 1.0)";
        return false;
    }
    return true;
}

}  // namespace imp
