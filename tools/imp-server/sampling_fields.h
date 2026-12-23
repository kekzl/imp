#pragma once

// The one parser for the sampling fields every endpoint shares (#2461). A new field: one member
// below, one kSamplingKeys row (its `via` bits carry it through /v1/messages and /v1/responses),
// one apply_to line. Member initializers are the server defaults.

#include "runtime/presets.h"
#include "runtime/request.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

struct SamplingFields {
    float temperature = 0.7f, top_p = 0.95f, min_p = 0.0f, typical_p = 1.0f;
    // Model default (generation_config.json, else 1.0), as HF and vLLM. 1.05 on Qwen3.8-27B: 17
    // misspelled German words in 6 books vs 1 at 1.0 (bookforge blind count, 2026-11-01).
    float repetition_penalty = 1.0f, frequency_penalty = 0.0f, presence_penalty = 0.0f;
    float dry_multiplier = 0.0f, dry_base = 1.75f, mirostat_tau = 5.0f, mirostat_eta = 0.1f;
    float think_budget = 0.0f;  // parsed default: --think-budget
    int thinking_token_budget = 0;  // vLLM field: absolute reasoning-token limit, <= 0 = none
    int top_k = 40, seed = -1, repeat_last_n = 0;
    int dry_allowed_length = 2, dry_penalty_last_n = 0, mirostat = 0;
    int priority = 0;  // vLLM-compatible admission priority, lower = earlier
    bool stream = false;
    bool ignore_eos = false;    // vLLM-style: run to max_tokens, never stop on EOS (benchmarks)
    bool cache_prompt = false;  // pin the prompt's KV blocks (llama.cpp field, Anthropic cache_control)
    std::string session_id;     // agent session (#2407): pins the prompt blocks across turns
    bool temperature_explicit = false, top_p_explicit = false, top_k_explicit = false, min_p_explicit = false,
         rep_pen_explicit = false;

    // #2462: the loaded model's defaults (imp::resolve_sampling_defaults, as imp-cli) replace the
    // member initializers for fields the request omitted. Call once the model is resolved.
    void apply_model_defaults(const imp::SamplingDefaults& d) {
        if (!temperature_explicit)
            temperature = d.temperature;
        if (!top_p_explicit)
            top_p = d.top_p;
        if (!top_k_explicit)
            top_k = d.top_k;
        if (!min_p_explicit)
            min_p = d.min_p;
        if (!rep_pen_explicit)
            repetition_penalty = d.repetition_penalty;
    }

    // Request-log text before apply_model_defaults: an omitted temperature reads "model", not the 0.7 above.
    [[nodiscard]] std::string log_temperature() const {
        char b[16] = "model";
        if (temperature_explicit)
            std::snprintf(b, sizeof(b), "%.2f", temperature);
        return b;
    }

    // Everything but seed and stream, which callers set per completion.
    void apply_to(imp::Request& r) const {
        r.temperature = temperature;
        r.top_p = top_p;
        r.top_k = top_p == 0.0f ? 1 : top_k;  // the smallest nucleus is the top token
        r.priority = priority;
        r.min_p = min_p;
        r.typical_p = typical_p;
        r.repetition_penalty = repetition_penalty;
        r.frequency_penalty = frequency_penalty;
        r.presence_penalty = presence_penalty;
        r.repeat_last_n = repeat_last_n;
        r.dry_multiplier = dry_multiplier;
        r.dry_base = dry_base;
        r.dry_allowed_length = dry_allowed_length;
        r.dry_penalty_last_n = dry_penalty_last_n;
        r.mirostat = mirostat;
        r.mirostat_tau = mirostat_tau;
        r.mirostat_eta = mirostat_eta;
        r.mirostat_mu = mirostat == 2 ? 2.0f * mirostat_tau : 0.0f;
        r.ignore_eos = ignore_eos;
        r.think_budget = think_budget;
        r.think_budget_tokens = thinking_token_budget > 0 ? thinking_token_budget : 0;
        r.pin_kv_prefix = cache_prompt;
        r.session_id = session_id;
    }
};

// Dialects whose body transform copies the key verbatim into the OpenAI body.
inline constexpr uint8_t kViaMessages = 1, kViaResponses = 2, kViaAll = kViaMessages | kViaResponses;

struct SamplingKey {
    const char* key;
    // monostate: passed through only, parsed elsewhere (speculative: parse_spec_field_).
    std::variant<std::monostate, float SamplingFields::*, int SamplingFields::*, bool SamplingFields::*,
                 std::string SamplingFields::*>
        member;
    uint8_t via;
};

// Parse order = row order: the first wrong-typed field is the one a 400 reports.
inline constexpr SamplingKey kSamplingKeys[] = {
    {"temperature", &SamplingFields::temperature, kViaAll},
    {"top_p", &SamplingFields::top_p, kViaAll},
    {"top_k", &SamplingFields::top_k, kViaAll},
    {"seed", &SamplingFields::seed, kViaAll},
    {"priority", &SamplingFields::priority, kViaAll},
    {"stream", &SamplingFields::stream, kViaAll},
    {"min_p", &SamplingFields::min_p, kViaAll},
    {"typical_p", &SamplingFields::typical_p, kViaAll},
    {"repetition_penalty", &SamplingFields::repetition_penalty, kViaAll},
    {"frequency_penalty", &SamplingFields::frequency_penalty, kViaAll},
    {"presence_penalty", &SamplingFields::presence_penalty, kViaAll},
    {"repeat_last_n", &SamplingFields::repeat_last_n, kViaAll},
    {"dry_multiplier", &SamplingFields::dry_multiplier, kViaAll},
    {"dry_base", &SamplingFields::dry_base, kViaAll},
    {"dry_allowed_length", &SamplingFields::dry_allowed_length, kViaAll},
    {"dry_penalty_last_n", &SamplingFields::dry_penalty_last_n, kViaAll},
    {"mirostat", &SamplingFields::mirostat, kViaAll},
    {"mirostat_tau", &SamplingFields::mirostat_tau, kViaAll},
    {"mirostat_eta", &SamplingFields::mirostat_eta, kViaAll},
    {"think_budget", &SamplingFields::think_budget, kViaAll},
    {"thinking_token_budget", &SamplingFields::thinking_token_budget, kViaAll},
    {"ignore_eos", &SamplingFields::ignore_eos, kViaAll},
    {"cache_prompt", &SamplingFields::cache_prompt, kViaAll},
    {"session_id", &SamplingFields::session_id, kViaAll},
    {"speculative", std::monostate{}, kViaAll},
    // Generation-changing imp extensions a load may lack (C-6): the chat parser applies or 400s them.
    {"lora", std::monostate{}, kViaAll},
    {"control_vector", std::monostate{}, kViaAll},
    {"banned_strings", std::monostate{}, kViaAll},
    {"banned_regex", std::monostate{}, kViaAll},
    {"cfg_scale", std::monostate{}, kViaAll},
    {"cfg_negative_prompt", std::monostate{}, kViaAll},
    {"sae_clamp", std::monostate{}, kViaAll},
    {"logit_bias", std::monostate{}, kViaAll},  // parse_logit_bias (handlers_chat_params.cpp)
};

// Same contract as body.value(key, default): absent keeps the default, a wrong JSON type throws
// json::type_error (the route's handler maps it to a 400).
// Any integer names one of the 2^31 seeds the sampler has; negative = unseeded. Seeds from 2^31 up wrapped
// to a negative int, which reads as unseeded.
inline int fold_seed(const nlohmann::ordered_json& v) {
    if (v.is_number_integer() && !v.is_number_unsigned() && v.get<int64_t>() < 0)
        return -1;
    const uint64_t u = v.is_number_integer() ? v.get<uint64_t>()
                                             : static_cast<uint64_t>(std::clamp(v.get<double>(), 0.0, 1e18));
    if (v.is_number_float() && v.get<double>() < 0.0)
        return -1;
    return static_cast<int>((u ^ (u >> 31) ^ (u >> 62)) & 0x7fffffffu);
}
// The seed of completion `idx` of an n > 1 request.
[[nodiscard]] inline int completion_seed(int seed, int idx) {
    return seed < 0
               ? -1
               : static_cast<int>((static_cast<unsigned>(seed) + static_cast<unsigned>(idx)) & 0x7fffffffu);
}

inline void parse_sampling_fields(const nlohmann::ordered_json& body, float default_think_budget,
                                  SamplingFields& out) {
    out = SamplingFields{};
    out.think_budget = default_think_budget;
    for (const auto& k : kSamplingKeys) {
        const auto it = body.find(k.key);
        if (it == body.end())
            continue;
        if (std::string_view(k.key) == "seed") {
            out.seed = fold_seed(*it);
            continue;
        }
        std::visit(
            [&](auto m) {
                if constexpr (!std::is_same_v<decltype(m), std::monostate>)
                    out.*m = it->template get<std::remove_reference_t<decltype(out.*m)>>();
            },
            k.member);
    }
    out.temperature_explicit = body.contains("temperature");
    out.top_p_explicit = body.contains("top_p");
    out.top_k_explicit = body.contains("top_k");
    out.min_p_explicit = body.contains("min_p");
    out.rep_pen_explicit = body.contains("repetition_penalty");
}

// Copies the keys a dialect carries (`via` bit) from its body into the OpenAI body.
inline void pass_sampling_keys(const nlohmann::ordered_json& from, uint8_t via, nlohmann::ordered_json& to) {
    for (const auto& k : kSamplingKeys)
        if ((k.via & via) != 0 && from.contains(k.key))
            to[k.key] = from[k.key];
}

// A field this dialect cannot serve (B-171): the handler answers 400 code unsupported_feature, param = field.
struct RouteUnsupported : std::invalid_argument {
    const char* field;
    RouteUnsupported(const char* f, const char* route, const char* why)
        : std::invalid_argument("\"" + std::string(f) + "\" is not served on " + route + ": " + why),
          field(f) {}
};

// Chat-only fields: their output has no slot in the /v1/messages and /v1/responses bodies. Asked for
// (not null, false or an integer <= `off`) = RouteUnsupported.
struct ChatOnlyKey {
    const char* key;
    int64_t off;
    const char* why;
};
inline constexpr const char* kRidesChatLogprobs =
    "its output rides the logprobs content entries of /v1/chat/completions";
inline constexpr ChatOnlyKey kChatOnlyKeys[] = {
    {"logit_lens", 0, kRidesChatLogprobs},
    {"sae_features", 0, kRidesChatLogprobs},
    {"logprobs", 0, "this route returns no logprobs, /v1/chat/completions does"},
    {"top_logprobs", 0, "this route returns no logprobs, /v1/chat/completions does"},
    {"n", 1, "this route returns one completion, /v1/chat/completions returns n choices"},
    {"prediction", 0, "Predicted Outputs report their tokens in /v1/chat/completions usage only"},
};
inline void refuse_chat_only_keys(const nlohmann::ordered_json& body, const char* route) {
    for (const auto& k : kChatOnlyKeys) {
        const auto it = body.find(k.key);
        if (it == body.end() || it->is_null() || (it->is_boolean() && !it->get<bool>()) ||
            (it->is_number_integer() && it->get<int64_t>() <= k.off))
            continue;
        throw RouteUnsupported(k.key, route, k.why);
    }
}

// session_id (#2407): 1-128 chars of [A-Za-z0-9._:-], so it is also a /v1/sessions/{id}/close
// path segment.
inline constexpr const char* kSessionIdRule = "\"session_id\" must be 1-128 characters of [A-Za-z0-9._:-]";
inline bool session_id_valid(const std::string& s) {
    bool ok = !s.empty() && s.size() <= 128;
    for (const char c : s)
        ok = ok && ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
                    c == '_' || c == ':' || c == '-');
    return ok;
}
// After parse_sampling_fields (type already checked). Empty when valid or absent.
inline std::string session_id_error(const SamplingFields& f, const nlohmann::ordered_json& body) {
    return !body.contains("session_id") || session_id_valid(f.session_id) ? std::string() : kSessionIdRule;
}
