#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

// A request scalar of the wrong JSON type threw json::type_error out of body.value(), and the client
// got "[json.exception.type_error.302] type must be number, but is string" without the field name
// (15 of 26 fuzzed fields across chat, completions, responses, embeddings, tokenize; /v1/messages
// answered 500). Returns "" or the 400 message naming the first known field with the wrong type.
inline std::string wrong_field_type_message(const std::string& raw_body) {
    const nlohmann::ordered_json body = nlohmann::ordered_json::parse(raw_body, nullptr,
                                                                      /*allow_exceptions=*/false);
    if (!body.is_object())
        return "";
    struct Field {
        const char* key;
        char kind;  // n = number, b = boolean, s = string, l = boolean or number (logprobs)
    };
    static constexpr Field kFields[] = {
        {"temperature", 'n'},
        {"top_p", 'n'},
        {"top_k", 'n'},
        {"min_p", 'n'},
        {"typical_p", 'n'},
        {"max_tokens", 'n'},
        {"max_completion_tokens", 'n'},
        {"max_output_tokens", 'n'},
        {"n", 'n'},
        {"seed", 'n'},
        {"presence_penalty", 'n'},
        {"frequency_penalty", 'n'},
        {"repetition_penalty", 'n'},
        {"think_budget", 'n'},
        {"priority", 'n'},
        {"top_logprobs", 'n'},
        {"stream", 'b'},
        {"echo", 'b'},
        {"model", 's'},
        {"encoding_format", 's'},
        {"session_id", 's'},
        {"content", 's'},
        {"logprobs", 'l'},
        {"top_n", 'n'},
        {"return_documents", 'b'},
    };
    for (const auto& f : kFields) {
        const auto it = body.find(f.key);
        if (it == body.end() || it->is_null())
            continue;
        const bool ok = f.kind == 'n'   ? it->is_number()
                        : f.kind == 'b' ? it->is_boolean()
                        : f.kind == 'l' ? it->is_boolean() || it->is_number()
                                        : it->is_string();
        if (!ok)
            return std::string("\"") + f.key + "\" must be a " +
                   (f.kind == 'n'   ? "number"
                    : f.kind == 'b' ? "boolean"
                    : f.kind == 'l' ? "boolean or a number"
                                    : "string") +
                   ", got " + it->type_name();
    }
    if (const auto so = body.find("stream_options"); so != body.end() && so->is_object()) {
        const auto iu = so->find("include_usage");
        if (iu != so->end() && !iu->is_null() && !iu->is_boolean())
            return "\"stream_options.include_usage\" must be a boolean, got " + std::string(iu->type_name());
    }
    if (const auto tools = body.find("tools"); tools != body.end() && tools->is_array()) {
        for (size_t i = 0; i < tools->size(); ++i)
            if (!(*tools)[i].is_object())
                return "\"tools[" + std::to_string(i) + "]\" must be an object, got " +
                       std::string((*tools)[i].type_name());
    }
    if (const auto msgs = body.find("messages"); msgs != body.end() && msgs->is_array()) {
        for (size_t i = 0; i < msgs->size(); ++i) {
            const auto& m = (*msgs)[i];
            if (!m.is_object())
                return "\"messages[" + std::to_string(i) + "]\" must be an object, got " +
                       std::string(m.type_name());
            const auto c = m.find("content");
            if (c != m.end() && !c->is_null() && !c->is_string() && !c->is_array())
                return "\"messages[" + std::to_string(i) +
                       "].content\" must be a string or an array of content "
                       "parts, got " +
                       std::string(c->type_name());
        }
    }
    return "";
}

// Sampler ranges, "" or the 400 message (non-numbers: type check above). repetition_penalty divides
// logits (sampling_penalties.cu): 0 = inf, < 0 = boost; capped at 1e4 (S-17: 1e300 overflowed the float
// cast, UB). Penalties follow OpenAI (-2..2).
inline constexpr double kMaxRepetitionPenalty = 1e4;
inline std::string out_of_range_message(const nlohmann::ordered_json& body) {
    struct Range {
        const char* key;
        double lo, hi;
        bool lo_open;  // true: the lower bound itself is invalid
    };
    static constexpr Range kRanges[] = {
        {"repetition_penalty", 0.0, kMaxRepetitionPenalty, true},
        {"min_p", 0.0, 1.0, false},
        {"typical_p", 0.0, 1.0, true},
        {"presence_penalty", -2.0, 2.0, false},
        {"frequency_penalty", -2.0, 2.0, false},
    };
    for (const auto& r : kRanges) {
        const auto it = body.find(r.key);
        if (it == body.end() || !it->is_number())
            continue;
        const double v = it->get<double>();
        if (v >= r.lo && v <= r.hi && !(r.lo_open && v == r.lo))
            continue;
        char buf[112];
        if (r.lo_open)
            snprintf(buf, sizeof(buf), "\"%s\" must be greater than %g and at most %g", r.key, r.lo, r.hi);
        else
            snprintf(buf, sizeof(buf), "\"%s\" must be between %g and %g", r.key, r.lo, r.hi);
        return buf;
    }
    return "";
}

// An optional field of the wrong type used to be skipped with 200: unconstrained text, or a model that
// reasons although "enable_thinking": "false" was sent (B-229). "" or the 400.
inline std::string constraint_type_message(const nlohmann::ordered_json& body) {
    const auto wrong = [&](const char* key, const char* want, auto ok) -> std::string {
        const auto it = body.find(key);
        if (it == body.end() || it->is_null() || ok(*it))
            return "";
        return std::string("\"") + key + "\" must be " + want + ", got " + it->type_name();
    };
    const auto is_string = [](const auto& v) { return v.is_string(); };
    if (std::string m = wrong("response_format", "an object", [](const auto& v) { return v.is_object(); });
        !m.empty())
        return m;
    for (const char* key : {"guided_regex", "grammar", "guided_grammar"})
        if (std::string m = wrong(key, "a string", is_string); !m.empty())
            return m;
    const auto is_bool = [](const auto& v) { return v.is_boolean(); };
    for (const char* key : {"enable_thinking", "continue_final_message", "add_generation_prompt"})
        if (std::string m = wrong(key, "a boolean", is_bool); !m.empty())
            return m;
    if (std::string m = wrong("reasoning_effort", "a string or a number",
                              [](const auto& v) { return v.is_string() || v.is_number(); });
        !m.empty())
        return m;
    if (std::string m = wrong("cache_prefix_messages", "an integer",
                              [](const auto& v) { return v.is_number_integer(); });
        !m.empty())
        return m;
    if (std::string m = wrong("chat_template_kwargs", "an object",
                              [](const auto& v) { return v.is_object(); });
        !m.empty())
        return m;
    if (const auto kw = body.find("chat_template_kwargs"); kw != body.end() && kw->is_object())
        if (const auto et = kw->find("enable_thinking");
            et != kw->end() && !et->is_null() && !et->is_boolean())
            return std::string("\"chat_template_kwargs.enable_thinking\" must be a boolean, got ") +
                   et->type_name();
    // Every prompt ends in the assistant header; continue_final_message is the one form without it.
    if (const auto gen = body.find("add_generation_prompt");
        gen != body.end() && *gen == false &&
        body.value("continue_final_message", nlohmann::ordered_json()) != true)
        return "\"add_generation_prompt\": false is supported only together with "
               "\"continue_final_message\": true";
    return wrong("stop", "a string or an array of strings", [&](const auto& v) {
        return v.is_string() || (v.is_array() && std::all_of(v.begin(), v.end(), is_string));
    });
}

// Integer request field in [lo, hi] (S-15): get<int>() on 1e10 is UB (float-cast-overflow), on
// 4294967297 wraps to 1, on 2.7 truncates (vLLM refuses a fraction). "" or the 400 message;
// `range_msg` replaces the default "at least lo" / "at most hi" text.
inline std::string int_field_message(const nlohmann::ordered_json& body, const char* key, int64_t lo,
                                     int64_t hi, const char* range_msg = nullptr) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null())
        return "";
    const std::string q = std::string("\"") + key + "\"";
    if (!it->is_number())
        return "";  // the caller's type check (validate_sampling_params)
    bool below = false, above = false;
    if (it->is_number_unsigned()) {
        const uint64_t u = it->get<uint64_t>();  // nlohmann parses every non-negative integer here
        below = lo > 0 && u < static_cast<uint64_t>(lo);
        above = hi < 0 || u > static_cast<uint64_t>(hi);
    } else if (it->is_number_integer()) {
        const int64_t i = it->get<int64_t>();
        below = i < lo;
        above = i > hi;
    } else {
        const double d = it->get<double>();
        if (std::isfinite(d) && d != std::trunc(d))
            return q + " must be an integer";
        below = !(d >= static_cast<double>(lo));
        above = !(d <= static_cast<double>(hi));
    }
    if (!below && !above)
        return "";
    if (range_msg)
        return range_msg;
    return q + (below ? " must be at least " + std::to_string(lo) : " must be at most " + std::to_string(hi));
}
