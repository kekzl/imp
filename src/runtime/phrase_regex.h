#pragma once

// Banned regex patterns (roadmap row 118): PCRE2 (UTF, invalid UTF tolerated: a token boundary may
// split a character), compiled once per request by the server. phrase_hit combines them with the
// literal phrases of runtime/phrase_ban.h.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace imp {

struct PhraseBanState;

inline constexpr int kMaxBannedRegex = 16;
// PCRE2 auto-callouts (one per pattern item reached) one phrase_hit spends over all patterns and
// offsets (S-11): 50000 ~ 0.5 ms; 16 worst-case patterns took 323 ms per token without it.
// Spent: the scan stops, unscanned patterns count as no match (literal phrases still checked).
inline constexpr uint32_t kRegexStepBudget = 50000;

struct RegexBudget {
    uint32_t left = kRegexStepBudget;
};

class PhraseRegex {
public:
    // nullptr with `why` set: PCRE2 rejects the pattern, or it matches the empty string.
    static std::shared_ptr<const PhraseRegex> compile(const std::string& pattern, std::string& why);
    // Start byte of the leftmost non-empty match at or after byte `from` that ends after byte prev_len.
    // nullopt also when `budget` runs out first.
    [[nodiscard]] std::optional<size_t> match_start(std::string_view text, size_t from, size_t prev_len,
                                                    RegexBudget& budget) const;
    [[nodiscard]] std::optional<size_t> match_start(std::string_view text, size_t from,
                                                    size_t prev_len) const {
        RegexBudget b;
        return match_start(text, from, prev_len, b);
    }

private:
    std::shared_ptr<void> code_;  // pcre2_code, freed with pcre2_code_free
};

// Earliest start of a literal phrase or a pattern match (inside the last kMaxBannedPhraseBytes)
// that ends after byte prev_len. All patterns share one `budget`.
[[nodiscard]] std::optional<size_t> phrase_hit(const PhraseBanState& s, std::string_view text,
                                               size_t prev_len, RegexBudget& budget);
[[nodiscard]] inline std::optional<size_t> phrase_hit(const PhraseBanState& s, std::string_view text,
                                                      size_t prev_len) {
    RegexBudget b;
    return phrase_hit(s, text, prev_len, b);
}

}  // namespace imp
