// Adversarial request text against the pre-tokenizer and the special-token pre-split
// (AUDIT_UNCOVERED_2026_11_30 T-1, T-2, T-3): bounded cost, same pieces as before on normal text.
#include "model/special_match.h"
#include "model/tokenizer.h"
#include "model/tokenizer_regex.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace imp {
namespace {

using Pieces = std::vector<std::pair<std::string, int32_t>>;

// Kimi's regex as onig_to_pcre2 rewrote it before: each [A&&[^Han]] a lookahead group.
std::string kimi_lookahead_form() {
    auto cls = [](const char* a) { return std::string("(?:(?![\\p{Han}])[") + a + "])"; };
    const char* upper = R"(\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M})";
    const char* lower = R"(\p{Ll}\p{Lm}\p{Lo}\p{M})";
    const char* contr = "(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
    return std::string(R"([\p{Han}]+|[^\r\n\p{L}\p{N}]?)") + cls(upper) + "*" + cls(lower) + "+" + contr +
           R"(|[^\r\n\p{L}\p{N}]?)" + cls(upper) + "+" + cls(lower) + "*" + contr +
           R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
}

std::string random_text(std::mt19937& rng, int units) {
    static const char* const kUnits[] = {"a",
                                         "B",
                                         "z",
                                         "Q",
                                         "\xe4\xb8\xad",
                                         "\xe6\x96\x87",
                                         "\xe3\x81\x8b",
                                         "\xe3\x82\xab",
                                         "\xea\xb0\x80",
                                         "\xd8\xa8",
                                         "\xcc\x81",
                                         "\xca\xb0",
                                         "\xc7\x85",
                                         "\xc3\xa9",
                                         "\xc3\x89",
                                         "1",
                                         "7",
                                         "\xd9\xa3",
                                         " ",
                                         "  ",
                                         "\n",
                                         "\r\n",
                                         "\t",
                                         "'s",
                                         "'LL",
                                         "!",
                                         "?",
                                         ".",
                                         ",",
                                         "\xe2\x80\x94",
                                         "\xf0\x9f\x98\x80",
                                         "_",
                                         "-",
                                         "<",
                                         "\xe3\x80\x80",
                                         "Hello",
                                         " world",
                                         "<think>",
                                         "<|im_start|>",
                                         "<SPECIAL_1",
                                         "SPECIAL_2>",
                                         "</"};
    std::string s;
    for (int k = 0; k < units; ++k)
        s += kUnits[rng() % (sizeof(kUnits) / sizeof(kUnits[0]))];
    return s;
}

// T-1: the extended-class rewrite splits like the lookahead rewrite on normal text.
TEST(TokenizerAdversarialTest, KimiExtendedClassSplitsLikeLookahead) {
    auto now = RegexPretokenizer::from_regexes({kKimiTiktokenRegex}, nullptr);
    auto old = RegexPretokenizer::from_regexes({kimi_lookahead_form()}, nullptr);
    ASSERT_NE(now, nullptr);
    ASSERT_NE(old, nullptr);
    std::mt19937 rng(7);
    for (int t = 0; t < 3000; ++t) {
        const std::string s = random_text(rng, static_cast<int>(rng() % 48));
        ASSERT_EQ(now->split(s), old->split(s)) << "case " << t;
    }
    const std::string mixed =
        "Hello WORLD's \xe4\xb8\xad\xe6\x96\x87"
        "abc 12345!!\n";
    EXPECT_EQ(now->split(mixed), old->split(mixed));
    // (?[...]) ignores a literal space in its operands: the rewrite escapes it.
    EXPECT_EQ(onig_to_pcre2("[a &&[^b]]+"), "(?[[a\\x20]&[^b]])+");
    auto sp = RegexPretokenizer::from_regexes({"[a &&[^b]]+"}, nullptr);
    ASSERT_NE(sp, nullptr);
    EXPECT_EQ(sp->split("a ab"), (std::vector<std::string>{"a a", "b"}));
}

// T-1: 2 MiB of capitals is one piece without a per-code-point frame. The lookahead form held
// 640 MiB here; under the 32 MiB match heap cap it now errors instead.
TEST(TokenizerAdversarialTest, KimiCapitalRunStaysUnderHeapCap) {
    auto now = RegexPretokenizer::from_regexes({kKimiTiktokenRegex}, nullptr);
    auto old = RegexPretokenizer::from_regexes({kimi_lookahead_form()}, nullptr);
    ASSERT_NE(now, nullptr);
    ASSERT_NE(old, nullptr);
    const std::string run(size_t{2} << 20, 'A');
    const uint64_t e0 = RegexPretokenizer::match_errors();
    EXPECT_EQ(now->split(run + " hello"), (std::vector<std::string>{run, " hello"}));
    EXPECT_EQ(RegexPretokenizer::match_errors(), e0);
    EXPECT_EQ(old->split(run + " hello").size(), 1u);
    EXPECT_GT(RegexPretokenizer::match_errors(), e0);
}

// T-3: the match limit scales with the piece; the fixed 10 M cut a 10 MiB whitespace run.
TEST(TokenizerAdversarialTest, LongWhitespaceRunSplitsLikeShortOne) {
    auto qwen2 = RegexPretokenizer::from_regexes(gguf_pre_regexes("qwen2"), nullptr);
    ASSERT_NE(qwen2, nullptr);
    const std::string run(size_t{12} << 20, ' ');
    const uint64_t e0 = RegexPretokenizer::match_errors();
    EXPECT_EQ(qwen2->split(run + "a"), (std::vector<std::string>{run.substr(1), " a"}));
    EXPECT_EQ(RegexPretokenizer::match_errors(), e0);
}

// T-3: a match error is counted; the text survives whole.
TEST(TokenizerAdversarialTest, MatchErrorIsCountedNotLost) {
    auto bad = RegexPretokenizer::from_regexes({"(?:a+)+$"}, nullptr);
    ASSERT_NE(bad, nullptr);
    const std::string s = std::string(40, 'a') + "!";
    const uint64_t e0 = RegexPretokenizer::match_errors();
    const auto pieces = bad->split(s);
    EXPECT_GT(RegexPretokenizer::match_errors(), e0);
    std::string joined;
    for (const auto& p : pieces)
        joined += p;
    EXPECT_EQ(joined, s);
}

// Nemotron-3-Nano-like added tokens: 1000 pieces, most start with '<', sorted longest first.
Pieces nemotron_like_pieces() {
    Pieces p = {
        {"<unk>", 0},         {"<s>", 1},        {"</s>", 2},    {"[INST]", 3},   {"[/INST]", 4},
        {"<|im_start|>", 5},  {"<|im_end|>", 6}, {"<think>", 7}, {"</think>", 8}, {"<tool_call>", 9},
        {"</tool_call>", 10}, {"<|im", 11},      {"<think>", 12}};  // duplicate string: the first (id 7) wins
    for (int n = 18; static_cast<int>(p.size()) < 1000; ++n)
        p.emplace_back("<SPECIAL_" + std::to_string(n) + ">", 100 + n);
    std::stable_sort(p.begin(), p.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return p;
}

// The pre-split loop before the trie: first-byte bucket, first memcmp hit in pieces order.
int bucket_match(const Pieces& p, const std::string& t, size_t i) {
    for (size_t s = 0; s < p.size(); ++s)
        if (!p[s].first.empty() && p[s].first[0] == t[i] && i + p[s].first.size() <= t.size() &&
            std::memcmp(t.data() + i, p[s].first.data(), p[s].first.size()) == 0)
            return static_cast<int>(s);
    return -1;
}

TEST(TokenizerAdversarialTest, SpecialTrieMatchesBucketScan) {
    const Pieces p = nemotron_like_pieces();
    const SpecialMatcher m(p);
    std::mt19937 rng(11);
    for (int t = 0; t < 400; ++t) {
        const std::string s = random_text(rng, static_cast<int>(rng() % 64));
        for (size_t i = 0; i < s.size(); ++i)
            ASSERT_EQ(m.match(s, i), bucket_match(p, s, i)) << "case " << t << " pos " << i;
    }
    const std::string s = "<SPECIAL_999><|im_start|><think><|im<SPECIAL_18>";
    for (size_t i = 0; i < s.size(); ++i)
        ASSERT_EQ(m.match(s, i), bucket_match(p, s, i)) << "pos " << i;
    EXPECT_EQ(p[m.match("<think>", 0)].second, 7);
    EXPECT_EQ(SpecialMatcher().match("<s>", 0), -1);
}

// T-2: 4 MiB of '<' against 1000 '<'-pieces cost 4672.3 ms in the bucket scan; the trie walks
// at most the longest piece per position.
TEST(TokenizerAdversarialTest, SpecialScanCostIndependentOfPieceCount) {
    const SpecialMatcher m(nemotron_like_pieces());
    for (const char* unit : {"<", "<SPECIAL_", "<SPECIAL_9"}) {
        std::string t;
        while (t.size() < (size_t{4} << 20))
            t += unit;
        const auto t0 = std::chrono::steady_clock::now();
        size_t hits = 0;
        for (size_t i = 0; i < t.size(); ++i)
            hits += m.match(t, i) >= 0;
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT_EQ(hits, 0u) << unit;
        EXPECT_LT(ms, 500.0) << unit;
    }
}

// T-4: one ill-formed byte made the whole text one piece (PCRE2 refuses the subject). Well-formed
// runs split as usual; each ill-formed maximal subpart is its own piece (raw bytes, round-trips).
TEST(TokenizerAdversarialTest, IllFormedUtf8OnlyIsolatesTheBadBytes) {
    using V = std::vector<std::string>;
    auto gpt2 = RegexPretokenizer::from_regexes({kGpt2PretokRegex}, nullptr);
    ASSERT_NE(gpt2, nullptr);
    EXPECT_EQ(gpt2->split("\xFFhello world"), (V{"\xFF", "hello", " world"}));
    // Truncated 3-byte char = one subpart; F0 80 = two (80 is no valid second byte after F0).
    EXPECT_EQ(gpt2->split("a\xE2\x82 b\xF0\x80"
                          "c"),
              (V{"a", "\xE2\x82", " b", "\xF0", "\x80", "c"}));
    EXPECT_EQ(gpt2->split("x\xE2\x82"), (V{"x", "\xE2\x82"}));
    // Surrogates (ED A0..BF) and overlongs (C0, C1, E0 80..9F) are ill-formed too.
    EXPECT_EQ(gpt2->split("p\xED\xA0\x80q\xC0\xAFr"),
              (V{"p", "\xED", "\xA0", "\x80", "q", "\xC0", "\xAF", "r"}));
    // Well-formed multi-byte text is untouched.
    const std::string ok = "na\xC3\xAFve \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80!";
    EXPECT_EQ(gpt2->split(ok), (V{"na\xC3\xAFve", " \xE4\xB8\xAD\xE6\x96\x87", " \xF0\x9F\x98\x80!"}));
}

}  // namespace
}  // namespace imp
