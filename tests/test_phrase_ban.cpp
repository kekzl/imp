// Banned phrases (roadmap row 118): the pure text rules the engine's rewind relies on.

#include "runtime/phrase_ban.h"
#include "runtime/phrase_regex.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace imp {
namespace {

TEST(PhraseBan, OnlyMatchesThatEndInTheNewText) {
    const std::vector<std::string> ph = {"delve", "tapestry"};
    // "I will delve" with prev_len 7 ("I will "): "delve" ends in the new text.
    EXPECT_EQ(phrase_match_start("I will delve", 7, ph), 7u);
    // Same text, everything already seen: no new match.
    EXPECT_FALSE(phrase_match_start("I will delve", 12, ph).has_value());
    // A phrase split over the old/new boundary still matches ("del" old, "ve" new).
    EXPECT_EQ(phrase_match_start("I will delve", 10, ph), 7u);
    // Earliest start wins across phrases.
    EXPECT_EQ(phrase_match_start("a tapestry to delve", 9, ph), 2u);
    EXPECT_FALSE(phrase_match_start("deliver", 0, ph).has_value());
}

TEST(PhraseBan, TokenAtByteAndSafePrefix) {
    // tokens "The", " capital", " of": ends 3, 11, 14
    const std::vector<uint32_t> ends = {3, 11, 14};
    EXPECT_EQ(phrase_token_at(ends, 0), 0u);
    EXPECT_EQ(phrase_token_at(ends, 2), 0u);
    EXPECT_EQ(phrase_token_at(ends, 3), 1u);  // byte 3 is the space opening " capital"
    EXPECT_EQ(phrase_token_at(ends, 13), 2u);
    // max phrase 5 bytes: a later match starts at byte >= 14 - 4 = 10, inside token 1.
    EXPECT_EQ(phrase_safe_tokens(ends, 14, 5), 1u);
    // max phrase 1 byte: every finished token is safe.
    EXPECT_EQ(phrase_safe_tokens(ends, 14, 1), 3u);
    // text shorter than the window: nothing is safe yet.
    EXPECT_EQ(phrase_safe_tokens(ends, 14, 40), 0u);
    // A match start is never inside a safe token: the rewind cannot reach delivered text.
    const std::vector<std::string> ph = {"of"};
    const size_t safe = phrase_safe_tokens({3, 11}, 11, 2);  // before " of" arrived
    const auto hit = phrase_match_start("The capital of", 11, ph);
    ASSERT_TRUE(hit.has_value());
    EXPECT_GE(phrase_token_at(ends, *hit), safe);
}

// Hybrids: a rewind to pos restores the slab with the most tokens that still lets the next
// forward read output[consumed] (consumed <= pos - 1); periodic saves never overwrite slot 0.
TEST(PhraseBan, RecurrentSnapshotPickAndSlot) {
    EXPECT_EQ(PhraseBanState{}.snap_consumed, (std::array<int, kPhraseSnapSlots>{-1, -1, -1}));
    const std::array<int, kPhraseSnapSlots> c = {0, 32, 64};
    EXPECT_EQ(phrase_pick_snapshot(c, 70), 2);
    EXPECT_EQ(phrase_pick_snapshot(c, 65), 2);
    EXPECT_EQ(phrase_pick_snapshot(c, 64), 1);
    EXPECT_EQ(phrase_pick_snapshot(c, 33), 1);
    EXPECT_EQ(phrase_pick_snapshot(c, 32), 0);
    EXPECT_EQ(phrase_pick_snapshot(c, 1), 0);
    EXPECT_EQ(phrase_pick_snapshot({-1, -1, -1}, 5), -1);
    EXPECT_EQ(phrase_pick_snapshot({0, -1, 32}, 40), 2);
    EXPECT_EQ(phrase_snapshot_slot({0, -1, -1}), 1);
    EXPECT_EQ(phrase_snapshot_slot({0, 32, -1}), 2);
    EXPECT_EQ(phrase_snapshot_slot({0, 32, 64}), 1);
    EXPECT_EQ(phrase_snapshot_slot({0, 96, 64}), 2);
}

// Inkling (B-111 S6): the slab or own grid checkpoint (every 256 positions) with the most output tokens at
// or before pos - 1 that the slot's sliding rings still reach; none = the phrase is let through.
TEST(PhraseBan, InklingRestorePicksTheClosestReachableState) {
    const std::array<int, kPhraseSnapSlots> c = {0, 32, 64};
    const auto all = [](int) { return true; };
    const auto none = [](int) { return false; };
    const auto pick = [&](size_t pos, int n_in, const std::function<bool(int)>& reach,
                          const std::function<bool(int)>& held) {
        const PhraseRestore r = phrase_pick_restore(c, pos, n_in, 256, reach, held);
        return std::pair(r.slot, r.consumed);
    };
    // Prompt 300: the next checkpoint (512) is 212 output tokens on.
    EXPECT_EQ(pick(70, 300, all, all), std::pair(2, 64));
    EXPECT_EQ(pick(65, 300, all, all), std::pair(2, 64));
    EXPECT_EQ(pick(64, 300, all, all), std::pair(1, 32));
    EXPECT_EQ(pick(0, 300, all, all), std::pair(0, 0));
    // A slab the rings no longer reach is skipped.
    EXPECT_EQ(pick(70, 300, [](int k) { return k < 64; }, all), std::pair(1, 32));
    EXPECT_EQ(pick(70, 300, none, all), std::pair(-1, -1));
    // Prompt 200: the checkpoint at 256 holds 56 output tokens, more than slab 1, fewer than slab 2.
    EXPECT_EQ(pick(63, 200, all, all), std::pair(-1, 56));
    EXPECT_EQ(pick(63, 200, all, none), std::pair(1, 32));
    EXPECT_EQ(pick(70, 200, all, all), std::pair(2, 64));
    EXPECT_EQ(pick(70, 200, none, all), std::pair(-1, 56));
    // Prompt 512 ends on the grid: its checkpoint stands in for slab 0.
    EXPECT_EQ(pick(0, 512, none, all), std::pair(-1, 0));
    EXPECT_EQ(pick(0, 512, all, all), std::pair(0, 0));
}

TEST(PhraseBan, RegexCompileRejectsBadAndEmptyMatching) {
    std::string why;
    EXPECT_EQ(PhraseRegex::compile("(unclosed", why), nullptr);
    EXPECT_NE(why.find("does not compile"), std::string::npos) << why;
    why.clear();
    EXPECT_EQ(PhraseRegex::compile("x*", why), nullptr);
    EXPECT_EQ(why, "pattern matches the empty string");
    EXPECT_NE(PhraseRegex::compile(R"(\d{3,})", why), nullptr);
}

// A match counts once it ends in the new text; zero-length and old matches do not.
TEST(PhraseBan, RegexMatchEndsInNewTextInsideTheWindow) {
    std::string why;
    const auto re = PhraseRegex::compile(R"(\b[0-9]{3}\b)", why);
    ASSERT_NE(re, nullptr) << why;
    EXPECT_EQ(re->match_start("call 911 now", 0, 0), 5u);
    EXPECT_EQ(re->match_start("call 911 now", 0, 8), std::nullopt) << "ended at byte 8, nothing new";
    EXPECT_EQ(re->match_start("call 911 now 112", 0, 13), 13u) << "the old match is skipped";

    PhraseBanState s;
    s.phrases = {"now"};
    s.regex = {re};
    EXPECT_EQ(phrase_hit(s, "call 911 now", 0), 5u) << "the earlier start wins";
    EXPECT_EQ(phrase_hit(s, "call 911 now", 9), 9u);
    // Only the last kMaxBannedPhraseBytes bytes are searched: a match starting before them passes.
    PhraseBanState wide;
    wide.regex = {PhraseRegex::compile("1 +x", why)};
    ASSERT_NE(wide.regex[0], nullptr) << why;
    const std::string far = "911" + std::string(kMaxBannedPhraseBytes, ' ') + "x";
    EXPECT_EQ(phrase_hit(wide, far, far.size() - 1), std::nullopt);
    EXPECT_EQ(phrase_hit(wide, "911   x", 6), 2u);

    // A token boundary splits a UTF-8 character: no error, the match after it still counts.
    const auto word = PhraseRegex::compile("Stra(ss|ß)e", why);
    ASSERT_NE(word, nullptr) << why;
    const std::string split = std::string("gro") + "\xC3";  // first byte of U+00DF only
    EXPECT_EQ(word->match_start(split, 0, 0), std::nullopt);
    EXPECT_EQ(word->match_start(split + " Strasse", 0, 4), 5u);
}

// S-11: one step budget per scan, shared by all patterns; spent = no match, literal phrases still hit.
TEST(PhraseBan, RegexStepBudgetIsSharedAndSpentMeansNoMatch) {
    std::string why;
    PhraseBanState s;
    s.regex = {PhraseRegex::compile(R"((a|aa)+\d)", why), PhraseRegex::compile("c", why)};
    ASSERT_NE(s.regex[0], nullptr) << why;
    ASSERT_NE(s.regex[1], nullptr) << why;
    const std::string text = std::string(40, 'a') + "c";
    RegexBudget b;
    EXPECT_EQ(phrase_hit(s, text, text.size() - 1, b), std::nullopt) << "the first pattern spent the budget";
    EXPECT_EQ(b.left, 0u);
    s.phrases = {"c"};
    EXPECT_EQ(phrase_hit(s, text, text.size() - 1), 40u) << "literal phrases cost no budget";

    // A benign match costs a few steps; a budget below them finds nothing.
    const auto num = PhraseRegex::compile(R"(\b[0-9]{3}\b)", why);
    ASSERT_NE(num, nullptr) << why;
    RegexBudget full;
    EXPECT_EQ(num->match_start("call 911 now", 0, 0, full), 5u);
    const uint32_t spent = kRegexStepBudget - full.left;
    EXPECT_GT(spent, 0u);
    EXPECT_LT(spent, 64u);
    RegexBudget tight{.left = spent - 1};
    EXPECT_EQ(num->match_start("call 911 now", 0, 0, tight), std::nullopt);
    EXPECT_EQ(tight.left, 0u);
}

// S-11 cost: kMaxBannedRegex catastrophic patterns over a kMaxBannedPhraseBytes window, one
// phrase_hit per token as phrase_after_append_ runs it. Prints the median of 7 runs per text.
TEST(PhraseBan, DISABLED_RegexWorstCaseScanBench) {
    const std::vector<std::string> pats = {"(a|aa)+b",
                                           "(a|aa)+\\d",
                                           "(a+)+\\d",
                                           "(a|a?)+\\d",
                                           "(\\w+\\s?)+\\d",
                                           "\\b(?:delve|tapestry)\\b",
                                           "(?i)\\b(?:as an ai|i cannot|i'm sorry|delve|tapestry|testament|"
                                           "realm|embark|intricate|nuanced|vibrant|seamless|leverage|"
                                           "robust|pivotal|foster|underscore|showcase|journey|landscape)\\b"};
    struct Text {
        std::string name, body;
    };
    std::vector<Text> texts;
    std::string prose;
    while (prose.size() < kMaxBannedPhraseBytes)
        prose += "the quick brown fox jumps over the lazy dog and keeps going ";
    prose.resize(kMaxBannedPhraseBytes);
    texts.push_back({"prose", prose});
    texts.push_back({"a*255+cb", std::string(kMaxBannedPhraseBytes - 2, 'a') + "cb"});
    for (int k : {12, 16, 18, 20, 22, 24, 26, 28}) {
        std::string t;
        while (t.size() + static_cast<size_t>(k) + 1 < kMaxBannedPhraseBytes - 1)
            t += std::string(static_cast<size_t>(k), 'a') + "c";
        t.resize(kMaxBannedPhraseBytes - 1, 'a');
        texts.push_back({"(a*" + std::to_string(k) + "+c)*+b", t + "b"});
    }
    for (const auto& p : pats) {
        std::string why;
        PhraseBanState s;
        for (int i = 0; i < kMaxBannedRegex; i++)
            s.regex.push_back(PhraseRegex::compile(p, why));
        ASSERT_NE(s.regex[0], nullptr) << why;
        double worst = 0;
        size_t sink = 0;
        for (const auto& t : texts) {
            std::vector<double> ms;
            uint32_t steps = 0;
            for (int run = 0; run < 7; run++) {
                RegexBudget b;
                const auto t0 = std::chrono::steady_clock::now();
                const auto hit = phrase_hit(s, t.body, t.body.size() - 1, b);
                ms.push_back(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                sink += hit.value_or(0);
                steps = kRegexStepBudget - b.left;
            }
            std::ranges::sort(ms);
            worst = std::max(worst, ms[3]);
            std::printf("BENCH pattern=%-12s x%d text=%-16s bytes=%zu steps=%u median_ms_per_token=%.3f\n",
                        p.c_str(), kMaxBannedRegex, t.name.c_str(), t.body.size(), steps, ms[3]);
        }
        std::printf("BENCH pattern=%-12s worst_median_ms_per_token=%.3f (sink %zu)\n", p.c_str(), worst,
                    sink);
    }
}

}  // namespace
}  // namespace imp
