// The visible text of /v1/completions (tools/imp-server/completion_text.h), as both transports feed it.

#include "completion_text.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

using imp::server::CompletionText;

namespace {

struct Reply {
    std::string text;
    std::vector<int> index_of_byte;
};

// 100 = <|channel>, 101 = <channel|>
Reply run(const std::vector<std::string>& pieces, bool strip = true, int open = -1, int close = -1) {
    CompletionText ct(strip, open, close);
    Reply r;
    auto take = [&](const CompletionText::Visible& v) {
        size_t n = 0;
        for (const auto& e : v.spans) {
            EXPECT_EQ(e.offset, n);
            n += e.length;
            r.index_of_byte.insert(r.index_of_byte.end(), e.length, e.token_index);
        }
        EXPECT_EQ(n, v.text.size());
        r.text += v.text;
    };
    for (size_t i = 0; i < pieces.size(); ++i) {
        const int id = pieces[i] == "<|channel>" ? 100 : pieces[i] == "<channel|>" ? 101 : 7;
        take(ct.feed(pieces[i], id, static_cast<int>(i)));
    }
    take(ct.finish());
    return r;
}

TEST(CompletionText, ALeadingThinkBlockIsDroppedAndTheAnswerKeepsItsIndices) {
    const Reply r = run({"<think>", "a\n\nb", "</think>", "\n\n", "8", "."});
    EXPECT_EQ(r.text, "8.");
    EXPECT_EQ(r.index_of_byte, (std::vector<int>{4, 5}));
}

TEST(CompletionText, AnUnclosedBlockLeavesNothing) { EXPECT_EQ(run({"<think>", "hmm", " so"}).text, ""); }

TEST(CompletionText, PlainTextStreamsUnchanged) {
    const Reply r = run({"\n\n", "Paris", " is"});
    EXPECT_EQ(r.text, "\n\nParis is");
    EXPECT_EQ(r.index_of_byte.front(), 0);
    EXPECT_EQ(r.index_of_byte.back(), 2);
}

TEST(CompletionText, AHeldMarkerPrefixComesOutAtTheEnd) {
    const Reply r = run({"<", "th"});
    EXPECT_EQ(r.text, "<th");
    EXPECT_EQ(r.index_of_byte, (std::vector<int>{0, 1, 1}));
}

TEST(CompletionText, ReasoningFormatNoneKeepsTheBlock) {
    EXPECT_EQ(run({"<think>", "a", "</think>", "b"}, /*strip=*/false).text, "<think>a</think>b");
}

TEST(CompletionText, ChannelHeadersGoBodiesStay) {
    EXPECT_EQ(run({"<|channel>", "thought", "\n", "a ", "<channel|>", "b"}, false, 100, 101).text, "a b");
}

}  // namespace
