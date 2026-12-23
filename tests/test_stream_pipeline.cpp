// Pure holdback + UTF-8-boundary logic in stream_pipeline.h, single source of truth for all
// three streaming handlers (Test-Audit Phase 2, Risk #5). Bug: with max_stop_len==0, holdback
// math pending.size()-max_stop_len+1 evaluated to size+1 and read one byte past pending_text,
// emitting the std::string '\0' terminator into every SSE delta and silently disabling
// cross-token stop matching; mock-server contract tests stayed green throughout.

#include "stream_pipeline.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

using imp::stream::holdback_decision;
using imp::stream::utf8_complete_len;

// Faithful re-implementation of the handler flush loop driven by holdback_decision, so
// stream==non-stream equality can be asserted end to end (mirrors handlers.cpp: append,
// decide, flush prefix, drop the stop and everything after it on a complete match).
struct StreamSim {
    std::string pending;
    std::string emitted;  // concatenation of all SSE content deltas
    bool stopped = false;

    void feed(const std::string& piece, size_t max_stop_len, const std::vector<std::string>& stops) {
        if (stopped)
            return;
        pending += piece;
        auto d = holdback_decision(pending, max_stop_len, stops);
        // flush_text contract: emit pending[0:flush_len], erase it.
        ASSERT_LE(d.flush_len, pending.size());  // never escapes the buffer (the bug)
        emitted.append(pending, 0, d.flush_len);
        pending.erase(0, d.flush_len);
        if (d.complete_match) {
            stopped = true;
            pending.clear();  // stop + tail are dropped, never emitted
        }
    }

    // Final trailing flush (handlers emit leftover pending_text at loop end).
    void finish() {
        if (!stopped)
            emitted += pending;
        pending.clear();
    }
};

// ---------------------------------------------------------------------------
// The NUL regression: max_stop_len == 0 must flush exactly the buffer, no +1.
// ---------------------------------------------------------------------------

TEST(Holdback, NoStopSequencesFlushesWholeBufferNoOverrun) {
    // No stop sequences -> max_stop_len 0. The buffer "4 " (the regression's
    // observed payload) must flush all 2 bytes and NOTHING more. The pre-fix
    // code returned 3 (= 2 - 0 + 1), reading the '\0' terminator.
    std::string pending = "4 ";
    auto d = holdback_decision(pending, /*max_stop_len=*/0, /*stops=*/{});
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(d.flush_len, 2u);  // == size, not size+1
}

TEST(Holdback, EmptyBufferFlushesNothing) {
    auto d = holdback_decision("", 0, {});
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(d.flush_len, 0u);
}

// ---------------------------------------------------------------------------
// Stop-sequence holdback across chunk boundaries.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Which stop sequence matched (#1550), and where.
// ---------------------------------------------------------------------------

TEST(Holdback, ReportsWhichStopSequenceMatched) {
    std::string pending = "hello</tool>rest";
    auto d = holdback_decision(pending, 7, {"</tool>"});
    ASSERT_TRUE(d.complete_match);
    EXPECT_EQ(d.matched_index, 0);
    EXPECT_EQ(d.flush_len, 5u);
}

TEST(Holdback, NoMatchLeavesTheIndexUnset) {
    std::string pending = "hello";
    auto d = holdback_decision(pending, 7, {"</tool>"});
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(d.matched_index, -1);
}

// List order used to decide the cut: {"B","A"} on "xAyB" cut at offset 3 ("B") while
// the model's text ended at "A", offset 1. Documented contract always said first occurrence.
TEST(Holdback, EarliestOccurrenceWinsNotListOrder) {
    std::string pending = "xAyB";
    auto d = holdback_decision(pending, 1, {"B", "A"});
    ASSERT_TRUE(d.complete_match);
    EXPECT_EQ(d.flush_len, 1u);
    EXPECT_EQ(d.matched_index, 1);  // "A"
}

TEST(Holdback, EmptyStopSequenceIsSkippedNotMatched) {
    std::string pending = "abc";
    auto d = holdback_decision(pending, 3, {"", "c"});
    ASSERT_TRUE(d.complete_match);
    EXPECT_EQ(d.matched_index, 1);
    EXPECT_EQ(d.flush_len, 2u);
}

TEST(Holdback, HoldsBackPotentialPartialPrefix) {
    // stop="STOP": "helloST" can still grow into "...STOP" only through the tail "ST".
    std::vector<std::string> stops = {"STOP"};
    auto d = holdback_decision("helloST", /*max_stop_len=*/4, stops);
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(d.flush_len, 5u);  // emits "hello", holds "ST"
}

// The implicit "\nHuman:" stop of think models held the last 5 bytes of every reply, so the
// first content delta ("Based") waited one decode step for the next token (Qwen4: +5-16 ms).
TEST(Holdback, TailThatCannotStartAStopFlushesWhole) {
    auto d = holdback_decision("Based", 7, {"\nHuman:"});
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(d.flush_len, 5u);
}

TEST(Holdback, HoldsOnlyTheLongestStopPrefixTail) {
    auto d = holdback_decision("Done.\nHu", 7, {"\nHuman:"});
    EXPECT_EQ(d.flush_len, 5u);  // holds "\nHu"
    auto d2 = holdback_decision("a\nb", 7, {"\nHuman:"});
    EXPECT_EQ(d2.flush_len, 3u);  // "\nb" is no prefix: nothing held
    auto d3 = holdback_decision("xSTOPS", 5, {"STOP", "STOPS!"});
    EXPECT_TRUE(d3.complete_match);  // a complete stop wins over a longer pending one
    EXPECT_EQ(d3.flush_len, 1u);
}

TEST(Holdback, StopSplitAcrossPiecesStillStops) {
    StreamSim sim;
    const std::vector<std::string> stops = {"\nHuman:"};
    for (const char* p : {"Hi", " there", "\n", "Hu", "man", ": more"})
        sim.feed(p, 7, stops);
    sim.finish();
    EXPECT_TRUE(sim.stopped);
    EXPECT_EQ(sim.emitted, "Hi there");
}

TEST(Holdback, FalseStopPrefixIsReleasedOnTheNextPiece) {
    StreamSim sim;
    const std::vector<std::string> stops = {"\nHuman:"};
    sim.feed("Line one", 7, stops);
    EXPECT_EQ(sim.emitted, "Line one");
    sim.feed("\nHu", 7, stops);
    EXPECT_EQ(sim.emitted, "Line one");
    sim.feed("go", 7, stops);
    EXPECT_EQ(sim.emitted, "Line one\nHugo");
    EXPECT_FALSE(sim.stopped);
}

TEST(Holdback, ShortBufferUnderMaxStopLenHeldEntirely) {
    // Buffer "ST" (len 2) <= max_stop_len 4 -> nothing is safe yet, hold all.
    std::vector<std::string> stops = {"STOP"};
    auto d = holdback_decision("ST", 4, stops);
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(d.flush_len, 0u);
}

TEST(Holdback, CompleteMatchFlushesPrefixAndSignalsStop) {
    // "abcSTOPxyz": first occurrence of STOP at byte 3 -> flush "abc", stop.
    std::vector<std::string> stops = {"STOP"};
    auto d = holdback_decision("abcSTOPxyz", 4, stops);
    EXPECT_TRUE(d.complete_match);
    EXPECT_EQ(d.flush_len, 3u);  // "abc"; the stop and "xyz" are dropped
}

// Used to assert the OPPOSITE (list order wins) intentionally, pinning the loop rather than
// the documented contract ("byte offset of the FIRST occurrence"); list order shipped text
// between two stops the model was never meant to generate past. Both orders now cut at byte
// 2 (#1550, found while making the matched sequence reportable).
TEST(Holdback, EarliestOccurrenceWinsWhicheverOrderTheListIsIn) {
    std::vector<std::string> stops = {"STOP", "END"};
    auto d = holdback_decision("hiENDxxSTOP", 4, stops);
    EXPECT_TRUE(d.complete_match);
    EXPECT_EQ(d.flush_len, 2u);  // "hi", cut at "END"
    EXPECT_EQ(d.matched_index, 1);

    std::vector<std::string> reversed = {"END", "STOP"};
    auto d2 = holdback_decision("hiENDxxSTOP", 4, reversed);
    EXPECT_TRUE(d2.complete_match);
    EXPECT_EQ(d2.flush_len, 2u);
    EXPECT_EQ(d2.matched_index, 0);
}

TEST(StreamSim, StopMatchSplitAcrossChunksIsCaught) {
    // The stop arrives in pieces "ST"+"OP" — the holdback must not emit "ST"
    // early (it could be a stop prefix) and must catch the match once complete.
    StreamSim s;
    std::vector<std::string> stops = {"STOP"};
    s.feed("hi ", 4, stops);
    s.feed("ST", 4, stops);
    s.feed("OP done", 4, stops);
    s.finish();
    // Everything before STOP ("hi ") is visible; STOP and after are dropped.
    EXPECT_EQ(s.emitted, "hi ");
    EXPECT_TRUE(s.stopped);
}

// ---------------------------------------------------------------------------
// UTF-8 boundary handling: never emit a half codepoint.
// ---------------------------------------------------------------------------

TEST(Utf8, CompleteAsciiAndMultibyteEmitFully) {
    EXPECT_EQ(utf8_complete_len("hello"), 5u);
    // "é" = 0xC3 0xA9 (2 bytes), complete.
    EXPECT_EQ(utf8_complete_len("a\xC3\xA9"), 3u);
    // "€" = 0xE2 0x82 0xAC (3 bytes), complete.
    EXPECT_EQ(utf8_complete_len("\xE2\x82\xAC"), 3u);
}

TEST(Utf8, TruncatedTrailingSequenceHeldBack) {
    // "a" + lead byte of a 2-byte codepoint (0xC3) with no continuation:
    // emit only "a" (1), hold the dangling lead byte.
    EXPECT_EQ(utf8_complete_len("a\xC3"), 1u);
    // 3-byte "€" missing its last byte: lead 0xE2 + one continuation 0x82.
    // Start of the sequence is index 0 -> hold all, emit 0.
    EXPECT_EQ(utf8_complete_len("\xE2\x82"), 0u);
    // 4-byte codepoint (U+1F600 "😀" = F0 9F 98 80) missing the last byte after
    // a leading 'x': emit "x" (1), hold the 3 partial bytes.
    EXPECT_EQ(utf8_complete_len("x\xF0\x9F\x98"), 1u);
}

TEST(Utf8, EmptyAndInvalidLead) {
    EXPECT_EQ(utf8_complete_len(""), 0u);
    // A stray continuation byte (0x80) after valid ASCII: walk-back lands on index 0 ('a', a
    // complete 1-byte lead), so the whole 2-byte string is reported (production fallback: emit
    // what we have rather than stall).
    EXPECT_EQ(utf8_complete_len("a\x80"), 2u);
}

TEST(StreamMultibyteSim, SplitCodepointNeverEmittedHalf) {
    // Simulate the UTF-8 buffering the handler does on top of holdback: a
    // 2-byte "é" split as 0xC3 then 0xA9 must never appear half-emitted.
    // We model the handler's utf8_buf flush (no stop sequences).
    std::string utf8_buf;
    std::string out;
    auto push = [&](const std::string& piece) {
        utf8_buf += piece;
        size_t c = utf8_complete_len(utf8_buf);
        out.append(utf8_buf, 0, c);
        utf8_buf.erase(0, c);
    };
    push("a\xC3");  // "a" emits, 0xC3 held
    EXPECT_EQ(out, "a");
    push("\xA9z");  // now "éz" complete
    EXPECT_EQ(out, "a\xC3\xA9z");
    EXPECT_TRUE(utf8_buf.empty());
}

// ---------------------------------------------------------------------------
// Stream concatenation == non-stream result for the same token sequence.
// ---------------------------------------------------------------------------

TEST(StreamEquality, NoStopSequencesConcatEqualsFullDecode) {
    // Non-stream result for a token decode would be the full concatenation of
    // all pieces. Streaming with no stop sequences (max_stop_len 0) must emit
    // exactly that, byte-for-byte (this is the path the NUL bug corrupted).
    std::vector<std::string> pieces = {"The ", "quick ", "brown ", "fox"};
    std::string nonstream;
    for (auto& p : pieces)
        nonstream += p;

    StreamSim s;
    for (auto& p : pieces)
        s.feed(p, 0, {});
    s.finish();

    EXPECT_EQ(s.emitted, nonstream);
    EXPECT_EQ(s.emitted, "The quick brown fox");
}

TEST(StreamEquality, WithStopMatchesNonStreamTruncation) {
    // Non-stream handler truncates output_text at the first stop occurrence
    // (handlers.cpp: output_text.substr(0, pos)). The streamed concatenation
    // must equal that same truncation.
    std::vector<std::string> pieces = {"answer: 42", "\nHuman: more"};
    std::vector<std::string> stops = {"\nHuman:"};
    size_t msl = stops[0].size();

    // Non-stream reference: build full text, cut at first stop.
    std::string full;
    for (auto& p : pieces)
        full += p;
    size_t pos = full.find(stops[0]);
    std::string nonstream = full.substr(0, pos);

    StreamSim s;
    for (auto& p : pieces)
        s.feed(p, msl, stops);
    s.finish();

    EXPECT_EQ(s.emitted, nonstream);
    EXPECT_EQ(s.emitted, "answer: 42");
}
