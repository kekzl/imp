// Streaming half of the think/content demux: non-streaming splits reasoning offline (a
// </think> anywhere proves the prefix was reasoning); streaming decides per token, and the
// two paths disagreeing is user-visible (same request returns chain-of-thought in
// reasoning_content without stream:true, as the visible answer with it).
// Real case (found via Claude Code against imp-server): a tool request suppresses thinking, a
// PRE-CLOSED think block renders, the model reasons anyway - output carries no opener, only
// the closer, so scanning for an opener never succeeds and reasoning streams as the answer.

#include <gtest/gtest.h>

#include "reasoning_split.h"
#include "utils.h"  // extract_reasoning, the non-streaming oracle

#include <string>
#include <vector>

using imp::server::StreamReasoningSplitter;
using imp::server::ThinkPhase;

namespace {

struct Split {
    std::string reasoning;
    std::string content;
    int reasoning_tokens = 0;
};

// Feed pieces as if they were decoded tokens. `close_id` is the special-token
// id for `</think>` (-1 when the model spells it as text).
Split drive(StreamReasoningSplitter& s, const std::vector<std::string>& pieces, int close_id = -1,
            const std::string& close_piece = "</think>") {
    Split out;
    for (const auto& p : pieces) {
        const int id = (close_id >= 0 && p == close_piece) ? close_id : 1;
        auto r = s.feed(p, id);
        out.reasoning += r.reasoning;
        out.content += r.content;
        out.reasoning_tokens += r.reasoning_tokens;
    }
    auto fin = s.finish();
    out.reasoning += fin.reasoning;
    out.content += fin.content;
    return out;
}

// The tool-request budget, from the driver's own rule (scan_hold, reasoning_split.h).
const int kAgentScan = imp::server::scan_hold(/*has_tools=*/true, /*explicit_thinking_off=*/false).limit;

// A chain of thought long enough to outrun the default 8-token scan budget —
// real ones are hundreds of tokens.
std::vector<std::string> long_cot() {
    std::vector<std::string> v;
    for (int i = 0; i < 40; i++)
        v.push_back("reason" + std::to_string(i) + " ");
    return v;
}

}  // namespace

// The baseline the streaming path already got right: an explicit opener.
TEST(StreamReasoningSplit, OpenerInOutputRoutesToReasoning) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1);
    auto r = drive(s, {"<think>", "thinking ", "more", "</think>", "the answer"});
    EXPECT_NE(r.reasoning.find("thinking"), std::string::npos) << r.reasoning;
    EXPECT_EQ(r.content, "the answer");
}

// "The flame" + " guttered" (continue_final_message): the first space belongs to the client's sentence; a
// fresh answer still drops its leading whitespace.
TEST(StreamReasoningSplit, ContinuedAnswerKeepsItsFirstSpace) {
    for (const bool plain_release : {false, true}) {
        StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1), fresh(ThinkPhase::SCAN, -1, -1);
        s.set_release_on_plain_text(plain_release);
        fresh.set_release_on_plain_text(plain_release);
        s.set_continues_content();
        EXPECT_EQ(drive(s, {" guttered", " but", " held"}).content, " guttered but held");
        if (plain_release) {
            EXPECT_EQ(drive(fresh, {" guttered", " but", " held"}).content, "guttered but held");
        }
    }
}

// Thinking off, answer starts with an emoji: its first byte-fallback token decodes to bytes the
// UTF-8 stitch holds, so the splitter sees "" first. Read as an empty special token it routed the
// whole answer to reasoning (Qwen3.8-27B, 39 of 39 tokens, content empty).
TEST(StreamReasoningSplit, HeldPartialCharacterIsNotAnEmptyThinkToken) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1);
    s.set_release_on_plain_text(true);
    Split out;
    auto r = s.feed("", 1, /*piece_held=*/true);
    out.reasoning += r.reasoning;
    out.content += r.content;
    for (const std::string p : {"\xF0\x9F\x8D\x8E", "\xF0\x9F\x9A\x80", " hi"}) {
        r = s.feed(p, 1);
        out.reasoning += r.reasoning;
        out.content += r.content;
    }
    auto fin = s.finish();
    out.reasoning += fin.reasoning;
    out.content += fin.content;
    EXPECT_EQ(out.reasoning, "");
    EXPECT_EQ(out.content, "\xF0\x9F\x8D\x8E\xF0\x9F\x9A\x80 hi");

    // A genuinely empty first token (a special opener that decodes to "") still opens reasoning.
    StreamReasoningSplitter t(ThinkPhase::SCAN, -1, -1);
    t.set_release_on_plain_text(true);
    auto e = drive(t, {"", "plan ", "</think>", "answer"});
    EXPECT_EQ(e.content, "answer");
    EXPECT_NE(e.reasoning.find("plan"), std::string::npos) << e.reasoning;
}

// Generation that starts inside a template-opened block: no opener arrives, and
// the phase says so up front.
TEST(StreamReasoningSplit, PromptOpenedBlockStartsInReasoning) {
    StreamReasoningSplitter s(ThinkPhase::REASONING, -1, -1);
    auto r = drive(s, {"thinking ", "more ", "</think>", "the answer"});
    EXPECT_NE(r.reasoning.find("thinking"), std::string::npos) << r.reasoning;
    EXPECT_EQ(r.content, "the answer");
}

// Suppressed thinking on a model that reasons anyway: no opener, a long chain of thought,
// then the closer. Everything before the closer is reasoning; scanning for an opener that
// never comes must not dump it into the visible channel. kAgentScan (the tool-request budget)
// must outlast a real chain of thought, or the closer arrives after the leak.
TEST(StreamReasoningSplit, CloserWithoutOpenerReclassifiesTheWholePrefix) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, kAgentScan);
    auto pieces = long_cot();
    pieces.push_back("</think>");
    pieces.push_back("the answer");
    auto r = drive(s, pieces);
    EXPECT_EQ(r.content, "the answer") << "chain of thought leaked into content: " << r.content;
    EXPECT_NE(r.reasoning.find("reason0"), std::string::npos) << "prefix not classified as reasoning";
    EXPECT_NE(r.reasoning.find("reason39"), std::string::npos);
    EXPECT_EQ(r.reasoning.find("the answer"), std::string::npos) << "answer trapped in reasoning";
}

// Same, with `</think>` arriving as a single special token rather than text —
// which is how Qwen3 emits it.
TEST(StreamReasoningSplit, CloserAsSpecialTokenAlsoReclassifies) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, /*think_end_id=*/42, kAgentScan);
    auto pieces = long_cot();
    pieces.push_back("</think>");
    pieces.push_back("the answer");
    auto r = drive(s, pieces, /*close_id=*/42);
    EXPECT_EQ(r.content, "the answer") << "leaked: " << r.content;
    EXPECT_NE(r.reasoning.find("reason0"), std::string::npos);
}

// The other direction must not regress: a model that does NOT reason has to
// reach the user. Holding output while waiting for a closer that never comes is
// only acceptable if it is bounded and then flushed as content.
TEST(StreamReasoningSplit, NoReasoningStillFlushesAsContent) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, kAgentScan);
    std::vector<std::string> pieces;
    for (int i = 0; i < 40; i++)
        pieces.push_back("word" + std::to_string(i) + " ");
    auto r = drive(s, pieces);
    EXPECT_TRUE(r.reasoning.empty()) << "plain answer misclassified as reasoning: " << r.reasoning;
    EXPECT_NE(r.content.find("word0"), std::string::npos);
    EXPECT_NE(r.content.find("word39"), std::string::npos);
}

// CONTENT phase is a pass-through — a request that asked for no extraction must
// not have its text reshuffled by either mechanism.
TEST(StreamReasoningSplit, ContentPhaseIsPassThrough) {
    StreamReasoningSplitter s(ThinkPhase::CONTENT, -1, -1);
    auto r = drive(s, {"plain ", "answer ", "</think>", "tail"});
    EXPECT_TRUE(r.reasoning.empty()) << r.reasoning;
    EXPECT_NE(r.content.find("plain"), std::string::npos);
}

// The hold must not swallow a tool call: releasing it early is the caller's job (the
// splitter knows nothing about tool tags), so it needs a way to give up the buffer - without
// it, the fix for the leak above breaks streamed tool-call argument deltas.
TEST(StreamReasoningSplit, FlushScanReleasesTheHeldBufferAsContent) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, kAgentScan);
    for (const char* p : {"Sure", ", ", "<tool_", "call>"})
        s.feed(p, 1);
    EXPECT_EQ(s.phase(), ThinkPhase::SCAN);
    EXPECT_NE(s.held().find("<tool_call>"), std::string::npos) << s.held();

    auto r = s.flush_scan();
    EXPECT_EQ(r.content, "Sure, <tool_call>");
    EXPECT_TRUE(r.reasoning.empty());
    EXPECT_EQ(s.phase(), ThinkPhase::CONTENT);

    // Everything after the release streams through untouched.
    auto after = s.feed("{\"name\":", 1);
    EXPECT_EQ(after.content, "{\"name\":");
}

// Releasing when nothing is held, or outside SCAN, must be a no-op.
TEST(StreamReasoningSplit, FlushScanIsANoOpOutsideScan) {
    StreamReasoningSplitter s(ThinkPhase::CONTENT, -1, -1);
    auto r = s.flush_scan();
    EXPECT_TRUE(r.content.empty());
    EXPECT_TRUE(r.reasoning.empty());
    EXPECT_EQ(s.phase(), ThinkPhase::CONTENT);
}

// The plain-chat trade (thinking off, no tools): the first word proves the
// answer started, so it streams at once instead of after the 8-token hold.
TEST(StreamReasoningSplit, PlainTextReleasesTheScanOnTheFirstWord) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, 8);
    s.set_release_on_plain_text(true);
    auto r = s.feed("The", 1);
    EXPECT_EQ(s.phase(), ThinkPhase::CONTENT);
    EXPECT_EQ(r.content, "The");
    EXPECT_TRUE(r.reasoning.empty());
}

// Without the flag the hold stays what it was: nothing before token 8.
TEST(StreamReasoningSplit, DefaultScanStillHoldsPlainText) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, 8);
    auto r = s.feed("The", 1);
    EXPECT_EQ(s.phase(), ThinkPhase::SCAN);
    EXPECT_TRUE(r.content.empty());
}

// Text that can still grow into a marker is held: a newline, then a split
// opener, then reasoning, then the closer: all of it classified, none leaked.
TEST(StreamReasoningSplit, EarlyReleaseKeepsHoldingWhileAMarkerCanStillOpen) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, 8);
    s.set_release_on_plain_text(true);
    auto r = drive(s, {"\n", "<", "think", ">", "reason0 ", "reason1 ", "</think>", "the answer"});
    EXPECT_EQ(r.content, "the answer") << r.content;
    EXPECT_NE(r.reasoning.find("reason0"), std::string::npos) << r.reasoning;
    EXPECT_EQ(r.reasoning.find("the answer"), std::string::npos);
}

// The empty block a suppressed-thinking prompt provokes: whitespace, then only
// the closer. Still swallowed with the early release on.
TEST(StreamReasoningSplit, EarlyReleaseStillSwallowsABareCloser) {
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, /*think_end_id=*/42, 8);
    s.set_release_on_plain_text(true);
    auto r = drive(s, {"\n", "</think>", "\n\nthe answer"}, /*close_id=*/42);
    EXPECT_EQ(r.content, "the answer") << r.content;
    EXPECT_EQ(r.content.find("</think>"), std::string::npos);
}

// A tool request whose client set enable_thinking=false streams its first plain word, as without
// tools; tools that only suppressed the default keep the 256-token hold. Qwen4-35B-A3B tool-result
// turn: the whole reply arrived in one chunk at 197 ms (vLLM first byte 33 ms).
TEST(StreamReasoningSplit, ExplicitThinkingOffWithToolsStreamsFirstWord) {
    const auto off = imp::server::scan_hold(/*has_tools=*/true, /*explicit_thinking_off=*/true);
    StreamReasoningSplitter s(ThinkPhase::SCAN, -1, -1, off.limit);
    s.set_release_on_plain_text(off.release_on_plain_text);
    std::string early;
    for (const std::string p : {"The", " current", " weather"})
        early += s.feed(p, 1).content;
    EXPECT_EQ(early, "The current weather") << "held until the stream ended";

    const auto implicit = imp::server::scan_hold(/*has_tools=*/true, /*explicit_thinking_off=*/false);
    EXPECT_EQ(implicit.limit, 256);
    EXPECT_FALSE(implicit.release_on_plain_text);
    const auto plain = imp::server::scan_hold(/*has_tools=*/false, /*explicit_thinking_off=*/false);
    EXPECT_EQ(plain.limit, 8);
    EXPECT_TRUE(plain.release_on_plain_text);
}

TEST(StreamReasoningSplit, CouldOpenMarkerPrefixRule) {
    EXPECT_TRUE(StreamReasoningSplitter::could_open_marker(""));
    EXPECT_TRUE(StreamReasoningSplitter::could_open_marker("\n\n"));
    EXPECT_TRUE(StreamReasoningSplitter::could_open_marker("<"));
    EXPECT_TRUE(StreamReasoningSplitter::could_open_marker("\n<th"));
    EXPECT_TRUE(StreamReasoningSplitter::could_open_marker("</thi"));
    EXPECT_TRUE(StreamReasoningSplitter::could_open_marker("<think>"));
    EXPECT_FALSE(StreamReasoningSplitter::could_open_marker("The"));
    EXPECT_FALSE(StreamReasoningSplitter::could_open_marker("<b>"));
    EXPECT_FALSE(StreamReasoningSplitter::could_open_marker(" <thinking"));
}

namespace {

// StreamReasoningSplitter (reasoning_split.h) is the shared pure demux for both streaming
// handlers, checked against the non-streaming oracle extract_reasoning. Bug: a model
// re-deliberating after closing its first <think> leaked the second pass into content,
// because CONTENT-phase re-entry was a token-id compare that never fires for Qwen3.6's
// multi-BPE markers (request.h:78-84); fix adds a text-scan re-entry + overlap holdback.

// Drives the splitter starting in REASONING phase (mirrors an enable_thinking request whose
// <think> opener lives in the prompt); token id is -1 throughout, the realistic Qwen3.6 case
// where markers are decoded text, so only text-scan paths fire.
struct SplitDrive {
    std::string reasoning, content;
    void run(const std::vector<std::string>& pieces, ThinkPhase start = ThinkPhase::REASONING) {
        StreamReasoningSplitter s(start, /*think_start_id=*/-1, /*think_end_id=*/-1);
        for (const auto& p : pieces) {
            auto r = s.feed(p, /*token=*/-1);
            reasoning += r.reasoning;
            content += r.content;
        }
        auto r = s.finish();
        reasoning += r.reasoning;
        content += r.content;
    }
};

// Report scenario: a clean first think block, then the model re-deliberates inside a SECOND
// block before the real answer, delivered in one burst. Non-streaming keeps the deliberation
// in reasoning_content; the streaming splitter must too.
TEST(StreamReasoningSplit, SecondThinkPassDoesNotReachContent) {
    const std::string out =
        "<think>weather is 18C cloudy</think>"
        "<think>The user wants the forecast. I should formulate in German.</think>"
        "Morgen wird es 18 Grad.";

    auto [oracle_reasoning, oracle_content] = extract_reasoning(out);
    ASSERT_EQ(oracle_content, "Morgen wird es 18 Grad.");  // sanity: oracle is right

    SplitDrive d;
    d.run({out});

    EXPECT_EQ(d.content, oracle_content) << "streaming content leaked reasoning: " << d.content;
    EXPECT_EQ(d.content.find("The user wants"), std::string::npos)
        << "reasoning opener leaked into content: " << d.content;
}

// The same re-deliberation, but the second <think> opener is split across SSE
// piece boundaries ("<th" + "ink>…") — the multi-token reality for Qwen3.6. The
// overlap holdback must still catch it.
TEST(StreamReasoningSplit, ReentryAcrossPieceBoundaries) {
    SplitDrive d;
    d.run({"<think>real reasoning</think>", "<th", "ink>second pass</think>", "the answer"});

    EXPECT_EQ(d.content, "the answer") << "leaked: " << d.content;
    EXPECT_EQ(d.content.find("second pass"), std::string::npos)
        << "second reasoning pass leaked into content: " << d.content;
    EXPECT_NE(d.reasoning.find("second pass"), std::string::npos)
        << "second pass should be reasoning_content";
}

// A bare stray </think> (no opener) seen within the same burst is reclassified:
// the text before it was reasoning, not content.
TEST(StreamReasoningSplit, StrayCloseReclassifiedWithinBurst) {
    SplitDrive d;
    d.run({"<think>first</think>still thinking</think>done"});
    EXPECT_EQ(d.content, "done") << "leaked: " << d.content;
    EXPECT_EQ(d.content.find("still thinking"), std::string::npos);
}

// Guard: a single think block streams correctly (no over-eager reclassification)
// — proves the splitter is faithful for the common case.
TEST(StreamReasoningSplit, SingleBlockStreamsCleanly) {
    SplitDrive d;
    d.run({"<think>some reasoning</think>", "The answer is 4."});
    EXPECT_EQ(d.content, "The answer is 4.");
    EXPECT_EQ(d.reasoning, "some reasoning");
}

// Guard: content tokens streamed one piece at a time (post-think) must arrive
// intact despite the 7-byte overlap holdback (the last bytes flush at finish()).
TEST(StreamReasoningSplit, ContentTailNotLostByOverlap) {
    SplitDrive d;
    d.run({"<think>r</think>", "Paris", " is the", " capital."});
    EXPECT_EQ(d.content, "Paris is the capital.");
}

// Guard: an unclosed think block (budget exhausted mid-think) keeps everything
// in reasoning — nothing spills to content. Mirrors extract_reasoning's
// UnclosedThinkIsAllReasoning.
TEST(StreamReasoningSplit, UnclosedThinkIsAllReasoning) {
    SplitDrive d;
    d.run({"<think>The user wants X, I should"});
    EXPECT_EQ(d.content, "");
    EXPECT_EQ(d.reasoning, "The user wants X, I should");
}

// Guard: pass-through when reasoning extraction is off (start CONTENT) — the
// splitter must not hold back or mangle plain content.
TEST(StreamReasoningSplit, PassThroughInContentPhase) {
    SplitDrive d;
    d.run({"Hello ", "world."}, ThinkPhase::CONTENT);
    EXPECT_EQ(d.content, "Hello world.");
    EXPECT_EQ(d.reasoning, "");
}

}  // namespace
