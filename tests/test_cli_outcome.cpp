// imp-cli exit status and output rules that need no model (AUDIT_UNCOVERED C-2 .. C-9): a failed
// bench rep must not average into a phantom tok/s, a refused decode must not read as an answer,
// --stop must cut before the stop string, and bad flag combinations stop before the model load.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../tools/imp-cli/args.h"
#include "../tools/imp-cli/outcome.h"

using imp_cli::assistant_history;
using imp_cli::bench_average;
using imp_cli::decode_stopped_normally;
using imp_cli::run_chat_turn;
using imp_cli::StopFilter;

namespace {

// C-2: 2 of 3 reps at 100 ms each are 1280 tok/s for 128 tokens; dividing by 3 read 1920.
TEST(CliBenchAverage, DividesByTheRepsThatRan) {
    const auto a = bench_average(200.0, 2, 128);
    EXPECT_DOUBLE_EQ(a.avg_ms, 100.0);
    EXPECT_DOUBLE_EQ(a.tok_s, 1280.0);
}

TEST(CliBenchAverage, NoRepsOrNoTimeIsZeroNotNan) {
    const auto none = bench_average(0.0, 0, 128);
    EXPECT_EQ(none.avg_ms, 0.0);
    EXPECT_EQ(none.tok_s, 0.0);
    const auto zero_ms = bench_average(0.0, 3, 128);
    EXPECT_FALSE(std::isnan(zero_ms.tok_s));
    EXPECT_EQ(zero_ms.tok_s, 0.0);
}

// C-3: only INTERNAL with the request cleared is the end of the stream.
TEST(CliDecodeOutcome, OnlyInternalWithClearedRequestIsANormalEnd) {
    EXPECT_TRUE(decode_stopped_normally(IMP_ERROR_INTERNAL, true));
    EXPECT_FALSE(decode_stopped_normally(IMP_ERROR_INTERNAL, false));
    EXPECT_FALSE(decode_stopped_normally(IMP_ERROR_CAPACITY, true));
    EXPECT_FALSE(decode_stopped_normally(IMP_ERROR_CANCELLED, true));
    EXPECT_FALSE(decode_stopped_normally(IMP_ERROR_CUDA, true));
}

std::string feed_all(StopFilter& f, const std::vector<std::string>& pieces) {
    std::string out;
    for (const auto& p : pieces)
        out += f.feed(p);
    return out + f.flush();
}

// C-5: the stop string and everything after it are never printed, even split across pieces.
TEST(CliStopFilter, CutsBeforeAStopSplitAcrossPieces) {
    StopFilter f({"###"});
    const std::string out = feed_all(f, {"Hello #", "#", "# tail", " more"});
    EXPECT_EQ(out, "Hello ");
    EXPECT_EQ(f.text(), "Hello ");
    EXPECT_TRUE(f.stopped());
}

TEST(CliStopFilter, HoldsBackOnlyWhatCouldStartAStop) {
    StopFilter f({"END"});
    EXPECT_EQ(f.feed("abcdef"), "abcd");  // len("END") - 1 = 2 bytes held
    EXPECT_EQ(f.feed("g"), "e");
    EXPECT_EQ(f.flush(), "fg");
    EXPECT_FALSE(f.stopped());
    EXPECT_EQ(f.text(), "abcdefg");
}

TEST(CliStopFilter, EarliestOfSeveralStopsWins) {
    StopFilter f({"zz", "b"});
    EXPECT_EQ(feed_all(f, {"a", "bzz"}), "a");
}

TEST(CliStopFilter, NoStopsPrintsEverythingAtOnce) {
    StopFilter f({});
    EXPECT_EQ(f.feed("abc"), "abc");
    EXPECT_EQ(f.flush(), "");
}

TEST(CliStopFilter, NothingAfterTheStop) {
    StopFilter f({"x"});
    EXPECT_EQ(f.feed("x"), "");
    EXPECT_EQ(f.feed("more"), "");
    EXPECT_EQ(f.flush(), "");
}

// C-7: an interactive turn scripted as the engine's token stream; nullopt = the engine ended it.
struct ScriptedTurn {
    explicit ScriptedTurn(std::vector<int32_t> s) : stream(std::move(s)) {}
    std::vector<int32_t> stream;
    size_t pos = 0;
    std::vector<int32_t> shown;
    std::optional<int32_t> next() {
        if (pos == stream.size())
            return std::nullopt;
        return stream[pos++];
    }
    std::vector<int32_t> run(std::optional<int32_t> prefill, int max_steps = 64, int32_t stop_at = -1) {
        constexpr int32_t kEos = 2;
        const std::vector<int32_t> stops = {7};
        return run_chat_turn(
            prefill, max_steps, kEos, stops, [&] { return next(); },
            [&](int32_t t) {
                shown.push_back(t);
                return t != stop_at;
            });
    }
};

// Qwen3.6 empty thought: <|im_end|> (7) and eos (2) inside the turn are hidden, the answer after them
// is kept. Breaking on the first one kept {10, 11}.
TEST(CliChatTurn, StopTokenIsHiddenAndTheEngineEndsTheTurn) {
    ScriptedTurn s({11, 7, 12, 2, 13});
    EXPECT_EQ(s.run(10), (std::vector<int32_t>{10, 11, 12, 13}));
    EXPECT_EQ(s.shown, (std::vector<int32_t>{10, 11, 12, 13}));
    EXPECT_EQ(s.pos, 5u);
}

// An eos prefill token was printed and resent as literal text.
TEST(CliChatTurn, PrefillStopTokenIsHidden) {
    ScriptedTurn eos({14});
    EXPECT_EQ(eos.run(2), (std::vector<int32_t>{14}));
    ScriptedTurn im_end({});
    EXPECT_TRUE(im_end.run(7).empty());
    EXPECT_TRUE(im_end.shown.empty());
}

TEST(CliChatTurn, TextStopAndMaxStepsEndTheTurn) {
    ScriptedTurn text_stop({11, 12, 13});
    EXPECT_EQ(text_stop.run(10, 64, 12), (std::vector<int32_t>{10, 11, 12}));
    EXPECT_EQ(text_stop.pos, 2u);
    ScriptedTurn prefill_stop({11});
    EXPECT_EQ(prefill_stop.run(10, 64, 10), (std::vector<int32_t>{10}));
    EXPECT_EQ(prefill_stop.pos, 0u);
    ScriptedTurn capped({11, 12, 13});
    EXPECT_EQ(capped.run(std::nullopt, 2), (std::vector<int32_t>{11, 12}));
}

// The resent turn carries the answer as content; the reasoning rides in reasoning_content, where
// the built-in families drop it (the imp-server split, imp::extract_reasoning).
TEST(CliChatTurn, HistoryKeepsReasoningOutOfContent) {
    const auto closed = assistant_history("<think>\nplan the sum\n</think>\n\n4");
    EXPECT_EQ(closed.role, "assistant");
    EXPECT_EQ(closed.content, "4");
    EXPECT_EQ(closed.reasoning_content, "plan the sum");
    // Template opened <think> in the prompt (Qwen3.8 default): only the close is generated.
    const auto open_prompt = assistant_history("plan\n</think>\n\nanswer");
    EXPECT_EQ(open_prompt.content, "answer");
    EXPECT_EQ(open_prompt.reasoning_content, "plan");
    const auto plain = assistant_history("hello");
    EXPECT_EQ(plain.content, "hello");
    EXPECT_TRUE(plain.reasoning_content.empty());
}

CliArgs prompt_run() {
    CliArgs a;
    a.model_path = "m";
    a.prompt = "hi";
    return a;
}

// C-3: a one-shot run without a prompt is refused before the model load.
TEST(CliCheckArgs, OneShotWithoutPromptIsRefused) {
    CliArgs a = prompt_run();
    EXPECT_TRUE(check_args(a).empty());
    a.prompt.clear();
    EXPECT_NE(check_args(a).find("No prompt"), std::string::npos);
    a.interactive = true;
    EXPECT_TRUE(check_args(a).empty());
}

// C-8: --bench-pp 0 threw std::length_error, --bench-reps 0 printed nan.
TEST(CliCheckArgs, BenchShapeMustBePositive) {
    CliArgs a = prompt_run();
    a.bench = true;
    a.bench_pp = 0;
    EXPECT_FALSE(check_args(a).empty());
    a.bench_pp = 512;
    a.bench_reps = 0;
    EXPECT_FALSE(check_args(a).empty());
    a.bench_reps = 3;
    EXPECT_TRUE(check_args(a).empty());
}

// C-9: a misspelt template silently ran the prompt raw.
TEST(CliCheckArgs, UnknownChatTemplateIsRefused) {
    CliArgs a = prompt_run();
    for (const char* ok : {"auto", "none", "chatml", "llama3", "harmony"}) {
        a.chat_template = ok;
        EXPECT_TRUE(check_args(a).empty()) << ok;
    }
    a.chat_template = "chatm1";
    EXPECT_NE(check_args(a).find("chatm1"), std::string::npos);
}

// C-6: the decode route never wrote the calibration file its JSON named.
TEST(CliCheckArgs, CalibrateWithPerplexityDecodeIsRefused) {
    CliArgs a = prompt_run();
    a.perplexity_file = "corpus.txt";
    a.calibrate_out = "calib.bin";
    EXPECT_TRUE(check_args(a).empty());
    a.perplexity_decode = 64;
    EXPECT_FALSE(check_args(a).empty());
}

// C-4: 16 --stop strings, as imp-server, not 4.
TEST(CliParseArgs, KeepsSixteenStopStrings) {
    std::vector<std::string> storage = {"imp-cli", "--model", "m"};
    for (int i = 0; i < 17; ++i) {
        storage.emplace_back("--stop");
        storage.push_back("s" + std::to_string(i));
    }
    std::vector<char*> argv;
    for (auto& s : storage)
        argv.push_back(s.data());
    const CliArgs a = parse_args(static_cast<int>(argv.size()), argv.data());
    ASSERT_EQ(a.stop_sequences.size(), kMaxStopSequences);
    EXPECT_EQ(a.stop_sequences.back(), "s15");
}

}  // namespace
