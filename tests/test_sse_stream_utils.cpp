// SSE envelopes, reasoning/think split, Gemma-4 channel split (#557 item 2): previously only
// exercised indirectly via degen_suite against a live server, where the NUL-leak (#510) and
// think-leak classes lived. Pins pure text-level contracts on CPU: sse_chunk byte-compatible
// with SSEChunkWriter's hot-path envelope, json_escape_into, no NUL byte ever reaches a delta,
// extract_reasoning, strip_think_block/strip_channel_headers/ChannelSplitter.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "channel_split.h"    // tools/imp-server/channel_split.h
#include "utils.h"            // tools/imp-server/utils.h
#include <httplib.h>          // httplib::DataSink (bind_sink)
#include "client_error_log.h"  // tools/imp-server/client_error_log.h
#include "logit_bias.h"       // tools/imp-server/logit_bias.h
#include "completion_prompt.h"  // tools/imp-server/completion_prompt.h
#include "request_field_types.h"  // tools/imp-server/request_field_types.h
#include "stream_pipeline.h"      // imp::stream (Utf8Stitch, holdback)

namespace {

// Collect everything written to the sink. DataSink is neither copyable nor
// movable — configure the caller's instance in place.
void bind_sink(httplib::DataSink& sink, std::string& out) {
    sink.write = [&out](const char* d, size_t n) {
        out.append(d, n);
        return true;
    };
    sink.done = [] {};
    sink.is_writable = [] { return true; };
}

// Parse one `data: {...}\n\n` SSE frame into json.
json parse_sse(const std::string& frame) {
    EXPECT_TRUE(frame.rfind("data: ", 0) == 0) << frame;
    EXPECT_TRUE(frame.size() >= 8 && frame.substr(frame.size() - 2) == "\n\n") << frame;
    return json::parse(frame.substr(6, frame.size() - 8));
}

// ---------------------------------------------------------------------------
// SSE chunk shape
// ---------------------------------------------------------------------------

TEST(SseChunk, ChatChunkIsValidJsonWithEnvelope) {
    json delta = {{"content", "Hello"}};
    std::string s = sse_chunk("chatcmpl-1", 1234, "test-model", delta, nullptr);
    json j = parse_sse(s);
    EXPECT_EQ(j["object"], "chat.completion.chunk");
    EXPECT_EQ(j["id"], "chatcmpl-1");
    EXPECT_EQ(j["created"], 1234);
    EXPECT_EQ(j["model"], "test-model");
    ASSERT_EQ(j["choices"].size(), 1u);
    EXPECT_EQ(j["choices"][0]["index"], 0);
    EXPECT_EQ(j["choices"][0]["delta"]["content"], "Hello");
    EXPECT_TRUE(j["choices"][0]["finish_reason"].is_null());
}

TEST(SseChunk, FinishReasonAndLogprobs) {
    json delta = json::object();
    json lp = {{"content", json::array()}};
    std::string s = sse_chunk("id", 1, "m", delta, "stop", lp);
    json j = parse_sse(s);
    EXPECT_EQ(j["choices"][0]["finish_reason"], "stop");
    EXPECT_TRUE(j["choices"][0].contains("logprobs"));
}

TEST(SseChunk, CompletionChunkShape) {
    std::string s = sse_completion_chunk("cmpl-9", 7, "m", "txt", nullptr);
    json j = parse_sse(s);
    EXPECT_EQ(j["object"], "text_completion");
    EXPECT_EQ(j["choices"][0]["text"], "txt");
    EXPECT_TRUE(j["choices"][0]["finish_reason"].is_null());
}

// ---------------------------------------------------------------------------
// SSEChunkWriter — must stay byte-compatible with the json-built sse_chunk
// ---------------------------------------------------------------------------

TEST(SseWriter, ContentFrameMatchesJsonBuiltChunk) {
    SSEChunkWriter w("chatcmpl-42", 1700000000, "imp-model");
    std::string got;
    httplib::DataSink sink;
    bind_sink(sink, got);
    ASSERT_TRUE(w.write_content(std::string("Hello \"world\"\n"), sink));

    json expect_delta = {{"content", "Hello \"world\"\n"}};
    json want = parse_sse(sse_chunk("chatcmpl-42", 1700000000, "imp-model", expect_delta, nullptr));
    json got_j = parse_sse(got);
    EXPECT_EQ(got_j, want);
}

TEST(SseWriter, ReasoningFrameUsesReasoningContentKey) {
    SSEChunkWriter w("id", 1, "m");
    std::string got;
    httplib::DataSink sink;
    bind_sink(sink, got);
    ASSERT_TRUE(w.write_reasoning(std::string("step 1"), sink));
    json j = parse_sse(got);
    EXPECT_EQ(j["choices"][0]["delta"]["reasoning_content"], "step 1");
    EXPECT_FALSE(j["choices"][0]["delta"].contains("content"));
}

TEST(SseWriter, EscapesIdAndModel) {
    SSEChunkWriter w("we\"ird", 1, "mo\\del");
    std::string got;
    httplib::DataSink sink;
    bind_sink(sink, got);
    ASSERT_TRUE(w.write_content(std::string("x"), sink));
    json j = parse_sse(got);  // would throw on broken escaping
    EXPECT_EQ(j["id"], "we\"ird");
    EXPECT_EQ(j["model"], "mo\\del");
}

TEST(SseWriter, NoNulByteEverReachesTheFrame) {
    // #510 regression class: a NUL leaked into every delta via an off-by-one
    // flush past pending_text's end. The writer path must never emit one even
    // when the input piece itself contains an embedded NUL.
    SSEChunkWriter w("id", 1, "m");
    std::string got;
    httplib::DataSink sink;
    bind_sink(sink, got);
    std::string piece("a\0b", 3);
    ASSERT_TRUE(w.write_content(piece, sink));
    EXPECT_EQ(got.find('\0'), std::string::npos) << "raw NUL byte in SSE frame";
    json j = parse_sse(got);  // \0 escape is fine — the frame stays valid JSON
    EXPECT_EQ(j["choices"][0]["delta"]["content"].get<std::string>(), piece);
}

TEST(JsonEscape, ControlCharsQuotesAndUtf8) {
    std::string out;
    std::string in = "q\"b\\s\nn\tt\rr\x01z – ü";  // quote, backslash, \n, \t, \r, 0x01, UTF-8
    json_escape_into(out, in.data(), in.size());
    // Wrap as a JSON string and parse back — the round trip is the contract.
    json j = json::parse("\"" + out + "\"");
    EXPECT_EQ(j.get<std::string>(), in);
}

// A sampled byte token can leave a lead byte before ASCII; the delta must still be JSON: one Anthropic
// text_delta carried raw bytes and familiar dropped the stream (2026-12-08). U+FFFD like dump_safe.
TEST(JsonEscape, IllFormedUtf8BecomesReplacementChar) {
    const std::string fffd = "\xEF\xBF\xBD";
    const auto esc = [](const std::string& in) {
        std::string out;
        json_escape_into(out, in.data(), in.size());
        return json::parse("\"" + out + "\"").get<std::string>();  // throws on invalid UTF-8
    };
    EXPECT_EQ(esc("a\xE4"
                  "b"),
              "a" + fffd + "b")
        << "lead byte before ASCII";
    EXPECT_EQ(esc("\xE4\xB8"), fffd + fffd) << "cut-short 3-byte sequence";
    EXPECT_EQ(esc("x\x80y"), "x" + fffd + "y") << "lone continuation byte";
    EXPECT_EQ(esc("\xC0\xAF"), fffd + fffd) << "overlong";
    EXPECT_EQ(esc("\xED\xA0\x80"), fffd + fffd + fffd) << "surrogate";
    EXPECT_EQ(esc("\xF4\x90\x80\x80"), fffd + fffd + fffd + fffd) << "above U+10FFFF";
    EXPECT_EQ(esc("\xE4\xB8\xAD \xF0\x9F\x98\x80 \xC3\xBC"), "\xE4\xB8\xAD \xF0\x9F\x98\x80 \xC3\xBC")
        << "well-formed 3-, 4- and 2-byte characters pass unchanged";
}

// ---------------------------------------------------------------------------
// Reasoning split (<think>)
// ---------------------------------------------------------------------------

TEST(ExtractReasoning, ClosedThinkBlockSplits) {
    auto [reasoning, content] = extract_reasoning("<think>\nstep A\nstep B\n</think>\n\nParis.");
    EXPECT_EQ(reasoning, "step A\nstep B");
    EXPECT_EQ(content, "Paris.");
}

TEST(ExtractReasoning, UnclosedThinkIsAllReasoning) {
    // Truncated think (max_tokens hit): NOTHING may spill into content —
    // the production bug class where the non-stream path dumped the whole
    // buffer into content.
    auto [reasoning, content] = extract_reasoning("<think>\nThe user wants X, I should");
    EXPECT_EQ(reasoning, "The user wants X, I should");
    EXPECT_EQ(content, "");
}

TEST(ExtractReasoning, NoThinkTagsIsAllContent) {
    auto [reasoning, content] = extract_reasoning("Just a plain answer.");
    EXPECT_EQ(reasoning, "");
    EXPECT_EQ(content, "Just a plain answer.");
}

TEST(ExtractReasoning, MissingOpenTagTreatsPrefixAsReasoning) {
    // Template-injected <think> means the model's output may START inside the
    // block: only </think> appears in the generated text.
    auto [reasoning, content] = extract_reasoning("hmm, 2+2=4\n</think>\n4");
    EXPECT_EQ(reasoning, "hmm, 2+2=4");
    EXPECT_EQ(content, "4");
}

TEST(ExtractReasoning, LastCloseTagWins) {
    auto [reasoning, content] =
        extract_reasoning("<think>a</think>mid<think>b</think>final answer");
    EXPECT_EQ(content, "final answer");
    // Everything before the LAST </think> is reasoning; the markers inside it
    // are structure, not prose, and never reach reasoning_content (the
    // streaming splitter drops them the same way).
    EXPECT_EQ(reasoning, "amidb");
}

TEST(ExtractReasoning, ForcedCloseThenModelCloseAgainLeavesNoMarker) {
    // Think budget forced </think> mid-sentence, the model closed once more on
    // its own ("\n</think>\n9", Qwen3.5-4B at max_tokens 48, 2026-09-11): the
    // last-close split put the forced marker into reasoning_content as text.
    auto [reasoning, content] = extract_reasoning("Input: A riddle/problem statement</think>\n</think>\n9");
    EXPECT_EQ(reasoning, "Input: A riddle/problem statement");
    EXPECT_EQ(content, "9");
}

// ---------------------------------------------------------------------------
// Gemma-4 channel split
// ---------------------------------------------------------------------------

// Gemma-4 channels, fed per token as both server paths do. 100 = <|channel>, 101 = <channel|>, 102 =
// <|tool_call>.
struct ChannelRun {
    std::string content, reasoning;
    int reasoning_tokens = 0;
    bool in_reasoning = false;
};
static ChannelRun run_channels(const std::vector<std::string>& pieces, bool split = true) {
    imp::server::ChannelSplitter ch(100, 101, 102, split);
    ChannelRun out;
    for (const auto& p : pieces) {
        const int32_t id = p == "<|channel>" ? 100 : p == "<channel|>" ? 101 : p == "<|tool_call>" ? 102 : 7;
        auto r = ch.feed(p, id);
        out.content += r.content;
        out.reasoning += r.reasoning;
    }
    out.reasoning_tokens = ch.reasoning_tokens();
    out.in_reasoning = ch.in_reasoning();
    return out;
}

TEST(ChannelSplit, ThoughtIsReasoningAndTheCloserOpensTheAnswer) {
    const auto r = run_channels(
        {"<|channel>", "thought", "\n", "let me", " think", "<channel|>", "\n", "Paris."});
    EXPECT_EQ(r.reasoning, "let me think");
    EXPECT_EQ(r.content, "Paris.");
    EXPECT_EQ(r.reasoning_tokens, 2);
    EXPECT_FALSE(r.in_reasoning);
}

TEST(ChannelSplit, FinalChannelIsContentAndAnalysisIsReasoning) {
    const auto r = run_channels({"<|channel>", "analysis\n", "deep dive", "<|channel>", "final", "\n", "ok"});
    EXPECT_EQ(r.reasoning, "deep dive");
    EXPECT_EQ(r.content, "ok");
}

// Q5_K_M closes the header without a newline: the old stream filter skipped on to the next newline.
TEST(ChannelSplit, HeaderWithoutNewlineKeepsTheAnswer) {
    const auto r = run_channels({"<|channel>", "thought", "<channel|>", "391", " is it\n", "bye"});
    EXPECT_EQ(r.reasoning, "");
    EXPECT_EQ(r.content, "391 is it\nbye");
}

TEST(ChannelSplit, PlainTextPassesUnchanged) {
    EXPECT_EQ(run_channels({" hello", " there\n"}).content, " hello there\n");
}

TEST(ChannelSplit, UnknownChannelIsDropped) {
    const auto r = run_channels(
        {"<|channel>", "commentary", "\n", "meta", "<|channel>", "final", "\n", "answer"});
    EXPECT_EQ(r.content, "answer");
    EXPECT_EQ(r.reasoning, "");
}

TEST(ChannelSplit, ACutThoughtStaysOpen) {
    const auto r = run_channels({"<|channel>", "thought", "\n", "hmm"});
    EXPECT_TRUE(r.in_reasoning);
    EXPECT_EQ(r.content, "");
}

TEST(ChannelSplit, AToolCallEndsAnUnclosedThought) {
    const auto r = run_channels({"<|channel>", "thought", "\n", "call it", "<|tool_call>", "call:f{}"});
    EXPECT_EQ(r.reasoning, "call it");
    EXPECT_EQ(r.content, "<|tool_call>call:f{}");
}

TEST(ChannelSplit, ReasoningFormatNoneKeepsEveryBody) {
    const auto r = run_channels({"<|channel>", "thought", "\n", "a ", "<channel|>", "b"}, /*split=*/false);
    EXPECT_EQ(r.content, "a b");
    EXPECT_EQ(r.reasoning, "");
}

TEST(StripChannelHeaders, HeadersGoneBodyStays) {
    std::string t = "<|channel>thought\nsome thought\n<|channel>final\nThe answer";
    strip_channel_headers(t);
    EXPECT_EQ(t.find("<|channel>"), std::string::npos);
    EXPECT_NE(t.find("The answer"), std::string::npos);
}

// gpt-oss Harmony output: <|channel|>NAME<|message|>BODY<|end|> blocks.
TEST(HarmonySplit, AnalysisToReasoningFinalToContent) {
    auto seg = split_harmony_channels(
        "<|channel|>analysis<|message|>Let me think. The answer is Paris.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Paris");
    EXPECT_NE(seg.reasoning.find("Let me think"), std::string::npos);
    EXPECT_EQ(seg.content, "Paris");
    // No control markup or role names leak into either field.
    EXPECT_EQ(seg.reasoning.find("<|"), std::string::npos);
    EXPECT_EQ(seg.content.find("<|"), std::string::npos);
    EXPECT_EQ(seg.content.find("assistant"), std::string::npos);
}

TEST(HarmonySplit, FinalEndsAtReturnMarker) {
    auto seg = split_harmony_channels("<|channel|>final<|message|>The answer.<|return|>");
    EXPECT_EQ(seg.content, "The answer.");
    EXPECT_TRUE(seg.reasoning.empty());
}

// A constrained request's prompt ends on the final opener, so the output carries no channel
// header; starts_in_final opens the final channel (without it content was empty).
TEST(HarmonySplit, OutputWithoutHeaderNeedsThePromptOpener) {
    EXPECT_TRUE(split_harmony_channels("{\"a\": 1}<|return|>").content.empty());
    auto seg = split_harmony_channels("{\"a\": 1}<|return|>", /*starts_in_final=*/true);
    EXPECT_EQ(seg.content, "{\"a\": 1}");
    EXPECT_TRUE(seg.reasoning.empty());
}

TEST(HarmonySplit, CommentaryCountsAsReasoning) {
    auto seg = split_harmony_channels(
        "<|channel|>commentary<|message|>meta<|end|><|channel|>final<|message|>ans");
    EXPECT_NE(seg.reasoning.find("meta"), std::string::npos);
    EXPECT_EQ(seg.content, "ans");
}

// OpenAI compliance helpers (utils.cpp): max_completion_tokens precedence and the 16-entry
// stop-sequence cap used by parse_chat_request_params.

// A wrong-typed scalar threw json::type_error and the client read "[json.exception.type_error.302]
// type must be number, but is string" without the field; the message now names it.
TEST(WrongFieldTypeMessage, NamesTheFirstWrongTypedField) {
    EXPECT_EQ(wrong_field_type_message(R"({"model":"m","temperature":"hot"})"),
              "\"temperature\" must be a number, got string");
    EXPECT_EQ(wrong_field_type_message(R"({"model":5})"), "\"model\" must be a string, got number");
    EXPECT_EQ(wrong_field_type_message(R"({"echo":"yes"})"), "\"echo\" must be a boolean, got string");
    EXPECT_EQ(wrong_field_type_message(R"({"top_p":[1]})"), "\"top_p\" must be a number, got array");
    EXPECT_EQ(wrong_field_type_message(R"({"messages":[{"role":"user","content":"a"},{"role":"user","content":5}]})"),
              "\"messages[1].content\" must be a string or an array of content parts, got number");
}

TEST(WrongFieldTypeMessage, ValidBodiesAndNullsAreNotReported) {
    EXPECT_EQ(wrong_field_type_message(R"({"model":"m","temperature":0.7,"max_tokens":10,"stream":true})"), "");
    EXPECT_EQ(wrong_field_type_message(R"({"model":"m","temperature":null})"), "") << "null means absent";
    EXPECT_EQ(wrong_field_type_message("not json"), "");
    EXPECT_EQ(wrong_field_type_message("[1,2]"), "");
    EXPECT_EQ(wrong_field_type_message(R"({"logprobs":true,"stream_options":{"include_usage":false}})"), "");
    EXPECT_EQ(wrong_field_type_message(R"({"logprobs":5})"), "") << "completions logprobs is an int";
}

TEST(WrongFieldTypeMessage, NestedShapes) {
    EXPECT_EQ(wrong_field_type_message(R"({"logprobs":"yes"})"),
              "\"logprobs\" must be a boolean or a number, got string");
    EXPECT_EQ(wrong_field_type_message(R"({"stream_options":{"include_usage":"yes"}})"),
              "\"stream_options.include_usage\" must be a boolean, got string");
    EXPECT_EQ(wrong_field_type_message(R"({"messages":[{"role":"user","content":"a"},1]})"),
              "\"messages[1]\" must be an object, got number");
    EXPECT_EQ(wrong_field_type_message(R"({"tools":[{"type":"function"},"x"]})"),
              "\"tools[1]\" must be an object, got string");
}

TEST(OutOfRangeMessage, RejectsValuesThePenaltyKernelMisreads) {
    EXPECT_EQ(out_of_range_message({{"repetition_penalty", 0}}),
              "\"repetition_penalty\" must be greater than 0 and at most 10000");
    EXPECT_EQ(out_of_range_message({{"repetition_penalty", -1.5}}),
              "\"repetition_penalty\" must be greater than 0 and at most 10000");
    EXPECT_EQ(out_of_range_message({{"min_p", 5}}), "\"min_p\" must be between 0 and 1");
    EXPECT_EQ(out_of_range_message({{"min_p", -0.1}}), "\"min_p\" must be between 0 and 1");
    EXPECT_EQ(out_of_range_message({{"typical_p", 0}}), "\"typical_p\" must be greater than 0 and at most 1");
    EXPECT_EQ(out_of_range_message({{"presence_penalty", 2.5}}), "\"presence_penalty\" must be between -2 and 2");
    EXPECT_EQ(out_of_range_message({{"frequency_penalty", -100}}), "\"frequency_penalty\" must be between -2 and 2");
}

TEST(DropNullFields, TopLevelNullsGoNestedNullsStay) {
    json body = {{"seed", nullptr}, {"temperature", 0.5}, {"stop", nullptr},
                 {"messages", json::array({{{"role", "assistant"}, {"content", nullptr}}})}};
    drop_null_fields(body);
    EXPECT_FALSE(body.contains("seed"));
    EXPECT_FALSE(body.contains("stop"));
    EXPECT_EQ(body["temperature"], 0.5);
    EXPECT_TRUE(body["messages"][0]["content"].is_null()) << "nested null is content: null, not absence";
    EXPECT_EQ(body.value("seed", -1), -1) << "value() no longer throws on the dropped field";
    json arr = json::array({nullptr});
    drop_null_fields(arr);
    EXPECT_EQ(arr.size(), 1u);
}

TEST(OutOfRangeMessage, AcceptsBoundsAndDefaults) {
    EXPECT_EQ(out_of_range_message({{"repetition_penalty", 1.05}, {"min_p", 0}, {"typical_p", 1},
                                    {"presence_penalty", -2}, {"frequency_penalty", 2}}),
              "");
    EXPECT_EQ(out_of_range_message({{"min_p", 1}, {"repetition_penalty", 100}}), "");
    EXPECT_EQ(out_of_range_message({{"min_p", "x"}}), "") << "types are the type check's job";
    EXPECT_EQ(out_of_range_message(json::object()), "");
}

// /v1/completions prompt shapes. A list was a raw 400 "[json.exception.type_error.302] type must be
// string, but is array"; lm-eval local-completions sends token ids.
TEST(ParseCompletionPrompt, AcceptsStringIdsAndOneElementLists) {
    for (const json& p : {json("hi"), json::array({"hi"})}) {
        std::string text;
        std::vector<int32_t> ids;
        EXPECT_EQ(parse_completion_prompt({{"prompt", p}}, text, ids), "") << p.dump();
        EXPECT_EQ(text, "hi");
        EXPECT_TRUE(ids.empty());
    }
    for (const json& p : {json::array({1, 2, 3}), json::array({json::array({1, 2, 3})})}) {
        std::string text;
        std::vector<int32_t> ids;
        EXPECT_EQ(parse_completion_prompt({{"prompt", p}}, text, ids), "") << p.dump();
        EXPECT_EQ(ids, (std::vector<int32_t>{1, 2, 3}));
        EXPECT_TRUE(text.empty());
    }
}

TEST(ParseCompletionPrompt, RefusesBatchesAndMalformedShapesByName) {
    std::string text;
    std::vector<int32_t> ids;
    EXPECT_NE(parse_completion_prompt({{"prompt", json::array({"a", "b"})}}, text, ids).find("batch"), std::string::npos);
    EXPECT_NE(parse_completion_prompt({{"prompt", json::array({json::array({1}), json::array({2})})}}, text, ids).find("batch"),
              std::string::npos);
    for (const json& body : {json::object(), json{{"prompt", ""}}, json{{"prompt", 5}}, json{{"prompt", json::array()}},
                             json{{"prompt", json::array({1, -2})}}, json{{"prompt", json::array({1, "x"})}}}) {
        const std::string err = parse_completion_prompt(body, text, ids);
        EXPECT_NE(err.find("\"prompt\" is required"), std::string::npos) << body.dump() << " -> " << err;
    }
    EXPECT_TRUE(text.empty() && ids.empty());
}

TEST(ParseMaxTokensField, DefaultWhenAbsent) {
    EXPECT_EQ(parse_max_tokens_field(json::object(), 8192), 8192);
}

TEST(ParseMaxTokensField, MaxTokensHonored) {
    json body = {{"max_tokens", 100}};
    EXPECT_EQ(parse_max_tokens_field(body, 8192), 100);
}

TEST(ParseMaxTokensField, MaxCompletionTokensHonored) {
    // Current OpenAI SDKs send only max_completion_tokens.
    json body = {{"max_completion_tokens", 55}};
    EXPECT_EQ(parse_max_tokens_field(body, 8192), 55);
}

TEST(ParseMaxTokensField, MaxCompletionTokensTakesPrecedence) {
    json body = {{"max_tokens", 100}, {"max_completion_tokens", 55}};
    EXPECT_EQ(parse_max_tokens_field(body, 8192), 55);
}

TEST(ParseMaxTokensField, NullAndNonNumberIgnored) {
    json body = {{"max_tokens", nullptr}, {"max_completion_tokens", "nope"}};
    EXPECT_EQ(parse_max_tokens_field(body, 8192), 8192);
}

TEST(ParseStopField, AbsentAndNull) {
    std::vector<std::string> out;
    EXPECT_FALSE(parse_stop_field(json::object(), 16, out));
    EXPECT_TRUE(out.empty());
    json body = {{"stop", nullptr}};
    EXPECT_FALSE(parse_stop_field(body, 16, out));
    EXPECT_TRUE(out.empty());
}

TEST(ParseLogitBias, AbsentAndNullAreEmpty) {
    std::vector<std::pair<int32_t, float>> out;
    EXPECT_EQ(parse_logit_bias(json::object(), 1024, out), "");
    EXPECT_EQ(parse_logit_bias(json{{"logit_bias", nullptr}}, 1024, out), "");
    EXPECT_TRUE(out.empty());
}

TEST(ParseLogitBias, ValidEntriesAllKept) {
    std::vector<std::pair<int32_t, float>> out;
    json body = {{"logit_bias", {{"15", -100}, {"0", 100}, {"01", 2.5}}}};
    ASSERT_EQ(parse_logit_bias(body, 1024, out), "");
    ASSERT_EQ(out.size(), 3u);
    float sum = 0.0f;
    for (const auto& [id, b] : out)
        sum += (id == 15 ? b : 0.0f);
    EXPECT_EQ(sum, -100.0f);
}

TEST(ParseLogitBias, EveryMalformedEntryIsAnErrorNotADrop) {
    // Each of these was skipped (or, "12abc", truncated to 12) with a 200.
    const json bad[] = {
        json::array({1, 2}), json("x"),          json{{"abc", 1}},         json{{"12abc", 1}},
        json{{"-5", 1}},     json{{"", 1}},      json{{"99999999999", 1}}, json{{"7", "1"}},
        json{{"7", true}},   json{{"7", 100.5}}, json{{"7", -101}},
    };
    for (const auto& lb : bad) {
        std::vector<std::pair<int32_t, float>> out;
        EXPECT_NE(parse_logit_bias(json{{"logit_bias", lb}}, 1024, out), "") << lb.dump();
    }
}

TEST(ParseLogitBias, CapRefusesInsteadOfTruncating) {
    json lb = json::object();
    for (int i = 0; i < 5; ++i)
        lb[std::to_string(i)] = 1;
    std::vector<std::pair<int32_t, float>> out;
    EXPECT_NE(parse_logit_bias(json{{"logit_bias", lb}}, 4, out).find("above the server limit of 4"),
              std::string::npos);
    out.clear();
    EXPECT_EQ(parse_logit_bias(json{{"logit_bias", lb}}, 0, out), "");  // 0 = no cap
    EXPECT_EQ(out.size(), 5u);
}

TEST(LogitBiasVocabError, IdAtOrAboveVocabIsNamed) {
    const std::vector<std::pair<int32_t, float>> ok = {{0, 1.0f}, {151935, -1.0f}};
    EXPECT_EQ(logit_bias_vocab_error(ok, 151936), "");
    const std::vector<std::pair<int32_t, float>> bad = {{3, 1.0f}, {151936, 1.0f}};
    EXPECT_NE(logit_bias_vocab_error(bad, 151936).find("151936"), std::string::npos);
}

TEST(ParseStopField, SingleString) {
    std::vector<std::string> out;
    json body = {{"stop", "END"}};
    EXPECT_FALSE(parse_stop_field(body, 16, out));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], "END");
}

TEST(ParseStopField, ArrayUpTo16Kept) {
    // 16 sequences (Anthropic clients routinely send >4) all survive.
    json arr = json::array();
    for (int i = 0; i < 16; ++i)
        arr.push_back("s" + std::to_string(i));
    json body = {{"stop", arr}};
    std::vector<std::string> out;
    EXPECT_FALSE(parse_stop_field(body, 16, out));
    ASSERT_EQ(out.size(), 16u);
    EXPECT_EQ(out[15], "s15");
}

TEST(ParseStopField, TruncatesBeyondCapAndReportsIt) {
    json arr = json::array();
    for (int i = 0; i < 20; ++i)
        arr.push_back("s" + std::to_string(i));
    json body = {{"stop", arr}};
    std::vector<std::string> out;
    EXPECT_TRUE(parse_stop_field(body, 16, out));
    ASSERT_EQ(out.size(), 16u);
    EXPECT_EQ(out[0], "s0");
    EXPECT_EQ(out[15], "s15");
}

TEST(ParseStopField, NonStringEntriesSkipped) {
    json body = {{"stop", json::array({"a", 5, nullptr, "b"})}};
    std::vector<std::string> out;
    EXPECT_FALSE(parse_stop_field(body, 16, out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], "a");
    EXPECT_EQ(out[1], "b");
}

// A BPE vocabulary can cut "grosser" into a piece ending 0xC3 and one starting 0xB6; each
// delta serialized alone turns the halves into U+FFFD without stitching, corrupting the
// client's text while the non-streaming path is correct.

TEST(Utf8Stitch, RejoinsCharacterSplitAcrossTwoPieces) {
    Utf8Stitch st;
    EXPECT_EQ(st.feed("gr\xC3"), "gr");        // lead byte held back
    EXPECT_EQ(st.feed("\xB6\xC3\x9F"), "ö\xC3\x9F");
}

TEST(Utf8Stitch, PassesCompleteInputThrough) {
    Utf8Stitch st;
    EXPECT_EQ(st.feed("Straße"), "Straße");
    EXPECT_EQ(st.feed(""), "");
    EXPECT_EQ(st.feed("weiß"), "weiß");
}

TEST(Utf8Stitch, ReassemblesFourByteCharacterOneByteAtATime) {
    Utf8Stitch st;  // U+1F600, the worst case: 4 bytes over 4 tokens
    EXPECT_EQ(st.feed("\xF0"), "");
    EXPECT_EQ(st.feed("\x9F"), "");
    EXPECT_EQ(st.feed("\x98"), "");
    EXPECT_EQ(st.feed("\x80"), "😀");
}

TEST(Utf8Stitch, InvalidLeadFollowedByContinuationsIsNotHeldBackForever) {
    // feed()'s <=3 bound exists because utf8_complete_len parks arbitrarily far back on an
    // invalid lead byte followed by continuation bytes; without the bound those bytes are carried
    // forever and the stream stalls. DoesNotStallOrLoseBytesOnInvalidInput can't reach this case
    // (its input has no continuation byte, so the walk-back stops at 1 and the bound never binds).
    Utf8Stitch st;
    const std::string in1 = "\xFF\x80\x80\x80";  // invalid lead + 3 continuations
    const std::string in2 = "ok";
    const std::string first = st.feed(in1);
    EXPECT_FALSE(first.empty())
        << "a 4-byte tail that can never complete must be passed through, not parked";
    const std::string out = first + st.feed(in2);
    EXPECT_EQ(out.size(), in1.size() + in2.size()) << "bytes were dropped or stalled";
    EXPECT_EQ(out.substr(out.size() - 2), "ok");
}

TEST(Utf8Stitch, DoesNotStallOrLoseBytesOnInvalidInput) {
    // Bytes that can never complete a character must keep moving: a stitch that
    // waits for a completion that never comes would hang the stream. Nothing is
    // dropped either — dump_safe deals with what is genuinely ill-formed.
    Utf8Stitch st;
    const std::string in1 = "\xFF\xFE\xFD\xFC\xFB", in2 = "ok";
    // Sequenced deliberately: feed() is stateful and the evaluation order of
    // `f(a) + f(b)` is unspecified.
    const std::string first = st.feed(in1);
    const std::string out = first + st.feed(in2);
    EXPECT_EQ(out.size(), in1.size() + in2.size());
    EXPECT_EQ(out.substr(out.size() - 2), "ok");
}

TEST(HoldbackDecision, FlushCutLandsOnCharacterBoundary) {
    // The flushed prefix must decode on its own. A stop prefix tail starts on a codepoint, and a
    // piece ending mid-character ("gr" + first byte of "ö") is pulled back to "gr".
    const std::string pending = "größer</";
    auto d = imp::stream::holdback_decision(pending, 7, {"</tool>"});
    EXPECT_FALSE(d.complete_match);
    EXPECT_EQ(pending.substr(0, d.flush_len), "größer");  // holds "</"
    const std::string cut = std::string("gr") + "\xC3";
    auto d2 = imp::stream::holdback_decision(cut, 7, {"</tool>"});
    EXPECT_EQ(cut.substr(0, d2.flush_len), "gr");
}

TEST(HoldbackDecision, StopMatchStillCutsExactlyAtTheMatch) {
    const std::string pending = "grüß dich</tool>";
    auto d = imp::stream::holdback_decision(pending, 8, {"</tool>"});
    EXPECT_TRUE(d.complete_match);
    EXPECT_EQ(pending.substr(0, d.flush_len), "grüß dich");
}

}  // namespace

// Empty content beside full reasoning_content is not a defect: the reply shares the token
// budget with thinking, which can consume it all first. Logged rather than silent (measured
// on Qwen3.8-27B: empty replies at max_tokens 260, 74/74 clean at 600). Tested here, not live,
// because the state depends on how long the model chooses to think and could not be forced
// with a short prompt/tiny budget/stop sequence.

TEST(AnswerLostToReasoning, FiresOnlyWhenThinkingAteTheWholeReply) {
    EXPECT_TRUE(answer_lost_to_reasoning(false, "", "the model was still thinking"));
}

TEST(AnswerLostToReasoning, StaysQuietWhenThereIsAnAnswer) {
    EXPECT_FALSE(answer_lost_to_reasoning(false, "Paris", "some thinking"));
    // Short answers are answers: "name only" prompts are satisfied by one word.
    EXPECT_FALSE(answer_lost_to_reasoning(false, "8347", "some thinking"));
}

TEST(AnswerLostToReasoning, StaysQuietWithoutReasoning) {
    // Empty content and no thinking either is a different situation (a stop
    // sequence that matched immediately, for one) and not this diagnostic.
    EXPECT_FALSE(answer_lost_to_reasoning(false, "", ""));
}

TEST(AnswerLostToReasoning, StaysQuietOnAToolCall) {
    // A tool call legitimately carries a null/empty content; saying the answer
    // was lost would be wrong on every forced-tool request.
    EXPECT_FALSE(answer_lost_to_reasoning(true, "", "thinking about which tool"));
    EXPECT_FALSE(answer_lost_to_reasoning(true, "", ""));
}

// usage.completion_tokens_details.reasoning_tokens used to be reported only by the streaming
// path, so the same request answered two different numbers by transport, and
// /v1/responses non-stream always said 0. Fixtures: think_start_id 100, think_end_id 200.

TEST(NonStreamReasoningTokens, CountsBetweenTheMarkers) {
    // [open, r, r, r, close, c] -> the 3 tokens strictly inside the block.
    std::vector<int32_t> out = {100, 1, 2, 3, 200, 4};
    EXPECT_EQ(nonstream_reasoning_tokens(out, 100, 200, /*started_in_think=*/false,
                                         /*reasoning_chars=*/12, nullptr),
              3);
}

TEST(NonStreamReasoningTokens, PromptInjectedOpenerCountsFromTokenZero) {
    // The Qwen3.x case: the opener is in the PROMPT, so the output has none and
    // started_in_think carries the state. All four are reasoning.
    std::vector<int32_t> out = {7, 8, 9, 10};
    EXPECT_EQ(nonstream_reasoning_tokens(out, 100, 200, /*started_in_think=*/true,
                                         /*reasoning_chars=*/20, nullptr),
              4);
}

TEST(NonStreamReasoningTokens, NoReasoningTextReportsNothing) {
    std::vector<int32_t> out = {100, 1, 2, 200, 3};
    EXPECT_EQ(nonstream_reasoning_tokens(out, 100, 200, false, /*reasoning_chars=*/0, nullptr), 0);
}

TEST(NonStreamReasoningTokens, WithoutAThinkEndIdChargesTheDecodedPrefix) {
    // Tokenizers shipping </think> split across BPE pieces have no id to count (think_end_id<0):
    // reasoning is a prefix of the output, so leading tokens whose decoded bytes cover it are
    // charged. 4 bytes/token, 10 reasoning chars -> 3 tokens (8 bytes short, 12 covers it).
    std::vector<int32_t> out = {1, 2, 3, 4, 5};
    auto four_bytes = [](int32_t) -> size_t { return 4; };
    EXPECT_EQ(nonstream_reasoning_tokens(out, -1, -1, true, /*reasoning_chars=*/10, four_bytes), 3);
    // Exactly on a boundary: 8 chars = 2 tokens, not 3.
    EXPECT_EQ(nonstream_reasoning_tokens(out, -1, -1, true, /*reasoning_chars=*/8, four_bytes), 2);
    // Reasoning longer than the whole output cannot charge more than it has.
    EXPECT_EQ(nonstream_reasoning_tokens(out, -1, -1, true, /*reasoning_chars=*/999, four_bytes), 5);
}

TEST(NonStreamReasoningTokens, FallsBackWhenTheIdScanFindsNothing) {
    // Harmony-style: think ids exist but the output carries neither marker and the request
    // didn't start in-think, so the id scan returns 0 while reasoning_content is non-empty.
    // Charging the prefix beats reporting a zero the streaming path would not report.
    std::vector<int32_t> out = {1, 2, 3};
    auto one_byte = [](int32_t) -> size_t { return 1; };
    EXPECT_EQ(nonstream_reasoning_tokens(out, 100, 200, false, /*reasoning_chars=*/2, one_byte), 2);
}

// The three handler TUs emitting the exhaustion signal (handlers_chat_core/stream.cpp,
// handlers_messages.cpp) are in NO CPU test target, so the decision and write moved into
// utils.h where these tests reach them; a mutant emitting the field unconditionally must get
// past this.

TEST(ReasoningFinishDetail, FiresOnlyWhenTheAnswerWasLostToReasoning) {
    EXPECT_STREQ(reasoning_finish_detail(/*has_tool_calls=*/false, /*content_empty=*/true,
                                         /*has_reasoning=*/true),
                 "reasoning_budget_exhausted");
}

TEST(ReasoningFinishDetail, AbsentWhenThereIsAnAnswer) {
    // THE negative half. An answer arrived, so the budget was not exhausted -
    // emitting the detail here would tell every well-served client its reply
    // was truncated.
    EXPECT_EQ(reasoning_finish_detail(false, /*content_empty=*/false, true), nullptr);
}

TEST(ReasoningFinishDetail, AbsentWithoutReasoningAndOnToolCalls) {
    // Empty content and no thinking either is a different situation (an
    // immediate stop match), and a tool call legitimately carries no content.
    EXPECT_EQ(reasoning_finish_detail(false, true, /*has_reasoning=*/false), nullptr);
    EXPECT_EQ(reasoning_finish_detail(/*has_tool_calls=*/true, true, true), nullptr);
}

TEST(ReasoningFinishDetail, AttachWritesTheFieldOnlyWhenItFires) {
    json fired = json::object();
    attach_reasoning_finish_detail(fired, false, true, true);
    ASSERT_TRUE(fired.contains("imp_finish_detail"));
    EXPECT_EQ(fired["imp_finish_detail"], "reasoning_budget_exhausted");

    json quiet = json::object();
    attach_reasoning_finish_detail(quiet, false, /*content_empty=*/false, true);
    EXPECT_FALSE(quiet.contains("imp_finish_detail"));
    EXPECT_TRUE(quiet.empty()) << "the object must be left untouched";
}

TEST(SseChunk, CarriesTheFinishDetailBesideAnUnchangedFinishReason) {
    json delta = json::object();
    json got = parse_sse(
        sse_chunk("id", 1, "m", delta, "length", /*logprobs=*/nullptr, "reasoning_budget_exhausted"));
    const json& choice = got["choices"][0];
    EXPECT_EQ(choice["imp_finish_detail"], "reasoning_budget_exhausted");
    // The enum member a strict SDK switches on is untouched.
    EXPECT_EQ(choice["finish_reason"], "length");
}

TEST(SseChunk, OmitsTheFinishDetailWhenThereIsNone) {
    json delta = json::object();
    json got = parse_sse(sse_chunk("id", 1, "m", delta, "stop"));
    EXPECT_FALSE(got["choices"][0].contains("imp_finish_detail"));
}

// A floored KV pool means "this process cannot serve", not "the last request failed".
// Production: docker compose restart while the previous process still held the card came up
// with 16 blocks against a planned 3066, and /health said ok throughout.
TEST(HealthUnservable, FlooredPoolIsUnservableAndNamesThePool) {
    const std::string why = health_unservable_reason(false, true, 16, 32);
    EXPECT_FALSE(why.empty());
    EXPECT_NE(why.find("512"), std::string::npos) << "16 blocks of 32 is the capacity to state";
    EXPECT_NE(why.find("restart"), std::string::npos) << "the only fix belongs in the message";
    EXPECT_STREQ(health_unservable_code(false, true), "kv_pool_floored");
}

TEST(HealthUnservable, HealthyPoolSaysNothing) {
    EXPECT_TRUE(health_unservable_reason(false, false, 3066, 32).empty());
    EXPECT_STREQ(health_unservable_code(false, false), "");
}

// The engine being wedged already answered 503 before this existed (#874); it
// keeps that answer and only gains the identifier.
TEST(HealthUnservable, FaultedEngineKeepsItsOwnCode) {
    EXPECT_FALSE(health_unservable_reason(true, false, 3066, 32).empty());
    EXPECT_STREQ(health_unservable_code(true, false), "engine_faulted");
    // Both at once: the wedged engine is the louder fault and wins the code,
    // but a caller must still not be told the server is fine.
    EXPECT_STREQ(health_unservable_code(true, true), "engine_faulted");
    EXPECT_FALSE(health_unservable_reason(true, true, 16, 32).empty());
}

// Before a model is loaded there is no pool to judge, and an unknown capacity
// must not read as a floored one: the server is starting, not broken.
TEST(HealthUnservable, UnknownCapacityIsNotAVerdict) {
    EXPECT_TRUE(health_unservable_reason(false, false, -1, -1).empty());
    EXPECT_STREQ(health_unservable_code(false, false), "");
}

// #1554: buffered tool calls were sliced every 48 BYTES and JSON-encoded per slice, so a
// multi-byte char straddling a boundary was cut in half and dump_safe replaced each half with
// U+FFFD, corrupting the concatenated argument. Two of three dialects did this;
// /v1/responses doesn't chunk and was immune.

TEST(Utf8ChunkLen, NeverSplitsAMultiByteCharacter) {
    // "ü" is 2 bytes. With max=5 over "aaaaü", a byte slice takes 5 bytes and
    // cuts the ü in half.
    const std::string s =
        "aaaa\xc3\xbc"
        "bbbb";
    const size_t n = utf8_chunk_len(s, 0, 5);
    EXPECT_EQ(n, 4u) << "must stop before the split character, not inside it";
    // Continuing from there takes the whole character.
    EXPECT_EQ(utf8_chunk_len(s, 4, 5), 5u);
}

TEST(Utf8ChunkLen, HandlesThreeAndFourByteSequences) {
    const std::string cjk = "ab\xe4\xb8\xad";  // 'ab' + U+4E2D (3 bytes)
    EXPECT_EQ(utf8_chunk_len(cjk, 0, 3), 2u);  // stop before the CJK char
    EXPECT_EQ(utf8_chunk_len(cjk, 0, 4), 2u);
    EXPECT_EQ(utf8_chunk_len(cjk, 0, 5), 5u);       // whole string fits
    const std::string emoji = "x\xf0\x9f\x98\x80";  // 'x' + U+1F600 (4 bytes)
    EXPECT_EQ(utf8_chunk_len(emoji, 0, 3), 1u);
    EXPECT_EQ(utf8_chunk_len(emoji, 0, 5), 5u);
}

TEST(Utf8ChunkLen, ReassemblingTheChunksReproducesTheInput) {
    // The property that actually matters: chunking and concatenating is the
    // identity, for any max, on real tool-argument content.
    const std::string args = R"({"city":"München","note":"Grüße aus Köln 😀","path":"/tmp/übung"})";
    for (size_t max : {1u, 2u, 3u, 4u, 5u, 7u, 16u, 48u}) {
        std::string rebuilt;
        for (size_t off = 0; off < args.size();) {
            const size_t n = utf8_chunk_len(args, off, max);
            ASSERT_GT(n, 0u) << "max=" << max << " off=" << off;
            const std::string piece = args.substr(off, n);
            // Every piece must be valid UTF-8 on its own - that is the whole
            // point, since each one is JSON-encoded separately.
            EXPECT_EQ(imp::stream::utf8_complete_len(piece), piece.size())
                << "max=" << max << " produced a piece ending mid-character";
            rebuilt += piece;
            off += n;
        }
        EXPECT_EQ(rebuilt, args) << "max=" << max;
    }
}

TEST(Utf8ChunkLen, AlwaysMakesProgress) {
    const std::string s = "\xc3\xbc\xc3\xbc";  // two 2-byte chars
    // max=1 cannot fit a character; it must still advance rather than loop.
    EXPECT_GT(utf8_chunk_len(s, 0, 1), 0u);
    EXPECT_EQ(utf8_chunk_len(s, 4, 8), 0u);  // nothing left
}

// ---- #1607: request-body nesting depth, counted without parsing ----

TEST(JsonNestingDepth, CountsPlainNesting) {
    EXPECT_EQ(json_nesting_depth("{}", 100), 1);
    EXPECT_EQ(json_nesting_depth("[[[]]]", 100), 3);
    EXPECT_EQ(json_nesting_depth(R"({"a":{"b":{"c":1}}})", 100), 3);
    EXPECT_EQ(json_nesting_depth("", 100), 0);
    EXPECT_EQ(json_nesting_depth("123", 100), 0);
}

TEST(JsonNestingDepth, IgnoresBracesInsideStrings) {
    // A brace in a string is text. Counting it would reject legitimate bodies -
    // a prompt containing JSON, which is most agent traffic.
    EXPECT_EQ(json_nesting_depth(R"({"a":"{{{{{{{{{{"})", 100), 1);
    EXPECT_EQ(json_nesting_depth(R"({"a":"[[[["})", 100), 1);
    // ...including an escaped quote, which must not end the string early.
    EXPECT_EQ(json_nesting_depth(R"({"a":"he said \"{{{\" to me"})", 100), 1);
    EXPECT_EQ(json_nesting_depth(R"({"a":"trailing backslash \\"})", 100), 1);
}

TEST(JsonNestingDepth, TracksTheMaximumNotTheFinalDepth) {
    // Two siblings, each one level inside the root: depth returns to 1 between
    // them and the maximum is 2, not the sum and not the last value.
    EXPECT_EQ(json_nesting_depth(R"({"a":{"b":1},"c":{"d":1}})", 100), 2);
    // Deepen only the second sibling: the maximum has to follow it.
    EXPECT_EQ(json_nesting_depth(R"({"a":{"b":1},"c":{"d":{"e":{"f":1}}}})", 100), 4);
}

TEST(JsonNestingDepth, StopsEarlyOnceTheLimitIsExceeded) {
    // 200 levels against a limit of 100: the answer only has to prove "over".
    std::string deep(200, '[');
    deep.append(200, ']');
    const int d = json_nesting_depth(deep, 100);
    EXPECT_GT(d, 100);
    EXPECT_LE(d, 101) << "the scan must stop at the limit, not count to 200";
}

TEST(JsonNestingDepth, TheHostileBodyIsOverTheLimitAndARealOneIsNot) {
    // The payload from the issue: ~100 KB of '[' segfaults nlohmann (measured:
    // 50k levels parse fine, 100k crash).
    std::string bomb(100000, '[');
    EXPECT_GT(json_nesting_depth(bomb, 100), 100);

    // A realistic body with tools, nested schema and multi-part content is
    // nowhere near it. This is the arm that says the limit is not too tight.
    const std::string real =
        R"({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],)"
        R"("tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
        R"("properties":{"a":{"type":"array","items":{"type":"object","properties":)"
        R"({"b":{"type":"string"}}}}}}}}]})";
    EXPECT_LE(json_nesting_depth(real, 100), 12);
}

// #2279: the 4xx log line carries status, route and the reason the client got.
TEST(ClientErrorLogLine, CarriesStatusRouteAndReason) {
    EXPECT_EQ(
        client_error_log_line(400, "POST", "/v1/chat/completions",
                              R"({"error":{"message":"bad tool_choice","type":"invalid_request_error"}})"),
        "HTTP 400 POST /v1/chat/completions: bad tool_choice");
    // Anthropic envelope: {"type":"error","error":{...}}.
    EXPECT_EQ(client_error_log_line(404, "GET", "/v1/x", R"({"type":"error","error":{"message":"nope"}})"),
              "HTTP 404 GET /v1/x: nope");
}

TEST(ClientErrorLogLine, NoMessageAndControlBytesStayOneLine) {
    EXPECT_EQ(client_error_log_line(413, "POST", "/p", "not json"),
              "HTTP 413 POST /p: (no error message in body)");
    const std::string line = client_error_log_line(400, "POST", "/p\r\nX: y",
                                                   R"({"error":{"message":"a\nb\rc"}})");
    EXPECT_EQ(line.find('\n'), std::string::npos) << line;
    EXPECT_EQ(line.find('\r'), std::string::npos) << line;
    EXPECT_NE(line.find("a b c"), std::string::npos) << line;
}
