// Muse Glimmer reply demux (tools/imp-server/muse_reply.h) and the atem call dialect. Replies are
// tokenized with the checkpoint's own ids (tests/fixtures/muse_glimmer), so a header arrives split the
// way the model writes it.

#include "muse_reply.h"
#include "compute/regex_constrain.h"
#include "muse_fixture.h"
#include "tool_call.h"
#include "tool_call_dialect.h"

#include <string>
#include <vector>

namespace {

using imp::ChatTemplateFamily;
using imp::server::MuseReply;
using Ids = std::vector<int32_t>;
namespace mf = muse_fixture;

const Ids kPrompt = {mf::kBos, mf::kStart, 140680};

const json& tools() {
    static const json t = json::parse(R"([
      {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
      {"type":"function","function":{"name":"save","parameters":{"type":"object","properties":{
        "tags":{"type":"array"},"opts":{"type":"object"},"on":{"type":"boolean"}, "ratio":{"type":"number"}}}}}])");
    return t;
}

std::string block(const std::string& invokes) {
    return "<atem:function_calls>\n" + invokes + "</atem:function_calls>";
}
std::string weather(const std::string& city) {
    return "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">" + city +
           "</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n";
}

MuseReply run_ids(const Ids& ids, const char* finish, bool with_tools, const Ids& prompt = kPrompt) {
    const imp::Tokenizer& tok = mf::tokenizer();
    MuseReply r(tok, prompt, with_tools);
    for (const int32_t id : ids)
        r.feed(id, tok.decode_token(id));
    r.finish(finish);
    for (auto& c : r.calls)
        validate_tool_call(c, tools());
    return r;
}
MuseReply run(const std::string& text, const char* finish = "stop", bool with_tools = true,
              const Ids& prompt = kPrompt) {
    return run_ids(mf::tokenizer().encode(text, /*no_prefix=*/true), finish, with_tools, prompt);
}

}  // namespace

TEST(MuseReply, RecipientsRouteToReasoningAndContent) {
    const MuseReply r = run(" to=self<|message|>think hard<|eom|><|start|>assistant to=user<|message|>4");
    EXPECT_EQ(r.reasoning, "think hard");
    EXPECT_EQ(r.content, "4");
    EXPECT_TRUE(r.calls.empty());
    EXPECT_EQ(r.filter.reasoning_tokens(),
              static_cast<int>(mf::tokenizer().encode("think hard", true).size()));
}

TEST(MuseReply, ParallelCallsAreTypedByTheSchema) {
    const MuseReply r = run(
        " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>" +
        block(weather(" K\xc3\xb6ln & <b> \"x\"\n")) + "<|eom|><|start|>assistant to=save<|message|>" +
        block("<atem:invoke name=\"save\">\n<atem:parameter name=\"tags\">[\"a\", 1]</atem:parameter>\n"
              "<atem:parameter name=\"opts\">{\"k\": null}</atem:parameter>\n"
              "<atem:parameter name=\"on\">true</atem:parameter>\n"
              "<atem:parameter name=\"ratio\">0.5</atem:parameter>\n</atem:invoke>\n"));
    EXPECT_EQ(r.reasoning, "plan");
    EXPECT_EQ(r.content, "Checking.");
    ASSERT_EQ(r.calls.size(), 2U);
    EXPECT_EQ(r.calls[0].name, "get_weather");
    EXPECT_EQ(json::parse(r.calls[0].arguments), json({{"city", " K\xc3\xb6ln & <b> \"x\"\n"}, {"days", 2}}));
    EXPECT_EQ(r.calls[1].name, "save");
    EXPECT_EQ(r.calls[1].arguments, R"({"tags":["a",1],"opts":{"k":null},"on":true,"ratio":0.5})");
    EXPECT_TRUE(r.calls[0].valid && r.calls[1].valid);
}

TEST(MuseReply, StringParametersKeepTheirText) {
    const MuseReply r = run(" to=get_weather<|message|>" + block(weather("0600")));
    ASSERT_EQ(r.calls.size(), 1U);
    EXPECT_EQ(json::parse(r.calls[0].arguments)["city"], "0600");
}

TEST(MuseReply, OneBlockWithTwoInvokesAndNoParameters) {
    const MuseReply r = run(" to=get_weather<|message|>" +
                            block("<atem:invoke name=\"a&amp;b\">\n</atem:invoke>\n" + weather("Bonn")));
    ASSERT_EQ(r.calls.size(), 2U);
    EXPECT_EQ(r.calls[0].name, "a&b");
    EXPECT_EQ(r.calls[0].arguments, "{}");
    EXPECT_EQ(r.calls[1].name, "get_weather");
    EXPECT_EQ(r.content, "");
}

// Every cut of a full reply: neither a marker nor a header may reach the client at any length.
TEST(MuseReply, NoMarkerOrHeaderLeaksAtAnyCut) {
    const std::string text =
        " to=self<|message|>why<|eom|><|start|>assistant to=commentary<|message|>One sec.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>" +
        block(weather("Bonn")) + "<|eom|><|start|>assistant to=user<|message|>Done.";
    const Ids ids = mf::tokenizer().encode(text, true);
    for (size_t n = 0; n <= ids.size(); ++n) {
        const MuseReply r = run_ids(Ids(ids.begin(), ids.begin() + static_cast<long>(n)), "length", true);
        EXPECT_TRUE(std::string("why").starts_with(r.reasoning)) << n << ": " << r.reasoning;
        EXPECT_TRUE(std::string("One sec.\n\nDone.").starts_with(r.content)) << n << ": " << r.content;
        ASSERT_LE(r.calls.size(), 1U);
        if (!r.calls.empty()) {
            EXPECT_EQ(r.calls[0].name, "get_weather");
        }
    }
    const MuseReply whole = run_ids(ids, "stop", true);
    EXPECT_EQ(whole.content, "One sec.\n\nDone.");
    EXPECT_EQ(whole.calls.size(), 1U);
}

TEST(MuseReply, CallCutByMaxTokensKeepsItsClosedParameters) {
    const std::string cut =
        " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Bonn</atem:parameter>\n<atem:parameter name=\"days\">1";
    const MuseReply r = run(cut, "length");
    ASSERT_EQ(r.calls.size(), 1U);
    EXPECT_EQ(r.calls[0].arguments, R"({"city":"Bonn"})");
    EXPECT_EQ(r.content, "");
}

TEST(MuseReply, CallWithoutItsBlockCloserStillParses) {
    const MuseReply r = run(" to=get_weather<|message|><atem:function_calls>\n" + weather("Bonn") +
                            "<|eom|><|start|>assistant to=user<|message|>ok");
    ASSERT_EQ(r.calls.size(), 1U);
    EXPECT_EQ(r.content, "ok");
}

TEST(MuseReply, UnparseableToolMessageAndUnofferedToolsStayVisible) {
    EXPECT_EQ(run(" to=get_weather<|message|>no block here").content, "no block here");
    EXPECT_EQ(run(" to=get_weather<|message|>" + block("oops")).content, block("oops"));
    const MuseReply r = run(" to=get_weather<|message|>" + block(weather("Bonn")), "stop",
                            /*with_tools=*/false);
    EXPECT_TRUE(r.calls.empty());
    EXPECT_EQ(r.content, block(weather("Bonn")));
}

// The header names the user: an answer about the format is text, a "<" in it is not held back.
TEST(MuseReply, UserMessageIsVerbatim) {
    const std::string text = "Use " + block(weather("X")) + " if a < b";
    const MuseReply r = run(" to=user<|message|>" + text);
    EXPECT_EQ(r.content, text);
    EXPECT_TRUE(r.calls.empty());
}

TEST(MuseReply, MissingHeaderPartsAreContent) {
    EXPECT_EQ(run("Hello there").content, "Hello there");
    EXPECT_EQ(run("<|message|>Hello").content, "Hello");
    EXPECT_EQ(run(" to=user\nHello").content, "Hello");
    EXPECT_EQ(run(" to=us", "length").content, "");
    EXPECT_EQ(run(" to=user<|message|>a<|eom|>users b").content, "a\n\nusers b");
}

TEST(MuseReply, InventedTurnsAreDropped) {
    const MuseReply r = run(
        " to=user<|message|>4<|eom|><|start|>user<|message|>And 5?<|eom|>"
        "<|start|>tool get_weather<|message|>sunny");
    EXPECT_EQ(r.content, "4");
    EXPECT_EQ(r.reasoning, "");
}

TEST(MuseReply, ReplyStartsInsideAnOpenedMessage) {
    Ids prompt = kPrompt;
    for (const int32_t id : {328, 76976, mf::kMessage})
        prompt.push_back(id);
    EXPECT_EQ(run("{\"a\": 1}", "stop", false, prompt).content, "{\"a\": 1}");
    EXPECT_EQ(run("plain", "stop", false, {1, 2, 3}).content, "plain");
}

TEST(MuseReply, CharacterCutByAMarkerIsDropped) {
    const Ids emoji = mf::tokenizer().encode("\U0001F600\U0001F44D\U0001F3FD", true);
    Ids ids = mf::tokenizer().encode(" to=user<|message|>ok", true);
    int split = -1;  // a token that ends inside a character
    for (const int32_t id : emoji)
        if (utf8_complete_len(mf::tokenizer().decode_token(id)) < mf::tokenizer().decode_token(id).size())
            split = id;
    ASSERT_GE(split, 0);
    ids.push_back(split);
    for (const int32_t id : mf::tokenizer().encode("<|eom|><|start|>assistant to=user<|message|>hi", true))
        ids.push_back(id);
    const std::string content = run_ids(ids, "stop", false).content;
    EXPECT_TRUE(content.starts_with("ok") && content.ends_with("\n\nhi"))
        << content;  // not in the next header
    EXPECT_NO_THROW((void)json(content).dump());
}

TEST(AtemDialect, ParseReturnsTheTextAroundTheCalls) {
    std::atomic<int> next{7};
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::MUSE,
                                             "Look:\n" + block(weather("Bonn")) + "\n", next);
    EXPECT_EQ(content, "Look:");
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].id, "call_imp_7");
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(parse_tool_calls(ChatTemplateFamily::MUSE, "no call", next).first, "no call");
    // A prior call rendered as text parses back to itself.
    const json prior = json::parse(
        R"([{"function":{"name":"a\"b","arguments":"{\"k<\":\"v & w\",\"n\":[1]}"}}])");
    const std::string text = reconstruct_tool_call_output(ChatTemplateFamily::MUSE, prior, "");
    auto again = parse_tool_calls(ChatTemplateFamily::MUSE, text, next).second;
    ASSERT_EQ(again.size(), 1U);
    EXPECT_EQ(again[0].name, "a\"b");
    EXPECT_EQ(again[0].arguments, R"({"k<":"v & w","n":"[1]"})");  // untyped until the schema is known
}

namespace {

void force(imp::RegexConstrainer& rc, const json& offered, const json& choice) {
    EXPECT_TRUE(rc.init_pattern_only(atem_forced_pattern(offered, choice)));
}
bool accepts(imp::RegexConstrainer& rc, const std::string& text) {
    rc.rewind();
    return rc.update_text(text) && rc.is_done();
}
std::string message(const std::string& name, const std::string& params) {
    return " to=" + name + "<|message|>" +
           block("<atem:invoke name=\"" + name + "\">\n" + params + "</atem:invoke>\n");
}
std::string param(const std::string& name, const std::string& value) {
    return "<atem:parameter name=\"" + name + "\">" + value + "</atem:parameter>\n";
}

}  // namespace

TEST(AtemForcedPattern, TypesAndRequiredParameters) {
    imp::RegexConstrainer rc;
    force(rc, tools(), "required");
    EXPECT_TRUE(accepts(rc, message("get_weather", param("city", "Bonn"))));
    // 126 characters is where a GBNF star ends (kMaxStackDepth 128); a file body is longer.
    EXPECT_TRUE(
        accepts(rc, message("get_weather", param("city", std::string(5000, 'x') + "\n<b>a < b</b></") +
                                               param("days", "-12"))));
    EXPECT_FALSE(accepts(rc, message("get_weather", "")));  // city is required
    EXPECT_FALSE(accepts(rc, message("get_weather", param("city", "Bonn") + param("days", "two"))));
    EXPECT_FALSE(accepts(rc, message("get_weather", param("city", "Bonn") + param("zip", "1"))));
    EXPECT_TRUE(accepts(rc, message("save", "")));
    EXPECT_TRUE(accepts(rc, message("save", param("tags", "[1]") + param("opts", "{}") + param("on", "true") +
                                                param("ratio", "1.5e3"))));
    EXPECT_FALSE(accepts(rc, message("save", param("tags", "a, b"))));
    EXPECT_FALSE(accepts(rc, message("save", param("on", "yes"))));
    // The value ends at its close tag: nothing but the next tag may follow.
    rc.rewind();
    ASSERT_TRUE(
        rc.update_text(" to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                       "<atem:parameter name=\"city\">a</atem:parameter>"));
    EXPECT_FALSE(rc.would_accept("b"));
    EXPECT_TRUE(rc.would_accept("\n</atem:invoke>"));
}

TEST(AtemForcedPattern, NamesEnumsAndOpenSchemas) {
    const json t = json::parse(R"([
      {"type":"function","function":{"name":"mcp__a.b-c__a_name_longer_than_the_sixty_four_byte_search_limit_1","parameters":{
        "type":"object","properties":{"unit":{"enum":["c+","f"]},"k<":{"const":3}},"required":["unit"]}}},
      {"type":"function","function":{"name":"any","parameters":{"type":"object"}}},
      {"type":"function","function":{"name":"none","parameters":{"type":"object","additionalProperties":false}}}])");
    const std::string longname = t[0]["function"]["name"];
    imp::RegexConstrainer rc;
    force(rc, t, "required");
    EXPECT_TRUE(accepts(rc, message(longname, param("unit", "c+") + param("k&lt;", "3"))));
    EXPECT_FALSE(accepts(rc, message(longname, param("unit", "cc"))));
    EXPECT_TRUE(accepts(rc, message("any", param("x", "1") + param("y", "z"))));
    EXPECT_TRUE(accepts(rc, message("none", "")));
    EXPECT_FALSE(accepts(rc, message("none", param("x", "1"))));
    force(rc, t, {{"type", "function"}, {"function", {{"name", "any"}}}});
    EXPECT_FALSE(rc.would_accept(" to=none"));
    EXPECT_EQ(atem_forced_pattern(t, {{"type", "function"}, {"function", {{"name", "gone"}}}}), "");
}

TEST(AtemForcedPattern, ALargeToolSetSharesOneBody) {
    json many = json::array();
    for (int i = 0; i < 40; ++i) {
        json tool = tools()[1];
        tool["function"]["name"] = "tool_" + std::to_string(i);
        many.push_back(std::move(tool));
    }
    EXPECT_LT(atem_forced_pattern(many, "required").size(), 8192U);
    imp::RegexConstrainer rc;
    force(rc, many, "required");
    EXPECT_TRUE(accepts(rc, message("tool_39", param("tags", "[1]"))));
    EXPECT_FALSE(rc.would_accept(" to=other"));
    rc.rewind();
    EXPECT_FALSE(rc.would_accept(" to=other"));
}
