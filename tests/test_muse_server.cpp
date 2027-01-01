// Muse Glimmer through the server's own request path on the CPU: a JSON body is parsed, rendered and
// tokenized (handlers_chat_params / _core), then a scripted reply runs through the streaming loop and the
// non-streaming response builder. No model: the engine object is never initialized.

#include "api/imp_internal.h"
#include "compute/regex_constrain.h"
#include "handlers.h"
#include "handlers_internal.h"
#include "muse_fixture.h"
#include "refs/chat_template_goldens.h"
#include "runtime/engine.h"
#include "stream_driver.h"

#include <gtest/gtest.h>
#include <httplib.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace mf = muse_fixture;

constexpr const char* kTools = R"("tools":[
  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
    "city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
  {"type":"function","function":{"name":"save","parameters":{"type":"object","properties":{
    "tags":{"type":"array"}}}}}])";
constexpr const char* kUser = R"("messages":[{"role":"user","content":"hi"}])";
constexpr const char* kCall =
    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Bonn"
    "</atem:parameter>\n<atem:parameter "
    "name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

struct ServerObj {
    ServerState st;
    ImpContext_T ictx;

    ServerObj() {
        ictx.engine = std::make_unique<imp::Engine>();
        st.ctx = &ictx;
        st.tok = const_cast<imp::Tokenizer*>(&mf::tokenizer());
        st.have_template = st.chat_tpl.init(imp::ChatTemplateFamily::MUSE, mf::tokenizer(),
                                            chat_goldens::k_muse_template);
        EXPECT_TRUE(st.have_template);
        st.model_name = "muse";
        st.max_seq_len = 32768;
        st.default_args.reasoning_format = "deepseek";
    }
    ~ServerObj() { st.ctx = nullptr; }
};
ServerObj& server() {
    static ServerObj s;
    return s;
}
using Server = ServerObj;

struct Prepared {
    int status = 0;
    json error;
    ChatRequestContext ctx;
    std::string prompt;
};

std::string body_of(const std::string& extra, const std::string& messages = kUser) {
    return "{\"model\":\"muse\"," + messages + (extra.empty() ? "" : "," + extra) + "}";
}

void request(Server& s, const std::string& body, Prepared& r) {
    httplib::Request req;
    req.path = "/v1/chat/completions";
    req.body = body;
    req.is_connection_closed = [] { return false; };
    httplib::Response res;
    const bool ok = parse_chat_request_params(req, res, s.st, r.ctx) &&
                    snapshot_state_and_tokenize_(res, s.st, r.ctx);
    r.status = ok ? 200 : res.status;
    if (!ok)
        r.error = json::parse(res.body)["error"];
    for (const int32_t t : r.ctx.snap.tokens)
        r.prompt += mf::tokenizer().decode_token(t);
}

std::shared_ptr<ServerRequest> scripted(const Prepared& r, const std::string& reply, const char* finish) {
    auto sr = std::make_shared<ServerRequest>();
    sr->request = build_imp_request_(r.ctx, r.ctx.snap.tokens, 0, false);
    const auto ids = mf::tokenizer().encode(reply, /*no_prefix=*/true);
    const bool stop = std::string(finish) == "stop";
    for (size_t i = 0; i < ids.size(); ++i)
        sr->push_token(ids[i], !stop && i + 1 == ids.size(), !stop && i + 1 == ids.size() ? finish : nullptr,
                       i);
    if (stop)
        sr->push_token(mf::kEot, true, finish, ids.size());
    return sr;
}

struct Reply {
    std::string content, reasoning, finish, raw;
    std::vector<std::pair<std::string, std::string>> calls;
    int reasoning_tokens = -1;
};

Reply stream(Server& s, Prepared& r, const std::string& reply, const char* finish = "stop") {
    Reply out;
    std::string wire;
    httplib::DataSink sink;
    sink.write = [&](const char* d, size_t n) {
        wire.append(d, n);
        return true;
    };
    sink.is_writable = [] { return true; };
    sink.done = [] {};
    EXPECT_TRUE(run_chat_stream_(sink, r.ctx, s.st, scripted(r, reply, finish)));
    out.raw = wire;
    for (size_t p = 0; (p = wire.find("data: {", p)) != std::string::npos;) {
        const size_t e = wire.find("\n\n", p);
        const json chunk = json::parse(wire.substr(p + 6, e - p - 6));
        p = e;
        if (chunk["choices"].empty())
            continue;
        const json& c = chunk["choices"][0];
        const json& d = c["delta"];
        if (d.contains("content") && d["content"].is_string())
            out.content += d["content"].get<std::string>();
        if (d.contains("reasoning_content"))
            out.reasoning += d["reasoning_content"].get<std::string>();
        for (const auto& tc : d.value("tool_calls", json::array())) {
            const size_t i = tc["index"].get<size_t>();
            if (out.calls.size() <= i)
                out.calls.resize(i + 1);
            out.calls[i].first += tc["function"].value("name", "");
            out.calls[i].second += tc["function"].value("arguments", "");
        }
        if (c.contains("finish_reason") && c["finish_reason"].is_string())
            out.finish = c["finish_reason"].get<std::string>();
    }
    return out;
}

Reply whole(Server& s, Prepared& r, const std::string& reply, const char* finish = "stop") {
    httplib::Response res;
    auto sr = scripted(r, reply, finish);
    auto ireq = sr->request;
    nonstream_chat_response_(res, s.st, r.ctx, ireq, sr, r.ctx.snap.tokens, "id", 0);
    Reply out;
    out.raw = res.body;
    const json j = json::parse(res.body);
    const json& c = j["choices"][0];
    out.finish = c["finish_reason"].get<std::string>();
    if (c["message"]["content"].is_string())
        out.content = c["message"]["content"].get<std::string>();
    out.reasoning = c["message"].value("reasoning_content", "");
    for (const auto& tc : c["message"].value("tool_calls", json::array()))
        out.calls.emplace_back(tc["function"]["name"].get<std::string>(),
                               tc["function"]["arguments"].get<std::string>());
    out.reasoning_tokens =
        j["usage"].value("completion_tokens_details", json::object()).value("reasoning_tokens", -1);
    return out;
}

// Both transports on one reply; they must agree.
Reply both(Server& s, const std::string& extra, const std::string& reply, const char* finish = "stop") {
    Prepared a;
    Prepared b;
    request(s, body_of(extra), a);
    request(s, body_of(extra), b);
    EXPECT_EQ(a.status, 200) << a.error.dump();
    const Reply w = whole(s, a, reply, finish);
    const Reply t = stream(s, b, reply, finish);
    EXPECT_EQ(w.content, t.content);
    EXPECT_EQ(w.reasoning, t.reasoning);
    EXPECT_EQ(w.finish, t.finish);
    EXPECT_EQ(w.calls, t.calls);
    for (const char* leak : {"<|", "to=", "atem:"}) {
        EXPECT_FALSE(w.raw.contains(leak)) << leak << w.raw;
        EXPECT_FALSE(t.raw.contains(leak)) << leak << t.raw;
    }
    return w;
}

const std::string kThink = " to=self<|message|>let me see<|eom|><|start|>assistant";

}  // namespace

TEST(MuseServer, ReasoningAndAnswer) {
    Server& s = server();
    const Reply r = both(s, "", kThink + " to=user<|message|>Hello!");
    EXPECT_EQ(r.reasoning, "let me see");
    EXPECT_EQ(r.content, "Hello!");
    EXPECT_EQ(r.finish, "stop");
    EXPECT_EQ(r.reasoning_tokens, static_cast<int>(mf::tokenizer().encode("let me see", true).size()));
}

TEST(MuseServer, CommentaryAndParallelCalls) {
    Server& s = server();
    const std::string reply =
        kThink + " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>" +
        kCall + "<|eom|><|start|>assistant to=save<|message|><atem:function_calls>\n<atem:invoke " +
        "name=\"save\">\n<atem:parameter name=\"tags\">[\"x\"]</atem:parameter>\n</atem:invoke>\n" +
        "</atem:function_calls>";
    Reply r = both(s, kTools, reply);
    EXPECT_EQ(r.content, "Checking.");
    EXPECT_EQ(r.finish, "tool_calls");
    ASSERT_EQ(r.calls.size(), 2U);
    EXPECT_EQ(r.calls[0],
              (std::pair<std::string, std::string>("get_weather", R"({"city":"Bonn","days":2})")));
    EXPECT_EQ(r.calls[1], (std::pair<std::string, std::string>("save", R"({"tags":["x"]})")));
    r = both(s, std::string(kTools) + R"(,"parallel_tool_calls":false)", reply);
    EXPECT_EQ(r.calls.size(), 1U);
}

TEST(MuseServer, LengthKeepsItsFinishReason) {
    Server& s = server();
    EXPECT_EQ(both(s, "", " to=self<|message|>still thinking", "length").finish, "length");
    const std::string cut = std::string(kCall).substr(0, std::string(kCall).find("2</atem"));
    const Reply r = both(s, kTools, " to=get_weather<|message|>" + cut, "length");
    EXPECT_EQ(r.finish, "length");
    ASSERT_EQ(r.calls.size(), 1U);
    EXPECT_EQ(r.calls[0].second, R"({"city":"Bonn"})");
}

TEST(MuseServer, StopSequenceMatchesTheAnswerOnly) {
    Server& s = server();
    const Reply r = both(s, R"("stop":["see","STOP"])", kThink + " to=user<|message|>one STOP two");
    EXPECT_EQ(r.reasoning, "let me see");
    EXPECT_EQ(r.content, "one ");
}

// No callable tool: the prompt opens the answer and keeps the effort line of the other turns (prefix cache).
TEST(MuseServer, ThinkingOffOpensTheAnswer) {
    Server& s = server();
    const Reply r = both(s, R"("enable_thinking":false)", "Hello!");
    EXPECT_EQ(r.reasoning, "");
    EXPECT_EQ(r.content, "Hello!");
    const std::string none = std::string(kTools) + R"(,"tool_choice":"none",)";
    for (const std::string& off :
         {std::string(R"("enable_thinking":false)"), std::string(R"("think_budget":0)"),
          std::string(R"("reasoning_effort":"none")"), none + R"("enable_thinking":false)"}) {
        Prepared q;
        request(s, body_of(off), q);
        EXPECT_EQ(q.status, 200) << off;
        EXPECT_TRUE(q.prompt.contains("Reasoning strength: 512")) << off << q.prompt;
        EXPECT_TRUE(q.prompt.ends_with("<|start|>assistant to=user<|message|>")) << off << q.prompt;
    }
}

// Callable tools: a call needs its own header, so reasoning runs at effort low and is dropped.
TEST(MuseServer, ThinkingOffWithToolsHidesReasoningAndAsksForLowEffort) {
    Server& s = server();
    const std::string tools = std::string(kTools) + ",";
    const Reply r = both(s, tools + R"("enable_thinking":false)", kThink + " to=user<|message|>Hello!");
    EXPECT_EQ(r.reasoning, "");
    EXPECT_EQ(r.content, "Hello!");
    for (const std::string& off :
         {tools + R"("enable_thinking":false)", tools + R"("think_budget":0)",
          tools + R"("reasoning_effort":"none")", std::string(R"("reasoning_effort":"minimal")"),
          std::string(R"("reasoning_effort":"low")")}) {
        Prepared q;
        request(s, body_of(off), q);
        EXPECT_EQ(q.status, 200) << off;
        EXPECT_TRUE(q.prompt.contains("Reasoning strength: 8")) << off << q.prompt;
        EXPECT_TRUE(q.prompt.ends_with("<|start|>assistant")) << off;
    }
}

// tool_choice "none" renders the prompt of "auto", token for token, and parses no call.
TEST(MuseServer, ToolChoiceNoneKeepsThePromptOfAuto) {
    Server& s = server();
    Prepared a;
    Prepared n;
    request(s, body_of(kTools), a);
    request(s, body_of(std::string(kTools) + R"(,"tool_choice":"none")"), n);
    EXPECT_TRUE(a.prompt.contains("get_weather")) << a.prompt;
    EXPECT_EQ(n.ctx.snap.tokens, a.ctx.snap.tokens);
    EXPECT_TRUE(a.ctx.params.has_tools);
    EXPECT_FALSE(n.ctx.params.has_tools);
}

TEST(MuseServer, EffortLevelsAndRefusal) {
    Server& s = server();
    for (const auto& [extra, want] :
         std::vector<std::pair<std::string, std::string>>{{"", "512"},
                                                          {R"("reasoning_effort":"medium")", "32"},
                                                          {R"("reasoning_effort":"high")", "256"}}) {
        Prepared q;
        request(s, body_of(extra), q);
        EXPECT_TRUE(q.prompt.contains("Reasoning strength: " + want)) << q.prompt;
    }
    for (const char* bad : {R"("reasoning_effort":"max")", R"("reasoning_effort":0.5)"}) {
        Prepared q;
        request(s, body_of(bad), q);
        EXPECT_EQ(q.status, 400) << bad;
        EXPECT_EQ(q.error["param"], "reasoning_effort");
    }
}

TEST(MuseServer, OneBosAndTheModelStop) {
    Server& s = server();
    Prepared q;
    request(s, body_of(""), q);
    EXPECT_EQ(std::count(q.ctx.snap.tokens.begin(), q.ctx.snap.tokens.end(), mf::kBos), 1);
    EXPECT_EQ(q.ctx.snap.tokens.front(), mf::kBos);
    const auto& stops = q.ctx.snap.stop_token_ids;
    EXPECT_NE(std::find(stops.begin(), stops.end(), mf::kEot), stops.end());
    EXPECT_EQ(std::find(stops.begin(), stops.end(), mf::kEom), stops.end());
}

TEST(MuseServer, WholeReplyConstraintStartsInTheAnswer) {
    Server& s = server();
    Prepared q;
    const std::string schema =
        R"("response_format":{"type":"json_schema","json_schema":{"name":"r","schema":)"
        R"({"type":"object","properties":{"zq":{"type":"integer"}}}}})";
    request(s, body_of(schema), q);
    ASSERT_EQ(q.status, 200);
    EXPECT_TRUE(q.prompt.ends_with("<|start|>assistant to=user<|message|>")) << q.prompt;
    EXPECT_TRUE(q.prompt.contains("\"zq\"")) << "the template renders the schema";
    EXPECT_EQ(whole(s, q, "{\"zq\": 1}").content, "{\"zq\": 1}");
    for (const char* c : {R"("response_format":{"type":"json_object"})", R"("guided_regex":"a+")"}) {
        Prepared both_set;
        request(s, body_of(std::string(c) + "," + kTools), both_set);
        EXPECT_EQ(both_set.status, 400) << c;
        EXPECT_EQ(both_set.error["param"], "response_format");
    }
}

TEST(MuseServer, ForcedToolChoiceConstrainsTheWholeReply) {
    Server& s = server();
    const std::string named = R"("tool_choice":{"type":"function","function":{"name":"get_weather"}})";
    Prepared q;
    request(s, body_of(std::string(kTools) + "," + named), q);
    ASSERT_EQ(q.status, 200) << q.error.dump();
    EXPECT_TRUE(q.prompt.ends_with("<|start|>assistant"));
    const auto ireq = build_imp_request_(q.ctx, q.ctx.snap.tokens, 0, false);
    ASSERT_FALSE(ireq->regex_pattern.empty());
    imp::RegexConstrainer rc;
    ASSERT_TRUE(rc.init_pattern_only(ireq->regex_pattern));
    ASSERT_TRUE(rc.update_text(std::string(" to=get_weather<|message|>") + kCall));
    EXPECT_TRUE(rc.is_done());
    EXPECT_FALSE(rc.would_accept("x"));
    rc.rewind();
    EXPECT_FALSE(rc.would_accept(" to=user"));
    EXPECT_FALSE(rc.would_accept(" to=save"));
    const Reply r = both(s, std::string(kTools) + "," + named,
                         std::string(" to=get_weather<|message|>") + kCall);
    EXPECT_EQ(r.finish, "tool_calls");
    EXPECT_EQ(r.calls.size(), 1U);

    Prepared any;
    request(s, body_of(std::string(kTools) + R"(,"tool_choice":"required")"), any);
    ASSERT_EQ(any.status, 200) << any.error.dump();
    ASSERT_TRUE(rc.init_pattern_only(any.ctx.params.regex_pattern));
    EXPECT_TRUE(rc.would_accept(" to=save"));
    EXPECT_TRUE(rc.would_accept(" to=get_weather"));
    EXPECT_FALSE(rc.would_accept(" to=self"));
}

TEST(MuseServer, HistoryRendersCallsAddressedToTheirTool) {
    Server& s = server();
    Prepared q;
    request(s, body_of(kTools, R"("messages":[{"role":"user","content":"hi"},
      {"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"id":"c1","type":"function",
       "function":{"name":"get_weather","arguments":"{\"city\":\"Bonn\",\"days\":2}"}}]},
      {"role":"tool","tool_call_id":"c1","content":"sunny"}])"),
            q);
    ASSERT_EQ(q.status, 200) << q.error.dump();
    EXPECT_TRUE(q.prompt.contains(std::string("<|start|>assistant to=get_weather<|message|>") + kCall))
        << q.prompt;
    EXPECT_TRUE(q.prompt.contains("sunny"));
}
