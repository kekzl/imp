// Admission-time validation of constrained-decoding requests (#1256): a constraint imp
// cannot compile used to be dropped and answered anyway (200, free-form text, no signal the
// guarantee was skipped). Asserts the 400 contract on CPU, in CI, where the real handler
// never runs.
// Alias coverage (regex/pattern, grammar/gbnf, guided_regex, guided_grammar, llama.cpp's bare
// grammar) all reach the same engine; a new spelling with no matching line here is a bypass.

#include <gtest/gtest.h>

#include "handlers_internal.h"
#include "responses.h"

#include <nlohmann/json.hpp>
#include <httplib.h>

using json = nlohmann::ordered_json;

namespace {

// Returns true when the body is accepted (no 400 written).
bool accepts(const json& body) {
    httplib::Response res;
    return validate_constraints(body, res);
}

// Returns the error message a rejected body produces (empty when accepted).
std::string rejection_message(const json& body) {
    httplib::Response res;
    if (validate_constraints(body, res))
        return {};
    EXPECT_EQ(res.status, 400);
    auto parsed = json::parse(res.body, nullptr, false);
    if (parsed.is_discarded() || !parsed.contains("error"))
        return "<unparseable>";
    EXPECT_EQ(parsed["error"].value("type", ""), "invalid_request_error");
    return parsed["error"].value("message", "");
}

json regex_body(const std::string& pattern) {
    return json{{"response_format", {{"type", "regex"}, {"regex", pattern}}}};
}

json grammar_body(const std::string& gbnf) {
    return json{{"response_format", {{"type", "grammar"}, {"grammar", gbnf}}}};
}

}  // namespace

TEST(ConstraintValidation, UnconstrainedRequestIsUntouched) {
    EXPECT_TRUE(accepts(json::object()));
    EXPECT_TRUE(accepts(json{{"max_tokens", 16}}));
    EXPECT_TRUE(accepts(json{{"response_format", {{"type", "text"}}}}));
    // json_object carries no pattern to compile.
    EXPECT_TRUE(accepts(json{{"response_format", {{"type", "json_object"}}}}));
}

TEST(ConstraintValidation, EnforceablePatternsAreAccepted) {
    EXPECT_TRUE(accepts(regex_body("[0-9]{3}")));
    // Edge anchors are redundant, not unsupported (#1255) — they must NOT 400.
    EXPECT_TRUE(accepts(regex_body("^[0-9]{3}$")));
    EXPECT_TRUE(accepts(regex_body("^(yes|no)$")));
    // Non-capturing groups compile since #1257.
    EXPECT_TRUE(accepts(regex_body("(?:ab)+")));
    EXPECT_TRUE(accepts(grammar_body("root ::= \"yes\" | \"no\"")));
}

TEST(ConstraintValidation, MalformedRegexIsRejectedWithItsPattern) {
    const std::string msg = rejection_message(regex_body("^[0-9{3}$"));
    EXPECT_NE(msg.find("^[0-9{3}$"), std::string::npos)
        << "the message must quote the pattern the caller sent";
    EXPECT_NE(msg.find("cannot be enforced"), std::string::npos);
}

TEST(ConstraintValidation, UnsupportedConstructsAreRejected) {
    for (const char* bad : {"(?=lookahead)x", "a\\b", "(a)\\1", "a^b"}) {
        EXPECT_FALSE(accepts(regex_body(bad))) << "should have been rejected: " << bad;
    }
}

// A pattern that matches nothing would decode to an empty string with no
// explanation, which is the failure this whole change exists to remove.
TEST(ConstraintValidation, EmptyLanguageIsRejected) {
    EXPECT_FALSE(accepts(regex_body("[z-a]")));
}

TEST(ConstraintValidation, MalformedGrammarIsRejectedWithTheParserError) {
    const std::string msg = rejection_message(grammar_body("root ::= <<<"));
    EXPECT_NE(msg.find("GBNF"), std::string::npos);
    // The parser's own diagnostic is forwarded rather than replaced by a generic one.
    EXPECT_NE(msg.find("unexpected character"), std::string::npos) << "got: " << msg;
}

// Every spelling the parameter parser accepts must be validated, or the check
// is bypassable by using an alias.
TEST(ConstraintValidation, AllRegexSpellingsAreValidated) {
    EXPECT_FALSE(accepts(json{{"response_format", {{"type", "regex"}, {"regex", "(?=x)y"}}}}));
    EXPECT_FALSE(accepts(json{{"response_format", {{"type", "regex"}, {"pattern", "(?=x)y"}}}}));
    EXPECT_FALSE(accepts(json{{"guided_regex", "(?=x)y"}})) << "vLLM spelling";
}

TEST(ConstraintValidation, AllGrammarSpellingsAreValidated) {
    EXPECT_FALSE(accepts(json{{"response_format", {{"type", "grammar"}, {"grammar", "root ::= <<<"}}}}));
    EXPECT_FALSE(accepts(json{{"response_format", {{"type", "grammar"}, {"gbnf", "root ::= <<<"}}}}));
    EXPECT_FALSE(accepts(json{{"grammar", "root ::= <<<"}})) << "llama.cpp spelling";
    EXPECT_FALSE(accepts(json{{"guided_grammar", "root ::= <<<"}})) << "vLLM spelling";
}

// B-225: the engine kept one (regex > grammar > JSON) and dropped the other with 200.
TEST(ConstraintValidation, TwoWholeReplyConstraintsAreRefused) {
    const json object = {{"type", "json_object"}};
    EXPECT_FALSE(accepts(json{{"response_format", object}, {"guided_regex", "a+"}}));
    EXPECT_FALSE(accepts(json{{"response_format", object}, {"grammar", "root ::= \"a\""}}));
    EXPECT_FALSE(accepts(json{{"guided_regex", "a+"}, {"guided_grammar", "root ::= \"a\""}}));
    EXPECT_TRUE(accepts(json{{"response_format", {{"type", "text"}}}, {"guided_regex", "a+"}}));
}

// Wrong JSON types must not be read as a constraint — and must not crash.
TEST(ConstraintValidation, NonStringConstraintFieldsAreIgnored) {
    EXPECT_TRUE(accepts(json{{"guided_regex", 42}}));
    EXPECT_TRUE(accepts(json{{"grammar", json::array({1, 2})}}));
    EXPECT_TRUE(accepts(json{{"response_format", {{"type", "regex"}, {"regex", nullptr}}}}));
    EXPECT_TRUE(accepts(json{{"response_format", "not-an-object"}}));
}

// JSON Schema failure is quieter than the regex one: the engine falls back to any-JSON, so
// the reply still looks right while the requested structure was never enforced.

namespace {
json schema_body(const json& schema) {
    return json{{"response_format", {{"type", "json_schema"}, {"json_schema", {{"schema", schema}}}}}};
}
}  // namespace

TEST(ConstraintValidation, EnforceableSchemasAreAccepted) {
    EXPECT_TRUE(accepts(schema_body(json::parse(R"({"type":"object","properties":{"a":{"type":"string"}}})"))));
    EXPECT_TRUE(accepts(schema_body(json::parse(R"({"type":"string","enum":["a","b"]})"))));
    // A local $ref resolves and must keep working.
    EXPECT_TRUE(accepts(schema_body(json::parse(
        R"({"$defs":{"S":{"type":"string"}},"type":"object","properties":{"a":{"$ref":"#/$defs/S"}}})"))));
}

TEST(ConstraintValidation, UnresolvableRefIsRejected) {
    const std::string msg = rejection_message(schema_body(json::parse(R"({"$ref":"#/definitions/missing"})")));
    EXPECT_NE(msg.find("$ref"), std::string::npos) << "got: " << msg;
}

TEST(ConstraintValidation, NonLocalRefIsRejected) {
    EXPECT_FALSE(accepts(schema_body(json::parse(R"({"$ref":"https://example.com/x.json"})"))));
}

// The 400 names what fired, not "see the server log".
TEST(ConstraintValidation, SchemaRejectionNamesTheReason) {
    std::string msg = rejection_message(schema_body(json::parse(R"({"$ref":"#/definitions/missing"})")));
    EXPECT_NE(msg.find("missing"), std::string::npos) << "got: " << msg;
    msg = rejection_message(schema_body(
        json::parse(R"({"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}})")));
    EXPECT_NE(msg.find("uniqueItems"), std::string::npos) << "got: " << msg;
}

// The FSM entered the anyOf again without reading a character until the worker's stack was gone.
TEST(ConstraintValidation, AnAnyOfThatLeadsBackToItselfIsRejected) {
    const auto refused = [](const char* s) { return rejection_message(schema_body(json::parse(s))); };
    EXPECT_NE(refused(R"({"anyOf":[{"$ref":"#"},{"type":"null"}]})").find("refers back"), std::string::npos);
    EXPECT_NE(refused(R"({"type":"object","properties":{"v":{"$ref":"#/$defs/A"}},"$defs":{
        "A":{"anyOf":[{"$ref":"#/$defs/B"},{"type":"null"}]},"B":{"anyOf":[{"$ref":"#/$defs/A"},{"type":"string"}]}}})")
                  .find("refers back"),
              std::string::npos);
    // A recursion that passes through an object or array reads input on the way.
    EXPECT_TRUE(accepts(schema_body(json::parse(
        R"({"anyOf":[{"type":"null"},{"type":"object","properties":{"next":{"$ref":"#"}},"required":["next"]}]})"))));
}

TEST(ConstraintValidation, SchemaExpansionIsBounded) {
    // 40 defs, each anyOf of the next one twice: 2^40 alternatives.
    json defs = json::object();
    for (int i = 0; i < 40; ++i) {
        const json next = {{"$ref", "#/$defs/D" + std::to_string(i + 1)}};
        defs["D" + std::to_string(i)] = {{"anyOf", {next, next}}};
    }
    defs["D40"] = {{"type", "null"}};
    EXPECT_NE(rejection_message(schema_body({{"$ref", "#/$defs/D0"}, {"$defs", defs}})).find("alternatives"),
              std::string::npos);
    // 40 nested nullable arrays: one copy per type and level was 3^40 nodes; now it is linear.
    json list = {{"type", "string"}}, flagged = list;
    for (int i = 0; i < 40; ++i) {
        list = {{"type", {"array", "null"}}, {"items", list}};
        flagged = {{"type", "array"}, {"nullable", true}, {"items", flagged}};
    }
    EXPECT_TRUE(accepts(schema_body(list)));
    EXPECT_TRUE(accepts(schema_body(flagged)));
    // Each level copies its base into 4 `required` alternatives: 4^12.
    json deep = {{"type", "string"}};
    for (int i = 0; i < 12; ++i) {
        const json alt = {{"required", {"a"}}};
        deep = {{"type", "object"}, {"properties", {{"a", deep}}}, {"anyOf", {alt, alt, alt, alt}}};
    }
    EXPECT_NE(rejection_message(schema_body(deep)).find("nodes"), std::string::npos);
}

// Each of these was answered with 200 and the named part of the schema not applied.
TEST(ConstraintValidation, KeywordsTheParserWouldDropAreRejected) {
    const auto refused = [](const char* s) { return rejection_message(schema_body(json::parse(s))); };
    EXPECT_NE(refused(R"({"$defs":{"A":{"type":"object","properties":{"x":{"type":"string"}}}},
        "allOf":[{"$ref":"#/$defs/A"}],"required":["x"]})"),
              "");
    EXPECT_NE(refused(R"({"$defs":{"A":{"type":"string"}},"$ref":"#/$defs/A","maxLength":3})").find("$ref"),
              std::string::npos);
    EXPECT_NE(refused(R"({"anyOf":[{"type":"string"}],"oneOf":[{"type":"null"}]})").find("oneOf"),
              std::string::npos);
    EXPECT_NE(refused(R"({"type":"object","properties":{"id":{"type":"string"}},"required":["id"],
        "anyOf":[{"properties":{"a":{"type":"string"}}},{"properties":{"b":{"type":"string"}}}]})")
                  .find("anyOf"),
              std::string::npos);
    EXPECT_NE(
        refused(R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a","b"]})").find("'b'"),
        std::string::npos);
    // `type` beside $ref only restates the target, in either order.
    EXPECT_TRUE(accepts(schema_body(json::parse(
        R"({"$defs":{"A":{"type":"object","properties":{"x":{"type":"string"}}}},"$ref":"#/$defs/A","type":"object"})"))));
}

TEST(ConstraintValidation, LeftRecursiveGrammarIsRejected) {
    EXPECT_NE(rejection_message(grammar_body("root ::= root \"a\" | \"b\"")).find("left recursion"),
              std::string::npos);
}

// A pattern the regex engine cannot compile left the string free and answered 200.
TEST(ConstraintValidation, UncompilableSchemaPatternIsRejectedWithItsPattern) {
    const auto with_pattern = [](const std::string& pat) {
        json s = json::parse(R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"]})");
        s["properties"]["a"]["pattern"] = pat;
        return schema_body(s);
    };
    EXPECT_TRUE(accepts(with_pattern("^[0-9]{3}$")));
    const std::string msg = rejection_message(with_pattern("(?=x)abc"));
    EXPECT_NE(msg.find("(?=x)abc"), std::string::npos) << "got: " << msg;
    // Empty language: decode would dead-end on the string's first byte.
    EXPECT_FALSE(accepts(with_pattern("x[^\\s\\S]")));
    // 64 repeats: past the top-level regex's 64-step search bound, still accepted here.
    EXPECT_TRUE(accepts(with_pattern("^[a-f0-9]{128}$")));
    // Nested under $defs and items: the walk covers the whole tree.
    EXPECT_FALSE(accepts(schema_body(json::parse(
        R"({"$defs":{"S":{"type":"string","pattern":"a\\bz"}},"type":"array","items":{"$ref":"#/$defs/S"}})"))));
}

// Tolerances, not failures — turning these into 400s would break working
// clients, so they are pinned as accepted on purpose.
TEST(ConstraintValidation, SchemaTolerancesStayAccepted) {
    // Free-form object: documented to mean json_object.
    EXPECT_TRUE(accepts(schema_body(json::parse(R"({"type":"object"})"))));
    // Unknown type falls back to string rather than failing the parse.
    EXPECT_TRUE(accepts(schema_body(json::parse(R"({"type":"nonsense"})"))));
    // json_schema with no schema member at all carries nothing to validate.
    EXPECT_TRUE(accepts(json{{"response_format", {{"type", "json_schema"}}}}));
    EXPECT_TRUE(accepts(json{{"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "x"}}}}}}));
}

// validate_constraints() is called once, from validate_sampling_params, reached by every
// dialect through parse_chat_request_params. /v1/responses reaches it via a shim that BUILDS
// response_format; asserted here rather than assumed, since a shim that stops (or starts)
// converting before validation would reopen the hole for that dialect only.

TEST(ConstraintValidation, ResponsesDialectSchemaReachesValidation) {
    // What a /v1/responses caller sends: text.format, not response_format.
    json rsp = {{"model", "m"},
                {"input", "hi"},
                {"text", {{"format", {{"type", "json_schema"},
                                      {"name", "r"},
                                      {"schema", json::parse(R"({"$ref":"#/definitions/missing"})")}}}}}};
    const json converted = imp_server::responses::responses_to_openai_body(rsp);
    ASSERT_TRUE(converted.contains("response_format")) << "the shim must produce a response_format";
    EXPECT_FALSE(accepts(converted)) << "an unenforceable schema must not survive the shim";
}

TEST(ConstraintValidation, ResponsesDialectGoodSchemaStillPasses) {
    json rsp = {{"model", "m"},
                {"input", "hi"},
                {"text", {{"format", {{"type", "json_schema"},
                                      {"name", "r"},
                                      {"schema", json::parse(
                                          R"({"type":"object","properties":{"a":{"type":"string"}}})")}}}}}};
    EXPECT_TRUE(accepts(imp_server::responses::responses_to_openai_body(rsp)));
}

// A content part this server cannot read used to fall through parsing in silence: video_url
// (imp has no video path) produced a 200 answering a prompt the model never saw, with no way
// for the caller to tell it apart from a reply that used its input.

namespace {
json parts_body(const json& parts) {
    return json{{"messages", json::array({{{"role", "user"}, {"content", parts}}})}};
}
bool parts_ok(const json& parts) {
    httplib::Response res;
    return validate_content_parts(parts_body(parts), res);
}
}  // namespace

TEST(ContentParts, TextAndImageAreAccepted) {
    EXPECT_TRUE(parts_ok(json::array({{{"type", "text"}, {"text", "hi"}}})));
    EXPECT_TRUE(parts_ok(json::array({{{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AA"}}}}})));
    EXPECT_TRUE(parts_ok(json::array({{{"type", "text"}, {"text", "what is this"}},
                                      {{"type", "image_url"}, {"image_url", {{"url", "x"}}}}})));
}

TEST(ContentParts, UnknownTypeIsRejectedAndNamed) {
    httplib::Response res;
    ASSERT_FALSE(validate_content_parts(
        parts_body(json::array({{{"type", "video_url"}, {"video_url", {{"url", "x"}}}}})), res));
    EXPECT_EQ(res.status, 400);
    EXPECT_NE(res.body.find("video_url"), std::string::npos)
        << "the message must name the part it could not read";
}

// A `video` part of frame URLs passes; without the frame array it is rejected.
TEST(ContentParts, VideoFramesAreAcceptedOnlyAsAnArray) {
    EXPECT_TRUE(parts_ok(
        json::array({{{"type", "video"}, {"video", json::array({"data:a", "data:b"})}, {"fps", 2}}})));
    EXPECT_FALSE(parts_ok(json::array({{{"type", "video"}, {"video", "data:a"}}})));
    EXPECT_FALSE(parts_ok(json::array({{{"type", "video"}}})));
}

// `{"type":"image_url"}` with the object missing took the same silent path.
TEST(ContentParts, ImagePartWithoutTheObjectIsRejected) {
    EXPECT_FALSE(parts_ok(json::array({{{"type", "image_url"}}})));
}

// OpenAI input_audio passes with its object; the bare type or a string payload is rejected.
TEST(ContentParts, InputAudioIsAcceptedOnlyAsAnObject) {
    EXPECT_TRUE(parts_ok(json::array(
        {{{"type", "input_audio"}, {"input_audio", {{"data", "UklGRg=="}, {"format", "wav"}}}}})));
    EXPECT_FALSE(parts_ok(json::array({{{"type", "input_audio"}}})));
    EXPECT_FALSE(parts_ok(json::array({{{"type", "input_audio"}, {"input_audio", "UklGRg=="}}})));
}

TEST(ContentParts, MissingTypeIsRejected) {
    httplib::Response res;
    ASSERT_FALSE(validate_content_parts(parts_body(json::array({{{"text", "hi"}}})), res));
    EXPECT_NE(res.body.find("missing type"), std::string::npos);
}

// A plain string content (the overwhelmingly common shape) must not be touched.
TEST(ContentParts, StringContentIsUntouched) {
    httplib::Response res;
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "plain text"}}})}};
    EXPECT_TRUE(validate_content_parts(body, res));
    // ...and so must a request with no messages at all.
    EXPECT_TRUE(validate_content_parts(json::object(), res));
}

// Later messages are checked too, not just the first.
TEST(ContentParts, EveryMessageIsChecked) {
    json body = {{"messages", json::array({
        {{"role", "user"}, {"content", "fine"}},
        {{"role", "assistant"}, {"content", "also fine"}},
        {{"role", "user"}, {"content", json::array({{{"type", "audio"}, {"audio", "x"}}})}}})}};
    httplib::Response res;
    EXPECT_FALSE(validate_content_parts(body, res));
}

// Same rule in the Anthropic spelling: /v1/messages runs anthropic_to_openai_body first, and
// its block loop has no else, so an unknown block is deleted and validate_content_parts sees
// a clean body. input_audio was 400 on the other two dialects, fell through here.
// The allowlist must be exactly what the converter handles, or a legitimate replay starts
// getting refused; these tests pin both edges.

namespace {
json anth_body(const json& blocks) {
    return json{{"messages", json::array({{{"role", "user"}, {"content", blocks}}})}};
}
bool anth_refused(const json& blocks, std::string& why) {
    return anthropic_unreadable_block(anth_body(blocks), why);
}
}  // namespace

TEST(AnthropicContentBlocks, ConvertibleBlocksAreAccepted) {
    std::string why;
    EXPECT_FALSE(anth_refused(json::array({{{"type", "text"}, {"text", "hi"}}}), why));
    EXPECT_FALSE(anth_refused(
        json::array({{{"type", "image"},
                      {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", "AA"}}}}}),
        why));
    EXPECT_FALSE(anth_refused(
        json::array({{{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://x/y.png"}}}}}), why));
    EXPECT_FALSE(anth_refused(
        json::array({{{"type", "tool_use"}, {"id", "t1"}, {"name", "f"}, {"input", json::object()}}}), why));
    EXPECT_FALSE(
        anth_refused(json::array({{{"type", "tool_result"}, {"tool_use_id", "t1"}, {"content", "42"}}}),
                     why));
    EXPECT_FALSE(anth_refused(json::array({{{"type", "thinking"}, {"thinking", "hm"}}}), why));
    // Carries no input of its own; the converter ignoring it costs nothing.
    EXPECT_FALSE(anth_refused(json::array({{{"type", "redacted_thinking"}, {"data", "zz"}}}), why));
}

TEST(AnthropicContentBlocks, UnknownBlockIsRefusedAndNamed) {
    std::string why;
    ASSERT_TRUE(
        anth_refused(json::array({{{"type", "input_audio"}, {"input_audio", {{"data", "AA"}}}}}), why));
    EXPECT_NE(why.find("input_audio"), std::string::npos)
        << "the message must name the block it could not read";

    why.clear();
    EXPECT_TRUE(
        anth_refused(json::array({{{"type", "document"}, {"source", {{"type", "base64"}, {"data", "x"}}}}}),
                     why));
}

// The image branch drops one level further down: only `base64` and `url`
// sources convert, and any other source pushed nothing at all.
TEST(AnthropicContentBlocks, ImageWithAnUnreadableSourceIsRefused) {
    std::string why;
    ASSERT_TRUE(
        anth_refused(json::array({{{"type", "image"}, {"source", {{"type", "file"}, {"file_id", "f1"}}}}}),
                     why));
    EXPECT_NE(why.find("file"), std::string::npos);

    why.clear();
    EXPECT_TRUE(anth_refused(json::array({{{"type", "image"}}}), why));
}

// tool_result.content may itself be an array; the converter reads only text/image there, so
// accepting tool_result wholesale left it unguarded - an unreadable block leaves the tool
// body empty, telling the model the tool returned nothing.
// The image half also used to count the block rather than the conversion: a file source
// injected an image marker into the prompt with no image following.
TEST(AnthropicContentBlocks, ToolResultInnerBlocksAreChecked) {
    std::string why;
    auto tr = [](const json& inner) {
        return json::array({{{"type", "tool_result"}, {"tool_use_id", "t1"}, {"content", inner}}});
    };

    // The two shapes the converter reads.
    EXPECT_FALSE(anth_refused(tr("42"), why)) << "a plain string result converts whole";
    EXPECT_FALSE(anth_refused(tr(json::array({{{"type", "text"}, {"text", "42"}}})), why));
    EXPECT_FALSE(anth_refused(
        tr(json::array({{{"type", "image"},
                         {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", "AA"}}}}})),
        why));

    // A block the inner loop drops.
    why.clear();
    ASSERT_TRUE(
        anth_refused(tr(json::array({{{"type", "document"}, {"source", {{"type", "base64"}}}}})), why));
    EXPECT_NE(why.find("tool_result"), std::string::npos)
        << "the message must say where the unreadable block was";

    // The image-source hole, one level down.
    why.clear();
    ASSERT_TRUE(anth_refused(
        tr(json::array({{{"type", "image"}, {"source", {{"type", "file"}, {"file_id", "f1"}}}}})), why));
    EXPECT_NE(why.find("tool_result"), std::string::npos);
}

// The system field was outside the walk entirely (keys on "messages"). flatten_system keeps
// only text blocks from an array and returns "" for everything else, so a bare object, a
// number, or an image-carrying array vanished the whole system prompt silently.
TEST(AnthropicContentBlocks, SystemFieldIsChecked) {
    std::string why;
    auto sys = [](const json& v) { return json{{"messages", json::array()}, {"system", v}}; };

    // What flatten_system can actually fold.
    EXPECT_FALSE(anthropic_unreadable_block(sys("you are terse"), why));
    EXPECT_FALSE(anthropic_unreadable_block(sys(json::array({{{"type", "text"}, {"text", "s"}}})), why));
    EXPECT_FALSE(anthropic_unreadable_block(sys(json(nullptr)), why));
    // cache_control rides on a text block and must stay accepted (#1046).
    EXPECT_FALSE(anthropic_unreadable_block(
        sys(json::array({{{"type", "text"}, {"text", "s"}, {"cache_control", {{"type", "ephemeral"}}}}})),
        why));

    // The shapes that folded to "".
    why.clear();
    ASSERT_TRUE(anthropic_unreadable_block(sys(json{{"type", "text"}, {"text", "s"}}), why))
        << "a bare object is not an array, so flatten_system returns \"\"";
    EXPECT_NE(why.find("system"), std::string::npos);
    EXPECT_TRUE(anthropic_unreadable_block(sys(json(42)), why));
    why.clear();
    ASSERT_TRUE(anthropic_unreadable_block(
        sys(json::array({{{"type", "image"}, {"source", {{"type", "base64"}, {"data", "AA"}}}}})), why));
    EXPECT_NE(why.find("image"), std::string::npos);
}

// A LEADING role:system message is folded through flatten_system (leading_system++ consumes
// it regardless), so it carries the system field's narrower allowlist; a system message
// after the first turn is NOT folded and keeps its images via push_user_turn - refusing it
// would be a false refusal.
TEST(AnthropicContentBlocks, LeadingSystemMessageUsesTheSystemAllowlist) {
    const json txt = {{"type", "text"}, {"text", "s"}};
    const json img = {{"type", "image"}, {"source", {{"type", "base64"}, {"data", "AA"}}}};
    const json user = {{"role", "user"}, {"content", "hi"}};
    std::string why;

    // Leading, and unfoldable: refused.
    ASSERT_TRUE(anthropic_unreadable_block(
        json{{"messages", json::array({{{"role", "system"}, {"content", json::array({txt, img})}}, user})}},
        why));

    // Leading and foldable, in both content shapes.
    why.clear();
    EXPECT_FALSE(anthropic_unreadable_block(
        json{{"messages", json::array({{{"role", "system"}, {"content", json::array({txt})}}, user})}}, why));
    EXPECT_FALSE(anthropic_unreadable_block(
        json{{"messages", json::array({{{"role", "system"}, {"content", "be terse"}}, user})}}, why));

    // Not leading: the image survives the transform, so it must not be refused.
    EXPECT_FALSE(anthropic_unreadable_block(
        json{{"messages", json::array({user, {{"role", "system"}, {"content", json::array({txt, img})}}})}},
        why))
        << "a later system message is not folded; refusing it would be a false refusal";
}

TEST(AnthropicContentBlocks, MissingTypeIsRefused) {
    std::string why;
    ASSERT_TRUE(anth_refused(json::array({{{"text", "hi"}}}), why));
    EXPECT_NE(why.find("missing type"), std::string::npos);
}

// The common shapes must be untouched: a plain string body, and no messages.
TEST(AnthropicContentBlocks, StringContentAndEmptyBodyAreUntouched) {
    std::string why;
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "plain text"}}})}};
    EXPECT_FALSE(anthropic_unreadable_block(body, why));
    EXPECT_FALSE(anthropic_unreadable_block(json::object(), why));
}

TEST(AnthropicContentBlocks, EveryMessageIsChecked) {
    json body = {
        {"messages",
         json::array({{{"role", "user"}, {"content", "fine"}},
                      {{"role", "assistant"}, {"content", json::array({{{"type", "text"}, {"text", "ok"}}})}},
                      {{"role", "user"}, {"content", json::array({{{"type", "video"}, {"video", "x"}}})}}})}};
    std::string why;
    EXPECT_TRUE(anthropic_unreadable_block(body, why));
}

// tool_choice naming a tool that isn't in `tools` is self-contradictory, not loose (unlike an
// unenforceable schema, which legitimately degrades to a prompt hint since tools offers
// capabilities, not a promised shape): answering it anyway had the model invent a call to an
// undescribed function.

namespace {
json tool(const std::string& name) {
    return json{{"type", "function"},
                {"function", {{"name", name}, {"parameters", {{"type", "object"}}}}}};
}
bool tc_ok(const json& body) {
    httplib::Response res;
    return validate_tool_choice(body, res);
}
}  // namespace

TEST(ToolChoice, ConsistentRequestsAreAccepted) {
    EXPECT_TRUE(tc_ok(json::object())) << "no tool_choice at all";
    EXPECT_TRUE(tc_ok(json{{"tool_choice", "auto"}}));
    EXPECT_TRUE(tc_ok(json{{"tool_choice", "none"}})) << "satisfiable without tools";
    EXPECT_TRUE(tc_ok(json{{"tool_choice", "required"}, {"tools", json::array({tool("f")})}}));
    EXPECT_TRUE(tc_ok(json{{"tool_choice", {{"type", "function"}, {"function", {{"name", "f"}}}}},
                           {"tools", json::array({tool("g"), tool("f")})}}))
        << "named tool present, not necessarily first";
}

TEST(ToolChoice, RequiredWithoutToolsIsRejected) {
    httplib::Response res;
    ASSERT_FALSE(validate_tool_choice(json{{"tool_choice", "required"}}, res));
    EXPECT_EQ(res.status, 400);
    EXPECT_NE(res.body.find("required"), std::string::npos);

    // An empty array is the same contradiction as none at all.
    EXPECT_FALSE(tc_ok(json{{"tool_choice", "required"}, {"tools", json::array()}}));
}

TEST(ToolChoice, NamedToolMustExistAndIsNamedInTheError) {
    httplib::Response res;
    json body = {{"tool_choice", {{"type", "function"}, {"function", {{"name", "nonexistent"}}}}},
                 {"tools", json::array({tool("f")})}};
    ASSERT_FALSE(validate_tool_choice(body, res));
    EXPECT_NE(res.body.find("nonexistent"), std::string::npos)
        << "the error must name the function that was asked for";
}

TEST(ToolChoice, NamedToolWithNoToolsAtAllIsRejected) {
    EXPECT_FALSE(tc_ok(json{{"tool_choice", {{"type", "function"}, {"function", {{"name", "f"}}}}}}));
}

// B-179: these ran as "auto" with 200; vLLM answers all three with 400 (schema validation, "not found in
// tools"), and a caller who wrote a function choice wanted a call.
TEST(ToolChoice, MalformedShapesAreRejected) {
    const json tools = json::array({tool("f")});
    EXPECT_FALSE(tc_ok(json{{"tool_choice", 42}, {"tools", tools}}));
    EXPECT_FALSE(tc_ok(json{{"tool_choice", {{"type", "function"}}}, {"tools", tools}}))
        << "no function object";
    EXPECT_FALSE(
        tc_ok(json{{"tool_choice", {{"type", "function"}, {"function", {{"name", ""}}}}}, {"tools", tools}}))
        << "empty name";
    // B-179 T-5: any other string ran as "auto".
    EXPECT_FALSE(tc_ok(json{{"tool_choice", "any"}, {"tools", tools}}));
    EXPECT_FALSE(tc_ok(json{{"tool_choice", "bogus"}, {"tools", tools}}));
    for (const char* s : {"auto", "none", "required"})
        EXPECT_TRUE(tc_ok(json{{"tool_choice", s}, {"tools", tools}})) << s;
}

// B-179: a forced name listed twice made the collector drop the constraint (prompt hint, 200).
TEST(ToolChoice, AForcedNameListedTwiceIsRejected) {
    httplib::Response res;
    json body = {{"tool_choice", {{"type", "function"}, {"function", {{"name", "f"}}}}},
                 {"tools", json::array({tool("f"), tool("g"), tool("f")})}};
    ASSERT_FALSE(validate_tool_choice(body, res));
    EXPECT_NE(res.body.find("2 times"), std::string::npos) << res.body;
    EXPECT_TRUE(tc_ok(json{{"tool_choice", "required"}, {"tools", json::array({tool("f"), tool("f")})}}))
        << "only a forced name has to be unique";
}

TEST(ToolChoice, TypedShapesTheServerCannotHonourAreRejected) {
    // Ran as "auto" before: allowed_tools mode "required" on Qwen4 answered in prose, 0/3 calls.
    const json tools = json::array({tool("f")});
    for (const char* t : {"allowed_tools", "custom", "nonsense_value"}) {
        httplib::Response res;
        json body = {{"tool_choice", {{"type", t}}}, {"tools", tools}};
        if (std::string(t) == "allowed_tools")
            body["tool_choice"]["allowed_tools"] = {{"mode", "required"}, {"tools", tools}};
        ASSERT_FALSE(validate_tool_choice(body, res)) << t;
        EXPECT_EQ(res.status, 400);
        EXPECT_NE(res.body.find(t), std::string::npos) << "the error names the type";
    }
}

// tools[] of type custom (OpenAI freeform) reached no consumer: the model never saw them, 200.
TEST(ToolChoice, ToolsOfANonFunctionTypeAreRejected) {
    httplib::Response res;
    json body = {
        {"tools", json::array({tool("f"), json{{"type", "custom"}, {"custom", {{"name", "apply_patch"}}}}})}};
    ASSERT_FALSE(validate_tool_choice(body, res));
    EXPECT_EQ(res.status, 400);
    EXPECT_NE(res.body.find("custom"), std::string::npos);
    EXPECT_TRUE(tc_ok(json{{"tools", json::array({tool("f")})}})) << "function tools without tool_choice";
}

TEST(RequestFields, WrongTypesAndRangesAreRefusedNotSkipped) {
    const auto status = [](const char* text) {
        httplib::Response res;
        return validate_sampling_params(json::parse(text), res, 4) ? 200 : res.status;
    };
    for (const char* bad :
         {R"({"response_format":"json_object"})", R"({"guided_regex":5})", R"({"grammar":{}})",
          R"({"guided_grammar":[]})", R"({"stop":5})", R"({"stop":["a",5]})", R"({"mirostat":1})",
          R"({"priority":2147483648})", R"({"top_k":1e10})", R"({"enable_thinking":"false"})",
          R"({"enable_thinking":0})", R"({"continue_final_message":1})", R"({"reasoning_effort":true})",
          R"({"chat_template_kwargs":[]})", R"({"chat_template_kwargs":{"enable_thinking":"false"}})",
          R"({"cache_prefix_messages":"2"})", R"({"add_generation_prompt":false})"})
        EXPECT_EQ(status(bad), 400) << bad;
    for (
        const char* ok :
        {R"({"response_format":{"type":"json_object"},"stop":"x"})", R"({"stop":["a","b"]})",
         R"({"stop":null})", R"({"stop":[]})", R"({"mirostat":2})", R"({"mirostat":0})",
         R"({"enable_thinking":false,"reasoning_effort":0.5,"chat_template_kwargs":{"enable_thinking":true}})",
         R"({"add_generation_prompt":true})",
         R"({"add_generation_prompt":false,"continue_final_message":true})", R"({"seed":3000000000})",
         R"({"top_p":0})", R"({"priority":-3,"top_k":-1,"repeat_last_n":-1})"})
        EXPECT_EQ(status(ok), 200) << ok;
}
