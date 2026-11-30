// Bearer auth in main.cpp's pre-routing handler had NO test (mock_server has no auth); an
// auth-bypass regression or a reintroduced early-out timing leak would ship silently.
// bearer_token_matches() (utils.cpp) was extracted so it could be tested here, on the CPU, in
// CI. Timing property is structurally enforced by the no-early-out implementation, not these
// accept/reject assertions.

#include <gtest/gtest.h>
#include "cors.h"
#include "trust_boundary.h"
#include "utils.h"

#include <string>
#include <vector>

TEST(BearerAuth, AcceptsCorrectToken) {
    EXPECT_TRUE(bearer_token_matches("Bearer secret123", "secret123"));
}

TEST(BearerAuth, RejectsWrongToken) {
    EXPECT_FALSE(bearer_token_matches("Bearer wrong", "secret123"));
}

TEST(BearerAuth, RejectsMissingBearerPrefix) {
    EXPECT_FALSE(bearer_token_matches("secret123", "secret123"));        // no "Bearer "
    EXPECT_FALSE(bearer_token_matches("Token secret123", "secret123"));  // wrong scheme
    EXPECT_FALSE(bearer_token_matches("bearer secret123", "secret123")); // case-sensitive
}

TEST(BearerAuth, RejectsEmptyHeader) {
    EXPECT_FALSE(bearer_token_matches("", "secret123"));
}

TEST(BearerAuth, RejectsCorrectPrefixWrongSuffix) {
    // A prefix match must not pass — the whole token has to match.
    EXPECT_FALSE(bearer_token_matches("Bearer secret12", "secret123"));   // truncated
    EXPECT_FALSE(bearer_token_matches("Bearer secret1234", "secret123")); // extra char
}

TEST(BearerAuth, RejectsLeadingMatchOnly) {
    // Differ only in the first byte after "Bearer " — exercises the no-early-out
    // path (the whole length is still compared).
    EXPECT_FALSE(bearer_token_matches("Bearer Xecret123", "secret123"));
}

TEST(BearerAuth, EmptyApiKeyMatchesBareBearer) {
    // Documents the edge: with an empty configured key the expected string is
    // exactly "Bearer ". (In main.cpp the empty-key case is guarded earlier so
    // auth is not enforced at all; this just pins the function's own contract.)
    EXPECT_TRUE(bearer_token_matches("Bearer ", ""));
    EXPECT_FALSE(bearer_token_matches("Bearer x", ""));
}

TEST(BearerAuth, HandlesLongTokens) {
    std::string key(4096, 'k');
    EXPECT_TRUE(bearer_token_matches("Bearer " + key, key));
    std::string almost = key;
    almost.back() = 'x';
    EXPECT_FALSE(bearer_token_matches("Bearer " + almost, key));
}

// audit F4: /v1/messages must accept the Anthropic `x-api-key` header (raw key,
// no "Bearer " prefix) as well as OpenAI-style Bearer auth — a Bearer-only check
// 401s the official Anthropic SDK. api_key_matches() accepts either.
TEST(ApiKeyAuth, AcceptsBearerHeader) {
    EXPECT_TRUE(api_key_matches("Bearer secret123", "", "secret123"));
}
TEST(ApiKeyAuth, AcceptsXApiKeyHeader) {
    EXPECT_TRUE(api_key_matches("", "secret123", "secret123"));
}
TEST(ApiKeyAuth, AcceptsEitherWhenBothPresent) {
    EXPECT_TRUE(api_key_matches("Bearer secret123", "wrong", "secret123"));
    EXPECT_TRUE(api_key_matches("Bearer wrong", "secret123", "secret123"));
}
TEST(ApiKeyAuth, RejectsWhenNeitherMatches) {
    EXPECT_FALSE(api_key_matches("Bearer wrong", "alsowrong", "secret123"));
    EXPECT_FALSE(api_key_matches("", "", "secret123"));
}
TEST(ApiKeyAuth, EmptyXApiKeyDoesNotMatchNonEmptyConfiguredKey) {
    // An absent x-api-key must never match by accident.
    EXPECT_FALSE(api_key_matches("", "", "secret123"));
}

// --cors-origins (#2402): default sends no CORS headers; exact match echoes; "*" restores any.
TEST(CorsOrigins, DefaultAllowsNoOrigin) {
    const auto none = parse_cors_origins("");
    EXPECT_TRUE(none.empty());
    EXPECT_EQ(cors_allow_origin(none, "https://a.example"), "");
    EXPECT_EQ(cors_allow_origin(none, ""), "");
}

TEST(CorsOrigins, ExactMatchEchoesOrigin) {
    const auto list = parse_cors_origins(" https://a.example , http://localhost:3000,,");
    ASSERT_EQ(list, (std::vector<std::string>{"https://a.example", "http://localhost:3000"}));
    EXPECT_EQ(cors_allow_origin(list, "https://a.example"), "https://a.example");
    EXPECT_EQ(cors_allow_origin(list, "http://localhost:3000"), "http://localhost:3000");
    EXPECT_EQ(cors_allow_origin(list, "https://b.example"), "");
    EXPECT_EQ(cors_allow_origin(list, "https://a.example.evil"), "");
    EXPECT_EQ(cors_allow_origin(list, "HTTPS://A.EXAMPLE"), "");
    EXPECT_EQ(cors_allow_origin(list, ""), "");
}

TEST(CorsOrigins, WildcardAllowsAny) {
    const auto list = parse_cors_origins("*");
    EXPECT_EQ(cors_allow_origin(list, "https://b.example"), "*");
    EXPECT_EQ(cors_allow_origin(list, ""), "*");
    EXPECT_EQ(cors_allow_origin(parse_cors_origins("https://a.example,*"), "https://c.example"), "*");
}

// AUDIT_SURFACES S-3: Host (DNS rebinding), Origin (cross-site POST), /admin Content-Type.
using imp_server::admin_content_type_ok;
using imp_server::default_allowed_hosts;
using imp_server::host_allowed;
using imp_server::origin_allowed;

TEST(TrustBoundary, LoopbackBindAcceptsOnlyLoopbackHosts) {
    const auto allowed = default_allowed_hosts("127.0.0.1", {});
    EXPECT_TRUE(allowed.empty());
    for (const char* h : {"127.0.0.1:8080", "localhost:8080", "LOCALHOST", "[::1]:8080", "127.1.2.3",
                          "a.localhost:1", "localhost.", ""})
        EXPECT_TRUE(host_allowed(h, "127.0.0.1", allowed)) << h;
    for (const char* h : {"evil.example", "evil.example:8080", "localhost.evil.example", "128.0.0.1:8080",
                          "[::2]:8080", "0.0.0.0:8080", "127.0.0.1.evil.example"})
        EXPECT_FALSE(host_allowed(h, "127.0.0.1", allowed)) << h;
}

TEST(TrustBoundary, AllowedHostsAddNamesAndWiderBindAllowsAny) {
    const auto listed = default_allowed_hosts("127.0.0.1", parse_cors_origins("imp.example, Box.Lan"));
    EXPECT_TRUE(host_allowed("imp.example:443", "127.0.0.1", listed));
    EXPECT_TRUE(host_allowed("box.lan", "127.0.0.1", listed));
    EXPECT_FALSE(host_allowed("evil.example", "127.0.0.1", listed));
    EXPECT_TRUE(host_allowed("evil.example", "0.0.0.0", default_allowed_hosts("0.0.0.0", {})));
    EXPECT_TRUE(host_allowed("evil.example", "::", default_allowed_hosts("::", {})));
    EXPECT_TRUE(host_allowed("anything", "127.0.0.1", default_allowed_hosts("127.0.0.1", {"*"})));
    // A wide bind with an explicit list checks it; the bind address itself always passes.
    const auto wide = default_allowed_hosts("192.168.1.5", {"imp.lan"});
    EXPECT_TRUE(host_allowed("192.168.1.5:8080", "192.168.1.5", wide));
    EXPECT_TRUE(host_allowed("imp.lan", "192.168.1.5", wide));
    EXPECT_FALSE(host_allowed("evil.example", "192.168.1.5", wide));
}

TEST(TrustBoundary, CrossOriginStateChangeRefused) {
    const std::vector<std::string> none;
    EXPECT_FALSE(origin_allowed("POST", "https://evil.example", "127.0.0.1:8080", none));
    EXPECT_FALSE(origin_allowed("DELETE", "http://127.0.0.1:9999", "127.0.0.1:8080", none));
    EXPECT_FALSE(origin_allowed("POST", "null", "127.0.0.1:8080", none));
    EXPECT_FALSE(origin_allowed("POST", "http://127.0.0.1:8080", "", none));
    // Same origin (the built-in web UI), no Origin (curl, SDKs), reads, and listed origins pass.
    EXPECT_TRUE(origin_allowed("POST", "http://127.0.0.1:8080", "127.0.0.1:8080", none));
    EXPECT_TRUE(origin_allowed("POST", "http://LocalHost:8080", "localhost:8080", none));
    EXPECT_TRUE(origin_allowed("POST", "", "127.0.0.1:8080", none));
    EXPECT_TRUE(origin_allowed("GET", "https://evil.example", "127.0.0.1:8080", none));
    EXPECT_TRUE(origin_allowed("POST", "https://a.example", "127.0.0.1:8080", {"https://a.example"}));
    EXPECT_TRUE(origin_allowed("POST", "null", "127.0.0.1:8080", {"null"}));
    EXPECT_TRUE(origin_allowed("POST", "https://evil.example", "127.0.0.1:8080", {"*"}));
}

TEST(TrustBoundary, AdminTakesJsonOrNoBody) {
    EXPECT_TRUE(admin_content_type_ok(""));
    EXPECT_TRUE(admin_content_type_ok("application/json"));
    EXPECT_TRUE(admin_content_type_ok("Application/JSON; charset=utf-8"));
    EXPECT_FALSE(admin_content_type_ok("text/plain;charset=UTF-8"));
    EXPECT_FALSE(admin_content_type_ok("application/x-www-form-urlencoded"));
    EXPECT_FALSE(admin_content_type_ok("multipart/form-data; boundary=x"));
}
