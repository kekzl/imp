// Error answers in the OpenAI and the Anthropic dialect (declared in utils.h).

#include "utils.h"

#include <httplib.h>

#include <string>
#include <string_view>

void send_json_error(httplib::Response& res, int status, const char* type, const std::string& message,
                     const char* param, const char* code) {
    json e = {{"message", message}, {"type", type}};
    add_error_param_code(e, param, code);
    json err = {{"error", std::move(e)}};
    res.status = status;
    res.set_content(dump_safe(err), "application/json");
}

bool is_anthropic_path(const std::string& path) { return path.starts_with("/v1/messages"); }

void send_anthropic_error(httplib::Response& res, int status, const char* type, const std::string& message,
                          const std::string& request_id, const char* param, const char* code) {
    json e = {{"type", type}, {"message", message}};
    add_error_param_code(e, param, code);
    json err = {{"type", "error"}, {"error", std::move(e)}};
    if (!request_id.empty()) {
        err["request_id"] = request_id;
        if (!res.has_header("request-id"))  // set_header appends a second line
            res.set_header("request-id", request_id);
    }
    res.status = status;
    res.set_content(dump_safe(err), "application/json");
}

const char* anthropic_error_type_for(std::string_view openai_type, int status) {
    // Anthropic's complete set. A type already in it passes through; the two
    // this server invented do not (#1556).
    static constexpr const char* kAnthropicTypes[] = {"invalid_request_error", "authentication_error",
                                                      "billing_error",         "permission_error",
                                                      "not_found_error",       "request_too_large",
                                                      "rate_limit_error",      "api_error",
                                                      "overloaded_error",      "timeout_error"};
    for (const char* t : kAnthropicTypes)
        if (openai_type == t)
            return t;
    if (openai_type == "capacity_error")
        return "overloaded_error";
    if (openai_type == "server_error")
        return "api_error";
    return status >= 500 ? "api_error" : "invalid_request_error";
}

void forward_as_anthropic_error(const httplib::Response& src, httplib::Response& res,
                                const std::string& request_id) {
    json inner;
    try {
        inner = json::parse(src.body).value("error", json::object());
    } catch (...) {
        inner = json::object();
    }
    const std::string msg = inner.value("message", src.body.empty() ? "unknown" : src.body);
    const std::string oai_type = inner.value("type", "");
    json e = {{"type", anthropic_error_type_for(oai_type, src.status)}, {"message", msg}};
    if (inner.contains("code") && !inner["code"].is_null())
        e["code"] = inner["code"];
    if (inner.contains("param") && !inner["param"].is_null())
        e["param"] = inner["param"];
    json out = {{"type", "error"}, {"error", std::move(e)}, {"request_id", request_id}};
    res.status = src.status;
    if (&src != &res && src.has_header("Retry-After"))
        res.set_header("Retry-After", src.get_header_value("Retry-After"));
    res.set_content(dump_safe(out), "application/json");
}

void send_dialect_error(httplib::Response& res, const std::string& path, int status, const char* openai_type,
                        const char* anthropic_type, const std::string& message,
                        const std::string& request_id) {
    if (is_anthropic_path(path)) {
        send_anthropic_error(res, status, anthropic_type, message, request_id);
        return;
    }
    if (!request_id.empty())
        res.set_header("request-id", request_id);
    send_json_error(res, status, openai_type, message);
}
