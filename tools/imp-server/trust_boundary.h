#pragma once

// What a web page or an unauthenticated peer may make the server do (AUDIT_SURFACES S-3, S-4).
// Header-only and pure so the CPU lane tests every decision without the server TU.

#include "model_name_policy.h"

#include <arpa/inet.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace imp_server {

inline std::string ascii_lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
    return out;
}

// "Host: [::1]:8080" -> "::1", "localhost:8080" -> "localhost", "a.example." -> "a.example".
inline std::string host_name_of(std::string_view host_header) {
    std::string_view h = host_header;
    if (!h.empty() && h.front() == '[') {
        const size_t close = h.find(']');
        h = close == std::string_view::npos ? h.substr(1) : h.substr(1, close - 1);
    } else if (const size_t colon = h.rfind(':'); colon != std::string_view::npos && h.find(':') == colon) {
        h = h.substr(0, colon);  // one colon = port; more = a bare IPv6 literal
    }
    while (!h.empty() && h.back() == '.')
        h.remove_suffix(1);
    return ascii_lower(h);
}

// localhost, *.localhost (RFC 6761 resolves them locally), 127.0.0.0/8, ::1.
inline bool is_loopback_name(const std::string& name) {
    if (name == "localhost" || (name.size() > 10 && name.ends_with(".localhost")))
        return true;
    unsigned char v4[4];
    if (inet_pton(AF_INET, name.c_str(), v4) == 1)
        return v4[0] == 127;
    unsigned char v6[16];
    if (inet_pton(AF_INET6, name.c_str(), v6) == 1) {
        static constexpr unsigned char kLoop[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
        return std::equal(v6, v6 + 16, kLoop);
    }
    return false;
}

// --allowed-hosts default: a loopback bind accepts loopback names only (DNS rebinding, S-3); a wider
// bind accepts any Host (the operator put a proxy or --api-key in front). Explicit list wins.
inline std::vector<std::string> default_allowed_hosts(const std::string& bind_addr,
                                                      const std::vector<std::string>& flag) {
    if (!flag.empty() || is_loopback_name(host_name_of(bind_addr)))
        return flag;
    return {"*"};
}

// Host header check: empty (HTTP/1.0), loopback, the bind address, or a listed name ("*" = any).
inline bool host_allowed(const std::string& host_header, const std::string& bind_addr,
                         const std::vector<std::string>& allowed) {
    const std::string name = host_name_of(host_header);
    if (name.empty() || is_loopback_name(name) || name == host_name_of(bind_addr))
        return true;
    for (const std::string& a : allowed)
        if (a == "*" || host_name_of(a) == name)
            return true;
    return false;
}

inline bool is_state_changing_method(const std::string& m) {
    return m == "POST" || m == "PUT" || m == "DELETE" || m == "PATCH";
}

// A browser sends Origin on every non-GET request. Refused unless same-origin (authority == Host)
// or listed in --cors-origins ("*" = any); no Origin = not a browser page, allowed.
inline bool origin_allowed(const std::string& method, const std::string& origin,
                           const std::string& host_header, const std::vector<std::string>& cors_origins) {
    if (origin.empty() || !is_state_changing_method(method))
        return true;
    for (const std::string& o : cors_origins)
        if (o == "*" || o == origin)
            return true;
    const size_t sep = origin.find("://");
    if (sep == std::string::npos || host_header.empty())
        return false;  // "null" (file://, sandboxed iframe) is never same-origin
    return ascii_lower(std::string_view(origin).substr(sep + 3)) == ascii_lower(host_header);
}

// /admin/* takes JSON or no body: a form or text/plain body is a cross-site "simple" request.
inline bool admin_content_type_ok(const std::string& content_type) {
    if (content_type.empty())
        return true;
    const std::string mime = ascii_lower(content_type.substr(0, content_type.find(';')));
    const size_t b = mime.find_first_not_of(" \t");
    const size_t e = mime.find_last_not_of(" \t");
    return b != std::string::npos && mime.substr(b, e - b + 1) == "application/json";
}

// /admin/lora/load `path` (S-4): relative = under lora_dir; must stay inside it after symlinks, and
// so must a directory's adapter_model.safetensors. "" = allowed, else the refusal. Opens nothing.
inline std::string lora_path_refusal(const std::string& lora_dir, const std::string& path) {
    namespace fs = std::filesystem;
    if (lora_dir.empty())
        return "runtime LoRA loading is off: start the server with --lora-dir (or --models-dir)";
    const fs::path p = fs::path(path).is_absolute() ? fs::path(path) : fs::path(lora_dir) / path;
    std::error_code ec;
    const bool dir = fs::is_directory(p, ec);
    if (!path_within(lora_dir, p) || (dir && !path_within(lora_dir, p / "adapter_model.safetensors")))
        return "'path' must lie inside the server's LoRA directory (--lora-dir)";
    return {};
}

}  // namespace imp_server
