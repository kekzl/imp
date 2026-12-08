#pragma once

// Timing tail of the one summary line every generation request logs, all endpoints:
// "ttft=, queue=, prefill=, cached=, client_id=". prefill = ttft - queue: imp samples the first
// token from the prefill's last logits. A negative input (never measured) drops its field.
// The client id is the caller's X-Request-Id, so a client joins its own call to this line.

#include <cstdio>
#include <string>
#include <string_view>

namespace imp_server {

[[nodiscard]] inline std::string request_timing_fields(double ttft_ms, double queue_ms, int cached_tokens,
                                                       std::string_view client_id) {
    std::string out;
    char buf[64];
    const auto add = [&](const char* key, double ms) {
        if (ms < 0.0)
            return;
        std::snprintf(buf, sizeof(buf), "%s%s=%.1f ms", out.empty() ? "" : ", ", key, ms);
        out += buf;
    };
    add("ttft", ttft_ms);
    add("queue", queue_ms);
    if (ttft_ms >= 0.0 && queue_ms >= 0.0 && ttft_ms >= queue_ms)
        add("prefill", ttft_ms - queue_ms);
    std::snprintf(buf, sizeof(buf), "%scached=%d", out.empty() ? "" : ", ",
                  cached_tokens < 0 ? 0 : cached_tokens);
    out += buf;
    if (!client_id.empty()) {
        out += ", client_id=";
        out += client_id;
    }
    return out;
}

}  // namespace imp_server
