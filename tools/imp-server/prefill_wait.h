#pragma once

// What embeddings, rerank and decide share: they submit prefill-only requests and wait for each one's last
// event. The worker drops what nobody waits for any more.

#include "batching_engine.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <vector>

enum class PrefillWait { Done, TimedOut, ClientGone };

// client_gone (may be empty) is a socket poll: asked every 500 ms.
inline PrefillWait await_last_event(ServerRequest& sr, const std::function<bool()>& client_gone,
                                    std::chrono::milliseconds timeout = std::chrono::minutes(5)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    TokenEvent ev{};
    for (;;) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0)
            return PrefillWait::TimedOut;
        if (sr.pop_token(ev, static_cast<int>(std::min<long long>(left.count(), 500)))) {
            if (ev.is_last)
                return PrefillWait::Done;
        } else if (client_gone && client_gone()) {
            return PrefillWait::ClientGone;
        }
    }
}

// Handler exit cancels every submitted request whose last event was not collected.
struct SubmittedRequests {
    std::vector<std::shared_ptr<ServerRequest>> reqs;
    SubmittedRequests() = default;
    ~SubmittedRequests() {
        for (const auto& r : reqs)
            r->leave();
    }
    SubmittedRequests(const SubmittedRequests&) = delete;
    SubmittedRequests& operator=(const SubmittedRequests&) = delete;
};
