#include "rate_limit.h"

#include "utils.h"

#include <httplib.h>

#include <algorithm>
#include <iterator>
#include <string_view>

std::shared_ptr<QueuedTokenLease> admit_queued_tokens(const std::string& path, httplib::Response& res,
                                                      QueuedTokenGate& gate, int64_t n, int64_t cap) {
    auto lease = reserve_queued_tokens(gate, n, cap);
    if (lease)
        return lease;
    // Same status and types as the --max-concurrent refusal (main.cpp), plus a retry hint.
    send_dialect_error(res, path, 429, "rate_limit_error", "overloaded_error",
                       "Server overloaded, queued prompt tokens over --max-queued-tokens (" +
                           std::to_string(gate.queued()) + " queued + " + std::to_string(n) + " > " +
                           std::to_string(cap) + ")");
    res.set_header("Retry-After", std::to_string(kQueuedTokensRetryAfterSeconds));
    return nullptr;
}

namespace {
constexpr size_t kMaxKeyLen = 64;
constexpr int kWindowSeconds = 60;
// Amortised: one O(map) sweep per this many admissions, not per request.
constexpr int kSweepEvery = 256;
}  // namespace

std::string RateLimiter::key(const std::string& remote_addr, const std::string& xff) const {
    if (xff.empty() || !trusted_proxies.contains(remote_addr))
        return remote_addr;

    // Each trusted proxy appends the peer it saw, so the key is the right-most hop not in
    // trusted_proxies (nginx real_ip_recursive); hops left of it are client-written (S-6).
    // Every hop trusted: the left-most.
    std::string pick;
    size_t end = xff.size();
    for (;;) {
        const size_t comma = (end == 0) ? std::string::npos : xff.rfind(',', end - 1);
        const size_t start = (comma == std::string::npos) ? 0 : comma + 1;
        const std::string_view hop = std::string_view(xff).substr(start, end - start);
        const size_t b = hop.find_first_not_of(" \t");
        if (b != std::string_view::npos) {
            pick = std::string(hop.substr(b, hop.find_last_not_of(" \t") - b + 1));
            if (!trusted_proxies.contains(pick))
                break;
        }
        if (comma == std::string::npos)
            break;
        end = comma;
    }
    if (pick.empty())
        return remote_addr;
    // The value still comes off the wire and becomes a map key that outlives
    // the request.
    if (pick.size() > kMaxKeyLen)
        pick.resize(kMaxKeyLen);
    return pick;
}

bool RateLimiter::allow(const std::string& k, std::chrono::steady_clock::time_point now) {
    if (limit <= 0)
        return true;
    std::lock_guard<std::mutex> lock(mtx_);
    const auto cutoff = now - std::chrono::seconds(kWindowSeconds);

    // The sweep is what keeps this bounded. Before it, only the bucket being
    // asked about was pruned, so every key ever seen stayed for the life of
    // the process - and the client chose the keys.
    if (++sweep_counter_ >= kSweepEvery) {
        sweep_counter_ = 0;
        for (auto it = tracker_.begin(); it != tracker_.end();) {
            auto& v = it->second;
            v.erase(std::remove_if(v.begin(), v.end(), [&](const auto& t) { return t < cutoff; }), v.end());
            it = v.empty() ? tracker_.erase(it) : std::next(it);
        }
    }

    auto& stamps = tracker_[k];
    stamps.erase(std::remove_if(stamps.begin(), stamps.end(), [&](const auto& t) { return t < cutoff; }),
                 stamps.end());
    if (static_cast<int>(stamps.size()) >= limit)
        return false;
    stamps.push_back(now);
    return true;
}

size_t RateLimiter::tracked() {
    std::lock_guard<std::mutex> lock(mtx_);
    return tracker_.size();
}
