#pragma once

// Joint draft verifies against plain batched decode, by measured tokens per second. Host only
// (tests/test_joint_econ.cpp).

#include <array>
#include <cstddef>
#include <cstdint>

namespace imp {

class JointEcon {
public:
    static constexpr int kMaxRequests = 6;
    // Tokens per request in one window: judged joint, first plain price, plain after a lost window.
    static constexpr int kJointWindow = 48, kPlainProbe = 16, kPlainAfterLoss = 128;

    struct Step {
        uint64_t batch = 0;    // the requests of the step, order-independent
        int n = 0;             // how many
        long long tokens = 0;  // their output tokens so far
        int ctx = 0;           // longest context of them
        double now_ms = 0.0;
    };

    // Whether this step verifies jointly. Joint until a window of kJointWindow tokens per request closes;
    // without a plain price for n requests kPlainProbe plain tokens follow, a slower window hands over to
    // kPlainAfterLoss.
    [[nodiscard]] bool joint_now(const Step& s) {
        if (s.n < 1 || s.n > kMaxRequests)
            return false;
        if (!open_ || s.batch != batch_) {
            if (s.batch != batch_)
                plain_target_ = 0;
            open_window_(s);
        }
        const long long got = s.tokens - tokens0_;
        const double ms = s.now_ms - t0_ms_;
        Price& plain = plain_[static_cast<size_t>(s.n)];
        if (plain_target_ > 0) {
            if (got < static_cast<long long>(plain_target_) * s.n)
                return false;
            if (ms > 0.0)
                plain = {.tok_per_ms = static_cast<double>(got) / ms, .ctx = s.ctx};
            plain_target_ = 0;
            open_window_(s);
            return true;
        }
        if (got < static_cast<long long>(kJointWindow) * s.n || ms <= 0.0)
            return true;
        const bool priced = plain.tok_per_ms > 0.0 && s.ctx <= (2 * plain.ctx) + 4096;
        if (!priced)
            plain_target_ = kPlainProbe;
        else if (static_cast<double>(got) / ms < plain.tok_per_ms)
            plain_target_ = kPlainAfterLoss;
        open_window_(s);
        return plain_target_ == 0;
    }

    // The running window holds time that belongs to neither side (a prefill, a graph capture): start it over.
    void disturb() { open_ = false; }

private:
    struct Price {
        double tok_per_ms = 0.0;
        int ctx = 0;
    };
    void open_window_(const Step& s) {
        open_ = true;
        batch_ = s.batch;
        tokens0_ = s.tokens;
        t0_ms_ = s.now_ms;
    }

    std::array<Price, kMaxRequests + 1> plain_{};
    bool open_ = false;
    uint64_t batch_ = 0;
    long long tokens0_ = 0;
    double t0_ms_ = 0.0;
    int plain_target_ = 0;  // > 0: plain decode until that many tokens per request
};

}  // namespace imp
