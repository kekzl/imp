#pragma once

// imp-cli exit-status and output rules with no engine in them, so test-core reaches them without a
// model (AUDIT_UNCOVERED C-2, C-3, C-5): bench averages, end-of-stream vs failed decode, stop strings.

#include "imp/error.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace imp_cli {

// imp_decode_step ends a stream with IMP_ERROR_INTERNAL and the request cleared (imp_api.cpp);
// any other code (CAPACITY, CANCELLED, CUDA, ...) or INTERNAL with the request still open failed.
inline bool decode_stopped_normally(ImpError err, bool request_cleared) {
    return err == IMP_ERROR_INTERNAL && request_cleared;
}

struct BenchAverage {
    double avg_ms = 0;
    double tok_s = 0;
};

// Divides by the reps that ran, not the reps asked for; 0 reps or 0 ms gives zeros, never nan.
inline BenchAverage bench_average(double total_ms, int reps_done, int tokens) {
    BenchAverage a;
    if (reps_done <= 0)
        return a;
    a.avg_ms = total_ms / reps_done;
    a.tok_s = a.avg_ms > 0 ? tokens / (a.avg_ms / 1000.0) : 0;
    return a;
}

// --stop over the visible text, the imp-server contract: the stop string and all after it are never
// printed. The last (longest stop - 1) bytes are held back until they cannot start a match.
class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto& s : stops_)
            hold_ = std::max(hold_, s.empty() ? size_t{0} : s.size() - 1);
    }

    // Appends one visible piece; returns the bytes now safe to print.
    std::string feed(const std::string& piece) {
        if (stopped_)
            return {};
        const size_t scan_from = text_.size() > hold_ ? text_.size() - hold_ : 0;
        text_ += piece;
        size_t cut = std::string::npos;
        for (const auto& s : stops_)
            if (!s.empty())
                cut = std::min(cut, text_.find(s, scan_from));
        if (cut != std::string::npos) {
            text_.resize(cut);
            stopped_ = true;
            return take_(text_.size());
        }
        return take_(text_.size() > hold_ ? text_.size() - hold_ : 0);
    }

    // End of stream: the held-back tail.
    std::string flush() { return take_(text_.size()); }

    bool stopped() const { return stopped_; }
    // Everything visible so far, cut before the stop string.
    const std::string& text() const { return text_; }

private:
    std::string take_(size_t end) {
        if (end <= emitted_)
            return {};
        std::string out = text_.substr(emitted_, end - emitted_);
        emitted_ = end;
        return out;
    }

    std::vector<std::string> stops_;
    size_t hold_ = 0;
    std::string text_;
    size_t emitted_ = 0;
    bool stopped_ = false;
};

}  // namespace imp_cli
