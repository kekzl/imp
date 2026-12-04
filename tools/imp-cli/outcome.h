#pragma once

// imp-cli exit-status and output rules with no engine in them, so test-core reaches them without a
// model (AUDIT_UNCOVERED C-2, C-3, C-5, C-7): bench averages, end-of-stream vs failed decode, stop
// strings, the interactive chat turn.

#include "imp/error.h"
#include "model/chat_template.h"
#include "model/think_split.h"

#include <algorithm>
#include <cstdint>
#include <optional>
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

// eos or a template stop id: hidden from screen and history.
inline bool is_stop_token(int32_t token, int32_t eos_id, const std::vector<int32_t>& stop_ids) {
    return token == eos_id || std::ranges::find(stop_ids, token) != stop_ids.end();
}

// One interactive chat turn, the one-shot rule (mode_oneshot.cpp): a stop token is hidden but never
// ends the turn, the engine does (next() -> nullopt). Qwen3.6 emits an empty-thought <|im_end|> and
// continues into the answer (C-7). The prefill token passes the same check. Returns the kept ids.
// next(): the next token, nullopt = engine ended / failed. show(id): false = --stop text hit.
template <class Next, class Show>
std::vector<int32_t> run_chat_turn(std::optional<int32_t> prefill_token, int max_steps, int32_t eos_id,
                                   const std::vector<int32_t>& stop_ids, Next next, Show show) {
    std::vector<int32_t> kept;
    const auto take = [&](int32_t token) {
        if (is_stop_token(token, eos_id, stop_ids))
            return true;
        kept.push_back(token);
        return show(token);
    };
    if (prefill_token && !take(*prefill_token))
        return kept;
    for (int step = 0; step < max_steps; step++) {
        const std::optional<int32_t> token = next();
        if (!token || !take(*token))
            break;
    }
    return kept;
}

// The assistant message the next turn resends: reasoning goes to reasoning_content (the server's
// split), so the template decides whether to render it; the built-in families drop it.
inline imp::ChatMessage assistant_history(const std::string& generated) {
    auto [reasoning, content] = imp::extract_reasoning(generated);
    return {.role = "assistant", .content = std::move(content), .reasoning_content = std::move(reasoning)};
}

}  // namespace imp_cli
