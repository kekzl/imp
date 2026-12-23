#pragma once
// The visible text of a /v1/completions reply, one rule for both transports: a leading <think> block and
// Gemma-4 channel headers go, then stop sequences and logprobs apply to what is left.

#include "channel_split.h"
#include "reasoning_split.h"
#include "stream_pipeline.h"
#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace imp::server {

class CompletionText {
public:
    struct Visible {
        std::string text;
        std::vector<imp::stream::TokenSpans::Emit> spans;  // lengths add up to text.size()
    };

    CompletionText(bool strip_think, int32_t channel_open_id, int32_t channel_close_id)
        : strip_(strip_think), channels_(channel_open_id, channel_close_id, -1, /*split=*/false) {}

    // index: the token's output position, which its logprob is stored under.
    Visible feed(std::string piece, int32_t token, int index) {
        if (channels_.active())
            piece = channels_.feed(std::move(piece), token).content;
        if (!strip_)
            return answer_(std::move(piece), index);

        // No chat template, so no injected <think>: raw text streams at once instead of waiting for a
        // </think> that never comes (#760). Only an opener within kScanLimit tokens starts a block.
        buf_ += piece;
        spans_.append(piece.size(), index);
        tokens_++;
        if (!confirmed_)
            confirmed_ = buf_.contains("<think>") || (tokens_ == 1 && piece.empty());

        if (const size_t end = buf_.find("</think>"); end != std::string::npos) {
            strip_ = false;
            std::string after = buf_.substr(end + 8);
            buf_.clear();
            spans_.clear();
            trim_ = true;
            return answer_(std::move(after), index);
        }
        if (confirmed_)
            return {};
        const bool scanning = tokens_ < kScanLimit;
        // Whitespace streams now while the scan goes on: holding it cost the first token one decode step
        // (Qwen4-35B-A3B "\n\n": TTFT 19.8-20.6 -> 16.0-16.6 ms).
        const bool blank = buf_.find_first_not_of("\n\r\t ") == std::string::npos;
        // Hold only while the text could still open a marker, the chat stream's SCAN trade.
        if (scanning && !blank && StreamReasoningSplitter::could_open_marker(buf_))
            return {};
        strip_ = scanning && blank;
        return release_();
    }

    // The text still held when the reply ends; an unclosed block is dropped.
    Visible finish() {
        const size_t before = buf_.size();
        strip_think_block(buf_);
        if (buf_.size() == before)
            return release_();
        // Bytes went: the recorded offsets no longer match, a wrong index is worse than none.
        spans_.clear();
        return whole_(std::exchange(buf_, {}), -1);
    }

private:
    static constexpr int kScanLimit = 8;

    static Visible whole_(std::string text, int index) {
        Visible v;
        if (!text.empty())
            v.spans.push_back({.offset = 0, .length = text.size(), .token_index = index});
        v.text = std::move(text);
        return v;
    }

    // The answer after a block starts at its first visible byte, as strip_think_block leaves it.
    Visible answer_(std::string text, int index) {
        if (trim_) {
            text.erase(0, std::min(text.find_first_not_of("\n\r\t "), text.size()));
            trim_ = text.empty();
        }
        return whole_(std::move(text), index);
    }

    Visible release_() {
        Visible v{.text = std::exchange(buf_, {}), .spans = {}};
        v.spans = spans_.flush(v.text.size());
        spans_.clear();
        return v;
    }

    bool strip_;
    bool confirmed_ = false;
    bool trim_ = false;
    int tokens_ = 0;
    std::string buf_;
    imp::stream::TokenSpans spans_;
    ChannelSplitter channels_;
};

}  // namespace imp::server
