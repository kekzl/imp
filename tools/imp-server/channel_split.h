#pragma once
// Gemma-4 channels on a token stream: "<|channel>NAME\nBODY<channel|>ANSWER". The one rule for what is
// reasoning and what is answer, fed per token by the streaming and the non-streaming path.

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

namespace imp::server {

class ChannelSplitter {
public:
    struct Result {
        std::string content;
        std::string reasoning;
    };

    // open_id < 0: not a channel model, feed() passes everything through as content.
    // tool_open_id ends an unclosed thought: a call is never reasoning (-1 = no tools).
    // split = false (reasoning_format none): headers go, every body is content.
    ChannelSplitter(int32_t open_id, int32_t close_id, int32_t tool_open_id, bool split)
        : open_id_(open_id),
          close_id_(close_id),
          tool_open_id_(tool_open_id),
          split_(split && open_id >= 0) {}

    bool active() const { return open_id_ >= 0; }
    bool splits() const { return split_; }
    bool in_reasoning() const { return !in_header_ && channel_ == Channel::REASONING; }
    int reasoning_tokens() const { return reasoning_tokens_; }

    Result feed(std::string piece, int32_t token) {
        if (!active())
            return {.content = std::move(piece), .reasoning = {}};
        if (token == open_id_) {
            in_header_ = true;
            name_.clear();
            return {};
        }
        // Closes the channel or a header without newline (Q5_K_M: "<|channel>thought<channel|>answer").
        if (token == close_id_) {
            in_header_ = false;
            to_content_();
            return {};
        }
        if (tool_open_id_ >= 0 && token == tool_open_id_) {
            in_header_ = false;
            to_content_();
        }
        if (in_header_) {
            name_ += piece;
            const size_t nl = name_.find('\n');
            if (nl == std::string::npos)
                return {};
            piece = name_.substr(nl + 1);
            in_header_ = false;
            open_channel_(name_.substr(0, nl));
            if (piece.empty())
                return {};
        }
        return route_(std::move(piece));
    }

private:
    enum class Channel { CONTENT, REASONING, OTHER };

    void to_content_() {
        channel_ = Channel::CONTENT;
        trim_content_ = trim_content_ || (split_ && !content_started_);
    }

    void open_channel_(const std::string& header) {
        const size_t s = header.find_first_not_of("\n\r\t ");
        const std::string name = s == std::string::npos
                                     ? ""
                                     : header.substr(s, header.find_first_of("\n\r\t ", s) - s);
        if (!split_ || name.empty() || name == "final")
            to_content_();
        else
            channel_ = name == "thought" || name == "analysis" ? Channel::REASONING : Channel::OTHER;
    }

    static bool trim_left_(std::string& s) {
        s.erase(0, std::min(s.find_first_not_of("\n\r\t "), s.size()));
        return !s.empty();
    }

    Result route_(std::string piece) {
        Result r;
        if (channel_ == Channel::OTHER)
            return r;
        if (channel_ == Channel::REASONING) {
            reasoning_tokens_++;
            reasoning_started_ = reasoning_started_ || trim_left_(piece);
            r.reasoning = std::move(piece);
            return r;
        }
        if (trim_content_ && trim_left_(piece))
            trim_content_ = false;
        content_started_ = content_started_ || !piece.empty();
        r.content = std::move(piece);
        return r;
    }

    int32_t open_id_;
    int32_t close_id_;
    int32_t tool_open_id_;
    bool split_;
    Channel channel_ = Channel::CONTENT;
    bool in_header_ = false;
    bool trim_content_ = false;  // the answer after a channel starts at its first visible byte
    bool content_started_ = false;
    bool reasoning_started_ = false;
    int reasoning_tokens_ = 0;
    std::string name_;
};

}  // namespace imp::server
