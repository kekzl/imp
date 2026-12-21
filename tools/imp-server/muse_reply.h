#pragma once

// Muse Glimmer reply demux, shared by the streaming and non-streaming paths of every API. The model
// writes messages `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>`, the first one without
// "<|start|>assistant" (the generation prompt ends there). RECIPIENT self = reasoning, user and
// commentary = content, any other = a tool call. Markers are matched by token id, headers held until
// they are complete: neither ever reaches the client.

#include "tool_call.h"
#include "tool_stream_filter.h"
#include "utils.h"

#include <atomic>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace imp::server {

class MuseReplyFilter {
public:
    using Segment = StreamToolCallFilter::Segment;
    using Result = StreamToolCallFilter::Result;

    // prompt: the request's input ids; its last message says where the reply starts (inside a header,
    // or inside an opened / continued message). tools: the request offers tools, else a tool message
    // is content.
    MuseReplyFilter(const imp::Tokenizer& tok, std::span<const int32_t> prompt, bool tools);

    // A protocol marker: no text, and it ends any half character before it.
    [[nodiscard]] bool is_marker(int32_t token) const {
        return token >= 0 && (token == start_ || token == message_ || token == eom_);
    }
    // One generated token with its decoded text, in stream order: REASONING, TEXT and CALL segments.
    Result feed(int32_t token, const std::string& piece);
    // End of the stream. finish "stop": an unclosed call is parsed whole; anything else (max_tokens):
    // its closed parameters only.
    Result finish(const char* finish);
    [[nodiscard]] int reasoning_tokens() const { return reasoning_tokens_; }

private:
    enum class Body : uint8_t { HEADER, REASONING, VISIBLE, TOOL, DROPPED };

    void open_message(std::string_view recipient);
    void read_header(bool complete, Result& out);
    void emit(std::string text, Result& out);
    void close_message(bool truncated, Result& out);

    int32_t start_ = -1, message_ = -1, eom_ = -1;
    bool tools_;
    Body body_ = Body::HEADER;
    bool verbatim_ = false;      // VISIBLE: addressed to the user, never scanned for calls
    bool message_text_ = false;  // this message has emitted text
    bool any_reasoning_ = false, any_content_ = false;
    int reasoning_tokens_ = 0;
    std::string header_;
    StreamToolCallFilter calls_{imp::ChatTemplateFamily::MUSE};
};

// The non-streaming reply: every token fed through the filter above, segments joined.
struct MuseReply {
    MuseReply(const imp::Tokenizer& tok, std::span<const int32_t> prompt, bool tools)
        : filter(tok, prompt, tools) {}

    MuseReplyFilter filter;
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> calls;

    void feed(int32_t token, const std::string& raw_piece);
    void finish(const char* reason) { add(filter.finish(reason)); }
    // The calls with their ids, as parse_tool_calls_at_finish returns them. "stop" becomes "tool_calls";
    // a reply cut by max_tokens stays "length", as on the stream.
    TurnToolCalls take_calls(const std::string& text, const char* finish, std::atomic<int>& next_id);

private:
    void add(MuseReplyFilter::Result segments);
    Utf8Stitch stitch_;
};

}  // namespace imp::server
