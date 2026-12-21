#include "muse_reply.h"

#include "model/tokenizer.h"

#include <algorithm>
#include <utility>

namespace imp::server {

namespace {

constexpr std::string_view kTo = "to=";
constexpr std::string_view kSpace = " \t\r\n";
constexpr size_t kMaxRecipient = 256;

// The roles a header can name; everything but the assistant is a turn the model made up.
constexpr std::string_view kRoles[] = {"assistant", "user", "system", "developer", "tool"};

struct Header {
    enum class State : uint8_t { PARTIAL, COMPLETE, NONE } state = State::PARTIAL;
    bool foreign = false;        // another role's turn
    std::string_view recipient;  // empty = none named
    std::string_view rest;       // text behind the header, or all of it for NONE
};

// `[role] [to=RECIPIENT]`. Without its <|message|> a header ends where text follows that cannot belong
// to it; `complete` = the marker came.
Header parse_header(std::string_view h, bool complete) {
    Header r;
    h.remove_prefix(std::min(h.find_first_not_of(kSpace), h.size()));
    for (const std::string_view role : kRoles) {
        if (h.size() < role.size() && role.starts_with(h)) {
            r.state = complete ? Header::State::COMPLETE : Header::State::PARTIAL;
            return r;
        }
        if (!h.starts_with(role))
            continue;
        const std::string_view after = h.substr(role.size());
        if (role == kRoles[0]) {
            h = after;
            break;
        }
        if (after.empty() || kSpace.contains(after[0])) {
            r.foreign = true;
            r.state = complete ? Header::State::COMPLETE : Header::State::PARTIAL;
            return r;
        }
    }
    h.remove_prefix(std::min(h.find_first_not_of(kSpace), h.size()));
    if (h.size() < kTo.size() ? !kTo.starts_with(h) : !h.starts_with(kTo)) {
        r.state = Header::State::NONE;
        r.rest = h;
        return r;
    }
    if (h.size() >= kTo.size()) {
        h.remove_prefix(kTo.size());
        r.recipient = h.substr(0, h.find_first_of(kSpace));
        h.remove_prefix(r.recipient.size());
        const size_t body = h.find_first_not_of(kSpace);
        if (body != std::string_view::npos || r.recipient.size() > kMaxRecipient) {
            r.rest = body == std::string_view::npos ? h : h.substr(body);
            complete = true;
        }
    }
    r.state = complete ? Header::State::COMPLETE : Header::State::PARTIAL;
    return r;
}

}  // namespace

MuseReplyFilter::MuseReplyFilter(const imp::Tokenizer& tok, std::span<const int32_t> prompt, bool tools)
    : start_(tok.find_token("<|start|>")),
      message_(tok.find_token("<|message|>")),
      eom_(tok.find_token("<|eom|>")),
      tools_(tools) {
    const auto last = std::find(prompt.rbegin(), prompt.rend(), start_);
    if (last == prompt.rend()) {  // a prompt without the protocol: the reply is plain text
        open_message("user");
        return;
    }
    Result none;
    for (auto it = last.base(); it != prompt.end() && body_ == Body::HEADER; ++it)
        (void)feed(*it, *it == message_ ? std::string() : tok.decode_token(*it));
}

void MuseReplyFilter::open_message(std::string_view recipient) {
    verbatim_ = recipient == "user";
    body_ = recipient == "self"                                                      ? Body::REASONING
            : recipient.empty() || verbatim_ || recipient == "commentary" || !tools_ ? Body::VISIBLE
                                                                                     : Body::TOOL;
    message_text_ = false;
    header_.clear();
}

void MuseReplyFilter::read_header(bool complete, Result& out) {
    const std::string held = header_;
    const Header h = parse_header(held, complete);
    if (h.state == Header::State::PARTIAL)
        return;
    if (h.foreign) {
        body_ = Body::DROPPED;
        header_.clear();
        return;
    }
    open_message(h.recipient);
    if (!h.rest.empty())
        emit(std::string(h.rest), out);
}

void MuseReplyFilter::emit(std::string text, Result& out) {
    if (text.empty() || body_ == Body::DROPPED)
        return;
    if (body_ == Body::REASONING) {
        if (!message_text_ && any_reasoning_)
            text.insert(0, "\n\n");  // two messages, one reasoning_content
        message_text_ = any_reasoning_ = true;
        out.push_back({Segment::Kind::REASONING, std::move(text), {}});
        return;
    }
    Result segs;
    if (tools_ && !verbatim_)
        segs = calls_.feed(std::move(text));
    else
        segs.push_back({Segment::Kind::TEXT, std::move(text), {}});
    for (auto& s : segs) {
        if (s.kind == Segment::Kind::TEXT) {
            if (body_ == Body::TOOL && !message_text_ &&
                s.text.find_first_not_of(kSpace) == std::string::npos)
                continue;  // layout before the call block
            if (!message_text_ && any_content_)
                s.text.insert(0, "\n\n");
            message_text_ = any_content_ = true;
        }
        out.push_back(std::move(s));
    }
}

void MuseReplyFilter::close_message(bool truncated, Result& out) {
    if (body_ == Body::VISIBLE || body_ == Body::TOOL)
        for (auto& s : calls_.close(truncated, /*addressed=*/body_ == Body::TOOL)) {
            any_content_ |= s.kind == Segment::Kind::TEXT;
            out.push_back(std::move(s));
        }
    body_ = Body::HEADER;
    header_.clear();
}

MuseReplyFilter::Result MuseReplyFilter::feed(int32_t token, const std::string& piece) {
    Result out;
    if (token >= 0 && (token == start_ || token == eom_)) {
        close_message(/*truncated=*/false, out);
        return out;
    }
    if (token >= 0 && token == message_) {
        if (body_ == Body::HEADER)
            read_header(/*complete=*/true, out);
        return out;
    }
    if (body_ == Body::HEADER) {
        header_ += piece;
        read_header(/*complete=*/false, out);
        return out;
    }
    reasoning_tokens_ += body_ == Body::REASONING;
    emit(piece, out);
    return out;
}

MuseReplyFilter::Result MuseReplyFilter::finish(const char* finish) {
    Result out;
    close_message(std::string_view(finish ? finish : "") != "stop", out);
    return out;
}

void MuseReply::feed(int32_t token, const std::string& raw_piece) {
    if (filter.is_marker(token)) {
        stitch_.discard();
        add(filter.feed(token, {}));
    } else {
        add(filter.feed(token, stitch_.feed(raw_piece)));
    }
}

TurnToolCalls MuseReply::take_calls(const std::string& text, const char* finish, std::atomic<int>& next_id) {
    for (auto& c : calls)
        c.id = "call_imp_" + std::to_string(next_id.fetch_add(1));
    const bool stopped = !calls.empty() && std::string_view(finish ? finish : "") == "stop";
    return {text, std::move(calls), stopped ? "tool_calls" : finish};
}

void MuseReply::add(MuseReplyFilter::Result segments) {
    using Kind = MuseReplyFilter::Segment::Kind;
    for (auto& s : segments) {
        if (s.kind == Kind::REASONING)
            reasoning += s.text;
        else if (s.kind == Kind::TEXT)
            content += s.text;
        else if (s.kind == Kind::CALL)
            calls.push_back(std::move(s.call));
    }
}

}  // namespace imp::server
