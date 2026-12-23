// Assistant prefill (HF continue_final_message): the model continues a trailing assistant turn.

#include "model/chat_template.h"

#include <string_view>
#include <utility>

namespace imp {

namespace {

constexpr const char* kSpace = " \t\n\r\f\v";

// Behind the final text during the render, as HF does. The trailing space tells a template that trims.
constexpr std::string_view kFinalTag = "IMP_CONTINUE_FINAL_MESSAGE ";

bool blank(const std::string& s) { return s.find_first_not_of(kSpace) == std::string::npos; }

}  // namespace

std::vector<ChatMessage> ChatTemplate::tag_final_content(std::vector<ChatMessage> msgs) {
    msgs.back().content += kFinalTag;
    return msgs;
}

std::string ChatTemplate::cut_at_final_tag(const std::string& rendered) {
    const size_t pos = rendered.rfind(kFinalTag.substr(0, kFinalTag.size() - 1));
    if (pos == std::string::npos)
        return {};
    std::string head = rendered.substr(0, pos);
    if (rendered.compare(pos, kFinalTag.size(), kFinalTag) != 0)
        head.erase(head.find_last_not_of(kSpace) + 1);  // the template trims: so does the prefill
    return head;
}

bool ChatTemplate::continuing_(const std::vector<ChatMessage>& msgs) const {
    return continue_final_ && !msgs.empty() && msgs.back().role == "assistant" &&
           msgs.back().tool_calls_json.empty() && !blank(msgs.back().content);
}

std::vector<int32_t> ChatTemplate::continue_after_history_(
    const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
    const std::function<std::vector<int32_t>(const ChatTemplate&, const std::vector<ChatMessage>&)>& render)
    const {
    ChatTemplate plain = *this;
    plain.continue_final_ = false;
    const std::vector<ChatMessage> history(msgs.begin(), msgs.end() - 1);
    std::vector<int32_t> tokens = render(plain, history);
    if (tokens.empty())
        return tokens;
    if (family_ == ChatTemplateFamily::MUSE)  // without an open message the text would be a header
        open_answer_(tok, tokens, /*suppress_thinking=*/true);
    const std::vector<int32_t> text = tok.encode(msgs.back().content);
    tokens.insert(tokens.end(), text.begin(), text.end());
    return tokens;
}

}  // namespace imp
