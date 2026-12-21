// ChatTemplate: rendered text -> token ids (control-token split, transcript id splice); apply_jinja*
// = render_jinja* + tokenize_rendered.
#include "model/chat_template.h"
#include "core/logging.h"
#include "model/chat_data_marks.h"
#include "model/unicode_class.h"

#include <algorithm>
#include <optional>

namespace imp {

void ChatTemplate::build_control_token_map(const Tokenizer& tok) {
    control_tokens_.clear();
    control_matcher_ = SpecialMatcher();
    if (!tok.has_token_types())
        return;

    int vs = tok.vocab_size();
    for (int i = 0; i < vs; i++) {
        if (tok.is_control_token(i)) {
            const auto& text = tok.token_text(i);
            if (!text.empty()) {
                control_tokens_.emplace_back(text, static_cast<int32_t>(i));
            }
        }
    }
    // Sort longest first for greedy matching
    std::sort(control_tokens_.begin(), control_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    control_matcher_ = SpecialMatcher(control_tokens_);
}

namespace {

// Marked render (chat_data_marks.h) from mark-free byte `pos` on: scaffold splits on added tokens,
// INLINE data joins the scaffold's BPE run without special matching, SEG data is a run of its own.
void append_marked(const Tokenizer& tok, const std::string& text, const std::vector<MarkedPiece>& pieces,
                   size_t pos, std::vector<int32_t>& out) {
    std::vector<Tokenizer::TextPiece> run;
    auto flush = [&] {
        const auto ids = tok.encode_mixed(run);
        out.insert(out.end(), ids.begin(), ids.end());
        run.clear();
    };
    for (const MarkedPiece& p : pieces) {
        if (p.end <= pos)
            continue;
        const size_t b = std::max(p.begin, pos);
        const bool seg = p.kind == MarkedPiece::Kind::SEG;
        if (seg)
            flush();
        run.push_back({text.substr(b, p.end - b), p.kind != MarkedPiece::Kind::SCAFFOLD});
        if (seg)
            flush();
    }
    flush();
}

// Inside a DataMarkScope: the render's data spans and its mark-free text (`stripped`).
std::optional<std::vector<MarkedPiece>> take_marks(const std::string& render, std::string& stripped) {
    if (!DataMarkScope::active())
        return std::nullopt;
    auto marks = parse_data_marks(render);
    if (!marks)
        IMP_LOG_WARN("chat template: data marks do not balance; message data matches special tokens");
    stripped = strip_data_marks(render);
    return marks;
}

}  // namespace

// Split rendered Jinja2 output on control tokens and encode the segments between them. Inside a
// DataMarkScope `render` carries data marks: message data never becomes a control token.
std::vector<int32_t> ChatTemplate::tokenize_rendered(const Tokenizer& tok, const std::string& render) const {
    std::string stripped;
    const auto marks = take_marks(render, stripped);
    const std::string& rendered = DataMarkScope::active() ? stripped : render;
    // Control tokens appear as literal text in the rendered output (e.g. "<|im_start|>").
    // We identify them via the control_tokens_ map (sorted longest-first).
    std::vector<int32_t> result;
    // Skip BOS if the rendered string already contains the BOS token text: the
    // control token splitter below will add it. Adding it here would duplicate.
    bool rendered_has_bos = false;
    if (bos_id_ >= 0) {
        const std::string& bos_text = tok.token_text(bos_id_);
        if (!bos_text.empty() && rendered.contains(bos_text))
            rendered_has_bos = true;
    }
    if (tok.add_bos() && !rendered_has_bos) {
        result.push_back(bos_id_);
    }

    // A finished transcript's ids cover a prefix of this render: keep the model's own split
    // and tokenize only the tail (roadmap row 15).
    size_t pos = 0;
    if (transcript_store_) {
        pos = transcript_store_->splice(tok, bos_id_, rendered, result);
        if (pos > 0)
            IMP_LOG_DEBUG("TranscriptIds: kept %zu forwarded ids over %zu bytes, tokenizing %zu tail bytes",
                          result.size(), pos, rendered.size() - pos);
    }
    if (marks) {
        append_marked(tok, rendered, *marks, pos, result);
        return result;
    }
    // Added tokens with lstrip/rstrip (Phi-4) swallow adjacent whitespace, as HF's encode of the
    // whole render does.
    auto space_at = [&](size_t k, size_t* len) {
        return (unicode::cp_class(unicode::decode_utf8_at(rendered, k, len)) & unicode::kSpace) != 0;
    };
    while (pos < rendered.size()) {
        // Longest control token at the current position
        if (const int at = control_matcher_.match(rendered, pos); at >= 0) {
            const auto& [text, id] = control_tokens_[static_cast<size_t>(at)];
            result.push_back(id);
            pos += text.size();
            size_t len;
            if (tok.strip_flags(id) & 2)
                while (pos < rendered.size() && space_at(pos, &len))
                    pos += len;
            continue;
        }

        // Text until the next control token: one pass (a find per token and segment cost
        // 2048 x segments on Muse Glimmer).
        size_t next = pos;
        int32_t next_id = -1;
        for (; next < rendered.size(); ++next)
            if (const int at = control_matcher_.match(rendered, next); at >= 0) {
                next_id = control_tokens_[static_cast<size_t>(at)].second;
                break;
            }

        // Encode the text segment
        size_t seg_end = next;
        if (tok.strip_flags(next_id) & 1) {
            seg_end = pos;
            size_t len;
            for (size_t p = pos; p < next; p += len)
                if (!space_at(p, &len))
                    seg_end = p + len;
        }
        std::string segment = rendered.substr(pos, seg_end - pos);
        if (!segment.empty()) {
            auto ids = tok.encode(segment, true);  // no_prefix=true for template segments
            result.insert(result.end(), ids.begin(), ids.end());
        }
        pos = next;
    }

    return result;
}

std::vector<int32_t> ChatTemplate::apply_jinja(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                               bool add_generation_prompt, bool suppress_thinking,
                                               bool force_thinking,
                                               const std::string& reasoning_effort) const {
    const DataMarkScope marks(tok.plain_message_data());  // message data stays plain (chat_data_marks.h)
    const std::string rendered = render_jinja(tok, msgs, add_generation_prompt, suppress_thinking,
                                              force_thinking, reasoning_effort);
    if (rendered.empty())
        return {};
    return tokenize_rendered(tok, rendered);
}

std::vector<int32_t> ChatTemplate::apply_jinja_with_tools(
    const Tokenizer& tok, const std::vector<ChatMessage>& msgs, const std::vector<ToolFunction>& tools,
    const std::string& tool_choice, bool add_generation_prompt, bool suppress_thinking, bool force_thinking,
    const std::string& reasoning_effort) const {
    const DataMarkScope marks(tok.plain_message_data());
    const std::string rendered = render_jinja_with_tools(tok, msgs, tools, tool_choice, add_generation_prompt,
                                                         suppress_thinking, force_thinking, reasoning_effort);
    if (rendered.empty())
        return {};
    return tokenize_rendered(tok, rendered);
}

}  // namespace imp
