#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace imp {

// Tokens a constrainer accepts besides its own grammar (only = instead of it).
struct MaskAlternatives {
    std::vector<int32_t> ids;
    bool only = false;
};

// A strict tool beside a response format, as vLLM's Or(tool calls, output format): after the think block the
// reply is tool calls or the constrained answer, never free text (B-230). Host only; `texts` (id -> text)
// must outlive the object's use.
class CallOrAnswer {
public:
    enum class Stage : uint8_t { kChoice, kAnswer, kAfterCall };
    struct State {
        Stage stage = Stage::kChoice;
        std::string opener_part;  // the opener's characters emitted so far
        bool after_space = false;
    };

    void start(const std::vector<std::string>& texts, std::string opener, std::vector<int32_t> eos) {
        state_ = {};
        texts_ = &texts;
        eos_ = std::move(eos);
        spaces_.clear();
        opener_ = std::move(opener);
        for (size_t i = 0; i < texts.size(); ++i)
            if (is_space(texts[i]))
                spaces_.push_back(static_cast<int32_t>(i));
        first_ = continuing("");
    }

    // A token outside the think block and outside a call body. True = part of an opener, not of the answer.
    [[nodiscard]] bool consume(int32_t token) {
        const std::string text = this->text(token);
        if (state_.stage == Stage::kAnswer)
            return false;
        if (!text.empty() && opener_.starts_with(state_.opener_part + text)) {
            state_.opener_part += text;
            return true;
        }
        state_.after_space = is_space(text);
        if (state_.stage == Stage::kChoice && !state_.after_space)
            state_.stage = Stage::kAnswer;
        return state_.stage == Stage::kAfterCall;
    }
    [[nodiscard]] std::string text(int32_t token) const {
        return token >= 0 && static_cast<size_t>(token) < texts_->size() ? (*texts_)[token] : std::string();
    }
    void answer_began() { state_.stage = Stage::kAnswer; }
    void call_opened() { state_ = {.stage = Stage::kAfterCall}; }

    [[nodiscard]] MaskAlternatives alternatives() const {
        if (state_.stage == Stage::kAnswer)
            return {};
        if (!state_.opener_part.empty())
            return {continuing(state_.opener_part), true};
        if (state_.stage == Stage::kChoice)
            return {first_, false};
        MaskAlternatives alt{first_, true};
        alt.ids.insert(alt.ids.end(), eos_.begin(), eos_.end());
        if (!state_.after_space)
            alt.ids.insert(alt.ids.end(), spaces_.begin(), spaces_.end());
        return alt;
    }

    [[nodiscard]] const State& state() const noexcept { return state_; }
    void restore(const State& s) { state_ = s; }

private:
    static bool is_space(std::string_view t) {
        return !t.empty() && t.find_first_not_of(" \t\r\n") == std::string_view::npos;
    }
    [[nodiscard]] std::vector<int32_t> continuing(const std::string& part) const {
        std::vector<int32_t> ids;
        const std::string_view rest = std::string_view(opener_).substr(part.size());
        for (size_t i = 0; i < texts_->size(); ++i)
            if (!(*texts_)[i].empty() && rest.starts_with((*texts_)[i]))
                ids.push_back(static_cast<int32_t>(i));
        return ids;
    }

    State state_;
    const std::vector<std::string>* texts_ = nullptr;
    std::string opener_;
    std::vector<int32_t> eos_, spaces_, first_;
};

}  // namespace imp
