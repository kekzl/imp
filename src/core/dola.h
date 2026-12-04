#pragma once

// DoLa, decoding by contrasting layers (Chuang et al. 2023): before sampling, a row's logits become
// log_softmax(final) - log_softmax(premature) over the tokens within relative_top of the final maximum,
// -inf elsewhere; the premature layer is the candidate with the largest Jensen-Shannon distance to the
// final layer at that step. Semantics = HF transformers `dola_layers` (generation/utils.py v4.49): index 0
// is the embedding output, index l the residual after decoder layer l-1, read by the LM head without the
// final norm unless `layer_norm`. Device side: exec/steering/exec_steering_dola.cpp; engine side:
// runtime/steering/steering_dola.cpp.

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace imp {

inline constexpr int kDolaMaxLayers = 32;        // candidates per request (HF "low"/"high" take <= 20)
inline constexpr float kDolaRelativeTop = 0.1f;  // HF _relative_top_filter default

struct DolaSpec {
    enum class Mode : unsigned char { Off, Low, High, List };
    Mode mode = Mode::Off;
    std::vector<int> list;      // Mode::List: HF hidden_states indices as sent
    bool layer_norm = false;    // apply the final norm (and logit softcap) to premature rows: logit-lens DoLa
    std::vector<int> layers;    // resolved candidates (Engine::add_request), empty = off
    std::map<int, int> picked;  // steps per chosen premature layer (logged when the request ends)
    [[nodiscard]] bool active() const { return !layers.empty(); }
};

// HF candidate rule. n_layers = decoder layers N; tied = tie_word_embeddings (skips the embedding row for
// "low"). A list keeps entries in [0, N) in order, deduplicated. Empty result = DoLa off.
[[nodiscard]] inline std::vector<int> dola_resolve_layers(const DolaSpec& s, int n_layers, bool tied) {
    std::vector<int> out;
    const int n = n_layers;
    if (n <= 0)
        return out;
    auto range = [&](int a, int b) {
        for (int i = a; i < b; i += 2)
            out.push_back(i);
    };
    int start = 0;
    if (tied)
        start = n > 2 ? 2 : (n == 2 ? 1 : 0);
    switch (s.mode) {
        case DolaSpec::Mode::Off:
            break;
        case DolaSpec::Mode::Low:
            if (start == n / 2)
                out.push_back(start);
            else if (n <= 40)
                range(start, n / 2);
            else
                range(start, 20);
            break;
        case DolaSpec::Mode::High:
            if (n <= 40)
                range(n / 2, n);
            else
                range(n - 20, n);
            break;
        case DolaSpec::Mode::List:
            for (int l : s.list) {
                bool seen = false;
                for (int o : out)
                    seen = seen || o == l;
                if (l >= 0 && l < n && !seen)
                    out.push_back(l);
            }
            break;
    }
    if (static_cast<int>(out.size()) > kDolaMaxLayers)
        out.resize(kDolaMaxLayers);
    return out;
}

// "low" | "high" | [int...]; nullopt + why on anything else.
[[nodiscard]] inline std::optional<DolaSpec> dola_parse_mode(const std::string& s, std::string& why) {
    DolaSpec d;
    if (s == "low")
        d.mode = DolaSpec::Mode::Low;
    else if (s == "high")
        d.mode = DolaSpec::Mode::High;
    else {
        why = "\"dola_layers\" must be \"low\", \"high\" or a list of layer indices";
        return std::nullopt;
    }
    return d;
}

}  // namespace imp
