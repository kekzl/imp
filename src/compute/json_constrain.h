#pragma once

#include "compute/json_escape.h"
#include "compute/constrain_device_buffers.h"

#include "compute/preamble_gate.h"
#include "compute/json_schema.h"  // SchemaNode / RegexNfa
#include "model/tokenizer.h"
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>
#include <string>
#include <memory>

namespace imp {

// JSON state machine states. The two *_NEED_* states exist because after a comma a value/key
// is MANDATORY: the comma used to return to the matching *_START state, which legally accepts
// the closer (empty [] / {} is valid JSON), so `[1,]` and `{"a":1,}` passed the mask and the
// reply did not parse (#1096).
enum class JsonState : uint8_t {
    START,              // Expecting { or [
    OBJECT_START,       // After {: expecting " (key) or }
    OBJECT_KEY,         // Inside key string
    AFTER_KEY,          // After key string: expecting :
    AFTER_COLON,        // After :: expecting value
    AFTER_VALUE,        // After value in object: expecting , or }
    ARRAY_START,        // After [: expecting value or ]
    ARRAY_AFTER_VALUE,  // After value in array: expecting , or ]
    ARRAY_NEED_VALUE,   // After , in array: expecting a value, NOT ]
    OBJECT_NEED_KEY,    // After , in object: expecting a key, NOT }
    IN_STRING,          // Inside a string value
    IN_STRING_ESCAPE,   // After \ in string
    IN_NUMBER,          // Inside a number
    IN_LITERAL,         // Partial literal (tru, fal, nul)
    DONE                // Finished parsing
};

// Token category bitfield — each token gets a bitmask of which JSON categories
// it belongs to. At decode time, the FSM produces an allowed_mask of categories.
enum JsonTokenCat : uint16_t {
    CAT_OPEN_BRACE = 1 << 0,     // {
    CAT_CLOSE_BRACE = 1 << 1,    // }
    CAT_OPEN_BRACKET = 1 << 2,   // [
    CAT_CLOSE_BRACKET = 1 << 3,  // ]
    CAT_COLON = 1 << 4,          // :
    CAT_COMMA = 1 << 5,          // ,
    CAT_QUOTE = 1 << 6,          // " (starts/ends string)
    CAT_STRING_CHAR = 1 << 7,    // any char valid inside a string (including escaped)
    CAT_NUMBER_START = 1 << 8,   // 0-9, -
    CAT_TRUE_START = 1 << 9,     // t (starts "true")
    CAT_FALSE_START = 1 << 10,   // f (starts "false")
    CAT_NULL_START = 1 << 11,    // n (starts "null")
    CAT_WHITESPACE = 1 << 12,    // space, tab, newline
    CAT_LITERAL_CONT = 1 << 13,  // continuation of a partial literal (r, u, e, a, l, s)
    CAT_NUMBER_CONT = 1 << 14,   // 0-9, ., e, E, +, - (continuation of number)
    CAT_EOS = 1 << 15,           // EOS token ids — allowed only in the DONE state
};

// Mask for tokens that can start a JSON value
static constexpr uint16_t CAT_VALUE_START = CAT_OPEN_BRACE | CAT_OPEN_BRACKET | CAT_QUOTE | CAT_NUMBER_START |
                                            CAT_TRUE_START | CAT_FALSE_START | CAT_NULL_START;

// JSON grammar with no vocabulary attached (#1729): split out of JsonConstrainer so the
// grammar can be reused without a classified vocabulary (needed to run a free-form JSON value
// as a nested sub-state of the schema FSM). Pure move: advance_char/compute_allowed_mask
// referenced zero vocabulary members. Buys sim_token_valid: snapshot/restore is one struct
// copy instead of eleven hand-listed fields (that list had already gone stale once, #1104,
// when the number sub-state was added to the FSM but not the save/restore).
struct JsonGrammar {
    std::vector<JsonState> state_stack;
    JsonState current_state = JsonState::START;
    // Consecutive whitespace chars in non-string states (escape-hatch cap).
    int ws_run = 0;
    // JSON number sub-state (RFC 8259: [minus] int [frac] [exp]). Without it IN_NUMBER accepted
    // '.', 'e', 'E', '+', '-' unlimited times, so a model wandering into a number could never be
    // forced out of it (#1104).
    bool num_seen_frac = false;
    bool num_seen_exp = false;
    bool num_exp_sign_ok = false;
    bool num_need_digit = false;
    int remaining_budget = -1;                // see JsonConstrainer::set_remaining_budget
    JsonEscape escape;                        // IN_STRING_ESCAPE
    mutable bool force_close_active = false;  // last compute_allowed_mask() narrowed
    std::string partial_literal;              // partial "true"/"false"/"null"
    std::string target_literal;               // full expected literal

    void reset();
    // Category mask legal in the current state.
    uint16_t compute_allowed_mask() const;
    // Advance by one character; false = not a legal continuation.
    [[nodiscard]] bool advance_char(char c);
    // IN_STRING_ESCAPE: one character of the escape.
    [[nodiscard]] bool advance_escape(char c) {
        const bool ok = escape.step(c);
        if (ok && escape.done())
            current_state = JsonState::IN_STRING;
        return ok;
    }
    // Seed the number sub-state on entry: a bare '-' still owes its first digit.
    void enter_number(char c);
    // True once the document is complete.
    [[nodiscard]] bool done() const { return current_state == JsonState::DONE; }
};

class JsonConstrainer {
public:
    JsonConstrainer() = default;
    ~JsonConstrainer();

    // Initialize: classify all tokens in the vocabulary.
    // Must be called once before use.
    [[nodiscard]] bool init(const Tokenizer& tok);

    // Apply logit mask: set logits of invalid tokens to -inf.
    // Called after penalties, before sampling.
    void apply_mask(float* d_logits, int vocab_size, cudaStream_t stream);

    // Update FSM state with the text of the sampled token.
    void update(int32_t token);

    // Reset FSM for a new generation.
    void rewind();

    // Output tokens still available to the request. Once only just enough remain to close every
    // open structure, the mask narrows to closers so the document always ends well-formed instead
    // of truncating (#1104). -1 (default) disables the narrowing entirely.
    void set_remaining_budget(int n) { g_.remaining_budget = n; }

    // Check if initialized
    bool is_initialized() const { return initialized_; }

    // Strict-simulate `text` from the current state without mutating it —
    // true iff every char is a legal grammar continuation. Public for the
    // FSM unit tests; apply_mask uses it for whole-token validation.
    [[nodiscard]] bool sim_token_valid(const std::string& text);

    // Category mask the decode path would apply right now. Public for the FSM unit tests:
    // apply_mask() needs an initialised GPU vocabulary, but the force-close narrowing (#1104)
    // lives in this mask, not the grammar simulator, so sim_token_valid() cannot observe it.
    uint16_t allowed_categories_for_test() const { return compute_allowed_mask(); }
    // CPU tests: `texts` become the vocab (ids = indices, no device buffers); returns the
    // per-token allow list apply_mask would upload for the current state.
    std::vector<uint8_t> mask_for_test(const std::vector<std::string>& texts);

    // Advance the FSM over raw text (tests use this to reach mid-document
    // states; the decode path goes through update()).
    void advance_text(const std::string& text) {
        for (char c : text)
            (void)advance_char(c);  // test helper: the test asserts the reached state
    }

    // Allows a free-form preamble before strict JSON enforcement starts. close_token>=0 enables
    // close-token mode (reasoning models with </think>); close_token<0 + max_tokens>0 enables
    // budget-only mode (markdown-fence preambles). Both modes also exit on the first `{`/`[` seen.
    // Pass close_token=-1 with max_tokens<=0 to fully disable.
    void set_preamble(int32_t close_token, int max_tokens = kThinkPreambleBudget, bool thinking_open = true) {
        preamble_.configure(close_token, max_tokens, thinking_open);
    }

    // Tool-aware preamble: when configured, the gate stays "no-mask" through a tool-call body
    // (delimited by open_tokens/close_tokens or the open_prefix/close_suffix char fallback) and
    // never re-enables the mask after the tool closes. See PreambleGate::configure_with_tools.
    void set_preamble_with_tools(int32_t close_token, int max_tokens,
                                 std::vector<int32_t> open_tokens,
                                 std::vector<int32_t> close_tokens,
                                 std::string open_prefix,
                                 std::string close_suffix,
                                 bool thinking_open = true) {
        preamble_.configure_with_tools(close_token, max_tokens,
                                       std::move(open_tokens),
                                       std::move(close_tokens),
                                       std::move(open_prefix),
                                       std::move(close_suffix), thinking_open);
    }

    // Is the per-token allow list resident? True after a successful initialize() and never false
    // again - the point of #1104, where it was allocated lazily inside apply_mask() and a failure
    // there produced a silently UNCONSTRAINED reply instead of a refused one.
    bool has_device_allow_list() const { return dev_.has_token_allow(); }

    [[nodiscard]] bool answer_started() const noexcept { return preamble_.answer_started(); }

    // FSM state as a value (grammar + preamble gate), no device buffers or caches (sampled verify, row 125).
    struct Snapshot {
        JsonGrammar g;
        PreambleGate preamble;
    };
    Snapshot snapshot() const { return {g_, preamble_}; }
    void restore(const Snapshot& s) {
        g_ = s.g;
        preamble_ = s.preamble;
    }
    // The last apply_mask's verdict on `tok` (its uploaded allow list); true when that call masked nothing.
    [[nodiscard]] bool last_mask_allows(int32_t tok) const {
        return last_mask_n_ < 0 || (tok >= 0 && tok < last_mask_n_ && token_allow_[tok] != 0);
    }

private:
    // Classified width the last apply_mask masked with; -1 = it masked nothing.
    int last_mask_n_ = -1;
    bool initialized_ = false;
    int vocab_size_ = 0;

    // Per-token category bitmask (host, copied to device at init)
    std::vector<uint16_t> token_categories_;

    // Per-token decoded text (for FSM update)
    std::vector<std::string> token_texts_;

    // FSM state (#1729: the grammar itself, vocabulary-free)
    JsonGrammar g_;

    // Per-token whole-token-validated allow list (host side)
    std::vector<uint8_t> token_allow_;
    // 1 = has '"', '\\' or a control byte (simulated inside strings). Built on first mask.
    std::vector<uint8_t> token_needs_sim_;
    size_t build_token_allow(uint16_t mask, int n_classified);
    // categories + allowed-mask + token-allow, one lifetime (F-18)
    ConstrainDeviceBuffers dev_;
    std::vector<int32_t> eos_ids_;

    // Preamble pass-through (reasoning models emit <think>...</think> first)
    PreambleGate preamble_;

    // Forwarders onto g_ — kept so the call sites below and the tests read the
    // same as before the split.
    uint16_t compute_allowed_mask() const { return g_.compute_allowed_mask(); }
    [[nodiscard]] bool advance_char(char c) { return g_.advance_char(c); }
};

}  // namespace imp
