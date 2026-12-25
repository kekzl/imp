#include "compute/schema_constrain.h"
#include "compute/json_constrain.h"  // reuse token category definitions
#include "compute/constrain_common.h"
#include "compute/schema_xml_delim.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <utility>

namespace imp {

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

SchemaConstrainer::~SchemaConstrainer() = default;

bool SchemaConstrainer::init_grammar_for_test(std::unique_ptr<SchemaNode> schema) {
    schema_ = std::move(schema);
    if (!schema_)
        return false;
    // No tokenizer classification and no device buffers: token_legal() walks
    // the frame stack only, which is all the CPU grammar battery needs.
    rewind();
    initialized_ = true;
    return true;
}

bool SchemaConstrainer::init(const Tokenizer& tok, std::unique_ptr<SchemaNode> schema) {
    schema_ = std::move(schema);
    if (!schema_)
        return false;

    vocab_size_ = tok.vocab_size();
    eos_tokens_ = tok.eos_ids();

    // Classify all tokens (same logic as JsonConstrainer)
    token_categories_.resize(vocab_size_, 0);
    token_texts_.resize(vocab_size_);
    token_allow_.resize(vocab_size_, 1);

    for (int i = 0; i < vocab_size_; i++) {
        std::string text = tok.decode_token(i);
        token_texts_[i] = text;
        token_categories_[i] = classify_token(text);
        // XML tool-call schemas ONLY: classify_token gives category 0 to any token with a
        // non-printable-ASCII byte (mixed text+control tokens, all multi-byte UTF-8/CJK tokens,
        // ~40% of the Qwen vocab), but category AND allow gates the mask, so such tokens could
        // never appear in a raw XML value. Retag CAT_STRING_CHAR so per-token simulation decides.
        // Scoped to XML: for plain JSON the category-0 prefilter is a load-bearing cost cutoff
        // (compute_token_allow_mask) and must not change.
        if (schema_->type == SchemaType::XML_TOOL_CALL && token_categories_[i] == 0 && !text.empty())
            token_categories_[i] = CAT_STRING_CHAR;
    }

    // Upload to GPU
    if (!dev_.alloc_categories("SchemaConstrainer", token_categories_.data(), vocab_size_))
        return false;
    if (!dev_.alloc_token_allow("SchemaConstrainer", vocab_size_))
        return false;
    if (!dev_.alloc_allowed_mask("SchemaConstrainer"))
        return false;

    rewind();
    initialized_ = true;

    IMP_LOG_INFO("SchemaConstrainer: initialized with %d tokens, schema type=%d", vocab_size_,
                 std::to_underlying(schema_->type));
    return true;
}

// ---------------------------------------------------------------------------
// Reset
// ---------------------------------------------------------------------------

void SchemaConstrainer::rewind() {
    stack_.clear();
    if (strict_optional_envelope_) {
        // Strict OPTIONAL tool call: leave the stack EMPTY while the tool-aware preamble gate is
        // ACTIVE (mask bypassed), so free text passes unconstrained. update() installs the body
        // frame (engage_tool_body) only once the gate detects the opener.
    } else if (!envelope_open_.empty()) {
        // Envelope wrapper frame: forces the open literal, then hosts the root
        // value; when the value pops it flips to ENVELOPE_CLOSE (#1002).
        SchemaFrame env;
        env.node = schema_.get();
        env.phase = SchemaPhase::ENVELOPE_OPEN;
        env.literal_target = envelope_open_;
        env.literal_pos = 0;
        stack_.push_back(std::move(env));
    } else {
        push_value_frame(schema_.get());
    }
    need_token_allow_ = false;
    std::fill(token_allow_.begin(), token_allow_.end(), (uint8_t)1);
    preamble_.reset();
}

void SchemaConstrainer::engage_tool_body() {
    // Post-ENVELOPE_OPEN state: an envelope frame armed to force the close literal after the
    // body pops, plus the TOOL_CALL body value-frame on top. The model already emitted the
    // open tag (absorbed by the gate); body FSM enforces args, then close literal, then EOS.
    SchemaFrame env;
    env.node = schema_.get();
    env.phase = SchemaPhase::ENVELOPE_CLOSE;
    env.literal_target = envelope_close_;
    env.literal_pos = 0;
    stack_.push_back(std::move(env));
    push_value_frame(schema_.get());
}

void SchemaConstrainer::push_value_frame(const SchemaNode* node) {
    SchemaFrame frame;
    // Frames always hold RESOLVED nodes: $ref indirection ends here, so the
    // phase machine below never sees SchemaType::REF.
    frame.node = resolve_schema_ref(schema_.get(), node);
    frame.phase = SchemaPhase::VALUE_START;
    stack_.push_back(std::move(frame));
}

// ---------------------------------------------------------------------------
// Property / enum helpers
// ---------------------------------------------------------------------------

const SchemaNode* SchemaConstrainer::find_property(const SchemaNode* obj, const std::string& key) const {
    for (auto& [name, schema] : obj->properties) {
        if (name == key)
            return resolve_schema_ref(schema_.get(), schema.get());
    }
    return nullptr;
}


bool SchemaConstrainer::is_valid_key_prefix(const SchemaNode* obj, const std::string& prefix,
                                            const std::set<std::string>& emitted) const {
    if (object_allows_additional(obj))
        return true;  // any key name is legal; nothing to prefix-match against
    for (auto& [name, _] : obj->properties) {
        if (emitted.contains(name))
            continue;
        if (obj->type == SchemaType::TOOL_CALL && !tool_call_key_available(name, emitted))
            continue;
        if (name.size() >= prefix.size() && name.starts_with(prefix))
            return true;
    }
    return false;
}

bool SchemaConstrainer::is_valid_enum_prefix(const std::vector<std::string>& values,
                                             const std::string& prefix) const {
    for (auto& v : values) {
        if (v.size() >= prefix.size() && v.starts_with(prefix))
            return true;
    }
    return false;
}

bool SchemaConstrainer::can_close_string(const SchemaFrame& f, const std::vector<int>& states,
                                         int len) const {
    bool has_nfa = f.node && f.node->pattern_nfa && f.node->pattern_nfa->compiled();
    if (has_nfa && !f.node->pattern_nfa->accepts(states))
        return false;
    if (f.node && f.node->min_length >= 0 && len < f.node->min_length)
        return false;
    if (f.node && f.node->max_length >= 0 && len > f.node->max_length)
        return false;
    return true;
}

// ---------------------------------------------------------------------------
// Compute category mask from schema FSM state
// ---------------------------------------------------------------------------

uint16_t SchemaConstrainer::compute_category_mask() const {
    if (stack_.empty())
        return CAT_WHITESPACE;

    const auto& f = top();
    switch (f.phase) {
        case SchemaPhase::VALUE_START:
            // No insignificant whitespace: a reasoning model whose top token is a newline would
            // otherwise stall forever (whitespace is always re-allowed, never forcing progress).
            // Compact JSON only; whitespace inside string values is CAT_STRING_CHAR, untouched.
            return value_start_categories(f.node);

        case SchemaPhase::OBJECT_OPEN:
            // '"' for a key (compact JSON, no whitespace); '}' once required / minProperties are met.
            return static_cast<uint16_t>(CAT_QUOTE | (object_may_close(f) ? CAT_CLOSE_BRACE : 0));

        case SchemaPhase::OBJECT_KEY:
            return CAT_STRING_CHAR | CAT_QUOTE;  // token_allow handles key constraining

        case SchemaPhase::OBJECT_AFTER_KEY:
            return CAT_COLON;

        case SchemaPhase::OBJECT_COLON:
            return CAT_COLON;

        case SchemaPhase::OBJECT_AFTER_VALUE:
            return static_cast<uint16_t>(CAT_COMMA | (object_may_close(f) ? CAT_CLOSE_BRACE : 0));

        case SchemaPhase::ARRAY_OPEN: {
            // minItems > 0: the empty array may not close yet. First item: prefixItems[0] or items.
            const SchemaNode* first = item_schema(f.node, 0);
            return static_cast<uint16_t>(((f.node && f.node->min_items > 0) ? 0 : CAT_CLOSE_BRACKET) |
                                         (first ? value_start_categories(first) : 0));
        }

        case SchemaPhase::ARRAY_AFTER_ITEM: {
            uint16_t mask = 0;
            if (f.item_count < effective_max_items(schema_.get(), f.node))
                mask |= CAT_COMMA;
            if (!f.node || f.node->min_items < 0 || f.item_count >= f.node->min_items)
                mask |= CAT_CLOSE_BRACKET;
            // Contradictory bounds (maxItems < minItems): let the array close
            // rather than deadlock the mask.
            if (mask == 0)
                mask = CAT_CLOSE_BRACKET;
            return mask;
        }

        case SchemaPhase::STRING_VALUE:
            return CAT_STRING_CHAR | CAT_QUOTE;

        case SchemaPhase::STRING_PATTERN:
            // token_allow enforces the regex / length; category just gates to
            // string content + closing quote.
            return CAT_STRING_CHAR | CAT_QUOTE;

        case SchemaPhase::STRING_ESCAPE:
            return 0xFFFF;  // any char valid after backslash

        case SchemaPhase::NUMBER_VALUE: {
            uint16_t m = CAT_COMMA | CAT_CLOSE_BRACE | CAT_CLOSE_BRACKET;
            // Caps the digit run (#751) so a degenerate digit loop (e.g. "age":42000000...) cannot
            // run to max_tokens leaving the JSON unterminated. At the cap, drop continue-number so the
            // number must close: a valid (if large) JSON number, not a runaway. Cap (40) exceeds any
            // real int64 (<=19) / double (~17 sig) value.
            if (f.string_len < kMaxNumberDigits)
                m |= CAT_NUMBER_CONT;
            return m;
        }

        case SchemaPhase::LITERAL_VALUE:
            return CAT_LITERAL_CONT;

        case SchemaPhase::ENUM_VALUE:
            return CAT_STRING_CHAR | CAT_QUOTE;

        case SchemaPhase::ENUM_LITERAL:
            return 0xFFFF;  // member chars or the parent's terminator: per-token simulation decides

        case SchemaPhase::ENVELOPE_OPEN:
        case SchemaPhase::ENVELOPE_CLOSE:
            // Envelope chars ('<', '/', letters, newline) span categories —
            // legality is fully decided by the per-token simulation.
            return 0xFFFF;

        case SchemaPhase::XML_FN_OPEN:
        case SchemaPhase::XML_FN_NAME:
        case SchemaPhase::XML_PARAMS:
        case SchemaPhase::XML_PARAM_KEY:
        case SchemaPhase::XML_RAW_VALUE:
            // XML tags and raw values span categories — same delegation.
            return 0xFFFF;

        case SchemaPhase::FREE_VALUE:
        case SchemaPhase::ANY_OF_BRANCHES:
        case SchemaPhase::BRANCH_END:
            // Every category can start or continue an undescribed value (or one of several anyOf
            // branches); which one is legal is the grammar's business, and sim_advance asks it
            // per token. Same delegation as the XML phases above.
            return 0xFFFF;

        case SchemaPhase::DONE:
            return CAT_WHITESPACE;
    }
    return 0xFFFF;
}

static void allow_ids(std::vector<uint8_t>& allow, const std::vector<int32_t>& ids) {
    for (int32_t id : ids)
        if (id >= 0 && static_cast<size_t>(id) < allow.size())
            allow[id] = 1;
}

// ---------------------------------------------------------------------------
// Apply mask to logits
// ---------------------------------------------------------------------------

void SchemaConstrainer::apply_mask(float* d_logits, int vocab_size, cudaStream_t stream) {
    last_mask_n_ = -1;
    if (!initialized_)
        return;

    if (!alt_.only && preamble_.active())
        return;

    // Root value complete (stack drained): force EOS so generation stops cleanly
    // instead of trailing free text after the closing brace/bracket. Mask
    // everything except the EOS token(s) via the allow path (category = all).
    // An opener under way or a finished call names its own tokens instead (alt_.only).
    if (const std::vector<int32_t>* only = alt_.only ? &alt_.ids : stack_.empty() ? &eos_tokens_ : nullptr) {
        if (only->empty())
            return;  // no EOS to force: leave the model unconstrained
        std::fill(token_allow_.begin(), token_allow_.end(), (uint8_t)0);
        allow_ids(token_allow_, *only);
        const uint16_t all_cats = 0xFFFF;
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(dev_.allowed_mask(), &all_cats, sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(dev_.token_allow(), token_allow_.data(), vocab_size_ * sizeof(uint8_t),
                                           cudaMemcpyHostToDevice, stream));
        const int t = 256, b = (vocab_size + t - 1) / t;
        constrain_mask_allow_kernel<<<b, t, 0, stream>>>(d_logits, dev_.categories(), dev_.token_allow(),
                                                         dev_.allowed_mask(), vocab_size,
                                                         /*n_classified=*/vocab_size_,
                                                         /*use_token_allow=*/true);
        IMP_CUDA_CHECK_LAUNCH();
        last_mask_n_ = vocab_size_;
        last_cat_mask_ = all_cats;
        last_use_allow_ = true;
        return;
    }

    // Compute masks
    uint16_t cat_mask = compute_category_mask();
    compute_token_allow_mask(cat_mask);

    // Empty-allow guard: an over-tight schema/state (e.g. {"type":"object"} without
    // properties) can reject every token, sending all logits to -FLT_MAX so greedy argmax
    // degenerates to token id 0 ("!!!!" spam on byte-level BPE). Force a clean EOS instead.
    if (need_token_allow_) {
        size_t n_allowed = 0;
        for (int i = 0; i < vocab_size_ && n_allowed == 0; i++) {
            if (token_allow_[i] && (token_categories_[i] & cat_mask) != 0)
                n_allowed++;
        }
        if (n_allowed == 0) {
            std::fill(token_allow_.begin(), token_allow_.end(), (uint8_t)0);
            allow_ids(token_allow_, eos_tokens_);
            cat_mask = 0xFFFF;
            IMP_LOG_WARN("SchemaConstrainer: no token satisfies the schema in phase %d — allowing EOS",
                         std::to_underlying(top().phase));
        }
    }

    if (!alt_.ids.empty()) {  // fold the category test into the allow list, then add the alternatives
        for (int i = 0; i < vocab_size_; i++)
            token_allow_[i] = (token_categories_[i] & cat_mask) != 0 &&
                              (!need_token_allow_ || token_allow_[i]);
        allow_ids(token_allow_, alt_.ids);
        need_token_allow_ = true;
        cat_mask = 0xFFFF;
    }

    IMP_LOG_DEBUG("SchemaConstrainer::apply_mask phase=%d cat_mask=0x%04x need_allow=%d stack=%zu",
                  std::to_underlying(top().phase), cat_mask, need_token_allow_, stack_.size());

    // Upload category mask
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(dev_.allowed_mask(), &cat_mask, sizeof(uint16_t), cudaMemcpyHostToDevice, stream));

    // Upload token allow mask if needed
    if (need_token_allow_) {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(dev_.token_allow(), token_allow_.data(), vocab_size_ * sizeof(uint8_t),
                                           cudaMemcpyHostToDevice, stream));
    }

    int threads = 256;
    int blocks = (vocab_size + threads - 1) / threads;
    // vocab_size is the LOGITS width (model vocab); the category/allow buffers
    // only cover the tokenizer vocab — padding logits are masked via
    // n_classified (SafeTensors lm_head padding, see json_constrain.cu).
    constrain_mask_allow_kernel<<<blocks, threads, 0, stream>>>(d_logits, dev_.categories(),
                                                                dev_.token_allow(), dev_.allowed_mask(),
                                                                vocab_size,
                                                                /*n_classified=*/vocab_size_,
                                                                need_token_allow_);
    IMP_CUDA_CHECK_LAUNCH();
    last_mask_n_ = vocab_size_;
    last_cat_mask_ = cat_mask;
    last_use_allow_ = need_token_allow_;
}

// ---------------------------------------------------------------------------
// Update FSM with sampled token
// ---------------------------------------------------------------------------

void SchemaConstrainer::update(int32_t token) {
    if (token < 0 || token >= vocab_size_)
        return;

    const auto& text = token_texts_[token];
    // Feed the gate BEFORE the empty-stack guard: in strict optional mode the
    // stack is empty during free generation, and the gate must still see every
    // token to detect the tool-call opener.
    if (preamble_.absorb(token, text)) {
        // Opener just seen in strict mode → install the body FSM (once: the
        // push makes the stack non-empty so this cannot re-fire).
        if (strict_optional_envelope_ && preamble_.in_tool_args() && stack_.empty())
            engage_tool_body();
        return;
    }
    if (stack_.empty())
        return;
    SchemaPhase before = top().phase;
    for (char c : text) {
        if (!sim_advance(stack_, c))
            break;  // illegal char (mask should have prevented this) — stop early
    }
    // parallel_tool_calls (#1002): a strict tool-call body just drained the
    // stack (envelope close consumed). Instead of forcing EOS, re-arm the gate
    // so the model may open another `<tool_call>` (fresh body FSM) or stop.
    if (strict_optional_envelope_ && allow_parallel_ && stack_.empty() && preamble_.in_tool_args()) {
        preamble_.rearm_after_call();
        return;
    }
    if (!stack_.empty()) {
        IMP_LOG_DEBUG("SchemaConstrainer::update token=%d [%s] phase %d->%d stack=%zu", token, text.c_str(),
                      std::to_underlying(before), std::to_underlying(top().phase), stack_.size());
    }
}

// Enum value: a member, then "\n</parameter>". xml_delim_match 1 with an empty buffer is the
// value opener; with a member in the buffer it is a typed '\n' starting the delimiter.
bool SchemaConstrainer::enum_literal_step(std::vector<SchemaFrame>& stk, char c) const {
    SchemaFrame& f = stk.back();
    const auto& lits = f.node->enum_literals;
    if (is_valid_enum_prefix(lits, f.enum_buffer + c)) {
        f.enum_buffer += c;
        const bool member = std::find(lits.begin(), lits.end(), f.enum_buffer) != lits.end();
        if (member && std::none_of(lits.begin(), lits.end(), [&](const std::string& v) {
                return v.size() > f.enum_buffer.size() && v.starts_with(f.enum_buffer);
            })) {
            stk.pop_back();  // complete and no member extends it: done, like LITERAL_VALUE
            sim_fixup_parent(stk);
        }
        return true;
    }
    if (std::find(lits.begin(), lits.end(), f.enum_buffer) == lits.end())
        return false;  // not a member and c does not extend one
    stk.pop_back();
    sim_fixup_parent(stk);
    return sim_advance(stk, c);  // reprocess the terminator in the parent, as NUMBER_VALUE does
}

bool SchemaConstrainer::xml_enum_step(SchemaFrame& f, char c) const {
    const auto& vals = f.xml_enum->enum_values;
    const auto& lits = f.xml_enum->enum_literals;  // raw text in XML: a literal is just a value
    const bool member = std::find(vals.begin(), vals.end(), f.enum_buffer) != vals.end() ||
                        std::find(lits.begin(), lits.end(), f.enum_buffer) != lits.end();
    const int m = f.xml_delim_match;
    if (member && m > 0 && c == kXmlParamDelim[m]) {
        if (++f.xml_delim_match == static_cast<int>(kXmlParamDelim.size())) {
            f.phase = SchemaPhase::XML_PARAMS;
            f.key_buffer.clear();
            f.xml_delim_match = 0;
            f.xml_enum = nullptr;
        }
        return true;
    }
    if (member && c == '\n' && m == 0) {
        f.xml_delim_match = 1;
        return true;
    }
    if (m > 1 || (m == 1 && !f.enum_buffer.empty()) ||
        (!is_valid_enum_prefix(vals, f.enum_buffer + c) && !is_valid_enum_prefix(lits, f.enum_buffer + c)))
        return false;
    f.enum_buffer += c;
    f.xml_delim_match = 0;
    return true;
}

bool SchemaConstrainer::token_legal(const std::string& text) const {
    if (text.empty())
        return true;                        // EOS / special tokens — governed by the category mask
    std::vector<SchemaFrame> sim = stack_;  // deep copy of the frame stack
    for (char c : text) {
        if (!sim_advance(sim, c))
            return false;
    }
    return true;
}

}  // namespace imp
