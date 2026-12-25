#include "runtime/constraint_manager.h"
#include <utility>

namespace imp {

namespace {

int32_t detect_think_close(Tokenizer* tokenizer) {
    if (!tokenizer)
        return -1;
    int32_t close = tokenizer->find_token("</think>");
    if (close < 0)
        return -1;
    if (tokenizer->find_token("<think>") < 0)
        return -1;
    return close;
}

struct ToolDialect {
    std::vector<int32_t> open_tokens;
    std::vector<int32_t> close_tokens;
    std::string open_prefix;
    std::string close_suffix;

    bool empty() const {
        return open_tokens.empty() && close_tokens.empty() && open_prefix.empty() && close_suffix.empty();
    }
};

// Resolves the gate's tool tags into token IDs (gate.tokens: where the vocab has them as single
// special tokens) plus char-level prefix/suffix fallbacks. Pair per dialect: server tool_call_dialect.h.
ToolDialect resolve_tool_dialect(Tokenizer* tokenizer, const ToolCallGate& gate) {
    ToolDialect d;
    if (!tokenizer)
        return d;
    d.open_prefix = gate.open;
    d.close_suffix = gate.close;
    if (gate.tokens) {
        if (int32_t id = tokenizer->find_token(gate.open); id >= 0)
            d.open_tokens.push_back(id);
        if (int32_t id = tokenizer->find_token(gate.close); id >= 0)
            d.close_tokens.push_back(id);
    }
    return d;
}

}  // namespace

void ConstraintManager::prepare(bool json_mode, const std::string& json_schema, Tokenizer* tokenizer,
                                bool thinking_open) {
    active_json_ = false;
    active_schema_ = false;
    // A pooled manager carries the previous request's flags; leaving these set
    // would let a stale regex/grammar constrainer mask a JSON/tool request.
    active_regex_ = false;
    active_grammar_ = false;

    const int32_t think_close = detect_think_close(tokenizer);

    // Budget only when THIS REQUEST is reasoning: keyed off the tokenizer it unmasked 8192 tokens of a
    // request that never emits </think>. Otherwise 0, more lets ```json fences leak around valid JSON.
    const int preamble_budget = thinking_open && think_close >= 0 ? kThinkPreambleBudget : 0;
    auto configure_gate = [&](auto* constrainer) {
        constrainer->set_alternatives({});
        constrainer->set_preamble(think_close, preamble_budget, thinking_open);
    };

    // Free-form object schema ({"type":"object"} without properties/enum) is
    // semantically json_object, so it routes to the any-JSON constrainer
    // (whole-token validated, no schema machinery).
    //
    // The schema FSM can also take it since #1729 (a property-less object
    // parses as additionalProperties: true, free keys/values), so this route
    // is now a cost choice, not a correctness one: same language, cheaper.
    bool use_schema = !json_schema.empty();
    if (use_schema) {
        auto probe = parse_json_schema(json_schema);
        const SchemaNode* probe_res = probe ? resolve_schema_ref(probe.get(), probe.get()) : nullptr;
        if (schema_is_free_form_object(probe_res)) {
            IMP_LOG_INFO("ConstraintManager: free-form object schema → any-JSON constrainer");
            use_schema = false;
            json_mode = true;
        }
    }

    if (use_schema) {
        if (schema_constrainer_ && schema_constrainer_->is_initialized() &&
            json_schema == cached_schema_string_) {
            configure_gate(schema_constrainer_.get());
            schema_constrainer_->rewind();
            active_schema_ = true;
        } else {
            auto schema = parse_json_schema(json_schema);
            if (schema) {
                schema_constrainer_ = std::make_unique<SchemaConstrainer>();
                if (tokenizer && schema_constrainer_->init(*tokenizer, std::move(schema))) {
                    cached_schema_string_ = json_schema;
                    configure_gate(schema_constrainer_.get());
                    schema_constrainer_->rewind();
                    active_schema_ = true;
                } else {
                    IMP_LOG_ERROR("Failed to initialize schema constrainer");
                    schema_constrainer_.reset();
                    cached_schema_string_.clear();
                }
            } else {
                IMP_LOG_ERROR("Failed to parse JSON schema");
            }
        }
        return;
    }

    if (json_mode) {
        if (!json_constrainer_) {
            json_constrainer_ = std::make_unique<JsonConstrainer>();
            if (!tokenizer || !json_constrainer_->init(*tokenizer)) {
                IMP_LOG_ERROR("Failed to initialize JSON constrainer");
                json_constrainer_.reset();
                return;
            }
        }
        configure_gate(json_constrainer_.get());
        json_constrainer_->rewind();
        active_json_ = true;
    }
}

bool ConstraintManager::prepare_tool_call(const std::vector<std::pair<std::string, std::string>>& tools,
                                          const std::string& envelope_open, const std::string& envelope_close,
                                          Tokenizer* tokenizer, bool thinking_open, bool optional,
                                          const ToolCallGate& tool_gate, bool parallel, bool bare_args,
                                          bool xml) {
    active_json_ = false;
    active_schema_ = false;
    // A pooled manager carries the previous request's flags; leaving these set
    // would let a stale regex/grammar constrainer mask a JSON/tool request.
    active_regex_ = false;
    active_grammar_ = false;
    answer_active_ = false;

    // Strict OPTIONAL mode: the model emits the envelope freely, the gate watches for its opener. The
    // server picks the dialect (collect_strict_tool_constraint, JSON-envelope dialects only); here the
    // gate must open the envelope the server chose (B-179 T-4: both sides used to test for ChatML).
    ToolDialect dialect;
    if (optional) {
        dialect = resolve_tool_dialect(tokenizer, tool_gate);
        if (dialect.open_prefix.empty() || !envelope_open.starts_with(dialect.open_prefix)) {
            IMP_LOG_WARN(
                "ConstraintManager: strict optional envelope \"%s\" is not opened by the tool gate \"%s\": "
                "server and engine disagree, keeping prompt-hint tool choice",
                envelope_open.c_str(), dialect.open_prefix.c_str());
            return false;
        }
    }

    // Llama3 bare-args: the `<function=NAME>{args}</function>` body IS the
    // arguments object, so the constraint root is the tool's parameter schema
    // (the envelope carries the name); otherwise the ChatML TOOL_CALL wrapper.
    std::unique_ptr<SchemaNode> schema;
    if (bare_args) {
        if (tools.size() != 1) {
            IMP_LOG_INFO("ConstraintManager: bare-args tool call needs exactly one tool");
            return false;
        }
        schema = build_bare_args_schema(tools[0].second);
        if (!schema) {
            IMP_LOG_INFO("ConstraintManager: bare-args parameter schema not enforceable");
            return false;
        }
    } else if (xml) {
        schema = build_xml_tool_call_schema(tools);
    } else {
        schema = build_tool_call_schema(tools);
    }
    if (!schema) {
        IMP_LOG_INFO("ConstraintManager: tool schemas not enforceable — keeping prompt-hint tool choice");
        return false;
    }

    // Cache key: envelope + per-tool (name, schema) + body dialect. Mode
    // (forced vs optional) is NOT keyed: it only changes the envelope/gate
    // config, not the vocab classification, so both share the classified tables.
    const std::string key = tool_call_key(tools, envelope_open, envelope_close, xml);

    const int32_t think_close = detect_think_close(tokenizer);
    // Thinking models deliberate inside <think>; the envelope enforces right
    // after the close. Forced calls enforce from token 1; optional calls keep
    // the tool-deliberation slack (#840) for prose before the tag.
    int preamble_budget;
    if (thinking_open && think_close >= 0)
        preamble_budget = kThinkPreambleBudget;
    else if (optional)
        preamble_budget = 512;
    else
        preamble_budget = 0;

    if (!(schema_constrainer_ && schema_constrainer_->is_initialized() && key == cached_schema_string_)) {
        schema_constrainer_ = std::make_unique<SchemaConstrainer>();
        if (!tokenizer || !schema_constrainer_->init(*tokenizer, std::move(schema))) {
            IMP_LOG_ERROR("Failed to initialize tool-call schema constrainer");
            schema_constrainer_.reset();
            cached_schema_string_.clear();
            return false;
        }
        cached_schema_string_ = key;
    }
    schema_constrainer_->set_alternatives({});
    schema_constrainer_->set_envelope(envelope_open, envelope_close);
    schema_constrainer_->set_strict_optional_envelope(optional);
    tool_opener_ = dialect.open_prefix;
    // parallel_tool_calls only re-arms in strict optional mode; forced calls
    // remain single (their gate is not tool-aware, so re-arm never fires).
    schema_constrainer_->set_allow_parallel(optional && parallel);
    if (optional) {
        schema_constrainer_->set_preamble_with_tools(think_close, preamble_budget, dialect.open_tokens,
                                                     dialect.close_tokens, dialect.open_prefix,
                                                     dialect.close_suffix, thinking_open,
                                                     /*strict_tool=*/true);
    } else {
        schema_constrainer_->set_preamble(think_close, preamble_budget, thinking_open);
    }
    schema_constrainer_->rewind();
    active_schema_ = true;
    IMP_LOG_INFO("ConstraintManager: enforcing %s tool call (%zu tool(s), %s body, envelope %zu+%zu chars)",
                 optional ? "optional (strict)" : "forced", tools.size(), xml ? "XML" : "JSON",
                 envelope_open.size(), envelope_close.size());
    return true;
}

bool ConstraintManager::prepare_answer(bool json_mode, const std::string& json_schema, Tokenizer* tokenizer,
                                       bool thinking_open) {
    answer_active_ = false;
    if (!active_schema_ || (!json_mode && json_schema.empty()))
        return false;
    if (!answer_)
        answer_ = std::make_unique<ConstraintManager>();
    answer_->prepare(json_mode, json_schema, tokenizer, thinking_open);
    answer_active_ = answer_->is_active();
    if (answer_active_) {
        schema_constrainer_->begin_choice(choice_, tool_opener_);
        refresh_choice_();
    }
    return answer_active_;
}

void ConstraintManager::refresh_choice_() {
    MaskAlternatives alt = choice_.alternatives();
    if (answer_->active_schema_)
        answer_->schema_constrainer_->set_alternatives(std::move(alt));
    else if (answer_->active_json_)
        answer_->json_constrainer_->set_alternatives(std::move(alt));
}

void ConstraintManager::update_call_or_answer_(int32_t token) {
    if (choice_.state().stage == CallOrAnswer::Stage::kAnswer) {
        answer_->update(token);  // a "<tool_call>" inside one of its strings opens nothing
        return;
    }
    const bool thinking = !answer_->answer_started_() &&
                          choice_.state().stage == CallOrAnswer::Stage::kChoice;
    const bool was_call = schema_constrainer_->in_tool_args();
    schema_constrainer_->update(token);
    if (was_call || schema_constrainer_->in_tool_args()) {
        choice_.call_opened();
    } else if (thinking) {
        answer_->update(token);
        if (answer_->answer_started_() && choice_.text(token).find_first_of("{[") != std::string::npos)
            choice_.answer_began();  // the model skipped its think block
    } else if (!choice_.consume(token)) {
        answer_->update(token);
    }
    refresh_choice_();
}

bool ConstraintManager::prepare_regex(const std::string& pattern, Tokenizer* tokenizer,
                                     bool thinking_open) {
    active_regex_ = false;
    active_json_ = false;
    active_schema_ = false;
    if (pattern.empty() || !tokenizer)
        return false;
    if (!regex_constrainer_)
        regex_constrainer_ = std::make_unique<RegexConstrainer>();
    // Same pattern this pooled manager already serves: skip re-compiling and
    // re-classifying ~151K tokens, keeping the warm mask cache. Avoids a full
    // vocabulary classification per request when a client pins one pattern
    // (#1568).
    const bool reuse = regex_constrainer_->is_initialized() && regex_constrainer_->pattern() == pattern;
    // vocab_size here is the LOGITS width; the constrainer clamps its own
    // classification to the tokenizer vocab (SafeTensors models pad lm_head
    // past it, so an unclamped index would read out of bounds).
    if (!reuse && !regex_constrainer_->init(pattern, tokenizer)) {
        IMP_LOG_WARN("ConstraintManager: regex '%s' rejected — not enforcing it", pattern.c_str());
        return false;
    }
    const int32_t think_close = detect_think_close(tokenizer);
    if (think_close >= 0)
        regex_constrainer_->set_preamble(think_close, kThinkPreambleBudget, thinking_open);
    regex_constrainer_->rewind();
    active_regex_ = true;
    IMP_LOG_INFO("ConstraintManager: constraining output to regex '%s'%s", pattern.c_str(),
                 reuse ? " (reused classification)" : "");
    return true;
}

bool ConstraintManager::prepare_grammar(const std::string& gbnf, Tokenizer* tokenizer, bool thinking_open) {
    active_grammar_ = false;
    active_regex_ = false;
    active_json_ = false;
    active_schema_ = false;
    if (gbnf.empty() || !tokenizer)
        return false;
    // Same grammar this pooled manager already serves: skip re-compiling and
    // re-classifying ~151K tokens, and keep the warm mask cache — an agent that
    // pins one grammar sends it on every request.
    const bool reuse = grammar_constrainer_ && grammar_constrainer_->is_initialized() &&
                       grammar_constrainer_->source() == gbnf;
    if (!reuse) {
        if (!grammar_constrainer_)
            grammar_constrainer_ = std::make_unique<GrammarConstrainer>();
        // vocab_size here is the LOGITS width; the constrainer clamps its own
        // classification to the tokenizer vocab (SafeTensors models pad lm_head
        // past it, so an unclamped index would read out of bounds).
        if (!grammar_constrainer_->init(gbnf, tokenizer)) {
            IMP_LOG_WARN("ConstraintManager: GBNF grammar rejected (%s) — not enforcing it",
                         grammar_constrainer_->error().c_str());
            cached_grammar_string_.clear();
            return false;
        }
    }
    const int32_t think_close = detect_think_close(tokenizer);
    if (think_close >= 0)
        grammar_constrainer_->set_preamble(think_close, kThinkPreambleBudget, thinking_open);
    grammar_constrainer_->rewind();
    active_grammar_ = true;
    cached_grammar_string_ = gbnf;
    IMP_LOG_INFO("ConstraintManager: constraining output to a GBNF grammar (%zu bytes)", gbnf.size());
    return true;
}

void ConstraintManager::update(int32_t token) {
    if (answer_active_) {
        update_call_or_answer_(token);
        return;
    }
    // false = the sampled token is outside the language (apply_mask should prevent it).
    if (active_grammar_ && grammar_constrainer_) {
        if (!grammar_constrainer_->update(token))
            IMP_LOG_WARN("ConstraintManager: sampled token %d is outside the grammar", token);
    } else if (active_regex_ && regex_constrainer_) {
        if (!regex_constrainer_->update(token))
            IMP_LOG_WARN("ConstraintManager: sampled token %d is outside the regex language", token);
    } else if (active_schema_ && schema_constrainer_) {
        schema_constrainer_->update(token);
    } else if (active_json_ && json_constrainer_) {
        json_constrainer_->update(token);
    }
}

ConstraintManager::Snapshot ConstraintManager::snapshot() const {
    // The members, not the accessors: those name the one that masks now.
    Snapshot s;
    if (active_grammar_)
        s.grammar = grammar_constrainer_->snapshot();
    if (active_regex_)
        s.regex = regex_constrainer_->snapshot();
    if (active_schema_)
        s.schema = schema_constrainer_->snapshot();
    if (active_json_)
        s.json = json_constrainer_->snapshot();
    if (answer_active_) {
        s.answer.push_back(answer_->snapshot());
        s.choice = choice_.state();
    }
    return s;
}

void ConstraintManager::restore(const Snapshot& s) {
    if (active_grammar_)
        grammar_constrainer_->restore(s.grammar);
    if (active_regex_)
        regex_constrainer_->restore(s.regex);
    if (active_schema_)
        schema_constrainer_->restore(s.schema);
    if (active_json_)
        json_constrainer_->restore(s.json);
    if (answer_active_ && !s.answer.empty()) {
        answer_->restore(s.answer.front());
        choice_.restore(s.choice);
        refresh_choice_();
    }
}

bool ConstraintManager::last_mask_allows(int32_t tok) const {
    if (const GrammarConstrainer* g = grammar_constrainer())
        return g->last_mask_allows(tok);
    if (const RegexConstrainer* r = regex_constrainer())
        return r->last_mask_allows(tok);
    if (const SchemaConstrainer* sc = schema_constrainer())
        return sc->last_mask_allows(tok);
    if (const JsonConstrainer* j = json_constrainer())
        return j->last_mask_allows(tok);
    return true;
}

void ConstraintManager::reset() {
    if (answer_active_)
        answer_->reset();
    answer_active_ = false;
    if (active_grammar_ && grammar_constrainer_) {
        grammar_constrainer_->rewind();
    } else if (active_regex_ && regex_constrainer_) {
        regex_constrainer_->rewind();
    } else if (active_schema_ && schema_constrainer_) {
        schema_constrainer_->rewind();
    } else if (active_json_ && json_constrainer_) {
        json_constrainer_->rewind();
    }
    active_json_ = false;
    active_schema_ = false;
    // A pooled manager carries the previous request's flags; leaving these set
    // would let a stale regex/grammar constrainer mask a JSON/tool request.
    active_regex_ = false;
    active_grammar_ = false;
}

}  // namespace imp
