#pragma once

#include "compute/grammar_constrain.h"
#include "compute/json_constrain.h"
#include "compute/regex_constrain.h"
#include "compute/schema_constrain.h"
#include "compute/json_schema.h"
#include "model/tokenizer.h"
#include "runtime/tool_call_gate.h"
#include "core/logging.h"
#include <memory>
#include <string>
#include <cstdint>
#include <vector>

namespace imp {

// Manages JSON and JSON-schema constrained decoding.
// Caches the schema constrainer across requests with identical schemas
// to avoid re-parsing and re-classifying ~151K tokens per request.
class ConstraintManager {
public:
    ConstraintManager() = default;

    // Prepare constraints for a request. Call before building InferenceState.
    // json_mode: enforce valid JSON syntax
    // json_schema: enforce JSON matching this schema string (empty = disabled)
    // tokenizer: needed for lazy init
    // has_tools: true enters tool-aware mode (schema/json mask applies only
    //   to free-text JSON, not tool bodies)
    // tool_gate: tool-tag pair the gate watches for (has_tools only)
    void prepare(bool json_mode, const std::string& json_schema, Tokenizer* tokenizer, bool has_tools = false,
                 const ToolCallGate& tool_gate = {}, bool thinking_open = true);

    // Enforced tool calling (#1002): constrain generation to a tool-call
    // envelope with a TOOL_CALL schema FSM (see build_tool_call_schema).
    // tools: (name, parameter-schema JSON) per callable tool.
    //
    // optional=false (tool_choice=required / forced function): envelope
    //   FORCED from token 1 (after any <think>), a tool call is mandatory.
    // optional=true (OpenAI strict:true, model-chosen call): envelope NOT
    //   forced, the tool-aware preamble gate lets free text/a plain answer
    //   pass; only if the model emits the opener does the body FSM enforce
    //   the arguments. `tool_gate` is the tag pair the gate watches for
    //   (ChatML only for now, non-ChatML families decline).
    //
    // Returns false when the schemas are not enforceable; caller keeps the
    // prompt-hint behavior (optionally calling prepare() for json fallback).
    // parallel (strict optional mode only): true = may emit several tool
    //   calls (each body enforced); false = at most one, then EOS.
    // bare_args (Llama3 `<function=NAME>{args}</function>`): constraint root
    //   is the single tool's bare parameter schema (body = arguments object),
    //   not a TOOL_CALL {"name","arguments"} wrapper.
    // xml (Qwen-Coder / Qwen3.6 templates): body inside <tool_call> is the
    //   XML dialect (<function=NAME><parameter=KEY>, raw-text values);
    //   XML_TOOL_CALL grammar enforces it (see build_xml_tool_call_schema).
    [[nodiscard]] bool prepare_tool_call(const std::vector<std::pair<std::string, std::string>>& tools,
                                         const std::string& envelope_open, const std::string& envelope_close,
                                         Tokenizer* tokenizer, bool thinking_open, bool optional = false,
                                         const ToolCallGate& tool_gate = {}, bool parallel = true,
                                         bool bare_args = false, bool xml = false);

    // After prepare_tool_call(optional=true): the response schema / JSON mode of the same request (B-225).
    // The text answer is held to it, a tool call to the tool's schema; one of the two masks at any step.
    // false = nothing to enforce, only the tool stays bound.
    [[nodiscard]] bool prepare_answer(bool json_mode, const std::string& json_schema, Tokenizer* tokenizer,
                                      const ToolCallGate& tool_gate, bool thinking_open);

    // Cache/pool key for a tool-call constraint — shared by the engine's
    // constraint pool lookup and the internal classified-table cache. The body
    // dialect is part of the key: the same tool set builds a different grammar
    // (JSON TOOL_CALL vs XML) per dialect.
    static std::string tool_call_key(const std::vector<std::pair<std::string, std::string>>& tools,
                                     const std::string& envelope_open, const std::string& envelope_close,
                                     bool xml = false) {
        std::string key = (xml ? "xml-tool-call:" : "tool-call:") + envelope_open + "\x1f" + envelope_close;
        for (auto& [name, params] : tools)
            key.append("\x1f").append(name).append("\x1e").append(params);
        return key;
    }

    // The constrainer that masks the next token (nullptr if not active). Read per step (bind_constrainers).
    JsonConstrainer* json_constrainer() const noexcept {
        if (answer_masks_())
            return answer_->json_constrainer();
        return active_json_ ? json_constrainer_.get() : nullptr;
    }
    SchemaConstrainer* schema_constrainer() const noexcept {
        if (answer_masks_())
            return answer_->schema_constrainer();
        return active_schema_ ? schema_constrainer_.get() : nullptr;
    }
    RegexConstrainer* regex_constrainer() const noexcept {
        return active_regex_ ? regex_constrainer_.get() : nullptr;
    }
    GrammarConstrainer* grammar_constrainer() const noexcept {
        return active_grammar_ ? grammar_constrainer_.get() : nullptr;
    }

    // Constrain output to a regular expression (docs/ROADMAP.md gap 4). The
    // engine behind it is the same RegexNfa that backs JSON-Schema `pattern`.
    // Returns false on an unsupported/malformed pattern — the caller then
    // declines constrained decoding rather than enforcing a wrong grammar.
    [[nodiscard]] bool prepare_regex(const std::string& pattern, Tokenizer* tokenizer, bool thinking_open = true);

    // Constrain output to a GBNF grammar (docs/ROADMAP.md gap 8). Same contract
    // as prepare_regex one step up the Chomsky hierarchy: the engine is a
    // pushdown simulator, so recursive and balanced formats are expressible.
    // Returns false on a grammar that does not compile — the caller then
    // declines constrained decoding rather than enforcing a wrong grammar.
    [[nodiscard]] bool prepare_grammar(const std::string& gbnf, Tokenizer* tokenizer, bool thinking_open = true);

    // Update FSM state after sampling a token.
    void update(int32_t token);

    // Reset FSM state (call when request finishes).
    void reset();

    // FSM state of every active constrainer as a value (sampled constrained verify, row 125):
    // snapshot, mask + update along the drafts, restore. No device buffers, no caches.
    struct Snapshot {
        JsonConstrainer::Snapshot json;
        SchemaConstrainer::Snapshot schema;
        RegexConstrainer::Snapshot regex;
        GrammarConstrainer::Snapshot grammar;
        std::vector<Snapshot> answer;  // 0 or 1: prepare_answer's
    };
    [[nodiscard]] Snapshot snapshot() const;
    void restore(const Snapshot& s);
    // The last apply_mask's verdict on `tok` for the constrainer that masks (apply_constraint_mask
    // precedence: grammar > regex > schema > json); true when none is active.
    [[nodiscard]] bool last_mask_allows(int32_t tok) const;

    // Check if any constraint is active.
    bool is_active() const noexcept {
        return active_json_ || active_schema_ || active_regex_ || active_grammar_;
    }
    bool has_json() const noexcept { return active_json_; }

    // Schema string of the cached (initialized) schema constrainer — lets the
    // engine's manager pool prefer an instance that already classified this
    // schema over re-classifying the vocab.
    const std::string& cached_schema() const noexcept { return cached_schema_string_; }

    // Same idea for grammars: classifying ~151K tokens against a fresh grammar
    // is the expensive part, so the engine's pool prefers an instance that has
    // already seen this source.
    const std::string& cached_grammar() const noexcept { return cached_grammar_string_; }

private:
    // The answer's constrainer masks unless a strict call body is open.
    [[nodiscard]] bool answer_masks_() const noexcept {
        return answer_active_ && !(schema_constrainer_ && schema_constrainer_->in_tool_args());
    }
    [[nodiscard]] bool answer_started_() const noexcept {
        return (active_json_ && json_constrainer_->answer_started()) ||
               (active_schema_ && schema_constrainer_->answer_started());
    }

    std::unique_ptr<ConstraintManager> answer_;  // kept across requests for its classified tables
    bool answer_active_ = false;
    std::unique_ptr<JsonConstrainer> json_constrainer_;
    std::unique_ptr<SchemaConstrainer> schema_constrainer_;
    std::unique_ptr<RegexConstrainer> regex_constrainer_;
    std::unique_ptr<GrammarConstrainer> grammar_constrainer_;
    std::string cached_schema_string_;
    std::string cached_grammar_string_;
    bool active_json_ = false;
    bool active_schema_ = false;
    bool active_regex_ = false;
    bool active_grammar_ = false;
};

}  // namespace imp
