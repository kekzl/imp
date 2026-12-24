// The pooled ConstraintManagers (json_mode, json_schema, regex, GBNF, enforced tool calls), moved out
// of engine.cpp (B-172 step 8b): checkout at prefill or decode, return at request teardown.

#include "runtime/output/output_capture.h"
#include "runtime/constraint_manager.h"
#include "runtime/request.h"
#include "core/logging.h"
#include "model/model.h"

#include <string>
#include <utility>

namespace imp {

void OutputCapture::ensure_constraints(const std::shared_ptr<Request>& req) {
    const bool tool_enforced = !req->tool_constraint_tools.empty();
    const bool regex_enforced = !req->regex_pattern.empty();
    const bool grammar_enforced = !req->grammar.empty();
    if (!(req->json_mode || !req->json_schema.empty() || tool_enforced || regex_enforced ||
          grammar_enforced) ||
        req->constraints)
        return;

    // Pool key: tool-enforced requests key by their tool-call signature so a
    // pooled manager with matching classified tables is reused (#1002). A
    // regex/grammar request keys by its source for the same reason.
    const std::string pool_key_regex = regex_enforced ? ("regex:" + req->regex_pattern) : std::string();
    const std::string pool_key_grammar = grammar_enforced ? ("gbnf:" + req->grammar) : std::string();
    const std::string pool_key = tool_enforced ? ConstraintManager::tool_call_key(req->tool_constraint_tools,
                                                                                  req->tool_envelope_open,
                                                                                  req->tool_envelope_close,
                                                                                  req->tool_constraint_xml)
                                 : regex_enforced   ? pool_key_regex
                                 : grammar_enforced ? pool_key_grammar
                                                    : req->json_schema;
    req->constraints = constraints_checkout_(pool_key);

    bool enforced = false;
    if (tool_enforced)
        enforced = req->constraints->prepare_tool_call(req->tool_constraint_tools, req->tool_envelope_open,
                                                       req->tool_envelope_close, svc_.model->tokenizer(),
                                                       /*thinking_open=*/req->in_think_block,
                                                       req->tool_constraint_optional, req->tool_gate,
                                                       req->tool_constraint_parallel,
                                                       req->tool_constraint_bare_args,
                                                       req->tool_constraint_xml);
    if (enforced && req->tool_constraint_optional && (req->json_mode || !req->json_schema.empty()) &&
        !req->constraints->prepare_answer(req->json_mode, req->json_schema, svc_.model->tokenizer(),
                                          req->tool_gate, /*thinking_open=*/req->in_think_block))
        IMP_LOG_ERROR("req %d: response schema not enforced beside the strict tool", req->id);
    if (!enforced && regex_enforced)
        enforced = req->constraints->prepare_regex(req->regex_pattern, svc_.model->tokenizer(),
                                                   /*thinking_open=*/req->in_think_block);
    if (!enforced && grammar_enforced)
        enforced = req->constraints->prepare_grammar(req->grammar, svc_.model->tokenizer(),
                                                     /*thinking_open=*/req->in_think_block);
    if (!enforced && (req->json_mode || !req->json_schema.empty()))
        req->constraints->prepare(req->json_mode, req->json_schema, svc_.model->tokenizer(), req->has_tools,
                                  req->tool_gate, /*thinking_open=*/req->in_think_block);
}

std::shared_ptr<ConstraintManager> OutputCapture::constraints_checkout_(const std::string& json_schema) {
    // Prefer a pooled manager that already classified this schema or grammar
    // (the key is the schema string, or "gbnf:" + the grammar source).
    if (!json_schema.empty()) {
        for (auto it = constraint_pool_.begin(); it != constraint_pool_.end(); ++it) {
            const std::string& cached_gbnf = (*it)->cached_grammar();
            if ((*it)->cached_schema() == json_schema ||
                (!cached_gbnf.empty() && json_schema == "gbnf:" + cached_gbnf)) {
                auto cm = std::move(*it);
                constraint_pool_.erase(it);
                return cm;
            }
        }
    }
    if (!constraint_pool_.empty()) {
        auto cm = std::move(constraint_pool_.back());
        constraint_pool_.pop_back();
        return cm;
    }
    return std::make_shared<ConstraintManager>();
}

void OutputCapture::constraints_return(std::shared_ptr<ConstraintManager> cm) {
    if (!cm)
        return;
    cm->reset();
    constexpr size_t kMaxConstraintPool = 8;
    if (constraint_pool_.size() < kMaxConstraintPool)
        constraint_pool_.push_back(std::move(cm));
}

}  // namespace imp
