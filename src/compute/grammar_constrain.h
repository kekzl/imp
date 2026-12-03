#pragma once

#include "compute/constrain_device_buffers.h"

#include "compute/gbnf_grammar.h"
#include "compute/preamble_gate.h"
#include "model/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace imp {

// Constrains generation to a context-free grammar (GBNF, docs/ROADMAP.md gap 8). Decode-time
// wrapper around GbnfMatcher, same apply_mask contract as JsonConstrainer/SchemaConstrainer/
// RegexConstrainer. State is a parse-continuation stack (context-free, not NFA states); UTF-8
// assembly handles BPE tokens split mid-character. Anchored: EOS allowed only once the
// derivation of `root` completes.

class GrammarConstrainer {
public:
    GrammarConstrainer() = default;
    ~GrammarConstrainer();
    GrammarConstrainer(const GrammarConstrainer&) = delete;
    GrammarConstrainer& operator=(const GrammarConstrainer&) = delete;

    // Compiles `gbnf` and classifies the tokenizer vocabulary. Returns false on
    // a grammar that does not compile — the caller then declines constrained
    // decoding rather than enforcing something nobody wrote.
    [[nodiscard]] bool init(const std::string& gbnf, Tokenizer* tokenizer);

    // Grammar-only init for unit tests: no tokenizer, no device buffers. Only
    // update_text/is_done/would_accept work afterwards.
    [[nodiscard]] bool init_grammar_only(const std::string& gbnf);

    bool is_initialized() const { return initialized_; }

    // Back to the start of `root`, keeping the compiled grammar and the
    // classified vocabulary (both are the expensive parts).
    void rewind();

    // Mask logits in place: every token that would leave the language is driven
    // to -inf. No-op while the preamble gate is open.
    void apply_mask(float* d_logits, int vocab_size, cudaStream_t stream);

    // Advance with the token the sampler actually chose. Returns false if that
    // token was not in the language (should not happen when apply_mask ran).
    [[nodiscard]] bool update(int32_t token_id);

    // Advance by raw text — the path unit tests use.
    [[nodiscard]] bool update_text(const std::string& text) { return matcher_.update_text(text); }

    // True when the derivation is complete, i.e. stopping here is legal.
    bool is_done() const { return initialized_ && matcher_.is_done(); }

    // Would `text` keep the output inside the language? Does not advance.
    [[nodiscard]] bool would_accept(const std::string& text) const { return !initialized_ || matcher_.would_accept(text); }

    // See JsonConstrainer::set_preamble — lets a reasoning model emit its
    // <think> block before the constraint engages.
    void set_preamble(int32_t close_token, int max_tokens = kThinkPreambleBudget, bool thinking_open = true) {
        preamble_.configure(close_token, max_tokens, thinking_open);
    }
    PreambleGate& preamble() { return preamble_; }

    const std::string& source() const { return source_; }
    const std::string& error() const { return error_; }

    // FSM state as a value (matcher + preamble gate), no device buffers or caches (sampled verify, row 125).
    struct Snapshot {
        GbnfMatcher::State matcher;
        PreambleGate preamble;
    };
    Snapshot snapshot() const { return {matcher_.snapshot(), preamble_}; }
    void restore(const Snapshot& s) {
        matcher_.restore(s.matcher);
        preamble_ = s.preamble;
    }
    // The last apply_mask's verdict on `tok`; true when that call masked nothing.
    [[nodiscard]] bool last_mask_allows(int32_t tok) const {
        return last_allow_ == nullptr || (tok >= 0 && tok < last_mask_n_ && (*last_allow_)[tok] != 0);
    }

private:
    // Per-token allow list for the current state, cached: recomputing it walks
    // the whole vocabulary, which is far too slow to do every step.
    const std::vector<uint8_t>& allow_for_current_state(int vocab_size);

    // The list the last apply_mask uploaded (a mask_cache_ entry) and its classified width; null = none.
    const std::vector<uint8_t>* last_allow_ = nullptr;
    int last_mask_n_ = 0;

    bool initialized_ = false;
    int vocab_size_ = 0;
    std::string source_;
    std::string error_;

    GbnfMatcher matcher_;

    std::vector<std::string> token_texts_;
    std::vector<int32_t> eos_ids_;

    std::map<std::vector<int32_t>, std::vector<uint8_t>> mask_cache_;

    ConstrainDeviceBuffers dev_;
    PreambleGate preamble_;
};

}  // namespace imp
