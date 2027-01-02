#pragma once

#include <vector>
#include <cstdint>
#include <chrono>
#include <string>
#include <memory>
#include <span>
#include "model/chat_template.h"
#include "runtime/lane_needs.h"
#include "runtime/tool_call_gate.h"
#include "runtime/spec_request.h"
#include "runtime/spec_mask_econ.h"
#include "runtime/spec/ngram_turn.h"
#include "exec/sae_token.h"
#include "model/vision_spans.h"
#include "vision/video_evs.h"

namespace imp {

// Forward declares to keep CUDA / buffer headers out of this widely-included file.
struct ImageData;
struct QwenPatches;  // vision/image_processor.h
struct AudioFeatures;  // audio/audio_features.h
class Buffer;      // src/core/buffer.h
struct PhraseBanState;  // runtime/phrase_ban.h
struct CfgState;        // runtime/cfg_guidance.h

// Per-token log probability information (for logprobs output)
struct TokenLogprob {
    int32_t token;
    float logprob;
    std::string text;
};

struct TokenLogprobInfo {
    float logprob{};                // logprob of the sampled token
    std::string text;               // decoded text of the sampled token
    std::vector<TokenLogprob> top;  // top_logprobs alternatives
};

inline constexpr int kMaxPromptLogprobs = 20;

// Logit lens (roadmap row 115): final norm + LM head on the residual after one layer.
struct LogitLensLayer {
    float logprob{};                // of the token the step sampled
    int32_t rank{};                 // 1-based rank of that token
    float entropy{};                // nats
    std::vector<TokenLogprob> top;  // top-N at this layer
};

// Teacher-forced prompt logprobs, row p = log p(input_tokens[p+1] | input_tokens[0..p]).
struct PromptLogprobs {
    int top_n = 0;
    int rows = 0;                  // rows written so far
    std::vector<float> token_lp;   // [n_prompt-1]
    std::vector<int32_t> rank;     // [n_prompt-1], 1-based rank of the prompt token
    std::vector<int32_t> top_ids;  // [(n_prompt-1) * top_n], best first
    std::vector<float> top_lp;     // [(n_prompt-1) * top_n]
};

// SWAPPED (#2486): a decoding request whose KV went to host memory when the pool ran dry;
// holds no KV blocks, keeps its recurrent slot, resumes as DECODING once blocks free up.
enum class RequestStatus { PENDING, PREFILLING, DECODING, FINISHED, CANCELLED, SWAPPED };

// Why a CANCELLED request was cancelled. Most cancellations are indistinguishable to a
// caller and stay `None`; the one actionable case (prompt needs more KV blocks than the
// pool can ever hold) gets its own reason so the API returns a typed error. Invariant I6.
// KvCapacity: the KV pool can never hold this prompt. RecurrentCapacity: the GDN/SSM
// state slab cannot be committed and nothing is running that would hand one back. Both
// are non-transient and surface as IMP_ERROR_CAPACITY / HTTP 503; retrying fixes neither.
enum class CancelReason { None, KvCapacity, RecurrentCapacity };

const char* request_status_name(RequestStatus status);

// A decode row whose generation ended after the step's batch was scheduled (a pipeline drain
// finishes rows and frees their KV): no KV block to append, nothing to cancel (#2361).
[[nodiscard]] inline bool decode_row_retired(RequestStatus status, size_t n_output, int max_tokens) {
    return status == RequestStatus::FINISHED || status == RequestStatus::CANCELLED ||
           (max_tokens > 0 && n_output >= static_cast<size_t>(max_tokens));
}

struct Request {
    int id = 0;
    // The id the CALLER knows this request by (the server's `imp-N`), also what the HTTP
    // response carries; `id` above is the engine's own counter and the two never met (#1582).
    // Empty for direct API users; add_request() emits the join line when set.
    std::string trace_id;
    RequestStatus status = RequestStatus::PENDING;

    std::vector<int32_t> input_tokens;
    std::vector<int32_t> output_tokens;

    // Teacher-forced decode (imp_set_forced_decode): the per-step decode emits forced_decode[i]
    // instead of its i-th sampled token. Pipeline, graph loop and speculation stay off meanwhile.
    std::vector<int32_t> forced_decode;
    size_t forced_pos = 0;
    [[nodiscard]] bool forcing() const { return forced_pos < forced_decode.size(); }
    [[nodiscard]] int32_t take_forced(int32_t sampled) {
        return forcing() ? forced_decode[forced_pos++] : sampled;
    }
    // With logprobs on, a forcing step scores the token it is about to emit: sum of -log p and count.
    double forced_nll_sum = 0.0;
    int forced_nll_n = 0;
    [[nodiscard]] int32_t scored_token(int32_t sampled) const {
        return forcing() ? forced_decode[forced_pos] : sampled;
    }
    void note_scored(float logprob) {
        forced_nll_sum -= forcing() ? static_cast<double>(logprob) : 0.0;
        forced_nll_n += static_cast<int>(forcing());
    }

    int max_tokens = 256;
    // > 0 when max_tokens is the remaining context (imp-server default): KV admission, pool growth
    // and graph-loop reservation plan in steps of plan_tokens (planning_max_tokens), max_tokens
    // stays the hard stop. 0 = plan with max_tokens.
    int plan_tokens = 0;
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    int seed = -1;
    // Unseeded sampler base, fixed at the first draw: output index i draws with draw_base + i (a draft drawn
    // with that seed guesses the verify row, coupled MTP drafts).
    mutable unsigned draw_base = 0;
    mutable bool draw_base_set = false;
    float min_p = 0.0f;               // Min probability threshold (0 = disabled)
    float typical_p = 1.0f;           // Locally typical sampling (1.0 = disabled)
    float repetition_penalty = 1.0f;  // >1 penalizes repeats (multiplicative)
    float frequency_penalty = 0.0f;   // Subtractive per-occurrence
    float presence_penalty = 0.0f;    // Subtractive binary (appeared or not)
    int repeat_last_n = 0;            // How many recent tokens to scan for penalties (0 = all)
    float dry_multiplier = 0.0f;      // DRY penalty scale (0 = disabled)
    float dry_base = 1.75f;           // DRY exponential base
    int dry_allowed_length = 2;       // N-grams at or below this not penalized
    int dry_penalty_last_n = 0;       // How far back to scan (0 = all)
    int mirostat = 0;                 // 0=off, 2=Mirostat v2
    float mirostat_tau = 5.0f;        // Target entropy
    float mirostat_eta = 0.1f;        // Learning rate
    float mirostat_mu = 0.0f;         // Running variable (persists across tokens, init = 2*tau)
    bool ignore_eos = false;          // Don't stop on EOS (benchmark mode)
    // FINISHED under the decode pipeline, KV hashes / snapshots published at the drain:
    // a delivery before that races a fast client's next turn against the publish.
    bool release_pending = false;
    // n-gram speculation bookkeeping: consecutive draft misses, per-request acceptance economics,
    // and the sticky give-up flag returning the request to the async graph loop once the context
    // proved draft-poor (speculative.give_up_after) or acceptance-poor (e.g. number tables).
    int spec_consecutive_misses = 0;
    int spec_verifies = 0;
    long long spec_drafted = 0;
    long long spec_accepted = 0;
    // Tokens this request's verify steps EMITTED. Reported next to drafted and
    // accepted: accepted/drafted is the head's hit rate, emitted/verifies is
    // what the caller actually bought, and only the second one prices the step.
    long long spec_emitted = 0;
    bool spec_ngram_given_up = false;
    int spec_last_giveup_pos = 0;  // output size at last give-up (burst re-arm)
    int spec_rearm_after = 128;    // tokens of the plain burst after it (spec_giveup_burst)
    // Block drafter time economics (spec_time_stop): wall window of verifies since the last arm, and the
    // clock at the last give-up (the burst after it prices plain decode).
    int spec_win_verifies = 0;
    bool spec_win_established = false;  // this arm passed its first window
    int spec_win_pos = 0;
    double spec_win_t0_ms = 0.0;
    double spec_giveup_ms = 0.0;
    // N-gram time economics (spec_ngram_time_stop): verify wall time and tokens of the window, and the
    // clock / output size at the last miss burst (0 = none to price).
    double spec_win_verify_ms = 0.0;
    int spec_win_emitted = 0;
    double spec_miss_burst_ms = 0.0;
    int spec_miss_burst_pos = 0;
    NgramTurn spec_ngram_turn;  // n-gram drafts beside a block drafter
    // Sticky acceptance verdict: structured-but-mutating content (number tables) re-trips the
    // acceptance economics after every re-arm window; once doomed, give-up is final for this request.
    bool spec_acceptance_doomed = false;
    // Sampled constrained verifies (row 125): mask cost vs eager; doomed = eager for the rest
    // (constrained_refused).
    MaskedVerifyTally spec_mask_tally;
    bool spec_mask_doomed = false;
    // Token-Recycling feed cursor (speculative.token_recycling): output
    // tokens up to this index are already ingested into the engine's
    // adjacency table; prompt bigrams are fed once when it is 0.
    int spec_recycle_fed = 0;
    // Per-request n-gram speculation override (tri-state): -1 = use the global speculative.ngram
    // default, 0 = force OFF, 1 = force ON. Lets requests opt in/out independently on the same
    // server. Resolved via SpecDecoder::ngram_enabled.
    // Per-request `"speculative": true/false`: -1 = unset, 0 = off, 1 = on. Named for the field,
    // not one drafter: false disables n-gram, MTP head, AND token recycling (#1639); true enables
    // whatever the model and operator config allow (cannot conjure an MTP head the checkpoint lacks).
    int spec_override = -1;
    // Per-request MTP chain depth from `"speculative": {"mtp_k": N}` (-1 = server's
    // speculative.mtp_k). Orthogonal to spec_override: object form addresses the trained head
    // only. Resolved against mtp_resolve_request (runtime/spec_request.h); engine clamps to it.
    int spec_mtp_k = -1;
    // Why this request did not get the speculation it asked for. Set once at request build,
    // travels back in usage.completion_tokens_details.imp_spec_declined. kNone means both
    // "got what it asked for" and "asked for nothing".
    SpecDecline spec_decline = SpecDecline::kNone;
    // Admission priority (vLLM semantics: LOWER value schedules earlier, default 0). Primary
    // sort key in Scheduler::schedule; aging and shortest-first order only WITHIN a priority
    // class. Strict dominance is deliberate: a caller that sets priorities owns cross-class
    // starvation, same as vLLM. From the "priority" body field on all three server dialects.
    int priority = 0;
    // Scheduler round this request was enqueued in. Only the scheduler writes
    // it; it exists so admission can tell "short" from "short AND recent"
    // (#1634).
    uint64_t enqueued_round = 0;
    // First time admission found the KV pool unable to grow far enough (steady clock, 0 = never): a
    // request under the pool ceiling waits Scheduler::kKvGrowWaitMs for free VRAM before it is cancelled.
    std::chrono::steady_clock::time_point kv_short_since{};
    // OpenAI Predicted Outputs: client-supplied predicted completion tokens, never forwarded
    // through the model. They only extend the n-gram draft search corpus (input + prediction +
    // output); verify semantics are unchanged, output stays a faithful greedy decode.
    std::vector<int32_t> prediction_tokens;
    // Accept accounting for usage.completion_tokens_details: counts only
    // verify steps whose draft was sourced from the prediction region.
    long long pred_accepted = 0;
    long long pred_rejected = 0;
    bool in_think_block = false;  // Currently inside <think>...</think> (suppress stop tokens)
    // Generation began inside an injected <think> prefix (the opener lives in the PROMPT, not
    // the output): seeds the think-budget recount loop and the CUDA-graph decode config so the
    // budget engages from token 0.
    bool started_in_think = false;
    // Sliding-window decoded-text buffer for multi-token </think> detection. Required for
    // tokenizers shipping <think>/</think> as added_tokens with special=False (Qwen3.6,
    // Qwen3-Coder NVFP4): the model emits </think> as multiple BPE tokens, so a single-token-id
    // compare can never trip. Accumulates the last ~32 decoded chars and scans for the literal.
    std::string think_text_tail;
    // Output-tokens index at which the think block was last exited, or -1 if never in one.
    // Enforces a minimum answer budget after </think> on numerically-noisy NVFP4 quants that
    // sometimes close an empty thinking block and would otherwise EOS to a 0-content completion.
    int think_exit_idx = -1;
    // Whether a real (non-stop) answer token has been emitted since the last </think>. The
    // post-think grace releases the moment this is true, so a complete short answer stops on
    // its own <|im_end|> instead of being padded or repeated. Reset false at every think exit.
    bool content_after_think = false;
    float think_budget = 0.0f;  // Fraction of max_tokens for reasoning (0=unlimited)
    // Client's absolute reasoning limit (thinking_token_budget, Anthropic budget_tokens); > 0 replaces the
    // fraction and its answer-reserve floor (think_logic::think_limit). Enforced only while think_budget > 0.
    int think_budget_tokens = 0;
    // Client asked to end the think block (#2420); set by the server worker between steps,
    // the next eager step forces the closer (think_logic::end_think_due).
    bool end_thinking = false;
    // gpt-oss Harmony answer-headroom force: when reasoning hits budget, forcing bare <|end|>
    // lets the model re-open the analysis channel, so the whole
    // <|end|><|start|>assistant<|channel|>final<|message|> opener is forced instead. Index into
    // Engine::harmony_force_seq_ for the in-flight forced opener (-1 = idle).
    int harmony_force_idx = -1;
    // Decode pipeline: the token forced into the IN-FLIGHT chained step, which
    // output_tokens does not hold yet when the next step is prepared (-1 = none).
    // Without it the think budget forced "\n" twice and "</think>" twice.
    int32_t pipe_inflight_force = -1;
    int prefill_offset = 0;  // Chunked prefill: tokens processed so far
    int cached_tokens = 0;   // Tokens served from prefix cache (skipped in prefill)
    // Skip prefix-cache reuse at admission: full prefill, cached_tokens stays 0 (#2198 direct).
    bool bypass_prefix_cache = false;
    // Extra recurrent-snapshot boundary (block floor of this many tokens) during prefill: the
    // prefix shared with sibling requests, e.g. /v1/decide serial evidence (#2198). 0 = none.
    int snapshot_hint_tokens = 0;
    // Hybrid branch point (#2409): cached prefix tokens with no restorable snapshot at their end.
    // Set at admission; used when snapshot_hint_tokens is 0. 0 = none.
    int branch_point_tokens = 0;
    bool reuse_probed = false;  // hybrid reuse outcome counted (first admission probe only)
    // When the scheduler moved this request into its first prefill batch
    // (epoch = never). The server's queue histogram measures up to here:
    // the wait behind max_batch_size and KV admission, not the batching
    // worker's loop latency (AUDIT_ARCH_2026 C-5).
    std::chrono::steady_clock::time_point t_scheduled{};
    // Context this request LOST to StreamingLLM eviction mid-generation (KV of the middle of
    // its own conversation freed to keep decoding). The engine only WARNs, which the caller
    // never sees; surfaced as usage.prompt_tokens_details.evicted_tokens (roadmap gap 6).
    int evicted_kv_tokens = 0;
    // KV swapped to host while SWAPPED (#2486): engine-owned (kv_pressure/kv_pressure_swap.cpp), null
    // otherwise.
    std::shared_ptr<struct KvSwapState> kv_swap;
    // Hybrid (SSM/GDN) prefix caching: snapshot of the recurrent state at
    // exactly `cached_tokens` tokens, set at admission when the prompt prefix
    // matches a stored snapshot. Restored into the request's recurrent slot
    // on the first prefill chunk instead of zeroing (stop/stop_slots.cpp).
    std::shared_ptr<const struct RecurrentSnapshotEntry> recurrent_restore;
    // Finished inside a hybrid verify chunk with the recurrent slab at another row than the transcript's
    // last forwarded one: the finish-time transcript snapshot is skipped.
    bool recurrent_slab_ahead = false;
    // SWA window snapshot (kv_cache.swa_snapshot_mb): packed windowed-layer
    // KV at exactly `cached_tokens`, restored into fresh SWA blocks on the
    // first prefill chunk so a prefix-cache hit is valid under SWA sizing.
    std::shared_ptr<const struct RecurrentSnapshotEntry> swa_restore;
    // Pin this request's full prompt blocks in the prefix cache at finish
    // (Anthropic cache_control / OpenAI-route cache_prompt). Pinned blocks
    // survive eviction until the pin budget recycles them (FIFO).
    bool pin_kv_prefix = false;
    // Pin boundary in tokens (#1046): -1 = whole prompt; >=0 = pin only the
    // first N prompt tokens' full blocks (Anthropic cache_control breakpoint).
    int pin_kv_prefix_tokens = -1;
    // Agent session (#2407): at finish the prompt's full blocks replace this session's pin.
    // Empty = no session. Released by close, server.session_ttl_s idle, or the pin budget.
    std::string session_id;

    // SSE streaming request: the client consumes tokens as they are produced via the async
    // conditional graph loop. DecodeGraphRunner::resume_loop polls the mapped ring buffer (device
    // publishes each token behind __threadfence_system + a separate poll counter) (#754).
    bool stream = false;

    bool logprobs = false;                          // Return logprobs for sampled tokens
    int top_logprobs = 0;                           // 0-20, number of top alternatives
    std::vector<TokenLogprobInfo> output_logprobs;  // parallel to output_tokens

    // Logit lens (row 115): top-N per layer, 0 = off. Needs logprobs (same eager decode path).
    int logit_lens = 0;
    std::vector<std::vector<LogitLensLayer>> output_lens;  // parallel to output_tokens, [token][layer]
    // SAE (row 116): top-N features per output token, 0 = off; clamps (feature, value) apply at every
    // position, prompt included. Either needs logprobs (same eager path as the lens).
    int sae_top = 0;
    std::vector<std::pair<int32_t, float>> sae_clamp;
    std::vector<SaeTokenInfo> output_sae;  // parallel to output_tokens while sae_top > 0

    // Prompt logprobs (#2207): -1 off, else top-N (0..kMaxPromptLogprobs) per prompt token.
    // Row p scores input_tokens[p+1]; filled per prefill chunk, rows == n_prompt-1 when complete.
    int prompt_logprobs = -1;
    PromptLogprobs prompt_lp;

    // Embedding request (#1005): prefill-only. Hidden states are mean-pooled across ALL prefill
    // chunks (device partial sums, host accumulation) into `embedding_out`; finishes without
    // sampling, so it batches with concurrent decodes instead of pausing them.
    bool embedding_request = false;
    std::vector<float> embedding_out;

    // Rerank scoring (/v1/rerank): prefill only, reads logits of these token ids at the LAST
    // position into score_out. Rides the same no-sampling path as embeddings, but DOES want the
    // prefix cache since reranking N documents replays one shared system+query prefix N times.
    std::vector<int32_t> score_token_ids;
    std::vector<float> score_out;

    bool json_mode = false;   // Constrain output to valid JSON
    std::string json_schema;  // JSON Schema string (empty = disabled)
    // Constrain the whole output to this regular expression (empty = disabled).
    // Mutually exclusive with json_mode/json_schema; the engine prefers it.
    std::string regex_pattern;
    // Constrain the whole output to this GBNF grammar (empty = disabled).
    // Same deal one step up the Chomsky hierarchy: a grammar can balance
    // brackets and nest, which no regex can. Engine precedence is
    // tool-call > regex > grammar > json; an optional tool call and json are both enforced (B-225), the
    // server refuses the other pairs.
    std::string grammar;
    // Per-request constraint FSM (JsonConstrainer/SchemaConstrainer wrapper), owned by the
    // request so concurrent prefills/finishes of OTHER requests cannot clobber state and batched
    // decode can mask per row. Checked out of the OutputCapture pool on first need, returned at finish.
    std::shared_ptr<class ConstraintManager> constraints;

    // Tool-call coordination: when true and (json_mode || !json_schema.empty()), the preamble
    // gate enters tool-aware mode so the schema/JSON FSM mask does not block the model's
    // tool-tag opener (`<tool_call>`, `<|tool_call>`, `<function=`).
    ToolCallGate tool_gate;  // opener the gate watches for (strict tools); server fills it per dialect

    // Enforced tool calling (#1002, tool_choice=required / forced function): when non-empty,
    // generation is constrained to ONE tool-call envelope (`tool_envelope_open` +
    // `{"name":...,"arguments":{...}}` + `tool_envelope_close`) via a TOOL_CALL schema FSM.
    // Each entry is (tool name, parameter-schema JSON); takes precedence over json_mode/json_schema,
    // falls back to the prompt hint when not enforceable (see build_tool_call_schema).
    std::vector<std::pair<std::string, std::string>> tool_constraint_tools;
    std::string tool_envelope_open;
    std::string tool_envelope_close;
    // Strict OPTIONAL tool call (OpenAI `strict: true`, tool_choice=auto): the envelope is NOT
    // forced, the model may answer in text, but IF it opens the tool tag the body FSM enforces
    // the arguments. false = forced (mandatory).
    bool tool_constraint_optional = false;
    // parallel_tool_calls (strict optional only): true = the gate re-arms after
    // each enforced call so the model may emit several; false = at most one.
    bool tool_constraint_parallel = true;
    // Llama3 forced call: the constraint root is the bare parameter schema (the
    // `<function=NAME>{args}</function>` body is the arguments object), not a
    // TOOL_CALL {"name","arguments"} wrapper.
    bool tool_constraint_bare_args = false;
    // Qwen-Coder XML dialect: body inside <tool_call> is
    // `<function=NAME><parameter=KEY>raw value</parameter>...</function>` (raw-text values).
    // Enforce with XML_TOOL_CALL grammar instead of JSON body FSM (masks newlines, mangles code).
    bool tool_constraint_xml = false;

    // Logit bias: token_id -> bias value, added to logits before sampling
    std::vector<std::pair<int32_t, float>> logit_bias;
    // Banned phrases (row 118): set = the engine rewinds a completed phrase; logit_bias then also
    // carries the bans of the current output position. Only the first deliverable_tokens() leave.
    std::shared_ptr<PhraseBanState> phrase;
    // Classifier-free guidance (row 117): the owner holds its shadow, the shadow its owner.
    std::shared_ptr<CfgState> cfg;
    // Host-side logit shaping: keeps the request on the eager decode path (no graph loop, no
    // pipeline, no speculation), as logit_bias always did.
    [[nodiscard]] bool host_logit_shaping() const {
        return !logit_bias.empty() || phrase != nullptr || cfg != nullptr;
    }
    // Logit lens or SAE readout (zeroed by Engine::add_request when the load cannot serve it).
    [[nodiscard]] bool wants_readout() const { return logit_lens > 0 || sae_top > 0 || !sae_clamp.empty(); }
    // Admission bits of runtime/lane_needs.h, from the fields; stored in lane_needs by add_request.
    [[nodiscard]] LaneNeeds admission_lane_needs() const {
        using namespace lane_need;
        const bool penalties = repetition_penalty != 1.0f || frequency_penalty != 0.0f ||
                               presence_penalty != 0.0f;
        const bool fsm = json_mode || !json_schema.empty() || !regex_pattern.empty() || !grammar.empty();
        return (logprobs ? kLogprobs : 0) | (wants_readout() ? kReadout : 0) | (fsm ? kGrammar : 0) |
               (!tool_constraint_tools.empty() ? kToolConstraint : 0) | (mirostat != 0 ? kMirostat : 0) |
               (dry_multiplier > 0.0f ? kDry : 0) | (min_p != 0.0f ? kMinP : 0) |
               (typical_p < 1.0f ? kTypicalP : 0) | ((penalties && repeat_last_n != 0) ? kBoundedPenalty : 0);
    }
    LaneNeeds lane_needs = 0;
    [[nodiscard]] LaneNeeds lane_needs_now() const {
        return lane_needs | (host_logit_shaping() ? lane_need::kHostShaping : 0) |
               (forcing() ? lane_need::kForcing : 0);
    }
    // Prefill samples the first token from explicit logits (logprobs, readout, logit_bias, phrase rewind).
    [[nodiscard]] bool needs_prefill_logits() const {
        return logprobs || wants_readout() || host_logit_shaping();
    }
    [[nodiscard]] size_t deliverable_tokens() const;

    // Vision (multimodal), per-request binding. `images` carries CPU-preprocessed pixels in
    // prompt order; the batch worker encodes them back to back into `vision_emb` (device
    // [n_vision_tokens, d_model] fp16) on admission and clears `images`. step_prefill_one binds
    // vision_emb at offset==0; shared_ptr auto-frees on the last reference. Empty for text.
    std::vector<std::shared_ptr<ImageData>> images;
    // Gemma-4 audio clips (log-mel features), prompt order. The batch worker encodes them into
    // vision_emb with vision_token_id = the audio soft token and clears this. With images too
    // (B-176): vision_token_id = image soft token, vision_token_id2 = audio token, rows in prompt order.
    std::vector<std::shared_ptr<AudioFeatures>> audios;
    std::shared_ptr<Buffer> vision_emb;
    int32_t vision_token_id = -1;
    int32_t vision_token_id2 = -1;  // second splice id; -1 = one kind of placeholder
    int n_vision_tokens = 0;
    // Runs of the mmproj image soft token (model/vision_spans.h), filled by SerialPrefill::plan on a
    // ModelConfig::vision_bidir_sliding model: prefill chunks end outside them, their rows re-run
    // non-causally on sliding layers. Empty elsewhere.
    std::vector<TokenSpan> image_spans;

    // Qwen3-VL, per-request. `qwen_patches` holds CPU-preprocessed images in prompt order; the
    // batch worker encodes them into ONE concatenated `vision_emb` (+ one `deepstack_emb` per tap)
    // on admission and clears them. Per-request, not engine-global, since the server admits image
    // requests concurrently.
    //
    // A vector rather than one image: kernels address embeddings by "the k-th image token in the
    // prompt", a global index across every picture, so concatenating in prompt order suffices.
    std::vector<std::shared_ptr<QwenPatches>> qwen_patches;
    // HF mm_token_type_ids (0 text, 1 image, 2 video) of the prompt, set by Engine::add_request when
    // it folded the video pads into image pads (fold_video_pads); empty for image-only prompts.
    // One video frame pair = one qwen_patches entry, in prompt order with the images.
    std::vector<uint8_t> qwen_token_types;
    // EVS-pruned videos, in prompt order (vision/video_evs.h): all frame pairs are encoded, the
    // kept tokens compacted into vision_emb and the DeepStack taps; empty = nothing pruned.
    std::vector<VideoEvsPlan> qwen_video_evs;
    // Hash of this request's image bytes, seeded into the prefix cache's block chain: without it,
    // every image token shares the same id and a second request could inherit the first one's
    // picture. Zero is refused the cache entirely, so a missed plumbing site degrades to "no
    // reuse" rather than "wrong picture".
    size_t vision_content_hash = 0;
    // One content hash per picture/clip in prompt order (server-filled); maps each placeholder run
    // to its picture in cache_key_tokens. Empty or a count mismatch: every run keys on the whole hash.
    std::vector<size_t> vision_part_hashes;
    // input_tokens with each placeholder replaced by a key of its picture (vision_cache_keys.h),
    // built at admission; empty = key on input_tokens. Hashed only, never forwarded.
    std::vector<int32_t> cache_key_tokens;
    [[nodiscard]] std::span<const int32_t> key_tokens() const {
        return cache_key_tokens.empty() ? std::span<const int32_t>(input_tokens)
                                        : std::span<const int32_t>(cache_key_tokens);
    }
    // The LoRA adapter this request asks for (engine id, 0 = base). The
    // adapter is engine-global, so the batching worker switches to it before
    // admission and only once nothing else is in flight (AUDIT_ARCH_2026 E-1).
    int lora_id = 0;
    // Control vector (roadmap row 114): engine id (0 = none) and its scale; switched like lora_id.
    int cvec_id = 0;
    float cvec_scale = 0.0f;
    // Seed of the prefix-cache hash chain (active adapter; the image hash only when the pictures
    // are not in cache_key_tokens), computed once by Engine::add_request. Every lookup and publish
    // site reads this field, so a prompt can only reuse KV computed under the same picture and adapter.
    size_t prefix_salt = 0;
    // `deepstack_emb` holds one buffer per vision tap, each the same
    // shape as `vision_emb`; they are ADDED at the LM's first layers.
    std::vector<std::shared_ptr<Buffer>> deepstack_emb;
    // Per-token (t, h, w) positions for the PROMPT, [3, input_tokens.size()].
    // Empty for a model without M-RoPE.
    std::vector<int32_t> mrope_positions;
    // What to add to a generated token's position to continue the M-RoPE sequence. An image
    // costs max(rows, cols) positions but occupies rows*cols tokens, so this is negative when
    // the prompt held one; `context_len()` alone would leave a gap the model never saw in training.
    int mrope_pos_delta = 0;
    // The same number, on the device, owned by THIS request: engine-global would be
    // cross-request corruption, since decode replays read the pointer at replay time and a
    // concurrent request's prefill would overwrite a value another sequence is mid-generation on.
    std::shared_ptr<Buffer> mrope_delta_dev;

    int context_len() const { return static_cast<int>(input_tokens.size() + output_tokens.size()); }
    // Prefix-cache reuse allowed: an image joins only via its content hash (every image token
    // shares one id); direct mode (#2198) never reuses; embeddings mean-pool (#2245) and prompt
    // logprobs (#2207) score every input row.
    [[nodiscard]] bool prefix_reuse_allowed() const {
        const bool has_image = !images.empty() || !audios.empty() || !qwen_patches.empty() || vision_emb ||
                               n_vision_tokens > 0;
        return (!has_image || vision_content_hash != 0) && !bypass_prefix_cache && !embedding_request &&
               prompt_logprobs < 0;
    }

    // Pictures the cache keys cannot see (no cache_key_tokens): snapshot stores stay out.
    [[nodiscard]] bool vision_unkeyed() const {
        const bool has_vision = !images.empty() || !audios.empty() || !qwen_patches.empty() || vision_emb ||
                                n_vision_tokens > 0;
        return has_vision && cache_key_tokens.empty();
    }

    // May this request be a row of the cross-sequence ragged prefill? Score rows yes: the
    // epilogue reads their compacted last row (#2198 shared). RaggedPrefill::member_ok.
    [[nodiscard]] bool ragged_prefill_allowed() const {
        const bool has_vision = !images.empty() || !audios.empty() || !qwen_patches.empty() || vision_emb ||
                                n_vision_tokens > 0;
        return !has_vision && !embedding_request && !logprobs && !wants_readout() && prompt_logprobs < 0 &&
               !wants_constraints() && !phrase && !cfg;
    }

    // A grammar / schema / JSON / tool-call FSM masks this request's logits for its whole life.
    [[nodiscard]] bool wants_constraints() const {
        return json_mode || !json_schema.empty() || !tool_constraint_tools.empty() ||
               !regex_pattern.empty() || !grammar.empty();
    }

    // Deliberately LAST rather than next to `status`: Request is touched every decode step, so
    // inserting into the middle shifts every following field for a value only read on error
    // paths. Not a measured win: an A/B found branch and main within noise of each other.
    CancelReason cancel_reason = CancelReason::None;
};

// max_tokens clamped to the room the context has left after the prompt (unchanged when there is none).
[[nodiscard]] inline int clamp_to_context(int max_tokens, int max_seq_len, size_t n_input) {
    const int room = max_seq_len - static_cast<int>(n_input);
    return room > 0 && max_tokens > room ? room : max_tokens;
}

// Generation length KV planning assumes: max_tokens, or with plan_tokens > 0 the next multiple of
// plan_tokens above the output so far (8192, 16384, ...), never above max_tokens.
[[nodiscard]] inline int planning_max_tokens(int max_tokens, int plan_tokens, size_t n_output) {
    if (plan_tokens <= 0)
        return max_tokens;
    const long long horizon = (static_cast<long long>(n_output) / plan_tokens + 1) * plan_tokens;
    return horizon < max_tokens ? static_cast<int>(horizon) : max_tokens;
}
[[nodiscard]] inline int planning_max_tokens(const Request& r) {
    return planning_max_tokens(r.max_tokens, r.plan_tokens, r.output_tokens.size());
}

}  // namespace imp
