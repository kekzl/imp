#pragma once

// Stop, think and sampling policy, recurrent state slots, prefix snapshots and banned phrases
// (B-172 step 5, docs/archive/plans/2026-12-02-engine-split.md). Held by value in Engine; reads engine
// state through EngineServices, never an Engine*. It decides (stop? think state? which slot, which
// snapshot?); Engine acts on the request lifecycle (finish, cancel, the decode pipeline drain).

#include "runtime/engine_services.h"
#include "runtime/flex_reclaim.h"
#include "runtime/phrase_ban.h"
#include "runtime/stop_mask.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace imp {

struct Request;
struct Tensor;
struct InferenceState;
class RecurrentSnapshotStore;
struct RecurrentSnapshotEntry;
class Scheduler;
class Tokenizer;

// Stop vocabulary, resolved once by init_vocabulary from the tokenizer and the chat template.
struct StopVocab {
    // Think token IDs (-1 if not a think model); think_newline_id = the "\n" a forced think end
    // emits before </think>.
    int32_t think_start_id = -1, think_end_id = -1, think_newline_id = -1;
    // gpt-oss Harmony reasoning: the analysis channel carries chain-of-thought
    // and closes with <|end|> (mapped to think_end_id above); there is no
    // <think> opener. Set so the answer-headroom budget can force the analysis
    // -> final channel switch instead of letting reasoning eat all of
    // max_tokens and return an empty final channel (finish=length).
    bool harmony_reasoning = false;
    // Forced final-channel opener for the Harmony answer-headroom budget:
    // <|end|><|start|>assistant<|channel|>final<|message|> as token ids. Empty
    // unless harmony_reasoning. Forcing just <|end|> is not enough: gpt-oss
    // re-opens the analysis channel; forcing the whole opener commits it to the
    // answer channel so the final content is non-empty under a tight budget.
    std::vector<int32_t> harmony_force_seq;
    // Muse Glimmer: reasoning is a message addressed to the model itself, " to=self<|message|>" up to
    // <|eom|> (think_end_id). Empty elsewhere. harmony_force_seq then holds <|eom|> + the user message's
    // header; harmony_reasoning stays false: a reply does not start inside reasoning.
    std::vector<int32_t> think_open_seq;
    // Special/control tokens that must never be generated (banned_tokens.h). One engine-owned
    // device copy, uploaded once at init, serves all three graph paths (AUDIT B28).
    std::vector<int32_t> banned_ids;
    VramOwned<int32_t> d_banned_ids;
    // Stop ids masked on the steps should_stop would suppress one (stop_mask.h).
    StopMask stop_mask;
    // Per-token "decodes to whitespace-only (or empty)" mask, built once for
    // think models. Used by the post-</think> grace so a whitespace/newline
    // token right after the close does not count as real answer content and
    // prematurely release the grace. Host vector + device mirror for the GPU
    // conditional-graph loop; size == vocab.
    std::vector<uint8_t> token_is_whitespace;
    VramOwned<uint8_t> d_token_is_whitespace;
    [[nodiscard]] bool is_whitespace(int32_t token) const {
        return token >= 0 && token < static_cast<int32_t>(token_is_whitespace.size()) &&
               token_is_whitespace[token];
    }
};

// Fills v's think ids from a Muse Glimmer tokenizer (stop_vocab.cpp).
void resolve_muse_reasoning(const Tokenizer& tok, StopVocab& v);

// Device copy of a request's output tokens for the eager penalty kernels: sized at KV init,
// grown by upload_penalties when a request outgrows it.
struct PenaltyUpload {
    VramOwned<int32_t> d_tokens;
    size_t capacity = 0;
};

// Engine state the prefix-snapshot decisions read, passed explicitly (B-172: no back-pointer).
struct SnapshotInputs {
    bool chunked_prefill = false;  // SerialPrefill::chunked_supported: a restore is a chunked continuation
    bool vision_input = false;     // the engine-global C-API picture never matches a snapshot
    int prefill_grid = 0;          // base_prefill_chunk of the resolved chunk size, 0 without chunking
};

class StopAndSnapshot {
public:
    explicit StopAndSnapshot(EngineServices svc);
    ~StopAndSnapshot();  // stop_snapshots.cpp: the snapshot store is incomplete here
    StopAndSnapshot(const StopAndSnapshot&) = delete;
    StopAndSnapshot& operator=(const StopAndSnapshot&) = delete;

    // ── Stop vocabulary (stop_vocab.cpp) ──
    // Banned list, think ids, Harmony opener, whitespace mask and stop mask, uploaded on `stream`
    // in the loading phase (I2). After the chat template init.
    void init_vocabulary(cudaStream_t stream);
    // The banned list's device copy (uploaded once); nullptr when empty or the upload failed.
    const int32_t* banned_tokens_device(cudaStream_t stream);
    StopVocab& vocab() noexcept { return vocab_; }
    const StopVocab& vocab() const noexcept { return vocab_; }
    // The model has a reasoning closer id the engine can force (</think> or Harmony <|end|>, #2420).
    [[nodiscard]] bool think_closer_available() const noexcept { return vocab_.think_end_id >= 0; }

    // ── Stop and think state, per token (stop_think.cpp) ──
    [[nodiscard]] bool is_stop_token(int32_t token) const;
    // Track <think>/<\/think> state and check if generation should stop.
    // Suppresses stop tokens while inside a think block (like llama.cpp).
    void track_think_state(Request& req, int32_t token) const;
    bool should_stop(Request& req, int32_t token) const;
    // A forced think end is due this step: budget exhausted or the client ended the block (#2420).
    [[nodiscard]] bool think_end_due(const Request& req) const;
    // Reasoning tokens left before the budget forces the closer (think_logic::think_tokens_left).
    [[nodiscard]] int think_tokens_left(const Request& req) const;
    // think_end_due or a forced Harmony opener mid-way: only the eager step may run (#2420).
    [[nodiscard]] bool think_closer_pending(const Request& req) const;
    // The closer token this step must emit, -1 = none. Advances a forced opener: once per emitted token.
    [[nodiscard]] int32_t take_forced_closer(Request& req) const;
    void fill_sampling_params(Request& req, InferenceState& state) const;
    void upload_penalties(const Request& req, InferenceState& state, cudaStream_t stream);
    PenaltyUpload& penalty() noexcept { return penalty_; }

    // ── Recurrent state slots (stop_slots.cpp) ──
    // Slot req_id holds, -1 once released at finish.
    int recurrent_slot(int req_id) const;
    // Slot of a decode request (acquired at prefill). The modulo fallback is legacy:
    // fill_recurrent_state throws for an id without a slot instead of using it.
    int decode_slot(int req_id) const;
    // False only on a reset whose transcript-snapshot tail block is gone (caller cancels).
    [[nodiscard]] bool fill_recurrent_state(const Request& req, InferenceState& state, bool reset,
                                            cudaStream_t stream);
    // Scheduler admission gate: the slot the next acquire will hand out is committed (lazy SSM
    // slab), or there is no slab to commit. sched: its live requests pop before this one.
    [[nodiscard]] bool recurrent_slot_admissible(const Scheduler& sched);
    // Scheduler::set_flex_reclaim: decommits free flex slots (SSMState::flex_committed) after a device
    // sync.
    FlexReclaim reclaim_flex_slots(const Scheduler& sched);
    // Window KV past the planned slots: the admission gate backs it on demand, a request short of blocks
    // takes the unused part back (KvSwaTables::admit / reclaim). Returns whether SWA sizing is on.
    [[nodiscard]] bool arm_window_slots(Scheduler& sched, int live_tokens);
    // After warmup: hand the free slots the graph prewarm touched back to the lazy slab.
    void trim_recurrent_slots_after_warmup();
    std::vector<int>& free_slots() noexcept { return free_recurrent_slots_; }

    // ── Prefix snapshots (stop_snapshots.cpp) ──
    // Recurrent-state snapshots (hybrid prefix caching): admission hook (longest restorable
    // prefix, in blocks) + save/position helpers.
    int hybrid_prefix_reuse_limit(Request& req, const SnapshotInputs& in);
    void maybe_save_recurrent_snapshot(const Request& req, int snap_end, cudaStream_t stream);
    // In-pass prefix snapshot (runtime.prefill_snapshot_in_pass): a zeroed store slab the forward of the
    // chunk holding snap_end writes the state at that row into, filed by the commit after the forward.
    // Null (split the chunk at snap_end instead) when no device slab is free or the prefix is stored.
    [[nodiscard]] std::shared_ptr<RecurrentSnapshotEntry> stage_recurrent_snapshot(const Request& req,
                                                                                   int snap_end,
                                                                                   cudaStream_t stream);
    void commit_staged_recurrent_snapshot(const Request& req, int snap_end,
                                          std::shared_ptr<RecurrentSnapshotEntry> staged,
                                          cudaStream_t stream);
    // Transcript snapshot at request finish (hybrids, always on): the state after
    // every forwarded token, keyed by transcript_snapshot_key(); the partial tail block stays
    // cached with it and fill_recurrent_state clones it on the restore.
    void maybe_save_transcript_snapshot(const Request& req, std::span<const int32_t> forwarded,
                                        cudaStream_t stream, const SnapshotInputs& in);
    // SWA window snapshots (kv_cache.swa_snapshot_mb): same admission/save pattern as the hybrid
    // pair, but the state is the packed windowed-layer KV instead of the recurrent slab.
    int swa_prefix_reuse_limit(Request& req, const SnapshotInputs& in);
    // Next hybrid/SWA save position, 0 = none.
    int snapshot_end(const Request& req, int offset, const SnapshotInputs& in) const;
    // salt: Request::prefix_salt, or an adapter's window restores under the base model.
    void maybe_save_swa_snapshot_span(int seq_id, std::span<const int32_t> tokens, size_t salt,
                                      cudaStream_t stream, bool hard_sync, int tail_rows = 1);
    std::unique_ptr<RecurrentSnapshotStore>& swa_snapshots() noexcept { return swa_snapshots_; }
    VramOwned<char>& swa_snap_slab() noexcept { return swa_snap_slab_; }

    // ── Banned phrases (stop_phrase_ban.cpp, row 118, runtime/phrase_ban.h) ──
    // Token-0 logits saved at prefill, token 0 checked and resampled on a hit, every decode append
    // checked. phrase_after_append returns the position a completed phrase rewinds to (its ban
    // recorded); the caller drains the decode pipeline, then phrase_rewind rewinds.
    void phrase_ban_init(Request& req) const;
    void phrase_save_logits(Request& req, const Tensor& logits, cudaStream_t stream);
    int32_t phrase_first_token(Request& req, int32_t token, cudaStream_t stream, bool resample = false);
    [[nodiscard]] std::optional<size_t> phrase_after_append(Request& req, cudaStream_t stream);
    void phrase_rewind(Request& req, size_t pos, cudaStream_t stream);
    [[nodiscard]] bool phrase_holds(int req_id) const { return phrase_rec_.contains(req_id); }
    void phrase_release(int req_id);

private:
    int acquire_recurrent_slot_(int req_id);  // distinct free slot for a new sequence
    [[nodiscard]] bool transcript_snapshot_active_(const SnapshotInputs& in) const;
    struct PhraseRecurrent;  // hybrids: recurrent slabs + replay logprobs, stop_phrase_ban.cpp
    struct PhraseRecurrentFree {
        void operator()(PhraseRecurrent* p) const;
    };
    PhraseRecurrent& phrase_rec_of_(int req_id);
    void phrase_snapshot_(Request& req, int slot, int consumed, cudaStream_t stream);

    EngineServices svc_;
    StopVocab vocab_;
    PenaltyUpload penalty_;
    // Recurrent (SSM/GDN) state-slot allocator. One slot per concurrent
    // sequence (capacity == config.max_batch_size). Slots MUST be unique
    // among live sequences: the recurrent state IS the sequence's memory, so
    // a shared slot leaks one request's context into another. The slot map is
    // svc_.recurrent_slot_of (shared with prefill, decode and speculation).
    std::vector<int> free_recurrent_slots_;  // available slot ids
    bool recurrent_slots_initialized_ = false;
    // SWA window snapshots (kv_cache.swa_snapshot_mb): packed windowed-layer
    // KV per prefix hash, makes prefix caching valid under SWA sizing.
    std::unique_ptr<RecurrentSnapshotStore> swa_snapshots_;
    VramOwned<char> swa_snap_slab_;    // pack/save scratch, swa().snapshot_bytes()
    VramOwned<float> phrase_scratch_;  // [vocab] token-0 logits for a resample
    std::unordered_map<int, std::unique_ptr<PhraseRecurrent, PhraseRecurrentFree>> phrase_rec_;
};

}  // namespace imp
