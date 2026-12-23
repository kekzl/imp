// Serial chunked prefill, the planning half: chunked-prefill scope and chunk size, chunk geometry and
// servability, KV-block allocation (prefix-cache reuse), SWA window, metadata upload. The forward and
// the epilogue: serial_prefill_forward.cpp.

#include "runtime/prefill/serial_prefill.h"
#include "core/log_once.h"
#include "runtime/media/media_frontend.h"
#include "runtime/prompt_tail.h"
#include "runtime/snapshot_boundary.h"
#include "runtime/config.h"
#include "runtime/request.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/output/output_capture.h"
#include "exec/executor.h"
#include "exec/forward_rows.h"
#include "memory/device_alloc_all.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "model/model.h"
#include "core/logging.h"

#include <chrono>
#include <cstring>
#include <utility>
#include <vector>

namespace imp {

namespace {
bool meta_ok(Request& req, cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("Engine::step prefill %s failed: %s", op, cudaGetErrorString(err));
        req.status = RequestStatus::CANCELLED;
    }
    return err == cudaSuccess;
}

// HF use_bidirectional_attention "vision" (B-175): fills the prompt's picture runs once, then moves the
// chunk end out of a picture (its earlier rows would miss the picture's later keys), keeping
// kMinPromptChunkRows on both sides where the cap allows. false: no picture-safe end within `eff`.
bool image_safe_chunk(Request& req, int32_t soft_id, int offset, int eff, int& chunk_len, bool& is_last) {
    if (req.image_spans.empty())
        req.image_spans = token_runs(req.input_tokens, soft_id);
    const int total = static_cast<int>(req.input_tokens.size());
    const int safe = span_safe_chunk_len(offset, chunk_len, req.image_spans,
                                         {.total = total, .cap = eff, .min_rows = kMinPromptChunkRows});
    if (safe == chunk_len)
        return true;
    if (safe < 0) {
        IMP_LOG_ERROR("prefill: chunk cap %d cannot hold the picture at %d, cancelling request %d", eff,
                      offset, req.id);
        req.status = RequestStatus::CANCELLED;
        return false;
    }
    chunk_len = safe;
    is_last = offset + safe >= total;
    return true;
}
}  // namespace

int32_t SerialPrefill::bidir_image_token() const {
    return svc_.model && svc_.model->config().vision_bidir_sliding && media_.mmproj().is_available()
               ? media_.mmproj().soft_token_id()
               : -1;
}

// Returns true for full-attention models (Qwen3, Llama, Mistral) and hybrid
// GDN+MoE / Mamba2+MoE models (Qwen3.5/3.6, Nemotron-H) with any KV dtype that
// has a paged_kv_gather kernel (FP16, FP8, NVFP4, MXFP4_KV, INT4, INT8).
// Returns false for Llama-4 and KV dtypes lacking a gather kernel.
bool SerialPrefill::chunked_supported() const {
    if (!svc_.model)
        return false;
    const Model& model = *svc_.model;
    const auto& cfg = model.config();
    // Out-of-scope archs. Hybrid GDN+MoE / Mamba2+MoE archs (QWEN35*,
    // QWEN36_MOE, QWEN4_EXP, NEMOTRON_H_MOE) ARE supported. Gemma-4 (SWA + dual
    // head_dim 256/512) is supported via cuBLAS softmax sliding_window plus
    // per-layer dispatch (each layer call uses its own nh/nkv/hd). GEMMA3
    // (SWA, uniform head_dim/kv_heads) reuses the same per-layer dispatch and
    // passes the uniformity gates below.
    if (model.profile().is_llama4)
        return false;  // MoE + SWA, untested
    // Per-layer attention shape uniformity gate. Hybrid archs (QWEN35*, QWEN36_MOE,
    // NEMOTRON_H_MOE) populate n_kv_heads_per_layer with zeros for non-attention
    // layers: uniformity here means all *nonzero* values agree. Gemma-4 (dual
    // head_dim 256/512) is allowed because the chunked path dispatches
    // per-layer with the correct nh/nkv/hd from layer-local vars.
    auto first_nonzero_int = [](const std::vector<int>& v) -> int {
        for (int x : v)
            if (x > 0)
                return x;
        return 0;
    };
    auto any_nonzero_differs = [](const std::vector<int>& v, int ref) -> bool {
        for (int x : v)
            if (x > 0 && x != ref)
                return true;
        return false;
    };
    if (!cfg.n_kv_heads_per_layer.empty()) {
        int ref = first_nonzero_int(cfg.n_kv_heads_per_layer);
        if (ref > 0 && any_nonzero_differs(cfg.n_kv_heads_per_layer, ref)) {
            // Allow Gemma-4: per-layer dispatch covers heterogeneous shapes.
            if (cfg.arch != ModelArch::GEMMA4)
                return false;
        }
    }
    if (!cfg.head_dim_per_layer.empty()) {
        int ref = first_nonzero_int(cfg.head_dim_per_layer);
        if (ref > 0 && any_nonzero_differs(cfg.head_dim_per_layer, ref)) {
            if (cfg.arch != ModelArch::GEMMA4)
                return false;
        }
    }
    // KV dtypes wired through paged_kv_gather: FP16, FP8_E4M3, NVFP4, MXFP4_KV,
    // INT4, INT8. TurboQuant variants would need their own gather kernels.
    // Before the pool exists (executor init sizes its workspaces from the chunk), the configured dtype.
    {
        QType kvt = svc_.kv_cache ? svc_.kv_cache->qtype() : svc_.rt.kv_cache_dtype;
        if (kvt != QType::F16 && kvt != QType::FP8_E4M3 && kvt != QType::NVFP4 && kvt != QType::MXFP4_KV &&
            kvt != QType::INT4 && kvt != QType::INT8)
            return false;
    }
    return true;
}

int SerialPrefill::max_chunk_size() const {
    const bool defaulted = config_.prefill_chunk_size < 0 && svc_.rc.runtime.prefill_chunk_size < 0;
    const int chunk = chunk_size();
    return defaulted && chunk > 0 && svc_.model->config().n_experts > 0 ? kHostExpertPrefillChunk : chunk;
}

int SerialPrefill::chunk_size() const {
    int explicit_val = config_.prefill_chunk_size;
    // #1645: the EngineConfig field is set by the CLI flag and the per-request
    // override; imp.conf reaches it through runtime.prefill_chunk_size, which
    // yields to an explicit CLI value.
    if (explicit_val < 0 && svc_.rc.runtime.prefill_chunk_size >= 0)
        explicit_val = svc_.rc.runtime.prefill_chunk_size;
    if (explicit_val < 0) {
        // Default 2048. Chunked prefill re-reads every weight once per
        // chunk, so smaller chunks pay more weight-traffic overhead; 2048 is
        // the sweet spot that still bounds workspace VRAM and multi-request
        // interleaving latency. Hybrids stay safe: step_prefill clamps to
        // executor max_tokens (256/512), and plan() clamps
        // n × ctx_len into the attn-scores capacity. Host-resident experts: every chunk copies each
        // touched expert into the stage buffer (73 % of Flash-Next prefill GPU time at 2048), so a
        // larger chunk amortizes it.
        if (!chunked_supported())
            return 0;
        return svc_.rt.host_expert_layers_est > 0 ? kHostExpertPrefillChunk : 2048;
    }
    if (explicit_val == 0)
        return 0;
    // explicit_val > 0
    if (!chunked_supported()) {
        IMP_LOG_WARN(
            "prefill_chunk_size=%d ignored: arch=%d / kv_dtype=%d not in chunked-prefill scope; using 0",
            explicit_val, std::to_underlying(svc_.model->config().arch),
            svc_.kv_cache ? std::to_underlying(svc_.kv_cache->qtype()) : -1);
        return 0;
    }
    // B-175: a bidirectional picture prefills in one chunk; a smaller cap would cancel every request
    // carrying the largest picture (280 rows on Gemma-4), so the cap rises to it plus kMinPromptChunkRows
    // on each side, whole KV blocks: 352 (vLLM refuses such a max_num_batched_tokens at start).
    if (bidir_image_token() >= 0) {
        const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
        const int rows = media_.mmproj().max_image_tokens() + (2 * kMinPromptChunkRows);
        const int need = ((rows + bs - 1) / bs) * bs;
        if (explicit_val < need) {
            static LogOnce warned;
            if (warned.first())
                IMP_LOG_WARN(
                    "prefill_chunk_size=%d raised to %d: a picture attends bidirectionally and "
                    "prefills in one chunk",
                    explicit_val, need);
            return need;
        }
    }
    return explicit_val;
}

SnapshotInputs SerialPrefill::snapshot_inputs() const {
    SnapshotInputs in;
    in.chunked_prefill = chunked_supported();
    in.vision_input = media_.has_vision_input();
    // chunk_size() logs only when chunking is unsupported: computed only when it is.
    if (in.chunked_prefill && svc_.executor) {
        const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
        in.prefill_grid = base_prefill_chunk(chunk_size(), svc_.executor->max_tokens(), bs);
    }
    return in;
}

SerialPrefill::Outcome SerialPrefill::plan(Request& req, int offset, int effective_chunk,
                                           const SnapshotInputs& in, cudaStream_t stream, Chunk& c) {
    c.kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    c.total = static_cast<int>(req.input_tokens.size());
    c.offset = offset;
    c.eff = effective_chunk;

    // Out-of-scope archs (Gemma-3/4 SWA, Llama-4, sub-byte KV) lack a paged
    // chunked-prefill path: executor_attention.cu aborts on chunk 2+. Reject
    // prompts > effective_chunk gracefully here instead of hitting std::abort.
    // Real fix is the paged hybrid-prefill kernel (roadmap).
    if (offset == 0 && c.total > c.eff && !chunked_supported()) {
        IMP_LOG_ERROR(
            "Prompt has %d tokens but max_tokens=%d on hybrid/out-of-scope arch — "
            "chunked prefill not supported. Cancelling request %d.",
            c.total, c.eff, req.id);
        req.status = RequestStatus::CANCELLED;
        return Outcome::Cancelled;
    }
    if (!servable_(req, c))
        return Outcome::Cancelled;

    c.chunk_len = c.total - offset;
    c.is_last = true;
    if (c.chunk_len > c.eff) {
        c.chunk_len = keep_prompt_tail(c.eff, c.total - offset);
        c.is_last = false;
    }

    // Snapshot boundary (hybrid recurrent state / SWA window): end a chunk at a block-aligned
    // prompt position so state there can be captured; both sides keep >= kMinPromptChunkRows rows
    // (snapshot_boundary.h, #2560, #2562). A boundary inside the chunk is written there by the
    // forward instead (snapshot_in_pass_ok_); run() splits after all when no store slab is free.
    c.snap_end = stop_.snapshot_end(req, offset, in);
    const int snap_chunk = snapshot_chunk_len(offset, c.chunk_len, c.is_last, c.snap_end);
    if (snap_chunk == c.snap_end - offset && snap_chunk < c.chunk_len && snapshot_in_pass_ok_()) {
        c.snap_row = snap_chunk;
    } else if (snap_chunk != c.chunk_len) {
        c.chunk_len = snap_chunk;
        c.is_last = false;
    }
    if (const int32_t img = bidir_image_token();
        img >= 0 && !image_safe_chunk(req, img, offset, c.eff, c.chunk_len, c.is_last))
        return Outcome::Cancelled;

    c.ctx_len = offset + c.chunk_len;
    svc_.executor->workspace().arena().resize_workspace(c.chunk_len, stream);
    return Outcome::Continue;
}

// The forward writes the whole store entry: each GDN layer its conv + h state, the PLE conv the slab tail.
bool SerialPrefill::snapshot_in_pass_ok_() const {
    const RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    const SSMState* ss = svc_.ssm_state.get();
    if (!svc_.rc.runtime.prefill_snapshot_in_pass || snaps == nullptr || !snaps->enabled() || ss == nullptr)
        return false;
    if (snaps->entry_bytes() != ss->per_seq_bytes() || snaps->sidecar_bytes() != 0 ||
        (ss->extra_bytes() != 0 && svc_.model->ngram_table() == nullptr))
        return false;
    return svc_.executor->recurrent().prefill_snapshot_in_pass_ok();
}

// A prefix hit in allocate_kv moved the chunk start: no boundary inside it, as without the in-pass
// snapshot. No free device slab (or the prefix is stored): the split plan() would have made.
void SerialPrefill::stage_snapshot_(const Request& req, Chunk& c, cudaStream_t pf_stream) {
    if (c.snap_row <= 0)
        return;
    if (c.offset + c.snap_row != c.snap_end) {
        c.snap_row = 0;
        return;
    }
    c.snap_stage = stop_.stage_recurrent_snapshot(req, c.snap_end, pf_stream);
    if (c.snap_stage)
        return;
    c.chunk_len = c.snap_row;
    c.is_last = false;
    c.ctx_len = c.offset + c.chunk_len;
    c.snap_row = 0;
}

// false = cancelled (req.status set). Clamps c.eff to the S-matrix capacity at c.offset.
bool SerialPrefill::servable_(Request& req, Chunk& c) const {
    const int kv_bs = c.kv_bs;
    const int total_input = c.total;
    const int offset = c.offset;
    // Admission heads-up: the KV pool is often VRAM-clamped below the requested
    // max_seq_len, so a prompt that fills it prefills fine then gets cancelled
    // mid-decode. Flag it here, at submit time, where it is actionable.
    // req->max_tokens is NOT usable here (imp_prefill seeds a 4096 placeholder).
    if (offset == 0 && svc_.kv_cache) {
        int64_t pool_tokens = static_cast<int64_t>(svc_.kv_cache->total_blocks()) * kv_bs;
        if (pool_tokens > 0 && total_input > pool_tokens - kv_bs) {
            IMP_LOG_WARN(
                "Request %d: prompt (%d tokens) leaves <1 KV block of decode headroom in the "
                "%lld-token pool (VRAM-clamped) — decode will be cancelled almost immediately. "
                "Lower max_seq_len, shorten the prompt, or halve KV with kv_cache.dtype=fp8 "
                "(--kv-fp8).",
                req.id, total_input, (long long)pool_tokens);
        }
    }

    // Clamp effective_chunk so the chunked-attention S-matrix cannot overflow
    // (cuBLAS stores an [nh, n, ctx_len] matrix; n × ctx_len ≤ s_cap²).
    // max_safe_prefill_chunk mirrors the executor dispatch, clamping only
    // chunks landing on cuBLAS (learned sinks → gpt-oss, heterogeneous shapes
    // → Gemma-4); O(n) FA2/FMHA chunks pass unclamped. Offset-aware: early
    // chunks stay large, only late chunks shrink.
    if (const auto& ex = svc_.executor) {
        if (offset == 0 && total_input > kv_bs) {
            // Upfront servability check: if even a kv_bs-sized final chunk
            // cannot fit the S-matrix, reject cleanly instead of letting the
            // kernel capacity guard abort the process mid-prefill.
            int last_off = ((total_input - 1) / kv_bs) * kv_bs;
            if (ex->workspace().max_safe_prefill_chunk(last_off, kv_bs, kv_bs) < kv_bs) {
                IMP_LOG_ERROR(
                    "Prompt (%d tokens) exceeds the chunked-attention workspace for this model "
                    "(S-matrix cap %d; learned-sink/heterogeneous attention requires cuBLAS) — "
                    "cancelling request %d. Reduce the prompt or raise attention.attn_scores_mib.",
                    total_input, ex->attention().attn_scores_cap(), req.id);
                req.status = RequestStatus::CANCELLED;
                return false;
            }
        }
        int max_chunk = ex->workspace().max_safe_prefill_chunk(offset, c.eff, kv_bs);
        if (max_chunk > 0 && c.eff > max_chunk)
            c.eff = max_chunk;
    }
    return true;
}

// Two sub-paths:
//   - prefix caching: allocate_blocks_with_prefix, evict + retry on budget
//     pressure, advance `offset` past the reused prefix.
//   - plain: allocate `additional` blocks, evict + retry, cancel on hard failure.
SerialPrefill::Outcome SerialPrefill::allocate_kv(Request& req, const SnapshotInputs& in, int kv_bs,
                                                  int total_input, int effective_chunk, int& offset,
                                                  int& chunk_len, bool& is_last_chunk, int& ctx_len,
                                                  cudaStream_t pf_stream) {
    KVCacheManager& kv = *svc_.kv_manager;
    int num_blocks = (ctx_len + kv_bs - 1) / kv_bs;
    int prefix_reused = 0;
    int existing = static_cast<int>(kv.block_table(req.id).size());

    // Perplexity capture must forward EVERY position: a prefix-cache hit skips
    // the reused prefix's forward, leaving those NLL slots at 0.
    // Embedding requests mean-pool EVERY position's hidden state: a hit would
    // skip the reused forward and silently bias the pooled vector (#1005).
    // An image request participates only through its content hash (cache is
    // addressed by TOKEN IDS, every image token shares one id): a request with
    // an image but no hash is excluded outright, degrading to "no reuse", never to "the previous picture".
    // Inkling2-Loop: inkling_.resume already rewound its slot to this offset, reuse is decided at admission.
    const bool cacheable = req.prefix_reuse_allowed() && svc_.model->config().arch != ModelArch::INKLING2;
    if (kv.prefix_caching_enabled() && existing == 0 && offset == 0 && !output_.perplexity_active() &&
        !req.embedding_request && cacheable) {
        // Hybrid models cap reuse at the recurrent-snapshot boundary, same as
        // the scheduler's admission path (scheduler.cpp): reuse past the last
        // snapshot would decode from a zeroed GDN state. Unreachable today
        // (scheduler pre-allocates every admitted request) but must stay guarded for a caller that skips
        // admission. Attention-only: keep >= kMinPromptChunkRows rows to re-prefill (prompt_tail.h).
        const int max_reuse = (svc_.recurrent_snapshots && svc_.ssm_state)
                                  ? stop_.hybrid_prefix_reuse_limit(req, in)
                                  : prompt_reuse_cap_blocks(total_input, kv_bs);
        prefix_reused = kv.allocate_blocks_with_prefix(req.id, req.key_tokens(), max_reuse, req.prefix_salt,
                                                       restore_chain_of(req.recurrent_restore));
        if (prefix_reused < 0) {
            // KV exhausted even after cached-block reclamation. The old fallback
            // evicted live sequences (every lru_order_ entry is live; no
            // recompute path) → silent corruption. Reject-newest instead.
            req.status = RequestStatus::CANCELLED;
            return Outcome::Cancelled;
        }

        if (prefix_reused > 0) {
            int effective_reused = (prefix_reused > 1) ? prefix_reused - 1 : 0;
            int skip_tokens = effective_reused * kv_bs;
            if (skip_tokens >= total_input) {
                skip_tokens = (total_input / kv_bs) * kv_bs;
                if (skip_tokens >= total_input) {
                    skip_tokens = total_input - 1;
                }
            }
            if (skip_tokens > offset) {
                IMP_LOG_INFO("PrefixCache: seq %d skipping %d/%d prefill tokens (%d blocks reused)", req.id,
                             skip_tokens, total_input, prefix_reused);
                req.cached_tokens = skip_tokens;
                offset = skip_tokens;
                req.prefill_offset = offset;
                chunk_len = total_input - offset;
                is_last_chunk = true;
                // Re-apply the offset-aware S-matrix clamp: effective_chunk was
                // computed for the pre-skip offset, but a cuBLAS-served chunk at
                // the new offset may need to shrink (n × ctx_len ≤ s_cap²).
                int max_chunk = svc_.executor->workspace().max_safe_prefill_chunk(offset, effective_chunk,
                                                                                  kv_bs);
                if (max_chunk > 0 && max_chunk < effective_chunk)
                    effective_chunk = max_chunk;
                if (chunk_len > effective_chunk) {
                    chunk_len = effective_chunk;
                    is_last_chunk = false;
                }
                if (const int32_t img = bidir_image_token();
                    img >= 0 &&
                    !image_safe_chunk(req, img, offset, effective_chunk, chunk_len, is_last_chunk))
                    return Outcome::Cancelled;
                ctx_len = offset + chunk_len;
                svc_.executor->workspace().arena().resize_workspace(chunk_len, pf_stream);
            }
        }

        // StopAndSnapshot::hybrid_prefix_reuse_limit attached a snapshot valid only if the
        // prefill resumes at its OWN boundary. Since the skip here is
        // `prefix_reused - 1` blocks then clamped, a mismatch could pair a
        // restore at block b with a prefill resuming at b-1 (state one block ahead of its KV) - dropping
        // costs a prefill, keeping corrupts silently.
        if (req.recurrent_restore && req.recurrent_restore->n_tokens != req.cached_tokens) {
            IMP_LOG_WARN(
                "PrefixCache: seq %d snapshot boundary %d != %d skipped tokens - discarding the "
                "recurrent snapshot and prefilling from scratch",
                req.id, req.recurrent_restore->n_tokens, req.cached_tokens);
            req.recurrent_restore.reset();
        }
    } else {
        int additional = num_blocks - existing;
        // allocate_blocks already reclaims cached blocks; if it still fails
        // the KV cache is genuinely exhausted. Reject-newest: cancel this
        // request, leave in-flight ones intact (evicting a live sequence corrupts silently).
        if (additional > 0 && !kv.allocate_blocks(req.id, additional))
            return Outcome::KvRefused;
    }
    return Outcome::Continue;
}

// SWA-aware sizing: live window blocks for this chunk's write range plus
// the window its queries/continuation-gathers read back into. Trimming of
// blocks that fell out of the window happens after the chunk commits.
SerialPrefill::Outcome SerialPrefill::prepare_window_(Request& req, const Chunk& c, cudaStream_t pf_stream) {
    if (!svc_.swa_sizing_active)
        return Outcome::Continue;
    KVCacheManager& kv = *svc_.kv_manager;
    const int offset = c.offset;
    // SWA snapshot restore (prefix-cache hit): fill the window blocks at
    // the reused-prefix boundary BEFORE the continuation chunk's gathers
    // read them - a failed restore is treated like a swa().prepare failure below.
    if (req.swa_restore && offset > 0 && offset == req.cached_tokens) {
        const auto rt0 = std::chrono::steady_clock::now();
        const auto& entry = *req.swa_restore;
        const bool ok = entry.data && entry.n_tokens == offset && stop_.swa_snapshots() &&
                        stop_.swa_snapshots()->entry_bytes() == kv.swa().snapshot_bytes() &&
                        kv.swa().snapshot_restore(req.id, offset, entry.data, pf_stream);
        req.swa_restore.reset();
        if (!ok) {
            IMP_LOG_WARN("SwaSnapshot: restore failed for req %d at %d tokens — cancelling", req.id, offset);
            // Not KV pressure: a snapshot that does not match, not a pool
            // that cannot allocate (#1641).
            return Outcome::CancelSequence;
        }
        IMP_LOG_INFO(
            "SwaSnapshot: restored %d-token window for req %d (enqueue %.2f ms)", offset, req.id,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count());
    }
    kv.swa().trim(req.id, offset);
    if (!kv.swa().prepare(req.id, offset, c.ctx_len))
        return Outcome::KvRefused;
    return Outcome::Continue;
}

// The serial pool regions when chunk_len fits, else cudaMallocAsync (all five or none; the SWA table is
// 0 bytes and stays null without SWA). false = the allocation failed (req.status set).
bool SerialPrefill::select_meta_(Request& req, Chunk& c, bool want_swa, size_t bt_ints, size_t bt_swa_ints,
                                 cudaStream_t pf_stream) {
    if (pool_.tok != nullptr && c.chunk_len <= svc_.rt.max_seq_len) {  // bound once the pool exists
        c.dev.tok = pool_.tok;
        c.dev.pos = pool_.pos;
        c.dev.bt = pool_.bt;
        if (want_swa)
            c.dev.bt_swa = pool_.bt_swa;
        c.dev.ctx = pool_.ctx;
        c.pool_used = true;
        return true;
    }
    // Not counted as KV pressure: this is a metadata allocation
    // failure, not the KV pool refusing blocks (#1641).
    return meta_ok(req,
                   device_alloc_all_async(pf_stream, dev_req(c.dev.tok, c.chunk_len * sizeof(int32_t)),
                                          dev_req(c.dev.pos, c.chunk_len * sizeof(int)),
                                          dev_req(c.dev.bt, bt_ints * sizeof(int)),
                                          dev_req(c.dev.bt_swa, want_swa ? bt_swa_ints * sizeof(int) : 0),
                                          dev_req(c.dev.ctx, sizeof(int))),
                   "metadata malloc");
}

// Upload token_ids / positions / block_tables / context_lens to device. Pinned staging buffers avoid an
// internal pageable->pinned copy. false = allocation failed: the caller cancels the sequence.
bool SerialPrefill::upload_(Request& req, Chunk& c, const std::vector<int>& block_table,
                            const std::vector<int>& swa_block_table, cudaStream_t pf_stream) {
    c.dev = {};
    c.pool_used = false;
    const bool want_swa = svc_.swa_sizing_active && !swa_block_table.empty();
    if (!select_meta_(req, c, want_swa, block_table.size(), swa_block_table.size(), pf_stream))
        return false;
    stage_tokens_(req, c, pf_stream);
    meta_ok(req,
            cudaMemcpyAsync(c.dev.bt, block_table.data(), block_table.size() * sizeof(int),
                            cudaMemcpyHostToDevice, pf_stream),
            "memcpy block_tables");
    if (want_swa && c.dev.bt_swa) {
        meta_ok(req,
                cudaMemcpyAsync(c.dev.bt_swa, swa_block_table.data(), swa_block_table.size() * sizeof(int),
                                cudaMemcpyHostToDevice, pf_stream),
                "memcpy block_tables_swa");
    }
    meta_ok(req, cudaMemcpyAsync(c.dev.ctx, &c.ctx_len, sizeof(int), cudaMemcpyHostToDevice, pf_stream),
            "memcpy context_lens");
    return true;
}

void SerialPrefill::stage_tokens_(Request& req, const Chunk& c, cudaStream_t pf_stream) {
    const int chunk_len = c.chunk_len;
    const int offset = c.offset;
    const int max_seq_len = svc_.rt.max_seq_len;
    // PINNED sources are truly asynchronous: the H2D reads the buffer when the
    // copy EXECUTES (stream order), not when enqueued. Must wait for the
    // previous chunk's copies to run first, or a host running several
    // fully-async chunks ahead uploads chunk c+N's data for chunk c (#548).
    // Pageable sources below (block_table, ctx_len) are safe by CUDA semantics.
    if (staging_.evt && (staging_.token_ids.as<int32_t>() || staging_.positions.as<int>()) &&
        chunk_len <= max_seq_len)
        IMP_CUDA_CHECK_LOG(cudaEventSynchronize(staging_.evt));
    if (int32_t* h_tok = staging_.token_ids.as<int32_t>(); h_tok && chunk_len <= max_seq_len) {
        memcpy(h_tok, req.input_tokens.data() + offset, chunk_len * sizeof(int32_t));
        meta_ok(req,
                cudaMemcpyAsync(c.dev.tok, h_tok, chunk_len * sizeof(int32_t), cudaMemcpyHostToDevice,
                                pf_stream),
                "memcpy token_ids");
    } else {
        meta_ok(req,
                cudaMemcpyAsync(c.dev.tok, req.input_tokens.data() + offset, chunk_len * sizeof(int32_t),
                                cudaMemcpyHostToDevice, pf_stream),
                "memcpy token_ids");
    }

    if (int* h_pos = staging_.positions.as<int>(); h_pos && chunk_len <= max_seq_len) {
        for (int i = 0; i < chunk_len; i++)
            h_pos[i] = offset + i;
        meta_ok(req,
                cudaMemcpyAsync(c.dev.pos, h_pos, chunk_len * sizeof(int), cudaMemcpyHostToDevice, pf_stream),
                "memcpy positions");
    } else {
        std::vector<int> positions(chunk_len);
        for (int i = 0; i < chunk_len; i++)
            positions[i] = offset + i;
        meta_ok(req,
                cudaMemcpyAsync(c.dev.pos, positions.data(), chunk_len * sizeof(int), cudaMemcpyHostToDevice,
                                pf_stream),
                "memcpy positions");
    }

    if (staging_.evt && (staging_.token_ids.as<int32_t>() || staging_.positions.as<int>()) &&
        chunk_len <= max_seq_len)
        IMP_CUDA_CHECK_LOG(cudaEventRecord(staging_.evt, pf_stream));
}

}  // namespace imp
