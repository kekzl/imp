#pragma once

#include "memory/device_owned.h"
#include "memory/plan.h"  // library_reserve_default_bytes

// Internal helpers shared across engine_*.cpp translation units.
// Not part of any public API; included only by src/runtime/engine*.cpp.

#include "audio/audio_pipeline.h"
#include "vision/vision_model.h"
#include "vision/vision_pipeline.h"
#include "runtime/draft_tree.h"
#include "runtime/request.h"
#include "compute/sampling.h"
#include "model/tokenizer.h"
#include "model/ngram_table.h"  // ngram_context_at
#include "model/model.h"
#include "runtime/batch.h"
#include "exec/executor.h"
#include "exec/workspace_sizes.h"
#include "runtime/kv_fp8_scale_init.h"  // kv_cache.fp8_scale (warmup calibration)
#include "core/logging.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace imp {
struct EngineRuntimeState;  // runtime/engine_config.h
}  // namespace imp

namespace imp::engine_internal {

// The prefill metadata buffers of one chunk when the pre-allocated pool was not used: 5
// stream-ordered owners (the SWA table is null without SWA, #1644), all empty on the pool path.
// reset() only after the last kernel reading them is enqueued on that stream.
struct PrefillMetaFallback {
    struct Buf {
        void* ptr;
        size_t bytes;
    };
    DeviceOwned<void> own[5];
    void adopt(cudaStream_t stream, const std::array<Buf, 5>& bufs) {
        for (size_t i = 0; i < bufs.size(); ++i)
            own[i].adopt_async(bufs[i].ptr, bufs[i].bytes, stream);
    }
    void reset() {
        for (auto& o : own)
            o.reset();
    }
};

// Per-step sampler seed: request seed (or hash(id) ^ clock, fixed at the request's first draw) + output
// token count. Masked to 31 bits: samplers read a negative seed as unset and draw with the fixed 42u.
inline int compute_step_seed(const Request& req) {
    if (req.seed < 0 && !req.draw_base_set) {
        req.draw_base = static_cast<unsigned>(std::hash<int>{}(req.id) ^
                                              std::chrono::steady_clock::now().time_since_epoch().count());
        req.draw_base_set = true;
    }
    const unsigned base = req.seed >= 0 ? static_cast<unsigned>(req.seed) : req.draw_base;
    return static_cast<int>((base + static_cast<unsigned>(req.output_tokens.size())) & 0x7fffffffu);
}

[[nodiscard]] inline bool greedy_request(const Request& req) {
    return req.temperature <= 0.0f || req.top_k == 1;
}

// req's speculative-verify draw at its next output index (seed0 = compute_step_seed); greedy -> top_k 0.
inline VerifySampling verify_sampling_for(const Request& req, int vocab_size) {
    VerifySampling s;
    if (greedy_request(req)) {
        s.top_k = 0;
        return s;
    }
    s.temperature = req.temperature;
    s.top_p = req.top_p;
    s.min_p = req.min_p;
    s.typical_p = req.typical_p;
    s.top_k = sample_effective_top_k(req.top_k, vocab_size);
    s.seed0 = compute_step_seed(req);
    return s;
}

// Batched verify draws, T rows per request (spec/spec_sampled.cpp): a sampled request's row j draws with
// its params and the seed of output index size() + j, a greedy one's rows argmax (top_k 0). Empty: all
// greedy.
std::vector<VerifySampling> verify_row_draws(const std::vector<std::shared_ptr<Request>>& reqs, int T,
                                             int vocab_size);
// Draft-tree verify draws of a sampled request: chunk row r draws the output index size() + depth(r), so
// siblings share one seed and the verified path draws what a linear chunk would.
std::vector<VerifySampling> tree_row_draws(const VerifySampling& s, const DraftTree& tree);
// MTP draft draws (coupled MTP drafts), row lv * m + i: request reqs[bound[i]]'s draft level lv
// draws with its params and the seed of output index size() + lv, the seed of the verify row that checks
// it. A greedy request's rows take top_k 1. Empty: no bound request samples.
inline std::vector<VerifySampling> draft_row_draws(const std::vector<std::shared_ptr<Request>>& reqs,
                                                   const std::vector<int>& bound, int levels,
                                                   int vocab_size) {
    std::vector<VerifySampling> rows;
    const size_t m = bound.size();
    for (size_t i = 0; i < m; ++i) {
        const VerifySampling s = verify_sampling_for(*reqs[static_cast<size_t>(bound[i])], vocab_size);
        if (s.top_k < 1 || s.top_k > SAMPLE_MAX_TOP_K)
            continue;
        if (rows.empty())
            rows.assign(m * static_cast<size_t>(levels), VerifySampling{.top_k = 1});
        for (int lv = 0; lv < levels; ++lv) {
            VerifySampling& r = rows[(static_cast<size_t>(lv) * m) + i];
            r = s;
            r.seed0 = static_cast<int>((static_cast<unsigned>(s.seed0) + static_cast<unsigned>(lv)) &
                                       0x7fffffffu);
        }
    }
    return rows;
}

// Build a TokenLogprobInfo on the host from the PROCESSED logits: the row the
// sampler drew from, after penalties, logit_bias, bans, the constraint mask,
// min_p and typical_p (executor_sampling.cu applies them in place). vLLM
// calls this `processed_logprobs`; a masked token reads as probability 0
// (AUDIT_ARCH_2026 E-3, documented in docs/API.md).
inline TokenLogprobInfo build_logprob_info(const float* h_logits, int vocab_size, int32_t sampled_token,
                                           int top_logprobs, Tokenizer* tok) {
    LogprobResult lp_result;
    compute_logprobs_cpu(h_logits, vocab_size, sampled_token, top_logprobs, &lp_result);

    TokenLogprobInfo info;
    info.logprob = lp_result.sampled_logprob;
    info.text = tok ? tok->decode_token(sampled_token) : std::string{};  // no tokenizer: ids only
    info.top.reserve(lp_result.top.size());
    for (const auto& [tid, tlp] : lp_result.top) {
        info.top.push_back({tid, tlp, tok ? tok->decode_token(tid) : std::string{}});
    }
    return info;
}

// runtime.no_vision: drop the tower before the arena demand is read, so it reserves nothing.
inline void drop_vision_tower_if_disabled(Model& model, bool no_vision) {
    if (no_vision && model.vision_tower) {
        IMP_LOG_INFO("runtime.no_vision: vision tower dropped, image and video parts answer 400");
        model.vision_tower.reset();
    }
}

// attention.apa_eps as this model can use it: Inkling runs its own forward, never the executor's
// attention, so it gets 0 (no APA scratch in the arena plan, no APA warmup).
inline float apa_eps_for(const Model& model, float apa_eps) {
    return model.config().arch == ModelArch::INKLING2 ? 0.0f : apa_eps;
}

// The T2 arena plan's inputs beside the model, at `prefill_chunk` rows per chunk
// (engine_workspace_warmup.cpp).
ExecPlanInputs exec_plan_inputs(const Model& model, const RuntimeConfig& rc, const EngineRuntimeState& rt,
                                int prefill_chunk);
// RA2 / APA take their arena slab once, at these sizes.
void set_prefill_attention_bounds(const Model& model, const ExecPlanInputs& in);

// Arena bytes the Gemma-4 audio tower + clip scratch take (0 without a tower); uploaded at warmup.
inline size_t audio_arena_bytes(Model& model) {
    return model.audio_tower ? AudioPipeline::demand_bytes(*model.audio_tower) : 0;
}

// A tower that fails to come up leaves the text model serving: input_audio then answers 400.
inline void init_audio_pipeline(AudioPipeline& audio, Model& model) {
    if (model.audio_tower && !audio.init(*model.audio_tower))
        IMP_LOG_WARN("Gemma-4 audio tower failed to initialise: continuing without audio input");
}

// Gemma-4 SafeTensors tower: serves through the mmproj pipeline; an explicit --mmproj wins, a tower
// that fails leaves the text model serving. Returns the checkpoint tower still to bring up (Qwen3-VL,
// InternVL), nullptr when none is left.
inline VisionModel* init_gemma4v_vision(VisionPipeline& vision, Model& model, bool have_mmproj,
                                        cudaStream_t stream) {
    VisionModel* tower = model.vision_tower.get();
    if (!tower || !tower->config.is_gemma4v)
        return tower;
    if (have_mmproj)
        IMP_LOG_WARN("vision: --mmproj given and the checkpoint carries a Gemma-4 tower; the mmproj wins");
    else if (!vision.init_from_tower(*tower, &model, stream))
        IMP_LOG_WARN("Gemma-4 vision tower failed to initialise, continuing text-only");
    return nullptr;
}

// runtime.no_audio: same, for the Gemma-4 audio tower.
inline void drop_audio_tower_if_disabled(Model& model, bool no_audio) {
    if (no_audio && model.audio_tower) {
        IMP_LOG_INFO("runtime.no_audio: audio tower dropped, input_audio parts answer 400");
        model.audio_tower.reset();
    }
}

// The library reserve the PLAN charges: imp.conf's vram.library_reserve_mb (or the measurement
// cache's value, loaded into it), else this host's default. Shared because both the audit table
// and the warmup reporter need the same number, and duplicating the ternary at two call
// sites is how the two drift apart (AUDIT B41 is that drift, one level up).
inline size_t library_reserve_charge(int library_reserve_mb, bool wddm) {
    return library_reserve_mb < 0 ? library_reserve_default_bytes(wddm)
                                  : (static_cast<size_t>(library_reserve_mb) << 20);
}

inline size_t library_reserve_charge(int library_reserve_mb) {
    return library_reserve_mb < 0 ? library_reserve_default_bytes()
                                  : (static_cast<size_t>(library_reserve_mb) << 20);
}

// How a start's measurement compares with its charge. Within: |diff| <= max(charge / 5, 256 MiB).
// DefaultOver: the host default over-reserved, warmup re-sizes the KV pool to the measurement
// (#2436), an INFO. PinnedOver: a pin or cached value over-reserved, nothing re-sizes it. Under:
// caches and pools were sized against VRAM the libraries took. The last two WARN.
enum class LibraryReserveVerdict { Within, DefaultOver, PinnedOver, Under };

inline LibraryReserveVerdict library_reserve_verdict(size_t charged, size_t measured, bool default_charged) {
    const size_t tol = std::max<size_t>(charged / 5, size_t{256} << 20);
    if (measured > charged)
        return measured - charged > tol ? LibraryReserveVerdict::Under : LibraryReserveVerdict::Within;
    if (charged - measured <= tol)
        return LibraryReserveVerdict::Within;
    return default_charged ? LibraryReserveVerdict::DefaultOver : LibraryReserveVerdict::PinnedOver;
}

// The library reserve this start measured: max(forward window, whole-init residual), the residual
// being device use minus the pool ledger. None without a forward window, and none when the residual
// is negative: the ledger then counts a pool twice and hides the libraries (#2347, 27B: -253 MiB).
// What the first forward claimed that no pool and no named charge explains: the growth of the
// reconciliation residual across the window, less named_in_window (bytes the window took that
// are attributed outside the ledger, the IMMA prefill planes). Device growth alone counted every
// tracked buffer the forward commits lazily a second time (Inkling-2-Mini: 733 MiB).
inline size_t library_forward_window(int64_t residual_before, int64_t residual_after,
                                     size_t named_in_window) {
    const int64_t grown = residual_after - residual_before - static_cast<int64_t>(named_in_window);
    return grown > 0 ? static_cast<size_t>(grown) : 0;
}

inline std::optional<size_t> library_reserve_measurement(size_t forward_window, int64_t residual) {
    if (forward_window == SIZE_MAX || residual < 0)
        return std::nullopt;
    return std::max(forward_window, static_cast<size_t>(residual));
}

// PLE n-gram context of each decode-step sequence: its tokens at pos0-2, pos0-1 (pos0 = its
// first row), into `out` [n_seq][ctx_len]. nullptr without PLE or when rows do not split evenly.
inline const int32_t* ple_step_context(int ctx_len, int32_t eos,
                                       const std::vector<std::shared_ptr<Request>>& rows,
                                       const std::vector<int32_t>& positions, int total_tokens,
                                       std::vector<int32_t>& out) {
    const int n_seq = static_cast<int>(rows.size());
    if (ctx_len <= 0 || n_seq <= 0 || total_tokens % n_seq != 0 ||
        positions.size() < static_cast<size_t>(total_tokens))
        return nullptr;
    const int per_seq = total_tokens / n_seq;
    out.assign(static_cast<size_t>(n_seq) * ctx_len, 0);
    for (int s = 0; s < n_seq; s++) {
        const Request& r = *rows[static_cast<size_t>(s)];
        // false = positions past the history are eos-filled, the documented contract (ngram_table.h).
        (void)ngram_context_at(r.input_tokens.data(), static_cast<int>(r.input_tokens.size()),
                               r.output_tokens.data(), static_cast<int>(r.output_tokens.size()),
                               positions[static_cast<size_t>(s) * per_seq], ctx_len, eos,
                               out.data() + (static_cast<size_t>(s) * ctx_len));
    }
    return out.data();
}

// The decode step's host work with each row's PLE context: on the device n-gram table the rows' contexts
// are uploaded and the forward gathers (InferenceState::ple_device_ctx), else
// GraphExecutor::prepare_decode_step_host stages the rows (InferenceState::ple_host_ready).
inline void prepare_decode_step(GraphExecutor& ex, const Model& model,
                                const std::vector<std::shared_ptr<Request>>& rows, const Batch& batch,
                                cudaStream_t stream, InferenceState& state) {
    const int32_t* ctx = ple_step_context(ex.layer_extras().ple_context_len(),
                                          model.config().ple_eos_token_id, rows, batch.positions,
                                          batch.total_tokens, ex.layer_extras().ngram_step_scratch());
    const int n_seq = static_cast<int>(rows.size());
    state.ple_device_ctx = ctx != nullptr && ex.layer_extras().ple_device_live() &&
                           ex.prepare_decode_step_device(batch.total_tokens, n_seq, ctx, stream);
    if (!state.ple_device_ctx)
        state.ple_host_ready = ex.prepare_decode_step_host(batch.token_ids.data(), batch.total_tokens, n_seq,
                                                           ctx, stream);
}

// D2H copy, then stream sync; the first failure is returned.
inline cudaError_t copy_d2h_sync(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    const cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
    return err != cudaSuccess ? err : cudaStreamSynchronize(stream);
}

// Engine::init fails when its stream cannot be created: a null stream_ would serve every
// launch on the legacy default stream (audit C-11). Returns false and logs the CUDA error.
[[nodiscard]] inline bool open_engine_stream(CudaStream& stream) {
    const cudaError_t err = stream.try_create(cudaStreamNonBlocking);
    if (err != cudaSuccess)
        IMP_LOG_ERROR("engine stream create failed: %s, refusing to load", cudaGetErrorString(err));
    return err == cudaSuccess;
}

}  // namespace imp::engine_internal
