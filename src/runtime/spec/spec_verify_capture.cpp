// spec_verify_capture.cpp: graph-captured verify chunk (#847), SpecVerifier (B-172 step 4c).
//
// Capture mode (InferenceState::ctx_capacity > 0): kernels read real lengths
// from device (context_lens[0], d_past_len) instead of baking q_offset/ctx_len;
// grids and K/V scratch size once for ctx_capacity; per-step values refresh via
// H2D (SpecVerifyBuffers d_tokens/positions/block_table/context_len/past_len).
//
// Bucketing pads drafts to {9, 17, 33, k_max+1} tokens with copies of t0;
// padded rows sit after every real row (invisible under causal masking) and
// are dropped by the same rollback as rejected drafts; verify reads argmax
// rows [0, real_chunk_len) only.
//
// Hybrids (SSMState): pad rows would corrupt conv/scan state in place, so
// chunk kernels read the real chunk length from device (d_chunk_len) and stop
// state updates at the last real row; slab pointers (seq_base(slot)) are
// baked in, so the graph cache key includes the recurrent slot.
//
// First use of a bucket runs eager through the same capture-mode path (algo
// warmup); second use captures. Capture/launch failure falls back to eager;
// repeated failures permanently disable capture for the process. Graphs bake
// pointers into the executor workspace and spec staging buffers; both
// invalidate the cache on move (Workspace::generation; free_buffers ->
// free_graphs).

#include "runtime/spec/spec_verifier.h"
#include "runtime/spec/spec_verify_state.h"

#include "compute/attention_paged.h"
#include "compute/gemm.h"
#include "core/config/attention.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/spec/spec_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace imp {

// Pre-sizes the speculative-verify allocations (chunk-capture K/V scratch,
// consolidated spec staging block, verify argmax/penalty scratch) that would
// otherwise be taken lazily during serving, avoiding a race against the KV
// pool for capacity (#1103).
//
// Capacity comes from the same expressions the runtime uses, evaluated at
// their maxima; a later call with a smaller request hits the >= guards inside
// ensure_* and allocates nothing.
void SpecDecoder::prewarm_scratch() {
    // Plan row "MTP draft workspace", taken before Serving (Qwen3.8-27B: 360 MiB after init_complete
    // until #3038); arms MTP, so the scratch below is prewarmed for it too.
    mtp_.take_planned_workspace([this] { verifier_.prewarm_state_scratch(); });
    const auto& scfg = *svc_.rc.speculative;
    const bool spec_on = scfg.ngram || scfg.suffix || scfg.capture || mtp_.enabled();
    if (!spec_on || !svc_.executor)
        return;

    // Goes through capture_ready (not a direct resolve) so its
    // eligibility guards (host-offload, census probe) are not
    // duplicated; ctx_padded=1 makes this a side-effect-only call.
    if (scfg.capture)
        (void)verifier_.capture_ready(1, 1);

    // Staging + block tables, at the caps spec_driver_ngram.cpp would reach:
    // the largest capture bucket, and a block table covering the whole context.
    const int kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const int chunk_cap = std::max({verifier_.capture_bucket_max(), cfg::kSpecDraftK + 1, 33});
    const int ctx_for_table = std::max(svc_.rt.max_seq_len, verifier_.capture_ctx_cap());
    const int table_cap = ((ctx_for_table + kv_bs - 1) / kv_bs) + 16;
    if (!verifier_.ensure_buffers(chunk_cap, table_cap)) {
        IMP_LOG_WARN(
            "[spec] scratch prewarm failed (chunk_cap=%d table_cap=%d) — "
            "buffers will be taken on first use instead",
            chunk_cap, table_cap);
        return;
    }
    svc_.executor->sampler().prewarm_verify_scratch(scfg.sampled ? chunk_cap : 0, scfg.sampled);
    // Hybrid verify state scratch: (1 + snap_rows()) x one recurrent slot, charged in the KV plan (#2452).
    verifier_.prewarm_state_scratch();
    IMP_LOG_INFO("[spec] scratch prewarmed: chunk_cap=%d table_cap=%d ctx_cap=%d", chunk_cap, table_cap,
                 verifier_.capture_ctx_cap());
}

// API glue (imp_enable_mtp_spec_decode): the workspace is MtpDrafter's, the hybrid verify scratch it
// prewarms in the same labelled scope is SpecVerifier's.
bool SpecDecoder::enable_mtp(int k) {
    return mtp_.enable(k, [this] { verifier_.prewarm_state_scratch(); });
}

int SpecVerifier::capture_bucket_max() const {
    const auto& scfg = *svc_.rc.speculative;
    // kSpecDraftK / ngram_k_max size the matcher and recycling drafts; an MTP-only run keeps k + 1 rows.
    int k_max = (scfg.ngram || scfg.token_recycling) ? cfg::kSpecDraftK : 1;
    if (scfg.suffix && scfg.ngram)
        k_max = std::max(k_max, ngram_k_max(svc_));
    if (mtp_.enabled())
        k_max = std::max(k_max, mtp_.k());
    if (tree_route_ok(svc_))
        k_max = std::max(k_max, std::min(scfg.dspark_tree, kDraftTreeRows - 1));
    return k_max + 1;
}

// Context tier: power of two >= ctx (floor 4096), clamped to the resolved
// capacity. Sizes the baked gather grids close to the real context.
// paged_attn: a verify whose rows ride paged decode attention (no K/V gather scratch) captures up to the
// context, not kSpecCaptureCtxCap. Qwen3.8-27B-NVFP4, 1 chat at 40k: eager 92.52 -> 126.77 tok/s.
int SpecVerifier::capture_ctx_tier(int ctx_padded, bool paged_attn) const {
    int tier = 4096;
    while (tier < ctx_padded)
        tier <<= 1;
    return std::min(tier, std::max(capture_ctx_cap(paged_attn), ctx_padded));
}

int SpecVerifier::capture_bucket(int chunk_len) const {
    const int cap = std::max(chunk_len, capture_bucket_max());
    // 3/5 buckets (#964): split-K count derives from the PADDED row count at
    // capture time, so finer buckets keep it close to the real chunk (a 2-row
    // draft padded to 9 baked 5 splits instead of 21, KV walk grew 4x).
    // 4 = token-recycling depth-3 chunk (#1055): one batched-GEMV weight
    // sweep (MR=4); padding to 5 pays a second sweep.
    // 6/8 = W=2 multi-candidate chunk at depth 2/3 (W*(1+depth) rows);
    // rounding to 9 wastes a third of the rows.
    for (int b : {3, 4, 5, 6, 8, 9, 17, 33}) {
        if (chunk_len <= b && b <= cap)
            return b;
    }
    return cap;
}

bool SpecVerifier::capture_ready(int ctx_padded, int rows, bool paged_attn) {
    const auto& scfg = *svc_.rc.speculative;
    if (!scfg.capture || capture_doomed_)
        return false;
    // SSMState hybrids ARE capture-eligible (pad rows read chunk length from
    // device, cache keyed on the recurrent slot); MoE host-offload is not: it
    // syncs on the host per layer.
    if (svc_.offload_mgr)
        return false;
    GraphExecutor* ex = svc_.executor.get();
    if (!ex)
        return false;
    if (capture_ctx_cap_ < 0) {  // resolve once per engine
        capture_ctx_cap_ = 0;
        if (ex->workspace().chunk_capture_supported()) {
            int cap = cfg::kSpecCaptureCtxCap;
            if (svc_.rt.max_seq_len > 0)
                cap = std::min(cap, svc_.rt.max_seq_len);
            if (cap > 0 && ex->attention().ensure_chunk_capture_scratch(cap))
                capture_ctx_cap_ = cap;
        }
        IMP_LOG_INFO("[spec-capture] %s (ctx_cap=%d)",
                     capture_ctx_cap_ > 0 ? "enabled" : "not applicable for this model", capture_ctx_cap_);
    }
    if (capture_ctx_cap_ <= 0 || ctx_padded > capture_ctx_cap(paged_attn))
        return false;
    // Host experts cap the rows at kHostDecodeRowsMax: a shorter chunk needs no per-step expert walk.
    return rows <= MoeRunner::kHostDecodeRowsMax || ex->moe_runner().moe_host_rows_capture_max() == 0;
}

void SpecVerifier::free_graphs() {
    // SpecVerifyGraph::exec is a CudaGraphExec — clear() destroys the handles.
    graphs_.clear();
}

bool SpecVerifier::captured_forward(InferenceState& state, Tensor& logits_out, cudaStream_t stream) {
    // A capture-on step: the capture, its eager warmup and fidelity forwards share one GEMM route.
    state.spec_verify_smallm = true;
    // The graphs bake workspace pointers — invalidate when the arena moved.
    const uint64_t ws_gen = Workspace::generation();
    if (ws_gen != capture_ws_gen_) {
        if (!graphs_.empty()) {
            IMP_LOG_INFO("[spec-capture] workspace reallocated — dropping %zu cached graphs", graphs_.size());
            free_graphs();
        }
        capture_ws_gen_ = ws_gen;
    }

    // Hybrids bake the recurrent slab pointer (seq_base(slot)) into the
    // graph, so slot is part of the cache key. Batched verify addresses
    // slots via device tables (no baked pointer), so it keys like a dense
    // model.
    const bool batched_verify = state.ssm_out_slots != nullptr && state.ssm_snap_slots != nullptr;
    const int rec_slot = (state.ssm_state && !batched_verify) ? state.ssm_seq_id : -1;
    const int grouped_rows = state.attn_tree != nullptr  ? -state.attn_tree_groups
                             : state.ssm_grouped_chunk() ? state.ssm_seq_tokens
                                                         : 0;
    auto& slot =
        graphs_[{state.n_tokens, state.ctx_capacity, rec_slot, grouped_rows, state.attn_row_plan_ctx}];
    if (slot.exec) {
        // diagnostics.spec_capture_fidelity: verifies a cached graph reproduces
        // an eager forward of the same state (restores the recurrent slab
        // pre-replay; non-hybrids need no restore) and diffs the row-0 logits.
        // Not used for the batched verify: its eager forward mutates live
        // slots in place, so a second forward of the same state cannot be
        // staged.
        if (svc_.rc.diagnostics->spec_capture_fidelity && svc_.model && !batched_verify &&
            fidelity_replay(state, logits_out, slot.exec, rec_slot, stream))
            return true;
        cudaError_t err = cudaGraphLaunch(slot.exec, stream);
        if (err == cudaSuccess)
            return true;
        IMP_LOG_WARN("[spec-capture] graph launch failed (%s) — dropping graph cache",
                     cudaGetErrorString(err));
        cudaGetLastError();
        free_graphs();
        return false;  // caller runs the eager forward
    }
    if (slot.eager_uses++ == 0)
        return false;  // warmup: caller runs eager through the capture-mode path
    return capture_into(slot, state, logits_out, rec_slot, stream);
}

bool SpecVerifier::fidelity_replay(InferenceState& state, Tensor& logits_out, cudaGraphExec_t exec,
                                   int rec_slot, cudaStream_t stream) {
    SSMState* ssm = svc_.ssm_state.get();
    GraphExecutor& ex = *svc_.executor;
    const bool hybrid_restore = state.ssm_state != nullptr && bufs_.state_scratch && rec_slot >= 0;
    const size_t vocab = static_cast<size_t>(svc_.model->config_.vocab_size);
    std::vector<float> eager(vocab), graph(vocab);
    ex.forward_logits(state, logits_out, stream);
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    IMP_CUDA_CHECK_LOG(
        cudaMemcpy(eager.data(), logits_out.data, vocab * sizeof(float), cudaMemcpyDeviceToHost));
    if (hybrid_restore) {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm->seq_base(rec_slot), bufs_.state_scratch.get(),
                                           ssm->per_seq_bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    if (cudaGraphLaunch(exec, stream) != cudaSuccess)
        return false;
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    IMP_CUDA_CHECK_LOG(
        cudaMemcpy(graph.data(), logits_out.data, vocab * sizeof(float), cudaMemcpyDeviceToHost));
    size_t ie = 0, ig = 0;
    double mx = 0.0;
    for (size_t i = 0; i < vocab; i++) {
        const double d = std::fabs(static_cast<double>(eager[i]) - static_cast<double>(graph[i]));
        mx = std::max(mx, d);
        if (eager[i] > eager[ie])
            ie = i;
        if (graph[i] > graph[ig])
            ig = i;
    }
    fidelity_checked_++;
    fidelity_max_delta_ = std::max(fidelity_max_delta_, mx);
    if (ie != ig) {
        fidelity_differing_++;
        IMP_LOG_WARN(
            "[spec-capture] cached graph disagrees with an eager forward of the "
            "same state: argmax %zu vs %zu, max|dlogit|=%.4f (checked=%lld "
            "differing=%lld)",
            ig, ie, mx, fidelity_checked_, fidelity_differing_);
    }
    return true;
}

bool SpecVerifier::capture_into(SpecVerifyGraph& slot, InferenceState& state, Tensor& logits_out,
                                int rec_slot, cudaStream_t stream) {
    auto doom_check = [this](const char* why) {
        if (++capture_failures_ >= 2) {
            capture_doomed_ = true;
            IMP_LOG_WARN("[spec-capture] disabled after repeated failures (%s)", why);
        }
    };

    // Permanent telemetry: the first-use gap of a bucket is the largest
    // inter-token gap a warm server still shows (39-93 ms vs 10.7 ms steady
    // steps on Qwen3.8-27B-NVFP4); only a server log prices it without CUPTI
    // inflation.
    const auto t_cap0 = std::chrono::steady_clock::now();
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        IMP_LOG_WARN("[spec-capture] begin capture failed: %s", cudaGetErrorString(err));
        cudaGetLastError();
        doom_check("begin capture");
        return false;
    }
    // Let cuBLASLt record into the capture instead of the ~5x-slower WMMA
    // fallback (GGUF verify GEMMs) — every shape ran eagerly in the warmup
    // use, so Lt's algo cache and static workspace are warm. See gemm.cu.
    gemm_set_lt_capture_allowed(true);
    bool forward_threw = false;
    std::string what;
    try {
        svc_.executor->forward_logits(state, logits_out, stream);
    } catch (const std::exception& e) {
        forward_threw = true;
        what = e.what();
    } catch (...) {
        forward_threw = true;
        what = "(non-std exception)";
    }
    gemm_set_lt_capture_allowed(false);
    cudaGraph_t raw_graph = nullptr;
    err = cudaStreamEndCapture(stream, &raw_graph);
    CudaGraph graph;
    graph.reset(raw_graph);
    if (forward_threw || err != cudaSuccess || !graph) {
        IMP_LOG_WARN("[spec-capture] capture failed: %s%s%s",
                     err != cudaSuccess ? cudaGetErrorString(err) : "(forward threw)",
                     forward_threw ? " — " : "", forward_threw ? what.c_str() : "");
        cudaGetLastError();
        doom_check("capture");
        return false;
    }
    const auto t_inst0 = std::chrono::steady_clock::now();
    cudaGraphExec_t raw_exec = nullptr;
    err = cudaGraphInstantiate(&raw_exec, graph, 0);
    CudaGraphExec exec;
    exec.reset(raw_exec);
    graph.reset();
    if (err != cudaSuccess) {
        IMP_LOG_WARN("[spec-capture] instantiate failed: %s", cudaGetErrorString(err));
        cudaGetLastError();
        doom_check("instantiate");
        return false;
    }
    const auto t_launch0 = std::chrono::steady_clock::now();
    err = cudaGraphLaunch(exec, stream);
    if (err != cudaSuccess) {
        IMP_LOG_WARN("[spec-capture] first launch failed: %s", cudaGetErrorString(err));
        cudaGetLastError();
        doom_check("first launch");
        return false;
    }
    slot.exec = std::move(exec);
    capture_failures_ = 0;
    const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    IMP_LOG_INFO(
        "[spec-capture] verify chunk graph cached (n_tokens=%d, ctx_tier=%d, rec_slot=%d): "
        "capture %.1f ms, instantiate %.1f ms, launch %.1f ms",
        state.n_tokens, state.ctx_capacity, rec_slot, ms(t_cap0, t_inst0), ms(t_inst0, t_launch0),
        ms(t_launch0, std::chrono::steady_clock::now()));
    return true;
}

bool spec_cuda_ok(const char* tag, cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("%s: %s failed: %s", tag, op, cudaGetErrorString(err));
        return false;
    }
    return true;
}

bool ngram_resume_ok(const EngineServices& svc) { return !svc.model->profile().is_moe; }

int ngram_k_max(const EngineServices& svc) {
    const bool flat = svc.offload_mgr != nullptr || svc.ssm_state != nullptr || svc.model->profile().is_moe;
    return flat ? cfg::kSpecSuffixKMax : cfg::kSpecDenseKMax;
}

// KV blocks for all chunk positions (mirror step_decode's append loop).
// On allocation failure, trim back to the pre-step valid length (p0 KV
// entries: t0 has not been forwarded yet) and fall through to the normal
// decode path. False = rolled back, decline the step.
bool grow_chunk_kv(KVCacheManager& kv, int seq, const SpecVerifyDriver::Chunk& ch, bool swa_sizing) {
    while (static_cast<int>(kv.block_table(seq).size()) < ch.blocks_target) {
        const int new_block = kv.append_block(seq);
        if (new_block < 0) {
            // KV exhausted: roll back the speculative growth and fall
            // through to the normal decode path (evicting a live sequence
            // here would silently corrupt it).
            kv.rollback(seq, ch.p0);
            return false;
        }
    }
    // SWA-aware sizing: keep the trailing window live across the whole
    // chunk's write+read span [p0, ctx_len). Runs after the global append
    // loop above so the SWA table can pad to the grown global length.
    if (swa_sizing) {
        kv.swa().trim(seq, ch.p0);
        if (!kv.swa().prepare(seq, ch.p0, ch.ctx_len)) {
            kv.rollback(seq, ch.p0);
            return false;
        }
    }
    return true;
}

// Dense, non-MoE, non-MLA: the chunk rows can ride the batched-decode attention (#964).
bool decode_attn_route_ok(const EngineServices& svc, bool mc_on) {
    const ModelConfig& mc = svc.model->config();
    if (svc.ssm_state != nullptr || svc.model->profile().is_moe || mc.is_mla())
        return false;
    if (!svc.swa_sizing_active)
        return true;
    const KVCache* kv = svc.kv_cache;
    return !mc_on && kv != nullptr && (kv->qtype() == QType::F16 || kv->qtype() == QType::NVFP4) &&
           mc.head_dim_per_layer.empty() && mc.n_kv_heads_per_layer.empty() &&
           paged_attention_shared_rows_served(33, kv->head_dim(), mc.n_heads, kv->n_kv_heads(),
                                              kv->block_size());
}

bool tree_route_ok(const EngineServices& svc) {
    const auto& sc = *svc.rc.speculative;
    const ModelConfig& mc = svc.model->config();
    return sc.dspark_tree > 0 && !sc.dspark_model.empty() && !sc.token_recycling && svc.kv_cache != nullptr &&
           (svc.kv_cache->qtype() == QType::F16 || svc.kv_cache->qtype() == QType::NVFP4) &&
           mc.head_dim_per_layer.empty() && mc.n_kv_heads_per_layer.empty() &&
           svc.rc.attention->sparse_topk_tokens <= 0 && !svc.model->profile().learned_attn_sinks &&
           decode_attn_route_ok(svc, /*mc_on=*/false) &&
           paged_attention_tree_served(svc.kv_cache->head_dim(), mc.n_heads, svc.kv_cache->n_kv_heads(),
                                       svc.kv_cache->block_size());
}

// Hybrid / MoE: only the attention takes the rows, one batch-1 paged decode per row at its own context.
bool attn_rows_route_ok(const Model& model, bool decode_attn_route, bool mc_on, bool swa_sizing) {
    return !decode_attn_route && !mc_on && !model.config().is_mla() && !swa_sizing;
}

void fill_verify_state(InferenceState& state, const SpecVerifyDriver::Chunk& ch, KVCache* kv,
                       const VerifyDevPtrs& d, bool skip_lm_head, int ctx_tier) {
    state.token_ids = d.tokens;
    state.positions = d.positions;
    state.n_tokens = ch.chunk_pad;
    state.kv_cache = kv;
    state.block_tables = d.block_table;
    state.block_tables_swa = d.block_table_swa;
    state.context_lens = d.context_len;
    state.max_context_len = ch.ctx_len;
    state.n_sequences = 1;
    state.max_blocks_per_seq = 0;
    state.is_prefill = true;
    state.prefill_offset = ch.p0;
    state.spec_verify_chunk = true;
    state.attn_row_block_tables = nullptr;  // bind_decode_attn_route sets them for this verify only
    state.attn_row_ctx_lens = nullptr;
    state.attn_row_max_blocks = 0;
    state.chunk_rows_share_kv = false;
    state.kv_slots = nullptr;
    state.attn_tree = nullptr;
    state.attn_tree_groups = 1;
    state.attn_row_plan = {};
    state.attn_row_plan_ctx = 0;
    // greedy_argmax_all projects every chunk row; the fidelity diagnostic compares the forward's own logits.
    state.skip_lm_head = skip_lm_head;
    if (ch.capture_on) {
        // The tier (not the full capacity) sizes the baked gather grids; the
        // executor scratch covers the full capacity, so any tier fits it.
        state.ctx_capacity = ctx_tier;
        state.d_past_len = d.past_len;
        state.d_chunk_len = d.chunk_len;
    }
}

// #964 decode-attention route: present the chunk rows as n same-KV
// "sequences" with per-row context lens (p0+1+i) and row-replicated
// block tables; causality holds by construction, and run_attention
// takes the batched-decode split-K path (quantized-KV direct reads,
// context split across CTAs) instead of the small-M prefill FA2 tile +
// full-context FP16 KV gather.
void bind_decode_attn_route(InferenceState& state, const SpecVerifyDriver::Chunk& ch,
                            const std::vector<int>& block_table, SpecVerifyBuffers& vb, int ctx_tier,
                            cudaStream_t stream, bool attn_only, const DecodeAttnPlan& step_plan) {
    auto* const h_row_tables = vb.h_row_tables_pinned.as<int32_t>();
    int* const d_row_tables = vb.d_row_block_tables.get();
    int* const d_row_ctx_lens = vb.d_row_ctx_lens;
    const int row_cap = vb.table_cap;
    // Row ctx lens were staged with the chunk metadata above (pads and
    // short-candidate tails attend 1 token: their output is never read,
    // and a 1-token walk keeps the per-row KV traffic at real-chunk
    // cost). Only the row-replicated tables remain: pinned staging, one H2D of
    // the used entries, none while the tables stay the same (they change once per KV block).
    bool sent = !ch.mc_on && vb.row_tables_rows >= ch.chunk_pad && vb.row_tables_ints == block_table.size();
    for (int i = 0; i < ch.chunk_pad; ++i) {
        int32_t* const row = h_row_tables + (static_cast<size_t>(i) * row_cap);
        sent = sent && std::equal(block_table.begin(), block_table.end(), row);
        if (!sent)
            std::copy(block_table.begin(), block_table.end(), row);
    }
    // mc: alias each candidate's written block indices [mc_bp ..
    // mc_bp + mc_n_priv) to its private appended blocks: reads of the
    // committed prefix stay canonical, writes are candidate-isolated.
    if (ch.mc_on) {
        for (int i = 0; i < ch.chunk_len; ++i) {
            const int c = i / ch.mc_rows_per_cand;
            int32_t* row = h_row_tables + (static_cast<size_t>(i) * row_cap);
            for (int t = 0; t < ch.mc_n_priv; ++t)
                row[ch.mc_bp + t] = block_table[ch.mc_priv_base + (c * ch.mc_n_priv) + t];
        }
    }
    if (!sent) {
        vb.row_tables_rows = 0;
        vb.joint_tables.clear();
        const size_t pitch = static_cast<size_t>(row_cap) * sizeof(int32_t);
        sent = spec_cuda_ok("spec-ngram",
                            cudaMemcpy2DAsync(d_row_tables, pitch, h_row_tables, pitch,
                                              block_table.size() * sizeof(int32_t), ch.chunk_pad,
                                              cudaMemcpyHostToDevice, stream),
                            "row block tables H2D");
        if (sent && !ch.mc_on) {
            vb.row_tables_rows = ch.chunk_pad;
            vb.row_tables_ints = block_table.size();
        }
    }
    if (sent) {
        if (attn_only) {  // the rows ride decode_attend one by one at their own context (live lens)
            state.attn_row_block_tables = d_row_tables;
            state.attn_row_ctx_lens = d_row_ctx_lens;
            state.attn_row_max_blocks = row_cap;
            state.attn_row_plan = step_plan;
            state.attn_row_plan_ctx = ch.capture_on ? decode_attn_row_plan_ctx(step_plan, ch.p0 + 1) : 0;
            return;
        }
        state.chunk_decode_attn = true;
        state.chunk_rows_share_kv = !ch.mc_on && !ch.tree;
        state.n_sequences = ch.chunk_pad;
        state.context_lens = d_row_ctx_lens;
        state.block_tables = d_row_tables;
        state.max_blocks_per_seq = row_cap;
        if (ch.tree) {
            state.kv_slots = vb.d_kv_slots;
            state.attn_tree = vb.d_tree;
        }
        // Captured graphs bake the split-K grid from max_context_len at
        // capture time: bake the tier ceiling so later replays in the
        // same tier stay covered (per-row device lens bound the real
        // work; #948/#950 pow2-bucket class).
        if (ch.capture_on)
            state.max_context_len = ctx_tier;
    }
    // On H2D failure the state keeps the plain single-sequence chunk
    // fields and the FA2 prefill path serves the forward (correct, slow).
}

bool send_swa_row_tables(InferenceState& state, const SpecVerifyDriver::Chunk& ch,
                         const std::vector<int>& swa_table, int first_block, SpecVerifyBuffers& vb,
                         cudaStream_t stream, int row0) {
    // A tile read starts up to 4 blocks below the window; those entries must be this sequence's.
    const int begin = std::max(first_block - 8, 0);
    const int end = std::min((ch.ctx_len + ch.kv_bs - 1) / ch.kv_bs, static_cast<int>(swa_table.size()));
    if (vb.d_row_block_tables_swa.get() == nullptr || begin >= end)
        return false;
    if (!vb.row_tables_swa_cleared) {  // entries never sent read as holes
        const size_t bytes = static_cast<size_t>(vb.chunk_cap) * vb.table_cap * sizeof(int);
        if (!spec_cuda_ok("spec-ngram", cudaMemsetAsync(vb.d_row_block_tables_swa.get(), 0xFF, bytes, stream),
                          "window row tables clear"))
            return false;
        vb.row_tables_swa_cleared = true;
    }
    const ptrdiff_t at = static_cast<ptrdiff_t>(row0) * vb.table_cap;
    auto* const h = vb.h_row_tables_swa.as<int32_t>() + at;
    for (int i = 0; i < ch.chunk_pad; ++i)
        std::copy(swa_table.begin() + begin, swa_table.begin() + end,
                  h + (static_cast<size_t>(i) * vb.table_cap) + begin);
    const size_t pitch = static_cast<size_t>(vb.table_cap) * sizeof(int32_t);
    if (!spec_cuda_ok("spec-ngram",
                      cudaMemcpy2DAsync(vb.d_row_block_tables_swa.get() + at + begin, pitch, h + begin, pitch,
                                        static_cast<size_t>(end - begin) * sizeof(int32_t), ch.chunk_pad,
                                        cudaMemcpyHostToDevice, stream),
                      "window row tables H2D"))
        return false;
    state.block_tables_swa = vb.d_row_block_tables_swa.get();
    return true;
}

}  // namespace imp
