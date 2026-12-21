// The MTP draft workspace (B-172 step 4b, moved out of engine_spec_mtp.cpp): its shape from the head
// tensors, the plan row init_kv_cache prices, the allocation enable_mtp takes, and the free in ~Engine.

#include "runtime/spec/spec_decoder.h"

#include "compute/mtp_forward.h"
#include "compute/rope.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/backend.h"
#include "model/model.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"

#include <cuda_fp16.h>
#include <algorithm>

namespace imp {

// MLP dims come from the HEAD tensors, not the main-model config: the dense 27B checkpoint pairs a
// MoE-free MTP head with a plain SwiGLU MLP (mapped onto shared_expert fields); the 35B head's expert
// d_ff differs from the main model's. false = qwen4_exp head without device FP8 experts or hc width.
static bool mtp_head_mlp_dims(const MtpHead& head, int n_experts_active, MtpWorkspaceShape& s) {
    // Two expert layouts. Qwen packs gate+up into one 3-D stack, so its per-expert
    // d_ff is half the packed row count; Nemotron keeps per-expert 2-D weights and
    // has no gate half, so d_ff is the up_proj row count as-is.
    const bool head_moe_packed = head.router.data != nullptr && head.experts_gate_up_packed.data != nullptr;
    const bool head_moe_per_expert = head.router.data != nullptr && !head.experts_up.empty() &&
                                     head.experts_up[0].data != nullptr;
    // Qwen4Exp: FP8 gate/up/down behind device pointer tables (per-expert FP8 or packed BF16 requantized).
    const bool head_moe_fp8 = head.router.data != nullptr && head.fp8_gate_up_tab != nullptr &&
                              head.fp8_expert_d_ff > 0;
    const bool head_moe = head_moe_packed || head_moe_per_expert || head_moe_fp8;
    s.n_experts = head_moe ? static_cast<int>(head.router.shape[0]) : 0;
    s.top_k = head_moe ? n_experts_active : 0;
    s.expert_d_ff = head_moe_fp8          ? head.fp8_expert_d_ff
                    : head_moe_packed     ? static_cast<int>(head.experts_gate_up_packed.shape[1]) / 2
                    : head_moe_per_expert ? static_cast<int>(head.experts_up[0].shape[0])
                                          : 0;
    if (head.layout == MtpLayout::Qwen4Exp && (!head_moe_fp8 || head.hc_count <= 0))
        return false;
    s.hc_count = head.hc_count;
    s.hc_lowrank = head.hc_count > 0 ? static_cast<int>(head.attn_hc.mix_down.shape[0]) : 0;
    // The shared expert is sized off gate_proj on the Qwen layout; the Nemotron
    // one is non-gated, so up_proj is the only tensor that carries the width.
    s.shared_d_ff = head.shared_expert_gate_proj.data != nullptr
                        ? static_cast<int>(head.shared_expert_gate_proj.shape[0])
                    : head.shared_expert_up_proj.data != nullptr
                        ? static_cast<int>(head.shared_expert_up_proj.shape[0])
                        : 0;
    return true;
}

// MTP attention dims derive from the head's q_proj/v_proj shapes (the MTP
// attention config differs from the main model: Qwen3.6 doubles Q per head
// for attn_output_gate). q_proj shape [2*num_heads*head_dim, hidden_dim];
// v_proj shape [num_kv_heads*head_dim, hidden_dim]; head_dim comes from the main model, head counts are
// back-computed.
static void mtp_head_attn_dims(const MtpHead& head, const ModelConfig& cfg, MtpWorkspaceShape& s) {
    if (head.q_proj.data == nullptr || head.v_proj.data == nullptr || cfg.head_dim <= 0)
        return;
    s.head_dim = cfg.head_dim;
    // Qwen3.6 doubles Q per head for attn_output_gate; Nemotron does not.
    // Assuming the doubling unconditionally can halve the wrong model's
    // head count, which still runs and drafts from the wrong half of Q
    // (nothing ever accepted). Decide from the tensor: match the main model's head count first, fall back to
    // the gated reading only if that fails.
    const int plain = static_cast<int>(head.q_proj.shape[0]) / s.head_dim;
    const bool gated = (plain != cfg.n_heads) && (plain % 2 == 0) && (plain / 2 == cfg.n_heads);
    s.num_heads = gated ? plain / 2 : plain;
    s.num_kv_heads = static_cast<int>(head.v_proj.shape[0]) / s.head_dim;
}

// Every input the head's workspace is sized from; enable_mtp allocates it and the capacity
// plan prices it (workspace_plan_bytes), so the two cannot drift. false = see mtp_head_mlp_dims.
bool MtpDrafter::workspace_shape(MtpWorkspaceShape& s) const {
    s = MtpWorkspaceShape{};
    s.hidden_dim = svc_.model->config_.d_model;
    s.vocab_size = svc_.model->config_.vocab_size;
    const auto& head = *svc_.model->mtp_;
    if (!mtp_head_mlp_dims(head, svc_.model->config_.n_experts_active, s))
        return false;
    mtp_head_attn_dims(head, svc_.model->config_, s);

    // Head KV ring rows per slot (speculative.mtp_kv_window, at least 2 feed passes), at most the model
    // context.
    const int window = std::max(svc_.rc.speculative->mtp_kv_window, 2 * imp::kMtpFeedRows);
    s.max_seq_len = svc_.model->config_.max_seq_len > 0 ? std::min(svc_.model->config_.max_seq_len, window)
                                                        : window;

    // Batched verify: one KV slot per batch slot, else the single one. With
    // many slots the per-slot ring comes from a 1 GiB budget (floor 2048 rows).
    s.n_kv_slots = mtp_draft_kv_slots(svc_.rc);
    if (s.n_kv_slots > 1 && s.num_kv_heads > 0 && s.head_dim > 0) {
        const size_t row_bytes = 2ull * s.num_kv_heads * s.head_dim * sizeof(__half);
        const size_t budget = 1ull << 30;
        const int fit = static_cast<int>(budget / (row_bytes * static_cast<size_t>(s.n_kv_slots)));
        s.max_seq_len = std::min(std::max(fit, 2048), s.max_seq_len);
    }
    // the MTP carry scratch (2.5 MiB per slot on Qwen3.8).
    s.carry_rows = kMtpCarryRows;
    // Post-norm feed scratch: sized to the executor's token cap, the
    // widest feed a prefill chunk can hand mtp_feed_pairs.
    if (head.hc_count == 0)
        s.prenorm_rows = std::max(1, svc_.executor ? svc_.executor->max_tokens() : s.max_seq_len);
    // NVFP4 body copy for the bound verify lane only (Qwen3.8-27B 1 chat 226.88 -> 234.03 tok/s; the
    // mtp_k=2 chain measured neutral with a quantized body).
    if (mtp_bound_verify_rows(svc_.rc, svc_.model.get(), svc_.rt.max_batch_size) > 0) {
        s.body_nvfp4_bytes = imp::mtp_body_nvfp4_bytes(head);
        s.body_nvfp4_ws_bytes = imp::mtp_body_nvfp4_ws_bytes(head);
    }
    return true;
}

size_t MtpDrafter::workspace_plan_bytes() const {
    // The resolved depth (server and imp-cli auto re-publish it before Engine::init) and an uploaded
    // head: init() then takes the workspace itself (take_planned_workspace).
    if (svc_.rc.speculative->mtp_k <= 0 || !svc_.model || !svc_.model->mtp_ || !svc_.model->mtp_->loaded)
        return 0;
    MtpWorkspaceShape s;
    return workspace_shape(s) ? mtp_workspace_bytes(s) : 0;
}

void MtpDrafter::take_planned_workspace(const std::function<void()>& prewarm_state_scratch) {
    if (mtp_workspace_planned_bytes_ == 0 || mtp_ws_storage_ != nullptr)
        return;
    if (!enable(svc_.rc.speculative->mtp_k, prewarm_state_scratch))
        IMP_LOG_WARN("MTP workspace: the plan reserved %.1f MiB but enable failed; the server retries once",
                     static_cast<double>(mtp_workspace_planned_bytes_) / (1024.0 * 1024.0));
}

// The MTP attention's RoPE (partial rope, mrope sections, YaRN), split out of MtpDrafter::enable.
static void mtp_configure_rope(MtpDraftWorkspace& ws, const ModelConfig& c, int mtp_head_dim) {
    // Configure RoPE for the MTP attention (Phase 2.2.Attn+RoPE).
    // Qwen3.5/3.6 uses partial rope (factor 0.25 -> rope_dim=64 of head_dim=256),
    // theta from config (10M for long-context), NeoX-style.
    ws.rope_theta = c.q4.mtp_rope_theta > 0.0f ? c.q4.mtp_rope_theta
                                               : c.rope_theta;  // Qwen4Exp mtp.rope_theta
    ws.rope_neox = c.rope_neox;
    ws.rms_norm_eps = c.rms_norm_eps;
    ws.rope_dim = (c.rope_dim > 0) ? c.rope_dim : mtp_head_dim;
    // mrope section split: read from config when the checkpoint carries one
    // (Qwen3-VL: [24,20,20]), else the Qwen3.6 constant below. For text-only
    // generation all 3 positions are equal (split matters only for multimodal tokens).
    if (c.has_mrope() && c.mrope_section[0] + c.mrope_section[1] + c.mrope_section[2] == ws.rope_dim / 2) {
        ws.mrope_sec0 = c.mrope_section[0];
        ws.mrope_sec1 = c.mrope_section[1];
        ws.mrope_sec2 = c.mrope_section[2];
    } else if (ws.rope_dim == 64) {
        ws.mrope_sec0 = 11;
        ws.mrope_sec1 = 11;
        ws.mrope_sec2 = 10;
    } else {
        // Fall back to even-split: all of rope_dim/2 in section 0.
        ws.mrope_sec0 = ws.rope_dim / 2;
        ws.mrope_sec1 = 0;
        ws.mrope_sec2 = 0;
    }
    // RoPE scaling mirrors the main forward so the drafter rotates Q/K the
    // same way as the verifier at extended positions (#897); without it a
    // rope-scaled model's draft head diverges and acceptance degrades with position.
    ws.rope_freq_scale = c.rope_freq_scale;
    ws.yarn_ext_factor = c.yarn_ext_factor;
    ws.yarn_attn_factor = c.yarn_attn_factor;
    if (c.yarn_ext_factor > 0.0f) {
        int hd = c.head_dim > 0 ? c.head_dim : (c.d_model / c.n_heads);
        int n_dims = (c.rope_dim > 0) ? c.rope_dim : hd;
        int n_ctx_orig = c.rope_n_ctx_orig > 0 ? c.rope_n_ctx_orig : c.max_seq_len;
        float corr[2] = {0.0f, 0.0f};
        imp::rope_yarn_corr_dims(n_dims, n_ctx_orig, c.rope_theta, c.yarn_beta_fast, c.yarn_beta_slow, corr);
        ws.yarn_corr_dim_0 = corr[0];
        ws.yarn_corr_dim_1 = corr[1];
        IMP_LOG_INFO("MTP YaRN: ext=%.2f attn=%.3f freq_scale=%.4f corr_dims=[%.1f, %.1f]",
                     ws.yarn_ext_factor, ws.yarn_attn_factor, ws.rope_freq_scale, ws.yarn_corr_dim_0,
                     ws.yarn_corr_dim_1);
    }
    // LongRoPE (Phi-family) isn't plumbed into the single-token MTP kernel: no
    // MTP model ships it today (Qwen uses YaRN/linear). Warn rather than silently
    // diverge if that ever changes.
    if (!c.rope_short_factor.empty() || !c.rope_long_factor.empty()) {
        IMP_LOG_WARN(
            "MTP spec-decode: model uses LongRoPE scaling, which the draft head does not apply "
            "— draft rope will diverge from the verifier; expect degraded acceptance");
    }
}

// ── MTP spec-decode API (Phase 3 scaffolding) ─────────────────────────
bool MtpDrafter::enable(int k, const std::function<void()>& prewarm_state_scratch) {
    if (k <= 0) {
        IMP_LOG_ERROR("enable_mtp_spec_decode: k must be > 0 (got %d)", k);
        return false;
    }
    if (!svc_.model) {
        IMP_LOG_ERROR("enable_mtp_spec_decode: no model loaded");
        return false;
    }
    if (!svc_.model->mtp_ || !svc_.model->mtp_->loaded) {
        IMP_LOG_ERROR("enable_mtp_spec_decode: model has no MTP head loaded");
        return false;
    }
    if (mtp_ws_storage_ != nullptr) {
        // init() took the planned workspace at this depth already; the server's call lands here.
        if (k != mtp_k_)
            IMP_LOG_WARN("enable_mtp_spec_decode: already enabled, k=%d -> %d", mtp_k_, k);
        mtp_k_ = k;
        return true;
    }
    MtpWorkspaceShape shape;
    if (!workspace_shape(shape)) {
        IMP_LOG_ERROR("enable_mtp_spec_decode: qwen4_exp head without device FP8 experts or hc width");
        return false;
    }
    const int hidden_dim = shape.hidden_dim;
    const int vocab_size = shape.vocab_size;
    const int n_experts = shape.n_experts;
    const int top_k = shape.top_k;
    const int expert_d_ff = shape.expert_d_ff;
    const int shared_d_ff = shape.shared_d_ff;
    const int mtp_num_heads = shape.num_heads;
    const int mtp_num_kv_heads = shape.num_kv_heads;
    const int mtp_head_dim = shape.head_dim;
    const int mtp_kv_max = shape.max_seq_len;
    auto ws = std::make_unique<imp::MtpDraftWorkspace>();
    // Taken inside Engine::init when the plan reserved it (take_planned_workspace); an API caller
    // enabling later lands after set_alloc_phase(Serving): init traffic on the wrong side of the
    // boundary, labelled (not exempted) via AllocPhaseScope so `make check-alloc-interpose` sees it.
    AllocPhaseScope mtp_alloc_phase(AllocPhase::Planning, "mtp workspace");
    ws->kv_growable = growable_backend(svc_.rc.vram.lazy_commit);  // head KV per slot at first use
    if (!imp::mtp_workspace_allocate({.ws = ws.get(),
                                      .hidden_dim = hidden_dim,
                                      .vocab_size = vocab_size,
                                      .n_experts = n_experts,
                                      .top_k = top_k,
                                      .expert_d_ff = expert_d_ff,
                                      .shared_d_ff = shared_d_ff,
                                      .num_heads = mtp_num_heads,
                                      .num_kv_heads = mtp_num_kv_heads,
                                      .head_dim = mtp_head_dim,
                                      .max_seq_len = mtp_kv_max,
                                      .n_kv_slots = shape.n_kv_slots,
                                      .hc_count = shape.hc_count,
                                      .hc_lowrank = shape.hc_lowrank})) {
        IMP_LOG_ERROR("enable_mtp_spec_decode: workspace alloc failed");
        return false;
    }
    // the MTP carry scratch; refused = one binding, as without it.
    (void)imp::mtp_carry_allocate(*ws, shape.carry_rows);
    alloc_alt_probe();
    chain_rb_.h = PinnedBuffer::acquire(cuda_host_pinned_allocator(), kMtpMaxChainK * sizeof(int32_t));
    if (!chain_rb_.h || !chain_rb_.done.create())
        IMP_LOG_WARN("mtp: no draft readback buffer, every verify step waits for its drafts");
    // Same labelled init scope: the hybrid verify scratch, unless init's prewarm already took it.
    prewarm_state_scratch();
    if (shape.body_nvfp4_bytes > 0) {
        const size_t before = ws->device_bytes;
        if (imp::mtp_body_nvfp4_allocate(*svc_.model->mtp_, *ws, svc_.decode_stream))
            IMP_LOG_INFO("mtp: NVFP4 copy of the dense MTP body, %.1f MiB",
                         static_cast<double>(ws->device_bytes - before) / 1048576.0);
        else
            IMP_LOG_WARN("mtp: no NVFP4 body copy (not a plain FP16 head or no VRAM)");
    }
    if (shape.prenorm_rows > 0 && !imp::mtp_prenorm_allocate(*ws, shape.prenorm_rows))
        IMP_LOG_WARN(
            "enable_mtp_spec_decode: post-norm feed scratch (%d rows, %.1f MiB) failed; "
            "feeds will refuse and drafting unbinds",
            shape.prenorm_rows,
            static_cast<double>(shape.prenorm_rows) * hidden_dim * sizeof(__half) / 1048576.0);
    {
        // Reconciliation: what the allocator took vs the plan's mirror of it.
        const size_t want = mtp_workspace_bytes(shape);
        const double mib = 1024.0 * 1024.0;
        if (ws->device_bytes != want)
            IMP_LOG_WARN(
                "MTP workspace: allocated %.2f MiB, mtp_workspace_bytes prices %.2f MiB (plan row %.2f MiB)",
                ws->device_bytes / mib, want / mib, mtp_workspace_planned_bytes_ / mib);
        else
            IMP_LOG_INFO("MTP workspace: %.2f MiB allocated = %s", ws->device_bytes / mib,
                         mtp_workspace_planned_bytes_ == want ? "the plan row"
                                                              : "mtp_workspace_bytes (not planned)");
    }
    mtp_configure_rope(*ws, svc_.model->config_, mtp_head_dim);

    // weight_offset matches the main model's rmsnorm calls (norm_weight_offset
    // from ModelConfig): 0.0 for Qwen3.5/3.6 (the +1 gamma=1+W is already baked
    // in at upload, see upload_mtp_weights in weight_upload_mtp.cpp), 1.0 for Gemma-3. Don't double-apply.
    ws->arch_norm_offset = svc_.model->config_.norm_weight_offset;

    mtp_ws_storage_.reset(ws.release());
    const imp::MtpDraftWorkspace& live = *mtp_ws_storage_;  // ws is null after release()
    mtp_k_ = k;
    mtp_pool_.bind_cap = mtp_bind_cap(svc_.rc, live.carry_rows_cap > 0);
    mtp_pool_.binds.clear();
    mtp_pool_.free_slots.clear();
    mtp_pool_.slot_history.clear();
    mtp_pool_.initialized = false;
    IMP_LOG_INFO(
        "MTP spec-decode enabled (k=%d, hidden=%d, vocab=%d, experts=%d/top%d, d_ff_e=%d, "
        "d_ff_shared=%d, num_heads=%d/%d, head_dim=%d, kv_cap=%d x %d slot(s) = %.1f MiB K+V, "
        "rope=%g/%d/%s, mrope=[%d,%d,%d])",
        k, hidden_dim, vocab_size, n_experts, top_k, expert_d_ff, shared_d_ff, mtp_num_heads,
        mtp_num_kv_heads, mtp_head_dim, mtp_kv_max, live.n_kv_slots,
        2.0 * static_cast<double>(live.kv_slot_elems) * live.n_kv_slots * sizeof(__half) / (1024.0 * 1024.0),
        live.rope_theta, live.rope_dim, live.rope_neox ? "neox" : "interleaved", live.mrope_sec0,
        live.mrope_sec1, live.mrope_sec2);
    return true;
}

void MtpDraftWorkspaceDeleter::operator()(MtpDraftWorkspace* ws) const noexcept { delete ws; }

size_t MtpDrafter::plan_workspace() {
    mtp_workspace_planned_bytes_ = workspace_plan_bytes();
    return mtp_workspace_planned_bytes_;
}

void MtpDrafter::alloc_alt_probe() {
    if (!svc_.rc.diagnostics->mtp_alt_probe || d_alt_top2_)
        return;
    d_alt_top2_ = VramOwned<int32_t>(svc_.vram, 2 * static_cast<size_t>(kAltTop2Rows), "mtp_alt_probe");
    // Unwritten rows read as -1 (no rank-2 record), never as a token.
    if (d_alt_top2_ &&
        cudaMemsetAsync(d_alt_top2_.get(), 0xff, d_alt_top2_.bytes(), svc_.decode_stream) == cudaSuccess)
        IMP_LOG_INFO("diagnostics.mtp_alt_probe: rank-2 drafts recorded, [mtp-alt-probe] every %d verifies",
                     kMtpAltProbeLogEvery);
    else
        d_alt_top2_.reset();
}

void MtpDrafter::free_workspace() {
    land_chain();  // its copy targets chain_rb_.h
    d_alt_top2_.reset();
    if (mtp_ws_storage_) {
        imp::mtp_workspace_free(*mtp_ws_storage_);
        mtp_ws_storage_.reset();
        mtp_k_ = 0;
    }
}

}  // namespace imp
