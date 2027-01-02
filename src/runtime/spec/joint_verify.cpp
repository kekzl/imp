// Joint verify of several requests' draft trees (joint_verify.h). Attention launches once per request (its
// block table, its tree: InferenceState::attn_tree_groups), everything else runs over all rows at once.

#include "runtime/spec/joint_verify.h"

#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/engine_internal.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/request.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec/spec_draft_tree.h"
#include "runtime/spec/spec_verifier.h"
#include "runtime/spec/spec_verify_state.h"
#include "runtime/spec_accept.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/stop_mask.h"

#include <algorithm>
#include <chrono>
#include <span>

namespace imp {

static_assert(kJointVerifyMaxRequests <= JointEcon::kMaxRequests);
static_assert(kJointVerifyMaxRequests <= static_cast<int>(kTreeStageHeads));

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

// One line per kLogSteps steps of one request count: what a joint step costs and yields.
void JointVerify::log_step_(int n, long long emitted, double draft_ms, double verify_ms, double wall_ms) {
    constexpr int kLogSteps = 64;
    Timing& t = timing_[static_cast<size_t>(n)];
    t.emitted += emitted;
    t.draft_ms += draft_ms;
    t.verify_ms += verify_ms;
    t.wall_ms += wall_ms;
    if (++t.steps < kLogSteps)
        return;
    IMP_LOG_INFO(
        "joint-verify: %d steps, %d requests x %d rows: %.2f tokens and %.2f ms per step (draft %.2f, "
        "verify %.2f)",
        t.steps, n, rows_, static_cast<double>(t.emitted) / t.steps, t.wall_ms / t.steps,
        t.draft_ms / t.steps, t.verify_ms / t.steps);
    t = {};
}

bool JointVerify::eligible_(const Batch& batch) const {
    const int n = static_cast<int>(batch.size());
    if (!spec_.dspark_on() || n < 2 || n > kJointVerifyMaxRequests || svc_.ssm_state ||
        svc_.rt.streaming_kv || svc_.model->profile().is_moe || spec_.mtp().enabled() || !tree_route_ok(svc_))
        return false;
    bool any_bound = false;
    for (const auto& r : batch) {
        if (!spec_.any_drafter_enabled(*r) || !draft_tree_request_ok(*r) ||
            gates_.gate_refusal(*r, /*ignore_think=*/stop_.think_closer_pending(*r),
                                /*ignore_given_up=*/true) != nullptr)
            return false;
        any_bound = any_bound || spec_.dspark_bound(r->id);
    }
    return any_bound;
}

bool JointVerify::wanted(const Batch& batch, bool quiet) {
    if (!eligible_(batch))
        return false;
    if (svc_.rc.runtime.deterministic)
        return true;  // never reads a clock
    if (!quiet)
        econ_.disturb();
    JointEcon::Step s{.n = static_cast<int>(batch.size()), .now_ms = spec_clock_ms()};
    for (const auto& r : batch) {
        s.batch += (static_cast<uint64_t>(r->id) + 1) * 0x9E3779B97F4A7C15ull;
        s.tokens += static_cast<long long>(r->output_tokens.size());
        s.ctx = std::max(s.ctx, r->context_len());
    }
    return econ_.joint_now(s);
}

bool JointVerify::step(Batch& batch, bool other_stream, const Finish& finish, cudaStream_t stream) {
    if (!wanted(batch, /*quiet=*/!other_stream))
        return false;
    const auto t0 = std::chrono::steady_clock::now();
    const int n = static_cast<int>(batch.size());
    rows_ = kDraftTreeRows / n;
    groups_.assign(batch.size(), Group{});
    if (!draft_(batch) || !grow_kv_(batch))
        return false;
    const double draft_ms = ms_since(t0);
    if (!stage_(batch, stream) || !forward_(batch, stream) || !argmax_(batch, stream)) {
        rollback_(batch, n);
        return false;
    }
    const double verify_ms = ms_since(t0) - draft_ms;
    long long drafted = 0, accepted = 0, emitted = 0;
    for (int g = 0; g < n; ++g) {
        auto& req = batch[g];
        Group& st = groups_[g];
        drafted += st.tree.size();
        if (accept_(req, g, stream))
            finish(req);
        spec_.dspark_post_verify(*req, st.acc.emitted, st.ch.p0, st.path, g * rows_);
        if (st.ngram_turn)  // a copy cut at the request's share of the rows and accepted whole has paid
            req->spec_ngram_turn.judge_copy(st.acc.matched == st.tree.size() ? kDraftTreeRows
                                                                             : st.acc.matched);
        req->spec_verifies++;
        req->spec_drafted += st.tree.size();
        req->spec_accepted += st.acc.matched;
        req->spec_emitted += st.acc.emitted;
        req->spec_consecutive_misses = 0;
        req->spec_win_verifies = 0;  // its own wall window measures verifies that ran alone
        accepted += st.acc.matched;
        emitted += st.acc.emitted;
    }
    if (other_stream)  // the accepted rows are read out of blocks the rollback frees
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    for (int g = 0; g < n; ++g)
        svc_.kv_manager->rollback(batch[g]->id, groups_[g].ch.p0 + 1 + groups_[g].acc.matched);
    if (!replayed_)
        econ_.disturb();  // an eager or capturing step
    const double wall_ms = ms_since(t0);
    spec_.record(/*from_mtp=*/false, drafted, accepted, emitted, wall_ms, sampled_);
    log_step_(n, emitted, draft_ms, verify_ms, wall_ms);
    return true;
}

bool JointVerify::draft_(const Batch& batch) {
    bool any = false;
    const int kv_bs = svc_.kv_cache->block_size();
    max_ctx_ = 0;
    // A request whose thinking limit forces its next token runs its own row only (accept_); one that copies
    // verifies the matcher's tokens (ngram_turn.h).
    std::vector<int> nodes(batch.size(), rows_ - 1);
    for (size_t g = 0; g < batch.size(); ++g) {
        Request& req = *batch[g];
        Group& st = groups_[g];
        if (stop_.think_closer_pending(req)) {
            nodes[g] = 0;
            continue;
        }
        const NgramDraft copy = gates_.matcher_draft(req);
        st.ngram_turn = req.spec_ngram_turn.serves(static_cast<int>(copy.tokens.size()));
        if (st.ngram_turn) {
            nodes[g] = 0;
            st.tree = chain_draft_tree(copy.tokens, rows_ - 1);
        }
    }
    std::vector<DraftTree> trees = spec_.dspark_trees(batch, nodes);
    for (size_t g = 0; g < batch.size(); ++g) {
        const Request& req = *batch[g];
        Group& st = groups_[g];
        if (nodes[g] > 0)
            st.tree = std::move(trees[g]);
        st.nd.tokens = st.tree.tokens;
        any = any || !st.tree.empty();
        auto& ch = st.ch;
        ch.t0 = req.output_tokens.back();
        ch.p0 = req.context_len() - 1;
        ch.K = st.tree.size();
        ch.kv_bs = kv_bs;
        ch.chunk_len = ch.K + 1;
        ch.chunk_pad = rows_;
        ch.ctx_len = ch.p0 + rows_;
        ch.blocks_target = (ch.ctx_len + kv_bs - 1) / kv_bs;
        ch.tree = true;
        max_ctx_ = std::max(max_ctx_, ch.ctx_len);
    }
    return any;
}

void JointVerify::rollback_(const Batch& batch, int upto) {
    for (int g = 0; g < upto; ++g)
        svc_.kv_manager->rollback(batch[g]->id, groups_[g].ch.p0);
}

bool JointVerify::grow_kv_(const Batch& batch) {
    for (size_t g = 0; g < batch.size(); ++g)
        if (!grow_chunk_kv(*svc_.kv_manager, batch[g]->id, groups_[g].ch, svc_.swa_sizing_active)) {
            rollback_(batch, static_cast<int>(g));
            return false;
        }
    return true;
}

bool JointVerify::stage_(const Batch& batch, cudaStream_t stream) {
    SpecVerifier& ver = spec_.verifier();
    const int n = static_cast<int>(batch.size()), total = n * rows_;
    size_t blocks = 0;
    for (const auto& r : batch)
        blocks = std::max(blocks, svc_.kv_manager->block_table(r->id).size());
    const int kv_bs = svc_.kv_cache->block_size();
    const int ctx_blocks = (ver.capture_ctx_cap(/*paged_attn=*/true) + kv_bs - 1) / kv_bs;
    if (!ver.ensure_buffers(std::max(kDraftTreeRows + 1, ver.capture_bucket_max()),
                            std::max(static_cast<int>(blocks), ctx_blocks) + 16))
        return false;
    SpecVerifyBuffers& vb = ver.bufs();
    // [tokens | positions | row ctx lens | 4 scalars | per request: p0, ancestor mask per row | KV slots]
    const int cap = vb.chunk_cap;
    auto* const h = vb.h_stage.as<int32_t>();
    int32_t* const h_tree = h + spec_stage_ints(cap, /*tree=*/false);
    int32_t* const h_slots = h_tree + (static_cast<ptrdiff_t>(n) * (rows_ + 1));
    for (int g = 0; g < n; ++g) {
        const auto& ch = groups_[g].ch;
        const DraftTree& tree = groups_[g].tree;
        int32_t* const gt = h_tree + (static_cast<ptrdiff_t>(g) * (rows_ + 1));
        gt[0] = ch.p0;
        for (int r = 0; r < rows_; ++r) {
            const int row = (g * rows_) + r;
            const bool node = r > 0 && r <= ch.K;
            h[row] = node ? tree.tokens[r - 1] : ch.t0;
            h[cap + row] = ch.p0 + (node ? tree.depth[r - 1] : r);
            h[(2 * cap) + row] = r <= ch.K ? ch.p0 + r + 1 : 1;
            gt[1 + r] = static_cast<int32_t>(node ? tree.mask[r - 1] : 1u << r);
            h_slots[row] = ch.p0 + r;
        }
    }
    int32_t* const h_scalars = h + (static_cast<ptrdiff_t>(3) * cap);
    h_scalars[0] = max_ctx_;
    h_scalars[1] = groups_[0].ch.p0;
    h_scalars[2] = total;
    h_scalars[3] = 1;
    return spec_cuda_ok("joint-verify",
                        cudaMemcpyAsync(vb.d_stage.get(), h,
                                        spec_stage_ints(cap, /*tree=*/true) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream),
                        "stage H2D") &&
           send_tables_(batch, stream);
}

bool JointVerify::send_tables_(const Batch& batch, cudaStream_t stream) {
    SpecVerifyBuffers& vb = spec_.verifier().bufs();
    const size_t cap = static_cast<size_t>(vb.table_cap), pitch = cap * sizeof(int32_t);
    state_ = InferenceState{};
    vb.row_tables_rows = 0;  // the single-request verify sends its own again
    if (vb.joint_rows != rows_)
        vb.joint_tables.clear();
    vb.joint_rows = rows_;
    vb.joint_tables.resize(kJointVerifyMaxRequests);
    for (size_t g = 0; g < batch.size(); ++g) {
        const std::vector<int>& bt = svc_.kv_manager->block_table(batch[g]->id);
        std::vector<int>& sent = vb.joint_tables[g];
        const size_t row0 = g * static_cast<size_t>(rows_);
        if (sent != bt) {
            sent.clear();
            int32_t* const h = vb.h_row_tables_pinned.as<int32_t>() + (row0 * cap);
            for (int r = 0; r < rows_; ++r)
                std::copy(bt.begin(), bt.end(), h + (static_cast<size_t>(r) * cap));
            if (!spec_cuda_ok("joint-verify",
                              cudaMemcpy2DAsync(vb.d_row_block_tables.get() + (row0 * cap), pitch, h, pitch,
                                                bt.size() * sizeof(int32_t), rows_, cudaMemcpyHostToDevice,
                                                stream),
                              "row block tables H2D"))
                return false;
            sent = bt;
        }
        if (!svc_.swa_sizing_active)
            continue;
        const auto& swa = svc_.kv_manager->swa();
        const auto& ch = groups_[g].ch;
        groups_[g].swa_table = !swa.table(batch[g]->id).empty();
        if (!groups_[g].swa_table ||
            !send_swa_row_tables(state_, ch, swa.table(batch[g]->id), swa.first_live_block(ch.p0), vb, stream,
                                 static_cast<int>(row0)))
            return false;
    }
    return true;
}

bool JointVerify::forward_(const Batch& batch, cudaStream_t stream) {
    SpecVerifier& ver = spec_.verifier();
    SpecVerifyBuffers& vb = ver.bufs();
    GraphExecutor& ex = *svc_.executor;
    const int n = static_cast<int>(batch.size()), total = n * rows_;
    lora_bind_groups(ex, std::span(batch.data(), batch.size()), rows_, stream);
    // The single-request verify's workspace: its graphs and these bake one layout.
    if (!ex.workspace().arena().try_resize_workspace(std::max(total, ver.capture_bucket_max()), stream))
        return false;
    const bool capture_on = ver.capture_ready(max_ctx_, total, /*paged_attn=*/true);
    SpecVerifyDriver::Chunk ch = groups_[0].ch;
    ch.capture_on = capture_on;
    ch.chunk_pad = total;
    ch.ctx_len = max_ctx_;
    const int tier = capture_on ? ver.capture_ctx_tier(max_ctx_, /*paged_attn=*/true) : 0;
    int* const d_swa = state_.block_tables_swa != nullptr ? vb.d_row_block_tables_swa.get() : nullptr;
    fill_verify_state(state_, ch, svc_.kv_cache,
                      {.tokens = vb.d_tokens,
                       .positions = vb.d_positions,
                       .block_table = vb.d_row_block_tables.get(),
                       .block_table_swa = d_swa,
                       .context_len = vb.d_row_ctx_lens,
                       .past_len = vb.d_past_len,
                       .chunk_len = vb.d_chunk_len},
                      /*skip_lm_head=*/true, tier);
    state_.chunk_decode_attn = true;
    state_.n_sequences = total;
    state_.max_blocks_per_seq = vb.table_cap;
    state_.attn_tree = vb.d_tree;
    state_.attn_tree_groups = n;
    state_.kv_slots = vb.d_tree + (static_cast<ptrdiff_t>(n) * (rows_ + 1));
    state_.max_context_len = capture_on ? tier : max_ctx_;
    Tensor logits_out;
    replayed_ = capture_on && ver.captured_forward(state_, logits_out, stream);
    if (!replayed_) {
        if (ver.capture_doomed()) {
            state_.ctx_capacity = 0;
            state_.d_past_len = nullptr;
            state_.max_context_len = max_ctx_;
        }
        ex.forward_logits(state_, logits_out, stream);
    }
    return true;
}

bool JointVerify::argmax_(const Batch& batch, cudaStream_t stream) {
    SpecVerifyBuffers& vb = spec_.verifier().bufs();
    auto& sampler = svc_.executor->sampler();
    const int n = static_cast<int>(batch.size()), total = n * rows_;
    std::vector<uint8_t> row_alt(static_cast<size_t>(total), 0);
    std::vector<VerifySampling> draws;
    bool any_alt = false;
    for (int g = 0; g < n; ++g) {
        const Request& req = *batch[g];
        const ptrdiff_t row0 = static_cast<ptrdiff_t>(g) * rows_;
        if (stop_mask_active(req, stop_.vocab().think_end_id)) {
            std::fill_n(row_alt.begin() + row0, rows_, 1);
            any_alt = true;
        }
        if (engine_internal::greedy_request(req))
            continue;
        if (draws.empty())
            draws.assign(static_cast<size_t>(total), VerifySampling{.top_k = 0});
        const auto rows = engine_internal::tree_row_draws(
            engine_internal::verify_sampling_for(req, svc_.model->config().vocab_size), groups_[g].tree);
        std::ranges::copy(rows, draws.begin() + row0);
    }
    sampled_ = !draws.empty();
    const int32_t* const d_ban = stop_.banned_tokens_device(stream);
    const int32_t* const d_alt = any_alt ? stop_.vocab().stop_mask.device(svc_.vram, stream) : nullptr;
    sampler.set_verify_sampling_rows(draws.data(), static_cast<int>(draws.size()));
    sampler.greedy_argmax_all({.n_rows = total,
                               .d_out = vb.d_argmax.get(),
                               .stream = stream,
                               .d_banned = d_ban,
                               .n_banned = d_ban ? static_cast<int>(stop_.vocab().banned_ids.size()) : 0,
                               .d_banned_alt = d_alt,
                               .n_banned_alt = d_alt ? stop_.vocab().stop_mask.n() : 0,
                               .h_row_alt = d_alt ? row_alt.data() : nullptr});
    sampler.set_verify_sampling(nullptr);
    return spec_cuda_ok("joint-verify",
                        cudaMemcpyAsync(vb.h_argmax.as<int32_t>(), vb.d_argmax.get(),
                                        static_cast<size_t>(total) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                        stream),
                        "argmax D2H") &&
           spec_cuda_ok("joint-verify", cudaStreamSynchronize(stream), "verify sync");
}

// True = hard stop, the caller finishes the request.
bool JointVerify::accept_(std::shared_ptr<Request>& req, int g, cudaStream_t stream) {
    Group& st = groups_[g];
    int32_t* const am = spec_.verifier().bufs().h_argmax.as<int32_t>() + (static_cast<ptrdiff_t>(g) * rows_);
    if (const int32_t forced = stop_.take_forced_closer(*req); forced >= 0)
        am[0] = forced;
    linearize_tree(st, am);
    const int32_t think_end = stop_.vocab().think_end_id;
    const bool mask = stop_mask_active(*req, think_end);
    bool hard_stop = false;
    const auto emit = [&](int, int32_t tok) {
        req->output_tokens.push_back(tok);
        stop_.track_think_state(*req, tok);
        hard_stop = stop_.should_stop(*req, tok) ||
                    static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
        return hard_stop;
    };
    st.acc = spec_accept_rows(am, st.nd.tokens.data(), st.ch.K, st.ch.chunk_len, req->think_budget > 0.0f,
                              req->in_think_block, stop_.think_tokens_left(*req), emit,
                              [&](int) { return stop_mask_unchanged(*req, think_end, mask); });
    commit_tree_path(*svc_.kv_cache, svc_.kv_manager->block_table(req->id),
                     st.swa_table ? &svc_.kv_manager->swa().table(req->id) : nullptr, st, stream);
    return hard_stop;
}

}  // namespace imp
