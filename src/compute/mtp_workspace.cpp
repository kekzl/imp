// MtpDraftWorkspace: device buffers (alloc / free), KV slot selection and the optional NVFP4 body copy.
#include "compute/mtp_forward.h"
#include "compute/mtp_forward_internal.h"
#include "compute/mtp_draft_rows.h"
#include "compute/gemm.h"
#include "core/logging.h"
#include "memory/device_alloc_all.h"
#include "memory/device_owned.h"
#include "memory/mem_account.h"
#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_quant.h"  // quantize_fp16_to_nvfp4_into
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <iterator>

namespace imp {

void mtp_select_slot(MtpDraftWorkspace& ws, int slot) {
    if (slot < 0 || slot >= ws.n_kv_slots || slot == ws.cur_slot || ws.d_k_cache_base == nullptr ||
        !mtp_commit_slot(ws, slot))
        return;
    ws.slot_pos[static_cast<size_t>(ws.cur_slot)] = ws.mtp_pos;
    ws.cur_slot = slot;
    ws.mtp_pos = ws.slot_pos[static_cast<size_t>(slot)];
    ws.d_k_cache = static_cast<__half*>(ws.d_k_cache_base) + (static_cast<size_t>(slot) * ws.kv_slot_elems);
    ws.d_v_cache = static_cast<__half*>(ws.d_v_cache_base) + (static_cast<size_t>(slot) * ws.kv_slot_elems);
}

bool mtp_kv_hi_reset(MtpDraftWorkspace& ws, int slot, cudaStream_t stream) {
    if (ws.d_slot_hi == nullptr)
        return true;
    const bool all = slot < 0 || slot >= ws.n_kv_slots;
    for (int s = 0; s < ws.n_kv_slots; ++s)
        if (all || s == slot)
            ws.slot_hi_bound[static_cast<size_t>(s)] = 0;
    return cudaMemsetAsync(all ? ws.d_slot_hi : ws.d_slot_hi + slot, 0,
                           (all ? static_cast<size_t>(ws.n_kv_slots) : 1) * sizeof(int),
                           stream) == cudaSuccess;
}

bool mtp_kv_hi_floor(MtpDraftWorkspace& ws, int slot, int floor, cudaStream_t stream) {
    if (ws.d_slot_hi == nullptr || slot < 0 || slot >= ws.n_kv_slots)
        return false;
    const int hi = mtp_ring_floor_hi(floor, ws.max_seq_len);
    ws.slot_hi_bound[static_cast<size_t>(slot)] = hi;
    return cudaMemcpyAsync(ws.d_slot_hi + slot, &hi, sizeof(int), cudaMemcpyHostToDevice, stream) ==
           cudaSuccess;
}
// ws.d_scan_part lives kMtpScanPartOffset bytes into the d_mtp_position allocation.
static float* mtp_scan_part_of(int* pos) {
    return pos != nullptr ? reinterpret_cast<float*>(reinterpret_cast<char*>(pos) + kMtpScanPartOffset)
                          : nullptr;
}
static_assert(sizeof(block_q8_1) == kMtpQ8_1BlockBytes, "mtp_workspace_bytes prices d_q8_1 at this stride");

// Every device buffer of the head goes through here: ws.device_bytes is checked against the plan's
// mtp_workspace_bytes, and the VRAM audit shows the pool as mtp_workspace.
bool mtp_dev_alloc(MtpDraftWorkspace& ws, void** p, size_t bytes) {
    DeviceAllocReq req{p, bytes};
    if (device_alloc_all_n(&req, 1, /*async=*/false, nullptr) != cudaSuccess)
        return false;
    DeviceOwned<void> own;
    own.adopt(*p, bytes, nullptr);  // owned before the push_back can throw
    ws.owned.push_back(std::move(own));
    const size_t footprint = mtp_alloc_footprint(bytes);
    ws.device_bytes += footprint;
    MemAccount::instance().note("mtp_workspace", static_cast<std::ptrdiff_t>(footprint));
    MemAccount::instance().note_range("mtp_workspace", *p, bytes);
    return true;
}

bool mtp_carry_allocate(MtpDraftWorkspace& ws, int rows) {
    if (rows <= 0 || rows > ws.feed_rows_cap || ws.hc_count > 0 || ws.d_carry != nullptr)
        return false;
    const size_t bytes = static_cast<size_t>(std::max(1, ws.n_kv_slots)) * rows * ws.hidden_dim *
                         sizeof(__half);
    if (!mtp_dev_alloc(ws, &ws.d_carry, bytes)) {
        ws.d_carry = nullptr;
        return false;
    }
    ws.carry_rows_cap = rows;
    return true;
}

bool mtp_prenorm_allocate(MtpDraftWorkspace& ws, int rows) {
    if (rows <= 0 || ws.hc_count > 0 || ws.d_prenorm_rows != nullptr)
        return false;
    if (!mtp_dev_alloc(ws, &ws.d_prenorm_rows, static_cast<size_t>(rows) * ws.hidden_dim * sizeof(__half))) {
        ws.d_prenorm_rows = nullptr;
        return false;
    }
    ws.prenorm_rows_cap = rows;
    return true;
}

static void mtp_body_weights(const MtpHead& mtp, const Tensor* (&w)[8]) {
    const Tensor* all[8] = {&mtp.fc,
                            &mtp.q_proj,
                            &mtp.k_proj,
                            &mtp.v_proj,
                            &mtp.o_proj,
                            &mtp.shared_expert_gate_proj,
                            &mtp.shared_expert_up_proj,
                            &mtp.shared_expert_down_proj};
    std::copy(std::begin(all), std::end(all), std::begin(w));
}

constexpr size_t kNvBodyAlign = 256;
constexpr int kNvBodySmallmK = 128;  // gemm_nvfp4_smallm K tile

size_t mtp_body_nvfp4_bytes(const MtpHead& mtp) {
    const Tensor* w[8];
    mtp_body_weights(mtp, w);
    if (mtp.hc_count > 0 || mtp.router.ndim > 0)
        return 0;
    size_t bytes = kNvBodyAlign;  // the absmax scratch float
    for (const Tensor* t : w) {
        if (t->ndim != 2 || t->shape[0] <= 0 || t->shape[1] <= 0 || t->shape[1] % kNvBodySmallmK != 0)
            return 0;
        const size_t n = static_cast<size_t>(t->shape[0]);
        const size_t k = static_cast<size_t>(t->shape[1]);
        bytes += (n * (k / 2) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
        bytes += (n * (k / 16) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
    }
    return bytes;
}

size_t mtp_body_nvfp4_ws_bytes(const MtpHead& mtp) {
    if (mtp_body_nvfp4_bytes(mtp) == 0)
        return 0;
    const Tensor* w[8];
    mtp_body_weights(mtp, w);
    int64_t n_max = 0;
    for (const Tensor* t : w)
        n_max = std::max(n_max, t->shape[0]);
    return gemm_nvfp4_smallm_workspace_bytes(static_cast<int>(n_max));
}

bool mtp_body_nvfp4_allocate(const MtpHead& mtp, MtpDraftWorkspace& ws, cudaStream_t stream) {
    const Tensor* w[8];
    mtp_body_weights(mtp, w);
    const size_t bytes = mtp_body_nvfp4_bytes(mtp);
    if (ws.d_nv_body != nullptr || ws.hc_count > 0 || bytes == 0)
        return false;
    for (const Tensor* t : w)
        if (!t->data || !t->on_device || t->qtype != QType::F16)
            return false;
    if (!mtp_dev_alloc(ws, &ws.d_nv_body, bytes)) {
        ws.d_nv_body = nullptr;
        return false;
    }
    if (!mtp_dev_alloc(ws, &ws.d_nv_ws, mtp_body_nvfp4_ws_bytes(mtp)))
        ws.d_nv_ws = nullptr;  // one-row reads only
    auto* base = static_cast<uint8_t*>(ws.d_nv_body);
    size_t off = kNvBodyAlign;
    for (int i = 0; i < 8; i++) {
        const size_t n = static_cast<size_t>(w[i]->shape[0]);
        const size_t k = static_cast<size_t>(w[i]->shape[1]);
        uint8_t* packed = base + off;
        off += (n * (k / 2) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
        uint8_t* micro = base + off;
        off += (n * (k / 16) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
        const float ts = calibrate_nvfp4_scales(*w[i], stream, static_cast<float*>(ws.d_nv_body));
        quantize_fp16_to_nvfp4_into(w[i]->data, static_cast<int>(n), static_cast<int>(k), packed, micro, ts,
                                    stream);
        ws.nv_p[i] = packed;
        ws.nv_m[i] = micro;
        ws.nv_ts[i] = ts;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool mtp_workspace_allocate(const MtpWorkspaceAllocateArgs& a) {
    const auto& [ws_p, hidden_dim, vocab_size, n_experts, top_k, expert_d_ff, shared_d_ff, num_heads,
                 num_kv_heads, head_dim, max_seq_len, n_kv_slots_in, hc_count, hc_lowrank] = a;
    MtpDraftWorkspace& ws = *ws_p;
    if (hidden_dim <= 0 || vocab_size <= 0)
        return false;
    const int n_kv_slots = std::max(1, n_kv_slots_in);
    auto alloc = [&ws](void** p, size_t bytes) { return mtp_dev_alloc(ws, p, bytes); };
    bool ok = true;
    // Phase 2.1 buffers (always allocated)
    ok &= alloc(&ws.d_emb_norm, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_h_norm, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_fc_in, sizeof(__half) * 2 * hidden_dim);
    ok &= alloc(&ws.d_fc_out, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_h_final, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_logits, vocab_size * sizeof(__half));
    ok &= alloc(&ws.d_logits_f32, vocab_size * sizeof(float));
    ok &= alloc(&ws.d_q8_1, sizeof(block_q8_1) * ((hidden_dim + 31) / 32));
    ok &= alloc(&ws.d_d8, sizeof(float) * ((hidden_dim + 31) / 32));
    ok &= alloc(reinterpret_cast<void**>(&ws.d_chain_tokens),
                sizeof(int32_t) * kMtpChainSlots * kMtpMaxChainK);
    ok &= alloc(reinterpret_cast<void**>(&ws.d_argmax), sizeof(int));
    ok &= alloc(reinterpret_cast<void**>(&ws.d_tok), sizeof(int32_t));

    ws.hidden_dim = hidden_dim;
    ws.n_experts = n_experts;
    ws.top_k = top_k;
    ws.expert_d_ff = expert_d_ff;
    ws.shared_d_ff = shared_d_ff;
    ws.num_heads = num_heads;
    ws.num_kv_heads = num_kv_heads;
    ws.head_dim = head_dim;

    // Phase 2.2.Attn buffers (only if attention dims > 0)
    if (ok && num_heads > 0 && head_dim > 0) {
        ok &= alloc(&ws.d_input_norm, hidden_dim * sizeof(__half));
        ok &= alloc(&ws.d_q_full, sizeof(__half) * 2 * num_heads * head_dim);
        ok &= alloc(&ws.d_q_attn, sizeof(__half) * num_heads * head_dim);
        if (num_kv_heads > 0) {
            ok &= alloc(&ws.d_k_proj, sizeof(__half) * num_kv_heads * head_dim);
            ok &= alloc(&ws.d_v_proj, sizeof(__half) * num_kv_heads * head_dim);
        }
        ok &= alloc(&ws.d_attn_out, sizeof(__half) * num_heads * head_dim);
        ok &= alloc(&ws.d_attn_residual, hidden_dim * sizeof(__half));
        // Device int for RoPE position (single int); the split-K partials of the scan 256 B behind it, then
        // d_slot_hi [n_kv_slots].
        ok &= alloc(reinterpret_cast<void**>(&ws.d_mtp_position),
                    mtp_slot_hi_offset(num_heads, head_dim) +
                        (static_cast<size_t>(n_kv_slots) * sizeof(int)));
        ws.d_scan_part = mtp_scan_part_of(ws.d_mtp_position);
        ok &= mtp_attn_scan_supported(head_dim);
    }
    // Phase 2.2.Attn+KV buffers: a ring of max_seq_len rows per slot
    if (ok && num_heads > 0 && head_dim > 0 && num_kv_heads > 0 && max_seq_len > 0) {
        ws.d_slot_hi = reinterpret_cast<int*>(reinterpret_cast<char*>(ws.d_mtp_position) +
                                              mtp_slot_hi_offset(num_heads, head_dim));
        ok &= cudaMemset(ws.d_slot_hi, 0, static_cast<size_t>(n_kv_slots) * sizeof(int)) == cudaSuccess;
        ws.slot_hi_bound.assign(static_cast<size_t>(n_kv_slots), 0);
        // n_kv_slots caches in one allocation; the active-slot view starts at
        // slot 0 (mtp_select_slot moves it).
        ws.kv_slot_elems = static_cast<size_t>(max_seq_len) * num_kv_heads * head_dim;
        const size_t kv_bytes = ws.kv_slot_elems * static_cast<size_t>(n_kv_slots) * sizeof(__half);
        ok &= mtp_kv_allocate(ws, kv_bytes, n_kv_slots, ws.kv_growable);
        ws.d_k_cache = ws.d_k_cache_base;
        ws.d_v_cache = ws.d_v_cache_base;
        ws.n_kv_slots = n_kv_slots;
        ws.cur_slot = 0;
        ws.slot_pos.assign(static_cast<size_t>(n_kv_slots), 0);
        ws.max_seq_len = max_seq_len;
        ws.mtp_pos = 0;
    }

    // Phase 2.2 MoE buffers (only if n_experts > 0)
    const bool has_moe = n_experts > 0 && top_k > 0 && expert_d_ff > 0;
    if (ok && has_moe) {
        // Qwen4Exp runs all top_k experts per launch: [top_k, 2 * d_ff] gate|up, [top_k, d_ff] act.
        const size_t slots = hc_count > 0 ? static_cast<size_t>(top_k) : 1;
        ok &= alloc(&ws.d_expert_gate_up, slots * 2 * expert_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_expert_act, slots * expert_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_expert_outputs, sizeof(__half) * top_k * hidden_dim);

        // Routing pool (max 1 token for M=1 decode).
        ok &= ws.routing_buf.allocate(/*max_tokens=*/1, /*max_experts=*/n_experts, /*top_k=*/top_k);

        // Pinned host buffers for D2H of routing decision.
        if (ok) {
            ws.h_expert_indices = PinnedBuffer::acquire(cuda_host_pinned_allocator(), top_k * sizeof(int));
            ws.h_expert_weights = PinnedBuffer::acquire(cuda_host_pinned_allocator(), top_k * sizeof(float));
            ok &= !ws.h_expert_indices.empty() && !ws.h_expert_weights.empty();
        }
    }
    // MLP scratch shared by both variants: the MoE shared expert AND the
    // dense MTP MLP (Qwen3.6 dense checkpoints embed a plain SwiGLU MLP,
    // mapped onto the shared_expert fields — no router, no sigmoid gate).
    if (ok && (has_moe || shared_d_ff > 0)) {
        ok &= alloc(&ws.d_post_norm, hidden_dim * sizeof(__half));
        ok &= alloc(&ws.d_moe_out, hidden_dim * sizeof(__half));
    }
    if (ok && hc_count > 0 && hc_lowrank > 0) {
        const size_t hw = static_cast<size_t>(hc_count) * hidden_dim * sizeof(__half);
        ok &= alloc(&ws.d_hc_x, hw);
        ok &= alloc(&ws.d_hc_normed, hw);
        ok &= alloc(&ws.d_hc_mixw, hw);
        ok &= alloc(&ws.d_hc_low, static_cast<size_t>(hc_lowrank) * sizeof(__half));
        ok &= alloc(&ws.d_hc_inj, static_cast<size_t>(hc_count) * sizeof(__half));
        ws.hc_count = hc_count;
        ws.hc_lowrank = hc_lowrank;
    }
    if (ok && shared_d_ff > 0) {
        ok &= alloc(&ws.d_shared_gate, shared_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_shared_up, shared_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_shared_act, shared_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_shared_out, hidden_dim * sizeof(__half));
    }

    mtp_hc_feed_allocate(ws);  // optional: without it the head feeds pair by pair
    // Batched prefill-feed scratch: dense-MLP heads with attention + KV cache
    // only (Qwen3.8/3.6-27B embedded head). MoE heads keep the per-pair loop
    // (their routing is per-token anyway). ~61 MiB at Qwen3.8-27B dims.
    if (ok && !has_moe && shared_d_ff > 0 && num_heads > 0 && num_kv_heads > 0 && head_dim > 0 &&
        max_seq_len > 0) {
        const size_t n = kMtpFeedRows;
        bool bok = true;
        // [tokens | row slots | row pos | row src | head pass tables] for the
        // multi-slot feed in one block; its gathered rows and final_norm rows
        // alias batch scratch that is free at those points (see mtp_feed_rows_multislot).
        bok &= alloc(reinterpret_cast<void**>(&ws.d_feed_tokens),
                     ((4 * n) + kMtpPassTableInts) * sizeof(int32_t));
        bok &= mtp_pass_staging_create(ws);
        bok &= alloc(&ws.d_b_emb, n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_h_norm, n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_fc_in, n * 2 * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_fc_out, n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_norm, n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_q_full, n * 2 * num_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_q_attn, n * num_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_k, n * num_kv_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_v, n * num_kv_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_attn_out, n * num_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_res, n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_gate, n * shared_d_ff * sizeof(__half));
        bok &= alloc(&ws.d_b_up, n * shared_d_ff * sizeof(__half));
        bok &= alloc(&ws.d_b_act, n * shared_d_ff * sizeof(__half));
        if (bok) {
            ws.feed_rows_cap = kMtpFeedRows;
            ws.d_row_slots = ws.d_feed_tokens + n;
            ws.d_row_pos = ws.d_feed_tokens + (2 * n);
            ws.d_row_src = ws.d_feed_tokens + (3 * n);
            ws.d_pass_tables = ws.d_feed_tokens + (4 * n);
            ws.d_b_gather = ws.d_b_h_norm;  // gathered rows, normed in place
            ws.d_b_h_final = ws.d_b_norm;   // free once the MLP consumed the post-norm
        } else {
            // Non-fatal: the per-pair loop still works, just slowly.
            IMP_LOG_WARN(
                "mtp_workspace_allocate: batched-feed scratch alloc failed, "
                "prefill feed falls back to the per-pair loop");
            ws.feed_rows_cap = 0;
        }
    }

    if (!ok)
        mtp_workspace_free(ws);
    return ok;
}

void mtp_workspace_free(MtpDraftWorkspace& ws) {
    ws.owned.clear();  // every mtp_dev_alloc buffer; the members below are views of them
    auto frfn = [](void*& p) { p = nullptr; };
    frfn(ws.d_emb_norm);
    frfn(ws.d_h_norm);
    frfn(ws.d_fc_in);
    frfn(ws.d_fc_out);
    frfn(ws.d_h_final);
    frfn(ws.d_logits);
    frfn(ws.d_logits_f32);
    frfn(ws.d_q8_1);
    frfn(ws.d_d8);
    ws.d_chain_tokens = nullptr;
    ws.d_argmax = nullptr;
    ws.d_tok = nullptr;
    frfn(ws.d_post_norm);
    frfn(ws.d_expert_gate_up);
    frfn(ws.d_expert_act);
    frfn(ws.d_prenorm_rows);
    frfn(ws.d_nv_body);
    frfn(ws.d_nv_ws);
    std::fill(std::begin(ws.nv_p), std::end(ws.nv_p), nullptr);
    std::fill(std::begin(ws.nv_m), std::end(ws.nv_m), nullptr);
    ws.prenorm_rows_cap = 0;
    frfn(ws.d_carry);
    ws.carry_rows_cap = 0;
    frfn(ws.d_expert_outputs);
    frfn(ws.d_moe_out);
    frfn(ws.d_shared_gate);
    frfn(ws.d_shared_up);
    frfn(ws.d_shared_act);
    frfn(ws.d_shared_out);
    frfn(ws.d_hc_x);
    frfn(ws.d_hc_normed);
    frfn(ws.d_hc_mixw);
    frfn(ws.d_hc_low);
    frfn(ws.d_hc_inj);
    ws.hc_count = ws.hc_lowrank = 0;
    ws.routing_buf.free();
    ws.h_expert_indices.reset();
    ws.h_expert_weights.reset();
    frfn(ws.d_input_norm);
    frfn(ws.d_q_full);
    frfn(ws.d_q_attn);
    frfn(ws.d_k_proj);
    frfn(ws.d_v_proj);
    frfn(ws.d_attn_out);
    frfn(ws.d_attn_residual);
    ws.d_mtp_position = nullptr;
    ws.d_scan_part = nullptr;  // alias into the d_mtp_position allocation
    mtp_kv_release(ws);        // d_k_cache / d_v_cache are views into the slot allocation
    frfn(ws.d_k_cache_base);
    frfn(ws.d_v_cache_base);
    ws.d_slot_hi = nullptr;  // alias into the d_mtp_position allocation
    ws.d_k_cache = nullptr;
    ws.d_v_cache = nullptr;
    ws.slot_pos.clear();
    ws.slot_hi_bound.clear();
    ws.n_kv_slots = 1;
    ws.cur_slot = 0;
    // Aliases into d_feed_tokens / the batch scratch, never freed on their own.
    ws.d_row_slots = ws.d_row_pos = ws.d_row_src = ws.d_pass_tables = nullptr;
    ws.h_pass_tables.reset();
    ws.pass_tables_copied.reset();
    ws.d_b_gather = ws.d_b_h_final = nullptr;
    ws.d_feed_tokens = nullptr;
    frfn(ws.d_hc_feed);
    frfn(ws.d_b_emb);
    frfn(ws.d_b_h_norm);
    frfn(ws.d_b_fc_in);
    frfn(ws.d_b_fc_out);
    frfn(ws.d_b_norm);
    frfn(ws.d_b_q_full);
    frfn(ws.d_b_q_attn);
    frfn(ws.d_b_k);
    frfn(ws.d_b_v);
    frfn(ws.d_b_attn_out);
    frfn(ws.d_b_res);
    frfn(ws.d_b_gate);
    frfn(ws.d_b_up);
    frfn(ws.d_b_act);
    ws.feed_rows_cap = 0;
    MemAccount::instance().note("mtp_workspace", -static_cast<std::ptrdiff_t>(ws.device_bytes));
    MemAccount::instance().drop_ranges("mtp_workspace");
    ws.device_bytes = 0;
    ws.mtp_pos = 0;
    ws.max_seq_len = 0;
    ws.hidden_dim = ws.n_experts = ws.top_k = ws.expert_d_ff = ws.shared_d_ff = 0;
    ws.num_heads = ws.num_kv_heads = ws.head_dim = 0;
}

}  // namespace imp
