// Attention over an MLA latent KV pool (ModelConfig::mla_latent_kv): decode rows on the latents, prefill
// chunks on the past expanded back to K/V.
#include "exec/attention/attention_runner_pass.h"

#include "compute/attention_fmha_sm120.h"
#include "compute/mla_kv_assemble.h"
#include "exec/attention/mla_latent_kv.h"
#include "exec/attention_prefill_args.h"
#include "exec/executor_helpers.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace imp {

// Output rows are [n_heads, v_head_dim], as the paged MLA decode writes them.
void AttnLayerPass::decode_mla_latent(const InferenceState& sub_state, const Tensor& sub_q,
                                      const Tensor& sub_ao, const int* sub_block_tables) {
    mla_latent_decode({.q = static_cast<const half*>(sub_q.data),
                       .kv_b = static_cast<const half*>(ly.kv_b_proj.data),
                       .cache = mla_cache_view(*sub_state.kv_cache, get_kv_layer(ex.kv_layer_map_, layer),
                                               sub_block_tables, sub_state.max_blocks_per_seq),
                       .context_lens = sub_state.context_lens,
                       .rows = sub_state.n_sequences,
                       .max_context = sub_state.max_context_len,
                       .scale = scale,
                       .out = static_cast<half*>(sub_ao.data),
                       .scratch = ex.mla_decode_scratch_.data(),
                       .stream = stream},
                      mla_shape_of(cfg));
}

// Latent pool: the past [0, q_offset) expanded back to K/V, then the chunk over it like any other.
void AttnLayerPass::prefill_chunked_latent(int seq_n, int q_offset, int row_begin, const Tensor& seq_q,
                                           const Tensor& seq_k, const Tensor& seq_v, Tensor& seq_ao,
                                           const int* seq_block_tables, const int* bt_flat,
                                           const int* seq_positions) {
    // First: the expansion reuses the projection buffers that hold this chunk's latent rows.
    ex.write_kv_cache(layer, state, stream, row_begin, seq_n, bt_flat, nullptr, seq_positions);
    const int att_ctx = q_offset + seq_n;
    const ChunkPlan plan = plan_chunk(seq_n, att_ctx);
    if (plan.cap_replay)
        throw std::runtime_error("chunked_prefill: the MLA latent pool has no capture replay");
    const size_t row = static_cast<size_t>(nkv) * hd;
    half* k_full = nullptr;
    half* v_full = nullptr;
    DeviceOwned<half> kv_own;
    bool eager = false;
    chunk_kv_scratch(att_ctx * row * sizeof(half), false, k_full, v_full, kv_own, eager);
    require_chunk_kv(k_full, v_full);
    expand_latent_past(q_offset, seq_block_tables, k_full, v_full);
    const size_t chunk_bytes = seq_n * row * sizeof(half);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(k_full + (q_offset * row), seq_k.data, chunk_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(v_full + (q_offset * row), seq_v.data, chunk_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
    int64_t shape[2] = {att_ctx, static_cast<int64_t>(row)};
    Tensor k_t(k_full, QType::F16, 2, shape, true);
    Tensor v_t(v_full, QType::F16, 2, shape, true);
    const Fa2PrefillArgs fa2{.rcfg = &ex.svc_.dispatch_policy(),
                             .q = &seq_q,
                             .k = &k_t,
                             .v = &v_t,
                             .o = &seq_ao,
                             .n = seq_n,
                             .kv_len = att_ctx,
                             .nh = nh,
                             .nkv = nkv,
                             .hd = hd,
                             .scale = scale,
                             .sliding_window = 0,
                             .softcap = 0.0f,
                             .q_offset = q_offset,
                             .stream = stream};
    chunk_attention_kernel(fa2, plan, seq_q, seq_ao, k_t, v_t, seq_n, att_ctx, q_offset);
    if (!eager)
        kv_own.reset();  // stream-ordered, behind the attention
}

void AttnLayerPass::expand_latent_past(int past, const int* seq_block_tables, half* k_full, half* v_full) {
    const auto view = mla_cache_view(*state.kv_cache, get_kv_layer(ex.kv_layer_map_, layer), seq_block_tables,
                                     0);
    half* lat = ex.mla_latent_buf_.data();
    half* rope = ex.mla_k_rope_buf_.data();
    half* kvb = ex.mla_kv_b_buf_.data();
    const size_t row = static_cast<size_t>(nkv) * hd;
    for (int at = 0; at < past;) {
        const int rows = std::min(past - at, ex.svc_.max_tokens);
        mla_latent_gather(view, at, rows, lat, rope, mla_shape_of(cfg), stream);
        int64_t in[2] = {rows, cfg.kv_lora_rank};
        int64_t out[2] = {rows, static_cast<int64_t>(nh) * (cfg.qk_nope_head_dim + cfg.v_head_dim)};
        Tensor kvb_t(kvb, QType::F16, 2, out, true);
        ex.gemm_.gemm_via_handle_(ly.kv_b_proj_id, Tensor(lat, QType::F16, 2, in, true), kvb_t, ctx);
        mla_assemble_kv(kvb, rope, k_full + (at * row), v_full + (at * row), rows, nh, cfg.qk_nope_head_dim,
                        cfg.v_head_dim, cfg.qk_rope_head_dim, stream, hd);
        at += rows;
    }
}

}  // namespace imp
