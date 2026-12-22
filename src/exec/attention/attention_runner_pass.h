#pragma once

// Per-call state and phases of AttentionRunner::run_attention (attention_runner.cpp,
// attention_runner_attend.cpp and their #include'd fragments). The runner's only friend; holds the
// runner, never GraphExecutor.
// Built on the stack once per layer call; no heap allocation, no virtual call.

#include "compute/attention_paged.h"
#include "exec/attention_prefill_args.h"
#include "exec/attention/attention_runner.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/gemma_pli_state.h"
#include "exec/weight_caches.h"
#include "exec/workspace.h"
#include "quant/mxfp4_sfatom.h"
#include "exec/inference_state.h"
#include "exec/quant_scratch.h"
#include "exec/weight_handle.h"
#include "exec/gemm/norm_fold.h"
#include "exec/recurrent/recurrent_mixer.h"
#include "exec/steering/exec_steering.h"
#include "model/model.h"
#include "exec/gemm_context.h"

#include <stdexcept>

namespace imp {

struct AttnLayerPass {
    using AttnVariant = ModelProfile::AttnVariant;

    AttnLayerPass(AttentionRunner& e, int l, const InferenceState& s, cudaStream_t st)
        : ex(e), layer(l), state(s), stream(st) {}

    AttentionRunner& ex;  // the runner
    const int layer;
    const InferenceState& state;
    const cudaStream_t stream;
    const ModelConfig& cfg = ex.svc_.model->config();
    const ModelProfile& prof = ex.svc_.model->profile();
    const TransformerLayer& ly = ex.svc_.model->layer(layer);

    // Geometry (resolve_geometry): per-layer heads and head_dim.
    int n = 0;
    int nh = 0;
    int nkv = 0;
    int hd = 0;
    float eps = 0.0f;

    // Workspace views (bind_views).
    Tensor h, r, no;
    int q_out_dim = 0;
    bool has_attn_output_gate = false;
    int q_actual_dim = 0;
    Tensor qv, kk, vv, ao, po;
    bool per_layer_shapes = false;
    bool kv_shared = false;
    Tensor qv_full;
    bool debug_attn_steps = false;

    // O-projection plan (resolve_post_norm, plan_o_fusion_*).
    bool has_post_attn_norm = false;
    bool using_fp32_accum = false;
    StorageTier wo_tier = StorageTier::Undefined;
    const NvFP4CacheEntry* wo_nv_e = nullptr;
    bool wo_nvfp4_secondary = false;
    bool will_fuse_o_nvfp4 = false;
    bool will_fuse_o_residual = false;
    PagedQ8Epilogue q8_epi;
    bool will_fuse_o_beta1 = false;
    bool will_fuse_o_dequant_beta1 = false;
    Tensor q_target;
    GemmContext ctx;

    // RoPE, window and attention parameters (resolve_rope_window .. prepare_attention).
    float layer_rope_theta = 0.0f;
    float layer_rope_freq_scale = 0.0f;
    int layer_sliding_window = 0;
    int layer_n_sinks = 0;
    const int* layer_block_tables = nullptr;
    const float* longrope_freqs = nullptr;
    Tensor attn_gate_buf;
    bool rope_k_deferred = false;
    float scale = 0.0f;
    const void* attn_sinks = nullptr;

    void run();

    // Prologue (attention_runner.cpp).
    void resolve_geometry();
    void narrow_heads_from_tensors();
    void bind_views();
    void resolve_post_norm();
    void plan_o_fusion_m1();
    void plan_o_fusion_beta1();
    void save_residual_if_unfused();
    [[nodiscard]] const WeightHandle* handle_of(TensorID id) const;

    // QKV projections (attention_runner_qkv.cpp).
    void project_qkv();
    void project_qkv_mla();
    void project_qkv_dense();
    void qkv_mxfp4(const WeightHandle* hwq, const WeightHandle* hwk, const WeightHandle* hwv);
    void qkv_nvfp4(const WeightHandle* hwq, const WeightHandle* hwk, const WeightHandle* hwv,
                   const NvFP4CacheEntry* nv_q_e, const NvFP4CacheEntry* nv_k_e,
                   const NvFP4CacheEntry* nv_v_e);
    void qkv_gemm();
    void qkv_fp8x8(const WeightHandle* fp8_hwq, const WeightHandle* fp8_hwk, const WeightHandle* fp8_hwv,
                   Fp8ActScale fp8_a_scale);
    void qkv_fp16_routes(const NvFP4NormFoldIn& m1_fold);
    void qkv_per_weight(const NvFP4NormFoldIn& m1_fold);
    [[nodiscard]] GemmContext qkv_kv_ctx() const;
    void qkv_bias_and_lora();

    // Q/K/V post-processing (attention_runner_attend.cpp).
    void finish_kv_inputs();
    void resolve_rope_window();
    void resolve_tables_and_freqs();
    void split_output_gate();
    void qk_norm_rope();
    [[nodiscard]] bool can_fuse_rope_kv(bool layer_rope) const;
    [[nodiscard]] int rope_dim_for_layer() const;
    void qknorm_rope_launch(half* K, const Tensor& k_norm, int n_kv, int fused_rope_dim);
    void rope_separate(bool layer_rope);
    void kv_share_and_temperature();
    void prepare_attention();

    // Attention dispatch (attention_runner_attend.cpp).
    void attend();
    void attend_ragged();
    void attend_prefill_single();
    void attend_decode();

    // Decode attention (attention_runner_decode.cpp).
    void decode_attend(const InferenceState& sub_state, int sub_n, int row_begin, Tensor sub_q, Tensor sub_k,
                       Tensor sub_v, Tensor sub_ao, const int* sub_block_tables);
    void decode_mla_latent(const InferenceState& sub_state, const Tensor& sub_q, const Tensor& sub_ao,
                           const int* sub_block_tables);
    void decode_write_kv_rope(const InferenceState& sub_state, int sub_n, const Tensor& sub_k,
                              const Tensor& sub_v, const int* sub_block_tables);
    void decode_sparse_select(const InferenceState& sub_state, int sub_n, int n_seq, const Tensor& q4,
                              KVCache* cache, int kv_layer, int kv_bs, const int* sub_block_tables,
                              const int*& attn_bt, const int*& attn_ctx_lens, int& attn_max_blocks);
    void decode_paged_kernel(QType cache_dtype, const PagedDecodeTensorArgs& full, PagedDecodeTensorArgs sel,
                             KVCache* cache, int kv_layer, int attn_max_ctx, int vhd, const Tensor& sub_k);

    // Prefill attention (attention_runner_prefill.cpp).
    void prefill_attend_seq(int seq_n, int q_offset, int row_begin, Tensor seq_q, Tensor seq_k, Tensor seq_v,
                            Tensor seq_ao, const int* seq_block_tables, const int* bt_flat,
                            const int* bt_swa_flat, const int* seq_positions);
    void prefill_chunked_latent(int seq_n, int q_offset, int row_begin, const Tensor& seq_q,
                                const Tensor& seq_k, const Tensor& seq_v, Tensor& seq_ao,
                                const int* seq_block_tables, const int* bt_flat, const int* seq_positions);
    void expand_latent_past(int past, const int* seq_block_tables, half* k_full, half* v_full);
    void prefill_chunked(int seq_n, int q_offset, int row_begin, Tensor& seq_q, Tensor& seq_k, Tensor& seq_v,
                         Tensor& seq_ao, const int* seq_block_tables, const int* bt_flat,
                         const int* bt_swa_flat, const int* seq_positions);
    struct ChunkPlan {
        bool chunk_fa2_serves = false;
        int s_cap = 0;
        bool smatrix_fits = false;
        bool prefer_fmha = false;
        bool cap_replay = false;
    };
    void check_chunk_kv_dtype() const;
    [[nodiscard]] ChunkPlan plan_chunk(int seq_n, int ctx_len) const;
    void chunk_kv_scratch(size_t full_bytes, bool cap_replay, half*& k_full, half*& v_full,
                          DeviceOwned<half>& kv_own, bool& used_eager_scratch);
    [[nodiscard]] bool prefill_chunked_windowed(const ChunkPlan& plan, int seq_n, int att_off,
                                                const int* past_bt, int kv_layer, const Tensor& seq_q,
                                                const Tensor& seq_k, const Tensor& seq_v, Tensor& seq_ao);
    [[nodiscard]] void* chunk_fa2_state(size_t bytes);
    void chunk_attention_kernel(const Fa2PrefillArgs& fa2, const ChunkPlan& plan, const Tensor& seq_q,
                                Tensor& seq_ao, const Tensor& k_full_t, const Tensor& v_full_t, int seq_n,
                                int att_ctx, int att_off);

    // Output (attention_runner.cpp).
    void mla_compact_output();
    void output_projection();
    void wo_nvfp4_residual();
    void wo_dp4a_residual();
    void wo_fp8_beta1();
    void wo_unfused();
    void post_attn_fp32_accum();
    void debug_fp32_accum_pre(const Tensor& fp32_h);
    void epilogue();
};

// The append offsets both buffers by q_offset rows; null is UB (#2288).
inline void require_chunk_kv(const half* k, const half* v) {
    if (k == nullptr || v == nullptr)
        throw std::runtime_error("chunked_prefill: K/V gather buffer allocation failed");
}

}  // namespace imp
