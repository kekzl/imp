#pragma once

// Exact, pre-upload demand for the engine-persistent (T2) tenants whose size is a pure
// function of model shape + engine config (MEMORY.md B5.1, A7 step 4b/6). The T2 arena
// acquires its Region when OPENED, so sizing it correctly reserves those bytes against
// everything that allocates later, including the pre-dequant cache build which expands
// into whatever free VRAM it finds (AUDIT B23). Pure and CUDA-free for CPU-lane testing;
// covers only the two tenants whose formulas are exact today, the arena keeps a floor
// for the rest.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace imp {

class Model;
struct EngineConfig;

// The shape facts the two functions below actually consume, extracted for CPU-lane
// testability. A wrong number here is the #1103 failure class (under-reservation),
// which is not something to leave to review.
struct ExecShape {
    int max_seq_len_cfg = 0;
    bool is_ssm = false;
    bool is_moe = false;
    int n_experts = 0;
    int expert_d_ff = 0;
    int d_ff = 0;
    int d_model = 0;
    // max_logit_tokens as executor_workspace.cu computes it: max(max_batch, 8).
    // NOT the context length — I mistook it for that once and wrongly ruled the
    // sampling scratch out as ~115 MiB when it is ~1 MiB (AUDIT B52/B53).
    int max_batch_size = 1;
    int vocab_size = 0;  // penalty count scratch (sampling_penalties.cu)
    // Shape inputs for the FP8 activation reduction scratch. Mirrors the max_dim ladder in
    // executor_workspace_buffers.cu, replicated rather than approximated: a demand function
    // that merely resembles the site is a plan that fits by luck.
    bool use_fp8_prefill = false;
    int n_heads = 0;
    int head_dim = 0;
    int ssm_inner_size = 0;
    int ssm_conv_channels = 0;
    int ssm_dt_rank = 0;
    // Columns the Qwen3.5-style attention output gate writes. The gate half of a fused
    // q_proj is split into a buffer BORROWED from the SSM z buffer, so the two sizings are
    // coupled. 0 when the model has no gate (no layer's q_proj wider than n_heads*head_dim).
    int attn_gate_cols = 0;
    // (N, logical K) of every weight the MMVQ / dequant paths can see. Logical
    // K means NVFP4's packed byte dim already doubled.
    std::vector<std::pair<int64_t, int64_t>> weights;
    int64_t qkv_rows = 0;  // largest sum of a layer's NVFP4 q, k, v rows (gemm_nvfp4_smallm_multi)
    // Raw facts for the dp4a input-staging cluster (q8_1+d8, FFN block mask, Q4_K/Q5_K
    // prefill pair). Deliberately NOT derived from `weights`: the site scans a narrower list
    // and reads shape[1]/shape[2] raw (no NVFP4 doubling, no output_proj, no gdn_gate), so
    // reusing exec_max_weight_k() would size from a K the kernels never see.
    // IMMA prefill activation scratch: TWO maxima kept apart on purpose. The dense route
    // runs at max_tokens rows against a dense K; the MoE route at max_tokens*top_k rows
    // against an expert K; the two never co-occur, and multiplying rows_max by K_max would
    // over-charge by a large factor.
    int imma_dense_max_k = 0;        // max shape[1] over Q8_0 dense weights
    int imma_expert_max_k = 0;       // max shape[2] over IMMA-routed expert stacks
    int mmvq_max_k = 0;              // max dense shape[1] / expert-packed shape[2]
    int mmvq_max_expert_down_k = 0;  // max expert_down_packed shape[2], 0 when dense
    int n_experts_active = 0;        // top_k; the MoE down projection quantizes that many
    bool has_sub5bit_dense = false;  // any dense Q4_K/Q5_K weight — gates the prefill pair
    // MLA (DeepSeek) QKV scratch, and the opt-in absorbed-decode latent cache.
    // n_layers is only read by the absorb term, which is per-layer.
    int n_layers = 0;
    int kv_lora_rank = 0;  // > 0 IS the is_mla() predicate (model_config.h)
    int q_lora_rank = 0;   // > 0: q_a scratch [max_tokens, q_lora_rank] (V3, GLM)
    int qk_rope_head_dim = 0;
    int qk_nope_head_dim = 0;
    int v_head_dim = 0;
    bool mla_absorb = false;  // dispatch_policy().attention.mla_absorb
    bool ra2_prefill = false;     // dispatch_policy().attention.ra2_prefill
    bool apa_prefill = false;     // dispatch_policy().attention.apa_eps > 0
    bool apa_tile_cache = false;  // and attention.apa_tile_cache
    bool parallel_block = false;  // Cohere2: two [max_tokens, d_model] FP16 residual copies
    // Chunk-capture K/V scratch: the site takes the MAX over per-layer arrays rather than
    // config scalars (hybrids have layers with different kv-head counts), so carry both
    // maxima rather than n_kv_heads/head_dim, which would fit by luck on uniform models and
    // under-reserve on the others.
    int kv_heads_max = 0;
    int head_dim_max = 0;
    // min(cfg::kSpecCaptureCtxCap, max_seq_len) as spec/spec_verify_capture.cpp
    // computes it. 0 = the captured-verify path is off, charge nothing.
    int capture_ctx_cap = 0;
    // The RESOLVED KV block size (resolve_kv_block_size, runtime/init/init_resolver.cpp), not kKVBlockSize:
    // the two differ on n_kv_heads<=4 models and under kv_cache.block_size, and the split-K
    // partials are sized in blocks (AUDIT B-7). 0 = 16.
    int kv_block_size = 0;
};

// Replicated constants, pinned against their definitions by static_asserts in
// executor_workspace_buffers.cu. They live here so this stays CUDA-free.
constexpr size_t kExecBlockQ81Bytes = 48;  // sizeof(block_q8_1), compute/gemm.h
// kGemmCublasWorkspaceBytes + kGemmBenchScratchBytes, compute/gemm.h.
constexpr size_t kExecCublasWorkspaceBytes = 64ull << 20;
constexpr size_t kExecBenchScratchBytes = 32ull << 20;
// kGroupedNvfp4StagingBytes, compute/gemm_grouped_nvfp4_tile.h.
constexpr size_t kExecGroupedStagingBytes = 64ull << 10;
// mmq_q8_imma.cu's split-K partial slices: a BOUND, not a measurement. The path needs
// M*N*used floats, runs only when M<=32, and its tile guard (n_tiles*S < 256, kBN=128)
// caps N*used at 512*128, so the buffer cannot exceed 32*65536*4 B.
constexpr size_t kExecImmaSplitkBytes = 8ull << 20;

struct ExecT2Demand {
    // MMVQ (Q8_1-input GEMV) scratch: max_tokens * ceil(maxK/32) * 36 * 2.
    size_t mmvq_scratch = 0;
    // Sampling result scratch: 2 (parity) * max_logit_tokens * SAMPLE_SCRATCH.
    size_t sample_scratch = 0;
    // Per-row 16-bit token counts of the history-sized penalty kernels:
    // max_logit_tokens * vocab halves (sampling_preallocate_penalty_counts).
    size_t penalty_counts = 0;
    // FP8 activation reduction scratch: the per-block absmax array plus two
    // scalars. Charged only when FP8 prefill is on.
    size_t fp8_reduction = 0;
    // Batched-MoE pointer/scale arrays, all sized from n_experts and all "< 4 KB"
    // by their own comments. Small, but the point of charging them is that the
    // arena is SIZED for its tenants rather than absorbing them into slack.
    size_t moe_arrays = 0;
    // gemm_nvfp4 dequant workspace: the largest single NVFP4 dequant target,
    // capped at 512 MiB (targets above the cap are served by the uncapturable
    // path, exactly as allocate_nvfp4_dequant_workspace decides).
    size_t nvfp4_dequant = 0;
    // dp4a input staging: the q8_1/d8 decode pair and
    // the Q4_K/Q5_K dense-prefill pair. One sizing family (the max-K scan), one
    // degradation contract ("dp4a path disabled"), so they migrate as a unit.
    size_t quant_scratch = 0;
    // Split-K paged-attention partials: max_batch x n_heads x splits x (2+hd).
    size_t splitk_scratch = 0;
    // DRY-penalty staging (compute/sampling_penalties.cu): max_seq_len token
    // ids + their float penalties, taken once at engine init.
    size_t dry_penalty = 0;
    // MLA QKV scratch (kv_a + latent + k_rope + kv_b), plus the absorbed-decode
    // latent cache and its score scratch when attention.mla_absorb is on. Zero on
    // every non-MLA model, which is every model except DeepSeek's.
    size_t mla_scratch = 0;
    // The cuBLASLt workspace and algo-selection bench scratch gemm_init() takes: a fixed
    // 96 MiB, independent of the model, since cuBLASLt's workspace is a ceiling offered to
    // its heuristic, not a shape-derived size. Charged unconditionally: gemm_init() runs for
    // every model, encoder-only included.
    size_t cublas_workspace = 0;
    // Grouped NVFP4 host-args staging, taken by gemm_grouped_nvfp4_prewarm(). MoE models only:
    // engine.cpp gates the prewarm on profile().is_moe.
    size_t grouped_staging = 0;
    // IMMA prefill activation scratch + its split-K partials (mmq_q8_imma.cu).
    // Charged whenever the model carries weights the IMMA routes can take;
    // zero on native-NVFP4 models, which never enter them.
    size_t imma_scratch = 0;
    // Chunk-capture K/V pair for the captured speculative verify. Sized from
    // the capture context cap, charged only when that path is eligible.
    size_t chunk_capture = 0;
    // Small-M NVFP4 GEMM split-K workspace + packed 32-row activation scratch: the largest
    // per-weight workspace over the dense projections plus the activation for the widest K.
    // Charged for every model: which weights take the route is known only after
    // pre-dequant, and the bound is a few MiB. Unplanned, this buffer could land after the
    // KV pool on a full card and spill.
    size_t smallm_scratch = 0;
    // Cohere2 parallel block: layer input + (input + attn), [max_tokens, d_model] FP16 each.
    size_t parallel_block = 0;
    // RA2 prefill workspace (compute/attention_ra2.cu) at (max_tokens, max_seq_len): Q packing + KV
    // blobs of 136*hd+16 B per 64 tokens per kv head. Charged only when attention.ra2_prefill is on.
    size_t ra2_scratch = 0;
    // APA prefill workspace (compute/attention_apa.cu) at (max_tokens, max_seq_len), hd 128 only: FP4 KV
    // blobs of 72*hd B per 64 tokens per kv head, FP32 cold partials per row. Charged when attention.apa_eps
    // > 0.
    size_t apa_scratch = 0;
    // APA per-layer tile caches (KvState) for chunked prefill: n_layers x kv_state_bytes at max_seq_len.
    size_t apa_kv_states = 0;
    int apa_kv_cap = 0;  // tokens per KvState (the effective max_seq_len), for attention_apa_set_kv_states

    size_t total() const {
        return mmvq_scratch + nvfp4_dequant + sample_scratch + penalty_counts + moe_arrays + fp8_reduction +
               quant_scratch + splitk_scratch + mla_scratch + dry_penalty + cublas_workspace +
               grouped_staging + imma_scratch + chunk_capture + smallm_scratch + parallel_block +
               ra2_scratch + apa_scratch + apa_kv_states;
    }

    // "mmvq 21.1 + nvfp4 192.0 + sample 1.0 + moe 0.00 MiB". Lives here rather
    // than at the log site so adding a tenant does not grow engine.cpp, which
    // sits on its file-size hard limit.
    std::string describe() const;
};

// max_tokens as GraphExecutor computes it: min(max_seq_len, 4096), then capped to 2048
// for SSM+MoE hybrids. Replicates the AS-BUILT condition, which reads has_gdn_ before
// it's assigned and fires only for SSM+MoE, never pure GDN (AUDIT B18); replicating the
// intended condition instead would under-reserve the arena by 2x.
int exec_max_tokens(const Model& model, int max_seq_len);

// Largest logical K across the weight tensors the MMVQ / dequant paths see.
int exec_max_weight_k(const Model& model);

// The batch, the FP8 prefill decision, and attention.mla_absorb are engine/runtime-
// config facts, not model facts, and three tenants are sized from them; the caller
// passes them rather than this header reaching for a global (there is no process-global
// RuntimeConfig, it is per-Engine by design).
ExecT2Demand exec_t2_demand(const Model& model, int max_seq_len, int max_batch_size, bool use_fp8_prefill,
                            bool mla_absorb = false, int capture_ctx_cap = 0, int kv_block_size = 0,
                            bool ra2_prefill = false, bool apa_prefill = false, bool apa_tile_cache = false);
ExecT2Demand exec_t2_demand(const Model& model, int max_seq_len, int max_batch_size);

// Batch defaults to 1 (i.e. the max_logit_tokens floor of 8).
ExecT2Demand exec_t2_demand(const Model& model, int max_seq_len);

// The FP8 activation scratch is needed: the FP8 prefill cache, or native FP8 prefill with a
// dense projection stored FP8 E4M3 on disk (Modelopt FP8 / MIXED_PRECISION).
[[nodiscard]] bool fp8_act_scratch_needed(const Model& model, bool use_fp8_prefill);

// ── Pure core ────────────────────────────────────────────────────────
// The Model overloads above are thin wrappers over these. Everything the
// arithmetic depends on is in ExecShape, so these run in the CPU lane.
ExecShape exec_shape_of(const Model& model);

int exec_max_tokens(const ExecShape& shape, int max_seq_len);
int exec_max_weight_k(const ExecShape& shape);
ExecT2Demand exec_t2_demand(const ExecShape& shape, int max_seq_len);

// ra2::workspace_bytes (compute/ra2/ra2.cuh carve) for B = 1, replicated for the CPU lane;
// test_attention_ra2.cu pins the two equal.
size_t exec_ra2_workspace_bytes(int sq, int skv, int nh, int nkv, int hd);
// apa::workspace_bytes (compute/apa/apa.cuh carve) for B = 1, same contract.
size_t exec_apa_workspace_bytes(int sq, int skv, int nh, int nkv, int hd);
// apa::kv_state_bytes(1, nkv, hd, cap_tokens), same contract.
size_t exec_apa_kv_state_bytes(int nkv, int hd, int cap_tokens);

// Columns the SSM z buffer must hold: serves the recurrent z/gate projection
// (ssm_inner_size) AND the attention output gate, which borrows the same allocation. On
// every hybrid staged today the two are exactly equal, so the borrow fits by arithmetic
// coincidence rather than construction; a checkpoint with a narrower recurrent inner
// size than n_heads*head_dim would overrun it silently, only in prefill.
int exec_ssm_z_cols(const ExecShape& shape);
int exec_ssm_z_cols(const Model& model);

// GDN alpha/beta scratch (ssm_dt_buf_): alpha at 0, beta at exec_gdn_beta_offset(n rows). Two
// 256-B-aligned halves; align256(2 * rows * n_heads * es) overran it by 64/128 B at n % 4 == 1/2.
size_t exec_gdn_beta_offset(int64_t rows, int n_heads, size_t es);
size_t exec_gdn_dt_bytes(int64_t max_rows, int n_heads, size_t es);

// ssm_proj_buf_ bytes for `rows` (configure_ssm_workspace carve; FP32 elements on GDN/KDA models).
size_t exec_ssm_proj_bytes(int64_t rows, int ssm_proj_dim, size_t elem_bytes);
// Byte offset of conv_f32 ([rows, conv_channels] FP32) in ssm_proj_buf_. GDN at rows == 1: past the
// FP16 input row (decode conv reads it in place). KDA always 0: its proj row has no z|dt tail, the
// GDN offset overran ssm_proj_buf_ by 3840 B on Ling-3.0 (6144 conv channels, proj dim 8208).
size_t exec_ssm_conv_f32_offset(int64_t rows, int conv_channels, size_t es, bool kda);
// Kimi-Linear split q/k/v: three [rows, inner] GEMM outputs back to back in ssm_proj_buf_ (q at 0, k at
// one block, v at two), copied out into ssm_xBC_buf_ rows before the conv writes conv_f32 over them.
size_t exec_kda_split_qkv_offset(int64_t rows, int inner, size_t es, int which);
size_t exec_kda_split_qkv_bytes(int64_t rows, int inner, size_t es);
// Kimi-Linear LoRA intermediate [rows, rank] in ssm_y_buf_ ([rows, inner]): live before the scan writes y.
size_t exec_kda_lora_bytes(int64_t rows, int rank, size_t es);

// Width of the attention output gate, 0 when the model has no gate. Both SSM z
// sizings call this so the buffer and its charge cannot drift apart.
int exec_attn_gate_cols(const Model& model);

// The (rows, K) pair the imma_scratch charge was computed from, the larger of the dense
// and MoE routes. engine.cpp hands it to mmq_q8_imma_preallocate() so the scratch is
// taken ONCE at the charged size; growing it incrementally would strand every
// intermediate slice in the bump arena.
struct ImmaScratchShape {
    int rows = 0;
    int k = 0;
    bool valid() const { return rows > 0 && k > 0; }
};
ImmaScratchShape exec_imma_scratch_shape(const ExecShape& shape, int max_seq_len);
ImmaScratchShape exec_imma_scratch_shape(const Model& model, int max_seq_len);

}  // namespace imp
