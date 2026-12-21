#pragma once

// MoE FFN of the forward pass (B-173 step 6): run_moe_ffn and its phases, routing, the prefill paths
// (fused Q6_K/Q4_K, FP16/FP8 batch, grouped NVFP4, NVFP4 dequant, legacy), the n == 1 decode fast path,
// host-resident NVFP4 experts (LRU slot pool, device expert cache, prefill staging), shared-expert overlap,
// expert gather overlap and prefetch, expert imbalance. Held by value in GraphExecutor (moe_runner());
// reads executor state through ExecServices, GEMM routing through GemmRouter, no back-pointer. Owns the
// side streams; the caches stay on GraphExecutor. The caller carves the moe_ phase views first
// (WorkspacePlanner::configure_moe_workspace).

#include "compute/moe_routing.h"
#include "core/cuda_raii.h"
#include "core/tensor.h"
#include "exec/exec_services.h"
#include "exec/expert_cache.h"
#include "exec/expert_cache_device.h"
#include "exec/moe/moe_decode_args.h"
#include "exec/moe_ffn_context.h"
#include "exec/moe_workspace.h"
#include "exec/nvfp4_expert_offload.h"
#include "memory/device_owned.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace imp {

class GemmRouter;  // exec/gemm/gemm_router.h
struct TransformerLayer;
struct MoeRouteQuantOut;  // compute/moe_route_quant.h

class MoeRunner {
public:
    MoeRunner(ExecServices svc, GemmRouter& gemm) : svc_(svc), gemm_(gemm) {}
    MoeRunner(const MoeRunner&) = delete;
    MoeRunner& operator=(const MoeRunner&) = delete;

    // ── Load time (engine) ─────────────────────────────────────────────
    // Throws when a MoE layer's NVFP4 experts are host-resident and nothing
    // can serve them from there. Call after pre_dequant_weights(): needs
    // Phase 0's promotion and the initialised expert cache.
    void verify_host_expert_placement() const;
    // Builds the device-driven expert cache over the host-resident NVFP4 layers
    // (device expert cache); no-op when the pool or the mapped pinned slabs are missing.
    // Returns true when every MoE layer whose experts stay on the host is served by it (a
    // captured decode step then replays correctly); the engine demotes graphs otherwise.
    [[nodiscard]] bool init_device_expert_cache();
    [[nodiscard]] bool device_expert_cache_covers_host_layers() const;
    // tiered: a MoE layer served from the host expert tier (decode rows run one at a time there). in_place:
    // every cached layer holds all its experts (DeviceExpertCache::stages_in_place), false without one.
    struct ExpertCacheLayout {
        bool tiered = false;
        bool in_place = false;
    };
    [[nodiscard]] ExpertCacheLayout device_expert_cache_layout() const;
    // Rows a captured verify chunk may carry when every MoE layer is host-resident NVFP4 served
    // per row by the device expert cache (the captured decode path); 0 = not that layout.
    // kHostDecodeRowsMax otherwise. Walks every expert of every layer (30 us on Qwen4-35B-A3B).
    static constexpr int kHostDecodeRowsMax = 8;
    int moe_host_rows_capture_max() const;
    // True when MoE prefill will run the legacy host-args fallback (no grouped
    // NVFP4 workspace, e.g. GGUF Q*_K MoE). That path reads routing on
    // the host (D2H+sync) and throws under active capture, so the scheduler
    // must not attempt prefill-graph capture at all (#874).
    [[nodiscard]] bool moe_prefill_uncapturable() const;
    // F16 experts (BF16 checkpoints): every M > 1 MoE forward, batched decode included, runs the
    // host-args legacy path, so decode graphs for 2+ sequences are never attempted (B-170).
    [[nodiscard]] bool moe_batch_decode_uncapturable() const;
    // Host-expert LRU cache as sized (0 without one).
    size_t expert_cache_bytes() const {
        return static_cast<size_t>(svc_.expert_cache.n_slots_) * svc_.expert_cache.slot_size_;
    }
    int expert_cache_slots_per_layer() const { return svc_.expert_cache.slots_per_layer_; }
    int64_t expert_cache_misses() const { return svc_.expert_cache.misses_; }
    void free_shexp_overlap_();

    // ── Forward (GraphExecutor::run_ffn_phase_, forward_logits) ───────
    void run_moe_ffn(int layer, cudaStream_t stream);
    void join_expert_prefetch_(cudaStream_t stream);  // waits for an unconsumed prefetch

    // ── Expert imbalance (/metrics, destructor histogram) ─────────────
    // Per-layer expert imbalance, readable while serving (#1548). peak = worst
    // max(M_e) on that layer; mean_max = average per-launch maxima; mean_rows
    // = average rows per expert per launch. mean_max/mean_rows says whether a
    // layer is padding-bound (grouped GEMM pads every expert to one M tile).
    struct MoeImbalance {
        uint32_t peak_max = 0;
        double mean_max = 0.0;
        double mean_rows = 0.0;
        uint32_t launches = 0;
    };
    std::vector<MoeImbalance> moe_imbalance() const;
    // The accumulator moe_imbalance() reads, for the per-step metrics snapshot (C-13); null until
    // the first MoE prefill allocates it. read_moe_imbalance: one D2H, any thread, buffer alive.
    struct MoeImbalanceSource {
        const unsigned int* acc = nullptr;
        int layers = 0, experts = 0;
    };
    MoeImbalanceSource moe_imbalance_source() const {
        return {svc_.moe.imb_acc.get(), svc_.moe.imb_layers, svc_.moe.imb_experts};
    }
    static std::vector<MoeImbalance> read_moe_imbalance(const MoeImbalanceSource& src);
    // Writes and releases the expert histogram, then the per-token trace (diagnostics.moe_expert_*).
    // ~GraphExecutor calls it, so it covers the whole process (moe_runner_diagnostics.cpp).
    void dump_moe_expert_diagnostics();

private:
    // ── run_moe_ffn phases (moe_runner.cu) ────────────────────────────
    // MoE forward-pass phase helpers. The per-call locals live in the
    // MoeFfnContext struct (exec/moe_ffn_context.h).
    void moe_ffn_phase2_state_and_norm_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    void moe_ffn_phase3_route_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    void moe_ffn_phase7_scatter_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // [calibration]: pooled expert-input statistic plus one down-input statistic per expert.
    void calibrate_moe_experts_(int layer, cudaStream_t stream, const MoeFfnContext& ctx);
    void moe_ffn_phase8_post_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Gemma-4 FP16 router input (scatter_out scratch); skipped when fp32_post_attn_fused_ wrote it.
    Tensor moe_router_in_fp16_(const TransformerLayer& ly, const MoeFfnContext& ctx, cudaStream_t stream);
    // Phase 8 without fp32_tail_fused_: sanitize, branch post-norms, shared FFN, residual.
    void moe_ffn_phase8_unfused_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Cheap precondition mirror for the device-args fast path, read upstream
    // of moe_gather to skip the gather when the path is guaranteed to fire (it
    // reads ctx.no via sorted_token_ids and doesn't need the gathered
    // intermediate). A mismatch costs at most one wasted gather, never wrong output.
    [[nodiscard]] bool moe_grouped_will_use_device_args_(int layer, const MoeFfnContext& ctx) const;
    [[nodiscard]] bool moe_skip_gather_(int layer, const MoeFfnContext& ctx) const;

    // ── Routing (moe_runner_batch.cu, moe_runner_decode_overlap.cpp) ──
    // Computes MoE routing: gate logits (FP32 router fast-path for Gemma-4
    // already done by caller, signaled via fp32_gate_logits_ready) + topk
    // gating + per-expert weight scaling (Nemotron, Gemma-4). Caller passes
    // pre-normalized router_in if !fp32_gate_logits_ready. Decode rows of the grouped NVFP4 path: the permute
    // launch also writes route_quant_'s gate/up quantize (moe_route_quant.h) and sets route_quantized_.
    void compute_moe_routing(int layer, cudaStream_t stream, int n, int d, int ne, int top_k,
                             const Tensor& router_in, bool fp32_gate_logits_ready, bool will_decode_fast,
                             const void* router_bias_ptr, bool use_sigmoid, bool norm_weights,
                             MoeRoutingOwned& routing);
    // Top-k of the router logits; a softmax decode row bound for stage_dev_experts_ launches nothing:
    // the resolve kernel routes it (pending_route_, consumed there).
    void run_topk_or_defer_(int layer, const Tensor& logits, int top_k, bool sigmoid, bool normalize,
                            const void* score_bias, MoeGroupLimit grp, bool decode_fast,
                            MoeRoutingOwned& routing, cudaStream_t stream, bool unsorted = false);
    [[nodiscard]] bool defer_topk_to_resolve_(int layer, const Tensor& logits, int top_k, bool sigmoid,
                                              const void* score_bias, MoeGroupLimit grp, bool decode_fast,
                                              bool unsorted);

    // ── Prefill paths (moe_runner_prefill.cpp, _grouped.cpp, _legacy.cpp) ──
    // NVFP4→FP16 batch dequant fallback (when the grouped NVFP4
    // GEMM can't fire). Predicate is checked internally; returns true if the
    // path ran.
    [[nodiscard]] bool try_run_moe_nvfp4_dequant_batch_prefill_(int layer, cudaStream_t stream,
                                                                MoeFfnContext& ctx);
    // Legacy MoE prefill path (D2H-sync + serial / batched-dequant /
    // pre-cached-FP16 dispatch). Unconditional — caller selects when no
    // other path matched.
    void run_moe_legacy_fallback_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Own grouped NVFP4 GEMM MoE prefill (device-args / smallM / legacy host-args
    // sub-variants). Predicate is checked
    // internally; returns true if the path ran.
    [[nodiscard]] bool try_run_moe_grouped_nvfp4_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Fused Q6_K prefill MoE path: reads Q6_K weights directly, no FP16
    // dequant scratch. TC variant uses gather-free sorted_token_ids
    // indirection; scalar variant materializes the gathered buffer. Fills
    // moe_.expert_{gate,up,swiglu,down}; true when the path was taken.
    [[nodiscard]] bool try_run_moe_q6k_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                               int expanded, bool non_gated_experts, QType up_qtype,
                                               const MoeRoutingResult& routing, const Tensor& no);
    // Fused Q4_K prefill: reads Q4_K weights directly, FP16 activations from
    // L1/L2 cache. Same interface as Q6_K but with Q4_K dequant logic.
    [[nodiscard]] bool try_run_moe_q4k_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                               int expanded, bool non_gated_experts, QType up_qtype,
                                               const MoeRoutingResult& routing, const Tensor& no);
    // Gemma-4 ggml MMVQ per-token prefill: FP16 batch dequant + gemm_moe_batched
    // per projection (one cuBLASLt batch per expert M; dequants all experts in one
    // shot). One D2H sync per layer for offsets (unavoidable for the grouped
    // GEMM API). Falls through to scatter; true when the path was taken.
    [[nodiscard]] bool try_run_moe_fp16_batch_prefill(int layer, cudaStream_t stream, int n, int d, int eff,
                                                      int ne, int expanded, bool non_gated_experts,
                                                      QType up_qtype, const MoeRoutingResult& routing);
    // FP8 batch prefill: Q6_K → FP8 dequant, per-expert FP16→FP8 quantize,
    // cuBLAS FP8 grouped GEMM → FP16. Falls back to FP16 batch when scales
    // unavailable. Used when FP16 batch buffer can't fit but FP8 can.
    [[nodiscard]] bool try_run_moe_fp8_batch_prefill(int layer, cudaStream_t stream, int n, int d, int eff,
                                                     int ne, int expanded, bool non_gated_experts,
                                                     QType up_qtype, const MoeRoutingResult& routing);

    // ── Decode (moe_runner_decode.cu, moe_runner_nvfp4_host.cu) ───────
    // MoE decode fast-path (n=1, device-resident packed experts): dispatches
    // all top_k experts in a single kernel per projection (NVFP4 and dp4a/FP16
    // sub-paths handled internally). Sets residual_fused=true when the
    // weighted sum fused the residual add (no shared expert active).
    void run_moe_decode_fast(const MoeDecodeFastArgs& a);
    // Host-resident NVFP4 experts, 2..kHostDecodeRowsMax rows: one resolve + gather + GEMV set for all
    // rows on the device expert cache, else each row through the n == 1 path
    // (moe_runner_nvfp4_host.cu).
    [[nodiscard]] bool host_decode_rows_ok_(int layer, int n, int top_k) const;
    void run_moe_decode_rows_host_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Decode step for a layer whose NVFP4 experts live on host: stages the routed experts of n_rows
    // rows (n_rows > 1: device expert cache only) into the LRU cache's slot pool, runs fused NVFP4 GEMVs
    // against it. Called only when run_moe_decode_fast's dispatch predicate
    // (nvfp4_expert_offload.h) confirms every precondition holds.
    void run_moe_decode_nvfp4_host(const MoeDecodeNvfp4HostArgs& a);

    // ── Shared expert and its overlap (moe_runner_decode.cu, moe_runner_decode_overlap.cpp) ──
    // Optional shared expert (parallel dense FFN), called from run_moe_ffn
    // after routed experts wrote into h. Reads `no` (post-norm), adds its
    // result into `h` via elementwise_add. No-op when ly.w_up_shared is null
    // or the runtime opt-out is set.
    void run_shared_expert_ffn(int layer, cudaStream_t stream, int n, int d, float eps, const Tensor& no,
                               Tensor& h);
    // Shared expert up to its gated down output in the given [n, eff] / [n, d] scratch, no add.
    Tensor shared_expert_core_(int layer, cudaStream_t stream, int n, int d, float eps, const Tensor& no,
                               void* gate_buf, void* up_buf, void* act_buf, void* down_buf, bool raw = false);
    // Shared-expert overlap: fork runs the shared expert
    // on shexp_overlap_.stream; join waits for it and does the add. False = not forked.
    void init_shexp_overlap_();
    [[nodiscard]] bool fork_shared_expert_(int layer, cudaStream_t stream, int d, const Tensor& no);
    [[nodiscard]] bool join_shared_expert_(cudaStream_t stream, int n, int d, Tensor& h);
    // Decode rows (1 < n <= kMoeNvfp4DecodeRows) of a host-expert layer read in place, F16 shared expert:
    // forks after the router GEMM (the last cuBLAS call before phase 8). False = not forked.
    [[nodiscard]] bool fork_staged_shared_expert_(int layer, cudaStream_t stream, int n, int d,
                                                  const Tensor& no);
    // A cuBLAS GEMM on the main stream after a fork waits for the side stream: both use the one cuBLASLt
    // workspace (compute/gemm.cpp s_workspace), split-K partials included.
    void wait_shared_expert_(cudaStream_t stream) const;

    // ── Device expert cache gather overlap and prefetch (moe_runner_decode_overlap.cpp) ──
    void init_gather_overlap_();  // expert gather overlap, expert prefetch
    // Layer + 1's routing from layer's MoE input x (Qwen4Exp with the hc-norm router input: the hc
    // streams normed for layer + 1); true = its prefetch resolve runs on pf_stream.
    [[nodiscard]] bool predict_next_experts_(int layer, const void* x, cudaStream_t stream);
    // Device expert cache staging of n_rows rows; true = the gather runs on gather_overlap_.stream and
    // the GEMVs of entries that missed wait on gather_overlap_.gathered (moe_.entry_miss() flags them).
    [[nodiscard]] bool stage_dev_experts_(int layer, const int32_t* expert_indices, int top_k, int n_rows,
                                          bool non_gated_experts, size_t* ms_off, const void* x,
                                          cudaStream_t stream);

    // ── Host-resident NVFP4 prefill staging (moe_runner_nvfp4_host.cu) ──
    // Stages every expert of one host-resident NVFP4 layer into
    // moe_.layer_stage_buf, so prefill reads them from device memory instead
    // of two H2D per expert. Fills `out` with one view per projection; true when at least one was staged.
    [[nodiscard]] bool stage_nvfp4_layer_(int layer, cudaStream_t stream, const int32_t* expert_offsets,
                                          StagedProj out[kExpertProjCount]);
    // Builds a grouped-GEMM device-args view over a layer staged by
    // stage_nvfp4_layer_, so a host-resident layer dispatches like a
    // device-resident one. False when the layer was not staged, a projection
    // could not build its SfAtom view, or the opt-in is off.
    [[nodiscard]] bool build_staged_device_args_(const MoeFfnContext& ctx, bool non_gated,
                                                 MoEWorkspace::PerLayerNvfp4DeviceArgsCache& out) const;
    // Stage a host-resident layer (once per MoE call, carried on ctx) and say
    // whether the staged copy can carry the grouped NVFP4 prefill.
    [[nodiscard]] bool stage_layer_for_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Chunked staging: experts [e0, e0 + n) of p0 into slot 0 and p1 (-1 = none) into slot 1,
    // SfAtom view and the per-expert pointer entries [e0, e0 + n) of each projection filled.
    [[nodiscard]] bool stage_nvfp4_block_(int layer, int e0, int n, int p0, int p1,
                                          const int32_t* expert_offsets, cudaStream_t stream);
    // The chunked grouped NVFP4 prefill of a staged-in-blocks host layer: gemm(proj, e0, n) per block,
    // act_quantize between the gate+up and the down pass. False on any stage or GEMM failure. decode_rows
    // (decode rows of a layer read in place, plain scales staged for all three projections): true = done.
    [[nodiscard]] bool run_staged_blocks_(int layer, cudaStream_t stream, const MoeFfnContext& ctx,
                                          const std::function<bool(ExpertProj, int, int)>& gemm,
                                          const std::function<void()>& act_quantize,
                                          const std::function<bool()>& decode_rows = {});
    // Staging tables uploaded once: B / SFB pointers per layout span, the alpha row per layer.
    void stage_ptrs_(int p, int e0, int n, const char* packed, size_t pb, const char* sf, size_t sfe,
                     cudaStream_t stream);
    float* stage_alpha_row_(int layer, cudaStream_t stream);

    ExecServices svc_;
    GemmRouter& gemm_;
    struct ShexpOverlap {
        CudaStream stream;
        CudaEvent fork;
        CudaEvent join;
        DeviceOwned<char> buf;  // gate | up | act ([eff] each) | down ([d]), compute dtype
        int eff = 0;
        int d = 0;
        int rows = 0;          // row capacity of each buf block
        bool pending = false;  // forked, phase 8 has not joined yet
        // The [rows, d] down block (FP16) behind gate | up | act.
        [[nodiscard]] char* down() const {
            return buf.get() + (3 * static_cast<size_t>(rows) * eff * sizeof(uint16_t));
        }
    } shexp_overlap_;
    MoeTailRows tail_rows_;  // host decode rows: weighted sum deferred to phase 8 (moe_decode_args.h)
    // Expert gather overlap: the miss gather on its own stream, the hit GEMVs beside it.
    struct GatherOverlap {
        CudaStream stream;
        CudaEvent resolved;
        CudaEvent gathered;
        // Expert prefetch: predict + prefetch resolve on pf_stream, the prefetch gather on `stream`.
        CudaStream pf_stream;
        CudaEvent pf_fork, pf_read, pf_ready, pf_gathered;
        int pf_layer = -1;     // layer whose prefetch is in flight
        VramOwned<char> pf_x;  // [d_model] FP16, hc-norm router input (Qwen4Exp)
    } gather_overlap_;
    DevRouteTopk pending_route_{};
    // Phase 3 -> compute_moe_routing: the gate/up quantize of the grouped NVFP4 decode rows (null = none);
    // route_quantized_ = the permute launch wrote it (phase 3 copies it into MoeFfnContext).
    const MoeRouteQuantOut* route_quant_ = nullptr;
    bool route_quantized_ = false;
    // Phase 3, this call only: host-expert decode rows read only expert_indices / weights (2-8 rows, spec
    // verify), so the top-k skips the sort, the permute and moe_imbalance_kernel (3.3 us per layer).
    bool route_rows_unsorted_ = false;
    bool route_verify_rows_ =
        false;  // phase 3 -> compute_moe_routing: spec verify rows (GemmMode::spec_verify)
};

}  // namespace imp
