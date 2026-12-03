#pragma once

// MoE FFN of the forward pass (B-173 step 6): n == 1 decode fast path, host-resident NVFP4 experts
// (LRU slot pool, device expert cache, prefill staging), shared-expert overlap, expert gather overlap and
// prefetch. Held by value in GraphExecutor (moe_runner()); reads executor state through ExecServices, GEMM
// routing through GemmRouter, no back-pointer. Owns the side streams; the caches stay on GraphExecutor.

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

namespace imp {

class GemmRouter;  // exec/gemm/gemm_router.h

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
    // Any MoE layer served from the host expert tier (decode rows run one at a time there).
    [[nodiscard]] bool device_expert_cache_tiered() const;
    // Rows a captured verify chunk may carry when every MoE layer is host-resident NVFP4 served
    // per row by the device expert cache (the captured decode path); 0 = not that layout.
    int moe_host_rows_capture_max() const;
    // Host-expert LRU cache as sized (0 without one).
    size_t expert_cache_bytes() const {
        return static_cast<size_t>(svc_.expert_cache.n_slots_) * svc_.expert_cache.slot_size_;
    }
    int expert_cache_slots_per_layer() const { return svc_.expert_cache.slots_per_layer_; }
    int64_t expert_cache_misses() const { return svc_.expert_cache.misses_; }
    void free_shexp_overlap_();
    void join_expert_prefetch_(cudaStream_t stream);  // waits for an unconsumed prefetch

    // ── Forward (GraphExecutor::run_moe_ffn) ──────────────────────────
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
    // Top-k of the router logits; a softmax decode row bound for stage_dev_experts_ launches nothing:
    // the resolve kernel routes it (pending_route_, consumed there).
    void run_topk_or_defer_(int layer, const Tensor& logits, int top_k, bool sigmoid, bool normalize,
                            const void* score_bias, MoeGroupLimit grp, bool decode_fast,
                            MoeRoutingOwned& routing, cudaStream_t stream);
    // Optional shared expert (parallel dense FFN), called from run_moe_ffn
    // after routed experts wrote into h. Reads `no` (post-norm), adds its
    // result into `h` via elementwise_add. No-op when ly.w_up_shared is null
    // or the runtime opt-out is set.
    void run_shared_expert_ffn(int layer, cudaStream_t stream, int n, int d, float eps, const Tensor& no,
                               Tensor& h);
    // Shared expert up to its gated down output in the given [n, eff] / [n, d] scratch, no add.
    Tensor shared_expert_core_(int layer, cudaStream_t stream, int n, int d, float eps, const Tensor& no,
                               void* gate_buf, void* up_buf, void* act_buf, void* down_buf, bool raw = false);
    // Shared-expert overlap (moe_runner_decode_overlap.cpp): fork runs the shared expert
    // on shexp_overlap_.stream; join waits for it and does the add. False = not forked.
    [[nodiscard]] bool fork_shared_expert_(int layer, cudaStream_t stream, int d, const Tensor& no);
    // Forked, phase 8 has not joined yet: the fused FP32 tail must not run.
    [[nodiscard]] bool shexp_pending() const { return shexp_overlap_.pending; }

    // ── Host-resident NVFP4 prefill staging (grouped and legacy prefill) ──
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
    // The chunked grouped NVFP4 prefill of a staged-in-blocks host layer: gemm(proj, e0, n) per block,
    // act_quantize between the gate+up and the down pass. False on any stage or GEMM failure.
    [[nodiscard]] bool run_staged_blocks_(int layer, cudaStream_t stream, const MoeFfnContext& ctx,
                                          const std::function<bool(ExpertProj, int, int)>& gemm,
                                          const std::function<void()>& act_quantize);

private:
    void init_shexp_overlap_();
    void init_gather_overlap_();  // expert gather overlap, expert prefetch
    // Layer + 1's routing from layer's MoE input x (Qwen4Exp with the hc-norm router input: the hc
    // streams normed for layer + 1); true = its prefetch resolve runs on pf_stream.
    [[nodiscard]] bool predict_next_experts_(int layer, const void* x, cudaStream_t stream);
    [[nodiscard]] bool join_shared_expert_(cudaStream_t stream, int n, int d, Tensor& h);
    // Device expert cache staging of n_rows rows; true = the gather runs on gather_overlap_.stream and
    // the GEMVs of entries that missed wait on gather_overlap_.gathered (moe_.entry_miss() flags them).
    [[nodiscard]] bool stage_dev_experts_(int layer, const int32_t* expert_indices, int top_k, int n_rows,
                                          bool non_gated_experts, size_t* ms_off, const void* x,
                                          cudaStream_t stream);
    [[nodiscard]] bool defer_topk_to_resolve_(int layer, const Tensor& logits, int top_k, bool sigmoid,
                                              const void* score_bias, MoeGroupLimit grp, bool decode_fast);
    // Decode step for a layer whose NVFP4 experts live on host: stages the routed experts of n_rows
    // rows (n_rows > 1: device expert cache only) into the LRU cache's slot pool, runs fused NVFP4 GEMVs
    // against it. Called only when run_moe_decode_fast's dispatch predicate
    // (nvfp4_expert_offload.h) confirms every precondition holds.
    void run_moe_decode_nvfp4_host(const MoeDecodeNvfp4HostArgs& a);
    // Chunked staging: experts [e0, e0 + n) of p0 into slot 0 and p1 (-1 = none) into slot 1,
    // SfAtom view and the per-expert pointer entries [e0, e0 + n) of each projection filled.
    [[nodiscard]] bool stage_nvfp4_block_(int layer, int e0, int n, int p0, int p1,
                                          const int32_t* expert_offsets, cudaStream_t stream);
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
        bool pending = false;  // forked, phase 8 has not joined yet
    } shexp_overlap_;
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
};

}  // namespace imp
