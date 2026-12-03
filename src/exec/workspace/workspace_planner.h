#pragma once

// Workspace planning (B-173 step 9): carves the shared arena into the per-phase views, takes the gemm_nvfp4
// dequant workspace, and answers what the allocated attention scratch serves. Held by value in GraphExecutor
// (workspace()); reads executor state through ExecServices, no back-pointer. Not part of Workspace
// (exec/workspace.h): that arena is bound before ExecServices, this class reads components declared after it.

#include "exec/exec_services.h"
#include "memory/view_or_owned.h"

#include <cstddef>

namespace imp {

class AttentionRunner;  // exec/attention/attention_runner.h: the S-matrix cap
class MoeRunner;        // exec/moe/moe_runner.h: the per-row device expert cache capture bound
class Workspace;

class WorkspacePlanner {
public:
    WorkspacePlanner(ExecServices svc, const AttentionRunner& attention, const MoeRunner& moe)
        : svc_(svc), attention_(attention), moe_(moe) {}
    WorkspacePlanner(const WorkspacePlanner&) = delete;
    WorkspacePlanner& operator=(const WorkspacePlanner&) = delete;

    // ── Arena (workspace_planner.cpp) ─────────────────────────────────
    // The shared/persistent arena GraphExecutor owns: resize, held bytes, graph generation.
    Workspace& arena() const noexcept { return svc_.ws; }
    // Estimated GPU memory needed by GraphExecutor::allocate_workspaces(), used by Engine for
    // the expert upload reserve. The S-matrix term is included only when the
    // allocator would actually build one (#943): FA2-served configs skip it, so
    // charging it here would hold phantom headroom out of the cache/KV planners.
    [[nodiscard]] size_t workspace_estimate() const;
    // Per-phase views into the shared arena (pure pointer arithmetic, no allocation), carved for
    // max_tokens rows before the phase runs: dense FFN, MoE (svc_.moe), SSM / GDN (svc_.ssm_*).
    void configure_ffn_workspace(int max_tokens);
    void configure_moe_workspace(int max_tokens);
    void configure_ssm_workspace(int max_tokens);

    // ── gemm_nvfp4 dequant workspace (workspace_planner.cpp) ──────────
    // Allocates the gemm_nvfp4 dequant workspace sized to the max NVFP4 weight.
    // Must run AFTER pre_dequant_weights(). Skips if no NVFP4 weights exist or
    // the largest exceeds the 512 MiB sanity cap; the fallback then lazy-cudaMallocs on non-captured streams.
    [[nodiscard]] bool allocate_nvfp4_dequant_workspace();
    void release_nvfp4_dequant_ws();
    // Set when allocate_nvfp4_dequant_workspace() could NOT pre-allocate the
    // M>1 dequant scratch (weight exceeds the cap, or alloc failed). The
    // fallback then lazy-cudaMallocs, illegal inside CUDA graph capture; the
    // scheduler reads this to skip prefill-graph capture.
    [[nodiscard]] bool nvfp4_dequant_uncapturable() const { return nvfp4_dequant_uncapturable_; }

    // ── What the attention scratch serves (workspace_planner_prefill.cpp) ──
    // Attention shapes are uniform when per-layer shape arrays are absent or
    // carry one distinct nonzero value (GDN/Mamba2 hybrids zero non-attention
    // layers). Uniform models are servable by the O(n) FA2/FMHA family; only
    // truly heterogeneous shapes (Gemma-4 dual head_dim 256/512) need the rectangular cuBLAS path.
    [[nodiscard]] bool attn_shapes_uniform() const;
    // True when FP16-QK FA2 serves ALL prefill for this model (uniform shapes,
    // no learned sinks, hd 64/128/256). Shared by the S-matrix allocator skip and
    // workspace_estimate() so the two cannot drift
    // (#943).
    [[nodiscard]] bool fa2_serves_all_prefill() const;
    // Largest prefill chunk at `offset` the chunked-attention dispatch can
    // serve without overflowing the cuBLAS S-matrix: n*(offset+n) <= s_cap^2
    // and n <= s_cap, floored to a kv_bs multiple. O(n) FA2/FMHA-served chunks
    // need no S-matrix and return `desired` unchanged. 0 = even a kv_bs chunk
    // cannot be served; caller must reject the request.
    int max_safe_prefill_chunk(int offset, int desired, int kv_bs) const;
    // Graph-captured verify chunk (#847): the chunked continuation forward is
    // replayable only when FP16-QK FA2 serves EVERY attention layer with
    // device-read lengths: uniform hd=128, no learned sinks, no MLA, no
    // LongRoPE.
    [[nodiscard]] bool chunk_capture_supported() const;

private:
    // Engine-arena take of the dequant workspace: deferred, from the arena, or a direct allocation.
    static void* provide_nvfp4_dequant_ws_(void* self);
    [[nodiscard]] bool acquire_nvfp4_dequant_ws_(size_t covered_bytes);

    ExecServices svc_;
    const AttentionRunner& attention_;
    const MoeRunner& moe_;

    // Pre-allocated dequant scratch for the gemm_nvfp4 fallback (M>1 only): a view of the
    // engine-persistent arena (freed wholesale) or a private allocation (arena closed or short).
    // Set up by allocate_nvfp4_dequant_workspace(); svc_.nvfp4_dequant_ws hands it to gemm_nvfp4 per
    // call (qscratch_.nvfp4_dequant, audit D-9). Lets the fallback run inside CUDA stream capture.
    ViewOrOwned<void> nvfp4_dequant_ws_buf_;
    size_t nvfp4_dequant_ws_size_ = 0;
    // Lazy engine arena: the workspace is taken at the first fallback that needs it
    // (nvfp4_dequant_ws.provide); until then the buffer is null and the size is set.
    bool nvfp4_dequant_ws_deferred_ = false;
    bool nvfp4_dequant_uncapturable_ = false;
};

}  // namespace imp
