#pragma once

// Per-layer extras of the forward pass (B-173 step 7): Qwen4Exp PLE, Gemma-4 E-variant per-layer inputs and
// KV-share rows, Looped Qwen3.8 pass hooks, the Inkling2-Loop branch. Held by value in GraphExecutor
// (layer_extras()); reads executor state through ExecServices, the LM head through GemmRouter, no
// back-pointer. GraphExecutor keeps gpli_, looped_ and inkling_: attention and GEMM routing read them.

#include "core/cuda_raii.h"
#include "core/tensor.h"
#include "exec/exec_services.h"
#include "exec/inference_state.h"
#include "memory/device_owned.h"
#include "memory/host_pinned.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace imp {

class GemmRouter;  // exec/gemm/gemm_router.h: the FP8 LM head of the Inkling lookahead
class InklingSlab;
struct LoopedFolded;

class LayerExtras {
public:
    LayerExtras(ExecServices svc, GemmRouter& gemm) : svc_(svc), gemm_(gemm) {}
    LayerExtras(const LayerExtras&) = delete;
    LayerExtras& operator=(const LayerExtras&) = delete;

    // ── Qwen4Exp PLE (layer_extras_ple.cpp) ───────────────────────────
    // Adds the n-gram block's output to the hc streams before the layer's attention hyper-connection.
    // No-op family without model->ngram_table().
    [[nodiscard]] bool ple_alloc_(int max_tokens);
    void ple_free_();
    void ple_run_(const InferenceState& state, int layer, int n, cudaStream_t stream);
    // Forward start, unstaged forward: queues the token-id readback ple_run_ needs, so layer 1 waits on
    // an event instead of draining the stream behind layer 0. No-op without PLE or with staged rows.
    void ple_readback_begin_(const InferenceState& state, int n, cudaStream_t stream);
    // ids[0, n) then the first position: the queued readback, else a copy + stream sync.
    const int32_t* ple_readback_wait_(const InferenceState& state, int n, cudaStream_t stream,
                                      std::vector<int32_t>& fallback);
    // The PLE half of GraphExecutor::prepare_decode_step_host: false without PLE or on a shape it does not
    // serve, else the rows are staged (ple_prepare_host_).
    [[nodiscard]] bool ple_stage_decode_step(const int32_t* ids, int n, int n_seq, const int32_t* ple_ctx,
                                             cudaStream_t stream);
    // Ragged prefill: member s owns rows [h_offsets[s], h_offsets[s+1]) of ids, ple_ctx [n_seq][ctx] its
    // context at its first row. False without PLE or past the staging rows.
    [[nodiscard]] bool ple_stage_ragged(const int32_t* ids, const int* h_offsets, int n_seq,
                                        const int32_t* ple_ctx, cudaStream_t stream);
    // Batched decode on the device table (NGramTable::device_table): flips once, at the first call after
    // the copy completed; true = it flipped now and the caller re-captures the forward graphs (their PLE
    // block changes). Engine thread only.
    [[nodiscard]] bool ple_device_poll(cudaStream_t stream);
    [[nodiscard]] bool ple_device_live() const { return ple_device_live_; }
    // Per-step batched decode on the device table: uploads each row's context [n_seq][ctx] for the
    // forward's gather. False without the device table or past the context rows.
    [[nodiscard]] bool ple_stage_decode_ctx(const int32_t* ple_ctx, int n_seq, cudaStream_t stream);
    // Tokens of n-gram context per PLE row (ngram_size - 1), 0 without PLE.
    int ple_context_len() const;
    std::vector<int32_t>& ngram_step_scratch() { return ple_step_ctx_; }  // [n_seq][ctx], engine-filled

    // ── Gemma-4 E-variant (layer_extras_gemma_pli.cpp), no-ops without PLE / KV sharing ──
    [[nodiscard]] bool gemma_pli_alloc_(int max_tokens);
    void gemma_pli_free_();
    void pli_inputs_run_(const InferenceState& state, int n, cudaStream_t stream);
    void pli_layer_run_(int layer, int n, cudaStream_t stream);

    // ── Looped Qwen3.8 (layer_extras_looped.cpp, model/looped_adapter.h) ──
    // Uploads the folded entries / mixers and the pass buffers after the model's layer list expanded, and
    // rebuilds the recurrent slot map for it. Init only.
    [[nodiscard]] bool looped_install(const LoopedFolded& f, cudaStream_t stream, std::string* why);
    // Looped hooks before executed layer `layer`: anchor save, pass entry, cross-pass mixer, LoopCD.
    void looped_before_layer_(int layer, int n, cudaStream_t stream);

    // ── Inkling2-Loop (layer_extras_inkling.cu) ───────────────────────
    void set_inkling_lookahead(bool on) { inkling_lookahead_ = on; }
    // The engine's per-slot recurrent slab (Engine::inkling_slab_), set before allocate_workspaces().
    void set_inkling_slab(InklingSlab* slab) { inkling_slab_ = slab; }
    [[nodiscard]] bool inkling_lookahead() const { return inkling_lookahead_; }
    InklingSlab* inkling_slab() const { return inkling_slab_; }
    // Inkling2-Loop runs all its layers here and returns 0, else n_layers.
    int run_inkling_(const InferenceState& state, Tensor& h, int n, cudaStream_t stream);
    // Draft weights and contexts of the decode lookahead, once, at init: after Phase 4 built the FP8 LM
    // head and the engine bound the KV pool (InklingServing::attach_pool). No-op for other arches.
    void inkling_attach_draft(cudaStream_t stream);

private:
    // Host half of the PLE for one chunk: n-gram hash, table gather into pinned staging, H2D
    // into ple_emb_dev_. n_seq sequences of n/n_seq rows (h_offsets null) or of the rows
    // [h_offsets[s], h_offsets[s+1]), ctx [n_seq][ngram_size-1] their contexts. Stateless; outside any
    // graph capture.
    void ple_prepare_host_(const int32_t* ids, int n, int n_seq, const int32_t* ctx, cudaStream_t stream,
                           const int* h_offsets = nullptr);
    // Unstaged single-sequence chunk: readback, n-gram context from the history, conv reset at position 0.
    void ple_stage_eager_(const InferenceState& state, int n, void* conv_state, cudaStream_t stream);
    // Ragged prefill: the dilated conv per member over [h_seq_offsets[s], h_seq_offsets[s+1]) and its slot.
    void ple_conv_ragged_(const InferenceState& state, const Tensor& gv, const Tensor& gvn, Tensor& hw,
                          const Tensor& w, int channels, int kernel, cudaStream_t stream);
    // Lookahead: one head pass for a stored call's rows; a decode step copies its row in
    // GemmRouter::lm_head_fp8_ (gemm_router_lm_head.cpp).
    void inkling_look_logits_(int slot, cudaStream_t stream);

    ExecServices svc_;
    GemmRouter& gemm_;
    // Qwen4Exp PLE: pinned staging for the gathered n-gram rows, the n-gram id scratch. Sequence state
    // (conv rows) is the SSM slab tail per slot.
    PinnedBuffer ple_host_;          // [max_tokens, d] raw E4M3 bytes of the gathered rows
    PinnedBuffer ple_readback_;      // token ids + first position of the chunk, D2H per forward
    Tensor ple_emb_dev_;             // [max_tokens, d] FP16, the gathered rows on the device
    DeviceOwned<void> ple_emb_buf_;  // I5: the allocation behind ple_emb_dev_, ple_raw_dev_, ple_lut_dev_
    uint8_t* ple_raw_dev_ = nullptr;   // [max_tokens, d] E4M3 bytes, H2D target
    uint16_t* ple_lut_dev_ = nullptr;  // [256] ngram_fp8_to_half(b, scale)
    int32_t* ple_ctx_dev_ = nullptr;   // [max_tokens, ctx] device-gather contexts, advanced by the gather
    int ple_ctx_rows_ = 0;
    bool ple_device_live_ = false;
    std::array<uint16_t, 256> ple_lut_host_{};
    bool ple_lut_uploaded_ = false;
    std::vector<int64_t> ple_ids_;
    std::vector<int32_t> ple_step_ctx_;
    CudaEvent ple_h2d_done_;
    CudaEvent ple_rb_done_;     // the readback ple_readback_begin_ queued
    int ple_rb_pending_n_ = 0;  // rows of that readback, 0 = none queued
    bool inkling_lookahead_ = true;
    InklingSlab* inkling_slab_ = nullptr;  // not owned: the engine's
};

}  // namespace imp
