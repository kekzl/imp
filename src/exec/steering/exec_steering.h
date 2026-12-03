#pragma once

// Steering of the forward pass (B-173 step 3): logit lens stash, SAE encode and clamp, control vector add,
// LoRA deltas, DSpark feature tap. Held by value in GraphExecutor (steering()); reads executor state through
// ExecServices, no back-pointer. lora / cvec / sae_rows stay on GraphExecutor: 4+ clusters read them.

#include "core/tensor.h"
#include "exec/exec_services.h"
#include "exec/sae.h"
#include "memory/device_owned.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace imp {

class LoraAdapter;
struct LoraWeights;
enum class LoraProj : uint8_t;
struct ControlVectorDevice;
struct LogitLensResult;  // exec/logit_lens.h

// One logit lens readout (exec_steering_logit_lens.cpp): the stash as FP16 rows [n x d_model] and the
// per-row device outputs behind it; GraphExecutor::logit_lens_readout runs the LM head in between.
struct LensReadout {
    Tensor rows;
    int n = 0;
    int top_n = 0;
    int32_t* d_tgt = nullptr;
    float* d_lp = nullptr;
    int32_t* d_rank = nullptr;
    float* d_ent = nullptr;
    int32_t* d_top_ids = nullptr;
    float* d_top_lp = nullptr;
};

class ExecSteering {
public:
    explicit ExecSteering(ExecServices svc) : svc_(svc) {}
    ExecSteering(const ExecSteering&) = delete;
    ExecSteering& operator=(const ExecSteering&) = delete;

    // ── Logit lens (row 115, exec_steering_logit_lens.cpp) ────────────
    // hidden_ rows the following eager forwards stash after every layer; empty = off.
    void set_lens_rows(std::vector<int> rows);
    // Readout, part 1: false = no stash or no scratch, nothing written; else rd and the targets upload.
    [[nodiscard]] bool lens_readout_begin(const std::vector<int32_t>& targets, int top_n, LensReadout& rd,
                                          cudaStream_t stream);
    // Readout, part 2 after the LM head filled rd: D2H into out, then a stream sync.
    [[nodiscard]] bool lens_readout_end(const LensReadout& rd, LogitLensResult& out, cudaStream_t stream);
    void post_layer_taps_(int layer, int n, cudaStream_t stream);  // logit lens rows + feature_tap
    FeatureTap feature_tap;  // exec/sae.h; feature_tap_configure() sets it

    // ── SAE (row 116, exec/sae.h, exec_steering_sae.cu) ───────────────
    // set_sae at load; set_sae_rows arms the next eager forwards (empty = off); sae_readout = the readout
    // rows of the last forward, false = none.
    void set_sae(const SaeDevice* sae) { sae_ = sae; }
    [[nodiscard]] const SaeDevice* sae() const { return sae_; }
    void set_sae_rows(std::vector<SaeRowSpec> rows, cudaStream_t stream);
    [[nodiscard]] bool sae_readout(SaeReadout& out, cudaStream_t stream);
    [[nodiscard]] bool sae_armed() const { return !svc_.sae_rows.empty(); }
    void sae_apply_(int n, cudaStream_t stream);

    // ── Control vector (row 114, exec_steering_control_vector.cu) ─────
    // h += scale * v_l after layer l on every forward; nullptr = off. Caller (Engine) invalidates captured
    // graphs around a change: the pointer and scale are kernel arguments.
    void set_control_vector(const ControlVectorDevice* cv, float scale);
    void control_vector_add_(int layer, int n, cudaStream_t stream);

    // ── LoRA (#522, exec_steering_lora.cpp) ───────────────────────────
    // Activation-path low-rank deltas, no weight patching, works with every quant tier. nullptr = base
    // model. Caller (Engine) must invalidate decode graphs around swaps: the captured graph holds the
    // adapter's kernel launches/pointers.
    void set_lora(const LoraAdapter* adapter);
    [[nodiscard]] const LoraAdapter* lora() const { return svc_.lora; }
    // I2: rank scratch for an adapter of max_rank, sized when it loads so set_lora allocates nothing.
    [[nodiscard]] bool reserve_lora_scratch(int max_rank);
    void release_lora_scratch();  // GraphExecutor::free_buffers
    void lora_delta_(const LoraWeights& w, const void* x, void* y, int n, cudaStream_t stream);
    // The active adapter's (layer, p) delta into y; no-op without an adapter or that pair.
    void lora_on_(int layer, LoraProj p, const void* x, void* y, int n, cudaStream_t stream);

private:
    void wire_inkling_lora_();  // InklingRuntime::lora = the active adapter + its scratch planes

    ExecServices svc_;
    DeviceOwned<void> lora_scratch_;  // fp32[kLoraRowsMax*max_rank] + fp16[max_tokens*max_rank]
    size_t lora_scratch_sz_ = 0;
    float cvec_scale_ = 0.0f;
    std::vector<int> lens_rows_;  // logit lens: rows stashed per layer, [layer x rows x d_model] FP16
    int lens_layers_ = 0;         // layers stashed since set_lens_rows
    VramOwned<char> lens_scratch_;
    size_t lens_scratch_bytes_ = 0;
    const SaeDevice* sae_ = nullptr;
    int sae_n_readout_ = 0;
    bool sae_ran_ = false;
    std::vector<int32_t> sae_h_int_;  // host mirror of sae_idx_: rows | readout slot | clamp offsets | ids
    std::vector<float> sae_h_vals_;
    VramOwned<float> sae_x_, sae_acts_, sae_vals_, sae_out_;  // out: [readout, width] acts, then err pairs
    VramOwned<int32_t> sae_idx_;
};

}  // namespace imp
