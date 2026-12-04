#pragma once

// Steering of the forward pass (B-173 step 3): logit lens stash, SAE encode and clamp, control vector add,
// LoRA deltas, DSpark feature tap. Held by value in GraphExecutor (steering()); reads executor state through
// ExecServices, the lens LM head through ExecSampler, no back-pointer. lora / cvec / sae_rows stay on
// GraphExecutor: 4+ clusters read them.

#include "core/tensor.h"
#include "exec/exec_services.h"
#include "exec/sae.h"
#include "exec/steering/lora_batch_device.h"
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
class ExecSampler;       // exec/output/exec_sampler.h: the logit lens readout runs its eval LM-head driver

class ExecSteering {
public:
    ExecSteering(ExecServices svc, ExecSampler& sampler) : svc_(svc), sampler_(sampler) {}
    ExecSteering(const ExecSteering&) = delete;
    ExecSteering& operator=(const ExecSteering&) = delete;

    // ── Logit lens (row 115, exec_steering_logit_lens.cpp) ────────────
    // hidden_ rows the following eager forwards stash after every layer; empty = off.
    void set_lens_rows(std::vector<int> rows);
    // Readout: tier-aware LM head over the stash (ExecSampler::for_each_lm_head_batch_), targets[r] = the
    // token row r sampled; out is [layer x row]. False = no stash or no scratch; nothing written.
    [[nodiscard]] bool logit_lens_readout(const std::vector<int32_t>& targets, int top_n,
                                          LogitLensResult& out, cudaStream_t stream);
    void post_layer_taps_(int layer, int n, cudaStream_t stream);  // logit lens rows + feature_tap
    FeatureTap feature_tap;  // exec/sae.h; feature_tap_configure() sets it

    // ── DoLa (core/dola.h, exec_steering_dola.cpp) ─────────────────
    // Rows of the following eager forwards whose residual is stashed at their candidate indices (HF
    // hidden_states: 0 = embedding output, l = after layer l-1); empty = off. False = no scratch, DoLa off.
    struct DolaRow {
        int row = 0;        // hidden_ row stashed
        int logit_row = 0;  // its row in the logits dola_apply edits
        std::vector<int> layers;
        bool layer_norm = false;
    };
    [[nodiscard]] bool set_dola_rows(std::vector<DolaRow> rows);
    // Replaces each armed row of logits [n x V] (raw final logits) with its contrast before sampling.
    // selected[r] = the chosen candidate layer per armed row, -1 when the readout failed.
    void dola_apply(const Tensor& logits, std::vector<int>& selected, cudaStream_t stream);
    void pre_layer_tap_(int n, cudaStream_t stream);  // DoLa index 0: the embedding output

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
    // The active adapter's (layer, p) delta into y; no-op without an adapter or that pair. Mixed batches
    // (roadmap row 129): every row's own adapter through the gathered kernel pair.
    void lora_on_(int layer, LoraProj p, const void* x, void* y, int n, cudaStream_t stream);

    // ── Mixed-adapter batches (roadmap row 129, lora_batch_device.h) ──
    // active() once RequestSteering armed it (server.lora_batch_adapters > 1, first load); then svc_.lora
    // is the union view and lora_on_ reads per-row slots.
    [[nodiscard]] LoraBatchDevice& lora_batch() { return lora_batch_; }
    [[nodiscard]] const LoraBatchDevice& lora_batch() const { return lora_batch_; }
    // After attach / detach: svc_.lora = the union view (nullptr when nothing is attached).
    void lora_batch_sync();
    // forward_logits entry: are this forward's rows bound on `stream`? Decides the forward's deltas.
    void lora_forward_begin_(int n, cudaStream_t stream);

private:
    void wire_inkling_lora_();  // InklingRuntime::lora = the active adapter + its scratch planes
    void dola_tap_(int index, int n, cudaStream_t stream);  // stash rows whose candidates hold `index`

    ExecServices svc_;
    ExecSampler& sampler_;
    DeviceOwned<void> lora_scratch_;  // fp32[kLoraRowsMax*max_rank] + fp16[max_tokens*max_rank]
    size_t lora_scratch_sz_ = 0;
    LoraBatchDevice lora_batch_;
    bool lora_rows_ok_ = false;  // this forward's rows are bound (mixed batches)
    float cvec_scale_ = 0.0f;
    std::vector<int> lens_rows_;  // logit lens: rows stashed per layer, [layer x rows x d_model] FP16
    int lens_layers_ = 0;         // layers stashed since set_lens_rows
    VramOwned<char> lens_scratch_;
    size_t lens_scratch_bytes_ = 0;
    std::vector<DolaRow> dola_rows_;  // DoLa: stash slot of (row r, candidate k) = dola_base_[r] + k
    std::vector<int> dola_base_;
    VramOwned<char> dola_scratch_;  // stash FP16 | premature FP32 | final copies FP32 | head backup | work
    size_t dola_scratch_bytes_ = 0;
    const SaeDevice* sae_ = nullptr;
    int sae_n_readout_ = 0;
    bool sae_ran_ = false;
    std::vector<int32_t> sae_h_int_;  // host mirror of sae_idx_: rows | readout slot | clamp offsets | ids
    std::vector<float> sae_h_vals_;
    VramOwned<float> sae_x_, sae_acts_, sae_vals_, sae_out_;  // out: [readout, width] acts, then err pairs
    VramOwned<int32_t> sae_idx_;
};

}  // namespace imp
