#pragma once

// Per-request steering and readouts (B-172 step 2): classifier-free guidance (row 117), control
// vectors (114), SAE (116), logit lens (115), prompt logprobs (#2207), decode-logits diagnostics,
// LoRA adapters (#522, step 9b).
// Held by value in Engine; reaches shared engine state only through EngineServices, never a
// back-pointer. Banned phrases stay on Engine: they rewind the sampler, stop and KV state.

#include "runtime/engine_services.h"
#include "memory/vram_owned.h"
#include "exec/executor_fwd.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace imp {

struct Request;
struct Tensor;
struct ControlVectorDevice;
struct SaeDevice;
class DecodeLogitsDiag;
class LoraAdapter;    // src/lora/lora_adapter.h
struct LoopedEngine;  // runtime/engine_looped.h

class RequestSteering {
public:
    // looped: Engine's Looped adapter (runtime/engine_looped.h); while set it owns the LoRA slot.
    RequestSteering(EngineServices svc, const std::unique_ptr<LoopedEngine>& looped);
    ~RequestSteering();
    RequestSteering(const RequestSteering&) = delete;
    RequestSteering& operator=(const RequestSteering&) = delete;

    // LoRA (#522): activation-path low-rank deltas, compose with every quant tier (no weight
    // patching). load: id >= 1 or 0 on failure; id 0 = base model. select: false on a bad or unloaded
    // id; `changed` = the executor runs another adapter, the caller re-captures graphs and logs.
    int lora_load(const std::string& path);
    [[nodiscard]] bool lora_select(int id, bool& changed);
    [[nodiscard]] bool lora_loaded(int id) const;  // 1..n and not unloaded
    void lora_free(int id);  // the slot stays empty, ids never reused (prefix salt = id)
    int active_lora() const { return active_lora_; }
    // Mixed batches (roadmap row 129, server.lora_batch_adapters > 1, armed at the first load): requests
    // of different adapters share a forward. Then load / free change the forward (the caller re-captures
    // graphs) and select only sets the adapter of requests that name none.
    [[nodiscard]] bool lora_mixed() const;
    // The adapter req runs under: its own in a mixed engine (0 = the selected default), else the active one.
    [[nodiscard]] int lora_id_for(const Request& req) const;

    // Control vectors: id >= 1 or 0 on failure; one active engine-wide. select() returns false on a
    // bad id or scale; `changed` = the forward's add launches differ, so the caller re-captures graphs.
    int control_vector_load(const std::string& path);
    [[nodiscard]] bool control_vector_select(int id, float scale, bool& changed);
    int active_control_vector() const { return active_cvec_; }
    float active_control_vector_scale() const { return active_cvec_scale_; }
    size_t control_vector_salt() const;  // prefix-cache salt: steered KV never serves an unsteered prompt
    // A LoRA adapter, control vector or SAE was loaded: prefix salts carry ids of this process, so the
    // persistent prefix cache (runtime/prefix_persist/) must not write the blocks.
    [[nodiscard]] bool process_local_salts() const {
        return !lora_adapters_.empty() || !control_vectors_.empty() || sae_ != nullptr;
    }

    // SAE: one Gemma Scope layout dir per engine; width, 0 = refused.
    int sae_load(const std::string& dir);
    [[nodiscard]] bool has_sae() const { return sae_ != nullptr; }

    // Readouts. Decode: arm lens + SAE rows (true = the forward must run eager, diagnostics.profile
    // included). Prefill: the lens arms on the logits chunk, the SAE on every chunk. collect() reads every
    // armed row out after sampling (one entry per output token even on a failed readout) and disarms.
    [[nodiscard]] bool arm_decode(const std::vector<std::shared_ptr<Request>>& rows);
    void arm_prefill_lens(const Request& req, int n_tokens);
    // DoLa (core/dola.h, steering_dola.cpp): arm the last prefill chunk; contrast the armed rows of logits
    // before sampling, then disarm. Decode rows arm inside arm_decode.
    void arm_prefill_dola(Request& req, int n_tokens);
    // add_request: candidates against the load (empty = off when the residual stash cannot serve them).
    void dola_admit(Request& req, bool stash_ok) const;
    static void dola_log_finish(const Request& req);  // which premature layer, steps per layer
    void dola_apply_rows(const Tensor& logits, cudaStream_t stream);
    void arm_prefill_sae(const Request& req, int n_tokens, bool last_chunk, cudaStream_t stream);
    void collect(const std::vector<std::shared_ptr<Request>>& rows, const std::vector<int32_t>& tokens,
                 cudaStream_t stream);
    // diagnostics.decode_logits_dump / _ref: one teacher-forced decode row.
    void decode_logits_diag(const Request& req, const float* logits, int vocab, int32_t forced);
    // Prompt rows [offset, offset + chunk_len) of the chunk hidden_ holds into req.prompt_lp; synchronizes.
    void prompt_logprobs_chunk(Request& req, int offset, int chunk_len, cudaStream_t stream);

    // Guidance. admit returns req itself (plain request or shadow: schedule it) or the owner's shadow
    // (add_request it, then cfg_hold the owner until the shadow prefilled). tick: owners whose shadow
    // prefilled (schedule) and shadows whose owner ended (end: finish if decoding, else cancel).
    struct CfgTick {
        std::vector<std::shared_ptr<Request>> schedule, end;
    };
    [[nodiscard]] std::shared_ptr<Request> cfg_admit(std::shared_ptr<Request> req);
    void cfg_hold(std::shared_ptr<Request> owner);
    [[nodiscard]] CfgTick cfg_tick();
    void cfg_pair_rows(std::vector<std::shared_ptr<Request>>& rows);
    void cfg_combine_rows(const std::vector<std::shared_ptr<Request>>& rows, const Tensor& logits,
                          cudaStream_t stream) const;
    void cfg_mirror_tokens(const std::vector<std::shared_ptr<Request>>& rows,
                           std::vector<int32_t>& tokens) const;
    void cfg_prefill_logits(Request& req, const Tensor& logits, cudaStream_t stream);
    void cfg_first_token(Request& req);
    // A held owner or live shadow matching `pick`, else null.
    std::shared_ptr<Request> cfg_find(const std::function<bool(const std::shared_ptr<Request>&)>& pick) const;

private:
    EngineServices svc_;
    const std::unique_ptr<LoopedEngine>& looped_;

    std::vector<std::unique_ptr<LoraAdapter>> lora_adapters_;
    int active_lora_ = 0;

    std::vector<std::unique_ptr<ControlVectorDevice>> control_vectors_;
    int active_cvec_ = 0;  // ids never reused: the prefix salt is (id, scale)
    float active_cvec_scale_ = 0.0f;

    std::unique_ptr<SaeDevice> sae_;
    [[nodiscard]] bool sae_arm_decode_(const std::vector<std::shared_ptr<Request>>& rows);
    [[nodiscard]] bool dola_arm_decode_(const std::vector<std::shared_ptr<Request>>& rows);
    std::vector<Request*> dola_reqs_;  // armed rows of the current step, in arming order
    void sae_collect_(const std::vector<std::shared_ptr<Request>>& rows, cudaStream_t stream);
    void lens_collect_(const std::vector<std::shared_ptr<Request>>& rows, const std::vector<int32_t>& tokens,
                       cudaStream_t stream);
    std::unique_ptr<DecodeLogitsDiag> decode_logits_diag_state_;

    // Device scratch sized to the largest chunk: rows x (12 + 8 * top_n) bytes.
    struct PromptLpScratch {
        int rows = 0;
        int top_n = 0;
        VramOwned<int32_t> targets, rank, top_ids;
        VramOwned<float> lp, top_lp;
    } prompt_lp_scratch_;

    std::vector<std::shared_ptr<Request>> cfg_held_, cfg_shadows_;
    VramOwned<float> cfg_scratch_;  // [vocab] the shadow's first-token logits
};

}  // namespace imp
