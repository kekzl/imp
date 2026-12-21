#pragma once

#include "memory/host_pinned.h"
#include "memory/upload_reserve.h"
#include "memory/weight_owned.h"
#include "model/generation_config.h"
#include "model/looped_plan.h"
#include "model/model_config.h"
#include "model/model_profile.h"
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <cuda_runtime.h>

namespace imp {

class WeightUploadLog;
// Vision tower of a multimodal checkpoint; held by Model, not the pipeline, since its
// weights are views into the same mapping and share the model's lifetime. Forward-declared
// so model/ has no header dependency on vision/.
struct VisionModel;
struct Gemma4AudioModel;
struct MtpHead;  // model/mtp_head.h; held by unique_ptr so 208 -> few TUs see it
class NGramTable;
// Held by unique_ptr only; set_tokenizer and ~Model are out of line (model.cpp).
class Tokenizer;

class Model {
public:
    // Defined in model.cpp: the unique_ptr<WeightUploadLog> member needs the
    // complete type for destruction, and weight_snapshot.h stays out of this
    // widely-included header.
    Model();
    ~Model();

    const ModelConfig& config() const { return config_; }

    // Architecture-derived facts (D1). Built once via build_profile() after the
    // layers are loaded, before the engine-init resolvers read them. Read-only
    // everywhere else.
    const ModelProfile& profile() const { return profile_; }
    void build_profile() { profile_ = derive_model_profile(*this, config_); }

    // Sampling/EOS defaults shipped by the model author in
    // generation_config.json (SafeTensors only; empty for GGUF). Sentinel
    // values (<0) mean the field was not present.
    const GenerationConfig& generation_config() const { return generation_config_; }
    // C++23 deducing this: one overload serves const and non-const callers.
    template <typename Self>
    auto&& layer(this Self& self, int i) {
        return self.layers_[i];
    }
    const Tensor& token_embedding() const { return tok_emb_; }
    // Pinned expert slabs (moe.pin_host_experts); the device expert cache maps expert
    // pointers to their device views through these.
    const std::vector<PinnedBuffer>& host_pinned_allocs() const { return host_pinned_allocs_; }
    const Tensor& output_norm() const { return out_norm_; }
    const Tensor& output_proj() const { return out_proj_; }
    // F32 [vocab] row scales of a per-row FP8 checkpoint head (kLmHeadRowScaleTensor), else null.
    const Tensor& output_proj_row_scales() const { return out_proj_row_scales_; }
    const Tensor& hc_mixer_norm() const { return hc_mixer_norm_; }
    const Tensor& hc_mixer_down() const { return hc_mixer_down_; }
    const Tensor& hc_mixer_up() const { return hc_mixer_up_; }
    // Gemma-4 E-variant per-layer inputs: table [pli_vocab, n_layers*pli_dim] (mapped host FP16
    // when pinning succeeds), model projection [n_layers*pli_dim, d], projection norm [pli_dim].
    const Tensor& pli_table() const { return pli_table_; }
    const Tensor& pli_model_proj() const { return pli_model_proj_; }
    const Tensor& pli_proj_norm() const { return pli_proj_norm_; }
    const NGramTable* ngram_table() const { return ngram_table_.get(); }  // Qwen4Exp PLE, else null
    NGramTable* ngram_table_mut() { return ngram_table_.get(); }          // Engine::init: device copy
    // Qwen4Exp PLE conv rows of one sequence: (kernel-1)*ngram_size rows x hc*d FP16. 0 without PLE.
    size_t ple_state_bytes() const;
    int n_layers() const { return static_cast<int>(layers_.size()); }

    // Looped Qwen3.8 (model/looped_adapter.h): the loop plan, set before the resolvers (passes 1 = none).
    void set_loop_plan(const LoopedPlan& p) { loop_plan_ = p; }
    const LoopedPlan* loop_plan() const { return loop_plan_.passes > 1 ? &loop_plan_ : nullptr; }
    // Layers of a kind (attention, else recurrent) the extra passes add while the list is the base one.
    [[nodiscard]] int loop_pending_layers(bool attention) const;
    // The layers the forward executes: before expand_loop() a view over the base list (pass copies read
    // their base layer), after it the list itself. Sizing that runs before the expansion iterates these.
    [[nodiscard]] int executed_layers() const;
    [[nodiscard]] const TransformerLayer& executed_layer(int v) const;
    // Inserts the extra passes' core layers after core_end - 1: copies sharing every weight pointer and
    // TensorID, so it runs after pre-dequant; the per-layer config vectors follow. False with why.
    [[nodiscard]] bool expand_loop(std::string* why);

    Tokenizer* tokenizer() const { return tokenizer_.get(); }
    void set_tokenizer(std::unique_ptr<Tokenizer> tok);

    // Uploads mmap'd weights to GPU, dequantizing per dtype (Q4_0 unpacks to nibbles+scales on
    // GPU, Q8_0 dequants to FP16, F16/BF16 direct, F32 converts to compute_dtype). warm_cache
    // consults/writes the on-disk cache; skipped when a suspend-to-RAM snapshot is armed.
    [[nodiscard]] bool upload_weights_gpu(QType compute_dtype = QType::F16, cudaStream_t stream = nullptr,
                            size_t expert_reserve_bytes = 1ULL << 30, bool warm_cache = false,
                            const std::string& warm_cache_dir = {});

    [[nodiscard]] bool gpu_weights_ready() const { return gpu_weights_ready_; }

    // True once pre-dequant consumed source weights unrecoverably: freed via
    // release_gpu_allocation() (dangling .data) or destructively transformed in place
    // (mark_sources_consumed()). A second engine on this handle would read freed/transformed
    // memory (#830); reload for a fresh engine. Intact sources support create/free/create;
    // dense Q8_0 never keeps them (Phase 4c frees them).
    void mark_sources_consumed() { sources_consumed_ = true; }
    [[nodiscard]] bool sources_consumed() const { return sources_consumed_; }

    // True once device weight buffers were transformed in place after upload (MXFP4
    // compaction, native-MXFP4 GGUF unpack, Gemma-4 fused expert split). WeightSnapshot::capture
    // refuses these (suspend unsupported, v1). Distinct from sources_consumed_: a dropped
    // source only evicts its log record, it doesn't poison the rest of the snapshot.
    void mark_device_sources_mutated() { device_sources_mutated_ = true; }
    [[nodiscard]] bool device_sources_mutated() const { return device_sources_mutated_; }

    // Path the loader was invoked with; empty for synthetic models.
    const std::string& source_path() const { return source_path_; }

    // Upload log for suspend-to-RAM (memory/weight_snapshot.h). Created by
    // upload_weights_gpu; null before the first upload.
    WeightUploadLog* upload_log() const { return upload_log_.get(); }

    // Uploads restored from a warm source (suspend snapshot or disk cache)
    // during the last upload_weights_gpu pass. 0 for a fully-cold load.
    int last_warm_hits() const { return last_warm_hits_; }

    // The block leaves gpu_allocations_ and the WEIGHTS account without a free: the caller owns it.
    void release_gpu_allocation(void* ptr);
    // Untrack, async free and mark dropped_source (the pointer stays a cache key): the one free
    // site for source weights nothing reads any more (Phases 4b/4c, the encoder).
    void free_source_weight(Tensor& t, cudaStream_t stream);
    // Moves the handle of base pointer `ptr` out, evicts its snapshot record and marks the
    // sources consumed (#830); empty when `ptr` is not a tracked base.
    [[nodiscard]] WeightOwned take_gpu_allocation_(void* ptr);

    // Return true if `ptr` is a BASE pointer tracked in gpu_allocations_
    // (1:1 with a cudaMallocAsync), false if it's an offset into a shared
    // allocation. Used by Phase-4b drop-source to gate cudaFreeAsync.
    bool is_base_gpu_allocation(void* ptr) const;

    ModelConfig config_;
    ModelProfile profile_;
    GenerationConfig generation_config_;
    Tensor tok_emb_, out_norm_, out_proj_;
    Tensor out_proj_row_scales_;
    // Qwen4Exp: the final hyper-connection mixer folds the hc_count streams back to d_model
    // before out_norm_ (hc_norm [hc*d], down [lowrank, hc*d], up [hc*d, lowrank]; no inject).
    Tensor hc_mixer_norm_, hc_mixer_down_, hc_mixer_up_;
    Tensor pli_table_, pli_model_proj_, pli_proj_norm_;  // Gemma-4 E-variant PLE (pli_table() above)
    // Encoder embedder extras (#836, nomic-bert): post-embedding LayerNorm
    // (weight+bias) and the token-type embedding table [n_types, d_model]
    // (row 0 is added to every text token's embedding).
    Tensor tok_emb_norm_, tok_emb_norm_bias_, token_types_;
    // (qtype mirrors removed in Stage G — read tok_emb_.qtype directly.)
    TensorID out_proj_id = kInvalidTensorID;  // registry handle for LM head (Task 3.5)
    TensorID tok_emb_id = kInvalidTensorID;   // registry handle for token embedding
    std::vector<TransformerLayer> layers_;
    LoopedPlan loop_plan_{.passes = 1};
    bool loop_expanded_ = false;
    // --gpu-layers plan read by upload_weights_gpu Pass 1: layer i's verbatim matmuls stay on host (#2298).
    std::vector<bool> upload_host_layers_;
    // Batch-shaped upload reserve: Pass 1 fits the batch to the weights it uploaded (#2393).
    UploadBatchFit upload_batch_fit_;
    std::unique_ptr<Tokenizer> tokenizer_;

    // MTP head storage, populated when model_mtp.safetensors sits next to the main weights
    // (DeepSeek-V3 family, e.g. Qwen3.6). Phase 1.A: detection only. Phase 1.B: weights
    // loaded. Phase 2+: forward+verify wiring.
    std::unique_ptr<MtpHead> mtp_;

    // True when the checkpoint carries an MTP head this load did NOT take, because
    // speculative.mtp_k defaults to 0 (#1537). Lets /health report a documented +8..+22%
    // decode sitting switched off, instead of requiring a startup-log grep.
    bool mtp_head_available_unloaded_ = false;

    // speculative.mtp_k resolved to 0 after the head loaded (auto declines a Qwen4Exp per-expert FP8 head):
    // drop it before the GPU upload so its VRAM (2560 MiB on Flash-Next) goes to the expert cache.
    void decline_mtp_head();

    // Load-time scratch for NVFP4 prequant scale tensors, keyed "L{idx}.{slot}" (dense),
    // "L{idx}.expert_w_{kind}.{e}" (per-expert), "out_proj" (LM head). Cleared after Phase 0's
    // promote() copies scale pointers onto each weight's .scales/.tensor_scale. Empty for GGUF
    // and non-NVFP4 SafeTensors.
    std::unordered_map<std::string, NvFP4PreQuantWeight> nvfp4_scratch_;

    // Drops resident pages of weight-file mappings without unmapping: loaders map with
    // MAP_POPULATE+MADV_WILLNEED for the load, pointless after upload since .data becomes the
    // device pointer. MADV_DONTNEED not munmap: a host-resident/offloaded weight still holds a
    // pointer INTO the mapping and there's no iterator to prove otherwise field by field.
    size_t release_weight_pages();

    void* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;
    std::vector<std::pair<void*, size_t>> split_mmaps_;  // additional shard mmaps

    bool gpu_weights_ready_ = false;
    bool sources_consumed_ = false;         // Phase-4b freed source tensors (#830)
    bool device_sources_mutated_ = false;   // in-place transformed device sources
    std::unique_ptr<WeightUploadLog> upload_log_;
    // Null unless the checkpoint carries one. Populated in two steps by the
    // parties that own each half: the config loader fills `->config` from
    // config.json, weight_map fills the tensors from the shard map.
    std::unique_ptr<VisionModel> vision_tower;
    // Inkling2-Loop: checkpoint directory; the engine uploads it through model/inkling_weights.h.
    std::string inkling_dir;
    // Gemma-4 audio tower + embedder (model.audio_tower.*, model.embed_audio.*); null without one.
    std::unique_ptr<Gemma4AudioModel> audio_tower;
    std::unique_ptr<NGramTable> ngram_table_;  // Qwen4Exp PLE table (model/ngram_table.h)
    int last_warm_hits_ = 0;
    // Path the loader was invoked with (GGUF file or SafeTensors directory).
    // Used to derive the on-disk warm-cache location and its fingerprint
    // (memory/weight_cache_file.h). Empty for synthetically-built models.
    std::string source_path_;
    // Every weight block of this model in upload order (I5); ~Model frees them on the null stream.
    WeightSet gpu_allocations_;
    // mmap regions page-locked via cudaHostRegister. Owners (T5b): the
    // unregister loop that used to live in ~Model is gone.
    std::vector<HostRegistration> host_pinned_;
    // Pinned expert buffers for the WSL2 DMA path. Owners since T5b, so the
    // teardown loop that used to cudaFreeHost each entry is gone
    // (memory/host_pinned.h).
    std::vector<PinnedBuffer> host_pinned_allocs_;
    // Heap-allocated buffers used to hold permuted weight copies (e.g. Qwen3.5/3.6
    // GDN head reordering grouped→tiled). Freed with std::free() in destructor.
    std::vector<void*> host_owned_buffers_;
    // BF16 bytes the loader widened beyond the file (block-scaled FP8): the upload check adds them to the
    // checkpoint size.
    size_t widened_bytes_ = 0;
};

// Uploads an MTP head that belongs to no Model (tests/test_mtp_qwen4exp_reference.cpp) through the
// same path Model::upload_weights_gpu takes. Allocations land in gpu_allocs, which frees them.
[[nodiscard]] bool upload_mtp_head(MtpHead& head, QType compute_dtype, float arch_norm_offset,
                                   cudaStream_t stream, WeightSet& gpu_allocs);

}  // namespace imp
