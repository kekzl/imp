#pragma once

// Upload pass state and helpers shared by weight_upload.cpp, weight_upload_mtp.cpp,
// weight_upload_layers.cpp and weight_upload_experts.cpp. Not part of the model API
// (model/model.h); do not include outside those four TUs.

#include "memory/weight_snapshot.h"
#include "model/model.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

namespace imp {
struct MtpHead;
}  // namespace imp

namespace imp::wupload::detail {

// Upload pass budget and suspend-to-RAM hooks, defined in weight_upload.cpp (comments there).
extern size_t g_cached_free_mem;
extern size_t g_total_allocated;
extern size_t g_vram_reserve;
extern WeightUploadLog* g_upload_log;
extern WeightSnapshot* g_warm;
// Host NVFP4 expert pin decision, defined in weight_upload_experts.cpp (comment there).
extern bool g_pin_host_experts_fits;

// Bundles the repeated parameters needed by all upload helpers, passed by reference to
// avoid more than 8 params on every helper call.
struct UploadCtx {
    QType compute_dtype{};
    cudaStream_t stream = nullptr;
    WeightSet& gpu_allocs;
    std::vector<HostRegistration>& host_pinned;
    std::vector<PinnedBuffer>& host_pinned_allocs;
    // Architecture-specific norm-weight offset: Qwen3.5/3.6 SafeTensors stores block-norm
    // gammas as deltas (gamma=1+W) while GGUF bakes the +1 in at conversion. Applied only on
    // BF16-source paths in upload_weight(). 1.0f for QWEN35[_MOE]/QWEN36_MOE/QWEN4_EXP, 0.0f otherwise.
    float arch_norm_offset = 0.0f;
    // gpt-oss MXFP4 MoE experts must stay host-resident through weight upload: the
    // MXFP4->NVFP4 conversion runs at pre_dequant (needs the executor's wcache). True for
    // ModelArch::GPT_OSS so upload_packed_experts skips them instead of uploading raw MXFP4 the
    // executor cannot consume.
    bool mxfp4_experts_deferred = false;
    // NVFP4-prequant SafeTensors: the MoE host-offload path does not support native-NVFP4
    // experts (they'd stay QType::INT8 packed and leak to the generic cuBLAS GEMM, status-15
    // garbage). Forces all experts on-device for these models so Phase-0 promotes them; see
    // decide_expert_layer_placement_.
    bool is_nvfp4_prequant = false;
    // Back-pointer for upload-time in-place device transforms (Gemma-4 fused
    // expert split) to mark the model suspend-unsupported.
    Model* model = nullptr;
};

// weight_upload.cpp
cudaError_t checked_cuda_malloc(void** ptr, size_t size, cudaStream_t stream = nullptr);
void release_upload_alloc(WeightSet& gpu_allocs, void* ptr, size_t size, cudaStream_t stream);
[[nodiscard]] cudaError_t h2d_copy(void* dst, const void* src, size_t n, cudaStream_t s);
extern const WarmRestoreOps kWarmOps;
[[nodiscard]] bool upload_weight(Tensor& weight, QType qtype, QType compute_dtype, cudaStream_t stream,
                                 WeightSet& gpu_allocs, bool raw_quant = true, float weight_offset = 0.0f,
                                 const char* wname = nullptr, int wlayer = -1);
[[nodiscard]] bool upload_unquantized_weight(Tensor& weight, QType qtype, QType compute_dtype,
                                             cudaStream_t stream, WeightSet& gpu_allocs,
                                             bool raw_quant = true, const char* wname = nullptr,
                                             int wlayer = -1);

// weight_upload_mtp.cpp
void upload_mtp_head_checked(MtpHead& head, const UploadCtx& ctx);

// weight_upload_layers.cpp
[[nodiscard]] bool upload_pass1_layers(Model& model, const UploadCtx& ctx);

// weight_upload_experts.cpp
[[nodiscard]] bool upload_expert_weights(std::vector<TransformerLayer>& layers, int n_layers,
                                         size_t expert_reserve_bytes, const UploadCtx& ctx);

}  // namespace imp::wupload::detail
