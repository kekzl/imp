// Control vectors (roadmap row 114): load and activate. One vector + scale is active
// engine-wide (executor pointer, captured graphs), switched between requests like LoRA.

#include "runtime/steering/request_steering.h"
#include "runtime/engine.h"
#include "memory/vram_allocator.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "lora/control_vector.h"

#include <cuda_runtime.h>

#include <bit>
#include <cmath>

namespace imp {

int RequestSteering::control_vector_load(const std::string& path) {
    if (!svc_.model)
        return 0;
    // Gated residual (Qwen4Exp hc_hidden_) or an own forward (Inkling2): no d_model stream to add to.
    if (!svc_.caps.control_vector) {
        IMP_LOG_ERROR(
            "control vector: %s refused, the loaded forward has no residual stream it is shaped for",
            path.c_str());
        return 0;
    }
    ControlVectorHost host;
    std::string why;
    if (!load_control_vector_file(path, svc_.model->config().d_model, svc_.model->n_layers(), host, &why)) {
        IMP_LOG_ERROR("%s", why.c_str());
        return 0;
    }
    auto dev = std::make_unique<ControlVectorDevice>();
    dev->dirs = VramOwned<float>(svc_.vram, host.dirs.size(), "control_vector");
    if (!dev->dirs) {
        IMP_LOG_ERROR("control vector: %s refused, %zu bytes not allocatable", path.c_str(),
                      host.dirs.size() * sizeof(float));
        return 0;
    }
    // On the decode stream, which reads it; synced before the host buffer goes away.
    cudaStream_t s = svc_.decode_stream;
    if (cudaMemcpyAsync(dev->dirs.get(), host.dirs.data(), host.dirs.size() * sizeof(float),
                        cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        IMP_LOG_ERROR("control vector: %s upload failed", path.c_str());
        return 0;
    }
    dev->layer_mask = std::move(host.layer_mask);
    dev->d_model = host.d_model;
    int n_dirs = 0;
    for (uint8_t m : dev->layer_mask)
        n_dirs += m;
    control_vectors_.push_back(std::move(dev));
    IMP_LOG_INFO("control vector: %s loaded as id %zu (%d layers)", path.c_str(), control_vectors_.size(),
                 n_dirs);
    return static_cast<int>(control_vectors_.size());  // 1-based id
}

bool RequestSteering::control_vector_select(int id, float scale, bool& changed) {
    changed = false;
    if (id < 0 || id > static_cast<int>(control_vectors_.size()) || !std::isfinite(scale))
        return false;
    if (id > 0 && !control_vectors_[id - 1])
        return false;  // unloaded slot
    if (id == 0)
        scale = 0.0f;
    if (id == active_cvec_ && scale == active_cvec_scale_)
        return true;
    active_cvec_ = id;
    active_cvec_scale_ = scale;
    svc_.executor->steering().set_control_vector(id == 0 ? nullptr : control_vectors_[id - 1].get(), scale);
    changed =
        true;  // captured graphs hold the add launches (or their absence) with the old pointer and scale
    IMP_LOG_INFO("control vector: active -> %d (scale %.3f)", id, scale);
    return true;
}

size_t RequestSteering::control_vector_salt() const {
    if (active_cvec_ == 0)
        return 0;
    return (static_cast<size_t>(active_cvec_) * 0xC2B2AE3D27D4EB4FULL) ^
           (static_cast<size_t>(std::bit_cast<uint32_t>(active_cvec_scale_)) * 0x165667B19E3779F9ULL);
}

// Engine side of the switch: the graph re-capture is Engine's.
bool Engine::control_vector_set(int id, float scale) {
    bool changed = false;
    if (!steering_.control_vector_select(id, scale, changed))
        return false;
    if (changed)  // captured graphs hold the add launches (or their absence) with the old pointer and scale
        invalidate_forward_graphs("control_vector_set");
    return true;
}

}  // namespace imp
