// LoRA hot-swap (#522): load, select and free adapters. Single-adapter engine: one adapter engine-wide
// (executor pointer, captured graphs), Engine::lora_set re-captures graphs on a switch. Mixed engine
// (server.lora_batch_adapters > 1, roadmap row 129): every loaded adapter holds a slot, rows pick theirs.

#include "runtime/steering/request_steering.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/inkling_forward.h"  // InklingRuntime, kInklingLoraTargets
#include "lora/lora_adapter.h"
#include "lora/lora_batch.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/request.h"

#include <algorithm>
#include <bit>

namespace imp {

// Two prompts with the same tokens but a different image or LoRA adapter must never share KV
// (AUDIT_ARCH_2026 E-1). Computed once at admission (Engine::add_request); five call sites read it.
size_t RequestSteering::prefix_salt(const Request& req) const {
    size_t salt = req.cache_key_tokens.empty() ? req.vision_content_hash : 0;
    if (const int lora = lora_id_for(req); lora != 0)
        salt ^= (static_cast<size_t>(lora) + 1) * 0x9E3779B97F4A7C15ULL;
    salt ^= control_vector_salt();             // steered KV must not serve an unsteered prompt
    for (const auto& [id, v] : req.sae_clamp)  // SAE clamps edit the prompt's residual too (row 116)
        salt = (salt ^ (static_cast<size_t>(id) * 0x9E3779B97F4A7C15ULL) ^ std::bit_cast<uint32_t>(v)) *
               0xBF58476D1CE4E5B9ULL;
    return salt;
}

int RequestSteering::lora_load(const std::string& path) {
    if (looped_) {
        IMP_LOG_ERROR("lora: %s refused, the Looped adapter owns the LoRA slot", path.c_str());
        return 0;
    }
    if (!svc_.caps.lora) {
        IMP_LOG_ERROR("lora: %s refused, the loaded forward applies no adapter", path.c_str());
        return 0;
    }
    const auto& executor = svc_.executor;
    const auto& model = svc_.model;
    // Inkling's forward adapts q / k / v / o of its own layers (exec/inkling_registry.h), nothing else.
    const InklingRuntime* ink = executor ? executor->inkling_runtime() : nullptr;
    const int n_layers = ink ? ink->w.cfg.n_layers : (model ? model->n_layers() : 0);
    auto a = std::make_unique<LoraAdapter>();
    a->set_targets(ink ? kInklingLoraTargets : LoraTargets{});
    if (!a->load(path, n_layers))
        return 0;
    // The adapter's declared widths become kernel extents (K is read from the
    // projection input, N written to its output), so they are held against
    // the base model here, not discovered on device (AUDIT_ARCH_2026 F1-6).
    if (model) {
        const auto& cfg = model->config();
        const int hd = cfg.head_dim > 0 ? cfg.head_dim : cfg.d_model / std::max(cfg.n_heads, 1);
        LoraDims dims = ink ? inkling_lora_dims(ink->w.cfg)
                            : LoraDims{cfg.d_model, cfg.n_heads * hd, cfg.n_kv_heads * hd, cfg.d_ff};
        if (!ink)
            for (int l = 0; l < model->n_layers(); ++l) {
                const TransformerLayer& ly = model->layer(l);
                if (ly.wq.data != nullptr && ly.wq.shape[0] > static_cast<int64_t>(dims.q_out))
                    dims.q_proj_out = static_cast<int>(ly.wq.shape[0]);  // q rows + per-head output gate
                if (ly.gdn_gate.data != nullptr) {
                    dims.gdn_qkv = cfg.ssm_conv_channels();
                    dims.gdn_inner = cfg.ssm_inner_size;
                    dims.gdn_heads = cfg.ssm_dt_rank;
                }
            }
        std::string why;
        if (!a->check_dims(dims, &why)) {
            IMP_LOG_ERROR("LoRA: %s refused: %s", path.c_str(), why.c_str());
            return 0;
        }
    }
    // Mixed batches (roadmap row 129): the slot table and row buffers at the first load (I2), before the
    // scratch, whose mixed size covers every row count.
    const int slots = ink ? 0 : lora_batch_slots(svc_.rc.server.lora_batch_adapters);
    if (executor && slots > 0 &&
        !executor->steering().lora_batch().init(slots, n_layers, std::max(executor->max_tokens(), 1))) {
        IMP_LOG_ERROR("LoRA: %s refused: mixed-adapter tables not allocated", path.c_str());
        return 0;
    }
    // I2: the rank scratch now, not when a request switches to the adapter.
    if (executor && !executor->steering().reserve_lora_scratch(a->max_rank())) {
        IMP_LOG_ERROR("LoRA: %s refused: no VRAM for its rank scratch", path.c_str());
        return 0;
    }
    const int id = static_cast<int>(lora_adapters_.size()) + 1;  // 1-based, never reused
    if (lora_mixed()) {
        if (executor->steering().lora_batch().attach(id, a.get()) < 0) {
            IMP_LOG_ERROR(
                "LoRA: %s refused: all %d mixed-batch slots hold adapters (server.lora_batch_adapters)",
                path.c_str(), executor->steering().lora_batch().pool().capacity());
            return 0;
        }
        executor->steering().lora_batch_sync();  // the caller re-captures graphs: the view grew
    }
    lora_adapters_.push_back(std::move(a));
    return id;
}

bool RequestSteering::lora_mixed() const {
    return svc_.executor && svc_.executor->steering().lora_batch().active();
}

int RequestSteering::lora_id_for(const Request& req) const {
    if (lora_mixed() && req.lora_id != 0)
        return req.lora_id;
    return active_lora_;
}

bool RequestSteering::lora_select(int id, bool& changed) {
    changed = false;
    if (looped_)
        return id == 0;  // the Looped adapter stays active
    if (id < 0 || id > static_cast<int>(lora_adapters_.size()))
        return false;
    if (id > 0 && !lora_adapters_[id - 1])
        return false;  // unloaded slot
    if (id == active_lora_)
        return true;
    active_lora_ = id;
    if (lora_mixed()) {
        // The adapter of requests that name none; rows read it through their slot, no re-capture.
        svc_.executor->steering().lora_batch().set_default(id);
        return true;
    }
    svc_.executor->steering().set_lora(id == 0 ? nullptr : lora_adapters_[id - 1].get());
    changed = true;  // captured graphs hold the previous forward (with/without the LoRA kernels)
    return true;
}

bool RequestSteering::lora_loaded(int id) const {
    return id > 0 && id <= static_cast<int>(lora_adapters_.size()) && lora_adapters_[id - 1];
}

void RequestSteering::lora_free(int id) {
    if (lora_mixed()) {
        svc_.executor->steering().lora_batch().detach(id);
        svc_.executor->steering().lora_batch_sync();  // the caller re-captures graphs: the view shrank
    }
    lora_adapters_[id - 1].reset();
    IMP_LOG_INFO("LoRA: adapter %d unloaded", id);
}

}  // namespace imp
