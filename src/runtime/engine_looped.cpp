// Looped Qwen3.8 engine side (runtime/engine_looped.h).

#include "runtime/engine_looped.h"

#include "core/logging.h"
#include "exec/executor.h"
#include "lora/lora_adapter.h"
#include "model/looped_adapter.h"
#include "model/model.h"

#include <algorithm>
#include <memory>
#include <string>

namespace imp {

LoopedEngine::LoopedEngine() = default;
LoopedEngine::~LoopedEngine() = default;

namespace {

// The plan from the adapter's .json plus the runtime keys; false with an ERROR logged.
bool looped_plan_for(const Model& model, const cfg::Looped& lc, LoopedPlan* plan) {
    const ModelConfig& mcfg = model.config();
    if (mcfg.arch != ModelArch::QWEN35 || mcfg.d_ff <= 0) {
        IMP_LOG_ERROR("looped.adapter: %s needs a Qwen3.8 / Qwen3.5 dense checkpoint (arch %s)",
                      lc.adapter.c_str(), model_arch_name(mcfg.arch));
        return false;
    }
    if (lc.cd_ref != "prev" && lc.cd_ref != "first") {
        IMP_LOG_ERROR("looped.cd_ref=%s: expected prev or first", lc.cd_ref.c_str());
        return false;
    }
    std::string why;
    if (!looped_read_plan_json(lc.adapter, plan, &why)) {
        IMP_LOG_ERROR("looped.adapter: %s", why.c_str());
        return false;
    }
    plan->passes = std::max(1, lc.passes);
    plan->base_layers = model.n_layers();
    plan->cd_omega = lc.cd_omega >= 0.0f ? lc.cd_omega : (plan->passes >= 3 ? 0.15f : 0.0f);
    plan->cd_ref_first = lc.cd_ref == "first";
    if (plan->core_end > plan->base_layers) {
        IMP_LOG_ERROR("looped.adapter: core layers %d..%d past the model's %d", plan->core_start,
                      plan->core_end - 1, plan->base_layers);
        return false;
    }
    return true;
}

// The LoRA widths of this model (q_proj with its output gate, the GDN projections).
LoraDims looped_lora_dims(const Model& model) {
    const ModelConfig& mcfg = model.config();
    const int hd = mcfg.head_dim > 0 ? mcfg.head_dim : mcfg.d_model / std::max(mcfg.n_heads, 1);
    LoraDims dims{mcfg.d_model, mcfg.n_heads * hd, mcfg.n_kv_heads * hd, mcfg.d_ff};
    for (int l = 0; l < model.n_layers(); ++l) {
        const TransformerLayer& ly = model.layer(l);
        if (ly.wq.data != nullptr && ly.wq.shape[0] > static_cast<int64_t>(dims.q_out))
            dims.q_proj_out = static_cast<int>(ly.wq.shape[0]);
    }
    dims.gdn_qkv = mcfg.ssm_conv_channels(), dims.gdn_inner = mcfg.ssm_inner_size,
    dims.gdn_heads = mcfg.ssm_dt_rank;
    return dims;
}

}  // namespace

bool looped_engine_init(Model& model, const cfg::Looped& lc, std::unique_ptr<LoopedEngine>* out) {
    out->reset();
    if (lc.adapter.empty())
        return true;
    LoopedPlan plan;
    if (!looped_plan_for(model, lc, &plan))
        return false;
    if (plan.passes == 1) {
        IMP_LOG_INFO("looped.passes=1: the base model, adapter %s not loaded", lc.adapter.c_str());
        return true;
    }
    LoopedTensors t;
    auto le = std::make_unique<LoopedEngine>();
    le->host = std::make_unique<LoopedFolded>();
    std::string why;
    const ModelConfig& mcfg = model.config();
    if (!t.load(lc.adapter, &why) || !looped_fold(t, plan, mcfg.d_model, mcfg.d_ff, le->host.get(), &why)) {
        IMP_LOG_ERROR("looped.adapter: %s: %s", lc.adapter.c_str(), why.c_str());
        return false;
    }
    IMP_LOG_INFO("looped.adapter: %s, %d passes over layers %d..%d, %zu LoRA pairs folded, LoopCD omega %.3f",
                 lc.adapter.c_str(), plan.passes, plan.core_start, plan.core_end - 1, le->host->loras.size(),
                 plan.cd_omega);
    model.set_loop_plan(plan);
    *out = std::move(le);
    return true;
}

bool looped_engine_expand(LoopedEngine* lep, Model& model, GraphExecutor& ex, cudaStream_t stream) {
    if (lep == nullptr)
        return true;
    LoopedEngine& le = *lep;
    if (!le.host)
        return true;
    std::string why;
    if (!model.expand_loop(&why) || !ex.layer_extras().looped_install(*le.host, stream, &why)) {
        IMP_LOG_ERROR("looped: %s", why.c_str());
        return false;
    }
    auto lora = std::make_unique<LoraAdapter>();
    lora->init_empty(model.n_layers(), "looped");
    for (const LoopedLora& l : le.host->loras) {
        // One name table: the PEFT key parser maps the HF module to its projection.
        int unused = 0;
        LoraProj proj{};
        bool is_a = false;
        if (!lora_parse_key("m.layers.0." + l.sub + ".lora_A", &unused, &proj, &is_a) ||
            !lora->add_f32(l.layer, proj, l.A.data(), l.B.data(), l.r, l.K, l.N)) {
            IMP_LOG_ERROR("looped: LoRA pair %s for layer %d did not upload", l.sub.c_str(), l.layer);
            return false;
        }
    }
    if (!lora->check_dims(looped_lora_dims(model), &why) ||
        !ex.steering().reserve_lora_scratch(lora->max_rank())) {
        IMP_LOG_ERROR("looped: LoRAs refused: %s",
                      why.empty() ? "no VRAM for the rank scratch" : why.c_str());
        return false;
    }
    le.lora = std::move(lora);
    ex.steering().set_lora(le.lora.get());
    le.host.reset();  // ~240 MB of host F32
    return true;
}

}  // namespace imp
