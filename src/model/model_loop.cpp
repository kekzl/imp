// Looped Qwen3.8 layer-list expansion (Model::expand_loop, model/looped_plan.h).

#include "model/model.h"

#include <string>
#include <vector>

namespace imp {

namespace {

// Inserts `passes - 1` copies of v[cs, ce) at ce when v is per-layer (size n), else leaves it.
template <class T>
void expand_per_layer(std::vector<T>& v, size_t n, const LoopedPlan& p) {
    if (v.size() != n)
        return;
    const std::vector<T> core(v.begin() + p.core_start, v.begin() + p.core_end);
    std::vector<T> extra;
    for (int k = 1; k < p.passes; ++k)
        extra.insert(extra.end(), core.begin(), core.end());
    v.insert(v.begin() + p.core_end, extra.begin(), extra.end());
}

}  // namespace

int Model::loop_pending_layers(bool attention) const {
    const LoopedPlan* p = loop_plan();
    if (p == nullptr || loop_expanded_)
        return 0;
    int n = 0;
    for (int i = p->core_start; i < p->core_end && i < n_layers(); ++i)
        n += attention ? (layers_[i].wq.data != nullptr ? 1 : 0)
                       : (layers_[i].ssm_in.data != nullptr ? 1 : 0);
    return n * (p->passes - 1);
}

int Model::executed_layers() const {
    const LoopedPlan* p = loop_plan();
    return (p != nullptr && !loop_expanded_) ? p->total_layers() : n_layers();
}

const TransformerLayer& Model::executed_layer(int v) const {
    const LoopedPlan* p = loop_plan();
    return layers_[(p != nullptr && !loop_expanded_) ? p->base_of(v) : v];
}

bool Model::expand_loop(std::string* why) {
    const LoopedPlan* p = loop_plan();
    if (p == nullptr || loop_expanded_)
        return true;
    const size_t n = layers_.size();
    if (p->core_end > static_cast<int>(n) || p->core_start < 0 || p->base_layers != static_cast<int>(n)) {
        *why = "loop plan does not fit the loaded layers";
        return false;
    }
    if (!config_.kv_source_layer.empty() || !upload_host_layers_.empty()) {
        *why = "loop expansion with KV-shared layers or --gpu-layers offload is not supported";
        return false;
    }
    expand_per_layer(layers_, n, *p);
    expand_per_layer(config_.n_kv_heads_per_layer, n, *p);
    expand_per_layer(config_.d_ff_per_layer, n, *p);
    expand_per_layer(config_.head_dim_per_layer, n, *p);
    expand_per_layer(config_.n_heads_per_layer, n, *p);
    expand_per_layer(config_.swa_layers, n, *p);
    expand_per_layer(config_.nope_layers, n, *p);
    expand_per_layer(config_.kda_layers, n, *p);
    config_.n_layers = static_cast<int>(layers_.size());
    loop_expanded_ = true;
    return true;
}

}  // namespace imp
