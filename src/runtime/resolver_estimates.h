#pragma once

// Pre-upload estimates of the auto resolvers (init/init_resolver.cpp, init/init_plan.cpp), pure over the
// config.

#include <cstddef>

namespace imp {

struct ModelConfig;
struct ModelProfile;

// Weight bytes the upload puts on the card: dense ~12 d_model^2 per layer plus the experts of the
// layers not left on the host. `expert_bytes` = the loaded expert tensors, 0 = a 2 B per element formula.
[[nodiscard]] size_t approx_weight_footprint_bytes(const ModelConfig& mcfg, int host_expert_layers,
                                                   size_t expert_bytes);
// MoE layers left host-resident: moe.force_host_experts, else every layer when the footprint
// exceeds `free_vram`, else 0.
[[nodiscard]] int estimated_host_expert_layers(const ModelConfig& mcfg, int forced, size_t free_vram,
                                               size_t expert_bytes);
// K+V elements per token with per-layer geometry (head_dim_per_layer), 0 = uniform model.
[[nodiscard]] size_t kv_elems_per_token_per_layer(const ModelConfig& mcfg, const ModelProfile& prof,
                                                  int head_dim, bool swa_excluded);

}  // namespace imp
