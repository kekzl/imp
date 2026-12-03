#pragma once

// Layer-tensor matchers of WeightMap::apply_weights: model.layers.N.<rest> -> TransformerLayer slot or
// nvfp4_scratch_ entry. One matcher per checkpoint family, tried in a fixed order, first match wins.

#include "model/model.h"

#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace imp {

// Linear search of a small name table; `proj` maps an entry to its key.
template <typename Table, typename Proj>
auto find_entry(const Table& table, std::string_view key, Proj proj) -> decltype(&*std::begin(table)) {
    for (const auto& e : table)
        if (proj(e) == key)
            return &e;
    return nullptr;
}

// Tables of std::pair<name, value>.
template <typename Table>
auto find_entry(const Table& table, std::string_view key) -> decltype(&*std::begin(table)) {
    return find_entry(table, key, [](const auto& e) { return std::string_view(e.first); });
}

// Writes weight_scale / weight_scale_2 / input_scale into model.nvfp4_scratch_[key] by `kind`.
void route_nvfp4_scale(Model& model, const std::string& key, const std::string& kind, const Tensor& t);

enum class LayerMatch : uint8_t { No, Yes, Refuse };  // Refuse: the checkpoint cannot load

struct LayerCtx {
    Model& model;
    TransformerLayer& layer;
    const std::vector<std::string>& parts;  // model . layers . N . <rest>, size >= 4
    const Tensor& t;                        // kind-stamped tensor
    const std::string& key_prefix;          // "L<N>.": nvfp4_scratch_ key prefix
    ModelArch arch;
    bool gemma4_layout;
    bool gemma4_moe_layout;  // Gemma-4 with experts: mlp.*_proj is the shared expert
};

[[nodiscard]] LayerMatch match_layer_tensor(const LayerCtx& c);

}  // namespace imp
