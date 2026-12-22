#pragma once
// The latent KV pool of an MLA model (ModelConfig::mla_latent_kv) as the kernels of compute/mla_latent.h see
// it.

#include "compute/mla_latent.h"
#include "core/logging.h"
#include "exec/inference_state.h"
#include "exec/layer_shape.h"
#include "memory/kv_cache.h"
#include "model/model.h"

namespace imp {

[[nodiscard]] inline MlaLatentCacheView mla_cache_view(KVCache& cache, int kv_layer, const int* block_tables,
                                                       int max_blocks) {
    return {.k = static_cast<half*>(cache.k_ptr(kv_layer, 0)),
            .v = static_cast<half*>(cache.v_ptr(kv_layer, 0)),
            .block_tables = block_tables,
            .max_blocks = max_blocks,
            .block_size = cache.block_size()};
}

// Every row of this pass runs decode_mla_latent (AttnLayerPass::attend): it needs the latent and the RoPE
// key, no K/V.
[[nodiscard]] inline bool mla_rows_read_latents(const ModelConfig& cfg, const InferenceState& state) {
    return cfg.mla_latent_kv && (!state.is_prefill || state.chunk_decode_attn ||
                                 (state.spec_verify_chunk && state.attn_row_block_tables != nullptr));
}

// A latent pool has no degraded path: both consumers read kv_b as FP16 (widened by the weight-cache build).
[[nodiscard]] inline bool mla_latent_weights_ready(const Model& model) {
    if (!model.config().mla_latent_kv)
        return true;
    for (int i = 0; i < model.config().n_layers; ++i) {
        const Tensor& w = model.layer(i).kv_b_proj;
        if (w.data != nullptr && w.qtype != QType::F16) {
            IMP_LOG_ERROR(
                "attention.mla_absorb: kv_b_proj of layer %d is %s after the load, not FP16; start with "
                "attention.mla_absorb=false",
                i, qtype_name(w.qtype));
            return false;
        }
    }
    return true;
}

}  // namespace imp
