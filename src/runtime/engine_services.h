#pragma once

// The engine state a component split off Engine reads (B-172, docs/plans/2026-12-02-engine-split.md):
// references to the owning members, bound in Engine's member initializer, valid once Engine::init
// filled the pointers. A component never holds an Engine*.

#include "core/cuda_raii.h"
#include "exec/executor_fwd.h"
#include "runtime/engine_capabilities.h"
#include "runtime/engine_config.h"

#include <memory>

namespace imp {

struct RuntimeConfig;
class Model;
class VRAMAllocator;
class KVCacheManager;
class KVCache;
class GPUBatchPool;
class LayerOffloadManager;
class SSMState;

struct EngineServices {
    const RuntimeConfig& rc;
    const EngineRuntimeState& rt;  // resolved batch, context, KV (init)
    const EngineCapabilities& caps;
    VRAMAllocator& vram;
    const std::shared_ptr<Model>& model;
    const std::unique_ptr<GraphExecutor>& executor;
    const CudaStream& decode_stream;  // uploads at load, decode-row arming
    const std::unique_ptr<KVCacheManager>& kv_manager;        // block tables: decode graph pre-booking
    KVCache* const& kv_cache;                                 // kv_manager's cache (block size)
    const GPUBatchPool& decode_batch_pool;                    // pipeline gate, block-table stride
    const std::unique_ptr<LayerOffloadManager>& offload_mgr;  // pipeline gate
    const bool& swa_sizing_active;                            // kv_cache.swa_sizing (init_kv_cache)
    const std::unique_ptr<SSMState>& ssm_state;               // recurrent state: verify scratch, spare slots
};

}  // namespace imp
