// KVCache quantized-KV scale plane (INT8/INT4/NVFP4/MXFP4_KV). Split from kv_cache.cu for
// the file-size gate; same class, same invariants.
#include "memory/kv_cache.h"
#include "memory/device_alloc_all.h"
#include "memory/backend.h"
#include "memory/mem_account.h"
#include "memory/vram_allocator.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace imp {

// Growable KV pool: reserve the ceiling, commit what the KV pool committed; KVPoolGrowth::commit_blocks
// extends both (#2483: eager planes cost 643.8 MiB at a 20603-block ceiling on Qwen3.8-27B).
// Fixed pool or refused reservation: one zeroed allocation, as before.
void KVCache::alloc_scale_pool_(size_t total) {
    if (region_) {
        Backend* be = vmm_backend();
        auto res = be ? be->acquire_growable(total, 0, 256, RegionTag::KvBlockPool)
                      : AcquireResult{Region{}, MemError::NotGrowable};
        if (res) {
            scale_region_ = std::move(res.region);
            scale_pool_ = scale_region_.base();
            sync_growth_view_();
            if (growth_.commit_scales(0, growth_.committed_blocks())) {
                size_t per_block = 0;  // K + V scale bytes one block adds across the layers
                for (int l = 0; l < n_layers_; l++)
                    per_block += layer_is_swa(l) ? 0 : 2 * scale_block_bytes(l);
                IMP_LOG_INFO(
                    "KV cache scales (kv_cache_scales): %d blocks x %zu B = %.2f MiB, %.1f MiB "
                    "committed; grows with the pool to %.1f MiB at the %d-block ceiling",
                    growth_.committed_blocks(), per_block,
                    static_cast<double>(growth_.committed_blocks()) * per_block / (1024.0 * 1024.0),
                    scale_region_.committed() / (1024.0 * 1024.0),
                    static_cast<double>(total) / (1024.0 * 1024.0), max_blocks_);
                return;
            }
            MemAccount::instance().note("kv_cache_scales",
                                        -static_cast<std::ptrdiff_t>(scale_region_.committed()));
            scale_region_.reset();
            scale_pool_ = nullptr;
        } else {
            IMP_LOG_WARN("KV cache: scale plane reservation failed (%.1f MiB, %s); allocating it whole",
                         static_cast<double>(total) / (1024.0 * 1024.0), mem_error_name(res.error));
        }
    }
    if (!scale_pool_) {
        if (alloc_) {
            scale_pool_ = alloc_->allocate(total, "kv_cache_scales");
        } else if (device_alloc_all(dev_req(scale_pool_, total)) != cudaSuccess) {
            scale_pool_ = nullptr;
        }
    }
    if (!scale_pool_) {
        if (region_) {
            MemAccount::instance().note("kv_cache", -static_cast<std::ptrdiff_t>(region_.committed()));
            region_.reset();
        } else if (alloc_) {
            alloc_->free(pool_);
        } else {
            device_free_all(pool_);
        }
        pool_ = nullptr;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "KVCache: allocation failed for %s scale pool %.2f MiB",
                      dtype_name(dtype_), static_cast<double>(total) / (1024.0 * 1024.0));
        throw std::runtime_error(msg);
    }
    IMP_CUDA_CHECK_LOG(cudaMemset(scale_pool_, 0, total));
}

}  // namespace imp
