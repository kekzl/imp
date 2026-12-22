// gemm.dense_l2_prefetch: the next dense NVFP4 weights into L2 on a side stream (dense_l2_prefetch.h).

#include "exec/dense_l2_prefetch.h"

#include "compute/l2_prefetch.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "model/model.h"

#include <algorithm>
#include <cstdint>

namespace imp {

namespace {

// Appends the first `budget` bytes (packed + micro-scales, whole rows) of an NVFP4 weight, at most
// `percent` of its rows; returns its share.
size_t add_rows(L2PrefetchRanges& r, const WeightRegistry& reg, TensorID id, size_t budget, int percent) {
    if (id == kInvalidTensorID || budget == 0)
        return 0;
    const WeightHandle& h = reg.handle(id);
    const void* packed = nullptr;
    const void* scales = nullptr;
    size_t rows = 0;
    size_t half_k = 0;
    if (const NvFP4CacheEntry* e = h.entries.nvfp4; e != nullptr) {
        packed = e->packed_data;
        scales = e->micro_scales;
        rows = static_cast<size_t>(e->N);
        half_k = static_cast<size_t>(e->K) / 2;
    } else if (h.primary_tier == StorageTier::NVFP4_LINEAR) {
        packed = h.payload.nvfp4.data;
        scales = h.payload.nvfp4.block_scales;
        rows = static_cast<size_t>(h.shape[0]);
        half_k = static_cast<size_t>(h.shape[1]);
    }
    if (packed == nullptr || scales == nullptr || half_k == 0)
        return 0;
    const size_t row_bytes = half_k + (half_k / 8);
    const size_t take = std::min(rows * percent / 100, budget / row_bytes);
    r.add(packed, take * half_k);
    r.add(scales, take * (half_k / 8));
    return take * row_bytes;
}

}  // namespace

bool DenseL2Prefetch::ready_() {
    if (failed_)
        return false;
    if (side_ && forked_ && done_)
        return true;
    if (!side_.create() || !forked_.create() || !done_.create()) {
        IMP_LOG_WARN("gemm.dense_l2_prefetch: side stream setup failed, no prefetch");
        failed_ = true;
        return false;
    }
    return true;
}

void DenseL2Prefetch::join(cudaStream_t stream) {
    if (!pending_)
        return;
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, done_, 0));
    pending_ = false;
}

void DenseL2Prefetch::fork_attention(const ExecServices& svc, int layer, cudaStream_t stream) {
    join(stream);
    if (!svc.dispatch_policy().gemm.dense_l2_prefetch)
        return;
    const auto& ly = svc.model->layer(layer);
    L2PrefetchRanges r;
    size_t left = kBytes;
    left -= add_rows(r, svc.registry, ly.wo_id, left, 100);
    const size_t gate = add_rows(r, svc.registry, ly.w_gate_id, left / 2, kLeadPercent);
    const size_t up = add_rows(r, svc.registry, ly.w_up_id, left / 2, kLeadPercent);
    if (gate == 0 || up == 0 || !ready_())
        return;
    IMP_CUDA_CHECK_LOG(cudaEventRecord(forked_, stream));
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(side_, forked_, 0));
    l2_prefetch_ranges(r, kBlocks, side_, kSleepNs);
    IMP_CUDA_CHECK_LOG(cudaEventRecord(done_, side_));
    pending_ = true;
}

}  // namespace imp
