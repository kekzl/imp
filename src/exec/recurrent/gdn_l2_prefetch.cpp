// gdn.l2_prefetch: the next GDN layer's FP8 input weight into L2 on a side stream (gdn_l2_prefetch.h).

#include "exec/recurrent/gdn_l2_prefetch.h"

#include "compute/l2_prefetch.h"
#include "core/config/gdn.h"
#include "core/dispatch_policy_fwd.h"
#include "core/logging.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "model/model.h"

namespace imp {

bool GdnL2Prefetch::ready_() {
    if (failed_)
        return false;
    if (side_ && forked_ && done_)
        return true;
    if (!side_.create() || !forked_.create() || !done_.create()) {
        IMP_LOG_WARN("gdn.l2_prefetch: side stream setup failed, no prefetch");
        failed_ = true;
        return false;
    }
    return true;
}

void GdnL2Prefetch::join(cudaStream_t stream) {
    if (!pending_)
        return;
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, done_, 0));
    pending_ = false;
}

void GdnL2Prefetch::fork(const ExecServices& svc, int layer, cudaStream_t stream) {
    join(stream);
    if (!gdn_section(svc.dispatch_policy()).l2_prefetch)
        return;
    const Model& m = *svc.model;
    for (int l = layer + 1; l < m.n_layers() && l <= layer + kAhead; ++l) {
        const TensorID id = m.layer(l).gdn_input_packed_id;
        if (id == kInvalidTensorID)
            continue;
        const FP8CacheEntry* f = svc.registry.handle(id).entries.fp8;
        if (f == nullptr || f->weight.data == nullptr || !ready_())
            return;
        IMP_CUDA_CHECK_LOG(cudaEventRecord(forked_, stream));
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(side_, forked_, 0));
        l2_prefetch(f->weight.data, f->weight.nbytes() / 100 * kPercent, kBlocks, side_, kSleepNs);
        IMP_CUDA_CHECK_LOG(cudaEventRecord(done_, side_));
        pending_ = true;
        return;
    }
}

}  // namespace imp
