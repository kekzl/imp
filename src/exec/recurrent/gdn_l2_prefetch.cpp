// gdn.l2_prefetch: the next GDN layer's FP8 input weight into L2 on a side stream (gdn_l2_prefetch.h).

#include "exec/recurrent/gdn_l2_prefetch.h"

#include "compute/l2_prefetch.h"
#include "core/config/gdn.h"
#include "core/dispatch_policy_fwd.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "model/model.h"

namespace imp {

void GdnL2Prefetch::join(cudaStream_t stream) { side_.join(stream); }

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
        if (f == nullptr || f->weight.data == nullptr || !side_.begin(stream, "gdn.l2_prefetch"))
            return;
        l2_prefetch(f->weight.data, f->weight.nbytes() / 100 * kPercent, kBlocks, side_.stream(), kSleepNs);
        side_.end();
        return;
    }
}

}  // namespace imp
