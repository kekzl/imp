#pragma once

// gdn.l2_prefetch (core/config/gdn.h): on 1 to 4 decode or verify rows, after a GDN layer's FP8 pack GEMV a
// side stream paces the next GDN layer's input weight into L2; that layer's input GEMV joins it first. The
// last GDN layer joins at once, so no fork outlives a forward (graph capture included).

#include "core/cuda_raii.h"
#include "exec/exec_services.h"

#include <cuda_runtime.h>

namespace imp {

class GdnL2Prefetch {
public:
    // Before a fused GDN input GEMV: wait for the prefetch an earlier layer forked.
    void join(cudaStream_t stream);
    // After layer `layer`'s fused input GEMV: prefetch the next GDN layer within kAhead layers
    // (gdn.l2_prefetch on), else nothing stays forked.
    void fork(const ExecServices& svc, int layer, cudaStream_t stream);

private:
    static constexpr int kAhead = 2;   // one attention layer may sit between two GDN layers
    static constexpr int kBlocks = 4;  // 1024 threads: paced beside the step's own kernels
    // Per line round. Qwen4 1 stream: unpaced 310.2, 200 ns 309.5, 400 ns at 50 % 311.5-312.3 tok/s; slower
    // pacing lags the step (154-247).
    static constexpr unsigned kSleepNs = 400;
    static constexpr int kPercent = 50;  // of the weight's leading bytes
    [[nodiscard]] bool ready_();

    CudaStream side_;
    CudaEvent forked_;
    CudaEvent done_;
    bool pending_ = false;
    bool failed_ = false;
};

}  // namespace imp
