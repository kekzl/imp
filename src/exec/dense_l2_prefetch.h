#pragma once

// gemm.dense_l2_prefetch (core/config/gemm.h): decode of dense NVFP4 layers, 1 to 32 rows. DRAM idles while
// attention and the norms run; a side stream reads the next GEMV weights into L2 meanwhile.

#include "core/cuda_raii.h"
#include "core/tensor_kind.h"
#include "exec/exec_services.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace imp {

class DenseL2Prefetch {
public:
    // After layer `layer`'s q|k|v GEMV: its output projection, then the leading rows of its gate and up
    // (dense NVFP4 FFN only).
    void fork_attention(const ExecServices& svc, int layer, cudaStream_t stream);
    // End of a forward: no fork outlives it (graph capture included).
    void join(cudaStream_t stream);

private:
    static constexpr size_t kBytes = size_t{45} << 20;
    // Of the gate and up rows. 45 MiB reach 64 % of Qwen3-8B's: 248.7-263.9 vs 256.2-257.3 tok/s off.
    static constexpr int kLeadPercent = 40;
    static constexpr int kBlocks = 16;
    // Per line round of 4096 lanes. Muse-Glimmer-1.5-30B 1 stream, 256 tokens: off 92.0, unpaced and 200
    // ns 91.7, 300 ns 95.7-96.7, 400 ns 94.8 tok/s.
    static constexpr unsigned kSleepNs = 300;
    [[nodiscard]] bool ready_();

    CudaStream side_;
    CudaEvent forked_;
    CudaEvent done_;
    bool pending_ = false;
    bool failed_ = false;
};

}  // namespace imp
