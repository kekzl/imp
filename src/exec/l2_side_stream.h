#pragma once

// Side stream of the paced L2 prefetches (gemm.dense_l2_prefetch, gdn.l2_prefetch): begin() forks it off the
// step's stream, end() marks the launched prefetch, join() makes the step wait for it.

#include "core/cuda_raii.h"
#include "core/logging.h"

#include <cuda_runtime.h>

namespace imp {

class L2SideStream {
public:
    // False = stream or event creation failed once (WARN names `key`): no prefetch from then on.
    [[nodiscard]] bool begin(cudaStream_t stream, const char* key) {
        if (!ready_(key))
            return false;
        IMP_CUDA_CHECK_LOG(cudaEventRecord(forked_, stream));
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(side_, forked_, 0));
        return true;
    }
    [[nodiscard]] cudaStream_t stream() const { return side_; }
    void end() {
        IMP_CUDA_CHECK_LOG(cudaEventRecord(done_, side_));
        pending_ = true;
    }
    void join(cudaStream_t stream) {
        if (!pending_)
            return;
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, done_, 0));
        pending_ = false;
    }

private:
    [[nodiscard]] bool ready_(const char* key) {
        if (failed_)
            return false;
        if (side_ && forked_ && done_)
            return true;
        if (!side_.create() || !forked_.create() || !done_.create()) {
            IMP_LOG_WARN("%s: side stream setup failed, no prefetch", key);
            failed_ = true;
            return false;
        }
        return true;
    }

    CudaStream side_;
    CudaEvent forked_;
    CudaEvent done_;
    bool pending_ = false;
    bool failed_ = false;
};

}  // namespace imp
