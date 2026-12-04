#include "compute/fa2_kv_window.h"

#include "compute/attention_fmha_sm120.h"
#include "compute/fa2_kv_window_plan.h"
#include "core/logging.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace imp {

bool fa2_prefill_kv_windowed(const Fa2WindowedChunkArgs& a, const KvPastGather& gather) {
    if (a.q->qtype != QType::F16 || a.nkv <= 0 || a.nh % a.nkv != 0 ||
        fmha_sm120_fa2_state_bytes(a.n, 1, a.nh, a.hd) == 0)
        return false;
    const std::vector<KvWindow> windows = plan_kv_windows(a.att_off, a.n, a.window);
    if (windows.size() > 1 && a.state == nullptr)
        return false;
    const size_t row = static_cast<size_t>(a.nkv) * a.hd;
    const int64_t qs[4] = {1, a.n, a.nh, a.hd};
    const Tensor q4 = a.q->reshape(4, qs);
    Tensor o4 = a.o->reshape(4, qs);
    for (size_t i = 0; i < windows.size(); ++i) {
        const KvWindow w = windows[i];
        const int past = std::min(w.end, a.att_off) - w.base;
        if (past > 0)
            gather(w.base, past, a.k_scratch, a.v_scratch);
        if (w.end > a.att_off) {  // the last window: the chunk's own rows follow the past tail
            const size_t bytes = static_cast<size_t>(a.n) * row * sizeof(half);
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(a.k_scratch + (past * row), a.k_chunk, bytes,
                                               cudaMemcpyDeviceToDevice, a.stream));
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(a.v_scratch + (past * row), a.v_chunk, bytes,
                                               cudaMemcpyDeviceToDevice, a.stream));
        }
        const int64_t ks[4] = {1, w.end - w.base, a.nkv, a.hd};
        const Tensor k4(a.k_scratch, QType::F16, 4, ks, true);
        const Tensor v4(a.v_scratch, QType::F16, 4, ks, true);
        const bool many = windows.size() > 1;
        const Fa2Window fw{.kv_base = w.base,
                           .tile_hi = (w.end + kFa2KvTileRows - 1) / kFa2KvTileRows,
                           .state = many ? a.state : nullptr,
                           .load = many && i > 0,
                           .store = many && i + 1 < windows.size()};
        if (!fmha_sm120_fa2_prefill_window(q4, k4, v4, o4, a.scale, a.sliding_window, a.softcap, a.stream,
                                           a.att_off, a.att_off + a.n, fw, a.sinks)) {
            if (i == 0)
                return false;  // no attention launched yet: the caller takes its unwindowed route
            throw std::runtime_error("fa2_prefill_kv_windowed: FA2 declined a window after the first");
        }
    }
    return true;
}

}  // namespace imp
