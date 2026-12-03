// LoRA runtime delta (#522): y += scale*(x.A^T).B^T, A[r,K], B[N,r],
// x[n,K], y[n,N]. n==1 (decode): the two purpose-built GEMV kernels of
// compute/lora_rows.h (cuBLAS is NOT safe under CUDA-graph capture, status 14,
// same class as #556); skinny shapes (r<=64) make custom kernels sufficient.
// n>1 (prefill): two cuBLAS gemm() calls (prefill is never captured). Rank
// intermediate lives in a persistent scratch sized when the adapter loads
// (reserve_lora_scratch); the engine invalidates decode graphs on adapter swap.
// Mixed adapters (server.lora_batch_adapters > 1, roadmap row 129): every row count takes the gathered
// pair lora_delta_rows_gathered, each row reading its slot from the stream's row buffer, so a captured
// graph serves any adapter mix; prefill and decode run the same kernels.

#include "exec/steering/exec_steering.h"
#include "memory/device_alloc_all.h"
#include "compute/gemm.h"
#include "compute/lora_rows.h"
#include "core/graph_epoch.h"
#include "core/logging.h"
#include "exec/inkling_forward.h"
#include "exec/inkling_registry.h"
#include "lora/lora_adapter.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace imp {

// Rows up to this run the graph-safe rows kernels (decode, batched decode, spec verify); above, cuBLAS
// (prefill, never captured).
constexpr int kLoraRowsMax = 32;

bool ExecSteering::reserve_lora_scratch(int max_rank) {
    // Generic: fp32 [kLoraRowsMax x max_rank] for decode rows + fp16 [max_tokens x max_rank] for prefill.
    // Inkling: fp32 [rows][max_rank] per q / k / v stream (inkling_lora_scratch_bytes). Mixed batches: fp32
    // [max(max_tokens, kLoraRowsMax) x max_rank], every row count runs the gathered pair. Grow-only.
    const size_t rows_mixed = static_cast<size_t>(std::max(svc_.max_tokens, kLoraRowsMax));
    const size_t need = svc_.inkling ? inkling_lora_scratch_bytes(svc_.inkling->rows_cap, max_rank)
                        : lora_batch_.active()
                            ? sizeof(float) * rows_mixed * static_cast<size_t>(max_rank)
                            : (sizeof(float) * kLoraRowsMax * static_cast<size_t>(max_rank)) +
                                  (sizeof(half) * static_cast<size_t>(svc_.max_tokens) * max_rank);
    if (need <= lora_scratch_sz_)
        return true;
    // The new buffer first: a failed grow keeps the active adapter's scratch.
    DeviceOwned<void> grown = DeviceOwned<void>::allocate_plain(need);
    if (!grown) {
        IMP_LOG_ERROR("LoRA: scratch alloc failed (%zu B)", need);
        return false;
    }
    const void* const before = lora_scratch_.get();
    lora_scratch_ = std::move(grown);
    lora_scratch_sz_ = need;
    // I3: lora_delta_ runs inside captured forwards (7 call sites); a larger adapter moves the scratch.
    (void)bump_graph_epoch_if_moved(before, lora_scratch_.get());
    wire_inkling_lora_();  // the active adapter's Inkling scratch moved with it
    return true;
}

void ExecSteering::set_lora(const LoraAdapter* adapter) {
    svc_.lora = adapter;
    if (adapter && !reserve_lora_scratch(adapter->max_rank())) {
        IMP_LOG_ERROR("LoRA: adapter disabled");
        svc_.lora = nullptr;
    }
    wire_inkling_lora_();
}

void ExecSteering::release_lora_scratch() {
    if (lora_scratch_) {
        lora_scratch_.reset();
        lora_scratch_sz_ = 0;
    }
}

// Inkling's forward applies the active adapter to q / k / v / o itself (InklingForward::delta_).
void ExecSteering::wire_inkling_lora_() {
    if (!svc_.inkling)
        return;
    InklingLora& l = svc_.inkling->lora;
    l = InklingLora{};
    if (!svc_.lora || !lora_scratch_)
        return;
    l.a = svc_.lora;
    const size_t plane = static_cast<size_t>(svc_.inkling->rows_cap) *
                         static_cast<size_t>(svc_.lora->max_rank());
    for (int i = 0; i < 3; ++i)
        l.t[i] = static_cast<float*>(lora_scratch_.get()) + (plane * static_cast<size_t>(i));
}

// Apply one projection's delta. x must be the projection INPUT in F16
// ([n, K] row-major, contiguous), y the projection OUTPUT ([n, N] F16);
// the delta accumulates into y.
void ExecSteering::lora_delta_(const LoraWeights& w, const void* x, void* y, int n, cudaStream_t stream) {
    const float s = svc_.lora->scale();
    // Decode rows (batched decode, spec verify) run inside captured graphs: the rows kernels, no cuBLAS.
    if (n <= kLoraRowsMax) {
        LoraRowsArgs a;
        a.A = static_cast<const half*>(w.A), a.B = static_cast<const half*>(w.B);
        a.r = w.r, a.K = w.K, a.N = w.N, a.scale = s;
        a.x = static_cast<const half*>(x), a.ldx = w.K;
        a.y = static_cast<half*>(y), a.ldy = w.N;
        a.rows = n;
        a.t = static_cast<float*>(lora_scratch_.get());
        lora_delta_rows(a, stream);
        return;
    }
    // Prefill: t = x · A^T  (gemm computes C = alpha · A_in @ B_w^T + beta · C
    // with B_w row-major [N, K] — exactly A's [r, K] layout).
    half* t_buf = reinterpret_cast<half*>(static_cast<float*>(lora_scratch_.get()) +
                                          (kLoraRowsMax * static_cast<size_t>(svc_.lora->max_rank())));
    int64_t x_shape[2] = {n, w.K};
    int64_t a_shape[2] = {w.r, w.K};
    int64_t t_shape[2] = {n, w.r};
    int64_t b_shape[2] = {w.N, w.r};
    int64_t y_shape[2] = {n, w.N};
    Tensor xt(const_cast<void*>(x), QType::F16, 2, x_shape, true);
    Tensor at(w.A, QType::F16, 2, a_shape, true);
    Tensor tt(t_buf, QType::F16, 2, t_shape, true);
    Tensor bt(w.B, QType::F16, 2, b_shape, true);
    Tensor yt(y, QType::F16, 2, y_shape, true);
    gemm(xt, at, tt, 1.0f, 0.0f, stream);
    gemm(tt, bt, yt, s, 1.0f, stream);
}

void ExecSteering::lora_on_(int layer, LoraProj p, const void* x, void* y, int n, cudaStream_t stream) {
    const LoraWeights* w = svc_.lora != nullptr ? svc_.lora->get(layer, p) : nullptr;
    if (w == nullptr)
        return;
    if (!lora_batch_.active()) {
        lora_delta_(*w, x, y, n, stream);
        return;
    }
    // Mixed batch (roadmap row 129): the view says some attached adapter adapts (layer, p); each row reads
    // its own slot. Every row count takes the gathered pair, so a captured forward replays for any mix.
    if (!lora_rows_ok_)
        return;
    LoraGatherArgs a;
    a.table = lora_batch_.table(layer, p);
    a.row_slot = lora_batch_.rows(stream);
    a.K = w->K, a.N = w->N, a.max_r = lora_batch_.max_rank();
    a.x = static_cast<const half*>(x), a.ldx = w->K;
    a.y = static_cast<half*>(y), a.ldy = w->N;
    a.rows = n;
    a.t = static_cast<float*>(lora_scratch_.get());
    if (a.table != nullptr && a.row_slot != nullptr)
        lora_delta_rows_gathered(a, stream);
}

void ExecSteering::lora_batch_sync() {
    if (lora_batch_.active())
        svc_.lora = lora_batch_.view();
}

void ExecSteering::lora_forward_begin_(int n, cudaStream_t stream) {
    lora_rows_ok_ = lora_batch_.active() && svc_.lora != nullptr && lora_batch_.rows_ready(n, stream);
}

}  // namespace imp
