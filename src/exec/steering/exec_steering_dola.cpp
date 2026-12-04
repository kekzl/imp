// DoLa (core/dola.h): the forward stashes each armed row's residual at its candidate indices; before
// sampling the tier-aware LM head reads the stash (raw rows unless layer_norm, HF semantics) and
// compute/dola_contrast.cu turns the row's final logits into the contrast.

#include "exec/steering/exec_steering.h"
#include "compute/dola_contrast.h"
#include "core/logging.h"
#include "exec/output/exec_sampler.h"
#include "model/model.h"
#include "core/dola.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace imp {

namespace {

constexpr size_t kAlign = 256;

size_t align_up(size_t b) { return (b + kAlign - 1) & ~(kAlign - 1); }

// Scratch carve of one arming: stash | premature logits | final copies | LM-head row backup | work |
// selected.
struct DolaCarve {
    size_t stash = 0, prem = 0, finals = 0, backup = 0, work = 0, sel = 0, total = 0;
    int backup_rows = 0;
    DolaCarve(int slots, int rows, int max_c, int d, int V, int head_rows) {
        backup_rows = std::min(max_c, head_rows);  // the driver writes logits_ rows [0, min(C, batch))
        const size_t vb = static_cast<size_t>(V) * sizeof(float);
        prem = align_up(static_cast<size_t>(slots) * d * sizeof(half));
        finals = prem + align_up(static_cast<size_t>(slots) * vb);
        backup = finals + align_up(static_cast<size_t>(rows) * vb);
        work = backup + align_up(static_cast<size_t>(backup_rows) * vb);
        sel = work + align_up(static_cast<size_t>(rows) * 3 * (max_c + 1) * sizeof(float));
        total = sel + align_up(static_cast<size_t>(rows) * sizeof(int));
    }
};

}  // namespace

bool ExecSteering::set_dola_rows(std::vector<DolaRow> rows) {
    dola_rows_.clear();
    dola_base_.clear();
    if (rows.empty() || svc_.vram == nullptr)
        return rows.empty();
    int slots = 0;
    int max_c = 0;
    for (const auto& r : rows) {
        dola_base_.push_back(slots);
        slots += static_cast<int>(r.layers.size());
        max_c = std::max(max_c, static_cast<int>(r.layers.size()));
    }
    const auto& cfg = svc_.model->config();
    const DolaCarve cv(slots, static_cast<int>(rows.size()), max_c, cfg.d_model, cfg.vocab_size,
                       std::max(svc_.max_logit_tokens, 1));
    if (cv.total > dola_scratch_bytes_) {
        dola_scratch_bytes_ = 0;
        dola_scratch_ = VramOwned<char>(*svc_.vram, cv.total, "dola");
        if (dola_scratch_)
            dola_scratch_bytes_ = cv.total;
    }
    if (!dola_scratch_) {
        IMP_LOG_ERROR("dola: %zu bytes of scratch not allocatable, contrast off", cv.total);
        dola_base_.clear();
        return false;
    }
    dola_rows_ = std::move(rows);
    return true;
}

void ExecSteering::pre_layer_tap_(int n, cudaStream_t stream) { dola_tap_(0, n, stream); }

void ExecSteering::dola_tap_(int index, int n, cudaStream_t stream) {
    if (dola_rows_.empty())
        return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
        return;  // DoLa steps run eager; a capture must not bake the copies
    const size_t row_b = static_cast<size_t>(svc_.model->config().d_model) * sizeof(half);
    const char* src = static_cast<const char*>(svc_.hidden.data);
    for (size_t r = 0; r < dola_rows_.size(); ++r) {
        const DolaRow& dr = dola_rows_[r];
        if (dr.row < 0 || dr.row >= n)
            continue;
        for (size_t k = 0; k < dr.layers.size(); ++k)
            if (dr.layers[k] == index)
                IMP_CUDA_CHECK_LOG(
                    cudaMemcpyAsync(dola_scratch_.get() + ((static_cast<size_t>(dola_base_[r]) + k) * row_b),
                                    src + (static_cast<size_t>(dr.row) * row_b), row_b,
                                    cudaMemcpyDeviceToDevice, stream));
    }
}

void ExecSteering::dola_apply(const Tensor& logits, std::vector<int>& selected, cudaStream_t stream) {
    selected.assign(dola_rows_.size(), -1);
    if (dola_rows_.empty() || logits.data == nullptr || !svc_.initialized)
        return;
    const auto& cfg = svc_.model->config();
    const int d = cfg.d_model;
    const int V = cfg.vocab_size;
    const auto R = static_cast<int>(dola_rows_.size());
    int max_c = 0;
    for (const auto& r : dola_rows_)
        max_c = std::max(max_c, static_cast<int>(r.layers.size()));
    const DolaCarve cv(dola_base_.back() + static_cast<int>(dola_rows_.back().layers.size()), R, max_c, d, V,
                       std::max(svc_.max_logit_tokens, 1));
    char* base = dola_scratch_.get();
    auto* prem = reinterpret_cast<float*>(base + cv.prem);
    auto* finals = reinterpret_cast<float*>(base + cv.finals);
    auto* backup = reinterpret_cast<float*>(base + cv.backup);
    auto* work = reinterpret_cast<float*>(base + cv.work);
    auto* d_sel = reinterpret_cast<int*>(base + cv.sel);
    const size_t vb = static_cast<size_t>(V) * sizeof(float);
    const int64_t n_logit_rows = logits.ndim > 1 ? logits.shape[0] : 1;
    auto* lg_base = static_cast<char*>(logits.data);

    // The final rows first: the LM-head driver below writes logits_ rows [0, C), which this tensor may be.
    for (int r = 0; r < R; ++r)
        if (dola_rows_[r].logit_row < n_logit_rows)
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(finals + (static_cast<size_t>(r) * V),
                                               lg_base + (static_cast<size_t>(dola_rows_[r].logit_row) * vb),
                                               vb, cudaMemcpyDeviceToDevice, stream));
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(backup, svc_.logits.data, cv.backup_rows * vb, cudaMemcpyDeviceToDevice, stream));
    for (int r = 0; r < R; ++r) {
        const DolaRow& dr = dola_rows_[r];
        const auto c_n = static_cast<int64_t>(dr.layers.size());
        const int64_t shape[2] = {c_n, d};
        const Tensor rows(base + (static_cast<size_t>(dola_base_[r]) * d * sizeof(half)), QType::F16, 2,
                          shape, true);
        float* dst = prem + (static_cast<size_t>(dola_base_[r]) * V);
        sampler_.lm_rows_ = &rows;
        sampler_.lm_raw_ = !dr.layer_norm;
        // allow_w4a4_head=false: the FP16-activation head of batch-1 decode, as the logit lens.
        sampler_.for_each_lm_head_batch_(static_cast<int>(c_n), stream, /*allow_w4a4_head=*/false,
                                         [&](const Tensor& lg, int row0, int csz) {
                                             IMP_CUDA_CHECK_LOG(
                                                 cudaMemcpyAsync(dst + (static_cast<size_t>(row0) * V),
                                                                 lg.data, csz * vb, cudaMemcpyDeviceToDevice,
                                                                 stream));
                                         });
        sampler_.lm_rows_ = nullptr;
        sampler_.lm_raw_ = false;
    }
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(svc_.logits.data, backup, cv.backup_rows * vb, cudaMemcpyDeviceToDevice, stream));
    for (int r = 0; r < R; ++r) {
        const DolaRow& dr = dola_rows_[r];
        if (dr.logit_row >= n_logit_rows)
            continue;
        float* fin = finals + (static_cast<size_t>(r) * V);
        dola_contrast(fin, prem + (static_cast<size_t>(dola_base_[r]) * V),
                      static_cast<int>(dr.layers.size()), V, kDolaRelativeTop,
                      work + (static_cast<size_t>(r) * 3 * (max_c + 1)), d_sel + r, stream);
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(lg_base + (static_cast<size_t>(dr.logit_row) * vb), fin, vb,
                                           cudaMemcpyDeviceToDevice, stream));
    }
    std::vector<int> h_sel(R, -1);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h_sel.data(), d_sel, R * sizeof(int), cudaMemcpyDeviceToHost, stream));
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return;
    for (int r = 0; r < R; ++r)
        if (h_sel[r] >= 0 && h_sel[r] < static_cast<int>(dola_rows_[r].layers.size()))
            selected[r] = dola_rows_[r].layers[h_sel[r]];
}

}  // namespace imp
