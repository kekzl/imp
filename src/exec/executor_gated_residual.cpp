// Qwen4Exp gated residual (hyper-connections) around every block. Math in compute/gated_residual.h.
//
// The blocks keep their convention (hidden_ in, hidden_ + block_out out, pre-norm inside). Here the
// pre-norm weight is null, so rmsnorm_for_smallm_ is the identity and the block sees exactly the
// mixed input the model expects. hc_write_ then recovers block_out = hidden_ - mixed and injects it
// into the hc streams, which is the only state that carries across layers.

#include "compute/gated_residual.h"
#include "compute/gemm.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/executor_helpers.h"

namespace imp {

namespace {
// Verify rows (2..4): row r gets its n = 1 hc_read + up-mix bits, from one launch per kernel (grid y = row),
// else the n = 1 kernels per row.
void hc_read_verify_rows(const Tensor& hw, const Tensor& norm_w, const Tensor& down, const Tensor& up,
                         const Tensor* inject, Tensor& normed, Tensor& low, Tensor& inj, Tensor& h,
                         Tensor& mixed, Tensor& no, int hc, int d, float eps, cudaStream_t stream) {
    if (hc_read_decode_rows(hw, norm_w, down, inject, normed, low, inj, hc, d, eps, stream, &up) &&
        hc_up_mix_decode_rows(low, up, normed, h, hc, d, stream, &mixed, &no))
        return;
    for (int r = 0; r < static_cast<int>(hw.shape[0]); ++r) {
        Tensor hw_r = hw.slice(r, r + 1), normed_r = normed.slice(r, r + 1), low_r = low.slice(r, r + 1);
        Tensor inj_r = inj.slice(r, r + 1), h_r = h.slice(r, r + 1), mixed_r = mixed.slice(r, r + 1);
        Tensor no_r = no.slice(r, r + 1);
        IMP_CHECK(hc_read_decode(hw_r, norm_w, down, inject, normed_r, low_r, inj_r, hc, d, eps, stream,
                                 &up) &&
                      hc_up_mix_decode(low_r, up, normed_r, h_r, hc, d, stream, &mixed_r, &no_r),
                  "gated residual: verify row %d declined the n = 1 hc kernels", r);
    }
}
}  // namespace

void GraphExecutor::hc_read_(const Tensor& norm_w, const Tensor& down, const Tensor& up, const Tensor* inject,
                             int n, cudaStream_t stream, bool write_first) {
    const auto& cfg = model_->config();
    const int hc = cfg.hc_count;
    const int d = cfg.d_model;
    Tensor hw = svc_.view_tokens(hc_hidden_, n);
    Tensor normed = svc_.view_tokens(hc_normed_, n);
    Tensor mixw = svc_.view_tokens(hc_mixw_, n);
    Tensor low = svc_.view_tokens(hc_low_, n);
    Tensor h = svc_.view_tokens(hidden_, n);
    Tensor mixed = svc_.view_tokens(hc_mixed_, n);

    Tensor inj = svc_.view_tokens(hc_inj_, n);
    // Verify rows (2..4): row r's block input gets the decode step's bits.
    if (cur_mode_.spec_verify && n >= 2 && n <= kSpecVerifyA16MaxRows) {
        if (write_first)
            hc_write_(n, stream);
        IMP_CHECK(hc_ledger_.read(false), "gated residual: verify hc_read (n=%d) skipped a write owed", n);
        Tensor no = svc_.view_tokens(norm_out_, n);
        hc_read_verify_rows(hw, norm_w, down, up, inject, normed, low, inj, h, mixed, no, hc, d,
                            cfg.rms_norm_eps, stream);
        return;
    }
    // write_first, n > 1: the previous block's hc_write runs inside the norm kernel (one pass over
    // hc_hidden_ instead of two); still set below = done there.
    if (write_first && !(n > 1 && hc_norm_inject(hw, norm_w, inject, normed, inj, hc, d, cfg.rms_norm_eps,
                                                 stream, &h, &mixed))) {
        hc_write_(n, stream);
        write_first = false;
    }
    // n = 1: norm + down + inject + activations, then up + mix: 2 launches per hc_read.
    // n > 1: norm + inject, down GEMM, up GEMM + silu + mix: 3 launches, mixw never in memory.
    bool low_raw = false;  // the down GEMM ran: silu(low / hc) still to apply (hc_up_mix folds it in)
    if (write_first ||
        !hc_read_decode(hw, norm_w, down, inject, normed, low, inj, hc, d, cfg.rms_norm_eps, stream, &up)) {
        const bool fused = write_first || (n > 1 && hc_norm_inject(hw, norm_w, inject, normed, inj, hc, d,
                                                                   cfg.rms_norm_eps, stream));
        if (!fused) {
            static LogOnce s_unfused_norm;
            if (s_unfused_norm.first())  // B-183: no local model reaches it (hc 4, d 8192 / 10240)
                IMP_LOG_WARN(
                    "gated residual: unfused hc_read norm + inject (n=%d hc=%d d=%d): no fused kernel serves "
                    "this shape",
                    n, hc, d);
            hc_grouped_rmsnorm(hw, norm_w, normed, hc, d, cfg.rms_norm_eps, stream);
        }
        gemm(normed, down, low, 1.0f, 0.0f, stream);  // [n, hc*d] x [lowrank, hc*d]^T
        low_raw = true;
        if (inject != nullptr && !fused) {
            gemm(normed, *inject, inj, 1.0f, 0.0f, stream);  // [n, hc*d] x [hc, hc*d]^T
            hc_inject_weights(inj, hc, stream);
        }
    }
    // Every route below writes the block input to h, mixed (= residual_) and norm_out: the block's pre-norm
    // is the identity, so it neither saves r = h nor copies no = h (exec_services.h).
    IMP_CHECK(hc_ledger_.read(write_first), "gated residual: hc_read (n=%d) %s a write %s owed", n,
              write_first ? "paid" : "skipped", write_first ? "none" : "one");
    Tensor no = svc_.view_tokens(norm_out_, n);
    if (n > 1 && hc_up_mix(low, up, normed, h, hc, d, stream, &mixed, &no, low_raw))
        return;
    if (low_raw)
        hc_silu_div(low, hc, stream);
    if (hc_up_mix_decode(low, up, normed, h, hc, d, stream, &mixed, &no))
        return;
    static LogOnce s_unfused_mix;
    if (s_unfused_mix.first())  // B-183: no local model reaches it
        IMP_LOG_WARN(
            "gated residual: unfused hc_read up GEMM + mix (n=%d hc=%d d=%d): no fused kernel serves this "
            "shape",
            n, hc, d);
    gemm(low, up, mixw, 1.0f, 0.0f, stream);  // [n, lowrank] x [hc*d, lowrank]^T
    hc_mix(mixw, normed, h, hc, d, stream, &mixed, &no);
}

bool GraphExecutor::hc_alloc_(int max_tokens) {
    if (!model_->profile().gated_residual)
        return true;
    const auto& cfg = model_->config();
    if (cfg.hc_count <= 0 || cfg.hc_lowrank <= 0) {
        IMP_LOG_ERROR("gated residual: hc_attn_norm present but hc_count=%d hc_lowrank=%d in the config",
                      cfg.hc_count, cfg.hc_lowrank);
        return false;
    }
    const int hc = cfg.hc_count;
    const int d = cfg.d_model;
    const size_t es = dtype_size(compute_dtype_);
    size_t slot = 0;
    auto mk = [&](Tensor& t, int cols, const char* tag) -> bool {
        const size_t bytes = align256(static_cast<size_t>(max_tokens) * cols * es);
        DeviceOwned<void>& own = hc_buf_[slot++];
        own = DeviceOwned<void>::allocate(vram_alloc_, bytes, tag);
        void* p = own.get();
        if (p == nullptr)
            return false;
        const int64_t shape[2] = {max_tokens, cols};
        t = Tensor(p, compute_dtype_, 2, shape, true);
        return true;
    };
    const bool ok = mk(hc_hidden_, hc * d, "hc_hidden") && mk(hc_normed_, hc * d, "hc_normed") &&
                    mk(hc_mixw_, hc * d, "hc_mixw") && mk(hc_low_, cfg.hc_lowrank, "hc_low") &&
                    mk(hc_inj_, hc, "hc_inj");
    // mixed lives in residual_: the block input then needs no r = h save (hc_ledger_).
    hc_mixed_ = svc_.view_tokens(residual_, max_tokens);
    if (ok)
        IMP_LOG_INFO("gated residual: hc=%d lowrank=%d, %d streams x %d wide, %.1f MiB for %d tokens", hc,
                     cfg.hc_lowrank, hc, d,
                     ((3.0 * hc * d) + cfg.hc_lowrank + hc) * max_tokens * es / (1024.0 * 1024.0),
                     max_tokens);
    return ok;
}

void GraphExecutor::hc_free_() {
    for (Tensor* t : {&hc_hidden_, &hc_normed_, &hc_mixw_, &hc_low_, &hc_inj_, &hc_mixed_})
        t->data = nullptr;
    // I5: allocation order = the order of the tensor list above.
    for (DeviceOwned<void>& b : hc_buf_)
        b.reset();
}

void GraphExecutor::hc_write_(int n, cudaStream_t stream) {
    IMP_CHECK(hc_ledger_.write(), "gated residual: hc_write (n=%d) with no write owed", n);
    const auto& cfg = model_->config();
    Tensor h = svc_.view_tokens(hidden_, n);
    Tensor mixed = svc_.view_tokens(hc_mixed_, n);
    Tensor inj = svc_.view_tokens(hc_inj_, n);
    Tensor hw = svc_.view_tokens(hc_hidden_, n);
    hc_write(hw, h, mixed, inj, cfg.hc_count, cfg.d_model, stream);
}

}  // namespace imp
