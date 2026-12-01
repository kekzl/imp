#include "runtime/decode_logits_diag.h"

#include "core/logging.h"

#include <algorithm>
#include <cmath>

namespace imp {

int logits_argmax(const float* x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[best])
            best = i;
    return best;
}

namespace {

// log(sum(exp(x))) with the max shifted out.
double log_sum_exp(const float* x, int n, double mx) {
    double s = 0.0;
    for (int i = 0; i < n; ++i)
        s += std::exp(static_cast<double>(x[i]) - mx);
    return mx + std::log(s);
}

}  // namespace

double logits_kl(const float* ref, const float* x, int n) {
    if (n <= 0)
        return 0.0;
    const double lse_r = log_sum_exp(ref, n, ref[logits_argmax(ref, n)]);
    const double lse_x = log_sum_exp(x, n, x[logits_argmax(x, n)]);
    double kl = 0.0;
    for (int i = 0; i < n; ++i) {
        const double lp = static_cast<double>(ref[i]) - lse_r;
        const double lq = static_cast<double>(x[i]) - lse_x;
        const double p = std::exp(lp);
        if (p > 0.0)  // a -inf ref logit adds nothing (0 * -inf would be NaN)
            kl += p * (lp - lq);
    }
    return std::max(kl, 0.0);  // rounding can leave -1e-17 for identical rows
}

double kl_percentile(std::vector<double> v, double pct) {
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    const auto rank = static_cast<size_t>(std::ceil(pct / 100.0 * static_cast<double>(v.size())));
    return v[std::clamp<size_t>(rank, 1, v.size()) - 1];
}

DecodeLogitsDiag::DecodeLogitsDiag(const std::string& dump_path, const std::string& ref_path) {
    if (!dump_path.empty()) {
        dump_ = std::fopen(dump_path.c_str(), "wb");
        if (dump_ == nullptr)
            IMP_LOG_WARN("diagnostics.decode_logits_dump: cannot open %s", dump_path.c_str());
    }
    if (!ref_path.empty()) {
        ref_ = std::fopen(ref_path.c_str(), "rb");
        ref_ok_ = ref_ != nullptr;
        if (!ref_ok_)
            IMP_LOG_WARN("diagnostics.decode_logits_ref: cannot open %s", ref_path.c_str());
    }
}

DecodeLogitsDiag::~DecodeLogitsDiag() {
    if (dump_)
        std::fclose(dump_);
    if (ref_)
        std::fclose(ref_);
}

void DecodeLogitsDiag::row(const float* logits, int vocab, int32_t forced, bool last) {
    const int top = logits_argmax(logits, vocab);
    ++rows_;
    top1_forced_ += static_cast<long>(top == forced);
    if (dump_) {
        const int32_t head[2] = {vocab, forced};
        std::fwrite(head, sizeof(head), 1, dump_);
        std::fwrite(logits, sizeof(float), static_cast<size_t>(vocab), dump_);
    }
    if (ref_ok_) {
        int32_t head[2] = {0, 0};
        ref_row_.resize(static_cast<size_t>(vocab));
        // A ref row must describe the same position: same vocab, same forced token.
        ref_ok_ = std::fread(head, sizeof(head), 1, ref_) == 1 && head[0] == vocab && head[1] == forced &&
                  std::fread(ref_row_.data(), sizeof(float), ref_row_.size(), ref_) == ref_row_.size();
        if (!ref_ok_) {
            IMP_LOG_WARN(
                "diagnostics.decode_logits_ref: row %ld does not match (vocab %d / %d, token %d / %d); "
                "comparison stopped",
                rows_, head[0], vocab, head[1], forced);
        } else {
            kl_.push_back(logits_kl(ref_row_.data(), logits, vocab));
            top1_ref_ += static_cast<long>(logits_argmax(ref_row_.data(), vocab) == top);
        }
    }
    if (!last)
        return;
    if (dump_)
        std::fflush(dump_);
    const DecodeGateSummary s = summary();
    IMP_LOG_INFO(
        "decode gate: rows %ld, top1 vs forced %ld/%ld (%.2f%%); vs ref %ld rows: KL mean %.6f "
        "p99 %.6f max %.6f nats, top1 %ld/%ld (%.2f%%)",
        s.rows, s.top1_forced, s.rows, 100.0 * static_cast<double>(s.top1_forced) / s.rows, s.ref_rows,
        s.kl_mean, s.kl_p99, s.kl_max, s.top1_ref, s.ref_rows,
        s.ref_rows ? 100.0 * static_cast<double>(s.top1_ref) / s.ref_rows : 0.0);
}

DecodeGateSummary DecodeLogitsDiag::summary() const {
    DecodeGateSummary s;
    s.rows = rows_;
    s.top1_forced = top1_forced_;
    s.ref_rows = static_cast<long>(kl_.size());
    s.top1_ref = top1_ref_;
    double sum = 0.0;
    for (double k : kl_) {
        sum += k;
        s.kl_max = std::max(s.kl_max, k);
    }
    s.kl_mean = kl_.empty() ? 0.0 : sum / static_cast<double>(kl_.size());
    s.kl_p99 = kl_percentile(kl_, 99.0);
    return s;
}

}  // namespace imp
