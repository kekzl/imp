#pragma once

// Decode-quality gate for decode-only numerics changes (diagnostics.decode_logits_dump / _ref): the
// reference arm writes the fp32 logits of every teacher-forced decode row, a candidate arm forced
// through the same tokens reads them back and accumulates KL(ref || this) and argmax agreement.
// Gate and method: tools/analysis/decode_gate.sh. Dump row = int32 vocab, int32 forced token, fp32[vocab].

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace imp {

// Index of the largest logit; the lowest index wins a tie (same rule as greedy sampling).
[[nodiscard]] int logits_argmax(const float* x, int n);

// KL(softmax(ref) || softmax(x)) in nats, double accumulation; 0 for identical rows.
[[nodiscard]] double logits_kl(const float* ref, const float* x, int n);

struct DecodeGateSummary {
    long rows = 0;
    long top1_forced = 0;  // argmax == the forced token (the reference arm's control: 100 %)
    long ref_rows = 0;     // rows compared against the reference dump
    long top1_ref = 0;     // argmax == the reference row's argmax
    double kl_mean = 0.0;
    double kl_p99 = 0.0;
    double kl_max = 0.0;
};

// Sorted-copy percentile (nearest rank), 0 for an empty set.
[[nodiscard]] double kl_percentile(std::vector<double> v, double pct);

class DecodeLogitsDiag {
public:
    DecodeLogitsDiag(const std::string& dump_path, const std::string& ref_path);
    ~DecodeLogitsDiag();
    DecodeLogitsDiag(const DecodeLogitsDiag&) = delete;
    DecodeLogitsDiag& operator=(const DecodeLogitsDiag&) = delete;

    // One forced decode row: the logits that scored `forced`. last = the request's final forced row,
    // which logs the cumulative summary.
    void row(const float* logits, int vocab, int32_t forced, bool last);
    [[nodiscard]] DecodeGateSummary summary() const;

private:
    FILE* dump_ = nullptr;
    FILE* ref_ = nullptr;
    bool ref_ok_ = false;
    std::vector<float> ref_row_;
    std::vector<double> kl_;
    long rows_ = 0;
    long top1_forced_ = 0;
    long top1_ref_ = 0;
};

}  // namespace imp
