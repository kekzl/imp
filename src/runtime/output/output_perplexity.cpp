// begin/end_perplexity_capture: chunked-prefill-aware teacher forcing (imp_perplexity), moved out of
// engine_scheduler.cpp (B-172 step 8b). See output_capture.h for the contract.

#include "runtime/output/output_capture.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "exec/executor.h"
#include "core/cuda_errors.h"
#include "core/logging.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace imp {

void OutputCapture::perplexity_chunk(int offset, int chunk_len, cudaStream_t stream) {
    if (!ppl_.active)
        return;
    svc_.executor->sampler().perplexity_nll_partial(ppl_.d_tokens.get(), ppl_.n, offset, chunk_len,
                                                    ppl_.d_nll.get(), stream, ppl_.d_match.get());
}

bool OutputCapture::begin_perplexity_capture(std::span<const int32_t> tokens) {
    const int n = static_cast<int>(tokens.size());
    if (ppl_.active || n < 2 || !svc_.executor) {
        return false;
    }
    // Both or none.
    ppl_.d_tokens = DeviceOwned<int32_t>::allocate_plain(static_cast<size_t>(n) * sizeof(int32_t));
    ppl_.d_nll = DeviceOwned<double>::allocate_plain(static_cast<size_t>(n) * sizeof(double));
    if (!ppl_.d_tokens || !ppl_.d_nll) {
        ppl_ = PplCapture{};
        return false;
    }
    // On the prefill stream that reads them: legacy-stream writes are not ordered before it (#2275).
    const cudaStream_t s = svc_.decode_stream;  // = Engine::prefill_stream()
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ppl_.d_tokens.get(), tokens.data(),
                                       static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    IMP_CUDA_CHECK_LOG(cudaMemsetAsync(ppl_.d_nll.get(), 0, static_cast<size_t>(n) * sizeof(double), s));
    // Greedy-agreement probe rides along for free (fused into the NLL max
    // pass); allocation failure just disables it.
    ppl_.d_match = DeviceOwned<int32_t>::allocate_plain(static_cast<size_t>(n) * sizeof(int32_t));
    if (ppl_.d_match)
        IMP_CUDA_CHECK_LOG(
            cudaMemsetAsync(ppl_.d_match.get(), 0, static_cast<size_t>(n) * sizeof(int32_t), s));
    ppl_.n = n;
    ppl_.active = true;
    return true;
}

bool OutputCapture::end_perplexity_capture(double* out_ppl) {
    if (!ppl_.active) {
        return false;
    }
    const int n = ppl_.n;
    // diagnostics.ppl_first/ppl_last: llama-perplexity comparability (see
    // config.h). Row i predicts token i+1; count rows [first, last].
    const int first = std::clamp(svc_.rc.diagnostics->ppl_first, 0, n - 2);
    const int cfg_last = svc_.rc.diagnostics->ppl_last;
    const int last = (cfg_last < 0) ? n - 2 : std::clamp(cfg_last, first, n - 2);
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());

    // Fixed-order host reduction over per-position NLLs (bit-reproducible:
    // same contract as GraphExecutor::perplexity_nll).
    std::vector<double> h_nll_pos(static_cast<size_t>(n), 0.0);
    IMP_CUDA_CHECK_LOG(cudaMemcpy(h_nll_pos.data(), ppl_.d_nll.get(), static_cast<size_t>(n) * sizeof(double),
                                  cudaMemcpyDeviceToHost));
    long match_sum = -1;
    if (ppl_.d_match) {
        std::vector<int32_t> h_match(static_cast<size_t>(n), 0);
        IMP_CUDA_CHECK_LOG(cudaMemcpy(h_match.data(), ppl_.d_match.get(),
                                      static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        match_sum = 0;
        for (int i = first; i <= last; ++i)
            match_sum += h_match[i];
    }
    ppl_.d_match.reset();
    ppl_.d_tokens.reset();
    ppl_.d_nll.reset();
    ppl_ = PplCapture{};

    // IMP_PPL_DUMP=1: sparse per-position NLL (first 16, every 16th, tail).
    // IMP_PPL_DUMP=full: every position, needed for cross-mode forensics:
    // the sparse form hid that per-position values diverge between chunked
    // and single-shot runs (#655).
    // A value containing '/' is a file path: "<row> <nll>" per row 0..n-2, %.6f, no debug log level needed
    // (tools/analysis/ppl_vs_vllm.py reads it).
    if (const std::string& path = svc_.rc.diagnostics->ppl_dump; path.find('/') != std::string::npos) {
        if (FILE* f = std::fopen(path.c_str(), "w")) {
            for (int i = 0; i < n - 1; ++i)
                std::fprintf(f, "%d %.6f\n", i, h_nll_pos[i]);
            std::fclose(f);
        } else {
            IMP_LOG_WARN("diagnostics.ppl_dump: cannot open %s", path.c_str());
        }
    } else if (!path.empty()) {
        const char* dump = path.c_str();
        const bool full = (strcmp(dump, "full") == 0);
        std::string nll_line;
        for (int i = 0; i < n - 1; ++i) {
            if (full || i < 16 || i % 16 == 0 || i > n - 6) {
                char buf[32];
                snprintf(buf, sizeof(buf), " [%d]=%.3f", i, h_nll_pos[i]);
                nll_line += buf;
            }
        }
        IMP_LOG_DEBUG("[PPL-DUMP] per-pos nll:%s", nll_line.c_str());
    }
    double h_nll = 0.0;
    for (int i = first; i <= last; ++i)
        h_nll += h_nll_pos[i];
    const int counted = last - first + 1;
    double ppl = std::exp(h_nll / static_cast<double>(counted));
    // A run that produced no NLL at all reports PPL = exp(0) = 1.0000, which
    // reads as a perfect score, the worst direction for a defect to fail in.
    // Exactly zero summed NLL over a non-empty span is impossible for a real
    // forward (every position contributes a positive term), so it is the
    // signature of a buffer nobody filled. Say that instead of printing a
    // number; the CLI's own result line is already unreachable on failure.
    if (counted > 0 && h_nll == 0.0) {
        IMP_LOG_WARN(
            "perplexity_nll: n=%d counted=%d but the summed NLL is exactly 0 - "
            "no forward filled this buffer. NOT a perplexity of 1.0; the run failed.",
            n, counted);
        // false, not true-with-1.0: this function's contract is "did a
        // perplexity happen", and the caller already turns false into a stderr
        // line and exit 1. Returning true here handed a sentinel to anyone who
        // asked for a number. *out_ppl is deliberately left untouched.
        return false;
    }
    IMP_LOG_INFO("perplexity_nll: n=%d first=%d last=%d counted=%d mean_nll=%.4f  PPL=%.4f", n, first, last,
                 counted, h_nll / counted, ppl);
    if (match_sum >= 0)
        IMP_LOG_INFO("greedy top1 match: %ld/%d (%.2f%%)", match_sum, counted,
                     100.0 * static_cast<double>(match_sum) / static_cast<double>(counted));
    if (out_ppl)
        *out_ppl = ppl;
    return true;
}

}  // namespace imp
