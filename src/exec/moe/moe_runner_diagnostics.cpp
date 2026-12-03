// MoeRunner: the destructor-time expert diagnostics (diagnostics.moe_expert_hist, moe_expert_trace).

#include "core/config/diagnostics.h"
#include "core/dispatch_policy_fwd.h"
#include "core/logging.h"
#include "exec/moe/moe_runner.h"
#include "exec/moe_workspace.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace imp {

namespace {

// Writes the MoE expert-activation histogram and releases it, called from
// the destructor so it captures the whole process. Total is logged even
// when zero (a histogram that recorded nothing must not look like a flat
// distribution). Reading dispatch_policy() and freeing via vram_alloc_ from
// a destructor is safe by declaration order: Engine declares
// dispatch_policy_ and vram_alloc_ before executor_ (engine.h), so the
// executor is destroyed first and both are still alive; reordering those members would use-after-free.
void dump_moe_expert_hist(MoEWorkspace& moe, const DispatchPolicy& policy,
                          const std::vector<MoeRunner::MoeImbalance>& imb) {
    // Reads the imbalance counters (#1548) before releasing them, and releases
    // them BEFORE the early return below: they are allocated whenever a MoE
    // model runs a prefill, while the histogram needs a diagnostics key, so
    // tying their release to the histogram's presence would leak them normally.
    moe.imb_acc.reset();
    moe.imb_layers = 0;
    if (moe.expert_hist.get() == nullptr)
        return;
    const std::string& path = diagnostics_section(policy).moe_expert_hist;
    size_t n = static_cast<size_t>(moe.hist_layers) * moe.hist_experts;
    std::vector<unsigned int> h(n, 0u);
    cudaError_t rc = cudaMemcpy(h.data(), moe.expert_hist.get(), n * sizeof(unsigned int),
                                cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) {
        IMP_LOG_WARN("moe expert histogram: readback failed (%s) — not written", cudaGetErrorString(rc));
    } else {
        unsigned long long total = 0;
        for (unsigned int c : h)
            total += c;
        FILE* f = path.empty() ? nullptr : fopen(path.c_str(), "w");
        if (!f) {
            IMP_LOG_WARN("moe expert histogram: cannot open %s for writing", path.c_str());
        } else {
            fprintf(f, "{\n  \"n_layers\": %d,\n  \"n_experts\": %d,\n  \"top_k\": %d,\n", moe.hist_layers,
                    moe.hist_experts, moe.hist_top_k);
            fprintf(f, "  \"total_activations\": %llu,\n  \"counts\": [\n", total);
            for (int l = 0; l < moe.hist_layers; l++) {
                fprintf(f, "    [");
                for (int e = 0; e < moe.hist_experts; e++)
                    fprintf(f, "%s%u", e ? "," : "", h[(static_cast<size_t>(l) * moe.hist_experts) + e]);
                fprintf(f, "]%s\n", l + 1 < moe.hist_layers ? "," : "");
            }
            fprintf(f, "  ],\n");
            // Per-launch imbalance (#1548): the counts above are a whole-process
            // aggregate, which averages away the skew that decides cost. What sets the
            // grouped GEMM's M tile is max(M_e) at ONE launch; a run-sum cannot be read back into that.
            fprintf(f, "  \"per_layer_imbalance\": [\n");
            for (size_t l = 0; l < imb.size(); l++) {
                const double ratio = imb[l].mean_rows > 0.0 ? imb[l].mean_max / imb[l].mean_rows : 0.0;
                fprintf(f,
                        "    {\"layer\": %zu, \"launches\": %u, \"max_rows\": %u, "
                        "\"mean_max_rows\": %.2f, \"mean_rows\": %.2f, \"ratio\": %.2f}%s\n",
                        l, imb[l].launches, imb[l].peak_max, imb[l].mean_max, imb[l].mean_rows, ratio,
                        l + 1 < imb.size() ? "," : "");
            }
            fprintf(f, "  ]\n}\n");
            fclose(f);
            IMP_LOG_INFO("moe expert histogram: %llu activations over %d layers x %d experts -> %s", total,
                         moe.hist_layers, moe.hist_experts, path.c_str());
        }
    }
    moe.expert_hist.reset();
}

// Write the per-token expert trace (diagnostics.moe_expert_trace) and release
// it. Same destructor-ordering argument as the histogram above.
void dump_moe_expert_trace(MoEWorkspace& moe, const DispatchPolicy& policy) {
    if (moe.expert_trace.get() == nullptr)
        return;
    const std::string& path = diagnostics_section(policy).moe_expert_trace;
    unsigned int used = 0;
    cudaError_t rc = cudaMemcpy(&used, moe.trace_cursor.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (rc == cudaSuccess) {
        bool truncated = used > moe.trace_capacity;
        size_t n = std::min(static_cast<size_t>(used), moe.trace_capacity);
        std::vector<int> t(n, 0);
        if (n > 0)
            rc = cudaMemcpy(t.data(), moe.expert_trace.get(), n * sizeof(int), cudaMemcpyDeviceToHost);
        const int rec = 1 + moe.trace_top_k;
        size_t records = (rc == cudaSuccess) ? n / rec : 0;
        std::vector<float> w(records * moe.trace_top_k, 0.0f);
        if (!w.empty())
            rc = cudaMemcpy(w.data(), moe.trace_weights, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (rc != cudaSuccess)
            records = 0;
        FILE* f = path.empty() ? nullptr : fopen(path.c_str(), "w");
        if (!f) {
            IMP_LOG_WARN("moe expert trace: cannot open %s for writing", path.c_str());
        } else {
            fprintf(f, "{\n  \"top_k\": %d,\n  \"records\": %zu,\n  \"truncated\": %s,\n", moe.trace_top_k,
                    records, truncated ? "true" : "false");
            fprintf(f, "  \"trace\": [\n");
            for (size_t r = 0; r < records; r++) {
                fprintf(f, "    [");
                for (int j = 0; j < rec; j++)
                    fprintf(f, "%s%d", j ? "," : "", t[(r * rec) + j]);
                fprintf(f, "]%s\n", r + 1 < records ? "," : "");
            }
            fprintf(f, "  ],\n  \"weights\": [\n");
            for (size_t r = 0; r < records; r++) {
                fprintf(f, "    [");
                for (int j = 0; j < moe.trace_top_k; j++)
                    fprintf(f, "%s%.6g", j ? "," : "", static_cast<double>(w[(r * moe.trace_top_k) + j]));
                fprintf(f, "]%s\n", r + 1 < records ? "," : "");
            }
            fprintf(f, "  ]\n}\n");
            fclose(f);
            IMP_LOG_INFO("moe expert trace: %zu records (top_k=%d)%s -> %s", records, moe.trace_top_k,
                         truncated ? " TRUNCATED" : "", path.c_str());
        }
    } else {
        IMP_LOG_WARN("moe expert trace: cursor readback failed (%s)", cudaGetErrorString(rc));
    }
    moe.expert_trace.reset();  // also frees trace_weights (same allocation)
    moe.trace_cursor.reset();
    moe.trace_weights = nullptr;
}

}  // namespace

void MoeRunner::dump_moe_expert_diagnostics() {
    // moe_imbalance() reads the counters before the histogram dump releases them.
    dump_moe_expert_hist(svc_.moe, svc_.dispatch_policy(), moe_imbalance());
    dump_moe_expert_trace(svc_.moe, svc_.dispatch_policy());
}

}  // namespace imp
