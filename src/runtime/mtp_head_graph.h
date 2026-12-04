#pragma once
// CUDA graphs of the batched MTP head pass (MtpDrafter::head_pass, the MTP head graph): one per
// (fed rows, requests, chain). First use eager (cuBLASLt picks and caches the shapes' algos), second use
// captured, then replayed; the scan nodes' smem follows the pass's largest position
// (mtp_scan_nodes_set_rows).

#include "compute/mtp_forward.h"  // MtpScanNodes
#include "core/cuda_raii.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace imp {

struct MtpHeadGraphKey {
    int n = 0;  // fed rows
    int m = 0;  // bound requests (draft rows)
    int chain = 0;  // chain levels after the first draft: 0..kMtpPassChainLevels
    int draw = 0;   // coupled draft draws: the rows' largest top_k, 0 = argmax drafts
    auto operator<=>(const MtpHeadGraphKey&) const = default;
};

// Bound: 1..3 requests x 1..9 fed rows each (51 (n, m) pairs, chain 3, 5 or 6 on the default ladder, 7 at
// mtp_batch_verify_k_streak 8) + 4 requests x 1..4 rows (13 pairs, chain 2, mtp_bound_verify_step_depth),
// once more with coupled MTP drafts (draw > 0).
inline constexpr size_t kMtpHeadGraphMax = 384;
// Consecutive capture / instantiate / launch failures before the cache turns itself off.
inline constexpr int kMtpHeadGraphMaxFailures = 2;

enum class MtpHeadGraphStep { Eager, Capture, Replay };

// What a pass does: replay a cached graph; capture on the second use of a key (the first warmed cuBLASLt);
// eager when the cache is off, full, or the key is new.
constexpr MtpHeadGraphStep mtp_head_graph_step(bool cached, int eager_uses, size_t n_graphs, bool doomed) {
    if (doomed)
        return MtpHeadGraphStep::Eager;
    if (cached)
        return MtpHeadGraphStep::Replay;
    return eager_uses >= 1 && n_graphs < kMtpHeadGraphMax ? MtpHeadGraphStep::Capture
                                                          : MtpHeadGraphStep::Eager;
}

struct MtpHeadGraph {
    CudaGraph graph;  // kept: scan.params point into it
    CudaGraphExec exec;
    MtpScanNodes scan;
    int eager_uses = 0;
    int n_out = 0;  // draft tokens the pass writes: m per draft level
    // Captured device pointers that are not fixed by the workspace: a change drops the graph.
    const void* hidden = nullptr;
    const void* head = nullptr;
    uint64_t epoch = 0;  // graph_epoch() before the capture (I3): another epoch drops the graph
};

struct MtpHeadGraphs {
    std::map<MtpHeadGraphKey, MtpHeadGraph> by_key;
    size_t n_graphs = 0;
    int failures = 0;
    bool doomed = false;
    long long replays = 0;
    std::vector<int32_t> h_out;  // the drafts' D2H destination (kMtpChainSlots * kMtpMaxChainK ints)
    std::vector<int32_t> h_top2;  // ranks 1-2 per draft row, copied with the drafts while d_top2 is on
};

}  // namespace imp
