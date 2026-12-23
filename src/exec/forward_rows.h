#pragma once

#include <algorithm>

namespace imp {

// Largest forward the executor sizes its workspace for (8192 rows: 1398 MiB on Flash-Next vs 411 at 2048).
inline constexpr int kMaxForwardRows = 8192;

// Rows per forward: min(seq, 4096), or up to the prefill chunk when it is larger (host-resident experts
// prefill in 8192-row chunks). The 2048 floor keeps decode batches and batched verify in range.
constexpr int forward_rows(int seq_len, int prefill_chunk) {
    const int cap = prefill_chunk > 4096 ? std::min(prefill_chunk, kMaxForwardRows) : 4096;
    const int rows = seq_len > 0 ? std::min(seq_len, cap) : cap;
    return prefill_chunk > 0 ? std::min(rows, std::max(prefill_chunk, 2048)) : rows;
}

// Default prefill chunk with host-resident experts: each chunk stages every touched expert, so pp32768 on
// Qwen3.8-Flash-Next reads 2378 tok/s at 2048-token chunks, 3448 at 4096, 4757 at 8192.
inline constexpr int kHostExpertPrefillChunk = kMaxForwardRows;

// SSM/GDN hybrids bound the workspace at 2048 rows unless the prefill chunk asks for more.
constexpr int hybrid_forward_rows_cap(int prefill_chunk) { return std::max(2048, prefill_chunk); }

// Rows the executor sizes its workspaces for, and the T2 plan its tenants (exec/workspace_sizes.h).
constexpr int workspace_rows(int seq_len, int prefill_chunk, bool hybrid) {
    const int rows = forward_rows(seq_len, prefill_chunk);
    return hybrid ? std::min(rows, hybrid_forward_rows_cap(prefill_chunk)) : rows;
}

}  // namespace imp
