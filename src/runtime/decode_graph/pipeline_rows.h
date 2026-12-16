#pragma once

// Which decode batches the pipelined path (decode_graph_pipeline.cpp) may chain, as a pure rule:
// DecodeGraphRunner::batch_eligible holds the engine state, this file the truth table.

namespace imp {

// A chained step replays the forward graph with no host work. PLE n-gram rows reach it only through the
// device gather, which serves batched rows (n >= 2, LayerExtras::ple_run_); one row stages them on the
// host and every replay reused stale rows (Qwen4-35B-A3B greedy: "<function_calls>" for "<function=").
constexpr bool pipeline_serves_rows(int n_rows, bool ngram_table, bool ple_device_live) {
    return n_rows >= 2 && (!ngram_table || ple_device_live);
}

}  // namespace imp
