#pragma once

#include "runtime/draft_tree.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace imp {

class VRAMAllocator;
struct NvFP4QuantResult;

struct DSparkOptions {
    bool fp8 = true;    // q / o / gate / up / down / lm_head as per-row E4M3 (half the propose bytes)
    bool graph = true;  // propose replays one CUDA graph, captured on the second call
    // Target checkpoint (.safetensors file or directory): embed_tokens / lm_head when the drafter ships none.
    std::string target_path;
    // Resident NVFP4 target head an NVFP4 drafter shares (null: uploaded from target_path). tensor_scale
    // gives plain logits: no output multiplier, the selector adds its scores to them.
    const NvFP4QuantResult* target_head = nullptr;
    bool lattice = false;  // DFlash2: every propose also returns its candidate lattice (lattice())
    // Requests whose context is held at once (DSparkDrafter::select); 1 without a key window (the K / V of
    // every further one would take max_ctx rows) or without NVFP4 weights (propose_many).
    int sequences = 1;
};

// DSpark / DFlash block drafter: 5 Qwen3 layers draft a block in one pass from the target's hidden states
// at target_layer_ids (concatenated, fc + hidden_norm). Three checkpoint layouts; DFlash2
// (RadixArk/Qwen4-35B-A3B-Dflash2, meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant: 2047-key window, conv,
// top-16 selector) in dspark_drafter_dflash2.cu, its NVFP4 weights in dspark_drafter_nvfp4.cpp; DSpark
// (deepseek-ai/dflash_qwen3_8b_block7, markov_rank 0): all block_size rows draft, own embed / lm_head; DFlash
// (z-lab/Qwen3-8B-DFlash-b16, architectures DFlashDraftModel): rows 1.. draft, dflash_config holds mask id +
// layers, embed / lm_head come from the target. Reference forward: tools/analysis/dspark_reference.py. One
// sequence per pass, DSparkOptions::sequences contexts; FP16 weights converted from the BF16 checkpoint.
class DSparkDrafter {
public:
    DSparkDrafter();
    ~DSparkDrafter();
    DSparkDrafter(const DSparkDrafter&) = delete;
    DSparkDrafter& operator=(const DSparkDrafter&) = delete;

    // Loads config.json + model.safetensors from `dir`. The checkpoint's embed_tokens / lm_head are kept
    // (identical to Qwen3-8B's). `max_ctx` sizes the context K/V; device memory through `alloc`. "" or a
    // reason.
    std::string load(VRAMAllocator& alloc, const std::string& dir, int target_d_model, int target_layers,
                     int max_ctx, cudaStream_t stream, const DSparkOptions& opt);
    // Proposes served by graph replay so far.
    int graph_replays() const;

    int block_size() const;
    // Tokens one propose returns: block_size for DSpark, block_size - 1 for DFlash.
    int draft_len() const;
    const std::vector<int>& target_layer_ids() const;
    // Columns of one context feature row: target_layer_ids().size() * d_model.
    int feature_dim() const;
    // Bytes the drafter holds on the device after load (weights + K/V + scratch).
    size_t device_bytes() const;

    // Contexts held; the calls below work on the selected one (0 after load).
    [[nodiscard]] int sequences() const;
    void select(int seq);

    // Forget the context (new request).
    void reset();
    // Rows of context held, and the position after the last one.
    int ctx_rows() const;
    int next_pos() const;

    // Appends `n` context rows (feature rows with leading dimension `ld` halves, device) at positions
    // pos0..pos0+n-1. Rows at positions >= pos0 already held are dropped first (rollback). n <= max rows.
    void append_ctx(const half* feat, int ld, int n, int pos0, cudaStream_t stream);

    // Drafts draft_len() tokens after `anchor` (the next token to feed, at position `pos`), for positions
    // pos + 1 ..: DSpark block row r predicts pos + r + 1 (anchor row included), DFlash row r >= 1 predicts
    // pos + r. Ends before a non-finite row (argmax outside the vocabulary). Syncs `stream`.
    std::vector<int32_t> propose(int32_t anchor, int pos, cudaStream_t stream);
    struct Query {
        int seq = 0;
        int32_t anchor = 0;
        int pos = 0;
    };
    // The same for several sequences in one pass, `queries` ascending by seq. Result i belongs to query i;
    // empty vectors when refused.
    std::vector<std::vector<int32_t>> propose_many(const std::vector<Query>& queries, cudaStream_t stream);
    // Candidate scores of query i of the last propose, valid until the next one; slots = 0 without
    // DSparkOptions::lattice.
    [[nodiscard]] DraftLattice lattice(int i = 0) const;

    // Rows one append_ctx call takes.
    static constexpr int kMaxAppendRows = 1024;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace imp
