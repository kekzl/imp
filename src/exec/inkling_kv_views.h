#pragma once
// Where one Inkling slot's attention K/V live (B-111 S2): per application a view of the slot's sliding ring
// in the slab, or for the full-attention applications the engine's paged pool (or K/V of the slot's own,
// standalone) read through the slot's block table.

#include "exec/inkling_arena.h"
#include "exec/inkling_slab_layout.h"
#include "model/inkling_config.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace imp {

class InklingKvViews {
public:
    // The applications of c; the sliding ones' rings in the slot region st (layout sl; null = none).
    void place(const InklingConfig& c, const InklingSlabLayout& sl, std::byte* st);
    // The block table for max_ctx positions and the lookahead rows past them and, own, the full-attention
    // K/V behind it (an identity table) from arena; false = an allocation or the table init failed.
    [[nodiscard]] bool init(int max_ctx, bool own, InklingArena& arena);
    // Pool K/V: k[l] / v[l] = base of pool layer l (inkling_kv_apps order, kKVBlockSize positions per
    // block, [pos][n_kv][hd] within one). The regions must outlive the forward and never move.
    [[nodiscard]] bool bind(std::span<half* const> k, std::span<half* const> v);
    // The sequence's block table for the next run(): n entries of d_table (device) copied on s. It must
    // cover position() + T + kInklingKvAhead of that call.
    void set_table(const int* d_table, int n, cudaStream_t s);
    // The table the full-attention K/V are read through (device, table_cap() entries, never moves).
    [[nodiscard]] const int* table() const { return blocks_; }
    [[nodiscard]] int table_cap() const { return n_blocks_; }
    // Positions the last set_table covers (a call and its lookahead rows stay below); K/V bound.
    [[nodiscard]] int rows() const { return table_rows_; }
    [[nodiscard]] bool bound() const { return kv_bound_; }
    // Application a's K / V: its ring, or the full-attention region (null = full attention not bound).
    [[nodiscard]] half* k(size_t a) const { return k_[a]; }
    [[nodiscard]] half* v(size_t a) const { return v_[a]; }
    // p's full-attention K/V are these, its rings off bytes from these.
    [[nodiscard]] bool follows(const InklingKvViews& p, intptr_t off) const;

private:
    const InklingConfig* c_ = nullptr;
    std::vector<half*> k_, v_;  // per application, views of the slot's rings (null: full attention)
    int* blocks_ = nullptr;
    int n_blocks_ = 0, table_rows_ = 0;
    bool kv_bound_ = false;
};

}  // namespace imp
