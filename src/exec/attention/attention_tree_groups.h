#pragma once

#include "compute/attention_paged.h"
#include "core/tensor.h"

#include <cstddef>

namespace imp {

// Draft trees of several requests: one launch per request over its rows, block tables and tree.
template <class Launch>
void for_tree_groups(const PagedDecodeTensorArgs& all, int groups, const Launch& launch) {
    const int rows = static_cast<int>(all.Q->shape[0]) / groups;
    for (int g = 0; g < groups; ++g) {
        const int row0 = g * rows;
        const Tensor q = all.Q->slice(row0, row0 + rows);
        Tensor o = all.O->slice(row0, row0 + rows);
        PagedDecodeTensorArgs a = all;
        a.Q = &q;
        a.O = &o;
        a.block_tables = all.block_tables + (static_cast<ptrdiff_t>(row0) * all.max_blocks_per_seq);
        a.context_lens = all.context_lens + row0;
        a.tree = all.tree + (static_cast<ptrdiff_t>(g) * (rows + 1));
        launch(a);
    }
}

}  // namespace imp
