#include "exec/executor.h"
#include "exec/workspace_sizes.h"
#include "exec/workspace.h"
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace imp {

void Workspace::resize_workspace(int new_max_tokens, cudaStream_t stream) {
    if (!try_resize_workspace(new_max_tokens, stream))
        throw std::runtime_error("shared workspace: grow to " + std::to_string(new_max_tokens) +
                                 " rows failed, the forward would overrun the old buffer");
}

bool Workspace::try_resize_workspace(int new_max_tokens, cudaStream_t stream) {
    // Grow branch routes through vram_alloc/vram_free (not stream-ordered), so nothing here
    // needs `stream`. Parameter stays: eight call sites pass it, matching the stream-ordered
    // variant this branch would take if it ever goes live.
    (void)stream;
    if (new_max_tokens == shared_workspace_max_tokens_ || new_max_tokens <= 0)
        return true;
    new_max_tokens = std::min(new_max_tokens, *max_tokens_);  // never exceed init-time max

    // Phase sizes at a token count; *max_tokens_ reads as that count while they are computed.
    const auto size_phases_at = [this](int rows) {
        const int saved_max = *max_tokens_;
        *max_tokens_ = rows;
        compute_shared_sizes(rows);
        *max_tokens_ = saved_max;
    };
    size_phases_at(new_max_tokens);

    size_t new_shared = std::max({attn_shared_size_, ffn_shared_size_, moe_shared_size_, ssm_shared_size_});
    if (new_shared == 0)
        return true;

    if (new_shared > shared_workspace_size_) {
        // Only reallocate when growing, through the SAME allocator that owns the buffer
        // (allocate_shared_workspace/free_workspace via vram_alloc/vram_free). Mixing
        // cudaFreeAsync with cudaMallocAsync here would repeat AUDIT B10's invalid pair.
        // The branch is unreachable today (allocate_shared_workspace sizes at max_tokens_, this
        // clamps to it, every phase term monotone in T); fixed rather than deleted because that
        // argument depends on surrounding code, not this branch.
        const auto take = [this](size_t b) {
            return DeviceOwned<void>::allocate(vram_alloc_, b, "shared_workspace");
        };
        if (!grow_keeping_old(shared_workspace_, shared_workspace_size_, new_shared, take)) {
            IMP_LOG_ERROR("Failed to resize shared workspace to %zu bytes", new_shared);
            size_phases_at(shared_workspace_max_tokens_);  // back to the kept rows
            return false;
        }
        bump_generation();  // arena moved: every captured graph recaptures
    }
    shared_workspace_max_tokens_ = new_max_tokens;
    return true;
}

Tensor ExecServices::view_tokens(const Tensor& buf, int n_tokens) const {
    // buf is always [max_tokens_, cols] from allocate_buffers.
    // Return a [n_tokens, cols] view. The view may be a writer: a small-M producer stamp on buf retires.
    smallm_xq_tag.touch(buf.data);
    prenorm.touch(buf.data);
    norm_fold.touch(buf.data);
    return slice_rows(buf, n_tokens);
}

Tensor ExecServices::block_norm_view(int n) const {
    const bool pre = prenorm.live();
    const bool fold = norm_fold.live();
    Tensor no = view_tokens(norm_out, n);
    prenorm.carry(pre);
    norm_fold.carry(fold);
    return no;
}

void ExecServices::identity_prenorm(const Tensor& h, const Tensor& no, cudaStream_t stream) const {
    if (hc_ledger.holds_input() && no.data == norm_out.data)
        return;  // hc_read_ wrote the block input into norm_out too
    device_copy_async(no.data, h.data, h.nbytes(),
                      stream);  // a kernel keeps the PDL chain, a memcpy node cut it
}

}  // namespace imp
