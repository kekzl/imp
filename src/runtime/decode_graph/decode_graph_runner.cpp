// Async graph loop tables, KV pre-booking for the graph loops, constrained-pipeline teardown and the
// MoE decode-cache coverage check (B-172 step 6). The launches: decode_graph_loop.cpp,
// decode_graph_constrained.cpp.

#include "runtime/decode_graph/decode_graph_runner.h"

#include "core/logging.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/vram_query.h"
#include "model/model.h"
#include "runtime/engine_internal.h"
#include "runtime/request.h"
#include "runtime/stop/stop_and_snapshot.h"

#include <algorithm>
#include <utility>

namespace imp {

bool DecodeGraphRunner::loop_blocked(const Request& r, bool experts_on_host) const {
    // The device loop tracks a think block by single ids; a header opener (Muse Glimmer) needs the host.
    return svc_.model->ngram_table() != nullptr || experts_on_host || r.forcing() ||
           !stop_.vocab().think_open_seq.empty();
}

int DecodeGraphRunner::prepare_graph_loop(const Request& req, int swa_burst_cap, int step_limit) {
    const int kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    auto& kv_manager = *svc_.kv_manager;

    int remaining = req.max_tokens - static_cast<int>(req.output_tokens.size());
    if (remaining <= 0)
        return 0;

    // Reserves for the burst about to run, not the whole generation (#1636): the
    // launch is clamped to kDecodeBurst (128), 16 while another request
    // waits, or kSpecMissBurst (8); the loop relaunches per burst anyway.
    // With plan_tokens set (max_tokens = remaining context) reserve up to the planning horizon only,
    // or one request would pull the whole pool.
    int reserve_tokens = std::max(1, planning_max_tokens(req) - static_cast<int>(req.output_tokens.size()));
    if (step_limit > 0)
        reserve_tokens = std::min(reserve_tokens, step_limit);

    constexpr int kMaxLayersForConditionalGraph = 128;
    if (svc_.model->config().n_layers > kMaxLayersForConditionalGraph)
        return 0;

    {
        if (!vram_fits(0, 256ULL * 1024 * 1024))
            return 0;
    }

    // Pre-allocate KV blocks
    int ctx_len = req.context_len();
    int final_ctx = ctx_len + reserve_tokens;
    int blocks_needed = (final_ctx + kv_bs - 1) / kv_bs;
    int blocks_have = static_cast<int>(kv_manager.block_table(req.id).size());

    for (int b = blocks_have; b < blocks_needed; b++) {
        if (kv_manager.append_block(req.id) < 0)
            break;
    }

    int blocks_got = static_cast<int>(kv_manager.block_table(req.id).size());
    int capped = (blocks_got * kv_bs) - ctx_len;
    if (capped <= 0)
        return 0;
    int steps = std::min(capped, remaining);

    // SWA-aware sizing: the loop runs on-device with no host trim mid-burst, so
    // the WHOLE burst span needs live SWA blocks. Clamp to the SWA group's sized
    // span (the loop relaunches afterwards) and prepare the range up front.
    if (svc_.swa_sizing_active) {
        steps = std::min(steps, swa_burst_cap);
        if (steps <= 0)
            return 0;
        kv_manager.swa().trim(req.id, ctx_len);
        if (!kv_manager.swa().prepare(req.id, ctx_len, ctx_len + steps))
            return 0;
    }
    return steps;
}

bool DecodeGraphRunner::refresh_parked_tables(const Request& req, cudaStream_t stream) {
    const auto& bt = svc_.kv_manager->block_table(req.id);
    // SWA table must exist at matching length for a rearm (swa().prepare in
    // prepare_graph_loop already covered the new burst range).
    const auto& swa_bt = svc_.kv_manager->swa().table(req.id);
    const bool swa_ok = !svc_.swa_sizing_active || (async_.d_bt_swa != nullptr && swa_bt.size() == bt.size());
    if (async_.d_bt == nullptr || !swa_ok || static_cast<int>(bt.size()) > async_.capacity)
        return false;
    // Verify steps may have appended KV blocks since the park:
    // refresh the table contents (pointer/capacity baked in graph).
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(async_.d_bt, bt.data(), bt.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    if (svc_.swa_sizing_active)
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(async_.d_bt_swa, swa_bt.data(), swa_bt.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
    return true;
}

bool DecodeGraphRunner::stage_async_tables(const Request& req, int* pool_bt, int* pool_bt_swa, int pool_cap,
                                           AsyncTables& out, cudaStream_t stream) {
    const auto& full_bt = svc_.kv_manager->block_table(req.id);
    int max_blocks_per_seq = static_cast<int>(full_bt.size());
    const int max_seq_len = svc_.rt.max_seq_len;

    // Sized for everything this request can still reach, not today's table
    // (#1647): since #1636 the KV reservation is clamped per burst, so today's
    // table size is always outgrown by the next burst. One int/block: 2 KiB at an 8192-token ceiling.
    const int bt_kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    int bt_ctx_ceiling = req.context_len() +
                         std::max(0, req.max_tokens - static_cast<int>(req.output_tokens.size()));
    if (max_seq_len > 0)
        bt_ctx_ceiling = std::min(bt_ctx_ceiling, max_seq_len);
    const int bt_capacity = std::max(max_blocks_per_seq, (bt_ctx_ceiling + bt_kv_bs - 1) / bt_kv_bs);

    // Table from the serving metadata pool, a stable address the captured
    // graph can bake; cudaMalloc stays as the fallback for a pool that failed
    // at init (invariant I2).
    const bool pooled = pool_bt != nullptr && bt_capacity <= pool_cap &&
                        (!svc_.swa_sizing_active || pool_bt_swa != nullptr);
    int* d_bt = pooled ? pool_bt : nullptr;
    // Fallback allocations (2, one per table): freed on every failure exit (out's owners), moved
    // into async_ by adopt_async_tables on success. Empty on the pool path.
    if (!pooled) {
        out.own = DeviceOwned<int>::allocate_plain(static_cast<size_t>(bt_capacity) * sizeof(int));
        d_bt = out.own.get();
        if (d_bt == nullptr)
            return false;
    }
    // The tail past the live table is never read (kernels iterate over
    // max_context_len, stride by max_blocks_per_seq), but zeroing it keeps a
    // stray index pointing at block 0 rather than whatever the allocator returned.
    IMP_CUDA_CHECK_LOG(cudaMemsetAsync(d_bt, 0, static_cast<size_t>(bt_capacity) * sizeof(int), stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_bt, full_bt.data(), max_blocks_per_seq * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    int* d_bt_swa = nullptr;
    if (svc_.swa_sizing_active) {
        const auto& swa_bt = svc_.kv_manager->swa().table(req.id);
        bool swa_ok = static_cast<int>(swa_bt.size()) == max_blocks_per_seq;
        if (swa_ok && pooled)
            d_bt_swa = pool_bt_swa;
        else if (swa_ok) {
            out.swa_own = DeviceOwned<int>::allocate_plain(static_cast<size_t>(bt_capacity) * sizeof(int));
            d_bt_swa = out.swa_own.get();
            swa_ok = d_bt_swa != nullptr;
        }
        if (!swa_ok)
            return false;
        IMP_CUDA_CHECK_LOG(
            cudaMemsetAsync(d_bt_swa, 0, static_cast<size_t>(bt_capacity) * sizeof(int), stream));
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_bt_swa, swa_bt.data(), max_blocks_per_seq * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
    }
    out.d_bt = d_bt;
    out.d_bt_swa = d_bt_swa;
    out.capacity = bt_capacity;
    return true;
}

void DecodeGraphRunner::adopt_async_tables(AsyncTables&& t) {
    async_ = std::move(t);  // move-assign frees a previous fallback table
}

void DecodeGraphRunner::release_async_block_tables() {
    async_.own.reset();  // empty when the views are pool slices
    async_.swa_own.reset();
    async_.d_bt = nullptr;
    async_.d_bt_swa = nullptr;
}

void DecodeGraphRunner::teardown_constrained(bool synchronize) {
    auto& p = cpipe_;
    if (synchronize)
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(svc_.decode_stream));
    p.runner.invalidate();
    for (auto& own : p.own)  // empty on the pool path
        own.reset();
    p.d_bt = nullptr;
    p.d_token = nullptr;
    p.d_pos = nullptr;
    p.d_ctx = nullptr;
    p.d_banned = nullptr;  // engine-owned (StopVocab::d_banned_ids)
    // h_token and ev stay for the next pipeline; ~Engine releases them.
    p.req = nullptr;
    p.active = false;
    p.forward_in_flight = false;
    p.produced = 0;
    p.budget = 0;
}

void DecodeGraphRunner::check_moe_decode_cache_coverage(const std::function<void()>& demote) const {
    const auto& mcfg = svc_.model->config();
    // Coverage check: for prequant MoE, the nvfp4_moe decode cache is
    // all-or-nothing (mirrors executor_forward_moe.cu nvfp4_covers_layer). One
    // uncovered layer falls to host-args legacy, which throws under graph capture.
    if (mcfg.is_nvfp4_prequant && mcfg.n_experts > 0) {
        int moe_layers = 0, covered = 0, uncovered_on_device = 0;
        for (int i = 0; i < mcfg.n_layers; i++) {
            const auto& L = svc_.model->layer(i);
            bool has_experts = L.expert_up_packed.data != nullptr ||
                               (!L.expert_w_up.empty() && L.expert_w_up[0].data != nullptr);
            if (!has_experts)
                continue;
            moe_layers++;
            bool ok = L.nvfp4_moe_up_ptr != nullptr && L.nvfp4_moe_down_ptr != nullptr;
            if (ok && L.expert_gate_packed.data != nullptr)
                ok = L.nvfp4_moe_gate_ptr != nullptr;
            if (ok)
                covered++;
            else if (!L.expert_w_up.empty() && L.expert_w_up[0].on_device)
                uncovered_on_device++;  // host-resident layers go to the device expert cache instead
        }
        // #2180: an uncovered device-resident layer decodes on the legacy path, whose replay faulted.
        if (uncovered_on_device > 0)
            demote();
        // Host-resident uncovered layers are capture-safe when the device expert cache serves them.
        const bool host_rest_cached = uncovered_on_device == 0 &&
                                      svc_.executor->moe_runner().device_expert_cache_covers_host_layers();
        if (moe_layers > 0 && covered == moe_layers) {
            IMP_LOG_INFO(
                "NVFP4 decode caches: FULL (%d/%d MoE layers) — decode graph "
                "capture eligible",
                covered, moe_layers);
        } else if (moe_layers > 0 && host_rest_cached) {
            IMP_LOG_INFO(
                "NVFP4 decode caches: %d/%d MoE layers, the other %d served by the device "
                "expert cache - decode graph capture eligible",
                covered, moe_layers, moe_layers - covered);
        } else if (moe_layers > 0) {
            IMP_LOG_WARN(
                "NVFP4 decode caches: PARTIAL (%d/%d MoE layers covered): decode graph "
                "capture aborts unless the device expert cache serves the host-resident "
                "layers. Remedies: lower runtime.max_seq_len / max_batch_size, [vram] knobs.",
                covered, moe_layers);
        }
    }
}

}  // namespace imp
