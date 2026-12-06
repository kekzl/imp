// Device-driven expert cache: resolve kernel (lookup + LRU eviction + slot/scale writes)
// and gather kernel (zero-copy from mapped pinned host memory). Design: expert_cache_device.h.
#include "exec/expert_cache_device.h"
#include "compute/moe_topk_block.cuh"
#include "exec/expert_cache_device_kernels.cuh"
#include "exec/executor_helpers.h"
#include "exec/nvfp4_expert_offload.h"
#include "model/model.h"
#include "core/logging.h"

#include "memory/weight_snapshot.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstring>

namespace imp {

namespace {

using namespace expert_cache_kernels;  // NOLINT(google-build-using-namespace): shared resolve helpers

static_assert(kResolveThreads == BLOCK_SIZE, "the resolve block runs topk_gating_kernel's block code");
static_assert(kResolveSmemSlots >= kTopkSlotsPerThread * BLOCK_SIZE, "the router probs borrow the stamps");

// First of entries [0, j) routing expert e (an earlier row routed it too), -1 if none.
__device__ __forceinline__ int first_entry_of(const int* s_idx, int j, int e) {
    for (int q = 0; q < j; ++q)
        if (s_idx[q] == e)
            return q;
    return -1;
}

// Thread 0, after the last miss: publish the count, post tiered layers, count hits and misses.
__device__ __forceinline__ void resolve_finish(const DevExpertLayer& L, int n, int nmiss, int* n_miss_out,
                                               TierMailbox* mb, uint32_t* tier_seq, int layer) {
    *n_miss_out = nmiss;
    if (mb && nmiss > 0) {  // tiered: misses in mapped memory go to the tier thread; none, no round trip
        const uint32_t s = *tier_seq + 1;
        *tier_seq = s;
        mb->layer = layer;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&mb->req_seq) = s;
        __threadfence_system();
    }
    atomicAdd(&L.stats[0], static_cast<unsigned long long>(n - nmiss));
    atomicAdd(&L.stats[1], static_cast<unsigned long long>(nmiss));
    if (L.pf_count)
        *L.pf_count = 0;  // every pending slot is covered by this layer's gather event from here on
}

// Slot s in the next-layer prefetch list: 0 not listed, 2 still copying, 3 landed
// (every copy block counted in pf_done; its stores were fenced before the count).
__device__ __forceinline__ int pf_state(const DevExpertLayer& L, int s) {
    const int c = L.pf_count ? *L.pf_count : 0;
    for (int q = 0; q < c; ++q) {
        if (L.pf_slots[q] != s)
            continue;
        const uint32_t done = *static_cast<volatile uint32_t*>(L.pf_done);
        __threadfence();
        return done >= static_cast<uint32_t>(c * L.pf_blocks) ? 3 : 2;
    }
    return 0;
}

// Phase 3 of the resolve for entry i: commit a miss, write its slot, flag the waiting entries.
__device__ __forceinline__ void resolve_commit_entry(const DevExpertLayer& L, int i, int nk, const int* s_key,
                                                     const int* s_miss, const int* s_victim, const int* s_ord,
                                                     uint32_t clock, DevMissEntry* misses,
                                                     int32_t* slot_idx_out, int32_t* entry_miss,
                                                     bool tiered) {
    const int src = s_miss[i] < 0 ? s_ord[i] : i;  // an alias takes the slot of the entry it copies
    if (s_miss[i] == 1 && s_victim[i] >= 0)
        commit_miss(L, s_key[i], s_victim[i], s_ord[i], clock, misses);
    if (s_miss[i] == 1 && tiered)
        __threadfence_system();  // tiered: the host thread reads this entry after the mailbox post
    slot_idx_out[i] = s_victim[src];
    // A miss, or a hit on a prefetch still copying: the caller waits on the gather event, which follows both.
    if (entry_miss && (s_miss[src] == 1 || s_miss[src] == 2))
        entry_miss[i % nk] = 1;
    if (s_miss[i] >= 2)
        atomicAdd(&L.stats[3], 1ull);
    if (s_miss[i] == 2)
        atomicAdd(&L.stats[4], 1ull);
}

// One block for n_rows decode rows: expert_indices [n_rows * top_k], slot_idx_out [3][n_rows * top_k].
// Phase 1: every routed (proj, expert) looks itself up; an expert an earlier entry already routed aliases
// that entry; hits restamp their slot. Phase 2: misses, in order, each take the least recently stamped
// slot not used this step. Phase 3: one thread per miss updates the tables and writes its gather entry.
// entry_miss (optional, [n_rows * top_k]): 1 where any projection of (row, k) waits for the gather.
// rt.logits set (n_rows 1): phase 0 routes the row first (topk_gating_kernel's code, one launch less).
__global__ void expert_cache_resolve_kernel(DevExpertLayer L, const int32_t* __restrict__ expert_indices,
                                            int top_k, int n_rows, int32_t* __restrict__ slot_idx_out,
                                            DevMissEntry* __restrict__ misses, int* __restrict__ n_miss_out,
                                            TierMailbox* mb, uint32_t* tier_seq, int layer,
                                            int32_t* __restrict__ entry_miss, DevRouteTopk rt) {
    __shared__ int s_idx[kDevExpertMaxTopK * kDevExpertMaxRows];  // routed expert ids
    __shared__ float s_topv[kDevExpertMaxTopK];
    __shared__ float s_warp[kResolveThreads / 32];
    __shared__ int s_key[kMaxEntries];
    __shared__ int s_miss[kMaxEntries];    // 1 miss, 0 hit, 2 / 3 prefetch copying / landed, -1 alias
    __shared__ int s_victim[kMaxEntries];  // slot of a hit or a miss
    __shared__ int s_ord[kMaxEntries];     // miss ordinal in the gather list; alias: the entry it copies
    __shared__ int s_best[kResolveThreads / 32];
    __shared__ uint32_t s_bestv[kResolveThreads / 32];
    __shared__ uint32_t s_stamp[kResolveSmemSlots];
    __shared__ uint32_t s_clock;
    __shared__ int s_nmiss;

    const int tid = threadIdx.x;
    const int nk = n_rows * top_k;
    const int n = 3 * nk;
    if (tid == 0) {
        s_clock = ++(*L.clock);
        s_nmiss = 0;
    }
    if (entry_miss)
        for (int j = tid; j < nk; j += kResolveThreads)
            entry_miss[j] = 0;
    if (rt.logits) {  // the stamps load after phase 1: their array holds the probabilities until then
        float* s_probs = reinterpret_cast<float*>(s_stamp);
        gating_softmax_probs(rt.logits, L.n_experts, s_probs, s_warp);
        __syncthreads();
        topk_select_block(s_probs, nullptr, L.n_experts, top_k, s_idx, s_topv);
        if (tid == 0)
            gating_write_topk(s_idx, s_topv, top_k, rt.normalize, rt.indices, rt.weights);
    } else {
        for (int j = tid; j < nk; j += kResolveThreads)
            s_idx[j] = expert_indices[j];
    }
    __syncthreads();

    for (int i = tid; i < n; i += kResolveThreads) {
        const int proj = i / nk;
        const int j = i - (proj * nk);
        const int e = s_idx[j];
        const int key = (proj * L.n_experts) + e;
        s_key[i] = key;
        const int first = first_entry_of(s_idx, j, e);
        if (first >= 0) {
            s_miss[i] = -1;
            s_ord[i] = (proj * nk) + first;
            continue;
        }
        const int s = L.slot_of[key];
        s_miss[i] = s < 0 ? 1 : pf_state(L, s);
        s_victim[i] = s;
        if (s >= 0) {
            L.stamp[s] = s_clock;
            slot_idx_out[i] = s;
        }
    }
    __syncthreads();

    // Stamps in shared memory for the victim scans (hits restamped above are visible after the barrier).
    const bool stamps_in_smem = L.slots <= kResolveSmemSlots;
    if (stamps_in_smem)
        for (int s = tid; s < L.slots; s += kResolveThreads)
            s_stamp[s] = L.stamp[s];
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        if (s_miss[i] != 1)
            continue;
        const int best = lru_victim(L, s_stamp, stamps_in_smem, s_clock, s_best, s_bestv);
        if (tid == 0) {
            // victim < 0 cannot happen: slots >= 3 * top_k * n_rows is checked by the caller.
            s_victim[i] = best;
            if (best >= 0) {
                if (stamps_in_smem)
                    s_stamp[best] = s_clock;
                else
                    L.stamp[best] = s_clock;
                s_ord[i] = s_nmiss++;
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < n; i += kResolveThreads)
        resolve_commit_entry(L, i, nk, s_key, s_miss, s_victim, s_ord, s_clock, misses, slot_idx_out,
                             entry_miss, mb != nullptr);
    __syncthreads();
    if (tid == 0)
        resolve_finish(L, n, s_nmiss, n_miss_out, mb, tier_seq, layer);
}

// Prefill staging source for key: its VRAM slot when resident (no PCIe read), else src[key].
__device__ __forceinline__ DevExpertSrc stage_src(const DevExpertSrc* __restrict__ src, StageSlots v,
                                                  int key) {
    DevExpertSrc s = src[key];
    const int slot = v.slot_of ? v.slot_of[key] : -1;
    if (slot >= 0) {
        s.packed = v.pool + (static_cast<size_t>(slot) * v.slot_bytes);
        s.ms = s.packed + v.ms_off;
    }
    return s;
}

// grid (blocks_per_expert, n_experts, 3): block (x, e, p) copies its share of expert e's
// projection p into the stage buffer when the routing touched e (prefill staging).
__global__ void expert_stage_touched_kernel(const DevExpertSrc* __restrict__ src,
                                            const int32_t* __restrict__ expert_offsets,
                                            char* __restrict__ stage_buf, size_t proj_bytes, size_t pb,
                                            size_t mb, int n_experts, StageSlots slots) {
    const int e = blockIdx.y, p = blockIdx.z;
    if (expert_offsets[e + 1] == expert_offsets[e])
        return;
    const DevExpertSrc s = stage_src(src, slots, (p * n_experts) + e);
    if (!s.packed || !s.ms)
        return;
    char* base = stage_buf + (static_cast<size_t>(p) * proj_bytes);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t t0 = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    {
        const int4* sp = reinterpret_cast<const int4*>(s.packed);
        int4* dp = reinterpret_cast<int4*>(base + (static_cast<size_t>(e) * pb));
        for (size_t j = t0; j < pb / 16; j += stride)
            dp[j] = sp[j];
    }
    {
        const int4* sm = reinterpret_cast<const int4*>(s.ms);
        int4* dm = reinterpret_cast<int4*>(base + (static_cast<size_t>(n_experts) * pb) +
                                           (static_cast<size_t>(e) * mb));
        for (size_t j = t0; j < mb / 16; j += stride)
            dm[j] = sm[j];
    }
}

// Expert block [e0, e0 + gridDim.y) of up to two projections: grid (blocks_per_expert, n, slots),
// slot z holds projection proj_of_slot[z] at block-local index y (chunked prefill staging).
// b_ptrs set: an expert resident in a pool slot is not copied, b_ptrs[p * ptr_stride + e] = its
// packed bytes in the slot (the grouped GEMM reads them in place); a missed one is copied and
// points at the stage buffer. sfb_ptrs (set with b_ptrs): the plain micro-scales the same way, read raw by
// the grouped GEMM; without it they are always copied (the SfAtom conversion reads them).
__global__ void expert_stage_touched_range_kernel(const DevExpertSrc* __restrict__ src,
                                                  const int32_t* __restrict__ expert_offsets,
                                                  char* __restrict__ stage_buf, size_t proj_bytes, size_t pb,
                                                  size_t mb, int n_experts, int e0, int2 proj_of_slot,
                                                  StageSlots slots, const void** __restrict__ b_ptrs,
                                                  const void** __restrict__ sfb_ptrs, int ptr_stride) {
    const int i = blockIdx.y, e = e0 + i, z = blockIdx.z;
    const int p = z == 0 ? proj_of_slot.x : proj_of_slot.y;
    if (e >= n_experts)
        return;
    char* base = stage_buf + (static_cast<size_t>(z) * proj_bytes);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t t0 = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    int4* dp = reinterpret_cast<int4*>(base + (static_cast<size_t>(i) * pb));
    const int key = (p * n_experts) + e;
    const DevExpertSrc s = stage_src(src, slots, key);
    const size_t pi = (static_cast<size_t>(p) * ptr_stride) + e;
    int4* dm = reinterpret_cast<int4*>(base + (static_cast<size_t>(gridDim.y) * pb) +
                                       (static_cast<size_t>(i) * mb));
    if (expert_offsets[e + 1] == expert_offsets[e] || !s.packed || !s.ms) {
        if (b_ptrs != nullptr && t0 == 0)  // no rows: any valid address
            b_ptrs[pi] = base;
        if (sfb_ptrs != nullptr && t0 == 0)
            sfb_ptrs[pi] = base;
        return;
    }
    // A block wider than the stage buffer copies nothing: a key without a slot is read from its source.
    const bool wide = static_cast<size_t>(gridDim.y) * (pb + mb) > proj_bytes;
    const bool in_place = b_ptrs != nullptr &&
                          (wide || (slots.slot_of != nullptr && slots.slot_of[key] >= 0));
    if (b_ptrs != nullptr && t0 == 0)
        b_ptrs[pi] = in_place ? static_cast<const void*>(s.packed) : static_cast<const void*>(dp);
    if (sfb_ptrs != nullptr && t0 == 0)
        sfb_ptrs[pi] = in_place ? static_cast<const void*>(s.ms) : static_cast<const void*>(dm);
    if (!in_place) {
        const int4* sp = reinterpret_cast<const int4*>(s.packed);
        for (size_t j = t0; j < pb / 16; j += stride)
            dp[j] = sp[j];
    }
    if (in_place && sfb_ptrs != nullptr)
        return;  // the GEMM reads the slot's plain scales
    const int4* sm = reinterpret_cast<const int4*>(s.ms);
    for (size_t j = t0; j < mb / 16; j += stride)
        dm[j] = sm[j];
}

// One thread: waits until the tier thread acked the request the resolve kernel posted.
// A dead tier thread traps after 60 s instead of hanging the stream.
__global__ void expert_tier_wait_kernel(const TierMailbox* mb, const uint32_t* tier_seq) {
    const uint32_t s = *tier_seq;
    const volatile uint32_t* ack = &mb->ack_seq;
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (static_cast<int32_t>(*ack - s) < 0) {
        __nanosleep(200);
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 60ull * 1000 * 1000 * 1000) {
            printf("expert tier: no ack for request %u after 60 s\n", s);
            __trap();
        }
    }
    __threadfence_system();
}

// grid (blocks_per_copy, routed entries): block y copies miss y, packed block then micro-scales.
// Sizes per projection (key / n_experts): GGUF gate / up and down differ (Q4_K vs Q6_K), no micro-scales.
__global__ void expert_cache_gather_kernel(const DevMissEntry* __restrict__ misses,
                                           const int* __restrict__ n_miss, DevGatherBytes sz) {
    const int i = blockIdx.y;
    if (i >= *n_miss)
        return;
    const DevMissEntry m = misses[i];
    const int proj = m.key / sz.n_experts;
    // Selects, not a dynamic index: indexing the by-value parameter put it in a local frame.
    const auto pick = [proj](const size_t (&v)[3]) { return proj == 0 ? v[0] : (proj == 1 ? v[1] : v[2]); };
    const size_t packed_bytes = pick(sz.packed);
    const size_t ms_bytes = pick(sz.ms);
    const size_t ms_off = pick(sz.ms_off);
    if (!m.packed || (ms_bytes != 0 && !m.ms))
        return;  // tiered source the host node could not provide (logged there)
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t t0 = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    // Tiered write-back: the same thread reads the old element before it stores the new one.
    {
        const int4* s = reinterpret_cast<const int4*>(m.packed);
        int4* d = reinterpret_cast<int4*>(m.dst);
        int4* w = reinterpret_cast<int4*>(m.wb_packed);
        for (size_t j = t0; j < packed_bytes / 16; j += stride) {
            if (w)
                w[j] = d[j];
            d[j] = s[j];
        }
    }
    {
        const int4* s = reinterpret_cast<const int4*>(m.ms);
        int4* d = reinterpret_cast<int4*>(m.dst + ms_off);
        int4* w = reinterpret_cast<int4*>(m.wb_ms);
        for (size_t j = t0; j < ms_bytes / 16; j += stride) {
            if (w)
                w[j] = d[j];
            d[j] = s[j];
        }
    }
}

}  // namespace

bool DeviceExpertCache::init(const Model& model, ExpertLRUCache& cache, VRAMAllocator* alloc,
                             int top_k) {
    destroy();
    // NVFP4 slots carry a per-slot scale mirror; GGUF slots are raw blocks (layer_sources_ picks the kind).
    if (!cache.pool_ || (cache.nvfp4_slots_ && !cache.d_slot_scales_) || cache.n_experts_ <= 0)
        return false;
    if (top_k <= 0 || top_k > kDevExpertMaxTopK || cache.slots_per_layer_ < 3 * top_k)
        return false;
    cache_ = &cache;
    alloc_ = alloc;
    const int n_layers = cache.n_layers_;
    const int ne = cache.n_experts_;
    const int slots = cache.slots_per_layer_;

    // Host-side build of the source table, one entry per (layer, proj, expert).
    std::vector<DevExpertSrc> src(static_cast<size_t>(n_layers) * 3 * ne, DevExpertSrc{});
    std::vector<char> ready(n_layers, 0);
    std::vector<char> tiered(n_layers, 0);
    n_experts_ = ne;
    ms_off_.assign(static_cast<size_t>(n_layers) * 3, 0);
    packed_bytes_.assign(static_cast<size_t>(n_layers) * 3, 0);
    ms_bytes_.assign(static_cast<size_t>(n_layers) * 3, 0);
    for (int l = 0; l < n_layers; ++l) {
        const LayerSource s = cache.layer_cached(l) ? layer_sources_(model, l, cache.slot_size_, src)
                                                    : LayerSource::None;
        ready[l] = s != LayerSource::None ? 1 : 0;
        tiered[l] = s == LayerSource::Tier ? 1 : 0;
    }
    if (std::count(tiered.begin(), tiered.end(), 1) > 0 &&
        !init_tier_(model, tiered, top_k, host_pool_mib_)) {
        for (int l = 0; l < n_layers; ++l)
            if (tiered[l])
                ready[l] = tiered[l] = 0;
    }
    tiered_ = tiered;
    layers_ready_ = 0;
    for (int l = 0; l < n_layers; ++l)
        layers_ready_ += ready[l];
    if (layers_ready_ == 0) {
        destroy();
        return false;
    }

    // One device allocation: src table, slot_of, key_of_slot, stamp, clock, stats, misses.
    const size_t src_b = src.size() * sizeof(DevExpertSrc);
    const size_t slot_of_b = static_cast<size_t>(n_layers) * 3 * ne * sizeof(int32_t);
    const size_t key_b = static_cast<size_t>(n_layers) * slots * sizeof(int32_t);
    const size_t stamp_b = static_cast<size_t>(n_layers) * slots * sizeof(uint32_t);
    const size_t clock_b = static_cast<size_t>(n_layers) * sizeof(uint32_t);
    const size_t stats_b = 5 * sizeof(unsigned long long);
    const size_t miss_b = (static_cast<size_t>(kMaxEntries) * sizeof(DevMissEntry)) + 256;
    auto al = [](size_t v) { return (v + 255) / 256 * 256; };
    tables_bytes_ = al(src_b) + al(slot_of_b) + al(key_b) + al(stamp_b) + al(clock_b) + al(stats_b) +
                    al(miss_b);
    tables_ = DeviceOwned<void>::allocate(alloc_, tables_bytes_, "expert_cache_dev");
    if (!tables_) {
        destroy();
        return false;
    }
    char* base = static_cast<char*>(tables_.get());
    DevExpertSrc* d_src = reinterpret_cast<DevExpertSrc*>(base);
    base += al(src_b);
    int32_t* d_slot_of = reinterpret_cast<int32_t*>(base);
    base += al(slot_of_b);
    int32_t* d_key = reinterpret_cast<int32_t*>(base);
    base += al(key_b);
    uint32_t* d_stamp = reinterpret_cast<uint32_t*>(base);
    base += al(stamp_b);
    uint32_t* d_clock = reinterpret_cast<uint32_t*>(base);
    base += al(clock_b);
    d_stats_ = reinterpret_cast<unsigned long long*>(base);
    base += al(stats_b);
    d_misses_ = reinterpret_cast<DevMissEntry*>(base);
    d_n_miss_ = reinterpret_cast<int*>(base + (static_cast<size_t>(kMaxEntries) * sizeof(DevMissEntry)));
    d_tier_seq_ = reinterpret_cast<uint32_t*>(base +
                                              (static_cast<size_t>(kMaxEntries) * sizeof(DevMissEntry)) + 64);

    IMP_CUDA_CHECK_LOG(cudaMemcpy(d_src, src.data(), src_b, cudaMemcpyHostToDevice));
    IMP_CUDA_CHECK_LOG(cudaMemset(d_slot_of, 0xFF, slot_of_b));
    IMP_CUDA_CHECK_LOG(cudaMemset(d_key, 0xFF, key_b));
    IMP_CUDA_CHECK_LOG(cudaMemset(d_stamp, 0, stamp_b));
    IMP_CUDA_CHECK_LOG(cudaMemset(d_clock, 0, clock_b));
    IMP_CUDA_CHECK_LOG(cudaMemset(d_stats_, 0, stats_b));
    IMP_CUDA_CHECK_LOG(cudaMemset(d_n_miss_, 0, 64 + sizeof(uint32_t)));  // n_miss and the tier sequence

    layers_.assign(n_layers, DevExpertLayer{});
    for (int l = 0; l < n_layers; ++l) {
        if (!ready[l])
            continue;
        DevExpertLayer& L = layers_[l];
        L.src = d_src + (static_cast<size_t>(l) * 3 * ne);
        L.slot_of = d_slot_of + (static_cast<size_t>(l) * 3 * ne);
        L.key_of_slot = d_key + (static_cast<size_t>(l) * slots);
        L.stamp = d_stamp + (static_cast<size_t>(l) * slots);
        L.clock = d_clock + l;
        L.stats = d_stats_;
        L.pool = cache.layer_pool(l);
        L.slot_scales = cache.layer_slot_scales(l);
        L.slot_bytes = cache.slot_size_;
        L.n_experts = ne;
        L.slots = slots;
    }
    seen_host_generation_ = cache.host_generation_;
    IMP_LOG_INFO(
        "Device expert cache: %d/%d MoE layer(s) resolved and staged on the device "
        "(%d slots/layer, tables %.1f MiB, %d layer(s) from the host expert tier)",
        layers_ready_, n_layers, slots, tables_bytes_ / (1024.0 * 1024.0),
        static_cast<int>(std::count(tiered_.begin(), tiered_.end(), 1)));
    if (tier_) {
        tier_thread_ = std::thread([this] { tier_serve_(); });
        tier_warm_thread_ = std::thread([this] { tier_warm_(); });
    }
    return true;
}

void DeviceExpertCache::invalidate_(cudaStream_t stream) {
    for (const DevExpertLayer& L : layers_) {
        if (!L.src)
            continue;
        IMP_CUDA_CHECK_LOG(cudaMemsetAsync(L.slot_of, 0xFF, static_cast<size_t>(3) * L.n_experts * sizeof(int32_t), stream));
        IMP_CUDA_CHECK_LOG(cudaMemsetAsync(L.key_of_slot, 0xFF, static_cast<size_t>(L.slots) * sizeof(int32_t), stream));
        IMP_CUDA_CHECK_LOG(cudaMemsetAsync(L.stamp, 0, static_cast<size_t>(L.slots) * sizeof(uint32_t), stream));
    }
}

void DeviceExpertCache::take_over(cudaStream_t stream) {
    if (!cache_ || layers_ready_ == 0)
        return;
    if (cache_->host_generation_ != seen_host_generation_) {
        // The host path filled slots since we last looked: our tables name occupants that
        // are gone. Forget everything; the pool is ours again from here.
        invalidate_(stream);
        seen_host_generation_ = cache_->host_generation_;
    }
    cache_->device_dirty_ = true;
}

StageSlots DeviceExpertCache::stage_slots_(int layer) const {
    if (layer_tiered(layer) || !cache_ || cache_->host_generation_ != seen_host_generation_)
        return {};
    const DevExpertLayer& L = layers_[layer];
    return {L.slot_of, L.pool, L.slot_bytes, ms_off_[(static_cast<size_t>(layer) * 3) + 1]};
}

bool DeviceExpertCache::stage_touched(int layer, const int32_t* expert_offsets, char* stage_buf,
                                      size_t proj_bytes, size_t pb, size_t mb,
                                      cudaStream_t stream) {
    if (!layer_ready(layer) || !expert_offsets || !stage_buf || pb % 16 != 0 || mb % 16 != 0)
        return false;
    const DevExpertLayer& L = layers_[layer];
    for (int p = 0; p < 3; ++p) {
        const size_t i = (static_cast<size_t>(layer) * 3) + p;
        if (packed_bytes_[i] != pb || ms_bytes_[i] != mb)
            return false;
    }
    if (static_cast<size_t>(L.n_experts) * (pb + mb) > proj_bytes)
        return false;
    const DevExpertSrc* src = layer_tiered(layer)
                                  ? tier_stage_src_(layer, expert_offsets, 0, L.n_experts, -1, -1, stream)
                                  : L.src;
    if (!src)
        return false;
    const dim3 grid(16, L.n_experts, 3);
    expert_stage_touched_kernel<<<grid, 256, 0, stream>>>(src, expert_offsets, stage_buf, proj_bytes, pb, mb,
                                                          L.n_experts, stage_slots_(layer));
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

bool DeviceExpertCache::stage_touched_range(int layer, const int32_t* expert_offsets, char* stage_buf,
                                            size_t proj_bytes, size_t pb, size_t mb, int e0, int n, int proj0,
                                            int proj1, cudaStream_t stream, const void** b_ptrs,
                                            int ptr_stride, bool* b_ptrs_written, const void** sfb_ptrs) {
    if (b_ptrs_written)
        *b_ptrs_written = false;
    if (!layer_ready(layer) || !expert_offsets || !stage_buf || pb % 16 != 0 || mb % 16 != 0 || n <= 0)
        return false;
    const DevExpertLayer& L = layers_[layer];
    // In place only where no slot is ever evicted (every key has one): a read-in-place slot then
    // cannot change under the GEMM.
    if (!stages_in_place(layer) || !b_ptrs_written)
        b_ptrs = nullptr;
    if (b_ptrs == nullptr)
        sfb_ptrs = nullptr;
    const bool wide = static_cast<size_t>(n) * (pb + mb) > proj_bytes;
    if (wide && sfb_ptrs == nullptr)
        return false;
    for (int p : {proj0, proj1}) {
        if (p < 0)
            continue;
        const size_t i = (static_cast<size_t>(layer) * 3) + p;
        if (packed_bytes_[i] != pb || ms_bytes_[i] != mb)
            return false;
    }
    if (e0 < 0 || e0 >= L.n_experts)
        return false;
    const DevExpertSrc* src = layer_tiered(layer)
                                  ? tier_stage_src_(layer, expert_offsets, e0, n, proj0, proj1, stream)
                                  : L.src;
    if (!src)
        return false;
    const dim3 grid(16, n, proj1 < 0 ? 1 : 2);
    expert_stage_touched_range_kernel<<<grid, 256, 0, stream>>>(src, expert_offsets, stage_buf, proj_bytes,
                                                                pb, mb, L.n_experts, e0,
                                                                make_int2(proj0, proj1), stage_slots_(layer),
                                                                b_ptrs, sfb_ptrs, ptr_stride);
    IMP_CUDA_CHECK_LAUNCH();
    if (b_ptrs_written)
        *b_ptrs_written = b_ptrs != nullptr;
    return true;
}

void DeviceExpertCache::resolve_and_stage(int layer, const int32_t* expert_indices, int top_k, int n_rows,
                                          int32_t* slot_idx_out, cudaStream_t stream,
                                          const DevRouteTopk& route) {
    resolve(layer, expert_indices, top_k, n_rows, slot_idx_out, nullptr, stream, route);
    gather(layer, top_k, n_rows, stream);
}

void DeviceExpertCache::resolve(int layer, const int32_t* expert_indices, int top_k, int n_rows,
                                int32_t* slot_idx_out, int32_t* entry_miss, cudaStream_t stream,
                                const DevRouteTopk& route) {
    take_over(stream);
    const DevExpertLayer& L = layers_[layer];
    const bool tier = layer_tiered(layer);
    IMP_CHECK(n_rows >= 1 && n_rows <= (tier ? 1 : kDevExpertMaxRows) && L.slots >= 3 * top_k * n_rows,
              "expert cache resolve: %d rows at top_k %d exceed layer %d (%d slots, tiered %d)", n_rows,
              top_k, layer, L.slots, static_cast<int>(tier));
    IMP_CHECK(route.logits == nullptr || (n_rows == 1 && route.indices && route.weights),
              "expert cache resolve: in-kernel routing needs one row and both outputs (layer %d)", layer);
    DevMissEntry* misses = tier ? tier_misses_d_ : d_misses_;
    int* n_miss = tier ? tier_n_miss_d_ : d_n_miss_;
    expert_cache_resolve_kernel<<<1, kResolveThreads, 0, stream>>>(L, expert_indices, top_k, n_rows,
                                                                   slot_idx_out, misses, n_miss,
                                                                   tier ? tier_mb_d_ : nullptr, d_tier_seq_,
                                                                   layer, entry_miss, route);
    IMP_CUDA_CHECK_LAUNCH();
}

void DeviceExpertCache::gather(int layer, int top_k, int n_rows, cudaStream_t stream) {
    const bool tier = layer_tiered(layer);
    if (tier) {  // the tier thread makes the missed units resident and fills their sources
        expert_tier_wait_kernel<<<1, 1, 0, stream>>>(tier_mb_d_, d_tier_seq_);
        IMP_CUDA_CHECK_LAUNCH();
    }
    const dim3 grid(kDevExpertGatherBlocks, 3 * top_k * n_rows);
    expert_cache_gather_kernel<<<grid, 256, 0, stream>>>(tier ? tier_misses_d_ : d_misses_,
                                                         tier ? tier_n_miss_d_ : d_n_miss_,
                                                         gather_bytes_(layer));
    IMP_CUDA_CHECK_LAUNCH();
}

// Per-projection sizes (the pool was sized for the largest): NVFP4 layers have one layout for all
// three, GGUF gate / up and down can differ.
DevGatherBytes DeviceExpertCache::gather_bytes_(int layer) const {
    DevGatherBytes sz{};
    sz.n_experts = n_experts_;
    for (int p = 0; p < 3; ++p) {
        const size_t i = (static_cast<size_t>(layer) * 3) + p;
        sz.packed[p] = packed_bytes_[i];
        sz.ms[p] = ms_bytes_[i];
        sz.ms_off[p] = ms_off_[i];
    }
    return sz;
}

void DeviceExpertCache::destroy() {
    if (d_stats_) {
        unsigned long long h[5] = {0, 0, 0, 0, 0};
        if (cudaMemcpy(h, d_stats_, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess &&
            h[0] + h[1] > 0)
            IMP_LOG_INFO(
                "Device expert cache stats: %llu hits, %llu misses (%.1f%% hit rate), %llu prefetched, "
                "%llu of them routed (%llu still copying)",
                h[0], h[1], 100.0 * static_cast<double>(h[0]) / static_cast<double>(h[0] + h[1]), h[2], h[3],
                h[4]);
    }
    free_prefetch_();
    if (tier_) {
        const HostExpertTier::Stats s = tier_->stats();
        if (s.hits + s.misses > 0)
            IMP_LOG_INFO(
                "Host expert tier stats: %llu hits, %llu misses (%.1f%% hit rate), %.2f GiB read in %.1f s "
                "(%llu direct, %llu buffered, %llu mapped copies), %llu VRAM write-backs",
                static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.misses),
                100.0 * static_cast<double>(s.hits) / static_cast<double>(s.hits + s.misses),
                s.bytes_read / (1024.0 * 1024.0 * 1024.0), s.read_ms / 1000.0,
                static_cast<unsigned long long>(s.direct_reads),
                static_cast<unsigned long long>(s.buffered_reads), static_cast<unsigned long long>(s.copies),
                static_cast<unsigned long long>(s.writebacks));
    }
    tier_stop_.store(true, std::memory_order_release);
    if (tier_warm_thread_.joinable())
        tier_warm_thread_.join();
    if (tier_thread_.joinable()) {
        tier_thread_.join();
        if (tier_timing_.calls > 0)
            IMP_LOG_INFO("Host expert tier: %llu decode requests, %.1f ms serving, %.1f ms between them",
                         tier_timing_.calls, tier_timing_.busy_ms, tier_timing_.gap_ms);
    }
    tier_timing_ = TierTiming{};
    tier_stop_.store(false, std::memory_order_relaxed);
    tier_.reset();
    tier_io_ = PinnedBuffer();
    tier_arena_ = PinnedBuffer();
    tiered_.clear();
    tier_misses_ = tier_misses_d_ = nullptr;
    tier_n_miss_ = tier_n_miss_d_ = nullptr;
    tier_stage_src_h_ = tier_stage_src_d_ = nullptr;
    tier_mb_ = tier_mb_d_ = nullptr;
    d_tier_seq_ = nullptr;
    tables_.reset();
    tables_bytes_ = 0;
    d_misses_ = nullptr;
    d_n_miss_ = nullptr;
    d_stats_ = nullptr;
    layers_.clear();
    ms_off_.clear();
    packed_bytes_.clear();
    ms_bytes_.clear();
    layers_ready_ = 0;
    cache_ = nullptr;
}

}  // namespace imp
