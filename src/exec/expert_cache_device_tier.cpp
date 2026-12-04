// Host expert tier half of the device expert cache (#2621): which layers a mapped pinned slab or the
// tier serves, pool sizing, the mailbox thread that serves tiered decode misses, and tiered prefill
// staging. Kernels: expert_cache_device.cu.
#include "exec/expert_cache_device.h"
#include "exec/nvfp4_expert_offload.h"
#include "core/logging.h"
#include "memory/weight_snapshot.h"
#include "model/model.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace imp {

namespace {
constexpr int kMaxEntries = 3 * kDevExpertMaxTopK;

// Device view of a pointer inside one of the model's mapped pinned slabs, or null.
const char* device_view(const Model& model, const void* host_ptr) {
    const char* p = static_cast<const char*>(host_ptr);
    for (const PinnedBuffer& pin : model.host_pinned_allocs()) {
        const char* b = static_cast<const char*>(pin.data());
        if (!b || !pin.device() || p < b || p >= b + pin.bytes())
            continue;
        return static_cast<const char*>(pin.device()) + (p - b);
    }
    return nullptr;
}
}  // namespace

// One miss list, one size triple per layer: gate, up and down must share the slot layout
// (N x K and K x N have the same byte counts; a gated model always does). `b` = layer * 3.
bool DeviceExpertCache::layer_layout_uniform_(size_t b) const {
    for (int p = 0; p < 3; ++p) {
        if (packed_bytes_[b + p] == 0)
            continue;  // absent gate projection
        if (packed_bytes_[b + p] != packed_bytes_[b + 1] || ms_bytes_[b + p] != ms_bytes_[b + 1] ||
            ms_off_[b + p] != ms_off_[b + 1])
            return false;
    }
    return true;
}

// One layer's source table entries and slot sizes. Pinned: device views of the mapped slabs.
// Tier: every expert host-resident but not all in a mapped slab, and the tier is allowed.
DeviceExpertCache::LayerSource DeviceExpertCache::layer_sources_(const Model& model, int l, size_t slot_size,
                                                                 std::vector<DevExpertSrc>& src) {
    if (!cache_->nvfp4_slots_)
        return layer_sources_gguf_(model, l, slot_size, src);
    const int ne = n_experts_;
    const TransformerLayer& ly = model.layer(l);
    if (ly.expert_w_up.empty() || !ly.expert_w_up[0].data || ly.expert_w_up[0].on_device)
        return LayerSource::None;
    const std::vector<Tensor>* projs[3] = {&ly.expert_w_gate, &ly.expert_w_up, &ly.expert_w_down};
    bool unpinned = false;  // some expert outside a mapped slab: tier candidate
    const size_t b = static_cast<size_t>(l) * 3;
    for (int p = 0; p < 3; ++p) {
        const std::vector<Tensor>& ex = *projs[p];
        if (p == 0 && (ex.empty() || !ex[0].data))
            continue;  // non-gated model
        if (!nvfp4_host_experts_servable(ex) || static_cast<int>(ex.size()) != ne)
            return LayerSource::None;
        const auto layout = nvfp4_slot_layout(ex[0].shape[0], ex[0].shape[1] * 2);
        if (layout.slot_bytes() == 0 || layout.slot_bytes() > slot_size || layout.packed_bytes % 16 != 0 ||
            layout.ms_bytes % 16 != 0 || layout.packed_off() % 16 != 0)
            return LayerSource::None;
        ms_off_[b + p] = layout.packed_off();
        packed_bytes_[b + p] = layout.packed_bytes;
        ms_bytes_[b + p] = layout.ms_bytes;
        for (int e = 0; e < ne; ++e) {
            const char* dp = unpinned ? nullptr : device_view(model, ex[e].data);
            const char* dm = unpinned ? nullptr : device_view(model, ex[e].scales);
            unpinned = unpinned || !dp || !dm;
            src[((b + p) * ne) + e] = DevExpertSrc{dp, dm, ex[e].tensor_scale};
        }
    }
    if (!layer_layout_uniform_(b))
        return LayerSource::None;
    if (!unpinned)
        return LayerSource::Pinned;
    if (host_pool_mib_ < 0)
        return LayerSource::None;  // the host LRU path keeps this layer
    // A partly pinned layer goes fully to the tier: one source kind per layer.
    for (size_t i = b * ne; i < (b + 3) * ne; ++i)
        src[i].packed = src[i].ms = nullptr;
    return LayerSource::Tier;
}
// GGUF: each 3-D packed projection in one mapped pinned slab; a slot holds one projection's raw expert
// blocks at offset 0 (no micro-scales, scale 1). No tier: a layer outside a mapped slab stays on the host
// LRU.
DeviceExpertCache::LayerSource DeviceExpertCache::layer_sources_gguf_(const Model& model, int l,
                                                                      size_t slot_size,
                                                                      std::vector<DevExpertSrc>& src) {
    const int ne = n_experts_;
    const TransformerLayer& ly = model.layer(l);
    if (!ly.expert_up_packed.data || ly.expert_up_packed.on_device)
        return LayerSource::None;
    const Tensor* projs[3] = {&ly.expert_gate_packed, &ly.expert_up_packed, &ly.expert_down_packed};
    const size_t b = static_cast<size_t>(l) * 3;
    for (int p = 0; p < 3; ++p) {
        const Tensor& t = *projs[p];
        if (p == 0 && !t.data)
            continue;  // non-gated model
        if (!t.data || t.on_device || t.ndim < 3 || t.shape[0] != ne)
            return LayerSource::None;
        const size_t raw = static_cast<size_t>(t.shape[1]) * qtype_row_bytes(t.qtype, t.shape[2]);
        const char* base = device_view(model, t.data);
        if (!base || raw == 0 || raw > slot_size || raw % 16 != 0 ||
            reinterpret_cast<uintptr_t>(base) % 16 != 0)
            return LayerSource::None;
        packed_bytes_[b + p] = raw;
        for (int e = 0; e < ne; ++e)
            src[((b + p) * ne) + e] = DevExpertSrc{base + (static_cast<size_t>(e) * raw), nullptr, 1.0f};
    }
    return LayerSource::Pinned;
}

bool DeviceExpertCache::init_tier_(const Model& model, const std::vector<char>& tiered, int top_k,
                                   int host_pool_mib) {
    const int n_layers = static_cast<int>(tiered.size());
    const int ne = n_experts_;
    size_t pb = 0, mb = 0;
    int n_tiered = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (!tiered[l])
            continue;
        ++n_tiered;
        pb = std::max(pb, packed_bytes_[(static_cast<size_t>(l) * 3) + 1]);
        mb = std::max(mb, ms_bytes_[(static_cast<size_t>(l) * 3) + 1]);
    }
    const size_t unit = HostExpertTier::unit_bytes(pb, mb);
    const size_t need = static_cast<size_t>(n_tiered) * 3 * ne * unit;
    // Floor: one whole layer (touched-only prefill staging) plus one decode step.
    const size_t floor_b = ((static_cast<size_t>(3) * ne) + (3 * static_cast<size_t>(top_k))) * unit;
    size_t budget = 0;
    if (host_pool_mib > 0) {
        budget = static_cast<size_t>(host_pool_mib) << 20;
    } else {
        const size_t avail = host_mem_available_bytes();
        const size_t headroom = host_ram_headroom_bytes();  // max(6 GiB, 10 % RAM)
        budget = avail > headroom ? avail - headroom : 0;
    }
    // LRU for every unit plus the prefill scratch (one layer) is the most the tier can use.
    size_t bytes = std::min(budget, need + (static_cast<size_t>(3) * ne * unit)) / unit * unit;
    const auto t0 = std::chrono::steady_clock::now();
    while (bytes >= floor_b) {
        tier_arena_ = PinnedBuffer::acquire_filled(bytes, HostPinnedKind::Mapped, [](void*) {});
        if (!tier_arena_.empty())
            break;
        bytes = bytes / 4 * 3 / unit * unit;
    }
    if (tier_arena_.empty()) {
        IMP_LOG_WARN(
            "Host expert tier: not built (budget %.2f GiB, floor %.2f GiB for one layer); "
            "the host LRU path serves decode",
            budget / (1024.0 * 1024.0 * 1024.0), floor_b / (1024.0 * 1024.0 * 1024.0));
        return false;
    }
    const size_t io_b = (static_cast<size_t>(kMaxEntries) * sizeof(DevMissEntry)) + 256 +
                        (static_cast<size_t>(3) * ne * sizeof(DevExpertSrc)) + 64 + sizeof(TierMailbox);
    tier_io_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(), io_b, HostPinnedKind::Mapped);
    if (tier_io_.empty() || !tier_io_.device()) {
        tier_arena_ = PinnedBuffer();
        return false;
    }
    char* h = static_cast<char*>(tier_io_.data());
    char* d = static_cast<char*>(tier_io_.device());
    const size_t miss_b = static_cast<size_t>(kMaxEntries) * sizeof(DevMissEntry);
    std::memset(h, 0, io_b);
    tier_misses_ = reinterpret_cast<DevMissEntry*>(h);
    tier_misses_d_ = reinterpret_cast<DevMissEntry*>(d);
    tier_n_miss_ = reinterpret_cast<int*>(h + miss_b);
    tier_n_miss_d_ = reinterpret_cast<int*>(d + miss_b);
    tier_stage_src_h_ = reinterpret_cast<DevExpertSrc*>(h + miss_b + 256);
    tier_stage_src_d_ = reinterpret_cast<DevExpertSrc*>(d + miss_b + 256);
    const size_t mb_off = (miss_b + 256 + (static_cast<size_t>(3) * ne * sizeof(DevExpertSrc)) + 63) / 64 *
                          64;
    tier_mb_ = reinterpret_cast<TierMailbox*>(h + mb_off);
    tier_mb_d_ = reinterpret_cast<TierMailbox*>(d + mb_off);

    tier_ = std::make_unique<HostExpertTier>(static_cast<char*>(tier_arena_.data()),
                                             static_cast<char*>(tier_arena_.device()), tier_arena_.bytes(),
                                             unit, n_layers * 3 * ne, 32, 3 * ne);
    for (int l = 0; l < n_layers; ++l) {
        if (!tiered[l])
            continue;
        const TransformerLayer& ly = model.layer(l);
        const std::vector<Tensor>* projs[3] = {&ly.expert_w_gate, &ly.expert_w_up, &ly.expert_w_down};
        for (int p = 0; p < 3; ++p) {
            const std::vector<Tensor>& ex = *projs[p];
            if (static_cast<int>(ex.size()) != ne)
                continue;  // absent gate projection
            const size_t i = (static_cast<size_t>(l) * 3) + p;
            for (int e = 0; e < ne; ++e)
                tier_->set_source(static_cast<int>((i * ne) + e),
                                  {ex[e].data, packed_bytes_[i], ex[e].scales, ms_bytes_[i]});
        }
    }
    tier_->bind_files();
    IMP_LOG_INFO(
        "Host expert tier: %d unit(s) x %.2f MiB = %.2f GiB pinned of %.2f GiB host-resident experts "
        "(%d layer(s), %.1f s to pin); misses read from the checkpoint",
        tier_->units(), unit / (1024.0 * 1024.0), tier_arena_.bytes() / (1024.0 * 1024.0 * 1024.0),
        need / (1024.0 * 1024.0 * 1024.0), n_tiered,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// Fills the sources of one tiered decode layer's misses (tier thread, no CUDA calls).
void DeviceExpertCache::tier_fill_(int layer) {
    const int n = *reinterpret_cast<volatile int*>(tier_n_miss_);
    if (n <= 0)
        return;
    int keys[kMaxEntries], victims[kMaxEntries];
    HostExpertTier::UnitView views[kMaxEntries];
    HostExpertTier::MutView wb[kMaxEntries];
    const int base = layer * 3 * n_experts_;
    for (int i = 0; i < n; ++i) {
        keys[i] = base + tier_misses_[i].key;
        victims[i] = tier_misses_[i].victim_key >= 0 ? base + tier_misses_[i].victim_key : -1;
    }
    // Exclusive with VRAM: hits leave the tier, victims are written back into it (#2621).
    if (!tier_->exchange(keys, n, views, victims, wb)) {
        IMP_LOG_ERROR("Host expert tier: %d misses exceed %d units on layer %d", n, tier_->units(), layer);
        for (int i = 0; i < n; ++i) {
            tier_misses_[i].packed = tier_misses_[i].ms = nullptr;
            tier_misses_[i].wb_packed = tier_misses_[i].wb_ms = nullptr;
        }
        return;
    }
    for (int i = 0; i < n; ++i) {
        tier_misses_[i].packed = views[i].packed;
        tier_misses_[i].ms = views[i].ms;
        tier_misses_[i].wb_packed = wb[i].packed;
        tier_misses_[i].wb_ms = wb[i].ms;
    }
    std::atomic_thread_fence(std::memory_order_release);
}

// Requests arrive strictly one at a time: the stream waits for each ack before the next
// resolve. Spins while decode is active, sleeps 50 us between polls after 2 ms idle.
void DeviceExpertCache::tier_serve_() {
    volatile uint32_t* req = &tier_mb_->req_seq;
    volatile uint32_t* ack = &tier_mb_->ack_seq;
    uint32_t done = *ack;
    auto last = std::chrono::steady_clock::now();
    while (!tier_stop_.load(std::memory_order_acquire)) {
        const uint32_t s = *req;
        if (s == done) {
            if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(2))
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        const auto t_in = std::chrono::steady_clock::now();
        std::atomic_thread_fence(std::memory_order_acquire);
        tier_fill_(*reinterpret_cast<volatile int32_t*>(&tier_mb_->layer));
        std::atomic_thread_fence(std::memory_order_release);
        *ack = s;
        done = s;
        const auto t_out = std::chrono::steady_clock::now();
        if (tier_timing_.calls++ > 0)
            tier_timing_.gap_ms += std::chrono::duration<double, std::milli>(t_in - last).count();
        tier_timing_.busy_ms += std::chrono::duration<double, std::milli>(t_out - t_in).count();
        last = t_out;
    }
}

// The arena is pinned empty at load; without this the first requests read every unit from the
// checkpoint on the decode path (Flash-Next 6 x 400 tokens: 58.75 GiB into a 60.01 GiB arena, B-60).
// 16 units per lock hold: a decode miss waits for at most one batch of preads.
void DeviceExpertCache::tier_warm_() {
    const auto t0 = std::chrono::steady_clock::now();
    while (!tier_stop_.load(std::memory_order_acquire) && tier_->warm(16) > 0) {}
    const HostExpertTier::Stats s = tier_->stats();
    IMP_LOG_INFO("Host expert tier: warm-up %s, %llu of %d unit(s), %.2f GiB in %.1f s (%.1f s reading)",
                 tier_stop_.load(std::memory_order_acquire) ? "stopped" : "done",
                 static_cast<unsigned long long>(s.warm_units), tier_->units(),
                 s.warm_bytes / (1024.0 * 1024.0 * 1024.0),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 s.warm_ms / 1000.0);
}

const DevExpertSrc* DeviceExpertCache::tier_stage_src_(int layer, const int32_t* expert_offsets, int e0,
                                                       int n, int p0, int p1, cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (!tier_ || cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
        return nullptr;
    const int ne = n_experts_;
    // The previous staging kernel may still read units this call could evict.
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return nullptr;
    std::vector<int32_t> offs(static_cast<size_t>(ne) + 1);
    if (cudaMemcpy(offs.data(), expert_offsets, offs.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return nullptr;
    std::vector<int> projs;
    if (p0 < 0)
        projs = {0, 1, 2};
    else
        projs = {p0};
    if (p1 >= 0)
        projs.push_back(p1);
    // Experts in a VRAM slot stage from there: the exclusive tier does not hold them.
    const DevExpertLayer& L = layers_[layer];
    std::vector<int32_t> slot_of(static_cast<size_t>(3) * ne);
    if (cudaMemcpy(slot_of.data(), L.slot_of, slot_of.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return nullptr;
    std::memset(tier_stage_src_h_, 0, static_cast<size_t>(3) * ne * sizeof(DevExpertSrc));
    std::vector<int> keys, idx;
    const int base = layer * 3 * ne;
    for (int p : projs) {
        if (packed_bytes_[(static_cast<size_t>(layer) * 3) + p] == 0)
            continue;  // absent gate projection
        for (int e = std::max(0, e0); e < std::min(ne, e0 + n); ++e) {
            if (offs[e + 1] == offs[e])
                continue;
            const int s = slot_of[(static_cast<size_t>(p) * ne) + e];
            if (s >= 0) {
                const char* slot = L.pool + (static_cast<size_t>(s) * L.slot_bytes);
                tier_stage_src_h_[(p * ne) + e] =
                    DevExpertSrc{slot, slot + ms_off_[(static_cast<size_t>(layer) * 3) + p], 0.0f};
                continue;
            }
            keys.push_back(base + (p * ne) + e);
            idx.push_back((p * ne) + e);
        }
    }
    std::vector<HostExpertTier::UnitView> views(keys.size());
    if (!keys.empty() && !tier_->acquire(keys.data(), static_cast<int>(keys.size()), views.data(), true))
        return nullptr;
    for (size_t i = 0; i < keys.size(); ++i)
        tier_stage_src_h_[idx[i]] = DevExpertSrc{views[i].packed, views[i].ms, 0.0f};
    return tier_stage_src_d_;
}

int DeviceExpertCache::warm_full_layers(int top_k, cudaStream_t stream) {
    if (layers_ready_ == 0 || top_k <= 0 || top_k > kDevExpertMaxTopK ||
        n_experts_ < kDevExpertMaxRows * top_k)
        return 0;
    const int rows = kDevExpertMaxRows;
    const int per_call = rows * top_k;
    const size_t idx_bytes = static_cast<size_t>(per_call) * sizeof(int32_t);
    DeviceOwned<void> scratch = DeviceOwned<void>::allocate(alloc_, idx_bytes * 4, "expert_cache_warm");
    if (!scratch)
        return 0;
    auto* d_idx = static_cast<int32_t*>(scratch.get());
    int32_t* d_slots = d_idx + per_call;  // 3 * per_call entries
    std::vector<int32_t> h_idx(per_call);
    int warmed = 0;
    for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
        const DevExpertLayer& L = layers_[l];
        if (!L.src || layer_tiered(l) || L.slots < 3 * L.n_experts)
            continue;
        for (int e0 = 0; e0 < L.n_experts; e0 += per_call) {
            for (int i = 0; i < per_call; ++i)
                h_idx[i] = (e0 + i) % L.n_experts;  // distinct per call; a wrapped id is already resident
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(d_idx, h_idx.data(), idx_bytes, cudaMemcpyHostToDevice, stream));
            resolve(l, d_idx, top_k, rows, d_slots, nullptr, stream);
            gather(l, top_k, rows, stream);
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));  // h_idx is rewritten next iteration
        }
        ++warmed;
    }
    return warmed;
}

}  // namespace imp
