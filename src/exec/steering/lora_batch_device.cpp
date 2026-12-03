// Device half of mixed-adapter batches (roadmap row 129): exec/steering/lora_batch_device.h.

#include "exec/steering/lora_batch_device.h"

#include "core/log_once.h"
#include "core/logging.h"

#include <algorithm>
#include <utility>

namespace imp {

bool LoraBatchDevice::init(int slots, int n_layers, int rows_cap) {
    if (active())
        return true;
    if (slots <= 0 || n_layers <= 0 || rows_cap <= 0)
        return false;
    DeviceOwned<void> table = DeviceOwned<void>::allocate_plain(lora_batch_table_bytes(n_layers, slots));
    std::array<DeviceOwned<void>, kStreams> rows;
    for (auto& r : rows)
        r = DeviceOwned<void>::allocate_plain(lora_batch_rows_bytes(1, rows_cap));
    if (!table || std::ranges::any_of(rows, [](const auto& r) { return !r; })) {
        IMP_LOG_ERROR(
            "LoRA batch: %zu B slot table + %d x %zu B row buffers not allocated, mixed batching off",
            lora_batch_table_bytes(n_layers, slots), kStreams, lora_batch_rows_bytes(1, rows_cap));
        return false;
    }
    n_layers_ = n_layers;
    rows_cap_ = rows_cap;
    h_table_.assign(lora_batch_table_bytes(n_layers, slots) / sizeof(LoraSlotPair), LoraSlotPair{});
    d_table_ = std::move(table);
    for (int i = 0; i < kStreams; ++i) {
        rows_bufs_[static_cast<size_t>(i)] = RowBuf{};
        rows_bufs_[static_cast<size_t>(i)].d = std::move(rows[static_cast<size_t>(i)]);
    }
    attached_.assign(static_cast<size_t>(slots), nullptr);
    pool_.reset(slots);
    view_.view_reset(n_layers);
    upload_table_();
    IMP_LOG_INFO("LoRA batch: %d adapter slots, table %zu B, row buffers %d x %zu B", slots,
                 lora_batch_table_bytes(n_layers, slots), kStreams, lora_batch_rows_bytes(1, rows_cap));
    return true;
}

int LoraBatchDevice::attach(int adapter_id, const LoraAdapter* a) {
    if (!active() || a == nullptr)
        return -1;
    const int slot = pool_.assign(adapter_id);
    if (slot < 0)
        return -1;
    attached_[static_cast<size_t>(slot)] = a;
    const int slots = pool_.capacity();
    for (int l = 0; l < n_layers_; ++l)
        for (int p = 0; p < std::to_underlying(LoraProj::COUNT); ++p) {
            LoraSlotPair e{};
            if (const LoraWeights* w = a->get(l, static_cast<LoraProj>(p)))
                e = LoraSlotPair{w->A, w->B, w->r, a->scale()};
            h_table_[(static_cast<size_t>((l * std::to_underlying(LoraProj::COUNT)) + p) * slots) + slot] = e;
        }
    upload_table_();
    rebuild_view_();
    return slot;
}

void LoraBatchDevice::detach(int adapter_id) {
    const int slot = pool_.slot_of(adapter_id);
    if (slot < 0)
        return;
    const int slots = pool_.capacity();
    for (size_t i = static_cast<size_t>(slot); i < h_table_.size(); i += static_cast<size_t>(slots))
        h_table_[i] = LoraSlotPair{};
    attached_[static_cast<size_t>(slot)] = nullptr;
    pool_.release(adapter_id);
    if (default_id_ == adapter_id)
        default_id_ = 0;
    upload_table_();
    rebuild_view_();
}

void LoraBatchDevice::upload_table_() {
    // Load / unload only (the server parks the engine around both): every forward reading the old table
    // drains first, then a pageable synchronous copy that is complete on return.
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
    IMP_CUDA_CHECK_LOG(cudaMemcpy(d_table_.get(), h_table_.data(), h_table_.size() * sizeof(LoraSlotPair),
                                  cudaMemcpyHostToDevice));
}

void LoraBatchDevice::rebuild_view_() {
    view_.view_reset(n_layers_);
    for (const LoraAdapter* a : attached_) {
        if (a == nullptr)
            continue;
        for (int l = 0; l < n_layers_; ++l)
            for (int p = 0; p < std::to_underlying(LoraProj::COUNT); ++p)
                if (const LoraWeights* w = a->get(l, static_cast<LoraProj>(p)))
                    view_.view_set(l, static_cast<LoraProj>(p), *w);
    }
}

const LoraBatchDevice::RowBuf* LoraBatchDevice::find_(cudaStream_t s) const {
    for (const RowBuf& b : rows_bufs_)
        if (b.bound && b.s == s)
            return &b;
    return nullptr;
}

void LoraBatchDevice::bind(const std::vector<int>& slots, cudaStream_t s) {
    if (!active())
        return;
    const int n = static_cast<int>(slots.size());
    // The stream's buffer, else the first unclaimed one (claimed for good: captured graphs bake it).
    auto it = std::ranges::find_if(rows_bufs_, [s](const RowBuf& r) { return r.bound && r.s == s; });
    if (it == rows_bufs_.end())
        it = std::ranges::find_if(rows_bufs_, [](const RowBuf& r) { return !r.bound; });
    RowBuf* b = it == rows_bufs_.end() ? nullptr : &*it;
    // Inside a capture the H2D would be baked into the graph: the rows bound before it stay (every bind
    // site runs ahead of the capture), and rows_ready() refuses a forward they do not cover.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone)
        return;
    if (b == nullptr)  // a fifth stream: rows_ready() finds no buffer and the forward skips the deltas
        return;
    if (n > rows_cap_) {  // more rows than the buffer: unbound, rows_ready() refuses every forward on s
        b->s = s;
        b->bound = true;
        b->n = 0;
        b->h.clear();
        return;
    }
    // Only binds on s write this buffer, in stream order: equal slots = the device already holds them.
    if (b->bound && b->h == slots)
        return;
    b->s = s;
    b->bound = true;
    b->n = n;
    b->h = slots;
    if (n > 0)
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(b->d.get(), b->h.data(), static_cast<size_t>(n) * sizeof(int),
                                           cudaMemcpyHostToDevice, s));
}

bool LoraBatchDevice::rows_ready(int n, cudaStream_t s) const {
    const RowBuf* b = find_(s);
    if (b != nullptr && b->n >= n)
        return true;
    static LogOnce s_unbound;
    if (s_unbound.first())
        IMP_LOG_ERROR(
            "LoRA batch: a forward of %d rows on a stream with %d bound rows (cap %d rows, %d streams): "
            "adapter deltas skipped (a path without lora_bind_rows, a fifth stream, or a batch over the cap)",
            n, b != nullptr ? b->n : 0, rows_cap_, kStreams);
    return false;
}

const int* LoraBatchDevice::rows(cudaStream_t s) const {
    const RowBuf* b = find_(s);
    return b != nullptr ? static_cast<const int*>(b->d.get()) : nullptr;
}

const LoraSlotPair* LoraBatchDevice::table(int layer, LoraProj p) const {
    if (!active() || layer < 0 || layer >= n_layers_)
        return nullptr;
    const size_t off = static_cast<size_t>((layer * std::to_underlying(LoraProj::COUNT)) +
                                           std::to_underlying(p)) *
                       static_cast<size_t>(pool_.capacity());
    return static_cast<const LoraSlotPair*>(d_table_.get()) + off;
}

}  // namespace imp
