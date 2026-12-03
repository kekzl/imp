// Host half of mixed-adapter batches (roadmap row 129): lora/lora_batch.h.

#include "lora/lora_batch.h"

#include "lora/lora_adapter.h"

#include <algorithm>

namespace imp {

void LoraSlotPool::reset(int capacity) { owner_.assign(static_cast<size_t>(std::max(capacity, 0)), 0); }

int LoraSlotPool::assign(int adapter_id) {
    if (adapter_id <= 0)
        return -1;
    if (const int s = slot_of(adapter_id); s >= 0)
        return s;
    const auto it = std::ranges::find(owner_, 0);
    if (it == owner_.end())
        return -1;
    *it = adapter_id;
    return static_cast<int>(it - owner_.begin());
}

void LoraSlotPool::release(int adapter_id) {
    if (const int s = slot_of(adapter_id); s >= 0)
        owner_[static_cast<size_t>(s)] = 0;
}

int LoraSlotPool::slot_of(int adapter_id) const {
    if (adapter_id <= 0)
        return -1;
    const auto it = std::ranges::find(owner_, adapter_id);
    return it == owner_.end() ? -1 : static_cast<int>(it - owner_.begin());
}

int LoraSlotPool::used() const {
    return static_cast<int>(std::ranges::count_if(owner_, [](int id) { return id != 0; }));
}

LoraGate lora_gate(bool mixed, int want, int active, bool want_loaded, bool in_flight) {
    if (mixed)
        return want == 0 || want_loaded ? LoraGate::kAdmit : LoraGate::kRefuse;
    if (want == active)
        return LoraGate::kAdmit;
    return in_flight ? LoraGate::kWait : LoraGate::kSwitch;
}

void lora_rows_fill(const LoraSlotPool& pool, std::span<const int> ids, std::span<const int> rows_per_req,
                    int default_id, std::vector<int>& out) {
    out.clear();
    for (size_t i = 0; i < ids.size(); ++i) {
        const int rows = rows_per_req.empty() ? 1 : (i < rows_per_req.size() ? rows_per_req[i] : 0);
        const int slot = pool.slot_of(ids[i] != 0 ? ids[i] : default_id);
        out.insert(out.end(), static_cast<size_t>(std::max(rows, 0)), slot);
    }
}

size_t lora_batch_table_bytes(int n_layers, int slots) {
    // 24 = two fp16 pointers, the rank and the scale (static_assert in compute/lora_slot_pair.h).
    return static_cast<size_t>(std::max(n_layers, 0)) * std::to_underlying(LoraProj::COUNT) *
           static_cast<size_t>(std::max(slots, 0)) * 24u;
}

size_t lora_batch_rows_bytes(int streams, int rows_cap) {
    return static_cast<size_t>(std::max(streams, 0)) * static_cast<size_t>(std::max(rows_cap, 0)) *
           sizeof(int);
}

}  // namespace imp
