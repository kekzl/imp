#pragma once

// Mixed-adapter batches (roadmap row 129), the host half: which device-table slot each loaded adapter
// holds, which slot each forward row reads, when the server worker admits a request, and the bytes the
// device side needs. Pure host code, no CUDA: the CPU lane tests every rule here.
//
// server.lora_batch_adapters = 1 (default): one adapter engine-wide, a request naming another one waits
// for in-flight work (#522). N > 1: up to N loaded adapters each hold a slot; rows of any of them share one
// forward and a gathered kernel applies each row's own adapter (compute/lora_rows.h,
// lora_delta_rows_gathered).

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace imp {

// Slots a mixed-adapter engine accepts at most (server.lora_batch_adapters is clamped to it).
inline constexpr int kLoraBatchSlotsMax = 64;

// server.lora_batch_adapters -> table slots; 0 = mixed batching off (the single-adapter path).
[[nodiscard]] constexpr int lora_batch_slots(int configured) {
    if (configured <= 1)
        return 0;
    return configured < kLoraBatchSlotsMax ? configured : kLoraBatchSlotsMax;
}

// Engine adapter id (1-based, never reused) -> slot in [0, capacity). Id 0 is the base model: no slot.
class LoraSlotPool {
public:
    explicit LoraSlotPool(int capacity = 0) { reset(capacity); }
    void reset(int capacity);
    // The slot `adapter_id` holds after the call; -1 when every slot is taken or the id is <= 0.
    [[nodiscard]] int assign(int adapter_id);
    void release(int adapter_id);  // no-op for an id without a slot
    [[nodiscard]] int slot_of(int adapter_id) const;
    [[nodiscard]] int capacity() const { return static_cast<int>(owner_.size()); }
    [[nodiscard]] int used() const;

private:
    std::vector<int> owner_;  // slot -> adapter id, 0 = free
};

// What the server worker does with the request at the head of its queue.
enum class LoraGate : uint8_t {
    kAdmit,   // runs with the requests in flight
    kWait,    // single-adapter engine, another adapter is active and requests are in flight: admit later
    kSwitch,  // single-adapter engine, nothing in flight: Engine::lora_set(want) first, then admit
    kRefuse,  // mixed engine, `want` is not loaded: finish with lora_unavailable
};
// want: the request's adapter id (0 = base); active: the engine-wide adapter of a single-adapter engine.
[[nodiscard]] LoraGate lora_gate(bool mixed, int want, int active, bool want_loaded, bool in_flight);

// Row slots of one forward: request i owns rows_per_req[i] consecutive rows (empty span = 1 row each) and
// reads its adapter ids[i]; id 0 falls back to `default_id` (the C API's imp_lora_set). -1 = base row.
void lora_rows_fill(const LoraSlotPool& pool, std::span<const int> ids, std::span<const int> rows_per_req,
                    int default_id, std::vector<int>& out);

// Device bytes of the mixed path: the slot table [n_layers x LoraProj::COUNT x slots] of 24-byte entries
// (compute/lora_slot_pair.h) plus `streams` row buffers of rows_cap ints.
[[nodiscard]] size_t lora_batch_table_bytes(int n_layers, int slots);
[[nodiscard]] size_t lora_batch_rows_bytes(int streams, int rows_cap);

}  // namespace imp
