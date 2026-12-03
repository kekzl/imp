#pragma once

// Device half of mixed-adapter batches (roadmap row 129, host rules in lora/lora_batch.h). Every attached
// adapter holds a slot of one device table [n_layers x LoraProj::COUNT x slots] of LoraSlotPair; every
// forward row a slot index (-1 = base) in a row buffer of the stream it runs on, written by the runtime
// before the forward or its graph replay (runtime/lora/lora_rows_bind.h). A captured graph bakes the
// table and row-buffer addresses only, so one capture serves every mix. Held by value in ExecSteering.

#include "compute/lora_slot_pair.h"
#include "lora/lora_adapter.h"
#include "lora/lora_batch.h"
#include "memory/device_owned.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <vector>

namespace imp {

class LoraBatchDevice {
public:
    // Row buffers: one per stream that runs forwards (decode, prefill, two spare), assigned on first bind.
    static constexpr int kStreams = 4;

    // Arms the mixed path: slots table entries per (layer, projection), kStreams row buffers of rows_cap.
    // Allocates once (I2: at the first adapter load, never per request). False = no VRAM, stays off.
    [[nodiscard]] bool init(int slots, int n_layers, int rows_cap);
    [[nodiscard]] bool active() const { return pool_.capacity() > 0; }

    // Slot of the attached adapter, -1 when every slot is taken (the load is refused). Writes and uploads
    // the table and rebuilds view(); the caller re-captures graphs (the view's projections are topology).
    [[nodiscard]] int attach(int adapter_id, const LoraAdapter* a);
    void detach(int adapter_id);
    [[nodiscard]] int slot_of(int adapter_id) const { return pool_.slot_of(adapter_id); }
    // Union of the attached adapters: (layer, p) is set where any of them adapts it (the forward launches
    // the gathered pair there), max_rank() the largest rank. nullptr = nothing attached.
    [[nodiscard]] const LoraAdapter* view() const { return pool_.used() > 0 ? &view_ : nullptr; }
    // Adapter of requests that name none (C API imp_lora_set); 0 = base.
    void set_default(int adapter_id) { default_id_ = adapter_id; }
    [[nodiscard]] int default_id() const { return default_id_; }

    [[nodiscard]] const LoraSlotPool& pool() const { return pool_; }
    // Rows of the next forward on stream s: slots[i] = table slot of row i (-1 = base), lora_rows_fill.
    // Async H2D from a pageable host copy, ordered before the forward on s. More rows than rows_cap or a
    // fifth stream: logged, nothing bound (rows_ready then refuses the forward's deltas).
    void bind(const std::vector<int>& slots, cudaStream_t s);
    // Forward entry: true when stream s has >= n rows bound; false logs once and the forward skips deltas.
    [[nodiscard]] bool rows_ready(int n, cudaStream_t s) const;
    [[nodiscard]] const int* rows(cudaStream_t s) const;
    [[nodiscard]] const LoraSlotPair* table(int layer, LoraProj p) const;
    [[nodiscard]] int max_rank() const { return view_.max_rank(); }
    [[nodiscard]] size_t device_bytes() const {
        return d_table_.bytes() + (rows_bufs_[0].d.bytes() * kStreams);
    }

private:
    void upload_table_();
    void rebuild_view_();

    struct RowBuf {
        cudaStream_t s = nullptr;
        bool bound = false;
        int n = 0;
        DeviceOwned<void> d;
        std::vector<int> h;  // slots of the last bind; the H2D source
    };
    [[nodiscard]] const RowBuf* find_(cudaStream_t s) const;

    LoraSlotPool pool_;
    std::vector<const LoraAdapter*> attached_;  // by slot
    int n_layers_ = 0;
    int rows_cap_ = 0;
    int default_id_ = 0;
    std::vector<LoraSlotPair> h_table_;
    DeviceOwned<void> d_table_;
    std::array<RowBuf, kStreams> rows_bufs_;
    LoraAdapter view_;
};

}  // namespace imp
