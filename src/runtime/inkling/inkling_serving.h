#pragma once

// Inkling2-Loop serving plumbing (B-172 step 9a, docs/archive/plans/2026-12-02-engine-split.md): the KV pool
// bind, slot resume at prefill, the scheduler's prefix-reuse cap and the cross-slot snapshot store.
// Held by value in Engine; reads engine state through EngineServices, never an Engine*. Request
// lifecycle (finish, cancel, the inkling_slot teardown row) stays on Engine.

#include "runtime/engine_services.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>

namespace imp {

struct Request;
class Scheduler;
class OutputCapture;
class MediaFrontend;
class RecurrentSnapshotStore;

class InklingServing {
public:
    // The live request the engine holds under an id, else nullptr (RequestTeardown::held).
    using HeldFn = std::function<std::shared_ptr<Request>(int)>;

    // snapshots: Engine's store, created here at attach_pool (svc.recurrent_snapshots is read-only).
    // output: perplexity capture turns reuse off; media: the slot's pictures encode at resume.
    InklingServing(EngineServices svc, std::unique_ptr<RecurrentSnapshotStore>& snapshots,
                   const OutputCapture& output, MediaFrontend& media)
        : svc_(svc), snapshots_(snapshots), output_(output), media_(media) {}
    InklingServing(const InklingServing&) = delete;
    InklingServing& operator=(const InklingServing&) = delete;

    // Prefill offset of a request chunk: on Inkling2-Loop the first chunk rewinds its slot to at most the
    // offset the prefix cache gave (-1 = no free slot or its pictures failed to encode), else offset.
    int resume(Request& req, int offset, cudaStream_t stream, const HeldFn& held);
    // Finish: the slot's state at its last checkpoint of tokens into the snapshot store, any slot resumes
    // from it. The store itself: recurrent_snapshot_mb / _host_mb of inkling_snap_layout entries.
    void save_snapshot(const Request& req, std::span<const int32_t> tokens, cudaStream_t stream);
    // init_kv_cache on Inkling2-Loop: binds the built pool to the slots (throws when it does not fit),
    // disarms the KV re-plan (replan_armed) and wires the scheduler's prefix-reuse cap.
    void attach_pool(Scheduler* sched, bool& replan_armed, HeldFn held);

private:
    // Scheduler prefix-reuse cap on Inkling2-Loop: binds req's slot, returns the blocks it may reuse; a
    // snapshot of the store that reaches further than the slot goes to req.recurrent_restore (B-111 S4).
    int prefix_reuse_limit(Request& req, const HeldFn& held);
    void init_snapshots();
    // Unbinds slots whose request the engine no longer holds (a teardown that was skipped).
    void unbind_stale(const HeldFn& held);

    EngineServices svc_;
    std::unique_ptr<RecurrentSnapshotStore>& snapshots_;
    const OutputCapture& output_;
    MediaFrontend& media_;
    std::unordered_map<size_t, int> snap_origin_;  // snapshot key -> the slot that saved it (log)
};

}  // namespace imp
