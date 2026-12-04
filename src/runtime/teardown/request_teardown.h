#pragma once

// How a request leaves the engine: the finish (prefix-cache publish, pins, transcript snapshots, then
// every per-request table), the abnormal end (tables only) and the one table list both release through
// (C-4, runtime/request_tables.h). Also which live request the engine holds under an id. Held by value
// in Engine; reads engine state through EngineServices and sibling components, never an Engine*.
// Engine keeps cancel_request: it drains the decode lanes first (DecodeStep, DecodeGraphRunner).

#include "runtime/engine_services.h"
#include "runtime/request_tables.h"

#include <memory>

namespace imp {

struct Request;
class Scheduler;
class StopAndSnapshot;
class SpecDecoder;
class OutputCapture;
class InklingServing;
class DecodeGraphRunner;
class RequestSteering;
class SerialPrefill;

class RequestTeardown {
public:
    RequestTeardown(EngineServices svc, const EngineConfig& config,
                    const std::unique_ptr<Scheduler>& scheduler, StopAndSnapshot& stop, SpecDecoder& spec,
                    OutputCapture& output, InklingServing& inkling, DecodeGraphRunner& graph,
                    const RequestSteering& steering, const SerialPrefill& serial)
        : svc_(svc),
          config_(config),
          scheduler_(scheduler),
          stop_(stop),
          spec_(spec),
          output_(output),
          inkling_(inkling),
          graph_(graph),
          steering_(steering),
          serial_(serial) {}
    RequestTeardown(const RequestTeardown&) = delete;
    RequestTeardown& operator=(const RequestTeardown&) = delete;

    // FINISHED, then release(). A CANCELLED request stays as it is: its tables went with the cancel.
    void finish(std::shared_ptr<Request>& req);
    // KV/slot half of finish(): publishes the forwarded span to the prefix cache, then the tables. Split
    // so the pipelined decode marks a row FINISHED and releases it once the chained step completes.
    void release(std::shared_ptr<Request>& req);
    // A request the engine itself ends mid-step (KV exhaustion, failed prefill): tables only, no lane
    // references it there.
    void cancel_sequence(const std::shared_ptr<Request>& req);
    // Every table keyed by request id (request_tables.h, 7 rows), built on first use; then the state
    // on the request itself. finished = false on a cancel.
    void release_tables(Request& req, bool finished);
    // The live request the engine holds under id (scheduler, guidance lists, lanes), else nullptr.
    [[nodiscard]] std::shared_ptr<Request> held(int id) const;

private:
    EngineServices svc_;
    const EngineConfig& config_;                   // prefix_pin_budget_pct (session pins)
    const std::unique_ptr<Scheduler>& scheduler_;  // held(): queued and running requests
    StopAndSnapshot& stop_;                        // SWA and transcript snapshots, phrase-ban state, slots
    SpecDecoder& spec_;                            // verify spares, MTP bind, suffix indexes, telemetry
    OutputCapture& output_;                        // the request's constraint manager goes back to the pool
    InklingServing& inkling_;                      // cross-slot snapshot on finish
    DecodeGraphRunner& graph_;                     // draining release flag; lanes for held()
    const RequestSteering& steering_;              // guidance owners and shadows for held()
    const SerialPrefill& serial_;                  // snapshot inputs (chunking, picture)
    RequestTableList tables_;
};

}  // namespace imp
