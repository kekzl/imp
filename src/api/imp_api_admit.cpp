// Prefill admission loop of imp_prefill_with_params, split out of imp_api.cpp (800-line TU gate).

#include "api/imp_internal.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "runtime/engine.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"

#include <chrono>
#include <thread>

void imp_prefill_until_admitted(ImpContext ctx, imp::Request& req, int n_tokens) {
    // A request the scheduler holds back stays PENDING; after 8 rounds it is a capacity refusal,
    // not IMP_SUCCESS followed by "no token" in imp_decode_step. Rounds inside the scheduler's wait for
    // pool growth do not count: it cancels the request itself when that window ends.
    for (int held = 0; held < 8;) {
        do {
            (void)ctx->engine->step();
        } while (req.status == imp::RequestStatus::PREFILLING);
        if (req.status != imp::RequestStatus::PENDING)
            return;
        if (imp::Scheduler::kv_growth_awaited(req, std::chrono::steady_clock::now()))
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        else
            ++held;
    }
    IMP_LOG_ERROR(
        "imp_prefill: request of %d tokens still not admitted after 8 scheduler rounds "
        "(KV pool %d blocks) - refusing",
        n_tokens, ctx->engine->kv_manager()->kv_cache()->total_blocks());
    (void)ctx->engine->cancel_request(ctx->active_request);
    req.status = imp::RequestStatus::CANCELLED;
    req.cancel_reason = imp::CancelReason::KvCapacity;
}
