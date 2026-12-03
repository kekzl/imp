// Mixed-adapter row binding (roadmap row 129): runtime/lora/lora_rows_bind.h.

#include "runtime/lora/lora_rows_bind.h"

#include "exec/executor.h"
#include "exec/steering/lora_batch_device.h"
#include "lora/lora_batch.h"
#include "runtime/request.h"

#include <vector>

namespace imp {

namespace {

void bind_(GraphExecutor& ex, std::span<const std::shared_ptr<Request>> reqs,
           std::span<const int> rows_per_req, cudaStream_t s) {
    LoraBatchDevice& lb = ex.steering().lora_batch();
    if (!lb.active())
        return;
    std::vector<int> ids(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i)
        ids[i] = reqs[i] ? reqs[i]->lora_id : 0;
    std::vector<int> slots;
    lora_rows_fill(lb.pool(), ids, rows_per_req, lb.default_id(), slots);
    lb.bind(slots, s);
}

}  // namespace

void lora_bind_rows(GraphExecutor& ex, std::span<const std::shared_ptr<Request>> reqs,
                    std::span<const int> rows_per_req, cudaStream_t s) {
    bind_(ex, reqs, rows_per_req, s);
}

void lora_bind_groups(GraphExecutor& ex, std::span<const std::shared_ptr<Request>> reqs, int rows_each,
                      cudaStream_t s) {
    if (!ex.steering().lora_batch().active())
        return;
    const std::vector<int> rows(reqs.size(), rows_each);
    bind_(ex, reqs, rows, s);
}

void lora_bind_uniform(GraphExecutor& ex, const Request& req, int rows, cudaStream_t s) {
    LoraBatchDevice& lb = ex.steering().lora_batch();
    if (!lb.active())
        return;
    const int slot = lb.pool().slot_of(req.lora_id != 0 ? req.lora_id : lb.default_id());
    lb.bind(std::vector<int>(static_cast<size_t>(rows > 0 ? rows : 0), slot), s);
}

}  // namespace imp
