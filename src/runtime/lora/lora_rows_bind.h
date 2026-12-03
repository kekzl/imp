#pragma once

// Mixed-adapter batches (roadmap row 129): every forward path writes its rows' adapter slots before the
// forward or its graph replay, on the stream the forward runs on (exec/steering/lora_batch_device.h).
// No-op on a single-adapter engine (server.lora_batch_adapters = 1) and before the first adapter load.
// Call sites: batched decode state build, serial and ragged prefill, graph loop, constrained pipeline,
// single and batched spec verify.

#include "exec/executor_fwd.h"

#include <cuda_runtime.h>

#include <memory>
#include <span>

namespace imp {

struct Request;

// reqs[i] owns rows_per_req[i] consecutive rows; empty rows_per_req = one row each (decode).
void lora_bind_rows(GraphExecutor& ex, std::span<const std::shared_ptr<Request>> reqs,
                    std::span<const int> rows_per_req, cudaStream_t s);
// N groups of `rows_each` rows (batched verify).
void lora_bind_groups(GraphExecutor& ex, std::span<const std::shared_ptr<Request>> reqs, int rows_each,
                      cudaStream_t s);
// One request, `rows` rows (serial prefill, verify chunk, graph loop, constrained step).
void lora_bind_uniform(GraphExecutor& ex, const Request& req, int rows, cudaStream_t s);

}  // namespace imp
