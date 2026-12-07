#pragma once

#include <cstdint>

namespace imp {

// token is one of d_stop_ids, scanned by every thread of the block (call it from all of them). The stop
// ids carry the banned specials (decode_graph_loop.cpp): 994 on Nemotron-3-Nano, where one thread
// walking them with dependent loads took 62 us per decode step.
__device__ __forceinline__ bool token_in_stop_ids(int32_t token, const int32_t* d_stop_ids, int n_stop_ids) {
    bool hit = false;
    for (int i = static_cast<int>(threadIdx.x); i < n_stop_ids; i += static_cast<int>(blockDim.x))
        hit |= d_stop_ids[i] == token;
    return __syncthreads_or(hit ? 1 : 0) != 0;
}

// token is EOS or a stop id; every thread of the block calls it (token_in_stop_ids).
__device__ __forceinline__ bool token_is_stop(int32_t token, int eos_id, const int32_t* d_stop_ids,
                                              int n_stop_ids) {
    const bool listed = token_in_stop_ids(token, d_stop_ids, n_stop_ids);
    return listed || token == eos_id;
}

}  // namespace imp
