#pragma once

// Joint verify of the block drafter on dense models (speculative.dspark_model + dspark_tree): one forward
// checks a draft tree of every decoding request. The kDraftTreeRows rows are shared out evenly (a 33rd row
// costs 18.8 -> 45.6 ms on Muse-Glimmer-1.5-30B), so a request's tree holds kDraftTreeRows / n - 1 nodes.

#include "runtime/draft_tree.h"
#include "runtime/engine_services.h"
#include "runtime/spec/joint_econ.h"
#include "runtime/spec/spec_verify_driver.h"

#include <cuda_runtime.h>

#include <array>
#include <functional>
#include <memory>
#include <vector>

namespace imp {

// Muse-Glimmer-1.5-30B, 300 tokens each: 6 chats 465 -> 494 tok/s, 8 chats 600 -> 530 (plain decode wins).
inline constexpr int kJointVerifyMaxRequests = 6;

class JointVerify {
public:
    using Batch = std::vector<std::shared_ptr<Request>>;
    using Finish = std::function<void(std::shared_ptr<Request>&)>;

    JointVerify(EngineServices svc, StopAndSnapshot& stop, SpecDecoder& spec, const SpecVerifyDriver& gates)
        : svc_(svc), stop_(stop), spec_(spec), gates_(gates) {}
    JointVerify(const JointVerify&) = delete;
    JointVerify& operator=(const JointVerify&) = delete;

    // Every row can take part and the measured speed speaks for it. quiet = no prefill beside this step.
    [[nodiscard]] bool wanted(const Batch& batch, bool quiet);
    // When wanted: draft, forward, accept for every request of `batch`. finish: called per request on a hard
    // stop, before its KV rolls back. other_stream: a prefill may take blocks freed here. false = nothing
    // emitted, the plain step runs.
    [[nodiscard]] bool step(Batch& batch, bool other_stream, const Finish& finish, cudaStream_t stream);

private:
    using Group = SpecVerifyDriver::Step;
    [[nodiscard]] bool eligible_(const Batch& batch) const;
    [[nodiscard]] bool draft_(const Batch& batch);
    [[nodiscard]] bool grow_kv_(const Batch& batch);
    [[nodiscard]] bool stage_(const Batch& batch, cudaStream_t stream);
    [[nodiscard]] bool send_tables_(const Batch& batch, cudaStream_t stream);
    [[nodiscard]] bool forward_(const Batch& batch, cudaStream_t stream);
    [[nodiscard]] bool argmax_(const Batch& batch, cudaStream_t stream);
    [[nodiscard]] bool accept_(std::shared_ptr<Request>& req, int g, cudaStream_t stream);
    void rollback_(const Batch& batch, int upto);
    void log_step_(int n, long long emitted, double draft_ms, double verify_ms, double wall_ms);

    EngineServices svc_;
    StopAndSnapshot& stop_;
    SpecDecoder& spec_;
    const SpecVerifyDriver& gates_;
    JointEcon econ_;

    // The running step.
    std::vector<Group> groups_;
    InferenceState state_;
    int rows_ = 0;  // per request
    int max_ctx_ = 0;
    bool sampled_ = false;
    bool replayed_ = false;

    struct Timing {
        int steps = 0;
        long long emitted = 0;
        double draft_ms = 0.0, verify_ms = 0.0, wall_ms = 0.0;
    };
    std::array<Timing, kJointVerifyMaxRequests + 1> timing_{};
};

}  // namespace imp
