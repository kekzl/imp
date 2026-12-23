#pragma once

// Classifier-free guidance (roadmap row 117): a shadow request decodes the negative prompt in
// lockstep with its owner; before sampling, the owner's logit row becomes l_a + scale * (l_a - l_b)
// and the shadow takes the owner's token. Engine side: runtime/steering/steering_cfg.cpp (RequestSteering).

#include <memory>
#include <span>
#include <vector>

namespace imp {

struct Request;

inline constexpr float kMaxCfgScale = 10.0f;

struct CfgState {
    float scale = 0.0f;               // owner: weight w = cfg_scale - 1 (cfg_scale 1 = unguided)
    std::shared_ptr<Request> shadow;  // owner: the negative-prompt request
    std::weak_ptr<Request> owner;     // shadow: its owner
    std::vector<float> first_logits;  // shadow: raw logits of its prompt's last row (host)
    bool ready = false;               // shadow: prefill done, first_logits valid
    bool yield = false;               // shadow: the scheduler wants its blocks, cfg_tick ends it
};

// A shadow whose prefill is done and whose owner is not admitted yet: it holds blocks and cannot run.
[[nodiscard]] bool cfg_parked(const Request& r);
// Rows whose decode length req reserves at admission: a shadow 0 (it waits, a reservation of its own kept
// its owner out for good), the owner of a live shadow 2, any other request 1.
[[nodiscard]] int cfg_reserved_rows(const Request& req);
// No active request can take a step, so none will free a block or a seat.
[[nodiscard]] bool cfg_nothing_runs(std::span<const std::shared_ptr<Request>> active);
// req fits the seats beside the active requests and the owners their shadows wait for.
[[nodiscard]] bool cfg_seat_free(std::span<const std::shared_ptr<Request>> active, const Request& req,
                                 int seats);
[[nodiscard]] Request* cfg_parked_shadow(std::span<const std::shared_ptr<Request>> active);

}  // namespace imp
