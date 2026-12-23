// Admission rules of a guidance pair (cfg_guidance.h): pure over the scheduler's active list.
#include "runtime/cfg_guidance.h"

#include "runtime/request.h"

#include <algorithm>

namespace imp {

bool cfg_parked(const Request& r) {
    if (!r.cfg || r.cfg->shadow || r.status != RequestStatus::DECODING)
        return false;
    const auto owner = r.cfg->owner.lock();
    return owner && owner->status == RequestStatus::PENDING;
}

int cfg_reserved_rows(const Request& req) {
    if (!req.cfg)
        return 1;
    if (!req.cfg->shadow)
        return 0;
    return req.cfg->shadow->status == RequestStatus::DECODING ? 2 : 1;
}

bool cfg_nothing_runs(std::span<const std::shared_ptr<Request>> active) {
    return std::ranges::none_of(active, [](const auto& r) {
        return (r->status == RequestStatus::PREFILLING || r->status == RequestStatus::DECODING) &&
               !cfg_parked(*r);
    });
}

bool cfg_seat_free(std::span<const std::shared_ptr<Request>> active, const Request& req, int seats) {
    int taken = static_cast<int>(active.size()) + 1;
    for (const auto& r : active) {
        const auto owner = r->cfg && !r->cfg->shadow ? r->cfg->owner.lock() : nullptr;
        if (owner && owner.get() != &req && owner->status == RequestStatus::PENDING)
            ++taken;
    }
    if (req.cfg && !req.cfg->shadow)  // a shadow takes its owner's seat with it
        ++taken;
    return taken <= seats;
}

Request* cfg_parked_shadow(std::span<const std::shared_ptr<Request>> active) {
    const auto it = std::ranges::find_if(active, [](const auto& r) { return cfg_parked(*r); });
    return it == active.end() ? nullptr : it->get();
}

}  // namespace imp
