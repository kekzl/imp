// Classifier-free guidance (roadmap row 117). The owner waits outside the scheduler until its
// shadow (the negative prompt) has prefilled and saved its last-row logits; the owner's first
// token then samples from l_a + scale * (l_a - l_b). From there both decode in the same step:
// rows of a pair run together or not at all, the owner's row is combined before sampling and the
// shadow appends the owner's token. A shadow never stops on its own (ignore_eos); it is released
// when its owner finishes or is cancelled.

#include "runtime/steering/request_steering.h"
#include "runtime/engine.h"
#include "memory/vram_allocator.h"
#include "runtime/cfg_guidance.h"
#include "runtime/config.h"
#include "runtime/request.h"
#include "compute/cfg_combine.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/expert_batch_policy.h"
#include "memory/kv_cache_manager.h"
#include "model/model.h"

#include <algorithm>
#include <unordered_map>

namespace imp {

namespace {

bool cfg_done(const Request& r) {
    return r.status == RequestStatus::FINISHED || r.status == RequestStatus::CANCELLED;
}

// The partner of a pair member: the owner's shadow or the shadow's owner (null when gone).
std::shared_ptr<Request> cfg_partner(const Request& r) {
    if (!r.cfg)
        return nullptr;
    return r.cfg->shadow ? r.cfg->shadow : r.cfg->owner.lock();
}

}  // namespace

std::shared_ptr<Request> RequestSteering::cfg_admit(std::shared_ptr<Request> req) {
    if (req->cfg && req->cfg->shadow &&
        (!svc_.caps.cfg || admitted_batch(svc_.rt.max_batch_size, svc_.rc.runtime.max_batch_size) == 1)) {
        IMP_LOG_WARN("cfg: req %d runs unguided, %s", req->id,
                     svc_.caps.cfg ? "the pair needs runtime.max_batch_size >= 2"
                                   : "the model cannot decode the pair in one step");
        req->cfg.reset();
    }
    if (!req->cfg || !req->cfg->shadow)  // plain request, or a shadow
        return req;
    std::shared_ptr<Request> shadow = req->cfg->shadow;
    shadow->cfg = std::make_shared<CfgState>();
    shadow->cfg->owner = req;
    shadow->ignore_eos = true;  // ends with its owner, never on its own
    shadow->lora_id =
        req->lora_id;  // the unconditional branch runs the same adapter (mixed batches, row 129)
    shadow->max_tokens = req->max_tokens + 8;
    shadow->trace_id = req->trace_id.empty() ? std::string() : req->trace_id + "-cfg";
    cfg_shadows_.push_back(shadow);
    return shadow;  // prefills now; the owner joins once the shadow's logits are saved
}

std::shared_ptr<Request> RequestSteering::cfg_live_shadow(const std::shared_ptr<Request>& req) {
    if (!req->cfg)
        return nullptr;
    const auto& shadow = req->cfg->shadow ? req->cfg->shadow : req;
    return cfg_done(*shadow) ? nullptr : shadow;
}

void RequestSteering::cfg_hold(std::shared_ptr<Request> owner) { cfg_held_.push_back(std::move(owner)); }

std::shared_ptr<Request> RequestSteering::cfg_find(
    const std::function<bool(const std::shared_ptr<Request>&)>& pick) const {
    for (const auto* list : {&cfg_held_, &cfg_shadows_})
        for (const auto& r : *list)
            if (pick(r))
                return r;
    return nullptr;
}

RequestSteering::CfgTick RequestSteering::cfg_tick() {
    CfgTick out;
    if (cfg_held_.empty() && cfg_shadows_.empty())
        return out;
    // Owners whose shadow prefilled join the scheduler; cancelled ones are dropped.
    std::erase_if(cfg_held_, [&](std::shared_ptr<Request>& owner) {
        if (cfg_done(*owner))
            return true;
        const auto& shadow = owner->cfg->shadow;
        if (cfg_done(*shadow)) {  // the shadow never prefilled (cancelled, KV): unguided
            IMP_LOG_WARN("cfg: req %d runs unguided, its shadow req %d ended before its prefill", owner->id,
                         shadow->id);
            owner->cfg.reset();
        } else if (!shadow->cfg->ready) {
            return false;
        }
        out.schedule.push_back(owner);
        return true;
    });
    // Shadows of finished or cancelled owners are released.
    std::erase_if(cfg_shadows_, [&](std::shared_ptr<Request>& shadow) {
        if (cfg_done(*shadow))
            return true;
        const auto owner = shadow->cfg->owner.lock();
        if (owner && !cfg_done(*owner) && !shadow->cfg->yield)
            return false;
        out.end.push_back(shadow);
        return true;
    });
    return out;
}

void RequestSteering::cfg_pair_rows(std::vector<std::shared_ptr<Request>>& rows) {
    if (std::none_of(rows.begin(), rows.end(), [](const auto& r) { return r->cfg != nullptr; }))
        return;
    std::unordered_map<int, const Request*> in_step;
    for (const auto& r : rows)
        in_step.emplace(r->id, r.get());
    // A member runs only beside its partner at the same output length; an owner whose shadow
    // ended (KV exhaustion, cancel) goes on unguided rather than waiting forever.
    std::erase_if(rows, [&](const std::shared_ptr<Request>& r) {
        if (!r->cfg)
            return false;
        const auto p = cfg_partner(*r);
        if (r->cfg->shadow && (!p || cfg_done(*p))) {
            IMP_LOG_WARN("cfg: req %d continues unguided, its shadow ended", r->id);
            r->cfg.reset();
            return false;
        }
        return !p || !in_step.contains(p->id) || p->output_tokens.size() != r->output_tokens.size();
    });
}

void RequestSteering::cfg_combine_rows(const std::vector<std::shared_ptr<Request>>& rows,
                                       const Tensor& logits, cudaStream_t stream) const {
    if (logits.data == nullptr ||
        std::none_of(rows.begin(), rows.end(), [](const auto& r) { return r->cfg; }))
        return;
    const int64_t v = logits.shape[logits.ndim - 1];
    auto* base = static_cast<float*>(logits.data);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i]->cfg || !rows[i]->cfg->shadow)
            continue;
        for (size_t j = 0; j < rows.size(); ++j)
            if (rows[j] == rows[i]->cfg->shadow)
                cfg_combine(base + (static_cast<int64_t>(i) * v), base + (static_cast<int64_t>(j) * v),
                            rows[i]->cfg->scale, static_cast<int>(v), stream);
    }
}

void RequestSteering::cfg_mirror_tokens(const std::vector<std::shared_ptr<Request>>& rows,
                                        std::vector<int32_t>& tokens) const {
    for (size_t j = 0; j < rows.size() && j < tokens.size(); ++j) {
        if (!rows[j]->cfg || rows[j]->cfg->shadow)
            continue;  // not a shadow
        const auto owner = rows[j]->cfg->owner.lock();
        for (size_t i = 0; owner && i < rows.size(); ++i)
            if (rows[i] == owner)
                tokens[j] = tokens[i];
    }
}

void RequestSteering::cfg_prefill_logits(Request& req, const Tensor& logits, cudaStream_t stream) {
    if (!req.cfg || logits.data == nullptr)
        return;
    const auto v = static_cast<size_t>(logits.shape[logits.ndim - 1]);
    if (!req.cfg->shadow) {  // shadow: keep its last-row logits for the owner's first token
        req.cfg->first_logits.resize(v);
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(req.cfg->first_logits.data(), logits.data, v * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        req.cfg->ready = true;
        return;
    }
    const auto& ul = req.cfg->shadow->cfg->first_logits;
    if (ul.size() != v)
        return;
    if (cfg_scratch_.count() < v)
        cfg_scratch_ = VramOwned<float>(svc_.vram, v, "cfg_uncond_logits");
    if (!cfg_scratch_)
        return;
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(cfg_scratch_.get(), ul.data(), v * sizeof(float), cudaMemcpyHostToDevice, stream));
    cfg_combine(static_cast<float*>(logits.data), cfg_scratch_.get(), req.cfg->scale, static_cast<int>(v),
                stream);
}

void RequestSteering::cfg_first_token(Request& req) {
    // The owner's first token replaces the one the shadow's own prefill sampled.
    if (req.cfg && req.cfg->shadow && !req.output_tokens.empty())
        req.cfg->shadow->output_tokens.assign(1, req.output_tokens.front());
}

// Engine side of the tick: schedules held owners, ends shadows (finish, cancel are Engine's).
void Engine::cfg_tick_() {
    RequestSteering::CfgTick t = steering_.cfg_tick();
    for (auto& owner : t.schedule)  // their shadow prefilled
        scheduler_->add_request(std::move(owner));
    for (auto& shadow : t.end) {  // their owner finished or was cancelled
        if (shadow->status == RequestStatus::DECODING)
            teardown_.finish(shadow);
        else if (!cancel_request(shadow, CancelLanes::None))  // not decoding: no lane holds it
            shadow->status = RequestStatus::CANCELLED;        // the engine holds nothing for it
    }
}

}  // namespace imp
