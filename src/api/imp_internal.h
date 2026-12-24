#pragma once

#include "imp/imp.h"
#include "core/logging.h"
#include "memory/weight_snapshot.h"
#include "model/model.h"

#include <exception>
#include <memory>
#include <new>
#include <utility>

namespace imp {

struct Request;  // runtime/request.h

// Nothing throws across the C ABI: every ImpError imp_*() body runs inside
// this (or an equivalent) try/catch, gated by tools/check_api_guard.py
// (AUDIT_ARCH_2026 G-10: 4 of 23 entry points had no catch).
template <class F>
ImpError api_guard(const char* fn, F&& body) noexcept {
    try {
        return std::forward<F>(body)();
    } catch (const std::bad_alloc&) {
        return IMP_ERROR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        IMP_LOG_ERROR("%s: %s", fn, e.what());
        return IMP_ERROR_INTERNAL;
    } catch (...) {
        return IMP_ERROR_INTERNAL;
    }
}

// Forward-declared deliberately: ImpContext_T only stores an Engine, and
// including runtime/engine.h here would hit every TU that includes this
// header. The out-of-line destructor makes the forward declaration legal.
class Engine;
}  // namespace imp

// Internal handle types backing the opaque C API handles.
// Shared between imp_api.cpp and tool binaries that need
// direct access to the engine (imp-cli, imp-server).

struct ImpModel_T {
    std::shared_ptr<imp::Model> model;
};

struct ImpWeightSnapshot_T {
    std::unique_ptr<imp::WeightSnapshot> snap;
};

struct ImpContext_T {
    ImpContext_T();
    ~ImpContext_T();

    ImpModel model_handle = nullptr;
    std::unique_ptr<imp::Engine> engine;

    // State for token-level prefill/decode API
    std::shared_ptr<imp::Request> active_request;

    // Multi-token step consumption (self-speculative decode produces N tokens per step)
    size_t consumed_output = 0;

    // First token the last prefill sampled, -1 before any (imp_prefill_token, #2251).
    int32_t prefill_token = -1;

    // What a call without params (NULL, imp_prefill) runs with: imp_default_params of the ImpConfig.
    ImpGenerateParams default_params = imp_generate_params_default();
};

// imp_generate_params_default() with ImpConfig's temperature, top_p, top_k and max_tokens.
ImpGenerateParams imp_default_params(const ImpConfig& config);

// Steps until the request leaves PREFILLING; still PENDING after 8 rounds = cancelled, KvCapacity.
void imp_prefill_until_admitted(ImpContext ctx, imp::Request& req, int n_tokens);
