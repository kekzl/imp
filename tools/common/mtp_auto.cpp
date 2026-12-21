#include "mtp_auto.h"

#include "core/logging.h"
#include "runtime/config.h"
#include "core/config/speculative.h"
#include "model/mtp_head.h"
#include "model/safetensors_loader.h"
#include "runtime/spec_batch_verify_state.h"

#include <algorithm>

namespace imp::tools {

void mtp_auto_restore_startup(RuntimeConfig& cfg, std::unique_ptr<RuntimeConfig>& startup) {
    if (startup)
        cfg = *startup;
    else
        startup = std::make_unique<RuntimeConfig>(cfg);
}

int mtp_auto_request_k(const RuntimeConfig& cfg) {
    const int configured = cfg.speculative->mtp_k;
    if (configured >= 0)
        return configured;  // explicit: off (0) or a pinned depth
    if (cfg.runtime.deterministic)
        return 0;  // MTP greedy trajectories are not eager-equal
    // Concurrent serving loads the head too: on a GDN hybrid it drafts while one request decodes;
    // mtp_auto_finalize turns it off on other concurrent servers.
    return kMtpAutoK;
}

int mtp_auto_engine_batch(RuntimeConfig& cfg, int configured_batch, bool gdn_hybrid, int requested_k,
                          bool head_loaded, int head_auto_k_cap) {
    const bool bound = configured_batch == 1 && gdn_hybrid && cfg.speculative->mtp_k < 0 && requested_k > 0 &&
                       head_loaded && head_auto_k_cap >= 0 &&
                       mtp_bound_verify_config_rows(cfg) >= kMtpBoundVerifyEngineBatch;
    if (!bound)
        return configured_batch;
    cfg.runtime.max_batch_size = 1;
    IMP_LOG_INFO(
        "max_batch_size 1: engine batch %d with runtime.max_batch_size=1, the one chat verifies its MTP "
        "drafts on the bound path (admission, decode and KV pool stay at 1 chat). Set "
        "speculative.mtp_k=2 for the single-stream chain.",
        kMtpBoundVerifyEngineBatch);
    return kMtpBoundVerifyEngineBatch;
}

MtpAutoServing mtp_auto_serving(int configured_batch, bool gdn_hybrid) {
    if (configured_batch == 1)
        return MtpAutoServing::SingleStream;
    return gdn_hybrid ? MtpAutoServing::ConcurrentHybrid : MtpAutoServing::ConcurrentOther;
}

int mtp_auto_after_load(RuntimeConfig& cfg, int requested_k, bool head_loaded, int explicit_flag,
                        int head_auto_k_cap, MtpAutoServing serving) {
    if (explicit_flag > 0)
        return explicit_flag;  // a tool flag outranks the config
    mtp_auto_finalize(cfg, requested_k, head_loaded, head_auto_k_cap, serving);
    // The pending slot was stashed before the load (it gates loader
    // behaviour); re-publish so the engine takes the resolved pair.
    set_pending_runtime_config(cfg);
    // Everything downstream takes the RESOLVED depth: asking to enable a head
    // the checkpoint does not have logs an error for an already-made decision.
    return cfg.speculative->mtp_k;
}

namespace {
// A concurrent GDN-hybrid server keeps the KV pool: drafts score LM-head rows [0, 98304) and the NVFP4
// draft copy holds only those. Drafts past the first per bound request stay: factor rows replace their
// spare slots (3.22 MiB vs 79.5 MiB per row).
void mtp_concurrent_pool_defaults(RuntimeConfig& cfg, MtpAutoServing serving) {
    if (cfg.speculative->mtp_k <= 0 || serving != MtpAutoServing::ConcurrentHybrid)
        return;
    // Rows [0, 98304) hold 99.94 % of Qwen3.8 agent output tokens.
    const bool vocab = !cfg.was_set("speculative.mtp_draft_vocab");
    if (vocab)
        cfg.speculative->mtp_draft_vocab = 98304;
    // Qwen3.8-27B, 1 chat: prefix copy (270 MiB, 786 KV blocks) 204.26 tok/s, FP8 head 198.04, full copy
    // (682 MiB, 1990 blocks) 192.68. The full copy (mtp_draft_vocab=0 set) stays off.
    const bool head = !cfg.was_set("speculative.mtp_nvfp4_head") && cfg.speculative->mtp_draft_vocab <= 0;
    if (head)
        cfg.speculative->mtp_nvfp4_head = false;
    if (head || vocab)
        IMP_LOG_INFO(
            "speculative: concurrent server -> mtp_nvfp4_head=%s, mtp_draft_vocab=%d "
            "(KV pool kept for concurrent chats; set a key to override)",
            cfg.speculative->mtp_nvfp4_head ? "true" : "false", cfg.speculative->mtp_draft_vocab);
}
}  // namespace

const char* mtp_auto_finalize(RuntimeConfig& cfg, int requested_k, bool head_loaded, int head_auto_k_cap,
                              MtpAutoServing serving) {
    if (cfg.speculative->mtp_k >= 0) {
        if (cfg.speculative->mtp_k > 0 && head_loaded && head_auto_k_cap == kMtpOptInPair &&
            !cfg.was_set("speculative.ngram"))
            cfg.speculative->ngram = false;
        mtp_concurrent_pool_defaults(cfg, serving);
        mtp_verify_depth_follows_k(cfg);
        return nullptr;  // explicit depth, nothing else to resolve
    }

    if (requested_k > 0 && head_loaded && serving == MtpAutoServing::ConcurrentOther) {
        // Not a GDN hybrid: batch > 1 round-robin verifies with the n-gram matcher, which the pair
        // would turn off. Keep the documented concurrent default.
        cfg.speculative->mtp_k = 0;
        static constexpr const char* kWhy =
            "this server takes concurrent requests and the model is not a GDN hybrid "
            "(MTP drafts for one request at a time)";
        IMP_LOG_INFO(
            "speculative.mtp_k: auto -> off (%s). Set speculative.mtp_k=2 with speculative.ngram=false "
            "to force it.",
            kWhy);
        return kWhy;
    }
    if (requested_k > 0 && head_loaded && head_auto_k_cap < 0) {
        cfg.speculative->mtp_k = 0;
        static constexpr const char* kNoGain =
            "a qwen4_exp per-expert FP8 head does not pay: Qwen3.8-Flash-Next k=1 53.15 vs 65.31 tok/s "
            "(#2272)";
        static constexpr const char* kContext =
            "Qwen4-35B-A3B k=2 decodes 373 vs 317 tok/s, but its head keeps about 1 GiB of VRAM from the KV "
            "pool, so the auto context gets shorter";
        const bool opt_in = head_auto_k_cap == kMtpOptInPair;
        const char* why = opt_in ? kContext : kNoGain;
        IMP_LOG_INFO("speculative.mtp_k: auto -> off (%s). Set speculative.mtp_k=%d to force it.", why,
                     opt_in ? kMtpAutoK : 1);
        return why;
    }
    if (requested_k > 0 && head_loaded) {
        // A concurrent GDN hybrid drafts what its bound verify stages per request (up to 7 with factor rows).
        if (serving == MtpAutoServing::ConcurrentHybrid && mtp_bound_verify_config_rows(cfg) > 0)
            requested_k = std::max(requested_k, mtp_bound_verify_top_depth(cfg));
        if (head_auto_k_cap > 0 && requested_k > head_auto_k_cap)
            requested_k = head_auto_k_cap;  // the head's own auto depth (mtp_auto_k_cap)
        cfg.speculative->mtp_k = requested_k;
        // The measured recommendation is the PAIR: with the matcher on, the
        // head drafted 1 token where it drafts 100 with it off (#1796). An
        // operator who set ngram themselves keeps their setting.
        const bool ngram_explicit = cfg.was_set("speculative.ngram");
        if (!ngram_explicit)
            cfg.speculative->ngram = false;
        IMP_LOG_INFO(
            "speculative.mtp_k: auto -> %d with ngram=%s (%s, checkpoint ships an "
            "MTP head; measured +27-30%% on thinking chats, +17-21%% plain decode on "
            "Qwen3.8-27B-NVFP4). Set speculative.mtp_k=0 to opt out.",
            requested_k, cfg.speculative->ngram ? "true (explicitly set)" : "false",
            serving == MtpAutoServing::ConcurrentHybrid
                ? "concurrent server: drafts while one request decodes"
                : "single-stream run");
        mtp_concurrent_pool_defaults(cfg, serving);
        mtp_verify_depth_follows_k(cfg);
        return nullptr;
    }

    cfg.speculative->mtp_k = 0;
    if (requested_k > 0) {
        // Asked for the head, checkpoint does not have one (or it failed to
        // load): say so, and leave the n-gram matcher alone.
        IMP_LOG_INFO("speculative.mtp_k: auto -> off (this checkpoint ships no loadable MTP head)");
    }
    return nullptr;
}

void mtp_attach_external_head(Model& model, const RuntimeConfig& cfg, int requested_k) {
    if (requested_k <= 0)
        return;
    // An explicit file wins over the checkpoint's own head (the calibrated Looped-Qwen3.8 head).
    if (!cfg.speculative->mtp_head.empty()) {
        (void)attach_mtp_head_file(model, cfg.speculative->mtp_head);
        return;
    }
    if (model.mtp_ && model.mtp_->loaded)
        return;
    if (!model.mtp_)
        return;
    // Incomplete embedded head: a neighbouring checkpoint whose head equals it byte for byte completes it.
    const std::string sibling = find_sibling_mtp_head(*model.mtp_, model.source_path());
    if (!sibling.empty() && attach_mtp_head_file(model, sibling))
        IMP_LOG_INFO(
            "MTP head completed from %s (equals the embedded mtp.* tensors byte for byte); "
            "speculative.mtp_k=0 opts out",
            sibling.c_str());
}

}  // namespace imp::tools
