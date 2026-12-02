// Engine init phase: resolve quant/KV/SSM dtype policies + compute max
// sequence length from VRAM budget. Pure orchestration of RuntimeConfig
// and Model metadata: no kernel launches, no allocations. Methods remain
// Engine::* with declarations in engine.h.

#include "runtime/engine.h"
#include "runtime/model_source_bytes.h"
#include "runtime/resolver_estimates.h"
#include "runtime/rope_override.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include "runtime/engine_internal.h"
#include "runtime/config.h"
#include "core/config/attention.h"
#include "core/config/gdn.h"
#include "core/config/gemm.h"
#include "core/config/kv_cache.h"
#include "core/config/moe.h"
#include "core/config/speculative.h"
#include "runtime/vram_budget.h"
#include "runtime/offload_spec_defaults.h"
#include "model/model_arch.h"
#include "compute/attention_paged.h"
#include "core/process_diag.h"
#include "core/kv_dtype.h"
#include "core/logging.h"
#include "core/tensor.h"
#include "core/config/lm_head_mode.h"
#include "memory/vram_query.h"
#include "memory/kv_cache.h"
#include "memory/plan.h"
#include "memory/ssm_state_size.h"
#include "model/host_expert_fit.h"
#include "exec/expert_batch_policy.h"
#include "runtime/plan_shadow.h"
#include "runtime/scheduler.h"
#include "model/mtp_head.h"

#include <algorithm>
#include <cstdlib>

namespace imp {

namespace {

// CUBLAS_WORKSPACE_CONFIG for deterministic cuBLAS: 8 workspaces of 4096 KiB.
constexpr const char kCublasDeterministicWorkspace[] = ":4096:8";

}  // namespace

// Crude pre-upload weight-footprint estimate (weights are still host/mmap at
// resolver time, so cudaMemGetInfo reports the near-empty card). Shared by
// the auto max_batch_size and auto max_seq_len resolvers.
// `host_expert_layers`: moe.force_host_experts, the last N layers whose experts stay in host
// RAM and never take VRAM. Counting them anyway made a host-offloaded MoE look far bigger than
// the card: Qwen3.8-Flash-Next estimated 78.5 GB against 9.4 GB of resident weights, which put
// the tier floor at 1 and the headroom at 0, so the auto batch never left one sequence. The
// expert cache that serves those layers is charged where it is sized, not here.
// `expert_bytes`: the loaded expert tensors (model_host_expert_bytes), 0 = the per-layer formula,
// which counts every layer at 2 B per element: Nemotron-3-Nano (23 MoE of 52 layers, two FP4
// matrices) read 66 GB against 15.4 GiB loaded and served every expert from the host-expert path.
size_t approx_weight_footprint_bytes(const ModelConfig& mcfg, int host_expert_layers, size_t expert_bytes) {
    size_t bytes = static_cast<size_t>(mcfg.d_model) * mcfg.d_model * mcfg.n_layers * 12;
    if (mcfg.n_experts > 0) {
        const int resident_layers =
            std::max(0, mcfg.n_layers - std::max(0, std::min(host_expert_layers, mcfg.n_layers)));
        bytes += expert_bytes > 0 ? expert_bytes / static_cast<size_t>(mcfg.n_layers) * resident_layers
                                  : static_cast<size_t>(mcfg.n_experts) * mcfg.expert_d_ff * mcfg.d_model *
                                        resident_layers * 2;
    }
    return bytes;
}

// How many MoE layers the loader will leave on the host. It uploads experts only while
// they fit (weight_upload.cpp decide_expert_layer_placement_), so a model whose full
// footprint exceeds the card ends up serving every MoE layer from the expert cache.
// Without this the auto resolvers plan as if the experts were free and hand the KV pool
// VRAM the expert cache needs: on Qwen3.8-Flash-Next that produced max_seq_len 131072
// and a start that refused with "the slot path needs at least 30 slots per layer and has 0".
int estimated_host_expert_layers(const ModelConfig& mcfg, int forced, size_t free_vram, size_t expert_bytes) {
    if (forced > 0 || mcfg.n_experts <= 0)
        return std::max(0, std::min(forced, mcfg.n_layers));
    return approx_weight_footprint_bytes(mcfg, 0, expert_bytes) > free_vram ? mcfg.n_layers : 0;
}

// K+V elements per token with per-layer geometry (head_dim_per_layer set), 0 = uniform model. Skips
// non-attention and KV-shared layers, and windowed layers when SWA sizing excludes them.
size_t kv_elems_per_token_per_layer(const ModelConfig& mcfg, const ModelProfile& prof, int head_dim,
                                    bool swa_excluded) {
    if (static_cast<int>(mcfg.head_dim_per_layer.size()) != mcfg.n_layers)
        return 0;
    size_t elems = 0;
    for (int l = 0; l < mcfg.n_layers; l++) {
        const int listed = l < static_cast<int>(mcfg.n_kv_heads_per_layer.size())
                               ? mcfg.n_kv_heads_per_layer[static_cast<size_t>(l)]
                               : -1;
        if (listed == 0 || mcfg.layer_kv_shared(l) || (swa_excluded && layer_swa_window(mcfg, prof, l) > 0))
            continue;
        const int hd_l = mcfg.head_dim_per_layer[static_cast<size_t>(l)];
        elems += static_cast<size_t>(listed > 0 ? listed : mcfg.n_kv_heads) * (hd_l > 0 ? hd_l : head_dim) *
                 2;
    }
    return elems;
}

namespace {

// Whether the upload will pin the host-resident experts (weight_upload.cpp host_experts_pinnable),
// from the loaded expert tensors: all of them count, the upload may still keep some on the card.
bool host_pins_experts(const Model& model, int host_expert_pool_mib) {
    const size_t bytes = model_host_expert_bytes(model);
    return !host_expert_pool_caps(bytes, host_expert_pool_mib) && host_ram_holds(bytes);
}

}  // namespace

// Runtime RoPE-scaling override (imp.conf [rope]): injects YaRN/linear
// scaling into a model, mirroring HF-loader semantics (hf_config_loader.cpp):
// rope_freq_scale stores the FACTOR, the kernel applies 1/factor and
// self-computes mscale 1 + 0.1*ln(factor) (rope_yarn.cuh). Must run before
// init_compute_max_seq_len_() (extended window feeds KV sizing) and before
// executor setup (yarn_corr_dims_ + the MTP draft head need final fields).
bool apply_rope_override(ModelConfig& mcfg, const RuntimeConfig::Rope& rope) {
    if (rope.scaling.empty())
        return false;
    if (rope.scaling != "yarn" && rope.scaling != "linear") {
        IMP_LOG_WARN("[rope] scaling=\"%s\" unknown (yarn|linear) — override ignored",
                     rope.scaling.c_str());
        return false;
    }
    if (rope.factor <= 1.0f) {
        IMP_LOG_WARN("[rope] factor=%.3f must be > 1.0 — override ignored", rope.factor);
        return false;
    }
    // Refuse model classes where a scalar factor is silently wrong:
    // per-dimension frequency tables (LongRoPE / llama3 precomputed pairs),
    // MLA (YaRN mscale is entangled with the softmax scale ratio, #880),
    // and NoPE (no rotary embedding to scale).
    if (!mcfg.rope_short_factor.empty() || !mcfg.rope_long_factor.empty()) {
        IMP_LOG_ERROR("[rope] model uses per-dimension RoPE tables (LongRoPE/llama3) — "
                      "override refused");
        return false;
    }
    if (mcfg.is_mla()) {
        IMP_LOG_ERROR("[rope] MLA models entangle YaRN mscale with the softmax scale — "
                      "override refused");
        return false;
    }
    if (mcfg.rope_attn_disabled) {
        IMP_LOG_ERROR("[rope] model uses NoPE attention (no rotary embedding) — override refused");
        return false;
    }

    // Resolve the native window the factor applies to BEFORE touching
    // max_seq_len: explicit rope.orig_ctx > model-declared rope_n_ctx_orig >
    // the model's declared context.
    int orig_ctx = rope.orig_ctx > 0 ? rope.orig_ctx
                   : mcfg.rope_n_ctx_orig > 0 ? mcfg.rope_n_ctx_orig
                                              : mcfg.max_seq_len;
    if (orig_ctx <= 0) {
        IMP_LOG_WARN("[rope] cannot resolve original context (orig_ctx=0, model ctx=%d) — "
                     "override ignored",
                     mcfg.max_seq_len);
        return false;
    }

    if (mcfg.rope_freq_scale != 1.0f || mcfg.yarn_ext_factor > 0.0f) {
        IMP_LOG_WARN("[rope] model already declares scaling (freq_scale=%.3f, yarn_ext=%.2f) — "
                     "replacing with %s factor=%.2f (set rope.orig_ctx if the declared context "
                     "is already extended)",
                     mcfg.rope_freq_scale, mcfg.yarn_ext_factor, rope.scaling.c_str(), rope.factor);
    }

    mcfg.rope_freq_scale = rope.factor;
    if (rope.scaling == "yarn") {
        mcfg.yarn_ext_factor = 1.0f;
        mcfg.yarn_attn_factor = rope.attn_factor;
        mcfg.yarn_beta_fast = rope.beta_fast;
        mcfg.yarn_beta_slow = rope.beta_slow;
        mcfg.rope_n_ctx_orig = orig_ctx;
    } else {  // linear: pure interpolation, no YaRN blending
        mcfg.yarn_ext_factor = 0.0f;
        mcfg.rope_n_ctx_orig = orig_ctx;
    }

    int extended = static_cast<int>(rope.factor * static_cast<float>(orig_ctx));
    mcfg.max_seq_len = std::max(mcfg.max_seq_len, extended);

    if (mcfg.sliding_window_pattern > 0 || !mcfg.swa_layers.empty()) {
        IMP_LOG_INFO("[rope] note: sliding-window layers keep freq_scale=1.0 by design — the "
                     "override affects global-attention layers only");
    }
    IMP_LOG_INFO("[rope] override applied: %s factor=%.2f orig_ctx=%d → model ctx %d "
                 "(attn_factor=%.2f, beta=%.1f/%.1f)",
                 rope.scaling.c_str(), rope.factor, orig_ctx, mcfg.max_seq_len, rope.attn_factor,
                 rope.beta_fast, rope.beta_slow);
    return true;
}

void Engine::init_apply_rope_override_() {
    // false = override refused and logged (WARN/ERROR); the model keeps its own RoPE.
    (void)apply_rope_override(model_->config_, runtime_config_.rope);
}

// KV cache dtype policy + FP8 KV NaN-bug deterministic-cuBLAS workaround +
// max_batch_size auto-sizing. Default FP16 (safe); FP8/NVFP4/MXFP4-KV are
// opt-in.
void Engine::init_resolve_kv_dtype_policy_() {
    const auto& mcfg = model_->config();

    // Resolve the config-file KV dtype string into the engine enum. CLI flags
    // (--kv-fp8 / --kv-int4 / ...) set rt_.kv_cache_dtype directly and win;
    // this only resolves when the CLI left it at the F16 default. "auto" honors
    // kv_cache_quant_algo=FP8 only for archs verified safe
    // (kv_fp8_hint_default_safe); explicit fp16 opts out, explicit
    // fp8/int8/int4/nvfp4/mxfp4 force that dtype.
    const QType kv_cli_pin = rt_.kv_cache_dtype;
    if (rt_.kv_cache_dtype == QType::F16) {
        const std::string& kv_str = runtime_config_.kv_cache->dtype;
        if (kv_str == "fp8") {
            rt_.kv_cache_dtype = QType::FP8_E4M3;
        } else if (kv_str == "int8") {
            rt_.kv_cache_dtype = QType::INT8;
        } else if (kv_str == "int4") {
            rt_.kv_cache_dtype = QType::INT4;
        } else if (kv_str == "nvfp4") {
            rt_.kv_cache_dtype = QType::NVFP4;
        } else if (kv_str == "mxfp4") {
            rt_.kv_cache_dtype = QType::MXFP4_KV;
        } else if (kv_str != "auto" && kv_str != "fp16" && !kv_str.empty()) {
            // Unrecognised value: warn rather than silently keep FP16 (the
            // config key spelling differs from the QType name, e.g. "mxfp4"
            // here vs QType::MXFP4_KV).
            IMP_LOG_WARN(
                "kv_cache.dtype=\"%s\" is not a known value "
                "(auto|fp16|fp8|int8|int4|nvfp4|mxfp4) — keeping FP16 KV.",
                kv_str.c_str());
        } else if (kv_str == "auto" && kv_nvfp4_default_safe(mcfg.arch)) {
            // Capacity, not speed: on a GDN hybrid the KV cache covers only the
            // attention layers and bounds max_seq_len. NVFP4 costs ~0.3% PPL
            // for 2.7x the context on this family. Checked before the FP8
            // arms so a family on both lists gets the capacity trade;
            // head_dim/sink fallbacks below can still revert to FP16.
            rt_.kv_cache_dtype = QType::NVFP4;
            IMP_LOG_INFO(
                "KV cache dtype: NVFP4 (auto: %s measured at <= +0.35%% PPL for 2.7-3.2x the "
                "context; set kv_cache.dtype=fp16 to opt out)",
                model_arch_name(mcfg.arch));
        } else if (kv_str == "auto" && mcfg.kv_cache_quant_hint == "FP8" &&
                   kv_fp8_hint_default_safe(mcfg.arch)) {
            rt_.kv_cache_dtype = QType::FP8_E4M3;
            IMP_LOG_INFO("KV cache dtype: FP8_E4M3 (auto — honoring model author's "
                         "kv_cache_quant_algo=FP8; %s verified safe for long-context FP8 KV; "
                         "set kv_cache.dtype=fp16 to opt out)",
                         model_arch_name(mcfg.arch));
        } else if (kv_str == "auto" && kv_fp8_no_hint_default_safe(mcfg.arch)) {
            // No checkpoint hint (GGUF exports never carry one): upgrade on
            // the stricter arch-measured no-hint gate, since long-context
            // GGUF decode was leaving up to 39% on the table under the hint-only policy.
            rt_.kv_cache_dtype = QType::FP8_E4M3;
            IMP_LOG_INFO("KV cache dtype: FP8_E4M3 (auto — %s measured PPL-neutral for "
                         "long-context FP8 KV without a checkpoint hint; "
                         "set kv_cache.dtype=fp16 to opt out)",
                         model_arch_name(mcfg.arch));
        }
    }

    // An explicit pin that costs context on this family gets one line saying
    // so: a pin can invert silently when the "auto" default changes (e.g.
    // from FP16 to NVFP4) without the pin itself being touched. Evaluated
    // before the head_dim/sink fallbacks below, so this reports the user's
    // choice, not a fallback's.
    const bool kv_dtype_pinned = kv_dtype_is_explicit_pin(kv_cli_pin, runtime_config_.kv_cache->dtype);
    if (kv_dtype_pinned) {
        const int factor = kv_pin_context_cost_factor(mcfg.arch, rt_.kv_cache_dtype);
        if (factor > 1) {
            IMP_LOG_WARN(
                "KV cache dtype pinned to %s on %s: %dx the bytes per token of this "
                "family's auto default (NVFP4), so roughly %dx less context fits. "
                "Drop the pin (kv_cache.dtype=auto) to get it back.",
                qtype_name(rt_.kv_cache_dtype), model_arch_name(mcfg.arch), factor, factor);
        }
    }

    // Learned attention sinks are applied by the FP16 paged decode kernels
    // and nothing else, so a quantized KV cache on a sink model silently
    // drops the sink term (decided here, before dtype is fixed downstream;
    // executor_attention_decode.cu only warns at decode time). Two distinct
    // questions: (1) does the dtype's kernel apply the sink term at all
    // (paged_attention_applies_sinks(), a capability check) vs (2) is the
    // result usable on a sink model (measured per dtype). INT4 answers yes
    // to (1) (#1345) but no to (2): gpt-oss returns empty completions on
    // INT4 KV, so it keeps the fallback despite passing (1).
    const bool sink_dtype_ok = paged_attention_applies_sinks(rt_.kv_cache_dtype) &&
                               rt_.kv_cache_dtype != QType::INT4;
    if (!sink_dtype_ok && model_->profile().learned_attn_sinks) {
        IMP_LOG_WARN(
            "KV cache dtype: %s requested, but this architecture carries learned attention "
            "sinks and this dtype cannot serve them (#1345) — falling back to FP16 KV "
            "rather than serving a wrong softmax denominator.",
            qtype_name(rt_.kv_cache_dtype));
        rt_.kv_cache_dtype = QType::F16;
    }

    // #1674: the sink guard above doesn't ask whether a decode kernel exists
    // for this model's head_dim; a missing template silently left output
    // unwritten. Same fallback shape as the sink arm, per head_dim used.
    std::set<int> dims;
    if (mcfg.head_dim > 0)
        dims.insert(mcfg.head_dim);
    for (int d : mcfg.head_dim_per_layer)
        if (d > 0)
            dims.insert(d);
    if (rt_.kv_cache_dtype != QType::F16) {
        for (int d : dims) {
            if (!paged_attention_serves_head_dim(rt_.kv_cache_dtype, d)) {
                IMP_LOG_WARN(
                    "KV cache dtype: %s requested, but its paged decode kernels have no template "
                    "for head_dim %d (#1674) — falling back to FP16 KV rather than leaving the "
                    "attention output unwritten.",
                    qtype_name(rt_.kv_cache_dtype), d);
                rt_.kv_cache_dtype = QType::F16;
                break;
            }
        }
    }

    // FP8 KV at a head_dim without the fast four-token/GQA-lane kernels (96,
    // attention_paged.h) falls back to the scalar decode kernel, silently
    // losing the FP8 decode speedup. Warned only for an explicit pin:
    // auto-resolved FP8 is already gated to head_dim-128 families, so warning
    // there would report a decision the engine made itself.
    if (rt_.kv_cache_dtype == QType::FP8_E4M3 && kv_dtype_pinned) {
        for (int d : dims) {
            if (paged_fp8_decode_has_fast_kernel(d))
                continue;
            IMP_LOG_WARN(
                "FP8 KV at head_dim %d: the fast decode kernels cover head_dim 64/128/256/512, "
                "the scalar path serves this model.",
                d);
        }
    }

    if (rt_.kv_cache_dtype == QType::F16) {
        IMP_LOG_INFO("KV cache dtype: FP16 (default — pass --kv-fp8 for FP8 E4M3 memory savings)");
    } else if (rt_.kv_cache_dtype == QType::NVFP4) {
        IMP_LOG_INFO("KV cache dtype: NVFP4 (FP4 E2M1 + UE4M3 per-16-elem scales, ~3.6× compression)");
        if (rt_.use_fp8_prefill) {
            IMP_LOG_INFO("NVFP4 KV: disabling FP8 prefill cache (avoid stacked low-precision drift)");
            rt_.use_fp8_prefill = false;
        }
    } else if (rt_.kv_cache_dtype == QType::MXFP4_KV) {
        IMP_LOG_INFO("KV cache dtype: MXFP4_KV (FP4 E2M1 + UE8M0 per-16-elem scales, ~3.6× compression)");
        if (rt_.use_fp8_prefill) {
            IMP_LOG_INFO("MXFP4_KV: disabling FP8 prefill cache (avoid stacked low-precision drift)");
            rt_.use_fp8_prefill = false;
        }
    }

    // The deterministic forcing below (#680) works around NaNs in the
    // cuBLAS-attention + FP8 round-trip; unneeded once FA2 serves all
    // attention (hd=128, and hd=256 since #930), since cuBLAS attention never
    // touches the FP8 KV there. Non-FA2 configs (learned sinks/hd=64,
    // heterogeneous per-layer shapes like gemma-4) still need it.
    const bool fa2_hd_ok = mcfg.head_dim == 128 || mcfg.head_dim == 256;
    const bool fa2_serves_attention = fa2_hd_ok && runtime_config_.attention->fmha_fa2 != "never";
    if (rt_.kv_cache_dtype == QType::FP8_E4M3 && fa2_serves_attention &&
        !runtime_config_.runtime.deterministic_gemm) {
        IMP_LOG_INFO("FP8 KV cache: FA2 serves all attention (hd=128/256) — skipping the legacy "
                     "deterministic-cuBLAS forcing (non-FA2 configs — learned sinks, heterogeneous "
                     "per-layer shapes — keep it; set runtime.deterministic_gemm=true to force)");
    }
    if (rt_.kv_cache_dtype == QType::FP8_E4M3 && !fa2_serves_attention &&
        !runtime_config_.runtime.deterministic_gemm) {
        // Mutates the per-Engine RuntimeConfig in place; also updates the
        // process_diag cache since free-function readers (gemm.cu's
        // algo-selection skip-benchmark branch) read from there, not from
        // RuntimeConfig.
        runtime_config_.runtime.deterministic_gemm = true;
        process_diag_set_deterministic_gemm(true);
        // NOLINTNEXTLINE(concurrency-mt-unsafe): cuBLAS reads this knob from the env only
        setenv("CUBLAS_WORKSPACE_CONFIG", kCublasDeterministicWorkspace, 0);
        IMP_LOG_INFO(
            "FP8 KV cache: forcing runtime.deterministic_gemm=true "
            "(non-deterministic cuBLAS + FP8 round-trip → NaN).");
    }

    const size_t expert_bytes = model_ ? model_host_expert_bytes(*model_) : 0;
    rt_.host_expert_layers_est = estimated_host_expert_layers(mcfg, runtime_config_.moe->force_host_experts,
                                                              vram_free_at_install_bytes(), expert_bytes);
    if (rt_.max_batch_size <= 0) {
        // Nothing of imp's is on the card yet: the capacity is the install snapshot.
        const size_t free_vram_now = vram_free_at_install_bytes();
        size_t approx_weight_bytes = approx_weight_footprint_bytes(
            mcfg,
            estimated_host_expert_layers(mcfg, runtime_config_.moe->force_host_experts, free_vram_now,
                                         expert_bytes),
            expert_bytes);
        // Weight-footprint tier: kept as a FLOOR so this never regresses
        // below the previous default for any model.
        int tier;
        if (approx_weight_bytes > 20ULL * 1024 * 1024 * 1024)
            tier = 1;
        else if (approx_weight_bytes > 10ULL * 1024 * 1024 * 1024)
            tier = 4;
        else if (approx_weight_bytes > 5ULL * 1024 * 1024 * 1024)
            tier = 8;
        else
            tier = 16;

        // VRAM-aware concurrency cap: the KV cache is a shared paged pool
        // clamped downstream (vram_budget), so a larger cap cannot OOM, only
        // enables more continuous-batching concurrency. Sized so each slot
        // retains at least kRefCtxTokens of KV within a fraction of headroom;
        // uses the reference length, not max_seq_len (not resolved yet), to
        // avoid a batch<->seq_len circular dependency. FP16-conservative,
        // all-layers over-estimate of per-token KV (safe: smaller batch).
        int auto_batch = tier;
        const size_t free_vram = vram_free_at_install_bytes();
        size_t headroom = 0;
        if (free_vram > 0) {
            // Per-slot serving context floor. 4096 at FP16 KV capped Qwen3-8B at 24 slots: 32 clients
            // queued 2.4 s with 23 GB free (roadmap row 66); the paged pool and admission bound the rest.
            constexpr int kRefCtxTokens = 2048;
            constexpr int kMaxAutoBatch = 32;
            constexpr double kKvHeadroomFrac = 0.6;  // rest: workspaces + long-ctx + safety
            // Weights are NOT in VRAM yet at resolver time (still host/mmap),
            // so cudaMemGetInfo reports the near-empty card; subtract the
            // weight footprint that WILL be uploaded. approx_weight_bytes
            // under-counts NVFP4 decode/SfAtom caches; kKvHeadroomFrac
            // (0.6) reserves for those plus workspaces, and the downstream
            // KV clamp is the hard backstop.
            size_t upload_bytes = approx_weight_bytes;
            // Native-NVFP4 models: the shards on disk when smaller (as the max_seq_len resolver; Flint 26.8
            // GB estimated vs 21.2 GiB uploaded left 1.0 GB and 2 slots), plus the mandatory decode caches
            // (SfAtom slab + nvfp4_moe) built before the KV pool.
            if (mcfg.is_nvfp4_prequant)
                upload_bytes = nvfp4_weight_reserve_bytes(
                                   approx_weight_bytes,
                                   estimated_host_expert_layers(mcfg, runtime_config_.moe->force_host_experts,
                                                                free_vram_now, expert_bytes),
                                   model_source_bytes(model_->source_path())) +
                               native_cache_demand().total();
            headroom = (free_vram > upload_bytes) ? (free_vram - upload_bytes) : 0;
            int nkv = mcfg.n_kv_heads > 0 ? mcfg.n_kv_heads : 1;
            int hd = mcfg.head_dim > 0 ? mcfg.head_dim
                                       : (mcfg.n_heads > 0 ? mcfg.d_model / mcfg.n_heads : 128);
            // Attention layers only: hybrids populate n_kv_heads_per_layer
            // with zeros on recurrent layers, which hold no KV. Counting all
            // layers overestimates per-token KV cost and undersizes the
            // auto batch on hybrids.
            int kv_layers = mcfg.n_layers;
            if (!mcfg.n_kv_heads_per_layer.empty()) {
                int populated = 0;
                for (size_t l = 0; l < mcfg.n_kv_heads_per_layer.size(); ++l)
                    if (mcfg.n_kv_heads_per_layer[l] > 0 && !mcfg.layer_kv_shared(static_cast<int>(l)))
                        ++populated;  // a Gemma-4 KV-shared layer holds no KV
                if (populated > 0)
                    kv_layers = populated;
            }
            kv_layers += model_->loop_pending_layers(true);  // a loop plan's pass copies, 0 otherwise
            // The KV dtype is final here (init_resolve_kv_dtype_ runs before
            // this), so size with its real per-element cost instead of the
            // old FP16 guess: the NVFP4-KV default on QWEN35 is 4x smaller.
            // Sliding-window layers hold a fixed live span per slot (window + slack + burst: 721 tokens at
            // window 513 on Flint), priced here at 2x the window instead of kRefCtxTokens.
            int swa_layers = 0, swa_window = 0;
            if (runtime_config_.kv_cache->swa_sizing_wanted(rt_.use_prefix_caching))
                for (int l = 0; l < mcfg.n_layers; ++l)
                    if (const int w = layer_swa_window(mcfg, model_->profile(), l);
                        w > 0 && !mcfg.layer_kv_shared(l)) {
                        ++swa_layers;
                        swa_window = std::max(swa_window, w);
                    }
            if (swa_layers <= 0 || swa_layers >= kv_layers)
                swa_layers = 0;
            const int swa_slot_tokens = std::min(kRefCtxTokens, 2 * swa_window);
            size_t per_tok_elems = static_cast<size_t>(nkv) * hd * 2 * (kv_layers - swa_layers);
            size_t per_tok_kv = kv_data_bytes(rt_.kv_cache_dtype, per_tok_elems);
            const size_t swa_slot_bytes = kv_data_bytes(rt_.kv_cache_dtype,
                                                        static_cast<size_t>(nkv) * hd * 2 * swa_layers) *
                                          static_cast<size_t>(swa_slot_tokens);
            // Recurrent per-sequence state (GDN/Mamba2 hybrids): unlike KV it
            // does NOT clamp downstream. SSMState allocates max_batch_size x
            // per_seq up front, so it must be in the per-slot price or auto
            // over-commits.
            size_t per_slot_state = 0;
            if (mcfg.ssm_inner_size > 0 && mcfg.ssm_state_size > 0) {
                const int n_exec = model_->executed_layers();
                int n_ssm = (kv_layers < n_exec) ? (n_exec - kv_layers) : n_exec;
                const int ssm_heads = mcfg.ssm_dt_rank > 0 ? mcfg.ssm_dt_rank : 1;
                // memory/ssm_state_size.h, F32 h state: runs BEFORE
                // init_resolve_ssm_dtype_ picks the storage dtype, so it
                // deliberately prices the widest one (conv term full kernel
                // width, 256-byte aligned).
                const SsmStateGeometry geom{n_ssm,
                                            mcfg.ssm_conv_channels(),
                                            mcfg.ssm_conv_kernel,
                                            ssm_heads,
                                            mcfg.ssm_inner_size / ssm_heads,
                                            mcfg.ssm_state_size,
                                            QType::F32,
                                            model_->ple_state_bytes()};
                per_slot_state = ssm_bytes_per_slot(geom);
            }
            size_t per_slot = (per_tok_kv * static_cast<size_t>(kRefCtxTokens)) + swa_slot_bytes +
                              per_slot_state;
            if (per_slot > 0) {
                int fit = static_cast<int>((static_cast<double>(headroom) * kKvHeadroomFrac) /
                                           static_cast<double>(per_slot));
                auto_batch = std::clamp(std::max(tier, fit), 1, kMaxAutoBatch);
            }
        }
        const int host_layers = estimated_host_expert_layers(mcfg, runtime_config_.moe->force_host_experts,
                                                             free_vram_now, expert_bytes);
        const bool host_pins = host_layers > 0 && model_ &&
                               host_pins_experts(*model_, runtime_config_.moe->host_expert_pool_mib);
        if (const int b = auto_batch_for_host_experts(auto_batch, host_layers, host_pins); b != auto_batch) {
            IMP_LOG_INFO(
                "max_batch_size: auto → %d (%d MoE layer(s) host-resident, %s; VRAM-derived value "
                "was %d, set runtime.max_batch_size to override)",
                b, host_layers,
                host_pins ? "device expert cache batches the decode rows" : "host expert tier", auto_batch);
            auto_batch = b;
        }
        rt_.max_batch_size = auto_batch;
        IMP_LOG_INFO(
            "max_batch_size: auto → %d (approx_weights=%.1f GB, post-load headroom=%.1f GB, "
            "tier-floor=%d, VRAM-aware)",
            rt_.max_batch_size, approx_weight_bytes / (1024.0 * 1024.0 * 1024.0),
            headroom / (1024.0 * 1024.0 * 1024.0), tier);
    } else {
        IMP_LOG_INFO("max_batch_size: %d (configured)", rt_.max_batch_size);
    }

    // Qwen4Exp QSA keeps ONE sequence's indexer keys (executor_qsa.cpp): with attention.qsa a
    // second sequence would select blocks from the first one's keys. PLE state is per slot.
    if (model_ && model_->ngram_table() != nullptr && runtime_config_.attention->qsa &&
        rt_.max_batch_size > 1) {
        IMP_LOG_WARN(
            "max_batch_size %d -> 1: attention.qsa holds one sequence's indexer keys. "
            "Concurrent requests are served one decode step at a time.",
            rt_.max_batch_size);
        rt_.max_batch_size = 1;
        runtime_config_.runtime.max_batch_size = std::min(runtime_config_.runtime.max_batch_size, 1);
        if (scheduler_)
            scheduler_->clamp_max_batch_size(1);
    }

    // Every decode-graph path is gated on n_sequences <= kMaxGraphPoolSize, so
    // a batch above it runs the forward EAGERLY with no clamp or warning
    // (#1646). Not clamped here: the value also bounds admission and KV
    // sizing, and silently serving fewer requests than asked is its own
    // defect. Warned once instead, at the point the number is resolved.
    if (rt_.cuda_graphs && rt_.max_batch_size > Engine::kMaxGraphPoolSize) {
        IMP_LOG_WARN(
            "max_batch_size %d exceeds the decode-graph pool (%d): any step with more than "
            "%d sequences runs eager, which measured 2.4x slower decode on this box. "
            "Lower max_batch_size, or accept eager decode above that width.",
            rt_.max_batch_size, Engine::kMaxGraphPoolSize, Engine::kMaxGraphPoolSize);
    }
}

// `runtime.prefill_graph` is default-on. Capture in engine_prefill.cpp needs an append without a
// per-chunk host absmax sync: F16, and FP8 once its per-layer scales are calibrated. On the other
// quantized KV dtypes the flag could never fire (AUDIT_ARCH_2026 C-10): resolved off here, once,
// after the KV dtype is final.
void Engine::init_resolve_prefill_graph_() {
    // FP8 KV captures once its per-layer scales are calibrated (engine_prefill.cpp gates on that).
    if (!runtime_config_.runtime.prefill_graph || rt_.kv_cache_dtype == QType::F16 ||
        rt_.kv_cache_dtype == QType::FP8_E4M3)
        return;
    runtime_config_.runtime.prefill_graph = false;
    IMP_LOG_INFO(
        "prefill graph: off, the %s KV append syncs its scale to the host per chunk and cannot "
        "be captured (F16 KV captures; runtime.prefill_graph resolved to false)",
        qtype_name(rt_.kv_cache_dtype));
}

// Auto-detect SSM state dtype for hybrid models. Nemotron-H/Mamba: FP16
// (~50% VRAM savings). GDN models (Qwen3.5/3.6) MUST keep FP32: the
// delta-rule scan kernel writes FP32 into h_state and assumes 4
// bytes/element; FP16 would halve the allocation and overflow into the
// next layer's state region.
void Engine::init_resolve_ssm_dtype_() {
    const auto& mcfg = model_->config();
    const bool has_gdn_for_dtype = (mcfg.ssm_state_size > 0) && model_->profile().is_gdn;
    if (rt_.ssm_state_dtype == QType::F32 && mcfg.ssm_state_size > 0 && !has_gdn_for_dtype) {
        rt_.ssm_state_dtype = QType::F16;
        IMP_LOG_INFO("SSM state dtype: auto → FP16 (hybrid SSM model, state_size=%d)", mcfg.ssm_state_size);
    }
    // runtime.deterministic: FP32 state + token-sequential fused scan, so output does not
    // depend on the prefill chunk partition. BF16 state rounds at every chunk end; the
    // chunkpar/chunkwise scans block 64 rows from the chunk start (#2556).
    if (has_gdn_for_dtype && process_diag_deterministic() &&
        (runtime_config_.gdn->state_bf16 || runtime_config_.gdn->chunkpar_scan ||
         runtime_config_.gdn->chunkwise_scan)) {
        runtime_config_.gdn->state_bf16 = false;
        runtime_config_.gdn->chunkpar_scan = false;
        runtime_config_.gdn->chunkwise_scan = false;
        IMP_LOG_INFO(
            "runtime.deterministic: GDN state FP32, fused scan (state_bf16, chunkpar_scan, "
            "chunkwise_scan off)");
    }
    // The Mamba2 SSD scan blocks 64 rows from the chunk start, same partition dependence.
    if (process_diag_deterministic())
        runtime_config_.gdn->ssd_scan = false;
    // gdn.state_bf16: BF16 recurrent state for GDN (halves the state traffic
    // that dominates batched decode; FP32 arithmetic in registers). Only the
    // fused scan supports it, and only at HD=SS=128: the executor drops the
    // chunkwise route when the pool is BF16, and ref_kernel has no BF16
    // kernel, so that combo keeps FP32 rather than serving a scan that corrupts.
    if (has_gdn_for_dtype && runtime_config_.gdn->state_bf16) {
        const int hd = (mcfg.ssm_dt_rank > 0) ? mcfg.ssm_inner_size / mcfg.ssm_dt_rank : 0;
        if (runtime_config_.gdn->ref_kernel) {
            IMP_LOG_WARN("gdn.state_bf16 ignored: gdn.ref_kernel has no BF16-state kernel");
        } else if (hd != 128 || mcfg.ssm_state_size != 128) {
            IMP_LOG_WARN("gdn.state_bf16 ignored: no BF16 kernel for HD=%d SS=%d", hd,
                         mcfg.ssm_state_size);
        } else {
            rt_.ssm_state_dtype = QType::BF16;
            IMP_LOG_INFO("SSM state dtype: BF16 (gdn.state_bf16; fused scan route, chunkwise off)");
        }
    }
}

// Auto-detect FP8 prefill. Under [attention] fp8_prefill = "never", keep disabled. The "never" escape
// hatch is for models (e.g. DeepSeek-R1-Distill-Qwen-14B Q6_K) that
// produce garbage decode with FP8 weight cache active: accumulated
// dequant error through deep narrow-GQA stacks.
void Engine::init_resolve_fp8_prefill_() {
    const bool no_fp8_prefill = (runtime_config_.attention->fp8_prefill == "never");
    const bool is_nvfp4_native = model_->config().is_nvfp4_prequant;
    if (is_nvfp4_native && !rt_.use_fp8_prefill) {
        IMP_LOG_INFO("FP8 prefill: disabled for native NVFP4 (NVFP4 tile GEMM used instead)");
    } else if (!rt_.use_fp8_prefill && !no_fp8_prefill) {
        int sm_major = 0;
        int sm_minor = 0;
        const bool sm_ok = cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                           cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
        int sm = (sm_major * 10) + sm_minor;
        if (!sm_ok) {
            IMP_LOG_WARN("FP8 prefill: auto → DISABLED (compute capability query failed)");
        } else if (sm >= 120 && runtime_config_.attention->fp8_prefill != "always") {
            IMP_LOG_INFO(
                "FP8 prefill: auto → DISABLED on sm_%d (cuBLAS 13.4 FP8 returns "
                "NOT_SUPPORTED at non-aligned M on consumer Blackwell; "
                "use --set attention.fp8_prefill=always to force)",
                sm);
        } else {
            rt_.use_fp8_prefill = true;
            IMP_LOG_INFO("FP8 prefill: auto → enabled");
        }
    } else if (no_fp8_prefill) {
        IMP_LOG_INFO("FP8 prefill: disabled (attention.fp8_prefill=never)");
    }
}

// Resolve NVFP4 decode mode (additive/only/none) + dual-path quant
// validation + Gemma-4 model-specific carve-outs (force FP16 paths until
// proper kernels land, except CUDA Graphs which Gemma-4 keeps since the
// MoE decode fast path is fully captured). Central place where the
// quant-stack profile is fixed.
void Engine::init_resolve_quant_flags_() {
    const auto& mcfg = model_->config();
    // --- Resolve auto-detection flags ---

    // gemm.cublas_fp16_acc=auto -> per-arch default. GeForce sm_120 quarters
    // FP32-accumulate FP16 tensor-core rate; 16F accumulate restores full
    // rate with PPL flat on Qwen3-8B. Denied for Gemma-3/4 (PPL cost) and
    // gpt-oss (FP16 residual-overflow sensitivity, same hazard class as f16
    // accumulators). "on"/"off" bypass this and apply at install time.
    if (runtime_config_.gemm->cublas_fp16_acc == "auto") {
        const auto& prof = model_->profile();
        const bool deny = prof.deny_cublas_fp16_acc;
        process_diag_set_cublas_fp16_acc(!deny);
        IMP_LOG_INFO("cuBLAS FP16-accumulate prefill: auto → %s (arch=%s)", deny ? "OFF" : "ON",
                     model_arch_name(mcfg.arch));
    }

    // NVFP4 decode mode
    rt_.nvfp4_decode_all = runtime_config_.gemm->nvfp4_decode_all;
    rt_.q8_drop_source = true;  // Phase 4c frees dense Q8_0 sources behind their IMMA planes
    rt_.q4k_in_place = true;    // dense Q4_K prefills on IMMA from the GGUF blocks, no FP16 copy
    const LmHeadMode head_mode = lm_head_mode(runtime_config_.gemm->nvfp4_lm_head);
    const bool head_fp8_rows = model_->output_proj_row_scales().data != nullptr;  // #2479
    rt_.fp8_lm_head = lm_head_builds_fp8(head_mode, model_->output_proj().qtype, head_fp8_rows);
    rt_.lm_head_source_only = lm_head_serves_source(head_mode, model_->output_proj().qtype, head_fp8_rows);

    if (rt_.use_nvfp4_decode < 0) {
        const auto wq_qtype = model_->layer(0).wq.qtype;
        const bool is_iquant = (wq_qtype == QType::IQ3_S || wq_qtype == QType::IQ4_NL ||
                                wq_qtype == QType::IQ4_XS);
        const bool nvfp4_beneficial_qtype = nvfp4_beneficial(wq_qtype, rt_.nvfp4_decode_all);
        const bool is_moe = model_->profile().is_moe;
        const bool is_gdn = model_->profile().is_gdn;

        const bool sub8bit_qtype = (wq_qtype == QType::Q4_K || wq_qtype == QType::Q3_K ||
                                    wq_qtype == QType::Q2_K || is_iquant);
        if (nvfp4_beneficial_qtype && !is_moe && !is_gdn && !sub8bit_qtype) {
            // Dense Q*_K (6-8 bit GGUF) on sm_120: mode 1 (high-precision
            // prefill cache, FP8 1B/elem or FP16 2B/elem, PLUS an NVFP4
            // decode cache, 0.5B/elem). Prefill-on-NVFP4 corrupts the prompt
            // and degenerates output for 8-bit GGUF (mode 2 is reserved for
            // sub-8-bit weights below). docs/GOAL.md ranks decode #1 for the
            // north-star, so dense Q*_K defaults to decode-first mode 1.
            rt_.use_nvfp4_decode = 1;
            IMP_LOG_INFO("NVFP4 decode: auto → mode 1 (dense Q*_K — decode-first)");
        } else if (nvfp4_beneficial_qtype && !is_moe && !is_gdn && sub8bit_qtype) {
            // Sub-8-bit with nvfp4_decode_all: mode 2 (NVFP4 only). Mode 1
            // wastes budget on FP16 cache that starves the NVFP4 decode cache.
            rt_.use_nvfp4_decode = 2;
            IMP_LOG_INFO("NVFP4 decode: auto → mode 2 (sub-8-bit Q*_K + decode_all)");
        } else if (is_gdn) {
            // GDN models with large d_model: enable NVFP4 for attention + FFN weights,
            // but SSM/GDN projections (ssm_in/ssm_out) will be excluded in
            // pre_dequant_weights to preserve recurrent state precision.
            rt_.use_nvfp4_decode = 2;
            IMP_LOG_INFO(
                "NVFP4 decode: auto → mode 2 (GDN model — "
                "ssm_in/ssm_out excluded for precision)");
        } else {
            const char* why = is_moe ? "MoE" : "non-Q*_K-6-8bit";
            rt_.use_nvfp4_decode = 2;
            IMP_LOG_INFO("NVFP4 decode: auto → mode 2 (%s)", why);
        }
    }

    // FP8 prefill auto-disable for sub-8-bit models: Q4_K->FP8 loses ~1 bit
    // per weight element, compounding into degenerate output over many
    // attention layers. The dequant fallback (#431) handles these models by
    // dequanting Q4_K->FP16 on each forward.
    if (rt_.use_fp8_prefill) {
        auto qtype = model_->layer(0).wq.qtype;
        bool sub_8bit = (qtype == QType::Q4_0 || qtype == QType::Q4_K || qtype == QType::Q5_0 ||
                         qtype == QType::Q5_K || qtype == QType::Q3_K || qtype == QType::Q2_K ||
                         qtype == QType::Q4_1 || qtype == QType::Q5_1);
        if (sub_8bit) {
            rt_.use_fp8_prefill = false;
            IMP_LOG_INFO("FP8 prefill cache: auto-disabled (sub-8-bit weights → dequant fallback)");
        }
    }

    // Dual-path quant validation: requires NVFP4 decode + FP8 prefill.
    // If either is missing, auto-enable or warn.
    if (rt_.dual_path_quant) {
        if (rt_.use_nvfp4_decode <= 0) {
            IMP_LOG_WARN("Dual-path quant requires NVFP4 decode — enabling mode 2 (NVFP4 only)");
            rt_.use_nvfp4_decode = 2;
        }
        if (!rt_.use_fp8_prefill) {
            IMP_LOG_INFO("Dual-path quant: auto-enabling FP8 prefill for attention weight quality");
            rt_.use_fp8_prefill = true;
        }
    }

    // Gemma 4: FP8 prefill, NVFP4 prefill, NVFP4_SFATOM-tier paths, and CUDA graphs all
    // have incompatibilities with the per-layer head_dim + split MoE tensor
    // layout; force plain FP16 until proper kernels land. GDN models can't
    // use FP8 prefill either: recurrent state accumulates error per token,
    // and FP8 E4M3's 3-bit mantissa amplifies it through the delta rule scan.
    // Decided BEFORE executor_->init() so fp8_activation scratch buffers
    // aren't allocated and never used. Dual-path quant keeps FP8 for FFN
    // even on GDN; only attention drops to FP16.
    if (rt_.use_fp8_prefill && !rt_.dual_path_quant && model_->profile().is_gdn) {
        IMP_LOG_INFO("GDN model: disabling FP8 prefill (recurrent state needs FP16 precision)");
        rt_.use_fp8_prefill = false;
    }
    // DENSE Gemma (3 and 4) from GGUF: no longer capped to mode 1 (#514/#516
    // fixed by #539). Dense Gemma follows the same sub-8-bit mode-2 auto-pick
    // as every other arch, gated behind gemm.nvfp4_decode_all for Q4_K-class
    // sources.
    if (model_->profile().outlier_sensitive_logits) {
        // CUDA graphs enabled for Gemma-4 decode: the MoE decode fast path is
        // fully device-side (dp4a GEMV, no D2H memcpy). Only the legacy
        // host-args MoE prefill path needs D2H sync; engine_prefill.cpp runs
        // that eager (moe_prefill_uncapturable, #874) while runtime.prefill_graph
        // captures the rest.
        // FP8 prefill: no longer carved out for Gemma-4. Net effect vs FP16
        // is prefill-neutral with a long-context advantage, and FP8 halves
        // the activation cache (helps VRAM at long context). Opt out via
        // [attention] fp8_prefill = "never" for max prefill at medium pp.
        if (rt_.use_nvfp4_decode) {
            // Prequant SafeTensors NVFP4 weights are already NVFP4 on disk:
            // Phase 3a/3b (Q*_K->NVFP4->SfAtom cache) iterate `wcache_.nvfp4`,
            // which stays empty here, so they are no-ops. Phase 3-MoE
            // (cache_moe_native_nvfp4 in executor_pre_dequant.cpp) IS
            // load-bearing: it builds the contiguous per-layer expert buffer
            // that lights up the M=1 decode fast path and lets CUDA Graphs
            // capture decode without D2H expert_offsets sync.
            //
            // For Q*_K source weights the per-tensor convert->quantize loop
            // in executor_pre_dequant.cpp builds wcache_.nvfp4 per tensor; the
            // per-layer head_dim (256 SWA / 512 global) is handled uniformly
            // since each entry carries its own (N, K) shape.
            IMP_LOG_INFO("Gemma 4: NVFP4 decode cache enabled (use_nvfp4_decode=%d, prequant=%d)",
                         rt_.use_nvfp4_decode, (int)model_->config().is_nvfp4_prequant);
        }
        if (rt_.dual_path_quant) {
            IMP_LOG_INFO("Gemma 4: disabling dual_path_quant");
            rt_.dual_path_quant = false;
        }
        // FP8 KV is safe on Gemma-4: the original bug (FP8 KV calibration
        // reading garbage past the per-layer K/V region, since Gemma-4 has
        // dual head_dim 256 SWA / 512 global) is fixed in
        // src/exec/executor_kv_write.cu by narrowing the calibration view to
        // `nkv * hd` per layer.
        // Gemma 4 output_norm has extreme outliers (max=588). Small numeric jitter
        // from cuBLASLt algo selection / split-K atomics amplifies into wildly
        // different top-1 picks (coherent " Paris" vs garbage "\n"). Force
        // deterministic GEMM paths so generation is stable run-to-run.
        if (!runtime_config_.runtime.deterministic_gemm) {
            // Mutates the per-Engine RuntimeConfig in place; also updates the
            // process_diag cache so the free-function gemm.cu reader observes
            // the promotion (see FP8-KV block above).
            runtime_config_.runtime.deterministic_gemm = true;
            process_diag_set_deterministic_gemm(true);
            IMP_LOG_INFO(
                "Gemma 4: enabling runtime.deterministic_gemm (output_norm outliers amplify algo jitter)");
        }
        // NOLINTNEXTLINE(concurrency-mt-unsafe): cuBLAS reads this knob from the env only
        if (!getenv("CUBLAS_WORKSPACE_CONFIG")) {
            // NOLINTNEXTLINE(concurrency-mt-unsafe): cuBLAS reads this knob from the env only
            setenv("CUBLAS_WORKSPACE_CONFIG", kCublasDeterministicWorkspace, 1);
            IMP_LOG_INFO("Gemma 4: setting CUBLAS_WORKSPACE_CONFIG=%s for deterministic grouped GEMM",
                         kCublasDeterministicWorkspace);
        }
        // MMVQ for the weight GEMMs the NVFP4 decode overlay does not take (llama.cpp accumulation).
        // Q4_K_M: overlay 256.48 tg / PPL 231.17, MMVQ (no_nvfp4_decode_cache) 116.85 / 223.72.
        if (!model_->config().overrides.gemma4.force_mmvq) {
            model_->config_.overrides.gemma4.force_mmvq = true;
            IMP_LOG_INFO(
                "Gemma 4: MMVQ for weight GEMMs outside the NVFP4 decode overlay (llama.cpp parity)");
        }
    }
}

// Auto-detect max_seq_len. Runs AFTER model-specific overrides (Gemma-4
// forces FP16 KV etc.) so the per-token cost reflects the actual dtype
// that will be allocated. Auto ceiling is auto_max_seq_len_cap(arch) (262144 for
// the families with NIAH past 131072, model.cpp), else kAutoMaxSeqLenCap (128K),
// bounded further by VRAM and the model's declared context: a 96 GB card reaches
// the ceiling where a 32 GB one stops at its VRAM bound. An explicit
// --max-seq-len / runtime.max_seq_len bypasses the auto resolver entirely.
//
// KV block size must be resolved before init_kv_cache()/allocate_workspaces():
// anything sized earlier (e.g. the sparse decode attention budget) otherwise
// has to guess it. Same shape as the FP8-prefill disable above: a decision
// that lived in init_kv_cache and was needed earlier. Resolving here makes
// init_kv_cache a reader.
void Engine::init_resolve_kv_block_size_() {
    const auto& mcfg = model_->config();
    if (rt_.kv_block_size > 0) {
        // Explicit kv_cache.block_size (or EngineConfig from the C++ API).
        // Refused here, at load, rather than at dispatch: the FP8 tile kernel
        // silently falls back on a block it cannot tile, and a value the
        // kernels never see would otherwise measure the fallback.
        if (const char* why = kv_block_size_error(rt_.kv_block_size))
            throw std::runtime_error("kv_cache.block_size=" + std::to_string(rt_.kv_block_size) + " " + why);
        IMP_LOG_INFO("KV block size: %d (kv_cache.block_size, n_kv_heads=%d)", rt_.kv_block_size,
                     mcfg.n_kv_heads);
        return;
    }
    // 16 for every model: the old n_kv_heads<=4 -> 32 rule never won and
    // lost tg128 on the class it targeted (docs/audit/PERF_LOG.md,
    // tools/analysis/kv_block_size_ab.sh). kv_cache.block_size overrides.
    rt_.kv_block_size = kKVBlockSize;
    IMP_LOG_INFO("KV block size: auto -> %d (n_kv_heads=%d)", kKVBlockSize, mcfg.n_kv_heads);
}

// attention.sparse_topk_tokens / sparse_prefill_topk_tokens = -1 (auto): the per-arch budget,
// or 0 when the family is ungated or the metadata pool would be refused (no WARN for auto).
void Engine::init_resolve_sparse_attention_() {
    // First reader of speculative.token_recycling (the sparse refusal below): offload default first.
    apply_offload_recycling_default(runtime_config_, config_.gpu_layers);
    const auto& mcfg = model_->config();
    auto& acfg = *runtime_config_.attention;
    const char* refuse = sparse_minmax_refusal(rt_.kv_cache_dtype, mcfg.is_mla() && acfg.mla_absorb,
                                               runtime_config_.speculative->token_recycling,
                                               !config_.prefix_cache_path.empty());
    if (!refuse && !mcfg.head_dim_per_layer.empty())
        refuse = "per-layer KV geometry";
    // kv_cache.host_spill_mb no longer refuses: a spilled block carries its key min/max pages.
    const auto resolve = [&](const char* key, int& value, int family_tokens) {
        if (value >= 0)
            return;
        value = refuse ? 0 : family_tokens;
        if (value > 0)
            IMP_LOG_INFO("attention.%s: auto -> %d (arch=%s)", key, value, model_arch_name(mcfg.arch));
        else
            IMP_LOG_INFO("attention.%s: auto -> 0 (arch=%s: %s)", key, model_arch_name(mcfg.arch),
                         refuse ? refuse : "family not gated on");
    };
    resolve("sparse_topk_tokens", acfg.sparse_topk_tokens, sparse_decode_default_tokens(mcfg.arch));
    resolve("sparse_prefill_topk_tokens", acfg.sparse_prefill_topk_tokens,
            sparse_prefill_default_tokens(mcfg.arch));
}

void Engine::init_compute_max_seq_len_() {
    const auto& mcfg = model_->config();
    if (const int mb = cfg::swa_snapshot_auto_mb(runtime_config_.was_set("kv_cache.swa_snapshot_mb"),
                                                 rt_.use_prefix_caching,
                                                 model_->profile().swa_snapshot_default_mb);
        mb > 0) {
        runtime_config_.kv_cache->swa_snapshot_mb = mb;
        IMP_LOG_INFO("kv_cache.swa_snapshot_mb: unset -> %d (arch=%s: SWA sizing with prefix caching)", mb,
                     model_arch_name(mcfg.arch));
    }
    if (int v = runtime_config_.runtime.max_seq_len; v > 0) {
        // config.h: a CLI value wins over the file. --max-seq-len / a C-API
        // value is already in rt_.max_seq_len; the key fills only an
        // unset one (AUDIT_ARCH_2026 G-5).
        const int preset = rt_.max_seq_len;
        rt_.max_seq_len = max_seq_len_operator_value(preset, v);
        if (rt_.max_seq_len == v)
            IMP_LOG_INFO("max_seq_len: runtime.max_seq_len=%d", v);
        else
            IMP_LOG_INFO("max_seq_len: --max-seq-len / C-API value %d wins over runtime.max_seq_len=%d",
                         preset, v);
    }
    // Whoever set it before the auto resolver runs is the operator: the CLI
    // flag, runtime.max_seq_len, or a C-API embedding. Recorded here because
    // the value itself no longer says where it came from once auto has filled
    // it in, and the KV pool check downstream turns on exactly that.
    max_seq_len_explicit_ = rt_.max_seq_len > 0 && !inkling_ctx_auto_;  // Inkling bound: auto
    if (rt_.max_seq_len <= 0) {
        int model_ctx = mcfg.max_seq_len;  // from GGUF metadata
        // Pre-upload: the capacity is the install snapshot (0 if the query failed: sized as none).
        const size_t free_vram = vram_free_at_install_bytes();
        int head_dim = mcfg.head_dim > 0 ? mcfg.head_dim : (mcfg.d_model / mcfg.n_heads);
        // Hybrid models (Qwen3.5/3.6 GDN, Nemotron-H Mamba2) populate
        // n_kv_heads_per_layer with zeros for non-attention layers, which
        // hold no KV. Counting only nonzero entries avoids a 4-9x
        // per-token-bytes overestimate that clamped max_seq_len far below
        // VRAM-feasible.
        int kv_layer_count = mcfg.n_layers;
        if (!mcfg.n_kv_heads_per_layer.empty()) {
            int populated = 0;
            for (size_t l = 0; l < mcfg.n_kv_heads_per_layer.size(); ++l)
                if (mcfg.n_kv_heads_per_layer[l] > 0 && !mcfg.layer_kv_shared(static_cast<int>(l)))
                    ++populated;  // a Gemma-4 KV-shared layer holds no KV
            if (populated > 0)
                kv_layer_count = populated;
        }
        kv_layer_count += model_->loop_pending_layers(true);  // a loop plan's pass copies, 0 otherwise
        // SWA-aware sizing (kv_cache.swa_sizing): sliding-window layers hold
        // only a fixed trailing window, so count only global layers for the
        // per-token cost. Mirrors the auto-mode prefix-caching yield
        // (use_prefix_caching is final before this resolver runs). The final
        // gate is resolved in init_kv_cache; a decline there clamps
        // conservatively, never OOMs.
        bool swa_excluded = false;
        if (runtime_config_.kv_cache->swa_sizing_wanted(rt_.use_prefix_caching)) {
            int swa_layers = 0;
            for (int l = 0; l < mcfg.n_layers; l++)
                if (layer_swa_window(mcfg, model_->profile(), l) > 0 && !mcfg.layer_kv_shared(l))
                    ++swa_layers;
            if (swa_layers > 0 && swa_layers < kv_layer_count) {
                IMP_LOG_INFO("max_seq_len auto: SWA sizing — %d/%d windowed layers excluded "
                             "from per-token KV cost",
                             swa_layers, kv_layer_count);
                kv_layer_count -= swa_layers;
                swa_excluded = true;
            }
        }
        // kv_data_bytes(), not dtype_size(): the latter is 0 for NVFP4/MXFP4_KV and let
        // max_by_vram fall through to the cap.
        size_t per_tok_elems = static_cast<size_t>(mcfg.n_kv_heads) * head_dim * kv_layer_count *
                               2;  // K+V, per KV head, attention layers only
        // Per-layer geometry (Gemma-4: 25 windowed layers 8 x 256, 5 global 2 x 512) as the pool lays it
        // out (kv_cache.cu); the widest shape on every layer read 491520 B/token for 225280 and an auto
        // context of 17208 on 32 GB.
        if (const size_t per_layer = kv_elems_per_token_per_layer(mcfg, model_->profile(), head_dim,
                                                                  swa_excluded);
            per_layer > 0)
            per_tok_elems = per_layer;
        size_t kv_bytes_per_token = kv_data_bytes(rt_.kv_cache_dtype, per_tok_elems);
        // The budget planner downstream targets kv_fraction (default 1.0) of
        // free VRAM for KV. Cap the auto-detect at 0.75x that so it doesn't
        // undershoot what the planner can afford and stays tracking a tuned
        // vram.kv_fraction.
        float kv_fraction = std::clamp(config_.kv_fraction.value_or(1.0f), 0.05f, 1.0f);
        // Native-NVFP4 models: weights plus the mandatory decode caches
        // (SfAtom slab + nvfp4_moe, reserved right after upload) will
        // consume most of the card; subtract them so the auto context
        // reflects the KV room that actually remains. GGUF models keep the
        // raw-free overshoot: init_kv_cache clamps an auto value to the built pool.
        size_t free_for_kv = free_vram;
        if (mcfg.is_nvfp4_prequant) {
            const size_t expert_bytes = model_host_expert_bytes(*model_);
            const int host_layers = estimated_host_expert_layers(mcfg,
                                                                 runtime_config_.moe->force_host_experts,
                                                                 free_vram, expert_bytes);
            size_t reserved = nvfp4_weight_reserve_bytes(approx_weight_footprint_bytes(mcfg, host_layers,
                                                                                       expert_bytes),
                                                         host_layers,
                                                         model_source_bytes(model_->source_path())) +
                              native_cache_demand().total();
            free_for_kv = (free_vram > reserved) ? (free_vram - reserved) : 0;
            // The expert LRU cache is sized from free VRAM at its own init, which runs
            // before the KV plan, and takes moe.expert_cache_budget_pct of it. KV only
            // ever sees the remainder.
            if (host_layers > 0) {
                const int pct = runtime_config_.moe->expert_cache_budget_pct;
                const int taken = (pct > 0) ? std::clamp(pct, 1, 90) : kExpertCacheAutoPctHostResident;
                free_for_kv = free_for_kv / 100 * (100 - taken);
            }
        }
        int max_by_vram = (kv_bytes_per_token > 0)
                              ? static_cast<int>(free_for_kv * (0.75 * kv_fraction) / kv_bytes_per_token)
                              : 131072;
        // Agentic workloads (tool loops, accumulating history, large file
        // context) routinely exceed 16K in a single long sequence, so a high
        // per-request ceiling is the right default (#1004: coding-agent
        // transcripts run 50-150K tokens). max_by_vram and model_ctx still
        // bound it, so this only raises the ceiling for models that declare
        // (and can hold) more than 64K.
        const int arch_cap = auto_max_seq_len_cap(mcfg.arch);
        const int auto_cap = arch_cap > 0 ? arch_cap : kAutoMaxSeqLenCap;
        rt_.max_seq_len = resolve_auto_max_seq_len(model_ctx, max_by_vram, arch_cap);
        IMP_LOG_INFO(
            "max_seq_len: auto → %d (model=%d, vram_cap=%d, auto_cap=%d, kv=%zu B/tok, attn_layers=%d/%d)",
            rt_.max_seq_len, model_ctx, max_by_vram, auto_cap, kv_bytes_per_token, kv_layer_count,
            mcfg.n_layers);
    }
}

// The SSM/GDN state is batch-shaped and mandatory; the live pass never
// charged it, so serving max_batch_size slots could oversubscribe the
// device (bandwidth reads spilled, not resident). Clamps the batch to what
// the plan fits instead: capacity is planned, not discovered (MEMORY.md I4,
// D14). An auto batch also yields to one max_seq_len sequence (Flint: 32 slots cut 131072 -> 107104,
// 16 hold it). Mutates probe/plan (re-planned at the clamped batch), rt_, the runtime config,
// the scheduler's admission cap, the spare slots and the SWA group.
void Engine::clamp_max_batch_to_plan_(ShadowPlanProbe& probe, PlanResult& plan, int& ssm_reserved_slots,
                                      VRAMBudget& vram_budget) {
    const bool hold_one_sequence = runtime_config_.runtime.max_batch_size <= 0 && !max_seq_len_explicit_;
    if ((plan.ok && !hold_one_sequence) || (probe.ssm_state_bytes == 0 && !hold_one_sequence) ||
        probe.max_batch_size <= 1)
        return;
    const size_t per_slot = probe.ssm_state_bytes /
                            static_cast<size_t>(probe.max_batch_size + std::max(0, ssm_reserved_slots));
    const size_t per_batch_slot = per_slot;
    PlanInput fit_in = shadow_plan_input(probe);
    // An operator KV pin owns the pool question; only the fixed charges decide
    // the batch then.
    if (config_.kv_cache_max_blocks.value_or(0) > 0)
        fit_in.limits.min_kv_tokens = 0;
    const int fit = plan_fitting_batch(fit_in, per_batch_slot,
                                       hold_one_sequence && config_.kv_cache_max_blocks.value_or(0) <= 0);
    if (fit < 1 || fit >= probe.max_batch_size)
        return;
    if (plan.ok)
        IMP_LOG_INFO(
            "max_batch_size: auto %d -> %d so the KV pool holds one max_seq_len=%d sequence "
            "(set runtime.max_batch_size for more slots at a shorter context)",
            probe.max_batch_size, fit, rt_.max_seq_len);
    else
        IMP_LOG_WARN(
            "max_batch_size clamped %d -> %d: the memory plan cannot fit the SSM/GDN state "
            "for %d slots (%.0f MiB, over by %.0f MiB). Set runtime.max_batch_size=%d to "
            "silence this, or free VRAM to raise it.",
            probe.max_batch_size, fit, probe.max_batch_size, probe.ssm_state_bytes / (1024.0 * 1024.0),
            plan.failure.over_by / (1024.0 * 1024.0), fit);
    probe.ssm_state_bytes -= per_batch_slot * static_cast<size_t>(probe.max_batch_size - fit);
    probe.max_batch_size = fit;
    rt_.max_batch_size = fit;
    runtime_config_.runtime.max_batch_size = std::min(runtime_config_.runtime.max_batch_size, fit);
    if (scheduler_)
        scheduler_->clamp_max_batch_size(fit);
    plan = plan_memory(shadow_plan_input(probe));
    IMP_LOG_INFO("%s", shadow_plan_report(probe, plan, vram_budget.kv_max_blocks).c_str());
    ssm_reserved_slots = batch_verify_spare_slots(runtime_config_, model_.get(), rt_.max_batch_size);
    if (vram_budget.swa_max_blocks > 0 && plan.plan.kv.swa_blocks > 0)
        vram_budget.swa_max_blocks = plan.plan.kv.swa_blocks;  // the SWA group follows the clamped batch
}

}  // namespace imp
