// Engine init resolve phase (B-172 step 7): quant/KV/SSM dtype policies and the max sequence length from
// the VRAM budget, as free functions over InitResolveCtx (init/engine_init_plan.h). Pure orchestration of
// RuntimeConfig and Model metadata: no kernel launches, no allocations.

#include "runtime/init/engine_init_plan.h"

#include "compute/attention_paged.h"
#include "compute/mla_latent_shape.h"
#include "core/config/attention.h"
#include "core/config/gdn.h"
#include "core/config/gemm.h"
#include "core/config/kv_cache.h"
#include "core/config/lm_head_mode.h"
#include "core/config/moe.h"
#include "core/config/speculative.h"
#include "core/kv_dtype.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "core/tensor.h"
#include "memory/kv_cache.h"
#include "memory/vram_query.h"
#include "model/host_expert_fit.h"
#include "model/model.h"
#include "model/model_arch.h"
#include "runtime/auto_context_plan.h"
#include "runtime/config.h"
#include "runtime/drafter_fit.h"
#include "runtime/model_source_bytes.h"
#include "runtime/offload_spec_defaults.h"
#include "runtime/resolver_estimates.h"
#include "runtime/rope_override.h"
#include "runtime/vram_budget.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>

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
        const int resident_layers = std::max(0, mcfg.n_layers -
                                                    std::max(0, std::min(host_expert_layers, mcfg.n_layers)));
        bytes += expert_bytes > 0 ? expert_bytes / static_cast<size_t>(mcfg.n_layers) * resident_layers
                                  : static_cast<size_t>(mcfg.n_experts) * mcfg.expert_d_ff * mcfg.d_model *
                                        resident_layers * 2;
    }
    return bytes;
}

// How many MoE layers the loader will leave on the host. It uploads experts only while
// they fit (weight_upload_experts.cpp decide_expert_layer_placement_), so a model whose full
// footprint exceeds the card ends up serving every MoE layer from the expert cache.
// Without this the auto resolvers plan as if the experts were free and hand the KV pool
// VRAM the expert cache needs: on Qwen3.8-Flash-Next that produced max_seq_len 131072
// and a start that refused with "the slot path needs at least 30 slots per layer and has 0".
int estimated_host_expert_layers(const ModelConfig& mcfg, int forced, size_t free_vram, size_t expert_bytes) {
    if (forced > 0 || mcfg.n_experts <= 0)
        return std::max(0, std::min(forced, mcfg.n_layers));
    size_t need = approx_weight_footprint_bytes(mcfg, 0, expert_bytes);
    // NVFP4: the placement also charges the experts' SfAtom scales (1/9 of the FP4 data plus scales), 10 % of
    // free VRAM and its reserve (workspace, snapshots, one sequence of KV: 1.5 GiB at the least). Kimi-Linear
    // on 32 GB was planned on the card, placed on the host and got batch 1.
    if (mcfg.is_nvfp4_prequant)
        need += (expert_bytes / 9) + (free_vram / 10) + (size_t{3} << 29);
    return need > free_vram ? mcfg.n_layers : 0;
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

// Runtime RoPE-scaling override (imp.conf [rope]): injects YaRN/linear
// scaling into a model, mirroring HF-loader semantics (hf_config_loader.cpp):
// rope_freq_scale stores the FACTOR, the kernel applies 1/factor and
// self-computes mscale 1 + 0.1*ln(factor) (rope_yarn.cuh). Must run before
// resolve_max_seq_len (extended window feeds KV sizing) and before
// executor setup (yarn_corr_dims_ + the MTP draft head need final fields).
bool apply_rope_override(ModelConfig& mcfg, const RuntimeConfig::Rope& rope) {
    if (rope.scaling.empty())
        return false;
    if (rope.scaling != "yarn" && rope.scaling != "linear") {
        IMP_LOG_WARN("[rope] scaling=\"%s\" unknown (yarn|linear) — override ignored", rope.scaling.c_str());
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
        IMP_LOG_ERROR(
            "[rope] model uses per-dimension RoPE tables (LongRoPE/llama3) — "
            "override refused");
        return false;
    }
    if (mcfg.is_mla()) {
        IMP_LOG_ERROR(
            "[rope] MLA models entangle YaRN mscale with the softmax scale — "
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
    int orig_ctx = rope.orig_ctx > 0          ? rope.orig_ctx
                   : mcfg.rope_n_ctx_orig > 0 ? mcfg.rope_n_ctx_orig
                                              : mcfg.max_seq_len;
    if (orig_ctx <= 0) {
        IMP_LOG_WARN(
            "[rope] cannot resolve original context (orig_ctx=0, model ctx=%d) — "
            "override ignored",
            mcfg.max_seq_len);
        return false;
    }

    if (mcfg.rope_freq_scale != 1.0f || mcfg.yarn_ext_factor > 0.0f) {
        IMP_LOG_WARN(
            "[rope] model already declares scaling (freq_scale=%.3f, yarn_ext=%.2f) — "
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
        IMP_LOG_INFO(
            "[rope] note: sliding-window layers keep freq_scale=1.0 by design — the "
            "override affects global-attention layers only");
    }
    IMP_LOG_INFO(
        "[rope] override applied: %s factor=%.2f orig_ctx=%d → model ctx %d "
        "(attn_factor=%.2f, beta=%.1f/%.1f)",
        rope.scaling.c_str(), rope.factor, orig_ctx, mcfg.max_seq_len, rope.attn_factor, rope.beta_fast,
        rope.beta_slow);
    return true;
}

namespace {

// Resolve the config-file KV dtype string into the engine enum. CLI flags
// (--kv-fp8 / --kv-int4 / ...) set rt.kv_cache_dtype directly and win;
// this only resolves when the CLI left it at the F16 default. "auto" honors
// kv_cache_quant_algo=FP8 only for archs verified safe
// (kv_fp8_hint_default_safe); explicit fp16 opts out, explicit
// fp8/int8/int4/nvfp4/mxfp4 force that dtype.
void resolve_kv_dtype_from_config(const InitResolveCtx& c) {
    const auto& mcfg = c.model.config();
    if (c.rt.kv_cache_dtype == QType::F16) {
        const std::string& kv_str = c.rc.kv_cache->dtype;
        if (kv_str == "fp8") {
            c.rt.kv_cache_dtype = QType::FP8_E4M3;
        } else if (kv_str == "int8") {
            c.rt.kv_cache_dtype = QType::INT8;
        } else if (kv_str == "int4") {
            c.rt.kv_cache_dtype = QType::INT4;
        } else if (kv_str == "nvfp4") {
            c.rt.kv_cache_dtype = QType::NVFP4;
        } else if (kv_str == "mxfp4") {
            c.rt.kv_cache_dtype = QType::MXFP4_KV;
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
            c.rt.kv_cache_dtype = QType::NVFP4;
            IMP_LOG_INFO(
                "KV cache dtype: NVFP4 (auto: %s measured at <= +0.35%% PPL for 2.7-3.2x the "
                "context; set kv_cache.dtype=fp16 to opt out)",
                model_arch_name(mcfg.arch));
        } else if (kv_str == "auto" && mcfg.kv_cache_quant_hint == "FP8" &&
                   kv_fp8_hint_default_safe(mcfg.arch)) {
            c.rt.kv_cache_dtype = QType::FP8_E4M3;
            IMP_LOG_INFO(
                "KV cache dtype: FP8_E4M3 (auto — honoring model author's "
                "kv_cache_quant_algo=FP8; %s verified safe for long-context FP8 KV; "
                "set kv_cache.dtype=fp16 to opt out)",
                model_arch_name(mcfg.arch));
        } else if (kv_str == "auto" && kv_fp8_no_hint_default_safe(mcfg.arch)) {
            // No checkpoint hint (GGUF exports never carry one): upgrade on
            // the stricter arch-measured no-hint gate, since long-context
            // GGUF decode was leaving up to 39% on the table under the hint-only policy.
            c.rt.kv_cache_dtype = QType::FP8_E4M3;
            IMP_LOG_INFO(
                "KV cache dtype: FP8_E4M3 (auto — %s measured PPL-neutral for "
                "long-context FP8 KV without a checkpoint hint; "
                "set kv_cache.dtype=fp16 to opt out)",
                model_arch_name(mcfg.arch));
        }
    }
}

// An explicit pin that costs context on this family gets one line saying
// so: a pin can invert silently when the "auto" default changes (e.g.
// from FP16 to NVFP4) without the pin itself being touched. Evaluated
// before the head_dim/sink fallbacks, so this reports the user's
// choice, not a fallback's. Returns whether the dtype is pinned.
bool warn_kv_dtype_pin(const InitResolveCtx& c, QType kv_cli_pin) {
    const auto& mcfg = c.model.config();
    const bool kv_dtype_pinned = kv_dtype_is_explicit_pin(kv_cli_pin, c.rc.kv_cache->dtype);
    if (kv_dtype_pinned) {
        const int factor = kv_pin_context_cost_factor(mcfg.arch, c.rt.kv_cache_dtype);
        if (factor > 1) {
            IMP_LOG_WARN(
                "KV cache dtype pinned to %s on %s: %dx the bytes per token of this "
                "family's auto default (NVFP4), so roughly %dx less context fits. "
                "Drop the pin (kv_cache.dtype=auto) to get it back.",
                qtype_name(c.rt.kv_cache_dtype), model_arch_name(mcfg.arch), factor, factor);
        }
    }
    return kv_dtype_pinned;
}

// The dtype's decode kernels: FP16 where they cannot serve the model (sinks, head_dim), a warning where
// an explicit FP8 pin runs the scalar path.
void kv_dtype_kernel_fallbacks(const InitResolveCtx& c, bool kv_dtype_pinned) {
    const auto& mcfg = c.model.config();
    // Learned attention sinks are applied by the FP16 paged decode kernels
    // and nothing else, so a quantized KV cache on a sink model silently
    // drops the sink term (decided here, before dtype is fixed downstream;
    // executor_attention_decode.cu only warns at decode time). Two distinct
    // questions: (1) does the dtype's kernel apply the sink term at all
    // (paged_attention_applies_sinks(), a capability check) vs (2) is the
    // result usable on a sink model (measured per dtype). INT4 answers yes
    // to (1) (#1345) but no to (2): gpt-oss returns empty completions on
    // INT4 KV, so it keeps the fallback despite passing (1).
    const bool sink_dtype_ok = paged_attention_applies_sinks(c.rt.kv_cache_dtype) &&
                               c.rt.kv_cache_dtype != QType::INT4;
    if (!sink_dtype_ok && c.model.profile().learned_attn_sinks) {
        IMP_LOG_WARN(
            "KV cache dtype: %s requested, but this architecture carries learned attention "
            "sinks and this dtype cannot serve them (#1345) — falling back to FP16 KV "
            "rather than serving a wrong softmax denominator.",
            qtype_name(c.rt.kv_cache_dtype));
        c.rt.kv_cache_dtype = QType::F16;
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
    if (c.rt.kv_cache_dtype != QType::F16) {
        for (int d : dims) {
            if (!paged_attention_serves_head_dim(c.rt.kv_cache_dtype, d)) {
                IMP_LOG_WARN(
                    "KV cache dtype: %s requested, but its paged decode kernels have no template "
                    "for head_dim %d (#1674) — falling back to FP16 KV rather than leaving the "
                    "attention output unwritten.",
                    qtype_name(c.rt.kv_cache_dtype), d);
                c.rt.kv_cache_dtype = QType::F16;
                break;
            }
        }
    }

    // FP8 KV at a head_dim without the fast four-token/GQA-lane kernels (96,
    // attention_paged.h) falls back to the scalar decode kernel, silently
    // losing the FP8 decode speedup. Warned only for an explicit pin:
    // auto-resolved FP8 is already gated to head_dim-128 families, so warning
    // there would report a decision the engine made itself.
    if (c.rt.kv_cache_dtype == QType::FP8_E4M3 && kv_dtype_pinned) {
        for (int d : dims) {
            if (paged_fp8_decode_has_fast_kernel(d))
                continue;
            IMP_LOG_WARN(
                "FP8 KV at head_dim %d: the fast decode kernels cover head_dim 64/128/256/512, "
                "the scalar path serves this model.",
                d);
        }
    }
}

// The resolved dtype's line; FP4 KV drops the FP8 prefill cache (stacked low-precision drift).
void log_kv_dtype(const InitResolveCtx& c) {
    if (c.rt.kv_cache_dtype == QType::F16) {
        IMP_LOG_INFO("KV cache dtype: FP16 (default — pass --kv-fp8 for FP8 E4M3 memory savings)");
    } else if (c.rt.kv_cache_dtype == QType::NVFP4) {
        IMP_LOG_INFO("KV cache dtype: NVFP4 (FP4 E2M1 + UE4M3 per-16-elem scales, ~3.6× compression)");
        if (c.rt.use_fp8_prefill) {
            IMP_LOG_INFO("NVFP4 KV: disabling FP8 prefill cache (avoid stacked low-precision drift)");
            c.rt.use_fp8_prefill = false;
        }
    } else if (c.rt.kv_cache_dtype == QType::MXFP4_KV) {
        IMP_LOG_INFO("KV cache dtype: MXFP4_KV (FP4 E2M1 + UE8M0 per-16-elem scales, ~3.6× compression)");
        if (c.rt.use_fp8_prefill) {
            IMP_LOG_INFO("MXFP4_KV: disabling FP8 prefill cache (avoid stacked low-precision drift)");
            c.rt.use_fp8_prefill = false;
        }
    }
}

// The deterministic forcing below (#680) works around NaNs in the
// cuBLAS-attention + FP8 round-trip; unneeded once FA2 serves all
// attention (hd=128, and hd=256 since #930), since cuBLAS attention never
// touches the FP8 KV there. Non-FA2 configs (learned sinks/hd=64,
// heterogeneous per-layer shapes like gemma-4) still need it.
void kv_fp8_deterministic_gemm(const InitResolveCtx& c) {
    const auto& mcfg = c.model.config();
    const bool fa2_hd_ok = mcfg.head_dim == 128 || mcfg.head_dim == 256;
    const bool fa2_serves_attention = fa2_hd_ok && c.rc.attention->fmha_fa2 == "on";
    if (c.rt.kv_cache_dtype == QType::FP8_E4M3 && fa2_serves_attention && !c.rc.runtime.deterministic_gemm) {
        IMP_LOG_INFO(
            "FP8 KV cache: FA2 serves all attention (hd=128/256) — skipping the legacy "
            "deterministic-cuBLAS forcing (non-FA2 configs — learned sinks, heterogeneous "
            "per-layer shapes — keep it; set runtime.deterministic_gemm=true to force)");
    }
    if (c.rt.kv_cache_dtype == QType::FP8_E4M3 && !fa2_serves_attention && !c.rc.runtime.deterministic_gemm) {
        // Mutates the per-Engine RuntimeConfig in place; also updates the
        // process_diag cache since free-function readers (gemm.cu's
        // algo-selection skip-benchmark branch) read from there, not from
        // RuntimeConfig.
        c.rc.runtime.deterministic_gemm = true;
        process_diag_set_deterministic_gemm(true);
        // NOLINTNEXTLINE(concurrency-mt-unsafe): cuBLAS reads this knob from the env only
        setenv("CUBLAS_WORKSPACE_CONFIG", kCublasDeterministicWorkspace, 0);
        IMP_LOG_INFO(
            "FP8 KV cache: forcing runtime.deterministic_gemm=true "
            "(non-deterministic cuBLAS + FP8 round-trip → NaN).");
    }
}

// attention.mla_absorb: the KV pool of an MLA model keeps the latent instead of per-head K/V (Kimi-Linear 8
// instead of 168 KiB per token). Final before the auto batch and context, which price the pool row.
void resolve_mla_latent_kv(const InitResolveCtx& c) {
    ModelConfig& mcfg = c.model.config_;
    mcfg.mla_latent_kv = false;
    if (!mcfg.is_mla() || !c.rc.attention->mla_absorb)
        return;
    const char* refuse = nullptr;
    if (c.rt.kv_cache_dtype != QType::F16)
        refuse = "KV dtype (needs f16)";
    else if (!mla_latent_supported({.n_heads = mcfg.n_heads,
                                    .rope_dim = mcfg.qk_rope_head_dim,
                                    .nope_dim = mcfg.qk_nope_head_dim,
                                    .v_dim = mcfg.v_head_dim,
                                    .kv_lora = mcfg.kv_lora_rank}) ||
             mcfg.head_dim != mcfg.qk_rope_head_dim + mcfg.qk_nope_head_dim)
        refuse = "head geometry";
    for (int i = 0; i < mcfg.n_layers && refuse == nullptr; ++i) {
        // NVFP4 (INT8 on the wire until Phase 0 promotes it) and bf16 are FP16 once loaded.
        const Tensor& w = c.model.layer(i).kv_b_proj;
        const bool nvfp4 = w.qtype == QType::NVFP4 || (mcfg.is_nvfp4_prequant && w.qtype == QType::INT8);
        if (w.data != nullptr && w.qtype != QType::F16 && w.qtype != QType::BF16 && !nvfp4)
            refuse = "kv_b_proj is not fp16, bf16 or nvfp4";
    }
    if (refuse != nullptr) {
        IMP_LOG_INFO("attention.mla_absorb: off, %s; the KV pool keeps per-head K/V", refuse);
        return;
    }
    mcfg.mla_latent_kv = true;
    IMP_LOG_INFO("attention.mla_absorb: KV pool row %d values per token and layer (per-head K/V: %d)",
                 mcfg.kv_lora_rank + mcfg.qk_rope_head_dim, 2 * mcfg.n_heads * mcfg.head_dim);
}

// KV cache dtype policy + FP8 KV NaN-bug deterministic-cuBLAS workaround +
// max_batch_size auto-sizing. Default FP16 (safe); FP8/NVFP4/MXFP4-KV are
// opt-in.
void resolve_kv_dtype_policy(const InitResolveCtx& c, Scheduler* scheduler) {
    const QType kv_cli_pin = c.rt.kv_cache_dtype;
    resolve_kv_dtype_from_config(c);
    kv_dtype_kernel_fallbacks(c, warn_kv_dtype_pin(c, kv_cli_pin));
    log_kv_dtype(c);
    kv_fp8_deterministic_gemm(c);
    resolve_mla_latent_kv(c);
    resolve_max_batch_size(c, scheduler);
}

// `runtime.prefill_graph` is default-on. Capture in engine_prefill.cpp needs an append without a
// per-chunk host absmax sync: F16, and FP8 once its per-layer scales are calibrated. On the other
// quantized KV dtypes the flag could never fire (AUDIT_ARCH_2026 C-10): resolved off here, once,
// after the KV dtype is final.
void resolve_prefill_graph(const InitResolveCtx& c) {
    // FP8 KV captures once its per-layer scales are calibrated (engine_prefill.cpp gates on that).
    if (!c.rc.runtime.prefill_graph || c.rt.kv_cache_dtype == QType::F16 ||
        c.rt.kv_cache_dtype == QType::FP8_E4M3)
        return;
    c.rc.runtime.prefill_graph = false;
    IMP_LOG_INFO(
        "prefill graph: off, the %s KV append syncs its scale to the host per chunk and cannot "
        "be captured (F16 KV captures; runtime.prefill_graph resolved to false)",
        qtype_name(c.rt.kv_cache_dtype));
}

// Auto-detect SSM state dtype for hybrid models. Nemotron-H/Mamba: FP16
// (~50% VRAM savings). GDN models (Qwen3.5/3.6) MUST keep FP32: the
// delta-rule scan kernel writes FP32 into h_state and assumes 4
// bytes/element; FP16 would halve the allocation and overflow into the
// next layer's state region.
void resolve_ssm_dtype(const InitResolveCtx& c) {
    const auto& mcfg = c.model.config();
    const bool has_gdn_for_dtype = (mcfg.ssm_state_size > 0) && c.model.profile().is_gdn;
    if (c.rt.ssm_state_dtype == QType::F32 && mcfg.ssm_state_size > 0 && !has_gdn_for_dtype) {
        c.rt.ssm_state_dtype = QType::F16;
        IMP_LOG_INFO("SSM state dtype: auto → FP16 (hybrid SSM model, state_size=%d)", mcfg.ssm_state_size);
    }
    // runtime.deterministic: FP32 state + token-sequential fused scan, so output does not
    // depend on the prefill chunk partition. BF16 state rounds at every chunk end; the
    // chunkpar/chunkwise scans block 64 rows from the chunk start (#2556).
    if (has_gdn_for_dtype && process_diag_deterministic() &&
        (c.rc.gdn->state_bf16 || c.rc.gdn->chunkpar_scan || c.rc.gdn->chunkwise_scan)) {
        c.rc.gdn->state_bf16 = false;
        c.rc.gdn->chunkpar_scan = false;
        c.rc.gdn->chunkwise_scan = false;
        IMP_LOG_INFO(
            "runtime.deterministic: GDN state FP32, fused scan (state_bf16, chunkpar_scan, "
            "chunkwise_scan off)");
    }
    // The Mamba2 SSD scan blocks 64 rows from the chunk start, same partition dependence.
    if (process_diag_deterministic())
        c.rc.gdn->ssd_scan = false;
    // gdn.state_bf16: BF16 recurrent state for GDN (halves the state traffic
    // that dominates batched decode; FP32 arithmetic in registers). Only the
    // fused scan supports it, and only at HD=SS=128: the executor drops the
    // chunkwise route when the pool is BF16, and ref_kernel has no BF16
    // kernel, so that combo keeps FP32 rather than serving a scan that corrupts.
    if (has_gdn_for_dtype && c.rc.gdn->state_bf16) {
        const int hd = (mcfg.ssm_dt_rank > 0) ? mcfg.ssm_inner_size / mcfg.ssm_dt_rank : 0;
        if (c.rc.gdn->ref_kernel) {
            IMP_LOG_WARN("gdn.state_bf16 ignored: gdn.ref_kernel has no BF16-state kernel");
        } else if (hd != 128 || mcfg.ssm_state_size != 128) {
            IMP_LOG_WARN("gdn.state_bf16 ignored: no BF16 kernel for HD=%d SS=%d", hd, mcfg.ssm_state_size);
        } else {
            c.rt.ssm_state_dtype = QType::BF16;
            IMP_LOG_INFO("SSM state dtype: BF16 (gdn.state_bf16; fused scan route, chunkwise off)");
        }
    }
}

// Auto-detect FP8 prefill. Under [attention] fp8_prefill = "never", keep disabled. The "never" escape
// hatch is for models (e.g. DeepSeek-R1-Distill-Qwen-14B Q6_K) that
// produce garbage decode with FP8 weight cache active: accumulated
// dequant error through deep narrow-GQA stacks.
void resolve_fp8_prefill(const InitResolveCtx& c) {
    const bool no_fp8_prefill = c.rc.attention->fp8_prefill == "never" ||
                                c.rc.attention->fp8_prefill == "off";
    const bool is_nvfp4_native = c.model.config().is_nvfp4_prequant;
    if (is_nvfp4_native && !c.rt.use_fp8_prefill) {
        IMP_LOG_INFO("FP8 prefill: disabled for native NVFP4 (NVFP4 tile GEMM used instead)");
    } else if (!c.rt.use_fp8_prefill && !no_fp8_prefill) {
        int sm_major = 0;
        int sm_minor = 0;
        const bool sm_ok = cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, 0) ==
                               cudaSuccess &&
                           cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, 0) ==
                               cudaSuccess;
        int sm = (sm_major * 10) + sm_minor;
        if (!sm_ok) {
            IMP_LOG_WARN("FP8 prefill: auto → DISABLED (compute capability query failed)");
        } else if (sm >= 120 && c.rc.attention->fp8_prefill != "always") {
            IMP_LOG_INFO(
                "FP8 prefill: auto → DISABLED on sm_%d (cuBLAS 13.4 FP8 returns "
                "NOT_SUPPORTED at non-aligned M on consumer Blackwell; "
                "use --set attention.fp8_prefill=always to force)",
                sm);
        } else {
            c.rt.use_fp8_prefill = true;
            IMP_LOG_INFO("FP8 prefill: auto → enabled");
        }
    } else if (no_fp8_prefill) {
        IMP_LOG_INFO("FP8 prefill: disabled (attention.fp8_prefill=never)");
    }
}

// NVFP4 decode mode auto (use_nvfp4_decode < 0) from the layer-0 Q weight class and the model profile.
void auto_nvfp4_decode_mode(const InitResolveCtx& c) {
    if (c.rt.use_nvfp4_decode < 0) {
        const auto wq_qtype = c.model.layer(0).wq.qtype;
        const bool is_iquant = (wq_qtype == QType::IQ3_S || wq_qtype == QType::IQ4_NL ||
                                wq_qtype == QType::IQ4_XS);
        const bool nvfp4_beneficial_qtype = nvfp4_beneficial(wq_qtype, c.rt.nvfp4_decode_all);
        const bool is_moe = c.model.profile().is_moe;
        const bool is_gdn = c.model.profile().is_gdn;

        const bool sub8bit_qtype = (wq_qtype == QType::Q4_K || wq_qtype == QType::Q3_K ||
                                    wq_qtype == QType::Q2_K || is_iquant);
        if (nvfp4_beneficial_qtype && !is_moe && !is_gdn && !sub8bit_qtype) {
            // Dense Q*_K (6-8 bit GGUF) on sm_120: mode 1 (high-precision
            // prefill cache, FP8 1B/elem or FP16 2B/elem, PLUS an NVFP4
            // decode cache, 0.5B/elem). Prefill-on-NVFP4 corrupts the prompt
            // and degenerates output for 8-bit GGUF (mode 2 is reserved for
            // sub-8-bit weights below). docs/GOAL.md ranks decode #1 for the
            // north-star, so dense Q*_K defaults to decode-first mode 1.
            c.rt.use_nvfp4_decode = 1;
            IMP_LOG_INFO("NVFP4 decode: auto → mode 1 (dense Q*_K — decode-first)");
        } else if (nvfp4_beneficial_qtype && !is_moe && !is_gdn && sub8bit_qtype) {
            // Sub-8-bit with nvfp4_decode_all: mode 2 (NVFP4 only). Mode 1
            // wastes budget on FP16 cache that starves the NVFP4 decode cache.
            c.rt.use_nvfp4_decode = 2;
            IMP_LOG_INFO("NVFP4 decode: auto → mode 2 (sub-8-bit Q*_K + decode_all)");
        } else if (is_gdn) {
            // GDN models with large d_model: enable NVFP4 for attention + FFN weights,
            // but SSM/GDN projections (ssm_in/ssm_out) will be excluded in
            // pre_dequant_weights to preserve recurrent state precision.
            c.rt.use_nvfp4_decode = 2;
            IMP_LOG_INFO(
                "NVFP4 decode: auto → mode 2 (GDN model — "
                "ssm_in/ssm_out excluded for precision)");
        } else {
            const char* why = is_moe ? "MoE" : "non-Q*_K-6-8bit";
            c.rt.use_nvfp4_decode = 2;
            IMP_LOG_INFO("NVFP4 decode: auto → mode 2 (%s)", why);
        }
    }
}

// FP8 prefill gates over the weight class, dual-path quant and GDN state precision.
void fp8_prefill_quant_gates(const InitResolveCtx& c) {
    // FP8 prefill auto-disable for sub-8-bit models: Q4_K->FP8 loses ~1 bit
    // per weight element, compounding into degenerate output over many
    // attention layers. The dequant fallback (#431) handles these models by
    // dequanting Q4_K->FP16 on each forward.
    if (c.rt.use_fp8_prefill) {
        auto qtype = c.model.layer(0).wq.qtype;
        bool sub_8bit = (qtype == QType::Q4_0 || qtype == QType::Q4_K || qtype == QType::Q5_0 ||
                         qtype == QType::Q5_K || qtype == QType::Q3_K || qtype == QType::Q2_K ||
                         qtype == QType::Q4_1 || qtype == QType::Q5_1);
        if (sub_8bit) {
            c.rt.use_fp8_prefill = false;
            IMP_LOG_INFO("FP8 prefill cache: auto-disabled (sub-8-bit weights → dequant fallback)");
        }
    }

    // Dual-path quant validation: requires NVFP4 decode + FP8 prefill.
    // If either is missing, auto-enable or warn.
    if (c.rt.dual_path_quant) {
        if (c.rt.use_nvfp4_decode <= 0) {
            IMP_LOG_WARN("Dual-path quant requires NVFP4 decode — enabling mode 2 (NVFP4 only)");
            c.rt.use_nvfp4_decode = 2;
        }
        if (!c.rt.use_fp8_prefill) {
            IMP_LOG_INFO("Dual-path quant: auto-enabling FP8 prefill for attention weight quality");
            c.rt.use_fp8_prefill = true;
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
    if (c.rt.use_fp8_prefill && !c.rt.dual_path_quant && c.model.profile().is_gdn) {
        IMP_LOG_INFO("GDN model: disabling FP8 prefill (recurrent state needs FP16 precision)");
        c.rt.use_fp8_prefill = false;
    }
}

// DENSE Gemma (3 and 4) from GGUF: no longer capped to mode 1 (#514/#516
// fixed by #539). Dense Gemma follows the same sub-8-bit mode-2 auto-pick
// as every other arch, gated behind gemm.nvfp4_decode_all for Q4_K-class
// sources.
void outlier_logits_carveouts(const InitResolveCtx& c) {
    if (c.model.profile().outlier_sensitive_logits) {
        // CUDA graphs enabled for Gemma-4 decode: the MoE decode fast path is
        // fully device-side (dp4a GEMV, no D2H memcpy). Only the legacy
        // host-args MoE prefill path needs D2H sync; engine_prefill.cpp runs
        // that eager (moe_prefill_uncapturable, #874) while runtime.prefill_graph
        // captures the rest.
        // FP8 prefill: no longer carved out for Gemma-4. Net effect vs FP16
        // is prefill-neutral with a long-context advantage, and FP8 halves
        // the activation cache (helps VRAM at long context). Opt out via
        // [attention] fp8_prefill = "never" for max prefill at medium pp.
        if (c.rt.use_nvfp4_decode) {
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
                         c.rt.use_nvfp4_decode, (int)c.model.config().is_nvfp4_prequant);
        }
        if (c.rt.dual_path_quant) {
            IMP_LOG_INFO("Gemma 4: disabling dual_path_quant");
            c.rt.dual_path_quant = false;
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
        if (!c.rc.runtime.deterministic_gemm) {
            // Mutates the per-Engine RuntimeConfig in place; also updates the
            // process_diag cache so the free-function gemm.cu reader observes
            // the promotion (see FP8-KV block above).
            c.rc.runtime.deterministic_gemm = true;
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
        if (!c.model.config().overrides.gemma4.force_mmvq) {
            c.model.config_.overrides.gemma4.force_mmvq = true;
            IMP_LOG_INFO(
                "Gemma 4: MMVQ for weight GEMMs outside the NVFP4 decode overlay (llama.cpp parity)");
        }
    }
}

// Resolve NVFP4 decode mode (additive/only/none) + dual-path quant
// validation + Gemma-4 model-specific carve-outs (force FP16 paths until
// proper kernels land, except CUDA Graphs which Gemma-4 keeps since the
// MoE decode fast path is fully captured). Central place where the
// quant-stack profile is fixed.
void resolve_quant_flags(const InitResolveCtx& c) {
    const auto& mcfg = c.model.config();
    // --- Resolve auto-detection flags ---

    // gemm.cublas_fp16_acc=auto -> per-arch default. GeForce sm_120 quarters
    // FP32-accumulate FP16 tensor-core rate; 16F accumulate restores full
    // rate with PPL flat on Qwen3-8B. Denied for Gemma-3/4 (PPL cost) and
    // gpt-oss (FP16 residual-overflow sensitivity, same hazard class as f16
    // accumulators). "on"/"off" bypass this and apply at install time.
    if (c.rc.gemm->cublas_fp16_acc == "auto") {
        const auto& prof = c.model.profile();
        const bool deny = prof.deny_cublas_fp16_acc;
        process_diag_set_cublas_fp16_acc(!deny);
        IMP_LOG_INFO("cuBLAS FP16-accumulate prefill: auto → %s (arch=%s)", deny ? "OFF" : "ON",
                     model_arch_name(mcfg.arch));
    }

    // NVFP4 decode mode
    c.rt.nvfp4_decode_all = c.rc.gemm->nvfp4_decode_all;
    c.rt.q8_drop_source = true;  // Phase 4c frees dense Q8_0 sources behind their IMMA planes
    c.rt.q4k_in_place = true;    // dense Q4_K prefills on IMMA from the GGUF blocks, no FP16 copy
    const LmHeadMode head_mode = lm_head_mode(c.rc.gemm->nvfp4_lm_head);
    const bool head_fp8_rows = c.model.output_proj_row_scales().data != nullptr;  // #2479
    c.rt.fp8_lm_head = lm_head_builds_fp8(head_mode, c.model.output_proj().qtype, head_fp8_rows);
    c.rt.lm_head_source_only = lm_head_serves_source(head_mode, c.model.output_proj().qtype, head_fp8_rows);

    auto_nvfp4_decode_mode(c);
    fp8_prefill_quant_gates(c);
    outlier_logits_carveouts(c);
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
void resolve_kv_block_size(const InitResolveCtx& c) {
    const auto& mcfg = c.model.config();
    if (c.rt.kv_block_size > 0) {
        // Explicit kv_cache.block_size (or EngineConfig from the C++ API).
        // Refused here, at load, rather than at dispatch: the FP8 tile kernel
        // silently falls back on a block it cannot tile, and a value the
        // kernels never see would otherwise measure the fallback.
        if (const char* why = kv_block_size_error(c.rt.kv_block_size))
            throw std::runtime_error("kv_cache.block_size=" + std::to_string(c.rt.kv_block_size) + " " + why);
        IMP_LOG_INFO("KV block size: %d (kv_cache.block_size, n_kv_heads=%d)", c.rt.kv_block_size,
                     mcfg.n_kv_heads);
        return;
    }
    // 16 for every model: the old n_kv_heads<=4 -> 32 rule never won and
    // lost tg128 on the class it targeted (docs/audit/PERF_LOG.md,
    // tools/analysis/kv_block_size_ab.sh). kv_cache.block_size overrides.
    c.rt.kv_block_size = kKVBlockSize;
    IMP_LOG_INFO("KV block size: auto -> %d (n_kv_heads=%d)", kKVBlockSize, mcfg.n_kv_heads);
}

// attention.sparse_topk_tokens / sparse_prefill_topk_tokens = -1 (auto): the per-arch budget,
// or 0 when the family is ungated or the metadata pool would be refused (no WARN for auto).
void resolve_sparse_attention(const InitResolveCtx& c) {
    // First reader of speculative.token_recycling (the sparse refusal below): offload default first.
    apply_offload_recycling_default(c.rc, c.config.gpu_layers);
    const auto& mcfg = c.model.config();
    auto& acfg = *c.rc.attention;
    const char* refuse = sparse_minmax_refusal(c.rt.kv_cache_dtype, mcfg.mla_latent_kv,
                                               c.rc.speculative->token_recycling);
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

void resolve_swa_snapshot_mb(const InitResolveCtx& c) {
    if (const int mb = cfg::swa_snapshot_auto_mb(c.rc.was_set("kv_cache.swa_snapshot_mb"),
                                                 c.rt.use_prefix_caching,
                                                 c.model.profile().swa_snapshot_default_mb,
                                                 !c.model.profile().is_moe &&
                                                     !c.rc.speculative->dspark_model.empty());
        mb > 0) {
        c.rc.kv_cache->swa_snapshot_mb = mb;
        IMP_LOG_INFO("kv_cache.swa_snapshot_mb: unset -> %d (arch=%s: SWA sizing with prefix caching)", mb,
                     model_arch_name(c.model.config().arch));
    }
}

void resolve_max_seq_len(const InitResolveCtx& c) {
    const auto& mcfg = c.model.config();
    resolve_swa_snapshot_mb(c);
    if (int v = c.rc.runtime.max_seq_len; v > 0) {
        // config.h: a CLI value wins over the file. --max-seq-len / a C-API
        // value is already in c.rt.max_seq_len; the key fills only an
        // unset one (AUDIT_ARCH_2026 G-5).
        const int preset = c.rt.max_seq_len;
        c.rt.max_seq_len = max_seq_len_operator_value(preset, v);
        if (c.rt.max_seq_len == v)
            IMP_LOG_INFO("max_seq_len: runtime.max_seq_len=%d", v);
        else
            IMP_LOG_INFO("max_seq_len: --max-seq-len / C-API value %d wins over runtime.max_seq_len=%d",
                         preset, v);
    }
    // Whoever set it before the auto resolver runs is the operator: the CLI
    // flag, runtime.max_seq_len, or a C-API embedding. Recorded here because
    // the value itself no longer says where it came from once auto has filled
    // it in, and the KV pool check downstream turns on exactly that.
    c.plan.max_seq_len_explicit = c.rt.max_seq_len > 0 && !c.plan.inkling_ctx_auto;  // Inkling bound: auto
    if (c.rt.max_seq_len <= 0) {
        int model_ctx = mcfg.max_seq_len;  // from GGUF metadata
        // Pre-upload: the capacity is the install snapshot (0 if the query failed: sized as none).
        const size_t free_vram = vram_free_at_install_bytes();
        const int head_dim = mcfg.kv_pool_head_dim();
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
        kv_layer_count += c.model.loop_pending_layers(true);  // a loop plan's pass copies, 0 otherwise
        // SWA-aware sizing (kv_cache.swa_sizing): sliding-window layers hold
        // only a fixed trailing window, so count only global layers for the
        // per-token cost. Mirrors the auto-mode prefix-caching yield
        // (use_prefix_caching is final before this resolver runs). The final
        // gate is resolved in init_kv_cache; a decline there clamps
        // conservatively, never OOMs.
        bool swa_excluded = false;
        if (c.rc.kv_cache->swa_sizing_wanted(c.rt.use_prefix_caching)) {
            int swa_layers = 0;
            for (int l = 0; l < mcfg.n_layers; l++)
                if (layer_swa_window(mcfg, c.model.profile(), l) > 0 && !mcfg.layer_kv_shared(l))
                    ++swa_layers;
            if (swa_layers > 0 && swa_layers < kv_layer_count) {
                IMP_LOG_INFO(
                    "max_seq_len auto: SWA sizing — %d/%d windowed layers excluded "
                    "from per-token KV cost",
                    swa_layers, kv_layer_count);
                kv_layer_count -= swa_layers;
                swa_excluded = true;
            }
        }
        // kv_data_bytes(), not dtype_size(): the latter is 0 for NVFP4/MXFP4_KV and let
        // max_by_vram fall through to the cap.
        size_t per_tok_elems = static_cast<size_t>(mcfg.kv_pool_heads()) * head_dim * kv_layer_count *
                               2;  // K+V, per KV head, attention layers only
        // Per-layer geometry (Gemma-4: 25 windowed layers 8 x 256, 5 global 2 x 512) as the pool lays it
        // out (kv_cache.cu); the widest shape on every layer read 491520 B/token for 225280 and an auto
        // context of 17208 on 32 GB.
        if (const size_t per_layer = kv_elems_per_token_per_layer(mcfg, c.model.profile(), head_dim,
                                                                  swa_excluded);
            per_layer > 0)
            per_tok_elems = per_layer;
        // Scales too: the pool spends them per block (NVFP4 5120 + 640 B/token on Qwen4-35B-A3B).
        size_t kv_bytes_per_token = kv_data_bytes(c.rt.kv_cache_dtype, per_tok_elems) +
                                    kv_scale_bytes(c.rt.kv_cache_dtype, per_tok_elems, head_dim);
        kv_bytes_per_token += mcfg.mla_expand_bytes_per_token();
        // The budget planner downstream targets kv_fraction (default 1.0) of
        // free VRAM for KV. Cap the auto-detect at 0.75x that so it doesn't
        // undershoot what the planner can afford and stays tracking a tuned
        // vram.kv_fraction.
        float kv_fraction = std::clamp(c.config.kv_fraction.value_or(1.0f), 0.05f, 1.0f);
        size_t expert_full = 0;  // device expert cache with every host expert a slot
        // Native-NVFP4 models: weights plus the mandatory decode caches
        // (SfAtom slab + nvfp4_moe, reserved right after upload) will
        // consume most of the card; subtract them so the auto context
        // reflects the KV room that actually remains. GGUF models keep the
        // raw-free overshoot: init_kv_cache clamps an auto value to the built pool.
        size_t free_for_kv = free_vram;
        if (mcfg.is_nvfp4_prequant) {
            const size_t expert_bytes = model_host_expert_bytes(c.model);
            const int host_layers = estimated_host_expert_layers(mcfg, c.rc.moe->force_host_experts,
                                                                 free_vram, expert_bytes);
            size_t reserved = nvfp4_weight_reserve_bytes(approx_weight_footprint_bytes(mcfg, host_layers,
                                                                                       expert_bytes),
                                                         host_layers,
                                                         model_source_bytes(c.model.source_path())) +
                              native_cache_demand(c).total();
            free_for_kv = (free_vram > reserved) ? (free_vram - reserved) : 0;
            // The expert LRU cache is sized before the KV plan. An explicit moe.expert_cache_budget_pct
            // takes its share; auto plans the cache the Phase-4b regrow reaches (plan_auto_context).
            if (host_layers > 0) {
                if (const int pct = c.rc.moe->expert_cache_budget_pct; pct > 0)
                    free_for_kv = free_for_kv / 100 * (100 - std::clamp(pct, 1, 90));
                else
                    expert_full = expert_bytes / static_cast<size_t>(mcfg.n_layers) *
                                  static_cast<size_t>(host_layers);
            }
        }
        // Agentic workloads (tool loops, accumulating history, large file
        // context) routinely exceed 16K in a single long sequence, so a high
        // per-request ceiling is the right default (#1004: coding-agent
        // transcripts run 50-150K tokens). max_by_vram and model_ctx still
        // bound it, so this only raises the ceiling for models that declare
        // (and can hold) more than 64K.
        const int arch_cap = auto_max_seq_len_cap(mcfg.arch);
        const AutoContextPlan ctx = plan_auto_context(
            {.free_for_kv = free_for_kv,
             .expert_full_bytes = expert_full,
             .expert_share_pct = kExpertCacheAutoPctHostResident,
             .kv_bytes_per_token = kv_bytes_per_token,
             .context_floor = mcfg.mla_latent_kv ? kLatentContextFloor : 0,
             .kv_use = 0.75 * kv_fraction,
             .model_ctx = model_ctx,
             .arch_cap = arch_cap});
        c.rt.max_seq_len = ctx.max_seq_len;
        const std::string auto_cap = arch_cap == kModelWindowAutoCap
                                         ? std::string("model")
                                         : std::to_string(arch_cap > 0 ? arch_cap : kAutoMaxSeqLenCap);
        IMP_LOG_INFO(
            "max_seq_len: auto → %d (model=%d, vram_cap=%d, auto_cap=%s, kv=%zu B/tok, attn_layers=%d/%d, "
            "expert cache planned %.0f of %.0f MiB)",
            c.rt.max_seq_len, model_ctx, ctx.max_by_vram, auto_cap.c_str(), kv_bytes_per_token,
            kv_layer_count, mcfg.n_layers, ctx.expert_cache_bytes / (1024.0 * 1024.0),
            expert_full / (1024.0 * 1024.0));
    }
}

// Before the memory plan: every later reader takes an empty dspark_model as "no drafter". Only this engine's
// copy of the key is cleared, a swap back to the drafter's model drafts again.
void resolve_block_drafter(const InitResolveCtx& c) {
    std::string& dir = c.rc.speculative->dspark_model;
    if (dir.empty())
        return;
    const auto& mc = c.model.config();
    const std::string why = drafter_target_mismatch(dir, {.d_model = mc.d_model,
                                                          .vocab_size = mc.vocab_size,
                                                          .n_layers = mc.n_layers});
    if (why.empty())
        return;
    IMP_LOG_WARN("speculative.dspark_model %s belongs to another model (%s): starting without the drafter",
                 dir.c_str(), why.c_str());
    dir.clear();
}

}  // namespace

void resolve_engine_init(const InitResolveCtx& c, Scheduler* scheduler) {
    resolve_block_drafter(c);
    // false = override refused and logged (WARN/ERROR); the model keeps its own RoPE.
    (void)apply_rope_override(c.model.config_, c.rc.rope);
    resolve_kv_dtype_policy(c, scheduler);
    resolve_prefill_graph(c);
    resolve_ssm_dtype(c);
    resolve_fp8_prefill(c);
    resolve_quant_flags(c);
    resolve_kv_block_size(c);
    resolve_sparse_attention(c);
    resolve_max_seq_len(c);
}

}  // namespace imp
