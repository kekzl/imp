#include "runtime/config.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <pwd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <string_view>

namespace imp {

namespace {

// ----- Tiny INI/TOML-subset parser ---------------------------------------
//
// Supports:
//   [section]            section header
//   key = value          plain
//   key = "value"        quoted string
//   key = true | false   booleans
//   key = 42             integers
//   key = 3.14           floats
//   # comment            line comment
//
// Minimal subset of TOML: flat only, no nested tables or arrays.

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r'))
        ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r'))
        --e;
    return s.substr(b, e - b);
}

std::string strip_quotes(const std::string& s) {
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

// #1627: `ok` is set to false when a value cannot be parsed, so the caller
// can reject it instead of silently keeping the default.
bool parse_bool(const std::string& v, bool fallback, bool* ok = nullptr) {
    if (v == "true" || v == "True" || v == "1" || v == "yes" || v == "on")
        return true;
    if (v == "false" || v == "False" || v == "0" || v == "no" || v == "off")
        return false;
    if (ok)
        *ok = false;
    return fallback;
}

int parse_int(const std::string& v, int fallback, bool* ok = nullptr) {
    if (v.empty()) {
        if (ok)
            *ok = false;
        return fallback;
    }
    try {
        size_t used = 0;
        int out = std::stoi(v, &used);
        // stoi stops at the first non-digit, so "16k" and "1,2" parsed as 16
        // and 1 without complaint. Trailing garbage is a bad value.
        if (used != v.size() && ok)
            *ok = false;
        return out;
    } catch (...) {
        if (ok)
            *ok = false;
        return fallback;
    }
}

float parse_float(const std::string& v, float fallback, bool* ok = nullptr) {
    if (v.empty()) {
        if (ok)
            *ok = false;
        return fallback;
    }
    try {
        size_t used = 0;
        float out = std::stof(v, &used);
        if (used != v.size() && ok)
            *ok = false;
        return out;
    } catch (...) {
        if (ok)
            *ok = false;
        return fallback;
    }
}

// Tri-state auto|on|off (plus `extra`, a word of that key); bool spellings map to on / off. Anything else is
// a bad value (#1627): false, `f` keeps its previous one (it used to switch the feature off, B-228).
bool read_tri_state(const std::string& val, std::string_view extra, std::string& f) {
    if (val == "auto" || val == "on" || val == "off" || (!extra.empty() && val == extra)) {
        f = val;
        return true;
    }
    bool readable = true;
    const bool on = parse_bool(val, false, &readable);
    if (readable)
        f = on ? "on" : "off";
    return readable;
}

// attention.fmha_fa2 has two states and its readers test for "on"; the dispatcher picks per layer anyway.
void canonical_fa2_word(std::string& f) {
    if (f == "auto")
        f = "on";
    else if (f == "never")
        f = "off";
}

// Apply a single dotted key (e.g. "kv_cache.dtype") with raw value string.
// Returns false when the key is not bound: an imp.conf may legitimately
// carry a key this build does not know, but a `--set` typo must not pass
// silently.
bool apply_one(RuntimeConfig& cfg, const std::string& dotted_key, const std::string& raw,
               bool* value_ok = nullptr) {
    std::string val = strip_quotes(trim(raw));

    // Typed key binders: each binds one dotted key to its destination field;
    // the field's type selects the parser, and the compiler rejects a
    // wrong-typed binding. First match wins (`matched` guard); unknown keys
    // fall through to the warning.
    bool matched = false;
    bool value_ok_local = true;
    auto B = [&](const char* k, bool& f) {
        if (!matched && dotted_key == k) {
            f = parse_bool(val, f, &value_ok_local);
            matched = true;
        }
    };
    auto I = [&](const char* k, int& f) {
        if (!matched && dotted_key == k) {
            f = parse_int(val, f, &value_ok_local);
            matched = true;
        }
    };
    auto F = [&](const char* k, float& f) {
        if (!matched && dotted_key == k) {
            f = parse_float(val, f, &value_ok_local);
            matched = true;
        }
    };
    auto S = [&](const char* k, std::string& f) {
        if (!matched && dotted_key == k) { f = val; matched = true; }
    };
    auto T = [&](const char* k, std::string& f, std::string_view extra = {}) {
        if (!matched && dotted_key == k) {
            value_ok_local = read_tri_state(val, extra, f);
            matched = true;
        }
    };

    // [runtime]
    B("runtime.deterministic_gemm", cfg.runtime.deterministic_gemm);
    if (!matched && dotted_key == "runtime.deterministic") {
        cfg.runtime.deterministic = parse_bool(val, cfg.runtime.deterministic, &value_ok_local);
        // Full determinism implies deterministic GEMM algo selection: the
        // compute kernels gate routing/sampling determinism on the same
        // process_diag_deterministic_gemm() snapshot.
        if (cfg.runtime.deterministic)
            cfg.runtime.deterministic_gemm = true;
        matched = true;
    }
    S("runtime.cuda_graphs", cfg.runtime.cuda_graphs);
    B("runtime.warmup", cfg.runtime.warmup);
    I("runtime.max_seq_len", cfg.runtime.max_seq_len);
    B("runtime.no_pdl", cfg.runtime.no_pdl);
    B("runtime.no_vision", cfg.runtime.no_vision);
    B("runtime.no_audio", cfg.runtime.no_audio);
    I("runtime.vision_max_patches", cfg.runtime.vision_max_patches);
    F("runtime.video_pruning_rate", cfg.runtime.video_pruning_rate);  // range: apply_one_checked
    B("runtime.prefill_graph", cfg.runtime.prefill_graph);
    I("runtime.prefill_graph_prewarm", cfg.runtime.prefill_graph_prewarm);
    B("runtime.prefill_snapshot_in_pass", cfg.runtime.prefill_snapshot_in_pass);
    I("runtime.max_batch_size", cfg.runtime.max_batch_size);
    I("runtime.prefill_chunk_size", cfg.runtime.prefill_chunk_size);
    I("runtime.prefill_chunk_decode_cap", cfg.runtime.prefill_chunk_decode_cap);
    I("runtime.think_answer_reserve", cfg.runtime.think_answer_reserve);
    I("runtime.think_max_tokens", cfg.runtime.think_max_tokens);
    B("runtime.prefill_batch", cfg.runtime.prefill_batch);
    B("runtime.inkling_slot_batch", cfg.runtime.inkling_slot_batch);
    I("runtime.admission_decode_tokens", cfg.runtime.admission_decode_tokens);
    I("runtime.vram_budget_mb", cfg.runtime.vram_budget_mb);

    // [kv_cache]
    S("kv_cache.dtype", cfg.kv_cache->dtype);
    S("kv_cache.fp8_scale", cfg.kv_cache->fp8_scale);
    B("kv_cache.fp8_scale_split", cfg.kv_cache->fp8_scale_split);
    B("kv_cache.growable", cfg.kv_cache->growable);
    I("kv_cache.growable_initial_pct", cfg.kv_cache->growable_initial_pct);
    I("kv_cache.idle_release_s", cfg.kv_cache->idle_release_s);
    T("kv_cache.swa_sizing", cfg.kv_cache->swa_sizing);
    I("kv_cache.swa_snapshot_mb", cfg.kv_cache->swa_snapshot_mb);
    I("kv_cache.host_spill_mb", cfg.kv_cache->host_spill_mb);
    S("kv_cache.persist_dir", cfg.kv_cache->persist_dir);
    F("kv_cache.persist_max_gb", cfg.kv_cache->persist_max_gb);
    I("kv_cache.max_blocks", cfg.kv_cache->max_blocks);
    I("kv_cache.block_size", cfg.kv_cache->block_size);

    // [rope]
    S("rope.scaling", cfg.rope.scaling);
    F("rope.factor", cfg.rope.factor);
    I("rope.orig_ctx", cfg.rope.orig_ctx);
    F("rope.attn_factor", cfg.rope.attn_factor);
    F("rope.beta_fast", cfg.rope.beta_fast);
    F("rope.beta_slow", cfg.rope.beta_slow);
    S("looped.adapter", cfg.looped.adapter);
    I("looped.passes", cfg.looped.passes);
    F("looped.cd_omega", cfg.looped.cd_omega);
    S("looped.cd_ref", cfg.looped.cd_ref);

    // [vram]
    B("vram.lazy_commit", cfg.vram.lazy_commit);
    F("vram.kv_fraction", cfg.vram.kv_fraction);
    I("vram.reserve_floor_pct", cfg.vram.reserve_floor_pct);
    I("vram.library_reserve_mb", cfg.vram.library_reserve_mb);
    S("vram.library_reserve_cache", cfg.vram.library_reserve_cache);

    // [attention]
    T("attention.fp8_prefill", cfg.attention->fp8_prefill, "never");
    T("attention.fmha_fa2", cfg.attention->fmha_fa2, "never");
    canonical_fa2_word(cfg.attention->fmha_fa2);
    B("attention.ra2_prefill", cfg.attention->ra2_prefill);
    F("attention.apa_eps", cfg.attention->apa_eps);
    I("attention.apa_min_kv", cfg.attention->apa_min_kv);
    B("attention.apa_tile_cache", cfg.attention->apa_tile_cache);
    I("attention.fmha_prefill_threshold", cfg.attention->fmha_prefill_threshold);
    I("attention.attn_scores_mib", cfg.attention->attn_scores_mib);
    B("attention.mla_absorb", cfg.attention->mla_absorb);
    B("diagnostics.spec_trace", cfg.diagnostics->spec_trace);
    I("diagnostics.mtp_verify_pin", cfg.diagnostics->mtp_verify_pin);
    B("diagnostics.mtp_alt_probe", cfg.diagnostics->mtp_alt_probe);
    B("diagnostics.spec_capture_fidelity", cfg.diagnostics->spec_capture_fidelity);
    S("diagnostics.ppl_dump", cfg.diagnostics->ppl_dump);
    S("diagnostics.decode_logits_dump", cfg.diagnostics->decode_logits_dump);
    S("diagnostics.decode_logits_ref", cfg.diagnostics->decode_logits_ref);
    B("diagnostics.decode_logits_verify", cfg.diagnostics->decode_logits_verify);
    I("attention.sparse_topk_tokens", cfg.attention->sparse_topk_tokens);
    B("attention.qsa", cfg.attention->qsa);
    B("attention.qsa_force", cfg.attention->qsa_force);
    B("attention.qsa_debug", cfg.attention->qsa_debug);
    I("attention.sparse_prefill_topk_tokens", cfg.attention->sparse_prefill_topk_tokens);

    // [moe]
    I("moe.force_host_experts", cfg.moe->force_host_experts);
    B("moe.skip", cfg.moe->skip);
    B("moe.no_expert_cache", cfg.moe->no_expert_cache);
    I("moe.expert_cache_budget_pct", cfg.moe->expert_cache_budget_pct);
    B("moe.pin_host_experts", cfg.moe->pin_host_experts);
    B("moe.expert_cache_debug_parity", cfg.moe->expert_cache_debug_parity);
    I("moe.reserve_mib", cfg.moe->reserve_mib);
    I("moe.host_expert_pool_mib", cfg.moe->host_expert_pool_mib);

    // [gdn]
    S("gdn.layout_override", cfg.gdn->layout_override);
    B("gdn.ref_kernel", cfg.gdn->ref_kernel);
    B("gdn.chunkwise_scan", cfg.gdn->chunkwise_scan);
    B("gdn.chunkpar_scan", cfg.gdn->chunkpar_scan);
    B("gdn.ssd_scan", cfg.gdn->ssd_scan);
    B("gdn.state_bf16", cfg.gdn->state_bf16);
    B("gdn.l2_prefetch", cfg.gdn->l2_prefetch);

    // [gemm]
    B("gemm.moe_imma_prefill", cfg.gemm->moe_imma_prefill);
    B("gemm.nvfp4_decode_all", cfg.gemm->nvfp4_decode_all);
    if (!matched && dotted_key == "gemm.nvfp4_lm_head") {
        // auto|on|off|fp8; bool spellings map to on/off, anything else is a bad value (#1627)
        if (val == "auto" || val == "on" || val == "off" || val == "fp8") {
            cfg.gemm->nvfp4_lm_head = val;
        } else {
            bool b = parse_bool(val, false, &value_ok_local);
            cfg.gemm->nvfp4_lm_head = b ? "on" : "off";
        }
        matched = true;
    }
    T("gemm.cublas_fp16_acc", cfg.gemm->cublas_fp16_acc);
    B("gemm.nvfp4_lm_head_gdn", cfg.gemm->nvfp4_lm_head_gdn);
    B("gemm.nvfp4_lm_head_cutlass", cfg.gemm->nvfp4_lm_head_cutlass);
    B("gemm.lm_head_screen", cfg.gemm->lm_head_screen);
    B("gemm.nvfp4_lm_head_smallm", cfg.gemm->nvfp4_lm_head_smallm);
    T("gemm.nvfp4_prompt_streamk", cfg.gemm->nvfp4_prompt_streamk);
    T("gemm.f16_row_pin", cfg.gemm->f16_row_pin);
    I("gemm.fp8_smallm_max_m", cfg.gemm->fp8_smallm_max_m);
    B("gemm.fp8_smallm_m1", cfg.gemm->fp8_smallm_m1);
    B("gemm.fp8_static_act_scale", cfg.gemm->fp8_static_act_scale);
    B("gemm.nvfp4_smallm_a4", cfg.gemm->nvfp4_smallm_a4);
    B("gemm.dense_l2_prefetch", cfg.gemm->dense_l2_prefetch);
    B("gemm.nvfp4_prompt_a16_attn", cfg.gemm->nvfp4_prompt_a16_attn);
    B("gemm.nvfp4_prompt_a16_moe", cfg.gemm->nvfp4_prompt_a16_moe);
    S("gemm.nvfp4_gdn_proj_prefill", cfg.gemm->nvfp4_gdn_proj_prefill);
    S("gemm.mxfp8_gdn_proj_prefill", cfg.gemm->mxfp8_gdn_proj_prefill);
    T("gemm.mxfp8_shared_ffn_prefill", cfg.gemm->mxfp8_shared_ffn_prefill);
    B("gemm.fp8_ssm_proj", cfg.gemm->fp8_ssm_proj);
    T("gemm.fp8_attn_proj", cfg.gemm->fp8_attn_proj, "qo");
    T("gemm.fp8_ffn_proj", cfg.gemm->fp8_ffn_proj);
    T("gemm.i8_attn_proj", cfg.gemm->i8_attn_proj);
    T("gemm.i8_ffn_proj", cfg.gemm->i8_ffn_proj);

    // [gemma4] section: per-model knobs live in ModelConfig::Overrides::Gemma4,
    // populated by the GGUF/SafeTensors loader or the engine init resolver.

    // [server]
    B("server.prefix_cache", cfg.server.prefix_cache);
    I("server.prefix_pin_budget_pct", cfg.server.prefix_pin_budget_pct);
    I("server.session_ttl_s", cfg.server.session_ttl_s);
    I("server.lora_batch_adapters", cfg.server.lora_batch_adapters);
    B("server.model_swap", cfg.server.model_swap);
    I("server.model_swap_drain_ms", cfg.server.model_swap_drain_ms);
    I("server.recurrent_snapshot_mb", cfg.server.recurrent_snapshot_mb);
    I("server.recurrent_snapshot_host_mb", cfg.server.recurrent_snapshot_host_mb);
    S("server.otlp_endpoint", cfg.server.otlp_endpoint);
    S("server.otlp_service_name", cfg.server.otlp_service_name);

    // [warm_cache]
    B("warm_cache.enabled", cfg.warm_cache.enabled);
    S("warm_cache.dir", cfg.warm_cache.dir);

    // [suspend]
    B("suspend.device_reset", cfg.suspend.device_reset);
    I("suspend.host_ram_headroom_mb", cfg.suspend.host_ram_headroom_mb);

    // [paths]
    S("paths.mmproj", cfg.paths.mmproj);

    // [diagnostics]
    S("diagnostics.log_level", cfg.diagnostics->log_level);
    B("diagnostics.debug_forward", cfg.diagnostics->debug_forward);
    B("diagnostics.debug_template", cfg.diagnostics->debug_template);
    S("diagnostics.dump_hidden_dir", cfg.diagnostics->dump_hidden_dir);
    S("diagnostics.dump_final_logits_dir", cfg.diagnostics->dump_final_logits_dir);
    S("diagnostics.dump_gdn_state_dir", cfg.diagnostics->dump_gdn_state_dir);
    S("diagnostics.moe_expert_hist", cfg.diagnostics->moe_expert_hist);
    S("diagnostics.moe_expert_trace", cfg.diagnostics->moe_expert_trace);
    B("diagnostics.dump_tokens", cfg.diagnostics->dump_tokens);
    I("diagnostics.ppl_first", cfg.diagnostics->ppl_first);
    I("diagnostics.ppl_last", cfg.diagnostics->ppl_last);
    B("diagnostics.profile", cfg.diagnostics->profile);
    B("diagnostics.graph_diag", cfg.diagnostics->graph_diag);
    S("diagnostics.graph_dump_dir", cfg.diagnostics->graph_dump_dir);
    B("diagnostics.no_nvfp4_decode_cache", cfg.diagnostics->no_nvfp4_decode_cache);
    B("diagnostics.log_gemm_algo", cfg.diagnostics->log_gemm_algo);
    B("diagnostics.step_timing", cfg.diagnostics->step_timing);
    B("diagnostics.worker_timing", cfg.diagnostics->worker_timing);
    B("diagnostics.tool_fault_raw", cfg.diagnostics->tool_fault_raw);
    B("diagnostics.audit_nvfp4_scales", cfg.diagnostics->audit_nvfp4_scales);
    B("diagnostics.vram_audit", cfg.diagnostics->vram_audit);
    B("diagnostics.vram_touch_audit", cfg.diagnostics->vram_touch_audit);
    B("diagnostics.graph_slot_pool", cfg.diagnostics->graph_slot_pool);
    B("diagnostics.i4_probe", cfg.diagnostics->i4_probe);
    B("diagnostics.lm_dequant_fp16", cfg.diagnostics->lm_dequant_fp16);
    S("diagnostics.vram_audit_dump", cfg.diagnostics->vram_audit_dump);

    // [calibration]
    B("calibration.enabled", cfg.calibration.enabled);
    S("calibration.out_path", cfg.calibration.out_path);
    B("calibration.hessian", cfg.calibration.hessian);

    // [speculative]
    B("speculative.ngram", cfg.speculative->ngram);
    B("speculative.sampled", cfg.speculative->sampled);
    B("speculative.sampled_constrained", cfg.speculative->sampled_constrained);
    B("speculative.moe", cfg.speculative->moe);
    B("speculative.token_recycling", cfg.speculative->token_recycling);
    I("speculative.recycle_width", cfg.speculative->recycle_width);
    B("speculative.suffix", cfg.speculative->suffix);
    S("speculative.ngram_corpus", cfg.speculative->ngram_corpus);
    S("speculative.dspark_model", cfg.speculative->dspark_model);
    I("speculative.dspark_tree", cfg.speculative->dspark_tree);
    F("speculative.dspark_min_p", cfg.speculative->dspark_min_p);
    I("speculative.min_match", cfg.speculative->min_match);
    I("speculative.max_match", cfg.speculative->max_match);
    I("speculative.give_up_after", cfg.speculative->give_up_after);
    B("speculative.hybrid", cfg.speculative->hybrid);
    I("speculative.mtp_k", cfg.speculative->mtp_k);
    S("speculative.mtp_head", cfg.speculative->mtp_head);
    I("speculative.mtp_history_slots", cfg.speculative->mtp_history_slots);
    I("speculative.mtp_kv_window", cfg.speculative->mtp_kv_window);
    I("speculative.mtp_batch_verify", cfg.speculative->mtp_batch_verify);
    I("speculative.mtp_batch_verify_k", cfg.speculative->mtp_batch_verify_k);
    I("speculative.mtp_batch_verify_k_wide", cfg.speculative->mtp_batch_verify_k_wide);
    I("speculative.mtp_batch_verify_k_streak", cfg.speculative->mtp_batch_verify_k_streak);
    B("speculative.mtp_nvfp4_head", cfg.speculative->mtp_nvfp4_head);
    I("speculative.mtp_draft_vocab", cfg.speculative->mtp_draft_vocab);
    F("speculative.mtp_econ_min_emit", cfg.speculative->mtp_econ_min_emit);
    B("speculative.capture", cfg.speculative->capture);

    // Record what the operator actually chose. An "auto" default that resolves
    // into several keys reads this to leave an explicit setting alone (see
    // RuntimeConfig::was_set).
    if (matched && value_ok_local) {
        cfg.explicit_keys.push_back(dotted_key);
        cfg.explicit_values.push_back(val);
    }
    if (value_ok)
        *value_ok = value_ok_local;
    return matched;
}

// apply_one plus the range checks a binder cannot express; a value outside its range is
// rejected (`why` names the range) and the previous one kept. runtime.video_pruning_rate:
// [0, 1), q = 1 keeps one pair. runtime.vision_max_patches: >= kMinVisionMaxPatches.
bool apply_one_checked(RuntimeConfig& cfg, const std::string& dotted_key, const std::string& raw,
                       bool& value_ok, std::string& why) {
    const float rate_before = cfg.runtime.video_pruning_rate;
    const int patches_before = cfg.runtime.vision_max_patches;
    const bool matched = apply_one(cfg, dotted_key, raw, &value_ok);
    const float q = cfg.runtime.video_pruning_rate;
    const bool rate_bad = !(q >= 0.0f && q < 1.0f);
    const bool patches_bad = cfg.runtime.vision_max_patches < kMinVisionMaxPatches;
    if (rate_bad || patches_bad) {
        cfg.runtime.video_pruning_rate = rate_before;
        cfg.runtime.vision_max_patches = patches_before;
        if (!cfg.explicit_keys.empty() && cfg.explicit_keys.back() == dotted_key) {
            cfg.explicit_keys.pop_back();
            cfg.explicit_values.pop_back();
        }
        value_ok = false;
        why = rate_bad ? "must be in [0, 1)"
                       : "must be >= " + std::to_string(kMinVisionMaxPatches) +
                             " (min_pixels 65536 / 16^2: a smaller picture is scaled up past the budget)";
    }
    return matched;
}

bool file_exists(const std::string& path) {
    if (path.empty())
        return false;
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// RuntimeConfig is the sanctioned env reader (CLAUDE.md): it runs at tool start and at Engine creation.
const char* config_env(const char* name) {
    return std::getenv(name);  // NOLINT(concurrency-mt-unsafe): tool start, Engine creation
}

std::string home_dir() {
    if (const char* h = config_env("HOME"))
        return h;
    // getpwuid_r: getpwuid returns a static record another thread may overwrite.
    struct passwd pw{};
    struct passwd* found = nullptr;
    std::string buf(16384, '\0');
    if (getpwuid_r(getuid(), &pw, buf.data(), buf.size(), &found) == 0 && found != nullptr && pw.pw_dir)
        return pw.pw_dir;
    return {};
}

// Env seeding, deliberately minimal: only vars with real in-repo producers.
//   IMP_DETERMINISTIC: set by tests (test_determinism_e2e, test_lora) to
//     inject determinism through the public API without a config file.
//   IMP_FMHA_FA2: set by the roofline A/B harness (tools/roofline/roofline.py)
//     to toggle the FA2 prefill kernel per subprocess.
// IMP_SPEC_TRACE / IMP_PPL_DUMP (#1207) are seeded too, so
// the raw getenv() habit at their use sites stays reachable from imp.conf/--set.
void seed_from_env(RuntimeConfig& cfg) {
    // runtime.deterministic: IMP_DETERMINISTIC '1'/'true' enables full
    // reproducibility (also implies deterministic_gemm).
    if (const char* e = config_env("IMP_DETERMINISTIC")) {
        cfg.runtime.deterministic = parse_bool(e, cfg.runtime.deterministic);
        if (cfg.runtime.deterministic)
            cfg.runtime.deterministic_gemm = true;
    }

    // attention.fmha_fa2: IMP_FMHA_FA2 '1' enables the register-resident FA2
    // prefill kernel (A/B vs the legacy FP8 FMHA), '0' forces it off.
    if (const char* e = config_env("IMP_FMHA_FA2")) {
        bool ok = true;
        const bool on = parse_bool(e, false, &ok);
        if (ok)
            cfg.attention->fmha_fa2 = on ? "on" : "never";
        else
            IMP_LOG_WARN("IMP_FMHA_FA2='%s' is not a boolean (0/1); ignored", e);
    }

    // diagnostics.spec_trace / ppl_dump: presence-is-truth
    // (empty value counts as ON) to match old shell/getenv() habits.
    if (config_env("IMP_SPEC_TRACE"))
        cfg.diagnostics->spec_trace = true;
    if (const char* e = config_env("IMP_PPL_DUMP"))
        cfg.diagnostics->ppl_dump = e;
    // diagnostics.worker_timing: IMP_WORKER_TIMING '1' (AUDIT_ARCH_2026 J-10).
    if (const char* e = config_env("IMP_WORKER_TIMING"))
        cfg.diagnostics->worker_timing = parse_bool(e, cfg.diagnostics->worker_timing);
}

}  // anonymous namespace

// -----------------------------------------------------------------------

std::string RuntimeConfig::find_default_path() {
    if (const char* p = config_env("IMP_CONFIG")) {
        if (file_exists(p))
            return p;
    }
    if (file_exists("./imp.conf"))
        return "./imp.conf";
    std::string home = home_dir();
    if (!home.empty()) {
        std::string user_path = home + "/.config/imp/imp.conf";
        if (file_exists(user_path))
            return user_path;
    }
    return {};
}

bool RuntimeConfig::load_from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        IMP_LOG_ERROR("imp.conf: cannot open %s", path.c_str());
        return false;
    }

    std::string line;
    std::string section;
    int line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        // Strip comment from '#' onwards (unless inside quotes, ignored as an
        // edge case for the minimal parser; quote a value with " to keep #).
        size_t hash = line.find('#');
        if (hash != std::string::npos) {
            // Don't strip if inside quotes
            size_t q1 = line.find('"');
            size_t q2 = (q1 == std::string::npos) ? std::string::npos : line.find('"', q1 + 1);
            if (!(q1 != std::string::npos && q2 != std::string::npos && q1 < hash && hash < q2)) {
                line = line.substr(0, hash);
            }
        }
        std::string s = trim(line);
        if (s.empty())
            continue;

        if (s.front() == '[' && s.back() == ']') {
            section = trim(s.substr(1, s.size() - 2));
            continue;
        }

        size_t eq = s.find('=');
        if (eq == std::string::npos) {
            IMP_LOG_WARN("imp.conf:%d: ignoring malformed line: %s", line_no, s.c_str());
            continue;
        }
        std::string key = trim(s.substr(0, eq));
        std::string val = trim(s.substr(eq + 1));

        std::string dotted = key;
        if (!section.empty()) {
            dotted = section;
            dotted += '.';
            dotted += key;
        }
        bool value_ok = true;
        std::string why;
        if (!apply_one_checked(*this, dotted, val, value_ok, why))
            IMP_LOG_WARN("imp.conf: unknown key '%s' (value '%s') — ignoring", dotted.c_str(), val.c_str());
        else if (!value_ok && !why.empty())
            IMP_LOG_WARN("imp.conf: key '%s' = '%s' %s, the previous value is kept", dotted.c_str(),
                         val.c_str(), why.c_str());
        else if (!value_ok)
            IMP_LOG_WARN("imp.conf: key '%s' has an unreadable value '%s' — the default is kept (#1627)",
                         dotted.c_str(), val.c_str());
    }
    return true;
}

std::vector<std::string> RuntimeConfig::apply_overrides(const std::vector<std::string>& kvs) {
    std::vector<std::string> rejected;
    for (const auto& kv : kvs) {
        size_t eq = kv.find('=');
        if (eq == std::string::npos) {
            rejected.push_back(kv + "  (expected key=value)");
            continue;
        }
        std::string key = trim(kv.substr(0, eq));
        std::string val = trim(kv.substr(eq + 1));
        bool value_ok = true;
        std::string why;
        if (!apply_one_checked(*this, key, val, value_ok, why))
            rejected.push_back(kv + "  (no such key)");
        else if (!value_ok && !why.empty())
            rejected.push_back(kv + "  (" + why + "; the previous value is kept)");
        else if (!value_ok)
            rejected.push_back(kv + "  (value not readable for this key; the default is kept)");
    }
    return rejected;
}

RuntimeConfig RuntimeConfig::load(const std::string& explicit_path,
                                  const std::vector<std::string>& overrides,
                                  std::vector<std::string>* rejected) {
    RuntimeConfig cfg;
    // Seed legacy IMP_* env vars first; file values + CLI overrides win on top.
    seed_from_env(cfg);
    std::string path = explicit_path.empty() ? find_default_path() : explicit_path;
    if (!path.empty()) {
        if (cfg.load_from_file(path)) {
            IMP_LOG_INFO("imp.conf loaded from %s", path.c_str());
        }
    } else {
        IMP_LOG_INFO("imp.conf: no config file found, using built-in defaults");
    }
    std::vector<std::string> bad = cfg.apply_overrides(overrides);
    if (rejected != nullptr)
        *rejected = std::move(bad);
    else
        for (const auto& b : bad)
            IMP_LOG_WARN("config override rejected: %s", b.c_str());
    return cfg;
}

RuntimeConfig::RuntimeConfig() = default;
RuntimeConfig::~RuntimeConfig() = default;
RuntimeConfig::RuntimeConfig(const RuntimeConfig&) = default;
RuntimeConfig& RuntimeConfig::operator=(const RuntimeConfig&) = default;
RuntimeConfig::RuntimeConfig(RuntimeConfig&&) noexcept = default;
RuntimeConfig& RuntimeConfig::operator=(RuntimeConfig&&) noexcept = default;

// ---- Pending-config handoff (tool main → Engine::init) ------------------
//
// Static storage lives for at most one Engine construction: tool main
// stashes the loaded config via set_pending_runtime_config();
// imp_context_create() takes it via take_pending_runtime_config() and
// hands it to Engine::init. If nothing is pending (library users that
// never called the setter), returns a freshly loaded RuntimeConfig with
// the seed_from_env() legacy IMP_* compat path.

namespace {
RuntimeConfig& pending_slot() {
    static RuntimeConfig slot;
    return slot;
}
bool& pending_set() {
    static bool b = false;
    return b;
}
}  // anonymous namespace

void set_pending_runtime_config(RuntimeConfig cfg) {
    pending_slot() = std::move(cfg);
    pending_set() = true;
}

RuntimeConfig take_pending_runtime_config() {
    if (pending_set()) {
        pending_set() = false;
        return std::move(pending_slot());
    }
    // No tool-main install: fall back to env-seeded defaults so tests
    // and library users that skip RuntimeConfig::load() still observe
    // legacy IMP_* env values.
    RuntimeConfig cfg;
    seed_from_env(cfg);
    return cfg;
}

}  // namespace imp
