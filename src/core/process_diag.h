#pragma once

// Process-wide diagnostic/runtime-mode flags, snapshotted from RuntimeConfig
// once at startup by process_diag_install() (called from tool mains and
// Engine::init). Exists because leaf utilities (graph_diag, executor_debug, PDL gate)
// are called from hundreds of sites that can't carry a RuntimeConfig. Defaults
// match RuntimeConfig so library users that skip install() still get sane behavior.

#include <string>

namespace imp {

// The snapshot itself. Filled from RuntimeConfig by process_diag_install()
// (runtime/process_diag_install.h); the defaults below are the library-user
// values when nothing installs.
struct ProcessDiag {
    // Diagnostics
    bool debug_forward = false;
    bool debug_template = false;
    bool graph_diag = false;
    bool log_gemm_algo = false;
    bool audit_nvfp4_scales = false;
    std::string dump_hidden_dir;
    std::string dump_hidden_dir_resolved;  // "1"/"all" → "/tmp"
    std::string graph_dump_dir;

    // Runtime
    bool no_pdl = false;
    bool prefill_graph_enabled = true;

    // GEMM (may be promoted in place by runtime/init/init_resolver.cpp)
    bool deterministic_gemm = false;
    // runtime.deterministic as the user set it; never promoted by an arch resolver.
    bool deterministic = false;
    bool cublas_fp16_acc = false;

    // Attention kernel variants: production values, never set from RuntimeConfig (keys removed
    // 2026-11-14). Test hooks only: GPU oracle tests flip them to reach the reference kernels.
    bool attention_fa2_f16acc = true;
    bool attention_fa2_pv_f16acc = true;
    bool attention_fa2_hd256 = true;  // on since #932
    bool attention_fa2_dense_2cta = true;
    int attention_paged_fp8_multitok = 4;
    int attention_paged_nvfp4_multitok = 4;
    int attention_paged_f16_multitok = 4;
    int attention_paged_f16_hpc = 0;         // 0 = auto; tests sweep 1/2/4
    int attention_paged_nvfp4_hpc = 0;       // 0 = auto; tests sweep 1/2/3/4
    int attention_paged_nvfp4_mma = 64;      // MMA decode kernel max splits, 0 = off
    int attention_paged_fp8_hpc = 0;        // 0 = auto; -1 = the per-head four-token kernel; tests sweep 1..5
    bool attention_fa2_heavy_first = true;
    int nvfp4_cublaslt_min_m = 2048;     // imp::cfg::kNvfp4CublasltMinM, 0 under runtime.deterministic
    bool nvfp4_prompt_streamk = false;   // gemm.nvfp4_prompt_streamk == "on"
    bool f16_row_pin = false;            // gemm.f16_row_pin: on, or auto under runtime.deterministic
    bool force_splitk_fallback = false;  // test hook

    // MoE
    int moe_force_host_experts = 0;
    bool moe_pin_host_experts = false;
    int moe_host_expert_pool_mib = 0;

    // GDN
    std::string gdn_layout_override;
};

const ProcessDiag& process_diag_current();
void process_diag_set(const ProcessDiag& d);

// Diagnostics
[[nodiscard]] bool process_diag_debug_forward();
[[nodiscard]] bool process_diag_debug_template();
[[nodiscard]] bool process_diag_graph_diag();
[[nodiscard]] bool process_diag_log_gemm_algo();
[[nodiscard]] bool process_diag_audit_nvfp4_scales();
const char* process_diag_dump_hidden_dir();   // nullptr when unset; "1"/"all" → "/tmp"
const char* process_diag_graph_dump_dir();    // nullptr when unset

// Runtime modes
[[nodiscard]] bool process_diag_no_pdl();
[[nodiscard]] bool process_diag_prefill_graph_enabled();

// Mirrored at engine init from cfg.runtime.deterministic_gemm; some arch
// resolvers (Gemma-4, FP8 KV) promote this flag during the init resolvers (runtime/init/).
// process_diag_set_deterministic_gemm() lets the resolver update the cache in place.
[[nodiscard]] bool process_diag_deterministic_gemm();
void process_diag_set_deterministic_gemm(bool v);
// runtime.deterministic (user intent). Unlike deterministic_gemm, Gemma-4 and FP8 KV do not
// promote it: gates that cost speed or accuracy key on this one (#2167).
[[nodiscard]] bool process_diag_deterministic();
// FP16-accumulate cuBLAS prefill GEMMs (gemm.cublas_fp16_acc), read by the
// free-function gemm() in compute/gemm.cu, which carries no RuntimeConfig.
// "auto" resolved per-arch by resolve_quant_flags (runtime/init/); install() maps auto -> off for engine-less
// tools.
[[nodiscard]] bool process_diag_cublas_fp16_acc();
void process_diag_set_cublas_fp16_acc(bool v);

// Attention kernel variants (test hooks, see the slot above)
[[nodiscard]] bool process_diag_fa2_f16acc();  // f16-accumulate QK^T in the fp16-qk FA2 kernel (#597)
[[nodiscard]] bool process_diag_fa2_pv_f16acc();  // f16-accumulate the PV MMA too (#667 follow-up)
// test hooks (mirror process_diag_set_cublas_fp16_acc)
void process_diag_set_fa2_f16acc(bool v);
void process_diag_set_fa2_pv_f16acc(bool v);
[[nodiscard]] bool process_diag_fa2_hd256();  // HD=256 FA2 port (default on since #932)
void process_diag_set_fa2_hd256(bool v);
[[nodiscard]] bool process_diag_fa2_dense_2cta();  // dense Bq=128 FA2 at 2 CTAs/SM
int process_diag_paged_fp8_multitok();  // FP8 paged decode tokens per warp iteration (4; 1 = per-head kernel)
void process_diag_set_paged_fp8_multitok(int v);
int process_diag_paged_nvfp4_multitok();  // NVFP4 paged decode tokens per warp iteration (4; 1 = scalar)
void process_diag_set_paged_nvfp4_multitok(int v);
int process_diag_paged_f16_multitok();  // F16 paged decode tokens per warp iteration (4; 1 = split-K kernels)
void process_diag_set_paged_f16_multitok(int v);
int process_diag_paged_f16_hpc();  // F16 multitok Q heads per CTA, 0 = auto (tests only)
void process_diag_set_paged_f16_hpc(int v);
int process_diag_paged_nvfp4_hpc();  // NVFP4 multitok Q heads per CTA, 0 = auto, 1 = per-head (tests only)
void process_diag_set_paged_nvfp4_hpc(int v);
int process_diag_paged_nvfp4_mma();  // NVFP4 MMA split-K decode max splits, 0 = off
void process_diag_set_paged_nvfp4_mma(int v);
int process_diag_paged_fp8_hpc();  // FP8 grouped-kernel Q heads per CTA, 0 = auto, -1 = four-token kernel
                                   // (tests only)
void process_diag_set_paged_fp8_hpc(int v);
void process_diag_set_fa2_dense_2cta(bool v);
[[nodiscard]] bool process_diag_fa2_heavy_first();  // causal FA2 CTA order, heavy q-tiles first
void process_diag_set_fa2_heavy_first(bool v);
int process_diag_nvfp4_cublaslt_min_m();  // imp::cfg::kNvfp4CublasltMinM, 0 off (runtime.deterministic)
[[nodiscard]] bool process_diag_nvfp4_prompt_streamk();  // gemm.nvfp4_prompt_streamk (resolved)
void process_diag_set_nvfp4_prompt_streamk(bool v);
[[nodiscard]] bool process_diag_f16_row_pin();  // gemm.f16_row_pin (resolved)
void process_diag_set_f16_row_pin(bool v);      // test hook: byte-equal resend tests pin it
// test hook: force the paged-decode split-K path onto its single-split GQA/MHA
// fallback even on a clean launch, so the fallback can be verified against the
// split-K result without provoking a real cudaErrorInvalidValue. Default off.
[[nodiscard]] bool process_diag_force_splitk_fallback();
void process_diag_set_force_splitk_fallback(bool v);

// MoE
// Read at model-load time by weight_upload (force-host-experts). No per-Engine context at that point.
int process_diag_moe_force_host_experts();
// Copy host-resident NVFP4 experts into pinned host memory at load (a trade:
// +14.7 % prefill for 4.6x model-load time — see dispatch_policy.h).
[[nodiscard]] bool process_diag_moe_pin_host_experts();
// moe.host_expert_pool_mib: a cap below the host-resident experts skips pinning them (tier serves).
[[nodiscard]] int process_diag_moe_host_expert_pool_mib();

// GDN: layout override read at model-load time by hf_config_loader (no
// per-Engine context at that point in the loader pipeline).
const std::string& process_diag_gdn_layout_override();

}  // namespace imp
