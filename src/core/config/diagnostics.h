#pragma once

// One of nine RuntimeConfig sections split from core/dispatch_policy.h:
// isolates a TU that touches only this section from the other eight's churn.
// Pure move, byte-identical; dispatch_policy.h still includes all nine.

#include <cstdint>
#include <string>
#include <vector>

namespace imp::cfg {

struct Diagnostics {
    // Process log level: debug|info|warn|error|fatal. Applied by
    // process_diag_install(), called from both tool mains and Engine::init, so
    // C-API consumers reach it too.
    std::string log_level = "info";
    bool debug_forward = false;
    bool debug_template = false;
    std::string dump_hidden_dir;
    // Directory for the final LM logits per forward pass ([rows,vocab] FP32
    // .npy): what the sampler sees, written post soft-cap. Empty = off.
    std::string dump_final_logits_dir;
    // Directory for the GDN recurrent state: gdn_state.npy ([n_gdn_layers,
    // heads*head_dim*state_size] FP32, last pass wins) + gdn_state_stats.jsonl
    // (per-pass min/max/RMS/non-finite count). State is FP32 by contract (mamba_ssm_dtype). Empty = off.
    std::string dump_gdn_state_dir;
    // Path for the per-layer MoE expert-activation histogram (JSON), written at
    // executor teardown. Counts every routing decision of the run. Empty = off.
    std::string moe_expert_hist;
    // Path for a per-token MoE expert trace (JSON), written at executor
    // teardown. Unlike the histogram, preserves temporal locality (needed to
    // judge an LRU expert cache). Decode only (n==1): one record per (token, layer).
    std::string moe_expert_trace;
    bool dump_tokens = false;
    // Teacher-forced PPL: sum NLL over rows [ppl_first, ppl_last] (row i
    // predicts token i+1); ppl_last=-1 means through n-2. Matches
    // llama-perplexity's window (first=n_ctx/2, [first, n_ctx-2]) for cross-engine PPL parity (GOAL bar 1).
    int ppl_first = 0;
    int ppl_last = -1;
    bool profile = false;
    bool graph_diag = false;
    // Was a raw getenv() read in the hot path (#1207). IMP_SPEC_TRACE /
    // IMP_PPL_DUMP still work as env names but are seeded into
    // these keys at load, so --set and imp.conf reach them too.
    bool spec_trace = false;  // per-step speculative draft/verify trace
    // Paired depth A/Bs: N draft rows staged per request at every bound verify step below 4 requests (pad
    // rows past the drafts, mtp_batch_verify_k..8): texts then match across depth policies. 0 = off.
    int mtp_verify_pin = 0;
    // Roadmap row 128 headroom: every MTP draft level also keeps the head's rank-2 token; each greedy MTP
    // verify counts whether it equals the target's token at the first rejected position (one more token
    // for a top-2 sibling there). [mtp-alt-probe] log line every 64 verifies and at request end. Outputs
    // unchanged; adds a top-2 pass and a D2H per draft pass. Default off.
    bool mtp_alt_probe = false;
    // Per-row NLL from --perplexity: "1" sparse / "full" to the debug log, a path ('/') to a file.
    std::string ppl_dump;
    // Teacher-forced decode rows (imp-cli --teacher-force): decode_logits_dump writes every forced row's
    // fp32 logits to this path; decode_logits_ref reads such a dump and logs KL(ref || this) and argmax
    // agreement (runtime/decode_logits_diag.h, tools/analysis/decode_gate.sh). "" = off.
    std::string decode_logits_dump;
    std::string decode_logits_ref;
    // Teacher-forced rows take the speculative verify (MTP drafts, forced tokens accepted) instead of the
    // per-step decode: the MTP-vs-plain gate scores the verify rows MTP emits (decode_gate.sh MODE=mtp).
    bool decode_logits_verify = false;
    std::string graph_dump_dir;
    // Skip building the NVFP4 decode cache (bisection/eval): decode runs the
    // pre-cache source-precision paths (dp4a GEMV for GGUF, FP16 GEMV
    // otherwise).
    bool no_nvfp4_decode_cache = false;
    // Fidelity check: replays a cached verify graph vs an eager forward and
    // diffs row-0 logits (costs a full extra forward + 2 D2H per step). Diagnostic only.
    bool spec_capture_fidelity = false;
    // Log shape + per-candidate algoId/tileId + chosen algo for every
    // benchmark_and_select_algo call; at engine teardown one [lt-route] line per cuBLASLt
    // (route, caller file:line, m n k batch) with its host call count.
    bool log_gemm_algo = false;
    // Host-side phase attribution for batched decode steps (build / forward /
    // sample / distribute / outside), aggregated every 256 steps. The GPU gap
    // profile locates idle; this says which HOST phase produces it.
    bool step_timing = false;
    // imp-server worker-loop phase attribution (admission/engine step/
    // delivery), aggregated every 256 loops; companion to step_timing
    // (engine-phase vs worker-around-it). Env IMP_WORKER_TIMING seeded into this key at load.
    bool worker_timing = false;
    // imp-server: a failed tool call logs the model's raw call text, first 2000 bytes. Off by default,
    // the text can hold request content.
    bool tool_fault_raw = false;
    // Audit NVFP4 weight scales at load time.
    bool audit_nvfp4_scales = false;
    // Per-component VRAM accounting harness (MemAccount): lifecycle
    // checkpoints + per-pool notes + device-used peak sampler. Default off
    // (zero overhead). See src/memory/mem_account.h.
    bool vram_audit = false;
    // Hashes every VRAMAllocator allocation in 64 KiB pages after warmup and again at teardown, and logs
    // per tag how many MiB were written in between (memory/touch_audit.h). Adds a pass over the
    // device memory at both points. Default off.
    bool vram_touch_audit = false;
    // false: the graph runners and the ragged prefill get no slot pool and no pooled block tables and
    // allocate their device state per burst or batch (the fallback paths). For testing them. Default on.
    bool graph_slot_pool = true;
    // One "I4PROBE site=..." log line at each of the 8 post-upload sizing readings: budget-view free
    // bytes against vram_ledger_free_bytes() (memory/vram_query.h). A measurement. Default off.
    bool i4_probe = false;
    // Optional append-only file the VRAM audit table is mirrored into.
    std::string vram_audit_dump;
    // Finished bisect kept as a diagnostic (AUDIT_ARCH_2026 A2-9): LM head runs
    // dequant->FP16->cuBLAS instead of the fused Q8_1 GEMV, isolating a wrong
    // top logit from a wrong hidden state. Never on in serving.
    bool lm_dequant_fp16 = false;
    // [RETIRED] tq_skip_qjl removed in Phase 5 (TurboQuant retired 2026-05-17).
};
}  // namespace imp::cfg
