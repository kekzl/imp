#pragma once

#include "common/args_common.h"

#include <cstddef>
#include <string>
#include <vector>

namespace imp {
struct RuntimeConfig;  // runtime/config.h (audit X-4: apply_config_pins takes a reference)
}  // namespace imp

struct CliArgs : CommonArgs {
    // Shared flags live in CommonArgs (#1209). Inherited, not composed, so
    // every existing `args.<field>` use site is unchanged.

    // imp.conf integration. --config overrides the search-path default;
    // --set is a repeatable key=value (e.g. --set kv_cache.dtype=fp8) that
    // applies on top of the loaded config. See imp.conf.reference for keys.

    std::string prompt;
    std::string prompt_file;  // --prompt-file: read the prompt from this path
    std::string perplexity_file;  // --perplexity <file>: teacher-forced PPL over the file's text
    // --perplexity-decode <n>: prefill n tokens, score the rest on the per-step decode route.
    int perplexity_decode = 0;
    std::string teacher_force_file;  // --teacher-force <file>: mode_teacher_force.cpp
    // --calibrate <out>: collect per-channel activation magnitudes during the
    // --perplexity pass and write them for imp-quantize --calib.
    std::string calibrate_out;
    int max_seq_len = 0;    // --max-seq-len: KV context ceiling (0 = auto from VRAM)
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;

    // Track which values were explicitly set (vs defaults / preset)
    bool temperature_set = false;
    bool top_p_set = false;
    bool top_k_set = false;
    bool min_p_set = false;
    bool repetition_penalty_set = false;
    int seed = -1;
    float min_p = 0.0f;
    float typical_p = 1.0f;  // Locally typical sampling (1.0 = disabled)
    float repetition_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int repeat_last_n = 0;        // Penalty window (0 = all tokens)
    float dry_multiplier = 0.0f;  // DRY penalty (0=disabled)
    float dry_base = 1.75f;       // DRY exponential base
    int dry_allowed_length = 2;   // N-grams ≤ this not penalized
    int dry_penalty_last_n = 0;   // How far back to scan (0=all)
    int mirostat = 0;             // 0=off, 2=Mirostat v2
    float mirostat_tau = 5.0f;    // Target entropy
    float mirostat_eta = 0.1f;    // Learning rate
    bool interactive = false;
    int mtp_spec_decode_k = 0;           // --mtp-spec-decode K: 0 = off, >0 = MTP draft length
    bool prefill_fp8 = false;            // --prefill-fp8: use FP8 E4M3 weight cache for prefill
    // --token-trace: emits a `[tok=ID 'piece']` marker on stderr for EVERY generated token. Off
    // by default (a 4k generation would bury stderr); the decode loop otherwise caps markers at the
    // first ten steps. scripts/verify.sh's degeneration gate needs the full stream, not the cap.
    bool token_trace = false;
    bool prefix_caching = false;         // --prefix-caching: reuse KV blocks for shared prefixes
    bool streaming_kv = false;           // --streaming-kv: StreamingLLM smart KV cache (sinks + window)
    bool no_streaming_kv_auto = false;   // --no-streaming-kv-auto: disable auto-StreamingLLM on KV pressure
    int streaming_sinks = 4;             // --stream-sinks: # of sink tokens to keep
    int streaming_window = 0;            // --stream-window: window size (0 = use ModelConfig::sliding_window)
    std::vector<std::string> stop_sequences;  // --stop: text-level stop strings, <= kMaxStopSequences
    bool bench = false;                       // --bench: synthetic benchmark mode
    int bench_pp = 512;                       // --bench-pp: synthetic prompt token count
    int bench_reps = 3;                       // --bench-reps: repetitions to average
    std::string bench_prompt_file;            // --bench-prompt-file: text prompt, repeated to bench_pp
    bool bench_teacher_force = false;         // --bench-teacher-force: tg decode inputs from the file
    // --image, repeatable: images for vision, in the order given. Each one
    // gets its own placeholder in the prompt.
    std::vector<std::string> image_paths;
    // --video-frames a.png,b.png,...: one client-sampled video (Qwen3-VL), placed after the images.
    // Frame k sits at k / --video-fps seconds, or at --video-timestamps[k].
    std::vector<std::string> video_frames;
    double video_fps = 24.0;  // HF Qwen3VLProcessor fallback when a video has no fps
    std::vector<double> video_timestamps;
};

// imp-server's cap: further --stop strings are dropped with a warning.
inline constexpr size_t kMaxStopSequences = 16;

CliArgs parse_args(int argc, char** argv);

// Flag combinations refused before the model loads (bench ranges, unknown template, no prompt).
// Empty = ok, else the message; main() runs it after the [calibration] out_path fallback.
std::string check_args(const CliArgs& args);

// Bench / one-shot pins applied on top of the loaded config (see args.cpp).
void apply_config_pins(imp::RuntimeConfig& runtime_cfg, const CliArgs& args);
void print_usage(const char* prog);
