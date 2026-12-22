#include "args.h"
#include "runtime/config.h"
#include "core/config/kv_cache.h"
#include "core/config/speculative.h"
#include "common/args_common.h"
#include "model/chat_template.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

std::string check_args(const CliArgs& args) {
    if (args.bench) {
        if (args.bench_pp < 1)
            return "--bench-pp must be >= 1, got " + std::to_string(args.bench_pp);
        if (args.bench_reps < 1)
            return "--bench-reps must be >= 1, got " + std::to_string(args.bench_reps);
    }
    if (args.chat_template != "auto" && args.chat_template != "none" &&
        imp::ChatTemplate::parse_family(args.chat_template) == imp::ChatTemplateFamily::RAW)
        return "--chat-template: unknown template '" + args.chat_template + "'";
    if (!args.teacher_force_file.empty() && (!args.perplexity_file.empty() || args.bench))
        return "--teacher-force runs alone: drop --perplexity / --bench";
    // The decode route writes no calibration file (mode_perplexity.cpp).
    if (args.perplexity_decode > 0 && !args.calibrate_out.empty())
        return "--calibrate needs the prefill route; drop --perplexity-decode";
    if (!args.bench && !args.interactive && args.perplexity_file.empty() && args.teacher_force_file.empty() &&
        args.prompt.empty())
        return "No prompt provided. Use --prompt, --prompt-file or --interactive";
    return {};
}

void print_usage(const char* prog) {
    // Two-step print: only `prog` is a printf substitution; the rest is static help text emitted
    // via fputs so a literal `%` in an option description (e.g. "+4 % decode") isn't taken as a
    // format spec. A single fprintf once corrupted the output this way (#369).
    fprintf(stderr, "Usage: %s [options]\n\n", prog);
    fputs(
        "Options:\n"
        "  --model <path>        Path to model file or HuggingFace repo ID (required)\n"
        "                        or hf://<org>/<repo>[:<file>.gguf]: download into the HF\n"
        "                        cache first (HF_TOKEN for gated repos, cached runs offline)\n"
        "  --revision <rev>      HuggingFace model revision (branch, tag, or commit hash)\n"
        "  --config <path>       imp.conf path (default: ./imp.conf, ~/.config/imp/imp.conf)\n"
        "  --set <sec.key=val>   Override one imp.conf key (repeatable; an\n"
        "                        unknown key is an error, not a warning)\n"
        "  --prompt <text>       Input prompt for generation\n"
        "  --prompt-file <path>  Read the prompt from a file (whole content, verbatim).\n"
        "                        Long prompts exceed the OS argv limit (~128 KiB per\n"
        "                        argument, so ~32k tokens); mutually exclusive with --prompt\n"
        "  --max-tokens <n>      Maximum tokens to generate (default: up to the context\n"
        "                        end; 8192 as the --bench decode length)\n"
        "  --max-seq-len <n>     KV context ceiling in tokens (default: auto from VRAM)\n"
        "  --json                One JSON document on stdout, every human line on\n"
        "                        stderr. Works with --bench, --perplexity and --prompt;\n"
        "                        refused with --interactive\n"
        "  --vram-budget <mb>    Hard per-process VRAM cap in MiB — size everything as if\n"
        "                        the GPU only had this much (multi-server on one GPU)\n"
        "  --min-kv-tokens <n>   Minimum KV capacity in tokens (default: auto)\n"
        "  --temperature <f>     Sampling temperature (default: 0.7)\n"
        "  --top-p <f>           Top-p (nucleus) sampling (default: 0.9)\n"
        "  --top-k <n>           Top-k sampling (default: 40)\n"
        "  --seed <n>            Random seed, -1 for random (default: -1)\n"
        "  --min-p <f>           Min-p sampling threshold (default: 0.0 = disabled)\n"
        "  --typical-p <f>       Locally typical sampling (default: 1.0 = disabled)\n"
        "  --repeat-penalty <f>  Repetition penalty (default: 1.0 = disabled)\n"
        "  --repeat-last-n <n>   Tokens the repetition penalty looks back over (default: 0 = all)\n"
        "  --frequency-penalty <f> Frequency penalty (default: 0.0)\n"
        "  --presence-penalty <f>  Presence penalty (default: 0.0)\n"
        "  --dry-multiplier <f>  DRY n-gram penalty scale (default: 0.0 = disabled)\n"
        "  --dry-base <f>        DRY exponential base (default: 1.75)\n"
        "  --dry-allowed-length <n> DRY: n-grams at or below this not penalized (default: 2)\n"
        "  --dry-penalty-last-n <n> DRY: how far back to scan (default: 0 = all)\n"
        "  --mirostat <n>        Mirostat sampling (0=off, 2=v2) (default: 0)\n"
        "  --mirostat-tau <f>    Mirostat target entropy (default: 5.0)\n"
        "  --mirostat-eta <f>    Mirostat learning rate (default: 0.1)\n"
        "  --interactive         Run in interactive chat mode\n"
        "  --gpu-layers <n>      Layers to keep on GPU (-1 = all) (default: -1)\n"
        "  --kv-fp8              Opt in to FP8 E4M3 KV cache (halves KV memory).\n"
        "                        Default is FP16 KV — FP8 is not safe on every\n"
        "                        model (Mistral-Small-3.1 Q6_K, DeepSeek-R1,\n"
        "                        Qwen3.5-GDN Q8_0, Gemma-4 all hit a stride bug).\n"
        "  --kv-fp16             Force FP16 KV cache (opts out of the auto FP8\n"
        "                        upgrade for models with a kv-FP8 author hint).\n"
        "  --no-fp8-prefill      Disable auto FP8 weight cache for prefill.\n"
        "                        Use with --kv-fp16 --no-nvfp4 for full FP16\n"
        "                        path (fixes DeepSeek-R1 Q6_K garbage output).\n"
        "  --kv-int8             Use INT8 KV cache with dp4a attention (halves KV memory)\n"
        "  --kv-int4             Use INT4 KV cache (quarters KV memory)\n"
        "  --kv-nvfp4            Use NVFP4 KV cache (quarters KV memory; FP4 + E4M3 scales)\n"
        "  --kv-mxfp4            Use MXFP4-KV cache (quarters KV memory; FP4 + UE8M0 scales)\n"
        "  --ssm-fp16            Use FP16 for SSM h_state (saves ~50% SSM VRAM)\n"
        "  --no-cuda-graphs      Disable CUDA Graph capture for decode\n"
        "  --chat-template <t>   Chat template: auto, none, chatml, llama2, llama3, nemotron, gemma, "
        "deepseek_r1, phi\n"
        "  --prefill-chunk-size <n> Max tokens per prefill chunk (0 = single-chunk, default: per-arch)\n"
        "  --prefill-fp8         Use FP8 E4M3 weight cache for ~2x prefill throughput\n"
        "  --token-trace         Emit a [tok=ID 'piece'] marker on stderr for every generated\n"
        "                        token, not just the first ten decode steps\n"
        "  --mtp-spec-decode <k> MTP drafting for the verify loop, chain length k (sidecar or embedded mtp.* "
        "head)\n"
        "  --decode-nvfp4        Force mode 1 (additive: FP8 prefill + NVFP4 decode caches).\n"
        "                        Auto-default for dense Q*_K (6-8 bit GGUF) on sm_120 since\n"
        "                        PR #367 — +4 % decode vs mode 2 at -9 % prefill on\n"
        "                        Qwen3-14B Q6_K.\n"
        "  --decode-nvfp4-only   Force mode 2 (replacement: NVFP4-only, no duplicate FP8 cache).\n"
        "                        Auto-default for native NVFP4 / MXFP4, MoE, GDN, sub-8-bit.\n"
        "                        Saves VRAM and gives faster prefill at -3 % decode — use\n"
        "                        for long-prompt workloads where prefill dominates wallclock.\n"
        "  --prefix-caching      Reuse KV cache blocks for shared token prefixes\n"
        "  --streaming-kv        Enable StreamingLLM smart KV cache (attention sinks + window)\n"
        "  --no-streaming-kv-auto  Disable auto-StreamingLLM when KV cache >90%% full\n"
        "  --stream-sinks <n>    Number of attention-sink tokens to always keep (default: 4)\n"
        "  --stream-window <n>   Sliding-window size (default: model's sliding_window)\n"
        "  --dual-path-quant     FP8 attention + NVFP4 FFN (higher quality attention, faster FFN)\n"
        "  --no-nvfp4            Disable NVFP4 decode cache (override auto-detection)\n"
        "  --stop <str>          Stop sequence (can specify multiple times, max 16)\n"
        "  --bench               Synthetic benchmark mode (like llama-bench)\n"
        "  --bench-pp <n>        Synthetic prompt token count (default: 512)\n"
        "  --bench-reps <n>      Repetitions to average (default: 3)\n"
        "  --bench-prompt-file <path>  Tokenize this text as the --bench prompt, repeated or cut\n"
        "                        to --bench-pp (default: token ids 0..pp-1). Pins speculative.ngram=false\n"
        "  --bench-teacher-force With --bench-prompt-file: tg decode inputs are the file tokens after\n"
        "                        the prompt, so every build decodes the same sequence\n"
        "  --perplexity <file>   Compute teacher-forced perplexity over a text file and exit\n"
        "  --perplexity-decode <n>  With --perplexity: prefill the first n tokens, then score\n"
        "                        every later token on the per-step decode route (teacher-forced)\n"
        "  --teacher-force <file>  Lines \"chat <text>\": greedy-generate --max-tokens tokens, print\n"
        "                        \"ids <n_prompt> <ids>\"; lines \"ids <n_prefill> <ids>\": score the ids\n"
        "                        after n_prefill on the decode route (tools/analysis/decode_gate.sh)\n"
        "  --calibrate <out>     With --perplexity: also write activation-calibration\n"
        "                        statistics to <out> (input for imp-quantize --calib)\n"
        "  --mmproj <path>       Path to vision encoder GGUF (mmproj) for Gemma-3/4;\n"
        "                        Qwen3-VL carries its tower in the checkpoint\n"
        "  --image <path>        Input image (needs a model with a vision tower).\n"
        "                        Repeat for several images (Qwen3-VL only)\n"
        "  --video-frames <list> Comma-separated frame images of one video, same size,\n"
        "                        2..768 frames (Qwen3-VL only; no video decoding)\n"
        "  --video-fps <f>       Frame k is at k/f seconds (default 24, HF's fallback)\n"
        "  --video-timestamps <list>  Comma-separated seconds per frame (overrides fps)\n"
        "  --help                Show this help message\n",
        stderr);
}

CliArgs parse_args(int argc, char** argv) {
    CliArgs args;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        // Shared imp-cli/imp-server flags first (#1209): a tool must not be able
        // to shadow one with a divergent local handler.
        if (parse_common_flag(args, argc, argv, i))
            continue;

        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            cli_exit(0);
        } else if (std::strcmp(arg, "--perplexity") == 0 && i + 1 < argc) {
            args.perplexity_file = argv[++i];
        } else if (std::strcmp(arg, "--perplexity-decode") == 0 && i + 1 < argc) {
            args.perplexity_decode = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--teacher-force") == 0 && i + 1 < argc) {
            args.teacher_force_file = argv[++i];
        } else if (std::strcmp(arg, "--calibrate") == 0 && i + 1 < argc) {
            args.calibrate_out = argv[++i];
        } else if (std::strcmp(arg, "--prompt") == 0 && i + 1 < argc) {
            args.prompt = argv[++i];
        } else if (std::strcmp(arg, "--prompt-file") == 0 && i + 1 < argc) {
            args.prompt_file = argv[++i];
        } else if (std::strcmp(arg, "--max-seq-len") == 0 && i + 1 < argc) {
            args.max_seq_len = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--temperature") == 0 && i + 1 < argc) {
            args.temperature = cli_float(arg, argv[++i]);
            args.temperature_set = true;
        } else if (std::strcmp(arg, "--top-p") == 0 && i + 1 < argc) {
            args.top_p = cli_float(arg, argv[++i]);
            args.top_p_set = true;
        } else if (std::strcmp(arg, "--top-k") == 0 && i + 1 < argc) {
            args.top_k = cli_int(arg, argv[++i]);
            args.top_k_set = true;
        } else if (std::strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            args.seed = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--min-p") == 0 && i + 1 < argc) {
            args.min_p = cli_float(arg, argv[++i]);
            args.min_p_set = true;
        } else if (std::strcmp(arg, "--typical-p") == 0 && i + 1 < argc) {
            args.typical_p = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--repeat-penalty") == 0 && i + 1 < argc) {
            args.repetition_penalty = cli_float(arg, argv[++i]);
            args.repetition_penalty_set = true;
        } else if (std::strcmp(arg, "--frequency-penalty") == 0 && i + 1 < argc) {
            args.frequency_penalty = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--presence-penalty") == 0 && i + 1 < argc) {
            args.presence_penalty = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--repeat-last-n") == 0 && i + 1 < argc) {
            args.repeat_last_n = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--dry-multiplier") == 0 && i + 1 < argc) {
            args.dry_multiplier = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--dry-base") == 0 && i + 1 < argc) {
            args.dry_base = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--dry-allowed-length") == 0 && i + 1 < argc) {
            args.dry_allowed_length = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--dry-penalty-last-n") == 0 && i + 1 < argc) {
            args.dry_penalty_last_n = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--mirostat") == 0 && i + 1 < argc) {
            args.mirostat = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--mirostat-tau") == 0 && i + 1 < argc) {
            args.mirostat_tau = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--mirostat-eta") == 0 && i + 1 < argc) {
            args.mirostat_eta = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--interactive") == 0) {
            args.interactive = true;
        } else if (std::strcmp(arg, "--kv-fp16") == 0) {
            // Force FP16 KV cache — opts out of the "auto" FP8 upgrade for
            // models that ship a kv_cache_quant_algo=FP8 hint.
            args.config_overrides.emplace_back("kv_cache.dtype=fp16");
        } else if (std::strcmp(arg, "--no-fp8-prefill") == 0) {
            args.config_overrides.emplace_back("attention.fp8_prefill=never");
        } else if (std::strcmp(arg, "--mtp-spec-decode") == 0 && i + 1 < argc) {
            args.mtp_spec_decode_k = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--prefill-fp8") == 0) {
            args.prefill_fp8 = true;
        } else if (std::strcmp(arg, "--token-trace") == 0) {
            args.token_trace = true;
        } else if (std::strcmp(arg, "--prefix-caching") == 0) {
            args.prefix_caching = true;
        } else if (std::strcmp(arg, "--streaming-kv") == 0) {
            args.streaming_kv = true;
        } else if (std::strcmp(arg, "--no-streaming-kv-auto") == 0) {
            args.no_streaming_kv_auto = true;
        } else if (std::strcmp(arg, "--stream-sinks") == 0 && i + 1 < argc) {
            args.streaming_sinks = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--stream-window") == 0 && i + 1 < argc) {
            args.streaming_window = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--stop") == 0 && i + 1 < argc) {
            if (args.stop_sequences.size() < kMaxStopSequences)
                args.stop_sequences.emplace_back(argv[++i]);
            else  // imp-server's cap and warning (handlers_chat_params.cpp)
                fprintf(stderr, "Warning: more than %zu --stop strings; ignoring '%s'\n", kMaxStopSequences,
                        argv[++i]);
        } else if (std::strcmp(arg, "--bench") == 0) {
            args.bench = true;
        } else if (std::strcmp(arg, "--bench-pp") == 0 && i + 1 < argc) {
            args.bench_pp = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--bench-reps") == 0 && i + 1 < argc) {
            args.bench_reps = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--bench-teacher-force") == 0) {
            args.bench_teacher_force = true;
        } else if (std::strcmp(arg, "--bench-prompt-file") == 0 && i + 1 < argc) {
            args.bench_prompt_file = argv[++i];
        } else if (std::strcmp(arg, "--image") == 0 && i + 1 < argc) {
            args.image_paths.emplace_back(argv[++i]);
        } else if (std::strcmp(arg, "--video-frames") == 0 && i + 1 < argc) {
            const std::string list = argv[++i];
            for (size_t s = 0; s <= list.size();) {
                const size_t e = std::min(list.find(',', s), list.size());
                if (e > s)
                    args.video_frames.push_back(list.substr(s, e - s));
                s = e + 1;
            }
        } else if (std::strcmp(arg, "--video-fps") == 0 && i + 1 < argc) {
            args.video_fps = cli_double(arg, argv[++i]);
        } else if (std::strcmp(arg, "--video-timestamps") == 0 && i + 1 < argc) {
            const std::string list = argv[++i];
            for (size_t s = 0; s <= list.size();) {
                const size_t e = std::min(list.find(',', s), list.size());
                if (e > s)
                    args.video_timestamps.push_back(cli_double(arg, list.substr(s, e - s).c_str()));
                s = e + 1;
            }
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg);
            print_usage(argv[0]);
            cli_exit(1);
        }
    }

    // --prompt-file resolves here so the rest of the tool only ever sees
    // args.prompt. A missing/unreadable file is an error, not an empty prompt
    // (an empty prompt would silently fall through to "No prompt provided").
    if (!args.prompt_file.empty()) {
        if (!args.prompt.empty()) {
            fprintf(stderr, "--prompt and --prompt-file are mutually exclusive\n");
            cli_exit(1);
        }
        FILE* f = std::fopen(args.prompt_file.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "--prompt-file: cannot open '%s'\n", args.prompt_file.c_str());
            cli_exit(1);
        }
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz < 0) {
            fprintf(stderr, "--prompt-file: cannot size '%s'\n", args.prompt_file.c_str());
            std::fclose(f);
            cli_exit(1);
        }
        args.prompt.resize(static_cast<size_t>(sz));
        const size_t got = sz > 0 ? std::fread(args.prompt.data(), 1, static_cast<size_t>(sz), f) : 0;
        std::fclose(f);
        if (got != static_cast<size_t>(sz)) {
            fprintf(stderr, "--prompt-file: short read on '%s' (%zu of %ld bytes)\n",
                    args.prompt_file.c_str(), got, sz);
            cli_exit(1);
        }
        if (args.prompt.empty()) {
            fprintf(stderr, "--prompt-file: '%s' is empty\n", args.prompt_file.c_str());
            cli_exit(1);
        }
    }

    return args;
}

// Bench/one-shot config pins, moved out of main() (file sat on the 800-line file-size
// ceiling). Pure move: only an explicit --set wins over a pin, so a stray imp.conf can't
// quietly redefine what tests/perf_baseline.json measures.
void apply_config_pins(imp::RuntimeConfig& runtime_cfg, const CliArgs& args) {
    // --perplexity is one request of a known length: commit its pool up front. At the default 25 % a
    // 1701-token corpus on a 430-block pool started at 100 blocks, needed 107, and the growth was refused
    // on a VRAM-saturated host-expert model (Qwen3.8-Flash-Next, 1297 MiB free against 1303 MiB kept).
    // An explicit --set kv_cache.growable_initial_pct=... still wins.
    if (!args.perplexity_file.empty() || !args.teacher_force_file.empty()) {
        bool pct_set = false;
        for (const auto& ov : args.config_overrides)
            if (ov.starts_with("kv_cache.growable_initial_pct"))
                pct_set = true;
        if (!pct_set)
            runtime_cfg.kv_cache->growable_initial_pct = 100;
    }
// Benchmark mode measures raw engine decode: MoE speculation would fold draft-acceptance
// luck + grouped-GEMM restart variance into the gated tg signal (dense spec stays as-is,
// measured neutral). An explicit --set speculative.moe=... still wins.
if (args.bench) {
    bool user_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("speculative.moe"))
            user_set = true;
    if (!user_set)
        runtime_cfg.speculative->moe = false;
    // The suffix drafter is NOT bench-neutral (frequency-voted adaptive drafts hit +170% tg128
    // on the bench prompt); pinned to the legacy scan so perf_baseline.json keeps raw-decode
    // semantics. An explicit --set speculative.suffix=... still wins.
    bool suffix_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("speculative.suffix="))
            suffix_set = true;
    if (!suffix_set)
        runtime_cfg.speculative->suffix = false;
    // Recurrent snapshots (hybrid prefix caching) are dead weight in the single-shot bench but
    // their eager buffers shift the MoE expert offload budget; pinned off so hybrid GGUF baselines
    // are unaffected. An explicit --set server.recurrent_snapshot_mb=... still wins.
    bool snap_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("server.recurrent_snapshot_mb"))
            snap_set = true;
    if (!snap_set)
        runtime_cfg.server.recurrent_snapshot_mb = 0;
    // Hybrid (GDN/SSM) verify would fold draft-acceptance luck into the
    // gated tg signal exactly like the moe pin above — keep the
    // canonical baseline raw-decode. An explicit --set wins.
    bool hybrid_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("speculative.hybrid"))
            hybrid_set = true;
    if (!hybrid_set)
        runtime_cfg.speculative->hybrid = false;
    // MTP auto (speculative.mtp_k=-1) would draft during the gated bench on any checkpoint
    // shipping a head, folding speculation into the raw-decode signal perf_baseline.json measures.
    // An explicit --set speculative.mtp_k=... still wins.
    bool mtp_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("speculative.mtp_k"))
            mtp_set = true;
    if (!mtp_set && runtime_cfg.speculative->mtp_k < 0)
        runtime_cfg.speculative->mtp_k = 0;
    // A real-text bench prompt repeats n-grams, so n-gram drafts would fold acceptance into tg.
    // An explicit --set speculative.ngram=... still wins.
    bool ngram_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("speculative.ngram="))
            ngram_set = true;
    if (!ngram_set && !args.bench_prompt_file.empty())
        runtime_cfg.speculative->ngram = false;
    // Graph-captured verify (#847) changes verify-step timing (and pads
    // chunks) — keep the canonical baseline on the eager verify path.
    // An explicit --set speculative.capture=… still wins.
    bool capture_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("speculative.capture"))
            capture_set = true;
    if (!capture_set)
        runtime_cfg.speculative->capture = false;
    // SWA-aware KV sizing changes the KV layout and forces spec verify
    // eager on SWA models — keep the canonical baseline on full-length
    // KV. An explicit --set kv_cache.swa_sizing=… still wins.
    bool swa_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("kv_cache.swa_sizing"))
            swa_set = true;
    if (!swa_set)
        runtime_cfg.kv_cache->swa_sizing = "off";
}
// One-shot runs (--prompt/--bench) never re-see a prefix: the process exits after a single
// generation, so prefix caching only costs hashing and blocks swa_sizing=auto KV savings on
// SWA models. Interactive mode keeps it. --prefix-caching or an explicit
// --set server.prefix_cache=... still wins.
if (!args.interactive && !args.prefix_caching) {
    bool pc_set = false;
    for (const auto& ov : args.config_overrides)
        if (ov.starts_with("server.prefix_cache"))
            pc_set = true;
    if (!pc_set)
        runtime_cfg.server.prefix_cache = false;
}
}
