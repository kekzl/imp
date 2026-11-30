#include "args.h"
#include "common/args_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

void print_server_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "\n"
            "Options:\n"
            "  --model <path>        Path to model file or HuggingFace repo ID (optional)\n"
            "                        or hf://<org>/<repo>[:<file>.gguf]: download into the HF\n"
            "                        cache first (HF_TOKEN for gated repos, cached runs offline)\n"
            "  --revision <rev>      HuggingFace model revision (branch, tag, or commit hash)\n"
            "  --config <path>       imp.conf path (default: ./imp.conf, ~/.config/imp/imp.conf)\n"
            "  --set <sec.key=val>   Override one imp.conf key (repeatable)\n"
            "  --host <addr>         Listen address (default: 127.0.0.1)\n"
            "  --port <n>            Listen port (default: 8080)\n"
            "  --max-tokens <n>      Default max tokens (default: the remaining context)\n"
            "  --max-batch <n>       Decode batch / KV+workspace sizing (default: 0 = auto)\n"
            "  --gpu-layers <n>      Layers on GPU, -1 = all (default: -1)\n"
            "  --chat-template <t>   auto, none, chatml, llama2, llama3, nemotron, gemma\n"
            "  --lora NAME=PATH      Load a PEFT LoRA adapter (repeatable); select per request via \"lora\" "
            "field\n"
            "  --lora-dir <dir>      POST /admin/lora/load reads only inside DIR (default: the models\n"
            "                        directory; neither = runtime loading refused)\n"
            "  --control-vector NAME=PATH  Load a llama.cpp control vector GGUF (repeatable); select per "
            "request\n"
            "                        via \"control_vector\": NAME or {\"name\": NAME, \"scale\": s}\n"
            "  --sae DIR             Load a Gemma Scope 2 SAE dir; per request \"sae_features\": N and\n"
            "                        \"sae_clamp\": {\"FEATURE\": value}\n"
            "  --no-cuda-graphs      Disable CUDA Graph capture for decode\n"
            "  --ssm-fp16            Use FP16 for SSM h_state\n"
            "  --kv-fp8              Use FP8 E4M3 KV cache (halves KV memory)\n"
            "  --kv-int8             Use INT8 KV cache with dp4a attention\n"
            "  --kv-int4             Use INT4 KV cache (quarters KV memory)\n"
            "  --kv-nvfp4            Use NVFP4 KV cache (quarters KV memory; FP4 + E4M3 scales)\n"
            "  --kv-mxfp4            Use MXFP4-KV cache (quarters KV memory; FP4 + UE8M0 scales)\n"
            "  --prefill-chunk-size <n> Max tokens per prefill chunk (0 = single-chunk, default: per-arch)\n"
            "  --min-kv-tokens <n>   Minimum KV capacity in tokens (default: auto)\n"
            "  --prefix-cache <path> Persist the prefix cache to this path across restarts\n"
            "  --decode-nvfp4        NVFP4 decode cache (additive: FP16 prefill + NVFP4 decode)\n"
            "  --decode-nvfp4-only   NVFP4 decode cache (replacement: saves VRAM, slower prefill)\n"
            "  --dual-path-quant     FP8 attention + NVFP4 FFN (higher quality attention, faster FFN)\n"
            "  --no-nvfp4            Disable NVFP4 decode cache (override auto-detection)\n"
            "  --mmproj <path>       Path to vision encoder GGUF (mmproj) for multimodal\n"
            "  --models-dir <path>   Directory to scan for .gguf models (auto-load on select)\n"
            "  --api-key <key>       Require Bearer token authentication (visible in ps; prefer\n"
            "                        --api-key-file or the IMP_API_KEY environment variable)\n"
            "  --api-key-file <path> Read the key from a file (trailing whitespace dropped)\n"
            "  --metrics-require-auth  Also gate /metrics behind --api-key\n"
            "  --allow-remote-images Fetch http(s) image_url from request bodies (default: off).\n"
            "                        Off, the server never connects anywhere a caller names.\n"
            "  --reasoning-format <f> deepseek (default) or none\n"
            "  --vram-budget <mb>    Hard per-process VRAM cap in MiB — size everything as if\n"
            "                        the GPU only had this much (multi-server on one GPU)\n"
            "  --think-budget <f>    Fraction of max_tokens for reasoning (default: 0.5, 0=disabled)\n"
            "  --max-concurrent <n>  Max simultaneous requests (default: 64, 0=unlimited)\n"
            "  --request-timeout <s> Per-request timeout in seconds (default: 1800, 0=unlimited)\n"
            "  --rate-limit <n>      Max requests/minute per IP (default: 0=unlimited)\n"
            "  --max-input-tokens <n> Reject prompts longer than n tokens with HTTP 400 (0=unlimited)\n"
            "  --max-queued-tokens <n> 429 when queued prompt tokens + this prompt exceed n (0=off)\n"
            "  --trusted-proxy <list> Comma-separated peer addresses whose X-Forwarded-For is\n"
            "                         believed for rate limiting (default: header ignored)\n"
            "  --cors-origins <list>  Comma-separated browser origins allowed cross-origin, '*' = any\n"
            "                         (default: none, same-origin only)\n"
            "  --allowed-hosts <list> Comma-separated Host names accepted besides loopback and the bind\n"
            "                         address, '*' = any (default: loopback bind = loopback only, else any)\n"
            "  --max-n <n>            Cap on `n` completions per request (default 8, 0=unlimited)\n"
            "  --max-batch-items <n>  Cap on rerank documents / embeddings input (default 512)\n"
            "  --max-logit-bias <n>   Cap on logit_bias entries per request (default 1024)\n"
            "  --max-images-per-request <n>  Cap on image parts per request, and on video parts (default 8,\n"
            "                         0=unlimited)\n"
            "  --max-video-frames-per-request <n>  Cap on video frames per request, all parts (default 768,\n"
            "                         0=unlimited)\n"
            "  --http-read-timeout <s>     Socket read timeout (default 60)\n"
            "  --http-write-timeout <s>    Socket write timeout (default 600)\n"
            "  --http-keep-alive-max <n>   Requests per connection (default 100)\n"
            "  --log-requests <path> Append per-request JSONL with prompt + response content\n"
            "  --idle-unload-seconds <s> Suspend (free the GPU) after s idle seconds; the next\n"
            "                        request resumes it (default 0 = off)\n"
            "  --responses-store-ttl <s>          Responses store=true lifetime (default 3600, 0=store off)\n"
            "  --responses-store-max-entries <n>  Responses store entry cap, LRU (default 1000)\n"
            "  --responses-store-max-mib <n>      Responses store byte cap in MiB, LRU (default 256)\n"
            "  --help                Show this help message\n",
            prog);
}

ServerArgs parse_server_args(int argc, char** argv) {
    ServerArgs args;
    std::string api_key_file;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        // Shared imp-cli/imp-server flags first (#1209): a tool must not be able
        // to shadow one with a divergent local handler.
        if (parse_common_flag(args, argc, argv, i))
            continue;

        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            print_server_usage(argv[0]);
            cli_exit(0);
        } else if (std::strcmp(arg, "--host") == 0 && i + 1 < argc) {
            args.host = argv[++i];
        } else if (std::strcmp(arg, "--port") == 0 && i + 1 < argc) {
            args.port = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-batch") == 0 && i + 1 < argc) {
            args.max_batch_size = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--lora") == 0 && i + 1 < argc) {
            std::string spec = argv[++i];
            size_t eq = spec.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                fprintf(stderr, "--lora expects NAME=PATH, got '%s'\n", spec.c_str());
                cli_exit(1);
            }
            args.loras.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
        } else if (std::strcmp(arg, "--control-vector") == 0 && i + 1 < argc) {
            std::string spec = argv[++i];
            size_t eq = spec.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                fprintf(stderr, "--control-vector expects NAME=PATH, got '%s'\n", spec.c_str());
                cli_exit(1);
            }
            args.control_vectors.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
        } else if (std::strcmp(arg, "--sae") == 0 && i + 1 < argc) {
            args.sae_dir = argv[++i];
        } else if (std::strcmp(arg, "--models-dir") == 0 && i + 1 < argc) {
            args.models_dir = argv[++i];
        } else if (std::strcmp(arg, "--api-key") == 0 && i + 1 < argc) {
            args.api_key = argv[++i];
        } else if (std::strcmp(arg, "--api-key-file") == 0 && i + 1 < argc) {
            api_key_file = argv[++i];
        } else if (std::strcmp(arg, "--metrics-require-auth") == 0) {
            args.metrics_require_auth = true;
        } else if (std::strcmp(arg, "--allow-remote-images") == 0) {
            args.allow_remote_images = true;
        } else if (std::strcmp(arg, "--reasoning-format") == 0 && i + 1 < argc) {
            args.reasoning_format = argv[++i];
        } else if (std::strcmp(arg, "--think-budget") == 0 && i + 1 < argc) {
            args.think_budget = cli_float(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-concurrent") == 0 && i + 1 < argc) {
            args.max_concurrent = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--request-timeout") == 0 && i + 1 < argc) {
            args.request_timeout = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--rate-limit") == 0 && i + 1 < argc) {
            args.rate_limit = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-input-tokens") == 0 && i + 1 < argc) {
            args.max_input_tokens = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-queued-tokens") == 0 && i + 1 < argc) {
            // Strict: a typo must not silently mean "off".
            const char* v = argv[++i];
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || n < 0) {
                fprintf(stderr, "--max-queued-tokens expects an integer >= 0, got '%s'\n", v);
                cli_exit(1);
            }
            args.max_queued_tokens = n;
        } else if (std::strcmp(arg, "--trusted-proxy") == 0 && i + 1 < argc) {
            args.trusted_proxies = argv[++i];
        } else if (std::strcmp(arg, "--cors-origins") == 0 && i + 1 < argc) {
            args.cors_origins = argv[++i];
        } else if (std::strcmp(arg, "--allowed-hosts") == 0 && i + 1 < argc) {
            args.allowed_hosts = argv[++i];
        } else if (std::strcmp(arg, "--lora-dir") == 0 && i + 1 < argc) {
            args.lora_dir = argv[++i];
        } else if (std::strcmp(arg, "--max-n") == 0 && i + 1 < argc) {
            args.max_n = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-batch-items") == 0 && i + 1 < argc) {
            args.max_batch_items = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-logit-bias") == 0 && i + 1 < argc) {
            args.max_logit_bias = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-images-per-request") == 0 && i + 1 < argc) {
            args.max_images = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--max-video-frames-per-request") == 0 && i + 1 < argc) {
            args.max_video_frames = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--http-read-timeout") == 0 && i + 1 < argc) {
            args.read_timeout = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--http-write-timeout") == 0 && i + 1 < argc) {
            args.write_timeout = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--http-keep-alive-max") == 0 && i + 1 < argc) {
            args.keep_alive_max = cli_int(arg, argv[++i]);
        } else if (std::strcmp(arg, "--prefix-cache") == 0 && i + 1 < argc) {
            args.prefix_cache_path = argv[++i];
        } else if (std::strcmp(arg, "--idle-unload-seconds") == 0 && i + 1 < argc) {
            // Strict: a typo must not silently mean "off".
            const char* v = argv[++i];
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 0 || n > 86400L * 365) {
                fprintf(stderr, "--idle-unload-seconds expects an integer >= 0, got '%s'\n", v);
                cli_exit(1);
            }
            args.idle_unload_seconds = static_cast<int>(n);
        } else if ((std::strcmp(arg, "--responses-store-ttl") == 0 ||
                    std::strcmp(arg, "--responses-store-max-entries") == 0 ||
                    std::strcmp(arg, "--responses-store-max-mib") == 0) &&
                   i + 1 < argc) {
            // Strict like --idle-unload-seconds: a typo must not silently disable the store.
            const char* v = argv[++i];
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 0 || n > 1000000000L) {
                fprintf(stderr, "%s expects an integer >= 0, got '%s'\n", arg, v);
                cli_exit(1);
            }
            if (std::strcmp(arg, "--responses-store-ttl") == 0)
                args.responses_store_ttl = static_cast<int>(n);
            else if (std::strcmp(arg, "--responses-store-max-entries") == 0)
                args.responses_store_max_entries = static_cast<int>(n);
            else
                args.responses_store_max_mib = static_cast<int>(n);
        } else if (std::strcmp(arg, "--log-requests") == 0 && i + 1 < argc) {
            args.log_requests_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg);
            print_server_usage(argv[0]);
            cli_exit(1);
        }
    }

    // S-12: argv is world-readable (ps, /proc/<pid>/cmdline); a file or IMP_API_KEY (environ is
    // owner-only, vLLM reads VLLM_API_KEY the same way) keeps the key off it. --api-key wins.
    if (args.api_key.empty() && !api_key_file.empty()) {
        std::ifstream f(api_key_file);
        std::string key((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        key.erase(key.find_last_not_of(" \t\r\n") + 1);
        if (!f.is_open() || key.empty()) {
            fprintf(stderr, "--api-key-file: cannot read a key from %s\n", api_key_file.c_str());
            cli_exit(1);
        }
        args.api_key = std::move(key);
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe): process start, before any thread exists
    if (const char* env = std::getenv("IMP_API_KEY"); args.api_key.empty() && env && *env)
        args.api_key = env;

    return args;
}
