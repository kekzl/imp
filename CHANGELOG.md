# Changelog

All notable changes since v0.6. Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.87.0] - 2027-01-02

### Added
- spec: the DFlash2 drafter drafts for 2 to 6 chats at once: Muse-Glimmer-1.5-30B 2 chats 171 -> 424 tok/s, 4 chats 321 -> 574 (#3783)

## [0.86.0] - 2027-01-02

### Added
- kv: Muse-Glimmer-1.5-30B + DFlash2 context 118000 -> 213760 tokens on 32 GB (window KV is now the default beside the drafter too) (#3779)
- kv: 32 chats and the full context at once: Muse-Glimmer-1.5-30B + DFlash2 keeps 262144 tokens and serves 32 chats at 1387 tok/s (549 with 8 slots), memory of unused slots goes to the context (#3780, #3781)

## [0.85.4] - 2027-01-02

### Changed
- spec: Muse-Glimmer-1.5-30B code rewrite at 80k context 440 -> 677 tok/s (one K/V walk for all rows of an n-gram verify) (#3773)
- spec: n-gram drafts go on behind a difference: Muse-Glimmer-1.5-30B table edit 215 -> 547 tok/s, rename 1086 -> 1558 (#3774)
- attention: Muse-Glimmer-1.5-30B on NVFP4 KV at 80k context 80.0 -> 92.6 tok/s (tensor-core decode serves up to 16 Q heads per KV head) (#3775)
- gates: verify-fast 442 -> 251 s (Qwen4 loads 3 times instead of 6, no test runs twice), no preflight at commit (#3776)
- spec: Muse-Glimmer-1.5-30B + DFlash2 file edits 627 -> 1810 tok/s, at 100k context 207 -> 1487 (n-gram copies beside the drafter, one K/V walk for the draft tree) (#3777)

## [0.85.3] - 2027-01-01

### Added
- kv: Muse-Glimmer-1.5-30B context 131072 -> 262144 on the same VRAM (window layers keep their window only) (#3771)

### Changed
- attention: Muse-Glimmer-1.5-30B at 76k context 64.6 -> 88.6 tok/s, n-gram code rewrite 125.5 -> 196.6 (F16 paged decode serves GQA ratio 16) (#3769)

### Fixed
- server: tool_choice "none" keeps the tools in the prompt: Muse side request on a 67k chat 7.78 -> 0.23 s (#3770)

### Internal
- readme: link the author's training site (#3768)
- 23 unused scripts, 2 uncalled functions and 2 no-op make targets removed; smoke test ran 0 attention tests, now 35 (#3767)

## [0.85.2] - 2026-12-31

### Changed
- deps: Bump the docker group across 3 directories with 2 updates (#3757)
- deps: PCRE2 10.49 -> 10.50 (out-of-bounds write in pcre2_match reachable through client regex patterns), CMake 4.5.1 -> 4.5.2 (#3763)
- deps: cpp-httplib v0.70.0 -> v0.73.0 (idle keep-alive connections no longer hold a server thread: 14 connections on 9 threads, slowest first answer 5106 ms -> 1 ms) (#3764)

### Internal
- roofline: remove the plot command, the regression check needs no Python packages (#3762)

## [0.85.1] - 2026-12-29

### Fixed
- spec: a block drafter of another model is skipped with a warning, the server starts without it (#3760)

## [0.85.0] - 2026-12-29

### Changed
- spec: block drafters draft inside a budgeted think block (Muse-Glimmer-1.5-30B + DFlash2 115 -> 190 tok/s over 8 thinking chats, Qwen4-35B-A3B arithmetic 438 -> 602) (#3751)
- spec: the W4A16 verify LM head reads its weights once for up to 32 rows (Muse-Glimmer-1.5-30B + DFlash2 196 -> 211 tok/s over 8 thinking chats) (#3752)
- spec: a drafter give-up without a plain price pauses 32 tokens, not 128 (#3753)
- spec: DFlash2 verifies a 31-node draft tree (Muse-Glimmer-1.5-30B 211 -> 267 tok/s over 8 thinking chats) (#3754)
- spec: sampled requests verify the DFlash2 draft tree (Muse-Glimmer-1.5-30B 188 -> 258 tok/s at temperature 0.7) (#3755)
- deps: Bump grafana/grafana (#3758)
- spec: DFlash2 on Qwen4-35B-A3B verifies only likely drafts (300 -> 345 tok/s over 8 thinking chats) (#3756)

## [0.84.0] - 2026-12-25

### Changed
- remove code nothing in the product calls: kernel residual_add_rmsnorm, KVCacheManager::register_partial_block, a streaming helper and 6 fields that were written but never read (#3746)
- constraint: PreambleGate keeps 3 of 5 states: the non-strict tool mode, its token budget and the closing tags of all dialects had no caller left (-313 lines) (#3749)

### Fixed
- server: Qwen3.6 and Qwen4 enforce a strict tool when the request also has a non-strict one (it ran unconstrained), except beside a tool with undeclared parameters (#3739)
- server: a small server.model_swap_drain_ms (0 or a few ms) no longer stops a --lora start, answers every /admin/lora/load with 503 or leaves a resume half done (#3741)
- server: /v1/rerank refuses a query + document above --max-input-tokens (it scored them), /v1/embeddings checks the size before tokenizing; an embedding path no request reached is deleted (#3742)
- config: attention.fmha_fa2=true or auto turns FA2 on (it turned it off), gemm.fp8_attn_proj=true and kv_cache.swa_sizing are checked; a typo in an auto/on/off key keeps the old value instead of off (#3743)
- server: a strict tool no longer drops the response_format of the same request, the JSON answer follows its schema again; two whole-reply constraints are a 400, unenforced strict logs a WARN (#3740)
- server: an optional request field of the wrong type is a 400 naming it, "enable_thinking": "false" no longer lets the model reason with 200; add_generation_prompt false without continue_final_message is a 400 (#3744)
- server: tools beside response_format JSON follow vLLM: no free text before the JSON; without a strict tool the reply is always the JSON and no tool is called, with one it is tool calls or the JSON (#3745)
- server: max_seq_len and is_think_model are atomics: /v1/models, /props, embeddings, rerank, score and decide read them while a model swap could write them (#3747)
- server: embeddings, rerank, score, decide, tokenize and detokenize log a WARN for request fields they do not read (e.g. input_type), as the generation routes do (#3748)

## [0.83.0] - 2026-12-24

### Added
- quant: gemm.fp8_ssm_proj=false decodes the 16-bit recurrent weights at checkpoint precision (Nemotron-3-Nano perplexity 8.8750 -> 8.8388, Qwen4-35B 4.4384 -> 4.4118 with the other copies off) (#3732)

### Fixed
- bench: the vLLM release bar fails when vLLM never started (it passed with 0 models compared), and vLLM starts beside a 2.6 GiB desktop (#3730)
- quant: Nemotron-3-Nano serves an 8-bit instead of a 4-bit LM head (perplexity 9.31 -> 8.94, vLLM 8.88 to 8.93), Gemma-4-26B decodes 2 % faster (#3731)
- loader: a checkpoint that declares 16-bit activations (Qwen3.8-27B) logs a warning that prompts run at 4-bit ones (perplexity 4.5392, vLLM 4.4739) (#3735)
- server: --lora, --control-vector, --sae and /admin/resume load adapters with the worker parked, 2 threads no longer share the engine (Qwen4 warm-up) (#3736)
- api: a strict tool whose schema imp cannot enforce is a 400 instead of running unconstrained, and the 4 sampling values of ImpConfig apply to C API calls without params (#3737)

### Internal
- bench: imp's lead over vLLM without its reduced-precision decode copies: 11 to 54 % instead of 29 to 85 % (8 models), and the 1.5 % prompt perplexity gap of Qwen3.8-27B (#3733)
- gates: the required GPU gate no longer compares speed (opt-in with --perf), 5 unreferenced acceptance scripts removed (#3734)

## [0.82.0] - 2026-12-24

### Changed
- kv: Kimi-Linear-48B-A3B-NVFP4 keeps MLA latents in the KV pool, 8 streams 565 -> 766 tok/s, context 18716 -> 50646 tokens (#3692)
- mtp: mtp_forward.cu (1471 code lines) splits into mtp_kernels.cu and three host files, two duplicate kernels gone (#3695)
- server,model: 11 copied helpers have one definition, a model directory named *vision* or *audio* no longer hides unread-key warnings (#3696)
- exec,compute: router kernel only its test ran is gone, one side stream serves both L2 prefetches, the attention output gate is bounds-checked (#3697)
- spec: DSpark and DFlash2 share one block-input and one store-and-attend path, tokens equal to main on 2 drafters (#3699)
- exec: one mode-2 KV reserve, one SfAtom coverage test and one UTF-8 encoder instead of 2, 2 and 5, dead code out (-196 lines) (#3703)
- kv: remove the LRU list of live sequences (evict_lru had no caller outside 3 unit tests, 6 places kept the list current) (#3709)

### Fixed
- exec: the engine arena is planned for the prefill chunk the executor runs, Kimi-Linear reserves 405 instead of 282 MiB (#3698)
- vram: the expert placement charges the block drafter, Qwen4-35B-A3B + DFlash2 at 8192 tokens serves instead of refusing every request (#3700)
- vram: the expert cache leaves room for the resident experts' SfAtom scales, Kimi-Linear with a split placement serves at 324 tok/s instead of refusing (#3701)
- server: "stop": "" no longer ends /v1/completions after 1 token, and 6 rules written twice across the endpoints are one (#3702)
- kv: an aborted prefill gives its KV blocks back, and idle pins no longer cancel the only running answer on a full pool (#3704)
- config: imp.conf.reference no longer sets moe.expert_cache_budget_pct to 15 (default 0 = auto, 55 % on host-resident experts), and a test holds all its values to the defaults (#3705)
- exec: the engine arena plans the sparse attention scratch (0.49 MiB at 16384 tokens), and a phase that carves past the shared workspace throws instead of overwriting (#3706)
- server: a matched stop string ends the row in the engine (0.11 s instead of up to 26 s of decoding nobody reads), and requests queued at a device fault are answered at once (#3707)
- spec: a stop inside an accepted MTP draft saves the state of its last token, not of an earlier row (next turn off in 10 of 24 cases, now 1), and 4 more prefix-cache entries match their tokens (#3708)
- server: Gemma-4 streams its thought as reasoning instead of as the answer (1136 of 1136 characters), and stop sequences cut the answer only, also in short replies with tools (#3710)
- server: stop strings on /v1/completions skip the think block (35 tokens and an empty text became the answer), and 5 more stream vs non-stream differences are gone (#3711)
- kv: cfg_scale requests no longer block the server (6 requests on 2 seats: no answer in 40 s, now 0.4 s), and a hybrid no longer restores another LoRA adapter's state (992 tokens) (#3712)
- server: a 60-byte JSON schema no longer crashes the server (anyOf that refers to itself, exit 139), and GBNF repetitions run past 126 characters (#3713)
- server: an embedding encoder (nomic-bert) no longer crashes the server at load or on a chat request, and shutdown keeps its drain budget (3.5 s instead of 31 s at 3 s) (#3714)
- server: JSON output can hold line breaks, tabs and backslashes (code in a JSON string ended after its first line), and enum, pattern and maxLength no longer produce invalid JSON (#3715)
- server: a tool argument may quote <tool_call> (the non-stream reply lost the call), and a call closed with a second <tool_call> no longer loses the next one (1 of 2 calls) (#3716)
- memory: Qwen4 serves requests when the desktop holds ~3 GiB of VRAM (3 of 9 loads kept 3.3 GiB of duplicate weights and admitted none) (#3718)
- server: DRY works without another penalty (it changed 0 characters before), seeds from 2^31 up repeat, and 8 kinds of wrong request fields answer 400 instead of being skipped (#3717)
- gates: a server that answers no request no longer passes two GPU gates (0 of 20 requests read as clean), and a game started mid-run stops the run as "not measured" (#3719)
- server: a stop string inside a tool argument no longer loses the call, "Human rights" at a line start no longer ends the reply, and /v1/responses reads tool outputs given as content parts (#3720)
- memory: a prompt cancelled while it is read no longer overwrites another chat's restored prefix (the host-tier restore did not wait for the GPU), and cache pins hold the copy a lookup finds (#3721)
- model: a truncated or contradictory checkpoint is refused at load (it answered with garbage or killed the process), and an unused sliding window no longer cuts the context (#3722)
- model: Qwen4 MTP keeps its speed after the first start (the warm weight cache restored 7 wrong weights, 1.2 % instead of 62.7 % of the drafts were accepted) (#3723)
- model: hf:// downloads the tokenizer and chat template of Qwen4 (it ran with another model's word split and no template), and Llama-2 style tokenizers merge by rank (#3724)
- runtime: Qwen4 greedy answers no longer depend on the free VRAM at start (13 of 20 differed with 24 instead of 32 slots, now 0) (#3725)
- model: an assistant prefill like "<" continues the reply (it was cut inside the end marker), and 3 more template and tokenizer differences to HF (#3727)
- verify: verify.sh honours all its variables in the container (3 were dropped, so IMP_VERIFY_SKIP_QWEN4=1 still ran the Qwen4 gates), and the unused bench_gate.sh is gone (#3728)

### Internal
- perf: the performance pins match today's speed again (a 16 % slower Qwen3-8B decode still passed), and a slow server run is repeated before it fails (#3726)

## [0.81.0] - 2026-12-22

### Added
- server: tool requests keep the thinking default as vLLM does, only a forced call turns it off (Qwen4-35B-A3B-NVFP4 two-sentence question with tools: answered instead of a web_search call, first byte 116.0 -> 20.4 ms) (#3652)
- diagnostics: decode_logits_verify runs teacher-forced rows through the speculative verify, so decode_gate.sh scores MTP rows against plain (Qwen4-35B-A3B-NVFP4 mtp_k=2 39 of 39 rows bit-equal to plain, 1 of 39 before #3672) (#3673)
- model: Muse Glimmer 1.5 text model with chat and tool calls (Muse-Glimmer-1.5-30B-NVFP4 PPL 5.9329 vs 5.8755 in the CPU reference, 91.5 tok/s) (#3677)
- webui: new chat UI with kept answer versions, message queue, search across chats, file attachments, HTML preview and speculation readouts; a continued streamed answer keeps its first space (#3679)
- vision: Muse-Glimmer-1.5-30B reads images (sight check 8/8, mean row cosine 0.9969-0.9999 vs the FP32 reference on 5 pictures) (#3681)
- spec: Muse-Glimmer-1.5-30B drafts with its DFlash2 checkpoint, 99.1 -> 125.4 tok/s over 12 chats (code 160, prose unchanged) (#3688)

### Changed
- deps: Bump the github-actions group with 3 updates (#3645)
- deps: Bump the docker-compose group with 2 updates (#3646)
- CUDA 13.5.0 -> 13.5.1 (nvcc V13.5.37 -> V13.5.79, cuBLASLt 13.10.0.20 -> 13.11.0.59; decode 289.1 tok/s vs baseline 283.6, register pins unchanged) (#3647)
- spec: DFlash2 drafts beside other requests, no batch-1 clamp (Qwen4-35B-A3B-NVFP4 1 stream 355.9 -> 373.1 tok/s, c4 unchanged) (#3649)
- vision: Qwen3-VL-family image encoder runs attention as one f32-accumulated FA2 call (Qwen4-35B-A3B-NVFP4 1440x900 image TTFT 143.7 -> 111.3 ms, 768x768 75.3 -> 59.2 ms) (#3654)
- vision: Qwen image patchify through a per-channel lookup table and FA2 at head width 80 (Qwen4-35B-A3B-NVFP4 1440x900 image TTFT 117.3 -> 96.7 ms, 768x768 63.2 -> 54.4 ms) (#3655)
- qwen4: MoE resolve by rank, GDN input L2 prefetch and a screened exact FP8 LM head (Qwen4-35B-A3B-NVFP4 1 stream 299.2 -> 317.4 tok/s, bit-identical) (#3660)
- mtp: the verify step reads per-row-scaled FP8 weights once for 2-4 rows and the MTP router runs on 32 blocks (Qwen4-35B-A3B-NVFP4 mtp_k=2 293.7 -> 344.1 tok/s, bit-identical) (#3662)
- memory: the expert-cache regrow takes a shortfall to full coverage from its tail margin (Qwen4-35B-A3B-NVFP4 mtp_k=2 346.0 -> 361.9 tok/s, 754 -> 768 slots, bit-identical) (#3663)
- moe: host-expert decode rows route without the sort, permute and imbalance launches (Qwen4-35B-A3B-NVFP4 mtp_k=2 363.5 -> 373.7 tok/s, bit-identical) (#3664)
- mtp: the lone verify's adaptive chain depth stops shedding at 2 drafts (Qwen4-35B-A3B-NVFP4 mtp_k=3 365.9 -> 404.8 tok/s) (#3665)
- deps: Bump the github-actions group with 3 updates (#3666)
- deps: Bump the docker-compose group with 2 updates (#3667)
- hc: spec-verify hc_read, up-mix and PLE projections run the M=1 step's kernels per row, each row bit-identical (Qwen4-35B-A3B-NVFP4 mtp_k=2 cycle 6.28 -> 6.14 ms) (#3670)
- gdn: spec-verify rows take the FP8 input pack and the fused out-projection residual of the M=1 step, each row bit-identical (Qwen4-35B-A3B-NVFP4 mtp_k=2 cycle 6.28 -> 6.21 ms) (#3668)
- mtp: the verify cycle drops its state copies, the top-k launch and the draft wait (Qwen4-35B-A3B-NVFP4 mtp_k=2 351.1 -> 374.6 tok/s over 20 prompts, bit-identical) (#3675)
- mtp: Qwen4-35B-A3B with speculative.mtp_k=2 drafts sampled requests and stops only past noise (24 chats x 512 tokens: greedy 379.4 -> 400.9, sampled 303.0 -> 396.9 tok/s, greedy text equal to plain) (#3674)
- decode: Qwen4-35B-A3B mtp_k=2 reads the hyper-connection weights once for all verify rows (426.5 tok/s on a quiet host, plain 319.1), dense NVFP4 layers prefetch into L2 (Muse-Glimmer-1.5-30B 86.9 -> 92.3 tok/s), bit-identical (#3678)
- decode: dense NVFP4 batches decode faster (Muse-Glimmer-1.5-30B 4 streams 280.4 -> 333.3 tok/s, Qwen3-8B 1047.8 -> 1125.6), W4A16 q, k, v in one launch, L2 prefetch for 2 to 32 rows (#3682)
- mtp: Qwen3.8-27B verifies MTP drafts for up to 8 parallel requests, was 4 (5 streams 404.5 -> 651 tok/s, 8 streams 632 -> 836) (#3683)
- decode: Nemotron-3-Nano-30B-A3B-NVFP4 at 2 streams 549.8 -> 710.6 tok/s (1 stream 501 -> 515, 32 streams 2840 -> 3090), LFM2.5-24B 2 streams 662 -> 787, Gemma-4-26B 399 -> 455 (#3684)
- decode: Qwen4-35B-A3B-NVFP4 at 2 streams 409 -> 481 tok/s, 3 streams 558 -> 621, mtp_k=2 340 -> 348 (#3687)
- decode: Nemotron-3-Nano-30B-A3B-NVFP4 at 2 streams 711 -> 752 tok/s, 3 streams 890 -> 928, 4 streams 1026 -> 1078 (#3691)

### Fixed
- server: tool requests with enable_thinking=false stream from the first word (Qwen4-35B-A3B-NVFP4 tool-result turn first byte 227.1 -> 27.0 ms) (#3650)
- runtime: one-row decode on PLE n-gram models no longer pipelines on stale n-gram rows (Qwen4-35B-A3B-NVFP4 greedy pipelined vs per-step: 3 of 3 thinking replies differed, now 0; 296.3 tok/s, was 295.2) (#3651)
- memory: the PLE device n-gram copy pins its 19.1 GiB in 64 MiB chunks and server_bench waits for /ready (Qwen4-35B-A3B-NVFP4 c8 x 128 over 6 starts 581.49-850.50 -> 1094.02-1102.26 tok/s, flip burst 466.7 -> 817.2) (#3659)
- loader: a dropped PLE n-gram shard logs as read by NGramTable, not "MTP/vision-only and unused"; the MTP sweep waits for /ready (Qwen4-35B-A3B-NVFP4 2026-12-07 MTP head k=1 acceptance 83.1 %, 285 vs 318 tok/s plain) (#3661)
- moe: spec-verify router and F16 shared-expert rows equal the M=1 step bitwise in one weight pass (Qwen4-35B-A3B-NVFP4 mtp_k=2 cycle 6.28 -> 6.28 ms) (#3669)
- spec: MTP verify rows take the batch-1 step's attention split plan and round the BF16 GDN state per row (Qwen4-35B-A3B-NVFP4 mtp_k=2 greedy == plain md5, 3 prompts x 512 tokens) (#3672)
- plan: Kimi-Linear-48B-A3B serves 8 requests with 18748 tokens of context (was 1 and 4096), 8 streams 363 -> 525 tok/s (#3689)
- tools: tokenizer parity check builds again and reads /srv/models, Qwen4 and Ling-3.0 (#3690)
- perf: Qwen3-8B-NVFP4 decodes 288 -> 310 tok/s at 1 stream, Qwen3-14B 165 -> 175: the screened LM head (#3660) only serves heads up to 2048 wide (#3694)

### Internal
- Build, PTX fallback and Sanitizers run on the CUDA 13.5.1 imp-ci image (nvcc V13.5.79, cuBLASLt 13.11.0.59, digest 4cb16c36) (#3648)
- verify: verify-fast checks Qwen4 answers and decode paths (the #3601 one-row bug and a stale pipeline token feed both red, main green) (#3653)
- stale Qwen4 rows corrected, Qwen3.8-era standing position and two done plans archived (ROADMAP standing position 2026-09 -> 2026-12-05/06, 24 drifted citations fixed) (#3656)
- goal: north star moves from Qwen3-14B Q6_K (GGUF legacy, 149.47 tok/s) to Qwen4-35B-A3B-NVFP4 1-stream decode (300.3 tok/s, target 400) (#3657)
- perf: verify-north-star gates Qwen4-35B-A3B-NVFP4 (tg128 290.04, pp512 21928.18 tok/s; was Qwen3-14B-NVFP4 tg128 170.88) (#3658)
- gpu-gates: local GPU gates post commit status gpu-gates on the PR head, CI posts it for non-GPU diffs (#3671)
- agents: stale paths, config keys and gate rules in 16 agent files match the tree (PTX survey on CUDA 13.5.1: 0 of 247 rows flipped) (#3676)
- perf: Muse-Glimmer-1.5-30B-NVFP4 decodes 98.6 tok/s on a quiet host (dense L2 prefetch off 93.4), a finer QKV grid is refuted (#3680)
- config: speculative.token_recycling and speculative.ngram_corpus stay (their 2026-12-31 expiry would have turned the config gate red on 2027-01-01) (#3685)
- the build has 0 compiler warnings (was 10), two tool-call tests fail on a REASONING segment instead of ignoring it (#3686)

## [0.80.1] - 2026-12-13

### Changed
- spec: DFlash2 drafter on Qwen4-35B-A3B hands slow verify windows back to plain decode and keeps its context across the burst (4602-token prompt 244.4 -> 270.2 tok/s, plain 287.7) (#3642)
- qwen4: Qwen4-35B-A3B single-stream decode 291.0 -> 300.3 tok/s (RTX 5090, NVFP4): the hyper-connection read prefetches the next kernel's weights into L2, outputs bit-identical (#3643)

## [0.80.0] - 2026-12-09

### Added
- memory: flex recurrent slots: a long-context auto batch plans 8 SSM/GDN slots and serves the rest from VRAM the KV pool has not grown into (Qwen4-35B-A3B defaults, 32 GB: 8 -> 32 slots, c=32 1118.4 -> 3070.2 tok/s, TTFT p50 6439 -> 66 ms, auto context 800208 -> 759792) (#3637)
- spec: DFlash2 block drafter for Qwen4-35B-A3B (speculative.dspark_model, greedy 264 -> 396 tok/s over 3 chats, 4500-token generation 268.1 -> 474.5) (#3638)
- spec: sampled requests draft with the DFlash2 block drafter on Qwen4-35B-A3B (T 0.7 / 1.0 over 6 chats 273 -> 396 tok/s; coin P(H) t=+1.06 / -0.13 against plain decode) (#3640)

### Internal
- perf-log: DFlash2 verify on Qwen4, two levers refuted (grouped A4 expert GEMM 3.60 vs 3.78 tok/verify and code 343.3 vs 473.5 tok/s, 3-draft chunks step 9.4 -> 8.6 ms) (#3639)

## [0.79.1] - 2026-12-08

### Changed
- exec: the gated-residual handshake is HcWriteLedger: every hc_read, hc_write and MoE-tail fold checks the block owes exactly one hc_write (IMP_CHECK; was a bare bool with 0 tests), Qwen4-35B-A3B single-stream greedy bit-identical to v0.79.0 [BACKLOG-B-182] (#3632)
- compute: fp8_proj cp.async and cluster kernels share one stage loop (fp8_proj_ring_loop, -62 lines), SASS instruction counts unchanged, projection sweep mean -0.13 % over 72 cases [BACKLOG-B-184] (#3633)

### Fixed
- runtime: a decode-pipeline row steps synced through the post-`</think>` grace window, so the token after the answer no longer draws with `<|im_end|>` banned (Qwen4-35B-A3B T 0.7 replay: 27 of 80 replies ran on past "3", e.g. `3<tool_call>`, now 0 of 80); a spec-verify chunk ends where the stop mask flips (#3635)

### Internal
- roadmap: B-183 closes kept (0 fallback WARNs over 8 local models), done rows B-179 .. B-181 and B-183 move to the ledger archive, open backlog 8 -> 4 rows (all BLOCKED on a missing checkpoint) (#3634)

## [0.79.0] - 2026-12-08

### Added
- server: Anthropic tool strict: true on /v1/messages engages the strict tool-call FSM, as OpenAI function.strict does (was dropped) (#3608)
- server: the per-request summary line logs queue and prefill apart plus the caller's X-Request-Id on chat, messages and responses (was ttft and cached only, client id on the chat entry line only) (#3627)

### Changed
- exec: hc_read_decode stages up to 4 weight rows per block (65 instead of 260 blocks): Qwen4-35B-A3B 1 stream 255.4-256.1 -> 266.5-267.2 tok/s, 7.05 -> 5.21 us per call at 2 rows (#3575)
- moe: host-expert decode stages inline when the expert cache holds >= half a layer's keys (one GEMV pass, no miss pass or prefetch): Qwen4-35B-A3B 1 stream 267.1 -> 277.0 tok/s, 8 streams 970-976 -> 1046-1048 tok/s (#3576)
- moe: host-expert decode runs gate and up in one pair launch below a wave (bit-identical): Qwen4-35B-A3B 1 stream 277.0-277.3 -> 281.3-281.5 tok/s, Flash-Next 106.0 -> 107.0-107.6 (#3577)
- moe: MoE top-k in one warp with the block form's tie order, resolve kernel skips the stamp copy without a miss: Qwen4-35B-A3B 8 / 32 streams 1045-1046 -> 1095-1098 / 2998-3057 -> 3107-3151 tok/s, 1 stream 281.5 -> 283.5 (#3578)
- exec: the MoE block hc_write folds into the next layer hc_read norm kernel (bit-identical): Qwen4-35B-A3B 60k-token TTFT 2792-2793 -> 2743-2751 ms, hc_write kernels 640 -> 32 per 2 x 58k prefill (#3581)
- moe: host-expert decode rows run weighted sum, both adds and hc_write in one moe_post_fused launch (bit-identical): Qwen4-35B-A3B 1 stream 283.3 -> 288.5 tok/s, 32 streams 3066-3113 -> 3173-3207 (#3582)
- gdn: prefill conv1d + SiLU runs 2 channels x 16 tokens per thread with the window in registers (bit-identical): Qwen4-35B-A3B 56k-token prompt conv 394.9 -> 270.1 us per call, forward 2737.7 -> 2706.5 ms (#3584)
- gdn: RMSNormGated runs one warp per (token, head) with the block tree pairs (bit-identical): Qwen4-35B-A3B 56k-token prompt 241.4 -> 122.4 us per call, 50.69 -> 25.70 ms per forward (#3585)
- moe: Gemma-4 decode router runs norm + 1/sqrt(d) in one register-form kernel and a pipelined gate GEMV (bit-identical): Gemma-4-26B-A4B 1 stream step 3668 -> 3516 us, 274.1 -> 285.7 tok/s under nsys (#3589)
- moe: top-k gating runs one warp per row up to 256 experts with the block softmax tree (bit-identical): Gemma-4-26B-A4B 1 stream 5.02 -> 3.78 us per layer, step 3668 -> 3626 us (#3590)
- moe: FP16-input router GEMV issues 8 loads ahead and launches under PDL (bit-identical): Nemotron-3-Nano-30B-A3B 1 stream step 2328 -> 2301 us, 428.8 -> 433.7 tok/s under nsys (#3593)
- ssm: Mamba2 decode runs conv1d + SiLU in one launch and the register scan under PDL (bit-identical): Nemotron-3-Nano-30B-A3B 1 stream step 2327 -> 2270 us, 428.9 -> 439.2 tok/s under nsys (#3594)
- graph: post-decode step scans the stop ids with one thread per id: Nemotron-3-Nano-30B-A3B 1 stream 61.8 -> 5.0 us per step, 427.6-428.8 -> 436.8 tok/s under nsys (#3592)
- ssm: Mamba2 group RMSNorm runs in registers with 2 barriers instead of 9 and under PDL (bit-identical): Nemotron-3-Nano-30B-A3B 1 stream step 2301 -> 2267 us, 432.8 -> 439.2 tok/s under nsys (#3595)
- ssm: Mamba2 block adds its output into h in place, two memcpy nodes per layer fewer (bit-identical): Nemotron-3-Nano-30B-A3B 1 stream step 2192 -> 2111 us, 452.8 -> 469.8 tok/s under nsys (#3596)
- recurrent: LFM2 short-conv and Kimi-Linear KDA blocks add their output into h in place (bit-identical): LFM2.5-24B-A2B 1 stream step 1934 -> 1844 us, 516 -> 541 tok/s under nsys (#3597)
- moe: the expert cache resolve kernel routes sigmoid + score-bias rows and applies the weight scale (bit-identical): Kimi-Linear-48B-A3B 1 stream step 2711 -> 2635 us, 368.8 -> 377.9 tok/s under nsys (#3598)
- norm: rmsnorm_quantize_q8_1 keeps x and the weights in compile-time-indexed registers, weights before the PDL wait (bit-identical) (#3599)
- attention: MLA decode rows and Gemma-4 K=V layers leave no memcpy nodes in the decode graph (bit-identical): Kimi-Linear-48B-A3B 1 stream step 2615 -> 2596 us, idle 168 -> 149 us (#3600)
- runtime: one-row decode pipelines on PLE n-gram models instead of one synced graph per token (bit-identical): Qwen4-35B-A3B 1 stream step 3438 -> 3421 us, 290.6 -> 291.8 tok/s (#3601)
- moe: router GEMV keeps the weight row in registers before the PDL wait on 2-warp blocks (bit-identical): Nemotron-3-Nano-30B-A3B 1 stream step 2072 -> 2033 us, 479.0 -> 487.6 tok/s (#3602)
- moe: FP32-input router GEMV runs the register kernel too (bit-identical): Gemma-4-26B-A4B 1 stream step 3445 -> 3417 us, 289.6 -> 292.2 tok/s (#3603)
- gemv: NVFP4 KPAR and FP16 decode GEMVs trigger their dependent right after the PDL wait (bit-identical): Kimi-Linear-48B-A3B 1 stream step 2589 -> 2562 us, 384.1 -> 388.2 tok/s (#3604)
- recurrent: KDA q / k / v projections write the conv input directly at one row, 60 memcpy nodes per step fewer (bit-identical): Kimi-Linear-48B-A3B 1 stream step 2575 -> 2496 us, 386.5 -> 398.6 tok/s (#3605)
- deps: Bump the docker group across 3 directories with 2 updates (#3574)
- server: the non-streaming chat response builder moves to handlers_chat_nonstream.cpp: handlers_chat_core.cpp 800 -> 524 code LOC (hard limit 800), bodies verbatim (#3618)
- server: tool_choice is parsed in one place (parse_tool_choice, was 8 + 5 sites), an unknown tool_choice string is a 400 (ran as "auto"), the dead gemma_native_tool_call flag leaves the forced path, the engine checks the strict gate against the server's envelope [BACKLOG-B-179] (#3623)
- mtp: the Qwen4-Exp MTP head reads its hyper-connections with the two fused decode kernels the target uses (hc_read_decode + hc_up_mix_decode, bit-identical), 2 launches instead of 5-7 per read, 3 reads per draft token (#3624)

### Fixed
- server: /health mtp_head_hint names the reason speculative.mtp_k=auto declined the head: Qwen4-35B-A3B read "not a GDN hybrid", the decline is the qwen4_exp rule (k=2 neutral, 230-244 vs 233-239 tok/s) (#3573)
- constraints: strict optional tool calls leave free text unmasked until the opener: a `{` / `[` in prose or a spent 512 / 8192-token budget no longer ends the reply (Qwen4 cut at "  :root{") (#3609)
- constraints: JSON schema, regex and grammar constraints no longer mask an open think block at 8192 tokens: Qwen4 json_schema + enable_thinking reasoned 8217 tokens into an empty answer, now 22147 / 24577 tokens and valid JSON (#3610)
- server: request fields the dialect converters dropped silently now map or 400: Anthropic output_config.format constrains the reply, typed Anthropic tools and chat custom tools are a 400, Responses reasoning.effort xhigh sets think budget 0.9 (was the 0.5 default) (#3613)
- tools: tool_choice "required" and named calls are enforced for tools without parameters: get_time on Qwen4 went 0/12 -> 12/12 tool calls (was a prose answer with 200) (#3611)
- server: /v1/chat/completions answers a tool_choice of type allowed_tools or custom with 400, as /v1/responses does: it ran as auto, Qwen4 allowed_tools mode required gave 0/3 tool calls at 200 (#3612)
- tools: a named tool_choice for a tool without parameters is enforced on Llama3 and Harmony (gpt-oss): the bare-args collector declined it and the request ran as a prompt hint with 200 (#3614)
- tools: only a tool schema that declares no key becomes the forced {} body: free keys with typed values or an anyOf / $ref root keep their own schema (#3611 / #3614 forced {} on any schema without "properties") (#3616)
- server: response_format json_schema keeps additionalProperties value schemas, minProperties and closed {} objects (was "any JSON object"), and /v1/responses reasoning.effort reaches the template's reasoning_effort (was think budget only) [BACKLOG-B-180] (#3619)
- server: a tool_choice the server cannot enforce is a 400, not a prompt hint with 200: unbindable tool schemas, a forced name listed twice, a nameless function choice, Anthropic tool_choice of unknown type [BACKLOG-B-179] (#3620)
- exec: the 5 superseded fallback kernels (unfused hc_read norm and up-mix, conv1d row kernel, Mamba2 separate decode conv, GDN gated-norm block form, group_rmsnorm reference) each log one WARN with the shape per model load [BACKLOG-B-183] (#3622)
- moe: a host decode tail that outlives its layer aborts (IMP_CHECK) instead of adding into the next layer: checked before each new tail and on the fused post path, which returned before looking at it (#3625)
- plan: an auto batch that yields to one max_seq_len sequence keeps 4 slots, Qwen4-35B-A3B on 32 GB served 1 chat at a time (1 or 5 slots by ~240 MB desktop VRAM), now 4 slots at 815600 auto context (was 790624-825840), 8 slots since #3628 (#3626)
- plan: context first like vLLM's max_model_len auto-fit: an auto batch whose SSM/GDN state keeps one max_seq_len sequence out of the KV pool takes 8 slots (Qwen4-35B-A3B on 32 GB fitted 1..25 slots per start, 654608..825840 context) (#3628)
- memory: KV growth leaves the chunked-prefill gather the auto context promised free (Qwen4 8 slots grew 50962 -> 53295 blocks into the 260 MiB gather, a lazy SSM slot then missed 23 MiB and stayed shut 5 min), and an SSM slot refusal logs once per episode (was 23884 lines) (#3629)
- server: an SSE delta with ill-formed UTF-8 bytes carries U+FFFD instead of the raw bytes, on all three dialects (an Anthropic text_delta was not JSON and a client dropped the stream; dump_safe already replaced on the non-streaming paths) (#3630)

### Internal
- roadmap: row 136, Qwen4 QSA on NVFP4 KV: 58k-token TTFT 2796-2798 vs vLLM 2456-2466 ms, dense FA2 1121 of 2960 ms (#3579)
- roadmap: row 136 blocked on an owner decision, 58k-token TTFT gap is dense vs QSA (#2059: QSA PPL 4.7558 vs dense 4.6978) (#3580)
- skills: known-issues records two refuted Qwen4 gated-residual decode levers (hc_read cluster form 5.05 -> 10.73 us per call) and the load-before-store lever of #3582 (#3583)
- skills: known-issues records three refuted Qwen4 levers, among them a 4-CTA cluster split-K hc_up_mix (32 streams 3016-3079 -> 2890-2907 tok/s) (#3586)
- skills: find-stubs assertion scan reads delimited raw strings (R"JSON(...)JSON"), 26 -> 24 hits, baseline 24 explained (#3587)
- compute: gemv_dispatch NVFP4_SFATOM comment says the branch throws, not "log an error and return (stub)" (find-stubs rung 1, 1 of 14 markers stale) (#3588)
- audit: PERF_LOG records the 2026-12-07 Qwen4 and Gemma-4 levers (10 shipped, 5 refuted), e.g. Qwen4 1 stream 255.4 -> 288.5 tok/s over #3575-#3582 (#3591)
- audit: PERF_LOG records the 2026-12-07 one-stream launch-gap levers (14 shipped, 5 refuted), e.g. Kimi-Linear-48B-A3B step 2711 -> 2496 us over #3598-#3605 (#3606)
- roadmap: B-154 closed by owner decision (no GLM-4.7-Flash download), backlog ledger 5 -> 4 open rows (#3607)
- api: a function without properties takes the {} body on every enforcing family (#3615)
- audit: structural-debt audit of the 335 commits since 41225f0b: 21 findings, backlog B-179 .. B-184, 15 file-size and 17 CCN pins re-pinned to their shrunk values (#3617)
- exec: the MoE deferred top-k (15 vetoes) and the gated-residual hc_write deferral (9 vetoes) are pure predicates with CPU tests, each veto flipped alone turns them off [BACKLOG-B-182] (#3621)

## [0.78.0] - 2026-12-06

### Added
- quantize: --fp8-budget ranks GDN projections and MoE experts, takes a MiB budget (QAD's FP8 set = 1181.25 MiB) and an IMPCAL diagonal score (#3542)
- qwen4: Qwen4-35B-A3B prompts batch into one ragged prefill (PLE n-gram rows staged per member, dilated conv per member slot) (#3543)

### Changed
- perf(moe): topk reads the fp16 router logits, one kernel permutes, counts and NVFP4-quantizes the decode rows: Qwen4-35B-A3B 32 streams ITL p50 11.34 -> 11.07 ms (#3568)
- deps: cpp-httplib v0.69.0 -> v0.70.0 (client response headers up to 32768 bytes, bounded streaming decompression) (#3540)
- release bar 2 contests Qwen4-35B-A3B against vLLM's qwen4 image (10 heroes) (#3544)
- qwen4: batched decode gathers the PLE n-gram rows on the device and pipelines: Qwen4-35B-A3B 32 streams 1698-1732 -> 1823-1824 tok/s (vLLM 1543-1559) (#3548)
- moe: the grouped NVFP4 GEMM reads expert-cache micro-scales raw, no per-call SfAtom conversion: Qwen4-35B-A3B 32 streams 1799-1814 -> 2031-2060 tok/s (#3550)
- scheduler: prefill resumes a partly prefilled prompt first (vLLM FCFS), its snapshot tail runs alone: Qwen4-35B-A3B 8 streams x 3.8k prompts TTFT p50 761-929 -> 377-445 ms (#3551)
- memory: recurrent-snapshot host slabs are written then cudaHostRegister'd, not cudaHostAlloc'd: Qwen4-35B-A3B back-to-back 1-stream TTFT p50 17 -> 14 ms (#3552)
- moe: a host-expert layer whose cache holds every key runs all experts as one grouped-GEMM block: Qwen4-35B-A3B 32 streams ITL p50 15.7 -> 14.0 ms, 1965-1977 -> 2198-2215 tok/s (#3553)
- moe: a one-block in-place expert stage writes only B/SFB pointers, one thread per expert: Qwen4-35B-A3B 32 streams ITL p50 14.0 -> 13.5 ms, 2210-2217 -> 2284-2291 tok/s (#3554)
- moe: host-expert decode rows read in place take the fused grouped decode GEMM on the plain scales: Qwen4-35B-A3B 32 streams ITL p50 13.5 -> 12.6 ms, 2273-2295 -> 2450-2456 tok/s (#3555)
- moe: the F16 shared expert of host-expert decode rows runs on the side stream after the router GEMM: Qwen4-35B-A3B 32 streams ITL p50 12.6 -> 12.2 ms, 2431-2452 -> 2531-2544 tok/s (#3556)
- moe: a host-expert layer read in place skips the unread moe_gather: Qwen4-35B-A3B 32 streams 2533-2545 -> 2544-2562 tok/s, ITL p50 12.2 -> 12.1 ms (#3557)
- moe: decode-row MoE input skips the SfAtom zero pass and folds M_per into the SFA scan: Qwen4-35B-A3B 32 streams 2545-2554 -> 2561-2579 tok/s (#3558)
- moe: the grouped NVFP4 decode GEMM loads each tile's sources one tile ahead and every M_e at once: Qwen4-35B-A3B 32 streams MoE GEMM 5421 -> 5231 us per step, ITL p50 12.1 -> 11.9 ms (#3559)
- gemm: FP8 projections at 32 decode rows run 2 CTAs per SM or a 4-CTA cluster: Qwen4-35B-A3B 32 streams 2578-2582 -> 2633-2665 tok/s, ITL p50 11.9 -> 11.7 ms (#3560)
- sched: prefill serves waiting prompts FCFS by id and ends a ragged forward at its first finished prompt: Qwen4-35B-A3B 8 x 4k prompts goodput 1.52-1.61 -> 2.19 req/s, ITL max 263 -> 121 ms (#3561)
- snapshot: the recurrent snapshot host tier keeps one pinned slab ready per batch slot: Qwen4-35B-A3B 32 streams TPOT p50 12.0 -> 11.4 ms, ITL max 199 -> 56 ms (#3562)
- exec: the gated residual keeps the block input in residual and GDN adds into h in one launch: Qwen4-35B-A3B ITL p50 c=1 4.03 -> 3.97 ms, c=8 8.31 -> 8.21 ms, c=32 11.41-11.49 -> 11.34-11.41 ms (#3563)
- exec: hc_up_mix writes the Qwen4 block input into norm_out and the identity pre-norms skip their copy: Qwen4-35B-A3B ITL p50 c=1 3.97 -> 3.92 ms, c=8 8.20-8.22 -> 8.14-8.15 ms, c=32 11.44-11.45 -> 11.20-11.35 ms (#3564)
- exec: hc_up_mix applies the hc down activation in its A stages and hc_silu_div leaves the batched path: Qwen4-35B-A3B 32 streams ITL p50 11.25-11.37 -> 11.20-11.30 ms, TPOT p50 11.27-11.35 -> 11.22-11.25 ms (#3566)
- moe: one kernel adds the routed experts, the shared expert and the residual and runs hc_write at decode rows: Qwen4-35B-A3B 32 streams ITL p50 11.44-11.46 -> 11.15-11.24 ms, TPOT p50 11.39-11.42 -> 11.19 ms (#3565)
- remove code with zero callers or zero writers: rmsnorm_residual and its kernels, QuantConfig, 6 unwritten InferenceState fields and their branches, 10 write-only fields (-352 lines) (#3567)
- sched: MoE GDN hybrids with riders prefill up to 1.25 x runtime.prefill_chunk_decode_cap (1280) per step: Qwen4-35B-A3B 8 x 4k prompts TTFT p50 381 -> 343 ms, ITL p99 64.8 -> 66.2-66.5 ms (#3570)

### Fixed
- model: NVFP4 input_scale audit log overflowed its 64-byte shape buffer on a 4-dim shape with large extents (code-scanning #44, cpp/overflowing-snprintf) (#3539)
- server: the stop holdback keeps only a tail that can start a stop: thinking-off first content delta on Qwen4-35B-A3B 5-16 ms -> 0.04 ms after the role chunk (#3545)
- server: /v1/completions streams a whitespace-only first token at once on think models: Qwen4-35B-A3B 1-stream TTFT 19.8-20.6 -> 16.0-16.6 ms (vLLM 14.1-14.7) (#3549)
- server: /ready answers 503 "warming" until the PLE n-gram device copy is flipped and the graphs are prewarmed while idle: Qwen4-35B-A3B no 0.8 s decode stall and no recapture on the first requests after start (#3571)

### Internal
- Qwen4-35B-A3B is the README default and lead hero (prefill 27602 vs vLLM 23405 tok/s, decode 248 vs 174 on RTX 5090 32 GB) (#3538)
- 29 stale docs re-verified against 83cc897b, 14 wrong claims fixed (reserve_floor_pct default 0, kMtpHeadGraphMax 384, Gemma-4 image tokens per soft token), docs_lint 30 -> 0 warnings (#3541)
- auto-merge Dependabot patch/minor PRs (#3546)
- roadmap: row 132 done: Qwen3.8-27B --fp8-budget export at QAD's 1181.25 MiB reads prefill PPL 4.5297 vs QAD 4.5326, decode route 4.4725 vs 4.4525 (#3547)
- changelog: entry for #3568, whose squash subject landed as "wip-route" (#3569)

## [0.77.0] - 2026-12-05

### Changed
- qwen4: Qwen4-35B-A3B server prefill 3789 tok 20877 -> 25207 tok/s, 45k PPL 4.4550 -> 4.4404 (prefix snapshot inside the prefill pass by default as on vLLM, FP16 row pin only under runtime.deterministic, PLE pages pre-mapped) (#3536)

## [0.76.0] - 2026-12-04

### Added
- qwen4: Qwen4-35B-A3B auto context 262144 -> 481520 on RTX 5090 32 GB (NIAH 3/3 at 480k), 1048576 on 48/96 GB; prefill K/V gather in 56 MiB windows (2 GiB -> 260 MiB at 1M, bit-exact) (#3534)

### Changed
- qwen4: Qwen4-35B-A3B prefill 4847 -> 16023 tok/s (expert cache staged at load, PLE gather on device), MTP head loads and verifies correctly (k=1 acceptance 51 -> 82.5 %) (#3530)
- qwen4: Qwen4-35B-A3B server prefill 3789 tok 16362 -> 19513 tok/s, decode 222.8 -> 236.4 tok/s (prefill chunk follows real expert placement, hc gated residual fused into 3 kernels) (#3532)
- qwen4: Qwen4-35B-A3B server prefill 3789 tok 19433 -> 20747 tok/s (attention q/k/v/o on MXFP8, MoE scale conversion 12.69 -> 5.77 ms); prefix snapshot inside the prefill pass opt-in (+11 %) (#3533)

### Fixed
- qwen4: message data never matches control tokens, chat ids = encoding_qwen4.py on 5/5 chats; 20 unread config keys now read and checked (#3531)

## [0.75.0] - 2026-12-04

### Added
- vision: gemma-4-E4B-it sees through its clipped-linear vision tower: worst-row embedding cosine vs HF fp32 0.999987-0.999998 (0.41-0.66 without the clamps), sight check 8/8 (#3494)
- spec: diagnostics.mtp_alt_probe measures what a rank-2 MTP draft adds (0.132 / 0.134 tok/verify at position 1 on Qwen3.8-27B QAD / vllm, outputs byte-equal on/off), row 128 headroom (#3499)
- gemma4: pictures and audio clips render through Gemma-4's own chat template at their place, together in one request: E4B prompt tokens = HF (96 / 362 / 362), greedy answers = HF fp32 [BACKLOG-B-176] (#3500)
- kv: the prefix cache survives restart, swap and idle unload via kv_cache.persist_dir (opt-in): Qwen3.8-27B 20k-token resend after restart TTFT 2856 -> 50 ms, reply byte-equal (#3501)
- lora: requests with different LoRA adapters share one batch behind server.lora_batch_adapters (default 1 = unchanged), gathered per-row delta kernel, GPU acceptance unmeasured [ROADMAP-129] (#3502)
- spec: sampled constrained requests speculate with per-row device masks: tool_choice required 93.44 -> 141.20 tok/s, json_schema 93.39 -> 100.62 on Qwen3.8-27B, 200/200 valid, distribution p 0.997 [ROADMAP-125] (#3504)
- gemma4: pictures keep their aspect ratio and attend bidirectionally on the 26B: prompt tokens = vLLM (284), count probe = vLLM, chunk 64 / 400 / default greedy-equal, E4B wide picture + clip = HF [BACKLOG-B-175] (#3505)
- model: Qwen4-35B-A3B (qwen4_moe) loads on QWEN4_EXP: n-gram shards in 5 files + F32 scale, tokenizer-compat/ tokenizer + template, chat_template_kwargs reach Jinja (#3528)

### Changed
- 187 host-only .cu files compile as .cpp, httplib compiles once, webui_asset.h waits only on its inputs: clean build 260.2/264.1 -> 197.9/197.5 s (#3450)
- gemm: gemma-4-E4B-it (BF16) decodes q, k, v, o from the I8B32 copy by default: 136.7 -> 147.0 tok/s (+7.6 %), KL 0.00014, top-1 99.75 % [BACKLOG-B-137] (#3458)
- moe: Qwen3.8-Flash-Next tier-served decode 56.1 -> 64.9 tok/s (+15.8 %): the host expert tier fills its arena from the checkpoint in the background after load, decode-path reads 58.23 -> 6.07 GiB (#3459)
- gemm: Nemotron-3-Nano-30B NVFP4 decodes q, k, v, o from the I8B32 copy by default: 399.4 -> 411.1 tok/s (+2.9 %), KL 0.00059, top-1 99.22 % [BACKLOG-B-137] (#3461)
- gemm: gemma-4-E4B-it (BF16) decodes the FFN from the I8B32 copy by default: 149.8 -> 212.1 tok/s (+41.6 %), KL 0.00016, top-1 99.63 %, +3.3 GiB on the RTX 5090 [BACKLOG-B-137] (#3462)
- runtime: 12 Engine counter getters become EngineMetricsSnapshot fields, dead kv_host_spill() deleted: Engine 332 -> 319 member functions [BACKLOG-B-172] (#3469)
- runtime: CFG, SAE, logit lens, control vectors, prompt logprobs move into RequestSteering: Engine 319 -> 300 member functions [BACKLOG-B-172] (#3470)
- runtime: RequestSteering moves into src/runtime/steering/, components of the Engine split get one folder each [BACKLOG-B-172] (#3472)
- runtime: M-RoPE binding moves into qwen3vl/MropeBinder, EngineServices gets its own header: Engine 300 -> 294 member functions [BACKLOG-B-172] (#3473)
- runtime: image, video and audio intake move into media/MediaFrontend: Engine 294 -> 278 member functions [BACKLOG-B-172] (#3474)
- runtime: Inkling2's vision tower and the Qwen-style dispatch move into MediaFrontend: Engine 278 -> 270 member functions [BACKLOG-B-172] (#3476)
- runtime: n-gram, recycling, sampled and constrained verify gates and spec stats move into spec/SpecDecoder: Engine 270 -> 256 member functions [BACKLOG-B-172] (#3477)
- runtime: decode pipeline state, async-loop tables and constrained pipeline move into decode_graph/DecodeGraphRunner: Engine 256 -> 245 member functions [BACKLOG-B-172] (#3478)
- runtime: MTP head, head graph, MTP batched and DSpark move into spec/SpecDecoder (MtpDrafter): Engine 245 -> 208 member functions [BACKLOG-B-172] (#3479)
- runtime: speculation verify, stop and snapshots, init, KV pressure, output capture, Inkling serving and prefill move out of Engine: 208 -> 87 member functions [BACKLOG-B-172] (#3480)
- model: load-time functions split below CCN 25: apply_weights 405 -> 15, load_gguf 239 -> 15, map_name 126 -> 8, load_safetensors 117 -> 13, Tokenizer::load 103 -> 21 (#3481)
- exec,compute: hot-path dispatch split below CCN 25: run_attention 385 -> 1, sim_advance 202 -> 19, allocate_auxiliary_buffers 201 -> 21, forward_logits 173 -> 23, gemm_via_handle_ 138 -> 23, run_ffn 136 -> 1, run_gdn 110 -> 1 (#3482)
- model: weight_upload.cpp into four TUs, upload_weights_gpu CCN 99 -> 14, upload_expert_weights 85 -> 5, upload_layer_ssm_weights 71 -> 4 [BACKLOG-B-174] (#3485)
- exec: GEMM routing moves into gemm/GemmRouter: GraphExecutor 327 -> 280 member functions [BACKLOG-B-173] (#3486)
- exec: sampling, perplexity, prompt logprobs, logit lens, SAE, control vector and LoRA move into ExecSampler and ExecSteering: GraphExecutor 280 -> 224 member functions [BACKLOG-B-173] (#3487)
- exec: attention, QSA, KV write, GDN, KDA, SSM and shortconv move into AttentionRunner and RecurrentMixer: GraphExecutor 224 -> 156 member functions, friends 3 -> 1 [BACKLOG-B-173] (#3488)
- exec: MoE routing, decode, host experts, prefill and grouped paths, PLE, Gemma PLI, looped layers and Inkling hooks move into MoeRunner and LayerExtras: GraphExecutor 156 -> 86 member functions [BACKLOG-B-173] (#3489)
- exec: pre-dequant entry, expert-cache sizing, workspace configuration, NVFP4 dequant workspace and layer facts move out of GraphExecutor: 86 -> 52 member functions, pin deleted [BACKLOG-B-173] (#3490)
- exec: the dense GEMM ladder decides through a pure select_dense_path model, 29 exits pinned by a CPU test, 16 of 16 GPU arms byte-equal [BACKLOG-B-109] (#3491)
- model: block-scaled FP8 dense weights requantize to per-tensor FP8 at load: Qwen3-4B-FP8 own VRAM 11324 -> 4898 MiB, pp512 29142 -> 48506 tok/s (#3493)
- exec: the GDN NVFP4 prefill-copy route reads the handle entry, B-110 closed as a design call: build-phase maps keep the source pointer [BACKLOG-B-110] (#3497)
- deps: cpp-httplib v0.67.0 -> v0.69.0 (a scheme-less host:port redirect is no longer followed, relevant to image_url fetches), CMake 4.3.5 -> 4.5.1 (#3507)
- memory: pool growth moves into KVPoolGrowth: KVCache 91 -> 60 member functions, pin deleted (#3513)
- exec: Inkling K/V views, checkpoints, lookahead state and device buffers move into 4 classes: InklingForward 84 -> 60 member functions, pin deleted (#3514)
- memory: SWA tables, pin overlay and hash bindings move out of KVCacheManager: 78 -> 53 member functions, pin deleted (#3515)
- runtime: decode step, request teardown and graph demotion move into DecodeStep, RequestTeardown, GraphGate: Engine 87 -> 58 member functions, last class-size pin deleted (#3519)
- mutation: run.py model paths: 10 of 12 pointed at missing checkpoints -> 0 (#3520)
- mutation: baseline green on the #3520 model env: test-e2e 6 reds -> 0, single process, 0 OOM (#3523)
- exec: LM-head execution moves to host TU lm_head_exec.cpp: executor_forward.cu 706 -> 475 code LOC, [allow] removed (#3524)
- runtime: graph capture and CudaGraphRunner move to host TU cuda_graph_capture.cpp: cuda_graph.cu 1083 -> 727 code LOC, [allow] removed (#3525)
- moe: 5 per-qtype batched prefill paths move to host TU moe_runner_prefill.cpp: moe_runner_batch.cu 676 -> 294 code LOC, [allow] removed (#3526)
- exec: attention dispatch moves to host TU attention_runner_attend.cpp: attention_runner.cpp TU 1362 -> 727 code LOC, [allow] removed (#3527)

### Fixed
- lint: 280 of 306 advisory clang-tidy and GCC warnings from the #3450 tidy lane fixed in 96 files, imp-bench declarations move to tools/imp-bench/bench.h (#3451)
- graphs: F16-expert MoE models skip decode graph capture for 2+ sequences: Ling-3.0-tiny ERROR lines per load 15 -> 0, graph prewarm 0.5 -> 0.1 s (#3455)
- server: /v1/messages and /v1/responses answer 400 unsupported_feature for logit_lens and sae_features instead of 200 without them [BACKLOG-B-171] (#3456)
- server: /v1/messages and /v1/responses serve 17 imp sampling fields, top_k, seed and logit_bias, refuse logprobs, top_logprobs, n > 1, prediction with 400 instead of dropping them [BACKLOG-B-171] (#3460)
- server: top-level request fields no route reads are logged, one WARN per route and field: an unknown key on chat, completions, /v1/messages, /v1/responses went 0 -> 1 log line (#3465)
- runtime: batched decode graphs bind the M-RoPE delta on every step, Qwen3-VL-4B image answers no longer open with "This" x8 (#3471)
- tools: gemma4v fixture hands its fresh pip volume to the caller and fails loudly on a failed install; make test-vision on a new host went red at "No module named numpy" (#3475)
- model: block-scaled FP8 checkpoints widen to BF16 at load with FP8 decode copies: Qwen3-4B-FP8 from `!!!!` to 52/52 degen checks, 290.30 tok/s (#3492)
- chat: enable_thinking reaches Gemma-4 templates both ways: tools + off 75 -> 73 prompt tokens on gemma-4-E4B-it (HF 358 / 356 with a picture), text + on 20 -> 27, no reasoning with tools off [BACKLOG-B-178] (#3506)
- webui: chat import refuses files over 1000 chats, 10000 messages per chat, 262144 token rows per answer, 256 lens layers, 5/5/8 tops per token [AUDIT W-2] (#3510)
- imp-cli: interactive turns hide eos / stop tokens instead of ending on them, check the prefill token, resend no reasoning (4 CliChatTurn tests, 3 red on the old loop) [AUDIT C-7] (#3511)
- eval: niah_bench sizes each prompt by real /tokenize count: 16384 cell held 14949-15078 Qwen3-8B tokens, now 16375-16384 [AUDIT E-3] (#3512)
- tools: inkling_parity_oracle writes the 2 vision dumps InklingVisionParity reads (0 -> 4 files) (#3516)

### Internal
- roadmap: ROADMAP.md holds open rows only: 162136 -> 18784 bytes, 123 closed rows move verbatim to archive/ROADMAP_LEDGER_2026_12_02.md (#3452)
- roadmap: B-101 B-102 B-103 B-106 B-108 B-112 B-120 closed by GPU acceptance on main bff1a4c8: 93 + 14 cancels with 0 leftover table entries, 12 checkpoints load and serve 10 of 10; B-170 opened (Ling capture logs ERROR 15 times per run) (#3453)
- roadmap: B-103 closing text covers all 6 capabilities on Inkling-2-Mini (lens, SAE, control vector 400, phrase ban 200 and applied), B-171 opened: /v1/messages drops logit_lens and sae_features without a 400 (#3454)
- audit: CI Build wall after #3375 on 68 PR / 66 push runs: PR median 435 -> 336 s, p90 746 -> 768 s [BACKLOG-B-145] (#3457)
- roadmap: close B-60, B-145, B-161, B-171, B-154 blocked on a missing GLM checkpoint, B-137 left with the W8A16 prefill [BACKLOG-B-137] (#3463)
- roadmap: row 125 measured on Qwen3.8-27B MTP: think blocks verify 100 % of tokens, sampled json_schema / tool_choice required verify 0 % at 85-87 vs 220-227 tok/s (#3464)
- lint: docs pages are bounded by 12000 tokens and 1000-char lines instead of 300 lines; 7 pages sat at exactly 300 lines, API.md rows reached 1441 chars (#3466)
- gates: class-size ratchet, a class body over 60 member functions needs a pin that only shrinks; Engine 332 and GraphExecutor 327 pinned (#3467)
- plans: Engine split plan, 332 -> ~98 member functions in 7 steps; 9 concern clusters share 34 coordination fields [BACKLOG-B-172] (#3468)
- server: ServingSignals queue-time bound 100 -> 20 ms: n-gram drafting finished r1 below 100 ms in 3 of 12 runs (#3483)
- plans: GraphExecutor split 327 -> ~55 member functions in 9 steps [BACKLOG-B-173], weight_upload.cpp into 4 TUs [BACKLOG-B-174] (#3484)
- roadmap: Gemma-4 vision gaps get backlog row B-175; LIMITATIONS cited #18, an unrelated 2025 PR [BACKLOG-B-175] (#3495)
- vision: make test-vision gates gemma-4-E4B-it's clipped-linear tower against a committed HF fp32 fixture (worst-row cosine 0.999996, 0.41-0.66 with the clamps off) and its 8-request e2e (#3496)
- roadmap: B-137 closed (W8A16 I8B32 prefill refuted, -10 to -20 % prefill) and row 130 refuted (agent-transcript calibration +3.69 % PPL on agent text vs prose) (#3498)
- roadmap: row 131 refuted for per-linear AdaRound (best AWQ+AdaRound 27.6954 vs AWQ+GPTQ 27.4839 on Qwen3-0.6B, acceptance asked -2 %) (#3503)
- roadmap: row 128 refuted for a rank-2 sibling at draft 1 (Qwen3.8-27B-NVFP4-QAD 200.54 / 200.04 -> 199.79 / 199.44 tok/s, 0.109 hits per verify, staging +3.1 % per verify) (#3508)
- roadmap: row 134 refuted for DoLa decoding (Qwen3.8-27B-NVFP4 TriviaQA 1000 questions: greedy 64.9 %, best DoLa arm 64.6 %, every other arm 61.3-62.1 %; decode 167.6 -> 71.8 tok/s) (#3509)
- gates: mutation catalogue find strings gated: 18 of 66 entries were stale, all repaired (#3517)
- audit: 9 GPU mutants repaired in #3517 run: 9 killed, 0 survived (#3518)
- audit: 9 stale file-size [allow] reasons corrected, 2 entries removed (executor.h 333, kv_cache_manager.cpp 634 LOC) (#3521)
- size-gate pins are a ceiling with 25 LOC slack, not two-way (df3d1f20); gemv_dp4a_traits.cuh holds 11 kernels, not 6 (#3522)

## [0.74.0] - 2026-12-02

### Added
- model: 20 checkpoint and adapter JSON loaders log the keys they never read, one INFO line per file and section (Looped-Qwen3.8-27B ckpt_final.json: 9 loop_config keys) (#3444)
- vision: Gemma-4-26B-A4B-it-NVFP4 sees through its own SafeTensors vision tower (356 tensors, 1351.7 MiB planned before the KV pool), worst-row embedding cosine vs HF fp32 0.9992-0.9997 on four scenes, 0.9859 on a photo (#3446)

### Changed
- lora: Looped-Qwen3.8-27B decode 46.91 -> 57.29 tok/s (RTX 5090, MTP off): LoRA rank-down 12.23 -> 1.84 us per call (16-byte loads, 4 in flight), mixer rank-up 27.93 -> 5.25 us (64 columns x 4 rank slices) (#3434)
- gemm: gemm.i8_attn_proj decodes Gemma-4-26B-A4B NVFP4's BF16 q/k/v/o from an int8 copy with an fp16 scale per 32 (default on): tg128 215.7 -> 245.6 tok/s, +1125 MiB, decode KL 0.00097, top-1 99.33 % (FP8 q/o 98.88 % fails) [BACKLOG-B-137] (#3439)
- gemm: Gemma-4-26B-A4B NVFP4 decodes q, k, v in one I8B32 launch as a PDL consumer: tg128 256.6 -> 269.2 tok/s (+4.9 %), 115 -> 60 launches per step, greedy ids bit-equal [BACKLOG-B-137] (#3442)
- config: RuntimeConfig boxes its 7 dispatch sections, runtime/config.h no longer reaches core/config/*.h: a speculative key rebuilds 100 -> 52 objects, a gemm key 99 -> 28, TUs reaching speculative.h 96 -> 49 [BACKLOG-B-123] (#3448)

### Fixed
- server: OTLP export worker survives a throwing batch and caps its queue at 8192 spans, 512 per body (a stalled collector built one body of every span); engine-fault streams export span status ERROR; traceparent versions above 00 parse (#3432)
- tokenizer: one ill-formed UTF-8 byte no longer makes the whole text one pre-token piece (0xFF before 16 MiB of "hello world ": 1 -> 2796206 pieces, clean text 252.9 -> 251.0 ms median); the bad bytes stay their own pieces and round-trip (#3433)
- server: /v1/models lists an unloaded model at its family's auto context ceiling (Qwen3.8-27B, Qwen3-Coder-30B, Nemotron-3-Nano 131072 -> 262144, Gemma-4 stays 131072), as the loader caps it since #3404 (#3437)
- inkling: runtime.max_batch_size alone sizes the context for its slots instead of a flat 32768 (Inkling-2-Mini, RTX 5090, 1 slot: 32768 -> 159744-173904 tokens, NIAH 6/6 at 143248; 3-4 slots keep 32768 as the floor) (#3438)
- mtp: an MTP head attached from a shared shard is charged its 810 MiB, not the 2.82 GiB shard (Qwen3.8-27B-NVFP4-QAD, RTX 5090, --max-batch 24: head skipped, 85.26 / 88.75 -> 130.60 / 131.39 tok/s) (#3440)
- mtp: a dense model's MTP head uploads before the batch fit, which now counts it (Qwen3.8-27B-NVFP4-QAD and -vllm, RTX 5090, deterministic, mtp_k=2, auto batch: head skipped, 86.64 / 91.35 -> 154.77 / 158.09 tok/s) (#3441)
- model: Qwen3-8B-FP8 (Modelopt quant_algo FP8) honors its kv_cache_quant_algo=FP8 hint: FP16 -> FP8 KV, server KV blocks 7898 -> 14920, deterministic PPL 10.7754 -> 10.7375 (#3445)
- memory: a cold start charges a 896 MiB library reserve on native Linux instead of 1536 (measured 23-727 MiB over 10 models), 1536 kept under WSL2: Qwen3.8-27B-NVFP4 auto batch 8 -> 16 at 262144 tokens, Inkling-2-Mini context 61440 -> 71680, no MISMATCH warning (#3447)

### Internal
- compute: CudaFaultSignalTest's injected write to 0x10 is opt-in like #3408 (IMP_TEST_DEVICE_FAULT=1, make test-device-fault): every test-compute run logged a kernel Xid 31 on the desktop GPU (default run 0 Xid, opt-in 2/2 passed, 1 Xid) (#3435)
- roadmap: B-169 REFUTED, per-layer decode fusions under the Looped adapter (ceiling with every gate removed 57.29 -> 58.09 tok/s, +1.4 %); LIMITATIONS row names 0.24 ms, not the 0.33 ms RMSNorm kernel time (#3436)
- roadmap: B-137 context cost REFUTED: freeing Gemma-4-26B-A4B NVFP4's BF16 q/k/v/o for an int8 prefill rebuild lifts the server ceiling 28480 -> 37568 tokens but fails the decode gate (top-1 98.86 %) and slows pp512 by 8.5 % (#3443)

## [0.73.0] - 2026-11-30

### Added
- model: Looped-Qwen3.8-27B adapter (looped.adapter): core layers 24..39 run 3 passes with their own KV / GDN state, teacher-forced PPL tracks the reference vLLM plugin (+4.3 % vs +3.7 % over the base); LoRA on GDN projections and the gated q_proj (#3407)

### Changed
- **Breaking:** server: a loopback-bound imp-server answers 403 to a Host other than loopback/`--host` (add `--allowed-hosts`) and to a cross-origin POST (proxied web UI: list its origin in `--cors-origins`); `/admin/*` 415s non-JSON bodies; `/admin/lora/load` reads only inside `--lora-dir` (default the models directory) (#3417)
- **Breaking:** server: `IMP_API_KEY` in the environment turns auth on (or `--api-key-file`); fractional, boolean or out-of-range `n` / `max_tokens` and `repetition_penalty` > 1e4 answer 400; request ids carry 64 random bits; also: right-most untrusted `X-Forwarded-For` hop, 0600 request log (#3423)
- serving: Qwen3 / Qwen3-MoE / Qwen3.5-3.8 / Nemotron-H auto context ceiling 131072 -> 262144, VRAM-bound per card (Qwen3.8-27B NVFP4 on RTX 5090 262144, NIAH 3/3 at 235502 tokens) (#3404)
- deps: Bump node in /tools in the docker group across 1 directory (#3398)
- deps: Bump the github-actions group with 4 updates (#3400)
- deps: Bump the docker-compose group with 2 updates (#3401)
- deps: Bump httpx from 0.28.1 to 0.29.0 in /tests/api in the pip group across 1 directory (#3399)

### Fixed
- serving: auto batch and context from what the card holds: Nemotron-3-Nano batch 8 -> 32, Gemma-4-26B context 17208 -> 33584, Flint advertises the 78544 tokens its KV pool reaches (was 131072, 503 past ~85k), first-start DaisyRose 96448 -> 131728 (#3406)
- compose: full stack binds 127.0.0.1 (3 of 3 published ports were on every interface), Prometheus lifecycle API off, Open WebUI passes IMP_API_KEY; static gate tests/test_compose_bind.sh (#3410)
- quantize: imp-quantize keeps mlp.shared_expert_gate.weight ([1, hidden], Qwen3-Next / 3.5 / 3.6 MoE) unquantized instead of writing NVFP4 the loader reads as F32 (#3411)
- vision: Qwen3-VL video decodes one frame at a time (peak full-size frames 768 -> 1), image decode refuses area > 64 Mpx at the header (#3412)
- server: JSON inside request strings parses with a 100-level depth bound (200000-deep tool_calls arguments segfaulted imp-server), video capped at 768 frames and 8 parts per request before any frame is read (#3413)
- quantize: 7 imp-quantize input/output guards: --out == --model and a non-empty --out refused, raw SafeTensors shape guard, per-channel FP8 refused, nothing-to-quantize before the first shard (#3414)
- vision: unservable image requests fail early: Inkling cancels instead of answering text-only, a 5-frame 1080^2 Qwen3-VL video pair fits the 4096-patch budget (was 4624), runtime.vision_max_patches < 256 rejected at load (#3415)
- vision: mmproj image requests render through the model's template (tools, thinking, picture in its own turn), 1 typed soft token = 400 instead of every image row shifted, 2-entry projector allow-list, Inkling C API image = UNSUPPORTED (#3416)
- quantize: 4 imp-quantize audit rows: AWQ skips an FP16-overflowing candidate instead of aborting, fused Q+gate found across shards, source shards = the index's file set (stray consolidated.safetensors ignored), wide-GQA help prints n_rep >= 4 (was 5) (#3418)
- phrase-ban: banned_regex scan has a 50000-step budget per token shared by all patterns: 16 catastrophic patterns over a 256 B window 323 -> 0.51 ms per token (#3419)
- vision: mmproj image requests keep the hard-coded first-user-turn render and answer 400 for what it cannot carry (tools, enable_thinking, reasoning_effort, a picture outside the first user message) instead of the #3416 template re-render (-120 lines) (#3420)
- quantize,vision: modelopt config.json declares input_activations null (no input_scale written), mmproj resize failure fails the image, test-quantize SKIP exits 77, test-vision in make verify, 7 CPU tests for imp-quantize orchestration (#3422)
- cli,eval: failed imp-cli and niah_bench runs exit non-zero (a failed `--bench` rep read 1.5-3x high tok/s at exit 0; capacity exit 9, cancel 8), one-shot error paths free once (#3426)
- webui: an imported hidden user turn stays hidden only when it is the page's own continue turn (exact CONTINUE_TEXT, no images), any other hidden text or picture shows; chat import refuses files over 64 MiB (#3428)
- tokenizer: bound adversarial pre-split cost: special pieces on a byte trie (Nemotron-3-Nano list: 3 x 4 MiB adversarial scans 55 ms, the old loop took 1167.5 ms per 1 MiB), Kimi class intersection as one extended class (2 MiB of capitals one piece, was a 640 MiB match heap then an error), match limit scales with the piece (#3427)
- kv: an idle pin never keeps a fitting prompt out of an idle KV pool: admission releases idle session and cache_control pins instead of waiting for the 600 s session TTL (Flash-Next, 209k-token turn: ttft 602.9 s) (#3425)
- server: /v1/completions and /infill write the --log-requests record and the OTLP span like chat (3 of 3 requests logged, was 0 of 3: non-stream, stream, infill) (#3429)

### Internal
- kv: FP8KVCache.SplitKHD256 compares split-K against non-split with an absolute floor of 1e-3 x max|ref| (red on main: 5/4096 outputs near 1e-6 read 59 % relative at 1e-6 absolute) (#3405)
- e2e: DeviceFaultSignalTest is opt-in (IMP_TEST_DEVICE_FAULT=1, make test-device-fault): its injected null-pointer write logged a kernel Xid 31 on the desktop GPU on every test-e2e run (#3408)
- audit: surface audit of HTTP API security, imp-quantize and src/vision: 46 findings (4 high), 59 refuted candidates, backlog B-147..B-161 (#3409)
- audit: close the surface audit: 13 of 15 backlog rows B-147..B-161 fixed or partly fixed by #3410-#3420, B-153 and B-154 stay open (#3421)
- audit: webui import, tokenizer_regex, OTLP traceparent, imp-cli, tools/eval: 25 findings, 0 high, 8 medium, backlog B-162..B-168 (#3424)
- audit: status of the 2026-11-30 audits: B-153, B-162..B-164, B-166..B-168 fixed (#3423, #3426-#3428), B-165 partly (#3429), B-161 partly (#3422); both reports indexed; breaking-change note for #3423 (#3430)

## [0.72.0] - 2026-11-30

### Added
- inkling: default context from the VRAM plan, 32768 -> 75776 on the 32 GB card with 2 slots, int8 decode projections and the vision tower (#3385)
- config: runtime.inkling_slot_batch turns Inkling slot batching off, the control arm of #3389 (Inkling-2-Mini 2 streams 162.4 vs 137.2 tok/s each, 1 stream 228.3 vs 231.1) (#3392)

### Changed
- **Breaking:** `/v1/messages` without `thinking` uses the template default, as vLLM: a reasoning model returns
  a thinking block (Qwen3-8B-NVFP4: 1812 -> 6770 output tokens, 20 prompts). Send
  `thinking: {"type": "disabled"}` to keep it off; `display` is ignored. (#3387)
- moe: Flash-Next host-expert decode +3.3 % pinned (103.82 -> 107.20 tok/s): the expert cache resolve routes the row itself (no top-k launch), tiered layers overlap the miss gather and skip empty tier requests (tier-served 60.71 -> 63.92 tok/s) (#3384)
- inkling: decode rows of 2..8 slots run as one forward call, 2 concurrent streams 142-148 -> 162-179 tok/s each on Inkling-2-Mini (batched call of 2 / 3 / 4 slots 4.95 / 6.02 / 7.16 ms vs 7.87 / 11.79 / 15.91 ms), 1 stream unchanged (#3389)
- inkling: the 2-stream batched step measured outside the forward (graph 5173.8 + LM head 318.5 + 29.4 + idle 85.1 of 5606.7 us), pinned step staging refuted (164.6 vs 164.3 tok/s per stream) (#3393)
- attention: FP8 KV paged decode runs the grouped split-K and four-token kernels at head_dim 64/256/512 (Qwen3.8-27B FP8 KV, 32768-token dense decode 72.4 -> 84.2 tok/s) (#3395)
- attention: FP4 KV paged decode runs the fast kernels at head_dim 64 and 512 and for MXFP4-KV (NVFP4 hd64 64/8 batch 8 x 32k 2725.9 -> 136.5 us, hd512 16/2 1 x 128k 618.4 -> 212.4 us) (#3397)
- kv: Qwen3.8-Flash-Next takes NVFP4 KV and a 262144-token auto context by default, KV pool 95024 -> 262144 tokens (4 x 41k concurrent prompts all admitted, PPL +0.28 %) (#3396)
- moe: host-resident experts prefill in 8192-row chunks, Qwen3.8-Flash-Next pp32768 2378 -> 4757 tok/s, 4 x 41k concurrent TTFT 83.5 -> 46.3 s (decode -1.7 %) (#3402)

### Fixed
- memcheck: small-M NVFP4 GEMM no longer reads 32 B past x on an empty split-K slice (K 128/256/512; test-quant memcheck 287 -> 2 errors, 305/305 pass), the serving mempool high-water resets (2 cudaErrorInvalidValue -> 0) (#3386)
- server: a streamed request the KV pool cannot hold answers 503 capacity_error like non-streaming, not HTTP 200 + finish_reason length; a drop after the 200 streams the error body then [DONE] (vLLM) (#3390)
- kv: a recurrent snapshot chain stays intact when its shadow block is promoted after the primary's reclaim and when a failed prefix allocation rolls back cached blocks (Qwen3.8-Flash-Next, 4 agent sessions: 13 of 791 turns re-prefilled their own prefix, mean TTFT 8436 ms) (#3394)

### Internal
- audit: CI pipeline analysis as an English record with the early after-numbers of #3375 (PR ccache save 53 -> 0 of n, push jobs queued > 60 s 219 of 669 -> 0 of 52), Build wall at n >= 20 open as B-145 (#3383)
- verify: graphs gate asserts the decode replay counter (Qwen3-8B-NVFP4 graphs ON 512 of 512 steps, OFF 0; ON run without graphs = FAIL) instead of the ON/OFF ratio, 1.01x on native Linux against a 1.3x floor (#3388)
- inkling: the parity reference generator lives in the repo, the greedy check passes a first difference at a reference near-tie (top-2 margin < 0.5) (#3391)

## [0.71.0] - 2026-11-28

### Added
- cache: kv_cache.host_spill_mb defaults to auto, the host tiers pin on first use (#3208)
- model: Inkling-2-Mini (inkling2_loop) loads and serves on its own forward (last-token logits within 1.4 % of the transformers reference, greedy 48 of 48 reference tokens on one of two prompts; pp531 833 / tg128 26.36-27.94 tok/s, own peak 20404 MiB) (#3209)
- inkling: a resent prompt resumes at the last shared 256-token checkpoint and enable_thinking:false hides the thinking block (Inkling-2-Mini, 6204-token prompt: 15.3 s -> 1.25 s, cached_tokens 0 -> 6144) (#3211)
- inkling: up to 4 sequences side by side, each request binds to the slot with the longest shared prefix (Inkling-2-Mini: 3 parallel requests of 295 tokens in 7.8 s, resent 6204-token prompt after 3 other chats 15.3 s -> 1.26 s) (#3212)
- inkling: Inkling-2-Mini sees pictures (23-layer vision tower within 0.24 % of the transformers reference, one token per 40 x 40 pixels up to 2304 per picture; 1280 x 800 screenshot answered in 2.7 s) (#3213)
- inkling: decode lookahead with the checkpoint's DSpark draft (Inkling-2-Mini temp 0: code 108 -> 122 tok/s, repetitive text 106 -> 189 tok/s, prose 108 -> 106.5 tok/s; 23.9 / 26.8 / 31.4 GB for 1 / 2 / 4 slots) (#3214)
- webui: metrics dashboard in the built-in web UI (#3219)
- inkling: context above 32768 (127756-token prompt at max_seq_len 131072), reasoning_effort levels and numbers, few-row attention loads keys once per KV head (10 prompts temp 0: 165.1 -> 177.3 tok/s with the lookahead, 145.3 -> 152.3 without) (#3222)
- diagnostics: diagnostics.vram_touch_audit logs per pool how many MiB were written while serving (64 KiB page hashes after warmup and at teardown); 5 models measured: engine arena 63 to 97 % unwritten, Inkling state 2524 of 5224 MiB unwritten (#3234)
- diagnostics: the VRAM touch audit lists the engine arena per taking site; measured: 390 to 490 MiB of arena takes never written on Qwen3-8B / Qwen3.8-27B (dequant fallback, capture scratch, GEMM bench) (#3241)
- diagnostics: the VRAM touch audit covers the MTP head workspace: 583.9 MiB held, 112.7 MiB written on Qwen3.8-27B (K/V for all 32 slots committed at init) (#3246)
- diagnostics: the VRAM audit table ends with the host half: process RSS split and pinned host memory per acquiring file (Qwen3.8-27B: 2430 MiB pinned, 2425 of it the embedding table) (#3249)
- exec: Inkling resumes a cached prefix on any free slot from the engine's RecurrentSnapshotStore: conv state, 40 sliding and 2 draft rings at the checkpoint in one 179994624 B entry, conv checkpoints a pinned ring planned at init [BACKLOG-B-111] (#3340)
- inkling: Inkling's q / k / v / o in the WeightRegistry (120 borrowed fp16 handles) and LoRA adapters on attn.{wq_du, wk_dv, wv_dv, wo_ud} [BACKLOG-B-111] (#3342)
- inkling: banned_strings / banned_regex on Inkling: a ban seeks the slot back to a 3833856 B conv-state slab or its own grid checkpoint and replays as on a hybrid, EngineCapabilities::phrase_ban false -> true [BACKLOG-B-111] (#3346)
- exec: every exit of the dense GEMM ladder returns its DensePath and is recorded per weight kind: 28 named exits, dispatch_record calls in executor_gemm_dispatch.cpp 0 -> 1, one `Resolved dense GEMM:` log line [BACKLOG-B-109] (#3348)

### Changed
- inkling: the one-token step replays as one CUDA graph over fused multi-block kernels (Inkling-2-Mini tg128 26.36-27.94 -> 109.98-110.69 tok/s, pp531 833 -> 773-782, own peak 20404 -> 20184 MiB) (#3210)
- inkling: decode step 8.38 -> 6.21 ms (Inkling-2-Mini temp 0, 700 tokens: prose 108 -> 143.6 tok/s without the lookahead; with it code 122 -> 154.8, repetitive text 189 -> 205.3 tok/s) (#3216)
- inkling: one host copy per forward call, tiled router and gate loads (Inkling-2-Mini temp 0, 700 tokens: prose 143.6 -> 149.2 tok/s without the lookahead; with it code 154.8 -> 162.4, repetitive text 205.3 -> 219.8 tok/s) (#3217)
- inkling: one-row calls run the attention and MoE conv sites inside the block mix, bit-equal (Inkling-2-Mini temp 0, 700 tokens without the lookahead: prose 149.2 -> 151.1, code 148.6 -> 150.9 tok/s) (#3218)
- inkling: prompt pass 510 -> 5656 tok/s at 3111 tokens and 252 -> 4801 at 29505 (attention and gates as GEMMs, grouped NVFP4 / MXFP8 expert GEMMs, 1024-row segments) (#3227)
- inkling: decode 170 -> 202 tok/s with the lookahead and 155.7 -> 177.4 without (10 prompts x 700 tokens): int8 dense projections for calls of up to 8 rows, the draft as one CUDA graph (#3228)
- inkling: decode with the lookahead 202.4 -> 228.9 tok/s (10 prompts x 700 tokens): draft rows chosen by the measured hit rate, one LM-head pass per lookahead call [BACKLOG-B-90] (#3229)
- inkling: decode 229.0 -> 256.2 tok/s with the lookahead and 177.4 -> 211.3 without (10 prompts x 700 tokens), bit-equal: mix and gate kernels of calls of up to 8 rows with compile-time counts [BACKLOG-B-91] (#3230)
- inkling: decode 256.5 -> 268.1 tok/s with the lookahead and 212.1 -> 224.0 without (10 prompts x 700 tokens), bit-equal: attention and router kernels of calls of up to 8 rows with compile-time counts, attention grid no longer sized by the configured context [BACKLOG-B-92] (#3231)
- inkling: decode with the lookahead 267.6 -> 270.7 tok/s (10 prompts x 700 tokens), draft call 1.19 -> 0.92 ms: a drafted call's rows get their draft context under the call [BACKLOG-B-93] (#3232)
- inkling: 962 MiB less VRAM at 2 x 65536 context (31005 -> 30043 MiB), a context token costs 36 KB per slot instead of 44: local draft layers keep their K/V in a window ring, no paged KV pool behind the forward [BACKLOG-B-94] (#3233)
- inkling: 6634 MiB less VRAM after start at 2 x 90112 context (30967 -> 24333 MiB): context K/V of the forward and the draft commit as a sequence grows, text byte-equal [BACKLOG-B-95] (#3235)
- memory: one ledger for reserved, uncommitted VRAM instead of 2: GrowRows books on vram_reserved_uncommitted, VRAMAllocator::plan() removed (#3240)
- inkling: engine arena 257.9 -> 138.0 MiB reserved: no APA attention scratch for a model that runs its own forward (#3242)
- mtp: 192 MiB less VRAM at start on Qwen3.8-27B: the MTP head KV commits a sequence slot at its first use (mtp_workspace 583.9 -> 327.9 MiB held + 64 MiB of KV instead of 256) (#3247)
- kv: a growable KV pool starts as a 512 MiB buffer instead of 25 % of its plan: Qwen3-8B 14148 -> 8950 MiB after start, the first 8k prompt pays 232 -> 281 ms once (#3250)
- inkling: 826 MiB less host memory after a 54348-token prompt (2579 -> 1753 MiB anonymous): conv-state checkpoints behind the resume window are freed [BACKLOG-B-97] (#3251)
- memory: Qwen3.8-27B holds 2571 MiB less host RAM after start (5961 -> 3390 MiB RSS): the 32 pinned snapshot slabs of the warmup are released; KV host spill and snapshot store appear in the host audit (#3252)
- memory: the banned-token cache allocates through VRAMAllocator: 60 -> 59 files and 322 -> 319 sites outside the memory layer; the host load peak is the mapped checkpoint (18701 of 19068 MiB file-backed) (#3253)
- memory: the speculation buffers allocate through VRAMAllocator: 59 -> 58 files and 319 -> 306 sites outside the memory layer, 79.5 MiB of verify state scratch on Qwen3.8-27B now in the audit (#3254)
- memory: the SWA snapshot slab, the GDN slot table and the pipeline history allocate through VRAMAllocator: 58 -> 55 files and 306 -> 299 sites outside the memory layer (#3255)
- memory: the MoE routing pool allocates through VRAMAllocator and the pool-less gating takes its four arrays all-or-none: 299 -> 288 sites outside the memory layer (#3256)
- memory: the verify scratch and the grown small-M scratch allocate through VRAMAllocator: 55 -> 54 files and 288 -> 276 sites outside the memory layer (#3257)
- memory: the per-request prefill metadata takes and releases its buffers through device_alloc_all: 54 -> 51 files and 276 -> 254 sites outside the memory layer (#3258)
- memory: the NVFP4 decode cache build takes and releases its scratch through device_alloc_all: 51 -> 50 files and 254 -> 240 sites outside the memory layer (#3259)
- memory: the FP8 and NVFP4 quantize scratch releases through device_free_all: 50 -> 49 files and 240 -> 231 sites outside the memory layer (#3260)
- memory: the graph runner's pool-less fallback takes its device state through device_alloc_all: 49 -> 48 files and 231 -> 203 sites outside the memory layer; diagnostics.graph_slot_pool=false runs that fallback (#3261)
- memory: the graph decode fallbacks take their block tables through device_alloc_all: 48 -> 47 files and 203 -> 186 sites outside the memory layer; diagnostics.graph_slot_pool=false now also runs the block-table and ragged-prefill fallbacks (#3262)
- memory: the MTP workspace, the perplexity capture and the batch upload buffers go through device_alloc_all: 47 -> 45 files and 186 -> 164 sites outside the memory layer (#3263)
- memory: constraint buffers, sampling fallbacks, chunked-prefill scratch and small executor buffers go through device_alloc_all: 45 -> 38 files and 164 -> 134 sites outside the memory layer (#3264)
- memory: weight memory has one acquisition point, weights_alloc / weights_free: 38 -> 36 files and 134 -> 113 sites outside the memory layer (#3265)
- memory: the executor weight caches take and release their bulk and scale buffers through device_alloc_all: 36 -> 32 files and 113 -> 97 sites outside the memory layer (#3266)
- memory: the last 31 files with direct driver memory calls go through device_alloc_all: 32 -> 1 files and 97 -> 2 sites outside the memory layer (#3267)
- memory: the NVFP4 dequant fallback workspace and the chunk-capture scratch are taken at first use: Qwen3.8-27B holds 298 MiB less after start (engine arena 518 -> 220 MiB), Qwen3-8B 224 MiB less (#3269)
- kv: an idle KV pool gives its free committed tail back to the driver: Qwen3-8B 14836 -> 12010 MiB after 120 s without a request (kv_cache.idle_release_s), cached prefixes stay (#3270)
- memory: one file calls the driver for plain device memory: the allocation allowlist is empty (2 -> 0 sites outside the memory layer) and 29 direct calls inside it go through device_alloc_all; I1 done (#3273)
- memory: the GEMM probe scratch is taken at first use: 32 MiB less engine arena on Qwen3.8-27B (220 -> 188 MiB) and Qwen3-8B (316 -> 284 MiB) (#3274)
- memory: an I4 gate counts the readings of free device memory that feed a size: 45 -> 35 in 19 -> 17 files, log lines and audits read through vram_diag_mem_info (#3276)
- memory: four sizing sites read the card size or a measurement instead of free device memory: I4 readings 35 -> 31 in 17 -> 15 files (#3277)
- memory: fit guards for a size already chosen go through vram_fits: I4 sizing readings 31 -> 24 in 15 -> 12 files (#3278)
- memory: fit guards, log measurements and the pre-upload resolvers stop reading free device memory for a size: I4 sizing readings 24 -> 10 in 12 -> 8 files (#3279)
- memory: the 8 sizes chosen after the upload read imp's own ledger instead of free device memory: I4 sizing readings 10 -> 2 in 8 -> 2 files, I4 done (#3280)
- memory: an I5 gate counts hand-written release sites outside src/memory/: 233 in 78 files and 8 owner-or-view flags, three leaks closed (#3282)
- memory: an I3 gate counts where a captured graph can hold an address that moves: 11 regrow sites, 6 of 8 captures read no generation, 87 StableSpan mints unwrapped (#3283)
- runtime: 22 Engine device buffers are VramOwned: hand-written release sites 233 -> 211 in 78 -> 70 files (#3285)
- runtime: every captured graph checks one graph epoch before replay: graph captures without a generation check 6 -> 0 of 8, one invalidation entry point replaces 3 hand-written lists (#3289)
- model: 3 per-architecture lists in the loaders are profile fields: a new architecture states norm-gamma form and GGUF support in its profile row or a test fails (#3294)
- exec: 43 executor device buffers are owned (MoEWorkspace and QuantScratch are move-only): hand-written release sites 211 -> 170 in 70 -> 62 files (#3296)
- memory: 119 kernel-static, quant, pre-dequant, scratch, expert-cache and Inkling device buffers are owned (LeakedStatic for statics, ViewOrOwned for arena-or-private): hand-written release sites 170 -> 77 in 62 -> 23 files, owner-or-view flags 8 -> 2 (#3297)
- memory: runtime buffers, weights and weight-cache entries are owned (WeightOwned/WeightSet, move-only cache entries): hand-written release sites 77 -> 15 in 23 -> 6 files, owner-or-view flags 2 -> 1 (#3298)
- memory: no buffer a captured graph can bake is regrown without an epoch bump: unguarded regrow sites 11 -> 0 (7 guarded by a bump, 4 marked not bakeable with a reason the gate checks for) (#3299)
- exec: exec and runtime arena takes are kept as StableSpan members: G3 discarded proofs 84 -> 41 (#3302)
- compute: the WY GDN scan kernels reachable only from tests are deleted: 918 lines in 2 files, 3 tests (#3303)
- compute: compute, quant, vision and audio arena takes are kept as StableSpan members: G3 discarded proofs 41 -> 0 (#3305)
- quant: the always-true cutlass_sm120_nvfp4_available() and its 7 guards with 2 dead arms are deleted: 144 lines out, 129 in (#3307)
- compute: Inkling global attention reads K/V through a block table: 4 decode kernels and the GEMM form (8192-key gather tiles, 16 MiB), the forward passes an identity table (#3308)
- exec: Inkling's 9 global K/V layers live in the paged KV pool: private ctx_ buffer deleted, prefix cache on, pool capped at slots x max_seq_len (#3310)
- compute: the drafter head norm + RoPE kernel is one compute primitive (head_norm_rope_fp16) with a no-norm arm; DSpark calls it, 28 kernel lines out of src/runtime [BACKLOG-B-119] (#3315)
- exec: the LM-head route is one pure decision for serving, perplexity, prompt logprobs and the draft argmax head: 4 pasted tier blocks -> 1 [BACKLOG-B-112] (#3314)
- compute: the split-K reduce's Q8_1 epilogue is a per-call launcher argument, not a process global: 1 of 3 executor-to-kernel globals gone [BACKLOG-B-115] (#3316)
- runtime: an explicit EngineConfig default wins over imp.conf: 4 sentinel-bridged fields become std::optional, 3 serving-time flags move to EngineRuntimeState (#3321)
- runtime: decode lanes test one need bitset: 5 hand-kept field predicates become 7 masks over 11 bits, all 131072 field combinations land on the old lanes (#3320)
- compute: the 10 raw-pointer paged decode launchers take one PagedDecodeArgs built with designated initializers: 16-22 positional parameters -> 1 at 13 call sites [BACKLOG-B-133] (#3324)
- quant: the MXFP4 weight drops its dead free function and owner flag: hand-written release sites 15 -> 12 in 6 -> 5 files [I5] (#3323)
- exec: Inkling's conv state and 40 sliding K/V rings are one engine-owned per-slot slab: 81 forward allocations per slot -> 1 for every slot, 1178238976 B per slot unchanged [BACKLOG-B-111] (#3326)
- exec: executor.h holds only a forward declaration of DispatchPolicy: TUs whose include closure reaches core/dispatch_policy.h 197 -> 160 (exec 57 -> 34) [BACKLOG-B-123] (#3325)
- runtime: the last 4 sentinel-bridged EngineConfig fields become std::optional: an explicit empty mmproj path, -1 reserve or 0 blocks wins over imp.conf, 0 sentinel bridges left [BACKLOG-B-129] (#3328)
- tools: imp-server, imp-cli and mtp_auto headers forward-declare RuntimeConfig: TUs whose include closure reaches runtime/config.h 117 -> 98 [BACKLOG-B-123] (#3330)
- exec: Inkling's draft rings and lookahead buffers are planned in the per-slot slab at init: 11 first-forward allocations per lookahead slot -> 0, 196458752 B per region [BACKLOG-B-111] (#3331)
- quant: gemm_nvfp4's fallback dequant workspace is a per-call argument the executor owns, not a process global: provider setter and 4 statics deleted, 2 of 3 executor-to-kernel globals gone [BACKLOG-B-115] (#3329)
- compute: the 6 Tensor-level paged decode entry points take one PagedDecodeTensorArgs with a per-call split-K scratch: 17-20 positional parameters -> 1 at 62 call sites, the thread_local scratch global and its setter / getter deleted [BACKLOG-B-133] (#3332)
- exec: the small-M activation tag retires a producer stamp when view_tokens hands out its buffer: 7 manual smallm_xq_forget_ calls -> 0, fusion-state members 17 -> 14 [BACKLOG-B-113] (#3335)
- compute: the GDN batched scan, fused KV-write RoPE and QK-norm RoPE launchers take one args struct built with designated initializers: 21-26 positional parameters -> 1 at 23 call sites, 14+-parameter declarations 62 -> 57 [BACKLOG-B-133] (#3334)
- compute: the 3 cuBLASLt launchers take one LtGemmArgs / LtGemmBatchedArgs: 19-23 positional parameters -> 1 at 30 call sites, lt_gemm_ex still strides 0 and batch 1 [BACKLOG-B-133] (#3337)
- exec: the per-forward GEMM mode travels in GemmContext: 4 executor flags -> one GemmMode, member refs 55 -> 17 lines, the small-M save / flip / restore gone [BACKLOG-B-114] (#3338)
- exec: every weight handle carries its fp16 / fp8 / nvfp4 cache entries and Phase 4 refuses a tier without its entry: 16 dispatch lookups by source pointer read the handle, runtime lookup lines 45 -> 30 [BACKLOG-B-110] (#3339)
- quant: the NVFP4 producers hand out owners (NvFP4Owned, NvFP4MoEOwned, CutlassNvFP4Owned) over plain view structs: hand-written release sites 12 -> 6 in 5 -> 3 files, owner-or-view flags 1 -> 0 [I5] (#3341)
- compute: the single-sequence and chunk-parallel GDN scans, ssm_scan_prefill and try_apa_paged_prefill take one args struct built with designated initializers: 18-21 positional parameters -> 1 at 44 call sites, 14+-parameter declarations 54 -> 47 [BACKLOG-B-133] (#3343)
- exec: the allocating MoE routing, the gpt-oss MXFP4 converter and the MTP workspace hold their buffers in DeviceOwned owners: hand-written release sites 6 -> 0 in 3 -> 0 files [I5] (#3344)
- exec: the prenorm and norm-fold handoffs are BufferStamps that a view of norm_out_ retires and a block entry view carries: fusion-state members 14 -> 7, the router prenorm travels in MoeFfnContext [BACKLOG-B-113] (#3345)
- inkling: 6 audit leftovers on Inkling: guards throw (allowlist 24 -> 19 exits), one rms_norm_rows, latches in the engine, draft at init, 4 forced fields in rt_, engine.h fan-in 98 -> 77 TUs (#3347)
- compute: the sparse-attention selectors, the paged APA prefill, the Mamba-2 decode scans and grouped conv, and mtp_apply_mrope take one args struct built with designated initializers: 16-20 positional parameters -> 1 at 26 call sites, 14+-parameter declarations 47 -> 40 [BACKLOG-B-133] (#3349)
- exec: the GemmMode travels from the caller into the FP8 x FP8 GEMMs, the small-M producers and the 4 M=1 fusions (cur_mode_ reads 12 -> 0), and 29 tier lookups read WeightHandle::entries instead of pointer-keyed maps (runtime lookup lines 30 -> 1) [BACKLOG-B-114] [BACKLOG-B-110] (#3350)
- compute: the NVFP4 HW quant pair, the GDN decode scan, the MTP slot scan and multi-slot feeds, the QSA gather, the PLE conv, the DSpark attention and the Gemma PLI combine take one args struct built with designated initializers: 14-17 positional parameters -> 1 at 30 call sites, 14+-parameter declarations 40 -> 30 [BACKLOG-B-133] (#3352)
- compute: the last 29 launchers with 14-20 positional parameters take one args struct built with designated initializers (MoE dp4a gate+up x8, FA2 / cuBLAS / hd512 prefill tiers, MTP draft, GDN reference scan, MLA absorbed, router, rope, Workspace::init, ...): 14+-parameter declarations 30 -> 0 [BACKLOG-B-133] (#3357)
- inkling: Inkling-2-Mini perf row in tests/perf_baseline.json, checked by make verify-inkling: tg128 386.82, pp512 6291.27 tok/s; a stored tg128 10 % above the measurement fails it (#3358)
- quant: the leftover CUTLASS names say what they are: StorageTier::CUTLASS_NVFP4 -> NVFP4_SFATOM, NVFP4 -> NVFP4_LINEAR, 102 identifiers and 7 files renamed, cutlass mentions in src 910 -> 47 lines [D-12] (#3360)
- tidy: 4 more checks fail the lane (slicing, rvalue-not-moved, missing-std-forward, concurrency-mt-unsafe: 91 findings -> 0, 4 real bugs fixed) and tests/ joins it (515 TUs, own .clang-tidy for measured test idioms, 47 findings -> 0) (#3362)
- tidy: device headers (.cuh) and body fragments join the header filter (127 error findings -> 0, 26 fixed, 1 memcpy-into-half2 UB) and a header-only change is linted through up to 3 including TUs (#3368)
- verify: verify-fast runs make verify-inkling (smoke + Inkling perf row) when the diff touches Inkling, KV, BlockPool, scheduler or src/memory/ paths, else one SKIP line; forced leg 42 s, mutant tg128 +10 % FAIL [BACKLOG-B-142] (#3369)
- triage: B-61 / B-64 / B-85 closed WONTFIX with numbers, B-59 / B-60 narrowed to one slice each (+3.8 % / +11.7 % Flash-Next), Inkling-2-Mini perf row re-pinned tg128 386.82 -> 403.05, pp512 6291.27 -> 6674.69 (#3370)
- architecture-audit rests: init writes into config_ 27 -> 0 (C-9), Phase 4 tiers from handle entries (D-3), gemm.h fan-in 139 -> 95 TUs (X-4), a dry KV pool at decode arms the StreamingLLM valve instead of cancelling, D-4 / D-7 / D-10 / D-14 closed (#3372)
- gemm: gemm.fp8_ffn_proj puts Gemma-4's dense BF16 FFN weights on the FP8 row-scale decode sidecar: decode 213.0 -> 226.2 tok/s (+6.2 %), KL 0.00264 nats, top-1 99.06 %, default off [BACKLOG-B-141] (#3373)
- verify: the Inkling-2-Mini perf row gates at its own 5 % (decode and prefill) instead of the top-level 8 %, other models keep 8 % [BACKLOG-B-142] (#3377)
- gemm: gemm.fp8_ffn_proj defaults to auto = on for Gemma-4 NVFP4 checkpoints (BF16 dense MLP on the FP8 decode sidecar, decode +7.0 %), off for the all-BF16 E4B (top-1 98.25 %) and every other arch [BACKLOG-B-141] (#3378)

### Fixed
- server: pictures keep their place in the prompt and image requests keep their tools (Qwen3.8-27B: appended screenshot reuses 22752 of 23073 prompt tokens, was 0 of 17603; TTFT 2040 -> 168 ms) (#3207)
- server: pictures in OpenAI tool messages move to the next user turn (#3215)
- server: every streamed thinking block is signed over its own text (#3220)
- inkling: a reply with thinking on ends at the model's own stop (#3221)
- inkling: runtime.no_vision skips the Inkling vision tower (1133 MiB); at 2 x 90112 context the int8 decode projections then fit: 237.1 -> 270.2 tok/s [BACKLOG-B-96] (#3239)
- memory: the library reserve no longer counts lazily committed pools twice: Inkling-2-Mini 2579 -> 1251 MiB charged, accounted share of device memory 104.7 -> 99.9 % (#3268)
- memory: the snapshot host tier pins its slabs ahead on a worker: 17 pinned-host allocations (1351.5 MiB) on the request path of Qwen3.8-27B -> 0, check-alloc-interpose green again (#3271)
- inkling: a new request no longer decodes on the slot of a finished one: since #3270 every request after a reply of more than 256 tokens failed on a 2-slot server (0 of 9 served -> 9 of 9) (#3272)
- server: a request cancelled before it holds a recurrent slot no longer zeroes another sequence's GDN/SSM state; channel marker ids reset on model swap (#3284)
- tokenizer: the llm-compressor export of Kimi-Linear names 12 of upstream's 17 specials: the 5 tool-call slots get their upstream names, tool-call markers encode as 4 single ids instead of 29 byte tokens (parity 54 of 55 -> 55 of 55 strings) (#3286)
- exec: 31 exits of 18 GEMM and launch wrappers that left their output unwritten behind a log line throw; a gate counts the remaining 29 log-and-return exits in 18 files (#3288)
- server: a model swap, suspend or unload waits for in-flight handlers instead of freeing the tokenizer under them; a request built for another load is refused at submit (bounded wait 60000 ms, then 503 + Retry-After: 1) (#3291)
- runtime: one cancel entry point releases every per-request table: 11 hand-written teardown lists -> 1, a disconnected request no longer leaks its spec_suffix_idx_ entry and cannot be finished after it was cancelled (#3295)
- exec: the native NVFP4 MoE cache copy erases the expert keys it releases: no nvfp4 or cutlass_nvfp4 entry stays keyed by a freed block, dead re-key block removed (#3300)
- server: a request for a feature the loaded model's forward does not implement gets 400 instead of 200 without it: one EngineCapabilities table, 6 features, Inkling-2-Mini answers no to logit_lens, sae, lora, control_vector, phrase_ban (#3301)
- exec: Inkling slots are bound on the request id, not the first KV block id: decode rows carry InferenceState::h_seq_ids, an unbound id throws, 0 KV block reads left in the Inkling path, verify-fast gains an Inkling serve smoke (2 slots, 11 requests) (#3304)
- server: /metrics reads a per-step worker snapshot instead of live engine state: 11 racy accessors -> 0 (#3306)
- core: log-once latches re-arm on every model load: 70 of 74 static flags moved to one registry (#3311)
- exec: a failed shared-workspace grow keeps the old buffer and throws for the 6 callers without a fallback instead of leaving the workspace null [BACKLOG-B-106] (#3312)
- exec: 6 more log-and-return exits that left a half-built result fail: allowlist 29 -> 24 exits, 18 -> 17 files [BACKLOG-B-108] (#3313)
- runtime: Inkling's graph demotion reports a reason: inkling_own_forward instead of graphs=0(none), 1 site turns the graph flag off (#3318)
- exec: the 19 designed log-and-return fallbacks are visible: one WARN per model load naming the cost and imp_fallback_total{site} on /metrics (14 sites), every allowlist row carries a reason [BACKLOG-B-108] (#3322)
- runtime: Engine::init fails when its stream create or the executor workspace allocation fails instead of loading half-built: 2 discarded results checked, 3 dead (void) casts gone [BACKLOG-B-106] (#3327)
- memory: the snapshot refill worker publishes a pinned slab before it drops pin_mu_ (demotions read 1 of 2 once); token id 0 passes PrefillDecodeStep; 2 paged oracle tests run split-K with a scratch (#3333)
- kv-init: Qwen3.8-27B-Q8_0 GGUF serves again (mix10 10 of 10, 0 before): a rejected GGUF plan grants the NVFP4 decode cache nothing, its second pass stops at the grant, the IMMA planes keep only what is left after one sequence [BACKLOG-B-138] (#3361)
- memory: MemAccount outlives every static owner: the Inkling test fixture freed weights into a destroyed MemAccount at exit (rc 139, double free); fixture now released in a gtest Environment, LeakedStatic workaround gone (#3364)
- quant: stream-K tile GEMM fences the async proxy before releasing a ring stage: fused SwiGLU-quant relaunches that differed 18-65 of 20000 now 0 of 20000 [BACKLOG-B-136] (#3365)
- server: Gemma-4 tool calls work: <|tool_call> / <tool_call|> / <|"|> leave the engine ban list and required / named tool_choice run unforced like vLLM: Gemma-4-26B auto 0 -> 20 of 20, required HTTP 400 -> 20, named 17 -> 20 [BACKLOG-B-143] (#3371)
- model: the MTP head pre-check counts a GGUF head's FP16 bytes and the upload reserve: Qwen3.8-27B-Q8_0 skips its head with 1 WARN instead of 15 ERROR lines, WONTFIX on 32 GB [BACKLOG-B-140] (#3374)
- build: the full build is warning-free: 10 compiler warnings at 8 sites -> 0 (default member initializers for 3 aggregates, a shadowing json alias, an out-of-bounds test pointer, a dangling else) (#3380)

### Internal
- inkling: KLD, top-1 and PPL against the transformers reference per call form (#3223)
- skills: kernel-tuning skill, first-version checklist of 13 measured properties (Inkling-2-Mini 26.36-27.94 -> 152.3 tok/s came from them), hot/cold binding classification, 9 refuted levers (#3224)
- compute: hot/cold bench for the M=1 FP16 GEMV; 8 load-order and PDL variants are bit-equal and cold-equal (4096 x 2304: 14.86-15.34 us vs 15.08 shipped), kernel rework REFUTED (B-87) [BACKLOG-B-87] (#3225)
- deps: Bump open-webui/open-webui (#3226)
- Build check saves ccache on a PR only from 30 misses and uploads imp-server alone; slim CI toolchain image (1104 MB vs 5007 MB compressed) built by a new workflow (#3236)
- Build, clang-tidy, PTX fallback and Sanitizers run in the slim CI image (1104 MB instead of 5007 MB compressed), their apt steps are gone (#3238)
- deps: Bump the github-actions group with 3 updates (#3237)
- memory: make vram-touch-audit runs the VRAM touch audit of one model with a fixed workload and a review list; the model-port checklist takes VRAM as an acceptance step (#3243)
- memory: make vram-touch-audit fails on a pool that holds 64 MiB or more mostly unwritten and has no baseline row; baselines for 4 models (Inkling-2-Mini, Qwen3-8B, Qwen3.8-27B, Flint) (#3244)
- memory: first host-RAM measurement per model: Inkling-2-Mini peaks at 37.5 GiB while loading 18.19 GiB of weights (2.06 x), Qwen3.8-27B at 1.27 x, Qwen3-8B at 1.46 x (#3245)
- clang-tidy on a changed .cu file works in the slim CI image again: an empty curand_mtgp32_kernel.h stub where the toolkit has no cuRAND (main red since #3238 on 3 pushes) (#3248)
- memory: I2 is done with its pinned residue: 0 allocations while serving at batch 4, 3 calls (0.7 MiB) once at the first JSON request, 17 ms on Qwen3-8B (#3275)
- audit: architecture audit 2026-11-24: 40 findings on 3 axes (control plane 14, data plane 15, cross-cutting 11), 3 re-read and confirmed, 31 backlog rows (#3281)
- clang-tidy blocks inside Build, the Sanitizers filter reads a gated list, fuzz_wav added, dormant Test job removed (#3287)
- gpu: 9 model env vars that no target set reach their suites (make test-e2e 4 -> 7 groups, green on the RTX 5090), a gate holds all 29 model variables under tests/ to wired or listed (7 listed) (#3290)
- gates for PDL registration, per-static reset and the architecture map (#3292)
- imp-bench (5 sources) builds in the nightly run (1 step in Build on schedule and dispatch, 0 on pull requests); 6 backlog rows brought to their merged state, 6 rows added (B-129 .. B-134), 13 audit findings marked FIXED (#3293)
- each of audit C-1 to C-6 has a regression test that fails on revert: 7 new tests, 4 CPU (#3309)
- audit: 5 merged findings show FIXED in the audit ledger (C-4, C-5, C-6, D-15, C-14), flaky NVFP4 SwiGLU-quantize test is backlog row B-136 (#3317)
- verify: make verify-fast and make verify run the I2 alloc-interpose gate as 1 row (pins 0 / 3 serving allocations), IMP_VERIFY_SKIP_INTERPOSE=1 opts out (#3319)
- audit: 8 ledger rows reverted by #3334 are restored (B-111, B-115, B-123, B-129, C-9, D-4, D-9, X-4), S3a/S3b marked merged (#3336)
- lanes: test-suite audit phases 1-3 (859 suites, 34 mutants) and the CPU-lane cuts: ctest -L unit 12.02 -> 2.37 s, 13 redundant cases removed with mutant proof, clean test-core 931 -> 882 CPU-s (#3351)
- roadmap: backlog rows B-137 uncached_fallback dense weights on 4 models, B-138 Qwen3.8-27B-Q8_0 GGUF serves 0 tokens, B-139 NVFP4 tensor-scale mutant survives 7 suites (#3353)
- lanes: test-suite audit GPU lanes: make test-gpu 1022.51 -> 322.19 s, 56 timing cases into an opt-in test-bench, 69 host cases into the CI lane, 40 redundant cases deleted with mutant proof, dead Phase 2C IMMA code removed (#3354)
- quant: Nvfp4QuantRefTest.Fp16ToNvfp4TensorScaleIsAbsmaxOverSix pins the NVFP4 tensor scale of quantize_fp16_to_nvfp4: mutant M-NV1 (divisor 6 -> 4) green -> red [BACKLOG-B-139] (#3355)
- skills: add-model-arch: a port runs on the shared engine (GraphExecutor, WeightRegistry, KVCache + BlockPool, Scheduler ids, prefix cache), never a private runtime: Inkling's 9378-LOC own runtime needed D-4 S1-S6 to fold back (#3356)
- config: the recurrent snapshot host tier stays on by default for GDN hybrids: Qwen3.8-27B decode 204.9 vs 204.7 tok/s with it, later-turn TTFT median 589 vs 5244 ms, cached 606048 vs 0 of 610.7k tokens (#3359)
- roadmap: B-137 measured: uncached_fallback (FP16 GEMV) is 47.90 % of the Gemma-4-26B decode kernel time and 9.05 % on Nemotron-3-Nano; gemm.fp8_attn_proj=on gives +16.1 % / +3.2 % decode, default unchanged [BACKLOG-B-137] (#3363)
- roadmap: backlog rows B-140 Q8_0 GGUF serves without MTP (BF16 head upload fails), B-141 FP8 decode route for Gemma-4 BF16 FFN weights (16.1 % of decode), B-142 verify-fast skips the Inkling perf row (#3366)
- roadmap: B-137 decode-quality check: gemm.fp8_attn_proj=on on Gemma-4-26B gives KL mean 0.00449 nats but top-1 agreement 98.53 % over 5100 teacher-forced decode positions, default stays off [BACKLOG-B-137] (#3367)
- roadmap: backlog row B-144: Qwen3.8-27B-NVFP4-QAD ships an incomplete MTP head, the DaisyRose sibling head drafts at 30.5-67.0 % acceptance (#3379)
- pipeline: PR runs save no ccache (Save ccache 38 s -> skipped), push concurrency per commit, nightly inside 01-07 UTC (schedule lag +9.3 h), fuzz corpus kept (0 -> 6172 files), clang-tidy and deps in the CI image, timeouts on 19 of 19 jobs (#3375)
- the doc gates are warning-free: docs_lint 54 -> 0 warnings, 37 drifted citations -> 0, 51 stale verified headers re-checked (14 claims corrected), 6 pointers to squashed commits fixed (#3381)

## [0.70.0] - 2026-11-21

### Added
- models: nvidia/Qwen3.8-27B-NVFP4-QAD is a supported row (PPL 4.5326 against 4.6018, decode 89.51 tok/s), an incomplete MTP head names its missing tensors (#3178)
- vision: Qwen3.8-27B-NVFP4-QAD takes image input, vision model_type qwen3_5_vision joins the Qwen3-VL tower family (333 tensors assigned, 878.8 MiB, vision_sight_check 8/8 against 2/8 constant; before: text-only, image_input false) (#3196)
- spec: an incomplete embedded MTP head is completed from a neighbouring checkpoint whose head equals it byte for byte (Qwen3.8-27B-NVFP4-QAD, 11 of 15 tensors: server 70.1 / 76.9 -> 222.3 / 232.1 tok/s over 800 tokens without speculative.mtp_head, 1.3 s at load) (#3197)

### Changed
- gdn: native FP8 gate projections are served from the checkpoint bytes (10 of 94 FP8 weights on Qwen3.8-27B-NVFP4-QAD were dequantized per token) (#3176)
- gdn: M=1 fused input GEMV also on checkpoints with an alpha|beta pack (Qwen3.8-27B-NVFP4-QAD tg128 87.75 -> 89.18 tok/s without MTP) (#3177)
- gdn: FP8 GDN projections join the M=1 norm fold on mixed NVFP4+FP8 checkpoints (DaisyRose-27B-NVFP4 tg256 81.43 -> 83.59 tok/s, Qwen3.8-27B-NVFP4-QAD 92.54 -> 93.11) (#3182)
- spec: hybrid verify writes a second state snapshot, one of two MTP drafts accepted adopts it instead of re-forwarding (Qwen3.8-27B-NVFP4 MTP k=2: 111.2-115.2 -> 123.8-128.1 tok/s, 18.4-19.3 -> 16.7-17.2 ms/verify, +79.5 MiB) (#3194)

### Fixed
- attention: one-row decode on FP8 q/k/v after an NVFP4 producer read an unnormalised row (Qwen3.8-27B-NVFP4-QAD without MTP: degen_suite 10 FAIL -> 0) (#3179)
- cli: --perplexity commits its KV pool up front (Qwen3.8-Flash-Next --prefill-chunk-size 1: 'insufficient KV capacity' -> PPL 5.3168, pool 100 -> 430 blocks at init) (#3185)
- loader: a checkpoint of an unknown architecture is refused as 'unsupported architecture' in 220 log lines (Nemotron-3.5-Bolt: 29087 lines, 'invalid or corrupt model file') (#3187)
- gemm: FP16 prompt GEMMs keep one cuBLASLt algo per shape, prefix-cache resend bit-equal on Gemma-4-26B Modelopt (make test-e2e rc 2 -> 0; pp512 25100 -> 22337 tok/s, pp2048 33960 -> 33076) (#3188)
- spec: graph-captured verify chunks up to 4 rows read FP16 activations, MTP no longer parts from plain greedy at 3.9-12.2 nats on JSON (Qwen3.8-27B-NVFP4: first differing token gap 12.180 -> 0.002 nats, make test-gpu rc 2 -> 0; MTP 122.5-132.6 -> 114.9-116.9 tok/s, plain 97.2) (#3190)
- gates: make verify runs a smoke or parity checkpoint from the model store when models/ lacks its link (verify full on this box: 3 Qwen3.8-27B gates SKIP -> PASS, decode-route parity -1.83 %) (#3191)

### Internal
- verify: full verify smoke-tests one-row decode on Qwen3.8-27B-NVFP4-QAD without MTP (v0.69.1: one token 8 times in a row, main: PASS) (#3180)
- verify: `imp-cli --perplexity-decode` scores the per-step decode route, full verify gates it on Qwen3.8-27B-NVFP4-QAD (#3179 reverted: 5.3812 -> 10.0269, chunk-size-1 arm blind at 5.3669) (#3181)
- models: Qwen3.8-27B-NVFP4-QAD decode row 89.51 -> 93.11 tok/s after #3182 (3 process starts: 93.14 / 93.09 / 93.10) (#3183)
- models: RadixArk/DaisyRose-27B-NVFP4 is a supported row (PPL 4.5762 against 4.6018, decode 83.59 tok/s, degen_suite 0 FAIL with and without the MTP head) (#3184)
- skills: decode_path_parity on LFM2.5-24B reads the prefix rows (A4 prefix 13.8799, A16 prefix 15.3408 / 15.6544 on the same 1667 decode rows) (#3186)
- gates: degen_suite kv-growth runs on a pool larger than the context (SKIP -> PASS, 2475 -> 3712 blocks), make test-e2e runs all 4 groups after a red one (#3189)
- gates: make test-e2e runs the 6 Gemma4ModelTest/Gemma4GraphsTest tests (SKIPPED -> OK on the NVFP4 checkpoint), make test-quantize judges 2 of 3 prompts (rc 2 -> 0) (#3192)
- spec: identity tests price every speculated token on the plain decode route and gain two n-gram arms (17-row chunks: max 0.019 nats; DSpark/DFlash max 2.459; #3190 mutant 3 and 2 tokens above 3.272 vs 1) (#3193)
- gates: decode-route PPL parity gates one checkpoint per model class, verify-fast gains the dense NVFP4 row (1 -> 7 rows, step arm -3.57 .. +1.13 % against a +3 % limit, +22.7 s on verify-fast) (#3195)
- deps: cpp-httplib v0.66.0 -> v0.67.0 (7800c3dc; upstream: SSLServer drains before close, Headers::erase with an aliased key, client keep-alive fixes) (#3198)
- skills: make verify-fast takes 103 s without the perf gate and 115 s with it (skill said 18 s / 36 s) (#3199)
- roadmap: rows 125-129 record five proposals (speculation on sampled constrained turns and budgeted think blocks, prefix cache on NVMe, FP8 KV from checkpoint scales, candidate-path MTP verify, per-request LoRA in one batch), none measured (#3200)
- roadmap: row 127 closed as wrong (checkpoint KV scales are read since 2026-11-02, bit-equal to legacy on local exports), rows 130-132 record three imp-quantize proposals, LIMITATIONS drops "no consumer in the tree" (#3201)
- roadmap: row 133 records imp-quantize --act-scale as refuted on Qwen3-0.6B (prefill PPL 28.1764 vs 28.1488 / 28.7306 / 28.5281 at headroom 1 / 2 / 4, not monotonic) (#3202)
- roadmap: row 133 adds the Qwen3.8-27B arm of imp-quantize --act-scale (prefill PPL 4.5413 vs 4.5484 / 4.5463 at headroom 1 / 2, decode route 5.4658 vs 5.4631 / 5.4623: no gain, not shipped) (#3203)
- quant: Qwen3.8-27B calibrated on its RTN export reads PPL 4.5413 against 4.6018 for the uncalibrated -vllm export (decode route 4.4712 vs 4.5044, tg 96.99 vs 96.87 tok/s, degen_suite 0 FAIL) (#3204)
- quant: Qwen3.8-27B-NVFP4-vllm is the AWQ-calibrated export since 2026-11-21 (PPL 4.6018 -> 4.5392, MTP serving 207.66 vs 207.81 tok/s on 30 prompts, vLLM 0.31.0 loads it at 71.29 tok/s, make verify green) (#3205)

## [0.69.1] - 2026-11-19

### Changed
- moe: host experts pin with a flat 6 GiB RAM headroom instead of max(6 GiB, 10 %) (Flash-Next at 69.7 GiB available: unpinned 63.8 -> pinned 102.6 tok/s) (#3170)

### Fixed
- api: mean-pooled embeddings pool after the final RMSNorm, unenforceable json_schema patterns are a 400 (#3171)
- gdn: decode on checkpoints with FP16/BF16 alpha/beta beside quantized in/gate projections computed no beta (Ornith-1.5-35B-A3B-NVFP4 decode-path NLL 1.4010 -> 0.5199, vLLM 0.4815) (#3172)

### Internal
- audit: CCN ratchet re-pinned to the tree, 173 -> 143 pinned functions over 25 (105 pins had shrunk or gone) (#3166)
- audit: Flash-Next decode with unpinned host experts runs at 63.6 tok/s against 102.9-103.9 pinned, tier-served layers take no next-layer prefetch (B-60) (#3167)
- audit: two-term NVFP4 prefill activations refuted as a cheaper route (Flint PPL 13.1835, pp512 11368 / pp4096 20508 tok/s, worse than the W4A16 routes on both axes) (B-85) (#3168)
- audit: file-size allowlist re-pinned to the tree, 24 ceilings lowered and 2 entries dropped that no longer exceed hard-review (#3169)
- tools: decode_path_parity.sh scores the M=1 decode path against prefill per model (Ornith-1.5 +38.04 % on 0.69.0, +0.64 % after #3172; 16 local models swept) (#3173)
- limits: decode-path parity rows read: Kimi-Linear -0.41 %, Gemma-4-26B +1.05 % on its turn corpus, LFM2.5 +5.39 % is 4-bit vs FP16 activations (16.32-16.76 on three FP16 paths) (#3174)

## [0.69.0] - 2026-11-18

### Added
- server: /v1/models reports max_model_len for models not loaded (runtime.max_seq_len, else max_position_embeddings capped at 131072), 0 -> 26 of 35 local models (#3153)
- gemm: Flint W4A4 loss sits in prefill (decode-path PPL 12.9108 vs 13.8409); opt-in gemm.nvfp4_prompt_a16_attn halves it (13.3597) for pp512 -34 % (B-85) (#3162)
- moe: opt-in gemm.nvfp4_prompt_a16_moe runs routed NVFP4 experts on FP16 activations; with the attention route Flint prefill PPL 13.8409 -> 12.8211 (decode path 12.9108) for pp512 -56 % (B-85) (#3163)

### Changed
- moe: Flint decode 372.3 -> 417.3 tok/s (+12.1 %), shared expert beside routing and a one-launch sigmoid router; Nemotron-3-Nano +5.4 % (#3135)
- cpp-httplib v0.62.0 -> v0.66.0 (#3146)

### Fixed
- server: GLM arg_key tool arguments are typed as vLLM 0.33 glm47 does, 423 of 423 vLLM coercion cases equal (#3137)
- server: end_thinking ends the reasoning for good, a forced </think> bans the opener (Flint looped <think> to max_tokens) (#3138)
- server: a model swap resets the CUDA context, Flint keeps 6896 MiB for its plan after 4 swaps (6259 before) (#3139)
- runtime: KV admission waits up to 10 s for free VRAM under the pool ceiling, an 82k prompt right after a model swap 3/3 served (3/3 cancelled before) (#3141)
- server: diagnostics.tool_fault_raw logs the emitted text of GLM and JSON ChatML tool calls too (was Qwen XML only) (#3144)
- server: GLM arg_key tool calls keep their complete pairs when the tail is broken, as vLLM 0.33 glm47 does (#3145)
- chat: Jinja loops set loop.previtem / loop.nextitem, tool results open their user turn as in HF (Qwen3.8, Qwen3-Coder, Nemotron) (#3147)
- chat: Jinja engine renders 145/145 HF renders of 39 upstream chat templates byte-equal (key order, loop filters, filter kwargs, tojson options) (#3148)
- server: request JSON keeps the client's key order (nlohmann::ordered_json), tool schemas reach the template as sent, as vLLM (#3150)
- ci: Sanitizers lane builds test-text again, nlohmann/json is fetched whenever tests build (IMP_BUILD_SERVER=OFF) (#3151)
- cache: image requests reuse the prefix cache on hybrid and SWA models, placeholders keyed per picture as vLLM (Qwen3.8 identical image request: cached 0 -> 6352 tokens) (#3152)
- reasoning: Anthropic budget_tokens and vLLM's thinking_token_budget cap reasoning at the stated token count (16384 of max_tokens 32768 ran to 24576) (#3154)
- runtime: auto max_batch_size prices NVFP4 weights from disk and SWA layers at their window, then yields to one max_seq_len sequence (Flint 2 -> 18 slots, 32 concurrent 474 -> 1975 tok/s, context stays 131072) (#3155)
- server: a tool call cut off by max_tokens arrives as tool_use with its closed parameters and stop_reason max_tokens, as vLLM streams it (was plain text on XML/GLM layouts) (#3156)
- exec: the MoE shared expert read the attention norm's stale small-M activations in 2..32-row verify chunks (Flint n-gram speculation ended tool calls early in 2/7 runs -> 0/7, 2.53 -> 2.90-3.82 tok/verify) (#3157)
- server: a non-streamed reply cut before </think> no longer puts the reasoning in content when thinking is off and the model opens <think> anyway (Flint /v1/messages without `thinking`: text block of reasoning -> no block, as the stream) (#3158)
- server: streamed ignore_eos keeps the <think> opener, so reasoning arrives as reasoning_content and ttft is taken (Flint: 0 -> 25 reasoning deltas, imp_last_ttft_ms 0.0 -> 5.0) (#3160)

### Internal
- server: GLM arg_key tool calls keep "42" / "true" as text for string params, as vLLM's glm47 parser does (#3136)
- Flint decode tg128 417.06-417.77 tok/s in MODELS.md and PERF_LOG (#3135; 368.68-372.63 before) (#3140)
- Flint prefix resend stays non-bit-equal (row-invariant routers cost 11-15 % pp4096), FP8 KV not judgeable by needle tests (#3142)
- tools: kv_dtype_longctx_ab.py records HTTP errors per request and writes after every length (#3143)
- deps: Bump the docker group across 3 directories with 2 updates (#3132)
- deps: Bump the docker-compose group with 2 updates (#3133)
- Gemma-4-26B hero is NVIDIA's 2026-11 Modelopt revision, PPL 385.82 -> 234.30, decode 304 -> 210 tok/s, lead over vLLM +23.3 -> +36.9 % (#3149)
- audit: Flash-Next pre-mixer expert prediction, eviction policies and miss-drop recorded as refuted in simulation (71.30 % vs 70.08 % top-10, cache bytes the lever: +1.73 GiB = -11.2 % misses) (#3159)
- audit: Flint at 74k tokens: FP8 KV costs 2.2 % PPL (+0.0222 +- 0.0067 nats/token), the prefix and SWA-snapshot caches cost no decode (252.45-254.36 vs 251.70-252.54 tok/s) (#3161)
- audit: Flint prefill activations: per-token FP8 recovers 96 % of the W4A4 KL loss, two-term NVFP4 88 %, in the CPU reference (B-85) (#3164)

## [0.68.0] - 2026-11-16

### Added
- Flint (RecursiveSI/flint, 39.8 B parameters, about 2.5 B active per token) loads as NVFP4 SafeTensors, checkpoint `kekzle/Flint-NVFP4`: tg128 368.68-372.63 tok/s, pp512 23997-25368 tok/s, own peak 25007-25047 MiB on an RTX 5090 32 GB; reasoning split and tool calls work. PPL 13.841 on 4095 rows against 12.861 for the same weights with 16-bit activations: imp quantizes activations in prefill. (#3129)
- `imp-server` gives Flint a 131072-token context without flags, 7625 before (2 sequences at up to 73552 tokens each on a 32 GB card): its 35 sliding-window layers keep a 513-token window and prefix caching runs on 256 MiB of window snapshots. A 125789-token prompt resends with 125744 tokens cached. (#3130)
- `imp-quantize --format modelopt` also declares the checkpoint in `config.json` (`quantization_config`, `quant_method: modelopt`), and `--act a4|a16` picks the declared `quant_algo` (`NVFP4` / `W4A16_NVFP4`): vLLM 0.33.0 loads the result, with `--lm-head source`. (#3129)
- `tools/analysis/flint_hessians.py` writes calibration statistics from a CPU forward for `imp-quantize --gptq` when the source checkpoint fits no card (Flint: KL to BF16 0.272 -> 0.216). (#3129)
- `GET /v1/models` reports the Anthropic Models API fields beside the OpenAI ones; the loaded model adds `max_input_tokens`, `max_tokens` and `capabilities` (`image_input.supported` false on Flint and true on InternVL3.5-2B, `thinking`, `effort`), so a client skips image blocks a text-only model answers with 400. (#3131)

### Changed
- `max_seq_len` auto on a native-NVFP4 checkpoint reserves the weight shards on disk when they are smaller than the shape estimate: Gemma-4-26B-A4B NVFP4 plans 21596 tokens (19068 before); Qwen3-8B, Qwen3-14B, Qwen3.8-27B, Qwen3-30B-A3B, Qwen3-Coder-30B-A3B and Nemotron-3-Nano-30B-A3B plan as before. (#3130)

### Fixed
- A ModelOpt checkpoint that declares `quant_algo: W4A16_NVFP4` loads as NVFP4; NVFP4 tensors under a declaration imp does not know are refused at load instead of run as weights (perplexity 1.3e22). (#3129)

## [0.67.1] - 2026-11-15

### Changed
- MTP on a concurrent GDN-hybrid server reads the draft head body from an NVFP4 copy in place of the E4M3 copy: Qwen3.8-27B-NVFP4 agent replay, 1 chat, 224.5 -> 229.2 tok/s decode, KV plan 13233 -> 13728 blocks, MTP workspace 772.70 -> 602.70 MiB on a 32 GB card. (#3127)

### Fixed
- Dense NVFP4 prefix-cache resend answers like the first send: prompt rows skip the tile's stream-K on every model (`gemm.nvfp4_prompt_streamk` auto = off, was on for dense). `degen_suite.py` turn-2 resend on Qwen3-8B-NVFP4 0/3 -> 3/3. pp512: Qwen3-8B-NVFP4 -2.7 %, Qwen3-14B +0.5 %, Qwen3.8-27B +0.8 %. (#3122)
- A Qwen XML tool call the model opens with `<parameter=NAME>` in place of `<function=NAME>` is returned as a tool call, not as text ending the turn (4 of 951 Qwen3.8-27B agent turns). (#3126)

### Internal
- gpu: two red GPU tests assert the routing and snapshot rule main has had since #2560 and #2900 (#3123)
- process: PRs stop editing CHANGELOG.md, the release cut writes it from PR titles (#3124)
- tree: raw audit logs out, closed plans and reports archived, the backlogs fold into ROADMAP (#3125)

## [0.67.0] - 2026-11-14

### Added
- `make refs SYM="Scope::name"` (or `AT=path:line:token`) lists every code reference of a symbol through clangd 23 in `imp:lint`, .cu included, without the string-literal and same-name-member hits of `rg`: `Speculative::mtp_k` 65 references where `rg` returned 154 lines. Index 73 s cold, 4 s warm.

### Removed
- 31 `speculative.*` keys left the config (60 -> 29): 16 settled kill switches are hardcoded at their default, 5 off-by-default experiments are deleted with their code (`verify_row_parity`, `verify_smallm`, `recycle_tree`, `draft_ctx_cap`, `min_history`), 10 tuning numbers are constants in `src/core/config/speculative.h`. `--set` rejects them.
- 5 more `speculative.*` keys (29 -> 24) and `diagnostics.mtp_tree_probe` are gone with their code: the MTP tree (`mtp_tree_width`, `mtp_tree_margin`, `mtp_topw.cu`), the full `batch_verify` (32 streams 1966 -> 1159 tok/s) and `factored_spare`; `mtp_batch_verify_factor_row` is always on. Qwen3.8-27B MTP workspace -14400 B.
- 47 keys of `runtime`, `vram`, `server`, `generation`, `constrained`, `bench`, `diagnostics` and `calibration` left the config (310 -> 263): 15 kill switches hardcoded at their default, 8 tuning numbers constant, 24 deleted with their code (constrained jump-ahead, GPTAQ `imp-quantize --gptaq`, prefill overlap, green contexts). Net -3668 lines.
- C API: `ImpConfig.enable_green_contexts` and `ImpConfig.green_ctx_prefill_ratio` are removed (ABI break, rebuild against `include/imp/config.h`); green contexts never partitioned SMs on sm_120 (cudaDevResourceGenerateDesc fails on RTX 5090).
- 45 `kv_cache`, `attention` and `ffn` keys left the config (263 -> 218): 17 deleted with their code (FP8-QK FMHA family, NVFP4 tensor-core decode with its residual KV ring, refuted KV eviction harness, FFN sparsity probe), 19 switches hardcoded at their default, 9 tuning numbers constant. Net -8109 lines.
- 66 `gemm`, `moe` and `gdn` keys left the config (218 -> 152): 14 deleted with their code (smallM MoE prefill tier, host-LRU expert prefetch, GDN FP32 scan/out and V-head reorder, NVFP4 attention-projection cache, beta=1 residual GEMM), 41 switches hardcoded at their default, 11 tuning numbers constant. Net -5910 lines.
- Three paths the config cleanup left unreachable are deleted: the dual decode workspace (never allocated since green contexts left), the MTP second spare with its extra GDN scan pass and conv commit, and the full-verify factor-row store (`fac_last`, `ssm_conv_tap_stash`). GDN fused scan 194-222 -> 179-200 registers, VRAM unchanged. Net -611 lines.

### Changed
- `docker compose up` starts only `imp-server`. Open WebUI, Prometheus and Grafana moved to `docker-compose.full.yml` (`docker compose -f docker-compose.full.yml up -d`, includes the base file); project and volume names stay `imp_*`, so existing UI and dashboard data is kept.
- The sparse attention block score splits each warp over the kv heads with interleaved 4-dim lane reads (Qwen3.8-27B: 8 lanes per kv head). Qwen3.8-27B-NVFP4 server at 50k context: 45.54 -> 32.93 us per call (nsys); NIAH 6 of 6 hits on both images; 1 chat at 50k 183.41 -> 184.33 tok/s, same text. (#3107)
- `imp.conf.example` is a short start file (830 -> 100 lines): 33 common keys, each commented out at its default, so a copy changes nothing. All 152 keys with full comments moved to `imp.conf.reference` (831 lines); `tools/check_config_keys.py` gates the reference against the binders and every example value against the reference.
- An `engine.h` edit recompiles 67 instead of 75 TUs (uncached 43 -> 40 s): `EngineConfig` moved to `runtime/engine_config.h`, `apply_rope_override` to `runtime/rope_override.h`, eight includes became forward declarations (fan-in: `constraint_manager.h` 76 -> 9, `recurrent_snapshot_store.h` 70 -> 8). No behaviour change.
- `Engine::init_kv_cache` reads as its phases in #1103 order: CCN 187 -> 24, body 687 -> 153 code LOC, 26 file-static helpers in the same TU (largest CCN 17), `engine.h` unchanged. Every VRAM read, allocation and log line keeps its order and text. No behaviour change.
- `Engine::step_spec_verify_` reads as its phases (draft, chunk plan, stage, forward, accept, rollback, economics): CCN 238 -> 60, body 624 -> 195 code LOC, 33 file-static helpers in the same TU (largest CCN 12), `engine.h` unchanged. Every CUDA op, sync, log line and spec counter keeps its order. No behaviour change.

### Fixed
- A model loaded from the HF cache (`--model hf://org/name`) is listed in `/v1/models` as `org/name` instead of its 40-hex snapshot revision, so a request naming the repo id matches the loaded model instead of triggering a swap to the same weights (`tools/imp-server/model_scan.h` `model_id_for_path`).

## [0.66.0] - 2026-11-12

### Added
- `diagnostics.spec_trace` also logs `spec-sfx-shadow` per bound request step: the suffix draft at that position, scored against the tokens emitted. `tools/analysis/agent_turn_replay.py` replays recorded agent sessions, `sfx_shadow.py` sizes suffix precedence. Qwen3.8-27B-NVFP4 server, 166353 tokens: best replay +3.08 % at 1 chat, not built (#3093).

### Changed
- With `kv_cache.host_spill_mb` set, a concurrent GDN-hybrid server drafts MTP on the FP8 head (`mtp_draft_vocab=98304`) and keeps `mtp_batch_verify_k=2`; the 682 MiB NVFP4 head copy goes to the KV pool. Qwen3.8-27B-NVFP4 replay, 8 chats x 27k: 296.5 -> 316.3 tok/s; 8 agents x ~97k: KV ceiling 18503 -> 20492 blocks (#3084).
- MoE decode with host-resident experts prefetches 6 predicted expert keys per layer instead of 2, one copy block per key (`moe.expert_prefetch`, new `moe.expert_prefetch_blocks`). Qwen3.8-Flash-Next-NVFP4 server, 6 prompts x 400 tokens: 95.84 -> 102.84 tok/s, answers byte-identical; Kimi-Linear-48B and Qwen3-30B-A3B unchanged (#3085).
- The MTP draft attention of a multi-slot server scans each head KV ring with 16 CTAs per head and row instead of 1: 886 -> 140 us per pass at 16384 rows. Qwen3.8-27B-NVFP4 server, one 80k-token chat: 121.6 -> 128.2 tok/s, with `kv_cache.host_spill_mb` 135.9 -> 148.2; two chats 116.5 -> 121.0 and 129.7 -> 139.2 per stream. MTP workspace +8 MiB (#3087).
- At 2 MTP drafts the bound batched verify keeps draft 1 as a factor row instead of a second spare recurrent slot (`speculative.mtp_batch_verify_factor_row`), so a concurrent GDN-hybrid server keeps `mtp_batch_verify_k=2`. Qwen3.8-27B-NVFP4 server, 2 chats x 80k: 240.2 -> 285.0 tok/s, 1 chat 128.4 -> 154.3; KV plan 11239 -> 10901 blocks (#3088).
- A concurrent GDN-hybrid server verifies 3 MTP drafts per request instead of 2 (`speculative.mtp_batch_verify_k` default 3, `mtp_k=auto` follows). Qwen3.8-27B-NVFP4 server, tok/s per stream, 2 -> 3 drafts: 1 chat x 80k 164.9 -> 181.2, 2 chats x 80k 150.9 -> 161.0, 4 chats x 20k 136.8 -> 144.6; KV plan 10901 -> 11164 blocks (#3089).
- Up to 3 chats on a concurrent GDN-hybrid server verify 4 MTP drafts each, 4 chats keep 3 (`speculative.mtp_batch_verify_k` default 4, new `speculative.mtp_batch_verify_k_wide` 3). Qwen3.8-27B-NVFP4 server, 3 -> 4 drafts: 1 chat x 20k 194.3 -> 211.3 tok/s, x 80k 176.6 -> 188.7; 3 chats x 20k 427.9 -> 444.3 over all streams (#3091).
- A sampled chat bound to the MTP head drafts by drawing from the head's logits with the seed of its verify row (`speculative.mtp_draft_coupled`, default true); top-k / top-p sampling draws by a race keyed on (seed, token id), so seeded texts change once. Qwen3.8-27B-NVFP4 agent replay, 1 chat, 2 runs: 168.43 / 168.71 -> 194.79 / 193.70 tok/s. (#3095)
- 1 or 2 chats decoding together on a concurrent GDN-hybrid server verify 6, then 7 MTP drafts after a step that accepted all of its drafts (new `speculative.mtp_batch_verify_k_streak`, default 7). Qwen3.8-27B-NVFP4 server, agent replay, 1 chat: 193.79 -> 200.95 tok/s decode; same text paired +2.84 % tokens per ms. (#3096)
- A concurrent GDN-hybrid server drafts MTP on an NVFP4 copy of LM-head rows [0, 98304), 270.0 MiB, instead of the FP8 head (`speculative.mtp_nvfp4_head`, `speculative.mtp_draft_vocab`). Qwen3.8-27B-NVFP4 server, agent replay, 1 chat, same text: 198.04 -> 204.26 tok/s decode; KV ceiling 21166 -> 20380 blocks. (#3097)
- A GDN-hybrid `imp-server --max-batch 1` with MTP auto verifies its drafts on the bound batched path (engine batch 2, admission and KV pool at 1 chat) instead of the single-stream chain; `speculative.mtp_concurrent=false` keeps the chain. Qwen3.8-27B-NVFP4 agent replay, 1 chat: 69.28 -> 205.58 tok/s decode. (#3098)
- imp-cli chat runs (`--prompt`, `--prompt-file`, `--interactive`) on a GDN hybrid take the same bound MTP verify; `--bench`, `--perplexity`, `--mtp-spec-decode` keep engine batch 1, `speculative.mtp_concurrent=false` keeps the chain. Qwen3.8-27B-NVFP4 imp-cli one-shot, 4 x 1024 tokens: greedy 126.01 -> 167.43, sampled 123.39 -> 182.60 tok/s. (#3099)
- On the bound MTP verify lane, draft passes read a per-row E4M3 copy of a dense MTP head body (`speculative.mtp_body_fp8`, 406.0 MiB on Qwen3.8-27B, priced in the memory plan); the mtp_k=2 chain keeps FP16. Qwen3.8-27B-NVFP4 agent replay, 1 chat, same text: 204.28 -> 218.78 tok/s decode; KV ceiling 20380 -> 19199 blocks. (#3100)
- The MTP head KV scan reads each K/V row once per GQA group for up to 4 draft rows and keeps 4 rows per warp in flight. Qwen3.8-27B-NVFP4: head scan at 27k context 132.96 -> 53.54 us per call (ncu); agent replay, 1 chat, same text: 218.63 -> 220.97 tok/s decode. (#3104)

### Fixed
- `/v1/messages` dropped `seed`: a seeded request drew a fresh sampler base per call (3 identical requests, 3 texts; `/v1/chat/completions` 3 of 3 equal). The field now reaches the sampler. Qwen3.8-27B-NVFP4, `runtime.deterministic=true`: a repeated seeded 15-turn agent replay gives 15 of 15 identical turns. (#3094)
- A speculative draft that matched `</think>` under a think budget was kept and then forwarded a second time at the same position, advancing the GDN recurrent state twice. The token now stays the chunk's bonus. Qwen3.8-27B-NVFP4, 12 thinking chats x 2, `--max-batch 1`: double forwards 8 of 24 requests -> 0 (#3090).
- With MTP drafts on, a thinking chat ran up to `mtp_k` tokens past its think budget before `</think>` was forced. A verify chunk now ends at the budget. Qwen3.8-27B-NVFP4 server, 1 chat x 20k, `max_tokens` 384, reasoning tokens at `mtp_k` 1 / 2 / 3 / 4: 193 / 194 / 195 / 196 -> 193 each, as with MTP off (#3092).
- imp-server resolves `speculative.mtp_k=auto` against the startup config on every model load (`/admin/resume`, idle unload, model swap); a reload took the resolved keys as explicit, a resumed `--max-batch 1` server left the bound verify. Qwen3.8-27B-NVFP4, resumed: greedy 133.63 -> 179.80, sampled 123.66 -> 187.72 tok/s; default server unchanged. (#3098)

## [0.65.0] - 2026-11-09

### Added
- GDN-hybrid prefix reuse is visible: `/metrics` counts snapshot restores per tier, misses with a cached KV prefix (`absent`, `stale`), the cached tokens prefilled again, and snapshot saves, demotions and evictions. A request leaving >= 4096 cached tokens unused logs one line; the request line logs the client's `X-Request-Id` (#3073).
- `/v1/messages` reads `output_config.effort` and maps it onto the chat template's `reasoning_effort` list. Qwen3.8-27B-NVFP4: `low`, `medium` as sent; `high`, `xhigh`, `max` render `xhigh` (#3066).
- `diagnostics.tool_fault_raw` (default off): a failed tool call logs the model's raw call text, first 2000 bytes. A call naming a tool the request did not offer now logs a line too, and non-streamed requests log validation failures (#3063).
- `speculative.mtp_gap_bind` (default on): a prompt whose prefix-cache hit reaches past every MTP head slot's rows binds anyway, the head starting at the hit. Agent chats resend whole transcripts, so one unbound turn kept a chat unbound: familiar, 4 agents on Qwen3.8-27B-NVFP4, 3851 of 4567 requests drafted nothing (#3067).
- `speculative.sampled_batch_verify` (default on): sampled requests verify MTP drafts in the batched step, a lone chat included, each row with its own seed; before, the single verify chunk. Qwen3.8-27B-NVFP4 agent replay at temperature 1, 50k context: 1 chat 65.6 -> 141.1 tok/s (MTP off 92.6), 4 chats 156.0 -> 211.1 tok/s total (MTP off 173.7) (#3067).

### Changed
- With `kv_cache.host_spill_mb` set, a concurrent GDN-hybrid server keeps the full MTP draft (NVFP4 head, `mtp_batch_verify_k=2`): the spill tier restores an evicted prefix, the re-prefill the lean pair avoided. Qwen3.8-27B-NVFP4 replay, 4 chats x 27k/50k: 97.9/89.7 -> 102.3/99.1 tok/s per request; 4 x 110k queue time equal (#3080).
- A concurrent GDN-hybrid server with MTP on defaults to `speculative.mtp_nvfp4_head=false` and `mtp_batch_verify_k=1`, keeping 682 MiB plus half the spare recurrent slots for the KV pool. Qwen3.8-27B-NVFP4, SWE-bench dev 50, 4 agents: 33/50 solved, agent time 10.81 h vs 13.43 h MTP off; single-stream unchanged (#3069).
- A concurrent GDN-hybrid server drafting MTP on the FP8 head scores only its first 98304 rows (`speculative.mtp_draft_vocab`, 0 = all): 99.94 % of Qwen3.8 agent output tokens sit below. Qwen3.8-27B-NVFP4, 1 chat x 50k replay: 121.6-124.8 -> 125.4-130.5 tok/s (8/8 above); verification stays full vocab (#3076).
- `kv_cache.host_spill_mb` serves GDN hybrids and sparse attention: a spilled block carries its key min/max pages, and a recurrent snapshot's KV chain restores from its own host slot, shadows included. Qwen3.8-27B-NVFP4, 8 chats x ~31k tokens, 8000-block pool, 16384 MiB: cached 13 % -> 97 %, TTFT sum 213.1 -> 21.3 s (#3068).
- With `kv_cache.host_spill_mb` set, `server.recurrent_snapshot_host_mb` left unset rises to half of it: a spilled GDN-hybrid prefix restores only with its snapshot. Qwen3.8-27B-NVFP4, 24 chats x ~12k tokens, 16384 MiB: later-turn cached 96k/98k -> 698k/878k of 899k tokens, TTFT median 4817/4645 -> 503/665 ms (#3077).
- KV host spill moves a block as one `cudaMemcpyBatchAsync`: a growable pool's layer pitch refused the 2D copy, and 80 single copies cost 668 us per block (now 55 us, Qwen3.8-27B geometry). Qwen3.8-27B-NVFP4, 14 chats x ~33k tokens, 16384 MiB: later-turn TTFT median 1725/3564 -> 1012/1073 ms, queue time 17.5/17.7 -> 10.1/11.8 s (#3075).
- `--request-timeout` defaults to 1800 s (was 300 s, which ended long answers with `finish_reason: "length"`: 16384 tokens need 55 tok/s at 300 s, 9.1 tok/s at 1800 s) (#3061).
- CUDA 13.4.3 -> 13.5.0: build, runtime, CI and ncu images by digest. nvcc V13.4.92 -> V13.5.37, cudart 13.4.92 -> 13.5.37, cuBLASLt 13.8.0.4 -> 13.10.0.20 (#3081).

### Fixed
- A Qwen XML tool call replayed in the next turn renders as the model wrote it (by id, while its arguments still parse equal), not re-sorted by key. Qwen3.8-27B-NVFP4 agent probe: turn 1 cached 832 -> 1208 of 1208 (the call was path, offset, limit) (#3079).
- Qwen XML tool calls keep a parameter value's edge whitespace (only the template newline goes, as in vLLM): `"def "` stayed `"def"` and a code value lost its first line's indentation. A replayed call after text renders `"\n\n<tool_call>"` like the template. Qwen3.8-27B-NVFP4, 4-turn agent probe: turn 2/3 cached 10672/17808 -> 11521/18389 (#3078).
- GDN hybrids: a running request's prompt-boundary snapshot is no longer evicted from the host tier while it decodes. Qwen3.8-27B-NVFP4, 21k-token chat resent after a 3000-token turn beside 3 agents: 20080-21584 tokens cached instead of 0, TTFT 131-186 ms instead of 2384-2520 ms (3/3 trials) (#3074).
- Sparse attention page metadata: a page statistic is rebuilt from its current KV rows, so rejected MTP drafts no longer stay in the mean/std (or min/max) that ranks the page. Prompt pages were not affected (#3065).
- `SM120.md` decode roofline: memory:compute is ~465:1, not ~28,000:1 (8.4 MB K+V, 8.4 MFLOPs; ~140:1 at FP32 accumulate). `wgmma` is `sm_90a` only per the PTX ISA, not `sm_100` (#3064).
- Qwen XML tool calls: an `array` or `object` argument reaches the client as JSON, not as a string, on all dialects (Qwen3.8-27B NVFP4, `multi_edit` `edits`: string -> array, 3 of 3 runs). A value closed by a bare `</parameter>` no longer swallows the next parameter (#3062).
- Request log: `temp=` reads `model` when the request sent no temperature; it printed the 0.70 placeholder before the model default (Qwen3.8: 1.0) applied (#3067).

## [0.64.0] - 2026-11-05

### Changed
- `moe.expert_prefetch_hc_norm` (default on, Qwen4Exp): the next-layer expert prediction reads the hc streams normed with layer L+1's mlp norm (top-10 recall 66.0 -> 71.4 %), and L's gather no longer waits on it; output bits unchanged. Qwen3.8-Flash-Next-NVFP4 server, 6 prompts x 400: 94.42-94.88 -> 95.84-96.11 tok/s, misses 421538 -> 405125.

### Fixed
- `/v1/messages` usage: `input_tokens` no longer counts what `cache_creation_input_tokens` reports, so the three prompt fields sum to the prompt as on the Anthropic API. Prompt 100, cached 32, created 64: input 68 -> 4, sum 164 -> 100; a cold pinned turn no longer shows up to twice its size.
- `/v1/responses` tools: `local_shell` was a 400 and client `tool_search` was dropped, which hid Codex 0.166.0's MCP and agent tools on slugs with search. Both now reach the model and return as their own items, tools found join the list, and `<namespace>__<name>` calls no longer end in Codex's `unsupported call`.

## [0.63.0] - 2026-11-04

### Changed
- MTP keeps drafting past 16384 tokens: the head KV is a 16384-row ring (`speculative.mtp_kv_window`), and a request decoding alone verifies in the batched step (`speculative.mtp_batch_verify_solo`). Qwen3.8-27B-NVFP4, 1 chat at 20k / 80k: 89.53-90.45 / 86.56-87.44 -> 143.35-143.67 / 140.99-141.46 tok/s, 6 short chats 127.55-128.05 -> 149.14-149.85.
- The MTP economics guard also counts a request's batched verifies (`speculative.mtp_batch_verify`), not only its lone ones. Qwen3.8-27B-NVFP4, 2 overlapping chats: unbinds 1-2 -> 0 per server, 134.02 -> 138.55 tok/s (3 of 3 pairs), the chat finishing alone 3.06-3.09 -> 2.23-2.24 s for its tail; 4 chats and c1-c32 within spread.
- Batched NVFP4 FP32 GEMV (MTP draft head, batched LM head): 4 weight rows per block against register-held x, f16 x f16 -> f32 FMA; bit-identical. Qwen3.8-27B head 3 / 4 rows 583.1 / 659.8 -> 463.0 / 456.6 us, head pass at 4 requests 2.72-2.80 -> 2.41-2.51 ms; 4 overlapping chats 141.26 -> 142.76 tok/s, c4 534.17 -> 564.33.
- `speculative.mtp_head_graph` (default on): the batched MTP head pass replays one CUDA graph per (rows, requests, chain), at most 48. Qwen3.8-27B-NVFP4: head pass 2 / 4 requests 2.66-2.77 / 2.99-3.13 -> 2.33-2.46 / 2.67-2.77 ms, GPU idle per pass (nsys c2) 433 -> 145 us, 2 / 4 overlapping chats 134.75 / 140.40 -> 140.92 / 143.47 tok/s.
- FP8 row-scale FP16 GEMM (2-32 rows: released GDN / attention projections, DSpark drafter) streams its K quarters through a cp.async ring in full 128 B lines; bit-identical. 0.51-1.01x the split-K time over 8 shapes; Qwen3-8B-NVFP4 + DSpark prose / code / list 337.73 / 581.19 / 370.24 -> 357.55 / 624.40 / 390.85 tok/s.
- The batched MTP head pass uploads its 7 feed and chain tables in one pinned H2D instead of 8 pageable copies. Qwen3.8-27B-NVFP4: head pass 2 / 4 requests 2.74-2.77 / 3.09-3.15 -> 2.69-2.73 / 3.00-3.05 ms, GPU idle per pass (nsys c2) 715 -> 393 us; tok/s within pair spread.
- FP8 LM head: passes of <= 16 rows stream the weight through a per-warp cp.async ring in full 128 B lines (fragment loads read 64 B half lines, ~1390 GB/s cap); bit-identical. Qwen3.8-27B head, 1 row: 926.6 -> 771.5 us; tg256 Qwen3.8-27B-NVFP4 96.54 -> 97.98, Qwen3-8B-NVFP4 286.94 -> 291.48 tok/s.
- MTP draft workspace is a capacity-plan row (`MTP draft workspace`, audit pool `mtp_workspace`) taken inside init, not after the plan. Qwen3.8-27B-NVFP4 default server: +360 MiB after `init_complete` -> 0, plan KV 11380 -> 10335 blocks, shutdown audit residual 1435 -> 1080 MiB; c1/c4/c32 tok/s -1.1/-0.4/-0.4 % (3 pairs, noise).
- Batched MTP drafts (`speculative.mtp_batch_verify`) read the 682 MiB NVFP4 draft LM head, one weight pass per 4 rows, instead of the 1213 MiB FP8 head; verification stays FP8. Qwen3.8-27B-NVFP4: head pass 3.74-3.93 -> 2.73-3.07 ms at 2 requests, 2 / 4 overlapping chats 129.67 -> 135.18 / 133.07 -> 138.15 tok/s, c2 269.90 -> 293.50.
- Docs: c32 VRAM growth of a default Qwen3.8-27B-NVFP4 server with the MTP head is planned recurrent slots (2480 MiB), batched-verify spares (320) and KV grow-ahead (312); the other ~585 MiB is a WSL2 `cudaMemGetInfo` step at ~24.5 GB device used that `nvidia-smi` does not show. New: `tools/analysis/serving_vram_phases.sh` (#3038)
- `speculative.mtp_batch_verify_k` (default 2): in that batched step each bound request verifies a 2-token MTP chain (3 rows, a second head pass, 2 spare recurrent slots per row). Qwen3.8-27B-NVFP4: 2 overlapping chats 119.44 -> 132.79 tok/s, 4 chats 121.59 -> 134.17, c2 +14.6 %, c4 +6.4 %, c32 unchanged, KV plan 12305 -> 11380 blocks.
- `moe.expert_prefetch` (default 2): decode on host-resident experts predicts layer L+1's routing from layer L's MoE input and gathers up to 2 absent predicted keys behind L's misses; output bits unchanged. Qwen3.8-Flash-Next-NVFP4 server, 6 prompts x 400, 4 runs: 91.51 -> 93.67 tok/s, hits 87.8 -> 89.5 %, PPL 5.0285 both.
- `speculative.mtp_batch_verify` (default 4): while <= 4 requests decode, the MTP-bound ones verify their drafts in one batched step; a burst of <= 4 prompts binds. Qwen3.8-27B-NVFP4: 4 overlapping chats 83.72 -> 117.45 tok/s, 2 chats 94.21 -> 117.06, c4 337.4 -> 460.3, c32 unchanged, KV plan 4812 -> 4531 blocks (#3034).
- Runtime image builds on CUDA `base` plus cuBLASLt and cudart from the toolchain stage instead of CUDA `runtime` (every binary links only those two): release-shaped image 5.46 GB -> 2.06 GB unpacked, 2.02 GB -> 0.66 GB gzip; the build fails when a shipped binary misses a shared library.
- Image build drops `/src/build` after copying the binaries out (`IMP_KEEP_BUILD_DIR=ON` keeps it, set by `scripts/coverage_server.sh`; `make sanitize` runs `/tmp/test-*`): the cached builder layer of a tests-on build shrinks from 1.29 GB to 499 MB.
- `.dockerignore` skips local build dirs, `.claude/`, `.codegraph/` and the roofline raw history: the image build context of a working checkout shrinks from 2.69 GB to 45 MB, and writes there no longer re-key `COPY . .` (each re-key left a ~1.2 GB build layer in the BuildKit cache).
- `speculative.mtp_carry` (default on): up to `mtp_history_slots` requests bind the MTP head and feed it the hidden rows of their batched decode steps, so overlapping chats draft again once one decodes alone. Qwen3.8-27B-NVFP4, 2 chats x 6 overlapping turns: turns drafting 6/36 -> 35/36, 93.78 -> 98.38 tok/s; c32 2024.17 -> 2034.10.
- `speculative.mtp_history_slots` (default 4): the MTP head keeps 4 KV slots, one binds; a chat UI's side request or a second chat between turns no longer wipes a chat's head cache. Qwen3.8-27B-NVFP4, 6-turn chat + side request: follow-ups drafting 3/15 -> 15/15, 101.88 -> 122.28 tok/s; two alternating chats 101.52 -> 117.43.
- `speculative.mtp_concurrent` (default on): `mtp_k=auto` also loads the MTP head on a concurrent GDN-hybrid server; a prompt prefilling alone binds it, batch > 1 decodes plain. Qwen3.8-27B-NVFP4 default server: 1 stream 96.87 -> 131.28 tok/s (6 chats x 400), c4 -0.47 %, c32 -0.07 %, own peak VRAM +2773 MiB, KV plan 15651 -> 13230 blocks.
- FP8 KV paged decode (HD=128 GQA): the grouped kernel keeps two K/V row groups in flight and gets a split-K instance (one-wave rule, >= 8 KV blocks per split) in place of the tile split-K. Qwen3-8B FP8 KV 16 x ~1k decode attention 1207.1 -> 984.0 us per step, c16L +2.8 %, Qwen3-30B-A3B NVFP4 +5.1 % (#3028).
- F16 paged decode: the multitok walk loads the next K/V group while one computes, GQA split count fills one wave (16 Qwen3-8B rows unsplit, no reduce). Qwen3-8B FP8 16 x ~1k decode attention 2244.1 -> 1709.5 us per step, c16L +4.9 %, NVFP4 +7.3 %, Gemma-4 +3.0 % (#3027).
- NVFP4 MoE prompt GEMMs up to 0.4 wave of 128x128 tiles run 128x64 data-parallel tiles (no stream-K since #3006, rows stay M-invariant): o_proj 64 -> 128 CTAs. Qwen3-Coder-30B-A3B pp512 32518.85 -> 33001.79 tok/s (+1.49 %, 5 rotations); rest of the v0.62.0 drop is routing and FP8 KV rounding (`docs/audit/PERF_LOG.md`) (#3026).

## [0.62.0] - 2026-11-03

### Added
- `kv_cache.fp8_scale_split` (default off): separate power-of-two FP8 K and V scales per layer for `checkpoint` / `calibrate`; decode folds k / v into the softmax scale. Gemma-4-26B FP8 KV turn-corpus PPL over FP16 +1.92 % (legacy) / +2.98 % (calibrate) -> +0.69 %, K subnormal entries 17.98 % -> 0.16 %; Qwen3 neutral (#3023).
- `kv_cache.fp8_scale = legacy | checkpoint | calibrate` (default legacy): static power-of-two FP8 KV scales from checkpoint `k_scale`/`v_scale` or a warmup prefill. Qwen3 neutral; Gemma-4-26B FP8 KV turn-corpus PPL 18.4248 -> 18.0085 (FP16 17.8489), conc 16 not slower (#3016).
- Block drafter priced per verify: `speculative.dspark_min_emit` (1.8) replaces the n-gram 15 % give-up that stopped DSpark prose after 12 verifies. Qwen3-8B-NVFP4 prose 287-290 -> 336-353 tok/s (nospec 287-289), code / list unchanged. z-lab DFlash checkpoints load (b16 measured below DSpark, roadmap row 49).
- Kimi-Linear (`kimi_linear`, roadmap row 51): Firworks NVFP4 checkpoint, KDA softplus decay gate, rank-128 LoRA f and output gate, MLA NoPE, q/k/v as three NVFP4 GEMMs. RTX 5090: experts host-resident by default, pp512 2000 / tg128 316 tok/s; `moe.force_host_experts=8` pp512 4868 / tg128 340. vLLM 0.31.0 runs out of memory on the same checkpoint (#2984).
- `imp-quantize --gptaq` (GPTAQ, arXiv 2504.02692, opt-in): BF16 and AWQ-export inputs paired on the same tokens (`calibration.pair_dump` / `pair_read`). No gain: Qwen3-1.7B NVFP4 PPL +0.94 % to +34.11 % vs AWQ over 8 arms; GPTQ on the export's H, fixed for a double AWQ scaling, +0.94 % (roadmap row 101).
- `imp-quantize --fp8-keep` / `--fp8-budget P --fp8-score F.hess` (opt-in, roadmap row 101): sensitive projections as FP8 E4M3 with a static `input_scale` (calibration max|x|, IMPCAL03), Modelopt MIXED_PRECISION. At +15 % bytes Qwen3-0.6B 25.0419 vs AWQ 27.5918, Qwen3-1.7B 17.5593 vs 18.2370; 1.7B tg128 -15.88 %.
- Sequential GPTAQ (opt-in): `calibration.pair_layer_begin/end` and `--gptaq F0,F1,...` take each layer group's pairs from an export whose earlier layers are already GPTAQ. No gain: best arm Qwen3-0.6B -2.91 %, Qwen3-1.7B -0.55 % NVFP4 PPL vs AWQ, short of the 2 % bar (roadmap row 101).
- `kv_cache.evict_keep_ratio` (opt-in, roadmap row 48): TriAttention-scored prompt blocks are freed after prefill, decode reads a compacted block table. Refuted: Qwen3-8B-NVFP4 at keep 0.5 NIAH 60/60 like off, continuation recall F1 -11.2 % against a 2 % gate; off by default, output byte-identical to main.
- `diagnostics.log_gemm_algo` also logs every cuBLASLt call by caller file:line and shape (`[lt-route]`). Roadmap row 123 closed: single-stream decode 0.00 % cuBLASLt on 8 SafeTensors heroes; left, all measured refuted: FP8 below M 2048 (81 % of Qwen3-8B-FP8 pp512, 80 % at 16 streams), Nemotron fp16 tensors (6-14 %), MoE routers (1-2 %).
- `tools/analysis/ppl_vs_vllm.sh`: imp vs vLLM 0.31.0 PPL on identical token ids; `diagnostics.ppl_dump=<path>` writes per-row NLL to a file. Release bar 1, opt-out head vs pooled vLLM starts: Qwen3-8B NVFP4 +0.20 %, FP8 +0.02 %, Qwen3-30B-A3B -0.24 %, Gemma-4-26B -1.75 % (imp lower); vLLM NVFP4 start spread 0.33-1.92 %.

### Changed
- Dense SwiGLU prompt rows on NVFP4: the up GEMM's epilogue applies SwiGLU and writes the down GEMM's NVFP4 input (`gemm.swiglu_quant_epilogue`, default on), no separate quantize launch, bit-identical. Qwen3-8B-NVFP4 pp4096 44034.92 -> 46977.94 tok/s (+6.68 %), pp8192 +5.53 %, pp512 +3.64 % (3 pairs) (#3024).
- Gemma-4-26B-A4B NVFP4 decode rows 2-32: the shared-MLP GeGLU also writes the down GEMM's NVFP4 input (`gemm.geglu_quant_fuse`, default on), 30 launches fewer per step, bit-identical. nsys step c16 6621.2 -> 6571.9 us; conc 4 878.0 vs 867.1 tok/s (+1.3 %, 6 pairs), conc 16 -0.6 % within noise (#3022).
- Prompts up to 32 tokens replay a prefill CUDA graph captured at startup (`runtime.prefill_graph_prewarm`, F16 KV) instead of running eager on a length's first sightings. First-request TTFT, server-side median: Gemma-4-26B-A4B 12.4 -> 6.6 ms, Qwen3-8B FP8 10.6 -> 8.8 ms; +0.4-0.9 s startup, +52-150 MiB.
- A growable KV pool commits its next step on a worker thread before the free list runs out (`kv_cache.grow_ahead`), so a request no longer waits in the queue for the driver mapping. Qwen3-8B pp8192 queue 37.0-53.8 -> 0.1 ms; pp8192 after other cells NVFP4 29200 -> 32444 tok/s.
- NVFP4 W4A4 activations quantize with the checkpoint's static per-linear scale (Modelopt `input_scale`, compressed-tensors `input_global_scale`; `gemm.nvfp4_static_act_scale`, default on). PPL Qwen3-30B-A3B 11.3565 -> 10.9678, Gemma-4-26B turn corpus 18.2854 -> 17.8489; tg128 unchanged (Gemma-4 283.92 -> 283.78 tok/s).
- Gemma-4 decode fuses its FP32-residual norm chain (`gemm.fp32_residual_fuse`): post-attention accumulate + MoE and router pre-norms, and the layer tail (branch post-norms, add, post_ffn_norm, layer scale, next attn_norm + NVFP4 quantize) run as one launch each, bit-identical. Gemma-4-26B tg128 283 -> 315, conc 4 / 16 752 / 2104 -> 858 / 2355 tok/s.
- NVFP4 decode rows 2..32 run a weight-streaming GEMM (`gemm.nvfp4_smallm_impl` 3) where the small-M kernel split K 4+ ways or refused K % 256: one launch, no reduce; Gemma-4 gate|up in one launch. Conc 4 / 16: Gemma-4-26B 697 / 2070 -> 732 / 2130 tok/s, Qwen3-30B-A3B 777 / 2040 -> 801 / 2092; Qwen3-8B / 14B unchanged.
- NVFP4 MoE rows up to 64 tokens (`moe.nvfp4_decode_rows`) run a 16-row grouped GEMM: gate + up + activation + NVFP4 quantize in one launch, down in a second, bit-equal per row. Conc 4 / 16: Gemma-4-26B 580 / 1840 -> 707 / 2065 tok/s, Qwen3-30B-A3B 608 / 1804 -> 771 / 2073, Nemotron-3-Nano 805 / 2728 -> 924 / 3003.
- FP8 x FP8 decode rows 1..32 run an own weight-streaming GEMM (`gemm.fp8_smallm_max_m`, `_multi`, `_m1`, default on) instead of cuBLASLt and the FP16-activation GEMV; row bits independent of M. Qwen3-8B-FP8 conc 16 1759.9-1764.0 -> 2595.3-2599.4 tok/s, tg128 174.6 -> 182.9, PPL 10.7691 both.
- MoE router rows n >= 2 run one fused launch (`moe.router_fused`, default on): GEMM + softmax / sigmoid + top-k instead of 4 kernels. Qwen3-30B-A3B conc 16 decode 1743-1765 -> 1765-1809 tok/s, Gemma-4-26B pp4096 46492-46748 -> 46878-47193; exact top-k match 97.8 -> 99.7 % of rows, PPL 11.4558 -> 11.3627.
- GDN hybrids decode inside the prefill step by default (`runtime.prefill_mixed_decode_hybrid`): one batched decode conv + scan per layer for all riders, chunk cap 512 while they ride (`runtime.prefill_chunk_decode_cap_hybrid`). Qwen3.8-27B-NVFP4, 31 streams + a 4151-token ingest: their ITL max 123 -> 68-70 ms, ingest TTFT 620-626 -> 530-539 ms.
- `gdn.alpha_beta_prefill` defaults to true: GDN alpha/beta prefill projections run as one cluster split-K launch (in-cluster reduce, no reduce kernel) instead of two cuBLASLt GEMMs. Qwen3.8-27B per GDN layer pp512 8.1-8.6 vs 11.9-12.1 us, pp4096 20.9-21.0 vs 26.8-27.2 us; pp512 e2e 11087 -> 11218 tok/s (mean of 3 pairs).
- BF16 MoE experts (Ling-3.0) are packed into one F16 slab per projection at load and decode through the device-side F16 expert GEMV, so the decode CUDA graph captures: Ling-3.0-tiny tg128 64.47 -> 447.79 tok/s, pp512 3165.51 -> 3615.04 (median of 3 alternating runs, #2983).
- NVFP4 MoE expert placement counts the phase-3 SfAtom scales (~1/8 of the expert bytes) and keeps 10 % headroom instead of 0 %: Kimi-Linear-48B (24.7 GiB with scales, 28.5 GiB free) went all-on-card and ran out of memory at load; Gemma-4-26B, Qwen3-Coder-30B and Qwen3.8-Flash-Next place as before (#2984).

### Fixed
- NVFP4 activation blocks with a scale under 2^-9 keep the scale 2^-9 in every quantizer: the prompt quantize and the MoE decode epilogue wrote 0 and dropped the block, so prompt and decode rows differed. Chunk 0 vs 32 PPL spread without a static scale: Qwen3-30B-A3B 0.3455 -> 0.0030 (chunk 0 11.3565 -> 11.0160), Gemma-4-26B 0.5987 -> 0.1903.
- A KV pool capped by free VRAM no longer reads free VRAM once per prefix-cache block it reclaims (`kv_cache.grow_retry_ms`), and grow-ahead covers the last request's size (`kv_cache.grow_ahead_fit_last`). Gemma-4-26B pp8192 queue 20.3-35.7 -> 0.1-0.4 ms, 32782 -> 36055 tok/s after other cells, pp15000 26153 -> 29043.
- The weight-streaming small-M NVFP4 GEMM triggers its PDL dependents after its own wait: next to a PDL-registered kernel, Gemma-4 decoded garbage at 2-4 rows under CUDA graphs (`degen_suite` ple-isolation FAIL, 37/37 after).
- Mamba2 hybrids (Nemotron-3-Nano) at 2+ concurrent requests: batched decode ran row 0's conv + scan for all rows (now per-row recurrent slots), and a prefill graph replay wrote the captured request's slot (slot in the key). Replies were "one,,,,,,"; degen quick 52/52, conc 16 1079-1087 tok/s vs 397-400 rotating.
- NVFP4 MoE prefix-cache resend answers like the first send: the fused router sums k tiles exactly (was an fp32 split-K order picked by row count), MoE prompt rows skip the NVFP4 tile's stream-K (`gemm.nvfp4_prompt_streamk`). Resend drift Qwen3-30B-A3B 0.086 -> 0 nats, Gemma-4-26B-A4B 0.061 -> 0; pp512 -0.7 %, conc 16 +0.4 %.
- FP8 x FP8 activations never take a batch-wide absmax: o_proj uses the checkpoint `input_scale`, checkpoints without one per-token scales (`gemm.fp8_static_act_scale`). Qwen3-8B-FP8 prefix-resend degen 0/3 -> 3/3, conc 16 2588.1-2593.6 -> 2620.6-2623.9 tok/s, pp512 33021-33088 -> 33657-33710, PPL 10.7885 -> 10.7647.
- FP8 KV prefill: a chunk attends to its own K/V at the cached E4M3 value, as later chunks and decode do, so a prefix-cache hit no longer changes the reply with its offset. Qwen3-1.7B AWQ export, hits at 64/208 tokens and cache off: 118/118 tokens, bit-equal logprobs (was a flip at token 13); Qwen3-8B-NVFP4 FP8-KV PPL 11.3201 -> 11.2202.

## [0.61.0] - 2026-11-01

### Added
- tiktoken tokenizers: a checkpoint with `tiktoken.model` and no `tokenizer.json` (Kimi-Linear-48B-A3B-Instruct) loads; rank-ordered byte BPE, specials from `tokenizer_config.json`, Kimi's `[A&&[^\p{Han}]]` regex classes rewritten for PCRE2. Ids equal HF transformers on 55 strings, 589 tokens, 0 mismatches. (#2981)
- Ling-3.0 (`bailing_hybrid`, roadmap row 52): Kimi Delta Attention scans (recurrent, chunk 16), group-limited MoE top-k (`n_group`/`topk_group`, DeepSeek-V3 too), MLA head-wise output gate. Ling-3.0-tiny BF16 greedy equals the HF fp32 reference on 8 of 8 tokens, also from a 9-token chunked prefill (`Ling3Ref`) (#2979).
- Gemma-4 E-variants (gemma-4-E4B-it), text: per-layer inputs (PLE table in mapped host RAM) and KV sharing (layers 24..41 read layer 22/23, no KV blocks of their own). Greedy equals the HF fp32 reference on 9 of 9 and 20 of 20 tokens (`Gemma4E4BRef`) (#2978).
- EVS video token pruning (vLLM #48912) for Qwen3-VL `video` parts: `runtime.video_pruning_rate` or a part's `pruning_rate` q keeps max(one frame pair, tokens x (1 - q)), dropping those least like the previous pair; M-RoPE keeps unpruned positions. Qwen3-VL-4B, 32 frames, q 0.75: 4480 -> 1120 tokens, TTFT 0.645 -> 0.522 s median (5 pairs).
- Gemma-4 audio input on gemma-4-E4B-it: `input_audio` WAV parts (16 kHz, up to 30 s) on `/v1/chat/completions`, Conformer tower + embedder on the GPU (`src/audio/`); no tower = 400. Encoder vs HF: worst-row embedding cosine 0.999976; a 10.4 s LibriSpeech clip transcribes word for word as HF fp32 does (#2980).

### Fixed
- Sampling: `top_p` now cuts the top-k candidates renormalized, as HF, vLLM and llama.cpp do; against the full-vocabulary mass it never fired while the top k held less than `top_p`, so the tail of the k was sampled (Qwen3.8: `top_k` 20, `top_p` 0.95). A top 4 holding 0.8 at `top_p` 0.75 now samples only its 2 head tokens.
- `response_format` json_schema with thinking on: a `{` the model drafted inside its reasoning engaged the schema mask there, so the request ended with empty `content` (Qwen3.8-27B-NVFP4, 6 of 6 calls); the mask now waits for `</think>`, and an EOS inside thinking closes the block first. Same calls: 6 of 6 with content and schema-valid.
- json_schema `number` with a lower bound: a fraction run to the 40-digit cap (`0.000...` under `exclusiveMinimum: 0`) left no legal token and the response stopped mid-object; the cap digit must now keep the value in bounds.

### Changed
- imp-server's default `repetition_penalty` is the model's (`generation_config.json`, else 1.0, as HF and vLLM) instead of 1.05; Gemma-4 channel models keep 1.05. Qwen3.8-27B-NVFP4, 6 German books with the top_p fix: 17 misspelled words at 1.05, 1 at 1.0; bad sentences 10.7 -> 8.1 per 1000 words (vLLM 9.6).
- Fused QK-norm + RoPE computes cos/sin once per token and runs one warp per head, bit-identical outputs: 109.2 -> 26.9 us at 2048 rows, 3.60 -> 1.68 us at 32 rows (Qwen3-14B). Qwen3-14B-NVFP4, 32 streams: +2.6 % aggregate tok/s with 1000-token prompts, +2.0 % with short ones.
- Cold-start library reserve constant 3900 -> 1536 MiB: without CUTLASS and cuBLAS v2 the first forward claims 16-107 MiB on 12 models, Qwen3.8-Flash-Next 973-1032 MiB. KV blocks after warmup are unchanged (#2436 re-sizes; Qwen3.8-27B 4950, Flash-Next 2025); weight caches and auto batch/seq resolve against 2.3 GiB less.
- MoE router GEMM at prefill takes the own split-K kernel only while cuBLASLt would accumulate in fp32 (`gemm.cublas_fp16_acc` off, Gemma-4); Nemotron-3-Nano (fp16 accumulate on) goes back to cuBLASLt: router kernels 5.83 -> 4.48 ms per pp4096 run, e2e pp4096 +0.5 % (3/3 pairs).
- Docs: `gemm.nvfp4_smallm=false` keeps NVFP4 activations (the tile GEMM quantizes them); FP16 activations at 2..32 rows are `gemm.nvfp4_smallm_a4=false`, -38 % at 32 streams on Qwen3.8-27B-NVFP4. `BatchInvarianceTest` third arm now runs that switch.

### Removed
- `gemm.nvfp4_cutlass_streamk`: no GEMM read it since CUTLASS left (#2938); the own tile plans stream-K per grid (#2934). `--set gemm.nvfp4_cutlass_streamk=...` now stops at startup as an unknown key; in `imp.conf` it logs a warning and is ignored.

## [0.60.0] - 2026-10-31

### Fixed
- `gemm.f16_tile` took grids just over one wave (Nemotron-3-Nano Mamba out_proj 2048x2688x4096: 176 tiles, 220 vs cuBLASLt 122 us); it now needs >= 80 % of its last wave filled. Nemotron pp4096 vs v0.59.2: -2.6 % -> +0.6 % (3/3 pairs, `tools/analysis/release_ab.sh`).
- `/v1/embeddings` on last-token embedders (Qwen3-Embedding, SafeTensors): imp mean-pooled pre-norm states and never loaded the prefix-less weights; it now reads `1_Pooling/config.json`, appends the tokenizer's end token and pools the normed last token. Cos vs HF 0.23-0.57 -> 0.999993+ (`make test-embed`); `make test-rerank` defaults to Qwen3-Reranker-0.6B.
- MTP drafts on a GGUF model whose quantized LM head has no NVFP4 / FP8 form (`diagnostics.no_nvfp4_decode_cache`, NVFP4 cache not built) handed the Q6_K head to `gemm()`, which refused it; the stale logits crashed the next draft (illegal address). The draft head now runs the dp4a GEMV: Qwen3.8-27B-UD-Q4_K_M 111.7 tok/s, 73.9 % accepted.
- Native MXFP4 GGUF dense weights: phase 4b freed the in-place unpacked bytes the GEMMs still read (later allocations overwrote them from the second prefill chunk on), the prefill wrote its activation into the shared workspace holding the GDN buffers, and the token embedding had no MXFP4 lookup (output left stale).
- NVFP4 MoE with host-resident experts: the expert-cache regrow kept 1536 MiB for the first forward, which claims the library reserve (2897 MiB), so the KV pool stuck at 16 blocks; it now keeps the planned reserve and stops at one slot per expert. Qwen3-30B-A3B-NVFP4, 48 host layers: tg128 0 -> 304.5 tok/s, own peak 20256 MiB.

### Removed
- cuBLAS v2 API: the materialized attention fallback, vision encoders, MoE batch / K-V batch GEMMs, the FP32 path, the calibration Hessian and GPTQ call cuBLASLt (`compute/gemm_lt_ex.h`); imp links cuBLASLt only. Release tarball 474 -> 426 MB, 43 -> 42 libraries; Qwen3-1.7B GPTQ proxy loss 66019.8 unchanged.
- cuSOLVER: GPTQ in `imp-quantize` gets the upper Cholesky factor of H^-1 from an own recursive Cholesky + triangular inverse on cuBLAS TRSM / SYRK (K 17408: 153 vs 329 ms). Release tarball 827 -> 474 MB, 46 -> 43 libraries (cuSOLVER, cuSPARSE, nvJitLink out); Qwen3-1.7B GPTQ proxy loss 66019.8 -> 66019.9.
- CUTLASS: the last TU (dense NVFP4 GEMM, `gemm_cutlass_sm120.cu`), its FetchContent and pin. Dense NVFP4 prefill, the fp32 LM head and `gemm_dispatch` run the own tile; on refusal the dense path takes cuBLASLt (M >= 2048) or the dequant fallback. Tests compare against a library-free reference GEMM. Deterministic PPL unchanged (Qwen3-8B-NVFP4 13.6200).
- CUTLASS 3.x grouped NVFP4 MoE GEMM and `gemm.moe_tile`: device- and host-args MoE prefill run the own grouped kernel, now from K 64 (was K >= 384); K % 64 != 0 takes the dequant batch path. CUTLASS TUs 2 -> 1. Qwen3-30B-A3B-NVFP4 PPL unchanged per path (11.4338 / 11.3110).
- MXFP4 FMHA prefill attention and the materialized MXFP4 attention (REFUTED #868, +10 % NLL at 9k), with `attention.mxfp4`, `mxfp4_blockscale`, `mxfp4_ksmooth`, `mxfp4_pv_fp4`, `mxfp4_promote_budget`, `mxfp4_paged_kv` (this change: 4532 lines out, 452 in).
- CUTLASS MXFP8 GEMM and `gemm.mxfp8_tile`: GDN MXFP8 prefill copies run only on the own tile GEMM; K % 64 != 0 keeps the F16 route. CUTLASS TUs 3 -> 2. Qwen3.6-35B-A3B-NVFP4 pp4096 35385-35564 -> 35444-35529 tok/s.
- `--mxfp4-prefill` and C-API `ImpConfig::use_mxfp4_prefill` (ABI change): its dual-cache GEMM branch was unreachable, no dispatch site set the payload.

### Changed
- Hero set (`docs/GOAL.md`, `make bench-competitive`): Qwen3.8-Flash-Next NVFP4 in, listed as not contestable (123.6 GiB, no vLLM arm on one 32 GB card); Qwen3.6-35B-A3B out. Qwen3.8 plus Qwen3 (3.0), no older Qwen generation. README suggests Qwen3-Coder-30B-A3B in its place.
- Qwen3.6-35B-A3B-NVFP4 left the test host: the deterministic-mode suite (`MOE_MODEL`) runs on Gemma-4-26B-A4B-NVFP4 (3/3 MoE cases pass), the roofline `nvfp4-hybrid` cell and the Qwen3.6-only MTP MoE-sidecar test (`test_mtp_forward.cpp`) are gone.
- Perf gate re-pinned at f26bad0b (`tests/perf_baseline.json`, previous pin 2026-10-30) after CUTLASS, cuSOLVER and cuBLAS v2 left the build: pp128 19210.34 -> 23237.96, pp512 41930.89 -> 45852.06, tg128 274.93 -> 281.35, own peak 6214 -> 6140 MiB. Second pass 281.27 / 45752.52.
- Gemma-4 MoE router GEMM at prefill (n >= 1024, d >= 2560, <= 128 experts) runs an own cluster split-K FP16 GEMM instead of cuBLASLt: pp4096 cuBLASLt sum 8.0 -> 0.22 ms, GEMM kernel sum 957.7-958.5 -> 954.9-957.4 ms, e2e 43548-43723 -> 43703-43864 tok/s; deterministic PPL unchanged (18.2854).
- Own tile GEMM grids up to a quarter wave (k/v projections at prefill) split every 128x64 tile in 2 k-pieces when a stream-K workspace is passed: pp512 GEMM sum Qwen3-30B-A3B 14.02-14.30 -> 13.95 ms, Qwen3-8B-NVFP4 64.9-65.4 -> 64.4-64.7, others neutral; deterministic mode unchanged.
- NVFP4 LM head GEMM (batched decode above 32 rows, perplexity harness) runs the own tile with an fp32 epilogue instead of CUTLASS: bit-equal logits, 48/64 x 151936 x 4096 242-271 vs 251-272 us; CUTLASS on refusal.
- Dense NVFP4 prefill runs the own tile GEMM from M 1 (`gemm.nvfp4_tile_min_m`, was 2048), CUTLASS only on refusal; new 128x64 tile for grids up to a quarter wave, uniform stream-K below M 2048. pp512 GEMM sum Qwen3-30B-A3B 15.5-15.6 -> 14.2 ms, Qwen3-14B 117.0-119.4 -> 116.3-117.4; pp128 Qwen3-8B 42.8-43.3 -> 34.8-35.1. PPL unchanged (deterministic).
- Own NVFP4 / FP8 tile GEMM picks its plan per grid: below half a wave every tile splits in 2 k-pieces, up to one wave data-parallel, above it hybrid vs uniform stream-K by k-steps per CTA. Tile kernel sum pp4096: Qwen3.6-35B 200.5-201.4 -> 195.2-196.0 ms, Qwen3-30B 78.3-79.1 -> 76.5-76.8, Gemma-4 128.4-130.0 -> 127.4-128.1.
- Gemma-4 NVFP4 down_proj (K 2112) runs the own NVFP4 tile from M 2048 instead of cuBLASLt block-scaled: partial last K stage, hybrid stream-K for partial waves, TMA-store epilogue. Gemma-4-26B-A4B pp4096 43682-43833 -> 44000-44183 tok/s, Qwen3-8B-FP8 26429-26485 -> 26828-26864, PPL unchanged (deterministic).
- Native FP8 checkpoints run prefill rows from M 2048 on an own FP8 GEMM (block-scaled MMA with unit scales, `gemm.fp8_tile_min_m`) instead of cuBLASLt: Qwen3-8B-FP8 pp4096 26548-26651 -> 26759-26802 tok/s, PPL 10.7654 -> 10.7691; below M 2048 cuBLASLt stays (own -18 % at pp512).
- Perf gates and test models are SafeTensors only: `verify-fast` pins Qwen3-8B NVFP4 (tg128 274.93), north star Qwen3-14B NVFP4 (170.88), the GDN battery Qwen3.8-27B NVFP4; e2e tests pick the load format from the path instead of a fixed GGUF.
- No GGUF checkpoint is left on the test host: `make test-rerank` needs `RERANK_MODEL=`, `make test-vision` no longer points `VisionGolden` at the deleted Gemma mmproj files, `/v1/embeddings` drops to implemented (0 of 1 embedder tests run).
- Release bar 2 (`make bench-competitive`) measures imp vs vLLM 0.31.0 on 8 SafeTensors heroes, one stream, speculation off: imp leads 7 by +23.3 % to +81.7 %, vLLM cannot start Nemotron-3-Nano. The llama.cpp sweep, arms and comparison tables are gone (old numbers: `docs/archive/BENCHMARKS_GGUF.md`).
- GGUF is legacy: GGUF files keep loading (one warning at load), new speedups go to SafeTensors NVFP4 / FP8 only, and vLLM on the same SafeTensors checkpoint replaces llama.cpp as the reference engine (`docs/DESIGN_DECISIONS.md`, `docs/GOAL.md`).
- GGUF decode also runs attention q / k / v and FFN gate / up of mixed quant types as one dp4a launch each (`gdn.m1_dp4a`): Qwen3.8-27B-UD-Q4_K_M tg128 87.6 -> 89.2 tok/s without the NVFP4 decode cache, 94.8 -> 95.6 with it.
- GGUF GDN hybrids decode in_proj, gate and alpha/beta of mixed quant types in one dp4a GEMV launch on one activation quantize (`gdn.m1_dp4a`, bit-equal to the single GEMVs): Qwen3.8-27B-UD-Q4_K_M tg128 79.9-80.1 -> 85.0-85.3 tok/s without the NVFP4 decode cache, 85.9-86.4 -> 89.2-91.2 with it; Q4_K_M 78.3 -> 83.2-83.7.
- Own TMA tile GEMMs issue `cp.async.bulk.tensor` into `.shared::cta` (ptxas guarded `.shared::cluster` with a CALL slow path, 8 B stack in 21 kernels), so the 256x128 weight-decode tiles move registers to the MMA warps via setmaxnreg: Qwen3.8-27B-Q4_K_M pp512 4466-4472 -> 4611-4625, Qwen3-14B-Q6_K pp1536 9383-9393 -> 9550-9581 tok/s, bit-equal.
- Q4_K / Q5_K prompt GEMMs (fp16 accumulate, M > 32) decode the GGUF blocks in the own FP16 tile instead of the raw IMMA tiles: Qwen3.8-27B-UD-Q4_K_M pp512 4175-4179 -> 4384-4405, pp2048 4368-4374 -> 4772-4776; Q4_K_M pp2048 4276 -> 4923 tok/s; PPL 4.9905 -> 4.9934 / 5.0635 -> 5.0653. `gemm.q45k_tile`.
- The weight-decode tiles (Q6_K, Q4_K, Q5_K) choose 256x128 by wave count with a per-format cost instead of a fixed 170-tile threshold: Qwen3-14B-Q6_K pp1024 8700-8731 -> 9372-9388 tok/s, pp512 / pp1536 unchanged.
- Native MXFP4 prompt GEMMs (M <= 1024) decode E2M1 inside the own FP16 tile instead of a weight dequant into scratch + FP16 GEMM per call (bit-equal): Qwen3.5-4B-mxfp4 pp512 19614-19904 -> 21965-22593, pp1024 25299-25758 -> 26310-26491 tok/s; PPL 11.6369 -> 11.6367. `gemm.mxfp4_tile`.
- Q6_K prompt GEMMs decode the GGUF blocks inside an own FP16 tile kernel instead of a whole-weight dequant + cuBLASLt per call (bit-equal to dequant + the own tile, up to M 1536): Qwen3-14B-Q6_K pp128 2625-2888 -> 4165, pp512 6545-6611 -> 8364-8365, pp1536 8484-8549 -> 9000-9013 tok/s; PPL 11.4543 -> 11.4542. `gemm.q6k_tile`.
- MXFP4 GGUF GDN hybrids no longer force the 4x FP16 decode cache: GEMV decode, W4A16 prefill through a one-weight dequant scratch. Qwen3.5-4B-mxfp4: tg128 156-166 -> 259-267 tok/s, own peak 14880 -> 3454 MiB, PPL 11.6735 -> 11.6369, pp512 28k -> 19-20k, pp4096 31k -> 27-29k tok/s. `attention.mxfp4_fp16_fallback` restores it.
- Dense MXFP4 prefill GEMMs run the own tile kernel (MX4 configs, bit-equal to CUTLASS), the CUTLASS MXFP4 TU is gone (4 -> 3 CUTLASS TUs): flushed bench own/CUTLASS geomean 0.968 over 18 shapes x 2, slower only at K 2560 with M <= 2048 (+2..13 %). K % 128 != 0 is refused (was K % 32).
- The expert cache gives slots only to layers whose experts stay in host RAM: Qwen3-30B-A3B-Q4_K_M, 24 of 48 layers on the host, same 3071 MiB: 52 -> 104 slots per layer, tg128 276.9-283.7 -> 324.4-325.7 tok/s; Qwen3-30B-A3B-NVFP4 24 host layers: pool 14580-14944 MiB -> 7776 MiB, own peak 28326-28843 -> 21118-21138 MiB.
- GGUF MoE experts in host RAM decode on the device expert cache (routing, residency and miss copies on the GPU, CUDA graphs stay on): Qwen3-30B-A3B-Q4_K_M with 48 host layers tg128 73.6-75.2 -> 235.1-237.5 tok/s; prefill on that path 316.6-350.9 -> 280.1-328.1 tok/s.
- IQ3_S prompt GEMMs compute their piece offsets without branches (a per-lane branch chain diverged 6x per K-step): Qwen3.8-27B-UD-Q4_K_M IQ3_S kernel sum 15.35-15.79 -> 12.03-12.71 ms per pp512 run, PPL 4.4968 both (bit-identical).
- GDN projection MXFP8 prefill GEMMs run the own tile kernel (MXFP8 format, column scale fused) instead of CUTLASS plus a scale pass: Qwen3.6-35B-A3B-NVFP4 pp4096 class sum 175.3 -> 159.6 ms, e2e 33595-34067 -> 33774-34365 tok/s, PPL 6.7308 -> 6.7158. `gemm.mxfp8_tile`.
- Gemma-4 hd=512 attention prefill runs an own split-D FA2 kernel instead of cuBLAS materialized scores: Gemma-4-26B-NVFP4 pp4096 e2e 41057-41213 -> 42620-42789 tok/s, PPL 409.5548 -> 407.3936 (deterministic). `attention.hd512_prefill`.
- The own grouped NVFP4 MoE GEMM takes expert widths with K % 128 == 64 (a half last stage): gpt-oss-20b moves off CUTLASS, GEMM kernel sum pp4096 256.0-296.4 -> 238.0-238.5 ms, e2e 51906-51964 -> 53165-53342 tok/s; PPL 262.6413 both arms.
- NVFP4 MoE prefill runs an own grouped GEMM instead of CUTLASS 3.x grouped (bit-exact, persistent, TMA with per-expert `tensormap.replace`): Qwen3-30B-A3B-NVFP4 GEMM kernel sum pp512 98.8-99.1 -> 94.5-95.1 ms, pp4096 260.0-260.7 -> 243.2-245.6 ms; PPL 11.4338 both arms. `gemm.moe_tile`.
- FP16-accumulate prefill GEMMs with K >= N and a full wave of tiles run an own kernel instead of cuBLASLt (bit-equal): Qwen3-14B-Q6_K pp2048 GEMM kernel sum 1502.9-1508.7 -> 1419.5-1426.1 ms, e2e 9304-9330 -> 9692-9695 tok/s, PPL 9.2022 both arms. `gemm.f16_tile`.
- The own NVFP4 prefill GEMM gains stream-K and a wave-cost tile pick: Qwen3.8-27B pp4096 GEMM kernel sum 1541.2-1544.7 -> 1533.9-1534.8 ms vs cuBLASLt; at M < 2048 it trails CUTLASS by 0.3-1.8 % (was 7 %), so CUTLASS stays there.
- Dense NVFP4 prefill GEMMs at M >= 2048 run an own kernel (TMA, `mma.sync` mxf4nvf4, 128x128 / 128x256 tiles) instead of cuBLASLt, bit-equal to CUTLASS: Qwen3.8-27B pp4096 GEMM kernel sum -0.9 %, PPL 4.6079 both arms. `gemm.nvfp4_tile_min_m` (0 = off). ROADMAP 123.
- Tooling drops the stale CUDA images: `make kernel-resources` and its preflight row run `cuobjdump` from `$(DEV_IMG)` (13.4.3) instead of a leftover 13.4.2 `imp:builder`; `Dockerfile.ciq` builds on `imp:toolchain` instead of the gone 13.3 `imp:builder-133`, `cupy-cuda12x` -> `cupy-cuda13x` (#2890).

## [0.59.2] - 2026-10-27

### Fixed
- `GET /v1/models` no longer answers 500 when one entry under `--models-dir` is unreadable or a looping symlink: the entry is skipped, the rest is listed (#2884).
- Qwen3.8-Flash-Next server decode in the v0.59.0 notes (143.50 -> 150.3 tok/s, #2876, #2877) does not reproduce: the v0.59.0 image reads 90.24 (all tokens) and 91.91 (answer only) tok/s over 6 chat prompts x 400 tokens; only thinking tokens counted against answer-only time reach 187. Release title corrected.

## [0.59.1] - 2026-10-27

### Added
- `scripts/bench-community.sh`: pulls the image, benches Qwen3-8B Q8_0 and gpt-oss-20b MXFP4 from Hugging Face in 3 fresh processes each, prints a Markdown block (GPU, driver, CUDA, imp version). RTX 5090: tg128 283.16 / 402.62 tok/s.

### Changed
- README and `docs/BENCHMARKS.md` re-measured on the v0.59.0 image: Qwen3.8-27B one user without speculation 96.3 tok/s vs vLLM 0.31.0 69.9; MTP k=2 on both, 6 chat prompts: 126.49 vs 116.84 (`tools/analysis/mtp_vs_vllm.sh`). Qwen3.8-Flash-Next server decode 92.1 tok/s, ~68 GiB host RAM.

### Fixed
- `scripts/stage-model.sh` defaults to `ghcr.io/kekzl/imp:latest` (pulled when missing) instead of exiting without a local `make build`, and sizes free disk on a fresh output directory instead of reading 0 GiB.

## [0.59.0] - 2026-10-25

### Changed
- Host-expert NVFP4 prefill uploads its staging pointer and alpha tables once instead of per expert block, and converts scales only for routed experts (bit-identical). Qwen3.8-Flash-Next pp32 272.6-275.6 -> 255.1 ms with a cold cache, server TTFT over 6 prompts 301.7 -> 295.0 ms (#2878).
- Qwen3.8-Flash-Next frees its F16 attention projections (1140 MiB): prefill rebuilds them from the FP8 decode sidecar, the expert cache takes the bytes (396 -> 423 slots/layer). Server decode over 6 prompts 148.4 -> 150.3 tok/s, TTFT 316.4 -> 292.2 ms, prefill PPL 5.0131 -> 5.0057, decode-path PPL unchanged (#2877).
- Qwen3.8-Flash-Next decodes its FP16 attention projections from the FP8 sidecar (`gemm.fp8_attn_proj=auto` now covers Qwen4Exp): server decode over 6 prompts 143.50 -> 149.87 tok/s, decode-path PPL 5.0246 -> 5.0285 (#2876).
- GGUF prompt GEMMs (IMMA, above 32 rows) run 2 instead of 3 barriers per K-step: the next stage loads after the first one. Qwen3.8-27B-UD-Q4_K_M IMMA kernel sum 1202.4 -> 1194.4 ms, pp512 4201-4237 -> 4229-4258 tok/s (#2875).
- GGUF prompt GEMMs (IMMA, above 32 rows): IQ4_XS / IQ4_NL / Q5_K weights are decoded once per CTA instead of once per warp, A loads by ldmatrix. Qwen3.8-27B-UD-Q4_K_M pp512 4003-4031 -> 4178-4203 tok/s (llama.cpp 4179), IQ4_XS gate 298.3 -> 270.6 us, PPL 5.0059 both (#2874).
- GGUF IQ3_S runs native (dp4a decode, IMMA prompt GEMMs: 564 -> 406-457 us at pp512), Q3_K GEMVs read words (verify rows 95.4 -> 38.6 us), FP16-cached GGUF weights at 2..32 rows run in place. Qwen3.8-27B-UD-Q4_K_M MTP imp-cli 136.0-136.7 -> 142.5-142.8 tok/s, tg128 +0.74 %, -191 MiB, PPL 5.0068 -> 5.0059 (#2872).
- GGUF Q3_K / Q4_K / Q5_K dequant runs one warp per super-block (uint4 stores): 17408 x 5120 Q3_K 482.6 -> 146.8 us, Q5_K 204.7 -> 116.7 us. Qwen3.8-27B-UD-Q4_K_M at a 24 GB budget (no FP16 cache, dequant on every prompt GEMM) pp512 3887-3889 -> 3956-3963 tok/s; 32 GB neutral (#2873).

## [0.58.0] - 2026-10-24

### Fixed
- The weight-upload batch clamp trims its KV reserve (capped at VRAM/5) down to one sequence at max_seq_len before it drops a slot; the memory plan sizes the pool. Qwen3.8-27B-Q4_K_M at 32 slots was clamped to 31 for 39 MiB: 32 streams 860 -> 1295 tok/s. (#2860)
- Single-stream decode of GGUF files with mixed gate/up types (Unsloth UD) read up_proj in gate's format: Qwen3.8-27B-UD-Q4_K_M PPL at prefill chunk 1 248320 -> 5.0855, first chat turn no longer `We<|endoftext|>...`. IQ4_NL/IQ4_XS get native dp4a GEMVs, uncached dp4a types a token GEMV: tg 45.1 -> 87.4 tok/s. (#2848)

### Added
- `speculative.mtp_head`: a GGUF without an MTP block takes the Qwen `mtp.*` head of the same base model from a .safetensors file. ggml-org Qwen3.8-27B-Q4_K_M with the NVFP4 export's `mtp.safetensors`: 1-stream server decode 77.2 / 77.5 -> 92.9 / 124.6 tok/s, 79 % of drafts accepted. (#2852)
- GGUF MTP: the nextn block of Unsloth UD Qwen3.8 GGUFs loads as the MTP head (`speculative.mtp_k` auto, single stream, +928 MiB FP16). Qwen3.8-27B-UD-Q4_K_M 1-stream server decode 86.1 -> 95.5 tok/s, 69.6 % of drafts accepted. (#2850)
- `runtime.no_vision`: drops a checkpoint's Qwen3-VL tower at init, image and video parts answer 400. Qwen3.8-Flash-Next text-only gets the tower's 1079 MiB arena reservation back: 396 -> 422 expert slots/layer, tg512 85.64 -> 87.26 tok/s (code prompt, 6 of 6 pairs faster over 3 prompts). (#2842)

### Changed
- IQ4_NL prompt GEMMs above 32 rows run the BM=128 IMMA kernel instead of 32-row blocks: gate/up 524 -> 395 us, down 498 -> 372 us per launch at pp512, Qwen3.8-27B-UD-Q4_K_M pp512 127.6-127.9 -> 126.9-127.5 ms, PPL unchanged (5.0068). (#2864)
- Q5_K prompt GEMMs above 32 rows run 128-K steps (4 sub-blocks per barrier pair): Qwen3.8-27B-UD-Q4_K_M pp512 133.6 -> 128.1 ms, pp2048 509.8 -> 487.9 ms, PPL unchanged (5.0068); IQ4_XS and Q8_0 keep 64-K steps (128-K measured +1.9 % / +1.6 %). (#2863)
- A speculative verify step skips the forward's own last-row LM head (greedy_argmax_all projects every chunk row): Qwen3.8-27B MTP imp-cli 1 stream NVFP4 4-prompt mean 117.1 -> 124.4 tok/s, Q4_K_M 116.7 -> 119.5, UD 104.3 -> 107.2, same accepted drafts. (#2859)
- A speculative verify step takes the producer-fused NVFP4 activation quantize of batched decode (the norm writes the small-M GEMM input): Qwen3.8-27B-NVFP4 MTP imp-cli 1 stream 102.3-102.9 -> 104.8-105.2 tok/s, same accepted drafts, degen_suite 52 of 52. (#2858)
- MTP drafts on a 16-bit LM head served as FP8 read an NVFP4 copy of the head (+682 MiB while MTP is on); verification stays on FP8: Qwen3.8-27B-NVFP4 imp-cli 1 stream 102.3-102.9 -> 105.5-105.7 tok/s, degen_suite 52 of 52. (#2856)
- GDN alpha/beta of a speculative verify step (2..32 rows) run the one-launch narrow FP16 GEMM instead of two cuBLAS split-K GEMMs: Qwen3.8-27B-NVFP4 MTP imp-cli 1 stream 102.3-102.9 -> 105.4-106.1 tok/s, verify 19.0 -> 18.5-18.7 ms, degen_suite 52 checks 0 FAIL. (#2857)
- GGUF IMMA prompt GEMMs whose last wave is under half full (Q4_K, Q8_0, IQ4_XS, Q5_K at BM=128) run the trailing column tiles K-split as one more wave: Qwen3.8-27B pp512 Q4_K_M 129.4 -> 124.2 ms (4124 tok/s), UD-Q4_K_M 140.4 -> 134.0 ms, pp4096 and PPL flat. (#2855)
- MTP verify rows (2..4) decode each Q4_K / Q5_K / Q8_0 / IQ4_XS block once for all rows, and reuse the activations across 4 weight rows at K >= 8192: Qwen3.8-27B-Q4_K_M with `speculative.mtp_head`, verify step 22.9 -> 20.1 ms, imp-cli tg600 98.9 -> 112.6 tok/s. (#2853)
- MTP draft attention runs warp-parallel with split-K past 512 cache rows; the prefill feed runs Q, attention and MLP for its last row only. Qwen3.8-27B-Q4_K_M + `speculative.mtp_head`, 6.4k-token prompt: prefill 1860-1893 -> 1552-1554 ms, decode 62.2-64.2 -> 74.4 tok/s, same drafts. (#2854)
- GGUF GEMMs of 2..4 rows (MTP verify, 2..4-token prompts) run one multi-row dp4a GEMV over the blocks for every dp4a type, Q3_K included (dequantized per call before): Qwen3.8-27B-UD-Q4_K_M MTP verify step 22.0-22.2 -> 20.0-20.5 ms. (#2851)
- GGUF Q4_K decode rows (batched decode, speculative verify) run the IMMA tile instead of the dp4a row kernel, uncached Q8_0 / Q4_K token GEMVs take the dp4a GEMV: Qwen3.8-27B-Q4_K_M server at 32 streams 288 -> 938 tok/s, UD-Q4_K_M 533 -> 875 tok/s. (#2850)
- GGUF IQ4_NL / IQ4_XS / Q5_K weights (Unsloth UD) and wide Q8_0 prompt chunks run IMMA on the blocks instead of a dequant per call: Qwen3.8-27B-UD-Q4_K_M pp16/pp512 84.1/161.5 -> 22.9/140.7 ms, Q4_K_M pp512 132.8 -> 127.9 ms, PPL chunk 0 5.0744 -> 5.0699. `gemm.gguf_imma_smallm`. (#2849)
- Dense GGUF Q6_K prompts of 2..32 tokens run the Q6_K IMMA kernel (K-split, BM=32) instead of dequantizing every weight per chunk: Qwen3-14B-Q6_K pp2..pp32 39.4-41.4 -> 19.7-21.2 ms, pp512 unchanged, PPL at chunk 32 11.4532 -> 11.4519. `gemm.q6k_imma_smallm`, off under `runtime.deterministic`. (#2844)
- Dense GGUF Q4_K prompts of 2..32 tokens run BM=32 IMMA tiles with a K-split (off under `runtime.deterministic`), Q8_0 weights without IMMA planes are read in place via dp4a: Qwen3.8-27B-Q4_K_M pp2/pp16 53.6/59.4 -> 23.0/29.5 ms, gemma-3-12b-it-Q4_K_M pp16 25.9 -> 8.7 ms, pp512 unchanged. (#2846)
- Dense Q6_K prompts of 2..32 tokens use a new IMMA kernel: one 210-B super-block per K-step via 16-B `cp.async`, empty 16-row halves skipped. Qwen3-14B-Q6_K pp2..pp32 19.7-21.2 -> 9.7-11.9 ms (Q6_K GEMM avg 65.9 -> 29.3 us), pp33 and pp512 unchanged, PPL chunk 32 11.4477. (#2845)
- Dense uncached Q8_0 rows 4..32 (GGUF GDN projections) run a raw IMMA kernel on the GGUF blocks, GDN gate/alpha/beta share one activation quantize: Qwen3.8-27B-Q4_K_M pp16/pp32 27.8/36.9 -> 23.5/26.1 ms, pp512 unchanged, PPL chunk 32 5.0841 -> 5.0753. `gemm.q8_0_imma_smallm`. (#2847)

## [0.57.0] - 2026-10-21

### Changed
- CUTLASS v4.8.0 -> v4.8.1: in the C++ headers only `include/cutlass/version.h` moves (the fixes are CuTe DSL / Python); SASS of all 1106 kernels in `libimp.a` identical (#2840).
- `max_tokens` defaults to the remaining context on every server dialect, in `imp-cli` and the web UI (was 8192, web UI 512; `--max-tokens N` sets a fixed default). KV admission and pool growth still plan in 8192-token steps. Reasoning is capped at `runtime.think_max_tokens` (32768; 6144 before at the 8192 default) (#2839).

### Fixed
- `imp-cli --interactive` honours `--max-tokens`: `max_tokens_set` was never set, so every interactive turn ran with 16384 (#2839).
- A tool call the model ends at EOS without its close tag is a call, not text; a Qwen `<function=NAME>` body without `<parameter=...>` becomes `{"input": body}` (freeform tools such as Codex's `apply_patch`). Held text at stream end keeps stream order. Codex with a model catalog on Qwen3.8-Flash-Next: 9/10 -> 10/10 (#2838).
- `docs/CODEX.md`: Codex CLI config for imp, including the `model_catalog_json` entry Codex needs to offer `apply_patch` to a model it does not know (#2838).
- `/v1/responses` joins `instructions`, system and developer items into one leading system message. Codex 0.163.0 sends two developer items; Qwen templates dropped the second (sandbox permissions) on every request. Codex `exec` battery on Qwen3.8-Flash-Next: template raises 38 -> 0 per round, image task 0/2 -> 1/2 (#2837).

## [0.56.0] - 2026-10-21

### Added
- Qwen3.8-Flash-Next reads images: `vision_config.model_type` `qwen4_exp_vision` maps onto the Qwen3-VL tower (333 tensors, out 2560). `tools/analysis/vision_sight_check.py`: 8/8 counts vs 2/8 for a constant answer; `/v1/responses` `input_image` answers about the picture (#2835).
- Every cuBLASLt algorithm pick logs one INFO line `[gemm-algo] pick M K N <path> cand[i/n]: id tile stages splitk red swizzle custom`, so two process starts diff line by line. Qwen3-8B-FP8 pp512: 4 lines, identical over 2 starts. `cublasGemmEx` autotune picks are not exposed by cuBLAS (#2832).
- Greedy JSON / schema / regex / grammar / tool-constrained requests speculate: a verify row counts only if the request's mask allows its argmax (`speculative.constrained`, default on). Qwen3.8-27B-NVFP4 `--max-batch 1`, `mtp_k=2`: json_object 93.4-94.4 -> 103.8-112.3 tok/s, json_schema 90.3-94.0 -> 99.4-108.3 (#2816).

### Changed
- Perf gate re-pinned at e04f6383 (`tests/perf_baseline.json`, previous pin 2026-09-28): pp512 14053.01 -> 16443.57, pp4096 16197.82 -> 18516.20, pp128 6132.05 -> 7663.61 from #2668, never re-pinned; tg128 282.97 -> 281.84. A 16 % prefill drop no longer passes the 8 % gate (#2827).
- CUDA 13.4.2 -> 13.4.3: build, runtime, CI and ncu images by digest. nvcc V13.4.92, cudart 13.4.92 and cuBLASLt 13.8.0.4 are unchanged; the image moves cuSOLVER 12.3.4.7 -> 12.3.5.3, NCCL 2.31.2 -> 2.32.3, OpenSSL 3.5.5-1ubuntu3.5 -> 3.7 (#2825).
- cpp-httplib v0.61.0 -> v0.62.0: strict request line, `Host` required on HTTP/1.1, connection closed after ambiguous framing or a partly read body (request smuggling), request head bounded by the read timeout as a whole. imp-server sets no `Content-Type` or `Content-Length` by hand, so the behaviour changes do not reach it (#2830).
- cpp-httplib v0.60.1 -> v0.61.0: a request with more than one `Host` line or an invalid `Host` byte gets 400 (RFC 9112 §3.2); Mbed TLS / wolfSSL wildcards match the leftmost label only (imp uses OpenSSL); `set_payload_max_length(0)` is unlimited on chunked reads too (#2825).
- `scripts/check-release.sh` runs `make test-hybrid-restore` (the Qwen3.5-4B GDN restore group of `make test-e2e`, 15 tests); a failure or a skip fails the release. The group was red from #2560/#2568 to #2820 with no blocking gate (#2821).
- Sampled requests speculate on dense GDN hybrids; only MoE keeps `sampling_verify_numerics`. Qwen3.8-27B-NVFP4 `--max-batch 1`, MTP, temperature 0.7 / 1.0, 3 prompts x 2 seeds: 95.6 -> 108.5-112.6 tok/s, 95.5 -> 111.9-112.1 (#2817).
- DSpark drafter (`speculative.dspark_model`): per-row FP8 weights (`speculative.dspark_fp8`, default on) and a CUDA-graph propose. Qwen3-8B-NVFP4 propose 3.07 -> 1.76 ms per draft, code 2x nospec tok/s, prose at parity (was -7.7 %), drafter VRAM 4013 -> 2541 MiB (#2814).

### Fixed
- `/v1/responses` reads `input_image` parts (`image_url` as URL or `data:` URI) and passes them to the vision path; it answered 400 `unsupported input content part type: input_image`, so Codex could not send a picture. A model without a vision tower answers 400 `vision_unavailable` (#2834).
- `scripts/gen_perf_baseline.sh` keeps the previous pin's thresholds, `own_peak_note` and `_thresholds_note`; it dropped `paired_decode_regression_pct` (read by `make verify-ab`) on every re-pin (#2829).
- CI `Build`: the background static gates skip `kernels` (`IMP_GATE_SKIP`); next to a ccache-warm build they read a half-linked `libimp.a` and reported 50 kernels gone (run 39418394757). The `Kernel resources` step still reads the finished artifact (#2824).
- Seeded sampled output repeats across server starts: cuBLAS(Lt) algorithms come from heuristic order, timing is opt-in (`gemm.algo_timed`). Qwen3.8-27B-NVFP4, 20 seeds at temperature 1.0: 3 different results in 5 starts before, 4/4 identical after; decode tg128 and Qwen3-1.7B pp512 within run-to-run noise (#2822).
- A rearmed graph decode burst penalizes the whole output, not only its own tokens: `repetition_penalty` (server default 1.05) forgot everything before the last burst (128 tokens, 8 on n-gram misses). Greedy, `presence_penalty` 1000, 200 tokens over a 256-token vocab: 157 repeated tokens -> 0 (`EngineIntegrationTest.RearmedBurstKeepsPenaltyHistory`) (#2818).
- An armed MTP head no longer binds constrained requests the verify refuses (sampled, or `speculative.constrained=false`): they keep the constrained pipeline. Qwen3.8-27B-NVFP4 `--max-batch 1`, `mtp_k=2`: json_schema 69.0 -> 93.2 tok/s, json_object 69.0 -> 92.8 (#2815).
- C API: `imp_prefill_with_params` passes `json_mode`. Only `imp_decode_step` set it, after admission, so the JSON FSM was never built through the C API, `imp_generate` included (#2816).

## [0.55.1] - 2026-10-19

### Fixed
- `/v1/responses`: replayed `function_call` / `custom_tool_call` items join the assistant message before them instead of opening a new assistant turn. A replayed Codex turn on Qwen3.8-Flash-Next-NVFP4 ended after its preamble without the call in 7 of 30 runs, 0 of 30 after (#2807).
- Streaming with a stop sequence (on think models the server's own `"\nHuman"`) dropped up to 5 bytes of the text before a tool call and after the last one; "Sure, listing the files now." streamed as "Sure, listing the files" (#2807).

## [0.55.0] - 2026-10-19

### Added
- `speculative.recycle_tree`: token recycling drafts the best-first tree of successor paths (branching at every depth, slot costs learned from the verify argmax). Opt-in: Qwen3-14B Q6_K `--gpu-layers 0`, prose + code + list 24.70 -> 25.10 tok/s summed, per prompt -6 to +6 %; greedy output identical (#2800).
- `speculative.dspark_model`: DSpark block drafter (deepseek-ai/dflash_qwen3_8b_block7) drafts 7 tokens per verify from target hidden states; opt-in, batch 1, dense targets. Qwen3-8B-NVFP4 code 280.70 -> 457.96, list 281.63 -> 349.25, prose 282.25 -> 260.43 tok/s (#2806).

### Changed
- Graph-captured speculative verify chunks run their NVFP4 GEMMs through the small-M kernel (`speculative.verify_smallm_captured`, default on); eager verify keeps the batched GEMV. Qwen3-14B NVFP4 n-gram tg 228.66 -> 249.27 tok/s; Q6_K 16-row verify 31.47 -> 12.17 ms (#2802).

### Fixed
- `/v1/responses` accepts Codex CLI requests: `custom` tools (`apply_patch`) map to a function with an `input` string and return as `custom_tool_call`, `namespace` tools are flattened, hosted tools (`web_search`, `tool_search`, ...) are dropped. Was a 400 "unsupported tool type: custom" (#2807, #2808).

## [0.54.0] - 2026-10-18

### Added
- Releases attach `imp-<version>-linux-x86_64.tar.gz`: imp-server, imp-cli, imp-quantize, imp-bench with cudart, cuBLAS and glibc bundled, the host needs only the NVIDIA driver (`make bundle`). 824 MB; on `debian:12` Llama-3.2-3B Q8_0 greedy matches the image byte for byte.
- InternVL3.5 takes `video` content parts on the server: each frame is one 448 x 448 tile, rendered as HF `replace_video_token` (`Frame{i}: <img>...</img>`). InternVL3.5-2B, frames cat, cat, bus, bus: "A cat and red double decker buses.", 1077 prompt tokens.
- `imp-quantize --gptq F.hess`: GPTQ error feedback for NVFP4 exports, Hessians from `imp-cli --calibrate F --set calibration.hessian=true`; opt-in, damp 10. AWQ+GPTQ PPL: Qwen3-0.6B 27.59 -> 27.17 (mean of 7 damps), Qwen3-1.7B 18.07-18.46 vs AWQ 18.23; damp 0.01 loses to round-to-nearest.
- SAE features: `imp-server --sae DIR` (Gemma Scope 2), `"sae_features": N` adds the strongest features per token, `"sae_clamp": {id: value}` steers; Web UI "Concepts" panel. gemma-3-12b-it Q4_K_M, layer 24: L0 58.5, reconstruction error 0.055 (same SAE at layer 10: L0 2193, error 99.4).
- Classifier-free guidance: `cfg_scale` on chat decodes a shadow without the system message (or with `cfg_negative_prompt`) in the same step and samples l_b + s (l_a - l_b). Qwen3-4B Q8_0, "exactly three words": unguided "Sushi is my favorite.", cfg 1.5 "Sushi, fresh, delicious".
- `banned_strings` on chat: a completed phrase rewinds output and KV to its first token, bans that token there and resamples; the stream holds back what may still be retracted. Qwen3-4B Q8_0, temp 0, "Eiffel Tower" banned: same text up to "iconic", then "Notre-Dame Cathedral".
- `banned_regex` on chat: 1..16 PCRE2 patterns, the leftmost match ending in new text inside the last 256 bytes rewinds like `banned_strings`. Qwen3-4B Q8_0 and Nemotron-3-Nano NVFP4, temp 0, `\b1[0-9]{3}\b` on a list of Paris buildings with years: 5 matches -> 0; a pattern that does not compile or matches "" is a 400.
- `banned_strings` on hybrids (GDN/SSM): a rewind restores a recurrent slab saved after the prefill or every 32 tokens and re-forwards the kept tokens. Qwen3.8-27B NVFP4 and Nemotron-3-Nano NVFP4, temp 0: the token after each ban is the unbanned run's rank-2 alternative there (3 of 3 cases each).
- Logit lens: `"logit_lens": N` on chat adds rank, logprob, top-N and entropy of every layer to each logprobs entry; Web UI "layer readout" grid. Last layer = sampler within 6.1e-6 on Qwen3-4B, Qwen3.8-27B NVFP4, gemma-3-12b; decode runs eager while on (Qwen3-4B: 20 tokens 65 -> 195 ms).
- Web UI token loom: in the token view, click a token and pick a `top_logprobs` alternative; a new chat continues that prefix via `continue_final_message` on the prefix cache, the source chat stays. `drive.py features` on the dev mock: 4 new branch checks, 35 checks, 0 false.
- Assistant prefill: `continue_final_message` (vLLM field) on chat and `/v1/responses`, and a trailing assistant turn on `/v1/messages`, continue that text (HF cut rule) instead of opening a new turn. Qwen3.8-27B: "Seventeen times twenty-three equals" -> " three hundred and ninety-one."; an open `<think>` prefix continues as reasoning.
- Web UI redesign in the logo's colours with an imp mascot: saved conversations, sampling panel, edit/continue, logprobs view, end thinking, structured output, images, `/tokenize` count, `/metrics` tab, GPU joules per answer. `drive.py features` on the dev mock: 16/16 checks pass.
- Per-request control vectors: `--control-vector NAME=PATH` loads a llama.cpp cvector GGUF, `"control_vector": NAME` or `{name, scale}` adds scale * v_l after each layer it carries. Qwen3-4B Q8_0: scale 0 reproduces the base text, scale 4 steers it.
- `scripts/check_model.sh <hf-repo> [--nvfp4]`: download, HF BF16 PPL on the CPU, imp PPL, `/tokenize` ids vs HF, reasoning split and `json_object` as one table under the GPU lock. MiniCPM5-2B: 7 rows, 10.4937 vs HF 10.4138, ids identical.
- Verified checkpoints: MiniCPM5-2B (bf16) and LFM2.5-24B-A2B (imp-quantize NVFP4), `ppl_corpus_45k` 10.4937 vs HF BF16 10.4138 and 18.7776 vs 18.8191.
- `/metrics`: `imp_gpu_power_watts` and `imp_gpu_energy_joules_total` from NVML (`dlopen`, absent without libnvidia-ml). A 60-token Qwen3-4B Q8_0 chat reads 18.4 J on the driver counter.

### Changed
- Web UI: NVIDIA green palette (red kept for warnings), the imp mascot as logo, tok/s readout moved from above the composer into the header; markdown tables keep words whole in narrow cells and `\*` escapes print the character. Screenshots: `docs/webui*.png`.
- VRAM planner keeps one measured margin (library reserve + 4 % allocator headroom): `vram.reserve_floor_pct` 10 -> 0, `vram.kv_fraction` 0.8 -> 1.0, both stay opt-in. Qwen3.6-35B-A3B NVFP4 KV ceiling 118128 -> 143184 tokens; 9 of 10 models unchanged.
- `--gpu-layers` turns on token recycling (width 8, multi-candidate verify up to 64 rows instead of 17) unless `speculative.token_recycling` is set: Qwen3-14B Q6_K `--gpu-layers 0`, prose 5.30 -> 7.22 tok/s, code rewrite 6.85 -> 9.80; greedy output byte-identical to speculation off.
- Top-k sampling kernels select by radix instead of k rounds of block argmax: 66.77 -> 18.76 us per decode step (Qwen3-4B Q8_0, top-k 40), same sampled tokens (588 configs x 12 seeds byte-compared against the old kernels).
- n-gram speculation never gives up under `--gpu-layers` (a verify costs one streamed pass like a decode step): Qwen3-14B Q6_K `--gpu-layers 0`, code rewrite 5.30 -> 6.83 tok/s, prose 5.28 -> 5.29.
- Less VRAM and fewer graph instantiates: nomic-bert frees its Q8_0 sources after the FP16 dequant (128 MiB pool back), the batched NVFP4 LM head borrows the prefill SfAtom (Qwen3-14B 46 MiB), FFN prefill graphs reuse evicted execs via `cudaGraphExecUpdate` (Qwen3-4B, 40 mixed prompts: 396 -> 324 instantiates).
- `imp-quantize --calib` covers glm4_moe_lite and nemotron_h with measured defaults (#2477). PPL vs RTN, two `ppl_corpus_45k` slices: GLM-4.7-Flash `ABCDEGKQS` 10.4179 / 13.5082 vs 10.4301 / 13.7470; Nemotron-3-Nano `G` 10.1743 / 12.4981 vs 10.2391 / 12.5052 (Mamba2 out_proj E +12 %, opt-in).
- The shipped fatbin is `sm_120a` SASS only: `IMP_DISABLE_120F_FALLBACK` defaults ON (C-012), the `compute_120f` PTX for cc 12.1 (GB10) is opt-in with OFF and lacked 26 `-rdc` kernels anyway. RTX 5090 / 5080 / 5070 Ti load `sm_120a` as before.
- NVFP4 GEMVs register PDL without the MaxL1 carveout (it cost -5.3 % on the verify kernel), the speculative-verify GEMVs now with PDL. Qwen3.8-27B NVFP4 tg128 +0.54 %, 32 streams 1933.4 -> 1961.1 tok/s, MTP k=3 verify unchanged.
- Host fp16/bf16/E4M3 conversion lives once in `core/fp_bits.h` (11 copies replaced, bit-identical over all 2^32 floats and every 8/16-bit input); the 8 lazy cuBLAS/cuBLASLt handles share one create helper that aborts naming the site (4 ignored a failed `cublasCreate`). SASS unchanged in 1023 kernels.
- Launch-guard gate decides the 23 kernel launches inside `#define` bodies (a check in the body, or at every expansion before its function closes); test-only `ScratchStack` (213 lines) removed.
- tokenizer.json pre-tokenizers run step by step on PCRE2 10.49 (Split with all behaviors and invert, ByteLevel, Digits, Punctuation, Whitespace) instead of hand-written family scanners; GGUF pre names map to their regex. 32 local tokenizers: 0 of 1210 parity records differ from HF; encode 1.20x slower on average.
- Short prompts on Q8_0 GGUF prefill on a 32-wide IMMA N tile (M <= 64, under one wave), bit-identical rows. Qwen3-8B Q8_0 pp40 15.18 -> 11.81 ms; server TTFT p50 for ~35-token chats 17 -> 13 ms.
- APA 0.6.1 -> 0.8.1 (kekzl/apa c616972): pass 1 on a 1+2*96-tile KV window, pass 2 per window segment. Llama-3.2-3B Q8_0 pp106451 dense 6281.57 -> 6185.58 ms (eps 0.01), sparse 4551.82 -> 4566.35 ms; PPL Qwen3-8B 10.7953 -> 10.7982, Llama-3.2-3B 17.3663 -> 17.3663; workspace 4096x32768 99.1 -> 105.2 MiB.
- APA 0.8.1 -> 0.8.2 (kekzl/apa abe6994): KV quantization multiplies by the reciprocal of the power-of-two head scales, outputs bitwise equal (Llama-3.2-3B PPL 17.3663 / 17.3654 at eps 0.01 / 0.005, unchanged); APA bench prep + attn -0.35 to -1.20 %; version macros now 0.8.2 (were 0.6.1).
- Release bar 2 (`bench-competitive`): Qwen3.8-27B Q4_K_M is a hero (6 of 8 contested), the non-hero Qwen3-30B-A3B row is gone; the sweep refuses on host 1-min load > nproc/4 instead of any running container.

### Fixed
- Web UI: a heading directly above a markdown table became the table's first header cell and shifted every column; `---` / `***` / `___` rendered as text, now a rule. 3 new `markup_test.py` cases, all 3 fail on the old renderer.
- `/metrics` `imp_gpu_energy_joules_total` counts from server start (driver counter minus its start value); it read the counter since driver load, 18.11 kWh on a 103 h WSL uptime, labelled "GPU energy total" in the Web UI.
- The warmup KV re-plan (measured library reserve) never raised the ceiling of a pool with sparse-decode key min/max: Qwen3.8-27B NVFP4, 32 streams, ceiling 8396 -> 19063 blocks.
- Control vectors on Gemma-3 edited only the FP16 copy of the residual; the FP32 accumulator the next layer adds to dropped the edit. Same path for SAE clamps: feature 451 at 20000 left the gemma-3-12b answer intact before, breaks it after.
- Streaming `logprobs` (chat, `/v1/completions`) read `Request::output_logprobs` on the handler thread while the worker appended to it; a reallocation left the reader on freed memory. The worker now hands each token's copy over with the token. Qwen3-4B Q8_0: stream == non-stream, 97 and 120 tokens.
- A greedy first token ignored `logit_bias`: the prefill event-sync sampler applied banned tokens only. Qwen3-4B Q8_0, `{"785": -100}` on "The": v0.53.0 answers "The capital of France is Paris...", now "Paris is the capital of France...".
- `kv_cache.swa_sizing`: each prefill chunk frees its dead window blocks at enqueue, so the SWA group charges the chunk once per pool, not per sequence. Gemma-3-12B Q4_K_M, 17 slots: 16830 -> 7235 MiB, global KV 1742 -> 3038 blocks, chunk 4096 now starts; 34 concurrent long prompts 34/34.
- `kv_cache.swa_sizing`: the SWA group is sized for the prefill chunk the scheduler runs, so `--set runtime.prefill_chunk_size` counts like the CLI flag (Gemma-3-12B at 1024: 16830 -> 11390 MiB); a group that cannot fit is refused with an ERROR naming the knobs.
- imp-cli and imp-server number flags parse strictly (44 `atoi`/`atof` sites): `--prefill-chunk-size abc`, `--port 80x`, `--temperature nan` exit 1 naming the flag instead of running with 0, 80 or NaN.
- imp-server detects a think model with the engine's predicate (added/control `<think>`), not the top 1 % vocab band: MiniCPM5-2B reasoning leaves `content` (3/3 -> 0/3 replies, stream 2/2 -> 0/2) and `enable_thinking: false` now reaches Nemotron-3-Nano (reasoning 3/3 -> 0/3).
- tokenizer.json: a leading Split `\p{N}{1,3}` with a `\p{N}+` regex (MiniCPM5) and BPE `ignore_merges` (LFM2, LFM2.5) tokenize as HF. `ppl_corpus_45k` ids now identical: MiniCPM5-2B 13909 -> 13180 tokens, PPL 12.9456 -> 10.4937 (HF 10.4138); LFM2.5-24B-A2B 13378 -> 13346.
- A malformed layer or expert index in a tensor name ("blk.3x", "layers.x", past INT_MAX) is skipped with a WARN naming the tensor instead of mapping to another layer: GGUF, mmproj, Qwen3-VL vision and NVFP4 scale keys; a LoRA adapter with one is refused. 7 parse sites.

## [0.53.0] - 2026-10-14

### Added
- `diagnostics.moe_expert_trace` also writes each pick's routing weight; `tools/analysis/expert_prune_sim.py` scores expert-pruned keep sets on it. Flash-Next at 128 of 512 experts keeps 52.9 % of the routing weight on held-out text, so pruning is dropped (#2613).
- JSON Schema `minimum`/`maximum`/`exclusive*` (exact decimal), `prefixItems`, `additionalProperties` schemas, `min`/`maxProperties`, type arrays, `nullable` and `allOf` over objects or one `$ref` are enforced; keywords answered with 400: 21 -> 13. 8 Pydantic schemas x 2 temperatures on Qwen3-4B Q8_0: 0/16 -> 16/16 answers validate.
- Gemma-3/4 vision (mmproj tower) takes several images per request, one block each in content order (was HTTP 400 past the first): Gemma-3-4B and Gemma-4-26B-A4B name 1, 2 and 3 pictures in order, 4/4 checks each; one picture renders and answers as before.
- Sampled requests (`temperature > 0`) speculate on dense models (`speculative.sampled`): each verify row draws with the eager per-token seed, a draft token stays while the draw equals it. Qwen3-14B-NVFP4 at temperature 0.7, code edit: 167.6 -> 190.9 tok/s, prose flat. MoE and GDN hybrids stay greedy-only.

### Changed
- Per-forward workspaces are sized for the resolved prefill chunk (default 2048 rows, floor 2048) instead of 4096; unchunked runs keep 4096. Gemma-4-26B GGUF 23628 -> 23192 MiB, gpt-oss KV ceiling 27555 -> 27932 blocks; greedy output identical on 5 models with 2.9k-token prompts.
- GDN in/gate/out with FP8 decode rows prefill from those rows on every hybrid, not only with host-resident experts (`gemm.mxfp8_gdn_proj_prefill=auto`): the F16 sources and the NVFP4 copy are freed. Qwen3.6-35B-A3B-NVFP4: 27962 -> 25849 MiB used, PPL 6.7998 -> 6.7308, pp2048 37562 -> 35896 tok/s.
- Workspaces only for paths that run: no cuBLAS S-matrix when FA2 serves hd64 + sinks (gpt-oss 378 MiB), no MoE dequant buffer when IMMA or CUTLASS serves every expert (Qwen3-30B-A3B 384, Gemma-4 484, gpt-oss 506 MiB), MMVQ scratch one row (Qwen3-14B 153 MiB). Greedy output identical; gpt-oss KV ceiling 26390 -> 27504 blocks.
- Dense (non-MoE) Q4_K weights keep no FP16 copy: prefill IMMA and decode dp4a read the GGUF blocks (`gemm.q4k_in_place`). gemma-3-12b Q4_K_M: 28445 -> 12626 MiB after load, KV start 125 -> 825 blocks, pp512 and tg unchanged, PPL 9.9778 -> 9.9900 (FP8 KV both arms).
- Modelopt FP8 checkpoints prefill FP8 x FP8 (cuBLASLt, the checkpoint's input_scale) instead of an FP16 copy of each weight (`gemm.fp8_native_prefill`). Qwen3-8B-FP8: 22810 -> 9574 MiB after load, pp512 19082 -> 31510, pp2048 20479 -> 30416 tok/s, tg flat, PPL 10.7418 -> 10.7654.
- Qwen3.8-Flash-Next-NVFP4 decode 81.0 -> 87.2 tok/s (tg512, 3 prompts, 6 of 6 pairs): the declined MTP head is not uploaded (353 -> 386 expert slots/layer), the shared expert runs beside the miss gather (`moe.shared_expert_overlap`), faster expert-cache resolve. Output bits unchanged.
- Host-resident NVFP4 experts: the auto expert-cache budget takes the KV room a shorter `runtime.max_seq_len` leaves unused. Flash-Next at 32768 tokens: 386 -> 441 slots/layer, tg512 88.3 -> 92.6 tok/s (5 of 6 pairs); default context unchanged.
- cpp-httplib v0.59.0 -> v0.60.1: a `Range` suffix longer than the body answers 206 with the whole body instead of 416 (RFC 9110 §14.1.2); SSE client clears `Last-Event-ID` on an empty `id`. imp's image fetch keeps `set_follow_location(false)`, so the redirect fixes do not reach it.
- Qwen3.8-Flash-Next-NVFP4 decodes up to 8 requests per step: `max_batch_size` auto 1 -> 8 with pinned host experts, one expert-cache resolve and GEMV set for all rows, the miss gather beside the hit GEMVs (`moe.expert_gather_overlap`), KV ceiling one context. 8 streams 81.0 -> 162.2 tok/s, single stream 86.5 -> 86.1.
- GDN projections at 5-32 decode rows read the FP8 decode rows (`gemv_fp8_rowscale_f16`) instead of a per-step F16 rebuild; output bits change at batch 5 and up (batch invariance is out of scope, `docs/DETERMINISM.md`).
- Flash-Next GDN in/gate/out keep one VRAM copy: prefill runs the MXFP8 GEMM on the FP8 decode rows (`gemm.mxfp8_gdn_proj_prefill=fp8rows`, auto with host experts), 1556 MiB of NVFP4/MXFP8 copies gone; free VRAM beyond the KV ceiling goes to the expert cache. 386 -> 422 slots/layer, tg512 88.8 -> 91.4 tok/s, pp4096 flat, KV still reaches 131072 tokens.
- GGUF models drop two VRAM forms no path reads: dense weights build no CUTLASS SfAtom (prefill reads the source; Qwen3-14B-Q6_K -787.5 MiB), an LM head served by the NVFP4 decode cache frees its source (Qwen3.8-27B Q4_K_M -994.6 MiB). Greedy output bit-identical on 6 GGUF models (#2711).
- Dense Q8_0 GGUF weights keep one 8-bit copy: the IMMA prefill planes are built at load and the Q8_0 source is freed (`gemm.q8_drop_source`, default on). Qwen3-8B-Q8_0 server: 27320 -> 19484 MiB used, KV ceiling 5466 -> 5688 blocks; greedy output identical on 7 GGUF models (#2712).

### Fixed
- JSON Schema `anyOf`/`oneOf` (every Pydantic `Optional[T]`) was generated as a free string (`"age": "34"`) that failed validation; the alternatives now run side by side until the first chars decide. A schema without a type (`Any`) takes any JSON value; an array without `items` took one char per item (`[12]` illegal).
- With an MTP head armed, a request that never verifies (sampled on a GDN hybrid) no longer binds the head and decodes on the graph loop instead of the eager path: Qwen3.8-27B-NVFP4, `max_batch_size=1`, temperature 0.7: 70.8 -> 93.3 tok/s.
- Weight forms the VRAM ledger missed read as library reserve, which the reserve cache charged again on the next start: Qwen3.5-4B MXFP4 GGUF 6866 -> 213 MiB, second-start KV ceiling 98888 -> 137596 blocks; Qwen3.8-27B-NVFP4 1031 -> 221 MiB (#2713).

## [0.52.1] - 2026-10-12

### Changed
- Host expert tier (host RAM too small to pin all NVFP4 experts): prefill reads land in free tier units instead of throw-away scratch, so the next prompt hits them. Qwen3.8-Flash-Next-NVFP4 pp512 at a 64 GiB host 1972-2016 -> 581-588 ms, 32 GiB 2047 -> 595 ms; tier hit rate 33 -> 84 % (#2700).

## [0.52.0] - 2026-10-12

### Added
- GGUF IQ3_S (ggml type 21): GPU dequant, bit-exact vs gguf-py on the 4 IQ3_S tensors of Unsloth's Qwen3.8-27B UD-Q4_K_M, which now loads. IQ1/IQ2/IQ3_XXS and other types without a path are refused at parse, naming type and tensor (#2694).

### Changed
- GGUF Q8_0 weights without a cache (GDN/attention projections of Q4_K_M mixes) run batched decode rows through a dp4a kernel reading the blocks in place instead of a whole-weight dequant + cuBLAS per step: Qwen3.8-27B Q4_K_M at 32 streams 105.2-105.3 -> 143.3-143.4 tok/s (#2695).
- GGUF Q4_K weights without a cache run batched decode rows through the dense dp4a kernel (16/8/4-row tile by K, beta 0/1) instead of the 128-row IMMA tile: Qwen3.8-27B Q4_K_M at 32 streams 143.9-145.3 -> 154.7-155.9 tok/s (#2696).
- GGUF Q8_0 weights decode in place at M=1 too, and `gemm.fp8_ssm_proj` no longer copies Q8_0 GDN projections to FP8 (5280 MiB on Qwen3.8-27B Q4_K_M): tg128 60.02 -> 76.90-77.00 tok/s, 32 streams 157.2 -> 243.5-244.6 tok/s (#2697).
- Dependencies: open-webui v0.12.0 in `docker-compose.yml`, node image digest in `tools/Dockerfile.claude-code`, five GitHub Actions bumps (#2691, #2692, #2693).

### Fixed
- GGUF MTP (nextn) blocks after the decoder stack ran as an extra decoder layer: Qwen3.8-27B UD-Q4_K_M ppl_corpus_45k PPL 4.9379 -> 4.4504 (ggml-org Q4_K_M 4.4623; llama.cpp 4.3196 / 4.3308) (#2694).

## [0.51.0] - 2026-10-11

### Added
- `attention.ra2_prefill` (opt-in): FP4 prefill tier, INT8 QK^T + two-term NVFP4 PV, hd 64/128/256, GQA, chunk continuation. pp 9142 Qwen3-8B Q8_0 13656 -> 14046 tok/s, Llama-3.2-3B Q8_0 pp 8720 29163 -> 32616 tok/s (median of 3); PPL change within +0.1 % on 3 models (#2628).
- `attention.apa_eps` / `apa_min_kv`: APA prefill, FP4 pass 1 plus exact FP16 pass 2 for hot KV tiles, hd 128. Llama-3.2-3B Q8_0 106451 tokens dense: fa2 11659.35, ra2 7881.77, apa 7164.74, apa+ra2 7048.30 ms. PPL vs FA2: Llama +0.011 (RA2 -0.023), Qwen3-8B -0.001 (RA2 -0.079) (#2635).
- `imp-quantize --calib` supports `deepseek_v2` (MLA + MoE): q_proj + kv_a_proj fold into input_layernorm, new opt-in group K folds kv_b_proj into kv_a_layernorm. DeepSeek-V2-Lite NVFP4 PPL (ppl_corpus_45k): RTN 9.6015, `--calib` 9.5250, `ABCDK` 9.5092, BF16 9.0616 (#2654).
- `imp-cli --bench-prompt-file <path>`: the `--bench` prompt from a text file, cut or repeated to `--bench-pp`, `speculative.ngram` pinned off. Flash-Next-NVFP4 expert cache hit rate 82.7-84.7 % on real text vs 88.6-98.7 % on the synthetic prompt (3 processes) (#2649).
- `imp-cli --bench-teacher-force`, C API `imp_set_forced_decode` / `imp_forced_decode_count`: every tg input comes from `--bench-prompt-file`, so two builds decode the same token sequence; forced requests decode per step (no pipeline, graph loop or speculation) (#2651).

### Changed
- APA prefill on by default (`attention.apa_eps` 0.01, `apa_min_kv` 8192, chunks >= 256 rows; tile cache opt-in, keyed by request). Default sparse prefill: Llama-3.2-3B Q8_0 106451 tokens 6746.01 -> 4824.90 ms, Qwen3-8B Q8_0 33727 tokens 3227.40 -> 2848.55 ms; PPL ppl_corpus_45k Qwen3-8B 10.7522 -> 10.7549 (#2640, #2641).
- APA serves every length unless `ra2_prefill` is on too; chunked prefill reads the paged FP16 cache and keeps per-layer FP4 tiles (`attention.apa_tile_cache`). Llama-3.2-3B Q8_0, 106451 tokens, default sparse prefill: FA2 6661.95 ms, APA 0.005 5300.33 ms; PPL 17.3501 vs 17.3644 (#2636).
- APA 0.2.0 -> 0.6.1 (kekzl/apa 015301f): deterministic K stats, two-term Q, least-squares UE4M3 block scales. PPL ppl_corpus_45k, eps 0.01, 0.4.0 -> 0.6.1: Qwen3-8B 10.8063 -> 10.7953 (FA2 10.7974), Llama-3.2-3B 17.3599 -> 17.3663 (FA2 17.3644) (#2639, #2643, #2646, #2648, #2650).
- APA lives in its own repository, [kekzl/apa](https://github.com/kekzl/apa), MPL-2.0; vendored as `src/compute/apa/` with its licence headers, text in `THIRD_PARTY_LICENSES.md`; image label `MIT AND Apache-2.0 AND MPL-2.0` (#2638).
- `attention.ra2_prefill` workspace is planned in the T2 arena at (max_tokens, max_seq_len); long prompts no longer decline for lack of arena space. Llama-3.2-3B Q8_0 at 32k context: arena +80.4 MiB, 13337-token prompt on ra2_fp4 instead of fa2_fp16qk (#2633).
- Q8_0 dense IMMA prefill: 128-K step with ldmatrix, q/k/v share one activation quantize, 16-B quantize loads; bit-identical. pp4096 IMMA vs FP16 route (3 rounds): Qwen3-8B 17014..17354 vs 16138..16332, Qwen3-4B 29357..29494 vs 27986..28253 tok/s (#2668).
- Q8_0 IMMA prefill: residual-add GEMMs (o_proj, down) get the BM=32 wave tail and read the residual tile up front; bit-identical. Qwen3-8B o_proj M=2048 292.9..293.6 -> 248.8..249.1 us, pp2048 18190..18218 -> 18717..18742 tok/s (#2675).
- FA2 prefill at head_dim 64 (gpt-oss) runs two CTAs per SM under `attention.fa2_dense_2cta` (163 -> 128 regs, output byte-identical). gpt-oss-20b pp4096: kernel 283.2 -> 246.4 us/call (nsys), e2e 48945 -> 50138 tok/s (median of 5 pairs, 5/5) (#2656).
- FP8 LM head: 64 vocab rows per block instead of 32, halving activation re-reads from L2; bit-identical. Qwen3-14B head at 29 rows 637.5 -> 578.0 us; 32-stream aggregate 3/3 pairs +18.8..+31.1 tok/s (#2682).
- Mamba2 prefill scan runs in the chunked SSD form on fp16 tensor cores (`gdn.ssd_scan`, chunks >= 128 tokens): scan 478 -> 177 us per 2048 rows; Nemotron-3-Nano pp4096 45141 -> 53519 tok/s; deterministic PPL 9.3707 -> 9.3738 (#2627).
- Mamba2 prefill runs conv1d + SiLU + x/B/C split as one launch, bit-identical; drops the SiLU kernel and 4 strided copies per layer: Nemotron-3-Nano pp4096 51585 -> 56223 tok/s, pp512 30357 -> 31342 (3 pairs) (#2630).
- Qwen4Exp (Flash-Next) hyper-connection decode fused (bit-identical): 2177 -> 1694 kernels per decode step, hc kernel time 3819 -> 3031 us per step, tg128 80.02 -> 87.22 tok/s at an equal expert cache hit rate (88.5 / 88.6 %) (#2647).
- Prefill staging of host-resident NVFP4 experts copies keys the device expert cache holds from their VRAM slot instead of over PCIe: Flash-Next-NVFP4 pp512 621.20 -> 496.92 ms (824 -> 1030 tok/s) (#2645).
- Host RAM kept free when pinning host-resident experts is max(6 GiB, 10 % of total RAM; a cgroup limit counts as the total) instead of a flat 6 GiB: Flash-Next-NVFP4 at `--memory=64g` logs 6.40 GiB (#2629).

### Fixed
- Ragged prefill (`runtime.prefill_batch`) wrote the K/V of the 2nd+ sequence from the wrong workspace rows on per-layer KV geometry (Gemma-4): concurrent requests decoded each other's context. Gemma-4-26B `degen_suite` 36/37 -> 37/37 (`ple-isolation`) (#2658).
- The VRAM ledger counts the FP16 weight cache, gpt-oss converted experts and MoE SfAtom slabs once and names NVFP4 micro-scales, per-tensor scales and the re-quantized LM head. Measured library reserve: Qwen3-30B-A3B Q4_K_M 94 MiB (was the 3900 constant), gpt-oss-20b GGUF 556 (9643), NVFP4 218 (1668) (#2662, #2663, #2664, #2666).
- Weight upload freed the raw source of a GPU-dequantized tensor without leaving `WEIGHTS` or the upload budget (Qwen3-30B-A3B Q4_K_M: 166.9 MiB) (#2665).
- `max_seq_len` auto ignored `kv_cache.swa_snapshot_mb`: with prefix caching and a snapshot budget the context was still priced for full KV (Gemma-4-26B-A4B NVFP4: 15254 instead of 91529 tokens) (#2667).
- Gemma-4 GGUF upload split the fused gate_up experts in place and kept the dead half: 26B UD-Q4_K_M weights 20134 -> 16050 MiB, the upload VRAM warning ("another process is holding the card") is gone (#2661).
- Gemma-4 KV planning prices the per-layer pool (3.4375 instead of 7.5 MiB per F16 block) and warmup records the library reserve (922 instead of 3900 MiB). 26B UD-Q4_K_M: a 15000-token prompt was cancelled (616-block pool), now served; pp512 13765 -> 15007 (#2657).
- `cp.async.bulk` into `shared::cluster` (ra2 attention, NVFP4 small-M grouped GEMM) compiled to a driver syscall that kept about 3.5 GB of local memory after the first launch; now `shared::cta`. The T2 arena plan counts the chunk-capture K/V (#2640).
- GGUF MoE layers get an NVFP4 decode cache only when gate, up and down all qualify; a lone Q5_K/Q6_K down was never read. Qwen3.6-35B-A3B UD-Q4_K_M: 5760 MiB freed, `--bench-pp 512` aborted on a 16-block KV pool, now 13618 tok/s (#2637).
- The GGUF NVFP4 MoE decode cache charges the library reserve and the IMMA Q8_0 planes before sizing from free VRAM. Qwen3-30B-A3B Q4_K_M `gemm.nvfp4_decode_all=true`: a 13537-token `--perplexity` run failed on KV capacity, now 10.9769 (#2644).
- GGUF mode-2 NVFP4 caches (dense, CUTLASS SF, MoE) leave the planned KV pool free and stop at the plan's cache grant. Devstral-Small-2-24B Q4_K_M `gemm.nvfp4_decode_all=true`: a 13915-token `--perplexity` failed on KV capacity, now mean NLL 1.8999 (#2652).
- No false PARTIAL decode-cache warning when the device expert cache serves the host-resident layers (#2634).

## [0.50.0] - 2026-10-07

### Security
- cpp-httplib v0.58.0 -> v0.59.0 (#2615): an invalid `Content-Length` (`42, 42`, `+42`) answers 400 and closes the connection instead of parsing the body as the next request; control characters in the request-target answer 400 (RFC 9112 §3.2, §6.3).

### Added
- Host-resident NVFP4 experts that do not fit pinned host RAM run from a host expert tier: pinned LRU of expert units, exclusive with the VRAM expert cache, parallel O_DIRECT pread, CUDA graphs on (`moe.host_expert_pool_mib`, #2621). Flash-Next-NVFP4 at `--memory=40g`: tg512 3.1..3.9 -> 46.9..60.0 tok/s, 4020-token prefill 67.7..69.8 -> 6.8..7.7 s.

### Fixed
- `gemm_init()` re-takes the cuBLASLt workspace and bench scratch after an arena reset or close; a stale workspace aliased the new bench scratch and hung `test-quant` at `CutlassNvfp4StreamKTest.CublasLtMatchesCutlass` (> 45 min, now 258 tests in 80 s) (#2611).

### Changed
- Q4_K MoE IMMA prefill loads A and B fragments with `ldmatrix.x4`, output bit-identical (#2441): Qwen3-30B-A3B-Q4_K_M kernel sum pp512 163.6..169.5 -> 153.8..154.8 ms, pp2048 397.1..410.7 -> 380.4..388.1 ms (3 pairs each).
- Q4_K MoE IMMA prefill steps K by 128 (4 sub-blocks per 3 barriers, was 64), output bit-identical (#2441): Qwen3-30B-A3B-Q4_K_M pp512 kernel sum 185.6..186.4 -> 147.2..150.2 ms, pp512 13112..13173 -> 14553..14947 tok/s (3 pairs).
- F16 split-K decode caps the split count at one wave when the multitok instance fits 1 CTA/SM (HD=512 x 2 heads): Gemma-4 global layers 1 x 8192 ran 8 x 43 CTAs in 3 waves, now 8 x 21 (34.0 us); Gemma-4-26B-A4B-NVFP4 tg at 8k 247.44..248.91 -> 248.52..250.40 tok/s (3 pairs).
- F16 paged decode at head_dim 512 (Gemma-4 global layers) runs the multitok kernel, two Q heads per CTA sharing each KV row, instead of the per-head split-K pipeline (#2467): Gemma-4-26B-A4B-NVFP4 tg after an 8192-token prompt 231.96..232.15 -> 248.89..248.94 tok/s (3 pairs).
- Batched decode below the sparse-attention engage length skips the two block-selection kernels that only copied the block table, output unchanged (#2414): Qwen3-14B-NVFP4, 32 streams, 4133.8..4225.4 -> 4350.0..4374.3 tok/s, layer 159.3 -> 152.9 us.
- NVFP4 paged decode runs split-K on m16n8k16 tensor cores (`attention.paged_nvfp4_mma`, GQA 2..8, HD 128/256): one CTA per KV head runs all its Q heads (#2440). 1 x 77k, KV from DRAM: 16/2 71.4 -> 39.3 us, 24/4 111.9 -> 61.9 us; Qwen3.6-35B-A3B-NVFP4 tg128 at 8k 321.23 -> 327.40 tok/s.
- The split-K paged decode reduce runs one CTA per 128-wide head_dim slice, summation order unchanged: 16/2 HD=256 at 128 splits 8.0 -> 5.0 us.
- Batched decode fuses the residual add, the residual save and the next block's RMSNorm + NVFP4 quantize into one launch, bit-identical (#2414): 17 -> 13 launches per Qwen3-14B-NVFP4 layer; 32 streams 1893.0 -> 1925.9 tok/s (medians of 6 pairs).
- Dense Q8_0 IMMA prefill runs a last wave under half full as BM=32 tiles, bit-identical per row (#2416): q_o M=2048 294.2..298.6 -> 262.0..263.2 us; Qwen3-8B-Q8_0 pp4096 271.15 -> 268.59 ms.

## [0.49.0] - 2026-10-05

### Added
- North-Mini-Code runs with tool calls (`Cohere2MoeForCausalLM`): parallel attention + MoE block, NoPE full layers, `<|START_ACTION|>` calls, reasoning split. NVFP4 PPL 11.8222 vs HF BF16 11.2088; tokenizer 0/1202 ids off HF (13 before the right-aligned digit split).
- GLM-4.7-Flash runs with tool calls (`Glm4MoeLiteForCausalLM`): DeepSeek MLA with q_lora, noaux_tc sigmoid router, the `<arg_key>` tool-call body. NVFP4 PPL 10.4301 vs HF BF16 9.7618; `imp-quantize` folds GLM activation pre-scales (35.35 without).
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- Olmo-3 and Olmo-3.1 run (`Olmo3ForCausalLM`, SafeTensors; GGUF refused): post-norm-only block, QK-norm over all heads, 3:1 sliding/full layers. `ppl_corpus_45k` vs HF BF16: 7B bf16 18.7245 vs 18.7333, 3.1-32B NVFP4 12.6395 vs 12.2363.
- `make verify-fast` gates server throughput: imp-server streams 8 concurrent 128-token chats on the baseline model (`scripts/server_bench.sh`), 8 % under the pin (Qwen3-8B-Q8_0 1049.18 tok/s) fails (roadmap row 44).
- `make verify-fast` gates PPL drift: deterministic PPL of the baseline model on `ppl_corpus_45k.txt` against a pin in `tests/perf_baseline.json` (Qwen3-8B-Q8_0 10.7522), 0.5 % tolerance (roadmap row 45).
- `/metrics` splits the VRAM allocator by tag (`imp_vram_allocator_bytes{tag=...}`) and reports `imp_vram_untracked_bytes`, the own bytes outside it (roadmap row 97).
- `speculative.ngram_corpus` (opt-in): n-gram drafts from text files the prompt does not contain (#2421). Qwen3-14B-NVFP4 with the repo's `src/` as corpus, four code and prose turns: acceptance 6.2 -> 11.0 %, 162.4..162.9 -> 163.1..164.0 tok/s.
- `imp-quantize --gdn-proj-mxfp8` writes kept GDN and Mamba-2 projections as MXFP8, widened to BF16 at load (#2475); Mamba `mixer.in_proj` / `out_proj` follow `--keep-gdn-proj`. Qwen3.8-27B `all`: 26017 -> 20881 MiB on disk; `in` kept, PPL 5.1767 BF16 vs 5.1622 MXFP8.
- Qwen3-Coder-Next (`Qwen3NextForCausalLM`) loads as `qwen3next` (#2410): fused `in_proj_qkvz` / `in_proj_ba` are split at load. RedHatAI NVFP4 with 48 host-resident MoE layers: PPL 6.0697 on `ppl_corpus.txt`, tg128 66.47 tok/s. qwen3next GGUFs are refused.
- `imp-quantize --calib-groups` X/Y (#2476): MoE expert gate/up into an expert-only norm, per-expert down into up rows; `--calibrate` records per-expert statistics. Opt-in, no measured gain: Gemma-4-26B RTN rounding alone spreads PPL 16.7551..19.0110; gemma4 `--calib` needs a selector.

### Changed
- NVFP4 grouped paged decode issues each 4-token step's V loads together with its K loads (#2440): 24/4 HD=256 at 77k 145.6..156.9 -> 104.0..105.0 us per launch; Qwen3.8-27B-NVFP4 tg128 at 32k context 87.6 -> 88.5 tok/s.
- GGUF decode launches fewer kernels: mixed-qtype QKV (Q4_K_M's Q6_K `attn_v`) shares one RMSNorm+Q8_1 pass, and the split-K attention reduce writes the dp4a `wo` input as Q8_1 (#2439). Qwen3-30B-A3B Q4_K_M tg128 346.7 -> 354.7 tok/s, 922 -> 802 launches per step.
- `gemv_fp8_e4m3`, `topk_gating` and `rmsnorm_quantize_q8_1` launch with PDL (roadmap row 76): tg128 Qwen3-8B-FP8 169.3 -> 170.1, Qwen3-30B-A3B-Q4_K_M 346.0 -> 347.0, Qwen3-30B-A3B-NVFP4 374.0 -> 374.7 tok/s (means of 3 runs); deterministic greedy output identical.
- The split-K decode attention reduce kernel launches with PDL (#2471): Qwen3-30B-A3B-NVFP4 (FP8 KV) tg128 after an 8192-token prompt 289.7..290.8 -> 293.8..294.5 tok/s. A reduce in the last split CTA measured 274.4 tok/s and was dropped.
- Dense NVFP4 prefill (M > 32) fuses SwiGLU with the down-projection input quantize (#2470): one kernel instead of two, bytes identical. Qwen3-14B-NVFP4 pp4096 156.4..156.6 -> 154.4..154.8 ms.
- `constrained.jump_ahead` (opt-in) emits a schema-forced span in the draft's split and drafts from the request's own earlier split (`constrained.jump_ahead_trust`, roadmap row 46): Qwen3-14B-NVFP4 one-key array schema 155.4 -> 163.1 tok/s, 159.9 with jump-ahead off.
- Host-resident NVFP4 experts and the host token embedding are copied into pageable memory, then `cudaHostRegister`ed instead of `cudaHostAlloc`ed (roadmap row 68): Qwen3.8-Flash-Next ready 80.4 / 86.2 -> 64.0 / 59.0 s, Qwen3-Coder-Next 58.9 -> 25.9..31.5 s, decode unchanged.
- `max_batch_size` auto prices 2048 instead of 4096 tokens per slot (roadmap row 66): FP16-KV models stop queueing clients at 32 streams. Qwen3-8B-NVFP4 24 -> 32 slots, TTFT p99 1268 -> 58 ms, 3937 -> 5086 tok/s; Qwen3-14B-Q6_K 17 -> 32, TTFT p99 4889 -> 284 ms.
- NVFP4-KV decode attention sizes its split-K on the grouped kernel's CTAs at batch 1 and on the sparse budget past the engage length (#2440): Qwen3.6-35B tg128 at 64k 238.4 -> 258.8 tok/s with sparse off, 308.8 -> 317.6 at 8k; Qwen3.8-27B +1.2..1.7 %. 32 streams unchanged.
- `kv_cache.dtype=auto` resolves to NVFP4 on Qwen3.6-35B-A3B (QWEN36_MOE, #2415): KV ceiling 112336 -> 358176 tokens on a 32 GB card for +0.09 % PPL (6.7939 -> 6.7998); NIAH 9/9 to 52k tokens. `kv_cache.dtype=fp16` opts out.
- Untied token embeddings live in mapped pinned host memory (`vram.host_token_embedding`, #2484): Qwen3.8-27B-NVFP4 WEIGHTS -2425 MiB, KV ceiling 13238 -> 21771 blocks; the freed budget lifts tg128 46.72..48.90 -> 54.68..55.51 tok/s on the Modelopt export. Greedy output identical.
- Dense NVFP4 prefill GEMMs at M >= 2048 run on cuBLASLt block-scaled NVFP4 instead of CUTLASS (`gemm.nvfp4_cublaslt_min_m`, #2540): same SfAtom bytes, identical greedy output; GEMM per pass -7.7 % Qwen3-14B-NVFP4, -5.8 % Qwen3.8-27B; pp4096 +4.6..5.2 % / +2.5..3.1 %.
- Allocator headroom 5 -> 4 % of VRAM (#2482), from a measurement: after the KV pool capped, Qwen3.8-27B 32-stream soaks grew device use by at most 608 MiB. The growable pool now reaches its ceiling, 12827 -> 13599 blocks.
- `imp-quantize --calib` default drops attention groups A/C from n_rep 4 (was 5) on dense models (#2474): PPL ABCDEG vs BDEG, Qwen3-4B 14.9701 -> 14.1954, Qwen3-8B 11.7296 -> 11.4263.
- `imp-cli --bench` warms prefill until the graph replays (3 prefills) and prints each timed rep (#2525): Qwen3-30B-A3B-NVFP4 pp512 over 10 fresh processes 25887.89..28483.46 tok/s (10.03 %) -> 31041.61..31624.79 (1.88 %). Eager jitter cause and bound: `docs/internals/BENCHMARKING.md` (#2538).

### Fixed
- Jinja chat templates: dict literals (`{"content": x}`) evaluated to their first key, `{% break %}`/`{% continue %}` failed to parse; checkpoint-own (RAW) templates now get structured `tool_calls` and `tool_call_id` and no injected empty system turn (North-Mini-Code chat prompts 0/3 off HF).
- Every `generation_config.json` EOS id ends a completion as `stop` and its text is dropped; before, only the first did and GLM-4.7-Flash answered `391<|user|>` with finish `length`. A checkpoint template no family recognises renders as its own Jinja instead of raw concatenation.
- Jinja chat templates: `selectattr`/`rejectattr`/`select`/`reject` filter instead of passing the list through. Olmo-3's default system turn was dropped (prompt 19 vs HF 47 tokens).
- Modelopt FP8 checkpoints (`quant_algo` FP8) apply their per-tensor `weight_scale`: Phase 0 ran only for NVFP4 checkpoints, so `nvidia/Qwen3-8B-FP8` served NaN (first token -1, then an illegal access); now PPL 13.0714 on `ppl_4k.txt`. Executor teardown no longer frees the checkpoint's own FP8 tensors (252 double frees).
- MoE models with host-resident NVFP4 experts no longer capture the serial prefill graph (`imp-cli --bench` faulted, exit 139); Qwen3-Coder-Next tg128 66.47 -> 252.11 tok/s with graphs on (#2574). A forward that throws in the decode-loop capture closes it, so BF16-expert MoE servers start (#2572).
- `runtime.deterministic` with the prefix cache: a finished request publishes its prompt blocks only, not the decode-computed reply KV or transcript snapshot. gemma-3-12b Q4_K_M 2 x 3 turns: 6/6 replies equal to the cache off (was 5/6).
- SWA snapshot store under 2 slots warns at start (#2565): gemma-3-12b with `kv_cache.swa_snapshot_mb=512` holds 1 snapshot (350 MiB) and restored 0 of 4 turns for 2 sessions; 2048 MiB (5 slots) restored 4 of 4. Sizing rule in `imp.conf.example`.
- SWA window snapshots and the ragged prefill split keep >= 33 prompt rows after the boundary (#2562), like hybrids since #2560: gemma-3-12b Q4_K_M with `kv_cache.swa_snapshot_mb=512` saves prompt 3545 at 3504 (was 3536, a 9-row M<=32 tail).
- Modelopt mixed NVFP4+FP8 checkpoints no longer die at warmup (#2563): an FP8 weight the FP16 cache budget left out (64 of 161 on Qwen3.8-27B) reached cuBLAS raw (status 15); the uncached GEMM fallback now dequantizes it with its per-tensor scale.
- Hybrid prefix-cache snapshots keep >= 33 prompt rows on both sides of the split (#2560): the 1..16-row tail ran the M<=32 kernels. Qwen3.8-27B-NVFP4 deterministic, 2 x 3 turns: 12/12 replies equal to the cache off (was 7/12); hits 4368..4416 tokens.
- Hybrid prefix cache across sessions sharing a prompt prefix (#2409, #2485): a new session's forward no longer breaks the others' snapshot chains (shadow KV versions), and a branch-point snapshot on the 2048 chunk grid lets later sessions skip the shared prefix. Qwen3.8-27B-NVFP4, 8 sessions: hits 0/30 -> 28/30, turn-2 TTFT 373.5..389.2 -> 44.0..44.8 ms.
- `runtime.deterministic` output no longer depends on the prefill chunk size on hybrid GDN models (#2556): Qwen3.8-27B-NVFP4 chunk 2048/2112/2512/2560, 6/6 replies equal (was 1/6). Costs pp4096 -42 % in that mode (FP32 state, sequential scan).

## [0.48.0] - 2026-10-03

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- FFN prefill graphs (#2435): every prefill the full prefill graph cannot take (ragged waves, continuation chunks, prefix hits) replays its FFN/MoE phase per (layer, padded rows) from a CUDA graph. Qwen3-30B-A3B-NVFP4 eager pp512 25.74-29.66 -> 17.71-18.35 ms; agent-turn TTFT 55.6-56.1 -> 51.0-52.7 ms.
- imp-quantize reads per-tensor-scale FP8 sources (Modelopt scalar `weight_scale`, #2473): widened with the scalar, `weight_scale` and `input_scale` dropped. `--dry-run` on a synthetic Modelopt FP8 Qwen3-0.6B: 196 of 196 E4M3 weights quantized (was 0, all copied through).
- `POST /v1/requests/{id}/end_thinking` (#2420): forces the reasoning closer (`</think>`, Harmony final-channel opener) at the next step, the answer continues on the same KV; id = response id or `X-Request-Id`, all dialects. 200 `ending`/`already_closed`, 404 unknown, `imp_think_end_requests_total`.
- Loader parity tests (#2530): `LoaderRopeParity` (test-core) loads Gemma-4, Llama 3, Granite and Qwen3 stubs via `load_gguf` and `load_safetensors`, compares per-layer RoPE tables and softmax scales. `Gemma4SafeTensorsTest` (test-e2e): ~4k-token needle on NVFP4, red before #2527. GGUF Gemma-4 rope table now freed with the model (LSan).
- Granite 4.2 (#2412): `GraniteForCausalLM` loads as its own arch; `attention_multiplier` (1/128) is the softmax scale, embedding / residual multipliers fold into the embedding scale. granite-4.2-8b `ppl_corpus_45k` 25.36 BF16, 27.17 NVFP4 (was 1380.74 as GENERIC); HF fp32 top-1 32/32.
- imp-quantize export recipe (#2481): `producer.recipe` in hf_quant_config.json (imp_recipe.json for vllm) records imp version + git tree, every flag, calibration file sha256, samples and resolved groups. `make test-quantize-repro`: two Qwen3-0.6B `--calib` exports, 9 of 9 files sha256-equal.
- `make preflight` (`scripts/preflight.sh`, CPU only, `imp:lint`): every `ci_static_gates.sh` gate, clang-tidy on changed TUs, `git clang-format` on changed lines, actionlint on a `.github/` change; one table, exit 1 on any FAIL. 19-22 s with no TU changed.
- Request field `session_id` on all four dialects (#2407): at finish the prompt's full KV blocks stay pinned for the session's next turn, inside the `cache_control` pin budget (least recently pinned released first). `POST /v1/sessions/{id}/close` or `server.session_ttl_s` (600) releases them. Gauges `imp_kv_sessions`, `imp_kv_session_pinned_blocks`.
- `--max-queued-tokens <n>` (#2408, default 0 = off): imp-server answers 429 at once (`rate_limit_error`, `/v1/messages` `overloaded_error`, `Retry-After: 1`) when queued prompt tokens (admitted, not yet past prefill) plus the new prompt exceed `n`. Gauge `imp_queued_prompt_tokens` on `/metrics`.

### Changed
- MoE IMMA prefill quantizes the gate/up input once (#2469): the up GEMM reuses the gate quantize. Qwen3-30B-A3B Q4_K_M pp4096: `quantize_act_fast_kernel` 2304 -> 1536 calls, 179.6..181.6 -> 95.7..95.8 ms (nsys, 3 reps); e2e +0.8..+6.4 %, 3/3 pairs; PPL unchanged (10.9587).
- Executors branch on 19 `ModelProfile` capability traits (#2458), not `is_gemma4` / `is_gpt_oss`: 69 reads in 22 files replaced, the arch -> trait map lives only in `model_profile.cpp`. A new arch sets traits instead of editing executor branches.
- KV admission reserves the expected decode length (#2486, p90 of recent outputs), not `max_tokens`; a dry pool swaps the request's KV to host instead of cancelling. Qwen3.8-27B-NVFP4, 32 streams, default max_tokens: 22 -> 32 started at t0, 1244/1291 -> 1852/2111 streamed chunks/s, TTFT max 138 -> 0.4 s, 0 cancels.
- https `image_url` (#2429) is now a build requirement: `HTTPLIB_REQUIRE_OPENSSL` fails a build without libssl-dev instead of compiling the client out; `SsrfFetch.HttpsClientIsCompiledIn` (test-core) guards it. Shipped servers already fetched https (live probe: 958-byte PNG ok, self-signed host refused).
- imp-server sampling defaults follow the model, as imp-cli (#2462): `generation_config.json`, else the arch preset, for `temperature` / `top_p` / `top_k` a request omits. Was 0.7 / 0.95 / 40 for every model; Qwen3 now 0.6 / 0.95 / 20. `SamplingDefaultsParity` (test-core) compares CLI and server over 18 archs.
- CUDA 13.4.2 (#2413): build, runtime, CI and ncu images on `nvidia/cuda:13.4.2-*-ubuntu26.04` by digest (nvcc V13.4.92, cuBLASLt 13.8.0.4). Grouped NVFP4 cuBLASLt re-probed on sm_120: 0 algos (FP16 grouped 0, FP16 plain 8), recorded in `docs/internals/SM120.md`; CUTLASS stays the NVFP4 MoE path
- KV dtypes are one `KvDtypeInfo` row each (`src/core/kv_dtype.h`, #2460): KVCache, planner, max_seq_len auto and KV write strides read it. rg: NVFP4-or-MXFP4_KV predicate 13 -> 0, INT8-or-INT4 7 -> 0; files with KV size/scale facts 4 -> 1. Bytes unchanged: golden over 18 uniform + 5 per-layer cases, equal on main.
- Config keys (#2511): `ConfigBindings` sets every imp.conf.example key and requires its own field to move, no other (263 of 263, was 145 named in no test). Experimental keys carry `expires: YYYY-MM-DD`; `check_config_keys.py` fails past it (7 keys, 2026-12-31) and now sees `moe.nvfp4_smallM*`.
- Supply chain (#2427, #2428, #2430): release image signed with keyless cosign, SBOM + `mode=max` provenance, verified in the release run (`docs/DEPLOYMENT.md`). Dependabot covers `tools/` Dockerfiles, compose, roofline pip; helper and compose images digest-pinned. CMake 4.3.1 -> 4.3.5.
- Pin gate (#2516): `check_dep_pins.sh` checks every `FROM` in `tools/**/Dockerfile*` and every `image:` in `docker-compose*.yml`; a tag-only external image fails. Local images exempt by explicit list (`imp:latest`, `imp:ciq`, `imp:builder-133`). Image refs checked: 9 -> 17.
- Sparse attention on by default (#2405, #2406): `attention.sparse_topk_tokens` / `sparse_prefill_topk_tokens` = -1 (auto) per-arch budget: decode 4096 on 7 families, prefill on 5 (qwen35 8192, qwen3 + qwen36moe 16384, qwen3moe + llama 24576, #2529), NIAH >= dense, |PPL delta| <= 0.5 %, Qwen3-8B tg32k 156.86 -> 207.85; KV ceiling -5.9..-11.1 %. `0` off.
- Vision prompt layout (#2463): blocks, pad tokens and start/end markers live in one `VisionPromptLayout` per family (`src/vision/vision_family.cpp`); imp-cli and imp-server call `vision_prompt_blocks` / `expand_vision_prompt`. Token-literal lines outside it: 34 -> 0. Golden: 4 model types x 4 cases unchanged.
- Server TUs compile once (#2498): `imp_server_core` (27 TUs, imp-server + test-core) and `imp_server_engine` (2 TUs, + test-e2e) are OBJECT libraries, was 67 server compiles per cold build, now 37. CPU-s: cold 6849.8 -> 6590.5, `executor.h` edit 1300.9 -> 1127.9, `handlers.cpp` touch 36.8 -> 18.6.
- Git hooks: pre-commit and pre-push run `make preflight` (CPU, Docker, ~20 s) and no host `python3`; GPU tests and `verify-fast` / `verify-ab` only with `IMP_HOOK_GPU=1`, else the hook prints the skipped command. No Docker daemon = refused. `make install-hooks` writes to `git rev-parse --git-path hooks`. Push without `--no-verify`.
- `Test lanes` gate: lanes come from CMake `add_test` labels; fails on a test in no ctest entry or a `ctest -L unit` test demoted vs the merge-base. The hand-bumped `PINNED` count (edited by 16 of 35 commits on main since 2026-10-01) is gone; the no-CI count prints with its delta.
- imp-server reads the shared sampling fields through one parser, `parse_sampling_fields` (`sampling_fields.h`, #2461), for chat, completions, messages and responses; the `/v1/messages` and `/v1/responses` pass-through comes from the same table. Parsed values and 4xx unchanged: 353 bodies x 4 dialects, golden.
- `imp-quantize` writes `lm_head` as the per-row FP8 head `auto` runs (`--lm-head fp8`, default for modelopt, #2479); the loader serves it with no load-time conversion. Qwen3-14B head 1483.8 -> 742.5 MiB, PPL 9.7350 both (KV FP16).
- `imp-quantize` declares `kv_cache_quant_algo: FP8` for `qwen3` / `qwen3_moe` (`--kv-hint auto|fp8|none`, #2480), so `kv_cache.dtype=auto` runs FP8 KV there; other families stay `null`. Qwen3-14B PPL 9.7350 -> 9.7642 (+0.30 %).
- CI `Build`: `-j$(nproc)`, the five CUTLASS TUs serialized by `scripts/ci_compile_slot.sh` (cold peak 11.8 of 16 GB); static gates in the background, still blocking; apt debs cached; `ctest -j4`; no ccache save on 0 misses. Build 477 -> 364 s on 72 misses, push -> Build green 222 -> 130 s median on 0 (#2448)
- One arch table, `src/model/arch_registry.cpp`: GGUF ids, HF class names and HF `model_type` spellings -> `ModelArch` for both loaders, was 3 tables in 2 files (#2457). The 117 strings main accepted keep their arch; GGUF also maps `GptOssForCausalLM`, `Qwen3VL(Moe)ForConditionalGeneration`, `Gemma4UnifiedForConditionalGeneration` (was GENERIC).
- HF `config.json` per-arch parsing is one hook per arch in `src/model/hf_config/`, registered in `arch_registry.cpp` (#2537). `load_config` CCN 189 -> 11, `hf_config_loader.cpp` 1310 -> 596 lines; 94 golden ModelConfig dumps identical to main.
- Tool calls dispatch through one dialect registry, `tools/imp-server/tool_call_dialect.cpp` (#2464): a dialect is one descriptor file plus a registry row, was edits in 4 dispatch files. Behaviour unchanged: golden over 10 families x 28 outputs (6600 lines) identical before and after.
- CPU table test pins the arch-keyed `ModelProfile` fields, attention variant and SWA windows for all 17 `ModelArch` values; a new enumerator fails `ModelProfileTable.EveryArchHasOneRow` until its row is added (#2456).

### Performance
- gpt-oss MoE prefill: gate/up biases and the clamped GLU fused into the NVFP4 act+quantize, the down bias into the scatter, output bytes unchanged (#2466). mxfp4-gptoss-20b pp4096 kernel sum 188.9 -> 162.0 ms (bias kernels 13.7 % -> 0); e2e pp4096 41532 -> 48392 tok/s, pp512 28863 -> 31481 (3 pairs).
- MoE token permute on one CTA per tile, layout bit-identical to the old single-CTA kernel, default path included (#2465). nvfp4-gemma4-26b permute pp4096 209.5 -> 4.7 us/call (12.0 % -> 0.30 % of kernel time); e2e pp4096 36163 -> 40213 tok/s, pp512 23271 -> 25729 (3 pairs). Routers above 1024 experts keep the single-CTA kernel.

### Security
- Vision decode (#2401): stb_image is compiled `STBI_ONLY_PNG`, so the GIF decoder of CVE-2026-5185 (heap overflow in `stbi__gif_load_next`, stb <= 2.30, no upstream fix) is not in the binary. Accepted image formats: JPEG (libjpeg-turbo), PNG; GIF, BMP and every other format answer `400` naming them.
- CORS (#2402): imp-server no longer sends `Access-Control-Allow-Origin: *`. New `--cors-origins <list>`: default no CORS headers (same-origin only), an exact Origin match is echoed with `Vary: Origin`, `*` restores the old behaviour. The built-in web UI is same-origin and unaffected.
- cpp-httplib v0.56.0 -> v0.58.0 (#2403): v0.57.0 rejects control characters in the chunk-size line (request smuggling, yhirose/cpp-httplib#2585) and bounds the trailer declaration set (#2583).

### Fixed
- FFN prefill graphs (#2549): an FFN phase that refuses capture (host-args MoE prefill, e.g. `moe.nvfp4_smallM`) now runs eager and disables the cache instead of failing the prefill. `MoeAllocFailureTest.SmallMPrefillSurvivesFailedAsyncAlloc` red on main 5806ee32, green here.
- MoE prefill kernel selection had silent defaults (#2459): the fused dp4a selector launched nothing for an unknown qtype, the IMMA `qkind` chain fell through to Q8_0. Both now throw, as decode since #2445; `MoePrefillSelect` (test-core) covers 10 refused qtypes.
- Devstral-Small-2 / Ministral 3 (#2411): tekken pre-tokenizer, YaRN mscale ratio (1.0 not 1.387), `llama_4_scaling_beta` query temperature past 8192, GGUF `mistral3` arch. Q4_K_M dense PPL vs llama.cpp at 4k / 16k / 32k: 11.5692 / 7.0820 / 5.4277 vs 11.5807 / 7.0861 / 5.4338 (was 1653.98 / 1630.62 / 1349.17).
- Sparse prefill default gate is two-sided (#2529): |PPL delta| <= 0.5 % vs dense at 16k and 32k windows. At 8192, 32k: Llama-3.2-3B -3.27 %, Qwen3-Coder-30B -1.80 %, Nemotron-3-Nano -2.42 %, Qwen3-8B +0.70 %. Now qwen3 16384, qwen3moe + llama 24576, nemotron_h_moe off.
- Llama 3 GGUF (#2520): `rope_freqs.weight` (llama3 RoPE scaling) now feeds the RoPE tables; `llama-bpe` pre-tokenizes with the cl100k scanner and adds BOS, as llama.cpp. Llama-3.2-3B Q8_0: NIAH 16k/32k 0/10 -> 10/10, ppl_corpus_45k 256.12 -> 18.34; dense PPL at 16k/32k within 0.2% of HF FP32.
- Gemma-4 SafeTensors checkpoints rotate only the first 64 of 256 RoPE pairs on hd=512 global layers (`partial_rotary_factor` 0.25, proportional RoPE), as the GGUF path did. Gemma-4-26B-A4B-it-NVFP4 NIAH 0/5 -> 5/5 at 16k and 0/5 -> 5/5 at 32k (#2519).
- Quantized-KV scale plane (#2483) commits with the KV blocks, not at the ceiling. Qwen3.8-27B-NVFP4 first start: 643.8 -> 130.0 MiB; R5 stress (128006-token prefill + 32 x 30k) max KV blocks 11408 -> 12185, peak VRAM 28163 -> 27813 MiB, 34/34 ok, 0 OOM.
- `server.prefix_pin_budget_pct = 0` turned `session_id` pins off but left `cache_control` / `cache_prompt` pins unbounded, since the KV cache manager read a 0 budget as unlimited (#2503). 0 now means no pins of either kind; StreamingLLM sink blocks still pin.
- `make preflight` runs `imp:lint` as the host user: no root-owned `build-preflight/` or `__pycache__/`, `git worktree remove` works (#2501). The pre-commit hook checks the staged tree, unstaged edits no longer refuse a clean commit. Mock server stores a response before replying (#2500 LRU flake).
- A start without a cached library-reserve measurement (`docker run --rm`, no volume) re-sizes the KV pool at warmup to the reserve it just measured (#2436): plan, commit and growable ceiling equal a cached start. Qwen3.8-27B-NVFP4 first start: 1475 -> 2150 blocks committed, ceiling 13599 -> 20603.
- Hybrid speculative verify allocated its recurrent-state scratch (2 x one slot, 159 MiB on Qwen3.8-27B) with `cudaMalloc` on the first verify step while serving (#2452). It is now taken at init (spec prewarm, or MTP enable) and charged in the KV memory plan as `speculative staging`; alloc-interpose phase A pins 0 serving allocations.
- MoE decode with host-resident experts and no dp4a scratch (failed T2 take of q8_1/d8) passed the host expert tensors to the FP16 decode kernels (#2447). The FP16 arm now reads the staged slot pool with slot indices and slot stride, like dp4a.
- `gemm_grouped_nvfp4_smallM` allocated its pointer, M and descriptor tables with `cudaMallocAsync` on every call (#2451). The tables now go into a caller buffer, `MoEWorkspace::smallM_tables` from the T2 arena (`smallM_table_bytes(ne)`, charged in `moe_arrays`); alloc-interpose phase C pins 0 allocations on an NVFP4 MoE smallM prefill.
- MoE decode ran the Q8_0 kernel on Q5_1 gate/up experts (NaN/Inf) and logged "no kernel for qtype" then continued on the FP16 fallback (#2444). Q5_1 gets decode and fused gate+up arms; selectors have no default arm and throw; admission checks gate, up and down; mixed gate/up qtypes run two decodes.
- A failed device allocation no longer runs a kernel on a null buffer or returns a silently wrong token (#2446): smallM
  MoE scratch comes from the T2 arena, 50 log-only `cudaMalloc*` sites throw, return an error or skip their cache, a failed
  last-tier MoE grouped GEMM throws. Before: Qwen3-30B-A3B smallM prefill on an exhausted async pool faulted.
- `tools/Dockerfile.ncu` uses the build image's base, `nvidia/cuda:13.4.1-devel-ubuntu26.04` by digest (was 13.3.1 by tag), so profiling recompiles match the build (#2404).
- One GPU lock per host: `scripts/gpu_lock.sh` and the gpu-stats skill's `gpu-lock.sh` share `/tmp/gpu-lock`, its `flock` mutex and one key=value record (pid liveness, else `started_epoch + expected_minutes`), so a holder taken through either refuses the other. A live pid in the old `/tmp/imp-gpu.lock` still refuses both; that file is only read.
- cuBLASLt algo probe no longer times candidates inside a graph capture (#2396): a cold shape there takes a host-checked heuristic pick, and each batch size runs one eager step before its capture. Qwen3.8-27B bs=48: 47/48 -> 48/48 decode graphs, captured M=47/48 GEMMs use the benchmarked algo; 48-stream median 1528.7 / 1587.4 -> 1970.9 / 1967.2 tok/s.
- An explicit `runtime.max_batch_size` the weight-upload reserve cannot hold is clamped after Pass 1, with a WARN
  naming configured and fitting batch and the per-slot state cost, instead of aborting the load: Qwen3.8-27B-NVFP4
  at 64 slots failed `w_gate` of layer 59, now `clamped 64 -> 53` at upload, plan 53 -> 48, serves (#2393)
- Gemma-3 SafeTensors reads `rope_local_base_freq`, `sliding_window_pattern`, `layer_types` and
  `rope_parameters.{full,sliding}_attention` (#2531): local layers ran theta 1e6 instead of 1e4 with no
  local/global split. Loader parity test matches GGUF on 3 Gemma-3 configs.

## [0.47.0] - 2026-10-01

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- InternVL3.5 vision (#2389, with #2375 #2382 #2384 #2387): InternVL3_5-2B-HF answers about images in `imp-cli --image` and the server; one 448 tile, 256 tokens per image. Real tower vs HF FP32: 6.35e-3 relL2 on test_cat; bus, cat, pizza named; `vision_sight_check` 8/8.
- Sparse prefill attention (`attention.sparse_prefill_topk_tokens`, default off): a continuation chunk attends to its own rows plus the top past pages, one selection per chunk, no dense pass. Qwen3.8-27B pp77824 at 8192: 6835.55 -> 10529.05 tok/s (1.54x, 3/3), NIAH 10/10, PPL +0.26 %. Record: `docs/archive/plans/2026-08-28-sparse-decode-attention.md`.
- Sparse decode attention on MLA models (#2372): only `attention.mla_absorb` stays refused. DeepSeek-V2-Lite NVFP4, after #2385, dense vs sparse budget 4096 at 32k: 111.22/112.38/111.35 vs 259.95/235.40/244.98 tok/s (2.21x), 16k 1.38x (#2386); NIAH 10/10 dense and sparse (V2-Lite-Chat). Harnesses `tools/analysis/sparse_mla_ab.sh`, `prefill_attn_share.sh`.
- Qwen3-VL video input (#2370): `{"type":"video","video":[frame URLs],"fps"|"timestamps"}` on `/v1/chat/completions`, `imp-cli --video-frames`; 2..768 client-sampled frames, no mp4 decoding. 8 red-panda frames: encoder relL2 5.48e-3 vs HF FP32, CLI and server name the red panda.
- Qwen3-VL video, CPU half (#2363): `qwen_patchify_video` (real frame pairs on the temporal axis), `expand_video_placeholders` (`<x.x seconds>` per pair), `qwen_build_mrope_positions_mm`. vs transformers 5.17.0: pixels 0 elements over 1 FP16 ulp, 113 prompt ids and 3x113 M-RoPE positions 0 diffs. Wired into server and CLI by #2370.

### Changed
- `imp-quantize --calib` without `--calib-groups` drops attention groups A/C on dense models at n_rep >= 5 (was all groups plus a warning); GDN hybrids keep all (Qwen3.8-27B ABCD 4.5986 vs BDEG 4.6136). Qwen3-14B PPL: BD 9.9068, ABCD 12.2634, RTN 9.9849; `--calib-weight sq` stays opt-in (BD 10.0563). Roadmap rows 6, 8, 11 closed (#2359, #2392).

### Fixed
- JPEG decode (#2381): libjpeg-turbo with Pillow's settings replaces stb for every vision family; RGB vs Pillow max diff 3/255 -> 0/255 on test_cat, test_bus and 6 fixtures (progressive, 4:2:0, 4:2:2, 4:4:4, gray, CMYK). PNG stays on stb.
- MLA decode (#2374): `head_dim` 192 fell to the generic paged kernel (16 CTAs, 28 GB/s, 98.9 % of decode); it now runs symmetric HD 192 split-K plus compaction. DeepSeek-V2-Lite NVFP4 dense decode 3.21 -> 111.6 tok/s at 32k, 6.50 -> 179.8 at 16k; decode-path PPL 10.6025 unchanged.
- KV plan (#2365): executor workspaces already allocated before the plan reads free VRAM were charged again (Qwen3.8-27B: 887 MiB charged, 749 resident); plan KV 3192 -> 5370 blocks. A growable ceiling that serves `max_seq_len` prints a note, not "WARN: serves 0 of 28 slots" (123135-token request grew the pool to 9021 blocks).
- DeepSeek-V2 EOS (#2377): the tokenizer kept its placeholder EOS id 2 (`#` in that vocab) ahead of `generation_config`'s 100001, so a reply stopped at the first `#` and the real EOS text `<｜end▁of▁sentence｜>` reached the client (30 of 30 NIAH answers). The first named EOS now replaces the placeholder.
- Sparse decode key min/max pool (#2360): priced per block in the KV plan (was unpriced, NVFP4 not even logged) and grows with a growable KV pool; under the default growable pool it was never built (WARN, no-op). Qwen3.8-27B NVFP4 KV, 88241-token request: pool 775 -> 6291 blocks, sparse ACTIVE.
- Decode: rows the pipeline drain retired after scheduling are skipped, not cancelled as "KV pool exhausted at decode" (#2361, #2371). `max_batch_size=8`, 32 long prompts: 5 finished requests were cancelled.
- KV residency probe times one captured graph launch instead of n single copy submissions (#2366, #2369). Qwen3.8-27B boot: 63 GB/s and a false spill WARN on a resident pool; graph-pattern copies 1218-1270 GB/s.
- VRAM ledger: a freed weight allocation leaves `WEIGHTS` (#2354); freed sources (27B F16 LM head 2425 MiB, Flash-Next GDN packs 6857 MiB) kept the whole-init residual at -495 / -3349 MiB. Now +1930 / +1823 MiB at warmup, so the library reserve is measured again.
- Startup diagnostics state what runs (#2347): a rejected memory plan names the live pool (was "APPLIED", "Set runtime.max_seq_len=0"); no false out_norm WARN on Qwen4Exp; a negative ledger residual (27B -495 MiB) is no library-reserve measurement (was "measured 0 MiB", recorded for the next start).
- cuBLASLt: a GEMM algo pinned at one M is checked with `cublasLtMatmulAlgoCheck` before it runs at another M of its bucket; a failing M gets its own pin (#2346). Pin failures per run: Flash-Next startup + 3 prompts 446 -> 0, Qwen3.8-27B 28-request chat 288 -> 0; deterministic greedy output identical.
- `chat_probe.py` repeat check reads 128 instead of 64 reasoning tokens (#2350): at 64 one Qwen3-8B-NVFP4 text came in 98 of 120 draws, so a correct sampler failed ~36 % of runs; at 128 the bound is 2.3e-5. Main 30/30 pass, fixed-seed control 3/3 FAIL.

## [0.46.0] - 2026-10-01

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- `--gpu-layers N < n_layers`, dense GGUF: planned host layers keep their matmuls in pinned host RAM and stream per forward via `LayerOffloadManager` (slot reuse waits for the previous layer). Host layers skip pre_dequant caches. MoE, SSM/GDN, NVFP4-prequant refuse. A/B: `gemm.dense_weight_cache=false` (#2298).
- Qwen3.8-Flash-Next MTP drafting (`speculative.mtp_k=1`, auto declines it: k=1 18.6 % slower than k=0, #2272): hc-stream draft layer, FP8 block-scale experts (2400 MiB head), captured verify over host-resident experts (56.7 -> 27-36 ms/verify). Draft logits vs the vLLM math: max |dlogit| 0.0135 (band 0.11). Spec: `docs/plans/2026-09-28-qwen4exp-mtp.md`.
- AWQ SafeTensors checkpoints (`quant_method: awq`, `bits: 4`, `zero_point: true`, `version: gemm`) load: q/k/v/o/gate/up/down dequantize to FP16 at upload in AutoAWQ packing order (`src/quant/dequant_awq.cu`); VRAM holds FP16 weights. GEMV, Marlin, other bit widths and `zero_point: false` stay refused at load (#2205, #2196).
- C API `imp_prefill_token(ctx, &tok)`: the token `imp_prefill`/`imp_prefill_with_params` sampled; `imp_decode_step` returns the next one. GreedyLockTest locks now start with it: Qwen3-8B-Q8_0 `Q: What is 17 + 25?` matches llama.cpp in all 31 tokens (#2251).
- `kv_cache.host_spill_mb` (default 0): prefix blocks the KV pool reclaims go to pinned host RAM and come back by H2D on a later hit. Qwen3-8B-Q8_0, 4482-token re-hit after eviction: TTFT 0.504 -> 0.274 s (device hit 0.220 s), output identical (#2203).
- `/v1/completions` prompt logprobs (#2207): vLLM `prompt_logprobs: N` (0..20) and OpenAI `echo` + `logprobs`, gathered on device per prefill row; only rows x (2 + 2N) values reach the host (168 KiB scratch per 1k rows at N = 20). `stream: true` with either is a 400. Such requests skip prefix reuse and ragged prefill.
- `--model hf://<org>/<repo>[:<file>.gguf]` (imp-server, imp-cli) downloads inside the container via libcurl into the HF cache (`HF_HOME=/models/huggingface` in the image): Range resume, LFS sha256 check, `HF_TOKEN`; a second start makes 0 requests (#2200).
- `gemm.nvfp4_lm_head=fp8`: per-row FP8 E4M3 LM head (#2156, #2166), GDN hybrids included; one tensor-core kernel (32 rows per weight pass, row-count-invariant bits) serves decode, batch and `--perplexity`; the source head is freed after load. Qwen3-8B tg128 286.8 vs 300.9 tok/s (auto), c=32 6519 vs 6851 tok/s. Default stays `auto`.
- README "Quickstart: Qwen3.8-Flash-Next": weights from `nvidia/Qwen3.8-Flash-Next-NVFP4` (123.6 GiB) via `scripts/stage-model.sh`, `docker run`, ready line, `/health` check; measurements of the main 78264274 run in `docs/QUICKSTART.md` (97.7 s to ready, 64.2 tok/s median decode over a 27-turn chat). README line budget 150 -> 159.

### Changed
- Host-resident NVFP4 experts are pinned on 8 worker threads (`cudaHostAlloc` + mmap page-in per projection) instead of serially. Qwen3.8-Flash-Next load, pinning step (built images, 4 loads each, median): 90.35 -> 67.15 s (range 71.9-94.5 -> 64.9-68.7 s), deterministic output identical (#2336).
- `prompt_logprobs` LM head (#2257): one dequantized-head GEMM per chunk of min(rows, 1024, free VRAM / 2 / 4V) rows instead of 8-row dp4a batches, and one fused pass per row for logsumexp, rank and top-N (was 2 + N). Gate `scripts/accept_2257.sh`: 2048-token prefill with `prompt_logprobs=0` <= 1.30x off.
- `check_doc_citations.py`: a moved anchor is a `DRIFT` warning (exit 0), `--fix` rewrites the line numbers; only a gone or ambiguous anchor fails (25-line window). Line drift broke main 3x on 2026-09-29 (#2231).
- `gemm.nvfp4_lm_head=auto` now serves the LM head as per-row FP8 E4M3 where the head allows it (NVFP4 rule as fallback); `on` keeps NVFP4. PPL 45k: Qwen3-8B 11.1108 -> 10.7623, Qwen3-30B-A3B 11.8443 -> 11.3476, Flash-Next 4.6493 -> 4.4873; tg128 -4.7 % / -3.0 % (#2166, #2156).
- Qwen3.8-Flash-Next decodes with max_batch_size > 1: PLE conv rows are a 180 KiB tail of each SSM slot and the n-gram context comes from each request's tokens, so batched rows no longer share one context. The clamp to 1 stays only with attention.qsa=true.
- Host-resident MoE experts: auto max_batch_size resolves to 1 (expert cache budget; Flash-Next c=8 at batch 32: 5.6 vs 7.2 out tok/s at batch 1). An explicit runtime.max_batch_size / --max-batch is kept and warned with the cache GiB and slots/layer it leaves.
- Hooks and make GPU targets: a linked worktree builds `imp:test-<dir>-<hash8>` (main checkout keeps `imp:test`), runners refuse an image whose `imp.tree` is not this tree, and `scripts/gpu_lock.sh` lets one session hold the card; other worktrees' hooks and targets refuse instead of starting.
- F16 GDN hybrids free the F16 GDN input packs after load: only M=1 decode read them, through their FP8 sidecar. Qwen3.8-Flash-Next hands the 1760 MiB the pool returns to the expert cache: 221 -> 263 slots/layer, hit rate 76.7 -> 79.9 %, tg512 prose 61.35 -> 65.02 tok/s (medians, 3 pairs).
- GDN input packs come from a release-on-free mempool, so freeing them returns all 2896.9 MiB instead of 1760.0 on Qwen3.8-Flash-Next: expert cache 263 -> 290 slots/layer, hit rate 78.9 -> 80.7 %, tg512 prose 63.66 -> 66.22 tok/s (medians, 3 pairs).
- Qwen3.8-Flash-Next (host-resident experts): the F16 GDN in/gate/out are freed after load; M>32 prefill runs their NVFP4 (in) / MXFP8 (gate, out, now "auto") copies, smaller M rebuild from those. Expert cache 290 -> 355 slots/layer, tg512 prose 66.81 -> 70.24 tok/s, 45k PPL windows +0.31 % / -0.21 %.

### Fixed
- Transcript restore IMA (#2275): the lazy `copy_blocks_device` offset table was a legacy-stream `cudaMemcpy`, unordered before its kernel on the non-blocking stream; now on that stream. 150 ms upload delay: main 3/3 IMA, fix 0/3. Gate `tools/check_sync_device_writes.py`: 9 writes moved onto their stream, 4 drained.
- Hybrid prefix-cache resend: a recurrent snapshot is restored only with the KV blocks of the forward that saved it (`adopt_chain`, bind serials). Before, a resend restored the snapshot over the previous turn's 4 of 18 blocks. degen_suite resend check hard again (#2174, #2331).
- PDL: `gdn_scan_fused` and `ssm_conv1d_decode` no longer read recurrent/conv state before `pdl_wait` (L2 prefetch only); contract in `core/pdl_device.cuh` (#2340). Deterministic PPL identical both chunk modes, Qwen3.8-27B/Qwen3.6-35B; tg128 paired +0.23 %/-0.24 %.
- `runtime.deterministic`: a prompt row of an MoE model no longer changes with its prefill chunk (FP32 row-order router GEMM, hd=512 prefill on the forward-scan FMHA). Gemma-4-26B-A4B NVFP4, 374-token prompt, first-token logprob at chunk 0/288/336: -0.7565 in all three (main -0.885/-0.930/-0.711). Default flags unchanged: PPL 45k 969.2153 = main (#2167).
- `runtime.deterministic`: the decode graph re-captures when the request set changes (`src/runtime/decode_graph_ctx.h`). The pow2 context high-water mark outlived requests, so a repeat request replayed the prior capture's split-K count (ctx 129) at every step (Refs #2182).
- `--gpu-layers N < n_layers` fails engine load with the reason instead of a silent `nothing to offload` (#2291): Q8_0 layers were sized 0 B (block quant, now 205030400 B per Qwen3-8B layer) and upload leaves every layer in VRAM (#2298).
- Forced `tool_choice` (named function) on gpt-oss (Harmony) and Gemma-4 is enforced instead of a 400 (#2279): envelope `to=functions.NAME` / `<|tool_call>call:NAME` + JSON args. Every 4xx logs one `HTTP <status> <method> <path>: <reason>` line.
- Forced tool-call envelope: at most 2 whitespace chars before the open literal, then `<` is forced. Phi-4-reasoning-plus emitted tabs until `max_tokens` on degen_suite's forced `tool_choice` (#2273).
- Jinja context defines `tools` as none without tools, like HF `apply_chat_template`: gpt-oss `--chat` parity 3/3 -> 0/3 mismatched (#2269).
- GGUF pre `deepseek-r1-qwen` uses the Qwen2 pre-tokenizer and NFC: DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M parity 842/1196 -> 0/1196 mismatched (#2270).
- Tokenizer parity with HF `tokenizers` (`tools/tokenizer_parity/run.sh`, 1196 strings): Unicode classes in the regex pre-tokenizers, full NFC, Gemma-4 tokenizer.json as gemma4 BPE, added-token lstrip/rstrip. Mismatches: Gemma-4 NVFP4 1196 -> 0, Qwen3 544 -> 0, DeepSeek-V2 400 -> 0, Phi-4 142 -> 0, gpt-oss 123 -> 0.
- Device index products (#2218, #2259): 180 int32 products that can pass 2^31 (token, row, KV-slot, split, weight and unvalidated SSM/GDN extents) multiply in int64; 381 keep int32 behind an explicit cast and a bound from a template constant or an enforced check. NVFP4 HW quant strides are int64. No kernel spills (max +8 regs).
- FP16 FMHA prefill picks Bq only among instanced (Bq, head_dim) tiles. Off sm_120 smem limits, HD512 could select Bq=32 and HD256 Bq=16, both with no kernel, so the launch returned false. sm_120 choices unchanged (#2243).
- GPTQ SafeTensors dequant reads qzeros as AutoGPTQ writes them (`[groups, N/8]`) with the v1 zero offset (`(z + 1) & 0xF`, `gptq_v2`: none); config also from `config.json`; other formats, `bits != 4`, bad shapes refused at load. Qwen2.5-0.5B-Instruct-GPTQ-Int4 per-row cosine vs BF16: 0.8373 -> 0.9901 (#2249).
- Qwen3 dense GGUF: `kv_cache.dtype=auto` resolves to FP16 again; FP8 KV turned greedy output into "The capital of France is not Paris". Decode after 16k context 208.5 -> 182.6 tok/s (Qwen3-8B-Q8_0); `kv_cache.dtype=fp8` restores it (#2208).
- `gemm.nvfp4_lm_head=auto` builds the FP8 head only from a 16-bit head; an 8-bit GGUF head (Q8_0) stays at checkpoint precision. Qwen3-8B-Q8_0 first token: This -0.674 (FP8) -> The -0.646, HF fp32 The -0.644 (#2224).
- GDN hybrids with `gdn.state_bf16 = false` (FP32 state): a recurrent snapshot over a 65+ row scan threw `h_snap needs a single chunk`, and at exactly 64 rows the slab stayed unwritten. Snapshot scans now run the fused kernel over the whole range (#2214).
- `runtime.deterministic`: cuBLAS `cublasGemm*Ex` calls used `CUBLAS_GEMM_AUTOTUNE`, which times algorithms once per process, so Gemma-4 NVFP4 answered in one of two ways per server (2 of 6 vs 4 of 6). Deterministic mode now takes `CUBLAS_GEMM_DEFAULT`: 12 of 12 processes identical.
- Expert cache regrow after GDN pack release: if both the grown and the original re-init failed, the cache stayed half-destroyed and the second failure went unlogged. It is now disabled (0 slots, pool freed) with an ERROR naming both budgets; the NVFP4 placement gate then refuses the load.
- Prefix-cache resends on dense models: a prompt row no longer changes with its chunk (RMSNorm, QK-norm, IMMA split-K picked by row count; 1-row tails ran decode kernels). Qwen3-8B-Q8_0, FP16 KV: first-token logprob delta chunk 336 vs 0: 0.021 -> 0; resend probe 1/2 -> 0/2 FAIL.
- Softmax MoE routing (Qwen3-30B-A3B, Qwen3.8-Flash-Next and every softmax-routed MoE): a warp could read another warp's partial sum as the softmax max, and top-k picked wrong experts (354 of 204800 routings in the new test). PPL is bit-identical across processes now: Qwen3-30B-A3B 13.0332 x3, Flash-Next 4.6353 x2.
- Qwen3.8-Flash-Next: a prefix-cache resume did not restore the PLE conv rows and n-gram context, so a turn resumed from a snapshot continued the previous request's state. The recurrent snapshot carries the conv rows as a sidecar; the same turn 2 sent 3x: 2 distinct answers before, 1 after.
- Qwen3.8-Flash-Next: after a graph-replayed decode, the next prefill reused the previous request's PLE n-gram rows, context and conv state, so greedy output depended on the prior request. Same prompt after 5 others: 5 distinct outputs before, 1 after; degen_suite kv-growth FAIL 1/1 -> 0/3.

### Removed
- `gemm.q8_imma_bm` and the Q8_0 IMMA tall tiles (BM 160 / 192): slower than BM=128 on every benched shape (#2267). Q8_0 IMMA prefill runs BM=128 only, the former default.

## [0.45.0] - 2026-09-27

### Removed
- `gemm.q4k_hmma_enabled` and its Q4_K HMMA kernel (`mmq_q4k_hmma`, opt-in since #458, never measured): gemma-3-12b Q4_K_M pp512 305.74 tok/s against 4539.80 default.
- Dead device code: 7 symbols without a caller (`gdn_rmsnorm_gated_silu_fp32in`, `elementwise_mul`, `residual_kv_write_multi_kernel`, `constrain_mask_kernel`, `rowwise_topm_reserve`, `Model::estimate_expert_bytes`, `KVCacheManager::advance_residual`) and 4 files linked into `libimp` that only their own tests called (`reduce.cu`, `fp8_utils.cu`, `dequant_int8.cu`, `dequant_fp16.cu`): 926 -> 910 kernels. The JSON mask test now drives the production `constrain_mask_allow_kernel`.
- `--device` (parsed, never reached the engine: every run used device 0) and `--mem-report` (gated nothing: the VRAM audit table prints on every run). `ImpConfig.device_id` stays in the C ABI; a non-zero value is now refused at context create.
- 12 orphaned files: the root `./imp` compose wrapper, `bench/docker-compose.bench.yml`, `bench/vllm_bench_pp512.py`, 5 `tools/analysis` sweeps, 3 `tools/mutation` probes, a redundant `.gitkeep`.

### Fixed
- gpt-oss logged `[ERROR] MoE routing model disagrees with the dispatch: dispatch ran device_args, select_moe_prefill_path() says legacy` once per process since #2116 moved its unstaged MoE prefill onto device-args; the host-side routing model (`moe_prefill_decision.h`) and its unit tests still described the old gate. Model and tests now match (gpt-oss-20b MXFP4: 1 -> 0 lines). `MoePrefillTable.GptOss*`.
- The built-in web UI showed markdown links as raw `[text](url)`; http(s) links now render (new tab, `noopener`), any other scheme stays text, and links inside code stay code. `tools/imp-server/webui/dev/markup_test.py` (11 renderer cases in headless Chromium, no GPU).
- The recurrent-slot admission gate counted finished and cancelled requests still in the scheduler's active list (until the next `schedule()`) as waiting for a slot: it committed a deeper slot than the next pop takes, or admitted unchecked once the count passed the free list. Found by reading; not reproduced end to end. `SchedulerTest.ActiveIdsSkipFinishedAndCancelled`.
- A request field of the wrong JSON type answered 400 with the raw parser text "[json.exception.type_error.302] type must be number, but is string", no field named (15 of 26 fuzzed fields across chat, completions, responses, embeddings, tokenize), and `/v1/messages` answered 500 `api_error`. Now 400 naming the field, e.g. `"temperature" must be a number, got string`; also nested (`messages[i]`, `tools[i]`, `stream_options.include_usage`), rerank `top_n`/`return_documents` and `/v1/messages/count_tokens`. `WrongFieldTypeMessage.*`, `TestWrongFieldType` (model-less lane).
- A top-level field sent as `null` (nullable in the OpenAI spec, e.g. `"seed": null`) answered 400 "[json.exception.type_error.302] type must be number, but is null": 18 field/endpoint pairs on chat and completions. Top-level nulls now mean absent on every JSON endpoint. `DropNullFields.*`, `test_null_fields_mean_absent`.
- Replayed `tool_calls` whose `function.arguments` is an object (Ollama-style) instead of a string answered 400 "[json.exception.type_error.302] type must be string, but is object"; the object is now serialized like its string form. `ToolCallReconstruct.ObjectArgumentsAreAcceptedLikeTheirString`.
- An assistant message with `tool_calls` and `content` as text parts (valid OpenAI) answered 400 "[json.exception.type_error.302] type must be string, but is array"; a `role: tool` message with text parts reached the model as the serialized JSON array. Both now use the joined texts. `ToolResponseFormat.TextPartsAreJoinedNotSerialized`.
- `repetition_penalty` 0 or negative, `min_p` outside 0..1, `typical_p` 0, presence/frequency penalty outside -2..2 were accepted; the penalty kernel divides positive logits by `repetition_penalty` (0 gives inf, < 0 turns the penalty into a boost). Now 400 on chat and completions. `OutOfRangeMessage.*`, `TestSamplerRange`: 21 of 21 new API cases fail on the previous binary.
- Graph prewarm captured every other decode batch size (Qwen3.8-27B-NVFP4 16/28, Qwen3-8B-NVFP4 17/32): each size was held for one decode step, and a one-step size did not capture. Budgets now step by 2: 28/28 and 32/32, prewarm 0.9 -> 1.4 s and 0.3 -> 0.5 s.
- The built-in web UI showed markdown tables as raw `| a | b |` lines (its renderer knew code, bold, italic and headings only); GFM tables now render. Qwen3.8 "put the result in a markdown table" in an 8-turn real chat: raw pipes -> table.
- `/v1/completions` sent a text prompt without the BOS its tokenizer asks for (`add_bos_token`; the chat path gets it from the template). Gemma-4 UD-Q4_K_M answered "The capital of France is" with " is is is is ..."; now "The capital of France is **Paris**.". Token-id prompts stay as given; Qwen (no BOS) unchanged.
- Structured output on text-level thinkers (Nemotron-3-Nano: `<think>` is a plain token): thinking stayed on by template default and the JSON constraint engaged mid-reasoning, so no JSON came back in 5/10 `json_object` and 8/10 `json_schema` replies at temperature 0.7. Their template now gets thinking off under a constraint, as special-token thinkers did since #1431: 0/10 and 0/10.
- Streaming with thinking off on a model that reasons anyway (Phi-4-reasoning): the `<think>` it opens with is a provisional stop id and was dropped before the reasoning splitter, so the whole chain of thought streamed as `content` while non-streaming split it. The opener now reaches the splitter.
- Qwen3.6-35B-A3B on a tight card: warmup handed back every recurrent slot, the lazily loaded vision tower (851.8 MiB) then took the pages at the first image, and no request was admitted again, text included (503 reading "prompt needs more KV blocks"). The first serving slot stays committed; the refusal names `recurrent_state_unavailable`. Vision probe 0/8 -> 8/8, text afterwards answers.
- `/v1/embeddings` on an encoder model (nomic-embed-text-v1.5) answered 500 "encoder forward failed" for an input past the encoder window; now 400 `context_length_exceeded` naming the count and the cap (3002 > 2048), 2042 tokens still pass.
- `/v1/models` listed hidden entries of the models directory (`.flash-next-lm-only`) as models; they are skipped. `docs/DEPLOYMENT.md` said a request never swaps the model; it does (`server.model_swap`, default on).
- Qwen3.6-35B-A3B-NVFP4 at defaults did not start on a card with ~2 GB taken by the desktop (v0.44.0 included): graph prewarm needed one recurrent slot per batch size and threw when slot 1 could not commit. Prewarm now uses the slots that commit. The admission gate committed the same slot for every request admitted in one round, so 60 of 68 concurrent requests failed `internal_error`; now 0 of 68.
- GDN hybrids (Qwen3.8/3.6): a fully rejected n-gram verify adopted a recurrent-state snapshot the default scans (fused f32/bf16, chunkwise) never wrote, so the state after it came from uninitialized VRAM. Qwen3.8-27B tool calls were cut mid-call (`finish: stop`, raw XML in `content`) in 5 of 16 fresh processes, 4 of 4 with the slab poisoned; now 0 of 12. `GdnVerifySnapshotTest.*`.
- gpt-oss (Harmony) output path: thinking off prefilled the final channel and the model wrote its reasoning into `content` (3 of 18 replies); now `reasoning_effort: low` with the reasoning dropped (0 of 18). Streaming ignored `stop`, sent no logprobs for the answer, and glued held emoji bytes to channel markers (invalid UTF-8 on the wire, marker text in `content`); non-streaming matched `stop` in the analysis channel. `test_stop_matches_the_answer_on_both_transports`, `test_stream_logprob_tokens_spell_the_content`.
- A non-streaming request whose client hung up kept generating to `max_tokens` (Qwen3.8-27B: 1008 tokens, 13.5 s after a 2 s abort) on chat, Anthropic, Responses and `/v1/completions`; it is now cancelled at the next token wait (0 tokens, 2000.5 ms) and counted in `imp_requests_cancelled_total`. `imp_queue_running` read 1 on an idle server; now 0. `TestClientDisconnect.test_disconnect_non_stream_cancels_generation`.
- `/v1/completions` refused every list `prompt` with a raw `[json.exception.type_error.302]` 400. Token-id lists (lm-eval `local-completions`) and one-element lists now run; the token-id prompt returns the same text as its string at temperature 0. A batch of prompts is a named 400. `ParseCompletionPrompt.*`.
- `chat_template_kwargs.enable_thinking` (vLLM/SGLang form, OpenAI SDK `extra_body`) was ignored: Qwen3.8 reasoned with it `false`, and `tools/analysis/agentic_compare.py --thinking-off` measured thinking on. Read when the top-level field is absent.
- Non-streaming `stop` sequences matched the reasoning too: a stop the model quoted while thinking ended the request with empty `content` and `imp_finish_detail: reasoning_budget_exhausted`. Now the answer only, as streaming did.
- Streaming with thinking off sent an answer that starts with an emoji entirely to `reasoning_content` (39 of 39 tokens, `content` empty): the held first UTF-8 byte read as an empty think opener. Stream and non-stream now return the same text at a fixed seed (4 of 4 cases, was 2).
- `tests/api/test_messages.py`: 4 not-refused cases sent an undecodable `"AA"` image and failed 400 against a server with a vision model; a valid 1x1 PNG now.
- The KV-pressure valve counted each live sequence's whole remaining `max_tokens` as need. After three long requests (pool 7904 blocks, 486 of them cached) a 118676-token prompt with `max_tokens` 12000 lost 114864 tokens; it now looks 512 tokens ahead (`kKvValveHorizonTokens`): same sequence 0 evicted. A fresh server grows to 8293 blocks and never evicted. `GraphEligibility.UnmetBlocksLookOnlyAHorizonAhead`.
- `KV cache: growth capped` logged once per scheduling round while a request waited at admission (16139 lines for 4 long requests); now once per new cap (1 line).
- The KV-pressure valve (StreamingLLM auto-arm) fired at 90 % pool use even when the live sequences' context + remaining `max_tokens` fit, and once anything was evicted it stayed armed for the process lifetime. Qwen3.8-27B-NVFP4 at defaults: a 112k-token needle prompt lost 108400 tokens and answered wrong, then every later 40k prompt lost 36784; now 3 of 3 found, 0 evicted. `ServingSignalsTest.*`, `GraphEligibility.KvPressure*`.
- The tokenizer composed NFD input (NFC) for every model; HF does so only under an NFC `normalizer`, so gpt-oss, Nemotron, Phi-4 (null) and Gemma-4 (Replace) tokenized `e` + U+0301 differently. `tokenizer.json` decides (GGUF: the `qwen2`/`qwen35` pre-tokenizers only), and NFC composes conjoining Hangul jamo (U+1100 U+1161 -> U+AC00; previously never). `NfcNormalize.*`, `TokenizerNormalizer.*` (test-text).
- JSON Schema `enum`/`const` with a number, boolean or `null` member was a 400 (`{"enum":[1,2]}`, Pydantic `Literal[1, 2]`, `IntEnum`); such members are now emitted verbatim, mixed with strings too, also as Qwen-Coder XML tool parameters. Objects and arrays as members stay a 400. `SchemaEnumLiteral.*` (test-core).
- `degen_suite` `kv-growth` and `stream == non-stream` compared a cold prefill with a cached-prefix one; that alone flipped a greedy token (Qwen3-30B-A3B Q4_K_M + `nvfp4_decode_all`: kv-growth FAIL 3 of 5 with no growth involved, #2109). Both sides now read a warm prefix cache: 0 of 5, full suite 50/0 FAIL x2 per arm.
- `imp.conf.example` claimed `gemm.nvfp4_decode_all` takes Gemma-3-12B Q4_K_M from 77 to 141 tok/s (+82 %); measured 2026-09-24 it is 157.5 -> 165.0 (+4.5 %), Qwen3-30B-A3B Q4_K_M 337 -> 361 (+7.2 %), and pp512 drops (-10 % on Qwen3-30B). Default stays off.
- `docker run imp:test test-compute` failed `CudaFaultSignalTest.IllegalAddressIsStickyAndThrowsAtTheNextForward` (3 of 3): the entrypoint exec'd a bare `test-compute`, and the GTest death test re-execs `argv[0]` with `execv`, which has no PATH search (`execv(test-compute) failed: No such file or directory`). Passthrough commands now get their resolved path; `imp-tests` was never affected.
- `logit_bias` dropped malformed entries and still answered 200: non-numeric keys, `"12abc"` (applied as token 12), values outside [-100, 100], ids outside the vocabulary. `/v1/chat/completions` and `/v1/completions` now share one parser and return 400 with `param: logit_bias`; `ParseLogitBias.*` (test-core) and `tests/api/test_errors.py`.
- Qwen-Coder XML and Gemma-4 tool calls cut digit-leading strings to a numeric prefix (`source_id: "600acab9a967586f"` arrived as `600`, 15 of 15, #2103); only a whole JSON literal coerces now, and a parameter whose schema type is `string` keeps the emitted text (`"0600"`).
- Q5_1 dp4a decode GEMV (MoE decode and gate+up) read the nibbles interleaved (`qs[e/2]`, `e & 1`) while ggml stores Q5_1 split (element e < 16 low nibble of `qs[e]`, e + 16 high nibble), so gemma-4-26B Q4_K_M decoded its Q5_1 experts with permuted weights; prefill (IMMA) was correct. New `GgufRef.Q5_1_GemvDp4aMoe`: rms error 0.297 -> 3.0e-3 vs the fp64 reference.
- `imp-server` with Qwen3.6-35B-A3B UD-Q4_K_M exited at defaults (`recurrent state slot 5 could not be committed`): the NVFP4 MoE decode cache sized itself from live free VRAM, which still counted the SSM/GDN state slab committed later. The slab is now reserved first (cache 3600 -> 3312 MiB, 12 slots commit; `imp-cli` tg128 290.64 -> 288.57 tok/s).
- Strict tool calls on the Qwen-Coder XML dialect did not enforce `enum` parameters (raw values were free text): Qwen3.8-Flash-Next wrote `ARCHIVED` into `enum [open, closed, pending]` in 39 of 40 greedy runs, 0 of 40 now (Qwen3-Coder-30B 0 of 40).
- Host-resident NVFP4 MoE prefill ran the legacy per-expert path since #2069 (the whole-layer staging gate read `moe.pin_host_experts`, which stays false when weight_upload pins). Qwen3.8-Flash-Next-NVFP4: pp3692 202.67 / 196.39 -> 1143.25 / 1130.68 tok/s, TTFT at 193 tokens 4920 / 4740 -> 1024 / 1042 ms; staged CUTLASS prefill on by default, staged in 4 expert blocks (`moe.stage_expert_chunks`, buffer 1350 -> 225 MiB) so the expert cache keeps 221 of 227 slots (tg512 59.80 / 55.81 vs 60.09 / 58.23).
- `--vram-budget` with an auto `max_seq_len` refused to start: the resolver sized GGUF context from raw budget VRAM (Qwen3-4B Q8_0 at 9000 MiB: 76800 tokens against a 1333-block pool). An auto value is now clamped to the built pool (21328), and an operator-set value that fits the plan no longer loses to outstanding IMMA prefill planes (856 -> 1333 blocks, planes cut 536 MiB).
- Memory-plan failure levers were larger than their line items ("max_seq_len 76800 -> 38400 frees 43200 MiB" against a 3807 MiB budget); each lever now frees at most what the report charges, zero levers are dropped.
- `src/compute/CLAUDE.md` test command pointed at a non-existent `./build/test-attention`.
- Release image: the Dockerfile compiled at `-j$(nproc)` and OOM-killed the 16 GB runner, so v0.43.0 and v0.44.0 published no image (`ghcr.io/kekzl/imp:latest` stayed 0.42.1). It now takes `scripts/build_jobs.sh` (2 jobs at 16 GB); `workflow_dispatch` with `tag=vX.Y.Z` rebuilds a release.
- `imp-cli --help` named `--max-tokens` default 256; the default is 8192 (16384 with `--interactive`).
- gpt-oss with `json_object` / `json_schema` / regex / grammar returned `content: ""` (degen_suite constrained 4 of 4 FAIL): the constraint held from token 1, the reply had no Harmony channel header. The prompt now opens `<|channel|>final<|message|>` for a constrained request without tools.
- `/v1/messages` returned a `thinking` block without a `thinking` opt-in on gpt-oss, which reasons regardless of `enable_thinking` (degen_suite anthropic-thinking default 2 of 2 FAIL); reasoning is now dropped unless `thinking.type` is `enabled` or `adaptive`.
- A prompt that fits the KV pool, with nothing else running, queued forever when prompt + `max_tokens` did not fit and one block was held (the #1635 clamp asked for the whole pool); it is admitted on the prompt alone. `imp_prefill_with_params` returns `IMP_ERROR_CAPACITY` for a request still held after 8 rounds instead of `IMP_SUCCESS` followed by "engine produced no token" (gemma-4-26B Q4_K_M, 8k context).

### Changed
- Byte-level BPE encode merges token-id pairs instead of `"a b"` string keys, caches repeated chunks per call, and pre-splits special tokens by first byte. 610 KB mixed text: Qwen3.8 138.52 -> 17.98 ms, gpt-oss 132.77 -> 17.82, Nemotron-3-Nano (1000 specials) 778.41 -> 17.34, Phi-4 172.99 -> 16.47, DeepSeek-V2 101.77 -> 17.69, Gemma-4 179.00 -> 126.78; token ids identical on all six.
- Constrained decoding (`json_schema`, strict tools, `json_mode`) builds the per-step token mask with an exact first/second-byte prefilter before simulating a token and precomputed plain-string flags. Host time per step on a 10-property edit schema, Qwen3.8 vocab: 10.85 -> 0.52 ms (worst 52.75 -> 15.46), gpt-oss 8.35 -> 0.47; `json_mode` 1.68 -> 0.22 ms; masks identical at every step. Qwen3.8-27B-NVFP4 decode with `json_schema` 85.21-88.21 -> 96.39-98.31 tok/s (unconstrained 97.67-98.24).
- M=1 decode folds the RMSNorm between an NVFP4 residual GEMV and the next NVFP4 GEMV into both kernels (`gemm.nvfp4_norm_fold`, default on; fixed-point sum of squares, deterministic). Qwen3.8-27B-NVFP4 tg128 93.79 / 94.11 / 99.20 / 99.20 -> 95.49 / 95.17 / 99.75 / 99.79 tok/s, Qwen3-8B-NVFP4 302.79-304.46 -> 303.40-304.62; decode-path PPL 4.5646 -> 4.5552.
- GDN fused scan (HD=SS=128) splits a head across 4 CTAs by state column when heads x sequences <= 96 (48 -> 192 CTAs at single-stream decode) and loads the single-sequence state before the PDL wait; conv1d decode loads state and weights before it. Qwen3.8-27B-NVFP4 tg128 96.92 / 97.98 / 97.50 / 97.56 -> 98.44 / 98.22 / 97.94 / 98.13 tok/s, Qwen3.6-35B-A3B-NVFP4 336.01 / 335.81 / 336.82 / 339.07 -> 340.39 / 339.73 / 342.92 / 339.32; PPL bit-identical (4.6242, decode path 5.1023).
- GGUF MoE prefill on the grouped IMMA kernel no longer reads the expert offsets back per layer (one D2H + stream sync each): the grid is sized from rows/expert <= n, the tile from 2x the mean. Qwen3.6-35B-A3B UD-Q4_K_M pp512 9442.70 / 9335.14 -> 11760.84 / 11758.32 tok/s, Qwen3-30B-A3B Q4_K_M 10504.88 / 10368.76 -> 12560.47 / 12594.54, pp4096 +2.7 %; PPL 10.9868 -> 10.9893.
- gpt-oss MoE prefill runs the CUTLASS NVFP4 device-args path (was gated off: the fused act+quantize kernel has no bias or clamped-GLU hook); the unstaged path applies bias + `apply_expert_activation` + a plain quantize on device instead of one offsets readback and sync per layer. gpt-oss-20b MXFP4 pp512 24203.76 / 23480.20 -> 28220.97 / 28171.52 tok/s, PPL 256.2186 both (bit-identical).
- CUTLASS device-args MoE prefill writes the per-expert SFA base pointers in the offsets scan; `build_sfa_bases_kernel` is gone (2 launches fewer per MoE layer). gpt-oss-20b PPL 256.2186 both; tok/s not resolvable, eager pp512 spreads +-20 % on one image (#2117, #2118).
- The eager sampler and the last-prefill-token ban set banned token logits with one kernel over the device list instead of one 4-byte `cudaMemcpyAsync` per id. gemma-3-12b Q4_K_M bans ~6250 control tokens: pp512 4297.79 / 5109.41 -> 8504.90 / 8512.13 tok/s (llama.cpp 9007 / 9014), GPU idle in the pp phase was 50 %; greedy output identical, decode, gemma-4-26B and Qwen3-8B unchanged.
- `gemm.q4k_imma_prefill` default `false` -> `true`, and it now reaches Q4_K weights with no FP16 cache (tier Undefined: every dense Q4_K weight on gemma-3), which ran a per-call dequant + cuBLAS; before, only the NVFP4-overlay branch called it, so on gemma-3-12b Q4_K_M the flag launched no IMMA kernel. gemma-3-12b Q4_K_M kernel time pp512 814.6 -> 771.9 ms, pp4096 3793.8 -> 3746.4 ms, PPL 9.9819 -> 9.9805, degen_suite 32/0 FAIL both arms; Qwen3-30B-A3B Q4_K_M neutral.
- Dependencies: CUTLASS v4.7.1 -> v4.8.0 (`098de2a6`). imp uses `GroupProblemShape`, not the deprecated `GroupedGemmArguments`; no source change. Paired A/B x3 vs v4.7.1, tg128 / pp512: Qwen3-4B Q8_0 -0.11 % / -1.90 %, Qwen3.8-27B NVFP4 -1.18 % / -1.71 %, Qwen3.6-35B-A3B NVFP4 +0.96 % / +1.88 % (all inside the 2 % gate); test-quant 244, test-moe-gdn 184, test-attention 283 pass.
- Q5_K MoE experts run the grouped INT8 IMMA prefill kernel instead of dequantizing all experts to FP16 per layer: Qwen3.6-35B-A3B UD-Q4_K_M pp512 5957 -> 8661 tok/s, pp4096 13982 -> 17236. Record: `tools/roofline/PERF_LOG.md`.
- Q6_K MoE experts read the GGUF 210-B blocks in place on the grouped IMMA kernel; the 224-B repack they needed was outside the plane budget, so they dequantized every layer. Qwen3-30B-A3B Q4_K_M pp512 9236 -> 10280 tok/s, no extra VRAM. Record: `tools/roofline/PERF_LOG.md`.
- Dense Q8_0 IMMA prefill: weight scales read as one 8-B word per fragment, and grids that leave most SMs idle (k/v projections) run the 32-row tile; outputs bit-identical. Qwen3-8B Q8_0 pp512 12611 -> 14045 tok/s, pp4096 14547 -> 15211. Record: `tools/roofline/PERF_LOG.md`.
- gpt-oss decode attention runs the F16 multitok kernel (4 Q heads per CTA share each K/V row), which now covers head_dim 64: gpt-oss-20b MXFP4 tg128 at 8k context 295 -> 349 tok/s, at 512 389 -> 396. Record: `tools/roofline/PERF_LOG.md`.
- dp4a decode GEMVs read Q6_K weights and Q8_1 activations as words instead of bytes (the 2-aligned 210-B blocks and a `memcpy` into an int array compiled to byte loads): gemma-3-12b Q4_K_M tg 135 -> 156 tok/s. Record: `tools/roofline/PERF_LOG.md`.
- Prefill graph (`runtime.prefill_graph`) also captures the last offset-0 chunk and FP8 KV once calibrated, keeps the graph across `imp_context_reset`, and captures a shape on its second consecutive sighting. Qwen3-30B-A3B-NVFP4 pp512 19688 -> 23289 tok/s (serial prefill: `imp-cli`, `imp_prefill*`; the server ragged path is unchanged). Record: `tools/roofline/PERF_LOG.md`.
- gpt-oss prefill runs FA2: the register-resident kernel gained head_dim 64 (f32 accumulators) and learned sinks, replacing the tiled WMMA FMHA and the cuBLAS + softmax path. gpt-oss-20b MXFP4 pp4096 19766 -> 36413 tok/s, pp512 16071 -> 20850; attention 1571 -> 288 us per layer call. Record: `tools/roofline/PERF_LOG.md`.
- Prefill, bit-identical outputs: the Mamba2 scan keeps its state in registers (Nemotron-3-Nano NVFP4 pp4096 13149 -> 39605 tok/s, pp512 9711 -> 16097, Nemotron-3.5-Lightning pp4096 12692 -> 36524), and RoPE computes each angle once per token instead of per head (gpt-oss-20b MXFP4 pp4096 19976 -> 23521, Qwen3-14B-NVFP4 25611 -> 26380); tg128 +0.1..+1.4 %. Record: `tools/roofline/PERF_LOG.md`.
- Measured sm_120a limits and a kernel inventory: `tools/roofline/peaks/` (DRAM read 1692-1698 GB/s, NVFP4 `mma.sync` 1899 TOPS, FP8 f32-accumulate 490 TOPS vs 940 via `kind::mxf8f6f4`, graph node 0.47-0.68 us vs 5.7 us per stream launch, at locked 2842/13801 MHz) and `tools/roofline/inventory/` (nsys with graphs on over 13 models x 4 workloads, kernels split by the new `bench:pp`/`bench:tg` NVTX ranges of `imp-cli --bench`, ncu harness).
- Docs are reference tables: in-scope docs 7654 -> 4074 lines, README 329 -> 136, `usage.md` split into `docs/CONFIG.md` + `CONTRIBUTING.md`, `API_FEATURES.md` split off `API.md`; 39 facts corrected, fact log `docs/audit/docs-rewrite/DISPATCH_DOCS_V3.md`. `docs_lint.py` gates filler words, paragraphs > 2 sentences, docs pages > 300 lines and dead anchors.
- QSA indexer (`attention.qsa`, still default `false`) wins decode above budget: Qwen3.8-Flash-Next, 13863-token prompt, tg512 55.99-57.10 dense vs 62.28-63.84 tok/s indexer (was 57.59-58.31), pp 197.65-203.65 vs 185.21-185.64 before. Select scores across the card (128.4 -> 9.1 us per layer-step); `paged_attention_decode` split-K counts the GQA kernel's `batch * n_kv_heads` CTAs, so the 16-row prefill pass leaves the 32-CTA path (9233 -> 1588 ms per prompt). The 0.44.0 "0.3 % of the step" note was wrong: dense decode attention is 81.6 us per layer (`docs/archive/plans/2026-09-19-qwen4exp-port.md`).

## [0.44.0] - 2026-09-22

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- Qwen4Exp QSA indexer (`attention.qsa`, default `false`; `src/compute/qsa_indexer.cu`, `src/exec/executor_qsa.cu`): the learned block top-k of Qwen3.8-Flash-Next's 12 attention layers. Per QSA layer a raw index-key cache and block keys (mean of 4, `k_layernorm`, RoPE at the block start); per query `sum_h relu(q_h . blk) / sqrt(128)`, the top 512 blocks plus the tail stay visible, the selected K/V rows are gathered into a scratch paged cache and attended with the paged decode kernel. Decode runs it on the device every step (captured graph replays it; below 2051 tokens the selection is every token in order, so the output is byte-identical to dense: `QsaIndexer.AllTrueSelectionMatchesDensePaged`); prefill recomputes the rows past 2050 after the dense FA2 chunk. Needle at 4503 tokens context retrieved with and without it; decode there 50.6 vs 54.1 tok/s dense, pp4503 650 vs 912 tok/s. PPL window 2048..4095 of `ppl_corpus_45k.txt`: llama.cpp (own QSA top-k, UD-Q4_K_XL) 4.5021, imp dense 4.6978, imp indexer 4.7558; `attention.qsa_force=true` on 1301 tokens (all-true selection through the paged kernel instead of FA2) moves PPL +0.44 %, the FA2-vs-paged numerics amplified by MoE routing. Not modelled: prefix-cache resume (no indexer keys for the resumed prefix, sequence stays dense) and batched decode (one sequence's key caches). `attention.qsa_rows` (16), `attention.qsa_debug` (in-situ FA2 vs paged-on-cache vs selected diffs). Default off: it loses on every axis measured here (`degen_suite.py` 48/50 on, 50/50 off). The "turn it on above ~8k context" advice was measured on 2026-09-22 and withdrawn: needle recall is intact at 4883 / 11283 / 23084 prompt tokens but slower in each (3.01 -> 2.35, 1.63 -> 0.96, 0.79 -> 0.50 tok/s), and 1024 generated tokens at 11283 context run 18.14 -> 15.88 tok/s (-12.5 %). 12 of 48 layers carry attention at 2 KiB of KV per token, so the dense read it replaces is ~0.19 ms of a 63 ms decode step (`docs/archive/plans/2026-09-19-qwen4exp-port.md`).
- Device-driven expert cache for host-resident NVFP4 MoE experts (`moe.device_expert_cache`, default `true`, needs `moe.pin_host_experts`): routing -> cache slots (per-layer LRU tables on the device) -> zero-copy gather of the misses from the mapped pinned slabs, no D2H and no host LRU per layer; the pool is handed back and forth with the host path through generations. With it the captured decode step replays correctly, so the `experts_on_host` graph demotion is lifted and the per-step graph pool captures (PLE models do their table gather in `prepare_decode_step_host` before each replay). Qwen3.8-Flash-Next-NVFP4 (56 GiB of experts on the host, 45 % cache budget), greedy, same text throughout: tg96 5.81 -> 53.0 tok/s, tg512 65.9 (hit rate 81.9 %) (`docs/archive/plans/2026-09-19-qwen4exp-port.md`).

### Changed
- Device expert cache victim selection reduces in a tree instead of scanning all 256 per-thread
  candidates on thread 0 once per miss: `expert_cache_resolve_kernel` 1147.0 -> 888.7 us per
  token on Qwen3.8-Flash-Next-NVFP4 at a 70.4 % hit rate, gather unchanged as the control.
- Prefill on host-resident NVFP4 experts stages only the experts the routing touched (`moe.stage_touched_only`, default `true`): a gather kernel reads `expert_offsets` and copies those experts' three projections from the mapped pinned slabs, instead of memcpying all `n_experts` per projection. TTFT on Qwen3.8-Flash-Next-NVFP4 (67 prompt tokens) 1267 -> 499 ms, at 328 tokens 1287 -> 811 ms, at 1022 tokens 1328 -> 1038 ms; decode unchanged at ~54 tok/s. The old fixed cost was 63 GB of expert bytes per prefill regardless of prompt length, which is why TTFT was flat.
- Host-expert miss staging: one `cudaMemcpyBatchAsync` per layer, scales and slot indices as kernel parameters, routing and PLE readbacks into pinned buffers. Before, each miss issued two `cudaMemcpyAsync` (31-45 us of host time each on WSL2) plus a 4-byte scale copy from a stack float, i.e. pageable memory, which syncs the stream first: every miss drained the pipeline. Same model, host LRU path: 5.81 -> 27.2 tok/s. Probe: `tools/analysis/h2d_gather_probe.cu`.

- n-gram speculation is off while MoE experts are host-resident: a verify step streams every expert its rows touch over PCIe (1.9 s for 6 emitted tokens on Qwen3.8-Flash-Next, tg512 65.9 -> 40.6 tok/s with it on). With `moe.staged_cutlass_prefill` the warmup runs on this model too, so `runtime.warmup=false` is no longer needed there.

### Fixed
- QSA indexer, below-budget decode is byte-identical to dense again: the selected path passed
  the constant cap (2051) as `max_context_len`, which `compute_splitk_splits` reads, so a
  100-token context reduced over 29 splits where dense used 7 (`QsaIndexer.SplitKBelowBudgetMatchesDensePaged`).
- QSA indexer no longer decodes against stale index keys: a prefill the QSA path did not serve
  (more than one sequence, or a non-F16 KV cache) left `qsa_seq_ok_` at its `true` default, so a
  later single-sequence decode ran the selection on whatever keys the previous request wrote.
- `attention.qsa` logs once when the selection actually goes sparse (context > budget), like the
  sparse decode path does. Without it an A/B arm cannot tell an engaged indexer from a dense one:
  no `degen_suite.py` prompt reaches 2051 tokens, so that suite never exercised it.
- A request whose recurrent (GDN/SSM) state slab can never be committed is refused with
  `IMP_ERROR_CAPACITY` / HTTP 503 instead of sitting in the queue forever. It is cancelled only
  once aged with nothing running; ordinary contention still waits.
- Host RAM is read from the cgroup, not only `/proc/meminfo`, which reports the host's figure
  inside a memory-capped container. A `--memory=70g` container served 11.4 tok/s instead of 74.7
  on Qwen3.8-Flash-Next-NVFP4; pinning the experts is now all-or-nothing.
- A native-NVFP4 MoE checkpoint whose experts do not fit the card serves on its defaults: every
  expert layer goes to the host, its slabs and micro-scales are pinned for the device expert
  cache, and `moe.expert_cache_budget_pct = 0` sizes the cache from free VRAM (227 slots/layer).
- Qwen3.8-Flash-Next-NVFP4 on a 32 GiB card: refused at start before, 74.5-79.6 tok/s on real
  prose now, against 30.3 on the host LRU path.
- Two identical greedy requests no longer answer differently after a third request failed a matmul:
  a cuBLASLt pin chosen at one M was replaced process-wide when it failed at another M in the
  same `bucket_m`. The pin now stays and only the failing call takes the heuristic.
- The auto context window no longer collapses to its 4096 floor on a host-offloaded MoE: the
  weight-footprint estimate counted experts that `moe.force_host_experts` keeps in host RAM, so
  Qwen3.8-Flash-Next estimated 78.5 GB against 9.4 GB resident. `max_seq_len` auto 4096 -> 131072.
- Concurrent requests are no longer shed with "model swap or suspend in progress" when no swap is
  happening: the load-shedding guard timed out on a 250 ms lock acquire and blamed a transition.
  It now reads `swapping`/`suspended` lock-free; 5 of 8 burst requests were lost before, 0 after.
- PLE models (Qwen3.8-Flash-Next) no longer die on concurrent requests: batched decode shares one
  host n-gram context, which `executor_ple.cu` logged as wrong output before running past the
  single-sequence buffers into an illegal access. `max_batch_size` is clamped to 1 there.
- PLE models (Qwen3.8-Flash-Next) under CUDA graphs: the prefill graph and the constrained decode pipeline captured a forward whose PLE step syncs the stream (host n-gram gather), aborting the capture with 800 CUDA errors per request and killing the server on the next; both capture sites now skip such models (the constrained pipeline also skips host-resident experts, whose device cache needs its per-step take-over). `degen_suite.py` 50/50 on the model, multi-turn clean to the 4k context limit.
- The CUTLASS grouped NVFP4 prefill (device-args) refused or aborted above 256 experts: `compact_alpha_active`, `compute_sfa_offsets` (single-block scans, one expert per thread) and `build_grouped_3x_staging_kernel` (one block). Chunked scans and a multi-block launch, limit 4096; `QuantizeMoeNative.CompactAlphaAndSfaOffsetsWide512`. Qwen3.8-Flash-Next `moe.staged_cutlass_prefill=true` pp62 2.49 -> 1.68 s.
- MoE top-k gating never selected an expert with index >= 256: each of the 256 threads owned one expert. Invisible on every shipped MoE (<= 256 experts); on the 512-expert Qwen3.8-Flash-Next it routed every token whose best experts sat above 255 wrong (PPL on unseen prose 14.25 -> 6.00, llama.cpp 5.54; `docs/archive/plans/2026-09-19-qwen4exp-port.md`). Regression test `MoERoutingWideTest.ExpertsAbove256AreCandidates`.

## [0.43.0] - 2026-09-19

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- `gemm.mxfp8_gdn_proj_prefill` (default `false`; `all` or a list of in|gate|out): MXFP8 prefill copies (E4M3, one UE8M0 scale per 32) of the F16 GDN projections on the CUTLASS sm_120 block-scaled GEMM, the W8A8 twin of the NVFP4 copies; a projection named in both flags takes MXFP8. Qwen3.8-27B (one `--keep-gdn-proj` export per role), deterministic 45k PPL vs the FP16 path: `in` +0.08 % (4.5683 -> 4.5718; NVFP4 +0.32 %), `gate` -0.51 % (4.5713 -> 4.5481; NVFP4 +0.01 %), `out` -0.18 % (4.5715 -> 4.5631; NVFP4 +0.47 %); pp4096 `in` 375.74 / 376.06 / 376.13 -> 353.70 / 353.52 / 353.49 ms (+6.0 %, 3/3). Qwen3.6-35B-A3B-NVFP4 pp4096 (3 pairs, FP8 sidecar off): `all` 146.48 / 145.62 / 145.73 -> 130.00 / 131.03 / 130.62 ms (+11.6 %), `in` 137.88 / 137.29 / 137.57 ms against NVFP4 `in` 135.13 / 133.63 / 133.62 (2.7 % behind). Opt-in for VRAM: the copies cost twice the NVFP4 bytes (Qwen3.6-35B `in` 495 MiB, `all` 990 MiB) and at stock flags `in` leaves the 35B's KV pool 50 blocks (NVFP4 `in`: 225). `CutlassMxFP8Gemm.*` (3 tests, `test-quant`) (#2051).
- `imp-quantize --keep-gdn-proj [all|in,gate,out]`: GDN `linear_attn` projections stay at source precision (bare flag = all three, the Qwen3.6-35B-A3B-NVFP4 recipe), so the runtime's F16 GDN path (FP8 decode sidecar, `gemm.nvfp4_gdn_proj_prefill`) applies to an own export. Qwen3.8-27B BF16 -> `--format vllm`, `all`: 256 tensors quantized, 943 copied, 10 605 MiB of GDN projections kept, 27 GB, 4 min 10 s, and the checkpoint no longer fits 32 GB (upload 30 635 MiB, workspace refused); `in` keeps 5 GiB and loads (`GdnProjection.*`, 2 tests) (#2050).

### Changed
- Toolchain: CUDA 13.3.1 -> 13.4.1 (nvcc V13.4.59, `libcublasLt.so.13.6.0.2` -> `13.7.0.27`), both digest-pinned Dockerfile base images, the five `ci.yml` `image:` lines, `CUDA_VERSION` and the ccache keys. Perf-neutral against the 6fe00f81 pin: tg128 299.47 vs 299.61 (-0.05 %), pp512 12621.88 vs 12707.44 (-0.67 %), pp4096 15802.35 vs 15776.32 (+0.16 %), median of three independent runs at 0.07 % spread. `tools/kernel_resource_baseline.txt` re-pinned: 11 of the 72 at-risk kernels changed register count, none started spilling (every one stays `stack 16 local 0`), 5 down (`flash_attention_blackwell<64,128>` 72 -> 56, `paged_attention_splitk<512>` 80 -> 72) and 6 up (`paged_attention_splitk_int4<256>` 56 -> 64, `flash_attention_blackwell<64,64>` 48 -> 56); the perf gate is neutral across it. No new nvcc diagnostics. 13.4's block-scaling additions do not reach sm_120: the cuBLASLt sm_120 kernel set is byte-identical to 13.3.1 and `CUDA_R_8F_UE5M3` has no matmul scale mode ([`SM120.md`](docs/internals/SM120.md)) (#2052)
- Dependencies: cpp-httplib v0.54.1 -> v0.56.0 (v0.55.0 was tagged but never published). Client (`image_fetch.cpp`, `tracing.cpp`): a response carrying both `Transfer-Encoding` and a non-zero `Content-Length` is rejected instead of desyncing a reused connection (upstream #2581); the credential-per-hop fix (#2579) needs `CPPHTTPLIB_OPENSSL_SUPPORT`, which this build does not define. Server: a `Range` first-byte-pos that overflows `ssize_t` returns 416 instead of being served as a suffix range (#2580), and a handler's own `Content-Encoding` is no longer compressed a second time (#2575). No `ws::` use, so the `ReadResult::Timeout` break does not reach imp. CUTLASS v4.7.1, googletest v1.18.0, nlohmann/json v3.12.0 are current (v4.8.0dev is a dev tag) (#2053)
- `gemm.nvfp4_gdn_proj_prefill` default `false` -> `in` (#2050): the F16 GDN in_proj of a native-NVFP4 hybrid gets an NVFP4 prefill copy (M>32 on the CUTLASS W4A4 GEMM; decode and M<=32 unchanged). Qwen3.6-35B-A3B-NVFP4 pp4096 147.04 / 146.03 / 145.86 -> 135.77 / 135.45 / 136.44 ms (+7.7 %, 3/3 pairs) for PPL +0.68 %; Qwen3.8-27B (`--keep-gdn-proj in` export) 373.51 / 373.66 / 373.40 -> 332.65 / 332.87 / 332.89 ms (+12.3 %, 3/3) for deterministic PPL 4.6143 -> 4.6400 (+0.56 %). `gate`, `out`, `all` stay opt-in (roadmap Open 12).
- Perf gate re-pinned at 6fe00f81 (`tests/perf_baseline.json`, previous pin 2026-07-26): tg128 287.19 -> 299.61 (+4.32 %), pp512 12406.87 -> 12707.44 (+2.42 %), pp4096 15324.70 -> 15776.32 (+2.95 %), own_peak 20716 -> 20642 MiB; three cold-median runs within 0.8 %, clocks 2872-2932 MHz / 13801 MHz live. Thresholds unchanged (8 % / 8 % / 10 % / paired 2 %) (#2049)

### Fixed
- `JsonOutTest.PassesUtf8Through` asserted the wrong string: `"gr\xc3\xbc\xc3\x9fe"` parses `\x9fe` as **one** out-of-range escape (`\x` keeps eating hex digits), so the `e` never reached the input and the ß was mangled. Input and expectation carried the identical defect, which is why it stayed green while testing something other than UTF-8 pass-through. Literal split as `test_tokenizer_robustness.cpp:96` already does (#2054)
- The build is warning-free again, 9 causes and ~100 lines under GCC 15.2 `-Wall -Wextra` plus nvcc: 48 `-Wmissing-field-initializers` (a default member initializer on 6 struct fields, not 48 call sites), 3 unused locals and 1 unused parameter in the server handlers, 2 `-Wdangling-else` around GTest bodies, and nvcc `#550-D` on `mbar_arrive` - the arrival state now goes to the PTX `_` sink like `gemm_grouped_nvfp4_smallM.cu:377`, SASS byte-identical (#2054)
- CI sizes `-j` by available RAM (`scripts/build_jobs.sh`, 6 GB per job) instead of `$(nproc)`: the four CUTLASS TUs peak at 5.2-7.9 GB resident each (`gemm_cutlass_sm120` 7.85 GB) and the build starts all four within 7 s, so `-j4` on a 16 GB runner is an OOM kill (exit 137, no compiler diagnostic) in `Build`, `PTX fallback` and `Sanitizers`. A warm ccache hid it for months; rotating the cache key via `CUDA_VERSION` exposed it (#2052)
- `make gen-perf-baseline` writes the file again: the generator's CUDA/git probes exited it under `set -e` in the runtime image (no nvcc, git, nvidia-smi) after printing the medians (since #1684); host facts now come in as `IMP_BASELINE_*`, `model_weights` reads the current "upload consumed N MiB" log line (was 0) (#2049)

## [0.42.1] - 2026-09-17

### Fixed
- Whole-weight dequant into the per-layer-sized dequant scratch is refused when the weight does not fit (Gemma-4 Q6_K LM head 1408 MiB vs 44 MiB scratch crashed `--perplexity` under `gemm.no_dp4a_lm`, #2046); `GemmKernelArgs::dequant_scratch_size`, one WARN per process
- `typical_p` under `runtime.deterministic`: the deviation histogram is an ordered per-warp reduction instead of shared-memory FP `atomicAdd` (REG 28, STACK 0); 20 launches bit-stable, same masked set as the atomic path (`SamplingTest.TypicalPDeterministicPathIsBitStableAndMatchesAtomicPath`)
- `imp-quantize` keeps Gemma-4's `router.proj.weight` (128 x 2816 per MoE layer) at source precision; the role exclusion matched `.gate.weight` / `.router.weight` only. Gemma-4-26B-A4B-it BF16 -> NVFP4 measured (roadmap 7 second arm): 60 stacks split, 11726 tensors, 15 693 MiB; PPL on `tools/analysis/ppl_corpus_gemma4_turn.txt` 26.99 vs reference NVFP4 export 26.06 vs UD-Q4_K_M 18.16 (#2044: Gemma-4 scores text only inside its turn framing, raw prose reads 19 312 in imp and 20 066 in llama.cpp)

### Changed
- The >90 % KV-pressure valve (StreamingLLM auto-enable) arms on every KV dtype, not only F16: Qwen3-8B-Q8_0 on its default FP8 pool, 24 blocks (384 tokens), 600 tokens requested, finishes `length` instead of `capacity`; `--streaming-kv` is accepted on every dtype. Kernels without a sink range attend every live block under sinks instead of dropping them; a layer's own narrower window stays. Paired A/B vs main: decode -0.10 %, prefill +0.05 % (#2043)

## [0.42.0] - 2026-09-16

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- `gemm.nvfp4_gdn_proj_prefill` (default `false`; `all` or a list of in|gate|out): NVFP4 prefill copies of the F16 GDN projections of a native-NVFP4 hybrid, M>32 rows on the CUTLASS W4A4 GEMM instead of cuBLAS FP16 (290-345 TFLOPS on every shape, merged N included). Qwen3.6-35B `in,gate`: pp4096 146.66 / 147.18 / 146.18 -> 127.06 / 127.60 / 128.42 ms (+15.4%, 3 alternating pairs), PPL 6.8543 -> 6.9781 (+1.81%; `all` +4.25%), so it stays opt-in. Decode and M<=32 rows are untouched. Roadmap Open 12 closed.
- `imp-quantize` splits 3-D expert stacks (gpt-oss `mlp.experts.gate_up_proj` [32, 2880, 5760], Gemma-4 `experts.gate_up_proj` [128, 1408, 2816]) into the per-expert 2-D matrices the loader reads, by a per-model_type layout descriptor (`tools/imp-quantize/expert_destack.cpp`); a model_type without one is refused as before. gpt-oss's 2^-4 residual rescale now lands in the NVFP4 tensor scales of Wo and the expert down projections (Phase 0) instead of refusing a non-BF16 Wo. gpt-oss-20b BF16 -> NVFP4: 12 820 MiB, PPL 179.23 vs 312.50 for the MXFP4 GGUF on `ppl_corpus_45k.txt` (roadmap item 7, `docs/QUANTIZATION.md`).
- `gdn.alpha_beta_prefill` (default false): the GDN alpha/beta projections at prefill (M > 32) run as one split-K FP16 tensor-core launch plus one fixed-order reduce (`gemm_f16_narrow_prefill`, FP32 accumulate, separate alpha/beta outputs so the scan is untouched) instead of two cuBLAS GEMMs. Qwen3.8-27B-NVFP4 pp512 (nsys, 3 alternating pairs): 12.3 + 4.2 us per GDN layer against 2 x 11.1-12.6 us, class 5.31 / 5.55 / 5.77 vs 9.25 / 9.71 / 12.56 ms over the bench window, ~0.6% of the forward; Qwen3.6-35B (K=2048, N=32): 5.2 + 2.7 vs 2 x (2.3 + 1.4) us, neutral. Opt-in because the PPL judge moves: the cuBLAS default accumulates in FP16 (`gemm.cublas_fp16_acc` auto) and reads 4.6242 on the 45k corpus, the new kernel 4.6404, cuBLAS forced to FP32 accumulate 4.6426 (all bit-reproducible); vs the fp64 reference both kernels sit at rms 7.4e-4 on the Qwen3.8 shape. `GemmF16NarrowPrefill.*` (6 tests: M=33..4096, split 1..32, determinism, refusals, bench).
- `server.transcript_token_reuse` (default true): every finished transcript keeps its token ids (prompt + reply as forwarded, 256 entries); a next turn that renders the reply verbatim tokenizes it with those ids instead of re-encoding the text. Closes the intermittent turn-2 `cached_tokens 0` on Qwen3.8-27B where the model wrote ` pre`+`pref` and the tokenizer re-encoded ` prep`+`ref` (hash chain broke at block 13 of 80, docs/ROADMAP.md row 15). `TranscriptIdStoreTest.ResentReplyKeepsTheModelSplit`.
- `gemm.nvfp4_smallm_a4` (default true): false keeps the 2..32-row small-M GEMM activations in FP16 (dequant+HMMA kernel, no sibling-pair launch, no fused quantize). Quality instrument: on Qwen3.8-27B-NVFP4 the batched-vs-solo logit delta at the first decode step is 0.36-1.09 nats with A4 and 0.015-0.039 with A16 plus an FP16-activation LM head (Qwen3.5-4B-mxfp4: 0.017-0.086); per layer the residual diverges 0.024 -> 0.14 (A4) vs 0.0001 -> 0.006 (A16). `HybridBatchedDecodeTest.BatchedLogitDeltaVsSolo` prints it (`IMP_TEST_SET`, `IMP_TEST_DUMP`).
- Hybrid (GDN/SSM) models snapshot the recurrent state at the END of every reply (`server.transcript_snapshot`, default on): the state after the last forwarded token plus its partial KV block, so the next turn that resends the transcript restores there instead of at the prompt's block boundary. Qwen3.8-27B-NVFP4-vllm, 1 stream, 5 turns, reasoning resent: cached_tokens 285/863/1195/2595 of 310/888/1223/2620 (turns 2-5) vs 0/304/880/1152 before; turn-5 TTFT 156 -> 49 ms. State drift vs a cold prefill within the chunk-shape controls (`HybridRestoreChainTest.TranscriptRestoreStateStaysClose`).
- Chat: a prior assistant message's `reasoning_content` reaches the Jinja template (Qwen3.8 renders it, `preserve_thinking` default); the web UI and `chat_probe.py` send the reply back with it. Before, the field was dropped on the OpenAI route (the Anthropic shim built it for nothing).
- The web UI offers a `reasoning effort` select when the loaded model's chat template names the values; `GET /v1/models` carries them as `meta.reasoning_effort` `{values, default}`. Qwen3.8-27B: `xhigh`, `medium`, `low` (default `xhigh`); gpt-oss names only a default and gets no select. (#2017)

### Changed
- Dockerfile (both stages) and the 6 CI container jobs drop the CUDA apt source before `apt-get update` (nothing they install comes from it); NVIDIA's ubuntu2604 index shipped 5 malformed sections on 2026-09-16 and failed every `make build` and every CI run.
- Prefix-cache observability: a refused pool growth warns once (`KV cache: growth to N blocks refused, the driver would not back layer L`); at DEBUG every block reclaimed under pressure, every freed sequence's cache split (cached / unhashed / shared / already listed), a hash that already maps to another block, and the block where a lookup chain breaks with its 16 token ids. The free list also refuses a block the cache still lists (ERROR, entry dropped). With these the intermittent turn-2 `cached_tokens` 0 on long hybrid replies read as a BPE seam, not a cache loss: the model emitted ` pre` + `pref` where the tokenizer re-encodes ` prepref` as ` prep` + `ref` (docs/ROADMAP.md row 15).
- `tools/analysis/think_loop_probe.py` takes `NOLP=1`: no logprobs, so the eight sessions qualify for the decode pipeline (a logprobs row never does) and re-closes are counted as `</think>` text in the content. The pipeline's double forced close (#2029) was invisible to the logprobs probe.
- `runtime.prefill_mixed_decode_hybrid` (default false): GDN hybrids may ride the mixed prefill+decode step as one-token continuation chunks of their live recurrent slot (the rider geometry used to push slot 0, another sequence's, and the first mixed step died with an illegal memory access). Measured negative on Qwen3.8-27B-NVFP4, 32 x 1k-token prompts x 300 tokens: 868.6 / 869.7 / 874.1 tok/s off vs 840.6 / 822.5 / 831.5 on (-4.6%, 3 of 3 pairs), and a 4400-token late ingest beside 31 streams raises their ITL max from 126-128 to 181-184 ms, so it stays opt-in as the record (docs/ROADMAP.md row 14).
- `attention_prefill_dispatch`'s refusal names the shape and every tier's verdict (Q/K shape, q_offset, qtype, tier flags, `fmha_fa2`, hd256) instead of the head_dim alone: a sticky CUDA error from an earlier kernel read as "no prefill kernel accepts head_dim=256" until then.
- Recurrent hybrids (GDN/SSM) enter the pipelined batched decode (`runtime.decode_pipeline_hybrid`, default on; the #1750 verdict re-measured on the batched GDN path). Qwen3.8-27B-NVFP4-vllm, 32 x 3 waves x 300 tokens, six alternating pairs on one binary: medians 1999.3 vs 1970.9 tok/s (+1.4%, 4 of 6 pairs positive). Under the pipeline the drain's finish spans include the row's final token (its KV row and state cover it), so hashes and the transcript snapshot key it too.
- Batched decode enqueues the penalty-history append behind the sampler flush before the host waits on the token gather (`runtime.penalty_append_early`, default on) instead of after the sync; nsys at 32 streams read 62 us of GPU idle on each side of the append per step. Qwen3.8-27B-NVFP4-vllm, 32 x 3 waves x 300 tokens, 3 alternating pairs on one binary: 2028.8 / 2024.7 / 1997.2 vs 2014.4 / 1955.7 / 2015.7 tok/s, median +0.5%.
- `make test-e2e` (GDN container) runs `HybridBatchedDecodeTest.RowsDecodeIndependentlyOfTheirOrder`: eight prompts under the batched GDN decode must decode the same in forward and reversed row order (greedy, `runtime.deterministic`); a row reading a neighbour's state slot fails it on 4 of 8 prompts. The solo-vs-batched difference is printed only (2 of 8 rows on Qwen3.5-4B-mxfp4, rounding class). `tools/analysis/think_loop_probe.py` reproduces #2019 against a server.
- `make test-server` starts with `tools/analysis/chat_probe.py`: 12 turns with the web UI request (temperature 0.7, no seed, thinking on) plus 6 unseeded repeats, and stops on FAIL. Qwen3.8-27B-NVFP4-vllm: v0.41.0 fails it (repeats 1/6 distinct, 44 s), v0.41.1 passes (6/6, 43 s). (#2015)

### Fixed
- Decode pipeline: a finished row's last tokens are delivered after the drain published its KV hashes and transcript snapshot (`Request::release_pending`); a client that resent the transcript within ~10 ms read `cached_tokens 0` with every block cached (5 of 8 sessions in one 8-session `think_loop_probe.py NOLP=1` run on Qwen3.8-27B-NVFP4). With the token reuse above: 40 of 40 sessions cached > 0 over 5 runs.
- Single-stream think budget never closed the block on the graph loop: the forced close is "\n" then `</think>` over two eager steps (#2018), and the loop was relaunched between them, so the device sampled a free token after every "\n" and the eager step forced "\n" again (Qwen3.8-27B, 200-token reply: 663 chars of reasoning, no answer, `finish_reason=length`). `try_launch_async_graph_loop` now declines while a force is pending; `HybridBatchedDecodeTest.ThinkCloseRepeatsBatchedVsSolo` asserts one close per solo row (pre-fix 4 of 8 never closed).
- Decode pipeline: the think-budget force landed twice (`</think>` at 103 and 104 with a 100-token budget, 8 of 8 rows) because the chained step's force was decided from `output_tokens` without the in-flight forced token. `Request::pipe_inflight_force` carries it; the same test asserts one close per pipelined row (`IMP_TEST_NOLP=1`).
- Small-M scratch ownership: one arena flag covered both scratches, so a lazy regrowth of the workspace (the A16 kernel needs more than the v2 plan) marked the still-arena activation scratch as owned and `cudaFree`d it at teardown (`CUDA error: cudaFree(smallm_xq_)` in every `gemm.nvfp4_smallm_a4=false` run). One flag per scratch; `allocate_smallm_scratch` sizes the A16 workspace when the knob is off.
- The finish-time transcript snapshot (`server.transcript_snapshot`) skipped every transcript shorter than `server.snapshot_min_prompt_tokens` (256), so a short chat turn (73-token prompt + 174-token reply) re-prefilled its whole transcript on turn 2 (`cached_tokens` 0). That floor prices the prefill split of a prompt-boundary snapshot; the finish-time save splits nothing (0.1-2 ms) and now ignores it. `PrefixCacheE2ETest.HybridTranscriptRestoreContinuesAtReplyEnd` gains the short-chat case.
- Batched decode served one row another row's banned-token list (#2019): the sampler kept ONE device copy of "the" list and re-uploaded it whenever the next row carried a different one, while the penalty stash held every row's pointer until the flush. A row that had closed its think block therefore read the in-think stop mask of a later row and could not sample `<|im_end|>`: on Qwen3.8-27B at 8 thinking streams 2-5 of 8 rows re-emitted `</think>` + their answer every ~100 tokens until the last thinker closed (replies 1130-1500 tokens; fixed 174-487, 0 of 8). One device copy per list now; `SamplerRowBansTest` pins it, `HybridBatchedDecodeTest.ThinkCloseRepeatsBatchedVsSolo` is the server-shaped repro.
- A forced think end (think budget) emits `"\n"` then `</think>`, the way the model closes on its own and the template renders a prior turn; the bare `</think>` re-tokenized one token off, so a budget-cut reply's KV was never reusable (Qwen3.8-27B: forced end at token 100 of 200 now re-tokenizes 200/200).
- Batched decode: every row's sampling state is a copy of the batch state, and the banned list and logit bias were only assigned when non-empty, so a row could inherit row 0's in-think stop mask or logit bias. Both are assigned unconditionally now.
- Chat templates: a parenthesised list `(a, b, c)` is a tuple, not its first element. The Qwen3.8 template's `reasoning_effort not in ('xhigh', 'medium', 'low')` warned `Unexpected reasoning effort low` on every low/medium request and let `high` pass; rendered prompts were unaffected. (#2016)

## [0.41.1] - 2026-09-14

### Fixed
- Sampling at temperature > 0 without a request `seed` drew every CUDA-graph decode step, and every request, from one fixed uniform (`42u`), so each uncertain step took the same non-top rank. Qwen3.8-27B-NVFP4-vllm, "hey babe!" at temperature 0.7: reasoning opened with JSON in 8/8 samples, 1/8 after; two identical requests no longer return byte-identical text. (#2013)

## [0.41.0] - 2026-09-13

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).
- Activation calibration records the per-channel second moment `E[x^2]` alongside `mean|x|` (file magic `IMPCAL01` -> `IMPCAL02`; older files still load, with the second moment absent). `imp-quantize --calib-weight sq` weights the AWQ search's error by it instead of by `(mean|x|/s)^2`, which is what the layer's output error calls for. Measured on Qwen3-0.6B BF16 -> NVFP4: PPL 28.1125 (`abs`) against 27.8039 (`sq`), 1.10 % at identical search cost, RTN baseline 29.7342. Default stays `abs` because that model is narrow GQA and the open case in roadmap item 6 is wide GQA.
- `speculative.factored_spare` (default off): the batched verify carries its drafted row as (g, k, delta) per head plus one conv tap instead of a second full recurrent slot, so the state pool stops carrying a duplicate. Qwen3.8-27B-NVFP4-vllm at `runtime.max_batch_size=32`, 32 streams: the slot-swapping form clamps to 18 slots with a 298-block KV pool and reads 1117/1105 tok/s, the factored form keeps 32 slots and 1429 blocks at 1761/1898 (with one draft per verify step, see Fixed). `degen_suite.py` 50/50. `docs/archive/plans/2026-09-12-factored-verify-spare.md`.
- `speculative.batch_verify` (default off): batched speculative verify on the GDN hybrid. Every decoding request forwards its last token plus one MTP draft in a single step; the 2-row recurrent state lands in a spare pool slot (one per batch slot, priced by the planner) and accept swaps slots instead of copying. Qwen3.8-27B-NVFP4-vllm, 8 unique greedy streams: 587-611 -> 704-767 tok/s, 15 streams 990-1057 -> 1099-1214; at 32 clients the spares do not fit (32 -> 18 slots, 1966 -> 1159). `docs/archive/plans/2026-09-11-batched-mtp-verify.md`.
### Changed
- Sparse decode attention scores a KV page by its key mean plus standard deviation instead of the Quest min/max corner bound (`attention.sparse_score_meanstd`, default on; `false` restores the bound). Same metadata layout, same arithmetic count. Qwen3.8-27B-NVFP4-vllm, NIAH at 5 depths x 81 908 / 126 908 tokens: 2/10 -> 10/10 at a 4096-token budget, 7/10 -> 10/10 at 8192, wall time neutral. `docs/archive/plans/2026-08-28-sparse-decode-attention.md`.
- Docker image build compiles through `ccache` in a BuildKit cache mount: cold 348 s, warm 10 s (comment edit) to 37 s (header with 12 includers plus one `.cu`), 595/595 compile calls cacheable. The build dir itself is still never cached.

### Fixed
- `speculative.factored_spare` no longer shrinks the MTP draft pool to one KV slot. The slot count keyed on the recurrent spare count, which the factored form sets to 0, so one request per batched verify step carried a draft. Qwen3.8-27B-NVFP4-vllm, 24 streams: 128 drafts over 127 verify steps -> 8030 over 410, 24.28 -> 33.85 tokens per step. The batched verify still loses to plain decode there (1455-1493 vs 1226-1265 tok/s); `docs/archive/plans/2026-09-12-factored-verify-spare.md`.
- SWA prefix-cache snapshots of a block-aligned prompt are saved one block short, so the restore can match them. The saver floored the full span while the restore caps at `(prompt - 1) / block_size` blocks and matches the stored length exactly, which made every aligned prompt save a snapshot it could never find again (the twin of the hybrid-path defect fixed in #1960). `GraphEligibility.EverySnapshotBoundaryFitsUnderTheRestoreCap`.
- Stop tokens are masked before sampling wherever a stop would have been suppressed: inside the think block while a budget can force `</think>`, and after the close until answer content appears. A suppressed `<|endoftext|>` used to stay in the context, and Qwen3.8-27B-NVFP4 at a near-tie then continued as a new document (`Human: ...`, empty `content`, `finish_reason` stop; `docs/audit/AUDIT_QWEN38_NVFP4.md` P3). Eager, conditional-graph, constrained-pipeline and n-gram-verify samplers; `EndToEndModelTest.InThinkStopMaskKeepsStopTokensOutOfTheContext` (17 x `<|im_end|>` before, `</think>` plus answer after).
- Non-streaming `reasoning_content` no longer carries `</think>` or `<think>` as text. After a budget-forced `</think>` the model may close once more on its own (`\n</think>\n9`, Qwen3.5-4B at `max_tokens` 48), and the last-close split kept the first marker inside the reasoning; `extract_reasoning` now drops markers inside the reasoning part, as the streaming splitter already did.

## [0.40.2] - 2026-09-11

### Fixed
- `/v1/models` (`max_model_len`, `meta.n_ctx_train`), `/props` and `/info` advertise a growable KV pool's ceiling instead of its current commit. Since `kv_cache.growable_initial_pct` defaulted to 25 (v0.40.0) Qwen3.8-27B-NVFP4 came up at 875 of 13264 blocks and advertised 14000 tokens (v0.39.0: 56976) while a 16860-token prompt was served after one growth; now 131072, the resolver's `max_seq_len`. `/health` `kv_capacity_tokens` still reports the commit, `kv_ceiling_blocks` the ceiling.
- `scripts/pre-commit.hook` runs a test module by absolute path: since #1982 it exec'd a bare `test-e2e`, and the gtest threadsafe death test `DeviceFaultSignalTest` re-execs argv[0] with `execv` (no PATH search) and failed every pre-commit that reached it.

## [0.40.1] - 2026-09-11

### Changed
- CI container jobs fetch apt packages from `azure.archive.ubuntu.com` with 5 retries and a 30 s timeout: `archive.ubuntu.com:80` was unreachable for 13 min on 2026-09-11 (run 34574274779), which turned `Build` red and stalled `PTX fallback` in `apt-get` before checkout. Six steps, same pins.

## [0.40.0] - 2026-09-11

### Changed
- Dependencies: CUTLASS v4.7.0 -> v4.7.1 (upstream fix for a kernel compilation failure with setmaxnreg in warp-specialized patterns; the ptxas note C7504 on `gemm_cutlass_grouped_3x.cu` still prints 8 times, it is not that failure), cpp-httplib v0.53.0 -> v0.54.1 (`parse_url` rejects bytes trailing an IPv6 host literal, Digest challenges without realm/nonce are rejected, `Server::CustomRoute()`). googletest v1.18.0, nlohmann/json v3.12.0, CUDA 13.3.1 images and all 9 action pins were already current.
- Local gates run once per tree: `make build` skips when `imp:test` already carries the tree fingerprint (label `imp.tree`, `scripts/build_image.sh`, 3.5 min per skipped build), the pre-commit hook runs only the test modules the staged diff reaches (full suite on core/include/build changes or `IMP_PRECOMMIT_FULL=1`), and the pre-push hook runs the paired A/B instead of the single-arm perf gate on kernel diffs. Measured before: a commit cost ~7 min and a push ~10 min for one tree.
- VRAM is committed on demand for the slot-shaped pools (`vram.lazy_commit`, default on): the SSM/GDN state slab reserves every slot at init and commits one per admitted sequence (scheduler admission gate), the engine arena commits as tenants take, so the Qwen3-VL tower lands on the first image instead of at load. The plan still charges every byte; the KV growth cap subtracts what lazy pools have charged but not committed (`vram_reserved_uncommitted_bytes`). Commits inside a reservation count as `planned_serving_commits()`, no longer as I2 violations. `kv_cache.growable_initial_pct` default 100 -> 25. Qwen3.8-27B-NVFP4 idle after warmup 30053 -> 25455 MiB, first image +0.9 s once, burst of 28 unchanged (`docs/internals/MEMORY.md` B0, lazy pools).

### Fixed
- `usage.prompt_tokens_details.cached_tokens` is present on a prefix-cache miss too (0, the OpenAI shape) on `/v1/chat/completions` and `/v1/completions`: a client probing once at startup read the absent field as "not reported" (#1980). `/tokenize` takes `prompt` (vLLM) as an alias of `content` (llama.cpp) instead of a 400 that made clients fall back to length estimates (#1980).

## [0.39.0] - 2026-09-10

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- `imp-quantize` says what an export cost: an `experimental:` provenance line at the start, a
  summary line and `quant_report.json` at the end (per tensor max relative error and MSE decoded
  from the written bytes, AWQ `err_rtn`/`err_best` per group) ([QUANTIZATION.md](docs/QUANTIZATION.md))
- `"speculative"` accepts `{"mtp_k": N}` on every chat dialect: a request picks its own MTP chain depth
  (0..the armed depth, else 400 naming the range), and a decline reaches the caller as
  `imp_spec_declined` on all three dialects (one shared key table) instead of one startup log line
- `/metrics` splits speculation by draft source: `imp_spec_mtp_*` against `imp_spec_ngram_*`
  (drafted, accepted, emitted, verify_steps, verify_wall_ms), so the head's acceptance rate is
  separable from the matcher's
- `HybridRestoreChainStateStaysClose` (test-e2e, GDN checkpoint): 30 chained recurrent-snapshot restores against a
  cold prefill of the same prompt, compared on the state slab per layer. 27B chain 0.337 vs 0.329 relative L2 for a
  cold prefill chunked at the same boundaries; two cold runs are bit-identical ([SETTLED.md](docs/audit/SETTLED.md))
- `kv_cache.block_size`: tokens per KV block as an operator key (0 = auto: 32 for `n_kv_heads <= 4`,
  else 16), refused at load outside multiples of 16 in [16, 256]; `imp-bench decode-attn` sweeps 16/32/64 and
  `tools/analysis/kv_block_size_ab.sh` A/Bs one binary against itself ([AUDIT_ARCH_2026 B-5](docs/archive/audit/AUDIT_ARCH_2026.md))
- KV pool residency probe at load: `KV cache: pool copy bandwidth N GB/s` (WARN below 500),
  `kv_pool_bandwidth_gbps` on `/health`, `imp_kv_pool_bandwidth_gbps` on `/metrics`; a 256 MiB resident
  pool reads 1287 GB/s, mapped pinned host memory 130-139 ([AUDIT_ARCH_2026 B-6](docs/archive/audit/AUDIT_ARCH_2026.md))
- `--max-images-per-request` (default 8) on every chat dialect, and the image decoder refuses a side
  above 16384 px before allocating; `--max-input-tokens` now holds on `/tokenize`, `/detokenize` and
  `count_tokens`, with a byte bound ahead of the merge walk ([AUDIT_ARCH_2026 F2-4, F2-9](docs/archive/audit/AUDIT_ARCH_2026.md))
- `runtime.think_answer_reserve` (default 256, was the compile-time `kMaxAnswerReserve`): tokens of `max_tokens`
  the think budget keeps for the answer, force-closing reasoning at `max_tokens - max(reserve, max_tokens/4)`.
  The CUDA-graph loop used the fraction alone (at `max_tokens` 4096: 2048 against the host rule's 3072)

### Changed

- Single-stream decode on native-NVFP4 hybrids drops 6 launches per GDN layer and 2 per attention layer
  (`gdn.m1_fused`: in_proj|gate|alpha|beta one launch, out-projection with the residual, conv in place, q|k|v
  one launch). Qwen3.8-27B-NVFP4 batch=1 spec-off 94.4 -> 99.5 tok/s (+5.1..6.0 %, 5/5) ([ROADMAP.md](docs/ROADMAP.md))
- Batched GDN decode drops three launches per layer: no residual save when the out-projection accumulates into
  the hidden buffer, kernel copies instead of memcpy nodes, and alpha+beta as one split-K FP16 launch
  (`gdn.alpha_beta_smallm`). Qwen3.8-27B-NVFP4 at 32 streams 1985.7 -> 2019.8 tok/s (+1.7 %, 3/3 pairs positive)
- The two absolute perf bars in the GPU suite take the best of eight measurement windows: single
  windows on this box drop out by up to 4x (46.12 to 200.82 us in one run), which failed
  `SmallMDenseTest.BenchDecodeShape` on two of three runs of an unrelated tree (#1971)
- The `[allow]` pins in `tools/filesize_thresholds.toml`, `tools/function_size_thresholds.toml` and
  `PINNED` in `tools/check_test_lanes.py` are ceilings: growth up to the next multiple of 25 above the pin
  and any shrink are a NOTE, only growth past that fails (exact two-way pins: 9 merge conflicts on 2026-09-09)
- `imp-quantize --calib` accepts the qwen3_5 family (Qwen3.5 / 3.8 / Qwen3-Next): offset-aware norm fold
  `(1 + g)/s - 1`, layer prefix read off the checkpoint, GDN sites as groups E and G; the 4 of 40960
  Qwen3.8-27B norm channels with a gain under 0.05 keep a clamped divisor ([QUANTIZATION.md](docs/QUANTIZATION.md))
- The `Sanitizers` lane keeps a ccache store of its own and drops the `compute_120f` PTX it cannot
  use (no GPU, device code is not sanitized; +53.1 % device-compile time per `Build`). It rebuilt
  every TU from scratch and was the workflow's critical path in 8 of 8 PR runs: 19 min median
- `clang-tidy` starts only on a changed `src/`|`tools/` `.cpp` (new `cpp` output on `Build`,
  fail-open like `code`) and restores the build cache read-only instead of re-uploading ~476 MB per
  run; it was adding ~2.6 min after `Build` to lint zero files on every `.cu`- or docs-only PR
- The NVFP4 loader enforces `quantization_config.ignore` instead of only parsing it: one inventory line reports the
  Linear slots and where the ignore entries landed (Qwen3.8-27B-NVFP4-vllm: 496 quantized, 0 unclassified; 170
  entries = 1 + 161 + 8), and an unclassified Linear or a missing `weight_global_scale` is refused ([QUANTIZATION.md](docs/QUANTIZATION.md))
- The fused-projection scale split (`qkv_proj`, `gate_up_proj`) requires provenance from `weight_map.cpp`, and every
  fused group is asserted after promotion (one tensor_scale, one plane per sibling); without it a sibling that
  merely failed to promote inherited the base's global scale and read 5.57 MB past its scale plane
- `gemm.nvfp4_lm_head=auto` says at load that it overrides the checkpoint's `ignore` entry for `lm_head`
- Fused QK-norm + RoPE (`qknorm_rope_fused`, one CTA per head x token) now serves batched decode rows (n <= 64,
  full-head norm weights) instead of n == 1 only: q-norm, k-norm and rope were three launches per layer at 32 streams.
  Qwen3-14B-NVFP4 32 streams +0.8/+0.7/-0.3%, Qwen3.8-27B +0.2/+0.2/+0.2%; batched rows share the single-stream numerics ([roadmap](docs/ROADMAP.md), #1957)
- `rope_forward`, `elementwise_add_store` and the FP8 KV write are PDL-registered (wait, then trigger) like the other
  decode-chain kernels: Qwen3.8-27B-NVFP4 at 32 streams +2.7/+0.4/+1.7% aggregate (3/3), Qwen3-14B neutral
  (+0.1/-0.1/-0.9%); the eager form (trigger before the wait, whole chain resident) measured -1..-5% and stays out ([roadmap](docs/ROADMAP.md), #1956)
- Batched-decode LM head at n <= 32 runs on the small-M mxf4nvf4 kernel with FP32 logits and a norm-fused activation
  quantize (`gemm.nvfp4_lm_head_smallm`, default on) instead of the CUTLASS 128-row tile: Qwen3-14B-NVFP4 at 32 streams
  +1.2/+2.2/+0.2%, Qwen3.8-27B +0.6/+0.4/+2.6% aggregate (3/3 each); isolated 437 MB LM head 314 us vs 365 in situ before ([roadmap](docs/ROADMAP.md), #1955)
- Small-M NVFP4 GEMM (batched decode M<=32) prefetches its weight ring before `griddepcontrol.wait` and triggers PDL
  dependents at CTA start; attention q|k|v run as one launch (`gemm_nvfp4_smallm_v2_multi_a4`). Qwen3-14B-NVFP4 at
  32 streams x 982-token prompts +3.0/+4.9/+1.4/+2.9% aggregate (4/4), ITL p50 9.0-9.3 -> 8.7-8.9 ms ([roadmap](docs/ROADMAP.md), #1954)
- FP8 paged decode attention (HD=128, `attention.paged_fp8_multitok=4`) groups the Q heads of a KV head per CTA on a
  16-lanes-per-row layout (each K/V row loaded and converted once): 32 x 1100 microbench 95.2 -> 56.4 us; Qwen3-14B-NVFP4 at 32
  streams x 982-token prompts +12.7..+13.9% (ITL p50 10.5 -> 8.7 ms), parity with vLLM 0.27.1 there, was 0.75x ([roadmap](docs/ROADMAP.md), #1953)
- `runtime.prefill_mixed_decode` (default on): while prompts prefill, the decoding requests ride the ragged prefill
  forward as one-row members (one batched paged-decode attention launch per layer), so a burst step runs no separate
  decode forward: Qwen3-14B-NVFP4 32 x ~1k-token burst +6.6..+7.8% aggregate, TTFT p50 -20..-23%, ITL max 141 -> 80 ms ([roadmap](docs/ROADMAP.md), #1952)
- `runtime.prefill_cap_fairness` (waiters per decoder, default 4, 0 = off): the prefill chunk cap under decode scales by
  W x waiting / decoding, so a burst no longer paces 30 waiters behind its first 2 finishers: Qwen3-14B-NVFP4 32 x ~1k-token
  burst +3.0..+4.2% aggregate at W=1, a further +1.9..+2.5% at W=4 (TTFT p50 -18..-23%, p90 -9%, ITL max 106 -> 139-147 ms); 31 streams + one 4.4k ingest unchanged ([roadmap](docs/ROADMAP.md), #1950, #1951)
- AUDIT_ARCH_2026 campaign closed: 24 dispatch rows (#1909-#1927, #1939-#1946), 0 open findings, every ID with a
  verdict in [SETTLED H](docs/audit/SETTLED.md); the P5 dispatch log names PRs, not branches ([AUDIT_ARCH_2026](docs/archive/audit/AUDIT_ARCH_2026.md), #1949)
- Prompts under `server.snapshot_min_prompt_tokens` (256) take no prefix-cache snapshot and no prefill split at the
  block boundary: 35-token prompt on Qwen3.8-27B-NVFP4, client TTFT floor 48 -> 35 ms, medians 63/54 -> 36/48 over
  2 x 12 waves; log timestamps carry milliseconds, the `/v1/completions` log line `ttft=` and `queue=` ([roadmap](docs/ROADMAP.md))
- The last async-loop burst of a request rearms the parked graph instead of recapturing (step cap clamped to
  the tokens left: 3 recaptures per 3 requests -> 0); `[spec-capture]` prices capture, instantiate and launch;
  the burst-boundary gap measured closed: 57 rearm boundaries at max ITL 12-13 ms vs a 10.7 ms step ([roadmap](docs/ROADMAP.md))
- `generation.lm_dequant_fp16` is `diagnostics.lm_dequant_fp16` (a bisect, never a serving knob); the
  `beta != 0` uncached GEMM fallback warns once when it starts dequantising a whole weight per token;
  the refuted MXFP4 attention family has its ledger row ([AUDIT_ARCH_2026 A2-9, A2-8, A1-9](docs/archive/audit/AUDIT_ARCH_2026.md))
- `IMP_DEVICE_LTO` CMake option, off: device link-time optimization measured neutral (paired decode 0.00 %,
  prefill -0.41 % over 5 pairs on Qwen3-8B-Q8_0) ([AUDIT_ARCH_2026 H-10](docs/archive/audit/AUDIT_ARCH_2026.md))
- `make verify-fast` runs the default-path FA2 prefill fixtures (~40 s more); `make test-quantize` round-trips
  Qwen3-0.6B through `imp-quantize`; DRY, mirostat and `logit_bias` have kernel tests; ten mutation anchors
  outside the kernel slice; a nightly libFuzzer job ([AUDIT_ARCH_2026 I-2, I-4, I-5, I-6, F2-6](docs/archive/audit/AUDIT_ARCH_2026.md))
- `--max-concurrent` admits on an atomic in-flight counter (the queue-depth read raced its own
  submit) and httplib's job queue is bounded at one pool's worth, so connections past it are closed
  at once instead of hanging without a timer ([AUDIT_ARCH_2026 E-2](docs/archive/audit/AUDIT_ARCH_2026.md))
- `/metrics`: `imp_endpoint_*` request counter and latency ladders labelled `endpoint`, `imp_model_loaded{model}`;
  an Anthropic `thinking` block whose signature does not match its text is a 400; `server.agent_scan_limit`
  (default 256) is the tool-request first-token hold ([AUDIT_ARCH_2026 E-4, E-7, E-8](docs/archive/audit/AUDIT_ARCH_2026.md))
- The KV-pressure graph demotion is no longer a latch: once a fifth of the pool is free again and
  StreamingLLM evicted nothing, graphs and the auto-arm come back (`imp_streaming_kv_auto_enables_total`
  keeps counting the arms; an eviction still pins it) ([AUDIT_ARCH_2026 C-3](docs/archive/audit/AUDIT_ARCH_2026.md))
- An aged request that cannot get its KV blocks holds the admission queue for that round instead of
  being passed by shorter requests that fit; `runtime.prefill_graph` resolves to off on quantized KV
  with one log line ([AUDIT_ARCH_2026 C-2, C-10](docs/archive/audit/AUDIT_ARCH_2026.md))
- KV block size auto = 16 for every model: the 2026-03-23 "32 when `n_kv_heads <= 4`" rule, measured for
  the first time, never won and lost 1.5-4.3 % tg128 on Qwen3.8-27B-NVFP4 (4 KV heads), the class it was
  meant for; Qwen3-8B-Q8_0 (8 heads) -0.0 to -1.8 % at 32 ([PERF_LOG](docs/audit/PERF_LOG.md))
- The split-K attention partials and the executor workspace are sized from the resolved KV block size
  instead of a replicated 16 ([AUDIT_ARCH_2026 B-7](docs/archive/audit/AUDIT_ARCH_2026.md))
- `kv_cache.growable` defaults to on, the pool grows before the prefix cache is reclaimed, and
  every growth is capped at free VRAM above the allocator headroom. Qwen3.8-27B-NVFP4, 8 sessions x
  3 turns x 3.8k tokens: turn-2 restores 4-6/8 -> 8/8, TTFT p50 6.3-7.3 -> 5.0-5.3 s, wall 9.8-10.2 -> 5.6-6.1 s ([ledger](docs/archive/ROADMAP_LEDGER_2026_09_28.md#lever-ledger))
- The per-request upload family (ragged prefill, graph-loop block tables, constrained pipeline, banned
  tokens, M-RoPE positions) is one pool sized at init; `make check-alloc-interpose` runs two phases and
  its serving-allocation pin drops 19 -> 1 (+3 once-per-process constrainer tables in the new phase) (#1939)
- MTP post-norm feed scratch allocated once at enable time instead of re-growing per feed while
  serving; `make check-alloc-interpose` phase A pins 0 serving allocations (#1940)

### Fixed

- Hybrid (GDN) greedy output depended on what else ran on the card: the conv1d prefill kernels committed
  the conv window from the last row's block while rows 0..K-2 read the previous one from the same buffer;
  the commit is its own launch now (Qwen3.8-27B-NVFP4, 160 tokens, GPU tenant: 3/39 perturbed, then 0/79).
- `JValue::obj` held `std::vector<std::pair<std::string, JValue>>`, a complete type with an
  incomplete member, which is not what makes `vector<JValue>` legal. clang rejects it at the
  defaulted constructor, so no clang build of the tree got past `json_util.cpp` (#1975)

- A tool whose `parameters` schema carries a JSON number between `INT64_MAX` and `UINT64_MAX`
  (`9223372036854775808` survives the request roundtrip as an integer) made the template renderer
  throw `std::out_of_range` out of `std::stoll`; it now renders as a double (#1973)

- A GBNF grammar whose repetition bound is past `INT_MAX` answered 500 `{"message":"stoi"}` instead
  of a 400: `std::stoi` threw before the `kMaxRepeat` check ran. Now 400 "repetition bound over 1024
  (at offset 31)". Found by the first nightly libFuzzer run that built (#1972)

- NVFP4 checkpoints with both a `recipe.yaml` and a `quantization_config` read their ignore list
  from the recipe's patterns instead of the expanded names in `config.json` (4 vs 222 on
  Gemma-4-26B-A4B-it-NVFP4): the 30 routers arrived unclassified and the load was refused (#1970)
- The nightly libFuzzer job never fuzzed: no ninja, no nvcc for `project(... CUDA)`, libstdc++ 12
  against the tree's C++23. `IMP_FUZZERS_CPU_ONLY=ON` builds three parser targets without CUDA on
  Ubuntu 26.04: 718969 / 124308 / 271836 executions in 20 s per target (#1969)
- CI change detection ran `git` before the step that marks the checkout a safe directory, so its
  `git cat-file` died on the ownership refusal and the fail-open returned `code=true` every run:
  the docs-only skip had never once fired, and a fall-open now says so with a `::warning::`
- `speculative.batch_rr` no longer requires `speculative.ngram`, the key the measured MTP recipe sets
  to false, at either gate (the scheduler branch and the #1003 pipeline yield that reaches it):
  round-robin batched verify was off on every dense model running MTP alone
- The 512 MiB NVFP4 dequant cap no longer counts the LM head, which never takes the M > 1 dequant
  fallback it guards: 2425 MiB against a 170 MiB largest eligible plane on Qwen3.8-27B-NVFP4
- `kv_cache.dtype=fp8` on a head_dim != 128 model logs the fast-kernel miss at init; the FP8 four-token
  and GQA-lane decode kernels are head_dim-128 instances and the pin silently bought the scalar path
- `imp-cli` and embedded `src/api` callers get the think budget on prompt-injected `<think>` templates:
  `add_request` seeded `in_think_block` but never `started_in_think`, so the recount saw 0 reasoning tokens.
  imp-server already seeded both (`build_imp_request_`, #784) and is unaffected
- Budget exhaustion is reported on the wire: `imp_finish_detail: "reasoning_budget_exhausted"` (OpenAI choice +
  final chunk, Anthropic response + `message_delta`), `reasoning_tokens` in `usage` on the non-streaming and
  Anthropic paths, `imp_requests_reasoning_exhausted_total` on `/metrics`; `finish_reason`/`stop_reason` unchanged
- The prefix-cache E2E test's "cold" arms were not cold: `imp_context_reset()` only evicts while a C-API request is
  live, and the test drives the engine directly, so two of its three arms compared one restore against another
  instead of against a fresh prefill ([tests/test_prefix_cache_e2e.cpp](tests/test_prefix_cache_e2e.cpp))
- `runtime.max_batch_size` is clamped to the largest batch the memory plan fits when the SSM/GDN state is the overrun,
  instead of the live-pass fallback that never charged it: Qwen3.8-27B-NVFP4 at 64 slots put 5088 MiB of state past the
  headroom, KV pool probe 528 GB/s (spilled); now `clamped 64 -> 41`, probe 1621 GB/s ([MEMORY.md D14](docs/internals/MEMORY.md))
- Recurrent and KV pools are reported and charged: the plan report ends with `ceiling: recurrent N seqs, KV M seqs at
  max_seq_len L`, WARNs when `M < N`, charges `server.recurrent_snapshot_mb` (256 MiB, previously taken after the pool was
  sized), and both SSM byte formulas are one header (4968 charged vs 5088 taken at 64 slots) ([MEMORY.md D15](docs/internals/MEMORY.md))
- Loud instead of silent: >90 % KV pressure on FP8/NVFP4 KV warns that StreamingLLM has no valve there (it declined with
  no log), a refused SSM/GDN pool names bytes/slots/layers/free and the lever and no longer retries past the headroom-aware
  allocator, and a hybrid whose state pool fails now refuses to start instead of serving garbage ([MEMORY.md D15](docs/internals/MEMORY.md))
- Small-M NVFP4 GEMM (`gemm_nvfp4_smallm_v2`, M <= 32): the #1954 weight prefetch raced its stage barrier on
  multi-wave grids (gate|up sibling launch, 544 CTAs), a 24-token prefill differed per run and `runtime.deterministic`
  did not hold (isolated 126 of 200 launches bit-different, now 0; gate `NvFP4SmallMV2Test.RepeatedLaunchesBitwiseStable`) (#1958)
- Parsers, round two: the warm weight cache bounds-checks every record index (an out-of-table `data_alloc`
  became a device pointer), SentencePiece lengths no longer wrap a pointer sum, Jinja caps macro depth (256) and
  loop iterations (2^20), `config.json` dims have ceilings ([AUDIT_ARCH_2026 F1-3, F1-8, F1-9, F1-10](docs/archive/audit/AUDIT_ARCH_2026.md))
- Hybrid prefix caching: a recurrent-state snapshot was dropped silently whenever every device
  slab was held by an in-flight restore; it now lands in the host tier. Qwen3.8-27B, 8 sessions x 3
  turns x 3.8k tokens: turn-2 hits at the turn-1 boundary 0/8 -> 6/8, TTFT p50 6.8 -> 4.6 s ([ledger](docs/archive/ROADMAP_LEDGER_2026_09_28.md#lever-ledger))

## [0.38.0] - 2026-09-07

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- `make verify-ab`: paired perf gate against `origin/main` (`scripts/verify_ab.sh`), red
  at a mean paired tg128 delta below -2 %; a planted -2.93 % regression read -1.05 % on the
  single-arm gate. Pre-push runs it on measured paths; pin-age warning at 90 days (#1918)
- `docs/archive/audit/AUDIT_ARCH_2026.md`: read-only architecture audit at `ef664dd8`, 113
  findings, 3 S0 + 9 S1 after the falsification pass, 15-item dispatch queue. No source change
- `tools/check_function_size.py`: per-function body gate (warn >200, hard >500 code LOC),
  `[allow]` with a reason; 12 bodies over the line, all listed
  ([`docs/audit/AUDIT_FILESIZE.md`](docs/audit/AUDIT_FILESIZE.md))
- `tools/check_config_keys.py` and `tools/check_changelog_form.py` join the `docs` gate:
  every bound `imp.conf` key is in `imp.conf.example` (31 of 223 were not) and every
  `[Unreleased]` entry is at most 3 lines (AUDIT_ARCH_2026 dispatch #13, J-2 / J-8, #1919)
- `BatchInvarianceTest`: teacher-forced M=1 vs M=32, the first instrument reaching the
  batched-decode-only path. Qwen3-14B-NVFP4: 7 of 64 greedy tokens differ, mean NLL 3.4403 ->
  3.4889 ([`PERF.md`](docs/PERF.md) "Batch invariance"; dispatch #12, D-2, #1924)
- fp64 dequant goldens for the six GGUF formats that had none (Q4_1, Q5_0, Q5_1, Q2_K, Q3_K,
  Q8_K) plus dp4a GEMV goldens for Q2_K and Q3_K; a two-way gate fails if `dequant_gpu` ever
  serves a format with no reference (dispatch #12, D-5, #1924)
- `THIRD_PARTY_LICENSES.md`: the Apache-2.0 text and SageAttention notice behind
  `src/compute/nvfp4_quant_hw.cu`, shipped in the image at `/usr/share/doc/imp/`, OCI label
  `MIT AND Apache-2.0`, `check-release.sh` gates all of it (AUDIT_ARCH_2026 dispatch #9, H-7, #1920)

### Changed

- Roadmap Open 8 "no audio" is now stated as blocked on a checkpoint rather than on work: the only
  audio tensor in any local model is Gemma-4-12B-NVFP4's 640 -> 3840 `embed_audio` projection, and
  its `audio_config` declares no encoder (`architectures: null`). Evidence in `LIMITATIONS.md`
- `nsys_gap_attribution.py` anchors `--window` on the first kernel (the weight upload runs as
  memcpy ~11 s before it, so every window was shifted) and prints a launch census per decode step;
  roadmap Open 1 re-priced from ~8 % to ~2 % headroom on that measurement (#1928)
- Everything the build downloads names the bytes it expects: base images carry an `@sha256:`
  digest, the CMake installer and `git-clang-format` (now a commit, not `release/18.x`) a
  `sha256sum -c`, pip a hash-pinned lock file; 9 planted mutants red (H-6, #1927)
- Third-party pins are commits, not mutable refs: the four `cmake/imp-deps.cmake` deps carry the SHA
  the build fetches, all 35 workflow `uses:` are 40-hex pinned, and `check_dep_pins.sh` fails on an
  upstream re-tag or an unpinned action (5 planted mutants red) (AUDIT_ARCH_2026 H-8 pin half, #1926)
- `moe.mr_nr` swept and left at 8: 16 and 32 are measured losses (-0.96 %, -5.15 % tg128 on
  Qwen3-Coder-30B-A3B-FP4) and are now settled; 4 led 8 of 9 paired runs but by less than this
  host's noise floor. Comment carries the numbers so the sweep is not repeated (#1925)
- NVFP4 K-par decode GEMVs drop their 12-CTA `__launch_bounds__` term (ptxas 40 -> 42 registers): tg128 Qwen3-8B-Q8_0
  +1.9 %, Qwen3-14B-NVFP4 +0.7 %, @32 Qwen3.8-27B +1.1 % (3/3 each); the single-sequence GDN scan runs the SPLIT=2 instance
  (+0.15 %, no spill); the batched LM-head GEMV is PDL-registered (@32 +0.8 %, 2/3) (dispatch #11, A2-2 / A2-3, #1923)
- Every paged decode kernel calls `pdl_trigger()` after its KV walk (24 kernels; measured neutral,
  @32 -0.3 % and M=1 -0.02 % on Qwen3.8-27B); `activation_pdl_register()` deleted (dispatch #11, A2-5, #1923)
- `CLAUDE.md` tree and `AGENTS.md` deduplicated against the skills and each other: root 1997 -> 1539
  tokens of the 2000 budget, one GPU-free criterion instead of three, 66 em dashes -> 0; an L3
  `verified:` header more than 14 days behind the file's last commit is now a `docs` gate error (#1921)
- Four dependency-free headers (`pdl.h`, `pdl_device.cuh`, `process_diag.h`, `graph_diag.h`) live in
  `src/core/`, `storage_planner` in `src/exec/`, and `GraphExecutor::runtime_config()` is `dispatch_policy()`
  (143 sites). Backward layer includes 88 -> 24, pinned by `tools/check_layering.py` (dispatch #14, G-1 / G-2, #1922)
- Six writer-less `Overrides::Gemma4` flags and their arms are gone (`GEMMA4_GGML` prefill,
  FP32 attention-out, FP32 expert-down scatter and its scratch, `Gemma4NoGraphs`, two more);
  the per-load JSON `overrides` object goes with them, -570 lines (dispatch #15, G-7 / G-12, #1917)
- `batching_engine.h` no longer includes `runtime/engine.h`: an `engine.h` edit rebuilds
  39 TUs in 33 s instead of 49 in 48 s (`make dev`, two runs each)
- The `GraphExecutor::run_attention` split is refused on measurement: the `src/exec/` TU floor
  is ~5 s, the 1279-LOC body is worth ~1.5 s ([`docs/audit/AUDIT_FILESIZE.md`](docs/audit/AUDIT_FILESIZE.md))
- `imp-cli` `main()` 737 -> 233 code LOC (`tools/imp-cli/mode_{bench,interactive,oneshot}.cpp`)
  and `handle_completions()` 593 -> 240 (`CompletionCtx`), both move-verbatim, both leave `[allow]`
- The file-size gate charges a textually `#include`d `.cu` to its includer: `executor_attention.cu`
  is 1279 code LOC as a TU, not 542; `[allow]`-pinned, `--selftest` covers the merge (#1905)
- `docs/ROADMAP.md` is one `Open` and one `Closed` ledger, 91.5 -> 41.0 KB; the measurement
  narrative moved verbatim to `docs/archive/plans/2026-09-04-lever-ledger-detail.md`
- `docs/plans/` and `docs/audit/` carry an index each; 9 of 12 plans close with a
  `## ROADMAP CLOSED` block, the docs-rewrite open questions are closed
- Doc drift pack (AUDIT_ARCH_2026 dispatch #13, #1919): `imp.conf.example` lists all 223 keys,
  `IMP_WORKER_TIMING` is `diagnostics.worker_timing`, `docs/performance.md` is archived,
  `docs_lint.py` derives the layer from the path; 16 stale claims corrected (SETTLED section H)

### Fixed

- imp-server released the weight-file pages after upload instead of holding the whole checkpoint
  resident for its lifetime. Qwen3.8-27B-NVFP4-vllm host RSS 21.53 -> 4.04 GiB (file-backed
  18.48 -> 0.98 GiB); paired A/B against main: decode +0.04 %, prefill -0.50 % (#1934)
- The degeneration gate in `scripts/verify.sh` judged eleven tokens of every run and called them
  "the last 32": imp-cli caps its `[tok=]` markers at ten decode steps. New `--token-trace` lifts
  the cap and the gate uses it, so a repetition loop starting at step 11 is now visible (#1933)
- Degeneration thresholds recalibrated against real streams and put under a CPU-lane guard
  (`guard_degen_thresholds`). The flat "3-gram more than 3 times" failed a correct list answer;
  a 10-token phrase on a loop passed. `make verify` is green again, red since 2026-08-27 (#1933)
- The GGUF loader names what it skipped, grouped by tensor-name family, instead of one DEBUG line
  per tensor that is invisible at the default log level. Same report the SafeTensors side got in
  #1929 (#1932)
- A dense `blk.N.ffn_{gate,up,down}.bias` is left unassigned instead of being written into the
  weight slot, which a plain assignment would have clobbered. The neighbouring `attn_*` and
  `_exps` arms already tested the suffix; these three did not (#1932)
- A `rope_scaling.type` this loader does not implement warns and is flagged on `ModelConfig`
  instead of loading silently unscaled while reporting the declared context window. `default` and
  `none` stay silent, since falling through is what they mean (#1932)
- `/v1/messages` refuses a `system` field it cannot fold instead of dropping the whole system
  prompt and answering without it. A bare object, a number and an array holding a non-text block
  all reached the model before; a leading `role: "system"` message is folded the same way (#1931)
- `/v1/responses` carries `text.format` `regex` and `grammar`, which already worked on
  `/v1/chat/completions`. The transform mapped only `json_object` and `json_schema`, so the same
  request was constrained on one endpoint and free text at 200 on the other (#1930)
- A `text.format` or `tool_choice` shape `/v1/responses` cannot map is a `400` naming it, not a
  deleted field. `{"type":"allowed_tools","mode":"required"}` (the Agents SDK shape) fell back to
  `auto`, so a caller demanding a tool call got a fluent answer with none (#1930)
- A dropped modality is named, not counted: `WeightMap` splits `skipped` into vision / audio /
  MTP / unrecognised and an `audio_config` object warns at load. Gemma-4-12B-NVFP4 lost 1 audio
  and 10 vision-embedder tensors as "skipped 11" (roadmap Open 8)
- `/v1/messages` refuses a content block it cannot read (`document`, an audio block, an image
  with a non-base64/url source), at both levels including inside `tool_result`, instead of
  deleting it in the Anthropic-to-OpenAI transform. The other two dialects already refused
- A `tool_result` image the transform could not convert still put "[1 image(s) ... follow]" in
  the prompt, asserting an input the model never received. The marker now counts what was
  actually re-homed (#1006's own test still green)
- Q3_K read the wrong high-bit plane in both its dequant kernel and its dp4a GEMV (mask byte
  `i % 32` bit `i / 32`, not byte `i / 8` bit `i % 8`): about half of every Q3_K weight was off
  by 4 scale steps, max rel error 4.0 vs the ggml reference (dispatch #12, D-5, #1924)
- The dp4a GEMV family's max-L1 carveout, dropped with its PDL registration in #1833, is back
  (`gemv_dp4a_set_l1_carveout()`): Qwen3-8B-Q8_0 decode on the source-precision path
  (`diagnostics.no_nvfp4_decode_cache`) 145.3 -> 157.3 tok/s, +8.2 % paired 3/3 (dispatch #11, A1-3 / A2-1, #1923)
- Config precedence and dead flags (dispatch #15, #1917): `--max-seq-len` wins over
  `runtime.max_seq_len`; `imp_context_create` refuses the 5 non-KV `ImpDType` values; a Q8_1
  weight tensor is refused at parse; all 23 `ImpError` entry points guarded (`tools/check_api_guard.py`)
- GEMM registry cut to its 10 produced keys; the 9 dead registrations, the pre-Hopper split-K
  arms, the scalar Q4_K MoE prefill and two dead exports go (-2645 lines); `kv_cache.dtype=mxfp4`
  on a head_dim-96 model is refused at init, not mid-decode (dispatch #8, #1916)
- Serving signals (dispatch #7, #1915): KV exhaustion ends `finish_reason: "capacity"` (503),
  `imp_queue_time_seconds` ends at the first batch, `imp_queue_waiting` / `imp_queue_running`
  gauges, `usage.completion_tokens_details.imp_spec_*` on every dialect, `/v1/responses` bridges `speculative`
- Per-request LoRA (dispatch #6, #1914): the prefix cache is keyed by adapter, the worker switches
  adapters at admission once nothing is in flight, a shape mismatch is refused at load
  (`IMP_ERROR_INVALID_MODEL`); `docs/LIMITATIONS.md` states the one-adapter-at-a-time contract
- A CUDA device fault is a host signal (dispatch #5, #1913): forward and the sampler syncs throw,
  the request answers 500 `engine_faulted`, `/health` and `/ready` report it, later requests are refused
- The request `model` field is a name, never a path (dispatch #3, #1912): a basename in
  `--models-dir` or an HF-cache id, else 404; `GET /ready`; the `--max-concurrent` guard answers
  503 within 250 ms during a swap; SIGTERM drains in-flight generations (`stop_grace_period: 75s`)
- Four gates that gated nothing (dispatch #4, #1911): greedy locks, degeneration, prefix-cache and
  parity suites run from `make test-e2e`; `make verify` is green again; every Makefile
  `--gtest_filter` is pinned (one ran "0 tests, PASSED"); `check_function_size.py` counts brace depth
- GGUF and mmproj parsers refuse `n_dims > 4` (a stack write), an oversized `block_count`, an
  out-of-vocab `bos_token_id` and a truncated shard; the vision parser fork is gone; `fuzz_gguf` +
  `fuzz_mmproj` bring the fuzzed parsers to 8 of 10 (dispatch #2, #1910)
- Seven lazy device statics re-arm across an engine teardown, one a device use-after-free on
  `logit_bias` after a model swap; `tools/check_static_reset.py` gates the convention (25/38 TUs),
  `SamplingTest.*RearmsAfterStaticReset` pins it (dispatch #1, #1909)
- The Q8_0 IMMA prefill planes are charged to the planner (`imma_plane_bytes`, `--mem-report`
  `imma_q8_planes`): cold Qwen3-8B-Q8_0 c=1 124.8 -> 289.6 tok/s, c=32 2375.3 -> 4568.5; the
  ~3.9 GiB "library reserve" of `docs/internals/MEMORY.md` was mostly this cache, real claim 763 MiB (#1899)
- The same planes are freed on engine teardown (`cuda_static_reset` hooks), so a second model in
  one process no longer pays for the first or risks its recycled pointers; `EngineRelaunchTest` (#1899)
- The `$HOME/.cache/imp` bind-mount the docs recommended was never writable for container uid
  1001; `imp.conf.example` and `docs/LIMITATIONS.md` point at the named volume `imp-cache` (#1899)
- The `decode-pipeline` gate log printed `ssm_ok=1` on the GDN / Mamba2 hybrids that gate refuses
  (AUDIT_ARCH_2026 C-7, dispatch #13, #1919)

## [0.37.0] - 2026-09-04

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- Serving KPI harness `tools/analysis/serving_kpi.py`: TTFT / TPOT / ITL / E2E at p50-p99,
  goodput against an SLO pair, queue wait, KV and prefix-cache rates, J per 1k output tokens.
  Definitions in `docs/internals/BENCHMARKING.md`, tables in `docs/PERF.md` (#1896)
- `/metrics`: `imp_streaming_kv_auto_enables_total`, `imp_prefix_cache_evictions_total`,
  `imp_decode_batch_last_rows` (#1896)

### Fixed

- GGUF batched decode read the whole Q*_K source per 2..32-row step; rows now read the NVFP4
  overlay through the small-M GEMM. Qwen3-8B-Q8_0 c=8 770.4 -> 1496.1, c=32 2648.3 -> 4715.1
  output tok/s, c=1 flat; tables in `docs/PERF.md`, the spill lottery in `docs/LIMITATIONS.md` (#1897)
- `/metrics` latency histograms are fed by every generation path (`/v1/completions` observed none
  of TTFT / ITL / queue / duration); the non-stream chat timeout counts in
  `imp_requests_timed_out_total`. Gate: `tests/test_server_metrics.py` (#1896)

### Changed

- Streaming TTFT: the reasoning scan releases the first tokens once the first word proves no
  `<think>` is coming (the hold stays on tool requests). Qwen3.8-27B-NVFP4 client-side TTFT
  97-105 -> 32-62 ms (27-token prompt), 195-229 -> 130-146 ms (1116 tokens) (#1894)
- The conditional decode loop patches its parked exec with `cudaGraphExecUpdate` instead of
  instantiating per request: 31 of 34 setups in 0.1 ms instead of 5.9 ms, wall per 48-token
  request 545 -> 532 ms median on Qwen3.8-27B-NVFP4, greedy output identical (#1895)
## [0.36.0] - 2026-09-03

### Changed

- Web UI at `GET /`: requests `stream_options.include_usage` and shows the
  server's counts (prompt / cached / reasoning tokens, context fill against
  `max_model_len`); model picker over `/v1/models` (an unloaded entry is swapped
  in by the request); system prompt; `finish_reason: length` and a stream that
  ends without one become a note on the turn; per-turn tok/s, TTFT and wall;
  copy / regenerate / new chat; Esc stops; parameters persist; a mid-stream
  failure keeps the partial answer; the page waits for a model-less or still
  loading server instead of declaring it offline. Still one file, no build
  step. GPU-less dev harness `tools/imp-server/webui/dev/` (streaming mock +
  Playwright driver, 10 scenarios green) (#1890)
- README quickstart as four numbered steps with a screenshot of the UI
  (`docs/webui.png`, captured against the dev mock) (#1892)
- Web UI visual pass: the inter-token pulse moves out of the sidebar to full
  width above the composer with a live tok/s readout, new bars land bright and
  cool over 700 ms; one spark motif for wordmark, role marker and status;
  glass composer, code blocks with a language header and Copy, sentence-case
  labels, `prefers-reduced-motion` honoured. Same 10 scenarios green (#1891)

## [0.35.0] - 2026-09-03

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- OpenTelemetry trace export for imp-server (`server.otlp_endpoint`, OTLP/HTTP
  JSON, off by default): one SERVER span per generation with queue / prefill /
  decode children, joined to the caller's W3C `traceparent`; `/metrics` gains
  `imp_otlp_*` counters. Roadmap gap 8 closed (#1855, Jaeger follow-ups #1856)
- Recurrent-snapshot host tier for hybrid prefix caching
  (`server.recurrent_snapshot_host_mb`, default 2048): Qwen3.8-27B-NVFP4,
  8 sessions x 3 turns, turn-2 TTFT 324/322 -> 163/145 ms (#1854)
- `ignore_eos` (vLLM-compatible) on `/v1/completions` and
  `/v1/chat/completions`; `tools/analysis/burst_stream_client.py` (TTFT / ITL /
  gaps per wave) and `tools/analysis/prefill_cap_conc_ab.sh` (#1871)
- Cross-engine serving harness `tools/analysis/vllm_conc_ab.sh` (one client,
  alternating fresh servers): Qwen3.8-27B-NVFP4-vllm leads vLLM 0.27.1 by
  +24.9% at 32 streams, +15.6% at 8, +75.5% at 32 with 1082-token prompts;
  roadmap item 0 closed. Dense counter-probe Qwen3-14B-NVFP4: +7.9% at 8,
  -7.6% at 32 before the FP8 kernels below (#1869, #1872)
- F16 paged decode attention (every GGUF without an FP8 hint: Llama, Mistral,
  Gemma, Phi) with four tokens per warp iteration and up to four Q heads per
  CTA (`attention.paged_f16_multitok`): 32 streams x 1000-token prompts,
  Llama-3.2-3B-Q8_0 1623.9 -> 2407.6 tok/s (+48.3%), Phi-4 with FP16 KV
  1099.1 -> 1812.0 (+64.9%), gemma-3-12b 218.4 -> 252.8 (+15.8%) (#1880)
- The same F16 kernel on the split-K route (single stream, long context):
  Llama-3.2-3B-Q8_0 tg128 8k 366.2 -> 422.3 tok/s (+15.3%), 32k 183.1 -> 237.2
  (+29.5%), 64k 110.8 -> 153.1 (+38.1%); gemma-3-12b (HD=256) flat (#1882)
- NVFP4 paged decode attention with four tokens per warp iteration and a
  4-CTAs-per-SM split-K target: Qwen3.8-27B-NVFP4 single stream 8k +2.0%,
  32k +6.6%, 64k +14.1% (#1876)
- NVFP4 decode groups Q heads per CTA so each K/V row is converted once
  (`attention_paged_nvfp4_multitok_gqa.cu`): Qwen3.8-27B single stream 32k
  +3.0%, 64k +4.2%, 32 streams +1.1% (#1886); group scale applied once per
  (token, head) after a half2 FMA dot: 32k +1.6%, 64k +3.2% on top (#1887)
- FP8 paged decode attention (HD=128) with four tokens per warp iteration
  (`attention.paged_fp8_multitok`): Qwen3-14B-NVFP4 at 32 streams x 982-token
  prompts 1487.2 -> 1862.4 tok/s (+25.2%), 38-token prompts +13.9% (#1872);
  e4m3 converted in pairs (`cvt e4m3x2 -> f16x2`): 982-token prompts +3.4%
  on top, the dense 32-stream row vs vLLM flips to imp +3.4% (#1874)
- Long-prompt bursts on the GDN hybrid: the prefill budget charges ragged
  members their real rows and the ragged forward runs the chunk-parallel GDN
  scan per member; Qwen3.8-27B-NVFP4, 32 x 1094-token prompts 943.7 -> 1058.0
  tok/s (+12.1%), TTFT p90 5027 -> 3854 ms, ITL p95 46.2 -> 19.9 ms (#1871)
- Causal FA2 CTAs run the heaviest q-tile first (`attention.fa2_heavy_first`,
  default on) (#1865); conv1d decode reads the 4-tap state as one float4
  (#1866); repetition / frequency / presence penalties walk the token history
  instead of the vocabulary, +2.3% at 32 streams (#1867)

### Changed

- F16 KV decode at concurrency no longer takes the cluster (DSMEM) GQA route
  (2133 vs 318 us per launch at 32 x 1100; gemma-3-12b at 32 streams 186.4 ->
  229.9 tok/s, +23.3%) (#1877); the kernel, `src/runtime/cluster_launch.h` and
  its test are removed, `attention_paged.cu` 1216 -> 1032 code LOC (#1878)
- The unit lane (`ctest -L unit`) has no skips: prefix-cache and per-layer KV
  accounting run on CPU in CI (62 GPU-lane skips -> 0), one rule instead of an
  allowlist (#1860, #1861, #1862, #1863, #1864)
- Static gates mutation-tested: five tools that did not catch what they gate
  are fixed (#1858); the mutation harness had four dead anchors and a score
  blind to its own survivors (#1859); all 13 skills rewritten to the no-prose
  form (#1857)

### Fixed
- `scripts/test_server.sh` passed `--add-host` after the image name, so the
  server stage ran `imp-server --add-host=...`, printed its help and exited
  (every `make test-server` since #1855); `make test-spec-fidelity` skipped
  on a deleted checkpoint path (`Qwen3.8-27B-NVFP4` -> `-vllm`, same default in `test_real_checkpoints.cpp` and the Makefile target); the `ignore_eos` battery control moves to the chat endpoint, a raw-prompt completion can run past `max_tokens` without an EOS. Both are
  release-gate-only fixes (#1889)

- KV-pressure heuristic counted only the free list against the blocks live
  sequences hold, so a pool one third full of reclaimable prefix-cache blocks
  read as ">90% full", auto-enabled StreamingLLM and demoted CUDA graphs
  one-way: every wave after the first ran eager (Llama-3.2-3B-Q8_0, 32 x
  1000-token streams: 2387 -> 1443-1485 tok/s). Free + reclaimable now
  compares against the pool; the same server holds 2393-2451 on every wave (#1879)
- `imp-cli --bench` pinned `max_seq_len` to pp + tg + 256, which left an F16
  KV cache under 10% free at pp >= ~2.3k and the run printed 0 tok/s
  (StreamingLLM valve on the bench's own prompt); headroom is now
  max(256, 12.5%), the pp512 gate shape stays at 896 tokens (#1883)

## [0.34.0] - 2026-09-02

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- GDN chunk-parallel scan, state-feeding GEMMs on 3xFP16 `mma.sync`
  m16n8k16 instead of 3xTF32 (both kernels), Y_A on plain tf32, operand
  splits hoisted out of the n-tile loops, kernel 2 staging as a swizzled
  tile. pp4096 vs #1851 (alternating pairs): Qwen3.8-27B factor kernel
  312/311 -> 244/248 ms, state pass 329/328 -> 268/268 ms, e2e 11187/11179
  -> 11730/11740 tok/s; Qwen3.6-35B 132/132 -> 105/104 and 102/102 -> 83/82
  ms, 29487/29394 -> 30990/30403 tok/s. Unit-test state diff vs the fused
  kernel 9.5e-7 -> 1.3e-6; the divergence the GDN blocks add on a real prompt
  is median 0 (`layer_ab_diff.py`), the same class as fused -> #1851.
  Refuted on the way (ncu: both kernels were TF32-rate bound): kernel 2 at
  two CTAs per SM (flat), u_eff on plain tf32 (state diff 1e-4); ledger row
  in `docs/ROADMAP.md`

- GDN chunk-parallel scan, state pass at 8 warps with register-pipelined
  factor staging, strip sized per head count under an L2 cap
  (`gdn.chunkpar_strip`, 0 = auto), XOR-swizzled kernel-1 shared tiles;
  kernel 2 split into `gdn_scan_chunkpar_pass.cu`. pp4096 vs #1850
  (alternating pairs): Qwen3.8-27B state pass 483/493 -> 337/336 ms, factor
  kernel 370/377 -> 324/323 ms, e2e 10002/10008 -> 10962/10813 tok/s;
  Qwen3.6-35B 152 -> 103 / 152 -> 133 ms, 27073/26701 -> 28513/27655 tok/s;
  deterministic PPL 4.6273 unchanged; ledger row in `docs/ROADMAP.md`

- GDN chunk-parallel scan, blockwise triangular solve: 16-row diagonal
  blocks per thread in registers, off-diagonal updates as 3xTF32 `mma.sync`,
  8 barriers per chunk instead of 128. Qwen3.6-35B scan kernel class -71%
  pp512 / -79% pp4096 vs the fused scan (-19% / -23% vs #1849), e2e pp4096
  12.9k -> 27.0k tok/s; Qwen3.8-27B deterministic PPL 4.6273 (fused
  4.6283); ledger row in `docs/ROADMAP.md` (#1850)

- GDN chunk-parallel scan, factor kernel on tensor cores: Gram matrices and
  the P@W / P@U_A products as 3xTF32 `mma.sync`, float4 row loads, parallel
  decay/beta. Qwen3.6-35B scan kernel class -64% pp512 / -74% pp4096 vs the
  fused scan (-24% / -27% vs #1848), e2e pp4096 12.7k -> 24.9k tok/s;
  Qwen3.8-27B deterministic PPL 4.6283 -> 4.6148; ledger row in
  `docs/ROADMAP.md` (#1849)

- GDN chunk-parallel scan, state pass on tensor cores: the three per-chunk
  GEMMs run as `mma.sync` tf32 (3xTF32 on the two that feed the carried
  state). Qwen3.6-35B scan kernel class -53% pp512 / -65% pp4096 vs the
  fused scan (-31% / -31% vs #1847), e2e pp4096 12.5k -> 21.5k tok/s,
  deterministic PPL 6.8216 -> 6.8122; ledger row in `docs/ROADMAP.md` (#1848)

- Chunk-parallel GDN prefill scan (`gdn.chunkpar_scan`, default on): the
  recurrent scan ran 32 CTAs sequentially over all tokens and was 42% of the
  hybrid pp512 wall. Qwen3.6-35B: scan kernel class -32% pp512 / -47% pp4096,
  e2e +15/+21% pp512 and +45% pp4096 (12.9k -> 18.9k tok/s), deterministic
  PPL +0.03%; ledger row in `docs/ROADMAP.md` (#1847)

- Serving idle attribution tooling: `tools/analysis/serving_idle_profile.sh`
  (imp-server under nsys node-trace at N streams) +
  `tools/analysis/nsys_gap_attribution.py` (busy/idle share, gap histogram,
  largest gaps with neighbouring kernels, sub-100-us gap pairs) and
  `tools/analysis/two_image_conc_ab.sh` (alternating two-image aggregate A/B
  for code changes). Qwen3.8-27B-NVFP4 at 32 streams, steady window: idle
  14.9%, of which the >1 ms gaps (45%) are CUPTI-inflated graph captures at
  the wave ramp; real idle ~8% = launch density 6.3% + host turnaround 1.9%.

### Changed

- The GDN/SSM conv1d decode kernels read and write the 4-tap conv state as one
  float4 and the taps as one 8-byte load (`src/compute/ssm.cu`, kernel_size 4;
  other sizes keep the loop): the shift loop was three loads and four stores
  per channel and the batched kernel ran at 9.4 us per launch at 32 rows on
  Qwen3.8-27B (nsys, 2026-09-02). In situ (`tools/analysis/serving_idle_profile.sh`, 32 streams, steady window): 9.61 -> 4.97 us per launch, 273.4 -> 144.2 ms of a 10.4 s window. Two-image A/B @32 (Qwen3.8-27B-NVFP4-vllm, 3 alternating trials x 3 waves, median tok/s): 1833.9/1766.1/1811.1 -> 1844.2/1853.0/1825.6, 3/3 pairs positive. Explicit fmaf chain in the
  contracted loop's order; `SSMConv1dTest.DecodeVectorisedBitExact` holds the
  output and the shifted state bit-exact against a CPU fmaf reference.

- Repetition / frequency / presence penalties walk the history instead of the
  vocabulary (`sampling_penalties.cu`, one block per row, 16-bit token counts
  in the T2 arena, charged as `ExecT2Demand::penalty_counts`, 9.3 MiB at 32
  rows on a 151936 vocab): the sweep cost every vocab entry a pass over the
  history, 197 us per decode step at 32 rows and 300 tokens of history and
  2659 us at 4096. History form: 10.7-23.3 us and 18.6-34.3 us (cudaEvent, 50
  launches, `SamplingTest.PenaltyHistoryTiming`). Logits bit-identical to the
  sweep, bans included (`SamplingTest.PenaltyHistoryMatchesVocabSweep`); the
  M=1 launchers and the graph-loop device-count form take the same path.
  Serving @32 (Qwen3.8-27B-NVFP4-vllm, two-image A/B, 3 alternating trials):
  1748.1/1824.6/1794.8 -> 1835.8/1833.4/1850.4 tok/s, 3/3 pairs positive.

- FA2 prefill softmax: the score scale rides inside the exp FMA and interior
  KV tiles skip the per-element causal/window/range masking (ncu: the 2-CTA
  instance spent 5.5 scalar ALU instructions per MMA there). Qwen3-14B-NVFP4
  pp4096: FA2 kernel sum 244.3/243.6 -> 225.6/226.1 ms (-7.5%), pp 24396 ->
  24718 tok/s, deterministic PPL 10.0277 -> 10.0229; Qwen3.8-27B-NVFP4 (hd=256)
  137.6 -> 118.1 ms (-14%), PPL 4.6283 both arms. The exp2/scale-in-Q forms
  measured the same speed but +0.35% PPL and stay out.

- The dense (hd=128, Bq=128) FA2 prefill kernel runs two CTAs per SM
  (`attention.fa2_dense_2cta`, default on): TWOSLOT tile (35 KB) plus
  `__launch_bounds__(256, 2)`, which pins the kernel to 128 registers (137
  unconstrained, 24 B spill). Qwen3-14B-NVFP4 pp4096: FA2 kernel sum 271.7 ->
  244.2 ms (-10%, 3/3 pairs), pp 23722 -> 24176 tok/s, output bit-identical.
  The shipped single-CTA instance keeps byte-identical SASS.

- Causal FA2 prefill CTAs run heaviest q-tile first (`attention.fa2_heavy_first`,
  default on): a causal q-tile attends 2..32 KV tiles at 4096 tokens and the
  natural blockIdx order started the heaviest last. FA2 kernel sum pp4096, nsys,
  3 alternating pairs each: Qwen3-14B-NVFP4 223.532/224.010/223.556 -> 220.748/221.213/221.309 ms (-1.2%),
  Qwen3.8-27B-NVFP4 120.737/120.594/120.523 -> 117.782/117.953/117.956 ms (-2.2%); pp +0.1..0.2%,
  output byte-identical (`FmhaFA2HeavyFirstTest`).

- CUTLASS NVFP4 prefill GEMM runs the stream-K tile scheduler on grids that
  leave a short tail wave (`gemm.nvfp4_cutlass_streamk`, default 1): the
  M=512 gate/up grid (544 CTAs, 3.2 waves) drops 98.3 -> 85.2 us isolated,
  the 160-CTA pp512 projections (0.94 waves, no tail) stay data-parallel
  because the split costs +11% there. Qwen3-14B-NVFP4 pp512: CUTLASS kernel
  sum 101.1/103.6/102.1 -> 97.1/97.1/97.3 ms (3/3 pairs), pp4096 flat,
  output bit-identical. Harness `tools/analysis/prefill_kernel_ab.sh`.
- `attention.fa2_hd256_bkv=32` (opt-in, default 64): the HD=256 FA2 prefill
  instance at two CTAs per SM. The Bkv=64 TWOSLOT tile is 67.6 KB of the
  100 KB SM budget (one 4-warp CTA per SM, 8.3% occupancy) although the
  registers allow two. Qwen3.8-27B-NVFP4 pp4096: FA2 kernel sum 138.2 ->
  122.5 ms (-11.2%, 3/3 pairs), pp 6719 -> 6745 tok/s, PPL 4.6283 -> 4.6529
  (+0.53%, twice the f16 O rescales) - not a default-on trade. Verdict and
  harness (`tools/analysis/fa2_hd256_bkv_ab.sh`) in `docs/ROADMAP.md`.
- Roofline aggregation drops launches measured under `ncu.clock_floor_ghz`
  (1.2) and counts them as `n_launches_dropped_clock`: run 1d5b9230 carried
  one launch at 0.31 GHz (998 us for a 99-us kernel) that the report showed
  as 99.7% of roofline. The roadmap's "255 registers" for the dense FA2
  instance was the device attribute; the kernel allocates 144.
- Programmatic Dependent Launch has its device half: registered decode
  kernels (NVFP4 GEMV family, small-M v2 GEMM, row-block RMSNorm,
  elementwise add/copy, GDN scan and conv, gated norm, sampling rows, KV
  write, embedding) call `griddepcontrol.wait` before their first global
  access and `launch_dependents` after their last input read; the graph
  edge rewrite now keys on the registered consumer; kernels that do not
  wait are no longer registered (the old blanket list raced greedy
  determinism). Qwen3.8-27B-NVFP4: M=1 spec-off +1.7% median (pairs
  +1.7/+6.5/-0.3% on a drifting host at healthy clocks), 32 streams +1.3%
  median (3/3 pairs positive in every series measured), steady-window GPU
  idle 13.6% -> 10.8%. `runtime.no_pdl=true` turns both halves off.
- Batched decode sampling: a row whose filter chain is penalties + the
  engine-static banned-token list now joins the batched penalty sweep (the
  ban rides in `PenaltyRowArgs`, applied by the thread that owns the entry)
  instead of 2 inline launches per row per step. With the server default
  `repetition_penalty` 1.05 every row was inline. 32-stream aggregate on
  Qwen3.8-27B-NVFP4: 1766.9 -> 1774.9 tok/s median, 3/3 alternating pairs
  positive (+0.1..+1.4%); steady-window idle 14.9% -> 13.6% in the profile.

- `speculative.mtp_tree_width` (default 1 = unchanged): W > 1 drafts W MTP
  chains per verify step (chain 0 = today's top-1 chain, chains 1..W-1 branch
  at the first position on the head's top-W ids) and verifies them as one
  multi-candidate chunk, on dense models through the token-recycling route
  and on GDN hybrids through a grouped recurrent chunk (W candidates as W scan
  sequences on W-1 reserved state slots, partial accepts replay the winner
  through the same captured graph). Serving top-W kernel replaces the probe's
  713 us single-CTA scan. Measured on Qwen3.8-27B-NVFP4: +5-8% emitted per
  verify for +11-20% verify time, so it stays off (the tree ceiling itself
  passed: top-2 covers +6..+10 points over top-1 at depth 1).
  `diagnostics.mtp_tree_probe` is now measurement-only (it used to be
  consumed by the verify and scored nothing). Design, gates and numbers:
  `docs/archive/plans/2026-08-31-mtp-multicandidate-hybrid.md`.
- `speculative.mtp_tree_margin` (default 2.0, only with `mtp_tree_width` > 1):
  branch only when the MTP head's top-1/top-2 logit margin is below it; the
  serving top-W kernel returns the values. Think traffic W=2 goes from
  -6.4/-6.9% to -0.8/-5.8% against linear adaptive-k (still not a win, W
  stays 1). Tallies in the spec stats log line.

- Container deployments reach every `imp.conf` key: `IMP_CONFIG` becomes
  `--config`, `IMP_SET` becomes one `--set` per whitespace-separated
  `key=value`. The entrypoint's other 19 `IMP_*` names are one hand-written
  name per setting and are now frozen, so nothing added since the config system
  landed (sparse attention, growable KV, adaptive MTP depth, the GDN state
  dtype) was reachable from a compose file at all. See `docs/DEPLOYMENT.md`,
  "From a container".

### Fixed

- An explicit KV dtype pin that costs context now says so at startup.
  `--kv-fp8` sets the dtype ahead of the resolver and logged nothing, so
  `IMP_KV_FP8=1` left in a compose file kept doubling the KV bytes per token on
  families whose `auto` resolves NVFP4 - correct when `auto` meant FP16, an
  inverted pin since. The entrypoint additionally warns when a legacy KV name
  and a `kv_cache.dtype` in `IMP_SET` are both set, because the legacy name
  wins in either order.
- `docker-entrypoint.sh` ran in no test and no CI lane. `tests/test_entrypoint.sh`
  drives the real script against a stub binary (25 assertions, no Docker, no
  GPU, no build) as the `entrypoint` group of `scripts/ci_static_gates.sh`,
  which the required `Build` check runs.

- The `Sanitizers` CI lane and `make asan` could not link `test-core`:
  `tests/test_mtp_auto.cpp` and `tools/imp-cli/args.cpp` are compiled
  unconditionally while the sources defining the symbols they call
  (`tools/common/mtp_auto.cpp`, `tools/common/args_common.cpp`) sat inside the
  `IMP_BUILD_SERVER` block, which those configurations turn off. Broken since
  #1809; `Build` is a different configuration and stayed green throughout.

## [0.33.0] - 2026-08-30

### Fixed

- `attention.sparse_topk_tokens` delivered twice its configured budget on
  models with `n_kv_heads <= 4`. Every token-to-block conversion in the sparse
  sizing used the compile-time block size (16) while those models run 32-token
  blocks, so `sparse_min_ctx` also engaged at twice its stated length and
  sink/recent covered twice their windows. The KV block size is now resolved
  before the executor sizes its workspaces (it used to be decided inside
  `init_kv_cache`, which runs after) and the startup line agrees with the
  per-step ACTIVE line instead of contradicting it.
  **If you set `sparse_topk_tokens=N` on such a model, you were getting 2N and
  must now configure 2N to keep that operating point.** On
  Qwen3.8-27B-NVFP4 the difference is real: at a true 4096 the decode is
  102.9 tok/s and NIAH reads 5/10, at 8192 it is 100.2 and 8/10. The feature is
  default-off, so nothing changes unless you had opted in. (#1819)

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- Sparse decode attention (`attention.sparse_topk_tokens`, still default off)
  works on NVFP4 KV caches: the key min/max metadata kernel gained an NVFP4 arm
  and the NVFP4 decode branches now consume the compacted block table they
  previously ignored. Qwen3.8-27B-NVFP4 at 77k context: 74.3 -> 100.2 tok/s,
  against 96.8 for FP8 with the same feature. It trades retrieval accuracy for
  that speed: NIAH 10/10 dense, 9/10 at a 32768-token effective budget, 8/10 at
  8192. (#1818)
- `PagedOracle` sweeps head_dim 256 as well as 128, covering the shipped
  Qwen3.5/3.8 decode shape (24q/4kv) across all seven KV dtypes. A byte-order
  mutant in the new load path passes the HD128 sweep and fails this one.
  (#1817)

### Changed

- NVFP4 paged decode attention loads each lane's packed bytes as one word
  instead of one `LDG.E.U8` per byte, and issues K and V before the warp
  reduction: Qwen3.8-27B-NVFP4 decode 64.0 -> 74.1 tok/s at 77k context
  (+15.7%, forced-equal emitted tokens). 4-bit KV now decodes 2.3% faster than
  8-bit instead of 13.5% slower, so `kv_cache.dtype=auto` is the right setting
  on both context and speed for this family. (#1817)

## [0.32.1] - 2026-08-29

### Fixed

- `speculative.mtp_k=auto` read the raw `--max-batch` flag instead of the
  resolved batch size, so a single-stream server configured through
  `runtime.max_batch_size=1` (imp.conf or `--set`) declined the MTP head and
  left a measured +33% on the table (88.1 -> 117.2 tok/s single-stream
  Qwen3.8-27B-NVFP4 thinking, peer conformance run). `/health` reported
  "this server takes concurrent requests" for the same reason. Both now use
  one `resolve_max_batch_size()` (flag > imp.conf > per-load override).
  (#1812, #1811)

## [0.32.0] - 2026-08-29

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- Sparse decode attention measured at concurrent long-context serving:
  3 streams x 25k ctx on Qwen3-8B-Q8_0 fp8-KV, aggregate decode 155.6 ->
  197.7 tok/s (+27%, tg8/tg520 differential, 3 alternating trials). The key
  min/max metadata pool must stay VRAM-resident: a `kv_cache.max_blocks` pin
  without its headroom put the card at 689 MiB free and WDDM-spilled every
  prefill kernel +11% (the pinned path now warns with the exact MiB).
  Metadata updates are one batched launch per forward now (prefill chunks
  included, ragged mapping via seq_offsets). Harness:
  tools/analysis/serving_sparse_ab.sh.
- Sparse decode attention now covers spec verify chunks: with speculation on
  at 32k ctx (echo-heavy workload) Qwen3-8B-Q8_0 fp8-KV decodes 137.4 ->
  176.1 tok/s (+28.2% over the plain-decode-only form, +41% over dense),
  ms/verify 233 -> 133; NIAH 32k with speculation on 15/15 both arms.
  Detail: docs/archive/plans/2026-08-28-sparse-decode-attention.md.
- `imp-cli --prompt-file <path>`: read the prompt from a file (whole content,
  verbatim; mutually exclusive with `--prompt`). A bare argv caps at ~128 KiB
  (~32k tokens) per exec argument; the NIAH harness now uses it, which
  unblocks 32k-context retrieval runs (`--ctx 32768`, new `--max-gen-tokens`).
- Sparse decode attention (`attention.sparse_topk_tokens`, default off):
  Quest-class top-k page selection - decode reads only the top-scoring KV
  blocks (per-block key min/max bound vs the query), device-side and
  CUDA-graph-safe; contexts below `attention.sparse_min_ctx` (12288) stay
  bit-identical dense. Qwen3-8B-Q8_0 fp8-KV decode at 32k ctx 160.3 -> 199.5
  tok/s (+24.5%), 16k +4.9%; short-ctx overhead -2.6..-2.9%. F16/FP8 KV,
  uniform-geometry non-MLA models. Design + gates:
  docs/archive/plans/2026-08-28-sparse-decode-attention.md.
- Request tracing, the id half: a client-sent `X-Request-Id` is echoed on
  every response (refusals included, sanitized, 128-char cap); generation
  endpoints answer with the server completion id when none was sent;
  `--log-requests` JSONL carries `client_request_id` next to `req_id`.
  No OTLP export. See docs/API.md "Request tracing".
- Per-request admission priority: `"priority": int` body field (vLLM
  semantics, lower schedules earlier, default 0) on chat/completions,
  `/v1/messages` and `/v1/responses`; primary sort key of the pending queue,
  shortest-first-with-aging orders within a class. Admission order only, no
  preemption.
- `imp-server` sets TCP_NODELAY on accepted sockets: a per-token SSE frame no
  longer waits behind the peer's delayed ACK (up to ~40 ms inter-token latency
  for network clients; loopback unaffected).
- Adaptive MTP chain depth (`speculative.mtp_adaptive_k`, default on): a fully
  accepted chain grows the next draft one row (up to `mtp_k`), any rejection
  sheds one, and the economics guard prices the depth that ran. `mtp_k=2` +
  `ngram=false` on Qwen3.8-27B-NVFP4 thinking chats: 111.1-113.3 tok/s vs
  106.3-108.0 at k=1 and 94.9-110.2 at fixed k=2 (3/3 alternating pairs above
  both); draft-rich prompts keep the deep-chain win (158.1 vs 120.5 at k=1,
  +31%). Harness: `tools/analysis/mtp_adaptive_ab.sh`.

### Changed

- `speculative.mtp_k` is a tri-state and defaults to `-1` (auto): a
  single-stream run (`max_batch_size=1`, i.e. imp-cli or a server pinned to
  one stream) on a checkpoint that ships an MTP head now drafts with it
  (`mtp_k=2`, `ngram=false`) instead of leaving a measured speedup switched
  off. Qwen3.8-27B-NVFP4, thinking prompt, 3 alternating rounds: 95.8 ->
  141.6 tok/s (+48%); degen suite 50 checks / 0 fail. Auto declines for
  concurrent serving (MTP drafts for one request at a time and the head's
  0.79 GiB comes out of the batch slot budget - the auto batch stays 28) and
  under `runtime.deterministic`. `speculative.mtp_k=0` opts out; an
  explicitly configured `speculative.ngram` is never overruled.

- MTP draft feed defaults to post-RMSNorm hiddens (`diagnostics.mtp_prenorm_h`
  now true): serving accept 70.2/72.2% -> 74.1/78.4% on Qwen3.8-27B-NVFP4,
  4/4 alternating pairs, +2-3% tok/s. No effect while `mtp_k=0`.

## [0.31.0] - 2026-08-27

### Fixed

- The spec-verify argmax never applied the banned-token mask: the one sampling
  path that could emit a chat-template delimiter and end a request with empty
  content. Affects default n-gram speculation too. (#1796)
- MTP drafting was dead on thinking traffic (drafted ~once per generation).
  With the fixes, `--set speculative.mtp_k=1 --set speculative.ngram=false`
  reads 102.1-105.9 vs 87.2-87.6 tok/s default on Qwen3.8-27B-NVFP4 thinking
  chats (+17-21%); trade and caveats in docs/LIMITATIONS.md. (#1796)
- The StoragePlanner priced zero-copy native-NVFP4 entries at full tier bytes
  (~15 GiB phantom demand) and printed "plan failed" on every native start;
  now incremental cost. Closes #1765 together with #1777. (#1795)
- `kv_cache.growable` was a no-op on planned loads (ceiling == commit) and
  never grew under aggregate admission pressure: 32x 8k-prompt/512-token on
  Qwen3.8-27B-NVFP4 wall median 86.0 -> 65.2 s (-24%), pool 2046 -> 6483
  blocks. Still opt-in. (#1794)
- Ragged prefill: device metadata now RAII-owned (leaked on exceptions), and
  the 256-token launch floor is charged once per forward instead of per
  member: 32-stream defaults 975.9 -> 1001.3 tok/s (+2.6%). (#1782, #1781)
- A 32-stream burst no longer starves its own tail (HTTP pool sized to
  streams, token-charged prefill budget, id-based rotor): TTFT max 6.8-8.0 ->
  2.2-3.7 s, all 4 waves at 1047-1073 tok/s vs 629-991 before. (#1762)
- Token delivery no longer preempts the GPU driver loop (~6.4 ms of SSE
  handler work per step at 32 streams): aggregate 933-963 -> 967-990 tok/s.
  (#1758)
- The decode loop's host time is instrumented end to end
  (`diagnostics.step_timing`, `IMP_WORKER_TIMING=1`); the residual "idle" was
  the wave ramp (prefills + one graph capture per new batch size). (#1759)
- Batched decode keeps penalty histories device-resident (one pageable H2D
  per row per step before, throughput-neutral, stall class gone), and the
  seven decode-pipeline gates log which one closed. (#1755)
- `max_batch_size: auto` priced a hybrid's KV 4x too high and its recurrent
  state at zero: Qwen3.8-27B auto 5 -> 28, 224.7 -> 630.2 tok/s aggregate at
  32 streams out of the box. `max_seq_len: auto` now sizes packed-4-bit KV as
  4-bit instead of falling through to the 131072 cap.
- Concurrent GDN decode batches across sequences (`blockIdx.y`; the scan was
  single-sequence and round-robined the whole step): 81.5 -> 474.9 tok/s
  aggregate at 32-way, then 794 -> 886 after de-spilling the scan (255 -> 180
  registers). `runtime.gdn_batched_decode=false` restores rotation. (#1750)
- The MTP prefill feed cost -83% prefill (one M=1 head forward per prompt
  token); dense heads now feed batched: pp512 1252 -> 6385-6510 tok/s, accept
  unchanged. `--set speculative.mtp_k` now works under imp-cli. (#1750)
- A latent race in the GDN scan kernel (missing barrier between K and Q
  reductions, invisible at the shipped 48-block grid) fixed with one
  `__syncthreads()`, decode unchanged. (#1750)
- `reasoning_effort` never reached the chat template (every request rendered
  the default); jinja `x is undefined` was true for any falsy value, so
  suppressed-thinking renders still emitted the reasoning preamble.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- `speculative.verify_smallm` (default off): verify-chunk GEMMs through the
  small-M kernel; +3-6% isolated, +1-2% mixed pairs (inside trajectory
  variance). Batch=1 roofline re-derived: 1628 GB/s resident, spec-off
  ceiling ~112 tok/s, measured 87.4; details in docs/ROADMAP.md. (#1797)
- Row-batched decode sampling: one penalty sweep + one argmax pair per step
  instead of ~124 per-row launches; 1740.9 -> 1779.4 tok/s aggregate at 32
  streams, bit-identical per row. (#1790)
- Sibling-pair small-M GEMM launch (`gemm.nvfp4_smallm_pair`, default ON):
  gate|up and GDN in|z as one launch, 112 fewer launches/step, 1713.3 ->
  1742.0 tok/s at 32 streams, bit-identical. (#1788)
- Cross-sequence ragged prefill (`runtime.prefill_batch`, default ON): one
  ragged forward for all admitted prefill chunks; +6.2% aggregate, TTFT p50
  4.11 -> 2.55 s on a 32-stream burst. (#1780)
- BF16 recurrent state for the GDN scan (`gdn.state_bf16`, default ON): scan
  2.04x isolated, +12.5% aggregate KV-pinned and +7.7% at pure defaults, PPL
  +0.21%, state pool 4848 -> 2544 MiB. (#1776, #1778)
- Producer-fused and shared activation quantize for batched decode: the
  norm/swiglu kernels emit the quantized scratch and pairs reuse it
  (quantize:GEMM ratio 1.0 -> 0.64); +2.6% and +4.6% aggregate at 32
  streams, bit-identical xq. (#1773, #1771)
- Batched-decode RMSNorm as one register-resident CTA per row: 1115.5 ->
  1191.1 tok/s aggregate at 32 streams. (#1769)
- Native mxf4nvf4 small-M GEMM (v2, default ON) for M<=32 decode on NVFP4
  checkpoints: +16.0% at 32 streams, +36.0% at 8; isolated M=32 10.4 us vs
  CUTLASS 41.4. (#1766)
- Decode-graph prewarm at init (`runtime.graph_prewarm`, default on): all
  per-size graphs capture at startup (32/32 in 2.3 s); wave-1 request latency
  -3-12%. (#1761)
- NVFP4 KV is the default for Qwen3.8-27B and its Qwen3.5 siblings:
  `max_model_len` 48512 -> 131072 tokens for +0.29-0.35% PPL
  (`kv_cache.dtype=fp16` opts out; MoE siblings keep their old default).
  (#1750)
- Qwen3.8-27B first-class (#1750): 32 concurrent sequences with
  byte-identical outputs under the documented pin set; vision measured
  against the HF reference (top-1/top-2 agree, text-only -0.17% PPL);
  tokenizer parity 32/32 encode+decode; logit/GDN-state dump diagnostics
  (0 non-finite states across a 46579-token prefill); measured inventory in
  docs/archive/plans/2026-08-24-qwen38-port.md.

## [0.30.1] - 2026-08-24

### Fixed

- **The build-from-source docker recipe did not mount the cache volume, and the
  quickstart called it optional.** Without it the memory plan charges a 3900 MiB
  library-reserve constant on every start and that comes out of the KV pool, so
  a copied recipe costs KV capacity rather than startup time. AUDIT B77 measured
  639 MiB per restart on Qwen3-14B-Q6_K; on a model whose first forward claims
  almost nothing the gap is the whole constant. Measured on Qwen3.8-27B-NVFP4,
  mounted against not, KV dtype held at FP8: 3030 to 3639 blocks, 96960 to
  116448 tokens, +20 %, because the second start plans the measured 3291 MiB
  instead of the 3900 MiB constant. Both recipes mount it now and the
  quickstart says what the second half of the volume is for.

- **The library-reserve warning recommended a value the server does not charge**
  (#1746). It named the forward window while the plan, the cache and the next
  start all use `max(forward_window, whole-init)`, which on the NVFP4 path is
  three orders of magnitude larger: an operator pinning the recommended 4 MiB on
  a model that charges 3060 got exactly the under-reserve the same warning
  describes in its other branch. The report now runs after the charge is decided
  and names that number, prints both figures so the gap is visible, and cites
  AUDIT B79 rather than the B41 stability claim B79 superseded. Verified on
  Qwen3.8-27B-NVFP4: the warning recommends 3060 MiB, which is what the line
  above it records.

- **`live pass would have said N` printed a rescue floor, not a reading**
  (#1747). It logged `kv_max_blocks` after `min_kv_tokens` had raised it, so a
  start that hit the floor reported a lower bound of the configuration as if it
  were the live pass's own figure, and a reader nearly concluded a pool held 512
  blocks where it held 3639. Both numbers are named when they differ: `KV
  blocks: plan 3628 (live pass sized 197, raised to 512 by min_kv_tokens)`.

## [0.30.0] - 2026-08-24

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Per-launch expert imbalance is recorded and readable while serving**
  (#1548). `max(M_e)` is what decides grouped-GEMM cost, because the kernel pads
  every expert to one M tile and a single hot expert sets it for all of them. It
  was computed on the host at three sites, used to pick the tile, and dropped;
  the only record was a whole-process activation histogram written at shutdown,
  which averages that skew away. Four device counters per layer now carry peak
  and mean `max(M_e)`, `/metrics` serves them as `imp_moe_expert_imbalance` and
  `imp_moe_expert_peak_rows` from a running server, the histogram JSON gains a
  `per_layer_imbalance` block, and `moe_routing_skew.py` prints the ratio.
  Measured on Qwen3-30B-A3B-NVFP4 at 40 tokens: layer 0 at 13.1x, so 92 % of
  the tile rows are padding. Recorded only at n > 1, where the number decides
  something: a decode step would pay a kernel launch per MoE layer for nothing.


- **Chat-template goldens for nine families** (#1572), rendered from the upstream
  templates and compared byte-for-byte: ChatML (three checkpoints), Gemma, Llama 3,
  Llama 2, Mistral V3, Nemotron, DeepSeek R1, Phi. Previously only Harmony had a
  golden and the rest were structural smoke tests. `make chat-goldens` re-pins them.
  The goldens compare the rendered prompt, not token IDs, so the whole set runs in
  the CPU lane with no skips.

- **Fuzz targets for the six parsers that take untrusted bytes** (#1620), in
  `fuzz/`: JSON Schema, regex, GBNF, the tool-call stream filter, the
  SafeTensors loader and `tokenizer.json`. Standard `LLVMFuzzerTestOneInput`
  entry points for libFuzzer (`-DIMP_FUZZERS=ON`, clang), and the same functions
  driven over a committed corpus plus a deterministic mutator in the CPU lane,
  0.7 s, on every PR. The corpus is the inputs that actually broke something.
  `docs/audit/SETTLED.md` S-28 and `AUDIT_ARCH_2026_07_29.md` both claimed these
  surfaces were "fuzzed, in CI" while no fuzz target existed; both are corrected.

- **A `Sanitizers` CI job** (#1621). No lane ran any sanitizer in any category
  before: ASan/UBSan existed behind a manual `make asan`, and the only job that
  mentions compute-sanitizer is gated on a GPU runner that does not exist. It
  builds test-core and test-text with ASan+UBSan and runs them, including the
  fuzz corpus. Measured worth: against four reverted parser fixes the corpus
  catches 3 of 5 targets without ASan and 4 of 5 with it - an out-of-bounds read
  is invisible otherwise.

- **`VramOwned<T>`: an owning handle for a `VRAMAllocator` allocation.** The
  allocator says of itself, in its own destructor, that it is "a tracker, not an
  owner", so ownership lived with the caller as a raw pointer plus a free somewhere
  else. That spelling is where this week's allocation defects were: four pointers
  freed through an allocator that had not produced them, and 128 MiB released with
  the wrong API. The handle carries the allocator that produced it and releases
  through that one; move-only, and no `release()`, because a raw-pointer escape
  would make the class writable again. Two callers converted, and the direct-site
  allowlist shrinks 466 to 464. (`AUDIT.md` R7 records that earlier audits referred
  to this type before it existed.)

- **The release blocker is now enforced where it is defined.** `GOAL.md` makes a
  hero regressing against a competitor a release blocker, over seven heroes, of
  which gates observed two: Gemma-4 sat 5.3 % down for six weeks and no gate
  could have said so because none looked. `scripts/check-release.sh` gains
  `make bench-competitive` as a fourth model-backed stage, failing on any hero
  under a 5 % decode lead and naming which and by how much. The two heroes this
  host cannot contest (Qwen3-Coder-30B-A3B and Nemotron-H are NVFP4-only, and
  llama.cpp has no NVFP4 path on sm_120) are **printed with the reason**, because
  a hero nobody measured must not read like a hero that passed.

- **Invariant I2 has a gate: `make check-alloc-interpose`.** "Nothing allocates device
  memory while serving" was stated, counted, and unobservable: the counter only sees what
  routes through `Backend`, and the `--wrap` interposer that would see the rest compiled in
  no make target and no CI job. The gate builds it, drives 20 requests at batch 4 with
  NVFP4 residual KV and an MTP chain, and pins the count. First run: **46 allocations while
  serving**. 27 were the MTP workspace allocated after the phase flip and are now labelled
  as the context-setup step they are; the remaining 19 are named by site in
  [`DEBT_LEDGER`](docs/audit/DEBT_LEDGER_2026_08_21.md) and the pin only ever goes down.

- **`diagnostics.spec_trace` reports the top-2 logit gap per verify chunk row.**
  The trace said which token a row picked and never by how much, which is the
  question that decides whether a disagreement with the decode path is a coin flip
  or a real difference of opinion. Off by default; the logit buffer is only
  allocated when the flag is on.

- **`make bench-competitive` re-runs the llama.cpp comparison with the competitor
  image pinned by digest.** The previous sweep was six weeks and 548 upstream
  builds old and compared against a build the repo did not record. Re-measured
  against b10524: imp leads on all four heroes (+148 %, +44 %, +29 %, +16 %) and
  llama.cpp is flat to slightly slower than b9976 on every shared model. It also
  reports imp with and without n-gram speculation, which is what caught that the
  drafter never engages on Qwen3-14B Q6_K. ([`BENCHMARKS.md`](docs/BENCHMARKS.md))

- **`speculative.verify_row_parity` makes the verify chunk reduce K the way the
  decode step does.** The two paths grouped the same products into 32 partial sums
  (decode) and 128 (verify); the rounding difference reached the stop decision and
  truncated answers under `speculative.mtp_k=1`. Off by default. On Qwen3.8-27B-NVFP4
  it halves the truncation rate (2/6 to 1/6) and measures faster, not slower:
  105.30 tok/s against 104.24 with it off and 88.52 at `mtp_k=0`.

- **Three gates that could not fail now can.** The file-size allowlist gave its 29
  entries no size limit at all, so `engine_scheduler.cpp` grew 1074 to 1962 code LOC
  (+83 %) with CI green throughout; each entry now pins a measured `code_loc` and
  drift either way fails (`--update` re-pins). The number of GTest cases that run in
  no CI lane is pinned at 968 macros and named as a macro count in its own failure
  message. And 28 functions defined inline in a header with no caller anywhere were
  removed, with a gate to keep the count at zero.


- **`make check-alloc-pairs` fails when a pointer is freed by the wrong
  allocator**, in CI as well. Two passes: within a file, and across files for
  member variables, because the 128 MiB pair above allocates and frees in
  different translation units and no per-file check can see it.

### Changed

- **`pdl.h` said the launch attribute overlaps a kernel's tail with the next
  kernel's head; it cannot** (#1655). Programmatic dependent launch needs a
  device half, and no kernel in `src/` calls
  `cudaTriggerProgrammaticLaunchCompletion()` or
  `cudaGridDependencySynchronize()`, so a converted edge releases where the
  default edge did. Measured before deciding: `runtime.no_pdl` on against off
  is 12508 vs 12455 tok/s prefill and 385.8 vs 382.3 tok/s decode, both inside
  the arms' spread. The wiring stays, the claim is corrected, and this audit's
  summary rows stop counting PDL as working idiom while their own evidence file
  records `griddepcontrol: 0`.


- **The "speculation is off" diagnosis names the gate that refused** (#1538,
  #1539). It printed eighteen request fields and marked none of them, so
  answering "why is speculation off for my request" meant re-deriving
  `spec_verify_gates_ok_` by hand against a log line. Both issues were filed
  against that line. It now reads `refused by 'sampling_not_greedy'`, from the
  same function that makes the decision, and the field dump stays because the
  neighbouring values are usually wanted too.

- **Both gates that keep speculation off a default server request were measured
  and both stay** (#1538, #1539), recorded in `docs/DESIGN_DECISIONS.md`.
  Qwen3-14B-Q6_K on one RTX 5090, arms alternated: enabling speculation by
  dropping `temperature` to 0 is not faster (157.6 against 157.8 tok/s), and
  relaxing the think-block gate doubles verify steps for 3.0 % less throughput
  (157.9 against 162.7). A verify there costs eight to ten decode steps and
  returns 5.83 tokens.


- **`docs/LIMITATIONS.md` gains a "Gates that do not exist" section** (#1571,
  #1642), for absent instruments rather than untested features: no KL / PPL
  drift gate against a reference forward, and no soak or endurance test. Both
  need a card, and CI has no GPU runner, so a reader deciding against imp sees
  the gap without reading the issue tracker. The bullet on the generation half
  of the HTTP contract now also cites #1559, which is the same wall.


- **The tree is C++23 where the build said it already was.** `bool f(...,
  std::string& err)` is gone from `src/`, `tools/` and `include/` (36 sites, 15
  of them header declarations), replaced by `std::expected`; host pointer+length
  pairs became `std::span` (12 uses to 87). Device pointers deliberately stay
  raw: a span over one is a silent host segfault at the first `s[0]`. What nvcc
  13.3 accepts in **device** code was measured on the card rather than assumed,
  and the audit's "nvcc constrains what is usable in `.cu`" is refuted:
  [`CPP23.md`](docs/internals/CPP23.md).


- **A red gate now blocks the merge.** Ruleset `Require CI` requires exactly one
  context, `Build`, so every other check was advisory and two PRs merged over a red
  `File size` in forty minutes. `scripts/ci_static_gates.sh` is one list run from two
  places: the first step of `Build`, where a failure makes the required context red,
  and the named jobs with a filter, so which gate failed still has a check name. Ahead
  of the compile, so a drifted allowlist fails in ~15 s rather than after three
  minutes. `Lint`, `Mock API contract`, `clang-tidy` and `Real API contract` stay
  advisory for stated reasons; repo settings are untouched.

- **Why a verify chunk costs 8.4x a decode step on Q6_K is recorded as open, with
  three refuted explanations.** It is what makes n-gram speculation net-negative on
  short requests on the north-star checkpoint. The chunk being a different, unfused
  execution graph explains the shape; the 3.79x on NVFP4 against 8.4x on Q6_K for the
  same model has no mechanism. Refuted and not to be re-run: the per-chunk source
  dequant (a `ngram=false` control gives the identical 2800 launches, so it is all
  prefill), #998's overlay not firing (its kernel is in the spec-on trace and absent
  from spec-off), and a slow verify kernel (20.7 us per call against 68.1 us for
  decode `gate_up`). ([`DEBT_LEDGER`](docs/audit/DEBT_LEDGER_2026_08_21.md))

- **The north-star model's default decode has two values, and which one you get
  is a coin flip.** Qwen3-14B Q6_K measures 162 tok/s when the n-gram drafter
  stays quiet and ~154 when it engages, over four otherwise identical isolated
  runs. Where it engages it accepts 6.2 % at ~50 ms per verify against a ~6.2 ms
  decode step. It is a cold start, not the model: on a 1024-token request the
  same checkpoint accepts 36.1 % at 6.78 tokens per verify. The economics guard
  meant to catch this cannot arm, because `spec_verifies >= 8` is per request and
  a 128-token request produces about one verify.
  ([`BENCHMARKS.md`](docs/BENCHMARKS.md))

- **Every hero that reaches `gemm.nvfp4_lm_head`'s MoE arm is now priced.**
  gpt-oss-20b MXFP4 was the only one besides Gemma-4 that hits `is_dense=false`
  without being in the rule's calibration set: `on` buys **+10.2 % decode for
  +18.2 % PPL** (413.02 to 455.24, 105.86 to 125.12), losing more clearly than
  Gemma-4's +7.4 / +9.0. The categorical call is correct on both.
  ([`GOAL.md`](docs/GOAL.md))

- **Gemma-4's 5.3 % decode drop since July is a priced trade, not a regression.**
  Bisected to `63df2d30` (#982's `gemm.nvfp4_lm_head` auto rule), then named inside
  that two-change commit by flag rather than by splitting it: `on` buys **+7.4 %
  decode for +9.0 % PPL** on Gemma-4-26B-A4B UD-Q4_K_M. Losing by the rule's own
  standard, so the categorical MoE arm made the right call for a model that was
  never in its calibration set. Priced in `GOAL.md`'s trades list.

- **The `--bench` prompt is not self-repetitive, and six files said it was.**
  `imp-cli --bench` builds it as `tokens[i] = i % vocab_size`, so at
  `--bench-pp 512` it is 512 distinct ids and every 6-gram is unique; with
  `speculative.min_match = 6` the prompt cannot supply one draft. The ~99.9 %
  acceptance is real but comes from the **generation** looping under
  `ignore_eos`, and it turns on the *quantisation*: Qwen3-14B NVFP4 accepts 504
  of 504 where the same model at Q6_K accepts 6 of 96. Corrected in `GOAL.md`, `BENCHMARKS.md` and the
  `benchmark-cuda` and `server-api` skills. The operational guidance is
  unchanged: pass `--set speculative.ngram=false` to both arms of a decode A/B.

- **A stop-decision guard for MTP was built, measured and removed, and it closes
  the line.** Handing a verify chunk's stop token to the ordinary decode path
  instead of trusting the chunk row leaves the truncation count unchanged (2/6
  and 1/6, same as without it) while the guard demonstrably fires: twice within
  the truncating prompt's own 24 verify steps. The confident stop is a property
  of the state, not of the projection. This also refutes the entry's standing
  claim that closing it needs numerical agreement between the chunk and decode
  paths. ([`LIMITATIONS.md`](docs/LIMITATIONS.md))

- **The MTP truncation is documented as one outcome of ordinary speculative
  divergence, not a defect with a location.** All six probe prompts diverge from
  the non-speculative answer between byte 48 and byte 271, and the two that
  diverge earliest after the truncating one produce full, clean answers, so the
  divergence point carries no signal. The hidden-state diff that would localise it
  is not obtainable: `diagnostics.dump_hidden_dir` is host-side and decode is
  graph-replayed, giving 5 dump steps for both 40 and 200 generated tokens.
  ([`LIMITATIONS.md`](docs/LIMITATIONS.md))

### Fixed

- **The degeneration suite asserted the thinking contract #1560 replaced.** Its
  `anthropic-thinking` category, written 2026-06-06, required a `thinking` block
  on a `/v1/messages` request that never asked for one. Extended thinking is
  opt-in upstream and imp matches that since #1560, so the check failed the
  release gate against correct behaviour. Both sides are pinned now, and the
  opt-in path (`thinking.type=enabled` on either transport, plus
  `display: "omitted"`) gained the four checks that nothing covered while the
  default was asserted to think.


- **The CUTLASS NVFP4 GEMM handler accepted a `beta` and dropped it** (#1547).
  `GemmKernelArgs::beta` reached it and the epilogue is built with a literal 0,
  so a `beta = 1` call would have written the product over the residual instead
  of adding to it, and answered with quiet garbage. It refuses now, which hands
  the caller to the dequant path that does honour beta. Unreachable today
  because both callers that can set beta exclude the tier, which is one edit
  away from not being true.


- **The deterministic MoE combine scanned every expert row per output column,
  not per token** (#1546). The row search sat inside the column loop, so the
  O(total_rows) scan ran once per column chunk rather than once per token: 8
  times over 4096 rows for a 2048-wide model at 512 tokens, to find the same 8
  rows each time. Gathered once into shared memory now, accumulation order
  unchanged (ascending row), so the numbers are identical. Measured at
  n_tokens=512, top_k=8, d_model=2048: **3.159 ms to 0.0127 ms per call, 249x**.

- **The deterministic MoE permutation assigned every slot on one thread**
  (#1546). Phase 4 walked all `n_tokens * top_k` entries serially, a chain of
  4096 dependent shared-memory read-modify-writes, and became the dominant cost
  once the combine above was fixed. It processes one block-sized chunk at a
  time now, which produces the identical layout because chunks run in index
  order and a thread counts only lower thread ids. **0.177 ms to 0.059 ms, 3.0x**,
  which puts it inside the run-to-run spread of the non-deterministic path it
  mirrors. Both are opt-in (`runtime.deterministic_gemm`); the default atomic
  paths are untouched.

- **A tool-call test asserted the contract #1729 replaced.** `{"type":"object"}`
  as tool parameters is enforceable since #1729, and
  `ToolCallBuilderRejectsUnenforceable` still required it to be declined. It
  lives in `test-moe-gdn`, a GPU module, so no CI job could report it and #1735
  merged with it red. Pulled onto the new contract, with the XML dialect kept as
  the negative control: that one still declines, because it renders parameter
  keys as tags and a schema declaring none has no tag to render.


- **`additionalProperties` was parsed and never read, so a free-form object
  could only ever be `{}`** (#1729). The FSM behaved as if every object were
  `additionalProperties: false`: a caller who wrote `true` silently got only the
  declared keys, and `{"type":"object"}` accepted no document but the empty one.
  Undeclared keys are now legal where the schema allows them, and their values
  are parsed by an embedded `JsonGrammar` (nesting, escapes and the number
  sub-state included) rather than by the schema FSM. A property-less object
  parses as free-form, matching JSON Schema's default; an object that declares
  properties stays closed unless it says otherwise.

- **`strict: true` was all-or-nothing, so one loose tool disabled argument
  enforcement for every tool in the request** (#1597). OpenAI defines `strict`
  per function and imp now enforces it per function: a tool that asked for it
  keeps its schema, one that did not enters the name enum with a free-form
  parameter schema instead of dropping the whole request to the prompt hint. The
  realistic case is an agent set mixing a schema-bound `write_file` with a
  free-text `bash`, where the caller got post-hoc validation for the one tool
  whose arguments must parse. Needed #1729: before it there was nothing to put
  in the enum for a free-form tool.


- **`sim_token_valid` restored the JSON grammar state by hand, and that list had
  already gone stale once.** #1104 added the RFC 8259 number sub-state to the
  FSM and not to the eleven-field save/restore, so a simulated token that walked
  into a number left `num_seen_frac` / `num_need_digit` mutated on the real
  state. The grammar is a `JsonGrammar` struct now, vocabulary-free, and the
  snapshot is one copy — a field added to the grammar round-trips because it is
  in the grammar. Pure move: `advance_char` and `compute_allowed_mask`
  referenced no vocabulary member, and the 86 JSON/schema property tests pass
  unchanged. Groundwork for #1729.

- **A clipped NVFP4 activation scale was silent** (#1544). The dynamic quantiser
  encodes the per-16-block scale as `absmax/6` into UE4M3, which saturates at
  448 - so a block with `absmax > 2688` quantises against a scale that is too
  small, and `float_to_fp8_e4m3` clamps and returns without a word. Measured,
  largest per-16-block absmax over a 4096-token prefill:

  | model | largest block absmax | of the 2688 ceiling |
  |---|---|---|
  | Gemma-4-12B-NVFP4 | 2468 | **92%** |
  | Nemotron-3-Nano-30B-A3B-NVFP4 | < 1500 | < 56% |

  It does not fire on these models; the headroom on Gemma-4 is 8%. A device flag
  records a crossing and `gemm_cleanup()` reports it at shutdown, so it stops
  being silent. The per-tensor global scale that would remove the ceiling is not
  in here - that changes the quantiser's numerics and needs its own equivalence
  test.

- **Three API-contract tests could have run in CI all along, and two passed
  vacuously** (#1600). The `Real API contract` lane selects `-m nomodel`;
  measured against the same model-less server it runs, 63 of 126 tests pass but
  only 58 are marked, so five were coverable and deselected. Two of the five
  pass on *nothing*: `test_sequence_numbers_monotonic` collected an empty SSE
  list and asserted `[] == sorted([])`, and `test_probes_agree_on_context_length`
  returned early when `/v1/models` was empty. Those two are fixed rather than
  marked - the first now fails on an empty stream, which it would also have done
  with a model - and the other three are marked. **CI lane 58 -> 61 tests.** The
  generation contract (57 tests) still needs a GPU runner.

- **The pre-push gate ran verify-fast for Python-only pushes.** It already
  stripped `.md` before deciding; `.py` now goes with it, `scripts/verify.sh`
  invoking no Python at all (checked). Same class as #1723 in the other hook.
  `guard_precommit_filter` covers both hooks now, and fails if either starts
  skipping buildable source.

- **Two generators had drifted out of the `tests/refs/` index** — the table that
  says which golden each one writes and which test consumes it, and the only way
  rule 1 of that README ("every golden value traces to a committed generator")
  can be checked at all. `gen_chat_goldens.py` and `gen_tokenizer_golden.py` are
  listed now, and `scripts/docs_lint.py` fails when a `tests/refs/gen_*.py` has
  no row, so the index cannot go stale again.

- **A cuBLASLt matmul failure discarded the benchmarked algo without saying so**
  (#1545). `reselect_algo_for_entry` replaced the timed probe's pick with
  heuristic `results[0]` for the rest of the process and logged nothing; only a
  *second* failure logged anything, so a shape could run on a different algo
  than the one the probe chose, differently on each process start. The cache
  entry now records whether its algo came from the probe or the heuristic, and
  replacing a benchmarked one logs it once with the shape. The reselection
  itself is unchanged - the retry is what keeps the matmul alive.

- **A `top_k` one candidate over the batching limit cost 14.5% of throughput,
  and changed what the model sampled from** (#1654). `sample_topk_topp_async`
  refused the CUB regime (`top_k > 128`), so the whole batch fell back to
  per-sequence synchronous sampling - one host round trip per sequence per step
  instead of one pinned gather for the batch. The CUB path was already all-async
  internally; only its trailing readback forced the sync, so it enqueues now.
  Qwen3-8B Q8, six concurrent sequences, `top_k=128` against `top_k=129` (one
  candidate of 151k apart, so the path is the only variable), median of three
  rounds:

  | | top_k=128 | top_k=129 | delta |
  |---|---|---|---|
  | before | 555.4 tok/s | 475.0 tok/s | **-14.5%** |
  | after | 546.5 tok/s | 544.6 tok/s | -0.3% |

  `sample_topk_topp_device` also **clamped** `top_k` to 128 with a warning, so a
  request with `top_k=200` sampled from 128 candidates alone in the batch and
  from 200 sharing it - the same request, two distributions, decided by its
  neighbours. Both honour the request now.

- **Multi-sequence decode on the residual path faulted with an illegal memory
  access when CUDA graphs were on** (#1708). Silent wrong output, then a sticky
  context: the first fault took every later request in the process with it, and
  the client saw `finish_reason: length` with a degenerate string, not an error.
  Three things on that path were resolved on the host at capture time - a
  device pointer array `cudaMallocAsync`'d per call and per layer inside the
  captured region and freed right after it, the ring index baked into those
  pointers, and a host-side ring advance that a replay never runs (the
  device-side advance was gated on `kv_seq_id`, which only the single-sequence
  path sets). All three are computed on the device now. Qwen3-8B-Q8_0,
  `kv_cache.bitdecoding_residual_tokens=64`, six concurrent requests:

  | | before | after |
  |---|---|---|
  | answers | 6/6 empty | 6/6 correct |
  | `illegal memory access` in the log | 15 | 0 |

  One request was clean before and stays clean; graphs off was clean before and
  stays clean. `ResidualKvWriteMulti.ReplayFollowsTheRingInsteadOfTheCapturedIndex`
  captures a graph, advances the ring on the device only, and asserts the replay
  followed it - it fails on a frozen index, which is what the old path had.

- **The prefill latency guard capped chunk size, never chunk count** (#1643).
  One engine step ran a chunk for *every* prefilling request, so k concurrent
  ingests inserted k chunk forwards between two decode steps of every decoder -
  and the pinned 1024 measurement behind the size cap was taken with a single
  ingest, so nothing in it depends on k. New `runtime.prefill_batch_decode_cap`
  (default 1) bounds the count while anyone is decoding, with a rotating start
  index. Qwen3-8B Q8, one streaming decoder against three ~5.2k-token ingests:

  | | before | after |
  |---|---|---|
  | worst inter-token gap | 259 / 254 ms | 112 / 88 ms |
  | gaps over 100 ms | 6 / 6 | 1 / 0 |
  | ingest wall time | 2017.7 ms | 2381.4 ms (+18.0%) |

  The stall is spread, not removed: gaps over 50 ms go 6 -> 17. Harness:
  `scripts/bench_prefill_latency.py`.

- **A promoted request that missed its first chunk was never scheduled again.**
  `Scheduler::schedule()` re-queued in-flight prefills on `prefill_offset > 0`,
  so a request promoted but not served in that tick stayed PREFILLING, admitted
  and holding KV, in no batch ever again. Nothing reached it while every
  promotion was served immediately; with the cap above, two of three concurrent
  ingests hung until the 300 s request timeout.

- **No engine log line could be attributed to an HTTP request** (#1582, second
  half). The server's `imp-N` and the engine's own request counter are disjoint
  counters, and under concurrency they do not even run in step - three requests
  sent at once mapped `imp-3 -> req 3`, `imp-2 -> req 4`, `imp-1 -> req 5`, so
  the mapping cannot be inferred by arithmetic. `add_request()` now publishes it
  once per request (`request imp-0 -> engine req 2`), which is what the eleven
  engine sites printing `req %d` need: several of them hold only the integer and
  have no `Request` to reach a string through. The two id spaces are joined, not
  merged. Embeddings and rerank carry no client-facing id and are unaffected.

- **The pre-commit GPU gate ran the full suite for Markdown and Python edits.**
  Its filter selected on the path prefix alone, and `tools/` and `tests/` also
  hold the `CLAUDE.md` tree and the gate/generator scripts - so editing
  `tests/CLAUDE.md` paid an image build plus the whole GTest suite for a result
  that cannot move. `.html` and `.txt` still gate (`cmake/embed_webui.cmake`
  compiles the web UI into `imp-server`; tests read corpora from `tests/refs` at
  runtime). New CPU-lane guard `guard_precommit_filter` pins 19 cases on both
  sides - over-excluding fails it too, because CI has no GPU runner and a C++
  change that skips this hook is gated nowhere.

- **gpt-oss tool calls were dropped entirely** (#1716). Harmony's envelope is a
  channel with a recipient, not a tag:

  ```
  <|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city":"Berlin"}<|call|>
  ```

  `parse_tool_calls()` dispatched on family and had no `HARMONY` branch, so the
  call fell through to the ChatML `<tool_call>` scanner and disappeared: the
  response carried an **empty `content` with `finish_reason: "stop"`** while the
  model's own `reasoning_content` read *"We should call get_weather with city:
  Berlin"*. Measured on `gpt-oss-20b-mxfp4`, `tool_choice: "auto"`, 10 requests
  per row:

  | path | before | after |
  |---|---|---|
  | `/v1/chat/completions` | 0 / 10 | **10 / 10** |
  | the same, streaming | 0 / 10 | **10 / 10** |

  Two separate places had to change, and the second is why a green unit test of
  the parser was not enough: `split_harmony_channels()` consumes the channels
  ~60 lines before the tool parse runs, so by then there was nothing left to
  find. The raw text is kept for it. The streaming router had the same shape -
  it routed by channel name alone, and `commentary to=functions.get_weather`
  matched neither the reasoning nor the content branch.

  Controls, all unchanged: no tools (streaming and not) still answers `4` with
  `finish_reason: "stop"`; tools present but no call wanted still answers
  `banana` with no `tool_calls` key.

- **Every second or third decode burst recaptured the conditional graph** (#1647).
  `rearm()` refuses when `context_len + step_limit` passes the captured ceiling
  `initial_context_len + max_steps`, and since #1636 `max_steps` was the KV
  reservation for the *current* burst - so the ceiling was two or three bursts
  wide by construction. The block-table buffer had the same shape: sized to the
  table as it stood, outgrown by the next burst. Both had to move; each one alone
  leaves the other gate refusing. Measured, `imp-cli --bench --bench-pp 16
  --bench-reps 3 --max-tokens 128` on Qwen3-8B-Q8_0, three alternating rounds:

  | | graph captures | tg128 tok/s (median) |
  |---|---|---|
  | before | 36 | 280.56 |
  | after | 8 | 288.66 (+2.89%) |

- **Jinja: `trim_blocks`, `lstrip_blocks` and the `safe` filter** (#1572). transformers
  renders every chat template with both whitespace flags on; imp had neither, so a
  template written against HF leaked one newline per block tag and every tag line's
  indentation into the prompt. Nemotron-3-Nano rendered 20 stray spaces in front of
  `<|im_start|>assistant`. `safe` was an unknown filter and dropped the value it
  marked. All nine golden families now match the reference exactly.

- **No committed artifact carried a per-kernel register or spill number**
  (#1549). The build never asked for resource usage, while 82 hand-set
  `__launch_bounds__` in `src/` steer register allocation by hand and
  `src/compute/CLAUDE.md` says never to add one blind.

  `make kernel-resources` reads the **built library** with `cuobjdump
  -res-usage`, so it needs no GPU and no special build flags - which is what
  makes a register-pressure gate possible in CI at all, where every throughput
  gate is impossible. Measured on the current build:

  | | |
  |---|---|
  | kernels | 823 |
  | at risk (REG >= 240 or a local frame) | **71** |
  | sitting exactly at the 255 ceiling | **6** |
  | with a non-zero local frame | 70 |

  The six at the ceiling are `gdn_scan_chunkwise_kernel`,
  `gdn_scan_fused_kernel` and `fmha_sm120_fa2_kernel` - the GDN scan and the FA2
  prefill, both hot. **No kernel spills today** (`LOCAL` is 0 everywhere), so the
  pin is a keep-it-that-way ratchet rather than a list of debt.

  `tools/kernel_resource_baseline.txt` is a **two-way ratchet**, like
  `tools/alloc_allowlist.txt`: a kernel that starts spilling fails, and so does
  a pinned kernel that improved, so the list cannot go stale in either
  direction. Verified against all three drifts - a new entry, a stale entry and
  a moved number - each failing with the kernel named.

  Runs in the CI `Build` job, the one required context, right after the build.
  `verify-fast` compares throughput at 8 %; one kernel dropping over the
  register cliff inside a 48-layer forward is far below that.

- **Pool growth allocated past every I2 instrument, and the staging ring cost
  more than it saved** (#1649, #1653). Two memory costs nothing was measuring.

  `Backend::commit()` and `commit_range()` acquire physical memory on a growable
  region exactly as `acquire()` does, and neither consulted the phase guard - so
  a growable KV pool committing pages under load was counted by none of the
  three I2 instruments. Both are non-virtual wrappers around
  `do_commit()` / `do_commit_range()` now, for the reason `acquire()` wraps
  `do_acquire()`: a backend cannot forget the guard. The guard runs on the
  **delta actually committed**, not on the request, which overstates; shrinking
  is not counted.

  The pinned staging ring for the weight upload was `4 x 128 MiB`, two constants
  that had never been varied, and pinning 512 MiB of host memory cost 503 ms to
  acquire and 115 ms to release against the 208 ms of H2D the ring exists to
  overlap. Swept on `Qwen3-8B-Q8_0`, load time only, 3 starts per point:

  | ring x chunk | 4x128 | 4x32 | 2x64 | 2x32 | 4x16 | 4x8 | **4x4** | 4x2 | 8x8 |
  |---|---|---|---|---|---|---|---|---|---|
  | median load | 4.55 s | 4.16 | 4.12 | 4.00 | 4.00 | 3.93 | **3.84** | 3.96 | 3.93 |

  Monotone down to 4 MiB and back up at 2: the pinning cost dominates the
  overlap the whole way, and below 4 MiB the per-chunk event pairs cost more
  than the pinning saves. Confirmed against the old default over 5 alternating
  starts each - **4.55 s against 3.87 s, ranges not overlapping** - so the
  default is `4 x 4 MiB`, **-0.68 s (-14.9 %) of every process start** and
  512 MiB of pinned host memory down to 16.

  A pair of keys (`vram.upload_ring_depth`, `vram.upload_ring_chunk_mib`) rather
  than constants, because the optimum is a property of the host's pinning cost.

- **`tool_choice` degraded to a prompt hint on every family but ChatML, and
  `/v1/messages` returned thinking nobody asked for** (#1592, #1541). Two ways
  the API answered something other than what the request said.

  `tool_choice: "required"` and a named function are enforced by the decode FSM
  only where the family's tool envelope has a grammar - `chatml` for
  `"required"`, `chatml` and `llama3` for a named function. Everywhere else the
  request was accepted with 200 and prose. Measured before the fix, 10 requests
  each at `temperature 0.7`:

  | model | family | `tool_choice` | tool calls |
  |---|---|---|---|
  | gemma-3-12b Q4_K_M | `gemma` | `required` / named | **0 / 10** each |
  | gemma-4-26B Q4_K_M | `gemma` | `required` | **0 / 10** |
  | gpt-oss-20b MXFP4 | `harmony` | `required` / named | **0 / 10** each |
  | Qwen3-4B Q8_0 | `chatml` | `required` / named | 10 / 10 each |

  0 of 40 on the families without a grammar, so it is a **400** now
  (`code: "tool_choice_unenforceable"`) on all three dialects. `"auto"` is
  untouched - Gemma-4 produced 1 of 10 there, and a best-effort call is what
  `auto` asks for.

  On `/v1/messages`, extended thinking is **opt-in**, as the dialect specifies.
  imp's server default (`think_budget = 0.5`) made a reasoning model reason on
  every request, so `content[0]` was a thinking block and `content[0].text` was
  empty for a client that never asked. Measured on `Qwen3.6-27B-Text-NVFP4-MTP`:

  | request `thinking` | `content` blocks | `content[0].text` |
  |---|---|---|
  | absent | `[text]` | `"Hi"` |
  | `{"type":"adaptive"}` | `[thinking, text]` | `""` |
  | `{"type":"adaptive","display":"omitted"}` | `[text]` | `"Hi"` |

  The block order was never the bug - Anthropic puts thinking first too. Only
  the default moved, and only on this dialect: `/v1/chat/completions` keeps
  `reasoning_content` as a separate field where no index shifts.

  Found while measuring: **gpt-oss tool calls are dropped entirely** - the model
  says in its own reasoning that it means to call the tool, and the response
  carries an empty `content` with `finish_reason: "stop"`. Filed as #1716; the
  400 above is what a caller sees for it now instead of nothing.

- **No shipped binary had a machine-readable output mode** (#1583). `--json`
  puts **exactly one JSON document on stdout** and every human line on stderr,
  on `imp-cli --bench` / `--perplexity` / `--prompt` and on `imp-bench`;
  `--interactive` refuses it, because a token stream is not one document.

  ```
  $ imp-cli --model "$MODEL" --bench --bench-pp 128 --bench-reps 1 --max-tokens 16 --json 2>/dev/null
  {"mode":"bench","model":"...","prefill_tps":5502.57,"decode_tps":438.59,"pp_tokens":128,
   "pp_ms":23.26,"tg_tokens":16,"tg_ms":36.48,"reps":1,"peak_vram_mib":11188}
  ```

  The promise is structural rather than audited: stdout is pointed at stderr
  for the whole run and the real stdout kept on a private fd, so a print site
  added later cannot break it.

  `scripts/gen_perf_baseline.sh`, `scripts/verify.sh` and
  `scripts/bench_gate.sh` read the JSON instead of regexing the table, which
  made the column layout a contract nobody had written down - and one whose
  spacing inside the parens varies with the magnitude (`(13310.12 tok/s)`
  against `( 148.58 tok/s)`). A missing key now aborts the run; an empty
  capture used to produce a median over fewer samples than the header printed.

  `--prompt --json` reports what stdout would have shown, not
  `decode(output_ids)`: the hidden stop and think markers stay hidden, so the
  document and the terminal agree.

- **Admission reserved for the prompt and the graph loop reserved for the
  whole generation** (#1635, #1636, #1662). Three ways the KV pool promised
  what it could not keep.

  `Scheduler::schedule` tested `can_allocate(prompt)` and ignored `max_tokens`,
  so a batch whose prompts all fit could run the pool dry mid-generation and
  the loser was cancelled after the client had already received part of the
  answer. It admits on prompt + `max_tokens` now, and the promise is **held**
  (`imp_kv_blocks_reserved`, new gauge) until the blocks are written - a test
  that is not held admits the next request against the same memory one round
  later. On a pool too small to ever hold prompt + `max_tokens` the reserve is
  clamped to the pool, which is the old behaviour: no admission rule can
  promise memory that does not exist.

  The trade, measured on `Qwen3-8B-Q8_0.gguf` with 8 concurrent
  `max_tokens: 1024` requests: at the default pool it costs nothing (551.3
  against 519.2 tok/s, inside the run spread). On a 150-block pool `main`
  truncates one to two of the eight answers per run and reports them as
  `finish_reason: "length"`, indistinguishable from a spent budget; this PR
  finishes all eight at **228.5 against 526.3 tok/s**. The reserve is sized by
  `max_tokens`, so the lever is `max_tokens`, and the server default of 8192 is
  its worst case.

  `can_allocate` also stopped counting live sequences as reclaimable. Its slow
  path summed the LRU list on the assumption that `evict_lru()` could hand
  those blocks back, while `evict_lru()` has had no production caller for
  exactly the reason that freeing a live sequence's KV corrupts it.

  `prepare_graph_loop` booked KV for the entire remaining generation before a
  burst that is bounded to `speculative.miss_burst`, `runtime.decode_burst` or
  16. Measured on `Qwen3-8B-Q8_0.gguf`, `max_tokens: 8192`, same 355-token
  answer both ways:

  | reservation | peak `imp_kv_blocks_live` |
  |---|---|
  | whole generation (before) | 514 |
  | the burst (after) | **26** |

  It was paid for out of the prefix cache, because `append_block` reclaims
  cached blocks when the free pool is empty. On a 600-block pool with a warm
  prefix, same 344-token answer: `imp_kv_blocks_cached` **176 -> 108** before,
  **176 -> 198** after.

  Third: a KV pool that does not fit halves and retries down to the 16-block
  floor instead of failing the load, with a WARN per attempt naming planned,
  retried and the shortfall in MiB. Everything that sizes that pool runs before
  the allocation, so all of it is a projection - #1631 fixed one wrong one, and
  #1662 shows that even a correct projection is not sufficient on its own.

- **Two binaries returned exit 0 after doing no work** (#1584). `imp-bench`
  counted invocations rather than measurements, so a host with no CUDA device
  printed "Benchmarks run: 4" and exited 0 with nothing measured; every bench
  entry point was `void` and could not report otherwise. They return `bool`
  now, the summary reads "run: N of M requested", and a shortfall exits 7.
  Measured: `imp-bench gemm` without `--gpus` is **exit 7** and "0 of 1", with
  a GPU **exit 0** and "1 of 1". `imp-server` likewise fell through a failed
  `listen_after_bind` to `return 0`, so a supervisor that restarts on non-zero
  did not restart a server that never listened.

- **Per-request log lines bypassed `diagnostics.log_level`** (#1582, first
  half). Eleven `fprintf(stderr, ...)` sites fire once or more per HTTP
  request, which is exactly when volume matters, and none of them reached the
  level check every `IMP_LOG_*` site in `src/` passes through. They are on the
  facility now, so they carry a timestamp and an origin and obey the level.
  Measured: three requests produce **3 lines at the default level and 0 at
  `--set diagnostics.log_level=warn`**. Startup and pre-logging failures stay
  on stderr deliberately. The second half of that issue - two disjoint
  request-id spaces - is a design decision and is left open.

- **The degeneration battery had zero call sites, and the gate that stood in
  for it saw one shape** (#1573). `tools/analysis/degen_suite.py` is 41 checks
  that exit non-zero correctly and that nothing ever ran; it is wired into
  `make test-server` now, where the running server it needs already exists.
  First run: **35 checks, 0 fail, 5 s**. Against `--kv-nvfp4` plus the residual
  knob it found a real one on its first attempt (stream and non-stream
  disagreeing at greedy) - added to #1708.

  The pre-push smoke gate also gained the two criteria the skill it stands in
  for already specifies: no token more than 4 times in a row, no 3-gram more
  than 3 times. The old distinct-token count could not see a loop: a stream
  with **15** distinct tokens in its last 32 passes it while repeating a 3-gram
  four times. The token floor is per-prompt, because this gate's own prompt is
  the "single-word factual" case the skill excepts - it answers in 11 tokens,
  one above a flat limit of 10.

  `verify.sh` also prints a UTC wall clock at the start and in the summary. Two
  GPU jobs from different sessions overlapped twice in one day, and "did that
  land inside my gate?" could not be answered from a log that carried no time;
  the repeat run that settled it (283.35 against 283.04 tok/s, harmless) cost
  more than the two lines. UTC because the script re-execs into a container
  whose clock is UTC while the host runs local time.

- **`json_schema`: a `\uXXXX` escape compiled to a literal `?`** (#1563). The
  schema string parser skipped the four hex digits and appended `?`. That is
  not an edge case: `json.dumps` defaults to `ensure_ascii=True`, so a schema
  round-tripped through any Python client arrives with every non-ASCII
  character escaped - and the same parser reads enum values, property names,
  `required` entries and `pattern`, so the compiled grammar then *forced* the
  model to emit `?` where the caller asked for a character. Escapes decode to
  UTF-8 now, surrogate pairs included; a lone surrogate becomes U+FFFD and a
  truncated escape ends the string rather than inventing one. Four CPU tests,
  all four red without the fix.

- **The regex constraint re-classified the whole vocabulary on every request**
  (#1568). `prepare_grammar` has skipped that work for an unchanged grammar
  since it was written; `prepare_regex` never had the check, so ~151K tokens
  were re-classified on the scheduler thread for every request - and a client
  that pins one pattern sends it on every request. Measured on
  `Qwen3-4B-Instruct-2507-Q8_0.gguf`, same pattern eight times, median of
  requests 2-8: **73.0 ms before, 37.0 ms after (-49.3%)**.

- **A growable KV pool zeroed new blocks on stream 0 and published them to a
  non-blocking stream** (#1652). `cudaMemset` runs on the legacy default
  stream; the engine decodes on a `cudaStreamNonBlocking` stream, which by
  construction has no ordering relationship with it - so a memset could retire
  *after* the first KV write into the same blocks and zero live KV. On a
  36-layer model that is 72 unordered memsets over exactly the blocks the next
  decode step fills. Stream 0 is synchronised before the new capacity is
  published; growth is rare, and the path already commits driver pages.

- **`max_batch_size` above the decode-graph pool ran eager, silently** (#1646).
  Every graph path is gated on `n_sequences <= 64`, so a larger configured
  batch fell to an eager forward with no clamp, no warning and no log line.
  Measured on this box, graphs on against off: **454 vs 190 tok/s**, i.e. the
  configured value costs 2.4x decode the moment it exceeds the pool. Not
  clamped - the value also bounds admission and KV sizing - but said out loud,
  once, where the number is resolved.

- **The multi-sequence residual metadata buffer is persistent** (#1648). It was
  `cudaMallocAsync`'d every decode step and its address baked into a captured
  `forward_logits` graph that is then replayed, with no invalidation watching
  it. That only ever worked because the default pool's release threshold is
  pinned to `UINT64_MAX` so the same address came back - a pool setting, not an
  invariant the graph path asserts. Allocated once beside `d_kv_slot_buf_`,
  strided by capacity so a graph captured at one batch width stays correct at
  another. It does **not** fix that path: measured on
  `Qwen3-8B-Q8_0.gguf` with `--kv-nvfp4` and residual on, six concurrent
  requests fault identically before and after (106998 / 111543 `illegal memory
  access` lines), while `runtime.cuda_graphs=never` gives 0 and six correct
  answers. Filed as #1708.

- **`json_schema`: an unconstrained `integer` had no digit bound** (#1540). At
  the server's default temperature the sampler could sit in the digit state and
  emit `1020000000000000000000000000000000000000` for a population field - a
  value no int64 consumer can read back; at temperature 0 the same request
  answered `13528079`. The FSM stops the digit run at 19, int64's width, and
  masks further digits so the model closes the value instead. `number` is
  unchanged: there the digits carry precision, not magnitude.

- **A checkpoint's unloaded MTP head is visible in `/health`** (#1537).
  `speculative.mtp_k` defaults to 0, so a checkpoint that ships a head runs
  without a documented +8 to +22% decode, and the only notice was one INFO line
  an operator running a container never sees. `GET /health` reports
  `mtp_head_available` with the trade. Measured on `Qwen3.8-27B-NVFP4`: present
  by default, absent with `--set speculative.mtp_k=2`, where the head loads
  (15 tensors, 0.79 GiB). The default is unchanged - turning it on for everyone
  costs VRAM and is a decision, not a fix.

- **What `runtime.deterministic` covers is now written down, and gated**
  (#1574). It reaches four kernel sites through
  `process_diag_deterministic_gemm()`; `gemm_cutlass_grouped_3x.cu` - the
  primary GEMM for NVFP4 weights and every GGUF quant - reads none of them,
  while the doc said "GEMM" without scoping it. Measured on
  `Qwen3.8-27B-NVFP4`, three fresh processes per arm, teacher-forced NLL: **on
  1.3113 / 1.3113 / 1.3113, off 1.3113 / 1.2889 / 1.2889** - so the mode does
  make that checkpoint reproducible, through the sites it does cover, and what
  is missing is the guarantee rather than the effect. Greedy bytes were
  identical in all six runs and could not see any of it. Known limit 5 in
  `docs/DETERMINISM.md` names the uncovered path, and
  `tools/check_determinism_sites.py` fails when the code's sites and the doc's
  list drift apart. Second hole closed: `reselect_algo_for_entry` replaced the
  warmup-validated algo with a heuristic pick on a runtime matmul failure, with
  no deterministic check - it now refuses in deterministic mode instead.

- **The only end-to-end determinism gate never ran** (#1575).
  `*DetEvalE2ETest*` takes its `GTEST_SKIP` branch unless a model env var is
  set, and the pre-commit hook's "full suite" stage (`make test-gpu`) set none -
  so the gate existed and executed nowhere except a target run by hand.
  `test-gpu` runs it explicitly now, with only the two variables it needs.
  Measured: 6 tests, 74 s.

- **`--use_fast_math` is named as part of the determinism envelope** (#1576).
  Every CUDA TU is compiled with it in both shipped configurations, which is
  fine and deliberate - but it means the guarantees are about one binary, not
  one commit. `docs/DETERMINISM.md` says so, and the eval recipe now says to
  pin the image.

- **The ITL histogram measured a per-request mean on the wrong ladder**
  (#1577). `imp_inter_token_seconds` observed one value per request - the mean
  - on the request-duration bucket ladder, whose first bound is 5 ms. imp
  decodes at 300-450 tok/s, so every observation landed in that first bucket
  and `histogram_quantile` returned a function of the bounds rather than of the
  data. It is one observation per token now, on a millisecond ladder. Measured
  on a live server, four requests: 4 observations in one bucket before, **39
  observations spread over three buckets** after (5 under 2 ms, 34 under 3 ms,
  39 under 5 ms).

- **TTFT was recorded on the streaming path only** (#1578), while
  `imp_requests_total` counted both - so the histogram described half the
  traffic and did not say which half. The non-streaming path records it at its
  first token. Measured: 3 non-streaming plus 1 streaming request produce 4
  observations, not 1.

- **`imp_requests_failed_total` counted 5xx only** (#1579). Every refusal this
  server is designed to make is a 4xx (`tools/imp-server/CLAUDE.md`), so the
  error counter was blind to the entire designed error surface.
  `imp_requests_rejected_total` is its own series, because "the server broke"
  and "the server refused" want different alerts.

- **Nothing measured queueing or batching** (#1580).
  `imp_queue_time_seconds` is the admission wait with prefill excluded, so a
  busy server can be told from a slow one; `imp_decode_batch_{steps,rows}_total`
  and `imp_decode_batch_max` say how many sequences actually decoded together.
  Measured with six concurrent requests: `decode_batch_max 6`, 775 rows over
  289 steps (2.68 mean), and 5 of 10 queue-time observations above 5 ms.

- **The shipped Grafana dashboard plotted only last-value gauges** (#1581). Six
  panels added, all percentile timeseries off the histograms that already
  existed: request duration, TTFT, ITL, queue time, decode batch size, and
  refusals against failures.

- **The YaRN RoPE branch computed its angle in float and never reduced it**
  (#1630). #1316 fixed exactly this in `rope_forward`'s other two branches; the
  YaRN one kept calling the fast intrinsics on an unreduced argument, and the
  long-context regression test could not see it because it runs at the default
  `ext_factor = 0.0f` and so takes the linear branch. Both halves are fixed -
  the angle is formed in double at all four call sites and reduced before the
  intrinsic - and a second test drives the YaRN branch against double truth to
  position 131071. Against the unfixed kernel it fails at that position.

- **Quantised paged-decode kernels dereferenced the `-1` block-table sentinel**
  (#1678). StreamingLLM eviction writes it, the FP16 kernel has skipped it as
  defense-in-depth since #963, and the FP8, FP8-tile, INT8, INT4, NVFP4 and
  NVFP4-TC twins read it straight into a pointer. 12 guards plus the tiled
  kernel, which prefetches through a `cp_async` ring and so clamps the address
  and drops the tokens with its validity mask instead of skipping the block.
  Measured cost over 10 alternating runs on `Qwen3-8B-Q8_0.gguf` with
  `--kv-fp8`: **not separable from the noise** - median 384.88 against 396.41
  tok/s while the arms' own spread is 4.1% and 6.4%, and the guarded arm is
  faster in 4 of the 10 paired rounds.

- **The FMHA tile table named three `Bq` the selector never picks** (#1679).
  Its first three branches compare against `max_smem / 2`, so at hd=64 it takes
  Bq=64 (the comment said 128) and at hd=96 and hd=128 it takes Bq=32 (the
  comment said 64). Corrected in the kernel comment and in
  `docs/internals/KERNELS.md`, computed from `compute_smem_sm120` against the
  measured `cudaDevAttrMaxSharedMemoryPerBlockOptin` of 101376.

- **`/v1/messages` held the first SSE byte behind a 100 ms poll** (#1558). The
  wait existed so `message_start` could carry cache accounting, on the claim
  that it cost no measurable TTFT - and it inverted against its own
  justification: it exits on the first iteration when the queue is empty and
  runs the full 100 ms when the request is queued, which is when TTFT matters.
  Measured on `Qwen3-4B-Instruct-2507-Q8_0.gguf`, 8 concurrent streams, time to
  `message_start`: **median 118.5 ms before (max 121.0), 11.4 ms after (max
  12.8)**. The final `message_delta` already re-reports the accounting.

- **`thinking: {"type": "adaptive"}` was a no-op** (#1560). It is the on-mode
  current SDKs send, matched neither branch, and set nothing - the request ran
  at the server's default `think_budget` while the client believed it had
  configured thinking. `display: "omitted"` is honoured on both transports
  (the model still reasons, the block is not returned), and `budget_tokens: 0`
  with `type: enabled` now disables thinking instead of leaving the default.

- **`thinking` blocks carry a `signature`, and the stream emits
  `signature_delta`** (#1555). The field did not exist anywhere in the server
  while Anthropic's SDKs round-trip it. It is a deterministic digest of the
  block text, not an attestation: it proves the block came back unedited and
  nothing more, and the code that emits it says so.

- **`/v1/models` advertised a context the KV pool cannot serve** (#1542). The
  resolver's `max_seq_len` is a plan and the pool is clamped after it, so a
  prompt between the two was accepted as servable and was not. Measured on
  `Qwen3.8-27B-NVFP4`: the log plans 131072, the pool holds 96960, and all four
  probes (`/v1/models`, `/props`, `/info`, `/health`) now answer 96960.

- **`anthropic-version` and `anthropic-beta` are read** (#1562). Both were
  ignored, so a beta-gated request got a 200 and a response that does not
  implement it. They are echoed back, and an unknown beta warns once per value.
  Neither is enforced - refusing a request that omits a header imp does not
  need would break more than it fixes - and `docs/API.md` states the asymmetry.


- **`/v1/messages` never reported which stop sequence ended a turn** (#1550).
  A match came back as `stop_reason: "end_turn"` with `stop_sequence: null` on
  both transports; the Anthropic value `"stop_sequence"` was produced by no
  code path. The matched text now rides out of the holdback matcher and the
  non-streaming path alike. Measured on `Qwen3-4B-Instruct-2507-Q8_0.gguf` with
  `stop_sequences: ["4"]`: `stop_reason: "stop_sequence"`, `stop_sequence: "4"`,
  streaming and not. While making the match reportable, the matcher started
  cutting at the **earliest** occurrence rather than at the first list entry
  that occurs anywhere - list order shipped the text between two stops.

- **A 429 on `/v1/messages` came back in the OpenAI envelope** (#1551). Both
  pre-routing guards wrote `{"error":{...}}` with no top-level `"type":"error"`,
  so an Anthropic SDK could not classify it, twenty lines above an auth path
  that did branch. One helper now picks the envelope from the path, and the six
  sites that spelled the test out use it.

- **Anthropic error types are Anthropic's** (#1556). `server_error` and
  `capacity_error` are this server's inventions and were emitted at seven sites
  plus forwarded verbatim through the non-streaming shim. They map to
  `api_error` and `overloaded_error`; anything unrecognised falls back on the
  status. `content_filter` -> `refusal` for the same reason.

- **A mid-stream fault is an `error` SSE event, not a completed turn** (#1552,
  #1553). The event did not exist: a request timeout arrived as `stop_reason:
  "max_tokens"` (indistinguishable from the model reaching its budget) and an
  admission refusal as `"capacity"`, which is not an Anthropic stop_reason at
  all, while the non-streaming path answered 503 for the same condition.
  Measured with `--request-timeout 1`: `event: error` with
  `{"type":"timeout_error"}`.

- **`tool_result.is_error` was read by nothing** (#1557). A failed tool became
  an ordinary successful `role: "tool"` turn, so the model was told the call
  worked. The failure is labelled in the content, which is the only channel the
  OpenAI tool turn has.

- **Every `/v1/messages` response carries a `request-id`** (#1561), and error
  bodies repeat it as `request_id`. Neither existed anywhere in the server.

- **Jinja: `{% set x %}...{% endset %}` printed its body and left the variable
  empty, and macro default parameters never parsed** (#1565, #1566). The block
  form of `set` is what Gemma-4's shipped `chat_template.jinja` builds
  `captured_content` with: `endset` was one of the tags the parser skipped
  silently, so the body rendered inline and `captured_content | trim | length`
  was always 0. Macro defaults tested for token `OP "="`, which the lexer never
  emits for a bare `=` (it emits `ASSIGN`), so `is_nullable=false` became two
  extra positional parameters. Measured on a minimal template: before
  `... of France?] LEN[0]`, after `OUT[... of France?] LEN[30]`.

- **Jinja: an unsupported tag is a parse error naming the tag, not a silent
  skip** (#1565). `parse()` returned true unconditionally, so
  `ChatTemplate`'s "fall back to the hardcoded template" branch could never
  run and an unimplemented construct produced a wrong prompt with no log line.
  `{% raw %}`, `{% include %}`, `{% filter %}`, `{% block %}` and an unbalanced
  end tag now fail with `unsupported or unbalanced tag: {% <name> %}`;
  `{% generation %}` stays a no-op because it does not affect rendered text.
  All 15 chat templates in this project's model directory still parse.

- **The HF tokenizer-parity test ran for the first time** (#1569, #1570). It
  needed `IMP_TEST_GOLDEN`, which nothing in the repo set, against a golden
  file that was never committed - so it skipped on every run there has ever
  been. The golden is now a committed header
  (`tests/refs/tokenizer_golden_qwen3.h`, generated by
  `tests/refs/gen_tokenizer_golden.py`), which also removes the hand-written
  JSON scan that cut each case at the first `}` and therefore never checked
  the one case containing `{"key": "value"}`. The bar is every case rather
  than 80% of them, `decoded` is asserted where it used to be generated and
  ignored, and the corpus grew 20 -> 32 with more whitespace runs (the #657
  class) and chat-control literals. Result on
  `Qwen3-4B-Instruct-2507-Q8_0.gguf`: 32/32 encode and 32/32 decode.


- **Growing a KV pool with sliding-window layers wrote past the layer's own
  region** (#1699). `commit_blocks_` zeroes newly committed blocks with one
  memset per layer sized `(blocks - first_new) * layer_block_bytes_[l]`, but a
  windowed layer's region is `swa_max_blocks_` blocks, not `max_blocks_` (24
  against 256 on the failing configuration). The commit loop directly above has
  that clamp and says so; the memset loop had the same arithmetic and none. For
  the last windowed layer the write leaves the reservation:
  `cudaErrorIllegalAddress`, which is sticky, so one fault took 36 suites down
  with it. For a windowed layer that is not last, the overrun lands in the next
  layer's live KV and zeroes it silently, which is the worse half. Measured on
  the same invocation: 73 failures and 21 illegal accesses before, 0 and 0
  after.

- **Admission could starve a long prompt, and two knobs named `max_batch_size`
  parked admitted rows** (#1634, #1637). The pending queue is re-sorted
  shortest-first on every arrival, which is deliberate against head-of-line
  blocking and unbounded on its own: under sustained short traffic a long
  prompt is overtaken every round forever. Aging bounds it - a request waiting
  `Scheduler::kAgingRounds` rounds sorts ahead of everything younger, ties by
  length - so the property survives and the starvation does not.
  `docs/ROADMAP.md` said "scheduling is arrival order", which it never was;
  corrected in place with the date. Separately, `EngineConfig::max_batch_size`
  caps admission while `runtime.max_batch_size` truncates the decode batch, and
  when the second was smaller the rows admitted beyond it were prefilled, held
  their KV and never decoded until a head row finished. Admission is clamped to
  the smaller of the two and logs that it did.

- **The `compute_120f` PTX fallback is assembled in CI** (#1650). It ships as
  `code=compute_120f`, the PTX-only form, so `ptxas` never ran over it and the
  first thing that would was the driver's JIT on a GB203 - a card nobody in
  this project owns. `scripts/check_ptx_fallback.sh` extracts every PTX image
  from a built artefact and assembles it; no GPU needed, since ptxas is a
  compiler. Measured on `libimp.a`: all 155 images assemble for `sm_120`. It
  runs as the separate `PTX fallback` job, which builds the `imp` library with
  the fallback on, because the required `Build` job configures
  `IMP_DISABLE_120F_FALLBACK=ON` and its binary carries no PTX at all. The
  second gencode costs +53.1% device-compile time over the three heaviest TUs
  (47278 ms against 30886 ms), which is why `Build` keeps its opt-out.

- **`"speculative": false` left two of three drafters running, and three
  server decisions had no counter** (#1639, #1640, #1641). The documented
  per-request switch fed only the n-gram matcher: the MTP head and token
  recycling kept drafting and the verify step kept running for a caller who had
  turned speculation off. It now covers all three (`false` disables; `true`
  still cannot conjure an MTP head the checkpoint lacks), and the request field
  is named `spec_override` rather than `spec_ngram_override`. `/metrics` gained
  `imp_requests_timed_out_total` (a `--request-timeout` kill is
  `finish_reason: "length"` on the wire, indistinguishable from a spent budget),
  `imp_kv_pressure_rejections_total` and `imp_kv_pool_growths_total`. The
  pressure counter fires at four of the six cancellation sites: a failed
  metadata allocation and a snapshot mismatch are different faults, and both
  now carry a comment saying they are excluded on purpose.

- **The perf gate measured a different quantity than the pin it compares
  against, and two CI jobs claimed coverage they do not have** (#1600, #1624,
  #1625, #1685). `scripts/bench_gate.sh` benched with n-gram speculation ON
  while `tests/perf_baseline.json` states `speculative.ngram=false` in its own
  `methodology` field; both scripts pass the flag now, and
  `docs/internals/BENCHMARKING.md` carries a table of the remaining differences
  instead of calling them one gate. The gate prints the pin's date, age and
  model, and warns above 30 days: the measurement contract is single-session,
  and host drift over a month (4.01 % measured on this box between runs hours
  apart) is larger than the gate can tell from a code change. The CI job that
  ran `pytest -m nomodel` is called `Real API contract (model-less)` now and
  prints how many tests it deselected; the generation half, and the absence of
  any server-side perf gate, are in `LIMITATIONS.md` rather than implied by a
  green check.

- **Eight places where the OpenAI surface answered instead of refusing, or said
  nothing about itself** (#1590, #1591, #1593, #1595, #1596, #1598, #1599,
  #1602). `response_format` with an unknown `type`, or a known type whose
  payload is missing, was dropped silently and the request answered as free
  text with 200; it is a 400 now, because a constraint that did not apply and
  one that did look identical to the caller otherwise. `best_of > 1` was
  accepted and ignored: also a 400, since imp generates no candidate set.
  `finish_reason` shipped `cancelled` and `capacity`, neither in the OpenAI
  enum, sending clients through their default branch; both map to `length`.
  The streaming path wrote a server-authored English sentence into
  `delta.content` where the non-streaming path wrote nothing, so the two
  transports disagreed about the same request; it goes to the log now.
  `error.param` and `error.code` exist on the shared envelope, so a context
  overflow is `context_length_exceeded` rather than an English sentence.
  `GET /v1/models/{id}` is registered, so `client.models.retrieve()` no longer
  404s on the served model. `system_fingerprint` is emitted on all four
  response shapes. And `docs/API.md` states the four sampling defaults that are
  not OpenAI's, including one the issue did not name: **`top_k: 0` is not off,
  it is 50**, a tighter truncation than the 40 default.

- **Streamed logprobs were absent whenever a `stop` sequence was set, and
  `/v1/completions` returned the wrong shape** (#1588, #1589, #1601). The
  streaming driver attached per-token logprobs only on the branch taken when a
  request carried no `stop`; with any stop present every chunk went out through
  the logprob-free writer. Measured against a real server, Qwen3-4B-Q8_0,
  `stop` set: 0 of 8 chunks carried logprobs before, 5 of 10 after.
  `/v1/completions` returned the **Chat** object (`{"content":[...]}`) on a
  `text_completion` response, so an SDK reading `.logprobs.tokens` found
  nothing; it returns `{tokens, token_logprobs, top_logprobs, text_offset}` now,
  and streams one chunk per token with its own offset (verified: every streamed
  offset equals the length of the text reassembled so far). Both shapes come
  from `utils.cpp` so they cannot drift apart again, and the token attribution
  behind them is a pure component in `stream_pipeline.h` with 14 CPU-lane tests
  covering it plus `safe_token_json` / `token_bytes_json`, which had no test in
  any lane.

- **Four tools that described themselves wrongly** (#1585, #1586, #1587,
  #1663). The pre-push gate's gtest filter carried `AttentionTest.*`, a suite
  renamed away before the pattern was added on 2026-04-27: gtest reports
  success for a filter that matches nothing, so the only gate that runs CUDA
  kernels against correctness ran **zero attention tests for four months**. The
  corrected pattern adds 67 tests and 2 seconds (3 s / 268 to 5 s / 335), and a
  new `guard_verify_filter` fails when any pattern matches nothing. `CLAUDE.md`
  priced `verify-fast` at 90 s while the target's own prerequisite is a full
  image build; measured, the script half is 37 s and the build is what costs
  minutes. `docs_lint.py` walked gitignored paths, so a local scratch directory
  produced 160 errors on every run and the working answer became a `grep -v`.
  And the ten-value `ImpError` taxonomy never reached a process exit code:
  every binary collapsed onto 1, so a caller had to parse English to tell "no
  such file" from "out of VRAM". Exit codes are the taxonomy, 1 to 9, and
  `imp-quantize`'s undocumented 2 for usage errors is now 1 like everywhere
  else. The teardown guard added with #1632 was itself a pure negative test
  (a grep that passes when it finds nothing, which is also what it does when
  pointed at the wrong file); it now asserts the six replacement calls are
  present too.

- **Three things a request left behind when it did not end normally** (#1632,
  #1633, #1644). Six cancellation sites in the scheduler freed the sequence's
  KV and never released its recurrent-state slot; the pool is fixed-size, and
  an empty one puts every later sequence on `id % cap` aliasing, which is two
  live sequences sharing one SSM state. They go through one teardown helper
  now, and a CPU-lane guard fails if a seventh site frees KV directly. A
  request cancelled while still queued was promoted anyway, because only the
  active list was filtered by status, and the promotion overwrote `CANCELLED`
  with `PREFILLING`: a full generation ran, holding KV and a batch slot, for a
  client that had already disconnected. And on the non-pool prefill path a
  sliding-window model leaked one SWA block table per chunk, because
  `free_prefill_buffers` had no parameter for it and only the allocation-failure
  path freed it.

- **One request could cost the server an unbounded amount of work, and two of
  the limits keyed on what the client wrote** (#1614, #1615, #1616, #1617,
  #1618, #1619, #1622). The per-IP rate limit preferred `X-Forwarded-For`
  whenever present, so varying one header both bypassed the limit and added a
  permanent tracker entry; the header is now believed only from a peer named by
  `--trusted-proxy`, and buckets that go quiet are evicted. Rate limiting
  covered seven exact paths, so `/tokenize`, `/v1/messages/count_tokens` and
  `/admin/*` were reachable at any rate; it now covers everything except
  `/health` and `/metrics`. `n`, rerank `documents`, embeddings `input` and
  `logit_bias` each multiplied one request's work with no ceiling and are
  capped by `--max-n` (8), `--max-batch-items` (512) and `--max-logit-bias`
  (1024). `logit_bias` also cost one **blocking** device-to-host copy per entry
  per decode step in three copied loops; it is one upload and one kernel now.
  The 404 envelope echoed the raw request path through `json::dump()`, which
  throws on ill-formed UTF-8, turning a 404 into a 500 with an empty body. And
  the shipped compose file published on every interface with no way to switch
  authentication on: the host binding is `127.0.0.1` by default and
  `IMP_API_KEY` reaches `--api-key`. Read, write and keep-alive limits are
  configured rather than inherited from whatever cpp-httplib defaults to.

- **A checkpoint could size imp's allocations, its parser stack, and the path it
  opens** (#1611, #1612, #1613). A layer index parsed out of a tensor name went
  straight into `resize`, and `sizeof(TransformerLayer)` is 9680 bytes, so
  `model.layers.2147483000.…` asks for 18.9 TiB; `num_hidden_layers` in
  `config.json` and `block_count` in GGUF reach the same `resize` without a
  tensor name at all. Declared counts are now refused above 1024 layers / 4096
  experts, an index out of a name is dropped with a counted warning, and
  `std::atoi` is gone: it returned 0 for `"4294967296"`, so that name silently
  overwrote layer 0. Shard filenames from `model.safetensors.index.json` are
  concatenated onto the model directory and were opened and mmapped as given,
  `../` included; they must now be bare filenames. Both recursive-descent
  parsers are depth-capped: measured, `JsonParser` takes SIGSEGV before 40 000
  nesting levels on an 8 MiB stack while a SafeTensors header may declare
  128 MiB, and the Jinja template parser, whose input is the `chat_template`
  inside the model file, does the same.

- **A paged decode launcher answered an unserved `head_dim` by leaving the
  output unwritten** (#1674). Seventeen sites logged an error and returned, so
  `O` kept the previous layer's `attn_out_` and the answer was silently wrong -
  the failure mode `SETTLED` S-22 exists to forbid, while the prefill chain
  throws for the same class of miss. They throw now, and
  `paged_attention_serves_head_dim()` refuses the dtype at init with a fallback
  to FP16 KV, the way the sink guard beside it already did. NVFP4 serves no
  head_dim 96; nothing said so anywhere.

- **Sink models lost the FMHA chunk carve-out** (#1675). `max_safe_prefill_chunk`
  still treated learned sinks as cuBLAS-only and skipped all three no-clamp
  returns for them, although #992 made the FP16 WMMA FMHA tier sink-capable and
  the dispatch routes sinks straight there. gpt-oss-20b prefill on a quiet card,
  median of 3 runs each: **24289 -> 35579 tok/s at pp4096 (+46.5 %)**, chunk
  sizes 432/832/1072/1760 -> a flat 2048. Decode unchanged (157.9 -> 157.4, both
  arms spread ~3 %).

- **`attention.fa2_fp16qk="never"` was not an off switch above the threshold**
  (#1676). It is documented as restoring the materialized path and did so only
  below `fmha_prefill_threshold`; above it the FMHA chain re-entered the same
  FA2 kernel with `fp16_qk=true`. The explicit fp8-QK opt-in (`never` together
  with `fp8_fmha=on`) still takes FA2, which is what that pair is for.

- **`ATTENTION_DISPATCH.md`'s decode table named one kernel per dtype** (#1677)
  where each launcher fans out over up to five, and its FP16 row named a symbol
  that does not exist in the tree. Rewritten as launcher plus the kernels it can
  pick, with the head_dim coverage that #1674 made explicit.


- **A second `ImpContext` in one process was accepted and then broke both**
  (#1629). `imp.h` told callers to create one context per thread; the engine
  arena and the graph-slot pool are process-global, the second
  `engine_arena_open()` returned `InvalidArgument` into a discarded value, and
  the first `imp_context_free()` released both out from under the other. A
  second LIVE context is refused now; sequential create/free/create is
  unaffected. The arena's INFO line also printed "N MiB reserved" before the
  open and regardless of its result.

- **Green-context reconfiguration destroyed both streams with work in flight**
  (#1656): `reconfigure()` runs from `step_schedule()` when the prefill/decode
  mix changes, `cudaStreamDestroy` does not wait, and the replacement streams
  carry no ordering against the old work. They are drained first now. Not
  reachable on sm_120 - see the new `LIMITATIONS.md` entry on why green
  contexts fall back to ordinary streams here.


- **`/v1/messages` and `/v1/responses` built and dumped a JSON object for every
  emitted token** (#1657), which is what the shared writer's own header forbids
  on the hot path and what `/v1/chat/completions` stopped doing when it got
  `SSEChunkWriter`. Both now build the constant part of the frame once per block
  and only escape the token between the halves. Measured in isolation: 0.568 us
  per delta against 0.006, a factor of 87. Wire output is byte-compatible -
  same event count, same key sets, same reassembled text including non-ASCII,
  checked against a recording from the pre-fix binary.


- **`--set` accepted any value for 157 of the 185 bound keys** (#1627). The key
  half was rejected, the value half was not: `parse_bool`/`parse_int`/
  `parse_float` returned the current value for input they could not read, with
  no warning, so `--set server.prefix_cache=disabled` kept the default and said
  nothing. `stoi` also stopped at the first non-digit, making `16k` parse as 16.
  Both are a rejection now, in `--set` and in `imp.conf`.

- **`speculative.batch_rr` could not be set** (#1638). A default-on scheduling
  switch read on the decode path (`engine_scheduler.cpp:1422,2882`) whose own
  comment calls it a kill switch for A/B, bound to no config key.

- **`runtime.debug_raw` did four of its seven effects through dead env vars**
  (#1628). `IMP_NO_WARMUP`, `IMP_DETERMINISTIC_GEMM`, `IMP_NO_EXPERT_CACHE` and
  `IMP_GDN_REF` are read by nothing in the tree, so warmup, deterministic
  cuBLAS, the MoE expert cache and the GDN scan all stayed at their normal
  settings while the log line and `imp.conf.example:97` said otherwise. All
  four are config assignments now; the switch each stood for existed.

- **The `clang-tidy` CI job had never linted a file** (#1626). Its first `git`
  call died with exit 128 (`dubious ownership` - the container UID is not the
  checkout's owner), the file list came back empty, and `continue-on-error`
  reported green. It trusts the checkout now, and a failing `git diff` is an
  error rather than an empty list.

- **`prefill_chunk_size` had no `imp.conf` key** (#1645) while the knob that
  merely caps it did. It sets the TTFT/ITL trade for every prefill and was
  reachable only from the CLI and a per-request override. `runtime.prefill_chunk_size`
  now, CLI wins over the file. Two comments documenting the retired default 512
  are corrected to 2048.

- **`runtime.debug_raw` printed `graphs=0(none)`** (#1658): "graphs are off,
  reason: graphs still enabled". It wrote `use_cuda_graphs = 0` directly instead
  of going through `demote_graphs_`, so the reason stayed `None`. It has its own
  reason now.

- **`make gen-perf-baseline` had no GPU guard** (#1623) while every other bench
  target does - the one target that re-pins what the perf gate compares against.


- **Twelve stale or self-contradicting documentation claims** (#1543, #1594,
  #1651, #1668-#1673, #1680-#1682, #1684). The load-bearing ones: `CLAUDE.md` and
  `AGENTS.md` told every agent that sm_120a has no TMA-WS grouped GEMM, which
  the shipped cubin contains; `SM120.md`'s decode roofline was off by 1023x and
  the "~28:1 memory:compute ratio" was derived from that quotient (it is
  ~28,000:1); `MODELS.md` told operators to bound KV with `--max-seq-len`, which
  exits 1 on `imp-server` (the two engine log lines that gave the same advice are fixed below, #1681); the quickstart's first command needs an image nothing
  in the quickstart builds; seven `FEATURES.md` rows were green without a gate.
  Two numbers were **withdrawn rather than corrected**: the MoE host-offload LRU
  row had four values for one measurement and the checkpoint is not on this host
  to re-run it (#1669), and the CI-lane case count is a command now rather than
  a literal, having gone 248 stale in nine days (#1673).

- **`sync_docs.py` published a provenance block it made up** (#1684):
  `cuda=13.3` and `commit=1e4fad60` were string literals overwriting a baseline
  that records `"cuda": "unknown"` and no commit at all. It reads the file now.
  `gen_perf_baseline.sh` captures both going forward - its CUDA probe was
  `a | b | c || fallback`, and sed exits 0 on empty input so the fallback never
  ran. Verified in the build container: 13.3 instead of empty.

- **`docs_lint.py` promised checks it did not run** (#1683). The header claimed
  all seven checks fail the build while staleness only warned, and the
  frontmatter error named four fields while one was validated: `audience:` and
  `commit:` were read by no line. Both are checked now, and a document edited
  since the commit it claims to be verified against is reported - 41 of them
  are. That check counts edits to the file, not commits to the repo: a
  threshold on repo commits was the first attempt and did not fire on the case
  that motivated it.

- **The engine told server operators to use a flag that kills the server**
  (#1681). `engine_kv_cache_init.cpp:432,459` say "lower --max-seq-len"; both
  messages are shared by imp-cli and imp-server, and `imp-server --max-seq-len N`
  exits 1. They name `--set runtime.max_seq_len=N` now.


- **A nested `tools[].function.parameters` crashed the whole server** (#1607).
  Every parser on the request path is recursive and none bounded depth,
  nlohmann included and it runs first: measured here, 50 000 nested arrays parse
  and `dump()` fine and 100 000 segfault the process, i.e. ~100 KB of body
  against a 100 MiB cap, unauthenticated, taking every in-flight stream with it.
  Bodies deeper than 100 levels are now a `400` at all nine request-parse sites,
  and `json_string_to_value` and the `tojson` walker have their own caps behind
  that. The check does **not** live in the pre-routing handler: httplib calls
  that before the body is read, where `req.body` is empty, and a 10 000-level
  body still returned 200 from there.

- **Streamed tool arguments arrived as U+FFFD wherever a multi-byte character
  crossed a delta boundary** (#1554). `StreamToolCallFilter` holds back
  `close_tag_.size() - 1` **bytes** so a partially arrived close tag cannot leak
  into the arguments, and that cut lands mid-character; each half is
  JSON-encoded into its own SSE delta, where `dump_safe` substitutes. Measured
  on Qwen3-8B-Q8_0 with a forced `tool_choice`: 10 replacement characters in one
  argument, 0 after the fix, with the non-streaming control clean throughout.
  The buffered 48-byte chunker was hardened at the same time, but it is not the
  path a shipped model takes here.

- **`image_url` was an SSRF primitive: any host, any port, redirects followed,
  no size cap, no read timeout** (#1610). An unauthenticated request body chose
  where the server connected, which on a container host means loopback, the
  compose network and the cloud metadata address. Measured, not read: with a
  listener in the server's own network namespace, the pre-fix binary fetched
  `http://127.0.0.1:9999/` on request; the fixed one does not, with the flag off
  or on. Remote fetching is now behind `--allow-remote-images` (default off);
  with it on the destination is resolved and refused if loopback, link-local,
  RFC1918, CGNAT or ULA, redirects are not followed, the body is capped at
  32 MiB and reads time out at 10 s. The error string is uniform and no longer
  echoes the URL, so it cannot report which ports are open.

- **`imp-server` did not start at shipped defaults on the repo's own
  perf-baseline model** (#1631). `imp-server --model Qwen3-8B-Q8_0.gguf` on an
  idle 32 GB card ended in 537 CUDA out-of-memory lines and exit 1: the planner
  cross-checks its NVFP4 heuristic against the storage planner's projection but
  only acted on a 2x divergence, and this model diverges 1.35x (6100 vs 4511
  MiB), so the KV pool took the difference and the first cuBLASLt call had
  nothing left. Any divergence now raises the reserve. The pool is smaller
  (11390 to 7079 blocks, 105136 tokens of capacity) and the server answers in
  3 s. `scripts/test_server_default_start.sh` gates it, wired into
  `make test-server`, because every other server battery boots with capacity
  flags and the default configuration was covered by none of them.

- **`json_schema`: two shapes desynced the parser and truncated the rest of the
  schema** (#1564). `additionalProperties` as a schema object and a non-string
  `enum` member each hit a parse helper that returns a default without consuming
  input, so every key after them was dropped. With `properties` gone the request
  silently became `json_object`; `{"enum":[1,2,3]}` constrained the model to the
  empty string. The object form of `additionalProperties` now parses (its
  constraint on extra keys is not enforced), a non-string `enum` is a `400`, and
  trailing or unclosed input fails the parse instead of returning a partial tree.

- **`json_schema`: assertion keywords are refused instead of dropped** (#1567).
  `minimum`, `maximum`, `multipleOf`, `allOf`, `not`, `uniqueItems` and thirteen
  more were accepted and ignored, so a caller who bounded a field got an
  unbounded grammar at HTTP 200. They are a `400` now, per the contract in
  `docs/API.md`. `const` is implemented. Annotations (`format`, `title`,
  `description`, `default`) stay ignored. **Behaviour change for clients that
  send these keywords today.**

- **Three request-driven parsers had no cost bound** (#1608, #1609). Nesting
  depth mapped 1:1 onto stack frames in the schema, regex and GBNF parsers
  (`((((` is one frame per byte), and the regex `{n,m}` quantifier cloned its
  atom `n` times with no cap: `a{2000000000}` ran a two-billion iteration
  allocating loop on an HTTP worker thread, at admission, before the engine
  lock. Depth is capped at 64, repeats at 1024 (matching the GBNF parser's
  existing bound) and one pattern at 100k NFA states.

- **Four out-of-bounds accesses in the model-file parsers, all reachable from a
  checkpoint directory before any inference runs** (#1603, #1604, #1605, #1606).
  A SafeTensors tensor was validated with one element width and read with
  another (I16: 2 on disk, 4 in the QType it was mapped to), an unknown dtype
  skipped the only validator that looks at `offset_start`, the shape product had
  no overflow or sign guard, and a negative `tokenizer.json` id indexed
  `vocab_` at `size_t(-1)`. A dtype with no equal-width engine type is now
  refused instead of re-typed, and token ids are bounded at both ends.

- **`make asan` could not build its own binaries** (#1659). Two test files that
  use nlohmann sat in the unconditional `test-core` list while nlohmann is only
  fetched under `IMP_BUILD_SERVER`, which the sanitizer target turns off, so
  test-core did not compile in any `-DIMP_BUILD_SERVER=OFF` configuration.
  Now clean: test-core 734, test-text 200, no ASan or UBSan report.

- **imp-quantize read every subnormal value in an F16 `scale_inv` grid up to
  1025x too large** (`0x0001` as 6.1e-05 where the value is 5.96e-08): the
  hand-written widening pasted the subnormal mantissa under a normal exponent
  instead of renormalising, and each such scale multiplies a whole weight block.
  All 2046 subnormal patterns were affected. That dtype is documented as not
  seen in a released checkpoint. Found by merging that conversion out of ten
  files into `src/core/fp_bits.h` and checking the copies against each other
  over all 2^16 half and all 2^32 float patterns first.

- **`imp-quantize --help` was undefined behaviour.** `costs 1-4% of` inside a
  printf format string makes `% o` a conversion specifier. GCC warned about it
  and the warning was never read.


- **The GPU guard asked one question and answered two with it.**
  `require_free_gpu.sh` refused on `memory.used > 2000 MiB` alone, which misses a
  tenant that is compute-heavy and VRAM-light (a full Unreal Engine render on this
  box peaks at 2385 MiB and **71 %** utilisation, so ~700 MiB of its own) and
  misfires on one that is not there at all: the card idles at **1675 MiB**, seen as
  low as 1435, so 2000 left ~325 MiB of margin. It refused a commit during a
  container teardown on 2026-08-21. It now samples five times and splits the two
  questions: sustained utilisation for "is someone computing", minimum-across-samples
  memory for "is there room", thresholds derived from this box rather than rounded,
  and the samples printed on refusal so a flicker is distinguishable from a tenant.
  An empty `docker ps` now says a Windows-side process would never appear there,
  instead of printing nothing.

- **`main`'s `File size` gate was red and a PR merged through it.** #1523 added 6
  code lines to `engine_scheduler.cpp` without re-pinning its allowlist ceiling, the
  check failed, and the merge went ahead because ruleset `14716423` requires exactly
  one context (`Build`). Re-pinned 1962 to 1968. The enumeration of which checks are
  required and which are advisory, and what that means for the five gates shipped this
  week, is [`DEBT_LEDGER`](docs/audit/DEBT_LEDGER_2026_08_21.md) section (j).

- **A failed perplexity run reported `PPL=1.0000`.** "perplexity failed:
  insufficient KV capacity" and `mean_nll=0.0000 PPL=1.0000` on consecutive
  lines, so anyone reading the log takes the failure for a perfect score.
  Exactly zero summed NLL over a non-empty span cannot come from a real forward,
  so it now says the buffer was never filled instead of printing a number. The
  CLI's own result line was already unreachable on failure and no published
  figure came from such a run; this closes the log-reader's path.

- **A kernel whose only caller was its own test.** `fp32_accum_add_fp16_kernel` had
  a declaration, a definition and a green test, and no production launch site. Every
  existing dead-code check read it as covered: the decl-only sweeps filter on two
  mentions, the header-inline gate filters on header definitions, and a caller query
  finds the test. Removed with its test.

- **Ten sites logged at FATAL and then carried on.** `IMP_LOG_FATAL` only writes a
  log line; `IMP_CHECK` is the only thing that aborts. One reported
  `WeightRegistry::handle: id out of range` and indexed out of range on the next
  line; two returned from a dispatch leaving the output tensor unwritten; three MoE
  staging sites said in their own comments that continuing hands a host pointer to a
  device kernel, and then did. Also: the expert-cache parity checker returned `false`
  into callers that discarded it, so the debug facility detected a host/device
  divergence and continued. `make check-log-fatal` keeps the count at zero.

- **`[calibration] out_path` now writes a file.** The key was parsed, documented in
  `config.h` and offered in `imp.conf.example`, and read by nothing: setting it
  produced no calibration file and no warning, because `imp_calibration_write()`
  takes the path as an argument and `--calibrate` was the only way in. `--calibrate`
  still wins when both are given.

- **A decode dispatch branch that logged an error and returned without writing its
  output** now throws. `gemv_dispatch`'s `CUTLASS_NVFP4` case left the output tensor
  holding whatever the workspace held before, behind one ERROR line. Unreachable on
  today's tier assignment, which is exactly where such a path survives unnoticed.

- **A dead FP16 kernel removed from `gdn.cu`.** `vhead_tiled_to_grouped` and its
  kernel were declared, defined and called nowhere; the one consumer of
  `gdn.vhead_reorder` has only ever used the FP32 variant.

- **Four device pointers were freed through an allocator that had not produced
  them**, which is invalid CUDA and silent. `mtp_forward.cu` allocated a 4-byte
  token id with `cudaMalloc` and freed it with `cudaFreeAsync` once per MTP draft
  step (it is now a persistent workspace slot, so the allocation is gone as well);
  `chunk_eager_k_`/`_v_` were 128 MiB of `cudaMallocAsync` released with `cudaFree`
  at executor teardown, which returns success without returning the block to the
  async pool; the shared-workspace grow branch swapped a `vram_alloc()` buffer for
  a `cudaMallocAsync` one. See `AUDIT.md` B10.

## [0.29.0] - 2026-08-21

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **MTP speculative decoding pays on Qwen3.8-27B-NVFP4: `speculative.mtp_k=1`
  measures +21.3 % decode** (104.31 against 86.03 tok/s). The default stays 0 for
  a measured reason, see [`LIMITATIONS.md`](docs/LIMITATIONS.md).

- **A fully rejected draft no longer re-forwards a row to recover the recurrent
  state.** The scan writes a second copy on its way past instead: a whole model
  forward skipped in 29 % of verifies on Qwen3.8-27B-NVFP4 at k=2 (#1459).

- **`/health` says whether the KV pool can still grow (`kv_pool_growable`).** A
  fixed pool and a growable one at its ceiling used to look identical, and the
  two want opposite reactions.

- **A checkpoint that ships an MTP head now says so when nothing is using it.**
  One log line naming `speculative.mtp_k`, the measured gain and its two prices.
  The default stays 0.

- **`diagnostics.spec_capture_fidelity` checks a cached speculative verify graph
  against an eager forward of the same state.** Off by default (one bool test per
  verify step). `make test-spec-fidelity` runs it as a gate, and
  `scripts/check-release.sh` now has it as a third model-backed stage.

### Fixed

- **`diagnostics.no_nvfp4_decode_cache` no longer changes prefill.** The knob is
  a decode-side bisection tool, but its early return also skipped the CUTLASS
  NVFP4 *prefill* conversion, so all 5935 cached tensors lost their prefill
  payload and the dense FFN dropped from W4A4 to W4A16: 9.165 against 9.051
  perplexity on NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4. Default behaviour
  is unchanged; only the knob was over-broad.

- **Speculative decoding no longer corrupts Mamba2 hybrids.** A fully rejected
  draft chunk adopts the recurrent snapshot the chunk forward writes as of its
  first row (#1459); the GDN path wrote that slab, the Mamba2 path never did, so
  it committed uninitialised VRAM instead: 0 of 26 378 240 bytes written,
  measured device-side. Output degenerated from the first fully rejected verify
  and MTP acceptance on NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 read 0 %
  where the head actually drafts at 39 %. Affects any drafter, not just MTP.
  Details and the before/after table: [`ROADMAP.md`](docs/ROADMAP.md).

- **`runtime.cuda_graphs=never` now works on dense models.** The check sat inside
  the MoE branch of weight upload, so on any model without experts the value was
  read and never acted on while the dispatch line still printed `graphs=1`.
  Measured on Qwen3.8-27B-NVFP4: `never` goes from 2 graph captures to 0.
  Closes `AUDIT.md` G1.

- **An unknown `runtime.cuda_graphs` value warns instead of being ignored.**
  `=off` used to parse fine and change nothing, which is how it produced a
  byte-identical A/B that read as a refutation.

- **The perf gate now compiles the change it is gating.** The four `verify*`
  targets had no `build` prerequisite, so on a host without cmake they measured
  whatever `imp:test` already held, and said `SKIP build` while doing it.

- **`check-gpu` refuses on occupied VRAM, not on an empty process list.** On
  WSL2 that list stays empty while a container holds the card: a co-tenant run
  reported 30.39 tok/s against a 287.19 baseline, all of it host.

- **`make test-e2e` runs the model battery instead of skipping all of it.** The
  `models/` it mounted holds absolute symlinks that dangle in the container, so
  every path missed: 25 tests over 6 suites now run where none ran before.

- **A model env var that names a path that is not there fails instead of
  skipping.** Unset still skips, that is a missing prerequisite; set-but-absent
  is a misconfiguration (`imp_test::require_readable`, 23 call sites).

- **A `see FOO.md` in code now has to resolve, whatever the prefix.** The gate
  only checked `docs/`-prefixed paths, so 25 pointers to the deleted
  `TEST_AUDIT.md` survived it; 15 dead names over 25 sites are resolved.

- **`response_format: json_schema` returns valid JSON for a free string value
  again.** A token carrying string content *and* the closing quote got neither
  category, so the pre-filter dropped it before the FSM. Costs ~5.6 % decode.

- **`response_format: regex` and `grammar` answer the request instead of
  `!!!!...` until `max_tokens`.** The allow list was uploaded at the width of the
  logits row into a tokenizer-sized buffer. Broken since #1091/#1095.

- **`speculative.ngram=false` no longer silently disables MTP and token
  recycling too.** The entry gate to the shared verify step asked whether n-gram
  drafting was on, so `mtp_k=2` drafted exactly zero tokens with it off (#1464).

- **The MTP head is refused up front when it does not fit.** 272 allocations
  decided one at a time left a partial upload resident for the life of the
  process. The load line now reports device free consumed, 6168 MiB on Nemotron-3.5.

- **The speculation economics guard no longer rules MTP out by arithmetic at
  every chain length.** It was an acceptance rule stated as a cost rule, and it
  fired before any measurement could contradict it (#1470, #1473).

- **`scripts/check-release.sh` fails when a server battery is red.** `make
  test-server` is the only place `handlers.cpp` and `batching_engine` run end to
  end; the `json_schema` defect above passed the old gate every time.

- **`scripts/verify.sh` no longer reports OK when no model-backed gate ran.** In
  a fresh worktree the perf, peak-VRAM, graphs and smoke gates all skipped and
  the gate still exited 0. A missing `models/` now fails with the path.

- **The weight-upload log line called a neighbour on the card "weights".** The
  same 3263 MiB checkpoint consumes 3264 MiB of device free on an idle card and
  8446 MiB beside a 23.4 GiB process. See [`MEMORY.md`](docs/internals/MEMORY.md) B8.

- **`PrefixCacheE2ETest` asserted bit-equality that the design cannot give.** A
  cache hit chunks differently and flips a near-tie: gap 0.161 between the top
  two candidates, 0.172 shift between the paths.

- **The GDN layers reach their fast path during the verify chunk** (#1467).

- **`scripts/mtp_accuracy_bench.sh` no longer measures nothing quietly.** It
  printed `WARN: no mtp line` whenever the economics guard unbound the head, and
  averaged a partial result over four classes regardless. It now names which of
  five causes fired, exits 1 with nothing measured, and defaults to the released
  checkpoint: 82.7 % offline top-1 on Qwen3.8-27B-NVFP4.

## [0.28.0] - 2026-08-17

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **The KV pool can grow into what it asked for (`kv_cache.growable`, off by
  default).** A server started while another process still holds the card sizes
  its pool against VRAM that has not been released yet and lands on the rescue
  floor, where it stays for its whole life: capacity is planned once. With this,
  address space is reserved for the pre-clamp plan and physical memory is
  committed for the clamped number, so the pool grows when a request needs more
  than it has and the card can spare it. Measured on this box: base address
  invariant across growth, a captured CUDA graph still correct after 1.5 GiB was
  committed underneath it, 1.18 ms per 256 MiB commit. `/health` reports
  `kv_ceiling_blocks` beside the total, and a floored pool that can still grow
  no longer answers 503, because restarting a server that is healing is wrong.
  `kv_cache.growable_initial_pct` starts the pool deliberately below what the
  card appears to allow, which is the answer to the other half of the same
  unreliable reading: a second server started against a card already holding
  31.4 GiB took its full 10.2 GiB of KV anyway, i.e. spilled into host memory
  with nothing reporting an error. End to end on Qwen3-14B-NVFP4: started at
  810 of 8192 blocks, grew to 1582 to serve a 25 222-token prompt, answered
  coherently, and decode measured 358.6 against 352.4 tok/s for a fixed pool,
  i.e. no cost inside the host's own variance. See
  [`MEMORY.md`](docs/internals/MEMORY.md) A7 step 7.

- **`/health` reports the KV pool, and refuses to call a clamped server
  healthy.** A server started while another process still held the card comes
  up with a KV pool at its rescue floor: it loads, reports `ok`, keeps
  advertising the model's full context, and cancels every prompt past a few
  hundred tokens with a message about the prompt. `/health` now answers 503 with
  `code: "kv_pool_floored"` for that state, and carries `kv_blocks_total`,
  `kv_block_size` and `kv_capacity_tokens` whenever a model is loaded. The code
  is stable so a client can tell a permanent 503 from a retryable one. Reported
  from production, where the quiet version cost an afternoon of looking at the
  wrong component. See [`API.md`](docs/API.md).

- **Speculative decoding stops paying for an eager forward it does not need.**
  On a hybrid, a partially accepted draft re-forwards the accepted prefix to
  rebuild the recurrent state, and that re-forward ran outside the CUDA graph:
  25.1 ms for one or two rows against 17.8 ms for the graph-captured three-row
  chunk it was repairing. It replays the captured graph now. On Qwen3.8-27B
  that is 64.3 to **84.4 tok/s** on the MTP path, which takes MTP from costing
  22 % to costing nothing against 83.7 tok/s without it. A tree-ceiling research
  probe that scanned the whole vocabulary once per drafted token (713 us, 12 %
  of GPU time) is now `diagnostics.mtp_tree_probe`, default off.

- **The server now says when an answer was lost to thinking.** A reply with an
  empty `content` beside a full `reasoning_content` is not a defect, it is a
  token budget consumed before the answer started, and it reads exactly like a
  broken engine. The log now names it, with the amount of thinking and the
  finish reason. See [`TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).

### Changed

- **Quantization quality improved on both measured sizes, calibrated and not.**
  Sharing a tensor scale across fused layers helps the AWQ path as much as
  round-to-nearest: Qwen3-0.6B perplexity 30.10 → **29.42** uncalibrated and
  28.48 → **27.60** with `--calib`, Qwen3-1.7B 20.43 → **20.39** and 19.21 →
  **18.71**, against BF16 references of 24.08 and 17.22. `--calib` with
  `--format vllm` is measured for the first time here.

### Fixed

- **Converting an FP8 checkpoint no longer writes weights whose scales were
  thrown away.** `imp-quantize` pairs each E4M3 weight with its block-scale grid
  and consumes the grid, but a weight the tool keeps at full precision was then
  copied through as raw E4M3 bytes, which are still valid E4M3 and simply mean
  something else. On Qwen3.8-27B-FP8 that is the whole MTP draft head, the one
  part whose corruption costs only draft acceptance and so has no loud symptom.
  Such weights are widened to full precision now and declared unquantized;
  the forecast for that checkpoint goes from 18.80 to 19.15 GiB.

- **A model whose `head_dim` no fused kernel serves no longer aborts on a long
  prompt.** The prefill dispatch knows the tiled FMHA covers head dims 64/96/
  128/256/512; the chunk clamp did not ask, and returned the chunk unclamped
  whenever the context crossed `attention.fmha_prefill_threshold`. On MLA
  models (`head_dim` 192) nothing then bounded the chunk and the cuBLAS
  fallback hit its own S-matrix limit, killing the process with
  `engine should have prevented this`. Reproduced on DeepSeek-V2-Lite, a
  perplexity run over 45k tokens: `std::abort()` before, 13.2787 after. Both
  sides now read the rule from one header.
## [0.27.0] - 2026-08-17

### Fixed

- **A sharded compressed-tensors checkpoint no longer loses its MTP draft
  head.** The shard-drop asked "is this name skipped by the translator", but
  `mtp.*` is skipped *and* then diverted into the MTP map, so the shard
  carrying the draft head was discarded before any tensor was read, and
  spec-decode silently never engaged. On Qwen3.8-27B the head is back with a
  **67-89 % draft accept rate** where it previously reported "model has no MTP
  head loaded".

- **compressed-tensors checkpoints without a `recipe.yaml` are no longer read as
  Modelopt.** imp detected the format from that file alone, but the checkpoint's
  declaration is `quantization_config` in `config.json`, and the two formats
  store the tensor scale as reciprocals of each other. Such a checkpoint loaded
  and generated with every weight scaled by `absmax²/36`: perplexity **1.2e47**
  against 31.05.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`imp-quantize --format vllm` writes a checkpoint vLLM can serve.** The new
  layout is compressed-tensors `nvfp4-pack-quantized` (`.weight_packed` /
  `.weight_global_scale`, declared in `config.json`); `--format modelopt` stays
  the default. Verified end to end: vLLM 0.27.1 loads the output as
  compressed-tensors NVFP4A16 and generates. See
  [`QUANTIZATION.md`](docs/QUANTIZATION.md).

### Changed

- **`imp-quantize` says up front when a flag combination will not load where you
  are aiming.** `--lm-head` with `--format vllm` produces a checkpoint vLLM
  refuses (its `ParallelLMHead` takes no scales). On imp the flag costs nothing
  *extra* (the default already converts a native head to NVFP4 at load), but it
  makes that trade irreversible, so the doc now states what the default itself
  costs: Qwen3.8-27B perplexity **4.5707 → 4.6158 (+0.99 %) for +10.4 % decode**,
  and the win survives concurrency (+25 % ITL at 4 requests, +8 % at 16). Also
  refuses a source with no `config.json` before converting rather than after.
  See [`QUANTIZATION.md`](docs/QUANTIZATION.md).

- **Fused layers now share one tensor scale.** Engines merge q/k/v and gate/up
  into a single linear that carries one scale, so three independently calibrated
  scales left two matrices dequantized against the third's. The amax spread
  inside those groups reaches 3.7×. Also the better quantization: Qwen3-0.6B
  perplexity **30.40 → 29.42** over `ppl_corpus_45k.txt`.

## [0.26.0] - 2026-08-15

### Fixed

- **`json_schema` requests no longer come back with empty `content` on reasoning
  models.** Structured output disables thinking for `json_mode`, tools, regex and
  grammar; `json_schema` was missing from that list, so the constrainer's gate
  held its mask open for a reasoning block. On a model whose `</think>` is a
  multi-token BPE sequence (Qwen3.8-27B) the block never closed in the text the
  splitter reads, and the answer stayed in `reasoning_content`. Measured on
  Qwen3.8-27B: **0 of 8 valid at temperature 0, now 8 of 8**, and the quality
  suite goes 42/45 to **45/45**. Qwen3.6-27B, whose `</think>` is one token, was
  unaffected and stays at 45/45.

- **`imp-quantize` no longer destroys the MTP draft head.** Its loader takes
  `mtp.*.weight` by name and knows nothing about the `weight_scale` companions,
  so a quantized head arrived as packed nibbles read as BF16. Nothing errored:
  the head loaded, drafted, and every draft was rejected. On Qwen3.8-27B that
  read **0 of 24 drafts accepted against 81% for a checkpoint whose head is
  BF16**, and turning speculation on cost 17% decode. Excluding the head (810
  MiB) restores acceptance to 48% and makes `--mtp-spec-decode` neutral instead
  of harmful.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **FP8 sources verified end to end: an FP8-only release now runs where it could
  not before.** `Qwen/Qwen3.8-27B-FP8` does not load directly (weights 26 952
  MiB, upload aborts at layer 60); quantized to NVFP4 it serves at 16 466 MiB.
  The double quantization costs **0.24%** perplexity against the BF16 route of
  the same model (4.6262 vs 4.6151 on `ppl_corpus_45k.txt`), and both routes
  produce the same 19 024 MiB checkpoint from the same 504 tensors.

- **`imp-quantize` reports which bytes did not shrink, and why.** The ratio
  answers "did it work", not "why is it still this big", and those have
  different fixes. On Qwen3.8-27B the breakdown reads 5.60 GiB kept at source
  precision, 30% of the output: 2425 MiB embedding, 2425 MiB lm_head, 875 MiB
  vision tower. Every line is a role deliberately left in source precision, so
  it doubles as the list of what could be traded when a checkpoint misses the
  card.

- **`imp-quantize` reads block-scaled FP8 checkpoints as a source.** Releases
  published only in FP8 (DeepSeek-V3, Qwen3.8's FP8 line) were refused tensor by
  tensor, because the accepted set was BF16/F16. Both conventions store the same
  layout: an E4M3 weight beside a `weight_scale_inv` grid of 128x128 tiles,
  differing only in the scale dtype. The tile size is derived from the two
  shapes, so a grid no single block explains is refused rather than read with a
  wrong stride. The write path is not yet exercised on a real FP8 checkpoint.

- **`imp-quantize --dry-run` now forecasts the output size and whether it fits.**
  It prints the same `size: A -> B` line the real run does, plus the card's
  budget once the CUDA context and library reserve are subtracted. Verified on
  Qwen3.8-27B: the forecast reads `51.75 GiB -> 18.58 GiB (2.79x)`, the figure
  the write then produced, in seconds instead of 25 minutes. The writing path
  now fails loudly if its actual buffers ever disagree with that arithmetic.

- **Qwen3.8-27B runs, text and vision.** Its vision tower is the one imp already
  had, declared under a third `vision_config.model_type` (`qwen3_5`), so enabling
  it was one allowlist entry: 333 tensors, 878.8 MiB. Decode `tg256` 89.85 tok/s,
  prefill `pp512` 7524 tok/s, teacher-forced PPL 4.62 on `ppl_corpus_45k.txt`.
  No published NVFP4 export runs on `sm_120` (they carry FP8 attention, which the
  card has no GEMM for): quantize the BF16 release with `imp-quantize`.
  ([`docs/MODELS.md`](docs/MODELS.md))

- **`imp-quantize` no longer quantizes a vision tower.** `model.visual.*` and
  `vision_tower.*` are copied at source precision, because the tower upload path
  accepts F16/BF16/F32 only, so an NVFP4 tower could not be read back.

- **NVFP4 MoE experts can now live on host**, so a checkpoint whose experts
  exceed VRAM runs instead of being refused. Qwen3-30B-A3B-NVFP4 with all 48 MoE
  layers off-GPU answers correctly at 23.0 tok/s, against 384.0 fully resident.
  ([`docs/ROADMAP.md`](docs/ROADMAP.md))

- **`moe.pin_host_experts`** (default off) makes prefill **2.9x** faster on the
  NVFP4 host-offload path: pp512 goes from 276.6 to 790.8 tok/s on
  Qwen3-30B-A3B-NVFP4 with every MoE layer host-resident. It pins the experts at
  load and stages a whole layer per transfer instead of two per expert; the two
  only work together. Decode is unaffected. Off by default because it costs
  4.4x model-load time. ([`docs/ROADMAP.md`](docs/ROADMAP.md))

- **`moe.staged_cutlass_prefill`** (default off) runs host-resident NVFP4 experts
  through the CUTLASS grouped prefill instead of a per-expert dequant, lifting
  pp512 from 663 to **1564 tok/s** on Qwen3-30B-A3B-NVFP4 with every MoE layer
  host-resident. Needs `moe.pin_host_experts`. Opt-in: decode measures 36 % lower
  after a long prefill in the same test, which is reproducible but unexplained
  and reverses on a short one. ([`docs/ROADMAP.md`](docs/ROADMAP.md))

### Fixed

- **Builds from a cold Docker cache were broken.** The CUTLASS pin read `4.7.0`
  while every tag in that repository carries a `v` prefix, so
  `git clone --branch 4.7.0` failed; cached builds kept working, which is why CI
  stayed green. Three of the four Dockerfile `ARG` defaults had also drifted
  behind the pins they mirror (GoogleTest, cpp-httplib, CUTLASS), so building
  with plain `docker build` used different dependencies than the gate.
  `scripts/check_dep_pins.sh` now enforces both: `make build` runs the offline
  drift half, CI's Lint job additionally resolves every tag upstream.

- **A failed first graph replay skipped that step's forward pass entirely**, so the
  sampler read the previous step's logits and greedy decoding repeated a token for
  as long as the failure lasted. The step now runs eagerly, as every other capture
  failure path in the same function already did.

- **Prefill graph capture now says why it did not happen.** `runtime.prefill_graph`
  has defaulted to on since 2026-05-17, but seven conditions gate the capture and
  none of them logged anything, so a model that never captures looked exactly like
  one that does. Measured: on Qwen3-8B-Q8_0 and Qwen3-Coder-30B-A3B-NVFP4 the LM
  head (vocab x d_model x 2 B = 1187 and 594 MiB) exceeds the 512 MiB dequant
  workspace cap, and FP8 KV closes a second gate.

### Changed

- **Split-K attention merge is 21.9 % faster** (`paged_attention_reduce_kernel`,
  12 992 -> 10 144 ns at base clock). The per-split `(m, l)` pairs are staged into
  shared memory with one parallel load instead of being walked serially by a
  single thread, and each split weight is computed once instead of once per
  thread. Worth **+1.39 %** decode at 8k context on Qwen3-Coder-30B-A3B (10 of 10
  paired runs, sign test p = 0.002); nothing at short context, where the kernel is
  small. Output is bit-identical, covered by a new test.

- **The "2.6x prefill variance" figure is retracted across the docs.** It was a
  citation carried forward; cuBLAS algo re-timing measures 3.50 % over nine
  process starts, and the spread is a property of the model rather than of
  cuBLAS: 0.6-1.2 % on Qwen3-8B Q8_0 against 37.6 % on a fully resident NVFP4 MoE
  model. `docs/PERF.md` now owns the figures; `BENCHMARKS.md` keeps its method
  note as written (it is a record) with a dated correction beneath it.

- **`diagnostics.prefill_graph_ignore_dequant_cap`** (default off) lets a probe run
  keep prefill capture enabled when only the dequant-workspace cap blocks it, so
  the guarded path's reachability can be measured from one binary.
  that release was published after v0.25.0 and the image workflow moved `latest`
  (and `0`) on every publish regardless of version. The moving tags now only
  advance when the release really is the newest.
- **MoE prefill no longer evicts the decode working set from the expert cache**
  on the NVFP4 host path: it now honours the same working-set rule the GGUF path
  has had since #1365. Cache misses drop 3.5x (106k to 30k over a pp512+tg256
  run on Qwen3-30B-A3B-NVFP4 with every MoE layer host-resident); throughput
  moves within noise. ([`docs/ROADMAP.md`](docs/ROADMAP.md))
- **An NVFP4 MoE checkpoint whose experts do not fit is refused at load**
  instead of skipping their GEMMs and answering from the rest at exit code 0.
  The refusal now fires only when the expert cache cannot hold a layer's working
  set; otherwise the host path above serves it. GGUF experts are unaffected.
  ([`docs/ROADMAP.md`](docs/ROADMAP.md))

## [0.25.0] - 2026-08-13

The Nemotron-H family decodes ~3x faster, Qwen3.6-35B sees images, and native-FP8
checkpoints load. 40 PRs since 0.24.0; the reasoning behind each entry is in the
linked PR.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Native FP8 weights load: `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` runs**,
  the first checkpoint here that ships them (45/45 on `degen_suite.py`; **362
  tok/s** decode with the graph fix below, against vLLM 0.27.1's 351 on the same
  file). Modelopt `MIXED_PRECISION` puts 46 Mamba projections in FP8 and 5935 MoE
  tensors in NVFP4; sm_120 has no FP8 prefill GEMM, so the FP8 tensors get an
  FP16 companion at load (1698 MiB). (#1385, #1386)
- **Qwen3.6-35B-A3B sees images**: no new encoder and nothing to download. The
  checkpoint has always shipped a complete Qwen3-VL tower (333 `model.visual.*`,
  851.8 MiB), and two gates dropped it. Text-only checkpoints are unaffected.
  (#1379, #1384)
- **`moe.expert_cache_budget_pct`**: the share of free VRAM the MoE expert LRU
  cache may claim, previously hardcoded at 15. **Default unchanged at 15**; at 50
  a fully host-resident Qwen3-30B-A3B-Q4_K_M decodes 10.51 → 51.86 tok/s (hit
  rate 36.6 % → 96.2 %). (#1374)
- **Nemotron-3.5's MTP head loads and drafts, and measurably should not be
  used.** 43.9 % top-1 accept, still -32 % decode, because the draft step runs
  outside CUDA graphs while the main decode no longer does. `--mtp-spec-decode`
  stays opt-in and off by default; the bottleneck is the verify chunk, not the
  draft. (#1390, #1391)

### Changed

- **The entire Nemotron-H family decodes ~3x faster**: CUDA graphs were demoted
  for pure-SSM layers by a `not yet` nobody had retested; nothing in the Mamba2
  scan is capture-hostile. tg256, spec off: Nemotron-3-Nano 148 → **386**,
  Nemotron-Labs-3-Elastic 70 → **381**, Nemotron-3.5-Lightning 126 → **362**
  tok/s (vLLM 0.27.1 reads 351 on the same card and checkpoint).
  `docs/supported-models.md` and `AUDIT_ARCH` had both blamed the architecture;
  corrected. (#1389)
- **MoE host-offload decode ~2.1x: the fused decode kernels reach host-resident
  experts.** Feeding them slot indices instead of expert ids needs no new kernel
  and no staging copy. Qwen3-30B-A3B-Q4_K_M, all 48 MoE layers on host: 22.9 →
  48.3 tok/s, CUDA launches -69 %. (#1370)
- **MoE host-offload decode ~2x again: the expert cache stopped maintaining a
  device mirror nothing reads.** `cudaMemcpyAsync` -59 %, decode ~20 → ~41 tok/s,
  output byte-identical. The mirror is now built only under
  `moe.expert_cache_debug_parity`, its sole reader. (#1376)
- **Native-FP8 weights decode from their own bytes: +7.5 % median** on
  Nemotron-3.5-Lightning (27 order-balanced pairs, t=3.33; +6.9 % predicted from
  bytes and bandwidth). Decode had been reading the FP16 prefill companion, 2
  B/elem where the checkpoint ships 1, on the bandwidth-bound path. No extra
  VRAM, lossless. (#1388)
- **The MoE expert LRU cache is skipped for a dispatch it cannot hold**: prefill
  asked for 384 slots against the 73 a Qwen3-30B-A3B gets and retained nothing.
  Median +5.6 % pp512 at no decode cost, decode hit rate 88.7 % → 95.7 %, output
  byte-identical. (#1365)
- **Dependencies: CUTLASS v4.6.2 → 4.7.0, googletest v1.17.0 → v1.18.0,
  cpp-httplib v0.50.1 → v0.53.0.** CUTLASS is the primary GEMM path on sm_120, so
  it was A/B'd rather than assumed: decode neutral to within 0.05 % on two NVFP4
  models. Note for the next bump, NVIDIA dropped the `v` prefix, the tag is
  `4.7.0`. (#1392)

### Fixed

- **`check-release.sh` aborted silently right after a release cut.** An empty
  `[Unreleased]`, exactly what cutting a release leaves behind, made its
  changelog-hygiene `grep` exit 1, and `set -euo pipefail` killed the run with no
  FAIL line, before `make verify-fast` ever executed. (#1394)
- **A load guard cried wolf on every working up/down-only MoE.** It asked only
  about `expert_w_gate`, which no Nemotron-H has, and went unnoticed because the
  caller discards the bool. Now checks all three projections. (#1385)
- **`imp-quantize` refuses `--keep-attn-gate` together with `--calib`** instead of
  writing a checkpoint that loads, generates, and is silently wrong: the fused
  Q+gate `q_proj` skips the group's column scale that the calibration planner
  folds into `input_layernorm` regardless. (#1382)

## [0.24.0] - 2026-08-10

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`imp-server` starts without `--model`**: model-less it answers `/health`,
  `/v1/models`, `/metrics` and the parameter-validation surface; the first
  request naming a model under `--models-dir` loads it, and a request that
  resolves to no model gets 503.
- **CI tests the shipping server, not only its stand-in**: new `Real API
  contract` job runs the 42 `nomodel` API tests against the built `imp-server`.
  Until now all 82 assertions described `tests/api/mock_server.py`. (#1302)

### Changed

- **Batch invariance is a stated boundary, not an open question**:
  `docs/DETERMINISM.md` records what holds: a batch neighbour's content cannot
  reach another row (asserted bit-exactly), joining a batch costs rounding only
  (0.22 % of the logit range). No flag makes batched and solo bit-equal. (#1314)
- **The deterministic-mode E2E suite runs again**: it was gated on an env var
  nothing set and had skipped since #542. `DetEvalE2ETest` is value-parameterised,
  so filters need `*DetEvalE2ETest*`; the old `DetEvalE2ETest.*` matches nothing
  and gtest calls that PASSED. (#1299)

### Fixed

- **Learned attention sinks reach the INT8 / INT4 / NVFP4 / MXFP4 KV decode
  kernels.** Only FP16 and FP8 applied them, so gpt-oss on any other quantised KV
  served a softmax denominator short one column and answered nothing at all.
  INT4 keeps the FP16 fallback: its sink term is correct, the 4-bit grid is not.
  (#1345)
- **`kv_cache.dtype=int8` survives a prefix-cache hit.** It was the one quantised
  KV dtype without a `paged_kv_gather` kernel, so the partial prefill after a hit
  aborted the process with no HTTP response: three identical requests scored
  200/000/000, now 200/200/200. (#1348)
- **Raising `max_tokens` buys answer room on a reasoning model.** The think budget
  reserved a flat 256 tokens for the answer, so above `max_tokens=512` the answer
  stayed pinned at 256 whatever the caller asked, 600/1500/3000/4096 all returned
  ~1000 characters and never `finish_reason: "stop"`. The reserve now scales
  (`max(256, max_tokens/4)`); at or below 1024 nothing changes. (#1297)
- **An unknown `kv_cache.dtype` says so instead of silently staying FP16.**
- **An unmatched route answers with a JSON error envelope.** `POST /v1/nope`
  returned 404 with a zero-length body, so a client reading `error.message` got a
  parse error instead of a reason; `/v1/messages*` paths get the Anthropic shape.
- **`n` on `/v1/chat/completions` is documented and tested as `[1,4]`**: the
  suite asserted `n=2` is a 400, true of the mock and never of the server.

## [0.23.0] - 2026-08-07

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`tools/analysis/layer_ab_diff.py`**: per-layer divergence between two runs of
  the same architecture, so a bad checkpoint can be traced to a *block* rather
  than to "it is worse". It settled #1273: attention blocks add divergence
  (median +0.0156), GDN blocks are slightly corrective (-0.0017).

### Changed

- **A constraint imp cannot compile is a `400`, not an unconstrained answer.**
  `response_format: regex`/`grammar` and the `guided_regex` / `guided_grammar` /
  `grammar` aliases are validated at admission with the engine's own parsers.
  Previously the rejection was logged server-side and the request answered with
  free text at HTTP 200. **Breaking:** a client sending a pattern imp refuses now
  gets an error instead of an answer. (#1256)
- **The container keeps its caches across recreation.** `docker-compose.yml` gives
  imp-server a named `imp-cache` volume and the image creates
  `/home/imp/.cache/imp`, so a fresh volume is not root-owned and unwritable,
  which had disabled both the warm weight cache and the library-reserve
  measurement. Cold init on Qwen3-14B-NVFP4 7949 → **2099 ms** once populated.

### Fixed

- **The final RMSNorm missed Qwen3.5/3.6's `gamma = 1 + W` offset. This is what
  #1273 was.** Every other norm took the offset; the output norm did not, so a
  SafeTensors checkpoint scaled the last hidden state by `W` instead of `1 + W`.
  PPL on `ppl_corpus_45k`: Qwen3.6-27B-Text-NVFP4 **65.13 → 7.53**,
  Ornith-1.0-35B-NVFP4 **16.16 → 7.07**, Qwen3.6-35B-A3B-NVFP4 **13.65 → 6.82**.
  GGUF and dense checkpoints byte-identical. (#1287,
  [`docs/QUANTIZATION.md`](docs/QUANTIZATION.md))
- **A `json_object` reply that hits `max_tokens` parses.** #1096 forbids a closer
  after a comma and #1104 demands one once the budget is spent; where they met
  nothing was legal and the constraint was released. Qwen3.6-35B-A3B-NVFP4 at
  `max_tokens=40`: 0/12 valid → 6/6. (#1291)
- **A KV pool too small for the requested context says so at load.** A pool that
  is a real size and still cannot hold one `max_seq_len` sequence was silent,
  and every full-length request was cancelled at admission while the load
  reported success. Operator-set `max_seq_len` only. (#1251)
- **A MoE GGUF could load fine and then cancel every generation.** The NVFP4 MoE
  cache reserved KV room without counting allocator headroom, so the pool fell to
  the 16-block floor: Qwen3.6-35B-A3B-UD-Q4_K_M went from **512 tokens** and
  `finish_reason: "cancelled"` to **40224 tokens** and a full reply. (#1251)
- **A `tool_choice` that contradicts the request is a `400`.** Naming a function
  absent from `tools` had the model invent a call to something the caller never
  described; `"required"` with no tools was answered as an ordinary turn.
- **A content part this server cannot read is a `400`, not an answer.** A
  `video_url` part produced a 200 replying to a prompt the model never saw. Only
  `text` and `image_url` are read; anything else is named in the error.
- **Constrained decoding works the same on `/v1/messages` as on
  `/v1/chat/completions`**: `guided_regex`, `guided_grammar`, `grammar` and
  `response_format` were dropped by the Anthropic shim (measured: `'ZZZ6'` vs
  free-form prose), and a malformed one was not rejected there either.
- **A `"system"` message on `/v1/messages` acts as a system prompt** instead of
  being rendered as a *user* turn. The text reached the model with the wrong
  semantics and nothing said so.
- **`(?:…)` is honoured instead of mis-compiled.** The support check passed
  non-capturing groups but the engine had no `?:` form, so `(?:a|b)c` compiled to
  `(:a|b)c`, matched `bc`, rejected `ac`, reported success. Affects
  `response_format: regex` and JSON-Schema `pattern`.
- **`response_format: regex` honours `^…$`.** Edge anchors were refused outright,
  so the most natural way to write a pattern got *no* constraint and HTTP 200:
  `^[0-9]{3}$` now returns `221` instead of `How can I assist you today?`.
  Interior anchors (`a^b`) stay refused.
- **`diagnostics.dump_hidden_dir` works on models other than Gemma-4.** The dump
  sat inside the Gemma-4 `layer_out_scale` branch and behind
  `debug_forward_enabled()`, so everywhere else it wrote no files and said
  nothing. It now keys off its own switch and honours the configured directory.

### Reverted

- **The GQA tile split-count boost (#1270) is reverted (#1271).** +1.3/+4.8/+10.0 %
  at 8k/16k/32k on Qwen3-8B-Q8_0, but **-7.30 % at 32k on Qwen3-30B-A3B-NVFP4**, a
  pinned hero. One model is not a heuristic; the condition separating the two
  cases is not established, so it does not ship.

The 2026-08-06 error-path campaign (#1252-#1265) is written up in
[`docs/MISSION_JOURNAL.md`](docs/MISSION_JOURNAL.md).

## [0.22.0] - 2026-08-05

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`tools/analysis/vision_sight_check.py`**: answers "is this tower blind or
  just weak?" in ~2 minutes by scoring a counting battery against the **best
  constant answer**: #1246 reported 4/6 correct, which was exactly the score of
  always replying "1". Gemma-4-26B + mmproj reads 8/8 against a 2/8 baseline;
  with the image withheld it reports BLIND, which validates the check itself.
- **`imp-quantize --calib-groups ABCD`**: runs any subset of the AWQ planner's
  four scale groups, which is what showed the `--calib` failure is the *attention*
  half only. `--calib-groups BD` scores **9.7922 on Qwen3-14B** against
  round-to-nearest's 9.9252, the best measured configuration; the default `ABCD`
  costs +2.68. Use `BD` on wide-GQA models.
  ([`docs/QUANTIZATION.md`](docs/QUANTIZATION.md))

### Changed

- **The obvious fix for the AWQ attention failure is REFUTED.** Splitting group
  C's tied statistic makes Qwen3-0.6B worse by 0.71 PPL (28.89 → 29.59) and does
  not rescue the 14B (12.48, still +2.55 over round-to-nearest). The `max` tie is
  a real coupling, not a bug. No code change: the measurement is the deliverable.
- **The 2026-07-29 architecture audit is closed at 25/25** and `SETTLED.md` says
  so: §G had kept six resolved findings under "Open", and F-10/F-12/F-24 carried
  no status line at all. Three of the six closed by refuting their own fix.
- **`check-release.sh` section 1d cross-checks finding status** between
  `AUDIT_ARCH_2026_07_29.md` and `SETTLED.md`. The ledger had gone stale the same
  way three times (F-6, F-15, F-10), each time pointing a later pass at work
  already done.

### Fixed

- **A system message no longer costs an image its tokens.** The Gemma vision
  prompt keyed its image block on "message index 0 is the user message", so any
  request opening with a system prompt rendered text-only and the model answered
  fluently that it could not see an image. gemma-3-4b + mmproj: **37 prompt
  tokens and a refusal → 296 tokens and a correct description.** (#1246)
- **An mmproj GGUF this loader cannot read is refused, not half-loaded.**
  Qwen3-VL's mmproj assigned 247 of 316 tensors and reported success; the 69 it
  dropped were exactly the fused `attn_qkv`, DeepStack mergers, second projector
  layer and temporal patch conv, so the encoder passed null slots to
  `vision_gemm`. Gemma-3 (439/439) and Gemma-4v (356/356) are unaffected.

## [0.21.0] - 2026-08-05

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`diagnostics.log_level`** (`debug|info|warn|error|fatal`), debug logging
  could not be switched on at all: nothing called `log_set_level()`, so all 76
  `IMP_LOG_DEBUG` sites were unreachable. An unrecognised value warns and keeps
  the current level rather than silently falling back. Measured: 0 debug lines by
  default, 359 with `--set diagnostics.log_level=debug`.
- **The MoE prefill dispatch checks itself against its routing model.**
  `select_moe_prefill_path` had zero production callers, ten test callers and a
  comment asking for the two predicates to be kept in sync by hand, so a reorder
  left the routing test green while describing a dispatch that no longer existed.
  Each tier now replays the model against what the chain observed.
- **`docs/audit/SETTLED.md`**: the ledger an audit reads *before* forming
  hypotheses, gated by 49 anchors in `check-release.sh` (CI job `Release
  hygiene`). Eight of the 2026-07-29 audit's thirteen hypotheses were refuted
  because they described duplication earlier campaigns had already collapsed.
  (#1215)
- **CI gate: every CUDA kernel launch must carry a post-launch error check**
  (`tools/check_launch_guards.py`, job `Launch guards`). The convention was ~99 %
  adopted and 0 % enforced: the whole Qwen3-VL vision tower sat at 9 launches / 0
  checks, where a launch failure would have produced silently wrong image
  embeddings. Now 407/407 in-scope launches are guarded. (#1206)
- **`Resolved dispatch:` log line**: which attention and MoE kernels a model
  actually ran, e.g. `attn_prefill=fa2_fp16qk attn_decode=paged_fp8
  moe_prefill=cutlass3x`. The tiers all decline by returning `false` with no log,
  so a model dropping to a slower path used to leave no trace. Recorded from
  inside the real dispatch, so it cannot disagree with what ran. (#1205)
- **`--metrics-require-auth`**: fold `/metrics` back under the `--api-key`
  check. Off by default, but the endpoint discloses model name, `d_model` and
  cumulative token counts to anyone who can reach the port. (#1207)

### Changed

- **The nine dispatch config sections moved to `core/`.** `runtime/config.h` was
  included by 85 translation units and changed 130 times in six months, the
  highest build cost in the repo. `exec/` and `compute/` no longer include it at
  all; `config.h` 1143 → 403 lines, TUs pulling it 85 → 18. Resolved-dispatch
  lines are bit-identical across the GPU suite. (audit F-10)
- **`runtime/engine.h` reaches 23 translation units instead of 33**: it was the
  #2 build-cost header, and `imp_internal.h` pulled it in front of 17 includers
  while storing nothing but a `unique_ptr<Engine>`. Cuts the rebuild set 30 %.
  (audit F-24)
- **GEMM algo selection repeats across process restarts.** Each candidate was
  timed once, at M=16 a ~30-120 µs window that is mostly launch overhead, so the
  pick was noise: 4 of 8 shapes chose 3-4 different kernels over 5 fresh
  processes. Now 7 of 8 pick identically, at no load-time or throughput cost.
  (audit F-9, [`docs/audit/SETTLED.md`](docs/audit/SETTLED.md))
- **The Qwen3-VL vision tower, the Gemma mmproj path and the decode batch pool
  are T2 arena tenants** (audit F-12). 792.2 MiB on Qwen3-VL-4B plus 224.1 MiB of
  pipeline/encoder scratch sat outside the tier model; `src/vision/` no longer
  uses `VRAMAllocator` at all. Direct allocation sites **482 → 471**. A test
  asserts the reservation equals what is taken, which caught a 192 MiB undercount
  on its first run.
- **`imp-cli --max-tokens` defaults to 8192, not 256**: 256 predates reasoning
  models, where the think block alone overruns it and the answer comes back empty
  with `finish_reason=length`. `imp-server` was already at 8192. (#1209)
- **The 26 flags `imp-cli` and `imp-server` both accept are parsed once**
  (`tools/common/args_common.{h,cpp}`). Two hand-written else-if chains that had
  to agree by review alone; every handler was verified byte-identical first, and
  every default matched except `max_tokens`. (#1209)
- **The engine logs through one mechanism again**: all 90 raw `fprintf(stderr)`
  sites in `src/` go through `IMP_LOG_*`, so `log_level=error` no longer still
  prints `[gemm-algo]` and `[DEBUG_FWD]`. `log_message()` is now
  `format(printf)`-checked, which found five real `%lld`-vs-`int64_t` mismatches
  in `weight_upload.cu`.
- **Pre-`cudaDeviceReset` hooks register themselves**: the eleven module hooks
  were listed by hand, so a twelfth lazy static added without an entry dangled
  behind an armed guard. Side effect: the one `core → compute` backward edge is
  gone. (#1207)
- **`IMP_SPEC_TRACE`, `IMP_JUMP_TRACE` and `IMP_PPL_DUMP` are config keys**
  (`diagnostics.spec_trace` / `.jump_trace` / `.ppl_dump`). All three had crept
  back as raw `getenv()` calls; the env names still work. (#1207)
- **Two layering cycles closed by moving a type down, not by adding an include**:
  `WeightHandle` to `core/`, `CutlassMxFP4Weight` to `src/quant/`. `compute →
  model` goes 9 → 7.

### Fixed

- **A second engine in one process ran on freed memory.** The module statics that
  take a slice from the engine's T2 arena were re-armed only by a reset wired to
  `imp_api_suspend.cpp` and never to `~Engine`, so cuBLASLt matmul'd into a stale
  pointer: status 14, illegal memory access, and every later test in the process
  died on a context it did not break. Full GPU suite **57 failures → 1**, 111 IMA
  lines → none.
- **An unrecognised architecture string loaded silently as GENERIC.** The
  Llama-shaped fallback is deliberate, but it said nothing, so a genuinely
  unsupported checkpoint looked supported and produced plausible wrong output.
  (#1206)
- **A failed chat-template init was discarded**: on failure the template stays
  inert and every `/v1/chat/completions` request falls back to raw prompt
  concatenation with no role markers, which reads as a model-quality problem.
  Found by marking the 14 two-phase `init()`/`setup()` methods `[[nodiscard]]`.
  (#1206)
- **Nothing bound the public C enums to their internal counterparts**, so a wrong
  id made `imp_model_architecture()` report the wrong architecture to every C-API
  consumer with a green build. `tests/test_c_api_enum_binding.cpp` closes the
  loop. (#1206)
- **A C-API embedding got different kernels than `imp-cli` from the same config.**
  `process_diag_install()` ran only in the tool mains, so a library consumer's
  `attention.*`, `moe.*`, `gdn.*` and `runtime.*` settings were honoured by
  `exec/` and ignored by `compute/`. (#1205)
- **`EngineRelaunchTest` asserted on a process-wide counter**: its 1024 MiB bound
  on `cudaMemPoolAttrUsedMemCurrent` only held when the test ran first. Now takes
  a baseline and asserts on its own delta; still fires at 4076 MiB if #834's
  `cudaFreeAsync` is reverted.
- **`StubModelTest.CreateContextAndInfer` no longer hides a poisoned context**:
  its failure path skipped with "expected without GPU", indistinguishable from a
  real skip.

### Removed

- **Two dead modules and sixteen uncalled functions**: `compute/gemv_ggml_compat`
  (174 lines, its kernel launched only by a dead wrapper) and `core/threading`
  (88 lines, a `ThreadPool` included by its own `.cpp` only). Found by BFS over
  the call graph from live roots; the one-level "does it have a launcher" check
  counted the dead kernel as live.
- **Ten more declared-defined-never-called functions**, among them four CuTe TMA
  descriptor builders and four **empty-bodied** `gdn_*` legacy stubs where a
  caller would have got a silent no-op.
- **Three KV/bias kernels built and linked but never launched**:
  `write_kv_cache_kernel`, `write_kv_cache_fp8_kernel`,
  `add_fp16_bias_to_fp32_kernel`. The two tests covering the non-fused FP16 write
  moved onto the kernel the engine actually launches. (#1216)

## [0.20.2] - 2026-08-02

### Fixed

- **Constrained decoding dropped every non-ASCII character.** With
  `response_format: json_schema` or `json_object`, "Die Bären hören" came back as
  "Die Baren horen", German and every other non-English language was unusable.
  `char` is signed, so every byte of a multi-byte UTF-8 sequence read as negative
  and lost `CAT_STRING_CHAR`; the category mask then dropped those tokens before
  the FSM was consulted. GBNF and regex were never affected. (#1197)
- **An image sent to a model that cannot see it is refused, not ignored.** A
  checkpoint whose tower imp does not understand loads text-only and says so, but
  `image_url` parts were accepted and answered from the text alone, so the caller
  got a confident description of a picture the model never received. Now `400`
  with code `vision_unavailable`, in every dialect. (#1198)
- **Constrained generation could stop with the JSON document still open**,
  returning 200 with a reply that does not parse: `<|im_end|>` decodes to
  printable ASCII, so the free-string shortcut allowed it without simulating.
  Measured on Qwen3-VL-4B, where it sat at rank 2 on the last step. (#1199)
- **The build is warning-free again**: five had accumulated, including `tmpnam`
  in a fixture that then fed `system("rm -rf " + dir)` (now `mkdtemp` +
  `std::filesystem::remove_all`, so no shell parses the path).

### Changed

- **CI can be run against a ref on demand** (`gh workflow run CI --ref main`). A
  squash merge by auto-merge starts no workflow run: it is attributed to
  `GITHUB_TOKEN`, so `main`'s reported CI state can be many commits old. It was
  ten commits old on 2026-08-01.

## [0.20.1] - 2026-08-01

### Changed

- **CUDA 13.3.0 → 13.3.1** (nvcc V13.3.33 → V13.3.73), the newest toolkit there
  is. Same release string, so CI's nvcc check and the ccache keys are untouched.
  Perf-neutral: decode tg128 287.95 vs 288.38 tok/s, both against the 287.19
  baseline.
- **`imp-quantize --calib` says where it is validated and where it is not.** A
  model too big to run in BF16 can be calibrated off any quantization of itself,
  which produced the first `--calib` result on Qwen3-14B, and it is negative: PPL
  **9.9252 uncalibrated vs 12.6016 / 12.2853** calibrated. It still helps on
  Qwen3-0.6B/1.7B. (`docs/QUANTIZATION.md`)
- **A dead `docs/…` pointer in a code comment is a gate failure.** Sixteen design
  memos were deleted in earlier consolidation PRs and the 38 comments citing them
  stayed behind.

### Fixed

- **`--set` with a key that does not exist is an error, not a warning.** A typo
  silently measured the default instead: the published AWQ harness passed
  `--set gemm.deterministic=true` (the key is `runtime.deterministic_gemm`), so
  its three scoring runs never got the determinism they asked for. Re-run with
  the key fixed, the published numbers reproduce unchanged. An unknown key in
  `imp.conf` stays a warning, a config file may outlive the build.

## [0.20.0] - 2026-08-01

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Vision: Qwen3-VL**: imp describes images end to end, from `imp-cli --image`
  and from `/v1/chat/completions`. Dynamic resolution (a 1795x2397 photo becomes
  972 image tokens), DeepStack taps, three-axis M-RoPE. Text-only models and
  prompts are bit-identical to before. (#1163-#1180)
- **Several images in one request** (Qwen3-VL): each `image_url` part is encoded
  in prompt order; previously the last image silently won. An unreadable
  `image_url` is now a 400, because dropping one would slide every later picture
  onto the wrong placeholder. C API: `imp_add_image{,_from_memory}`.
- **`POST /v1/rerank`**: Cohere/Jina/vLLM-compatible, scoring query and document
  jointly in one forward. Validated against llama.cpp on the same GGUF (top-1
  agreement 3/3, median score delta 0.0014). Gate: `make test-rerank`.
- **GBNF grammar-constrained decoding**: `response_format: {"type":"grammar"}`,
  llama.cpp's `grammar`, vLLM's `guided_grammar`. Grammars the simulator cannot
  honour (left recursion, undefined rules, missing `root`) are refused rather than
  mis-enforced.
- **Regex-constrained decoding**: `response_format: {"type":"regex"}` and
  `guided_regex`. Lookaround, anchors, `\b` and backreferences are refused.
- **`imp-quantize` (EXPERIMENTAL)**: first-party BF16/FP16 → NVFP4 conversion
  writing the layout the loader already reads, sharded sources included.
  Qwen3-0.6B PPL 28.48 with `--calib` vs BF16 24.06, 30.10 without.
- **AWQ-class activation calibration** (`imp-cli --calibrate`, `imp-quantize
  --calib`) over a 13.5k-token corpus: Qwen3-0.6B 30.10 → **28.48**, Qwen3-1.7B
  20.43 → **19.21**, `degen_suite.py` 45/45. Forces `deterministic_gemm`:
  without it two identical runs differ on 94 % of recorded floats.
- **Model swapping on request** (`server.model_swap`, default on), a request
  naming another model in the models directory swaps to it instead of 404ing.
  In-flight generations drain first; a failed load restores the previous model.
- **Web UI at `GET /`**: single-page chat client embedded in the binary,
  streaming over the existing SSE endpoint, with per-token latency bars and a
  separate thinking channel.
- **`evicted_tokens`**: the caller is told when StreamingLLM dropped context, in
  all three dialects. The key is absent unless eviction fired, so its presence is
  the signal.
- **SWA window snapshots** (`kv_cache.swa_snapshot_mb`, default 0), prefix
  caching and SWA-aware KV sizing now combine. Opt-in: ~50-100 ms warm TTFT at
  1-2K contexts for +8 % prefill at 13K plus the KV savings.
- **Qwen-Coder XML tool-call grammar** for the `<function=NAME>` dialect
  (Qwen3-Coder, Qwen3.6), 0/3 → 3/3 compiling `write_file` contents on Coder-30B.
- **External agent gates** (`make test-agents-external`): aider, Claude Code and
  the OpenAI Agents SDK must each land a real edit in a throwaway repo.
- **Generative property batteries for both constrained-decode FSMs** in the CPU
  lane, checked against nlohmann/json as an independent oracle.
- **Measurement tools**: `tools/analysis/agentic_compare.py` (cross-engine
  agentic reliability) and `ctx_capacity_decode_sweep.sh` (the regime the CI perf
  gate cannot see).

### Changed

- **SWA-aware KV sizing is tri-state `auto|on|off`** (default `auto`): the savings
  (gpt-oss ~2x, gemma-3/4 ~5-6x KV tokens) are taken only when prefix caching is
  off, so warm-prefix TTFT is untouched.
- **Auto `max_seq_len` ceiling raised 64K → 128K.** (#1004)
- **Engine-persistent (T2) arena for `compute/` scratches**: the CUTLASS grouped
  workspace reservation drops 512 MiB → 1 MiB (`get_workspace_size()` returns
  152 320 B across every geometry tried). Qwen3-30B-A3B-NVFP4 own peak VRAM
  20932 → 20454 MiB.
- **"Prefer a published Modelopt checkpoint" no longer stands unmeasured**:
  against a bit-identical Modelopt export of Qwen3-14B: **Modelopt 10.0301,
  `imp-quantize` without `--calib` 9.9252**. Enough to retire the blanket advice,
  not to reverse it.
- **`scripts/check-release.sh` runs in CI** as `Release hygiene` and pins the
  version across `CMakeLists.txt`, `CHANGELOG.md` and `docs/BENCHMARKS.md`. It
  was wired into nothing before; cutting this release found two maintainer paths
  that had been on `main` for days.
- **One `needs_constrained` flag** replaces `needs_json_mode` /
  `needs_schema_mode`; regex and GBNF take the same pipelined path. Measured
  neutral, shipped for consistency.
- **`--mem-report` names every `VRAMAllocator` charge** instead of estimating the
  executor's. Diagnostics only.
- `tools/imp-server/tool_call.cpp` split (Gemma-4 dialect parser to
  `tool_call_gemma.cpp`), clearing the repo's only hard-review file-size
  violation.

### Fixed

- **Decode paid for context capacity it never used, up to -38 % on the served
  path.** The NVFP4 decode cache's reservation was subtracted from the budget it
  spends from. Same 280-token request at `max_seq_len` 1024 → 40960: **160.10 →
  99.29 tok/s before, 162.77 → 163.24 after.** (#1100)
- **The library reserve was measured through a window that missed most of it**,
  costing one model 4x its KV capacity. Qwen3.6-35B-A3B-NVFP4's second start gets
  **16 384 tokens instead of 4096**; attribution 98.3/96.6/89.7 % → ~100 %.
- **A MoE checkpoint whose experts imp cannot read now fails to load** instead of
  routing through null experts and generating garbage, measured on `gpt-oss-20b`
  in BF16, which logged "unrecognised layer weight" per layer, loaded, and
  produced `:!!!!!!!!!!`.
- **The persisted prefix cache dropped the KV scales**, so a restored block
  decoded against whatever scales were in the pool, wrong attention, no error.
  Only on KV dtypes with a separate scale pool (NVFP4, INT8, INT4, MXFP4_KV).
  Format version 3.
- **The prefix cache could serve one request's image to another**: it is
  addressed by token ids and every image token carries the same id. Block hashes
  are now salted with the image content.
- **An image that spanned a prefill chunk boundary got the wrong half of itself.**
  Both vision kernels find "the k-th image token" by scanning the span they are
  handed, which under chunked prefill is one chunk. Reachable on defaults.
- **`top_k` above 128 sampled from the previous decode step's candidates**:
  `cub::DeviceTopK::MaxPairs` writes nothing from its second call while returning
  `cudaSuccess`, and nothing checked the code. Replaced with a full-vocabulary
  sort. (#1142)
- **The sampler drew the same quantile on every token.** Seeds are `base_seed +
  step` and an LCG's first output is affine in its seed, so the draw was
  effectively constant. Fixed with a splitmix32 finalizer; same seed still gives
  the same token.
- **A CUDA graph could replay a kernel whose scratch pointer had been freed**:
  six `compute/` statics grew with `cudaFree` + `cudaMalloc` and now come from the
  T2 arena, which never frees. (AUDIT B13)
- **The first `response_format` request after a model load could come back
  unconstrained**: `JsonConstrainer` allocated its allow list lazily mid-decode,
  and under VRAM pressure `apply_mask` returned without masking and without
  logging. (#1104)
- **Streaming leaked the chain of thought as the answer whenever tools were
  present**: a tool request renders a pre-closed think block, so the model emits
  only the closer and the splitter waited for an opener that could never arrive.
  Found by pointing the real Claude Code binary at imp-server.
- **Streamed non-ASCII text was corrupted** (`"größer"` → `gr<?><?>ßer`): a BPE
  token can end mid-character, and the stop-sequence holdback cut at a byte
  offset. Now stitched at detokenization and cut at a codepoint boundary.
- **`imp-quantize` wrote a "quantized" checkpoint whose experts were untouched**:
  the 3-D refusal sat behind a `.weight` name test that no real stacked checkpoint
  matches, so experts were copied through as BF16 while `hf_quant_config.json`
  announced NVFP4. Such a checkpoint is now refused before anything is written.
- **`imp-quantize` silently produced a broken MoE checkpoint**: the HF-standard
  per-expert 2-D layout was quantized and loaded and then emitted garbage. The
  cause is the **MLA latent projections** and the **MoE router**, both now
  refused. DeepSeek-V2-Lite 29.26 → 8.91 GiB (3.28x).
- **`json_object` accepted a trailing comma (#1096) and the schema-less FSM
  emitted structurally invalid JSON (#1067)**: both container-stack bugs; the
  schema FSM was never affected.
- **Llama 3.2 tool calls were dropped**: 3.2 emits a bare JSON object where 3.1
  used the `<function=F>` envelope. Accepted now, but only for a name the request
  offered: a fabricated call is worse than a missed one. Llama-3.2-3B 4/6 → 6/6.
- **An undersized `kv_cache.swa_snapshot_mb` silently disabled prefix caching**:
  strictly worse than `0`. It now warns with the required size and both ways out.
- **`/image` in the interactive CLI loaded a picture the prompt never
  referenced**: the multi-turn path branched on the mmproj tower alone, so on
  Qwen3-VL it rendered a prompt with no image tokens.
- Tool-call enforcement derives from the post-load template; multi-turn tool
  replay re-renders in the XML shape the model emits; Qwen XML close tags are
  matched newline-anchored. `--mem-report` counted the FP8 SSM sidecar twice.

### Removed

- **`speculative.recycle_loop`** (verify-in-loop) and ~1.5k LOC of support. A
  nine-class prompt sweep found no class where the loop beat the same
  configuration with it off; against the eager drafter it cost a consistent
  5.6-8.3 %. The eager `speculative.token_recycling` stays (measured neutral).

## [0.19.2] - 2026-07-17

Hardening release: a latent KV prefix-cache corruption fix plus a
diagnostics/robustness sweep. Decode measured neutral at every step
(Qwen3-Coder-30B NVFP4 spec-OFF tg256 402.6 ± 0.3 tok/s).

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Post-launch CUDA error checks at 399 kernel-launch sites**: new
  `IMP_CUDA_CHECK_LAUNCH()` (cudaPeekAtLastError-based, so downstream propagation
  is unchanged). Launch-config failures surface where they happen instead of at
  the next synchronizing call; coverage ~1 % → 100 % of `<<<>>>` sites in `src/`.
  (PR #1044)
- **RAII owners for CUDA graph handles** (`core/cuda_raii.h`): every manual
  destroy+null pair replaced, error paths structurally leak-safe, semantics
  preserved 1:1. (PR #1045)
- **`cache_control` per-breakpoint pin boundary**: the LAST marked block now
  bounds the prompt-KV pin instead of always pinning the whole prompt, which
  reduces pin-budget pressure in multi-turn agent loops. Additive; 7 new contract
  tests. (#1046, PR #1049)
- **`make asan`**: reproducible host-code ASan+UBSan over the CPU test binaries,
  WSL2-capable (unlike compute-sanitizer). Baseline: 0 imp-code findings. (#1047)

### Fixed

- **KV prefix-cache block double-ownership after rollback.** Rollback freed
  hash-registered blocks to ref 0 without erasing the hash entries, so a later
  same-prefix allocation `inc_ref`'d a block sitting in the free list and the next
  free pushed it in twice, silent cross-request KV corruption. Trigger: KV-pool
  pressure during prefix-cache allocation plus a same-prefix retry, with prefix
  caching default-on. Found by the new `LeakUnderSustainedChurn` test. (PR #1044)
- **Sticky CUDA error after the expected graph exec-update fallback**: a handled
  reinstantiate path left a stale per-thread error until teardown cleared it with
  a WARN. (PR #1048)
- Last two compiler warnings cleared, a full rebuild is 0 warnings under
  `-Wall -Wextra -Wpedantic`. (PR #1044)

## [0.19.1] - 2026-07-17

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Per-layer attention routing for heterogeneous models** (Gemma-4 dual head_dim
  256/512): the hd=256 SWA majority rides FA2 f16-QK while hd=512 global layers
  stay on the faster materialized cuBLAS path, with a new fused WMMA FMHA hd=512
  instantiation as the O(n)-memory fallback. Gemma-4 keeps full 2048-row chunks at
  any context (was ~190 rows at 64k); Gemma-4-12B pp16384 **+5.3 %**. (PR #1042)
- **`gemm.fp8_attn_proj`**: per-row-scale FP8 E4M3 decode sidecar for
  full-precision attention projections. Default `auto` = full q/k/v/o on gpt-oss,
  whose BF16 projections had no decode cache and ran as 2 B/elem FP16 GEMVs
  (33.5 % of the decode window): gpt-oss-20b decode **349.7 → 391.2 tok/s**,
  turning the llama.cpp b9976 tie into a +13-19 % lead. PPL unaffected by
  construction. (#984, PR #990)

### Changed

- **Dependency bumps**: CUTLASS v4.5.3 → v4.6.1 (measured perf-neutral on sm_120
  decode) and cpp-httplib v0.48.0 → v0.50.1, which picks up three security fixes
  including a TLS use-after-free in `SSLClient`, imp-server uses it for image-URL
  fetches. Dockerfile ARG defaults re-synced with `cmake/imp-deps.cmake`.
- **`gemm.nvfp4_lm_head` is now `"auto"` with a per-model net rule**: ON for
  native BF16/F16 heads (+8-16 % decode, +2.2 % PPL) and small dense GGUF heads,
  OFF for larger or MoE GGUF heads, which measured net-negative. Legacy
  `true`/`false` still parse. (#982, PR #990)

### Fixed

- **n-gram spec decode was -39 % at moderate context on GGUF K-quants.** The
  verify chunk took the M>1 prefill dispatch, which dequantizes the full
  quantized source per GEMM, so on Qwen3-14B Q6_K a verify step cost ~7x a decode
  step and speculation lost even at 100 % accept. Verify GEMMs now read the NVFP4
  decode overlay: 14B Q6_K at ctx 2048 **91.9 → 153.2 tok/s**, 8B Q8_0
  **209.8 → 312.6**. Greedy output byte-identical to spec-off. (#998)
- **Prefill CUDA graph replayed stale chunk geometry on continuation chunks**:
  the graph was only invalidated on (chunk_len, block_count) changes, so chunk 2+
  attended with chunk-1 geometry and silently truncated long context
  (teacher-forced PPL 8.30 → 15.35 past the second chunk on Qwen3-4B Q8). Only
  offset-0 chunks are captured now. (#981)
- **Quantized-KV prefill chunks no longer attempt graph capture**: the
  dynamic-scale append does a D2H absmax sync per chunk, which is illegal under
  capture, so every chunk aborted its capture and wasted a full forward. Every
  >2048-token prompt on a Qwen3 GGUF had been paying this.
- **KV-pool exhaustion at decode is diagnosable**: the reject-newest cancel was
  completely silent and surfaced as a bare "internal error". The scheduler now
  logs the exhaustion with remedies, warns at admission when a prompt leaves less
  than one KV block of headroom, and `imp_decode_step` returns
  `IMP_ERROR_CANCELLED` instead of `IMP_ERROR_INTERNAL`. (PR #1042)

## [0.19.0] - 2026-07-12

First cross-engine PPL-parity measurement, with two real tokenizer/quant fixes
out of it; dense n-gram speculation now wins long context; batched serving
861 → 1173 tok/s at 16 streams.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Suspend to RAM** (`POST /admin/suspend` / `/admin/resume`), park the loaded
  weights in host RAM and free the GPU completely, then resume in seconds. Only
  weights stay warm; sessions and KV do not. Models whose device buffers are
  transformed in place answer a clean 501, and capture is gated on host
  `MemAvailable` (507) rather than driving the host into swap.
- **On-disk warm weight cache** (`[warm_cache] enabled`, default on): the first
  cold load persists its *transformed* uploads to `~/.cache/imp/warm`; later boots
  mmap them. Near-zero for GGUF and NVFP4, ~model-size for BF16-dense where it
  saves the most. Version- and fingerprint-guarded.
- **`diagnostics.ppl_first` / `.ppl_last`**: NLL counting window for
  `--perplexity`, matching llama-perplexity's `first = n_ctx/2` for exact
  cross-engine alignment.

### Changed

- **Dense n-gram speculation now WINS on long context.** The verify chunk moved
  off the small-M prefill FA2 tile onto the batched-decode split-K paged kernels
  (557 → ~65 µs/layer at 16k), plus a depth-aware gate that discards 1-token
  drafts past the point where a verify stops paying. Versus spec-off on
  Qwen3-8B-Q8_0: **+45 % at 512 ctx, +27 % at 13312, -0.6 % at 15872**, where the
  same three points read -8 % / -23 % / -62 % before. Output token-identical to
  greedy. (#964)
- **FP8 KV cache auto-enables on GGUF Qwen3 dense/MoE.** GGUF exports never
  declare the FP8 hint the auto policy required, so long-context GGUF decode was
  leaving ~40 % on the table (Qwen3-8B Q8_0 at 16k: **150 → 211 tok/s**). Only
  families measured PPL-neutral at 16k are admitted (≤0.15 %).
- **Concurrent decode at 16 streams: 861 → 1173 tok/s (+36 %)** on
  Qwen3-Coder-30B-A3B-FP4, above the published vLLM reference for this model class
  on a 5090 at per-stream TPOT parity, single-stream unchanged. Four
  nsys-attributed fixes, the largest being one pinned strided sampling readback
  per step instead of a pageable one per row (which blocked the host ~850 µs per
  sequence per step).
- **Pipelined batched decode** (`runtime.decode_pipeline`, default on), at n≥2
  with CUDA graphs one decode step stays in flight, so host bookkeeping overlaps
  GPU compute. Coder-30B-FP4 at 16 streams 915 → 970 tok/s, TPOT 17.0 → 16.1 ms;
  n=1 never pipelines. Uniform-composition runs are bit-identical to the per-step
  path.
- **`gemm.nvfp4_lm_head_cutlass` default ON**: the batched-decode LM head runs as
  one CUTLASS NVFP4 GEMM, one head weight read per batch instead of ceil(n/4).
  This was the opt-in behind the 1173 tok/s headline. PPL cost +1.9-2.1 % on
  MoE/hybrid, +0.2-0.5 % on dense; batch=1 output bit-identical either way.
- **FP8 SSM-projection decode sidecar extended to GGUF hybrids**
  (`gemm.fp8_ssm_proj`): the Q8_0-kept GDN projections of UD quants were in no
  decode cache at all. Qwen3.6-35B-A3B UD-Q4_K_M decode **224.4 → 272.0 tok/s**,
  ahead of llama.cpp's ~229; PPL +1.8 %, a documented trade. Sub-8-bit GDN sources
  are excluded on purpose.
- **Roofline baseline re-pinned** (config_version 4): the old pin predated
  FA2-hd256 and the FP8 sidecar. Adds an `nvfp4-hybrid` cell and reaches 0
  unclassified kernels, from 51-63 % of the q4k-moe prefill window.

### Fixed

- **Qwen3.5/3.6 GGUF tokenization was non-canonical**: `tokenizer.ggml.pre =
  "qwen35"` fell through to the gpt2 per-char-punct fallback, over-splitting
  symbol runs by +13 % tokens on a 95 KB corpus. Now routed to the qwen2 scanner,
  token streams verified identical to `llama-tokenize`. Found by the first
  PPL-parity sweep.
- **The NVFP4-LM-head opt-outs were dead on GGUF checkpoints**: the collector
  added the head unconditionally, so `gemm.nvfp4_lm_head=false` silently did
  nothing. That head's quantization is the entire cross-engine PPL gap vs
  llama.cpp (+1.5…+4.8 %).
- **Qwen3.6-35B illegal memory access / silent garbage past 16k context**: when
  StreamingLLM auto-enabled, eviction retained a ceil-aligned window while the
  paged decode kernels start reading floor-aligned, so they read a freed -1
  sentinel block. (#963)
- **gemma-3-12b GGUF decode illegal-memory-access**, the last hard crash in the
  known-issues list: VRAM-budget starvation silently dropped 35 of 49 tensors to
  the from-scratch NVFP4 build that corrupts decode. Those weights now stay on the
  dequant-at-decode path, a bandwidth loss, never garbage.
- **KV floor now covers the full advertised context on cheap-KV models**: the old
  min(16384, 4×max_seq_len) floor gave a hybrid a 16.4k pool that a 16k prompt
  fills to 94 %, tripping StreamingLLM on a request that fits outright.
- **Greedy request-order independence in default mode**: the documented "30B
  NVFP4 MoE nondeterministic at temp=0" flipper: the first request of a process
  ran one decode step on a different kernel mix than every later one. The decode
  graph pool is pre-armed in warmup and `runtime.warmup` defaults true; verified
  3 processes × 12 requests = 36/36 byte-identical.

### Removed

- **`gemm.nvfp4_ssm_proj`**: bit-rotted in the tier refactors (71 tok/s against
  its original 248 on Qwen3.6-35B Q4_K_M) and superseded by the GGUF branch of
  `gemm.fp8_ssm_proj`, which is both faster and quality-safer than 4-bit into the
  recurrent scan.

## [0.18.1] - 2026-07-10

### Changed

- **The per-token SSE streaming loop is one shared driver**
  (`tools/imp-server/stream_driver.cpp`): the outer token loop was hand-copied
  per dialect (~600 LOC each) and kept drifting (#892, #941). The three handlers
  are now thin wire-format adapters. Net -732 LOC. (#951)
- **Directory sweep**: removed four March-era one-off tools with zero references
  and the dead `CUDA_ARCHITECTURES` build-arg from `docker-compose.yml` (silently
  ignored since the sm_120a-only build).
- **Docs consolidated under `docs/`; repo root holds only README / CHANGELOG /
  CONTRIBUTING / AGENTS.md / CLAUDE.md.** Superseded point-in-time reports removed
  (full text in git history, indexed in `docs/archive/README.md`).
- **Structural audit #6** (`docs/archive/structural_debt_2026_07_10.md`), swept
  the ~40 PRs since audit #5; confirmed findings filed as #941, #942, #943.
  Cleanup landed alongside.
- Internal single-sourcing: the SSM conv-channel count is a derived
  `ModelConfig::ssm_conv_channels()` (was hand-derived at 9 sites), and the
  native-NVFP4 cache-demand scan runs once per engine init instead of four times.
  (#952)

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`gemm.fp8_ssm_proj` (default ON)**: FP8 E4M3 decode sidecar for the
  native-precision GDN/Mamba projections on NVFP4 hybrids: Qwen3.6-35B decode
  **268.6 → 320.3 tok/s** spec-off. These projections were the single largest
  decode slice (34.6 % of GPU time as FP16 GEMVs) because producer recipes exclude
  them from NVFP4 and 4-bit GEMV on their wide shapes *regresses*. Per-row scales
  keep PPL flat (one per-tensor scale over the fused pack cost +4 %).

### Fixed

- **The decode CUDA graph re-derives its launch topology when the context
  high-water mark grows**: a long-prompt request after short ones no longer
  wedges the engine. The intended re-capture trigger never fired because the
  decode batch pool pads `max_blocks_per_seq`, so a graph captured at ctx≈35
  replayed a stale topology at ctx≈2400 and faulted, after which every request
  returned 0 tokens after 300 s. The full degeneration suite now passes against
  the Qwen3.6-35B server for the first time. (#948)
- **Drift bugs surfaced by the streaming-loop unification** (#951):
  `/v1/responses` emitted an empty `function_call_arguments.delta` for buffered
  tool calls and reported `reasoning_tokens: 0` regardless; `/v1/messages` streams
  were missing `imp_inter_token_seconds`, dropped mid-args tool-call arguments and
  left the engine request running on a failed keepalive write; neither route set
  the think-budget state, so enforcement never engaged there.
- **Streaming `/v1/responses` requests update server metrics and send SSE
  keepalives**: the loop never touched `requests_total`, the token counters or
  the histograms, and emitted nothing during long prefills, so reverse proxies
  could kill the idle stream. (#941)
- **The pre-upload KV reserve computed 0 bytes for NVFP4/MXFP4_KV cache dtypes**:
  it multiplied by raw `dtype_size()`, which has no case for packed 4-bit KV. The
  packing- and scale-aware calculation is now shared between the VRAM planner, the
  expert-offload reserve and the KV init log. (#942)
- **`workspace_estimate()` no longer charges the 256 MiB cuBLAS S-matrix on
  FA2-served configs**: the allocator has skipped that buffer since #932, but the
  estimate still held phantom headroom out of the cache/KV planners. (#943)
- **An explicit `enable_thinking: true` is honored on templates that default the
  switch to a closed block** (e.g. Qwen3.5-4B). Only `false` was ever stamped, so
  an explicit *true* was dropped and the model answered directly instead of
  reasoning. Without an explicit request the variable stays undefined, so the
  template author's default wins.

## [0.18.0] - 2026-07-09

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Stage-1 HD=256 FA2 port** (`attention.fa2_hd256`, default off): the
  register-resident FA2 prefill kernel gains head_dim=256 instances (the
  double-buffer would need 135 KB smem against the 99 KB sm_120 opt-in; the pv-f16
  variant fits in 228 registers with zero spills). On Qwen3.6-35B-A3B-NVFP4:
  kernel **4.3x** the SMEM-tiled WMMA FMHA, e2e prefill +10.6 % pp4096 / +24.8 %
  pp8192, teacher-forced PPL 10.44 vs 10.58 baseline.

### Changed

- **HD=256 FA2 is default-on, and the FP8-KV deterministic forcing is lifted for
  it.** head_dim=256 models (Qwen3.6 hybrids, gemma-3-class) route prefill through
  the f16-QK FA2 kernel; single-shot prefill gains the chunked path's uniform-shape
  refinement, so GDN/Mamba2 hybrids take FA2 at any head_dim instead of falling to
  cuBLAS. Learned sinks (gpt-oss) and heterogeneous per-layer shapes (gemma-4) keep
  cuBLAS.

### Fixed

- **Qwen3.5-4B-mxfp4 returns its answer in `content`, not `reasoning_content`.**
  The server defaulted thinking ON whenever the template merely *mentioned*
  `enable_thinking`, but this template defaults it to a pre-*closed* empty block,
  so the splitter trapped the whole answer in `reasoning_content` with empty
  `content` on every endpoint. The flag is now reconciled against what the
  template actually rendered into the prompt tail. Genuine reasoning models are
  unaffected. (#934 follow-up)
- **MXFP4-GDN hybrids no longer serve `!!!…` garbage when VRAM is tight.** On GDN
  hybrids the native MXFP4 GEMV is unavailable, so decode needs the FP16 dequant
  cache (~4x the raw MXFP4 bytes) resident, and the VRAM budget never charged for
  it: the KV pool ate the headroom, the fallback failed to allocate, and decode ran
  against weights with no usable kernel. The budget now reserves it up front, and
  the fallback throws a legible out-of-VRAM error instead of silently skipping the
  alloc. (#934)
- **Qwen3.5-4B-mxfp4 decode no longer aborts CUDA-graph capture with cuBLAS
  status-14.** The GDN projection GEMM (FP16, N=32) was rejected by the
  capture-safe WMMA kernel's `N < BN` guard and fell through to cuBLASLt, which
  fails under stream capture on sm_120. The kernel already masks partial tiles in
  both load and store, so the guard was needlessly conservative. Pinned by a new
  N=32 test.
- **Deterministic cuBLAS GEMM validates its algo choice.**
  `runtime.deterministic_gemm` picked cuBLASLt's top heuristic candidate blindly,
  skipping the per-candidate warmup the timing path uses precisely because the
  heuristic can return algos that fail at runtime on sm_120: a bad `results[0]`
  then failed with status 14 and the `void` wrapper continued with a garbage
  buffer. It now probes candidates in stable heuristic order and takes the first
  that survives. Determinism preserved.
- **A totally-failed GEMM is fatal instead of silent garbage.** When both
  `cublasLtMatmul` and the `cublasGemmEx` fallback fail, `gemm` throws rather than
  leaving an uninitialised output buffer for the forward pass to turn into
  gibberish.

## [0.17.3] - 2026-07-09

Native-NVFP4 serving fix release: the mandatory decode caches are reserved before
the elastic VRAM consumers, so large NVFP4-prequant MoE models reach full decode
cache coverage and captured decode graphs under pure default config.

### Fixed

- **VRAM ordering: mandatory NVFP4 decode caches are reserved before workspaces
  and the KV pool.** They were built last from already-starved free VRAM, and a
  partial cache aborts decode graph capture, which pinned Qwen3.6-35B-A3B-NVFP4 at
  **26-40 tok/s** under default config. A balloon allocation holds the exact demand
  until the cache build: default config now reaches full caches and a captured
  decode graph, **247-249 tok/s** with a 138k-token KV pool. GGUF/FP16 budget
  arithmetic is byte-identical (pinned by test); escape hatch
  `[vram] native_cache_reserve`. (#926)
- **Loud WARN when the KV pool collapses below its token floor.** With an oversized
  `max_batch_size` the batch-scaled workspaces can shrink the pool to the 16-block
  minimum; longer requests were silently cancelled at admission while `/v1/models`
  kept advertising the full context. Log-only. (#927)

## [0.17.2] - 2026-07-08

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Context-window auto-detection across the three live conventions**, so
  OpenAI-compatible clients can stop keeping a hard-coded table: `GET /v1/models`
  carries vLLM's `max_model_len` and llama.cpp's `meta.n_ctx_train`, plus new
  `GET /props` (llama.cpp shape) and `GET /info` (TGI shape). All three report the
  same engine-detected `max_seq_len`. (#921)

## [0.17.1] - 2026-07-08

### Changed

- **Adopted C++23 idioms across the tree, no functional change** (#919):
  `std::to_underlying` at ~67 enum-cast sites (a hard compile error on non-enums,
  so the build itself confirms every site), `deducing this` collapsing four
  duplicated const/non-const accessor pairs, and `static operator()` on six
  stateless functors. `std::expected`, `std::mdspan`, `std::print` and
  `[[assume]]` were deliberately left out.

### Tests

- Cover `format_tool_response` and `reconstruct_tool_call_output`. (#914)

## [0.17.0] - 2026-07-08

Toolchain-modernization release: the engine builds as **C++23** on an **Ubuntu
26.04 / GCC 15.2 / CUDA 13.3** base (was C++20 / Ubuntu 24.04 / GCC 13). Decode
verified neutral.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **FP8 tile decode-attention kernels**: token-tiled FP8 split-K decode with K and
  V staged in one cp.async group, long-context decode **+51 %** (#899); a
  GQA-batched variant reads each KV head once across the warp group for a further
  **+14 %** (#900).

### Changed

- **C++ standard raised to C++23** (host + CUDA). CMake's NVIDIA-CUDA module has no
  CUDA23 dialect flag, so the build teaches it `-std=c++23` explicitly. No source
  changes were required. (#916)
- **Build toolchain to Ubuntu 26.04 / GCC 15.2**, which catches the GCC-15
  missing-include class in CI. Note: nvcc silently drops `-std=c++23` on a host
  compiler older than GCC 14, so dev/profiling images must be on this base; the
  `impdev:ncu` recipe is committed at `tools/Dockerfile.ncu`. (#907)
- Retired the legacy config surface: env-var seeding down to `IMP_DETERMINISTIC` +
  `IMP_FMHA_FA2`, turboquant aliases and dead flags (#879); `imp.conf.example`,
  `--help` and config comments synced to parser reality (#878).
- VRAM-layer audit: dead modules removed, one reserve floor, honest budget logs
  (#877). Tokenizer dropped its duplicated JSON parser for shared
  `model/json_util` (#887). Analysis/roofline tooling tracks the latest toolkit
  (#908, #904).

### Fixed

- **MLA (DeepSeek-V2/V3) YaRN rope-mscale**: the RoPE cos/sin were scaled by
  `yarn_get_mscale(factor, mscale_all_dim)` instead of the HF ratio, inflating the
  rotary embedding by 1.261x on V2-Lite, and the error compounds with position.
  Same-corpus PPL against HF bf16 on DeepSeek-V2-Lite: 534-token **+24.4 % to
  +2.75 %** (imp 7.78 to 6.43, HF 6.25). Generalizes correctly to V3, where the
  two mscales differ. (#880)
- **MTP draft-head mrope applies YaRN / rope-scaling** (was plain NeoX RoPE), so
  the drafter no longer drifts from the verifier on rope-scaled models. (#913)
- **Async mempool is trimmed on `Model` teardown**, not only at the C-API
  boundary, releasing device memory between in-process model swaps. (#915)
- **A failed CUDA-graph capture no longer wedges the engine**, plus planner-driven
  KV-pool sizing. (#874, #875)
- **GCC 15 build**: added the `<algorithm>` / `<numeric>` includes libstdc++15 no
  longer pulls in transitively. (#903, #906)
- No-GPU audit sweep #888-#894: server admission control, observability, `/health`
  locking, embeddings, API strictness and tool-call suppression, plus dead code and
  doc drift (#901).

## [0.16.2] - 2026-07-04

FP4-attention research batch: the #846 program (SageAttention3, ThriftAttention,
KV-append-quant) is closed end to end with measurements on every branch. All new
knobs are research scaffolds and ship **default-off**.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **`attention.mxfp4_promote_budget`** (default 0): ThriftAttention-style outlier
  block promotion in the MXFP4 FMHA, where the top-scoring fraction of visible KV
  tiles computes exactly instead of FP4. Takes the FP4 attention quality gate from
  +9.9 % / +4.4 % NLL to **-0.6 % / -0.2 %** at a 5 % budget. (#870)
- **`attention.mxfp4_paged_kv`** (default off): chunked-prefill continuation reads
  K/V directly from the paged NVFP4 KV cache, with the current chunk staying fresh
  FP16 via force-promoted tiles. Quality gate passes (+0.34 % NLL at 9.3k);
  kernel-level perf refuted, so it ships as a quality-validated scaffold. (#872)

### Changed

- Docs: `MISSION_JOURNAL` records the full measurement chain. FP4-MMA delivers as
  advertised (tensor pipe 40.8 % to 2.2 %) but in-kernel K quantization costs
  3.34x FA2's instruction budget; quantizing the RECENCY window is the entire
  quality cost of FP4 KV storage (stored-FP4 current chunk +3.7-5.4 % NLL even
  with exact compute, stored-FP4 past is roughly free). (#871, #872)

## [0.16.1] - 2026-07-04

Spec-verify economics batch (#847 ladder): chunk-path overhaul, default
suffix-speculation on Qwen3.6-27B prompt-echo **81 to 131 tok/s** (+61 % vs
v0.16.0), 35B-A3B +10-15 %.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Encoder/embedding-model support**: `nomic-bert` GGUF checkpoints load into a
  dedicated encoder path (bidirectional no-KV forward, BERT WordPiece tokenizer,
  true LayerNorm-with-bias kernel, mean pooling and L2 on device).
  `/v1/embeddings` serves it; HF-oracle-verified at cos ≥ 0.999 on Q8_0. Classic
  BERT/bge/e5 stay rejected. (#836)
- **SuffixDecoding-style suffix drafter**: a per-request suffix index over prompt
  plus generated output with frequency-voted continuations and adaptive draft
  length replaces plain n-gram prompt-lookup as the default draft source
  (`speculative.suffix`). (#848)
- **Speculative decoding on hybrid (GDN/SSM) models** (`speculative.hybrid`,
  default on): the verify chunk snapshots the committed recurrent-state slab and
  restores it on partial acceptance. Measured greedy: Nemotron-3-Nano-30B code-edit
  **+60 %**, Qwen3.6-35B code-edit +18 %, Qwen3.6-27B prompt-echo **+156 %**.
  Token-lossless verified. (#847)
- **MTP verify activation** (`--mtp-spec-decode <k>`, default off): the trained MTP
  head feeds the verify loop when the suffix matcher has no match. Loads both
  sidecar MoE heads and embedded dense heads, with an economics guard that dooms
  MTP drafting per request when average emitted/verify cannot beat the async loop
  (measured: accept 44-91 % but net-negative on current verify economics). (#847)
- **MTP chain lm_head via the NVFP4 decode cache**: the per-draft full-vocab GEMV
  reads the NVFP4 LM-head cache when one exists, ~3.5x less HBM traffic (2.5 GB to
  0.7 GB per drafted token on Qwen3.6-27B's 248k vocab). Draft-only precision,
  verification stays lossless. Note a chain of k emits at most k+1 tokens per
  verify, so k=2 cannot pass the default economics threshold. (#847)
- **Graph-captured verify chunk**: per-(bucket x KV-tier) CUDA graphs replace the
  eager verify forward, reading the real KV length from device so a captured graph
  replays correctly as context grows. Coder-30B echo **+65 %**, Q8 +7 %;
  Mamba2/GDN hybrids capture too but measure ±0, being scan-dominated rather than
  launch-bound. (#856, #855, #859, #861)
- **Opt-in schema jump-ahead** (`constrained.jump_ahead`, default OFF): a
  char-level FSM probe drafts structurally-forced spans as teacher-forced chunks,
  every emitted token still masked-sampled from its true logits row. Measured
  net-negative (-11 % on 14B-NVFP4) because the model picks context-dependent
  tokenization splits the canonical draft misses. #844 closed; kept as scaffold.
  (#849)
- **NVFP4-attention research knobs** (#868, idea #846, refuted):
  `attention.mxfp4_blockscale`, `mxfp4_ksmooth`, `mxfp4_pv_fp4`. Per-16 blockscale
  rescues FP4-QK from the catastrophic per-row failure mode (PPL 31546 to 5.90 on
  Qwen3-14B-NVFP4 at 199 tokens) but the residual noise compounds with context
  (+10 % NLL at 9k). All three default OFF.

### Changed

- **Small hd≠128 verify/boundary chunks prefer the tiled FMHA over cuBLAS.**
  cuBLAS re-runs its per-new-shape algo selection on every call (workspace memset,
  candidate benchmark, blocking event sync), and spec-verify chunks grow `ctx_len`
  every step, so hd=256 models paid ~93 such trios per verify. Measured on
  Qwen3.6-27B: verify **78 to 59 ms**, 34 to 44-46 tok/s (+31 %).
- **Small-M NVFP4 GEMM: batched GEMV replaces the dequant fallback** for M ≤ 16.
  The weight is read once per MR=4 tile at 0.25x FP16 bytes instead of
  dequantizing the whole weight every chunk: `dequantize_nvfp4_kernel` drops from
  48 % to 4 % of GPU time on a Qwen3.6-27B MTP-only verify.
- **Batched verify/eval LM heads**: the spec-verify logits GEMV over drafts+1 rows
  reads each weight tile once per 4-row batch instead of once per row (Coder echo
  **+50 %**), and the dp4a LM-head path gets the same treatment. (#854, #857)
- **Device-side MTP draft chain** (dense MTP heads): chain step i's argmax lands in
  a device slot and feeds step i+1's embedding lookup on-device, so one D2H drains
  the whole chain. E2e-neutral today, but required groundwork for capturing the
  chain into a graph. MoE MTP heads keep the host loop.
- **Persistent K/V gather scratch for the eager chunked path** replaces a
  ~140-alloc-per-verify `cudaMallocAsync`/`FreeAsync` pair on hybrids, removing the
  acknowledged hot-loop-malloc exception.

### Fixed

- **Non-gated NVFP4 MoE da_cache never built**: `!empty()` id checks against the
  loader's pre-sized all-invalid id vectors meant RELU² models took the per-call
  H2D fallback, whose `cudaMemcpyAsync` from stack vectors replays from dead stack
  addresses once recorded into a verify graph. With the cache built, hybrid verify
  graphs record and replay cleanly (Nemotron-3-Nano 23/23, deterministic). (#860,
  #861)
- **MoE host-args launches and NVFP4 capture-refusal now fail loud under stream
  capture**: the M>1 dequant fallback's silent return and an unchecked D2H both
  recorded graphs with missing work (`misaligned address` at replay, `<unk>`
  output). Also a genuine eager bug: the hybrid conv tail wrote zeros instead of
  shifting the previous state on chunks shorter than `conv_kernel`. (#858, #859)
- **Chunked-prefill q_offset and fully-masked-row guard in the opt-in MXFP4 FMHA**:
  continuation chunks masked with local row indices, and fully-masked rows could
  poison the online-softmax denominator. (#868)
- **Schema keys reject backslash escapes**: `OBJECT_KEY` accepted `\` and swallowed
  it, so the emitted text carried the escape while the FSM matched the raw key.
  (#850, #851)
- **tools + json_schema preamble slack raised**, so the schema mask no longer fires
  mid-deliberation on tool-call requests. (#840, #842)

## [0.16.0] - 2026-07-02

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Hard per-process VRAM budget**: `--vram-budget <mb>`, `[runtime]
  vram_budget_mb`, and the previously-inert C-API field. All 19 sizing sites see a
  virtual GPU of the given size, so multiple imp-server processes can share one
  card; a co-tenant's pre-existing usage never counts against this process's
  budget. Verified with two simultaneously-started servers (9000 + 8000 MiB) at
  15.9 GiB device total. Best-effort cap, so leave ~1 GiB real headroom. (#838)

### Fixed

- **Model unload leaked weights-sized VRAM** (~8.3 GiB per Qwen3-8B-Q8_0 cycle):
  weights are `cudaMallocAsync`-allocated but were freed with plain `cudaFree`,
  which returns success WITHOUT returning the blocks to the async mempool on this
  stack. Freed with `cudaFreeAsync` everywhere. The reload test now probes actual
  re-allocatability, since WSL2/WDDM under-reports reclaimed pages. (#834, #837)
- **Encoder-only models are rejected on the SafeTensors/HF path too**:
  `is_encoder_only_arch` was case-sensitive, so HF class names slipped past the
  GGUF-only reject and ran a BERT encoder through the causal-LM prefill and
  sampler, giving an illegal memory access on the first `/v1/embeddings` request.
  (#818, #835)
- **A second engine on the same loaded model handle no longer IMAs**: for GGUF
  MXFP4 GDN models the first engine consumes the model sources destructively, so a
  create/free/create cycle rebuilt caches from dangling memory. `Engine::init` now
  rejects a second engine on a consumed model with a clear "reload the model"
  error. (#830, #835)

## [0.15.0] - 2026-07-02

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Prefix caching for hybrid (SSM/GDN) models via recurrent-state snapshots.**
  Reused KV blocks alone cannot skip prefill on a recurrent model, so the engine
  snapshots the per-sequence state slab once per prefill at the largest
  block-aligned prompt position and restores it on a hit. Per-turn TTFT on
  Qwen3.6-35B-A3B-NVFP4 goes from 1.6-6.7 s (linear in history) to a flat
  **1.4-1.9 s**, a 3.5x win at ~10k tokens of history. New
  `server.recurrent_snapshot_mb` budget (default 256 MiB). (#831)

### Changed

- **Hybrid concurrent decode is fair (round-robin) instead of head-of-line.** The
  recurrent scan kernels are single-sequence, so sessions time-slice the decode;
  previously the batch-1 clamp kept the oldest request every step and a second
  session produced its first token only after the first finished (measured: 6.6 s
  of starvation). The slice now rotates every
  `runtime.hybrid_decode_quantum` tokens (default 128). (#831)

### Fixed

- **Prefix-cache reuse no longer counts a chain hole as a reused prefix.** LRU
  eviction can drop an early block while later blocks survive; reuse now stops at
  the first non-cached block, so the caller never skips prefill over a hole with
  uncomputed KV. (#831)
- **The decode graph pool invalidates when the recurrent state slot changes.** The
  captured graph bakes one slot's state pointers, so overlapping request lifetimes
  could replay a graph against a different sequence's state. (#831)

## [0.14.0] - 2026-07-02

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **OpenAI Predicted Outputs (`prediction`)**: client-supplied predicted
  completion text is tokenized into the n-gram draft corpus, never forwarded
  through the model, so output stays a faithful greedy decode.
  `usage.completion_tokens_details.{accepted,rejected}_prediction_tokens` is
  reported. (#825)
- **Streaming through the conditional-graph decode loop**: streaming requests poll
  the mapped ring buffer per token instead of taking a per-step host round-trip, so
  SSE delivers each token as the device burst runs. Max inter-token gap Q8 197 to
  17 ms, MoE 28 to 7.6 ms. (#822)
- **Agentic API-compliance batch**: streaming tool-call dialects (Gemma-4,
  Qwen3.6 XML) via a shared stream filter, `/v1/messages/count_tokens`, OpenAI SSE
  keepalives, `max_completion_tokens`, stop-cap 4 to 16. (#818, #820)
- **`tools/multiturn_bench.py`**: agentic multi-turn replay benchmark with
  per-turn TTFT/decode via SSE, OpenAI-compatible so it runs unchanged against
  vLLM/llama.cpp. (#826, #827)

### Performance

- **n-gram speculation on native-NVFP4 MoE**: the `is_moe` gate is relaxed for
  native-NVFP4 experts (`speculative.moe`, default on), GGUF-MoE stays on the async
  loop where verify re-dequantizes experts. Qwen3-Coder-30B-A3B-FP4 code-edit
  **+49-81 %** at 93 % draft acceptance, Modelopt-30B +29 %. (#824)
- **Serving latency**: decode-aware prefill chunk cap while a decoder is active,
  admission-aware decode bursts so a waiter's prefill is not starved, and
  cross-turn output KV reuse. All no-ops for single-stream; greedy
  byte-identical. (#823)

### Fixed

- **Native-NVFP4 VRAM budget starved the weight caches**: the budget estimated 0
  bytes for native-NVFP4 checkpoints, so the KV hard-clamp took all post-weight
  VRAM and the CUTLASS SF cache never built. **Qwen3-Coder-30B-FP4 server 31.8 to
  300 tok/s**, dense Qwen3-14B-NVFP4 106 to 209. (#826)
- **Qwen3-Coder-30B multi-turn empty output**: imp's Jinja engine did not strip the
  template file's single trailing newline, so the generation prompt rendered with
  an extra blank line and the model emitted an immediate EOS on borderline
  multi-turn contexts. Templates without a trailing newline were unaffected. (#828)
- **json_schema not enforced under concurrency**: the engine-global
  `ConstraintManager` had per-request state holes. Constraint state is now
  per-request with an engine pool. (#821)
- **Long-context chunked-prefill abort / 32-token chunks**: the engine clamped
  every prefill chunk to `cap²/total` and aborted gpt-oss when the clamp hit 0.
  Offset-aware `max_safe_prefill_chunk()` plus `attn_shapes_uniform()` lets
  uniform-per-layer hybrids use the O(n) chunked paths: **Qwen3.6-35B pp10k +80 %,
  Nemotron +115 %, gpt-oss pp40k +69 %, Gemma-4 +35 %**, PPL parity ≤1 %. (#819)
- **Paged-decode split-K / cluster launch failure** falls back to single-split
  GQA/MHA instead of erroring. (#817)

## [0.13.0] - 2026-06-30

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **DeepSeek-V2 Multi-head Latent Attention (MLA)**, the first MLA architecture in
  imp. Stage A reconstructs the full K/V from the latent at projection time so
  every existing attention/paged-KV/RoPE kernel is reused unchanged (#802); an
  opt-in absorbed latent-KV decode stores only the 512-dim latent plus 64-dim
  decoupled-RoPE key for the long-context VRAM win (#803). Validated on
  DeepSeek-V2-Lite.
- **`gemma4_unified` multimodal Gemma-4 checkpoints** are mapped to the Gemma-4
  arch instead of falling back to the llama path and crashing. The text tower is a
  standard dense Gemma-4. (#814)
- **NVFP4-quantized GDN (`linear_attn`) projections** load for NVFP4 hybrid
  checkpoints, so the GDN path is coherent instead of garbage. (#812)
- **SafeTensors/NVFP4 prompt-test battery coverage**: `validate_safetensors.py`
  sweeps one model per (architecture, NVFP4 source-format) cell instead of a
  handful of MoE checkpoints. (#815)

### Fixed

- **gpt-oss GGUF 2^-4 residual rescale**: the official Q8_0-dense
  `gpt-oss-20b-mxfp4.gguf` produced garbage (PPL 2739) while the bf16 GGUF was
  fine. The rescale subtracted 4 from the biased exponent, which leaves denormal
  scales unscaled (16x too large) and flushes exponents 1..4 to zero; on the
  official file 91922/368640 blocks of the attention `wo` had exp==0, cascading
  into a ~20x layer-0 MoE blowup and wrong expert routing. Now scaled in the float
  domain: **PPL 2739 to 4.65**, matching the HF reference. A CPU test sweeps all
  65536 fp16 bit patterns. (#808, #809)
- **Gemma-4 garbled after a GDN/SSM model in the same process.** Gemma-4's global
  layers use head_dim=512, whose paged-decode GQA kernel needs a ~64 KiB shared
  memory opt-in, and that opt-in sat behind a one-shot `static bool` on a kernel
  shared by every model in the process. Re-armed as a high-water-mark opt-in. One
  model per process was never affected. (#815)
- **Cross-model CUDA-error-leak hardening**: a failed best-effort L2
  access-policy-window recorded a sticky per-context error that could outlive the
  engine and trip the next model's guarded kernels. (#815)
- **MTP draft head used silu where the head expects a sigmoid attn-output gate**,
  which crippled draft quality. Correcting it lifts K=1 acceptance from ~10 % to
  85 %+ on Qwen3.6. (#804)
- **NVFP4 MoE expert-scale `cudaFree` guard against offset pointers.** (#813)

## [0.12.6] - 2026-06-26

Patch release: a focused fix chain for the post-`</think>` answer-headroom logic
across all three reasoning formats. Short answers stop cleanly instead of
padding, and reasoning models no longer return empty content when `max_tokens` is
tight.

### Fixed

- **Post-`</think>` grace is content-aware**: the grace that suppresses a too-eager
  stop now releases the instant a real answer token appears, so a complete short
  answer stops on its own `<|im_end|>` instead of being padded to the raw-distance
  budget. (#798)
- **Whitespace tokens no longer release the grace**: the `\n` a model emits right
  after `</think>` must not count as answer content, otherwise a stop following it
  produced a 0-content completion (reproducible ~75 % on Qwen3.6 for terse
  prompts). (#799)
- **gpt-oss Harmony answer-headroom budget**: gpt-oss reasons in the Harmony
  `analysis` channel and has no `<think>` token, so the budget never armed and a
  tight `max_tokens` was consumed entirely inside reasoning. It now force-emits the
  whole final-channel opener when reasoning reaches the reserve limit, because
  forcing `<|end|>` alone lets the model re-open analysis. Corpus empty-content
  count **18 to 2**. (#800)

## [0.12.5] - 2026-06-26

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Adversarial degeneration prompt corpus**: 250 prompts across 8 categories
  (repetition, think-leak, special tokens, adherence, long context, multi-turn,
  multilingual, format), driven by `degen_suite.py --corpus` instead of the
  previous five-prompt battery. (#795)
- **Task to skill routing table** at the top of `CLAUDE.md`, so a fresh session
  maps a task straight to the skill that carries its playbook. (#794)

### Changed

- **`DegenerationTest` loads SafeTensors/NVFP4 models**, not just GGUF, closing a
  coherence-coverage gap on the priority quant. (#792)

### Fixed

- **Streaming reasoning leaked into the `content` channel** while
  `reasoning_content` was also populated. The two streaming handlers shared a
  private demux that flipped to content at the *first* `</think>` and could not
  re-enter on a multi-token marker (Qwen3.6 ships them as multi-BPE added tokens).
  Now one shared `StreamReasoningSplitter` that re-enters via text scan and holds
  back only a partial marker. Also caps the think-budget answer reserve, which had
  force-cut models that finish thinking within the window. (#793)

### Removed

- **graphify knowledge-graph integration** (the skill, `.graphifyignore`, the
  ignore rules and the `CLAUDE.md` section): it bloated the repo without enough
  payoff for this codebase. (#794)

## [0.12.4] - 2026-06-25

### Fixed

- **Native-NVFP4 MoE server crash on the first request** (`gemm_nvfp4:
  B.shape[1]=… must equal weight K=…`). The weight-dispatch shim derived the M>1
  prefill GEMM's K from the weight handle's `shape[1]`, which is the *packed* K/2
  for prequant-loaded NVFP4 weights. K now comes from the activation, per the GEMM
  contract. The fallback was only reached because the v0.12.3 KV-budget defaults
  can starve the CUTLASS NVFP4 prefill workspace. (#790)

## [0.12.3] - 2026-06-25

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Agentic server hardening**: per-request speculative-decode toggle,
  inter-token-latency and cancellation metrics, prefix-cache safety under
  concurrency, an Anthropic-style keep-alive ping, and an agent benchmark harness.
  (#770)
- **Long-context KV-budget defaults for agentic workloads**: the auto
  `max_seq_len` cap and KV-cache fraction are tuned so NVFP4 models no longer
  starve the KV cache while VRAM sits free. (#771)
- **Per-request vision binding**: images travel on the request and the worker
  encodes on admission, so vision requests batch with text instead of pausing the
  engine. (#774)
- **n-gram speculative decode is on by default** for dense models, gated off for
  MoE. (#781)
- **`parallel_tool_calls` is honored** on `/v1/chat/completions`: `false` emits at
  most one tool call, streaming and non-streaming. (#782)

### Changed

- **NVFP4 MoE decode ~2.6 % faster** (Qwen3-30B-A3B-NVFP4, tg256): the SwiGLU
  down-projection precomputes `silu(gate)*up` once per element instead of once per
  output row. Greedy output byte-identical. (#787, #788)
- **CI is much faster on PRs**: clang-tidy moved to its own non-required job scoped
  to changed files, so the required `Build` check dropped from ~26 min to **~4
  min**; docs-only PRs skip the CUDA build. (#785, #780, #783)
- **File-size gate** (`tools/check_filesize.py`) flags oversized translation units
  by recompile blast radius; the 12 largest god-files were split with no functional
  change. (#784)

### Fixed

- **Soundness and hardening**: four HIGH-severity fixes, being a KV-cache
  use-after-free on eviction, fail-fast on a poisoned context, Anthropic
  `x-api-key` auth, and a bounded decode-burst. (#772)
- **Vision global image bind restored** for the C-API / imp-cli path, a #774
  regression. (#776)
- **NUL byte removed** from a `handlers.cpp` comment that made `grep` treat the
  most-edited server file as binary. (#782)

## [0.12.2] - 2026-06-23

### Fixed

- **gpt-oss Harmony channels are parsed** instead of leaking into the response:
  analysis and commentary map to `reasoning_content` (Anthropic: `thinking`) and
  the final channel to `content`, with all control markup stripped. The MXFP4
  decode itself was already correct. (#765)
- **`/v1/completions` streaming is per-token again** for think-capable models; it
  was buffering the whole response into a single SSE frame. (#766)
- **Port-in-use fails fast**: the listen socket is bound before the model load, so
  a conflict errors in under a second instead of after a full load. (#766)
- **gpt-oss MXFP4 SafeTensors load** no longer prints the stale "no SafeTensors
  MXFP4 decode path" warning; the path exists. (#765)

### Changed

- **cpp-httplib v0.46.1 to v0.48.0** (security hardening plus a fix that ignores
  Range headers on unknown-length streaming responses).

## [0.12.1] - 2026-06-23

A bug-fix release closing the issues found in a black-box acceptance test of
v0.12.0. No kernel or perf changes.

### Changed

- **Prefix/prompt caching is ON by default for the server.** It shipped
  default-off, so `cache_read_input_tokens` always reported 0 and warm prompts got
  no TTFT win unless an `imp.conf` opted in, contradicting the documented
  behaviour. Still auto-disabled for SSM/GDN models. (#758)
- **The released Docker image ships `imp-bench`** (it is documented; CI keeps it
  off for build speed). (#760)

### Fixed

- **SSE streaming is real per-token again** on `/v1/chat/completions` and
  `/v1/messages`. A single-stream request buffered every token and flushed at
  generation end (TTFT ≈ full latency), because the GPU-autonomous decode loop only
  surfaces tokens once the whole burst completes. Streaming requests now stay on
  per-step decode (~2-5 % decode cost on 8B-Q8); non-streaming keeps the faster
  loop. (#754)
- **Streaming no longer hangs the client**: `/v1/messages` with a thinking model
  and a small `max_tokens`, and `/v1/completions` with `stream:true`, could spin
  forever without a terminal event when the final token was swallowed by the
  think-strip path. (#755, #757)
- **`response_format: json_schema` can no longer emit invalid JSON**: an unbounded
  `integer`/`number` field let a degeneration-prone model run a digit loop to
  `max_tokens`, leaving the document unterminated. (#751)
- **`think_budget = 0` disables thinking** as documented, instead of removing the
  budget cap, which made a think-capable model reason until `max_tokens` and return
  empty `content`. (#752)
- **A SafeTensors directory with a trailing slash is addressable again**: the model
  id is the path basename, so a trailing slash made it empty and every request was
  rejected. (#756)
- **Clearer model-load errors**: a present-but-corrupt file reports "invalid or
  corrupt model file" instead of "file not found", and a missing local path is no
  longer misrouted to the HuggingFace resolver. (#759)
- **Version string no longer drifts**: `imp_version()` was hardcoded `0.11.2` while
  the project was at `0.12.0`; it is single-sourced from CMake now. (#760)
- **Docs**: dropped the stale "no continuous batching" claim, added the required
  `model` field to the README quickstart curl, documented the C API as
  source-build-only. (#760)

## [0.12.0] - 2026-06-21

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **VRAM-aware auto `max_batch_size`, up to ~2.4x server throughput on MoE.** The
  old heuristic sized the concurrency cap by weight footprint alone, so a >20 GB
  model was pinned to batch=1 and served concurrent requests one at a time with
  ~10 GB of VRAM idle. The cap now derives from real post-load headroom. Measured
  on Qwen3-Coder-30B-A3B-FP4: auto cap **1 to 15**, aggregate decode **258 to 609
  tok/s at 16 concurrent**; Qwen3-14B-NVFP4 4 to 17. Serving-only: `imp-cli` and
  `--bench` still force batch=1, so the perf baseline is unchanged.
- **`imp-bench nvfp4`**, an isolated NVFP4 dense GEMM bench mode used to refute the
  cp.async-occupancy hypothesis on sm_120a.

### Changed

- **MoE NVFP4 models load materially faster**: the CUTLASS NVFP4 SF cache is
  slab-allocated in a single `malloc` instead of 18.6k (**-785 ms** on a 30B MoE),
  and the per-expert SfAtom conversion is batched (18.6k to 337 convert launches).
- **Zero-warning build and single-arch CI**: every remaining compiler warning
  silenced, and CI compiles `sm_120a` only, halving device-compile time. The
  shipped fatbin keeps the `compute_120f` PTX fallback for 5080/5070.
- **Internal clang-tidy cleanup**: ~51 host-side findings, mostly
  int-multiplication widening before 64-bit use in size math. No behaviour change.
- CI: `setup-python` v5 to v6 (Node 24).

### Fixed

- **Dense models no longer OOM-crash at startup under auto `max_batch_size`.** The
  auto sizing uses a 4096-token reference context but the KV pool is provisioned at
  `max_batch_size × max_seq_len`, so dense Q8 on a 32 GB card asked for 57.6 GB and
  aborted. The pool is now clamped to the VRAM that physically remains; it is paged
  with admission control, so a smaller pool only bounds concurrency under load.
- **`docker run imp:latest --help` prints imp-server's flags.** A leading flag was
  taken as the command name and fell through to `exec --help`, printing the bash
  builtin's help. The entrypoint now follows the standard official-image pattern.

## [0.11.3] - 2026-06-17

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Stage-3 server test gate** (`make test-server`) boots a real `imp-server` and
  gates on the OpenAI and Anthropic wire batteries, plus a gcov coverage harness
  (`make coverage`).
- **Developer tooling and build hygiene**: `CMakePresets.json`, `AGENTS.md`, an
  in-repo `CLAUDE.md`, `.clang-tidy` + `make tidy`, a CI `lint` job, single-sourced
  dependency pins (`cmake/imp-deps.cmake`), `BENCHMARKING.md`, and
  `scripts/bench_gate.sh`.
- **Anthropic `/v1/messages` honours the `thinking` field**; it was dropped in the
  Anthropic to OpenAI conversion, so the request could not influence thinking at
  all. `budget_tokens` maps to imp's fractional `think_budget`.

### Changed

- **CUTLASS v4.5.1 to v4.5.2**, verified by a full build and 187/187 quant tests
  including the grouped-GEMM fp64 oracles: NVFP4 GEMM bit-exact under 4.5.2.
- **Internal hygiene**: a structural audit, 84 mechanical clang-tidy fixes, and a
  canonical sm_120a kernel-spec doc with standalone reference kernels.

### Fixed

- **Q4_0 GGUF decode was silently wrong.** The Q4_0 dp4a GEMV read packed nibbles
  INTERLEAVED while ggml Q4_0 is SPLIT, and trusted a mis-scaled zero-point, so
  every Q4_0 dense and MoE decode produced garbage. It was never caught because no
  Q4_0 model is in the test suite; a new fp64 oracle surfaced it.
- **Disabling thinking now actually suppresses reasoning**, from two root causes.
  Tokenizer: Qwen3 ships `<think>`/`</think>` as added tokens with
  `special=false, normalized=false`, and imp only atomic-matched `special` tokens,
  so they were BPE-split and the template's closed no-think block was just text the
  model re-opened. imp now follows HF semantics for any `normalized=false` added
  token. Server: the heuristic that re-enables thinking on a `<think>` in the
  prompt tail fired on the *closed* block too, and now requires an unclosed prefix.
- **Over-long prompts are rejected with a 400 instead of crashing the server.** The
  gate used the model's *declared* max context while the engine VRAM-auto-sizes the
  actual allocated context, so a prompt between the two overran the per-sequence KV
  buffers. New `imp_context_max_seq_len()` is the gate.
- **Embeddings reject inputs longer than the single-pass hidden buffer** (was a
  server abort): `/v1/embeddings` mean-pools every token's hidden state, which only
  fits when the whole input is prefilled in one pass.
- **`scripts/bench_gate.sh` was silently broken**: a stray `2>&1` left the parsed
  stderr empty, so `set -e` exited before the gate could report, and the gate had
  in fact never run.
- **`[runtime] max_batch_size` from imp.conf is honored for engine sizing.** The
  server built `ImpConfig.max_batch_size` from the CLI flag only, so the config
  value reached the engine as the decode-batch cap and never as scheduler/KV
  sizing. The default changed 4 to 0 to match the documented "0 = auto".

## [0.11.2] - 2026-06-14

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- `tests/test_server_robustness.py`: a server-level battery asserting that
  malformed JSON, invalid UTF-8, non-object, wrong-type and missing-field input on
  every endpoint returns 4xx with an error envelope, never 5xx.

### Fixed

- **Bad request input returns 400 with a JSON error envelope, never a bare 500.**
  Invalid UTF-8 in a body made `json::parse` throw, the error envelope echoed the
  offending bytes, and `err.dump()` then threw because dump rejects ill-formed
  UTF-8, which escaped the parse-error catch and surfaced as an opaque 500 with no
  body. Added a global exception handler plus a `dump_safe()` used on every
  response, SSE, error and request-log body.

## [0.11.1] - 2026-06-14

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- `tests/test_server_0token_battery.py` and
  `tests/test_server_embed_chat_interleave.sh`: server-level regression coverage
  for the wedge below, gating on the empty-completion rate.

### Fixed

- **Embeddings no longer cancels in-flight generations.** The `/v1/embeddings`
  handler took exclusive C-API access via `BatchingEngine::stop()`, which cancels
  every in-flight request, so under interleaved embed and chat load any running
  generation came back empty; `stop()` also left the cancelled sequences' KV blocks
  allocated. Replaced by a graceful `pause()`/`resume()` handshake that lets the
  worker finish in-flight requests before parking. (#710)

## [0.11.0] - 2026-06-13

47 commits since v0.10.0. The entire measured cross-engine perplexity gap turned
out to be tokenization, not numerics; four families are now byte-identical to
llama.cpp/HF. Plus NVFP4 long-context prefill at-or-ahead of vLLM, FP8-KV honoring
the model hint, opt-in n-gram speculation, and full gpt-oss-20b GGUF MoE support.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **N-gram prompt-lookup speculative decoding** (opt-in): draft tokens are matched
  from the prompt/context suffix and verified in a burst-hybrid loop, output stays
  token-identical to plain greedy. CLI ~+6 % on long generations; opt-in because
  draft-poor workloads regress. (#668-#670)
- **gpt-oss-20b GGUF MoE**: full GGUF path with MXFP4 to NVFP4 expert conversion,
  expert biases, attention sinks, sliding-window attention and residual rescale.
  The GGUF checkpoint previously NaN'd in MoE prefill. (#690)
- **`IMP_PPL_DUMP=full`** dumps per-position NLL for cross-engine perplexity
  forensics. (#655)

### Changed

- **`kv_cache.dtype` defaults to `auto`, honoring the model author's
  `kv_cache_quant_algo=FP8` hint** for arch families that pass a long-context
  quality gate. Allowlisted today: Qwen3 dense and Qwen3 MoE, measured at
  **+1.07 % PPL on Qwen3-14B**, neutral on 30B-A3B, ~768 MiB KV VRAM saved. Other
  hint-declaring families stay FP16 until verified.

### Performance

- **Prefill chunk size default 512 to 2048**: MoE pp2048 **+127 %**
  (Qwen3-30B-A3B 15.7k to 35.7k tok/s), pp4096 +77 %. Also fixed a grouped
  device-args GEMM silent corruption at n≈900. (#672)
- **FP16-QK FA2 is the primary hd=128 prefill**, at or above cuBLAS at every pp
  (pp1024 +24 %, pp2048 +52 %), so the S-matrix buffer is skipped for hd=128:
  **-380 MiB** device memory. MoE pp4096 now 4 % ahead of vLLM. (#687)
- **FA2 full-rate accumulate default-on**: -18 % pp4096 kernel time, MoE e2e
  +9.7 %, PPL unchanged. (#673, #674)
- **Conditional-graph decode loop for NVFP4 think models**: **+45 %** think-decode
  by keeping the reasoning loop inside one captured graph. (#649)
- **Pipelined constrained decoding**: `json_schema` decode **102 to 235 tok/s**.
  (#650, #651)
- **FP8-KV deterministic-cuBLAS forcing scoped to non-FA2 configs**, removing a
  -35 % pp4096 MoE tax on `--kv-fp8`. (#682)
- **VRAM reclamation on NVFP4**: fallback-only workspaces skipped on SafeTensors
  (+827 MiB), duplicated per-expert micro-scales freed (-1728 MiB on 30B-A3B),
  CUTLASS scale-factor dedup (-1810 MiB on NVFP4-prequant). (#678, #679, #685,
  #686, #689)

### Fixed

- **Qwen2/Qwen3 tokenization was non-canonical on symbol/digit sequences.** The
  gpt2 pre-tokenizer fallback split every punctuation character individually and
  grouped digits in threes, so canonical BPE merges were impossible: on a 10 KB
  code corpus imp produced 3690 tokens against llama.cpp's 3084 (+20 %), inflating
  matched-band NLL by +70 %. With the faithful `qwen2_pre_tokenize`, token streams
  are id-identical to llama.cpp and the NLL gap is **+1.3 %** (Qwen3-8B-Q8_0 corpus
  PPL 40.5 to 10.98). (#657)
- **SPM tokenization: USER_DEFINED pieces are literal-matched, so gemma
  multi-space runs were never canonical.** gemma-3 stores indentation tokens as
  user-defined symbols with literal-space pieces, which imp's ▁-substituting BPE
  could never reproduce. gemma-3-12b: token ids identical to llama.cpp, matched-band
  NLL **+37.5 % to -0.4 %**, corpus PPL 15.53 to 10.57. (#657)
- **fp8-QK FMHA demoted to opt-in: gemma-3 long-context prefill was catastrophically
  degraded.** The raw unscaled Q/K to e4m3 conversion compounds per-layer score
  error on real activations: teacher-forced PPL gemma-3-12b **16.6 to 549** once
  chunked prefill crossed the S-matrix cap and the fp8 kernel started serving. The
  original long-context validation never exercised the kernel. Now `"never"` by
  default; gemma-3-12b at 8.3k tokens goes 549 to **11.1**. (#511)
- **Prefill dispatch chain exhaustion throws instead of silently emitting garbage**:
  `flash_attention_blackwell` declined hd=256 by falling back to a kernel whose
  launch also fails at hd=256, unchecked, leaving the output buffer as garbage
  (teacher-forced PPL ~1e10 when forced). (#654)
- **The speculative conditional-graph loop wrote KV one slot too high**:
  `setup()` double-incremented the first-forward position, so every fresh-captured
  verify loop duplicated the last burst KV entry. Byte-perfect across mb=8/4/0 and
  Q8 / NVFP4-dense / NVFP4-MoE after the fix. (#683, #692)
- **`attn_logit_softcap` was silently dropped on the cuBLAS FP32-S prefill path**,
  so Gemma-2-class hd=256 prefill skipped the cap. (#688)
- **`gemm_kv_batched` output stride** is derived from the actual K/V pointer
  distance, fixing a Q4_0 determinism mismatch plus a cross-block WAR hazard in the
  fused FP32 to FP16 softmax downcast. (#677, #691)
- **Constrained decoding SIGBUS** on SafeTensors `json_mode` with raw control
  characters in constrained strings. (#650)

## [0.10.0] - 2026-06-09

151 commits since v0.9.1: gpt-oss-20b support, LoRA hot-swap, the INT8-IMMA
prefill family that took GGUF prefill from "always behind" to ahead of llama.cpp
on the MoE/Q6_K heroes, a GeForce-Blackwell tensor-core-rate recalibration, and a
roofline audit that mapped the remaining decode/prefill ceilings.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **gpt-oss-20b**: MXFP4 experts converted to NVFP4 at load, attention sinks,
  Harmony channel split, YaRN/split-K/FP16-range fixes. CUTLASS grouped-GEMM
  prefill registration took pp512 from ~1.9k to **16-19k tok/s** (~10x); decode
  310-345 tok/s. (#547, #572, #574)
- **LoRA / PEFT adapter hot-swap**: runtime low-rank deltas, no weight patching.
  (#522, #571)
- **IQ4_NL / IQ4_XS i-quant GGUF support.** (#556, #561)
- **Gemma-4 vision** (gemma4v) plus Gemma-3 mmproj projector load. (#490, #489)
- **Teacher-forced perplexity tool** `imp-cli --perplexity`, chunk-aware since
  #553. (#481)
- **Anthropic `cache_control` prompt caching**: prefix-cache pinning and usage
  accounting; `prefix_cache` default on. (#522, #541)
- **`attention.fa2_f16acc`** opt-in: +3-4 % pp2048/pp4096 NVFP4 prefill for
  +0.37 % PPL. (#597)

### Performance

- **INT8-IMMA prefill GEMM family** (default on since #617): fused dequant on INT8
  tensor cores for Q8_0/Q4_K/Q6_K/Q5_1 including MoE grouped variants.
  Qwen3-30B-A3B and Qwen3-14B-Q6_K prefill now **ahead of llama.cpp**;
  gemma-4-26B MoE +111 % cumulative; Q8 dense 1.13x. (#612-#619)
- **GeForce tensor-core-rate calibration**: sm_120 silicon runs FP4 block-scale at
  ½ datasheet and FP16/FP8 f32-accumulate at ¼ rate, so the roofline peaks were
  corrected. Unlocked `gemm.cublas_fp16_acc` and CUTLASS small-N pingpong (kv_proj
  2.1x). (#606, #611)
- **FA2 prefill**: ldmatrix operand fetch, register-resident Q and an 8-warp fp16qk
  variant (-28 % late-chunk kernel); FP16-QK short-prefill path (+25-35 % pp512).
  (#609, #525, #493)
- **dp4a GEMV**: 16-B-aligned `block_q8_1` removes the activation-load ceiling;
  LDG.128 Q4_K/Q5_K weight loads. (#619, #607)
- **NVFP4 decode**: NVFP4 lm_head default-on for GDN/hybrid models (+11.4 % on
  Qwen3.6-35B); opt-in NVFP4 for recipe-excluded hybrid projections. (#483, #486)
- **Warp-per-row FP16 RMSNorm for batch prefill.** (#620)

### Fixed

- **SafeTensors Llama-family RoPE**: NeoX layout for LLAMA/MISTRAL/MIXTRAL/LLAMA4
  (GGUF pre-permutes Q/K, HF does not), which fixed Phi-4 prompt-blind output.
  (#503)
- **Gemma-3 garbage output**: `apply_arch_defaults` double-counted the
  `norm_weight_offset`, since llama.cpp already bakes the `+1` into
  `*norm.weight`.
- **Nemotron-H NoPE attention** (#518); **MXFP4 GGML type-39 nibble order is
  split, not linear** (#567); **sliding-window prefill** routed through the cuBLAS
  masked softmax as the correctness reference for hd=256 with a window (#566,
  #569).
- **Pinned-staging reuse race** corrupted chunked continuations, the root cause of
  the "fa2_fp16qk Llama bug"; **in-place float to half S/P-tile compaction race** in
  the WMMA prefill kernels. (#548, #568, #528, #539)
- **Recurrent-state slot leak/concurrency for SSM/GDN** (#500, #501);
  **model-reload SIGSEGV and VRAM retention** with strict OpenAI model semantics
  (#507).
- **Determinism**: `[runtime] deterministic` works via the C API with bit-stable
  perplexity, proven on a GDN hybrid; prefix-cache stale-table hit fixed via
  content-compare. (#542, #538)
- **Constrained decoding**: per-token FSM simulation for schema JSON, `$ref`/
  `$defs` including recursive schemas, regex enforcement, whole-token validation;
  **thinking** default now requires template evidence, not just a vocab `<think>`
  token. (#497-#499, #517, #562, #513, #563)
- **Gemma-3 chunked prefill enabled** (byte-identical greedy vs single-shot across
  SWA boundaries).

### Changed

- **`ModelProfile`**: one source of truth for architecture classification, with all
  hot-path `cfg.arch == X` checks routed through it. (#622, #623, #625)
- **VRAM cache rebuild**: RAII ownership of all 8 caches, so a double-free is now a
  compile error; one authoritative storage tier. (#621)
- **Roofline audit** (`docs/archive/ROOFLINE_2026_06_07.md` plus the
  `tools/roofline/` ncu+nsys pipeline): shipped the `attn_fa2` f16-acc lever and
  documented the structural ceilings of MoE-decode `gemv_nvfp4`, MoE-prefill
  `gemm_grouped_nvfp4` and hd=256 prefill coverage. (#597, #600, #601, #603)
- **CUDA 13.3 native images**; dependency pins CUTLASS v4.5.1, GTest v1.17.0,
  nlohmann/json v3.12.0, httplib v0.46.1. (#520)
- **Server-level degeneration suite** `tools/analysis/degen_suite.py`. (#508)

## [0.9.1] - 2026-05-27

### Fixed

- **FP8 prefill degeneration on sm_120**: cuBLAS 13.4 `cublasLtMatmul` returns
  `CUBLAS_STATUS_NOT_SUPPORTED` for FP8 E4M3 GEMMs at non-aligned M on consumer
  Blackwell, and the `cublasGemmEx` fallback silently produced garbage (no
  per-tensor scales), corrupting the KV cache and degenerating decode on **all
  GGUF models**. FP8 prefill is auto-disabled on sm_120; cuBLAS algo benchmarking
  now validates return status during warmup. (#446)
- **Server hallucination at turn boundaries**: thinking models at high temperature
  could hallucinate `Human`/`<think>` turn markers, leaking internal reasoning.
  Fixed with stop-sequence detection. (#442)
- **CUDA graph crash on Nemotron-H**: Mamba2 SSM layers auto-detected and excluded
  from graph capture. (#443)
- **Gemma-4 dense (31B) weight mapping**: `mlp.{gate,up,down}_proj` was
  unconditionally routed to shared expert slots, breaking dense Gemma-4 models.
  (#444)
- FP16 cache VRAM overcommit on dense Q4_K_M (#435); test segfaults on the weight
  registry (#437); CUDA teardown errors in the `Model` destructor (#439); a Q5_K
  forward-pass NaN from cross-test cuBLAS state contamination (#445).

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Phi-4-reasoning-plus NVFP4**: fused `qkv_proj`/`gate_up_proj` support. (#429)
- **Nemotron-Labs-3-Elastic-30B-A3B NVFP4**, a newer QAD quant, ~70 tok/s decode.
- **Gemma-4 NVFP4 decode cache for Q*_K source weights**, dropping the "per-layer
  head_dim not yet supported" carve-out: Gemma-4-26B-A4B-it-Q4_K_M pp512 1713 to
  **2394 tok/s** (+40 %), tg256 176 to 197 (+12 %).
- **Chunked prefill for INT4 KV** via a new `paged_kv_gather_int4_to_fp16` kernel
  mirroring the FP16/FP8/NVFP4 gather variants.

### Performance

- **dp4a dense prefill for Q4_K/Q5_K**: computes directly from quantized blocks
  (0.55 B/elem) instead of the FP16 weight cache (2.0 B/elem) at small M. (#436)
- **Q4_K_M GGUF support**: dequant fallback, FP8 D2H fix and fused MoE dp4a.
  Qwen3-30B Q4_K_M pp512=3616, tg256=271. (#431, #432, #414)
- **CUTLASS NVFP4 dispatch fix**: zero-copy MoE expert registration eliminated a
  15 GiB D2H copy on Qwen3.6-35B. (#428)
- **Gemma-4 FP8 prefill carve-out removed**: re-measured on Q4_K_M as neutral with
  a long-context advantage (pp2048 **+7.3 %**), and FP8 also halves the activation
  cache.

### Changed

- CUTLASS v4.5.0 to v4.5.1 (#447); cpp-httplib v0.45.0 to v0.46.0 (#448).

## [0.9.0] - 2026-05-10

Sixty-plus PRs since v0.8.0. NVFP4 prefill goes from 1.2k to 13k tok/s on
Qwen3-Coder-30B-A3B-NVFP4, the NVFP4 KV cache lands (16k to 40k tokens at the
same VRAM), and chunked-prefill correctness closes the long-context cliff. The
build target moves to `sm_120a`.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **NVFP4 KV cache** (opt-in `--kv-nvfp4`): 4 bits per element plus a per-block
  scale takes 16k to **40k tokens at the same VRAM**, 3.9x compression against
  FP16. A vectorized PTX `cvt.rn.f16x2.e2m1x2` decode path closed the dequant gap
  (+25.6 %, parity with the FP16 baseline). (#108, #125)
- **NemotronH hybrid Mamba2 + MoE + Attention NVFP4** loads end to end, and a
  KV-cache-sizing fix clears the multi-chunk hang on long context: tg128 **42 to
  319 tok/s** after dynamic NVFP4 MoE reserve sizing. (#104, #109)
- **BitDecoding TC paged decode (phases 0-3)**: WMMA Q.K dot dispatch,
  block-softmax, FP16 residual buffer, multi-seq, splitk and graph-safe. Reaches
  parity with the FP16 baseline (193 vs 193 tok/s on Qwen3-4B Q8 NVFP4-KV, from
  50). Opt-in, because NVFP4-MoE and dual-head_dim regressions do not justify a
  flip yet. (#142-#149)
- **Multimodal Qwen3.6-VL NVFP4 loader**: all HF Qwen3.6-NVFP4 repos ship a VL/Omni
  base, and the loader strips the multimodal prefix on text-only weights. (#152)
- **Native SentencePiece (`.model`) parser**, dropping the Python fallback for
  Mistral-family tokenizers. (#128)
- **Zero-config SafeTensors auto-detect**, so no `--arch` is needed for supported
  repos. (#116)
- **Server**: tools and JSON-schema coordination (preamble pass-through for
  reasoning models, schema preamble close), plus opt-in `--log-requests` JSONL.
  (#103, #112, #119, #155)
- **CUDA 13.2 modernization**: `cudaMemcpyWithAttributesAsync` replaces the
  stream-attribute dance for L2 streaming hints, plus the `add.f32x2` intrinsic.
  (#131)
- **GHCR release pipeline** publishing the Docker image on tagged release (#101),
  CI ccache with path-aware keys (#122, #127), and auto-merge on owner PRs (#123).
- New unit tests (`test_kv_gather`, `test_attention_chunked`,
  `test_chunked_prefill`), `tests/perf_baseline_chunked.json` and
  `make verify-chunked`.

### Changed

- **Build target is `sm_120a`** (was `sm_120f`), unlocking the full RTX 5090
  feature set. The historical `ptxas` C7600 workaround is obsolete on CUDA
  13.2.1+. (#105)
- **`prefill_chunk_size` default sentinel `-1`** = per-arch default. Single-chunk
  is the default for SWA / Gemma-4 long-context recall; multi-chunk is gated on
  attention-shape uniformity for hybrids. (#130, #114, #117)
- **Auto `max_seq_len` for hybrid models** corrected, soft-cap default lifted to
  16K. (#157)
- **Public-release readiness pass**: documentation rewrite, the hygiene gate
  `scripts/check-release.sh`, and removal of dev-internal scratch files.

### Performance

- **NVFP4 MoE prefill fast-path**: Qwen3-Coder-30B-A3B-NVFP4 pp512 **1241 to 13046
  tok/s** (10.5x). Direct-from-NVFP4 grouped GEMM with cached problem shapes;
  previously it fell through to dequant plus cuBLAS per chunk. Qwen3.6-NVFP4,
  Gemma-4-NVFP4 and Qwen3-30B-A3B-Modelopt prefill all double or better. (#160)
- **The 1024 to 4096 prefill cliff is closed**: the n≤1024 cap is removed and the
  S-matrix buffer grew 256 to 1024 MiB. Qwen3-4B Q8_0 pp4096 +28 %, Qwen3-8B +18 %.
  (#110)
- **GDN α+β fused GEMV decode** and 4-way input fusion (`ssm_in` + `gdn_gate` + α +
  β) speed up Qwen3.5/3.6 GDN decode end to end. (#153, #154)
- **NVFP4 MoE GrpGemm cache**: +4-7 % on Qwen3-Coder-30B-A3B-NVFP4 prefill. The
  gate+up fusion alongside it is opt-in and does not yet beat baseline. (#161)
- **Default mem-pool retain and `cudaGraphExecUpdate` re-capture** make chunked
  prefill on the NVFP4 KV cache graph-safe. (#149)

### Fixed

- **Chunked prefill correctness**: chunks ≥2 now read past chunks' K/V from the
  paged cache via new `paged_kv_gather_*` kernels and a rectangular
  `attention_cublas_prefill(q_offset)`. Previously `prefill_chunk_size > 0`
  produced silently wrong logits for full-attention models and full degeneration
  for SWA models like Gemma-4. (#130)
- **Chunked prefill on hybrid GDN+MoE / Mamba2+MoE archs**: prompts where
  `total_input > effective_chunk` were rejected outright. The Mamba2 conv1d kernel
  now reads trailing context from `conv_state` at the chunk boundary, and the
  carve-out is gated by attention-shape uniformity. (#156)
- **Chunked prefill for Gemma-4** (SWA plus dual head_dim 256/512): the cuBLAS
  softmax kernels take a `sliding_window` parameter, so SWA layers route through
  cuBLAS instead of the naive FP32 workaround. Validated at 1508 tok/s with decode
  bit-exact to single-chunk.
- **Chunked prefill for INT4 KV** via `paged_kv_gather_int4_to_fp16`. INT4's
  pre-existing long-context quality regression is independent of chunked prefill.
- **`llm-compressor` zero / non-finite `tensor_scale` and `input_scale`**: a
  defensive guard prevents NVFP4 zero-norm collapse on those exports. (#113)
- **Graph-safe `gemm_nvfp4` dequant fallback** via
  `set_nvfp4_dequant_workspace()` and a capture guard. (#121)
- **`d_pf_block_tables_` undersize**, sized from `max_blocks` rather than
  `blocks_per_seq` (#134); **MoE NVFP4 `expert_gemm` uses the cached buffer** on
  the non-gated arch path (#115); **NVFP4 chunked prefill `attn_scores_` capacity**
  sized correctly (#149).
- **Gemma-4 FP8-prefill carve-out reason corrected**: perf, not correctness. The
  cuBLASLt FP8 algo is slower at Gemma-4 shapes; output is bit-identical. (#137)
- **SafeTensors + NVFP4 audit F1-F8**: model header guard, missing-tensor
  messaging, NVFP4 `tensor_scale` finite-check, `input_scale` visibility,
  multimodal prefix, `arch_norm_offset`, RMSNorm `1+W`, and the
  `A_log → -exp(A_log)` SafeTensors path. (#126)

### Known issues (carry-over)

- NVFP4 MoE prefill ceiling at ~16k tok/s warm against vLLM single-seq 18.5k, a
  1.42x gap (#161). Spec-decode / MTP still off on NVFP4 decode-cache models.
  CUTLASS NVFP4 sm_120 non-determinism under graph replay (user-facing output is
  fine; only the determinism test trips). Prefill throughput varies up to 2.6x
  between container restarts due to cuBLAS autotuning, so compare decode-only for
  reliable A/B.

## [0.8.0] - 2026-05-03

Forty-plus PRs since v0.7.0. NVFP4-prequant SafeTensors hits production:
Mistral-3.2, Gemma-4, Qwen3.6 and Qwen3-Coder are all coherent on single-turn,
sampling, multi-turn and short long-context. CUDA Graphs lit up for prequant
SafeTensors.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **Native function calling for Gemma-4 and Qwen3.6.** The root cause was a
  tokenizer bug, not missing parsers: multi-character markers like `<|tool_call>`
  were BPE'd as raw UTF-8 bytes, so the model never saw the trained marker and
  answered with markdown JSON code blocks. The encoders now run a longest-match
  pre-split against CONTROL-flagged added tokens before BPE, and
  `parse_tool_calls_gemma()` covers Gemma's non-JSON syntax. (#97)
- **NVFP4 SafeTensors loader from llm-compressor** (phases 1 and 2), plus
  Qwen3.6-NVFP4 plumbing. (#63, #64, #65, #71)
- **Anthropic `/v1/messages` endpoint**, non-streaming then streaming. (#35, #36)
- **`imp.conf` is the configuration interface**: ~50 `IMP_*` env vars retired for
  sectioned TOML keys, with `--set section.key=value` for per-run overrides.
  Loading precedence: `--config`, `$IMP_CONFIG`, `./imp.conf`,
  `~/.config/imp/imp.conf`, embedded defaults. (#72)
- **KV-cache safety default flip**: the default KV dtype is FP16 and FP8 is opt-in,
  which fixes Mistral, DeepSeek and Qwen3.5-GDN out of the box on first decode.
  (#51)
- **CUDA Graph coverage expansion**: speculative-verify graphs, the SigLIP vision
  graph, default mem-pool retain and `cudaGraphExecUpdate` re-capture. (#53)
- **SM120 FMHA optimisation pass**: float4 tile loads plus hardware FP4 conversion,
  **+11-13 % prefill** on Qwen3-4B Q8_0 at pp=8192. (#55, #56)
- **Faster cold start, 24 s to 18 s on Qwen3.6-NVFP4**: skip MTP/vision-only shards
  when neither is wired up, `MAP_POPULATE` + `MADV_WILLNEED` on weight mmaps, a
  larger pinned staging ring, and concurrent SafeTensors shard parse. (#97)
- **JSON config plumbing** (`generation_config.json` sampling defaults,
  `special_tokens_map.json`, Mistral V3 tokenizer-config flags) and a type-system
  refactor unifying `QType` and `Tensor` sidecars. (#74, #77, #72)
- **Split `imp-tests` into 8 per-module binaries** to speed up filtered runs
  (#57), plus `tools/analysis/` PTX survey scripts (#67).

### Fixed

- **FP8 KV warmup-calibration bug**: `Engine::warmup()` ran a forward pass with
  synthetic BOS tokens, the online calibration treated it as the first prefill and
  locked `kv_scales_` to a too-small absmax, and never recalibrated. Real
  generation then overflowed FP8 dynamic range and degenerated within ~30 tokens.
  Warmup now drops the calibration flags and the write path promotes the scale
  monotonically. (#89)
- **NVFP4 prequant CUTLASS prefill cache**: Phase 0 set `qtype = NVFP4` on the main
  weight tensors but the cache build only iterated the legacy map, so prequant
  prefill fell through to dequant plus cuBLAS, allocating ~40 MiB of FP16 scratch
  per layer per prefill. Post-fix decode: Mistral-3.2-NVFP4 81 to 101,
  Qwen3.6-NVFP4 117-142 to 217, **Qwen3-Coder-30B-A3B-NVFP4 51 to 272 tok/s**, and
  `--no-cuda-graphs` is no longer needed. (#88)
- **NVFP4 prequant MoE decode fast-path**: Qwen3.6-NVFP4 went **8.34 to 117-142
  tok/s**, Gemma-4-NVFP4 ~42 to 157-180. Three bugs: the `can_decode_fast`
  whitelist excluded NVFP4-prequant models, the contiguous per-expert NVFP4 buffer
  was never built for SafeTensors per-expert layouts, and per-expert allocations
  were freed per layer. (#85)
- **Six Qwen3.5/3.6-NVFP4 SafeTensors loader bugs** blocking coherent decode: the
  RMSNorm `1+W` convention, HF-grouped vs GGUF-tiled GDN head layout,
  `partial_rotary_factor` and `rope_theta` from nested `rope_parameters`, the
  `A_log → -exp(A_log)` transform, and an `fp32_scan` buffer populated outside
  `debug_forward`. Per-layer correlation against GGUF Q4_K_M is now ≥0.997 across
  all 40 layers. (#81)
- **Qwen3.5 GDN Q8_0 α/β qtype mismatch**: `upload_weight` pre-dequanted Q8 to FP16
  without updating `qtype`, so the dispatcher mis-interpreted the bytes and the
  state collapsed. (#59)
- **MoE expert-offload auto-pick** tries 10 % overhead before falling back to 30 %:
  Qwen3-Coder-30B Q6_K **77 to 234 tok/s**. (#54)
- **Server fixes for Open WebUI on Qwen3.6-NVFP4**: a UTF-8 boundary walk in the
  reasoning stream (German umlauts came out as `f??r`), leaked stop tokens dropped
  before the `is_last` gate, and `repetition_penalty` default 1.0 to 1.05 to break
  multi-turn loop degeneration. (#97)
- **MXFP4 GDN-fallback dequant** replaced a buggy CPU path with a GPU kernel (#58);
  **MXFP4 FP16-fallback VRAM oversubscription** now gives a clear error instead of
  failing silently (#60); **Mistral-3.2-NVFP4 `use_default_system_prompt`** is
  honoured, skipping a 600-token default system prompt (#78).

### Known issues (carry-over)

- FP8 KV still breaks Llama-3.2 / Mistral-Small-3.1 / DeepSeek-R1-Distill out of
  the box; the default is FP16 and opt-in is per model after testing. Residual
  NVFP4 long-context model-behaviour issue on long English prose. Prefill
  throughput varies up to 2.6x between container restarts.

## [0.7.0] - 2026-04-23

Correctness and platform release: the long-context dispatch cliff is gone, Gemma-4
and the Qwen3.5/3.6 GDN family produce clean output on Blackwell, and CUDA 13.2.1
with stream priorities and mem-sync domains is live.

### Added
- LFM2 and LFM2-MoE run (`Lfm2ForCausalLM`, `Lfm2MoeForCausalLM`, SafeTensors): gated short-conv layers keep their window in the SSM state pool, batched decode included. LFM2-24B-A2B NVFP4 `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367.
- `imp-quantize` folds power-of-two activation pre-scales into LFM2 producer/consumer pairs, since NVFP4 activation blocks below 6 x 2^-9 flush: LFM2-8B-A1B NVFP4 PPL 38.92 -> 22.13 (BF16 20.22).

- **StreamingLLM smart KV cache**: attention sinks plus a sliding window, which
  keeps long-conversation coherence without unbounded VRAM growth. (#26)
- **Weight-storage refactor**: `TensorKind` + `StoragePlanner` + `gemm_dispatch`,
  collapsing a 21-parameter dispatch to 5. No functional change. (#27)
- **CUTLASS 3.x NVFP4 grouped-GEMM scaffold** with fused MoE quantize, default ON
  for all batch sizes after the gate+up shared-quantize optimisation (decode 51 vs
  legacy 37 on Qwen3-Coder-30B-A3B NVFP4). (#22)
- **CUDA 13.2.1 base images**, stream priorities, mem-sync domains and cluster
  spread. (#16, #17)
- **Qwen3.6 `ModelArch::QWEN36_MOE` scaffold** (GDN + MoE hybrid) and GDN reference
  infrastructure with multi-turn state preservation. (#23, #25)
- **`tools/analysis/layer_diff.py`**, an .npy-based per-layer tensor diff between
  imp and llama.cpp for drift analysis (#20), plus CUDA graph diagnostics
  (#11-#14).

### Fixed

- **FP8 FMHA long-context cliff at n>1024**: `fmha_sm120_fp8_kernel` placed
  `S_tile` too close to `KV_fp8`, so V row `Bkv/2+` overwrote the P values the PV
  MMA was about to read, giving NaN on every attention layer above n=1024. It was
  invisible to prior benchmarks because pp=512/1024 always stayed on cuBLAS and
  decode uses paged attention. All tested models are now coherent at n≥1025. (#33)
- **Qwen3.5/3.6 GDN fused-kernel launch_bounds**: `__launch_bounds__(HD, 2)`
  miscompiled at HD=128, and dropping to `(HD, 1)` fixes Qwen3.5-4B/9B Q8_0
  coherence and takes Qwen3.6 tg256 from **36 to 57 tok/s**. The partial-RoPE pair
  offset was wrong in the same place; both fixes are needed. (#30)
- **Qwen3.6 h_state FP32 preservation**: the engine auto-downgraded
  `ssm_state_dtype` to FP16 for all SSM models while the GDN scan writes FP32, so
  each layer's scan overflowed 1 MB into the next layer's state region and produced
  NaN at L38. (#28)
- **Gemma-4 Q4_K_M CUDA-graph decode**: the split-K pipeline kernel issued one 16 B
  `cp.async` per load, missing half the data for HEAD_DIM=512 on global layers.
  tg256 Q4_K_M **55 to 183 tok/s**.
- **Gemma-4 SWA long-context degeneration** above 1024 tokens on global layers
  (#21), **per-layer `rope_freqs` ignored on global layers**, which cut L13/L14
  drift from 11-15 % to under 2 % (#20), **host-resident MoE silent corruption**
  when experts are CPU-offloaded, and an **FP32 router plus half rope_dim on global
  layers** that caused expert mis-pick at L29.
- **Qwen3.5 GDN L2-window CUDA errors**: an access-policy window larger than
  `cudaDevAttrMaxAccessPolicyWindowSize` (128 MiB on the RTX 5090) silently
  poisoned the stream. Now clamped.
- **Gemma-4's ≥3120-token limit was VRAM, not architecture**: the default ceiling
  lifted to ~7881 tokens, and `--min-kv-tokens 14000` reaches 11242.

### Changed

- Gemma-4 CUDA graphs enabled by default for the decode fast-path. Benchmark docs
  refreshed with the quality caveat for Q4_K_M on complex code-gen prompts.
  cpp-httplib 0.40.0 to 0.42.0.

### Known issues

- Qwen3-Coder-30B-A3B NVFP4 still needs `--no-cuda-graphs` for coherence on the MoE
  routing path. Prefill throughput varies up to 2.6x between container restarts.
  The FP8 FMHA path is ~30 % slower than cuBLAS at the dispatch boundary on small
  dense models; output is correct. MXFP4 GGUFs use the imp-proprietary tensor-type
  31, which llama.cpp reads as the removed `Q4_0_4_4`, so cross-tool perplexity
  comparison needs a standard-format MXFP4 export.

## [0.6] - 2026-04

- NVIDIA Model Optimizer NVFP4 prequant SafeTensors loading (Qwen3-Coder-30B-A3B-FP4
  verified), imp-server SafeTensors support with `resolve_model_auto()` format
  detection, the HuggingFace chat-template array format, and Jinja2 macro support,
  which fixed the Qwen3.5 "ignores prompt" symptom.

## [0.5.1], [0.4.1], [0.4], [0.2]

Pre-0.6 tags retained for reference. See `git log` for details.
