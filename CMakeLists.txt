cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

# The fuzz/ targets are CPU parsers. IMP_FUZZERS_CPU_ONLY builds those alone and
# leaves the CUDA language out: a clang-only container has no nvcc, and
# `project(... CUDA)` fails there before a single target is read.
set(IMP_PROJECT_LANGUAGES C CXX CUDA)
if(IMP_FUZZERS_CPU_ONLY)
    set(IMP_PROJECT_LANGUAGES C CXX)
endif()
project(imp LANGUAGES ${IMP_PROJECT_LANGUAGES} VERSION 0.86.0)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(IMP_FUZZERS_CPU_ONLY)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/imp-fuzzers-cpu.cmake)
    return()
endif()

set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CMake (through 4.3.x) has no CUDA23 dialect flag; nvcc 13.3 accepts -std=c++23 directly.
# Drop this once CMake ships a native CUDA23 mapping.
if(NOT DEFINED CMAKE_CUDA23_STANDARD_COMPILE_OPTION)
  set(CMAKE_CUDA23_STANDARD_COMPILE_OPTION  "-std=c++23")
  set(CMAKE_CUDA23_EXTENSION_COMPILE_OPTION "-std=c++23")
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Custom cmake modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerFlags)
include(imp-deps)  # third-party dependency pins (single source; mirrored by Dockerfile)

# First-party warning flags as an INTERFACE target. Linked PRIVATE by every
# imp target (lib, tools, server, tests) so warnings apply to OUR host C++ TUs
# only — never nvcc, never FetchContent deps. (Was a global CMAKE_CXX_FLAGS.)
add_library(imp_warnings INTERFACE)
# -Wshadow: 0 g++ findings across first-party host TUs (DISPATCH_cleanup B8); nvcc TUs excluded.
target_compile_options(imp_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wshadow>)
# Build errors: a dropped [[nodiscard]] status (#2211; nvcc diag 2809), a missing return (nvcc diag 940).
target_compile_options(imp_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Werror=unused-result;-Werror=return-type>
    $<$<COMPILE_LANGUAGE:CUDA>:--diag-error=2809,940>)
# #2315: -Wunused-* is 0 across all first-party host TUs; errors keep it there.
target_compile_options(imp_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Werror=unused-parameter;-Werror=unused-variable;-Werror=unused-but-set-variable;-Werror=unused-but-set-parameter;-Werror=unused-function;-Werror=unused-local-typedefs;-Werror=unused-value;-Werror=unused-label>)

# --- CUDA Toolkit ---
find_package(CUDAToolkit 13.2 REQUIRED)
message(STATUS "CUDA ${CUDAToolkit_VERSION} detected")

# hf:// model fetch (src/model/hf_fetch.cpp): HTTPS via libcurl, sha256 via libcrypto.
find_package(CURL REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
# JPEG decode bit-identical to Pillow (src/vision/image_decode.cpp, #2381): libjpeg-turbo.
find_package(JPEG REQUIRED)

# Target sm_120a (RTX 5090/PRO 6000, GB202): FP8 f8f6f4 MMA, NVFP4 block MMA, TMA-WS GEMM.
# Opt-in PTX compute_120f (IMP_DISABLE_120F_FALLBACK=OFF) JIT-compiles for cc 12.1 (GB10); GB203 is cc 12.0
# and loads sm_120a. Off by default (C-012): the 26 -rdc kernels never reach that PTX.
# CMake<3.31 can't parse a/f suffix; gencode passed direct.
option(IMP_DISABLE_120F_FALLBACK "Skip the compute_120f PTX fallback (sm_120a-only fatbin)" ON)
# AUDIT_ARCH_2026 H-10: device LTO (per-TU rdc) measured neutral; hot kernels don't cross
# TU boundaries so there is nothing to inline. Off by default; kept as the switch that records it.
option(IMP_DEVICE_LTO "Device link-time optimization: LTO IR (code=lto_120a) per TU, SASS produced at the device link" OFF)
if(IMP_DEVICE_LTO)
    # nvcc refuses `-dlto` next to an explicit -gencode ("use code=lto_<arch>
    # instead"): the LTO request is the code= target, and the device link
    # asks for sm_120a SASS from the IR.
    set(IMP_SM120_FLAGS "--generate-code=arch=compute_120a,code=lto_120a")
    # LTO IR needs -rdc on every CUDA TU, including the tools that were whole
    # program before (imp-quantize's awq.cu: "Cannot use '-arch=lto_<arch>'
    # unless '-rdc=true'").
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
    # $<COMMA>: a bare comma ends the genex argument and nvcc then sees
    # "arch=compute_120a, missing code".
    add_link_options("$<DEVICE_LINK:--generate-code=arch=compute_120a$<COMMA>code=sm_120a>")
    message(STATUS "CUDA device LTO: on (lto_120a at compile, sm_120a SASS at the device link)")
else()
    set(IMP_SM120_FLAGS "--generate-code=arch=compute_120a,code=sm_120a")
endif()
if(NOT IMP_DISABLE_120F_FALLBACK)
    set(IMP_SM120_FLAGS "${IMP_SM120_FLAGS} --generate-code=arch=compute_120f,code=compute_120f")
    message(STATUS "CUDA architectures: sm_120a (SASS, cc 12.0: RTX 5090 / 5080 / 5070 Ti / RTX PRO 6000) + compute_120f (PTX, cc 12.1: GB10 / DGX Spark)")
else()
    message(STATUS "CUDA architectures: sm_120a (cc 12.0: RTX 5090 / 5080 / 5070 Ti / RTX PRO 6000; no compute_120f PTX)")
endif()
set(CMAKE_CUDA_ARCHITECTURES OFF)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${IMP_SM120_FLAGS}")

# --- Options ---
option(IMP_BUILD_TESTS "Build tests" ON)
option(IMP_BUILD_TOOLS "Build CLI and benchmark tools" ON)
option(IMP_BUILD_BENCH "Build benchmarks" ON)
option(IMP_BUILD_SERVER "Build imp-server (OpenAI-compatible HTTP server)" ON)
# Wraps cudaMalloc/cudaMallocAsync so acceptance criterion 3 covers every device allocation,
# not only ones routed through Backend (docs/internals/MEMORY.md A6, AUDIT B26).
# Off by default: --wrap belongs on a measurement build, not a shipping one.
option(IMP_ALLOC_INTERPOSE "Wrap cudaMalloc/cudaMallocAsync to attribute steady-state allocations" OFF)
set(IMP_WRAP_LINK_FLAGS "")
if(IMP_ALLOC_INTERPOSE)
    set(IMP_WRAP_LINK_FLAGS
        "-Wl,--wrap=cudaMalloc,--wrap=cudaFree,--wrap=cudaMallocAsync,--wrap=cudaFreeAsync,--wrap=cudaMallocHost,--wrap=cudaHostAlloc")
    message(STATUS "Allocation interposition ENABLED (measurement build)")
    # Canary for uninitialized reads (#2168): fill every new device allocation with this byte.
    set(IMP_ALLOC_POISON_BYTE "-1" CACHE STRING "Fill byte for new device allocations, -1 = off")
    set_source_files_properties(src/memory/alloc_interpose.cpp PROPERTIES
        COMPILE_DEFINITIONS "IMP_ALLOC_POISON_BYTE=${IMP_ALLOC_POISON_BYTE}")
endif()
option(IMP_SANITIZERS "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
# libFuzzer binaries per fuzz/ target (#1620); needs clang, g++ has no -fsanitize=fuzzer.
# CI runs the same targets via tests/test_fuzz_corpus.cpp (g++) for PR gating; this is for
# long runs. See fuzz/README.md.
option(IMP_FUZZERS "Build libFuzzer binaries from fuzz/ (clang only)" OFF)

if(IMP_SANITIZERS)
    set(SANITIZER_FLAGS "-fsanitize=address,undefined -fno-omit-frame-pointer -g")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SANITIZER_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${SANITIZER_FLAGS}")
    # Note: CUDA code is NOT sanitized (nvcc doesn't support ASAN).
    # ASAN catches host-side memory errors in the C++ runtime/API layer.
    message(STATUS "Sanitizers enabled: ASAN + UBSAN (host code only)")
endif()

# --- Third-party dependencies ---
include(FetchContent)

if(IMP_BUILD_TESTS)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG ${IMP_DEP_GOOGLETEST_SHA}  # commit pin, cmake/imp-deps.cmake
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()


# PCRE2, 8-bit with Unicode properties, no JIT: tokenizer.json pre-tokenizer regexes
# (src/model/tokenizer_regex.cpp).
FetchContent_Declare(pcre2
    GIT_REPOSITORY https://github.com/PCRE2Project/pcre2.git
    GIT_TAG ${IMP_DEP_PCRE2_SHA}  # commit pin, cmake/imp-deps.cmake
    GIT_SUBMODULES ""
    EXCLUDE_FROM_ALL
)
set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2_16 OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2_32 OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_JIT OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PCRE2_STATIC_PIC ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(pcre2)

# --- Core library sources ---
set(IMP_CORE_SOURCES
    src/core/process_diag.cpp
    src/core/device_info.cpp
    src/core/pdl.cpp
    src/core/tensor.cpp
    src/core/qtype.cpp
    src/core/logging.cpp
    src/core/cuda_static_reset.cpp
    src/core/log_once.cpp
    src/core/fallback_site.cpp
    src/core/dispatch_policy.cpp
)

set(IMP_MEMORY_SOURCES
    src/memory/backend.cpp
    src/memory/vmm_backend.cpp
    $<$<BOOL:${IMP_ALLOC_INTERPOSE}>:src/memory/alloc_interpose.cpp>
    src/memory/arena.cpp
    src/memory/engine_arena.cpp
    src/memory/graph_slots.cpp
    src/memory/host_task_pool.cpp
    src/memory/host_expert_tier.cpp
    src/memory/host_pinned.cpp
    src/memory/library_reserve_cache.cpp
    src/memory/block_pool.cpp
    src/memory/plan.cpp
    src/memory/vram_allocator.cpp
    src/memory/touch_audit.cu
    src/memory/grow_rows.cpp
    src/memory/mem_account.cpp
    src/memory/kv_cache.cu
    src/memory/kv_row_move.cu
    src/memory/kv_pool_growth.cpp
    src/memory/kv_cache_minmax.cpp
    src/memory/kv_cache_scales.cpp
    src/memory/kv_cache_manager.cpp
    src/memory/kv_cache_manager_spill.cpp
    src/memory/kv_cache_manager_persist.cpp
    src/memory/kv_binding_index.cpp
    src/memory/kv_pin_set.cpp
    src/memory/kv_swa_tables.cpp
    src/memory/kv_window_growth.cpp
    src/memory/prefix_persist_file.cpp
    src/memory/kv_host_spill.cpp
    src/memory/recurrent_snapshot_store.cpp
    src/memory/weight_snapshot.cpp
    src/memory/weight_cache_file.cpp
    src/memory/device_alloc_all.cpp
    src/memory/device_owned.cpp
    src/memory/weight_owned.cpp
    src/memory/buffer.cpp
    src/memory/vram_query.cpp
    src/memory/ssm_state.cpp
    src/memory/layer_offload.cpp
)

set(IMP_MODEL_SOURCES
    src/model/arch_registry.cpp
    src/model/model.cpp
    src/model/model_profile.cpp
    src/model/ngram_table.cpp
    src/model/qwen4_declared.cpp
    src/model/gguf_loader.cpp
    src/model/gguf_config.cpp
    src/model/gguf_tokenizer.cpp
    src/model/gguf_parse.cpp
    src/model/gguf_tensor_assign.cpp
    src/model/safetensors_loader.cpp
    src/model/safetensors_post_load.cpp
    src/model/mtp_head.cpp
    src/model/mtp_head_sibling.cpp
    src/model/safetensors_writer.cpp
    src/model/safetensors_raw.cpp
    src/model/llm_compressor_loader.cpp
    src/model/sentencepiece_loader.cpp
    src/model/json_util.cpp
    src/model/hf_config_loader.cpp
    src/model/hf_config_generic.cpp
    src/model/multimodal_wrapper.cpp
    src/model/hf_gptq_config.cpp
    src/model/awq_load.cpp
    src/model/mrope_positions.cpp
    src/model/image_placeholders.cpp
    src/model/media_block_plan.cpp
    src/model/vision_spans.cpp
    src/model/hf_hub.cpp
    src/model/hf_fetch.cpp
    src/model/hf_fetch_repo.cpp
    src/model/weight_map.cpp
    src/model/weight_map_layer.cpp
    src/model/lfm2_names.cpp
    src/model/inkling_weights.cpp
    src/model/weight_map_arch.cpp
    src/model/bailing_hybrid_tensors.cpp
    src/model/kimi_linear_tensors.cpp
    src/model/muse_glimmer_tensors.cpp
    src/model/gdn_fused_split.cpp
    src/model/mxfp8_widen.cpp
    src/model/fp8_block_widen.cpp
    src/model/host_expert_fit.cpp
    src/model/expert_pack.cpp
    src/model/host_expert_pin.cpp
    src/model/weight_upload.cpp
    src/model/weight_upload_experts.cpp
    src/model/weight_upload_layers.cpp
    src/model/weight_upload_mtp.cpp
    src/model/host_embedding.cpp
    src/model/tokenizer.cpp
    src/model/tokenizer_special.cpp
    src/model/tokenizer_json.cpp
    src/model/special_match.cpp
    src/model/fim.cpp
    src/model/tokenizer_nfc.cpp
    src/model/tokenizer_regex.cpp
    src/model/tokenizer_tiktoken.cpp
    src/model/unicode_class.cpp
    src/model/unicode_nfc_data.cpp
    src/model/tensor_kind_name.cpp
    src/model/tensor_kind_table.cpp
    src/model/tensor_kind_matcher.cpp
    src/model/chat_template.cpp
    src/model/chat_template_continue.cpp
    src/model/chat_template_tokenize.cpp
    src/model/chat_data_marks.cpp
    src/model/transcript_ids.cpp
    src/model/chat_template_families.cpp
    src/model/jinja.cpp
    src/model/jinja_builtins.cpp
    src/model/jinja_from_json.cpp
    src/model/jinja_json.cpp
    src/model/jinja_methods.cpp
    src/model/jinja_lex.cpp
    src/model/jinja_parse.cpp
    src/model/jinja_value.cpp
)
# Per-arch config.json hooks (#2537): a new arch adds a file here and a row in arch_registry.cpp.
file(GLOB IMP_HF_CONFIG_HOOK_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/model/hf_config/*.cpp)
list(SORT IMP_HF_CONFIG_HOOK_SOURCES)
list(APPEND IMP_MODEL_SOURCES ${IMP_HF_CONFIG_HOOK_SOURCES})

set(IMP_QUANT_SOURCES
    src/quant/dequant_gpu.cu
    src/quant/quant_gemm.cu
    src/quant/awq_transform.cpp
    src/quant/awq_norm_fold.cpp
    src/quant/calibration_stats.cpp
    src/quant/calibration_hessian.cpp
    src/quant/fp8_quant.cu
    src/quant/nvfp4_quant.cu
    src/quant/nvfp4_gemm.cu
    src/quant/nvfp4_gemv_dense.cu
    src/quant/nvfp4_gemv_batched.cu
    src/quant/nvfp4_gemm_smallm.cu
    src/quant/fp8_gemm_smallm.cu
    src/quant/nvfp4_gemm_smallm_v2.cu
    src/quant/nvfp4_gemm_smallm_ws.cu
    src/quant/nvfp4_gemm_tile.cu
    src/quant/mxfp4_sfatom.cu
    src/quant/mxfp8_sfatom.cu
    src/quant/nvfp4_gemv_fused.cu
    src/quant/nvfp4_gemv_gdn_input.cu
    src/quant/fp8_gemv_fold.cu
    src/quant/nvfp4_gemv_moe.cu
    src/quant/mxfp4_gemm.cu
    # src/quant/turboquant.cu removed (TurboQuant retired Phase 5, 2026-05-17)
    src/quant/dequant_gptq.cu
    src/quant/dequant_awq.cu
    src/quant/dequant_awq_host.cpp
    src/quant/dequant_gptq_host.cpp
)

set(IMP_COMPUTE_SOURCES
    src/compute/dispatch_paths.cpp
    src/compute/cublas_handle.cpp
    src/compute/gemm.cpp
    src/compute/gemm_capture_fp16_sm120.cu
    src/compute/gemm_f16_narrow_smallm.cu
    src/compute/gemm_f16_narrow_prefill.cu
    src/compute/moe_router_fused.cu
    src/compute/moe_router_decode.cu
    src/compute/gemm_f16_tile.cu
    src/compute/gemm_q6k_f16_tile.cu
    src/compute/gemm_mxfp4_f16_tile.cu
    src/compute/gemm_mxfp8_f16_tile.cu
    src/compute/gemm_nvfp4_f16_tile.cu
    src/compute/gemm_grouped_nvfp4_f16_tile.cu
    src/compute/gemm_q45k_f16_tile.cu
    src/compute/gemv_dp4a_multi.cu
    src/compute/gemm_grouped_nvfp4_tile.cu
    src/compute/gemm_grouped_nvfp4_decode.cu
    src/compute/attention_fa2_hd512.cu
    src/compute/weight_dispatch.cpp
    src/compute/gemm_dp4a.cu
    src/compute/gemv_dp4a_rows.cu
    src/compute/moe_decode_select.cpp
    src/compute/gemm_grouped.cpp
    src/compute/ggml_mmvq.cu
    src/compute/gemm_moe_fused.cu
    src/compute/gemm_moe_fused_tc.cu
    src/compute/gemm_q6k.cu
    src/compute/gemm_q4k.cu
    src/compute/gemm_q8_0_dense.cu
    src/compute/kv_gather.cu
    src/compute/fa2_kv_window.cpp
    src/compute/attention_paged.cu
    src/compute/attention_paged_reduce.cu
    src/compute/attention_paged_fp8.cu
    src/compute/attention_paged_fp8_multitok.cu
    src/compute/attention_paged_fp8_multitok_gqa.cu
    src/compute/attention_paged_fp8_multitok_gqa_hd256.cu
    src/compute/attention_paged_fp8_multitok_gqa_hd64_512.cu
    src/compute/attention_paged_nvfp4_multitok.cu
    src/compute/attention_paged_nvfp4_multitok_gqa.cu
    src/compute/attention_paged_nvfp4_mma.cu
    src/compute/attention_paged_f16_multitok.cu
    src/compute/attention_paged_shared_rows.cu
    src/compute/attention_paged_fp8_tile.cu
    src/compute/attention_paged_int8.cu
    src/compute/attention_paged_int4.cu
    src/compute/attention_paged_nvfp4.cu
    # src/compute/attention_paged_turboquant.cu removed (TurboQuant retired Phase 5, 2026-05-17)
    src/compute/attention_blackwell.cu
    src/compute/attention_cublas.cu
    src/compute/attention_dispatch.cpp
    src/compute/rope.cu
    src/compute/head_norm_rope.cu
    src/compute/rms_norm_rows.cu
    src/compute/lora_rows.cu
    src/compute/looped_kernels.cu
    src/compute/layernorm.cu
    src/compute/layernorm_rowblock.cu
    src/compute/ssm_group_rmsnorm.cu
    src/compute/fp32_residual_norm.cu
    src/compute/mla_kv_assemble.cu
    src/compute/mla_latent.cu
    src/compute/activation.cu
    src/compute/embedding.cu
    src/compute/sampling.cu
    src/compute/rowwise_topm.cu
    src/compute/prompt_logprobs_rows.cu
    src/compute/sampling_topk_topp.cu
    src/compute/sampling_topk_radix.cu
    src/compute/sampling_penalties.cu
    src/compute/cfg_combine.cu
    src/compute/sampling_penalties_history.cu
    src/compute/sampling_filters.cu
    src/compute/sampling_verify_rows.cpp
    src/compute/gdn_scan.cu
    src/compute/gdn_scan_chunkpar.cu
    src/compute/gdn_scan_chunkpar_pass.cu
    src/compute/gemm_gemv_dtype.cu
    src/compute/gemv_fp8_rowscale_fp32.cu
    src/compute/gemv_fp8_rowscale_f16.cu
    src/compute/gemm_moe_gemv.cu
    src/compute/gemm_gate_rows.cu
    src/compute/gemm_batched.cpp
    src/compute/gemm_lt_ex.cpp
    src/compute/lt_route_trace.cpp
    src/compute/mmq_q8_imma_q4k.cu
    src/compute/mmq_q8_imma_q5k.cu
    src/compute/mmq_q8_imma_q6k.cu
    src/compute/mmq_q8_imma_q6k_k256.cu
    src/compute/mmq_q8_imma_gguf_smallm.cu
    src/compute/mmq_q8_imma_gguf_bm128.cu
    src/compute/mmq_q8_imma_q51.cu
    src/compute/mmq_q8_imma_k128.cu
    src/compute/moe_routing_permute.cu
    src/compute/moe_post_fused.cu
    src/compute/l2_prefetch.cu
    src/compute/lm_head_screen.cu
    src/compute/gemv_fp8_rows.cu
    src/compute/softmax.cu
    src/compute/regex_constrain.cu
    src/compute/grammar_constrain.cu
    src/compute/gbnf_grammar.cpp
    src/compute/gbnf_parser.cpp
    src/compute/json_constrain.cu
    src/compute/json_schema.cpp
    src/compute/json_schema_tools.cpp
    src/compute/json_number_bounds.cpp
    src/compute/regex_nfa.cpp
    src/compute/schema_constrain.cu
    src/compute/schema_constrain_mask.cpp
    src/compute/schema_constrain_steps.cpp
    src/compute/schema_constrain_sim.cpp
    src/compute/moe_routing.cu
    src/compute/moe_topk_gating.cu
    src/compute/moe_token_permute.cu
    src/compute/moe_route_quant.cu
    src/compute/ssm.cu
    src/compute/shortconv.cu
    src/compute/inkling_ops.cu
    src/compute/inkling_attn.cu
    src/compute/inkling_attn_row.cu
    src/compute/inkling_attn_gemm.cu
    src/compute/inkling_moe_rows.cu
    src/compute/inkling_gate_rows.cu
    src/compute/inkling_moe_small.cu
    src/compute/gemv_i8b32.cu
    src/compute/inkling_fused.cu
    src/compute/inkling_fixed.cu
    src/compute/ssm_scan_reg.cu
    src/compute/ssm_scan_ssd.cu
    src/compute/ssm_conv_split.cu
    src/compute/ssm_conv_decode_silu.cu
    src/compute/ssm_decode_rows.cu
    src/compute/gated_residual.cu
    src/compute/gated_residual_prefill.cu
    src/compute/gated_residual_rows.cu
    src/compute/ple.cu
    src/compute/gemma_pli.cu
    src/compute/gdn_factor.cu
    src/compute/ssm_conv_tap.cu
    src/compute/ssm_conv_tile.cu
    src/compute/gdn.cu
    src/compute/gdn_gated_norm.cu
    src/compute/kda_recurrent.cu
    src/compute/kda_scan_chunk.cu
    src/compute/hadamard.cu
    src/compute/mmq_q8_imma.cu
    src/compute/mmq_q8_imma_scratch.cu
)

list(APPEND IMP_COMPUTE_SOURCES src/compute/nvfp4_sfatom_quant.cu)
list(APPEND IMP_COMPUTE_SOURCES src/compute/quantize_fp16_nvfp4_moe_native.cu)
list(APPEND IMP_COMPUTE_SOURCES src/compute/attention_fmha_sm120.cu)
list(APPEND IMP_COMPUTE_SOURCES src/compute/attention_ra2.cu)
list(APPEND IMP_COMPUTE_SOURCES src/compute/attention_apa.cu)

set(IMP_RUNTIME_SOURCES
    src/runtime/process_diag_install.cpp
    src/runtime/config.cpp
    src/runtime/engine_config.cpp
    src/runtime/spec_trace.cpp
    src/runtime/graph_eligibility.cpp
    src/runtime/cfg_guidance.cpp
    src/runtime/scheduler.cpp
    src/runtime/request.cpp
    src/runtime/batch.cpp
    src/runtime/engine.cpp
    src/runtime/steering/steering_control_vector.cpp
    src/runtime/steering/steering_logit_lens.cpp
    src/runtime/decode_logits_diag.cpp
    src/runtime/stop/stop_phrase_ban.cpp
    src/runtime/steering/steering_sae.cpp
    src/runtime/phrase_regex.cpp
    src/runtime/steering/steering_cfg.cpp
    src/runtime/steering/steering_lora.cpp
    src/runtime/lora/lora_rows_bind.cpp
    src/runtime/init/init_resolver.cpp
    src/runtime/init/init_plan.cpp
    src/runtime/drafter_fit.cpp
    src/runtime/init/init_inkling.cpp
    src/runtime/engine_weight_upload.cpp
    src/runtime/engine_kv_cache_init.cpp
    src/runtime/engine_kv_fp8_scale.cpp
    src/runtime/engine_kv_replan.cpp
    src/runtime/engine_looped.cpp
    src/runtime/engine_workspace_warmup.cpp
    src/runtime/engine_scheduler.cpp
    src/runtime/engine_prefill.cpp
    src/runtime/prefill_graph_cache.cpp
    src/runtime/output/output_capture.cpp
    src/runtime/output/output_perplexity.cpp
    src/runtime/output/output_constraints.cpp
    src/runtime/steering/steering_prompt_logprobs.cpp
    src/runtime/decode_step/decode_step.cpp
    src/runtime/decode_step/decode_step_forward.cpp
    src/runtime/decode_step/decode_step_sample.cpp
    src/runtime/decode_step/decode_step_pipeline.cpp
    src/runtime/teardown/request_teardown.cpp
    src/runtime/engine_prefill_ragged.cpp
    src/runtime/prefill/ragged_prefill.cpp
    src/runtime/prefill/serial_prefill.cpp
    src/runtime/prefill/serial_prefill_forward.cpp
    src/runtime/media/media_frontend.cpp
    src/runtime/media/media_mixed.cpp
    src/runtime/media/media_inkling.cpp
    src/runtime/qwen3vl/mrope_binder.cpp
    src/runtime/decode_graph/decode_graph_runner.cpp
    src/runtime/decode_graph/decode_graph_pipeline.cpp
    src/runtime/decode_graph/decode_graph_loop.cpp
    src/runtime/decode_graph/decode_graph_constrained.cpp
    src/runtime/spec/spec_driver_ngram.cpp
    src/runtime/spec/spec_stats.cpp
    src/runtime/engine_metrics_snapshot.cpp
    src/runtime/spec/spec_sampled.cpp
    src/runtime/spec/spec_constrained.cpp
    src/runtime/spec/spec_verify_buffers.cpp
    src/runtime/spec/spec_verify_capture.cpp
    src/runtime/dspark_drafter.cu
    src/runtime/dspark_drafter_dflash2.cu
    src/runtime/dspark_drafter_nvfp4.cpp
    src/compute/dspark_attention.cu
    src/compute/dflash2_ops.cu
    src/runtime/spec/spec_dspark.cpp
    src/runtime/spec/spec_draft_tree.cpp
    src/runtime/spec/joint_verify.cpp
    src/runtime/inkling/inkling_serving.cpp
    src/exec/layer_extras/layer_extras_inkling.cu
    src/runtime/spec/spec_decoder.cpp
    src/runtime/spec/spec_mtp.cpp
    src/runtime/spec/spec_mtp_workspace.cpp
    src/runtime/spec/spec_mtp_decode.cpp
    src/runtime/spec/spec_mtp_batched.cpp
    src/runtime/spec/spec_mtp_head_graph.cpp
    src/runtime/spec/spec_driver_batched.cpp
    src/runtime/spec/spec_batch_verify.cpp
    src/runtime/spec_verify_factor_rows.cpp
    src/runtime/stop/stop_think.cpp
    src/runtime/stop/stop_vocab.cpp
    src/runtime/stop/stop_slots.cpp
    src/runtime/stop/stop_snapshots.cpp
    src/runtime/kv_pressure/kv_pressure_valve.cpp
    src/runtime/kv_pressure/kv_pressure_swap.cpp
    src/runtime/prefix_persist/prefix_persist.cpp
    src/runtime/prefix_persist/persist_identity.cpp
    src/runtime/stop_mask.cpp
    src/runtime/banned_tokens.cpp
    src/runtime/ngram_draft.cpp
    src/runtime/suffix_draft.cpp
    src/runtime/suffix_shadow.cpp
    src/runtime/spec_corpus.cpp
    src/runtime/token_recycle_draft.cpp
    src/vision/vision_pipeline.cpp
    src/runtime/constraint_manager.cpp
    src/runtime/vram_budget.cpp
    src/runtime/plan_shadow.cpp
    src/runtime/kv_replan.cpp
    src/runtime/cuda_graph_capture.cpp
    src/runtime/cuda_graph.cu
    src/runtime/presets.cpp
    src/compute/mtp_kernels.cu
    src/compute/mtp_forward.cpp
    src/compute/mtp_feed.cpp
    src/compute/mtp_workspace.cpp
    src/compute/mtp_pass_tables.cpp
    src/compute/mtp_attn_scan.cu
    src/compute/mtp_forward_qwen4exp.cu
    src/compute/gemv_fp8_block_moe.cu
    src/compute/encoder_forward.cu
)

set(IMP_EXEC_SOURCES
    src/exec/storage_planner.cpp
    src/exec/executor.cu
    src/exec/output/exec_sampler_sampling.cu
    src/exec/gemm/gemm_router_smallm.cpp
    src/exec/gemm/smallm_producers.cpp
    src/exec/gemm/norm_fold.cu
    src/exec/executor_kernels.cu
    src/exec/executor_kv_write_kernels.cu
    src/exec/sparse_attn_select.cu
    src/exec/executor_elementwise.cu
    src/exec/decode_pipeline_advance.cu
    src/exec/pre_dequant_phase3_fp8.cpp
    src/exec/pre_dequant_phase3_sfatom.cpp
    src/exec/pre_dequant_phase3_gdn_prefill.cpp
    src/exec/pre_dequant_phase3_moe.cpp
    src/exec/gemm/gemm_router_dispatch.cpp
    src/exec/gemm_dispatch_uncached.cpp
    src/exec/gemm/gemm_router_released.cpp
    src/exec/gemm/gemm_router_fp8.cpp
    src/exec/activation_calibrator.cu
    src/exec/activation_calibrator_hessian.cpp
    src/exec/gemm_kernel_registry.cpp
    src/exec/gemm_kernel_nvfp4_sfatom.cpp
    src/exec/gemm_kernel_gguf.cpp
    src/exec/gemm_kernel_generic_dequant.cpp
    src/exec/gemm_scratch.cpp
    src/exec/workspace_sizes.cpp
    src/exec/executor_workspace.cpp
    src/exec/executor_workspace_buffers.cpp
    src/exec/workspace/workspace_planner.cpp
    src/exec/workspace/workspace_planner_prefill.cpp
    src/exec/attention/attention_runner_sparse_prefill.cpp
    src/exec/attention/attention_runner_kv_write.cu
    src/exec/executor_pre_dequant.cpp
    src/exec/pre_dequant_phase0_nvfp4_loader.cpp
    src/exec/pre_dequant_phase1_fp16_cache.cpp
    src/exec/pre_dequant_phase2_fp8_cache.cpp
    src/exec/pre_dequant_fp8_lm_head.cpp
    src/exec/pre_dequant_phase3_nvfp4_decode.cpp
    src/exec/pre_dequant_phase3c_mxfp4.cpp
    src/exec/pre_dequant_phase4_tensor_registry.cpp
    src/exec/pre_dequant_phase4c_q8_planes.cpp
    src/exec/executor_workspace_config.cpp
    src/exec/attention/attention_runner.cpp
    src/exec/attention/attention_runner_attend.cpp
    src/exec/attention/attention_runner_mla.cpp
    src/exec/attention/attention_runner_helpers.cpp
    src/exec/attention/vision_bidir_rerun.cpp
    src/exec/executor_forward.cu
    src/exec/executor_forward_diag.cpp
    src/exec/lm_head_exec.cpp
    src/exec/output/exec_sampler_perplexity.cu
    src/exec/output/exec_sampler_buffers.cpp
    src/exec/output/exec_sampler_prompt_logprobs.cu
    src/exec/gemm/gemm_router_lm_head.cpp
    src/exec/steering/exec_steering_lora.cpp
    src/exec/steering/lora_batch_device.cpp
    src/exec/layer_extras/layer_extras_looped.cpp
    src/exec/steering/exec_steering_control_vector.cu
    src/exec/steering/exec_steering_logit_lens.cpp
    src/exec/steering/exec_steering_sae.cu
    src/exec/sae_load.cpp
    src/lora/lora_adapter.cpp
    src/lora/lora_batch.cpp
    src/model/looped_adapter.cpp
    src/model/model_loop.cpp
    src/lora/control_vector.cpp
    src/quant/gpt_oss_mxfp4_convert.cpp
    src/exec/executor_ffn.cu
    src/exec/executor_ffn_graph.cpp
    src/exec/ffn_graph_cache.cpp
    src/exec/recurrent/recurrent_mixer_ssm_gdn.cu
    src/exec/recurrent/recurrent_mixer_mamba2.cpp
    src/exec/recurrent/gdn_l2_prefetch.cpp
    src/exec/dense_l2_prefetch.cpp
    src/exec/gdn_ragged.cpp
    src/exec/recurrent/recurrent_mixer_kda.cpp
    src/exec/recurrent/recurrent_mixer_shortconv.cpp
    src/compute/inkling_conv_state.cu
    src/exec/inkling_draft.cu
    src/exec/inkling_draft_weights.cu
    src/exec/inkling_draft_head.cu
    src/exec/inkling_forward.cpp
    src/exec/inkling_forward_spec.cpp
    src/exec/inkling_forward_batch.cpp
    src/exec/inkling_forward_snapshot.cpp
    src/exec/inkling_forward_moe.cpp
    src/exec/inkling_forward_attn.cu
    src/exec/inkling_arena.cpp
    src/exec/inkling_checkpoints.cpp
    src/exec/inkling_lookahead.cpp
    src/exec/inkling_registry.cpp
    src/exec/executor_gated_residual.cpp
    src/exec/gemm/gemm_router_fp32_residual.cpp
    src/exec/layer_extras/layer_extras_ple.cpp
    src/exec/layer_extras/layer_extras_gemma_pli.cpp
    src/exec/recurrent/recurrent_mixer_gdn_alpha_beta.cpp
    src/exec/recurrent/recurrent_mixer_gdn_scan.cpp
    src/exec/moe/moe_runner.cu
    src/exec/moe/moe_runner_grouped.cpp
    src/exec/moe/moe_runner_prefill.cpp
    src/exec/moe/moe_runner_batch.cu
    src/exec/moe/moe_router_route.cpp
    src/exec/moe/moe_runner_nvfp4_host.cu
    src/exec/moe/moe_runner_decode.cu
    src/exec/moe/moe_runner_decode_overlap.cpp
    src/exec/moe/moe_runner_legacy.cpp
    src/exec/moe/moe_runner_diagnostics.cpp
    src/exec/expert_cache.cu
    src/exec/expert_cache_device.cu
    src/exec/expert_cache_prefetch.cu
    src/exec/expert_cache_device_tier.cpp
    src/exec/expert_cache_device_stage.cu
    src/exec/attention/attention_runner_qsa.cpp
    src/compute/qsa_indexer.cu
    src/exec/weight_handle.cpp
    src/exec/moe_workspace.cpp
    src/exec/quant_scratch.cpp
)

set(IMP_VISION_SOURCES
    src/vision/vision_model.cpp
    src/vision/vision_loader.cpp
    src/vision/vision_loader_check.cpp
    src/vision/mmproj_prompt.cpp
    src/vision/qwen3vl_vision_map.cpp
    src/vision/qwen3vl_vision_config.cpp
    src/vision/vision_family.cpp
    src/vision/qwen3vl_vision_load.cpp
    src/vision/qwen3vl_vision_grid.cpp
    src/vision/qwen3vl_vision_upload.cpp
    src/vision/gemma4v_vision_load.cpp
    src/vision/gemma4v_geometry.cpp
    src/vision/qwen3vl_encoder_kernels.cu
    src/vision/inkling_vision.cu
    src/vision/qwen3vl_encoder.cpp
    src/vision/internvl_vision.cpp
    src/vision/internvl_encoder_kernels.cu
    src/vision/internvl_encoder.cpp
    src/vision/muse_vision.cpp
    src/vision/muse_encoder_kernels.cu
    src/vision/muse_encoder.cpp
    src/vision/qwen3vl_pipeline.cpp
    src/vision/image_processor.cpp
    src/vision/image_decode.cpp
    src/vision/vision_encoder.cu
    src/vision/gemma4v_encoder_kernels.cu
    src/vision/deepstack_inject.cu
    src/vision/video_evs.cpp
    src/vision/video_evs_kernels.cu
)

set(IMP_AUDIO_SOURCES
    src/audio/audio_wav.cpp
    src/audio/audio_features.cpp
    src/audio/gemma4_audio_model.cpp
    src/audio/gemma4_audio_kernels.cu
    src/audio/gemma4_audio_encoder.cpp
    src/audio/audio_pipeline.cpp
)

set(IMP_API_SOURCES
    src/api/imp_api.cpp
    src/api/imp_api_vision.cpp
    src/api/imp_api_suspend.cpp
    src/api/imp_api_admit.cpp
    src/api/imp_api_token.cpp
)

# --- core/ layer target ---
# core/ has 0 outgoing layer edges (tools/check_layering.py). Its include root holds only core/,
# so a core TU that includes a higher layer ("memory/..", "exec/..") fails to compile (#2209).
set(IMP_CORE_INCLUDE_ROOT ${CMAKE_CURRENT_BINARY_DIR}/imp_core_include)
file(MAKE_DIRECTORY ${IMP_CORE_INCLUDE_ROOT})
file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/src/core ${IMP_CORE_INCLUDE_ROOT}/core SYMBOLIC)
add_library(imp_core STATIC ${IMP_CORE_SOURCES})
target_include_directories(imp_core PUBLIC $<BUILD_INTERFACE:${IMP_CORE_INCLUDE_ROOT}>)
target_link_libraries(imp_core PUBLIC CUDA::cudart PRIVATE imp_warnings)
set_target_properties(imp_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- Main library target ---
add_library(imp STATIC
    ${IMP_MEMORY_SOURCES}
    ${IMP_MODEL_SOURCES}
    ${IMP_QUANT_SOURCES}
    ${IMP_COMPUTE_SOURCES}
    ${IMP_RUNTIME_SOURCES}
    ${IMP_EXEC_SOURCES}
    ${IMP_VISION_SOURCES}
    ${IMP_AUDIO_SOURCES}
    ${IMP_API_SOURCES}
)

target_include_directories(imp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
# Third-party headers: SYSTEM keeps them out of imp_warnings' -Werror=unused-* (#2315).
target_include_directories(imp SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb)

# Single-source the runtime version string from the project version so
# imp_version() / `imp-cli --version` can never drift from CMakeLists (#760).
target_compile_definitions(imp PRIVATE IMP_VERSION_STRING="${PROJECT_VERSION}")

target_link_libraries(imp
    PUBLIC
        imp_core
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::cublasLt
    PRIVATE
        pthread
        imp_warnings
        CURL::libcurl
        OpenSSL::Crypto
        JPEG::JPEG
        pcre2-8-static
)

set_target_properties(imp PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)
# rdc only where a kernel template is instantiated in one TU and launched from another (#2209 link test).
set_source_files_properties(
    src/quant/nvfp4_gemv_dense.cu
    src/quant/nvfp4_gemv_fused.cu
    src/compute/mmq_q8_imma_q4k.cu
    src/compute/mmq_q8_imma_q51.cu
    src/compute/mmq_q8_imma_q5k.cu
    src/compute/mmq_q8_imma_q6k.cu
    src/compute/mmq_q8_imma_q6k_k256.cu
    src/compute/mmq_q8_imma_gguf_smallm.cu
    src/compute/mmq_q8_imma_gguf_bm128.cu
    PROPERTIES COMPILE_OPTIONS "-rdc=true")
# Launchers of those cross-TU templates (and gemm_dp4a.cu: discarded `if constexpr` names) need
# external host stubs; CUDA 13 defaults to static ones and warns #20280-D (42 warnings).
set_source_files_properties(
    src/compute/mmq_q8_imma.cu
    src/quant/nvfp4_gemm.cu
    src/compute/gemm_dp4a.cu
    src/compute/gemv_dp4a_rows.cu
    PROPERTIES COMPILE_OPTIONS "-static-global-template-stub=false")
# Host-only TUs moved from nvcc keep its host-pass rounding: -ffp-contract=off (list + reason there).
include(from_nvcc_sources)

# --- Tools ---
if(IMP_BUILD_TOOLS)
    # imp-cli
    add_executable(imp-cli
        tools/imp-cli/main.cpp
    tools/common/args_common.cpp
    tools/common/mtp_auto.cpp
    tools/imp-cli/args.cpp
    tools/imp-cli/json_report.cpp
    tools/imp-cli/mode_bench.cpp
    tools/imp-cli/mode_interactive.cpp
    tools/imp-cli/mode_oneshot.cpp
    tools/imp-cli/mode_perplexity.cpp
    tools/imp-cli/mode_teacher_force.cpp
    )
    target_link_libraries(imp-cli PRIVATE imp imp_warnings CUDA::nvtx3)
    if(IMP_ALLOC_INTERPOSE)
        target_link_options(imp-cli PRIVATE ${IMP_WRAP_LINK_FLAGS})
    endif()
    target_include_directories(imp-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                               ${CMAKE_CURRENT_SOURCE_DIR}/tools)

    # imp-quantize — offline BF16/FP16 -> NVFP4 checkpoint conversion
    add_executable(imp-quantize
        tools/imp-quantize/main.cpp
        tools/imp-quantize/usage.cpp
        tools/imp-quantize/tensor_policy.cpp
        tools/imp-quantize/act_prescale.cpp
        tools/imp-quantize/card_fit.cpp
        tools/imp-quantize/expert_destack.cpp
        tools/imp-quantize/checkpoint_out.cpp
        tools/imp-quantize/fp8_head.cpp
        tools/imp-quantize/options.cpp
        tools/imp-quantize/recipe.cpp
        tools/imp-quantize/fp8_source.cpp
        tools/imp-quantize/awq_plan.cpp
        tools/imp-quantize/awq_sites.cpp
        tools/imp-quantize/quant_report.cpp
        tools/imp-quantize/awq.cu
        tools/imp-quantize/gptq.cu
        tools/imp-quantize/quantize_weight.cpp
        tools/imp-quantize/fp8_keep.cpp
        tools/imp-quantize/fp8_keep_run.cpp
        tools/imp-quantize/source_tensors.cpp
    )
    # Export recipe (#2481): the build's git tree id (build_image.sh), one TU so ccache keeps the rest.
    set(IMP_TREE_ID "" CACHE STRING "git tree id recorded in imp-quantize export recipes")
    set_source_files_properties(tools/imp-quantize/recipe.cpp PROPERTIES COMPILE_DEFINITIONS "IMP_TREE_ID=\"${IMP_TREE_ID}\"")
    target_link_libraries(imp-quantize PRIVATE imp imp_warnings)
    target_include_directories(imp-quantize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools)

    # imp-bench
    if(IMP_BUILD_BENCH)
        add_executable(imp-bench
            tools/imp-bench/main.cpp
            tools/imp-bench/bench_gemm.cpp
            tools/imp-bench/bench_q8_imma.cpp
            tools/imp-bench/bench_attention.cpp
            tools/imp-bench/bench_e2e.cpp
        )
        target_link_libraries(imp-bench PRIVATE imp imp_warnings)
        target_include_directories(imp-bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                     ${CMAKE_CURRENT_SOURCE_DIR}/tools)
        set_target_properties(imp-bench PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
        )
    endif()
endif()

# Optional gcov instrumentation of the server TUs only (the CUDA imp lib is
# left uninstrumented: nvcc cannot take --coverage). Measures real line
# coverage of tools/imp-server/ over an E2E run. Off by default.
option(IMP_COVERAGE "Instrument imp-server with gcov" OFF)

# Server TUs linked by more than one target compile once, in an OBJECT library (#2498).
# Same flags for every consumer: no test-only define may reach these TUs.
function(imp_server_objects target)
    add_library(${target} OBJECT ${ARGN})
    target_link_libraries(${target} PUBLIC imp PRIVATE imp_warnings)
    target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                ${CMAKE_CURRENT_SOURCE_DIR}/tools
                                                ${CMAKE_CURRENT_SOURCE_DIR}/tools/imp-server)
    if(IMP_COVERAGE)
        target_compile_options(${target} PRIVATE --coverage -O0 -g)
        target_link_options(${target} INTERFACE --coverage)
    endif()
endfunction()

# BatchingEngine + candidate tokens: no httplib or json, so test-e2e links them without the server.
if(IMP_BUILD_SERVER OR IMP_BUILD_TESTS)
    imp_server_objects(imp_server_engine
        tools/imp-server/batching_engine.cpp
        tools/imp-server/candidate_tokens.cpp)
endif()

# nlohmann/json: the server, and test-text's Jinja parity fixtures even with IMP_BUILD_SERVER=OFF
# (Sanitizers lane, make asan).
if(IMP_BUILD_SERVER OR IMP_BUILD_TESTS)
    FetchContent_Declare(nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG ${IMP_DEP_NLOHMANN_JSON_SHA}  # commit pin, cmake/imp-deps.cmake
        GIT_SHALLOW TRUE
    )
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(nlohmann_json)
endif()

# --- Server ---
if(IMP_BUILD_SERVER)
    FetchContent_Declare(httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG ${IMP_DEP_HTTPLIB_SHA}  # commit pin, cmake/imp-deps.cmake
        GIT_SHALLOW TRUE
    )
    # https image_url (#2429): httplib's default is OpenSSL-if-found; a missing libssl-dev must fail
    # the build, not compile the SSLClient out.
    set(HTTPLIB_REQUIRE_OPENSSL ON CACHE BOOL "" FORCE)
    # Split mode (upstream split.py at configure, python3): httplib.cc compiles once instead of the
    # inline implementation in each of 36 includers (5.6 s each, 14 % of a clean build's job-seconds).
    # The CPPHTTPLIB_* defines stay PUBLIC on httplib::httplib, so the .cc and its users match.
    set(HTTPLIB_COMPILE ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(httplib)

    # Web UI: generated header, regenerated whenever the page changes. DEPENDS_EXPLICIT_ONLY: without
    # it Ninja gives the command order-only deps on every imp-server link dependency, and the 11
    # imp-server TUs waited for libimp (header ready at 99 s, ran at 231 s of a 252 s build).
    set(IMP_WEBUI_EXPLICIT_ONLY "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
        set(IMP_WEBUI_EXPLICIT_ONLY DEPENDS_EXPLICIT_ONLY)
    endif()
    set(IMP_WEBUI_PAGE ${CMAKE_CURRENT_SOURCE_DIR}/tools/imp-server/webui/index.html)
    set(IMP_WEBUI_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/webui_asset.h)
    add_custom_command(
        OUTPUT ${IMP_WEBUI_HEADER}
        COMMAND ${CMAKE_COMMAND} -DIN=${IMP_WEBUI_PAGE} -DOUT=${IMP_WEBUI_HEADER}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_webui.cmake
        DEPENDS ${IMP_WEBUI_PAGE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_webui.cmake
        ${IMP_WEBUI_EXPLICIT_ONLY}
        COMMENT "Embedding web UI into imp-server"
        VERBATIM)

    # Tool-call dialect registry and one file per dialect (#2464); shared by imp-server and test-core.
    set(IMP_TOOL_CALL_SOURCES
        tools/imp-server/tool_arg_coerce.cpp
        tools/imp-server/tool_call.cpp
        tools/imp-server/tool_call_dialect.cpp
        tools/imp-server/tool_call_chatml.cpp
        tools/imp-server/tool_call_llama3.cpp
        tools/imp-server/tool_call_gemma.cpp
        tools/imp-server/tool_call_harmony.cpp
        tools/imp-server/tool_call_atem.cpp
        tools/imp-server/tool_call_atem_pattern.cpp)

    # Server TUs test-core also links (test-core keeps only test sources).
    imp_server_objects(imp_server_core
        tools/imp-server/args.cpp
        tools/imp-server/utils.cpp
        tools/imp-server/error_envelope.cpp
        tools/imp-server/logit_lens_json.cpp
        tools/imp-server/chat_extensions.cpp
        tools/imp-server/prompt_logprobs.cpp
        tools/imp-server/rate_limit.cpp
        tools/imp-server/logit_bias.cpp
        tools/imp-server/output_markers.cpp
        tools/imp-server/muse_reply.cpp
        ${IMP_TOOL_CALL_SOURCES}
        tools/imp-server/anthropic.cpp
        tools/imp-server/responses.cpp
        tools/imp-server/responses_store.cpp
        tools/imp-server/handlers.cpp
        tools/imp-server/model_context.cpp
        tools/imp-server/constraint_validation.cpp
        tools/imp-server/handlers_chat.cpp
        tools/imp-server/handlers_completions_params.cpp
        tools/imp-server/fim_request.cpp
        tools/imp-server/handlers_chat_core.cpp
        tools/imp-server/handlers_chat_thinking.cpp
        tools/imp-server/vision_parts.cpp
        tools/imp-server/handlers_chat_params.cpp
        tools/imp-server/image_fetch.cpp
        tools/imp-server/handlers_chat_stream.cpp
        tools/imp-server/handlers_chat_nonstream.cpp
        tools/imp-server/stream_driver.cpp
        tools/imp-server/handlers_admin.cpp
        tools/imp-server/handlers_lifetime.cpp
        tools/imp-server/tracing.cpp)
    target_link_libraries(imp_server_core PUBLIC httplib::httplib nlohmann_json::nlohmann_json)

    add_executable(imp-server
        ${IMP_WEBUI_HEADER}
        tools/imp-server/main.cpp
    tools/common/args_common.cpp
    tools/common/mtp_auto.cpp
        tools/imp-server/handlers_completions.cpp
        tools/imp-server/handlers_messages.cpp
        tools/imp-server/handlers_responses.cpp
        tools/imp-server/handlers_misc.cpp
        tools/imp-server/metrics_memory.cpp
        tools/imp-server/metrics_power.cpp
        tools/imp-server/handlers_rerank.cpp
        tools/imp-server/handlers_decide.cpp
    )
    target_link_libraries(imp-server PRIVATE imp_server_core imp_server_engine
                                             imp httplib::httplib nlohmann_json::nlohmann_json imp_warnings)
    if(IMP_ALLOC_INTERPOSE)
        target_link_options(imp-server PRIVATE ${IMP_WRAP_LINK_FLAGS})
    endif()
    target_include_directories(imp-server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                 ${CMAKE_CURRENT_SOURCE_DIR}/tools
                                                  ${CMAKE_CURRENT_BINARY_DIR}/generated)
    if(IMP_COVERAGE)
        target_compile_options(imp-server PRIVATE --coverage -O0 -g)
        target_link_options(imp-server PRIVATE --coverage)
    endif()
endif()

# Tests split into per-module binaries: a kernel change only relinks the affected binary.
# Wrapper `imp-tests` forwards args to every binary in sequence (Makefile/CI/smoke_test.sh compat).
# gtest_filter mismatch returns success, so only matching tests actually run.
if(IMP_BUILD_TESTS)
    enable_testing()
    include(GoogleTest)

    function(imp_add_test_module target)
        cmake_parse_arguments(ARG "WITH_STUB;GPU" "" "SOURCES" ${ARGN})
        set(_sources ${ARG_SOURCES})
        if(ARG_WITH_STUB)
            list(APPEND _sources tests/gguf_stub.cpp)
        endif()
        # GPU modules: a test that ends with a pending CUDA error fails (tests/cuda_error_listener.cpp).
        if(ARG_GPU)
            list(APPEND _sources tests/cuda_error_listener.cpp)
        endif()
        add_executable(${target} ${_sources})
        target_link_libraries(${target} PRIVATE imp GTest::gtest GTest::gtest_main imp_warnings)
        # Fixture files under tests/fixtures/, by absolute path: ctest and the image
        # run the binaries from different working directories.
        target_compile_definitions(${target} PRIVATE IMP_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        target_include_directories(${target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            # tools/, for the header-only pieces the shipped binaries share
            # (common/json_out.h, common/exit_codes.h).
            ${CMAKE_CURRENT_SOURCE_DIR}/tools
        )
        set_target_properties(${target} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
        )
        # Deliberately not gtest_discover_tests(): it would register every test individually in
        # addition to the unit/gpu/perf label aggregates, so plain `ctest` ran the suite twice (#580).
        # The label aggregates are the single ctest registration; discovery also needs a GPU at configure.
    endfunction()

    set_source_files_properties(
        fuzz/fuzz_json_schema.cpp fuzz/fuzz_regex.cpp fuzz/fuzz_gbnf.cpp
        fuzz/fuzz_safetensors.cpp fuzz/fuzz_tokenizer_json.cpp
        fuzz/fuzz_gguf.cpp fuzz/fuzz_mmproj.cpp fuzz/fuzz_wav.cpp fuzz/fuzz_image_decode.cpp
        PROPERTIES COMPILE_DEFINITIONS "IMP_FUZZ_NO_ENTRY")
    set(IMP_FUZZ_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/fuzz)

    imp_add_test_module(test-core WITH_STUB SOURCES
        tests/test_cuda_errors.cpp
        # Cached SM count + sm_120 check: CPU lane takes the no-device fallback (170, false).
        tests/test_device_info.cpp
        # FFN prefill graph buckets (#2435).
        tests/test_ffn_graph_cache.cpp
        # Serial prefill graph runners: one per short length, one shared (runtime.prefill_graph_prewarm).
        tests/test_prefill_graph_cache.cpp
        # I3: the process graph epoch every capture site stores and compares before replay.
        tests/test_graph_epoch.cpp
        # KV admission by expected decode length, swapped requests first (#2486).
        tests/test_kv_admission.cpp
        # cuBLASLt route counter labels and table (diagnostics.log_gemm_algo, roadmap row 123).
        tests/test_lt_route_trace.cpp
        # MoE prefill selectors (#2459): table lookups, no kernel launch.
        tests/test_moe_prefill_select.cpp
        # GGUF MoE NVFP4 decode cache: whole layer or nothing.
        tests/test_moe_nvfp4_cache_rule.cpp
        tests/test_batch_verify_predicates.cpp
        # diagnostics.mtp_alt_probe scoring (roadmap row 128).
        tests/test_mtp_alt_probe.cpp
        # Batched MTP head pass graph cache: replay / capture / eager, scan smem rows.
        tests/test_mtp_head_graph.cpp
        tests/test_forward_profile.cpp
        tests/test_lora_dims.cpp
        # Mixed-adapter batches (roadmap row 129): slot pool, admission gate, row map, BGMV host twin.
        tests/test_lora_batch.cpp
        tests/test_looped_adapter.cpp
        tests/test_control_vector.cpp
        tests/test_sae.cpp
        tests/test_fim.cpp
        tests/test_expert_cache_reinit.cpp
        tests/test_sparse_attn_geometry.cpp
        tests/test_tensor.cpp
        tests/test_layer_offload_plan.cpp
        # --gpu-layers Pass 1 host-keep decisions + pre_dequant host skip (#2298).
        tests/test_layer_host_keep.cpp
        tests/test_tensor_kind_table.cpp
        tests/test_type_tables_golden.cpp
        tests/test_tensor_kind_matcher.cpp
        tests/test_kv_cache.cpp
        tests/test_kv_session_pins.cpp
        tests/test_prefix_persist.cpp
        tests/test_kv_accounting.cpp
        tests/test_kv_dtype.cpp
        # kv_cache.fp8_scale selection + checkpoint k_scale / v_scale tensors.
        tests/test_kv_fp8_scale.cpp
        tests/test_json_out.cpp
        tests/test_gguf_loader.cpp
        tests/test_gguf_llama3.cpp
        # GGUF vs SafeTensors: same stub, same RoPE tables and attention scales (#2530).
        tests/test_loader_rope_parity.cpp
        tests/test_gguf_silent_drops.cpp
        tests/test_gguf_fault_injection.cpp
        tests/test_fp_bits.cpp
        tests/test_fp8_lm_head.cpp
        tests/test_llm_compressor_loader.cpp
        tests/test_nvfp4_quant_contract.cpp
        tests/test_hf_config_loader.cpp
        tests/test_hf_config_window_rope.cpp
        # Loaders log the JSON keys they never looked up (unread_key_lines).
        tests/test_json_unread_keys.cpp
        tests/test_lfm2_names.cpp
        # Host-placed token embedding: FP16 bits equal to the VRAM upload (#2484).
        tests/test_host_embedding.cpp
        tests/test_mxfp8_widen.cpp
        tests/test_fp8_block_widen.cpp
        # Qwen3-Next fused GDN inputs regrouped into the Qwen3.5 slots (#2410).
        tests/test_gdn_fused_split.cpp
        # Golden ModelConfig dump per HF config fixture (#2537).
        tests/test_hf_config_golden.cpp
        # One arch identity table, pinned against the strings main accepted (#2457).
        tests/test_arch_identity.cpp
        # Every ModelArch -> arch-keyed ModelProfile fields + SWA windows (#2456).
        tests/test_model_profile_table.cpp
        tests/test_ngram_table.cpp
        tests/test_safetensors_loader.cpp
        tests/test_dequant_awq.cpp
        tests/test_dequant_gptq.cpp
        tests/test_safetensors_writer.cpp
        tests/test_awq_calibration.cpp
        tests/test_vision_loader_check.cpp
        tests/test_mmproj_prompt.cpp
        tests/test_qwen3vl_vision_map.cpp
        tests/test_qwen3vl_vision_config.cpp
        tests/test_vision_family.cpp
        tests/test_qwen3vl_vision_load.cpp
        tests/test_qwen3vl_vision_grid.cpp
        # Gemma-4 vision tower from SafeTensors: config / processor parse, tensor map (no checkpoint).
        tests/test_gemma4v_vision_load.cpp
        tests/test_gemma4v_geometry.cpp
        # Image token runs and the Gemma-4 bidirectional image mask vs HF (B-175).
        tests/test_vision_spans.cpp
        tests/test_sentencepiece_loader.cpp
        tests/test_vision_cache_keys.cpp
        # Gemma-4 pictures + audio in one request (B-176): prompt-order row plan, two-id offset, PLE id.
        tests/test_media_block_plan.cpp
        tests/test_config.cpp
        tests/test_config_bindings.cpp
        # C-9: an explicit EngineConfig value, default included, wins over imp.conf; unset falls through.
        tests/test_engine_config_bridge.cpp
        # C-11: Engine::init refuses a failed stream create (no device in the CPU lane).
        tests/test_engine_stream_open.cpp
        # D-9: gemm_nvfp4's fallback workspace is a per-call argument, the deferred take runs once.
        tests/test_nvfp4_dequant_ws.cpp
        tests/test_mtp_auto.cpp
        tests/test_mtp_draft_rows.cpp
        # mtp_auto.cpp and its sibling define symbols the two tests above and args.cpp need; pull
        # neither nlohmann nor httplib. Must build outside IMP_BUILD_SERVER so test-core still links
        # under -DIMP_BUILD_SERVER=OFF (Sanitizers lane, make asan).
        tools/common/mtp_auto.cpp
        tools/common/args_common.cpp
        # apply_config_pins: the bench pins guard tests/perf_baseline.json's
        # raw-decode semantics, so they get a test rather than a smoke run.
        tools/imp-cli/args.cpp
        # RuntimeConfig → process_diag snapshot (#1205). CPU-only by design:
        # process_diag exists so leaf kernels can read config without carrying
        # one, so the coupling is testable with no CUDA, Model or Engine.
        tests/test_process_diag.cpp
        # Resolved-dispatch recorder (#1205). CPU-only: plain POD + name tables,
        # and it guards the "new tier prints '?' in the summary" gap.
        tests/test_dispatch_record.cpp
        # Graph-demotion reason enum (F-14). CPU-only: the enum↔name binding is
        # what makes "graphs=0(reason)" readable, and a new reason without a
        # name would silently print "?".
        tests/test_graph_eligibility.cpp
        tests/test_offload_spec_defaults.cpp
        tests/test_snapshot_host_default.cpp
        # Prefill pacing under decode (kPrefillCapFairness). CPU-only:
        # the cap-by-ratio table, with the many-decoders-one-ingest schedule
        # pinned unchanged.
        tests/test_prefill_pacing.cpp
        # Minimum prompt chunk (#2152): chunk-split and prefix-reuse caps, header-only.
        tests/test_prompt_tail.cpp
        # Decode graph re-capture points (#2182): deterministic mode re-captures per request set.
        tests/test_decode_graph_ctx.cpp
        # cuBLASLt algo choice under stream capture (#2396), header-only.
        tests/test_gemm_algo_capture.cpp
        # Public C enums vs their internal counterparts (#1206). A test file may
        # include both sides, which is the only place the two hand-maintained
        # copies of the arch/dtype numbering can be tied together.
        tests/test_c_api_enum_binding.cpp
        # Hostile ImpConfig values through imp_context_create (AUDIT_ARCH_2026
        # G-3/G-4). CPU-only: every case is refused before a model or the GPU is
        # looked at, so the model handle is an empty ImpModel_T.
        tests/test_c_api_contract.cpp
        # Pre-cudaDeviceReset hook registry (#1207): self-registration replaced a
        # hand-maintained call list, so the new failure mode is an EMPTY registry.
        tests/test_cuda_static_reset.cpp
        # Log-once latches re-arm on every model load (AUDIT_ARCH_2026_11_24 C-12, D-10).
        tests/test_log_once.cpp
        # GemmKernelRegistry holds its 10 keys when linked from libimp.a (#2317).
        tests/test_gemm_kernel_registry_link.cpp
        # GBNF grammar engine (parser + pushdown simulator + UTF-8 assembly).
        # CPU-only by construction — see the file header.
        tests/test_gbnf_grammar.cpp
        # Fuzz targets driven over committed corpus + deterministic mutator (#1620), same entry points
        # libFuzzer drives. Unconditional so -DIMP_BUILD_SERVER=OFF (sanitizer build) runs them too.
        # IMP_FUZZ_NO_ENTRY drops LLVMFuzzerTestOneInput so the nine targets don't collide in one binary.
        fuzz/fuzz_json_schema.cpp
        fuzz/fuzz_regex.cpp
        fuzz/fuzz_gbnf.cpp
        fuzz/fuzz_safetensors.cpp
        fuzz/fuzz_tokenizer_json.cpp
        fuzz/fuzz_gguf.cpp
        fuzz/fuzz_mmproj.cpp
        fuzz/fuzz_wav.cpp
        fuzz/fuzz_image_decode.cpp
        tests/test_fuzz_corpus.cpp
        # Pre-dequant VRAM budget split (#1100). CPU-only: pure arithmetic in
        # runtime/vram_budget.h, and it belongs in the lane CI actually runs.
        tests/test_pre_dequant_budget.cpp
        # Which MoE expert placements can be served. CPU-only: the predicate in
        # model/expert_placement.h takes the placement as data, so no GPU and no
        # checkpoint are needed to pin the refusal.
        tests/test_expert_placement.cpp
        tests/test_nvfp4_expert_offload.cpp
        # Memory subsystem L1 (docs/internals/MEMORY.md) test scaffolding: FakeBackend is the
        # substitution seam keeping the allocator stack testable in the CPU lane; not shipped in imp.
        src/memory/fake_backend.cpp
        tests/test_memory_backend.cpp
        tests/test_grow_rows.cpp
        tests/test_memory_allocators.cpp
        tests/test_memory_plan.cpp
        # Flex recurrent slots: plan split and the scheduler side (SSMState ledger: test_memory_allocators).
        tests/test_flex_slots.cpp
        tests/test_kv_growth_keep.cpp
        # Weight-upload reserve and the batch it fits (#2393, header-only memory/upload_reserve.h).
        tests/test_upload_reserve.cpp
        # PLE n-gram context from the token history (header-only, model/ngram_table.h).
        tests/test_ngram_context.cpp
        # Host-resident experts: auto max_batch_size 1, explicit batch warned (header-only).
        tests/test_expert_batch_policy.cpp
        # The KV-pool sizing arithmetic (#1251). Pure integers, so it belongs in
        # the lane CI runs — it used to be inline in engine_kv_cache_init.cpp,
        # unreachable without a GPU and a 22 GB checkpoint.
        tests/test_kv_residual_sizing.cpp
        # KV re-sizing at the measured library reserve (#2436), pure.
        tests/test_kv_replan.cpp
        # C-13: /metrics reads the per-step engine snapshot; a scrape never sees half a publish.
        tests/test_engine_metrics_snapshot.cpp
        tests/test_graph_slots.cpp
        # T5's engine-persistent half. The property that matters — freed exactly
        # once, never after a move — is ownership, not CUDA, so it belongs in the
        # lane CI actually runs.
        tests/test_host_pinned.cpp
        # DeviceOwned: one release per allocation through the family that produced it (I5).
        tests/test_device_owned.cpp
        # WeightOwned / WeightSet: weight blocks release through weights_free, once, on a named stream (I5).
        tests/test_weight_owned.cpp
        # LeakedStatic / StaticDeviceOwned: static owners release in the reset hook, never at exit.
        tests/test_leaked_static.cpp
        # ViewOrOwned: a StableSpan view or a DeviceOwned allocation, never both (I3 + I5).
        tests/test_view_or_owned.cpp
        # Weight-cache entries: owned buffers released once, a viewed slab slice never (I5).
        tests/test_weight_cache_entries.cpp
        # FP8 decode sidecar targets (gemm.fp8_attn_proj / fp8_ffn_proj) and their byte charge (B-141).
        tests/test_fp8_decode_sidecar.cpp
        # Decode-quality gate math: KL of two logit rows, argmax, p99 (runtime/decode_logits_diag.h).
        tests/test_decode_logits_diag.cpp
        # MoE routing result and MTP workspace: DeviceOwned owners, each buffer released once (I5).
        tests/test_routing_mtp_owners.cpp
        # HostTaskPool: load-time worker threads, every task runs before wait() returns.
        tests/test_host_task_pool.cpp
        # HostExpertTier: expert-unit LRU filled by pread from the mapped checkpoint (#2621).
        tests/test_host_expert_tier.cpp
        # Arena sizing arithmetic (A7 step 4b). Pure and Model-free via ExecShape,
        # so the numbers the T2 arena is reserved from are pinned in the lane CI
        # actually runs.
        tests/test_workspace_sizes.cpp
        # Per-expert F16 -> packed [ne, rows, cols] at load (src/model/expert_pack.h).
        tests/test_expert_pack.cpp
        # Persisted library-reserve measurement: a keyed text file whose number
        # decides how much VRAM the plan hands out, so its failure modes are
        # pinned in the lane CI actually runs.
        tests/test_library_reserve_cache.cpp
        tests/test_weight_snapshot.cpp
        tests/test_rope_override.cpp
        tests/test_mrope_config.cpp
        tests/test_image_placeholders.cpp
        tests/test_vision_prompt_layout.cpp
        tests/test_ngram_draft.cpp
    tests/test_mtp_presence.cpp
        # dispatch_mtp_head layout detection on synthetic name lists (Qwen4Exp 3101 names).
        tests/test_mtp_layout_dispatch.cpp
        # mtp_draft_step returns false on attention weights without a V buffer (#2288).
        tests/test_mtp_attn_guard.cpp
        tests/test_mtp_kv_slots.cpp
        tests/test_spec_gates.cpp
        tests/test_draft_tree.cpp
        tests/test_joint_econ.cpp
        tests/test_drafter_fit.cpp
        # gemm.dense_l2_prefetch: range list of the side-stream L2 prefetch.
        tests/test_l2_prefetch_ranges.cpp
        # Row 125: sampled constrained verify rows emit the eager tokens; constrainer snapshot / restore.
        tests/test_spec_masked_rows.cpp
        tests/test_constraint_snapshot.cpp
        # a cancel resets only a slot the id holds, never `id % cap` (cancel while queued).
        tests/test_recurrent_slot.cpp
        # One teardown list for finish and cancel: no id-keyed table keeps an entry (audit C-4).
        tests/test_request_tables.cpp
        # C-8: the decode lanes test one need bitset; every field combination lands on the old lanes.
        tests/test_lane_needs.cpp
        # C-6: what a request may ask of a load, a pure function of its forward (Inkling: no loop hooks).
        tests/test_engine_capabilities.cpp
        # The per-request speculation contract (depth + decline reason), the
        # batch_rr drafter predicate and the NVFP4 dequant-cap arithmetic. All
        # three decide something on a GPU path from pure inputs; CI has no GPU.
        tests/test_spec_request.cpp
        tests/test_suffix_draft.cpp
        tests/test_suffix_shadow.cpp
        tests/test_token_recycle_draft.cpp
        tests/test_routing_decision.cpp
        # select_dense_path: every dense GEMM ladder exit from its facts (B-109).
        tests/test_dense_gemm_decision.cpp
        tests/test_think_stop_logic.cpp
        tests/test_step_seed.cpp
        tests/test_stream_pipeline.cpp
        tests/test_npy_writer.cpp
        tests/test_vision_preprocess.cpp
        # JPEG decode == Pillow (libjpeg-turbo) bit for bit, fixtures in tests/fixtures/jpeg (#2381).
        tests/test_image_decode.cpp
        tests/test_mrope_positions.cpp
        # Qwen3-VL video: frame-pair patchify, layout, M-RoPE vs HF fixtures in tests/fixtures/qwen3vl_video.
        tests/test_qwen3vl_video.cpp
        # EVS video token pruning: retained count, stable mask, pruned layout and M-RoPE (host half).
        tests/test_video_evs.cpp
        tests/test_audio_features.cpp
        tests/test_gemma4_audio_load.cpp
        tests/test_mla.cpp
        # KDA host reference vs fla naive torch goldens (tests/refs/kda_golden.h).
        tests/test_kda_reference.cpp
        # Group-limited MoE top-k vs Ling-3.0 BailingMoeV3Gate goldens (tests/refs/moe_group_topk_golden.h).
        tests/test_moe_group_limit.cpp
        # Ling-3.0 bailing_hybrid: config parse and KDA tensor fusion without the checkpoint.
        tests/test_bailing_hybrid.cpp
        # Kimi-Linear: config parse, KDA tensor rename / fusion, NVFP4 q/k/v split, without the checkpoint.
        tests/test_kimi_linear.cpp
        tests/test_rope_scaling_factors.cpp
        tests/test_flint.cpp
        tests/test_muse_glimmer.cpp
        tests/test_weight_map_expert_gate.cpp
        tests/test_weight_map_modality_skips.cpp
        # Gemma-4 E-variants: PLE + KV-sharing config keys and tensor mapping (E4B config fixture).
        tests/test_gemma4_e_variant.cpp
        tests/test_internvl_lm_names.cpp
        tests/test_internvl_vision.cpp
        tests/test_internvl_preprocess.cpp
        tests/test_weight_map_out_norm_warn.cpp
        tests/test_mem_account_keyed.cpp
        tests/test_library_reserve_measurement.cpp
        tests/test_inkling_slot_table.cpp
        tests/test_inkling_kv_layout.cpp
        tests/test_inkling_slab_layout.cpp
        # B-111 S5: Inkling projections in the WeightRegistry, its LoRA targets.
        tests/test_inkling_registry.cpp
        tests/test_weight_page_release.cpp
        tests/test_checkpoint_limits.cpp
        tests/test_exit_codes.cpp
        # imp-cli exit status, bench averages, --stop filter, flag checks (AUDIT_UNCOVERED C-2..C-9).
        tests/test_cli_outcome.cpp
        # imp-quantize's tensor-selection rule. The tool is not otherwise
        # covered, and this is the part of it that has already shipped a broken
        # checkpoint (#1159), so it is compiled into the CPU lane directly.
        tools/imp-quantize/tensor_policy.cpp
        tests/test_quantize_policy.cpp
        # The 3-D expert stack -> per-expert 2-D split (gpt-oss, Gemma-4). A transposed or
        # mis-paired matrix quantizes into a checkpoint that loads, so the index arithmetic is
        # pinned on the CPU lane against the real shapes.
        tools/imp-quantize/expert_destack.cpp
        tests/test_quantize_expert_destack.cpp
        # FP8 quantization source read is host-only: bit-level decode is checked by the CPU lane,
        # not by inspecting a converted checkpoint where a wrong exponent bias/stride looks plausible.
        tools/imp-quantize/fp8_source.cpp
        tests/test_quantize_fp8_source.cpp
        # H-011: fp_bits.h vs the pre-merge fp16/bf16/E4M3 copies, bit for bit over every 8/16-bit input.
        tests/test_fp_bits_legacy_parity.cpp
        # The output-format rules. Every one of them is silent when wrong: a
        # reciprocal written the wrong way round, a fused group that does not
        # share a scale, a config.json with two quantization_config keys.
        tools/imp-quantize/checkpoint_out.cpp
        tools/imp-quantize/fp8_head.cpp
        tools/imp-quantize/recipe.cpp
        tests/test_quantize_recipe.cpp
        tests/test_quantize_checkpoint_out.cpp
        # Mixed NVFP4 + FP8 export units, budget pick, MIXED_PRECISION table (row 101).
        tools/imp-quantize/fp8_keep.cpp
        tests/test_quantize_fp8_keep.cpp
        # Q-3/Q-10/Q-12 (#3409): --out vs --model, a non-empty --out, --gptq-damp parsing.
        tools/imp-quantize/options.cpp
        tools/imp-quantize/usage.cpp
        tests/test_quantize_options.cpp
        # Table of which consumers share an activation, which producer absorbs 1/s, and whether a
        # norm carries a unit offset: a pure function, so the CPU lane holds it. Wrong here means a
        # checkpoint that loads but is a different model.
        tools/imp-quantize/awq_sites.cpp
        tests/test_awq_plan_sites.cpp
        # What the export cost, per tensor. The decode is checked against
        # hand-built format bytes: a report that reads zero everywhere looks
        # exactly like a perfect export.
        tools/imp-quantize/quant_report.cpp
        tests/test_quantize_report.cpp
        # Q-16: the host orchestration between shards and kernels (fused scales across shards, kept-tensor
        # folds, LFM2 pre-scale pairs, AWQ plan refusals). awq.cu only links search_group_scale; no launch here.
        tools/imp-quantize/act_prescale.cpp
        tools/imp-quantize/awq_plan.cpp
        tools/imp-quantize/awq.cu
        tools/imp-quantize/source_tensors.cpp
        tests/test_quantize_orchestration.cpp
        # Attention-family capability rules: the prefill dispatch and the
        # chunk clamp must answer 'can this head_dim skip the S-matrix' the
        # same way, or nothing bounds the chunk and cuBLAS aborts.
        tests/test_attention_dispatch_rules.cpp
        # D-6: a small-M producer stamp retires when its buffer is viewed; prenorm consumers adopt it.
        tests/test_smallm_xq_tag.cpp
        # D-6 rest: prenorm / norm-fold stamps retire on a view of their buffer; a block entry carries them.
        tests/test_buffer_stamp.cpp
        # B-108: the uncached GEMM fallback throws at each exit that cannot write the output
        # (no kernel launches on these arms, so the CPU lane holds it).
        tests/test_gemm_fallback_fails_loud.cpp
        # B-108: the 5 Inkling kernel shape guards throw before any launch.
        tests/test_inkling_guards_fail_loud.cpp
        # B-114: the per-forward GEMM mode travels in GemmContext, not in executor members.
        tests/test_gemm_mode.cpp
        # B-112: one LM-head route for serving, perplexity, prompt logprobs and the draft argmax head.
        tests/test_lm_head_route.cpp
        # B-110: a handle's cache entries are bound once; Phase 4 refuses a tier without its entry.
        tests/test_weight_tier_entries.cpp
        # B-115: the split-K reduce's Q8_1 epilogue is a per-call argument, taken once per call.
        tests/test_paged_q8_epilogue.cpp
        # B-133: launcher argument structs (GDN / SSM scans, RoPE, sparse select, APA paged; field count, defaults).
        tests/test_launcher_args.cpp
        # FP8 FMHA tile selector: every (Bq, head_dim) it can return has a kernel instance (#2195).
        # FP16 FMHA tile selector: same invariant for fmha_sm120_prefill (#2243).
        tests/test_fmha_sm120_tile_select.cpp
        # B-133: the cuBLASLt launchers take LtGemmArgs / LtGemmBatchedArgs; lt_gemm_ex = batch 1.
        tests/test_gemm_lt_args.cpp
        # KV host spill tier slot bookkeeping (#2203); the byte round trip is in test-kv.
        tests/test_kv_host_spill.cpp
        # The serving metadata pool's byte layout (invariant I2): every region
        # 256-aligned, disjoint and inside the one allocation the paths share.
        tests/test_serving_metadata_layout.cpp
        # upload_weight's one traits-templated staging path vs the per-format uploaders it
        # replaced (#2212): host bytes, alloc/copy/free order, result tensor, on a fake device.
        tests/test_weight_upload_staging.cpp
        # Host-only suites that lived in GPU modules (TEST_SUITE_AUDIT P6): JSON FSM (#1067),
        # preamble gate, NVFP4 scale validation, sparse prefill geometry, VRAM budget arithmetic
        # (#874), MTP upload budget (#1494). RegexNfaTest (#497) and GemmStrategy joined
        # test_regex_constrain.cpp and test_gemm_kernel_registry_link.cpp.
        tests/test_json_constrain_host.cpp
        tests/test_call_or_answer.cpp
        tests/test_nvfp4_scale_validate.cpp
        tests/test_sparse_prefill_geometry.cpp
        tests/test_vram_budget_reserve_host.cpp
        tests/test_mtp_upload_budget.cpp
    )
    if(IMP_BUILD_SERVER)
        # Anthropic /v1/messages transform tests reuse anthropic.cpp (json-only deps).
        # test_sse_stream_utils.cpp covers SSE chunk envelopes + reasoning/channel splits in
        # tools/imp-server/utils.cpp (#557).
        target_sources(test-core PRIVATE
            tests/test_anthropic_effort.cpp
            tests/test_anthropic_transform.cpp
            tests/test_anthropic_usage.cpp
            tests/test_assistant_prefill_transform.cpp
            tests/test_responses_transform.cpp
            tests/test_responses_store.cpp
            tests/test_spec_usage.cpp  # includes handlers_internal.h -> httplib.h
            tests/test_request_timing_log.cpp
            tests/test_sse_stream_utils.cpp
            tests/test_logprobs_shapes.cpp
            tests/test_phrase_ban.cpp
            tests/test_token_extras.cpp
            tests/test_prompt_logprobs.cpp
            tests/test_tool_call.cpp
            tests/test_tool_call_glm.cpp
        tests/test_regex_constrain.cpp
            tests/test_tool_stream_filter.cpp
            tests/test_tool_call_dialect_golden.cpp
            tests/test_tool_call_dialect_registry.cpp
            tests/test_tool_call_xml_params.cpp
            tests/test_muse_reply.cpp
            tests/test_muse_server.cpp
            tests/test_muse_think.cpp
            tests/test_output_markers.cpp
            tests/test_reasoning_reconcile.cpp
            tests/test_stream_reasoning_split.cpp
            tests/test_completion_text.cpp
            tests/test_server_auth.cpp
            # The request `model` field is a name, never a path (AUDIT_ARCH_2026
            # F2-1): the two pure policy functions behind find_model_path().
            tests/test_model_name_policy.cpp
            tests/test_model_context.cpp
            tests/test_tracing.cpp
            tests/test_server_request_limits.cpp
            # A streamed KV-capacity refusal = the non-stream 503, a later drop = an error frame.
            tests/test_stream_refusal.cpp
            # C-2: swap/suspend waits for in-flight handlers, load epoch at submit.
            tests/test_model_lifetime_gate.cpp
            # C-2/C-3 at the call sites: swap/suspend under a lease, channel ids across a swap.
            tests/test_model_swap_state.cpp
            # Admission-time rejection of unenforceable constraints (#1256). The
            # alias coverage is the part that rots: a new spelling in the
            # parameter parser without a line here is a validation bypass.
            tests/test_constraint_validation.cpp
            # C-6: a feature the load's forward lacks = 400 on every chat dialect.
            tests/test_capability_refusal.cpp
            tests/test_server_json_key_order.cpp
            tests/test_server_vision_inline.cpp
            tests/test_audio_mix_policy.cpp
            # B-177: Gemma-4 picture prompt vs HF Gemma4Processor text (fixture, toy vocabulary).
            tests/test_gemma4v_template_prompt.cpp
            tests/test_tool_result_images.cpp
            tests/test_server_args.cpp
            # SSRF destination classifier (#1610). Pure address arithmetic plus
            # getaddrinfo on literals, so it belongs in the CPU lane, which is
            # the only lane CI runs.
            tests/test_image_fetch.cpp
            # hf:// fetcher (#2200) against an in-process httplib mock hub on 127.0.0.1.
            tests/test_hf_fetch.cpp
            # json_object grammar FSM battery: CPU lane, FSM is CUDA-free without init().
            # Listed unconditionally (not inside the IMP_BUILD_SERVER block) so -DIMP_BUILD_SERVER=OFF
            # (make asan) still compiles test-core, even though both files use nlohmann as oracle.
            tests/test_json_constrain_property.cpp
            tests/test_json_string_escapes.cpp
            tests/test_schema_constrain_property.cpp
            tests/test_schema_keywords.cpp
            tests/test_json_number_bounds.cpp
            # Only this target needs server sources (tool_call.h pulls nlohmann); the other five stay
            # unconditional below so make asan (-DIMP_BUILD_SERVER=OFF) still runs them.
            fuzz/fuzz_tool_stream.cpp
            tests/test_base64.cpp
            # Request-field parsing golden, every dialect through its real parse path (#2461).
            tests/test_sampling_params_golden.cpp
            # Top-level request fields a route never reads, checked against the golden above.
            tests/test_ignored_body_keys.cpp
            # CLI and server sampling defaults agree per arch (#2462).
            tests/test_sampling_defaults_parity.cpp
            # POST /v1/requests/{id}/end_thinking id registry on a never-started BatchingEngine (#2420).
            tests/test_end_thinking.cpp
            tests/test_prefill_wait.cpp)
        target_include_directories(test-core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/imp-server
                                                     ${CMAKE_CURRENT_SOURCE_DIR}/tools)
        # Server TUs come from the shared OBJECT libraries (#2498).
        target_link_libraries(test-core PRIVATE imp_server_core imp_server_engine
                                                nlohmann_json::nlohmann_json httplib::httplib)
        set_source_files_properties(fuzz/fuzz_tool_stream.cpp
            PROPERTIES COMPILE_DEFINITIONS "IMP_FUZZ_NO_ENTRY")
        target_compile_definitions(test-core PRIVATE IMP_FUZZ_HAVE_TOOL_STREAM)
    endif()
    target_include_directories(test-core PRIVATE ${IMP_FUZZ_INCLUDE_DIR})
    # test_config_bindings.cpp: one IMP_CONFIG_KEY line per imp.conf.reference key.
    include(config_key_table)
    target_include_directories(test-core PRIVATE ${IMP_CONFIG_KEY_TABLE_DIR})
    # test_stream_pipeline.cpp includes the self-contained pure header
    # tools/imp-server/stream_pipeline.h (no httplib/json deps).
    target_include_directories(test-core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/imp-server
                                                 ${CMAKE_CURRENT_SOURCE_DIR}/tools)

    imp_add_test_module(test-text SOURCES
        tests/test_tokenizer.cpp
        tests/test_tokenizer_metaspace.cpp
        tests/test_tokenizer_llama_bpe.cpp
        tests/test_tokenizer_pretok_json.cpp
        tests/test_tokenizer_tiktoken.cpp
        tests/test_tokenizer_robustness.cpp
        tests/test_tokenizer_adversarial.cpp
        tests/test_chat_template.cpp
        tests/test_chat_template_continue.cpp
        tests/test_chat_data_marks.cpp
        tests/test_transcript_ids.cpp
        tests/test_banned_tokens.cpp
        tests/test_gpt_oss_harmony_golden.cpp
        tests/test_qwen38_chat_template.cpp
        # Qwen4-35B-A3B on QWEN4_EXP: registration, config dims, tokenizer-compat/, effort + kwargs.
        tests/test_qwen4_moe.cpp
        tests/test_ling3_chat_template.cpp
        tests/test_kimi_chat_template.cpp
        tests/test_inkling_chat_template.cpp
        tests/test_muse_glimmer_text.cpp
        # Muse Glimmer 1.5 vision: config, tensors, patch grid, preprocessing, prompt (no checkpoint).
        tests/test_muse_vision_load.cpp
        tests/test_inkling_draft_policy.cpp
        tests/test_jinja.cpp
        tests/test_jinja_undefined.cpp
        tests/test_jinja_parity.cpp
        tests/test_chat_template_goldens.cpp
    )
    # test_jinja_parity.cpp reads its fixtures with ordered_json (dict key order is under test).
    target_link_libraries(test-text PRIVATE nlohmann_json::nlohmann_json)

    imp_add_test_module(test-compute GPU SOURCES
        tests/test_verify_rows_moe.cu
        tests/test_gemm_lt_ex.cpp
        tests/test_looped_kernels.cpp
        tests/test_lora_rows.cpp
        tests/test_cuda_fault_signal.cu
        tests/test_shortconv.cpp
        tests/test_verify_rows_hc.cu
        tests/test_inkling_parity.cpp
        tests/test_inkling_cross_slot.cpp
        tests/test_inkling_slot_batch.cu
        tests/test_inkling_phrase_rewind.cpp
        tests/test_inkling_draft.cpp
        tests/test_inkling_kernels.cpp
        tests/test_inkling_lora.cpp
        tests/test_inkling_attn_paged.cpp
        # D-14: the drafters' norm + RoPE and fp32-in RMSNorm are one kernel each (equal bits per arm).
        tests/test_drafter_norm_primitives.cu
        tests/test_inkling_quality.cpp
        tests/test_swiglu_quantize_sfatom.cpp
        tests/test_nvfp4_tile_swiglu_quant.cu
        tests/test_moe_topk_warp.cu
        tests/test_moe_gate_topk_fused.cu
        tests/test_nvfp4_moe_decode_pair.cu
        tests/test_ffn_graph_cache_gpu.cpp
        tests/test_rope.cpp
        # The fused QK-norm + RoPE decode kernel (#1957) had no test reference
        # at all: nothing in the tree named qknorm_rope_fused.
        tests/test_qknorm_rope_fused.cpp
        tests/test_mrope.cpp
        tests/test_gpt_oss_yarn_ref.cpp
        tests/test_layernorm.cpp
        tests/test_fp32_residual_norm.cu
        tests/test_mla_kernels.cpp
        tests/test_mla_latent.cpp
        tests/test_activation.cpp
        tests/test_embedding.cpp
        tests/test_gemm.cpp
        tests/test_gated_residual_decode.cpp
        tests/test_gemm_capture_fp16_sm120.cpp
        tests/test_gemm_capture_probe.cpp
        tests/test_gemm_f16_narrow_smallm.cpp
        tests/test_gemm_f16_narrow_prefill.cpp
        tests/test_moe_router_fused.cpp
        tests/test_moe_router_decode.cpp
        tests/test_topk_gating_warp.cpp
        tests/test_rmsnorm_quantize_q8_1.cu
        tests/test_expert_cache_route.cu
        tests/test_gemm_f16_tile.cu
        tests/test_gemm_q6k_f16_tile.cu
        tests/test_gemm_mxfp4_f16_tile.cu
        tests/test_gemm_mxfp8_f16_tile.cu
        tests/test_gemm_nvfp4_f16_tile.cu
        tests/test_gemm_q45k_f16_tile.cu
        tests/test_gemv_dp4a_multi.cpp
        tests/test_gemm_dp4a.cpp
        tests/test_gemm_kernel_registry.cpp
        tests/test_nvfp4_prompt_streamk.cpp
        tests/test_gemm_draft_pins.cpp
        tests/test_fp8_gemm.cpp
        tests/test_fp8_proj_stream.cpp
        tests/test_mmvq.cpp
        tests/test_softmax.cpp
        tests/test_sampling.cu
        tests/test_sampling_advanced.cu
        tests/test_sampling_verify_rows.cpp
        tests/test_sampling_topk_radix.cu
        tests/test_penalty_hist_append.cpp
        tests/test_rowwise_topm.cpp
        tests/test_prompt_logprobs_rows.cpp
        tests/test_executor_kernels.cu
        tests/test_hadamard.cpp
    )

    imp_add_test_module(test-attention GPU SOURCES
        tests/test_attention_fmha_sm120.cpp
        tests/test_attention_fmha_hd512.cpp
        tests/test_attention_fa2_hd512.cpp
        tests/test_attention_crosspath.cpp
        tests/test_gpt_oss_sinks_ref.cu
        tests/test_fmha_fp8.cpp
        tests/test_attention_ra2.cu
        tests/test_paged_attention.cpp
        tests/test_paged_attention_tree.cpp
        tests/test_paged_attention_shared_rows.cpp
        tests/test_attention_paged_oracle.cpp
        tests/test_qsa_indexer.cpp
        tests/test_attention_paged_reduce.cpp
        tests/test_attention_chunked.cu
        tests/test_fa2_kv_window.cpp
        # FA2 width 80 (vision head_dim 72 padded), f32_acc, both tile bands vs fp64.
        tests/test_fa2_hd80_vision.cpp
        tests/test_sparse_attn_select.cpp
        tests/test_sparse_prefill.cpp
    )

    imp_add_test_module(test-quant GPU SOURCES
        tests/test_quant.cpp
        tests/test_quant_integration.cpp
        tests/test_dequant_awq_gpu.cpp
        tests/test_dequant_gptq_gpu.cpp
        tests/test_gguf_dequant_ref.cpp
        tests/test_gpt_oss_mxfp4_convert_ref.cpp
        tests/test_nvfp4_quant_ref.cpp
        tests/test_nvfp4_quant_hw.cpp
        tests/test_nvfp4_compressed_tensors_ref.cpp
        tests/test_nvfp4_outlier_ref.cpp
        tests/test_nvfp4_gemv_kpar_loop.cpp
        tests/test_nvfp4_gemm_batched.cpp
        tests/test_lm_head_draft_rows.cu
        tests/test_lm_head_screen.cu
        tests/test_gemv_fp8_rows.cu
        tests/test_verify_rows_gdn.cu
        tests/test_nvfp4_gemv_gemma3_dims.cpp
        tests/test_nvfp4_norm_fold.cpp
        tests/test_nvfp4_gemv_gdn_input.cpp
        tests/test_fp8_gemv_fold.cpp
        tests/test_nvfp4_gemm_graph_capture.cpp
        # tests/test_turboquant.cu removed (TurboQuant retired Phase 5, 2026-05-17)
        tests/test_grouped_nvfp4_args.cu
        tests/test_gemm_grouped_nvfp4_tile.cu
        tests/test_gemm_grouped_nvfp4_decode.cu
        tests/test_grouped_nvfp4_ref.cpp
        tests/test_nvfp4_gemm_alpha.cu
        tests/test_mxfp8_gemm.cpp
        tests/test_nvfp4_smallm.cpp
        tests/test_nvfp4_smallm_v2.cpp
        tests/test_nvfp4_smallm_ws.cpp
        tests/test_nvfp4_static_act_scale.cpp
        tests/test_nvfp4_merged_scale_spread.cpp
        tests/test_nvfp4_batched_smallm_equiv.cpp
        tests/test_nvfp4_gemm_tile.cu
        tests/test_gemm_mxfp8_tile.cu
        tests/test_gemm_fp8_tile.cpp
        tests/test_fp8_gemm_smallm.cpp
        tests/test_fp8_act_rows.cpp
        tests/test_gemm_mxfp4_tile.cu
        tests/test_quantize_fp16_nvfp4_moe_native.cpp
        tests/test_prefill_row_invariance.cpp
        # Export round trip: quantize like the exporter, decode by the format's own rule, bound the
        # error. Needs the real kernel (not the CPU lane); fold algebra is covered by the AWQ
        # calibration tests in test-core.
        tests/test_quantize_nvfp4_roundtrip.cpp
        tools/imp-quantize/checkpoint_out.cpp
        tools/imp-quantize/quant_report.cpp
        tests/test_mxf4nvf4_qkt_validate.cpp
        tests/test_mmq_q8_imma.cpp
        tests/test_q8_planes_only.cpp
        tests/test_mmq_q8_imma_q5k.cpp
        tests/test_mmq_q8_imma_q4k_moe.cpp
        tests/test_mmq_q8_imma_q6k.cpp
        tests/test_mmq_imma_gguf_smallm.cpp
        tests/test_mmq_q8_imma_reuse.cpp
        tests/test_mmq_q8_imma_tail.cpp
        tests/test_weight_dispatch.cpp
    )
    # Probe, microbench and reference TUs: callers only in test-quant, 0 in src/ or tools/.
    # Compiled like libimp (static, PIC, no -rdc); never part of libimp or a shipped binary.
    add_library(imp_test_kernels STATIC
        tests/bench/attention_mxf4nvf4_probe.cu
        src/compute/nvfp4_quant_hw.cu
        src/compute/nvfp4_quant_ref.cu
        tests/bench/mxf4nvf4_mma_bench.cu
        tests/bench/mma_peak_saturated.cu
        tests/bench/mxf4nvf4_mma_variants_bench.cu
        tests/bench/fp4_pv_bench.cu
        src/compute/mxf4nvf4_qkt_validate.cu
        tests/bench/tma_block_scale_bench.cu
        tests/bench/fmha_v_load_bench.cu
    )
    target_include_directories(imp_test_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(imp_test_kernels PUBLIC imp PRIVATE imp_warnings)
    set_target_properties(imp_test_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(test-quant PRIVATE imp_test_kernels)
    # GPTQ (row 101): imp-quantize's kernel against a synthetic Hessian, needs the GPU.
    target_sources(test-quant PRIVATE tools/imp-quantize/gptq.cu tests/test_gptq_nvfp4.cpp)
    target_include_directories(test-quant PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/imp-quantize)

    imp_add_test_module(test-kv GPU SOURCES
        tests/test_fp8_kv_cache.cpp
        tests/test_kv_cache_write.cu
        tests/test_kv_gather.cu
        tests/test_fp8_kv_static_scale.cu
        tests/test_kv_block_copy.cpp
        tests/test_kv_host_spill_gpu.cpp
        tests/test_vmm_backend.cpp
        tests/test_touch_audit.cpp
        tests/test_device_alloc_all.cpp
        tests/test_capture_abort.cu
        tests/test_stop_id_scan.cu
        tests/test_prefix_cache_equiv.cpp
        tests/test_kv_cache_gpu.cpp
        tests/test_kv_row_move.cpp
        tests/test_kv_swa_snapshot_race_gpu.cpp
        tests/test_kv_cache_grow_admission_gpu.cpp
        tests/test_kv_window_growth_gpu.cpp
        tests/test_recurrent_snapshot_store.cpp
        tests/test_vram_query.cpp
    )

    imp_add_test_module(test-moe-gdn GPU SOURCES
        tests/test_moe.cu
        tests/test_moe_route_quant.cu
        tests/test_gpt_oss_moe_fused_bias.cpp
        tests/test_moe_post_fused.cpp
        tests/test_moe_executor.cpp
        tests/test_expert_cache.cpp
        tests/test_activation_calibrator_experts.cpp
        tests/test_gdn.cpp
        tests/test_gdn_batched.cpp
        tests/test_gdn_ragged_riders.cpp
        tests/test_gdn_gated_norm.cpp
        tests/test_kda.cpp
        tests/test_moe_group_topk.cpp
        tests/test_ple_batched.cpp
        tests/test_gdn_verify_snapshot.cpp
        tests/test_gdn_verify_two_drafts.cpp
        tests/test_mtp_feed_batch.cpp
        tests/test_mtp_body_nvfp4.cpp
        tests/test_ssm.cpp
        tests/test_ssm_scan_reg.cpp
        tests/test_ssm_conv_decode_silu.cpp
        tests/test_ssm_scan_ssd.cpp
        tests/test_ssm_conv_split.cpp
        tests/test_ssm_conv_tile.cpp
        tests/test_ssm_batched_decode.cpp
        tests/test_ssm_group_rmsnorm.cpp
        tests/test_json_constrain.cu
        tests/test_schema_constrain.cpp
        tests/test_tool_call_constrain.cpp
        tests/test_grammar_regex_mask.cpp
        # Row 125: last_mask_allows = the kernel verdict, snapshot / restore = the same mask row.
        tests/test_constraint_mask_verdict.cpp
    )

    imp_add_test_module(test-e2e WITH_STUB GPU SOURCES
        tests/test_forward_pass.cpp
        tests/test_engine_integration.cpp
        tests/test_prefill_ragged.cpp
        tests/test_e2e.cpp
        tests/test_e2e_models.cpp
        tests/test_e2e_greedy_lock.cpp
        tests/test_e2e_ling3.cpp
        # Gemma-4 E4B greedy vs the HF fp32 reference (env-gated: model + reference dir).
        tests/test_e2e_gemma4_e4b.cpp
        tests/test_continuous_batching.cpp
        tests/test_scheduler.cpp
        tests/test_scheduler_embedding_prefix.cpp
        tests/test_scheduler_prefix_bypass.cpp
        tests/test_scheduler_kv_decode.cpp
        tests/test_tokenizer_compat.cpp
        tests/test_tokenizer_qwen38.cpp
        # Kimi tiktoken vs HF (env-gated: IMP_TEST_MODEL_KIMI = dir with tiktoken.model).
        tests/test_tokenizer_kimi.cpp
        # /v1/decide + /v1/score boundary guard on a real tokenizer.json (no GPU, model file).
        tests/test_candidate_tokens.cpp
        tests/test_fim_tokenizer.cpp
        tests/test_real_checkpoints.cpp
        tests/test_degeneration.cpp
        tests/test_quant_pipeline.cpp
        tests/test_weight_registry_preservation.cpp
        tests/test_vram_budget_reserve.cpp
        tests/test_e2e_llm_compressor.cpp
        tests/test_chunked_prefill.cpp
        tests/test_nvfp4_prefill_cache_knob.cpp
        tests/test_gguf_dead_weight_forms.cpp
        tests/test_q8_drop_source_e2e.cpp
        tests/test_vram_ledger_e2e.cpp
        tests/test_spec_capture_fidelity.cpp
        tests/test_dspark_drafter.cpp
        # MTP must not change greedy output. The fidelity test above gates the
        # captured graph, not the speculation; this gates the accept path.
        tests/test_mtp_greedy_identity.cpp
        tests/test_encoder_embed.cpp
        tests/test_api_generate.cpp
        tests/test_engine_relaunch.cpp
        tests/test_serving_signals.cpp
        tests/test_batching_engine_fault.cu
        tests/test_suspend_resume.cpp
        tests/test_warm_cache.cpp
        tests/test_lora.cpp
        tests/test_prefix_cache_e2e.cpp
        # #2257: prompt_logprobs chunk logits released after the pass (IMP_TEST_MODEL).
        tests/test_prompt_logprobs_e2e.cpp
        # Chained recurrent restores: 30 growing turns against a cold prefill of
        # the same prompt, compared on the state slab rather than on tokens.
        tests/test_hybrid_restore_chain.cpp
        # Engine-level batch invariance of the batched GDN decode: eight rows vs solo, greedy.
        tests/test_hybrid_batched_decode.cpp
        # Qwen4-35B-A3B decode pipeline vs per-step, 1 and 4 rows, greedy (IMP_TEST_MODEL_QWEN4).
        tests/test_qwen4_pipeline_parity.cpp
        # Engine::cancel_request on a real checkpoint: audit C-1 (GDN slot), C-4 (tables), C-5 (burst).
        tests/test_cancel_lifecycle.cpp
        # #2198 shared scoring: rows restoring one recurrent snapshot in one ragged forward.
        tests/test_hybrid_shared_score.cpp
        # Row-batched sampler keeps each row's own banned list through the penalty stash (#2019).
        tests/test_sampler_row_bans.cpp
        tests/test_batch_invariance.cpp
        # Decode-graph buckets on a GDN hybrid: one captured graph per batch size, two paths to the
        # recurrent slot (captured scalar at n==1, device slot table at n>1). Covers capture+replay of
        # bucket i against bucket 1 on a recurrent model.
        tests/test_gdn_graph_buckets.cpp
        tests/test_determinism_e2e.cpp
        tests/test_deepstack_inject.cpp
        tests/test_video_evs_kernels.cpp
        tests/test_vision_chunk_offset.cpp
        tests/test_vision_golden.cpp
        tests/test_qwen3vl_encoder.cpp
        tests/test_internvl_encoder.cpp
        tests/test_qwen3vl_pipeline.cpp
        # Batched decode graphs honour the M-RoPE continuation delta (Qwen3-VL).
        tests/test_mrope_decode_graph.cpp
        # Gemma-4-26B-A4B SafeTensors vision tower vs HF fp32 (tests/fixtures/gemma4v).
        tests/test_gemma4v_vision.cpp
        # Muse Glimmer 1.5 vision tower vs the FP32 CPU reference (tests/fixtures/muse_vision).
        tests/test_muse_vision.cpp
        tests/test_gemma4_audio_encoder.cpp
    )

    # test_batching_engine_fault.cu drives the server BatchingEngine
    # (tools/imp-server/batching_engine.cpp, no httplib or json dependency).
    target_link_libraries(test-e2e PRIVATE imp_server_engine)
    # Qwen4Exp MTP draft step vs the numpy reference of the vLLM math (tests/fixtures). Reads
    # safetensors headers with nlohmann, which only the server build fetches. The B-177 Gemma-4 prompt
    # ids vs HF on the real tokenizer read their fixture with it too, as do the Qwen4 chat ids vs
    # encoding_qwen4.py (IMP_TEST_MODEL_QWEN4).
    if(TARGET nlohmann_json::nlohmann_json)
        target_sources(test-e2e PRIVATE tests/test_mtp_qwen4exp_reference.cpp
                                        tests/test_gemma4v_prompt_tokens.cpp
                                        tests/test_qwen4_chat_parity.cpp)
        target_link_libraries(test-e2e PRIVATE nlohmann_json::nlohmann_json)
    endif()

    # Timing, probe and bandwidth-floor cases (TEST_SUITE_AUDIT P1, P2): built with every other
    # module, run by make test-bench (and make test-perf), not by imp-tests or make test-gpu.
    imp_add_test_module(test-bench GPU SOURCES
        tests/test_mxf4nvf4_probe.cpp
        tests/test_mxf4nvf4_mma_bench.cpp
        tests/test_mma_peak_saturated.cpp
        tests/test_mxf4nvf4_mma_variants_bench.cpp
        tests/test_fp4_pv_bench.cpp
        tests/test_tma_block_scale_bench.cpp
        tests/test_fmha_v_load_bench.cpp
        tests/test_gemv_hot_cold_bench.cu
        tests/bench/test_attention_fmha_hd512_bench.cpp
        tests/bench/test_attention_paged_oracle_bench.cpp
        tests/bench/test_paged_shared_rows_bench.cpp
        tests/bench/test_fmha_fp8_bench.cpp
        tests/bench/test_fp8_gemm_bench.cu
        tests/bench/test_fp8_gemm_smallm_bench.cpp
        tests/bench/test_fp8_proj_stream_bench.cpp
        tests/bench/test_gemm_capture_fp16_sm120_bench.cpp
        tests/bench/test_gemm_f16_narrow_prefill_bench.cpp
        tests/bench/test_gemm_f16_narrow_smallm_bench.cpp
        tests/bench/test_gemm_f16_tile_bench.cu
        tests/bench/test_gemm_fp8_tile_bench.cpp
        tests/bench/test_gemm_grouped_nvfp4_decode_bench.cu
        tests/bench/test_gemm_grouped_nvfp4_tile_bench.cu
        tests/bench/test_gemm_mxfp4_f16_tile_bench.cu
        tests/bench/test_gemm_mxfp8_tile_bench.cu
        tests/bench/test_gemm_nvfp4_f16_tile_bench.cu
        tests/bench/test_gemm_q45k_f16_tile_bench.cu
        tests/bench/test_gemm_q6k_f16_tile_bench.cu
        tests/bench/test_i8b32_proj_bench.cu
        tests/bench/test_inkling_attn_paged_bench.cpp
        tests/bench/test_inkling_kernels_bench.cpp
        tests/bench/test_inkling_rows_bench.cpp
        tests/bench/test_mmq_q8_imma_tail_bench.cpp
        tests/bench/test_moe_router_fused_bench.cpp
        tests/bench/test_nvfp4_batched_smallm_equiv_bench.cpp
        tests/bench/test_nvfp4_gemm_tile_bench.cu
        tests/bench/test_nvfp4_smallm_bench.cpp
        tests/bench/test_nvfp4_smallm_v2_bench.cu
        tests/bench/test_nvfp4_smallm_ws_bench.cpp
    )
    target_link_libraries(test-bench PRIVATE imp_test_kernels)

    set(IMP_TEST_BINARIES
        test-core test-text test-compute test-attention
        test-quant test-kv test-moe-gdn test-e2e
    )

    # ctest -L unit/gpu/perf: source of truth for the CPU/GPU test split.
    # gtest filter (_unit_e2e_filter) applies only to test-e2e (mixed stub+CUDA E2E in one binary);
    # guard_e2e_lane_split asserts it resolves to the expected CPU-only set. Keep verify.sh's copy in sync.
    set(_unit_e2e_filter "BatchBuilderTest.*:SchedulerTest.*:RequestTest.*:EndToEndTest.*:StoragePlanner.*:WeightRegistryPreservation.*:StubModelTest.LoadStubModel:StubModelTest.TokenizeStub")

    # Each lane writes a GTest JSON report; guard_unit_skips fails on any skipped test in it.
    # Unit lane has zero skips by design: GPU/model-dependent tests live in test-kv or test-e2e
    # outside the filter.
    set(_gtest_reports "${CMAKE_CURRENT_BINARY_DIR}/gtest-reports")
    add_test(NAME unit_core       COMMAND test-core "--gtest_output=json:${_gtest_reports}/unit_core.json")
    add_test(NAME unit_text       COMMAND test-text "--gtest_output=json:${_gtest_reports}/unit_text.json")
    add_test(NAME unit_e2e_subset COMMAND test-e2e "--gtest_filter=${_unit_e2e_filter}"
                                                   "--gtest_output=json:${_gtest_reports}/unit_e2e_subset.json")
    add_test(NAME guard_e2e_lane_split
        COMMAND ${CMAKE_COMMAND} -E env
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_e2e_lane_split.sh
                $<TARGET_FILE:test-e2e> "${_unit_e2e_filter}")

    # DetEvalE2ETest is value-parameterised over model env vars (#1299); names carry an
    # instantiation prefix + model label. Asserts the `*DetEvalE2ETest*` filter still resolves and
    # covers every model row (CPU-lane: listing tests runs no bodies). Keep in sync with test-e2e.
    set(_det_e2e_filter "*DetEvalE2ETest*")
    add_test(NAME guard_det_suite_filter
        COMMAND ${CMAKE_COMMAND} -E env
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_det_suite_filter.sh
                $<TARGET_FILE:test-e2e> "${_det_e2e_filter}")

    # #1632: a seventh cancel path that frees KV without releasing the
    # recurrent slot is valid C++ and silent at runtime on dense models, so the
    # guard is a grep rather than a type.
    add_test(NAME guard_cancel_teardown
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_cancel_teardown.sh
                ${CMAKE_CURRENT_SOURCE_DIR})

    # #1586: a gtest filter matching nothing is a gtest success. Reads the filter out of verify.sh
    # (not a copy) and asserts it still matches; skips when imp-tests cannot run.
    add_test(NAME guard_verify_filter
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_verify_filter.sh
                ${CMAKE_CURRENT_BINARY_DIR}/imp-tests ${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify.sh)

    # The pre-commit hook runs the FULL GPU suite, so its path filter decides
    # minutes of a shared card per commit - and CI has no GPU runner, so a C++
    # change that slips past it is gated nowhere. Pins both directions.
    add_test(NAME guard_precommit_filter
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_precommit_filter.sh
                ${CMAKE_CURRENT_SOURCE_DIR})

    # AUDIT_ARCH_2026 I-7: every --gtest_filter literal in the Makefile must match a test in the
    # binary the same line names. Same fail-open shape as guard_verify_filter.
    add_test(NAME guard_makefile_filters
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_makefile_filters.sh
                ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/Makefile)

    # verify.sh's literal copy of _unit_e2e_filter above must stay byte-identical
    # (AUDIT_ARCH_2026 I-3: it drifted for nine days and every full `make verify`
    # was red). Pure text diff, no binary.
    add_test(NAME guard_lane_filter_copy
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_lane_filter_copy.sh
                ${CMAKE_CURRENT_SOURCE_DIR})

    # Pins the degeneration thresholds in scripts/degen_verdict.sh against known token streams.
    # No GPU: the verdict is a pure function of the stream.
    add_test(NAME guard_degen_thresholds
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_degen_thresholds.sh
                ${CMAKE_CURRENT_SOURCE_DIR})

    # Batch>1 speculation gating at two call sites (scheduler round-robin, #1003 pipeline yield)
    # must ask "is there a draft source", not speculative.ngram (the key the MTP recipe sets false).
    # Source-reading script, not a gtest body: shipped binaries run without the tree.
    add_test(NAME guard_spec_rr_wiring
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_spec_rr_wiring.sh
                ${CMAKE_CURRENT_SOURCE_DIR})

    # No skipped test in the three lanes above. DEPENDS only orders: a lane
    # that crashed leaves its previous report behind, and is red on its own.
    add_test(NAME guard_unit_skips
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_unit_skips.py ${_gtest_reports})
    set_tests_properties(guard_unit_skips PROPERTIES DEPENDS "unit_core;unit_text;unit_e2e_subset")

    set_tests_properties(unit_core unit_text unit_e2e_subset guard_e2e_lane_split
                         guard_det_suite_filter guard_cancel_teardown
                         guard_verify_filter guard_precommit_filter guard_unit_skips
                         guard_makefile_filters guard_lane_filter_copy
                         guard_degen_thresholds guard_spec_rr_wiring
        PROPERTIES LABELS "unit")

    add_test(NAME gpu_compute   COMMAND test-compute)
    add_test(NAME gpu_attention COMMAND test-attention)
    add_test(NAME gpu_quant     COMMAND test-quant)
    add_test(NAME gpu_kv        COMMAND test-kv)
    add_test(NAME gpu_moe_gdn   COMMAND test-moe-gdn)
    add_test(NAME gpu_e2e       COMMAND test-e2e "--gtest_filter=-${_unit_e2e_filter}")
    set_tests_properties(gpu_compute gpu_attention gpu_quant gpu_kv gpu_moe_gdn gpu_e2e
        PROPERTIES LABELS "gpu")

    # The timing cases live in their own module; the old *Perf*:*Bench*:*Throughput* filter over
    # four modules matched 0 cases in test-e2e and 12 DISABLED_ ones elsewhere.
    add_test(NAME perf_bench COMMAND test-bench)
    set_tests_properties(perf_bench PROPERTIES LABELS "perf")

    # Shell wrappers for the Docker runtime image (no CTestTestfile.cmake there), running the
    # same partitions ctest -L would. On a host build prefer ctest -L unit|gpu|perf.

    # imp-tests: run all GTest binaries sequentially. Matches `ctest` (no label).
    file(WRITE ${CMAKE_BINARY_DIR}/imp-tests
"#!/bin/sh
DIR=$(cd \"$(dirname \"$0\")\" && pwd)
status=0
for bin in test-core test-text test-compute test-attention test-quant test-kv test-moe-gdn test-e2e; do
    if [ -x \"$DIR/$bin\" ]; then
        \"$DIR/$bin\" \"$@\" || status=$?
    fi
done
exit $status
")

    # imp-tests-unit: CPU-only subset. Matches `ctest -L unit`. Sourced from the
    # same _unit_e2e_filter as the unit_e2e_subset ctest entry above.
    file(WRITE ${CMAKE_BINARY_DIR}/imp-tests-unit
"#!/bin/sh
DIR=$(cd \"$(dirname \"$0\")\" && pwd)
status=0
if [ -x \"$DIR/test-core\" ]; then \"$DIR/test-core\" \"$@\" || status=$?; fi
if [ -x \"$DIR/test-text\" ]; then \"$DIR/test-text\" \"$@\" || status=$?; fi
if [ -x \"$DIR/test-e2e\" ];  then \"$DIR/test-e2e\" '--gtest_filter=${_unit_e2e_filter}' \"$@\" || status=$?; fi
exit $status
")

    foreach(_w imp-tests imp-tests-unit)
        file(CHMOD ${CMAKE_BINARY_DIR}/${_w}
            PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                        GROUP_READ GROUP_EXECUTE
                        WORLD_READ WORLD_EXECUTE)
    endforeach()
endif()

# --- Install ---
include(GNUInstallDirs)

install(TARGETS imp imp_core
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY include/imp/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/imp
    FILES_MATCHING PATTERN "*.h"
)

if(IMP_BUILD_TOOLS)
    install(TARGETS imp-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    if(IMP_BUILD_BENCH)
        install(TARGETS imp-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()

if(IMP_BUILD_SERVER)
    install(TARGETS imp-server RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# One binary per target, standard LLVMFuzzerTestOneInput entry points (OSS-Fuzz shaped). clang
# only. The CPU lane runs the same functions via tests/test_fuzz_corpus.cpp with g++, which
# gates PRs; this is for long runs. Commands: fuzz/README.md.
if(IMP_FUZZERS)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "IMP_FUZZERS=ON needs clang (-fsanitize=fuzzer); "
                            "got ${CMAKE_CXX_COMPILER_ID}. See fuzz/README.md.")
    endif()
    # fuzz_tool_stream needs nlohmann through tool_call.h, so it is only built
    # when the server sources are configured in.
    set(IMP_FUZZ_TARGETS json_schema regex gbnf safetensors tokenizer_json wav image_decode)
    if(IMP_BUILD_SERVER)
        list(APPEND IMP_FUZZ_TARGETS tool_stream)
    endif()
    foreach(t ${IMP_FUZZ_TARGETS})
        add_executable(fuzz_${t} fuzz/fuzz_${t}.cpp)
        target_include_directories(fuzz_${t} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/fuzz
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/imp-server
            ${CMAKE_CURRENT_SOURCE_DIR}/tools)
        target_compile_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined
                                                 -fno-omit-frame-pointer -g)
        target_link_options(fuzz_${t} PRIVATE -fsanitize=fuzzer,address,undefined)
        target_link_libraries(fuzz_${t} PRIVATE imp)
        if(IMP_BUILD_SERVER)
            target_link_libraries(fuzz_${t} PRIVATE nlohmann_json::nlohmann_json)
        endif()
    endforeach()
endif()
