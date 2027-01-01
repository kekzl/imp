#include "model/model.h"
#include "model/model_arch.h"
#include "model/arch_registry.h"
#include "model/mtp_head.h"  // ~Model destroys the unique_ptr<MtpHead>
#include "model/ngram_table.h"
#include "model/tokenizer.h"
#include "core/logging.h"
#include "memory/mem_account.h"  // trim_device_mempool
#include "memory/weight_snapshot.h"
// Complete type needed here: ~Model destroys the unique_ptr<VisionModel>.
#include "audio/gemma4_audio_model.h"
#include "vision/vision_model.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace imp {

Model::Model() = default;

void Model::set_tokenizer(std::unique_ptr<Tokenizer> tok) { tokenizer_ = std::move(tok); }

void Model::decline_mtp_head() {
    if (mtp_) {
        mtp_.reset();
        mtp_head_available_unloaded_ = true;
    }
}

Model::~Model() {
    // #834: free with cudaFreeAsync, not cudaFree - on this stack (CUDA 13.3/WSL2) cudaFree on
    // a stream-ordered alloc returns success without returning the block to the pool, leaking
    // weights-sized VRAM per unload. At exit the runtime may tear down the pool before this
    // destructor runs; ignore errors then, the driver reclaims all device memory on context destroy.
    const size_t n_gpu_weights = gpu_allocations_.size();
    const bool had_gpu_weights = n_gpu_weights > 0;
    cudaError_t first_err = cudaSuccess;
    // Front to back on the null stream, through each handle (weights_free).
    const int free_fail = gpu_allocations_.release_all(nullptr, &first_err);
    if (had_gpu_weights)
        (void)cudaStreamSynchronize(nullptr);  // retire the frees for the pool
    if (free_fail > 0) {
        IMP_LOG_WARN("Model teardown: %d/%zu weight frees failed (first: %s)", free_fail, n_gpu_weights,
                     cudaGetErrorString(first_err));
        (void)cudaGetLastError();  // clear sticky error (e.g. process-exit teardown)
    }
    // Returns freed weights to the driver: the default cudaMallocAsync pool has an unbounded
    // release threshold, so cudaFreeAsync only parks memory - the next plain cudaMalloc can't
    // see it and OOMs. Trim here so ANY model destruction returns it, not just C-API teardown.
    if (had_gpu_weights)
        trim_device_mempool();

    host_pinned_.clear();  // HostRegistration un-registers each entry

    host_pinned_allocs_.clear();  // PinnedBuffer owns each entry

    // Free heap-allocated permuted weight buffers (Qwen3.5/3.6 GDN reorder).
    for (void* ptr : host_owned_buffers_) {
        std::free(ptr);
    }
    host_owned_buffers_.clear();

    gpu_weights_ready_ = false;

#ifdef __linux__
    // Unmap split shard files first
    for (auto& [ptr, sz] : split_mmaps_) {
        if (ptr && sz > 0)
            munmap(ptr, sz);
    }
    split_mmaps_.clear();

    if (mmap_base_ && mmap_size_ > 0) {
        munmap(mmap_base_, mmap_size_);
        mmap_base_ = nullptr;
        mmap_size_ = 0;
    }
#endif
}

size_t Model::release_weight_pages() {
#ifdef __linux__
    size_t advised = 0;
    auto drop = [&advised](void* p, size_t n) {
        if (!p || n == 0)
            return;
        // Page-aligned by construction (mmap). MADV_DONTNEED on a PROT_READ MAP_PRIVATE mapping
        // discards resident pages only: a later read refaults from the page cache, so every
        // pointer into the mapping stays valid and correct.
        if (madvise(p, n, MADV_DONTNEED) == 0)
            advised += n;
    };
    drop(mmap_base_, mmap_size_);
    for (auto& [ptr, sz] : split_mmaps_)
        drop(ptr, sz);
    return advised;
#else
    return 0;
#endif
}

WeightOwned Model::take_gpu_allocation_(void* ptr) {
    WeightOwned h = gpu_allocations_.extract(ptr);
    if (h) {
        // Suspend-to-RAM: this source is about to be freed — its snapshot
        // record is no longer capturable (the tensor re-uploads cold at resume).
        if (upload_log_)
            upload_log_->evict_ptr(ptr);
        // Every caller releases a source weight tensor about to cudaFree (Phase-3 MoE
        // expert-source drop, Phase-4b redundant-source drop). Marks so Engine::init rejects a
        // second engine on this handle instead of reading freed memory and poisoning CUDA (#830).
        sources_consumed_ = true;
    }
    return h;
}

void Model::release_gpu_allocation(void* ptr) {
    WeightOwned h = take_gpu_allocation_(ptr);
    if (h)
        MemAccount::instance().note_free(h.release());  // the caller frees it next (#2354)
}

void Model::free_source_weight(Tensor& t, cudaStream_t stream) {
    WeightOwned h = take_gpu_allocation_(t.data);
    if (!h)  // not a tracked base: freed all the same, as before the handles
        h = WeightOwned::adopt(t.data, 0, stream);
    IMP_CUDA_CHECK_LOG(h.reset_on(stream));
    t.dropped_source = true;
}

bool Model::is_base_gpu_allocation(void* ptr) const { return gpu_allocations_.contains(ptr); }

namespace {
enum class NormGamma : uint8_t { UNSET, DIRECT, DELTA };
enum class StRope : uint8_t { UNSET, AS_ROW, NEOX };
constexpr const char* kGgufLoads = "";
constexpr auto kDirect = NormGamma::DIRECT;
constexpr auto kDelta = NormGamma::DELTA;
constexpr auto kAsRow = StRope::AS_ROW;
constexpr auto kNeox = StRope::NEOX;

// Architecture registry: single source of truth for per-arch metadata, replacing scattered
// switch statements in model.cpp/chat_template.cpp/presets.cpp/imp_api.cpp (RF-003).
struct ArchEntry {
    ModelArch arch;
    const char* name;
    int c_api_id;  // IMP_ARCH_* enum value

    // Config defaults
    int rope_neox;       // -1 = don't override, 0 = false, 1 = true
    float embed_scale;   // 0 = don't override
    int ffn_activation;  // -1 = don't override, else FFNActivation cast
    int norm_placement;  // -1 = don't override, else NormPlacement cast
    bool moe_sigmoid_gating;
    bool expert_weights_norm;

    // Sampling defaults
    float temperature;
    float top_p;
    int top_k;

    // Loader traits (B-120): no default, kArchRowsComplete rejects a row that leaves one UNSET / null.
    NormGamma norm_gamma;  // DELTA: SafeTensors block norms store W, gamma = 1 + W
    StRope st_rope;        // NEOX: SafeTensors forces rope_neox (GGUF pre-permutes Q/K, #503)
    const char* gguf;      // kGgufLoads, or the refusal load_gguf throws
};
}  // namespace

// IMP_ARCH_* values from include/imp/types.h (avoid header dependency)
enum {
    kApiLlama = 0,
    kApiMistral = 1,
    kApiMixtral = 2,
    kApiDeepseek = 3,
    kApiNemotronHMoe = 4,
    kApiQwen3 = 5,
    kApiQwen3Moe = 6,
    kApiGemma3 = 7,
    kApiLlama4 = 8,
    kApiGeneric = 9,
    kApiQwen35 = 10,
    kApiQwen35Moe = 11,
    kApiGemma4 = 12,
    kApiQwen36Moe = 13,
    kApiGptOss = 14,
    kApiNomicBert = 15,
    kApiQwen4Exp = 16,
    kApiGranite = 17,
    kApiQwen3Next = 18,
    kApiOlmo3 = 19,
    kApiLfm2 = 20,
    kApiCohere2 = 21,
    kApiBailingHybrid = 22,
    kApiKimiLinear = 23,
    kApiFlint = 24,
    kApiInkling2 = 25,
    kApiMuseGlimmer = 26,
};

// clang-format off
static constexpr ArchEntry kArchRegistry[] = {
    // trailing 3: norm gamma form, SafeTensors RoPE, GGUF (kGgufLoads or the refusal text)
    // arch                      name              c_api    rope  embed  ffn  norm  sigm  ewnorm  temp  top_p
    // top_k
    {ModelArch::LLAMA, "llama", kApiLlama, 0, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kNeox, kGgufLoads},
    {ModelArch::MISTRAL, "mistral", kApiMistral, 0, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kNeox, kGgufLoads},
    {ModelArch::MIXTRAL, "mixtral", kApiMixtral, 0, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kNeox, kGgufLoads},
    // rope=0 (interleaved): DeepSeek-V2/V3 apply_rotary_pos_emb deinterleaves
    // q_pe/k_pe (view[d/2,2].transpose) before NeoX rotate_half, so the effective
    // decoupled-RoPE rotation is on interleaved pairs (2i,2i+1), NOT NeoX (i,i+d/2).
    {ModelArch::DEEPSEEK, "deepseek", kApiDeepseek, 0, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kAsRow, kGgufLoads},
    {ModelArch::NEMOTRON_H_MOE, "nemotron_h_moe", kApiNemotronHMoe, -1, 0, 2, -1, true, false, 0.6f, 0.95f,
     0, kDirect, kAsRow, kGgufLoads},
    {ModelArch::QWEN3, "qwen3", kApiQwen3, -1, 0, -1, -1, false, false, 0.6f, 0.95f, 20, kDirect, kAsRow, kGgufLoads},
    {ModelArch::QWEN3_MOE, "qwen3moe", kApiQwen3Moe, -1, 0, -1, -1, false, true, 0.6f, 0.95f, 20, kDirect, kAsRow, kGgufLoads},
    {ModelArch::QWEN35, "qwen35", kApiQwen35, -1, 0, -1, -1, false, false, 0.6f, 0.95f, 20, kDelta, kAsRow, kGgufLoads},
    {ModelArch::QWEN35_MOE, "qwen35moe", kApiQwen35Moe, -1, 0, -1, -1, false, true, 0.6f, 0.95f, 20, kDelta, kAsRow, kGgufLoads},
    {ModelArch::QWEN36_MOE, "qwen36moe", kApiQwen36Moe, -1, 0, -1, -1, false, true, 0.6f, 0.95f, 20, kDelta, kAsRow, kGgufLoads},
    // Qwen3.8-Flash-Next generation_config: temperature 1.0, top_p 0.95, top_k 20. Router is the
    // Qwen3.6 one (top-k softmax + norm_topk_prob, shared expert with sigmoid gate).
    {ModelArch::QWEN4_EXP, "qwen4exp", kApiQwen4Exp, -1, 0, -1, -1, false, true, 1.0f, 0.95f, 20, kDelta, kAsRow, kGgufLoads},
    // ewnorm=true: gpt-oss routes softmax-after-topk - selection on biased logits +
    // renormalized top-k softmax equals imp's norm_weights path once router bias is added to
    // logits. embed_scale=2^-4: residual rescale for gpt-oss's BF16 activations overflowing
    // FP16 hidden (inf by L23); all h-contributors scaled to match, RMSNorm keeps output exact.
    {ModelArch::GPT_OSS, "gpt_oss", kApiGptOss, 1, 0.0625f, 3 /*GPT_OSS_GLU*/, -1, false, true, 1.0f, 1.0f,
     0, kDirect, kAsRow, kGgufLoads},
    {ModelArch::GEMMA3, "gemma3", kApiGemma3, -1, 0, 1, 1, false, false, 0.6f, 0.95f, 0, kDirect, kAsRow, kGgufLoads},
    {ModelArch::GEMMA4, "gemma4", kApiGemma4, -1, 0, 1, 1, false, true, 0.6f, 0.9f, 20, kDirect, kAsRow, kGgufLoads},
    {ModelArch::LLAMA4, "llama4", kApiLlama4, 0, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kNeox, kGgufLoads},
    // Encoder-only embedder (#836): rotary (neox pairs), SwiGLU FFN; sampling
    // defaults unused (no LM head). Post-LN + pooling handled by the encoder
    // forward, not the decoder loop.
    {ModelArch::NOMIC_BERT, "nomic-bert", kApiNomicBert, 1, 0, -1, -1, false, false, 1.0f, 1.0f, 0, kDirect, kAsRow, kGgufLoads},
    // Granite 4.2: Llama RoPE convention (GGUF pre-permuted, SafeTensors forced NeoX), SwiGLU;
    // multipliers from config.json / GGUF metadata
    // (parse_granite_multipliers, gguf_loader.cpp), sampling from generation_config.
    {ModelArch::GRANITE, "granite", kApiGranite, 0, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kNeox, kGgufLoads},
    // Qwen3-Coder-Next generation_config: temperature 1.0, top_p 0.95, top_k 40; Qwen3.6 router.
    {ModelArch::QWEN3_NEXT, "qwen3next", kApiQwen3Next, -1, 0, -1, -1, false, true, 1.0f, 0.95f, 40, kDelta, kAsRow, "qwen3next GGUF is not supported; load the SafeTensors checkpoint (#2410)"},
    // Olmo-3: post-norm only (norm=1 takes the FP32 residual accumulator); generation_config 0.6/0.95.
    {ModelArch::OLMO3, "olmo3", kApiOlmo3, -1, 0, -1, 1, false, false, 0.6f, 0.95f, 0, kDirect, kAsRow, "olmo3 GGUF is not supported; load the SafeTensors checkpoint"},
    // LFM2-MoE: sigmoid router + expert bias, norm_topk_prob; generation_config sets no sampling.
    {ModelArch::LFM2, "lfm2", kApiLfm2, -1, 0, -1, -1, true, true, 0.3f, 0.95f, 0, kDirect, kAsRow, "lfm2 GGUF is not supported; load the SafeTensors checkpoint"},
    // Cohere2-MoE: interleaved RoPE (rotate_half on even/odd pairs), sigmoid router without norm.
    {ModelArch::COHERE2, "cohere2moe", kApiCohere2, 0, 0, -1, -1, true, false, 0.3f, 0.95f, 0, kDirect, kAsRow, "cohere2moe GGUF is not supported; load the SafeTensors checkpoint"},
    // Ling-3.0: MLA rope_interleave (pairs 2i,2i+1, as DeepSeek), sigmoid router + expert_bias,
    // norm_topk_prob; generation_config 1.0 / 0.95 / 20.
    {ModelArch::BAILING_HYBRID, "bailing_hybrid", kApiBailingHybrid, 0, 0, -1, -1, true, true, 1.0f, 0.95f,
     20, kDirect, kAsRow, "bailing_hybrid GGUF is not supported; load the SafeTensors checkpoint"},
    // Kimi-Linear: MLA NoPE (rope flag unused), sigmoid router + e_score_correction_bias, moe_renormalize;
    // generation_config sets no sampling, so the GENERIC defaults.
    {ModelArch::KIMI_LINEAR, "kimi_linear", kApiKimiLinear, 0, 0, -1, -1, true, true, 0.6f, 0.95f, 0, kDirect, kAsRow, "kimi_linear GGUF is not supported; load the SafeTensors checkpoint"},
    // Flint: HF rotate_half RoPE on the sliding layers, sigmoid router (+ selection-only expert_bias),
    // norm_topk_prob from config (hf_config/flint.cpp); generation_config 1.0 / 0.95 / 20.
    {ModelArch::FLINT, "flint", kApiFlint, -1, 0, -1, -1, true, false, 1.0f, 0.95f, 20, kDirect, kAsRow, "flint GGUF is not supported; load the SafeTensors checkpoint"},
    // Inkling2-Loop: no RoPE (distance bias), sigmoid router; the forward is exec/inkling_forward.cpp.
    {ModelArch::INKLING2, "inkling2_loop", kApiInkling2, -1, 0, -1, -1, true, true, 1.0f, 0.95f, 0, kDirect, kAsRow, "inkling2_loop GGUF is not supported; load the SafeTensors checkpoint"},
    // Muse Glimmer: rotate_half RoPE on the sliding layers, norm=1 takes the FP32 residual accumulator; the block
    // norms' 1 + W is baked in muse_glimmer_tensors.cpp (the final norm is direct). generation_config 1.0 / 0.95 / 64.
    {ModelArch::MUSE_GLIMMER, "muse_glimmer", kApiMuseGlimmer, 1, 0, -1, 1, false, false, 1.0f, 0.95f, 64, kDirect, kAsRow, "muse_glimmer GGUF is not supported; load the SafeTensors checkpoint"},
    {ModelArch::GENERIC, "generic", kApiGeneric, -1, 0, -1, -1, false, false, 0.6f, 0.95f, 0, kDirect, kAsRow, kGgufLoads},
};
// clang-format on

static const ArchEntry& lookup_arch(ModelArch arch) {
    for (const auto& e : kArchRegistry)
        if (e.arch == arch)
            return e;
    return kArchRegistry[(sizeof(kArchRegistry) / sizeof(kArchRegistry[0])) - 1];  // GENERIC
}

// One row per enumerator 0..GENERIC, every loader trait stated: a short row fails the build (B-120).
static constexpr bool arch_rows_complete() {
    for (int i = 0; i <= static_cast<int>(ModelArch::GENERIC); i++) {
        int rows = 0;
        for (const auto& e : kArchRegistry) {
            if (e.arch != static_cast<ModelArch>(i))
                continue;
            rows++;
            if (e.norm_gamma == NormGamma::UNSET || e.st_rope == StRope::UNSET || e.gguf == nullptr)
                return false;
        }
        if (rows != 1)
            return false;
    }
    return true;
}
static_assert(arch_rows_complete(), "kArchRegistry: one row per ModelArch, norm_gamma / st_rope / gguf set");

const char* model_arch_name(ModelArch arch) { return lookup_arch(arch).name; }

bool norm_gamma_is_delta(ModelArch arch) { return lookup_arch(arch).norm_gamma == NormGamma::DELTA; }

bool safetensors_forces_neox_rope(ModelArch arch) { return lookup_arch(arch).st_rope == StRope::NEOX; }

const char* gguf_refusal(ModelArch arch) {
    const char* why = lookup_arch(arch).gguf;
    return (why != nullptr && why[0] != '\0') ? why : nullptr;
}

// Arch families verified safe to honor the checkpoint's kv_cache_quant_algo=FP8 hint by
// default (kv_cache.dtype=auto): QWEN3, QWEN3_MOE, LLAMA (Phi-4-style hint-declaring
// checkpoints only), NEMOTRON_H_MOE (small KV surface, mostly SSM layers). This list IS
// the long-context quality gate: keep conservative, extend only with fresh evidence.
bool kv_fp8_hint_default_safe(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN3:
        case ModelArch::QWEN3_MOE:
        case ModelArch::LLAMA:
        case ModelArch::NEMOTRON_H_MOE:
            return true;
        default:
            return false;
    }
}

// Arch families verified safe for default FP8 KV even with no checkpoint hint (GGUF never
// declares the hint; FP16 KV at 16k context costs ~-40% decode). Stricter bar than the
// hint list (author didn't opt in): QWEN3_MOE only. QWEN3 (dense) out: FP8 KV decode turned
// Qwen3-8B-Q8_0 greedy into "The capital of France is not Paris" (#2208). QWEN36_MOE and
// LLAMA measured but excluded: NVFP4 compounds with FP8 KV / baseline PPL is broken-high.
bool kv_fp8_no_hint_default_safe(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN3_MOE:
            return true;
        default:
            return false;
    }
}

// Arch families measured safe for default NVFP4 KV: a capacity gate (shrinks the KV cache
// that bounds max_seq_len), not a speed one - distinct bar from the FP8 lists above.
// QWEN35 ~+0.3% PPL for ~2.7x max_model_len; QWEN36_MOE +0.09% (45k, deterministic) for a
// 112336 -> 358176-token KV ceiling (#2415). QWEN4_EXP (Flash-Next): PPL 4.4999 -> 4.5123
// prefill, 5.3010 -> 5.2778 decode step, NIAH 6/6 to 163718 tokens, KV pool 95024 -> 262144
// tokens. Off: QWEN3_NEXT ceiling only +12% (131072 -> 147456). kv_cache.dtype=fp16 opts out.
bool kv_nvfp4_default_safe(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN35:
        case ModelArch::QWEN36_MOE:
        case ModelArch::QWEN4_EXP:
            return true;
        default:
            return false;
    }
}

int kv_pin_context_cost_factor(ModelArch arch, QType pinned) {
    // Only the NVFP4-default families have anything to lose: on every other
    // arch `auto` lands on FP8 or FP16 already.
    if (!kv_nvfp4_default_safe(arch))
        return 0;
    switch (pinned) {
        case QType::F16:
        case QType::BF16:
            return 4;  // 16 bit per element against NVFP4's 4
        case QType::FP8_E4M3:
        case QType::FP8_E5M2:
        case QType::INT8:
            return 2;
        default:
            return 0;  // NVFP4 / MXFP4_KV / INT4 - same width or narrower
    }
}

// QWEN4_EXP at 262144: 4 x 41k concurrent prompts all admitted (FP16 KV at the 131072 cap: 2 of 4,
// TTFT 46.9 / 95.2 s), expert cache unchanged at 408 slots/layer. NIAH 3/3 past 131072 on RTX 5090:
// Qwen3.8-27B 235502 tok, Nemotron-3-Nano 248544, Qwen3-VL-4B and Qwen3-Coder-30B 235458 (NVFP4 KV).
// Out: FLINT 0/3 at 235447 tok (NVFP4 KV); GEMMA4 untested past 131072 (33584-token context on 32 GB).
// QWEN4_EXP: the model window (Qwen4-35B-A3B declares 1048576), the card bounds it: 401824 on 32 GB, NIAH 9/9
// at 131120-401240 tokens.
int auto_max_seq_len_cap(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN4_EXP:
            return kModelWindowAutoCap;
        case ModelArch::QWEN35:
        case ModelArch::QWEN3_MOE:
        case ModelArch::NEMOTRON_H_MOE:
        case ModelArch::QWEN3:
        case ModelArch::MUSE_GLIMMER:  // needle 13/14 up to 241832 tokens, window KV
            return kLongContextAutoCap;
        default:
            return 0;
    }
}

// Sparse decode budget for attention.sparse_topk_tokens=-1 (#2405). Gate: NIAH >= dense at
// 16k/32k/64k, tg at 32k >= dense (3 pairs); tg32k gain +5.4 % (qwen36moe) to +55.6 %
// (qwen3). gemma4 refuses the metadata pool (per-layer KV geometry).
int sparse_decode_default_tokens(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN3:
        case ModelArch::QWEN3_MOE:
        case ModelArch::QWEN35:
        case ModelArch::QWEN36_MOE:
        case ModelArch::NEMOTRON_H_MOE:
        case ModelArch::LLAMA:
        case ModelArch::GPT_OSS:
            return 4096;
        default:
            return 0;
    }
}

// Sparse prefill budget for attention.sparse_prefill_topk_tokens=-1 (#2406, #2529). Gate: |PPL
// delta| <= 0.5 % vs dense at 16k and 32k windows, NIAH >= dense, pp32512 >= dense. 8192 failed
// qwen3 (+0.70 %), qwen3moe (-1.80 %), llama (-3.27 %); nemotron_h_moe fails 24576 (-0.54 %).
int sparse_prefill_default_tokens(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN35:
            return 8192;
        case ModelArch::QWEN3:
        case ModelArch::QWEN36_MOE:
            return 16384;
        case ModelArch::QWEN3_MOE:
        case ModelArch::LLAMA:
            return 24576;
        default:
            return 0;
    }
}

int max_seq_len_operator_value(int preset, int file_key) {
    if (preset > 0)
        return preset;
    return file_key > 0 ? file_key : 0;
}

bool kv_dtype_is_explicit_pin(QType cli_dtype, const std::string& conf_dtype) {
    if (cli_dtype != QType::F16)
        return true;  // the resolver only ever runs while this is still F16
    // Every value the resolver accepts as a choice. "auto" is not one, and an
    // unrecognised string is not either - that one already warns on its own.
    return conf_dtype == "fp16" || conf_dtype == "fp8" || conf_dtype == "int8" || conf_dtype == "int4" ||
           conf_dtype == "nvfp4" || conf_dtype == "mxfp4";
}

int model_arch_c_api_id(ModelArch arch) { return lookup_arch(arch).c_api_id; }

void model_arch_sampling_defaults(ModelArch arch, float& temperature, float& top_p, int& top_k) {
    const auto& e = lookup_arch(arch);
    temperature = e.temperature;
    top_p = e.top_p;
    top_k = e.top_k;
}

ModelArch parse_model_arch(const std::string& s) {
    // GGUF ids first, then HF class names (one table, arch_registry.cpp).
    if (auto a = find_arch(ArchSource::GGUF, s))
        return *a;
    if (auto a = find_arch(ArchSource::HF_CLASS, s))
        return *a;

    // Unrecognised architecture falls back to GENERIC (plausible output, not an error, #1206):
    // the registry maps known strings and a Llama-shaped checkpoint usually works through it.
    // is_encoder_only_arch() guards the one family where silent failure was loud (BERT: IMA,
    // #818); everything else just runs. Logs the unrecognised string once, at parse time.
    if (!s.empty())
        IMP_LOG_WARN(
            "Unrecognised architecture '%s' — loading as GENERIC (Llama-shaped decoder). "
            "Output may be wrong if the checkpoint needs arch-specific handling.",
            s.c_str());
    return ModelArch::GENERIC;
}

bool is_encoder_only_arch(const std::string& s) {
    // Matches both llama.cpp GGUF arch ids (lowercase, e.g. nomic-bert) and HF architectures
    // CamelCase class names (e.g. NomicBertModel). Case-sensitive find("bert") missed
    // "NomicBertModel", falling through to the generic decoder -> CUDA IMA (#818). Lowercase first.
    std::string l;
    l.reserve(s.size());
    for (char c : s)
        l += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    // No causal-decoder arch name (GGUF id or HF class) contains any of these.
    if (l.contains("bert") || l.contains("roberta") || l.contains("mpnet"))
        return true;
    // Encoder-only T5 + embedding-family aliases (exact ids).
    return l == "t5encoder" || l == "e5" || l == "bge";
}

void apply_arch_defaults(ModelConfig& cfg) {
    const auto& e = lookup_arch(cfg.arch);
    if (e.rope_neox >= 0)
        cfg.rope_neox = (e.rope_neox != 0);
    if (e.embed_scale > 0)
        cfg.embed_scale = e.embed_scale;
    // Gemma-3/4 computes embed_scale from d_model
    if (cfg.arch == ModelArch::GEMMA3 || cfg.arch == ModelArch::GEMMA4)
        cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
    // Gemma norm weights store (1+learned) directly (GGUF converter bakes +1 into every
    // *norm.weight); the runtime must use the weight as-is (offset 0), same as Gemma-4/Qwen3.5.
    // Applying a +1 offset here double-counts, producing garbage output.
    if (e.ffn_activation >= 0)
        cfg.ffn_activation = static_cast<FFNActivation>(e.ffn_activation);
    if (e.norm_placement >= 0)
        cfg.norm_placement = static_cast<NormPlacement>(e.norm_placement);
    if (e.moe_sigmoid_gating)
        cfg.moe_sigmoid_gating = true;
    if (e.expert_weights_norm)
        cfg.expert_weights_norm = !cfg.expert_weights_norm_off;

    // Nemotron-H attention is NoPE: the Mamba layers carry position, attention layers are
    // trained WITHOUT rotary embeddings. HF config still ships rope_theta/partial_rotary_factor
    // class defaults; applying RoPE scrambles positional binding into a bag-of-words reading.
    if (cfg.arch == ModelArch::NEMOTRON_H_MOE)
        cfg.rope_attn_disabled = true;
}

size_t Model::ple_state_bytes() const {
    if (!ngram_table_)
        return 0;
    const size_t channels = static_cast<size_t>(config_.hc_count) * static_cast<size_t>(config_.d_model);
    for (const auto& ly : layers_) {
        if (ly.ple_key_proj.data == nullptr || channels == 0)
            continue;
        const size_t kernel = static_cast<size_t>(ly.ple_conv1d.numel()) / channels;
        if (kernel == 0)
            return 0;
        return (kernel - 1) * static_cast<size_t>(ngram_table_->ngram_size()) * channels * 2;
    }
    return 0;
}

}  // namespace imp
