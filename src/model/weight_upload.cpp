#include "model/model.h"
#include "model/weight_upload_internal.h"
#include "memory/vram_query.h"
#include "memory/weight_snapshot.h"
#include "memory/weight_cache_file.h"
#include "model/weight_upload_traits.h"
#include "model/host_embedding.h"
#include "exec/nvfp4_expert_offload.h"
#include "memory/mem_account.h"
#include "quant/dequant_gpu.h"
#include "core/config/lm_head_mode.h"
#include "core/cuda_raii.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "model/mtp_head.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <optional>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cmath>

#ifdef __linux__
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#endif

// Weight upload entry (Model::upload_weights_gpu) and the pass state every upload TU shares
// (weight_upload_internal.h). Pass 1 layers, Pass 2 experts and the MTP head live in
// weight_upload_layers.cpp, weight_upload_experts.cpp and weight_upload_mtp.cpp.

namespace imp::wupload::detail {

// Checked GPU allocation prevents oversubscription: an unchecked cudaMalloc on Linux
// silently backs with system RAM (unified memory), causing cuBLASLt INTERNAL_ERROR on the
// resulting pointers. VRAM state is cached, refreshed once per upload pass instead of
// per-tensor, to avoid hundreds of cudaMemGetInfo roundtrips.
size_t g_cached_free_mem = 0;
size_t g_total_allocated = 0;
static size_t g_upload_freed = 0;  // release_upload_alloc bytes this pass; trimmed at the end
size_t g_vram_reserve = 0;         // set from Engine's computed reserve

// Suspend-to-RAM (memory/weight_snapshot.h): active upload log + armed warm
// snapshot for the current upload_weights_gpu pass. Installed/cleared by
// StagingGuard alongside g_stager; nullptr everywhere else.
WeightUploadLog* g_upload_log = nullptr;
WeightSnapshot* g_warm = nullptr;

// Allocations run through malloc_async_in_scope: weights Phase 4b may free (GDN projections)
// are uploaded inside a ReleasePoolScope so every freed byte reaches the driver.
cudaError_t checked_cuda_malloc(void** ptr, size_t size, cudaStream_t stream) {
    size_t reserve = g_vram_reserve;
    // Use cached free memory (updated at start of each upload pass)
    if (g_cached_free_mem > 0) {
        if (g_total_allocated + size + reserve > g_cached_free_mem) {
            *ptr = nullptr;
            return cudaErrorMemoryAllocation;
        }
        cudaError_t err = weights_alloc(ptr, size, stream);  // uncharged by Model (#2354)
        if (err == cudaSuccess) {
            g_total_allocated += size;
            if (g_upload_log)
                g_upload_log->note_alloc(*ptr, size);
        }
        return err;
    }
    // Fallback: per-tensor check (used outside upload passes)
    // A failed query refuses the tensor (vram_query.h): never over.
    if (!vram_fits(size, reserve)) {
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    // Booked outside upload passes too (Qwen3.8-27B-NVFP4: 7 F16 tensors, 710 MiB read as library reserve).
    cudaError_t err = weights_alloc(ptr, size, stream);
    if (err == cudaSuccess) {
        if (g_upload_log)
            g_upload_log->note_alloc(*ptr, size);
    }
    return err;
}

// Frees a checked_cuda_malloc allocation of this pass and drops it from gpu_allocs, the WEIGHTS
// ledger, the snapshot log and the pass budget.
void release_upload_alloc(WeightSet& gpu_allocs, void* ptr, size_t size, cudaStream_t stream) {
    WeightOwned h = gpu_allocs.extract(ptr);
    if (!h)  // allocated this pass and never tracked (a dequant source)
        h = WeightOwned::adopt(ptr, size, stream);
    if (g_upload_log)
        g_upload_log->evict_ptr(ptr);
    g_total_allocated = g_total_allocated > size ? g_total_allocated - size : 0;
    g_upload_freed += size;
    IMP_CUDA_CHECK_LOG(h.reset_on(stream));
}

// Batch-shaped reserve (#2393): Pass 1 runs against the batch-1 reserve; a configured batch
// that fits passes every check it passed before, one that does not is clamped, not aborted.
static size_t pass1_upload_reserve(const UploadBatchFit& fit, size_t full_reserve) {
    return (fit.configured <= 1 || g_cached_free_mem == 0) ? full_reserve
                                                           : upload_reserve_bytes(fit.reserve, 1);
}

// After Pass 1: fit.fitted = the largest batch fitting the measured bytes; returns the reserve.
static size_t fit_batch_after_pass1(UploadBatchFit& fit, size_t full_reserve) {
    const size_t free_b = g_cached_free_mem, used = g_total_allocated;
    const int b = free_b > 0 ? upload_fitting_batch(fit.reserve, fit.configured, free_b, used) : 0;
    fit.fitted = (b >= 1 && b < fit.configured) ? b : fit.configured;
    g_vram_reserve = b >= 1 ? upload_fit_reserve_bytes(fit.reserve, b, free_b, used) : full_reserve;
    if (fit.fitted < fit.configured)
        IMP_LOG_WARN("%s", upload_batch_clamp_message(fit.reserve, fit.configured, b, free_b, used).c_str());
    else if (const std::string m = upload_kv_trim_message(fit.reserve, b, free_b, used); b >= 1 && !m.empty())
        IMP_LOG_INFO("%s", m.c_str());
    return g_vram_reserve;
}

namespace {
// Double-buffered pinned staging for H2D transfers: on WSL2, mmap'd memory cannot be
// pinned (cudaHostRegister fails/corrupts), so cudaMemcpyAsync from mmap'd memory falls
// back to synchronous driver-side staging. Pre-allocates two pinned buffers and pipelines
// CPU memcpy(pinned[i], mmap) against GPU DMA(gpu, pinned[i^1]) for full-bandwidth async DMA.
struct PinnedStager {
    // Ring of 4 pinned buffers x 4 MiB (#1653): WDDM pinning cost dominates the H2D overlap it
    // buys; the 4 x 128 MiB ring that shipped before the sweep cost 0.68 s of every process start.
    static constexpr int kRingDepth = 4;
    static constexpr size_t kChunkMiB = 4;
    static int ring() { return kRingDepth; }
    static size_t chunk_size() { return kChunkMiB << 20; }
    // T5a: transient load-time staging. PinnedBuffer owns it, so the partial
    // failure path below no longer has to unwind by hand (memory/host_pinned.h).
    PinnedBuffer buf[kRingDepth];
    CudaEvent done[kRingDepth];
    int idx = 0;

    bool init() {
        for (int i = 0; i < ring(); i++) {
            buf[i] = PinnedBuffer::acquire(cuda_host_pinned_allocator(), chunk_size());
            if (buf[i].empty() || !done[i].create(cudaEventDisableTiming)) {
                destroy();
                return false;
            }
        }
        return true;
    }

    // First failing call ends the copy and is returned.
    cudaError_t copy(void* dst, const void* src, size_t n, cudaStream_t s) {
        for (size_t off = 0; off < n;) {
            size_t chunk = std::min(n - off, chunk_size());
            int b = idx % ring();
            if (cudaError_t e = cudaEventSynchronize(done[b]); e != cudaSuccess)
                return e;
            memcpy(buf[b].data(), static_cast<const char*>(src) + off, chunk);
            if (cudaError_t e = cudaMemcpyAsync(static_cast<char*>(dst) + off, buf[b].data(), chunk,
                                                cudaMemcpyHostToDevice, s);
                e != cudaSuccess)
                return e;
            if (cudaError_t e = cudaEventRecord(done[b], s); e != cudaSuccess)
                return e;
            off += chunk;
            idx++;
        }
        return cudaSuccess;
    }

    void destroy() {
        for (int i = 0; i < ring(); i++) {
            if (done[i]) {
                IMP_CUDA_CHECK_LOG(cudaEventSynchronize(done[i]));
                done[i].reset();
            }
            buf[i].reset();
        }
    }
};
}  // namespace

// Active stager for current upload pass (nullptr = use plain cudaMemcpyAsync)
static PinnedStager* g_stager = nullptr;

// H2D copy that routes through pinned staging when available
[[nodiscard]] cudaError_t h2d_copy(void* dst, const void* src, size_t n, cudaStream_t s) {
    if (g_stager)
        return g_stager->copy(dst, src, n, s);
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
}

// Syncs `stream` (the device when null); false + log on failure.
static bool sync_upload(cudaStream_t stream, const char* what) {
    const cudaError_t e = stream ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    if (e != cudaSuccess)
        IMP_LOG_ERROR("upload_weights_gpu: %s sync failed: %s", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

// Device copy of a host scale tensor. Any allocation goes into `allocs` and `WEIGHTS`; nullptr on failure.
static void* scale_to_device(const void* src, size_t bytes, cudaStream_t stream, WeightSet& allocs) {
    WeightOwned h = WeightOwned::allocate(bytes, stream, /*in_scope=*/false);
    if (!h)
        return nullptr;
    void* d_ptr = h.get();
    allocs.adopt(std::move(h));
    const cudaError_t e = cudaMemcpyAsync(d_ptr, src, bytes, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess)
        IMP_LOG_ERROR("scale upload: cudaMemcpyAsync %zu bytes: %s", bytes, cudaGetErrorString(e));
    return e == cudaSuccess ? d_ptr : nullptr;
}

// Copies each expert's host weight_scale into `slab`; false = copy e failed, experts >= e stay on host.
static bool upload_scale_slab(void* slab, const std::vector<NvFP4PreQuantWeight*>& grp, size_t e_ms,
                              cudaStream_t stream, int& scale_count) {
    for (size_t e = 0; e < grp.size(); ++e) {
        Tensor& ws = grp[e]->weight_scale;
        void* dst = static_cast<char*>(slab) + (e * e_ms);
        if (cudaError_t ce = cudaMemcpyAsync(dst, ws.data, e_ms, cudaMemcpyHostToDevice, stream);
            ce != cudaSuccess) {
            IMP_LOG_ERROR("scale slab: cudaMemcpyAsync expert %zu: %s", e, cudaGetErrorString(ce));
            return false;
        }
        ws.data = dst;        // interior pointer, NOT tracked as a base alloc
        ws.on_device = true;  // the per-tensor upload_scale loop skips it
        scale_count++;
    }
    return true;
}

namespace {
// upload_weight: uploads one weight tensor from host (mmap) to GPU. Q4_0 splits into
// packed_nibbles [N,K/2] + scales [N,K/32] on GPU (dtype->INT4). Q8_0/Q6_K raw_quant=true
// uploads raw bytes (executor dequants on-the-fly before GEMM); raw_quant=false dequants to
// FP16 on host first. F16/BF16 upload direct; F32 converts to FP16 on host. The per-format
// host staging is model/weight_upload_traits.h; CudaUploadDev is its device side.
struct CudaUploadDev {
    cudaStream_t stream;
    WeightSet& gpu_allocs;

    // Sizes of this tensor's allocations (<= 4), so track() adopts with the byte count.
    std::vector<std::pair<void*, size_t>> sized{};

    void* alloc(size_t n) {
        void* d = nullptr;
        checked_cuda_malloc(&d, n, stream);
        if (d)
            sized.emplace_back(d, n);
        return d;
    }
    int copy(void* dst, const void* src, size_t n) { return h2d_copy(dst, src, n, stream); }
    // Uncharges WEIGHTS too: a bare cudaFreeAsync left Qwen3-30B's 166.9 MiB dequant source noted.
    void release(void* d, size_t n) { release_upload_alloc(gpu_allocs, d, n, stream); }
    void track(void* d) {
        const auto it = std::ranges::find(sized, d, &std::pair<void*, size_t>::first);
        gpu_allocs.adopt(d, it != sized.end() ? it->second : 0);
    }
    void dequant(const void* raw, void* out, QType qtype, int rows, int cols) {
        dequant_gpu(raw, out, qtype, rows, cols, stream);
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    }
    static bool dequant_supported(QType qtype) { return dequant_gpu_supported(qtype); }
    static const char* err_str(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
};
}  // namespace

// Warm-restore hooks: route the snapshot's device allocs through the same
// budget-checked allocator and staged H2D copy as a cold upload.
const WarmRestoreOps kWarmOps{&checked_cuda_malloc, &h2d_copy};

// Per-qtype dispatch, split out of upload_weight so the wrapper can bracket it
// with the suspend-to-RAM restore/record hooks.
static bool upload_weight_dispatch_(Tensor& weight, QType qtype, cudaStream_t stream, WeightSet& gpu_allocs,
                                    bool raw_quant, float weight_offset) {
    CudaUploadDev dev{stream, gpu_allocs};
    return wupload::upload_dispatch(weight, qtype, raw_quant, weight_offset, dev);
}

// wname/wlayer: canonical suspend-to-RAM key parts (make_weight_key). Sites
// that pass nullptr stay cold-only — they re-upload normally at resume.
bool upload_weight(Tensor& weight, QType qtype, [[maybe_unused]] QType compute_dtype, cudaStream_t stream,
                   WeightSet& gpu_allocs, bool raw_quant, float weight_offset, const char* wname,
                   int wlayer) {
    // weight_offset: added to each FP32 element BEFORE FP16 conversion, applied only on
    // BF16-source paths (qtype==BF16, or F32/NONE with weight.qtype==BF16). F32-source paths
    // leave it unused: GGUF norms already carry the offset from the converter; SafeTensors
    // stores the delta W (actual gamma = 1+W) for Qwen3.5/3.6 block norms.
    if (weight.data == nullptr || weight.on_device)
        return true;
    if (weight.ndim < 1)
        return true;

    int64_t n_elements = weight.numel();
    if (n_elements == 0)
        return true;

    char keybuf[96];
    const char* key = (wname && (g_warm || g_upload_log)) ? make_weight_key(keybuf, wname, wlayer) : nullptr;
    const QType src_qtype = weight.qtype;
    // True source byte count for the raw-from-source heuristic: the row-based
    // formula the raw upload branches use. Tensor::nbytes() rounds per-element
    // for block quants (Q8_0 = 34 bytes / 32 elements) and would never match.
    size_t src_nbytes = weight.nbytes();
    if (weight.ndim >= 2 && weight.shape[weight.ndim - 1] > 0) {
        const int64_t k = weight.shape[weight.ndim - 1];
        src_nbytes = static_cast<size_t>(weight.numel() / k) * qtype_row_bytes(src_qtype, k);
    }

    if (key && g_warm &&
        g_warm->try_restore(key, weight, stream, gpu_allocs, kWarmOps, g_upload_log))
        return true;

    const size_t allocs_before = gpu_allocs.size();
    if (!upload_weight_dispatch_(weight, qtype, stream, gpu_allocs, raw_quant,
                                 weight_offset))
        return false;

    if (key && g_upload_log && gpu_allocs.size() > allocs_before) {
        // This upload's delta of the set, in adoption order.
        std::vector<const void*> added;
        for (size_t a = allocs_before; a < gpu_allocs.size(); ++a)
            added.push_back(gpu_allocs.ptr_at(a));
        g_upload_log->record(key, added.data(), added.size(), weight, src_qtype, n_elements, src_nbytes);
    }
    return true;
}

// Uploads a weight tensor with no associated quant type (norm weights, embeddings);
// detects the dtype from the tensor itself.

bool upload_unquantized_weight(Tensor& weight, QType qtype, QType compute_dtype, cudaStream_t stream,
                               WeightSet& gpu_allocs, bool raw_quant, const char* wname, int wlayer) {
    return upload_weight(weight, qtype, compute_dtype, stream, gpu_allocs, raw_quant, 0.0f, wname, wlayer);
}

// ---------------------------------------------------------------------------
// upload_embeddings_and_output: token embedding, output norm, output projection
// ---------------------------------------------------------------------------
static bool upload_embeddings_and_output(Tensor& tok_emb, Tensor& out_norm, Tensor& out_proj,
                                         const UploadCtx& ctx) {
    // Embedding lookup only supports Q8_0/Q6_K natively; other quant types need dequanting to
    // FP16 (raw_quant=false) for the standard FP16 embedding gather. tok_emb.qtype is updated
    // in-place by upload_weight if a host-side dequant occurs.
    const void* tok_emb_host_ptr = tok_emb.data;  // save for weight-tying check below
    const QType tok_emb_orig_qtype = tok_emb.qtype;
    // Untied: the table only feeds embedding_lookup, which reads a mapped host view (#2484).
    const bool tied_source = out_proj.data == tok_emb_host_ptr;
    const float rms_eps = ctx.model != nullptr ? ctx.model->config().embed_rms_norm_eps : 0.0f;
    if (tok_emb.data && !tok_emb.on_device && !tied_source)
        (void)place_embedding_on_host(tok_emb, ctx.host_pinned_allocs, rms_eps);  // false: VRAM upload below
    if (tok_emb.data && !tok_emb.on_device && (tok_emb.qtype == QType::NVFP4 || rms_eps > 0.0f)) {
        IMP_LOG_ERROR("token embedding: an NVFP4 or RMS-normalized table is served from host memory only");
        return false;
    }
    if (tok_emb.data && !tok_emb.on_device) {
        const bool emb_raw = (tok_emb.qtype == QType::Q8_0 || tok_emb.qtype == QType::Q6_K);
        if (!upload_unquantized_weight(tok_emb, tok_emb.qtype, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs,
                                       emb_raw, "tok_emb")) {
            IMP_LOG_ERROR("Failed to upload token embedding");
            return false;
        }
    }

    // Output norm (final RMSNorm feeding the LM head) must take ctx.arch_norm_offset like every
    // other norm. It used to skip the offset while attn_norm/ffn_norm/QK-norms/MTP norms all
    // took it, so a Qwen3.5/3.6 SafeTensors checkpoint ran the last scaling before logits with
    // gamma=W instead of gamma=1+W: every layer correct, only the final scale wrong, so the
    // model stayed coherent and merely got much worse.
    if (out_norm.data && !out_norm.on_device) {
        if (!upload_weight(out_norm, out_norm.qtype, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs,
                           /*raw_quant=*/true, ctx.arch_norm_offset, "out_norm")) {
            IMP_LOG_ERROR("Failed to upload output norm");
            return false;
        }
    }

    // Upload output projection — raw Q6_K/Q8_0 for dp4a GEMV (saves ~60% VRAM).
    // Falls back to FP16 dequant for unsupported quant types.
    // For weight-tied models (out_proj == tok_emb), share the GPU data directly.
    if (out_proj.data && !out_proj.on_device) {
        // Weight tying: share GPU data only if both point to the same host tensor
        // (i.e. GGUF had no output.weight and the loader aliased out_proj = tok_emb).
        // Compare against the ORIGINAL pre-upload qtype since out_proj still holds it.
        const bool actually_tied = (out_proj.data == tok_emb_host_ptr &&
                                    out_proj.qtype == tok_emb_orig_qtype);
        if (actually_tied && tok_emb.on_device) {
            out_proj = tok_emb;
            IMP_LOG_INFO("Output projection shares GPU data with token embedding (weight tying)");
        } else {
            // Own release-on-free pool: gemm.nvfp4_lm_head=fp8 frees this source after load.
            ReleasePoolScope head_scope(ReleasePool::LmHead);
            const bool raw_ok = (out_proj.qtype == QType::Q6_K || out_proj.qtype == QType::Q8_0 ||
                                 out_proj.qtype == QType::Q4_0);
            if (!upload_unquantized_weight(out_proj, out_proj.qtype, ctx.compute_dtype, ctx.stream,
                                           ctx.gpu_allocs,
                                           /*raw_quant=*/raw_ok, "out_proj")) {
                IMP_LOG_ERROR("Failed to upload output projection");
                return false;
            }
        }
    }

    return true;
}

// Per-row FP8 checkpoint head (#2479): codes went up raw above, the F32 row scales follow as-is.
static bool upload_lm_head_row_scales(const Tensor& head, const Tensor& norm, Tensor& sc,
                                      const UploadCtx& ctx) {
    if (!sc.data || sc.on_device)
        return true;
    void* d = wupload::lm_head_row_scales_ok(head, norm, sc)
                  ? scale_to_device(sc.data, sc.nbytes(), ctx.stream, ctx.gpu_allocs)
                  : nullptr;
    if (!d)
        IMP_LOG_ERROR("%s: refused or upload failed (head %s ndim %d, scales %s, norm %s)",
                      kLmHeadRowScaleTensor, qtype_name(head.qtype), head.ndim, qtype_name(sc.qtype),
                      qtype_name(norm.qtype));
    sc.data = d ? d : sc.data;
    sc.on_device = d != nullptr;
    return d != nullptr;
}

// ---------------------------------------------------------------------------
// Model::upload_weights_gpu phases
// ---------------------------------------------------------------------------

// Suspend-to-RAM log and warm sources for this pass; returns the on-disk cache g_warm may point into.
static std::unique_ptr<WeightSnapshot> arm_warm_sources_(Model& m, bool warm_cache,
                                                         const std::string& warm_cache_dir) {
    // Suspend-to-RAM: always log uploads (metadata only); consume an armed
    // warm snapshot for this pass if one matches (memory/weight_snapshot.h).
    if (!m.upload_log_)
        m.upload_log_ = std::make_unique<WeightUploadLog>();
    g_upload_log = m.upload_log_.get();
    if (WeightSnapshot* warm = weight_snapshot_take_armed()) {
        if (warm->matches(m)) {
            g_warm = warm;
            IMP_LOG_INFO("Warm resume: weight snapshot armed (%.2f GiB host)",
                         warm->total_bytes() / (1024.0 * 1024.0 * 1024.0));
        } else {
            IMP_LOG_WARN("Armed weight snapshot does not match this model (arch/layers) — ignoring");
        }
    }

    // On-disk warm cache (memory/weight_cache_file.h): consulted only when no
    // suspend snapshot is armed. Owns its blobs for the duration of this pass.
    std::unique_ptr<WeightSnapshot> disk_cache;
    if (!g_warm && warm_cache && !m.source_path_.empty()) {
        disk_cache = weight_cache_load(weight_cache_path_for(m.source_path_, warm_cache_dir), m);
        if (disk_cache)
            g_warm = disk_cache.get();
    }
    return disk_cache;
}

// Model-level tensors before Pass 1: embeddings, output norm / projection / row scales, encoder
// extras, the Qwen4Exp mixer and the Gemma-4 E-variant per-layer input tensors.
static bool upload_model_globals_(Model& m, const UploadCtx& ctx) {
    // --- Embeddings, output norm, output projection ---
    if (!upload_embeddings_and_output(m.tok_emb_, m.out_norm_, m.out_proj_, ctx)) {
        return false;
    }
    if (!upload_lm_head_row_scales(m.out_proj_, m.out_norm_, m.out_proj_row_scales_, ctx))
        return false;

    // --- Encoder embedder extras (#836, nomic-bert) ---
    for (auto* t : {&m.tok_emb_norm_, &m.tok_emb_norm_bias_, &m.token_types_}) {
        if (t->data && !t->on_device) {
            if (!upload_unquantized_weight(*t, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs)) {
                IMP_LOG_ERROR("Failed to upload encoder embedding norm/type tensor");
                return false;
            }
        }
    }

    // Gemma-4 E-variant PLE table (E4B 262144 x 10752, 5.25 GiB FP16): read 21 KiB per token, so
    // mapped pinned host memory (no-op without the table); the loop below uploads it on refusal.
    (void)place_embedding_on_host(m.pli_table_, ctx.host_pinned_allocs);
    // --- Qwen4Exp final hyper-connection mixer (BF16, no offset: the kernel applies 1 + W) and the
    // Gemma-4 E-variant per-layer input tensors (plain w norm) ---
    for (auto* t : {&m.hc_mixer_norm_, &m.hc_mixer_down_, &m.hc_mixer_up_, &m.pli_table_, &m.pli_model_proj_,
                    &m.pli_proj_norm_}) {
        if (t->data && !t->on_device) {
            if (!upload_unquantized_weight(*t, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs)) {
                IMP_LOG_ERROR("Failed to upload hyper_connection_mixer / per-layer input tensor");
                return false;
            }
        }
    }
    return true;
}

// One NVFP4 prequant scale tensor to the device; on failure it stays on host.
static void upload_scale_(Tensor& t, cudaStream_t stream, WeightSet& allocs, int& scale_count) {
    if (!t.data || t.on_device || t.numel() == 0)
        return;
    void* d_ptr = scale_to_device(t.data, t.nbytes(), stream, allocs);
    if (!d_ptr)
        return;  // stays on host
    t.data = d_ptr;
    t.on_device = true;
    scale_count++;
}

// Experts that stayed on host keep their micro-scales there: the expert cache stages both
// halves of an NVFP4 expert into one slot, so a scale in VRAM would be the wrong address
// space and wasted VRAM on a layer moved out precisely because it didn't fit. They are
// still pinned, in ONE slab per projection, for the same per-allocation discipline as the
// weights.
static void pin_host_proj_scales_(Model& m, int N, int layer, const char* kind) {
    size_t total = 0;
    std::vector<Tensor*> host_scales;
    host_scales.reserve(N);
    for (int e = 0; e < N; ++e) {
        std::string k = "L" + std::to_string(layer) + "." + kind + "." + std::to_string(e);
        auto it = m.nvfp4_scratch_.find(k);
        if (it == m.nvfp4_scratch_.end())
            return;
        Tensor& ws = it->second.weight_scale;
        if (!ws.data || ws.on_device || ws.numel() == 0)
            return;
        total += ws.nbytes();
        host_scales.push_back(&ws);
    }
    if (total == 0)
        return;
    // Same rule as the weights above: the device expert cache reads these
    // through a device view, so an unpinned scale keeps the whole layer on
    // the host LRU path. Skipped only when the host has no RAM to spare.
    if (!process_diag_moe_pin_host_experts() && !g_pin_host_experts_fits)
        return;  // stays on host, unpinned
    PinnedBuffer pin = PinnedBuffer::acquire(cuda_host_pinned_allocator(), total, HostPinnedKind::Mapped);
    if (pin.empty())
        return;  // stays on mmap: slower, still correct
    char* dst = static_cast<char*>(pin.data());
    for (Tensor* ws : host_scales) {
        const size_t b = ws->nbytes();
        std::memcpy(dst, ws->data, b);
        ws->data = dst;
        dst += b;
    }
    m.host_pinned_allocs_.push_back(std::move(pin));
}

// One (layer, projection) of NVFP4 expert micro-scales: host-resident experts pin, device
// experts get one contiguous device slab. Returns 1 when a device slab uploaded, else 0.
static int slab_proj_scales_(Model& m, std::vector<Tensor>& experts, int layer, const char* kind,
                             cudaStream_t stream, int& scale_count) {
    const int N = static_cast<int>(experts.size());
    if (N == 0)
        return 0;
    if (!experts[0].on_device) {
        pin_host_proj_scales_(m, N, layer, kind);
        return 0;
    }
    std::vector<NvFP4PreQuantWeight*> grp(N, nullptr);
    size_t e_ms = 0;
    for (int e = 0; e < N; ++e) {
        std::string k = "L" + std::to_string(layer) + "." + kind + "." + std::to_string(e);
        auto it = m.nvfp4_scratch_.find(k);
        if (it == m.nvfp4_scratch_.end())
            return 0;  // not NVFP4-prequant experts — leave to per-tensor upload
        Tensor& ws = it->second.weight_scale;
        if (!ws.data || ws.on_device || ws.numel() == 0)
            return 0;
        size_t b = ws.nbytes();
        if (e == 0)
            e_ms = b;
        else if (b != e_ms)
            return 0;  // ragged — bail, per-tensor upload still correct
        grp[e] = &it->second;
    }
    if (e_ms == 0)
        return 0;
    void* slab = nullptr;
    // Booked as WEIGHTS (gpt-oss-20b NVFP4: 72 slabs, 1139 MiB).
    if (weights_alloc(&slab, static_cast<size_t>(N) * e_ms, stream, /*in_scope=*/false) != cudaSuccess)
        return 0;
    // Single base alloc; ~Model frees it once.
    m.gpu_allocations_.adopt(slab, static_cast<size_t>(N) * e_ms);
    return static_cast<int>(upload_scale_slab(slab, grp, e_ms, stream, scale_count));
}

namespace {
// diagnostics.audit_nvfp4_scales: weight_scale_2 and input_scale stats over the prequant scratch.
struct Nvfp4ScaleAudit {
    float ws2_min = 1e30f, ws2_max = -1e30f, ws2_sum = 0.0f;
    int ws2_count = 0, ws2_zero = 0;
    std::vector<std::pair<std::string, float>> ws2_samples;
    // Same stats for input_scale (FP32 scalar per Linear, optional).
    float is_min = 1e30f, is_max = -1e30f, is_sum = 0.0f;
    int is_count = 0, is_zero = 0, is_present = 0;
    int is_scalar_count = 0, is_per_channel_count = 0;
    struct InputScaleSample {
        std::string name;
        int ndim = 0;
        int64_t shape[4] = {};
        size_t numel = 0;
        float first_val = 0.0f;
    };
    std::vector<InputScaleSample> is_samples;
};
}  // namespace

// Adds one scratch entry's host-side weight_scale_2 and input_scale to the audit stats.
static void audit_scale_stats_(Nvfp4ScaleAudit& a, const std::string& name, const NvFP4PreQuantWeight& sc) {
    // Audit weight_scale_2 BEFORE upload (it's still a host pointer).
    if (sc.weight_scale_2.data && !sc.weight_scale_2.on_device) {
        size_t n = sc.weight_scale_2.numel();
        const float* p = static_cast<const float*>(sc.weight_scale_2.data);
        for (size_t i = 0; i < n; ++i) {
            float v = p[i];
            if (v == 0.0f)
                a.ws2_zero++;
            a.ws2_min = std::min(a.ws2_min, v);
            a.ws2_max = std::max(a.ws2_max, v);
            a.ws2_sum += v;
            a.ws2_count++;
        }
        if (a.ws2_samples.size() < 8) {
            a.ws2_samples.emplace_back(name, p[0]);
        }
    }
    if (sc.input_scale.data && !sc.input_scale.on_device) {
        a.is_present++;
        size_t n = sc.input_scale.numel();
        if (n <= 1)
            a.is_scalar_count++;
        else
            a.is_per_channel_count++;
        const float* p = static_cast<const float*>(sc.input_scale.data);
        for (size_t i = 0; i < n; ++i) {
            float v = p[i];
            if (v == 0.0f)
                a.is_zero++;
            a.is_min = std::min(a.is_min, v);
            a.is_max = std::max(a.is_max, v);
            a.is_sum += v;
            a.is_count++;
        }
        if (a.is_samples.size() < 8) {
            Nvfp4ScaleAudit::InputScaleSample s;
            s.name = name;
            s.ndim = std::clamp(sc.input_scale.ndim, 0, 4);
            for (int d = 0; d < s.ndim; ++d)
                s.shape[d] = sc.input_scale.shape[d];
            s.numel = n;
            s.first_val = p[0];
            a.is_samples.push_back(std::move(s));
        }
    }
}

static void log_nvfp4_audit_(const Nvfp4ScaleAudit& a, size_t n_scratch) {
    if (a.ws2_count > 0) {
        IMP_LOG_INFO(
            "NVFP4 audit: weight_scale_2 stats — count=%d zeros=%d "
            "min=%.6g max=%.6g mean=%.6g",
            a.ws2_count, a.ws2_zero, a.ws2_min, a.ws2_max, a.ws2_sum / a.ws2_count);
        for (const auto& [n, v] : a.ws2_samples) {
            IMP_LOG_INFO("  sample: %s = %.6g", n.c_str(), v);
        }
    }
    if (a.is_count > 0) {
        IMP_LOG_INFO(
            "NVFP4 audit: input_scale present in %d/%zu Linears "
            "(scalar=%d per_channel=%d), "
            "stats — count=%d zeros=%d min=%.6g max=%.6g mean=%.6g",
            a.is_present, n_scratch, a.is_scalar_count, a.is_per_channel_count, a.is_count, a.is_zero,
            a.is_min, a.is_max, a.is_sum / a.is_count);
        for (const auto& s : a.is_samples) {
            // Checkpoint shapes are untrusted: 4 dims x 20 digits outgrow a fixed buffer (code-scanning #44).
            std::string shape_str = "[";
            for (int d = 0; d < s.ndim; ++d) {
                if (d > 0)
                    shape_str += ',';
                shape_str += std::to_string(s.shape[d]);
            }
            shape_str += ']';
            IMP_LOG_INFO("  sample: %s.input_scale ndim=%d shape=%s numel=%zu first=%.6g", s.name.c_str(),
                         s.ndim, shape_str.c_str(), s.numel, s.first_val);
        }
    } else {
        IMP_LOG_INFO(
            "NVFP4 audit: no input_scale tensors found "
            "(model uses purely dynamic input act-quant)");
    }
}

// Same rule as the slab path: a scale whose weight is host-resident stays on host, for
// experts declined for ragged shapes or a bailed-out projection. Asking the weight itself
// rather than tracking a parallel flag keeps the two in agreement (the failure mode behind
// both #1384 and #1403).
static bool weight_is_host_expert_(const Model& m, const std::string& name) {
    bool weight_is_host_expert = false;
    if (const auto ek = parse_expert_key(name); ek.valid && ek.layer < m.n_layers()) {
        const auto& L = m.layers_[ek.layer];
        const std::vector<Tensor>& vec = (ek.kind == NvFP4ExpertKey::Kind::Gate) ? L.expert_w_gate
                                         : (ek.kind == NvFP4ExpertKey::Kind::Up) ? L.expert_w_up
                                                                                 : L.expert_w_down;
        if (ek.expert < static_cast<int>(vec.size()))
            weight_is_host_expert = (vec[ek.expert].data != nullptr && !vec[ek.expert].on_device);
    }
    return weight_is_host_expert;
}

// Upload NVFP4 pre-quantized scale tensors. Single scratch map keyed by
// canonical slot name; replaced the per-layer NvFP4PreQuantWeight slots.
static void upload_nvfp4_scales_(Model& m, cudaStream_t stream) {
    int scale_count = 0;
    // Diagnostic (diagnostics.audit_nvfp4_scales): dumps per-slot weight_scale_2 (tensor-level
    // FP32 scalar) stats before upload, to bisect NVFP4 long-form bugs by comparing scale
    // ranges against a known-good model.
    const bool audit = imp::process_diag_audit_nvfp4_scales();
    Nvfp4ScaleAudit stats;
    if (audit) {
        stats.ws2_samples.reserve(8);
        stats.is_samples.reserve(8);
    }
    // NVFP4 MoE expert micro-scales: uploads one CONTIGUOUS slab per (layer, projection) so
    // experts[e].scales = base + e*e_ms. Otherwise each expert's weight_scale is a separate
    // cudaMallocAsync landing at non-adjacent addresses, forcing the decode-cache borrow to
    // allocate a contiguous copy and free the scattered originals at load time (#679 copy/free
    // dance). A single slab makes that borrow zero-copy; per-expert sub-blocks stay
    // byte-identical to individual uploads.
    {
        int moe_scale_slabs = 0;
        for (size_t i = 0; i < m.layers_.size(); ++i) {
            moe_scale_slabs += slab_proj_scales_(m, m.layers_[i].expert_w_gate, static_cast<int>(i),
                                                 "expert_w_gate", stream, scale_count);
            moe_scale_slabs += slab_proj_scales_(m, m.layers_[i].expert_w_up, static_cast<int>(i),
                                                 "expert_w_up", stream, scale_count);
            moe_scale_slabs += slab_proj_scales_(m, m.layers_[i].expert_w_down, static_cast<int>(i),
                                                 "expert_w_down", stream, scale_count);
        }
        if (moe_scale_slabs > 0)
            IMP_LOG_INFO(
                "NVFP4 MoE expert micro-scales: %d contiguous (layer,proj) slabs "
                "(zero-copy decode borrow, no load-time scale copy)",
                moe_scale_slabs);
    }
    for (auto& [name, sc] : m.nvfp4_scratch_) {
        if (audit)
            audit_scale_stats_(stats, name, sc);
        const bool weight_is_host_expert = weight_is_host_expert_(m, name);
        // A host expert's scale stays on host. The slab pass above already
        // pinned it per projection; if that pass declined (ragged shapes,
        // missing entry) it stays on the mmap, which is slower but correct.
        if (!weight_is_host_expert) {
            upload_scale_(sc.weight_scale, stream, m.gpu_allocations_, scale_count);
        }
        upload_scale_(sc.weight_scale_2, stream, m.gpu_allocations_, scale_count);
        // input_scale: Phase 0 reads the scalar from the mmap into Tensor::act_scale
        // (pre_dequant_phase0_nvfp4_loader.cpp); no GEMM reads the tensor. Uploaded in audit mode only.
        if (audit) {
            upload_scale_(sc.input_scale, stream, m.gpu_allocations_, scale_count);
        }
    }
    if (audit)
        log_nvfp4_audit_(stats, m.nvfp4_scratch_.size());
    if (scale_count > 0)
        IMP_LOG_INFO("NVFP4 prequant: uploaded %d scale tensors to GPU", scale_count);
}

// After the final sync: freed-source log, ready flag, warm-hit count and log, warm-cache write,
// closing log line.
static void finish_upload_(Model& m, const WeightSnapshot* disk_cache, bool warm_cache, bool fully_cold,
                           const std::string& warm_cache_dir) {
    if (g_upload_freed > 0)
        IMP_LOG_INFO(
            "Weight upload: freed %.1f MiB of fused expert sources, split pool still reserves %.1f MiB",
            g_upload_freed / (1024.0 * 1024.0),
            release_on_free_pool_reserved(ReleasePool::ExpertSplit) / (1024.0 * 1024.0));

    m.gpu_weights_ready_ = true;
    m.last_warm_hits_ = g_warm ? g_warm->hits() : 0;
    if (g_warm)
        IMP_LOG_INFO("Warm restore: %d uploads served from %s", g_warm->hits(),
                     disk_cache ? "the on-disk warm cache" : "the suspend snapshot");

    // Fully-cold load: persist the transformed records so the NEXT boot skips
    // the conversion work. Best-effort; skipped for models whose device
    // sources were mutated in place during upload (Gemma-4 fused split).
    if (warm_cache && fully_cold && !m.device_sources_mutated_ && !m.source_path_.empty())
        (void)weight_cache_write(m,
                                 weight_cache_path_for(m.source_path_, warm_cache_dir));  // best-effort, logs

    IMP_LOG_INFO("All model weights uploaded to GPU (%zu allocations)", m.gpu_allocations_.size());
}

}  // namespace imp::wupload::detail

namespace imp {

using namespace wupload::detail;  // upload pass state and phases (weight_upload_internal.h, above)

// ---------------------------------------------------------------------------
// Model::upload_weights_gpu
// ---------------------------------------------------------------------------

bool Model::upload_weights_gpu(QType compute_dtype, cudaStream_t stream, size_t expert_reserve_bytes,
                               bool warm_cache, const std::string& warm_cache_dir) {
    if (gpu_weights_ready_) {
        IMP_LOG_WARN("Weights already uploaded to GPU");
        return true;
    }

    IMP_LOG_INFO("Uploading model weights to GPU (%d layers)...", n_layers());
    g_upload_freed = 0;

    // Initialize pinned staging for fast H2D (especially on WSL2 where mmap can't be pinned).
    // StagingGuard provides RAII cleanup on all exit paths (including early return false).
    struct StagingGuard {
        PinnedStager stager;
        ~StagingGuard() {
            g_stager = nullptr;
            stager.destroy();
            g_cached_free_mem = 0;
            g_total_allocated = 0;
            g_vram_reserve = 0;
            g_upload_log = nullptr;
            g_warm = nullptr;
        }
    } staging_guard;

    std::unique_ptr<WeightSnapshot> disk_cache = arm_warm_sources_(*this, warm_cache, warm_cache_dir);
    const bool fully_cold = (g_warm == nullptr);

    // Use Engine's computed reserve (workspace + KV cache + SSM state + safety)
    // directly — no additional margin needed here.
    g_vram_reserve = expert_reserve_bytes;

    if (staging_guard.stager.init()) {
        g_stager = &staging_guard.stager;
        IMP_LOG_INFO("Pinned staging enabled (%dx %.0f MiB ring)", PinnedStager::ring(),
                     PinnedStager::chunk_size() / (1024.0 * 1024.0));
    } else {
        IMP_LOG_WARN("Pinned staging alloc failed, using default H2D path");
    }

    // Cache VRAM state to avoid per-tensor cudaMemGetInfo calls
    {
        // imp's own books, not the device (I4).
        const size_t free_mem = vram_planned_free_bytes();
        const size_t total_mem = vram_budget_total_bytes();
        vram_i4_probe("upload_start");
        g_cached_free_mem = free_mem;
        g_total_allocated = 0;
        IMP_LOG_DEBUG("VRAM at upload start: %.2f GiB free / %.2f GiB total",
                      free_mem / (1024.0 * 1024.0 * 1024.0), total_mem / (1024.0 * 1024.0 * 1024.0));
    }
    g_vram_reserve = pass1_upload_reserve(upload_batch_fit_, expert_reserve_bytes);

    // Qwen3.5/3.6 SafeTensors stores block-norm gammas as deltas (gamma = 1+W).
    // GGUF stores the post-+1 values directly. We bake the +1 in during the
    // BF16→FP16 upload conversion; F32-source norms (GGUF) are unaffected.
    // Which archs: the norm_gamma column of kArchRegistry (model.cpp), 5 rows DELTA.
    const float arch_norm_offset = norm_gamma_is_delta(config_.arch) ? 1.0f : 0.0f;
    const bool mxfp4_experts_deferred = (config_.arch == ModelArch::GPT_OSS);
    UploadCtx ctx{compute_dtype,
                  stream,
                  gpu_allocations_,
                  host_pinned_,
                  host_pinned_allocs_,
                  arch_norm_offset,
                  mxfp4_experts_deferred,
                  config_.is_nvfp4_prequant,
                  this};

    if (!upload_model_globals_(*this, ctx))
        return false;

    // Two-pass upload: Pass 1 uploads all non-expert per-layer weights (attention, FFN, norms,
    // SSM, shared experts, routing), whose VRAM cost is hard to estimate up front. Pass 2 reads
    // actual remaining VRAM via cudaMemGetInfo after Pass 1 and greedily uploads expert layers
    // until the budget is exhausted.

    // --- Pass 1: Non-expert per-layer weights (expert weights are uploaded in Pass 2 below) ---
    if (!upload_pass1_layers(*this, ctx))
        return false;
    if (mtp_head_joins_pass1(config_.n_experts) && mtp_)
        upload_mtp_head_checked(*mtp_, ctx);

    // Sync Pass 1 before measuring free VRAM for expert budget
    if (!sync_upload(stream, "pass-1"))
        return false;
    expert_reserve_bytes = fit_batch_after_pass1(upload_batch_fit_, expert_reserve_bytes);

    // Reset cached VRAM state — the dense upload pass consumed an unknown amount
    // of VRAM (including CUDA driver overhead, page tables, alignment).
    // Expert upload must use real cudaMemGetInfo for accurate budget enforcement.
    g_cached_free_mem = 0;
    g_total_allocated = 0;

    if (!upload_expert_weights(layers_, n_layers(), expert_reserve_bytes, ctx)) {
        return false;
    }
    upload_batch_fit_.host_experts_unpinned = !g_pin_host_experts_fits;

    if (config_.is_nvfp4_prequant)
        upload_nvfp4_scales_(*this, stream);

    if (!mtp_head_joins_pass1(config_.n_experts) && mtp_)
        upload_mtp_head_checked(*mtp_, ctx);

    // Final sync
    if (!sync_upload(stream, "final"))
        return false;
    finish_upload_(*this, disk_cache.get(), warm_cache, fully_cold, warm_cache_dir);
    return true;
}

}  // namespace imp
