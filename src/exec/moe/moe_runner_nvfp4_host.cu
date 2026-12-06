// Decode path for MoE layers whose NVFP4 experts live on host. The GGUF
// host-offload path (#1370) hands fused decode kernels the LRU cache's
// per-layer slot pool instead of the model's expert array (base+idx*stride,
// idx = slot index); NVFP4 experts had no such path, so a host-resident
// placement served WRONG (Phase 0 skipped promoting scales, the generic
// GEMM saw a scale-less weight and returned without multiplying, answering
// from whichever experts happened to be resident, exit code 0 - #1403
// refused the placement rather than serve it; this file replaces that refusal).
// An NVFP4 expert is TWO byte ranges (packed FP4 + FP8 E4M3 micro-scales),
// both addressed by the same slot index via separate bases/strides
// (layout: nvfp4_expert_offload.h). The one piece that does not fall out
// is the per-tensor scale: kernels read tensor_scales[idx] by the SAME
// index as the weight, so the checkpoint's per-expert array cannot be
// handed to a slot-indexed kernel; the cache keeps a per-slot mirror,
// updated whenever a slot's occupant changes.

#include "exec/moe/moe_runner.h"
#include "exec/layer_shape.h"
#include "model/model.h"
#include "core/dispatch_policy_fwd.h"
#include "core/config/moe.h"
#include "exec/moe/moe_runner_internal.h"
#include "exec/executor_helpers.h"
#include "exec/executor_kernels.h"
#include "exec/nvfp4_expert_offload.h"
#include "compute/activation.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/moe_routing.h"
#include "quant/nvfp4_gemm.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace imp {

namespace {
constexpr int kSlotIdxBatch = 64;
struct SlotIdxBatch {
    int n;
    int32_t v[kSlotIdxBatch];
};
__global__ void write_slot_idx_kernel(int32_t* dst, SlotIdxBatch b) {
    if (static_cast<int>(threadIdx.x) < b.n)
        dst[threadIdx.x] = b.v[threadIdx.x];
}
}  // namespace

// Refuses a placement nothing can serve (the #1403 gate), moved to where
// the answer is known: at weight-upload time whether a host-resident NVFP4
// layer can be served depends on the expert cache, sized later
// (init_weights runs before init_kv_cache), so the old gate refused every
// such placement outright. This check runs after pre-dequant, against the
// real tensors and cache, using the SAME predicates the dispatch uses, so
// a placement that passes here is one run_moe_decode_fast will actually route to the slot path.
void MoeRunner::verify_host_expert_placement() const {
    const auto& cfg = svc_.model->config();
    if (!cfg.is_nvfp4_prequant)
        return;  // GGUF-class experts have a staging fallback that is slow, not wrong.

    const int top_k = std::max(1, cfg.n_experts_active);
    int host_layers = 0, unservable = 0, first_bad = -1;
    for (int i = 0; i < cfg.n_layers; ++i) {
        const auto& L = svc_.model->layer(i);
        if (L.expert_w_up.empty() || !L.expert_w_up[0].data || L.expert_w_up[0].on_device)
            continue;
        ++host_layers;
        const bool has_gate = (!L.expert_w_gate.empty() && L.expert_w_gate[0].data != nullptr);
        const bool ok = nvfp4_host_experts_servable(L.expert_w_up) &&
                        nvfp4_host_experts_servable(L.expert_w_down) &&
                        (!has_gate || nvfp4_host_experts_servable(L.expert_w_gate)) &&
                        nvfp4_host_pool_ready(svc_.expert_cache, i, svc_.moe, top_k);
        if (!ok) {
            ++unservable;
            if (first_bad < 0)
                first_bad = i;
        }
    }

    if (unservable > 0) {
        const int need = kExpertProjCount * top_k;
        std::string msg = "NVFP4 experts are host-resident on ";
        msg += std::to_string(unservable);
        msg += " MoE layer(s) (first: layer ";
        msg += std::to_string(first_bad);
        msg +=
            ") that the expert cache cannot serve. Serving them anyway would skip those "
            "experts' GEMMs and answer from the rest, at exit code 0. The slot path needs at "
            "least ";
        msg += std::to_string(need);
        msg += " slots per layer (3 projections x top_k) and has ";
        msg += std::to_string(svc_.expert_cache.slots_per_layer_);
        msg +=
            ". Raise moe.expert_cache_budget_pct, reduce runtime.max_seq_len, pick a smaller "
            "KV dtype, or use a GGUF quantisation of this model.";
        throw std::runtime_error(msg);
    }

    if (host_layers > 0) {
        IMP_LOG_INFO(
            "NVFP4 experts: %d MoE layer(s) host-resident, served from the expert cache "
            "(%d slots/layer, %.2f MiB per slot)",
            host_layers, svc_.expert_cache.slots_per_layer_,
            svc_.expert_cache.slot_size_ / (1024.0 * 1024.0));
    }
}

// Stages one host-resident NVFP4 layer's experts into the device buffer:
// a whole projection in one transfer instead of two H2D per expert per
// projection (many small transfers below PCIe bandwidth). Only possible
// because sources are contiguous (moe.pin_host_experts lays a projection's
// experts back to back in one pinned slab, and a plain mmap usually does
// too); contiguity is CHECKED here, not assumed, or an interleaved
// checkpoint would silently read experts from the wrong addresses.
bool MoeRunner::init_device_expert_cache() {
    if (!svc_.expert_cache.pool_) {  // no pool: no host experts
        init_shexp_overlap_();       // resident NVFP4 experts fork the shared expert too
        return device_expert_cache_covers_host_layers();
    }
    const int top_k = std::max(1, svc_.model->config().n_experts_active);
    svc_.dev_expert_cache.set_host_pool_mib(moe_section(svc_.dispatch_policy()).host_expert_pool_mib);
    if (!svc_.dev_expert_cache.init(*svc_.model, svc_.expert_cache, svc_.vram, top_k)) {
        IMP_LOG_INFO(
            "Device expert cache: not built (no host-resident NVFP4 / GGUF layer in a mapped "
            "pinned slab, or the pool is too small); the host LRU path serves decode");
    } else if (const int warmed = svc_.dev_expert_cache.warm_full_layers(top_k, nullptr); warmed > 0) {
        IMP_LOG_INFO("Device expert cache: %d layer(s) hold every expert, all slots staged at load", warmed);
    }
    init_shexp_overlap_();
    init_gather_overlap_();
    return device_expert_cache_covers_host_layers();
}

bool MoeRunner::device_expert_cache_covers_host_layers() const {
    const auto& cfg = svc_.model->config();
    for (int i = 0; i < cfg.n_layers; ++i) {
        const auto& L = svc_.model->layer(i);
        const bool packed_host = L.expert_up_packed.data && !L.expert_up_packed.on_device;
        const bool view_host = !L.expert_w_up.empty() && L.expert_w_up[0].data && !L.expert_w_up[0].on_device;
        if ((packed_host || view_host) && !svc_.dev_expert_cache.layer_ready(i))
            return false;
    }
    return true;
}

bool MoeRunner::device_expert_cache_tiered() const {
    for (int i = 0; i < svc_.model->config().n_layers; ++i)
        if (svc_.dev_expert_cache.layer_tiered(i))
            return true;
    return false;
}

bool MoeRunner::stage_nvfp4_layer_(int layer, cudaStream_t stream, const int32_t* expert_offsets,
                                   StagedProj out[kExpertProjCount]) {
    for (int i = 0; i < kExpertProjCount; ++i)
        out[i] = StagedProj{};
    if (!svc_.moe.layer_stage_buf.get() || svc_.moe.layer_stage_proj_bytes == 0)
        return false;

    const auto& ly = svc_.model->layer(layer);
    const std::vector<Tensor>* projs[kExpertProjCount] = {&ly.expert_w_gate, &ly.expert_w_up,
                                                          &ly.expert_w_down};
    // Touched-only staging: the routing is known (expert_offsets on the device), so a
    // gather kernel copies just the experts with tokens, all three projections in one
    // launch, from the mapped pinned slabs. Whole-layer memcpys stay the fallback.
    bool touched_staged = false;
    if (expert_offsets && nvfp4_host_experts_servable(ly.expert_w_up) &&
        static_cast<int>(ly.expert_w_up.size()) <= svc_.moe.layer_stage_experts) {
        const auto& up0 = ly.expert_w_up[0];
        const auto layout = nvfp4_slot_layout(up0.shape[0], up0.shape[1] * 2);
        touched_staged = svc_.dev_expert_cache.stage_touched(
            layer, expert_offsets, static_cast<char*>(svc_.moe.layer_stage_buf.get()),
            svc_.moe.layer_stage_proj_bytes, layout.packed_bytes, layout.ms_bytes, stream);
    }
    bool any = false;
    for (int p = 0; p < kExpertProjCount; ++p) {
        const std::vector<Tensor>& experts = *projs[p];
        if (!nvfp4_host_experts_servable(experts))
            continue;  // non-gated model, or a projection this path cannot take
        const int ne = static_cast<int>(experts.size());
        if (ne > svc_.moe.layer_stage_experts)
            continue;  // buffer was sized for fewer experts

        const auto layout = nvfp4_slot_layout(experts[0].shape[0], experts[0].shape[1] * 2);
        const size_t pb = layout.packed_bytes, mb = layout.ms_bytes;
        if (static_cast<size_t>(ne) * (pb + mb) > svc_.moe.layer_stage_proj_bytes)
            continue;

        char* base = static_cast<char*>(svc_.moe.layer_stage_buf.get()) +
                     (static_cast<size_t>(p) * svc_.moe.layer_stage_proj_bytes);
        char* packed_dst = base;
        char* ms_dst = base + (static_cast<size_t>(ne) * pb);

        // Are the host experts laid out back to back? If so this is two
        // memcpys for the whole projection instead of 2*ne.
        bool packed_contig = true, ms_contig = true;
        for (int e = 1; e < ne && !touched_staged; ++e) {
            const char* w0 = static_cast<const char*>(experts[0].data);
            const char* s0 = static_cast<const char*>(experts[0].scales);
            if (static_cast<const char*>(experts[e].data) != w0 + (static_cast<size_t>(e) * pb))
                packed_contig = false;
            if (static_cast<const char*>(experts[e].scales) != s0 + (static_cast<size_t>(e) * mb))
                ms_contig = false;
            if (!packed_contig && !ms_contig)
                break;
        }

        if (touched_staged) {
            // already in the stage buffer (gather kernel above)
        } else if (packed_contig) {
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(packed_dst, experts[0].data, static_cast<size_t>(ne) * pb,
                                               cudaMemcpyHostToDevice, stream));
        } else {
            for (int e = 0; e < ne; ++e)
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(packed_dst + (static_cast<size_t>(e) * pb),
                                                   experts[e].data, pb, cudaMemcpyHostToDevice, stream));
        }
        if (touched_staged) {
        } else if (ms_contig) {
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ms_dst, experts[0].scales, static_cast<size_t>(ne) * mb,
                                               cudaMemcpyHostToDevice, stream));
        } else {
            for (int e = 0; e < ne; ++e)
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ms_dst + (static_cast<size_t>(e) * mb), experts[e].scales,
                                                   mb, cudaMemcpyHostToDevice, stream));
        }

        out[p].packed = packed_dst;
        out[p].ms = ms_dst;
        out[p].packed_stride = pb;
        out[p].ms_stride = mb;
        out[p].n_experts = ne;
        any = true;

        // Device-args view: the grouped GEMM reads SfAtom-ordered scale
        // factors and per-expert pointer arrays, neither of which staged bytes
        // carry. Building them here lets a host-resident layer take the same prefill path as a resident one.
        if (!svc_.moe.layer_stage_sf.get() || svc_.moe.layer_stage_sf_proj_bytes == 0)
            continue;
        const int64_t N = experts[0].shape[0];
        const int64_t K = experts[0].shape[1] * 2;
        const size_t sf_expert = nvfp4_sfatom_size(static_cast<int>(N), static_cast<int>(K));
        if (static_cast<size_t>(ne) * sf_expert > svc_.moe.layer_stage_sf_proj_bytes)
            continue;
        char* sf_base = static_cast<char*>(svc_.moe.layer_stage_sf.get()) +
                        (static_cast<size_t>(p) * svc_.moe.layer_stage_sf_proj_bytes);
        convert_nvfp4_moe_scales_to_sfatom(ms_dst, sf_base, ne, static_cast<int>(N), static_cast<int>(K),
                                           stream, expert_offsets);
        stage_ptrs_(p, 0, ne, packed_dst, pb, sf_base, sf_expert, stream);
        // The pointer arrays are filled from stack vectors, so this call is
        // not graph-capturable - which is fine, graphs are already off under
        // host-resident experts.
        out[p].sfatom_ready = true;
    }
    return any;
}

bool MoeRunner::stage_nvfp4_block_(int layer, int e0, int n, int p0, int p1, const int32_t* expert_offsets,
                                   cudaStream_t stream) {
    if (!svc_.moe.layer_stage_buf.get() || !svc_.moe.layer_stage_sf.get() || n <= 0)
        return false;
    const auto& ly = svc_.model->layer(layer);
    const std::vector<Tensor>* projs[kExpertProjCount] = {&ly.expert_w_gate, &ly.expert_w_up,
                                                          &ly.expert_w_down};
    const int slot_proj[2] = {p0, p1};
    const auto& up0 = ly.expert_w_up[0];
    const auto layout = nvfp4_slot_layout(up0.shape[0], up0.shape[1] * 2);
    // A layer whose cache holds every key: B pointers are written on the device, slot-resident
    // experts are read in place (Qwen4-35B-A3B: 432 MiB of copies per layer and chunk saved).
    bool b_on_device = false;
    const bool gathered = expert_offsets &&
                          svc_.dev_expert_cache.stage_touched_range(
                              layer, expert_offsets, static_cast<char*>(svc_.moe.layer_stage_buf.get()),
                              svc_.moe.layer_stage_proj_bytes, layout.packed_bytes, layout.ms_bytes, e0, n,
                              p0, p1, stream, svc_.moe.layer_stage_b_ptrs.get(),
                              svc_.moe.layer_stage_ptr_stride, &b_on_device,
                              svc_.moe.layer_stage_sfb_ptrs.get());
    // SFB pointers written with the B pointers: the GEMM reads the plain scales, no SfAtom conversion
    // (Qwen4-35B-A3B, 32 rows: convert 2.19 ms of a 17.2 ms decode step).
    svc_.moe.layer_stage_sf_raw = gathered && b_on_device;
    for (int z = 0; z < 2; ++z) {
        const int p = slot_proj[z];
        if (p < 0)
            continue;
        const std::vector<Tensor>& experts = *projs[p];
        if (!nvfp4_host_experts_servable(experts) || e0 + n > static_cast<int>(experts.size()))
            return false;
        const auto lay = nvfp4_slot_layout(experts[0].shape[0], experts[0].shape[1] * 2);
        const size_t pb = lay.packed_bytes, mb = lay.ms_bytes;
        if (!svc_.moe.layer_stage_sf_raw &&
            static_cast<size_t>(n) * (pb + mb) > svc_.moe.layer_stage_proj_bytes)
            return false;
        char* packed_dst = static_cast<char*>(svc_.moe.layer_stage_buf.get()) +
                           (static_cast<size_t>(z) * svc_.moe.layer_stage_proj_bytes);
        char* ms_dst = packed_dst + (static_cast<size_t>(n) * pb);
        if (!gathered) {
            for (int i = 0; i < n; ++i) {
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(packed_dst + (static_cast<size_t>(i) * pb),
                                                   experts[e0 + i].data, pb, cudaMemcpyHostToDevice, stream));
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ms_dst + (static_cast<size_t>(i) * mb),
                                                   experts[e0 + i].scales, mb, cudaMemcpyHostToDevice,
                                                   stream));
            }
        }
        const int64_t N = experts[0].shape[0];
        const int64_t K = experts[0].shape[1] * 2;
        const size_t sf_expert = nvfp4_sfatom_size(static_cast<int>(N), static_cast<int>(K));
        if (!svc_.moe.layer_stage_sf_raw &&
            static_cast<size_t>(n) * sf_expert > svc_.moe.layer_stage_sf_proj_bytes)
            return false;
        if (svc_.moe.layer_stage_sf_raw) {
            // The device wrote this span's pointers: a later SfAtom upload of the same span must not skip.
            const size_t off = (static_cast<size_t>(p) * svc_.moe.layer_stage_ptr_stride) + e0;
            if (off < svc_.moe.layer_stage_ptr_sig.size())
                svc_.moe.layer_stage_ptr_sig[off] = {};
            continue;
        }
        char* sf_base = static_cast<char*>(svc_.moe.layer_stage_sf.get()) +
                        (static_cast<size_t>(z) * svc_.moe.layer_stage_sf_proj_bytes);
        convert_nvfp4_moe_scales_to_sfatom(ms_dst, sf_base, n, static_cast<int>(N), static_cast<int>(K),
                                           stream, expert_offsets ? expert_offsets + e0 : nullptr);
        stage_ptrs_(p, e0, n, b_on_device ? nullptr : packed_dst, pb, sf_base, sf_expert, stream);
    }
    return true;
}

// B / SFB pointers of experts [e0, e0 + n) of projection p, staged at packed / sf: a pure function of
// the staging layout, so uploaded only when it differs from the last upload for that span.
// packed == nullptr: the staging kernel wrote the B pointers on the device, only SFB is uploaded.
void MoeRunner::stage_ptrs_(int p, int e0, int n, const char* packed, size_t pb, const char* sf, size_t sfe,
                            cudaStream_t stream) {
    const size_t off = (static_cast<size_t>(p) * svc_.moe.layer_stage_ptr_stride) + e0;
    const MoEWorkspace::StagePtrSig sig{packed, sf, pb, sfe, n};
    if (off < svc_.moe.layer_stage_ptr_sig.size() && svc_.moe.layer_stage_ptr_sig[off] == sig)
        return;
    std::vector<const void*> hb(n), hsfb(n);
    for (int i = 0; i < n; ++i) {
        hb[i] = packed != nullptr ? packed + (static_cast<size_t>(i) * pb) : nullptr;
        hsfb[i] = sf + (static_cast<size_t>(i) * sfe);
    }
    if (packed != nullptr)
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(static_cast<void*>(svc_.moe.layer_stage_b_ptrs.get() + off),
                                           static_cast<const void*>(hb.data()), n * sizeof(const void*),
                                           cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(static_cast<void*>(svc_.moe.layer_stage_sfb_ptrs.get() + off),
                                       static_cast<const void*>(hsfb.data()), n * sizeof(const void*),
                                       cudaMemcpyHostToDevice, stream));
    if (off < svc_.moe.layer_stage_ptr_sig.size())
        svc_.moe.layer_stage_ptr_sig[off] = sig;
}

// Alpha row of `layer` ([kExpertProjCount * n_experts] tensor scales, fixed after load), uploaded
// on the layer's first staging.
float* MoeRunner::stage_alpha_row_(int layer, cudaStream_t stream) {
    if (!svc_.moe.layer_stage_alpha.get())
        return nullptr;
    const size_t stride = static_cast<size_t>(svc_.moe.layer_stage_ptr_stride);
    float* row = svc_.moe.layer_stage_alpha.get() + (static_cast<size_t>(layer) * kExpertProjCount * stride);
    if (layer >= static_cast<int>(svc_.moe.layer_stage_alpha_filled.size()) ||
        svc_.moe.layer_stage_alpha_filled[layer])
        return row;
    const auto& ly = svc_.model->layer(layer);
    const std::vector<Tensor>* projs[kExpertProjCount] = {&ly.expert_w_gate, &ly.expert_w_up,
                                                          &ly.expert_w_down};
    // alpha = weight x static act scale of the projection's input (gate|up shared, down its own).
    const MoEWorkspace::ActScales las = svc_.moe.act_scales(layer);
    const float act[kExpertProjCount] = {las.gu, las.gu, las.dn};
    std::vector<float> h(kExpertProjCount * stride, 1.0f);
    for (int p = 0; p < kExpertProjCount; ++p)
        for (size_t e = 0; e < std::min(stride, projs[p]->size()); ++e)
            h[(p * stride) + e] = (*projs[p])[e].tensor_scale * act[p];
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(row, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    svc_.moe.layer_stage_alpha_filled[layer] = 1;
    return row;
}

bool MoeRunner::run_staged_blocks_(int layer, cudaStream_t stream, const MoeFfnContext& ctx,
                                   const std::function<bool(ExpertProj, int, int)>& gemm,
                                   const std::function<void()>& act_quantize) {
    // Stage gate+up of one expert block, run both GEMMs on it, next block; then down per block.
    // Each projection still crosses PCIe once; the buffer holds 2 projections of one block.
    const auto* offs = static_cast<const int32_t*>(ctx.routing.expert_offsets.data);
    // A layer staged in place runs all experts as one block (Qwen4-35B-A3B, 32 streams: 4 -> 1 grouped GEMM
    // per projection, ITL p50 15.7 -> 14.0 ms).
    const bool one_block = svc_.dev_expert_cache.stages_in_place(layer) &&
                           svc_.moe.layer_stage_sfb_ptrs.get();
    const int ne = ctx.ne, blk = one_block ? ne : svc_.moe.layer_stage_experts;
    const int gate_p = std::to_underlying(ExpertProj::Gate), up_p = std::to_underlying(ExpertProj::Up);
    bool ok = blk > 0;
    for (int e0 = 0; ok && e0 < ne; e0 += blk) {
        const int n = std::min(blk, ne - e0);
        ok = ctx.non_gated_experts ? stage_nvfp4_block_(layer, e0, n, up_p, -1, offs, stream)
                                   : stage_nvfp4_block_(layer, e0, n, gate_p, up_p, offs, stream);
        ok = ok && (ctx.non_gated_experts || gemm(ExpertProj::Gate, e0, n)) && gemm(ExpertProj::Up, e0, n);
    }
    if (!ok)
        return false;
    act_quantize();
    for (int e0 = 0; ok && e0 < ne; e0 += blk) {
        const int n = std::min(blk, ne - e0);
        ok = stage_nvfp4_block_(layer, e0, n, std::to_underlying(ExpertProj::Down), -1, offs, stream) &&
             gemm(ExpertProj::Down, e0, n);
    }
    return ok;
}

// Stages a host-resident layer for prefill and reports whether it can
// carry the grouped NVFP4 path. Staged once per MoE call, carried on ctx, so a
// legacy fallback doesn't re-transfer the same bytes. The staged weights
// live in the staging buffer, not the registry, which is why the grouped-path
// entry predicate (covers_ids) cannot see them.
bool MoeRunner::stage_layer_for_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    // Chunked buffer: the grouped NVFP4 dispatch stages expert blocks itself (stage_nvfp4_block_).
    if (svc_.moe.layer_stage_slots == 2) {
        const auto& ly = svc_.model->layer(layer);
        ctx.staged_blocks = ctx.n > 1 && svc_.moe.layer_stage_buf.get() && svc_.moe.layer_stage_sf.get() &&
                            svc_.moe.layer_stage_b_ptrs.get() &&
                            nvfp4_host_experts_servable(ly.expert_w_up) &&
                            nvfp4_host_experts_servable(ly.expert_w_down) &&
                            (ctx.non_gated_experts || nvfp4_host_experts_servable(ly.expert_w_gate)) &&
                            static_cast<int>(ly.expert_w_up.size()) <= svc_.moe.layer_stage_ptr_stride;
        if (ctx.staged_blocks)
            ctx.staged_alpha = stage_alpha_row_(layer, stream);
        return ctx.staged_blocks;
    }
    if (!ctx.staged_done && ctx.n > 1 && svc_.moe.layer_stage_buf.get())
        ctx.staged_done = stage_nvfp4_layer_(layer, stream,
                                             static_cast<const int32_t*>(ctx.routing.expert_offsets.data),
                                             ctx.staged);
    if (!ctx.staged_done)
        return false;
    ctx.staged_alpha = stage_alpha_row_(layer, stream);
    const auto ready = [&](ExpertProj p) { return ctx.staged[std::to_underlying(p)].sfatom_ready; };
    return ready(ExpertProj::Up) && ready(ExpertProj::Down) &&
           (ctx.non_gated_experts || ready(ExpertProj::Gate));
}

// Presents a staged layer to the grouped NVFP4 prefill as if
// device-resident: the staging pass already wrote per-expert pointer and
// alpha arrays, this just slices them per projection.
bool MoeRunner::build_staged_device_args_(const MoeFfnContext& ctx, bool non_gated,
                                          MoEWorkspace::PerLayerNvfp4DeviceArgsCache& out) const {
    if (!(ctx.staged_done || ctx.staged_blocks) || !svc_.moe.layer_stage_b_ptrs.get() ||
        svc_.moe.layer_stage_ptr_stride <= 0 || !ctx.staged_alpha)
        return false;
    const auto ready = [&](ExpertProj p) { return ctx.staged[std::to_underlying(p)].sfatom_ready; };
    if (!ctx.staged_blocks &&
        (!ready(ExpertProj::Up) || !ready(ExpertProj::Down) || (!non_gated && !ready(ExpertProj::Gate))))
        return false;

    const size_t stride = static_cast<size_t>(svc_.moe.layer_stage_ptr_stride);
    const auto at = [&](ExpertProj p) { return static_cast<size_t>(std::to_underlying(p)) * stride; };
    out.d_gate_B_ptrs = svc_.moe.layer_stage_b_ptrs.get() + at(ExpertProj::Gate);
    out.d_gate_SFB_ptrs = svc_.moe.layer_stage_sfb_ptrs.get() + at(ExpertProj::Gate);
    out.d_gate_alpha = ctx.staged_alpha + at(ExpertProj::Gate);
    out.d_up_B_ptrs = svc_.moe.layer_stage_b_ptrs.get() + at(ExpertProj::Up);
    out.d_up_SFB_ptrs = svc_.moe.layer_stage_sfb_ptrs.get() + at(ExpertProj::Up);
    out.d_up_alpha = ctx.staged_alpha + at(ExpertProj::Up);
    out.d_down_B_ptrs = svc_.moe.layer_stage_b_ptrs.get() + at(ExpertProj::Down);
    out.d_down_SFB_ptrs = svc_.moe.layer_stage_sfb_ptrs.get() + at(ExpertProj::Down);
    out.d_down_alpha = ctx.staged_alpha + at(ExpertProj::Down);
    out.ready = true;
    return true;
}

namespace {

// Point an NvFP4MoEQuantResult at one layer's slot pool. `ms_off` is where a
// slot's micro-scale block starts; the cache filled the slot with the same
// value, and disagreeing about it is fatal there rather than silent here.
NvFP4MoEQuantResult pool_view(char* layer_pool, size_t slot_size, size_t ms_off, float* slot_scales,
                              int slots_per_layer, int64_t N, int64_t K) {
    NvFP4MoEQuantResult r;
    r.packed_data = layer_pool;
    r.micro_scales = layer_pool + ms_off;
    r.tensor_scales = slot_scales;
    r.n_experts = slots_per_layer;
    r.N = N;
    r.K = K;
    r.expert_stride_packed = slot_size;
    r.expert_stride_ms = slot_size;
    r.borrowed = true;  // every pointer belongs to the cache
    return r;
}

}  // namespace

void MoeRunner::run_moe_decode_nvfp4_host(const MoeDecodeNvfp4HostArgs& a) {
    const auto& [layer, stream, d, eff, top_k, routing_p, no_p, h_p, r_p, moe_use_fp32_residual,
                 will_skip_residual_copy, residual_fused_p, non_gated_experts, n_rows] = a;
    const MoeRoutingResult& routing = *routing_p;
    const Tensor& no = *no_p;
    Tensor& h = *h_p;
    const Tensor& r = *r_p;
    bool& residual_fused = *residual_fused_p;
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    const int32_t* expert_indices = static_cast<const int32_t*>(routing.expert_indices.data);
    const float* expert_weights = static_cast<const float*>(routing.expert_weights.data);

    half* norm_ptr = static_cast<half*>(no.data);
    half* gate_buf = static_cast<half*>(svc_.moe.expert_gate.data);   // [n_rows * top_k, eff]
    half* up_buf = static_cast<half*>(svc_.moe.expert_up.data);       // [n_rows * top_k, eff]
    half* act_buf = static_cast<half*>(svc_.moe.expert_swiglu.data);  // [n_rows * top_k, eff]
    half* down_buf = static_cast<half*>(svc_.moe.expert_down.data);   // [n_rows * top_k, d]

    size_t ms_off[kExpertProjCount] = {0, 0, 0};
    const bool use_dev = svc_.dev_expert_cache.layer_ready(layer);
    IMP_CHECK(use_dev || n_rows == 1,
              "MoE NVFP4 host decode: %d rows need the device expert cache (layer %d)", n_rows, layer);
    bool overlap = false;
    if (use_dev) {
        // Routing -> slots -> gather on the device; nothing of this layer's staging touches
        // the host (expert_cache_device.h).
        overlap = stage_dev_experts_(layer, expert_indices, top_k, n_rows, non_gated_experts, ms_off,
                                     norm_ptr, stream);
    } else {
        // Establishing residency needs the routing on the host, so this path pays
        // one D2H + sync per layer - the same one the GGUF slot path pays, and the
        // reason CUDA graphs stay disabled under host-resident experts.
        moe_host_args_capture_guard(stream);
        const size_t readback_bytes = static_cast<size_t>(top_k) * sizeof(int32_t);
        if (svc_.moe.h_routing_readback.bytes() < readback_bytes)
            svc_.moe.h_routing_readback = PinnedBuffer::acquire(cuda_host_pinned_allocator(), readback_bytes);
        std::vector<int32_t> h_experts_fallback;
        int32_t* h_experts = svc_.moe.h_routing_readback.as<int32_t>();
        if (!h_experts) {
            h_experts_fallback.resize(top_k);
            h_experts = h_experts_fallback.data();
        }
        moe_host_args_ok_or_throw(cudaMemcpyAsync(h_experts, expert_indices, readback_bytes,
                                                  cudaMemcpyDeviceToHost, stream),
                                  "nvfp4 host experts");
        moe_host_args_ok_or_throw(cudaStreamSynchronize(stream), "nvfp4 host experts");

        std::vector<int32_t> h_slots(static_cast<size_t>(kExpertProjCount) * top_k, -1);

        auto stage = [&](const std::vector<Tensor>& experts, ExpertProj proj) -> bool {
            const int proj_idx = std::to_underlying(proj);
            if (experts.empty() || !experts[0].data)
                return true;  // non-gated model has no gate projection
            const auto layout = nvfp4_slot_layout(experts[0].shape[0], experts[0].shape[1] * 2);
            ms_off[proj_idx] = layout.packed_off();
            const int off = proj_idx * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int e = h_experts[k];
                if (e < 0 || e >= static_cast<int>(experts.size()))
                    return false;
                const Tensor& w = experts[e];
                // packed_ptr identifies the projection; expert 0's address is
                // stable and unique per (layer, projection).
                ExpertCacheKey ck{experts[0].data, e};
                void* p = svc_.expert_cache.get_or_load_nvfp4(layer, proj, ck, w.data, layout.packed_bytes,
                                                              w.scales, layout.ms_bytes, layout.packed_off(),
                                                              w.tensor_scale, stream);
                if (!p)
                    return false;
                h_slots[off + k] = svc_.expert_cache.slot_in_layer(layer, p);
            }
            return true;
        };

        if (!stage(ly.expert_w_gate, ExpertProj::Gate) || !stage(ly.expert_w_up, ExpertProj::Up) ||
            !stage(ly.expert_w_down, ExpertProj::Down)) {
            // Unreachable by construction: the dispatch predicate checked every
            // precondition, and staging can only fail on an out-of-range expert id.
            // IMP_CHECK (abort), not IMP_LOG_FATAL (logs only): falling through would
            // hand a HOST pointer to a kernel, which is state corruption, not a failable request.
            IMP_CHECK(false,
                      "MoE NVFP4 host decode: experts could not be staged into the LRU pool (layer %d, "
                      "top_k %d, slots/layer %d). The dispatch predicate and this path have diverged.",
                      layer, top_k, svc_.expert_cache.slots_per_layer_);
        }

        // Scales and slot indices reach the device as kernel parameters: an H2D from a host
        // vector is a pageable copy and syncs the stream before it runs (48 drains per token).
        svc_.expert_cache.flush_staging(stream);
        for (size_t off = 0; off < h_slots.size(); off += kSlotIdxBatch) {
            SlotIdxBatch b{};
            b.n = static_cast<int>(std::min<size_t>(kSlotIdxBatch, h_slots.size() - off));
            std::copy_n(h_slots.begin() + static_cast<std::ptrdiff_t>(off), b.n, b.v);
            write_slot_idx_kernel<<<1, kSlotIdxBatch, 0, stream>>>(svc_.moe.d_slot_idx.get() + off, b);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }  // host staging

    char* layer_pool = svc_.expert_cache.layer_pool(layer);
    float* slot_scales = svc_.expert_cache.layer_slot_scales(layer);
    const size_t slot_size = svc_.expert_cache.slot_size_;
    const int slots_per_layer = svc_.expert_cache.slots_per_layer_;

    // nk slots per projection; slot j reads input row j / top_k (x_stride d, the same row for n_rows 1).
    const int nk = n_rows * top_k;
    const int32_t* gate_idx = svc_.moe.d_slot_idx.get();
    const int32_t* up_idx = svc_.moe.d_slot_idx.get() + nk;
    const int32_t* down_idx = svc_.moe.d_slot_idx.get() + (static_cast<ptrdiff_t>(2) * nk);

    const NvFP4MoEQuantResult up_view = pool_view(layer_pool, slot_size,
                                                  ms_off[std::to_underlying(ExpertProj::Up)], slot_scales,
                                                  slots_per_layer, eff, d);
    const NvFP4MoEQuantResult down_view = pool_view(layer_pool, slot_size,
                                                    ms_off[std::to_underlying(ExpertProj::Down)], slot_scales,
                                                    slots_per_layer, d, eff);

    if (!non_gated_experts) {
        const NvFP4MoEQuantResult gate_view = pool_view(layer_pool, slot_size,
                                                        ms_off[std::to_underlying(ExpertProj::Gate)],
                                                        slot_scales, slots_per_layer, eff, d);
        // gate and up sit in DIFFERENT slots, so the one-index fused gate+up
        // kernel cannot express both. Two decodes still collapse 2*top_k
        // weight launches into 2 - the same trade the GGUF slot path makes.
        // flags != null: only entries with flags[j] == want (0 = all three projections hit).
        // The activation covers all nk entries in both passes: it writes act_buf, never its inputs.
        auto gated = [&](const int32_t* flags, int want) {
            gemv_nvfp4_moe_decode(gate_view, gate_idx, norm_ptr, gate_buf, eff, d, /*x_stride=*/d, nk, stream,
                                  /*x_group=*/top_k, flags, want);
            gemv_nvfp4_moe_decode(up_view, up_idx, norm_ptr, up_buf, eff, d, /*x_stride=*/d, nk, stream,
                                  /*x_group=*/top_k, flags, want);
            apply_expert_activation(gate_buf, up_buf, act_buf, /*non_gated=*/false, nk, eff,
                                    svc_.compute_dtype, cfg.ffn_activation, stream);
            const int x_group = 1;  // down reads its own entry's activation row
            gemv_nvfp4_moe_decode(down_view, down_idx, act_buf, down_buf, d, eff, /*x_stride=*/eff, nk,
                                  stream, x_group, flags, want);
        };
        if (overlap) {
            gated(svc_.moe.entry_miss(), 0);
            IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, gather_overlap_.gathered, 0));
            gated(svc_.moe.entry_miss(), 1);
        } else {
            gated(nullptr, 0);
        }
    } else {
        gemv_nvfp4_moe_decode(up_view, up_idx, norm_ptr, up_buf, eff, d, /*x_stride=*/d, nk, stream,
                              /*x_group=*/top_k);
        int64_t act_shape[2] = {static_cast<int64_t>(nk), static_cast<int64_t>(eff)};
        Tensor up_t(up_buf, svc_.compute_dtype, 2, act_shape, true);
        relu_sqr_inplace(up_t, stream);
        gemv_nvfp4_moe_decode(down_view, down_idx, up_buf, down_buf, d, eff, /*x_stride=*/eff, nk, stream);
    }

    const bool has_shared_expert = (ly.w_up_shared.data != nullptr);
    const void* res_ptr = (has_shared_expert || moe_use_fp32_residual)
                              ? nullptr
                              : (will_skip_residual_copy ? h.data : r.data);
    moe_weighted_sum_residual(down_buf, expert_weights, res_ptr, h.data, d, top_k, stream, n_rows);
    if (!has_shared_expert && !moe_use_fp32_residual)
        residual_fused = true;
}

// Rows a verify step may run through the per-row n == 1 path: MTP k <= 7. Past it the
// per-row launches (7 per row per layer) cost more than they save; the staged path takes over.
constexpr int kHostDecodeRowsMax = 8;

bool MoeRunner::host_decode_rows_ok_(int layer, int n, int top_k) const {
    return n > 1 && n <= kHostDecodeRowsMax && svc_.compute_dtype == QType::F16 &&
           !svc_.model->profile().moe_expert_bias_glu &&
           nvfp4_host_decode_ready(svc_.model->layer(layer), layer, svc_.expert_cache, svc_.moe, top_k);
}

int MoeRunner::moe_host_rows_capture_max() const {
    const auto& cfg = svc_.model->config();
    bool any = false;
    for (int i = 0; i < cfg.n_layers; ++i) {
        if (!layer_is_moe(svc_.model->layer(i)))
            continue;
        if (!host_decode_rows_ok_(i, 2, cfg.n_experts_active))
            return 0;
        any = true;
    }
    return any && device_expert_cache_covers_host_layers() ? kHostDecodeRowsMax : 0;
}

// Row r reads routing [r * top_k, (r + 1) * top_k) (token order: n > 1 routing sorts into separate
// arrays) and writes its own row of h; the shared expert and residual follow in phase 8 for all rows.
void MoeRunner::run_moe_decode_rows_host_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    // All rows in one resolve (each missed expert gathered once) and one GEMV set: 8 rows took
    // 8 x (resolve + gather + 3 GEMV + activation + sum) launches per layer.
    const int nk3 = kExpertProjCount * ctx.n * ctx.top_k;
    if (svc_.dev_expert_cache.layer_ready(layer) && !svc_.dev_expert_cache.layer_tiered(layer) &&
        ctx.n <= kDevExpertMaxRows && svc_.expert_cache.slots_per_layer_ >= nk3 &&
        svc_.moe.d_slot_idx_count >= nk3) {
        (void)fork_shared_expert_(layer, stream, ctx.d, ctx.no);  // joined in phase 8
        run_moe_decode_nvfp4_host({.layer = layer,
                                   .stream = stream,
                                   .d = ctx.d,
                                   .eff = ctx.eff,
                                   .top_k = ctx.top_k,
                                   .routing = &ctx.routing,
                                   .no = &ctx.no,
                                   .h = &ctx.h,
                                   .r = &ctx.r,
                                   .moe_use_fp32_residual = ctx.moe_use_fp32_residual,
                                   .will_skip_residual_copy = ctx.will_skip_residual_copy,
                                   .residual_fused = &ctx.residual_fused,
                                   .non_gated_experts = ctx.non_gated_experts,
                                   .n_rows = ctx.n});
        return;
    }
    const size_t row_bytes = static_cast<size_t>(ctx.d) * ctx.es;
    auto row = [&](const Tensor& t, int i) {
        const int64_t shape[2] = {1, ctx.d};
        return Tensor(static_cast<char*>(t.data) + (i * row_bytes), t.qtype, 2, shape, true);
    };
    for (int i = 0; i < ctx.n; ++i) {
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (moe_routing.h)
        MoeRoutingResult rr = ctx.routing;
        const int64_t rs[1] = {ctx.top_k};
        rr.expert_indices = Tensor(static_cast<int32_t*>(ctx.routing.expert_indices.data) +
                                       (static_cast<ptrdiff_t>(i) * ctx.top_k),
                                   QType::INT32, 1, rs, true);
        rr.expert_weights = Tensor(static_cast<float*>(ctx.routing.expert_weights.data) +
                                       (static_cast<ptrdiff_t>(i) * ctx.top_k),
                                   QType::F32, 1, rs, true);
        Tensor no = row(ctx.no, i);
        Tensor h = row(ctx.h, i);
        Tensor r = row(ctx.r, i);
        run_moe_decode_nvfp4_host({.layer = layer,
                                   .stream = stream,
                                   .d = ctx.d,
                                   .eff = ctx.eff,
                                   .top_k = ctx.top_k,
                                   .routing = &rr,
                                   .no = &no,
                                   .h = &h,
                                   .r = &r,
                                   .moe_use_fp32_residual = ctx.moe_use_fp32_residual,
                                   .will_skip_residual_copy = ctx.will_skip_residual_copy,
                                   .residual_fused = &ctx.residual_fused,
                                   .non_gated_experts = ctx.non_gated_experts});
    }
}

}  // namespace imp
