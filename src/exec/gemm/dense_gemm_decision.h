#pragma once

#include "compute/dispatch_paths.h"  // DensePath
#include "core/qtype.h"
#include "core/storage_tier.h"

#include <cstdint>

// Pure host model of the dense GEMM ladder (GemmRouter::gemm_via_handle_, gemm_router_dispatch.cpp):
// the router builds DenseGemmFacts, launches the path select_dense_path names, and on a launch-time
// refusal marks it declined and asks again. Covered by tests/test_dense_gemm_decision.cpp on the CPU.

namespace imp {

static_assert(static_cast<int>(DensePath::COUNT) <= 64, "DenseGemmFacts::declined is one 64-bit mask");

// Everything the ladder reads before a launch. Tiers arrive resolved (Undefined -> primary).
struct DenseGemmFacts {
    // The call.
    int M = 0;  // input rows
    float beta = 0.0f;
    bool in_f16 = false;
    bool out_f16 = false;
    bool out_f32 = false;
    bool decode_rows = false;          // GemmMode::decode_rows
    bool spec_verify = false;          // GemmMode::spec_verify
    bool spec_verify_small_m = false;  // GemmContext::spec_verify_small_m
    bool verify_smallm = false;    // captured verify rows above kSpecVerifyA16MaxRows take the small-M block
    bool verify_a16_rows = false;  // M <= kSpecVerifyA16MaxRows
    // The handle.
    StorageTier primary = StorageTier::Undefined;
    StorageTier decode = StorageTier::Undefined;
    StorageTier prefill = StorageTier::Undefined;
    QType source_qtype = QType::NONE;
    bool has_source = false;
    bool has_source_scales = false;
    bool source_released = false;     // Phase 4b freed the source
    bool source_dequantable = false;  // dequant_gpu_supported(source_qtype): a GGUF source
    bool has_sfatom_sf = false;       // payload.nvfp4_sfatom.sf
    // Its cache entries.
    bool has_mxfp8_prefill = false;
    bool has_nvfp4_prefill = false;
    bool has_i8b32 = false;
    bool has_nvfp4 = false;
    bool has_fp8 = false;
    bool fp8_row_scales = false;
    bool has_fp16 = false;
    bool q8_planes_only = false;  // dropped Q8_0 source
    // Gates that read scratch, maps or policy, evaluated by the router.
    bool mxfp8_copy_ok = false;   // mxfp8_prefill_copy_ok
    bool nvfp4_copy_ok = false;   // nvfp4_prefill_copy_routes, F16 in / out, beta 0
    bool source_gemv_ok = false;  // source_gemv preconditions (scratch, quantized source, stride)
    bool smallm_weight = false;   // smallm_weight() (smallm_policy.h)
    int smallm_k = 0;             // K of that NVFP4 view
    bool smallm_a4 = true;        // gemm.nvfp4_smallm_a4
    bool dp4a_fits = false;       // q8_1 / d8 prefill scratch and smem fit M x K
    bool prompt_a16_ok = false;   // gemm.nvfp4_prompt_a16_attn view, F16 in / out, shapes match
    // Paths whose kernel refused at launch in this call.
    uint64_t declined = 0;

    [[nodiscard]] constexpr bool refused(DensePath p) const {
        return (declined >> static_cast<unsigned>(p)) & 1u;
    }
    constexpr void decline(DensePath p) { declined |= uint64_t{1} << static_cast<unsigned>(p); }
};

// True for the 11 exits a kernel can still refuse at launch; every other exit always serves.
[[nodiscard]] constexpr bool dense_path_can_decline(DensePath p) {
    switch (p) {
        case DensePath::MXFP8_PREFILL_COPY:
        case DensePath::NVFP4_PREFILL_COPY:
        case DensePath::GEMV_I8B32:
        case DensePath::SOURCE_GEMV:
        case DensePath::SMALLM_A16:
        case DensePath::SMALLM_A4:
        case DensePath::GGUF_IN_PLACE:
        case DensePath::IMMA_SOURCE:
        case DensePath::NVFP4_PROMPT_A16:
        case DensePath::NVFP4_TILE:
        case DensePath::GEMV_FP8_ROWS:
            return true;
        default:
            return false;
    }
}

namespace dense_detail {

// Ahead of the tier split: the GDN prefill copies (M > 32) and the gemm.i8_attn_proj decode copy
// (M = 1, or <= 16 generated / draft rows; prompt rows keep the 16-bit source).
[[nodiscard]] constexpr DensePath ahead_of_tiers(const DenseGemmFacts& f) {
    if (f.M > 32 && f.has_mxfp8_prefill && f.mxfp8_copy_ok && !f.refused(DensePath::MXFP8_PREFILL_COPY))
        return DensePath::MXFP8_PREFILL_COPY;
    if (f.M > 32 && f.has_nvfp4_prefill && f.nvfp4_copy_ok && !f.refused(DensePath::NVFP4_PREFILL_COPY))
        return DensePath::NVFP4_PREFILL_COPY;
    if (f.has_i8b32 && f.beta == 0.0f && f.in_f16 && f.out_f16 &&
        (f.M == 1 || (f.M <= 16 && f.decode_rows)) && !f.refused(DensePath::GEMV_I8B32))
        return DensePath::GEMV_I8B32;
    return DensePath::UNSET;
}

// Undefined primary tier (budget exhausted): the Q4_K token GEMV in place, else the uncached fallback.
[[nodiscard]] constexpr DensePath undefined_tier(const DenseGemmFacts& f) {
    if (f.source_qtype == QType::Q4_K && f.M == 1 && f.beta == 0.0f && f.source_gemv_ok &&
        !f.refused(DensePath::SOURCE_GEMV))
        return DensePath::SOURCE_GEMV;
    return DensePath::UNCACHED_FALLBACK;
}

// M = 1, beta = 0 on the resolved decode tier; UNSET = the tier has no entry, the prefill ladder runs.
[[nodiscard]] constexpr DensePath decode_gemv(const DenseGemmFacts& f) {
    switch (f.decode) {
        case StorageTier::NVFP4_LINEAR:
            return f.has_nvfp4 ? DensePath::GEMV_NVFP4 : DensePath::UNSET;
        case StorageTier::FP8:
            if (!f.has_fp8 || !f.out_f16)
                return DensePath::UNSET;
            return f.fp8_row_scales ? DensePath::GEMV_FP8_ROWSCALE : DensePath::GEMV_FP8;
        case StorageTier::NVFP4_SFATOM:
            return f.has_source && f.has_source_scales ? DensePath::GEMV_NVFP4_SOURCE : DensePath::UNSET;
        case StorageTier::MXFP4:
            return f.out_f32 ? DensePath::UNSET : DensePath::GEMV_DISPATCH;
        case StorageTier::FP16:
            return f.source_gemv_ok && !f.refused(DensePath::SOURCE_GEMV) ? DensePath::SOURCE_GEMV
                                                                          : DensePath::GEMV_DISPATCH;
        default:
            return DensePath::GEMV_DISPATCH;
    }
}

[[nodiscard]] constexpr bool beta01(const DenseGemmFacts& f) { return f.beta == 0.0f || f.beta == 1.0f; }

// Eager spec-verify chunks (#998, #1055): the GGUF source's NVFP4 overlay up to 33 rows, the native NVFP4
// source up to kSpecVerifyA16MaxRows. Captured verify rows above that take the small-M block instead.
[[nodiscard]] constexpr DensePath verify_chunk(const DenseGemmFacts& f) {
    if (!f.spec_verify_small_m || f.verify_smallm || !beta01(f) || !f.in_f16 || !f.out_f16 || !f.has_source)
        return DensePath::UNSET;
    if (f.M <= 33 && f.source_dequantable && f.has_nvfp4)
        return DensePath::VERIFY_NVFP4_OVERLAY;
    if (f.verify_a16_rows && f.primary == StorageTier::NVFP4_SFATOM && f.has_source_scales &&
        !f.source_dequantable)
        return DensePath::VERIFY_NVFP4_SOURCE;
    return DensePath::UNSET;
}

// Small-M NVFP4 (M <= 32): A16 when gemm.nvfp4_smallm_a4 is off and K % 128 == 0, else A4.
[[nodiscard]] constexpr DensePath small_m(const DenseGemmFacts& f) {
    if ((f.spec_verify_small_m && !f.verify_smallm) || f.M > 32 || !beta01(f) || !f.in_f16 || !f.out_f16 ||
        !f.smallm_weight)
        return DensePath::UNSET;
    if (!f.smallm_a4 && f.smallm_k % 128 == 0 && !f.refused(DensePath::SMALLM_A16))
        return DensePath::SMALLM_A16;
    return f.refused(DensePath::SMALLM_A4) ? DensePath::UNSET : DensePath::SMALLM_A4;
}

// FP16 prefill tier: GGUF blocks in place (M <= 32; one row only for Q4_K / Q5_K), dp4a (M <= 64),
// the FP16 cache entry, else the source itself.
[[nodiscard]] constexpr DensePath fp16_tier(const DenseGemmFacts& f) {
    if (f.prefill != StorageTier::FP16)
        return DensePath::UNSET;
    const bool k_quant = f.source_qtype == QType::Q4_K || f.source_qtype == QType::Q5_K;
    if (f.M <= 32 && (f.M >= 2 || k_quant) && f.has_source && !f.q8_planes_only &&
        !f.refused(DensePath::GGUF_IN_PLACE))
        return DensePath::GGUF_IN_PLACE;
    if (f.beta == 0.0f && f.M <= 64 && f.dp4a_fits && k_quant)
        return f.source_qtype == QType::Q4_K ? DensePath::DP4A_Q4K : DensePath::DP4A_Q5K;
    if (f.has_fp16)
        return DensePath::FP16_CACHE;
    if (f.has_source &&
        (f.source_qtype == QType::F16 || f.source_qtype == QType::BF16 || f.source_dequantable))
        return DensePath::UNCACHED_FALLBACK;
    return DensePath::UNSET;
}

// Prompt rows on an NVFP4 primary: the GGUF source (IMMA, else dequant), the W4A16 prompt GEMM, the tile.
[[nodiscard]] constexpr DensePath nvfp4_prompt(const DenseGemmFacts& f) {
    const bool nvfp4_primary = f.primary == StorageTier::NVFP4_SFATOM ||
                               f.primary == StorageTier::NVFP4_LINEAR;
    if (f.M > 1 && f.has_source && f.source_dequantable && nvfp4_primary)
        return f.refused(DensePath::IMMA_SOURCE) ? DensePath::GGUF_SOURCE_DEQUANT : DensePath::IMMA_SOURCE;
    if (f.prompt_a16_ok && !f.refused(DensePath::NVFP4_PROMPT_A16))
        return DensePath::NVFP4_PROMPT_A16;
    if (f.M > 1 && f.primary == StorageTier::NVFP4_SFATOM) {
        if (!f.refused(DensePath::NVFP4_TILE))
            return DensePath::NVFP4_TILE;
        if (f.has_fp8)
            return DensePath::NVFP4_TIER_FP8;
    }
    return DensePath::UNSET;
}

[[nodiscard]] constexpr bool fp8_rows(const DenseGemmFacts& f) {
    const bool rows = f.spec_verify ? f.verify_a16_rows : f.decode_rows && f.M <= 32;
    return rows && f.M >= 2 && f.beta == 0.0f && f.in_f16 && f.out_f16 && f.decode == StorageTier::FP8 &&
           f.fp8_row_scales;
}

// The safety nets: native NVFP4 dequant, MXFP4, an SfAtom-less GGUF entry, the generic dispatch.
[[nodiscard]] constexpr DensePath last_routes(const DenseGemmFacts& f) {
    const bool nvfp4_primary = f.primary == StorageTier::NVFP4_SFATOM ||
                               f.primary == StorageTier::NVFP4_LINEAR;
    if (f.M > 1 && f.has_source && f.has_source_scales && nvfp4_primary &&
        (f.source_qtype == QType::NVFP4 || f.source_qtype == QType::INT8))
        return DensePath::NVFP4_DEQUANT;
    if ((f.M > 1 || f.out_f32) && f.primary == StorageTier::MXFP4)
        return DensePath::MXFP4_PREFILL;
    if (f.primary == StorageTier::NVFP4_SFATOM && !f.has_sfatom_sf && f.has_source && f.source_dequantable)
        return DensePath::GGUF_SOURCE_NO_SFATOM;
    return DensePath::GENERIC_DISPATCH;
}

}  // namespace dense_detail

// The ladder in dispatch order; never UNSET. A refused path is skipped on the next ask.
[[nodiscard]] constexpr DensePath select_dense_path(const DenseGemmFacts& f) {
    using namespace dense_detail;
    if (const DensePath p = ahead_of_tiers(f); p != DensePath::UNSET)
        return p;
    if (f.source_released)
        return DensePath::RELEASED_SOURCE;
    // FP8 row-scaled decode tier: verify rows with the M=1 step's bits, batch decode rows in one weight pass
    // (half the bytes of the F16 source a cuBLAS GEMM reads).
    if (fp8_rows(f) && !f.refused(DensePath::GEMV_FP8_ROWS))
        return DensePath::GEMV_FP8_ROWS;
    if (f.primary == StorageTier::Undefined)
        return undefined_tier(f);
    if (f.M == 1 && f.beta == 0.0f) {
        if (const DensePath p = decode_gemv(f); p != DensePath::UNSET)
            return p;
    }
    if (const DensePath p = verify_chunk(f); p != DensePath::UNSET)
        return p;
    if (const DensePath p = small_m(f); p != DensePath::UNSET)
        return p;
    if (const DensePath p = fp16_tier(f); p != DensePath::UNSET)
        return p;
    if (f.prefill == StorageTier::FP8 && f.has_fp8)
        return DensePath::FP8_PREFILL;
    if (const DensePath p = nvfp4_prompt(f); p != DensePath::UNSET)
        return p;
    return last_routes(f);
}

}  // namespace imp
