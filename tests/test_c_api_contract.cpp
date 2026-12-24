// C-API contract: hostile ImpConfig values through imp_context_create (AUDIT_ARCH_2026
// G-3/G-4). Public header is the ABI-stable boundary and neither shipping binary drives its
// config fields through it directly, so this file does. CPU-only: every case refuses before
// a model or the GPU is touched.
#include "imp/imp.h"
#include "api/imp_internal.h"

#include <gtest/gtest.h>

namespace {

ImpModel empty_model() {
    static ImpModel_T dummy;
    return &dummy;
}

}  // namespace

TEST(CApiContract, NullArgumentsAreInvalidArg) {
    ImpConfig cfg = imp_config_default();
    ImpContext ctx = nullptr;
    EXPECT_EQ(imp_context_create(nullptr, &cfg, &ctx), IMP_ERROR_INVALID_ARG);
    EXPECT_EQ(imp_context_create(empty_model(), nullptr, &ctx), IMP_ERROR_INVALID_ARG);
    EXPECT_EQ(imp_context_create(empty_model(), &cfg, nullptr), IMP_ERROR_INVALID_ARG);
    int32_t tok = 7;
    EXPECT_EQ(imp_prefill_token(nullptr, &tok), IMP_ERROR_INVALID_ARG);  // #2251
    EXPECT_EQ(tok, 7);
}

// ImpConfig's 4 sampling fields reached nothing until B-223: they are what a call without params runs with.
TEST(CApiContract, ConfigSamplingIsTheDefaultOfACallWithoutParams) {
    ImpConfig cfg = imp_config_default();
    cfg.temperature = 0.25f;
    cfg.top_p = 0.5f;
    cfg.top_k = 7;
    cfg.max_tokens = 3;
    const ImpGenerateParams p = imp_default_params(cfg);
    EXPECT_FLOAT_EQ(p.temperature, 0.25f);
    EXPECT_FLOAT_EQ(p.top_p, 0.5f);
    EXPECT_EQ(p.top_k, 7);
    EXPECT_EQ(p.max_tokens, 3);
    EXPECT_EQ(p.apply_chat_template, imp_generate_params_default().apply_chat_template);
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.0f);
}

// #2199: the unload entry point refuses a null context like its load/set siblings.
TEST(CApiContract, LoraUnloadWithoutContextIsInvalidArg) {
    EXPECT_EQ(imp_lora_unload(nullptr, 1), IMP_ERROR_INVALID_ARG);
    EXPECT_EQ(imp_lora_unload(nullptr, 0), IMP_ERROR_INVALID_ARG);
}

// Five named ImpDType values are not KV cache dtypes, and the enum has holes
// (9, 10) plus room above MXFP4_KV. All of them used to map to a QType the pool
// was sized for and the FP16 paged kernel then read.
TEST(CApiContract, KvCacheDtypeOutsideTheSixIsInvalidArgBeforeTheModelIsLookedAt) {
    const int hostile[] = {IMP_DTYPE_FP32, IMP_DTYPE_BF16, IMP_DTYPE_FP8_E5M2, IMP_DTYPE_INT32,
                           IMP_DTYPE_FP4_E2M1, 9, 10, 13, 15};
    for (int v : hostile) {
        ImpConfig cfg = imp_config_default();
        cfg.kv_cache_dtype = static_cast<ImpDType>(v);
        ImpContext ctx = nullptr;
        EXPECT_EQ(imp_context_create(empty_model(), &cfg, &ctx), IMP_ERROR_INVALID_ARG)
            << "kv_cache_dtype=" << v;
        EXPECT_EQ(ctx, nullptr) << "kv_cache_dtype=" << v;
    }
}

// The empty model handle is the next check in line, so INVALID_MODEL (not
// INVALID_ARG) is the proof that the dtype itself was accepted.
TEST(CApiContract, TheSixKvCacheDtypesPassValidationAndReachTheModelCheck) {
    const ImpDType valid[] = {IMP_DTYPE_FP16, IMP_DTYPE_FP8_E4M3, IMP_DTYPE_INT8,
                              IMP_DTYPE_INT4, IMP_DTYPE_NVFP4,    IMP_DTYPE_MXFP4_KV};
    for (ImpDType v : valid) {
        ImpConfig cfg = imp_config_default();
        cfg.kv_cache_dtype = v;
        ImpContext ctx = nullptr;
        EXPECT_EQ(imp_context_create(empty_model(), &cfg, &ctx), IMP_ERROR_INVALID_MODEL)
            << "kv_cache_dtype=" << static_cast<int>(v);
    }
    EXPECT_EQ(imp_config_default().kv_cache_dtype, IMP_DTYPE_FP16);
}
