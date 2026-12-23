// exec_t2_demand/exec_max_tokens size the T2 arena (MEMORY.md A7 step 4b): the #1103 failure
// class in miniature - under-reserve here and the pre-dequant cache build expands into the
// arena's space, VRAM hits 0.0 MiB free, and WSL2/WDDM spills to host memory at a 6.5x
// bandwidth penalty. Pins three behaviors each found the expensive way.

#include <gtest/gtest.h>

#include "exec/workspace.h"
#include "exec/workspace_sizes.h"
#include "compute/mla_latent_shape.h"
#include "model/model_config.h"

using namespace imp;

namespace {

constexpr size_t kMiB = 1024ull * 1024;

// A plain dense model: one weight, nothing exotic.
ExecShape dense_shape() {
    ExecShape s;
    s.max_seq_len_cfg = 4096;
    s.d_model = 4096;
    s.d_ff = 12288;
    s.weights = {{4096, 4096}};
    return s;
}

}  // namespace

TEST(ExecMaxTokens, ClampsToFourThousandNinetySix) {
    ExecShape s = dense_shape();
    EXPECT_EQ(exec_max_tokens(s, 131072), 4096);
    EXPECT_EQ(exec_max_tokens(s, 1024), 1024);
}

TEST(ExecMaxTokens, FallsBackToTheConfigWhenNoOverrideIsGiven) {
    ExecShape s = dense_shape();
    s.max_seq_len_cfg = 2048;
    EXPECT_EQ(exec_max_tokens(s, 0), 2048);
    s.max_seq_len_cfg = 0;
    EXPECT_EQ(exec_max_tokens(s, 0), 4096) << "a zero on both sides must not size the arena at 0";
}

// The plan's rows are the executor's (workspace_rows): Kimi-Linear with its experts on the host prefills in
// 8192-row chunks, the plan charged 2048 (MLA scratch 42 MiB for 152 MiB taken, B-188).
TEST(ExecMaxTokens, FollowsThePrefillChunkOnHybridsAndDenseModels) {
    for (const bool hybrid : {false, true}) {
        ExecShape s = dense_shape();
        s.hybrid_rows_cap = hybrid;
        EXPECT_EQ(exec_max_tokens(s, 131072), hybrid ? 2048 : 4096) << "no chunking";
        for (const int chunk : {2048, 8192}) {
            s.prefill_chunk = chunk;
            EXPECT_EQ(exec_max_tokens(s, 131072), chunk) << "hybrid " << hybrid;
            EXPECT_EQ(exec_max_tokens(s, 1000), 1000);
        }
    }
}

TEST(ExecT2Demand, MlaScratchCoversAnEightThousandRowChunk) {
    ExecShape s = dense_shape();
    s.hybrid_rows_cap = true;
    s.n_heads = 32;
    s.kv_lora_rank = 512;
    s.qk_rope_head_dim = 64;
    s.qk_nope_head_dim = 128;
    s.v_head_dim = 128;
    s.prefill_chunk = 8192;
    EXPECT_EQ(exec_t2_demand(s, 16384).mla_scratch, 8192ull * 2 * (576 + 512 + 64 + 8192) + 4 * 256);
}

TEST(ExecMaxWeightK, TakesTheLargestLogicalK) {
    ExecShape s = dense_shape();
    s.weights = {{4096, 4096}, {1024, 12288}, {4096, 512}};
    EXPECT_EQ(exec_max_weight_k(s), 12288);
}

TEST(ExecT2Demand, MmvqFollowsTheGemmScratchFormula) {
    ExecShape s = dense_shape();
    s.weights = {{4096, 12288}};
    const ExecT2Demand d = exec_t2_demand(s, 1024);
    // ceil(K/32) * 36 * 2: one row, every MMVQ strategy is m_is_one
    const size_t expect = ((12288ull + 31) / 32) * 36 * 2;
    EXPECT_EQ(d.mmvq_scratch, expect);
}

TEST(ExecT2Demand, EmptyShapeAsksForNothingRatherThanGuessing) {
    ExecShape s;
    const ExecT2Demand d = exec_t2_demand(s, 4096);
    EXPECT_EQ(d.mmvq_scratch, 0u);
    EXPECT_EQ(d.nvfp4_dequant, 0u);
    EXPECT_EQ(d.total(), 0u);
}

// A dequant target above the 512 MiB cap is served by the uncapturable path, so
// it must not raise the reservation — otherwise every large-weight model would
// reserve half a gigabyte of arena it never takes from.
TEST(ExecT2Demand, TargetsAboveTheCapDoNotRaiseTheReservation) {
    ExecShape s = dense_shape();
    // 4096 x 4096 x 2 = 32 MiB (under the cap), 32768 x 32768 x 2 = 2 GiB (over).
    s.weights = {{4096, 4096}, {32768, 32768}};
    s.d_ff = 0;  // isolate the tensor scan from the config-derived terms
    const ExecT2Demand d = exec_t2_demand(s, 1024);
    EXPECT_EQ(d.nvfp4_dequant, 32 * kMiB) << "the 2 GiB target must be ignored, not clamped to 512";
}

// The allocator skips the LM head (exec/dequant_cap.h); a reservation for it is VRAM the KV pool never gets.
TEST(ExecT2Demand, LmHeadReservesNoDequantWorkspace) {
    ExecShape s = dense_shape();
    s.d_ff = 0;
    s.vocab_size = 32768;
    s.weights = {{4096, 4096}, {32768, 4096}};
    EXPECT_EQ(exec_t2_demand(s, 1024).nvfp4_dequant, 32 * kMiB);
    s.vocab_size = 0;
    EXPECT_EQ(exec_t2_demand(s, 1024).nvfp4_dequant, 256 * kMiB)
        << "a dense weight of that shape still counts";
}

TEST(ExecT2Demand, PicksTheLargestTargetThatStillFitsTheCap) {
    ExecShape s = dense_shape();
    s.weights = {{1024, 1024}, {4096, 4096}, {2048, 2048}};
    s.d_ff = 0;
    const ExecT2Demand d = exec_t2_demand(s, 1024);
    EXPECT_EQ(d.nvfp4_dequant, 32 * kMiB);
}

// AUDIT B23, gpt-oss: experts arrive pre-upload as a 4D U8 expert_gate_up_packed_blocks
// slot, so a tensor scan sees nothing dequant-shaped and reserved 22.5 MiB where 31.64 was
// needed. Real target is one expert's FUSED gate_up (2*expert_d_ff x d_model), known only
// from config before upload.
TEST(ExecT2Demand, ConfigDerivedFusedExpertShapeIsChargedWhenTensorsCannotShowIt) {
    ExecShape s;
    s.max_seq_len_cfg = 4096;
    s.d_model = 2880;
    s.n_experts = 32;
    // expert_d_ff must differ from d_ff here, or the dense 2*d_ff x d_model term produces the
    // same number and the assertion passes without the expert term contributing. Mutation
    // -checked: with d_ff==2880 this test survived deleting the fused-expert charge outright.
    s.expert_d_ff = 2880;
    s.d_ff = 512;
    // Only a small attention weight is visible pre-upload — the experts are not.
    s.weights = {{2880, 2880}};

    const ExecT2Demand d = exec_t2_demand(s, 4096);
    const size_t fused_gate_up = 2ull * 2880 * 2880 * 2;  // 2*expert_d_ff x d_model, fp16
    EXPECT_EQ(d.nvfp4_dequant, fused_gate_up)
        << "the fused gate_up must be charged from the config; a tensor scan alone under-reserves "
           "and the workspace is then refused mid-build (AUDIT B23)";
    EXPECT_GT(d.nvfp4_dequant, 2880ull * 2880 * 2)
        << "and it must exceed what the visible tensors alone would have asked for";
    EXPECT_GT(d.nvfp4_dequant, 2ull * 512 * 2880 * 2)
        << "and it must exceed the dense d_ff term, or this test is not measuring the expert path";
}

// The batched-MoE pointer arrays are charged only for a MoE model, and they scale
// with n_experts. Small, but the point of charging them is that the arena is
// SIZED for its tenants rather than absorbing them into slack (A7 step 4b.2).
TEST(ExecT2Demand, MoeArraysAreChargedOnlyForMoeAndScaleWithExperts) {
    ExecShape dense = dense_shape();
    EXPECT_EQ(exec_t2_demand(dense, 1024).moe_arrays, 0u) << "a dense model has none of these";

    ExecShape moe = dense_shape();
    moe.n_experts = 32;
    moe.expert_d_ff = 2880;
    const size_t at32 = exec_t2_demand(moe, 1024).moe_arrays;
    EXPECT_GT(at32, 0u);

    moe.n_experts = 128;
    const size_t at128 = exec_t2_demand(moe, 1024).moe_arrays;
    EXPECT_GT(at128, at32) << "it must follow n_experts";
    // Ten arrays of pointers/floats over 128 experts is kilobytes, not megabytes;
    // a term that came out large would mean the arithmetic drifted from the site.
    EXPECT_LT(at128, 64u * 1024) << "these are pointer and scale arrays, a few KiB at most";
}

// FP8 reduction scratch is charged only when FP8 prefill is on, which on sm_120 it never is
// ("FP8 prefill: auto -> DISABLED"); the runtime path is unreachable on target, so only the
// arithmetic is verifiable, pinned so the term can't drift against the site it mirrors.
TEST(ExecT2Demand, Fp8ReductionIsChargedOnlyWhenFp8PrefillIsOn) {
    ExecShape s = dense_shape();
    s.n_heads = 32;
    s.head_dim = 128;
    EXPECT_EQ(exec_t2_demand(s, 1024).fp8_reduction, 0u) << "off by default, as on sm_120";

    s.use_fp8_prefill = true;
    s.fp8_act_max_dim = 12288;
    const size_t on = exec_t2_demand(s, 1024).fp8_reduction;
    EXPECT_GT(on, 0u);

    // It follows max_tokens x max_dim / 1024, so a longer context grows it.
    ExecShape longer = s;
    EXPECT_GT(exec_t2_demand(longer, 4096).fp8_reduction, exec_t2_demand(longer, 512).fp8_reduction)
        << "the reduction grid is derived from the activation size, which scales with tokens";

    // A per-block absmax array over ~11M elements is tens of KiB, not MiB.
    EXPECT_LT(exec_t2_demand(s, 4096).fp8_reduction, 1024u * 1024);
}

TEST(ExecT2Demand, ExpertDFfFallsBackToDFfWhenUnset) {
    ExecShape a;
    a.d_model = 2048;
    a.d_ff = 8192;
    a.n_experts = 8;
    a.expert_d_ff = 0;  // unset
    a.weights = {{2048, 2048}};

    ExecShape b = a;
    b.expert_d_ff = 8192;

    EXPECT_EQ(exec_t2_demand(a, 1024).nvfp4_dequant, exec_t2_demand(b, 1024).nvfp4_dequant);
}

TEST(ExecT2Demand, TotalIsTheSumOfEveryTenant) {
    ExecShape s = dense_shape();
    s.capture_ctx_cap = 4096;  // chunk-capture K/V charged: total() left it out, 128 MiB short at 32768
    s.kv_heads_max = 8;
    s.head_dim_max = 128;
    const ExecT2Demand d = exec_t2_demand(s, 1024);
    EXPECT_GT(d.chunk_capture, 0u);
    EXPECT_EQ(d.total(), d.mmvq_scratch + d.nvfp4_dequant + d.sample_scratch + d.penalty_counts +
                             d.moe_arrays + d.fp8_reduction + d.quant_scratch + d.splitk_scratch +
                             d.mla_scratch + d.dry_penalty + d.cublas_workspace + d.grouped_staging +
                             d.imma_scratch + d.chunk_capture + d.smallm_scratch + d.parallel_block +
                             d.ra2_scratch + d.apa_scratch + d.apa_kv_states + d.sparse_scratch);
    EXPECT_GT(d.total(), 0u);
}

// The sparse attention takes (0.88 MiB at 32768 tokens) were served from the arena's slack, uncharged.
TEST(ExecT2Demand, SparseScratchCoversBothTakesAndIsZeroWhenOff) {
    ExecShape s = dense_shape();
    s.kv_block_size = 16;
    EXPECT_EQ(exec_t2_demand(s, 32768).sparse_scratch, 0u) << "both keys off";
    s.sparse_topk_tokens = 4096;
    // 33 rows x (2064 score blocks + 768 table blocks + 1 length) x 4 B, 3 takes.
    EXPECT_EQ(exec_t2_demand(s, 32768).sparse_scratch, 33ull * (2064 + 768 + 1) * 4 + 3 * 256);
    s.sparse_topk_tokens = 0;
    s.sparse_prefill_topk_tokens = 4096;
    // (64 score rows + aggregate + table) x 2064 blocks x 4 B + 2 ints, 4 takes.
    EXPECT_EQ(exec_t2_demand(s, 32768).sparse_scratch, (66ull * 2064 * 4) + 8 + 4 * 256);
}

// A phase that carves past the shared allocation throws; exactly at its end is fine.
TEST(WorkspaceCarve, PastTheSharedAllocationThrows) {
    const Workspace ws;  // nothing allocated: 0 bytes
    const char* base = static_cast<const char*>(ws.shared());
    EXPECT_NO_THROW(ws.check_shared_carve(base, "ffn"));
    EXPECT_THROW(ws.check_shared_carve(base + 1, "ffn"), std::runtime_error);
}

// ra2::carve for B = 1: 4096 queries x 24 heads, 32768 keys x 8 kv heads, hd 128 (17424 B per 64-token tile).
TEST(ExecRa2WorkspaceBytes, FollowsTheCarveLayout) {
    // amax 256 + ksum 4096 + HeadScale 256 + Qr 393216 + Qq 12582912 + KV 8 * 512 * 17424
    EXPECT_EQ(exec_ra2_workspace_bytes(4096, 32768, 24, 8, 128), 84349440u);
}

// apa::carve for B = 1: 4096 queries x 24 heads, 32768 keys x 8 kv heads, hd 128 (9216 B per 64-token tile).
TEST(ExecApaWorkspaceBytes, FollowsTheCarveLayout) {
    // amax 256 + ksum 4096 + HeadScale 256 + Qr 393216 + Qq 12582912 + Qs 1572864 + KV window 8 * 193 * 9216
    // + masks 397824 (64 q blocks x 12 warps x 16 words, ready, tickets, 6-segment counters) + part 50331648
    // + ml 786432 + carry 1572864 + pass-2 O 25165824 + pass-2 (m, l) 3145728
    // + K column-sum chunks 8 * 32 * 128 * 4
    EXPECT_EQ(exec_apa_workspace_bytes(4096, 32768, 24, 8, 128), 110314496u);
}

// APA prefill workspace: charged only with attention.apa_eps > 0 and hd 128.
// APA tile caches: n_layers x one 256-B-aligned KvState at the context length, only with APA on.
TEST(ExecT2Demand, ApaKvStatesScaleWithLayersAndContext) {
    ExecShape s = dense_shape();
    s.n_heads = 24;
    s.kv_heads_max = 8;
    s.head_dim_max = 128;
    s.n_layers = 28;
    EXPECT_EQ(exec_t2_demand(s, 32768).apa_kv_states, 0u) << "apa_prefill unset (attention.apa_eps 0)";
    s.apa_prefill = true;
    EXPECT_EQ(exec_t2_demand(s, 32768).apa_kv_states, 0u) << "attention.apa_tile_cache off";
    s.apa_tile_cache = true;
    const ExecT2Demand d = exec_t2_demand(s, 32768);
    // tiles 8 * 512 * 9216 + HeadScale 256 + mean 4096 + fingerprint 256 + flag 256, per layer
    EXPECT_EQ(exec_apa_kv_state_bytes(8, 128, 32768), 37753600u);
    EXPECT_EQ(d.apa_kv_states, 28u * 37753600u + 256);
    EXPECT_EQ(d.apa_kv_cap, 32768);
}

TEST(ExecT2Demand, ApaScratchIsChargedOnlyWhenApaIsOnAtHd128) {
    ExecShape s = dense_shape();
    s.n_heads = 24;
    s.kv_heads_max = 8;
    s.head_dim_max = 128;
    EXPECT_EQ(exec_t2_demand(s, 32768).apa_scratch, 0u) << "apa_prefill unset (attention.apa_eps 0)";
    s.apa_prefill = true;
    EXPECT_EQ(exec_t2_demand(s, 32768).apa_scratch, exec_apa_workspace_bytes(4096, 32768, 24, 8, 128) + 256);
    s.head_dim_max = 64;
    EXPECT_EQ(exec_t2_demand(s, 32768).apa_scratch, 0u) << "the kernel declines hd != 128";
}

// RA2 prefill workspace: charged only with attention.ra2_prefill, at (max_tokens, max_seq_len).
TEST(ExecT2Demand, Ra2ScratchIsChargedOnlyWhenRa2PrefillIsOn) {
    ExecShape s = dense_shape();
    s.n_heads = 24;
    s.kv_heads_max = 8;
    s.head_dim_max = 128;
    EXPECT_EQ(exec_t2_demand(s, 32768).ra2_scratch, 0u) << "opt-in tier, off by default";
    s.ra2_prefill = true;
    const size_t on = exec_t2_demand(s, 32768).ra2_scratch;
    EXPECT_EQ(on, exec_ra2_workspace_bytes(4096, 32768, 24, 8, 128) + 256) << "queries clamp at max_tokens";
    EXPECT_GT(exec_t2_demand(s, 65536).ra2_scratch, on) << "KV blobs scale with the context";
}

// Cohere2 parallel block: two [max_tokens, d_model] FP16 takes, zero on every other model.
TEST(ExecT2Demand, ParallelBlockChargesTwoResidualCopies) {
    ExecShape s = dense_shape();
    EXPECT_EQ(exec_t2_demand(s, 1024).parallel_block, 0u);
    s.parallel_block = true;
    const size_t one = static_cast<size_t>(exec_max_tokens(s, 1024)) * static_cast<size_t>(s.d_model) * 2;
    const size_t got = exec_t2_demand(s, 1024).parallel_block;
    EXPECT_GE(got, 2 * one);
    EXPECT_LT(got, 2 * one + 4096);
}

// #1897: small-M NVFP4 scratch is the largest split-K workspace over dense projections plus
// the packed 32-row activation for the widest K. LM head excluded (own batched paths, would
// dominate at vocab x 32 floats); charge is independent of batch and context.
TEST(ExecT2Demand, SmallMScratchCoversTheWidestProjectionNotTheLmHead) {
    ExecShape s = dense_shape();
    s.vocab_size = 151936;
    s.weights = {{4096, 4096}, {12288, 4096}, {151936, 4096}};  // q, up, LM head
    const ExecT2Demand d = exec_t2_demand(s, 1024);
    int64_t n_max = 0, k_max = 0;
    for (const auto& [n, k] : s.weights) {
        if (n == s.vocab_size)
            continue;
        n_max = std::max(n_max, n);
        k_max = std::max(k_max, k);
    }
    ASSERT_GT(n_max, 0);
    // >= one 32-row FP32 tile of the widest N plus the activation rows.
    EXPECT_GE(d.smallm_scratch, static_cast<size_t>(32 * n_max * 4 + 32 * (k_max / 2) + 32 * (k_max / 16)));
    // < what the LM head alone would cost.
    EXPECT_LT(d.smallm_scratch, static_cast<size_t>(32) * s.vocab_size * 4);

    ExecShape big = s;
    big.max_batch_size = 32;
    EXPECT_EQ(exec_t2_demand(big, 8192).smallm_scratch, d.smallm_scratch);
}

// Grouped NVFP4 host-args staging: engine.cpp gates the prewarm on profile().is_moe, so the charge must
// carry the same gate - not charging a MoE model is the #1103 failure class.
TEST(ExecT2Demand, GroupedStagingIsChargedForMoeModelsOnly) {
    ExecShape dense = dense_shape();
    EXPECT_EQ(exec_t2_demand(dense, 1024).grouped_staging, 0u);

    ExecShape moe = dense_shape();
    moe.is_moe = true;
    moe.n_experts = 128;
    const size_t charged = exec_t2_demand(moe, 1024).grouped_staging;
    EXPECT_GE(charged, kExecGroupedStagingBytes);

    // It follows the prewarm, which takes a fixed slice - not the expert count.
    moe.n_experts = 256;
    EXPECT_EQ(exec_t2_demand(moe, 1024).grouped_staging, charged);
    EXPECT_LT(charged, 1ull * 1024 * 1024);
}

// IMMA prefill activation scratch (A7 step 8/AUDIT B13): charged only for models whose
// weights the IMMA routes can take, and takes the LARGER of the dense (max_tokens rows x
// dense K) and MoE (max_tokens*top_k rows x expert K) routes, not their product, since the
// two never co-occur.
TEST(ExecT2Demand, ImmaScratchIsZeroWithoutImmaWeightsAndTakesTheLargerRoute) {
    ExecShape none = dense_shape();
    EXPECT_EQ(exec_t2_demand(none, 1024).imma_scratch, 0u)
        << "a native-NVFP4 model never enters the IMMA routes";

    ExecShape densei = dense_shape();
    densei.imma_dense_max_k = 12288;
    const size_t dense_only = exec_t2_demand(densei, 1024).imma_scratch;
    EXPECT_GT(dense_only, 0u);

    // A small expert K with a big expansion must not be able to lower the
    // charge below the dense route it shares the buffer with.
    ExecShape both = densei;
    both.is_moe = true;
    both.imma_expert_max_k = 64;
    both.n_experts_active = 8;
    EXPECT_EQ(exec_t2_demand(both, 1024).imma_scratch, dense_only);

    // ...and a wide expert route must raise it. 1024 rows x 8 experts x K=2048
    // beats 1024 rows x K=12288.
    ExecShape moe = both;
    moe.imma_expert_max_k = 2048;
    EXPECT_GT(exec_t2_demand(moe, 1024).imma_scratch, dense_only);

    // The product of the two maxima is what this term exists NOT to charge.
    const size_t product = static_cast<size_t>(1024) * 8 * 12288 * 2;
    EXPECT_LT(exec_t2_demand(moe, 1024).imma_scratch, product);
}

// cuBLASLt workspace + algo-bench scratch (A7 step 8): unlike other tenants these are NOT
// derived from shape (cuBLASLt is handed a ceiling and picks algos under it); pins that the
// charge exists for every model and doesn't quietly track something else.
TEST(ExecT2Demand, CublasWorkspaceIsChargedAndShapeIndependent) {
    const ExecT2Demand dense = exec_t2_demand(dense_shape(), 1024);
    EXPECT_GE(dense.cublas_workspace, kExecCublasWorkspaceBytes + kExecBenchScratchBytes);

    ExecShape big = dense_shape();
    big.max_seq_len_cfg = 131072;
    big.weights = {{16384, 16384}};
    big.max_batch_size = 32;
    EXPECT_EQ(exec_t2_demand(big, 131072).cublas_workspace, dense.cublas_workspace);

    // And it is a real part of the reservation, not a rounding term: the arena
    // Engine::init opens must cover gemm_init()'s take or the ladder in
    // gemm.cu steps down and cuBLASLt loses its good algos.
    EXPECT_GT(dense.total(), kExecCublasWorkspaceBytes + kExecBenchScratchBytes);
}

// The dp4a staging family. Its max-K scan is NOT exec_max_weight_k's: the site
// reads the raw shape[1]/shape[2] of a narrower tensor list, so ExecShape carries
// it separately and this pins that the term follows THAT number.
TEST(ExecT2Demand, QuantScratchFollowsTheSitesOwnMaxKAndNotTheLogicalOne) {
    ExecShape s = dense_shape();
    s.weights = {{4096, 32768}};  // logical K = 32768, which must NOT be used here
    s.mmvq_max_k = 4096;
    const size_t at_4096 = exec_t2_demand(s, 1024).quant_scratch;
    EXPECT_GT(at_4096, 0u);

    s.mmvq_max_k = 8192;
    EXPECT_GT(exec_t2_demand(s, 1024).quant_scratch, at_4096) << "it must follow the site's max_k";

    // 128 blocks x 8 rows x (48 + 4) bytes + alignment.
    ExecShape exact = dense_shape();
    exact.mmvq_max_k = 4096;  // 128 blocks
    exact.max_batch_size = 1;  // rows = max(1, 8) = 8
    const size_t expect = 128ull * 8 * (48 + sizeof(float)) + 5 * 256;
    EXPECT_EQ(exec_t2_demand(exact, 1024).quant_scratch, expect);

    // Rows follow the batch but cap at 16, so a 64-way server does not inflate a
    // K-sized buffer 8x. The site caps it; a term that did not would over-reserve
    // exactly where VRAM is tightest.
    exact.max_batch_size = 64;
    EXPECT_EQ(exec_t2_demand(exact, 1024).quant_scratch, 128ull * 16 * (48 + sizeof(float)) + 5 * 256);
}

// The MoE down projection quantizes top_k expert activations contiguously, so on
// an MoE model that term can exceed max_k/32 — and did on every model the dp4a
// MoE path serves. Sizing the buffer from max_k alone would overrun it.
TEST(ExecT2Demand, QuantScratchTakesTheMoeDownProjectionWhenItIsLarger) {
    ExecShape s = dense_shape();
    s.mmvq_max_k = 2048;  // 64 blocks
    const size_t dense_only = exec_t2_demand(s, 1024).quant_scratch;

    s.n_experts = 128;
    s.n_experts_active = 8;
    s.mmvq_max_expert_down_k = 2048;  // 8 * 64 = 512 blocks, 8x the dense term
    const size_t with_moe = exec_t2_demand(s, 1024).quant_scratch;
    EXPECT_GT(with_moe, dense_only * 4)
        << "top_k * down_k/32 must win over max_k/32 — the site takes the max of the two";

    // And top_k is the multiplier, not a constant.
    s.n_experts_active = 4;
    EXPECT_LT(exec_t2_demand(s, 1024).quant_scratch, with_moe);
}

// The prefill pair exists only for Q4_K/Q5_K dense weights (the only quants the dp4a
// dense-prefill GEMM reads directly) and is sized from kDp4aDenseMaxM=64, not max_tokens: the
// kernel is never taken above M=64, so sizing from context would reserve 64x too much at ctx 4096.
TEST(ExecT2Demand, PrefillPairIsChargedOnlyForSub5BitDenseAndCapsAtM64) {
    ExecShape s = dense_shape();
    s.mmvq_max_k = 4096;
    const size_t without = exec_t2_demand(s, 4096).quant_scratch;

    s.has_sub5bit_dense = true;
    const size_t with = exec_t2_demand(s, 4096).quant_scratch;
    EXPECT_GT(with, without);
    // 64 * 128 blocks * 52 bytes.
    EXPECT_EQ(with - without, 64ull * 128 * (48 + sizeof(float)));

    // Capped at M=64: a longer context must not grow it.
    EXPECT_EQ(exec_t2_demand(s, 131072).quant_scratch, with)
        << "the dp4a dense prefill kernel is not taken above M=64, so neither is the reservation";
    // And at max_tokens == 1 (decode-only sizing) the pair is not charged at all.
    EXPECT_EQ(exec_t2_demand(s, 1).quant_scratch, without);
}

// MLA is DeepSeek-only, and kv_lora_rank > 0 IS the predicate (model_config.h).
// The quartet follows max_tokens; every other model must be charged zero, or every
// non-MLA load reserves arena for a path it cannot take.
TEST(ExecT2Demand, MlaQuartetIsChargedOnlyForAnMlaShapeAndFollowsMaxTokens) {
    ExecShape s = dense_shape();
    EXPECT_EQ(exec_t2_demand(s, 1024).mla_scratch, 0u) << "a dense model has no MLA scratch";

    s.n_heads = 16;
    s.kv_lora_rank = 512;
    s.qk_rope_head_dim = 64;
    s.qk_nope_head_dim = 128;
    s.v_head_dim = 128;
    // T * 2 bytes * (kva_out + kv_lora_rank + rope + kvb_out), kva_out = 576,
    // kvb_out = 16 * (128 + 128) = 4096.
    const size_t expect = 1024ull * 2 * (576 + 512 + 64 + 4096) + 4 * 256;
    EXPECT_EQ(exec_t2_demand(s, 1024).mla_scratch, expect);

    // kv_b dominates through n_heads, so a wider head count must move the term.
    ExecShape wide = s;
    wide.n_heads = 128;
    EXPECT_GT(exec_t2_demand(wide, 1024).mla_scratch, exec_t2_demand(s, 1024).mla_scratch * 4);
}

// The latent KV pool needs one decode scratch, sized from the batch and never from the context.
TEST(ExecT2Demand, MlaLatentDecodeScratchFollowsTheBatchNotTheContext) {
    ExecShape s = dense_shape();
    s.n_heads = 32;
    s.kv_lora_rank = 512;
    s.qk_rope_head_dim = 64;
    s.qk_nope_head_dim = 128;
    s.v_head_dim = 128;

    const size_t off = exec_t2_demand(s, 32768).mla_scratch;
    s.mla_latent_kv = true;
    const size_t on = exec_t2_demand(s, 32768).mla_scratch;
    const MlaLatentShape shape{.n_heads = 32, .rope_dim = 64, .nope_dim = 128, .v_dim = 128, .kv_lora = 512};
    EXPECT_EQ(on - off, mla_latent_scratch_bytes(8, shape) + 256);  // floor of 8 rows
    EXPECT_LT(on - off, 16ull * 1024 * 1024);
    EXPECT_EQ(exec_t2_demand(s, 131072).mla_scratch, on);
}

// Kimi-Linear: 1 x 288 per plane instead of 32 x 192, 1/21 of the pool.
TEST(MlaLatentKv, PoolRowIsTheLatentPlusTheRopeKey) {
    ModelConfig c;
    c.n_heads = c.n_kv_heads = 32;
    c.head_dim = 192;
    c.kv_lora_rank = 512;
    c.qk_rope_head_dim = 64;
    EXPECT_EQ(c.kv_pool_heads() * c.kv_pool_head_dim(), 32 * 192);
    c.mla_latent_kv = true;
    EXPECT_EQ(c.kv_pool_heads() * c.kv_pool_head_dim(), 288);
}

TEST(ExecT2Demand, SplitkFollowsHeadsBatchAndContextAndCapsAt128Splits) {
    ExecShape s = dense_shape();
    s.n_heads = 32;
    s.head_dim = 128;
    s.max_batch_size = 1;  // max_logit_tokens floor of 8

    // ctx 1024 -> 64 KV blocks -> 64 splits (below the cap).
    const size_t expect = 8ull * 32 * 64 * (2 + 128) * sizeof(float) + 256;
    EXPECT_EQ(exec_t2_demand(s, 1024).splitk_scratch, expect);

    // The split count caps at 128, so beyond ctx 2048 the term stops growing.
    const size_t at_2048 = exec_t2_demand(s, 2048).splitk_scratch;
    EXPECT_EQ(exec_t2_demand(s, 4096).splitk_scratch, at_2048)
        << "max_splits = min(128, ctx_blocks); reserving past the cap would be dead VRAM";

    // It follows the batch, with the floor of 8 shared with the sampling scratch.
    s.max_batch_size = 16;
    EXPECT_EQ(exec_t2_demand(s, 1024).splitk_scratch, expect * 2 - 256);
}

// The split-count term reads the RESOLVED kv block size (n_kv_heads<=4 models run 32,
// kv_cache.block_size can set any multiple of 16), not a replicated kKVBlockSize. Before B-7
// it was sized for 16 regardless of what the executor allocated (AUDIT_ARCH_2026 B-7).
TEST(ExecT2Demand, SplitkReadsTheResolvedKvBlockSize) {
    ExecShape s = dense_shape();
    s.n_heads = 32;
    s.head_dim = 128;
    s.max_batch_size = 1;
    // ctx 1024 at 32 tokens per block -> 32 splits, half the 16-block term.
    s.kv_block_size = 32;
    const size_t expect32 = 8ull * 32 * 32 * (2 + 128) * sizeof(float) + 256;
    EXPECT_EQ(exec_t2_demand(s, 1024).splitk_scratch, expect32);
    s.kv_block_size = 0;  // 0 = 16, the pre-B-7 arithmetic
    const size_t expect16 = 8ull * 32 * 64 * (2 + 128) * sizeof(float) + 256;
    EXPECT_EQ(exec_t2_demand(s, 1024).splitk_scratch, expect16);

    // A shape with no attention heads asks for nothing rather than dividing by zero.
    ExecShape headless = dense_shape();
    EXPECT_EQ(exec_t2_demand(headless, 1024).splitk_scratch, 0u);
}

// Sampling scratch is sized from max_logit_tokens=max(max_batch,8), the BATCH, not the
// context; mistaking it for context once wrongly ruled the tenant at ~115 MiB when it is
// ~1 MiB (AUDIT B52, corrected by B53).
TEST(ExecT2Demand, SampleScratchFollowsTheBATCHNotTheContext) {
    constexpr size_t kSample =
        sizeof(int32_t) + 64 * (2 * sizeof(float) + 128 * (sizeof(float) + sizeof(int32_t)));

    ExecShape s = dense_shape();
    s.max_batch_size = 1;
    // max(1, 8) = 8 slots, two parities.
    EXPECT_EQ(exec_t2_demand(s, 1024).sample_scratch, 2ull * 8 * kSample);

    // Below the floor of 8 the size must not shrink.
    s.max_batch_size = 4;
    EXPECT_EQ(exec_t2_demand(s, 1024).sample_scratch, 2ull * 8 * kSample);

    // Above it, it follows the batch.
    s.max_batch_size = 16;
    EXPECT_EQ(exec_t2_demand(s, 1024).sample_scratch, 2ull * 16 * kSample);

    // And it is INDEPENDENT of the context, which is the mistake this guards.
    ExecShape long_ctx = dense_shape();
    long_ctx.max_batch_size = 16;
    EXPECT_EQ(exec_t2_demand(long_ctx, 131072).sample_scratch,
              exec_t2_demand(long_ctx, 128).sample_scratch)
        << "sizing it from the context would ask for ~115 MiB instead of ~1 MiB";

    // Sanity on the order of magnitude that made the wrong call wrong.
    EXPECT_LT(exec_t2_demand(long_ctx, 131072).sample_scratch, 4ull * 1024 * 1024);
}

// Qwen3.5-style attention output gate has no buffer of its own: it splits the gate half out
// of the fused q_proj into an allocation BORROWED from the SSM z buffer (sized from
// ssm_inner_size alone). Every staged hybrid today makes the two exactly equal by
// coincidence, not construction (4096==4096 on Qwen3.6-35B-A3B/Ornith-1.0-35B,
// 6144==6144 on Qwen3.6-27B); pins the coupling so a narrower recurrent path fails a test
// instead of silently overrunning the buffer in prefill.

// A gated hybrid: recurrent layers plus full-attention layers whose q_proj is
// twice n_heads * head_dim (Q and gate fused).
ExecShape gated_hybrid_shape() {
    ExecShape s;
    s.max_seq_len_cfg = 4096;
    s.d_model = 2048;
    s.d_ff = 6144;
    s.n_heads = 16;
    s.head_dim = 256;         // gate needs 16 * 256 = 4096 columns
    s.ssm_inner_size = 4096;  // what every staged checkpoint happens to have
    s.attn_gate_cols = 4096;
    s.weights = {{4096, 2048}};
    return s;
}

TEST(ExecSsmZCols, CoversTheAttentionGateWhenTheRecurrentInnerIsNarrower) {
    ExecShape s = gated_hybrid_shape();
    s.ssm_inner_size = 2048;  // a narrower recurrent path than the gate needs
    EXPECT_EQ(exec_ssm_z_cols(s), 4096) << "the attention gate borrows this buffer and would overrun it";
}

TEST(ExecSsmZCols, KeepsTheRecurrentInnerWhenItIsTheLargerTenant) {
    ExecShape s = gated_hybrid_shape();
    s.ssm_inner_size = 8192;
    EXPECT_EQ(exec_ssm_z_cols(s), 8192);
}

TEST(ExecSsmZCols, ChargesNothingExtraForAModelWithoutAGate) {
    ExecShape s = gated_hybrid_shape();
    s.attn_gate_cols = 0;  // no layer's q_proj is wider than n_heads * head_dim
    EXPECT_EQ(exec_ssm_z_cols(s), s.ssm_inner_size);
}

TEST(ExecSsmZCols, MatchesTheRecurrentInnerOnEveryHybridStagedToday) {
    // The coincidence itself, pinned: if a future change moves either sizing,
    // this is the test that says the two were equal on purpose-by-accident.
    ExecShape s = gated_hybrid_shape();
    EXPECT_EQ(exec_ssm_z_cols(s), 4096);

    ExecShape wide = gated_hybrid_shape();  // the 27B: 24 heads x 256
    wide.n_heads = 24;
    wide.attn_gate_cols = 6144;
    wide.ssm_inner_size = 6144;
    EXPECT_EQ(exec_ssm_z_cols(wide), 6144);
}

// ssm_dt_buf_ holds alpha at 0 and beta at exec_gdn_beta_offset(n). The old size,
// align256(2 * n * n_heads * es), is 64/128 B short at n % 4 == 1/2 (n_heads 32, FP16).
TEST(ExecGdnDtBytes, BetaFitsForEveryRowCountUpToMaxTokens) {
    for (int n_heads : {16, 32, 48, 64}) {
        for (int64_t n = 1; n <= 4096; ++n) {
            const size_t beta_end = exec_gdn_beta_offset(n, n_heads, 2) + static_cast<size_t>(n) * n_heads * 2;
            ASSERT_LE(beta_end, exec_gdn_dt_bytes(n, n_heads, 2)) << "n=" << n << " n_heads=" << n_heads;
            ASSERT_LE(beta_end, exec_gdn_dt_bytes(4096, n_heads, 2)) << "n=" << n << " n_heads=" << n_heads;
        }
    }
}

TEST(ExecGdnDtBytes, OldSizeOverranAtTheTranscriptTailChunk) {
    // Qwen3.5-4B: 32 v-heads. prompt1 = 422 tokens -> tail chunk n = 6; M=1 fused input n = 1.
    auto old_bytes = [](int64_t n) { return ((static_cast<size_t>(n) * 32 * 2 * 2) + 255) & ~size_t(255); };
    EXPECT_EQ(exec_gdn_beta_offset(6, 32, 2) + 6 * 32 * 2, 896u);
    EXPECT_EQ(old_bytes(6), 768u);
    EXPECT_EQ(exec_gdn_dt_bytes(6, 32, 2), 1024u);
    EXPECT_EQ(exec_gdn_beta_offset(1, 32, 2) + 32 * 2, 320u);
    EXPECT_EQ(old_bytes(1), 256u);
    EXPECT_EQ(exec_gdn_dt_bytes(1, 32, 2), 512u);
}

// conv_f32 ([rows, conv_channels] FP32) must end inside ssm_proj_buf_ at every row count, the
// carve being sized at the current n. Ling-3.0 KDA with the GDN n == 1 offset ended 3840 B past
// it, inside ssm_xBC_buf_, and the f projection written there clobbered 960 V columns per decode.
TEST(ExecSsmConvF32, EndsInsideTheProjBufferForGdnAndKda) {
    struct Geo {
        const char* name;
        int inner, conv_channels, dt_rank;
        bool kda;
    };
    const Geo geos[] = {{"Qwen3.5 GDN", 4096, 8192, 32, false}, {"Ling-3.0 KDA", 2048, 6144, 16, true}};
    for (const auto& g : geos) {
        const int proj_dim = g.inner + g.conv_channels + g.dt_rank;  // ModelConfig::ssm_proj_dim
        for (int64_t rows : {1, 2, 16, 28}) {
            const size_t end = exec_ssm_conv_f32_offset(rows, g.conv_channels, 2, g.kda) +
                               (static_cast<size_t>(rows) * g.conv_channels * sizeof(float));
            EXPECT_LE(end, exec_ssm_proj_bytes(rows, proj_dim, sizeof(float))) << g.name << " rows=" << rows;
        }
    }
    // The overrun the KDA route avoids: the GDN offset on the Ling geometry.
    EXPECT_EQ(exec_ssm_conv_f32_offset(1, 6144, 2, false) + (6144 * sizeof(float)) -
                  exec_ssm_proj_bytes(1, 2048 + 6144 + 16, sizeof(float)),
              3840u);
    EXPECT_EQ(exec_ssm_conv_f32_offset(1, 6144, 2, true), 0u);
}

// Kimi-Linear (32 KDA heads x 128: inner 4096, conv 12288, dt 32): the three split q/k/v GEMM outputs
// fit ssm_proj_buf_ and the rank-128 LoRA intermediate fits ssm_y_buf_ ([rows, inner] FP16) at every
// row count; the blocks sit back to back, so k starts where q ends.
TEST(ExecKdaKimiScratch, SplitQkvAndLoraFitTheirBuffers) {
    const int inner = 4096, conv_channels = 3 * inner, dt_rank = 32, rank = 128;
    const int proj_dim = inner + conv_channels + dt_rank;  // ModelConfig::ssm_proj_dim
    for (int64_t rows : {1, 2, 16, 28, 2048}) {
        EXPECT_LE(exec_kda_split_qkv_bytes(rows, inner, 2),
                  exec_ssm_proj_bytes(rows, proj_dim, sizeof(float)))
            << "rows=" << rows;
        EXPECT_EQ(exec_kda_split_qkv_offset(rows, inner, 2, 1), static_cast<size_t>(rows) * inner * 2);
        EXPECT_EQ(exec_kda_split_qkv_bytes(rows, inner, 2), 3 * exec_kda_split_qkv_offset(rows, inner, 2, 1));
        EXPECT_LE(exec_kda_lora_bytes(rows, rank, 2), static_cast<size_t>(rows) * inner * 2)
            << "rows=" << rows;
    }
    EXPECT_EQ(exec_kda_lora_bytes(3, rank, 2), 768u);
    EXPECT_GT(exec_kda_lora_bytes(1, inner + 1, 2), static_cast<size_t>(inner) * 2)
        << "rank > inner overflows y";
}
