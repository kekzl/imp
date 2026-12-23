// Reasoning state of a Muse Glimmer reply in the engine: no single id opens it, the header
// " to=self<|message|>" does, and <|eom|> closes it. Drives the real StopAndSnapshot on the CPU.

#include "exec/executor.h"
#include "exec/inference_state.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/layer_offload.h"
#include "memory/recurrent_snapshot_store.h"
#include "memory/ssm_state.h"
#include "memory/vram_allocator.h"
#include "model/chat_template.h"
#include "model/model.h"
#include "muse_fixture.h"
#include "runtime/banned_tokens.h"
#include "runtime/batch.h"
#include "runtime/config.h"
#include "runtime/engine_services.h"
#include "runtime/request.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/think_stop_logic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace mf = muse_fixture;
using Ids = std::vector<int32_t>;

struct Policy {
    imp::RuntimeConfig rc;
    imp::EngineRuntimeState rt;
    imp::EngineCapabilities caps;
    imp::VRAMAllocator vram;
    std::shared_ptr<imp::Model> model;
    std::unique_ptr<imp::GraphExecutor> executor;
    imp::CudaStream stream;
    std::unique_ptr<imp::KVCacheManager> kv;
    imp::KVCache* kv_cache = nullptr;
    imp::GPUBatchPool pool;
    std::unique_ptr<imp::LayerOffloadManager> offload;
    bool swa = false;
    std::unique_ptr<imp::SSMState> ssm;
    imp::RecurrentSlotMap slots;
    std::unique_ptr<imp::RecurrentSnapshotStore> snapshots;
    imp::ChatTemplate tpl;
    imp::StopAndSnapshot stop{imp::EngineServices{rc, rt, caps, vram, model, executor, stream, kv, kv_cache,
                                                  pool, offload, swa, ssm, slots, snapshots, tpl}};
    imp::Request req;

    Policy() {
        imp::resolve_muse_reasoning(mf::tokenizer(), stop.vocab());
        req.max_tokens = 1000;
    }
    void take(int32_t t) {
        req.output_tokens.push_back(t);
        stop.track_think_state(req, t);
    }
    void write(const std::string& text) {
        for (const int32_t t : mf::tokenizer().encode(text, /*no_prefix=*/true))
            take(t);
    }
    // One sampling step: the id the sampler is forced to, -1 = free.
    int32_t forced() {
        imp::InferenceState st;
        stop.fill_sampling_params(req, st);
        return st.force_token;
    }
};

}  // namespace

TEST(MuseThink, HeaderOpensAndEndOfMessageCloses) {
    Policy p;
    p.write(" to=self");
    EXPECT_FALSE(p.req.in_think_block);
    p.take(mf::kMessage);
    EXPECT_TRUE(p.req.in_think_block);
    p.write("weigh it");
    EXPECT_TRUE(p.req.in_think_block);
    p.take(mf::kEom);
    EXPECT_FALSE(p.req.in_think_block);
    p.write("<|start|>assistant to=commentary<|message|>note<|eom|><|start|>assistant to=user<|message|>");
    EXPECT_FALSE(p.req.in_think_block);
    p.write("the text <think> and to=self stay text");
    EXPECT_FALSE(p.req.in_think_block) << "a stop would be suppressed here";
}

TEST(MuseThink, BudgetForcesTheAnswerHeaderOnce) {
    Policy p;
    p.req.think_budget = 0.5F;
    p.req.think_budget_tokens = 3;
    p.write(" to=self<|message|>");
    EXPECT_EQ(p.stop.think_tokens_left(p.req), 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(p.forced(), -1) << i;
        p.take(1000 + i);
    }
    const Ids want = mf::tokenizer().encode("<|eom|><|start|>assistant to=user<|message|>", true);
    for (const int32_t w : want) {
        ASSERT_EQ(p.forced(), w);
        p.take(w);
    }
    EXPECT_FALSE(p.req.in_think_block);
    EXPECT_EQ(p.forced(), -1);
}

TEST(MuseThink, AnAnswerNeverSpendsTheBudget) {
    Policy p;
    p.req.think_budget = 0.5F;
    p.req.think_budget_tokens = 2;
    p.write(" to=user<|message|>one two three four five");
    EXPECT_EQ(p.forced(), -1);
    EXPECT_EQ(p.stop.think_tokens_left(p.req), imp::think_logic::kThinkUnbounded);
}

TEST(MuseThink, EndThinkingEndsAnOpenBlockOnly) {
    Policy p;
    EXPECT_TRUE(p.stop.think_closer_available());
    p.req.end_thinking = true;
    EXPECT_EQ(p.forced(), -1);
    p.write(" to=self<|message|>a");
    EXPECT_EQ(p.forced(), mf::kEom);
}

// A chained pipeline step decides before the in-flight token is visible.
TEST(MuseThink, ChainedStepKeepsAForcedSequence) {
    using imp::think_logic::chained_force;
    EXPECT_EQ(chained_force(mf::kStart, mf::kEom, mf::kEom, -1, /*sequence=*/true), mf::kStart);
    EXPECT_EQ(chained_force(7, 7, 7, 5, false), -1);  // </think> is in flight
    EXPECT_EQ(chained_force(5, 5, 7, 5, false), 7);   // "\n" is in flight, </think> follows
    EXPECT_EQ(chained_force(-1, -1, 7, 5, false), -1);
}

TEST(MuseThink, ProtocolMarkersAreSampleable) {
    const Ids banned = imp::build_banned_token_ids(&mf::tokenizer(), {mf::kEot}, {});
    const auto has = [&](int32_t id) { return std::find(banned.begin(), banned.end(), id) != banned.end(); };
    for (const int32_t id : {mf::kEom, mf::kEot, mf::kStart, mf::kMessage})
        EXPECT_FALSE(has(id)) << id;
    EXPECT_TRUE(has(mf::kBos));
    EXPECT_TRUE(has(200018)) << "<|finetune_right_pad|>";
}

// The sampler's DRY history: no other penalty is needed, and a row copied from one with DRY starts clean.
TEST(FillSamplingParams, DryHasItsOwnHistoryLength) {
    Policy p;
    p.req.dry_multiplier = 0.8f;
    imp::InferenceState st;
    p.stop.fill_sampling_params(p.req, st);
    EXPECT_FALSE(st.dry_active());
    p.req.output_tokens = {5, 6, 5, 6};
    p.stop.fill_sampling_params(p.req, st);
    EXPECT_TRUE(st.dry_active());
    EXPECT_EQ(st.n_host_penalty_tokens, 4);
    EXPECT_EQ(st.n_penalty_tokens, 0);
    imp::Request plain;
    plain.output_tokens = {1};
    p.stop.fill_sampling_params(plain, st);
    EXPECT_FALSE(st.dry_active());
    EXPECT_EQ(st.host_penalty_tokens, nullptr);
}
