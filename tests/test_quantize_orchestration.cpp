// imp-quantize orchestration on the CPU lane (AUDIT_SURFACES Q-16): the host steps between the source
// shards and the kernels. Each is silent when wrong: a fused sibling quantized at its own scale, a norm
// folded in the wrong convention, a pre-scale pair applied to a tensor the writer keeps, a calibrated
// run that never folds. Device steps (search_group_scale, quantize_one, WeightQuantizer) stay on test-quant.

#include "../tools/imp-quantize/act_prescale.h"
#include "../tools/imp-quantize/awq.h"
#include "../tools/imp-quantize/fp8_head.h"
#include "../tools/imp-quantize/source_tensors.h"

#include "core/fp_bits.h"
#include "model/safetensors_raw.h"
#include "model/safetensors_writer.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace imp;
using namespace imp::quantize;

namespace {

struct TmpDir {
    fs::path path;
    TmpDir() {
        std::string tmpl = (fs::temp_directory_path() / "imp_qorch_XXXXXX").string();
        path = mkdtemp(tmpl.data()) ? fs::path(tmpl) : fs::path();
    }
    ~TmpDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    void write(const std::string& name, const std::string& text) const { std::ofstream(path / name) << text; }
};

// An F16 matrix [n, k] filled with `v`, one element (index 0) set to `peak` when given.
struct F16Tensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> bits;
    F16Tensor(std::string n, std::vector<int64_t> s, float v, float peak = 0.0f)
        : name(std::move(n)), shape(std::move(s)) {
        int64_t numel = 1;
        for (int64_t d : shape)
            numel *= d;
        bits.assign(static_cast<size_t>(numel), float_to_half(v));
        if (peak != 0.0f)
            bits[0] = float_to_half(peak);
    }
    SafeTensorsOut out() const { return {name, "F16", shape, bits.data(), bits.size() * 2}; }
    RawTensor raw() const { return {name, "F16", shape, bits.data(), bits.size() * 2}; }
};

std::unique_ptr<RawSafeTensors> shard(const TmpDir& d, const std::string& file,
                                      const std::vector<F16Tensor>& ts) {
    std::vector<SafeTensorsOut> outs;
    for (const auto& t : ts)
        outs.push_back(t.out());
    const std::string path = (d.path / file).string();
    EXPECT_EQ(write_safetensors(path, outs), "");
    auto r = std::make_unique<RawSafeTensors>();
    EXPECT_EQ(r->open(path), "");
    return r;
}

const std::string kL0 = "model.layers.0.";

}  // namespace

// ---- plan_fused_scales ----------------------------------------------------------------------------

// q/k/v share max(absmax) / 6 even when v sits in another shard (Q-8 class); a member the writer keeps
// (K % 16 != 0, gated q_proj) neither gets a scale nor lifts its sibling's.
TEST(QuantizeOrchestration, FusedScalesSpanShardsAndSkipKeptMembers) {
    TmpDir d;
    ASSERT_FALSE(d.path.empty());
    std::vector<std::unique_ptr<RawSafeTensors>> opened;
    opened.push_back(shard(d, "a.safetensors",
                           {F16Tensor(kL0 + "self_attn.q_proj.weight", {16, 16}, 1.0f, 2.0f),
                            F16Tensor(kL0 + "self_attn.k_proj.weight", {16, 16}, 0.5f),
                            F16Tensor(kL0 + "mlp.gate_proj.weight", {16, 16}, 1.0f),
                            F16Tensor(kL0 + "mlp.up_proj.weight", {16, 24}, 32.0f),  // K=24: kept
                            F16Tensor("model.layers.1.self_attn.q_proj.weight", {16, 16}, 16.0f),
                            F16Tensor("model.layers.1.self_attn.k_proj.weight", {16, 16}, 1.0f)}));
    opened.push_back(shard(d, "b.safetensors", {F16Tensor(kL0 + "self_attn.v_proj.weight", {16, 16}, 4.0f)}));

    const Options opt;
    const std::set<std::string> gated = {"model.layers.1.self_attn.q_proj.weight"};
    std::map<std::string, float> forced;
    ASSERT_TRUE(plan_fused_scales(opened, opt, {}, gated, {}, awq::Plan{}, forced));
    const float qkv = export_tensor_scale(4.0f);
    EXPECT_FLOAT_EQ(forced.at(kL0 + "self_attn.q_proj.weight"), qkv);
    EXPECT_FLOAT_EQ(forced.at(kL0 + "self_attn.k_proj.weight"), qkv);
    EXPECT_FLOAT_EQ(forced.at(kL0 + "self_attn.v_proj.weight"), qkv);
    EXPECT_FALSE(forced.contains(kL0 + "mlp.gate_proj.weight")) << "its only sibling is kept";
    EXPECT_FALSE(forced.contains(kL0 + "mlp.up_proj.weight"));
    EXPECT_FALSE(forced.contains("model.layers.1.self_attn.k_proj.weight")) << "gated q_proj is no sibling";
    EXPECT_EQ(forced.size(), 3u);

    // The planner measures what the writer quantizes: the AWQ column scale on v moves the shared scale.
    awq::Plan plan;
    plan.col_scale[kL0 + "self_attn.v_proj.weight"] = std::vector<float>(16, 0.25f);
    forced.clear();
    ASSERT_TRUE(plan_fused_scales(opened, opt, {}, gated, {}, plan, forced));
    EXPECT_FLOAT_EQ(forced.at(kL0 + "self_attn.v_proj.weight"), export_tensor_scale(2.0f));  // q's peak
}

// ---- write_kept_tensor ----------------------------------------------------------------------------

TEST(QuantizeOrchestration, KeptTensorFoldsInItsOwnDtypeAndConvention) {
    const F16Tensor norm(kL0 + "input_layernorm.weight", {4}, 1.0f);
    const RawTensor t = norm.raw();
    awq::Plan plan;
    plan.vec_div[t.name] = {2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<std::vector<unsigned char>> folded;
    std::vector<std::vector<uint16_t>> widened;
    std::vector<SafeTensorsOut> out;

    ASSERT_TRUE(write_kept_tensor(t, plan, {}, /*dry_run=*/false, folded, widened, out));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].dtype, "F16");
    EXPECT_NE(out[0].data, t.data) << "a fresh copy, the mmap stays untouched";
    EXPECT_EQ(static_cast<const uint16_t*>(out[0].data)[0], float_to_half(0.5f));  // plain: g / s
    EXPECT_EQ(norm.bits[0], float_to_half(1.0f));

    plan.vec_offset[t.name] = NormOffset::Unit;  // (1 + g) / s - 1: 2 / 2 - 1 = 0
    ASSERT_TRUE(write_kept_tensor(t, plan, {}, false, folded, widened, out));
    EXPECT_EQ(static_cast<const uint16_t*>(out[1].data)[0], float_to_half(0.0f));

    // Dry run writes nothing, so it folds nothing.
    ASSERT_TRUE(write_kept_tensor(t, plan, {}, /*dry_run=*/true, folded, widened, out));
    EXPECT_EQ(out[2].data, t.data);
    EXPECT_EQ(folded.size(), 2u);

    // A divisor of the wrong length is refused, not half applied.
    plan.vec_div[t.name] = {2.0f, 2.0f};
    EXPECT_FALSE(write_kept_tensor(t, plan, {}, false, folded, widened, out));
    EXPECT_EQ(out.size(), 3u);
}

TEST(QuantizeOrchestration, KeptMatrixThePlanScalesIsWrittenAsF16) {
    const std::vector<uint16_t> bf16(16 * 16, float_to_bf16(1.0f));
    const RawTensor m{kL0 + "self_attn.kv_b_proj.weight", "BF16", {16, 16}, bf16.data(), bf16.size() * 2};
    awq::Plan plan;
    std::vector<std::vector<unsigned char>> folded;
    std::vector<std::vector<uint16_t>> widened;
    std::vector<SafeTensorsOut> out;

    ASSERT_TRUE(write_kept_tensor(m, plan, {}, false, folded, widened, out));  // untouched: copied through
    EXPECT_EQ(out[0].dtype, "BF16");
    EXPECT_EQ(out[0].data, m.data);

    plan.row_div[m.name] = std::vector<float>(16, 0.5f);  // rows / 0.5 = x2
    ASSERT_TRUE(write_kept_tensor(m, plan, {}, false, folded, widened, out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[1].dtype, "F16");
    EXPECT_EQ(out[1].nbytes, 16u * 16u * 2u);
    EXPECT_EQ(static_cast<const uint16_t*>(out[1].data)[17], float_to_half(2.0f));
}

// ---- emit_fp8_head (host arms; the codes come from the device kernel) ------------------------------

TEST(QuantizeOrchestration, Fp8HeadDryRunCountsBytesAndWritesNothing) {
    std::vector<Fp8Head> store;
    std::vector<SafeTensorsOut> out;
    size_t bytes = 0;
    const RawTensor other{"model.embed_tokens.weight", "BF16", {1024, 256}, nullptr, 1024 * 256 * 2};
    EXPECT_EQ(emit_fp8_head(other, true, store, out, bytes), 0);
    const RawTensor narrow{"lm_head.weight", "BF16", {1024, 2880}, nullptr, 1024 * 2880 * 2};
    EXPECT_EQ(emit_fp8_head(narrow, true, store, out, bytes), 0) << "2880 % 256 != 0: kept at source";
    EXPECT_EQ(bytes, 0u);

    const RawTensor head{"lm_head.weight", "BF16", {1024, 256}, nullptr, 1024 * 256 * 2};
    EXPECT_EQ(emit_fp8_head(head, /*dry_run=*/true, store, out, bytes), 1);
    EXPECT_EQ(bytes, fp8_head_bytes(1024, 256));
    EXPECT_EQ(bytes, 1024u * 256u + 1024u * 4u);
    EXPECT_TRUE(out.empty());
    EXPECT_TRUE(store.empty());
}

// ---- apply_act_prescale ---------------------------------------------------------------------------

TEST(QuantizeOrchestration, ActPrescaleFoldsLfm2PairsOnModeloptOnly) {
    TmpDir d;
    ASSERT_FALSE(d.path.empty());
    d.write("config.json", R"({"model_type": "lfm2"})");
    const std::string w3 = kL0 + "feed_forward.w3.weight", w2 = kL0 + "feed_forward.w2.weight";
    std::vector<std::unique_ptr<RawSafeTensors>> opened;
    opened.push_back(shard(d, "m.safetensors",
                           {F16Tensor(w3, {32, 16}, 1.0f), F16Tensor(w2, {16, 32}, 1.0f),
                            // consumer K = 24 is kept at source: its pair must not fold
                            F16Tensor("model.layers.1.feed_forward.w3.weight", {24, 16}, 1.0f),
                            F16Tensor("model.layers.1.feed_forward.w2.weight", {16, 24}, 1.0f)}));
    Options opt;
    opt.in_dir = d.path.string();
    awq::Plan plan;
    apply_act_prescale(opt, opened, {}, plan);
    ASSERT_EQ(plan.row_div.size(), 1u);
    ASSERT_EQ(plan.col_scale.size(), 1u);
    ASSERT_EQ(plan.row_div.at(w3).size(), 32u);
    EXPECT_FLOAT_EQ(plan.row_div.at(w3)[31], 1.0f / 64.0f) << "producer rows x64";
    ASSERT_EQ(plan.col_scale.at(w2).size(), 32u);
    EXPECT_FLOAT_EQ(plan.col_scale.at(w2)[0], 1.0f / 64.0f) << "consumer columns / 64";

    // compressed-tensors shares one scale across gate/up: an x64 producer would dominate it.
    opt.format = OutputFormat::CompressedTensors;
    awq::Plan ct;
    apply_act_prescale(opt, opened, {}, ct);
    EXPECT_TRUE(ct.row_div.empty() && ct.col_scale.empty());

    d.write("config.json", R"({"model_type": "qwen3"})");
    opt.format = OutputFormat::Modelopt;
    awq::Plan other;
    apply_act_prescale(opt, opened, {}, other);
    EXPECT_TRUE(other.row_div.empty() && other.col_scale.empty());
}

// ---- build_plan (the arms before the device search) -----------------------------------------------

TEST(QuantizeOrchestration, BuildPlanRefusesWhatItCannotFold) {
    TmpDir d;
    ASSERT_FALSE(d.path.empty());
    const std::string cfg = (d.path / "config.json").string();
    const CalibrationStats stats;
    const std::map<std::string, const RawTensor*> none;
    auto err = [&](const std::string& groups) {
        auto p = awq::build_plan(none, stats, cfg, groups);
        return p ? std::string() : p.error();
    };
    EXPECT_NE(err("ABZ").find("outside"), std::string::npos);
    EXPECT_NE(err("").find("cannot read"), std::string::npos);
    d.write("config.json", R"({"model_type": "gemma3"})");
    EXPECT_NE(err("").find("does not support model_type 'gemma3'"), std::string::npos);
    d.write(
        "config.json",
        R"({"model_type": "gemma4", "num_hidden_layers": 1, "num_attention_heads": 4, "hidden_size": 64})");
    EXPECT_NE(err("").find("no default group set"), std::string::npos);
    d.write("config.json", R"({"model_type": "qwen3", "num_hidden_layers": 1})");
    EXPECT_NE(err("").find("layer/head geometry"), std::string::npos);
    d.write("config.json",
            R"({"model_type": "qwen3", "num_hidden_layers": 1, "num_attention_heads": 4,
                "num_key_value_heads": 1, "hidden_size": 64})");
    const F16Tensor stray("transformer.h.0.attn.weight", {16, 16}, 1.0f);
    const RawTensor stray_raw = stray.raw();
    const std::map<std::string, const RawTensor*> unprefixed = {{stray_raw.name, &stray_raw}};
    auto p = awq::build_plan(unprefixed, stats, cfg, "");
    ASSERT_FALSE(p);
    EXPECT_NE(p.error().find("per-layer tensor prefix"), std::string::npos);
}

// n_rep 4 on a dense model: groups A and C off by default; a site without a calibration entry is
// skipped and counted, never searched, so the plan folds nothing.
TEST(QuantizeOrchestration, BuildPlanWideGqaDefaultAndUncalibratedSitesSkip) {
    TmpDir d;
    ASSERT_FALSE(d.path.empty());
    d.write("config.json",
            R"({"model_type": "qwen3", "num_hidden_layers": 1, "num_attention_heads": 4,
                "num_key_value_heads": 1, "hidden_size": 64})");
    const std::vector<F16Tensor> ts = {
        F16Tensor(kL0 + "input_layernorm.weight", {64}, 1.0f),
        F16Tensor(kL0 + "self_attn.q_proj.weight", {64, 64}, 1.0f),
        F16Tensor(kL0 + "self_attn.k_proj.weight", {16, 64}, 1.0f),
        F16Tensor(kL0 + "self_attn.v_proj.weight", {16, 64}, 1.0f),
        F16Tensor(kL0 + "self_attn.o_proj.weight", {64, 64}, 1.0f),
        F16Tensor(kL0 + "post_attention_layernorm.weight", {64}, 1.0f),
        F16Tensor(kL0 + "mlp.gate_proj.weight", {32, 64}, 1.0f),
        F16Tensor(kL0 + "mlp.up_proj.weight", {32, 64}, 1.0f),
        F16Tensor(kL0 + "mlp.down_proj.weight", {64, 32}, 1.0f),
    };
    std::vector<RawTensor> raws;
    for (const auto& t : ts)
        raws.push_back(t.raw());
    std::map<std::string, const RawTensor*> index;
    for (const auto& r : raws)
        index[r.name] = &r;

    auto p = awq::build_plan(index, CalibrationStats{}, (d.path / "config.json").string(), "");
    ASSERT_TRUE(p) << p.error();
    EXPECT_EQ(p->groups, awq::kAwqWideGqaGroups);
    EXPECT_EQ(p->n_rep, 4);
    EXPECT_FALSE(p->hybrid);
    EXPECT_GT(p->groups_disabled, 0);
    EXPECT_GT(p->groups_skipped, 0);
    EXPECT_EQ(p->groups_scaled, 0);
    EXPECT_TRUE(p->col_scale.empty() && p->row_div.empty() && p->vec_div.empty());
    bool wide_note = false, uncalibrated = false;
    for (const auto& n : p->notes) {
        wide_note = wide_note || n.contains("attention groups A, C off");
        uncalibrated = uncalibrated || n.contains("no calibration entry");
    }
    EXPECT_TRUE(wide_note);
    EXPECT_TRUE(uncalibrated);
}
