#include "model/weight_map_layer.h"
#include "model/weight_map_arch.h"
#include "model/gdn_fused_split.h"
#include "core/logging.h"
#include "model/model_limits.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace imp {

// Helper: write one of weight_scale / weight_scale_2 / input_scale into
// model.nvfp4_scratch_[key], depending on `kind`. Used by every NVFP4-
// prequant scale-routing branch in apply_weights().
void route_nvfp4_scale(Model& model, const std::string& key, const std::string& kind, const Tensor& t) {
    auto& sc = model.nvfp4_scratch_[key];
    if (kind == "weight_scale")
        sc.weight_scale = t;
    else if (kind == "weight_scale_2")
        sc.weight_scale_2 = t;
    else if (kind == "input_scale")
        sc.input_scale = t;
}

namespace {

using Slot = std::pair<std::string_view, Tensor TransformerLayer::*>;
using ExpertSlot = std::pair<std::string_view, std::vector<Tensor> TransformerLayer::*>;
using GptqSlot = std::pair<std::string_view, TransformerLayer::GPTQWeight TransformerLayer::*>;
using ScaleSlot = std::pair<std::string_view, const char*>;  // proj -> nvfp4_scratch_ slot

using L = TransformerLayer;

bool is_nvfp4_scale_kind(const std::string& k) {
    return k == "weight_scale" || k == "weight_scale_2" || k == "input_scale";
}

// Assigns `t` to the slot `key` names in `table`; false when the table has no such key.
template <typename Table>
bool put_slot(TransformerLayer& layer, const Table& table, std::string_view key, const Tensor& t) {
    const auto* hit = find_entry(table, key);
    if (!hit)
        return false;
    layer.*(hit->second) = t;
    return true;
}

// Routes an NVFP4 scale to "L<i>.<slot>" for the slot `proj` names in `table`.
template <typename Table>
bool route_scale(const LayerCtx& c, const Table& table, std::string_view proj, const std::string& kind) {
    const auto* hit = find_entry(table, proj);
    if (!hit)
        return false;
    route_nvfp4_scale(c.model, c.key_prefix + hit->second, kind, c.t);
    return true;
}

// Ensure expert vectors within a layer have at least (idx + 1) elements.
bool ensure_expert(TransformerLayer& layer, int idx) {
    if (idx >= kMaxModelExperts) {
        IMP_LOG_WARN("WeightMap: expert index %d exceeds the %d-expert limit, tensor dropped", idx,
                     kMaxModelExperts);
        return false;
    }
    int needed = idx + 1;
    if (static_cast<int>(layer.expert_w_gate.size()) < needed)
        layer.expert_w_gate.resize(needed);
    if (static_cast<int>(layer.expert_w_up.size()) < needed)
        layer.expert_w_up.resize(needed);
    if (static_cast<int>(layer.expert_w_down.size()) < needed)
        layer.expert_w_down.resize(needed);
    return true;
}

// Assigns one GPTQ sub-tensor (qweight/qzeros/scales/g_idx) by field name; true iff `field`
// named a known slot. Shared by the self_attn and mlp GPTQ branches (same field set, only
// the proj->slot mapping differs).
bool assign_gptq_field(TransformerLayer::GPTQWeight* gptq, const std::string& field, const Tensor& t) {
    if (!gptq)
        return false;
    if (field == "qweight")
        gptq->qweight = t;
    else if (field == "qzeros")
        gptq->qzeros = t;
    else if (field == "scales")
        gptq->scales = t;
    else if (field == "g_idx")
        gptq->g_idx = t;
    else
        return false;
    return true;
}

// Q and K/V row counts of a fused qkv_proj (Phi-4).
struct QkvRows {
    int q_rows;
    int kv_rows;
};
QkvRows qkv_rows(const ModelConfig& mc) {
    if (mc.n_heads <= 0)
        return {0, 0};
    int hd = mc.head_dim > 0 ? mc.head_dim : (mc.d_model / mc.n_heads);
    return {mc.n_heads * hd, mc.n_kv_heads * hd};
}

// A fused weight or its group scale is cut by row counts from the config: both must agree first.
bool is_fused_qkv(const Tensor& t, const QkvRows& r) {
    return t.ndim == 2 && r.q_rows > 0 && r.kv_rows > 0 && t.shape[0] == r.q_rows + (2 * r.kv_rows);
}

constexpr Slot kAttnProj[] = {{"q_proj", &L::wq}, {"k_proj", &L::wk}, {"v_proj", &L::wv}, {"o_proj", &L::wo}};
constexpr Slot kMlpProj[] = {{"gate_proj", &L::w_gate}, {"up_proj", &L::w_up}, {"down_proj", &L::w_down}};
constexpr Slot kSharedProj[] = {{"gate_proj", &L::w_gate_shared},
                                {"up_proj", &L::w_up_shared},
                                {"down_proj", &L::w_down_shared}};
constexpr ExpertSlot kExpertProj[] = {{"gate_proj", &L::expert_w_gate},
                                      {"up_proj", &L::expert_w_up},
                                      {"down_proj", &L::expert_w_down}};
constexpr ExpertSlot kMixtralExperts[] = {{"w1", &L::expert_w_gate},
                                          {"w3", &L::expert_w_up},
                                          {"w2", &L::expert_w_down}};

// Fused QKV (Phi-4): [Q+K+V, K_packed] → split into wq, wk, wv.
bool split_fused_qkv(const LayerCtx& c) {
    const Tensor& t = c.t;
    TransformerLayer& layer = c.layer;
    const QkvRows rows = qkv_rows(c.model.config_);
    if (!is_fused_qkv(t, rows))
        return false;
    const auto [q_rows, kv_rows] = rows;
    size_t row_bytes = t.nbytes() / static_cast<size_t>(t.shape[0]);
    layer.wq = t;
    layer.wq.shape[0] = q_rows;
    layer.wk = t;
    layer.wk.data = static_cast<char*>(t.data) + (static_cast<size_t>(q_rows) * row_bytes);
    layer.wk.shape[0] = kv_rows;
    layer.wv = t;
    layer.wv.data = static_cast<char*>(t.data) + (static_cast<size_t>(q_rows + kv_rows) * row_bytes);
    layer.wv.shape[0] = kv_rows;
    if (t.scales) {
        int64_t scale_cols = t.shape[1] / 8;
        size_t scale_row_bytes = static_cast<size_t>(scale_cols);
        layer.wk.scales = static_cast<char*>(t.scales) + (static_cast<size_t>(q_rows) * scale_row_bytes);
        layer.wv.scales = static_cast<char*>(t.scales) +
                          (static_cast<size_t>(q_rows + kv_rows) * scale_row_bytes);
    }
    // The only producer of a real q|k|v split. The loader's
    // scale fix-up requires this flag (model_config.h).
    layer.qkv_split_from_fused = true;
    IMP_LOG_DEBUG("  qkv_proj split: Q[%d] K[%d] V[%d]", q_rows, kv_rows, kv_rows);
    return true;
}

// -- Attention: self_attn.{q,k,v,o}_proj.weight --
// Also MLA (DeepSeek-V2/V3): kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj
bool assign_attention(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 6 || p[3] != "self_attn" || p[5] != "weight")
        return false;
    const std::string& proj = p[4];
    return put_slot(c.layer, kAttnProj, proj, c.t) || assign_mla_tensor(c.layer, proj, c.t) ||
           (proj == "qkv_proj" && split_fused_qkv(c));
}

// -- Attention norm: input_layernorm.weight --
bool assign_input_norm(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 5 || p[3] != "input_layernorm" || p[4] != "weight")
        return false;
    c.layer.attn_norm = c.t;
    return true;
}

// post_attention_layernorm.weight: Llama convention treats it as the pre-FFN norm; Gemma
// 3/4 treats it as the sandwich norm applied AFTER attention output (routed separately in
// the Gemma-4 block below).
bool assign_post_attention_norm(const LayerCtx& c) {
    const auto& p = c.parts;
    if (c.gemma4_layout || p.size() < 5 || p[3] != "post_attention_layernorm" || p[4] != "weight")
        return false;
    // Olmo-3 (no pre-norms) and Muse Glimmer (sandwich): the attention output norm.
    const bool output_norm = c.arch == ModelArch::OLMO3 || c.arch == ModelArch::MUSE_GLIMMER;
    (output_norm ? c.layer.post_attn_norm : c.layer.ffn_norm) = c.t;
    return true;
}

// Gemma-4 MoE: mlp.{gate,up,down}_proj.weight is the SHARED EXPERT, not dense MLP. Routes
// to w_*_shared; must come before the generic dense-MLP branch (dense Gemma-4/31B falls
// through to the standard w_gate/w_up/w_down path).
bool assign_gemma4_shared_mlp(const LayerCtx& c) {
    const auto& p = c.parts;
    return c.gemma4_moe_layout && p.size() >= 6 && p[3] == "mlp" && p[5] == "weight" &&
           put_slot(c.layer, kSharedProj, p[4], c.t);
}

// experts.gate_up_proj -> expert_gate_packed (expert_up_packed left null → weight_upload splits
// the fused tensor); experts.down_proj -> expert_down_packed
constexpr Slot kGemma4Packed[] = {{"gate_up_proj", &L::expert_gate_packed},
                                  {"down_proj", &L::expert_down_packed}};
// router.scale  (per-channel router input scale == ffn_gate_inp.scale)
// router.per_expert_scale  (per-expert down output scale)
constexpr Slot kGemma4Router[] = {{"scale", &L::ffn_gate_inp_scale},
                                  {"per_expert_scale", &L::expert_down_scale}};
// Gemma-4 FFN norm variants (parallel shared-MLP + MoE branches): pre_ffw_norm_2/
// post_ffw_norm_1/post_ffw_norm_2 are the parallel-branch norms (GGUF analogue);
// pre/post_feedforward_layernorm (base) are the standard FFN norms, routed to
// layer.ffn_norm/post_ffn_norm mirroring the GGUF loader.
constexpr Slot kGemma4Norms[] = {
    {"pre_feedforward_layernorm_2", &L::ffn_pre_norm_2},
    {"post_feedforward_layernorm_1", &L::ffn_post_norm_1},
    {"post_feedforward_layernorm_2", &L::ffn_post_norm_2},
    {"pre_feedforward_layernorm", &L::ffn_norm},
    {"post_feedforward_layernorm", &L::post_ffn_norm},
    // Gemma 3/4 sandwich norm — distinct from Llama's FFN norm.
    {"post_attention_layernorm", &L::post_attn_norm},
};

// Gemma 4: router + packed MoE experts + per-layer extras:
//   experts.gate_up_proj  (3D [n_exp,2*moe_ff,d])  -> expert_gate_packed
//   experts.down_proj     (3D [n_exp,d,moe_ff])    -> expert_down_packed
//   router.proj.weight    [n_exp,d]                -> moe_gate
//   *_layernorm(_1|_2) variants                    -> ffn_{pre,post}_norm_{1,2}
//   post_attention_layernorm.weight                -> post_attn_norm
bool assign_gemma4_layer(const LayerCtx& c) {
    if (!c.gemma4_layout)
        return false;
    const auto& p = c.parts;
    if (p[3] == "experts")
        return p.size() >= 5 && put_slot(c.layer, kGemma4Packed, p[4], c.t);
    if (p[3] == "router") {
        // router.proj.weight (the gating matrix)
        if (p.size() >= 6 && p[4] == "proj" && p[5] == "weight") {
            c.layer.moe_gate = c.t;
            return true;
        }
        return p.size() >= 5 && put_slot(c.layer, kGemma4Router, p[4], c.t);
    }
    // layer_scalar  (per-layer output scalar)
    if (p[3] == "layer_scalar") {
        c.layer.layer_out_scale = c.t;
        return true;
    }
    return p.size() >= 5 && p[4] == "weight" && put_slot(c.layer, kGemma4Norms, p[3], c.t);
}

// Fused gate+up (Phi-4): [2*d_ff, K_packed] → split into w_gate, w_up.
bool split_fused_gate_up(const LayerCtx& c) {
    const Tensor& t = c.t;
    TransformerLayer& layer = c.layer;
    if (t.ndim != 2 || t.shape[0] < 2 || t.shape[0] % 2 != 0)
        return false;
    int64_t half_rows = t.shape[0] / 2;
    int64_t cols = t.shape[1];
    size_t row_bytes = t.nbytes() / static_cast<size_t>(t.shape[0]);
    layer.w_gate = t;
    layer.w_gate.shape[0] = half_rows;
    layer.w_up = t;
    layer.w_up.data = static_cast<char*>(t.data) + (static_cast<size_t>(half_rows) * row_bytes);
    layer.w_up.shape[0] = half_rows;
    if (t.scales) {
        int64_t scale_cols = cols / 8;
        size_t scale_row_bytes = static_cast<size_t>(scale_cols);
        layer.w_up.scales = static_cast<char*>(t.scales) + (static_cast<size_t>(half_rows) * scale_row_bytes);
    }
    layer.gate_up_split_from_fused = true;  // see qkv_proj above
    IMP_LOG_DEBUG("  gate_up_proj split: gate[%lld] up[%lld]", (long long)half_rows, (long long)half_rows);
    return true;
}

// -- Dense MLP (Llama / Mistral / DeepSeek dense layers) --
bool assign_dense_mlp(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 6 || p[3] != "mlp" || p[5] != "weight")
        return false;
    return put_slot(c.layer, kMlpProj, p[4], c.t) || (p[4] == "gate_up_proj" && split_fused_gate_up(c));
}

// self_attn.{q,k,v,o}_proj.{weight_scale,...}. MLA: kv_a_proj_with_mqa packs latent+rope; route
// to kv_a_proj slot; kv_b_proj is the up-projection (quantizable). kv_a_layernorm is a norm
// weight — never quantized, no scale routing.
constexpr ScaleSlot kAttnScale[] = {{"q_proj", "wq"},
                                    {"k_proj", "wk"},
                                    {"v_proj", "wv"},
                                    {"o_proj", "wo"},
                                    {"kv_a_proj_with_mqa", "kv_a_proj"},
                                    {"kv_b_proj", "kv_b_proj"}};

// Scalars (weight_scale_2, input_scale) are per-tensor, routed to all three (wq/wk/wv).
// weight_scale is per-group [Q+K+V, K/16]; sliced by output-row range so wk/wv get their
// own per-group scale and get promoted to NVFP4 - previously the full fused scale went to
// wq only, leaving wk/wv without a weight_scale (Phase 0 skipped promoting them, garbage
// K/V projections).
void route_fused_qkv_scale(const LayerCtx& c, const std::string& kind) {
    const Tensor& t = c.t;
    if (kind != "weight_scale") {
        route_nvfp4_scale(c.model, c.key_prefix + "wq", kind, t);
        route_nvfp4_scale(c.model, c.key_prefix + "wk", kind, t);
        route_nvfp4_scale(c.model, c.key_prefix + "wv", kind, t);
        return;
    }
    const QkvRows rows = qkv_rows(c.model.config_);
    if (!is_fused_qkv(t, rows)) {
        IMP_LOG_WARN("%sqkv_proj.weight_scale has %lld rows, the config needs %d: scale dropped",
                     c.key_prefix.c_str(), static_cast<long long>(t.shape[0]),
                     rows.q_rows + (2 * rows.kv_rows));
        return;
    }
    const auto [q_rows, kv_rows] = rows;
    size_t srow = static_cast<size_t>(t.shape[1]);  // UE4M3: 1 byte/group
    Tensor sq = t, sk = t, sv = t;
    sq.shape[0] = q_rows;
    sk.shape[0] = kv_rows;
    sk.data = static_cast<char*>(t.data) + (static_cast<size_t>(q_rows) * srow);
    sv.shape[0] = kv_rows;
    sv.data = static_cast<char*>(t.data) + (static_cast<size_t>(q_rows + kv_rows) * srow);
    route_nvfp4_scale(c.model, c.key_prefix + "wq", kind, sq);
    route_nvfp4_scale(c.model, c.key_prefix + "wk", kind, sk);
    route_nvfp4_scale(c.model, c.key_prefix + "wv", kind, sv);
}

// -- NVFP4 scale tensors (ModelOpt pre-quantized) --
// self_attn.{q,k,v,o,...}_proj.{weight_scale,weight_scale_2,input_scale}
bool route_attention_scale(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 6 || p[3] != "self_attn" || !is_nvfp4_scale_kind(p[5]))
        return false;
    if (p[4] == "qkv_proj") {
        route_fused_qkv_scale(c, p[5]);
        return true;
    }
    return route_scale(c, kAttnScale, p[4], p[5]);
}

constexpr ScaleSlot kMlpScale[] = {{"gate_proj", "w_gate"}, {"up_proj", "w_up"}, {"down_proj", "w_down"}};

// weight_scale [2*ff, K/16] → slice into gate/up halves so w_up gets
// its own per-group scale and is promoted (was routed to w_gate only →
// w_up unpromoted → garbage up-projection). Scalars go to both.
void route_fused_gate_up_scale(const LayerCtx& c, const std::string& kind) {
    const Tensor& t = c.t;
    if (kind != "weight_scale") {
        route_nvfp4_scale(c.model, c.key_prefix + "w_gate", kind, t);
        route_nvfp4_scale(c.model, c.key_prefix + "w_up", kind, t);
        return;
    }
    int64_t half = t.shape[0] / 2;
    size_t srow = static_cast<size_t>(t.shape[1]);
    Tensor sg = t, su = t;
    sg.shape[0] = half;
    su.shape[0] = half;
    su.data = static_cast<char*>(t.data) + (static_cast<size_t>(half) * srow);
    route_nvfp4_scale(c.model, c.key_prefix + "w_gate", kind, sg);
    route_nvfp4_scale(c.model, c.key_prefix + "w_up", kind, su);
}

// mlp.{gate,up,down}_proj.{weight_scale,weight_scale_2,input_scale}
bool route_mlp_scale(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 6 || p[3] != "mlp" || !is_nvfp4_scale_kind(p[5]))
        return false;
    if (p[4] == "gate_up_proj") {
        route_fused_gate_up_scale(c, p[5]);
        return true;
    }
    return route_scale(c, kMlpScale, p[4], p[5]);
}

// MoE weights, Mixtral style:
//   block_sparse_moe.gate.weight               -> moe_gate
//   block_sparse_moe.experts.{e}.w1.weight      -> expert_w_gate[e]
//   block_sparse_moe.experts.{e}.w3.weight      -> expert_w_up[e]
//   block_sparse_moe.experts.{e}.w2.weight      -> expert_w_down[e]
bool assign_mixtral_moe(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p[3] != "block_sparse_moe")
        return false;
    if (p.size() >= 6 && p[4] == "gate" && p[5] == "weight") {
        c.layer.moe_gate = c.t;
        return true;
    }
    if (p.size() < 8 || p[4] != "experts" || p[7] != "weight")
        return false;
    int expert_idx = parse_index(p[5]);
    if (expert_idx < 0 || !ensure_expert(c.layer, expert_idx))
        return false;
    const ExpertSlot* hit = find_entry(kMixtralExperts, p[6]);
    if (!hit)
        return false;
    (c.layer.*(hit->second))[expert_idx] = c.t;
    return true;
}

constexpr ScaleSlot kExpertScale[] = {{"gate_proj", "expert_w_gate"},
                                      {"up_proj", "expert_w_up"},
                                      {"down_proj", "expert_w_down"}};

// experts.{e}.{gate_proj,up_proj,down_proj}.weight -> expert_w_*[e]; .{weight_scale,...} ->
// nvfp4_scratch_ "L<i>.expert_w_*.<e>". ensure_expert runs before `field` is looked at.
bool assign_expert_field(const LayerCtx& c, const std::string& idx, const std::string& proj,
                         const std::string& field) {
    int expert_idx = parse_index(idx);
    if (expert_idx < 0 || !ensure_expert(c.layer, expert_idx))
        return false;
    if (field == "weight") {
        const ExpertSlot* hit = find_entry(kExpertProj, proj);
        if (!hit)
            return false;
        (c.layer.*(hit->second))[expert_idx] = c.t;
        return true;
    }
    if (!is_nvfp4_scale_kind(field))
        return false;
    const ScaleSlot* slot = find_entry(kExpertScale, proj);
    if (!slot)
        return false;
    route_nvfp4_scale(c.model, c.key_prefix + slot->second + "." + std::to_string(expert_idx), field, c.t);
    return true;
}

constexpr Slot kRouterGate[] = {{"weight", &L::moe_gate}, {"bias", &L::moe_router_bias}};
constexpr ScaleSlot kSharedScale[] = {{"gate_proj", "w_gate_shared"},
                                      {"up_proj", "w_up_shared"},
                                      {"down_proj", "w_down_shared"}};

// MoE weights, DeepSeek style:
//   mlp.gate.weight                              -> moe_gate
//   mlp.gate.bias                                -> moe_router_bias
//   mlp.experts.{e}.gate_proj.weight             -> expert_w_gate[e]
//   mlp.experts.{e}.up_proj.weight               -> expert_w_up[e]
//   mlp.experts.{e}.down_proj.weight             -> expert_w_down[e]
//   mlp.shared_expert.{gate,up,down}_proj.weight -> w_{gate,up,down}_shared
// Each branch is keyed by a distinct parts[4], so at most one guard holds.
bool assign_deepseek_moe(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p[3] != "mlp")
        return false;
    // MoE router: mlp.gate.weight / mlp.gate.bias. parts[4]=="gate" distinguishes it from dense
    // mlp.gate_proj.weight (parts[4]=="gate_proj").
    if (p.size() >= 6 && p[4] == "gate")
        return put_slot(c.layer, kRouterGate, p[5], c.t);
    // MoE experts: mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight
    // MoE expert NVFP4 scales: mlp.experts.{e}.{proj}.{weight_scale,weight_scale_2,input_scale}
    if (p.size() >= 8 && p[4] == "experts" && (p[7] == "weight" || is_nvfp4_scale_kind(p[7])))
        return assign_expert_field(c, p[5], p[6], p[7]);
    // Shared expert: mlp.shared_expert[s].{gate,up,down}_proj.weight
    // DeepSeek-V2/V3 uses plural "shared_experts"; Qwen3/Nemotron use
    // singular "shared_expert". Accept both.
    // Shared expert NVFP4 prequant scales (Qwen3.5/3.6 llm-compressor):
    //   mlp.shared_expert[s].{proj}.{weight_scale,weight_scale_2,input_scale}
    if (p.size() >= 7 && (p[4] == "shared_expert" || p[4] == "shared_experts")) {
        if (p[6] == "weight")
            return put_slot(c.layer, kSharedProj, p[5], c.t);
        return is_nvfp4_scale_kind(p[6]) && route_scale(c, kSharedScale, p[5], p[6]);
    }
    // Shared-expert sigmoid gate (Qwen3-Next/3.5/3.6):
    //   mlp.shared_expert_gate.weight   ->   shared_expert_gate_inp
    if (p.size() >= 6 && p[4] == "shared_expert_gate" && p[5] == "weight") {
        c.layer.shared_expert_gate_inp = c.t;
        return true;
    }
    return false;
}

// MoE experts, llm-compressor format (Gemma-4 NVFP4):
//   experts.{e}.{gate_proj,up_proj,down_proj}.weight      -> expert_w_gate/up/down[e]
//   experts.{e}.{proj}.{weight_scale,weight_scale_2,...}  -> expert_nvfp4_*[e]
// Standard format has mlp.experts.{e}.*; llm-compressor omits the mlp. prefix.
bool assign_llmc_experts(const LayerCtx& c) {
    const auto& p = c.parts;
    return p[3] == "experts" && p.size() >= 7 && assign_expert_field(c, p[4], p[5], p[6]);
}

// MoE router bias -- Mixtral style: block_sparse_moe.gate.bias
bool assign_mixtral_router_bias(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p[3] != "block_sparse_moe" || p.size() < 6 || p[4] != "gate" || p[5] != "bias")
        return false;
    c.layer.moe_router_bias = c.t;
    return true;
}

// Attention biases -- Qwen2-style: self_attn.{q,k,v}_proj.bias
constexpr Slot kAttnBias[] = {{"q_proj", &L::q_bias},
                              {"k_proj", &L::k_bias},
                              {"v_proj", &L::v_bias},
                              {"o_proj", &L::o_bias}};

bool assign_attention_bias(const LayerCtx& c) {
    const auto& p = c.parts;
    return p.size() >= 6 && p[3] == "self_attn" && p[5] == "bias" && put_slot(c.layer, kAttnBias, p[4], c.t);
}

// gpt-oss: attention sinks, router (weight+bias), pre-packed MXFP4 experts. Blocks/scales
// land in the *_packed slots verbatim; upload converts to the NVFP4 expert cache (e2m1
// nibbles are bit-identical, ue8m0 scales convert to e4m3 + tensor scale).
constexpr Slot kGptOssRouter[] = {{"weight", &L::moe_gate}, {"bias", &L::router_bias}};
constexpr Slot kGptOssExperts[] = {
    {"gate_up_proj_blocks", &L::expert_gate_up_packed_blocks},
    {"gate_up_proj_scales", &L::expert_gate_up_packed_scales},
    {"gate_up_proj_bias", &L::expert_gate_up_bias_fused},
    {"down_proj_blocks", &L::expert_down_packed_blocks},
    {"down_proj_scales", &L::expert_down_packed_scales},
    {"down_proj_bias", &L::expert_down_bias},
};

bool assign_gpt_oss(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() >= 5 && p[3] == "self_attn" && p[4] == "sinks") {
        c.layer.attn_sinks = c.t;
        return true;
    }
    if (p.size() >= 6 && p[3] == "mlp" && p[4] == "router" && put_slot(c.layer, kGptOssRouter, p[5], c.t))
        return true;
    return p.size() >= 6 && p[3] == "mlp" && p[4] == "experts" &&
           put_slot(c.layer, kGptOssExperts, p[5], c.t);
}

// QK-Norm -- Qwen3-style: self_attn.{q,k}_norm.weight
constexpr Slot kQkNorm[] = {{"q_norm", &L::attn_q_norm}, {"k_norm", &L::attn_k_norm}};

bool assign_qk_norm(const LayerCtx& c) {
    const auto& p = c.parts;
    return p.size() >= 6 && p[3] == "self_attn" && p[5] == "weight" && put_slot(c.layer, kQkNorm, p[4], c.t);
}

// Qwen4Exp gated residual: two hyper-connection blocks per layer (attn_ / mlp_), each with
// hc_norm [hc*d], input_mix_weight_down [lowrank, hc*d], input_mix_weight_up [hc*d, lowrank],
// block_inject_weight [hc, hc*d]. BF16, never quantized (modelopt exclude_modules).
constexpr Slot kHcAttn[] = {{"hc_norm", &L::hc_attn_norm},
                            {"input_mix_weight_down", &L::hc_attn_down},
                            {"input_mix_weight_up", &L::hc_attn_up},
                            {"block_inject_weight", &L::hc_attn_inject}};
constexpr Slot kHcMlp[] = {{"hc_norm", &L::hc_mlp_norm},
                           {"input_mix_weight_down", &L::hc_mlp_down},
                           {"input_mix_weight_up", &L::hc_mlp_up},
                           {"block_inject_weight", &L::hc_mlp_inject}};

bool assign_hyper_connection(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 6 || p[5] != "weight")
        return false;
    if (p[3] == "attn_hyper_connection")
        return put_slot(c.layer, kHcAttn, p[4], c.t);
    return p[3] == "mlp_hyper_connection" && put_slot(c.layer, kHcMlp, p[4], c.t);
}

// Qwen4Exp QSA indexer: self_attn.indexer.{index_qk_proj, q_layernorm, k_layernorm}.weight
constexpr Slot kQsaIndexer[] = {{"index_qk_proj", &L::qsa_index_qk},
                                {"q_layernorm", &L::qsa_index_q_norm},
                                {"k_layernorm", &L::qsa_index_k_norm}};

bool assign_qsa_indexer(const LayerCtx& c) {
    const auto& p = c.parts;
    return p.size() == 7 && p[3] == "self_attn" && p[4] == "indexer" && p[6] == "weight" &&
           put_slot(c.layer, kQsaIndexer, p[5], c.t);
}

// Qwen4Exp PLE (layer 1): projections, norms, conv. Everything under ple.ple_embedding.*
// (I64 hash buffers, F8 table shards, table scale) is NGramTable's, read host-side.
constexpr Slot kPle[] = {{"key_proj", &L::ple_key_proj},     {"value_proj", &L::ple_value_proj},
                         {"conv1d", &L::ple_conv1d},         {"norm_key", &L::ple_norm_key},
                         {"norm_query", &L::ple_norm_query}, {"norm_conv", &L::ple_norm_conv}};

bool assign_ple(const LayerCtx& c) {
    const auto& p = c.parts;
    return p[3] == "ple" && p.size() == 6 && p[5] == "weight" && put_slot(c.layer, kPle, p[4], c.t);
}

// Gated DeltaNet (linear-attention) layers, Qwen3.5/3.6 SafeTensors:
//   linear_attn.in_proj_qkv.weight -> ssm_in (fused Q,K,V)
//   linear_attn.in_proj_a.weight   -> gdn_alpha
//   linear_attn.in_proj_b.weight   -> gdn_beta
//   linear_attn.in_proj_z.weight   -> gdn_gate (output gate / z)
//   linear_attn.out_proj.weight    -> ssm_out
//   linear_attn.conv1d.weight      -> ssm_conv1d_w
//   linear_attn.conv1d.bias        -> ssm_conv1d_b (if present)
//   linear_attn.norm.weight        -> ssm_norm_w
//   linear_attn.A_log              -> ssm_a
//   linear_attn.dt_bias            -> ssm_dt_b
// The Qwen3.6 GGUF layout splits the same weights across mamba.* + temporal_block.*;
// SafeTensors routes to the same TransformerLayer slots so the GGUF forward path applies
// unchanged.
constexpr Slot kLinearAttnParams[] = {{"A_log", &L::ssm_a}, {"dt_bias", &L::ssm_dt_b}};
// The Kimi KDA (kimi_kda_slot) and Qwen3-Next fused names are disjoint from these.
constexpr Slot kLinearAttnWeights[] = {{"in_proj_qkv", &L::ssm_in}, {"in_proj_a", &L::gdn_alpha},
                                       {"in_proj_b", &L::gdn_beta}, {"in_proj_z", &L::gdn_gate},
                                       {"out_proj", &L::ssm_out},   {"conv1d", &L::ssm_conv1d_w},
                                       {"norm", &L::ssm_norm_w}};
// NVFP4-quantized GDN (linear_attn) projection scales route to nvfp4_scratch_ for Phase-0
// promote(). in_proj_a/b (gdn_alpha/beta) are FP16_ONLY, dequanted to FP16 at load; the
// rest (ssm_in/ssm_out/gdn_gate) run native NVFP4 like Nemotron-H Mamba2.
constexpr ScaleSlot kLinearAttnScale[] = {{"in_proj_qkv", "ssm_in"},
                                          {"in_proj_a", "gdn_alpha"},
                                          {"in_proj_b", "gdn_beta"},
                                          {"in_proj_z", "gdn_gate"},
                                          {"out_proj", "ssm_out"}};

LayerMatch assign_linear_attn_weight(const LayerCtx& c, const std::string& proj) {
    if (put_slot(c.layer, kLinearAttnWeights, proj, c.t))
        return LayerMatch::Yes;
    if (Tensor* kimi = kimi_kda_slot(c.layer, proj)) {  // kimi_linear_tensors.cpp
        *kimi = c.t;
        return LayerMatch::Yes;
    }
    if (proj != "in_proj_qkvz" && proj != "in_proj_ba")
        return LayerMatch::No;
    // Qwen3-Next
    if (!assign_gdn_fused_input(proj, c.t, c.model.config_, c.model.host_owned_buffers_, c.layer))
        return LayerMatch::Refuse;
    return LayerMatch::Yes;
}

LayerMatch assign_linear_attn(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p[3] != "linear_attn" || p.size() < 5)
        return LayerMatch::No;
    const std::string& proj = p[4];
    // 5-part forms: linear_attn.A_log / linear_attn.dt_bias
    if (p.size() == 5)
        return put_slot(c.layer, kLinearAttnParams, proj, c.t) ? LayerMatch::Yes : LayerMatch::No;
    // 6-part forms: linear_attn.<proj>.weight | conv1d.bias
    const std::string& kind = p[5];
    if (kind == "weight")
        return assign_linear_attn_weight(c, proj);
    if (kind == "bias" && proj == "conv1d") {
        c.layer.ssm_conv1d_b = c.t;
        return LayerMatch::Yes;
    }
    if (!is_nvfp4_scale_kind(kind))
        return LayerMatch::No;
    const ScaleSlot* hit = find_entry(kLinearAttnScale, proj);
    const char* slot = hit ? hit->second : kimi_kda_scale_slot(proj);
    if (!slot)
        return LayerMatch::No;
    route_nvfp4_scale(c.model, c.key_prefix + slot, kind, c.t);
    return LayerMatch::Yes;
}

// Post-layer norms, Gemma-3 style:
//   post_feedforward_layernorm.weight  -> post_ffn_norm
//   pre_feedforward_layernorm.weight   -> ffn_norm (Gemma variant)
//   post_attention_layernorm.weight     (already handled as ffn_norm above)
constexpr Slot kGemma3PostNorms[] = {{"post_feedforward_layernorm", &L::post_ffn_norm},
                                     {"pre_feedforward_layernorm", &L::ffn_norm}};

bool assign_gemma3_post_norms(const LayerCtx& c) {
    const auto& p = c.parts;
    return p.size() >= 5 && p[4] == "weight" && put_slot(c.layer, kGemma3PostNorms, p[3], c.t);
}

// GPTQ weights: self_attn.{q,k,v,o}_proj.{qweight,qzeros,scales,g_idx},
// mlp.{gate,up,down}_proj.{qweight,qzeros,scales,g_idx}.
constexpr GptqSlot kGptqAttn[] = {{"q_proj", &L::gptq_q},
                                  {"k_proj", &L::gptq_k},
                                  {"v_proj", &L::gptq_v},
                                  {"o_proj", &L::gptq_o}};
constexpr GptqSlot kGptqMlp[] = {{"gate_proj", &L::gptq_gate},
                                 {"up_proj", &L::gptq_up},
                                 {"down_proj", &L::gptq_down}};

bool assign_gptq(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p.size() < 6)
        return false;
    const GptqSlot* hit = nullptr;
    if (p[3] == "self_attn")
        hit = find_entry(kGptqAttn, p[4]);
    else if (p[3] == "mlp")
        hit = find_entry(kGptqMlp, p[4]);
    else
        return false;
    return assign_gptq_field(hit ? &(c.layer.*(hit->second)) : nullptr, p[5], c.t);
}

// GDN (Gated DeltaNet/Qwen3.5): temporal_block.gate_proj.weight -> gdn_gate,
// temporal_block.alpha.weight -> gdn_alpha, temporal_block.beta.weight -> gdn_beta.
constexpr Slot kTemporalBlock[] = {{"gate_proj", &L::gdn_gate},
                                   {"alpha", &L::gdn_alpha},
                                   {"beta", &L::gdn_beta}};

bool assign_temporal_block(const LayerCtx& c) {
    const auto& p = c.parts;
    return p.size() >= 6 && p[3] == "temporal_block" && p[5] == "weight" &&
           put_slot(c.layer, kTemporalBlock, p[4], c.t);
}

// SSM (Mamba2/Nemotron-H) weights:
//   mamba.{in_proj,out_proj,conv1d.weight,conv1d.bias,dt_bias,A_log,D,norm.weight}
//   -> ssm_{in,out,conv1d_w,conv1d_b,dt_b,a,d,norm_w}
constexpr Slot kMambaWeights[] = {{"in_proj", &L::ssm_in},
                                  {"out_proj", &L::ssm_out},
                                  {"conv1d", &L::ssm_conv1d_w},
                                  {"norm", &L::ssm_norm_w}};
constexpr Slot kMambaParams[] = {{"dt_bias", &L::ssm_dt_b}, {"A_log", &L::ssm_a}, {"D", &L::ssm_d}};
// Mamba2 NVFP4 prequant scales: mamba.{in_proj,out_proj}.{weight_scale,weight_scale_2,
// input_scale} route to nvfp4_scratch_ under "L<i>.ssm_in/ssm_out" so promote() in
// executor_pre_dequant.cpp attaches them (SSM weights are excluded from the NVFP4 cache).
constexpr ScaleSlot kMambaScale[] = {{"in_proj", "ssm_in"}, {"out_proj", "ssm_out"}};

// An else-if ladder: a `.weight` name with an unknown proj ends the search (mamba.dt_bias.weight
// stays unmatched).
bool assign_mamba(const LayerCtx& c) {
    const auto& p = c.parts;
    if (p[3] != "mamba")
        return false;
    if (p.size() >= 6 && p[5] == "weight")
        return put_slot(c.layer, kMambaWeights, p[4], c.t);
    if (p.size() >= 6 && p[4] == "conv1d" && p[5] == "bias") {
        c.layer.ssm_conv1d_b = c.t;
        return true;
    }
    if (p.size() >= 5 && put_slot(c.layer, kMambaParams, p[4], c.t))
        return true;
    return p.size() >= 6 && is_nvfp4_scale_kind(p[5]) && route_scale(c, kMambaScale, p[4], p[5]);
}

using Matcher = bool (*)(const LayerCtx&);

// The matcher order is the old if-ladder's; linear_attn (the one that can refuse) sits between.
constexpr Matcher kBeforeLinearAttn[] = {
    assign_attention,         assign_input_norm,   assign_post_attention_norm,
    assign_gemma4_shared_mlp, assign_gemma4_layer, assign_dense_mlp,
    route_attention_scale,    route_mlp_scale,     assign_mixtral_moe,
    assign_deepseek_moe,      assign_llmc_experts, assign_mixtral_router_bias,
    assign_attention_bias,    assign_gpt_oss,      assign_qk_norm,
    assign_hyper_connection,  assign_qsa_indexer,  assign_ple,
};
constexpr Matcher kAfterLinearAttn[] = {
    assign_gemma3_post_norms,
    assign_gptq,
    assign_temporal_block,
    assign_mamba,
};

}  // namespace

LayerMatch match_layer_tensor(const LayerCtx& c) {
    for (const Matcher m : kBeforeLinearAttn)
        if (m(c))
            return LayerMatch::Yes;
    if (const LayerMatch la = assign_linear_attn(c); la != LayerMatch::No)
        return la;
    for (const Matcher m : kAfterLinearAttn)
        if (m(c))
            return LayerMatch::Yes;
    return LayerMatch::No;
}

}  // namespace imp
