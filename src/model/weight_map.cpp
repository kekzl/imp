#include "model/weight_map.h"
#include "model/weight_map_report.h"
#include "model/weight_map_arch.h"
#include "model/weight_map_layer.h"
#include "model/multimodal_wrapper.h"
#include "model/tensor_kind_matcher.h"
#include "model/kv_scale_tensor.h"
#include "core/config/lm_head_mode.h"
#include "core/logging.h"
#include "model/model_limits.h"
#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <algorithm>
#include <cstdlib>

namespace imp {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Split a string by delimiter into tokens.
static std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> tokens;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == delim) {
            if (i > start) {
                tokens.push_back(s.substr(start, i - start));
            }
            start = i + 1;
        }
    }
    return tokens;
}

// Try to parse a non-negative integer from a string. Returns -1 on failure,
// which now includes a value too large for an int (`model_limits.h`).
static int parse_int(const std::string& s) { return parse_index(s); }

// Ensures model.layers_ has at least (idx+1) elements. idx comes from a tensor name, so it
// is bounded before use: resize(idx+1) on an unchecked index is a file-sized allocation.
// Caller has already rejected the name when this returns false.
// Qwen4Exp carries no final norm: its hyper-connection mixer is the last step before lm_head and
// the final rmsnorm is the identity (layernorm.cu). Missing only matters without a mixer (#2347).
static bool final_norm_missing(const Model& model) {
    return !model.output_norm().data && !model.hc_mixer_norm().data;
}

static bool ensure_layer(Model& model, int idx) {
    if (idx >= kMaxModelLayers) {
        IMP_LOG_WARN("WeightMap: layer index %d exceeds the %d-layer limit, tensor dropped", idx,
                     kMaxModelLayers);
        return false;
    }
    if (idx >= static_cast<int>(model.layers_.size())) {
        model.layers_.resize(idx + 1);
    }
    return true;
}

// ---------------------------------------------------------------------------
// WeightMap
// ---------------------------------------------------------------------------

WeightMap::WeightMap(ModelArch arch) : arch_(arch) {
    // name_map_ is used by map_name() for quick lookups of non-layer weights.
    // Layer weights are handled by pattern matching in apply_weights().

    // All supported architectures share the same top-level embedding names
    // (HuggingFace convention).
    name_map_["model.embed_tokens.weight"] = "tok_emb";
    name_map_["model.norm.weight"] = "out_norm";
    name_map_["lm_head.weight"] = "out_proj";
}

namespace {

// ---------------------------------------------------------------------------
// map_name: model.layers.{i}.<rest> -> "layer.{i}.<slot>", one rule per checkpoint form, first match
// wins (the order is the old if-ladder's).
// ---------------------------------------------------------------------------

using NamePair = std::pair<std::string_view, std::string_view>;

enum class NameForm : uint8_t {
    Slot,        // prefix + slot
    Expert,      // prefix + "expert." + parts[5] + "." + slot; parts[5] must parse as an index
    ExpertsRaw,  // prefix + "experts." + parts[5] (gpt-oss packed experts, no table)
    GptqField,   // prefix + parts[4] + "." + parts[5]; parts[5] a table key
};

struct NameCond {
    int idx = -1;  // -1 = no condition
    std::string_view val;
};

struct NameRule {
    size_t min_parts;
    std::array<NameCond, 3> conds;
    int key;  // part looked up in `table`
    NameForm form;
    std::span<const NamePair> table;
};

// Attention weights: self_attn.{q,k,v,o}_proj.weight
// Also MLA (DeepSeek-V2/V3): kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj
constexpr NamePair kNameAttnW[] = {{"q_proj", "wq"},
                                   {"k_proj", "wk"},
                                   {"v_proj", "wv"},
                                   {"o_proj", "wo"},
                                   {"kv_a_proj_with_mqa", "kv_a_proj"},
                                   {"kv_a_layernorm", "kv_a_norm"},
                                   {"kv_b_proj", "kv_b_proj"}};
// Attention norm, FFN norm
constexpr NamePair kNameLayerNorms[] = {{"input_layernorm", "attn_norm"},
                                        {"post_attention_layernorm", "ffn_norm"}};
// Dense MLP: mlp.{gate_proj,up_proj,down_proj}.weight; DeepSeek MoE experts use the same names
constexpr NamePair kNameMlp[] = {{"gate_proj", "w_gate"}, {"up_proj", "w_up"}, {"down_proj", "w_down"}};
constexpr NamePair kNameMoeGate[] = {{"gate", "moe_gate"}};
// Mixtral MoE experts: block_sparse_moe.experts.{e}.w{1,2,3}.weight
constexpr NamePair kNameMixtralExperts[] = {{"w1", "w_gate"}, {"w3", "w_up"}, {"w2", "w_down"}};
// DeepSeek MoE router: mlp.gate.{weight,bias}; gpt-oss router: mlp.router.{weight,bias}
constexpr NamePair kNameRouter[] = {{"weight", "moe_gate"}, {"bias", "moe_router_bias"}};
constexpr NamePair kNameShared[] = {{"gate_proj", "w_gate_shared"},
                                    {"up_proj", "w_up_shared"},
                                    {"down_proj", "w_down_shared"}};
// Attention biases: self_attn.{q,k,v,o}_proj.bias
constexpr NamePair kNameAttnBias[] = {{"q_proj", "q_bias"},
                                      {"k_proj", "k_bias"},
                                      {"v_proj", "v_bias"},
                                      {"o_proj", "o_bias"}};
constexpr NamePair kNameSinks[] = {{"sinks", "attn_sinks"}};
constexpr NamePair kNameQkNorm[] = {{"q_norm", "attn_q_norm"}, {"k_norm", "attn_k_norm"}};
// Post-layer norms (Gemma-3)
constexpr NamePair kNamePostNorms[] = {{"post_feedforward_layernorm", "post_ffn_norm"},
                                       {"pre_feedforward_layernorm", "ffn_norm"}};
constexpr NamePair kNameRouterBias[] = {{"bias", "moe_router_bias"}};
// GPTQ weights: {self_attn,mlp}.<proj>.{qweight,qzeros,scales,g_idx} (value unused)
constexpr NamePair kNameGptqFields[] = {{"qweight", ""}, {"qzeros", ""}, {"scales", ""}, {"g_idx", ""}};
// GDN (Gated DeltaNet / Qwen3.5): temporal_block.{gate_proj,alpha,beta}.weight
constexpr NamePair kNameTemporal[] = {{"gate_proj", "gdn_gate"},
                                      {"alpha", "gdn_alpha"},
                                      {"beta", "gdn_beta"}};
// SSM (Mamba2 / Nemotron-H)
constexpr NamePair kNameMambaW[] = {{"in_proj", "ssm_in"},
                                    {"out_proj", "ssm_out"},
                                    {"conv1d", "ssm_conv1d_w"},
                                    {"norm", "ssm_norm_w"}};
constexpr NamePair kNameMambaConvBias[] = {{"bias", "ssm_conv1d_b"}};
constexpr NamePair kNameMambaParams[] = {{"dt_bias", "ssm_dt_b"}, {"A_log", "ssm_a"}, {"D", "ssm_d"}};

constexpr NameCond kNone{};

constexpr NameRule kNameRules[] = {
    {6, {{{3, "self_attn"}, {5, "weight"}, kNone}}, 4, NameForm::Slot, kNameAttnW},
    {5, {{{4, "weight"}, kNone, kNone}}, 3, NameForm::Slot, kNameLayerNorms},
    {6, {{{3, "mlp"}, {5, "weight"}, kNone}}, 4, NameForm::Slot, kNameMlp},
    // Mixtral MoE: block_sparse_moe.gate.weight
    {6, {{{3, "block_sparse_moe"}, {5, "weight"}, kNone}}, 4, NameForm::Slot, kNameMoeGate},
    {8, {{{3, "block_sparse_moe"}, {4, "experts"}, {7, "weight"}}}, 6, NameForm::Expert, kNameMixtralExperts},
    {6, {{{3, "mlp"}, {4, "gate"}, kNone}}, 5, NameForm::Slot, kNameRouter},
    // DeepSeek MoE experts: mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight
    {8, {{{3, "mlp"}, {4, "experts"}, {7, "weight"}}}, 6, NameForm::Expert, kNameMlp},
    // Shared expert: mlp.shared_expert[s].{gate,up,down}_proj.weight
    // DeepSeek-V2/V3 uses plural "shared_experts"; Qwen3/Nemotron use
    // singular "shared_expert" after Nemotron name-translation. Accept both.
    {7, {{{3, "mlp"}, {4, "shared_expert"}, {6, "weight"}}}, 5, NameForm::Slot, kNameShared},
    {7, {{{3, "mlp"}, {4, "shared_experts"}, {6, "weight"}}}, 5, NameForm::Slot, kNameShared},
    {6, {{{3, "self_attn"}, {5, "bias"}, kNone}}, 4, NameForm::Slot, kNameAttnBias},
    // gpt-oss attention sinks: self_attn.sinks [n_heads]
    {5, {{{3, "self_attn"}, kNone, kNone}}, 4, NameForm::Slot, kNameSinks},
    {6, {{{3, "mlp"}, {4, "router"}, kNone}}, 5, NameForm::Slot, kNameRouter},
    // gpt-oss pre-packed MXFP4 experts:
    //   mlp.experts.{gate_up,down}_proj_{blocks,scales,bias}
    {6, {{{3, "mlp"}, {4, "experts"}, kNone}}, -1, NameForm::ExpertsRaw, {}},
    // QK-Norm: self_attn.{q,k}_norm.weight
    {6, {{{3, "self_attn"}, {5, "weight"}, kNone}}, 4, NameForm::Slot, kNameQkNorm},
    {5, {{{4, "weight"}, kNone, kNone}}, 3, NameForm::Slot, kNamePostNorms},
    // Mixtral MoE router bias: block_sparse_moe.gate.bias
    {6, {{{3, "block_sparse_moe"}, {4, "gate"}, kNone}}, 5, NameForm::Slot, kNameRouterBias},
    {6, {{{3, "self_attn"}, kNone, kNone}}, 5, NameForm::GptqField, kNameGptqFields},
    {6, {{{3, "mlp"}, kNone, kNone}}, 5, NameForm::GptqField, kNameGptqFields},
    {6, {{{3, "temporal_block"}, {5, "weight"}, kNone}}, 4, NameForm::Slot, kNameTemporal},
    {6, {{{3, "mamba"}, {5, "weight"}, kNone}}, 4, NameForm::Slot, kNameMambaW},
    {6, {{{3, "mamba"}, {4, "conv1d"}, kNone}}, 5, NameForm::Slot, kNameMambaConvBias},
    {5, {{{3, "mamba"}, kNone, kNone}}, 4, NameForm::Slot, kNameMambaParams},
};

std::optional<std::string> apply_name_rule(const NameRule& r, const std::vector<std::string>& parts,
                                           const std::string& prefix) {
    if (parts.size() < r.min_parts)
        return std::nullopt;
    for (const NameCond& c : r.conds)
        if (c.idx >= 0 && parts[static_cast<size_t>(c.idx)] != c.val)
            return std::nullopt;
    if (r.form == NameForm::ExpertsRaw)
        return prefix + "experts." + parts[5];
    const NamePair* hit = find_entry(r.table, parts[static_cast<size_t>(r.key)]);
    if (!hit)
        return std::nullopt;
    if (r.form == NameForm::GptqField)
        return prefix + parts[4] + "." + parts[5];
    if (r.form == NameForm::Expert)
        return parse_int(parts[5]) < 0
                   ? std::nullopt
                   : std::optional(prefix + "expert." + parts[5] + "." + std::string(hit->second));
    return prefix + std::string(hit->second);
}

}  // namespace

std::string WeightMap::map_name(const std::string& name) const {
    // Check static map first.
    auto it = name_map_.find(name);
    if (it != name_map_.end()) {
        return it->second;
    }

    // Pattern-match layer weights to produce a human-readable internal name.
    auto parts = split(name, '.');
    // Expected: model . layers . {i} . <rest>
    if (parts.size() < 4 || parts[0] != "model" || parts[1] != "layers" || parse_int(parts[2]) < 0)
        return name;
    const std::string prefix = "layer." + parts[2] + ".";
    for (const NameRule& rule : kNameRules)
        if (auto mapped = apply_name_rule(rule, parts, prefix))
            return *mapped;
    return name;
}

namespace {

// Per-name verdict of the pre-matching rewrite: kept, or dropped as one of the skip classes.
enum class NameFate : uint8_t { Keep, Vision, Audio, Mtp };

struct ApplyFlags {
    ModelArch arch;
    bool gemma4_layout;
    bool gemma4_moe_layout;
    bool needs_multimodal_strip;
    bool is_nemotron_h;
    int declared_layers;
};

struct ApplyTally {
    int assigned = 0;
    int skipped = 0;
    int mtp_sidecar = 0;  // read by the MTP loader, not a miss here
    // `skipped` stays the total, but a total is not a finding: dropping a whole modality and
    // dropping an unreadable layer name are different events, folded into one number they
    // aren't greppable (Gemma-4-12B lost 1 audio + 10 vision tensors as "skipped 11"). Counted
    // per class here, named in the summary.
    WeightMap::SkipStats stats{};
    std::vector<bool> layer_filled;  // by layer index: at least one tensor assigned

    void layer_assigned(int layer) {
        ++assigned;
        if (static_cast<size_t>(layer) >= layer_filled.size())
            layer_filled.resize(static_cast<size_t>(layer) + 1);
        layer_filled[static_cast<size_t>(layer)] = true;
    }
    void skip(NameFate fate) {
        ++skipped;
        if (fate == NameFate::Vision)
            ++stats.vision;
        else if (fate == NameFate::Audio)
            ++stats.audio;
        else
            ++stats.mtp;
    }
    void unrecognised() {
        ++skipped;
        ++stats.unrecognised;
    }
};

// Nemotron-H mixer sub-kind -> the model.layers.N.<...> namespace the matchers know.
struct MixerRoute {
    std::string_view sub;
    std::string_view head;  // follows "model.layers.N"
    bool append_sub;        // head + sub + suffix, else head + suffix
};
constexpr MixerRoute kMixerRoutes[] = {
    // Attention layer (the 6 starred layers in hybrid_pattern)
    {"q_proj", ".self_attn.", true},
    {"k_proj", ".self_attn.", true},
    {"v_proj", ".self_attn.", true},
    {"o_proj", ".self_attn.", true},
    // Mamba2 layer (in_proj/out_proj/conv1d/norm/A_log/D/dt_bias)
    {"in_proj", ".mamba.", true},
    {"out_proj", ".mamba.", true},
    {"conv1d", ".mamba.", true},
    {"norm", ".mamba.", true},
    {"A_log", ".mamba.", true},
    {"D", ".mamba.", true},
    {"dt_bias", ".mamba.", true},
    // MoE router: mixer.gate.{weight,e_score_correction_bias}. gate.weight -> mlp.gate.weight
    // (matches the existing parser); e_score_correction_bias -> mlp.gate.bias, routing to
    // moe_router_bias (DeepSeek-V2-style score correction; special-cased below).
    {"gate", ".mlp.gate", false},
    // MoE experts: mixer.experts.E.<rest> → mlp.experts.E.<rest>
    {"experts", ".mlp.experts", false},
    // Shared expert: mixer.shared_experts.<rest> → mlp.shared_expert.<rest>
    // (Nemotron uses plural; imp's matcher expects singular.)
    {"shared_experts", ".mlp.shared_expert", false},
};

// backbone.layers.N.mixer.<sub>.<...> → translated by sub-kind. Unknown subkey: name unchanged;
// it will warn as unrecognised.
void nemotron_h_mixer_name(const std::vector<std::string>& bp, std::string& name) {
    const std::string& layer_idx = bp[2];
    const std::string& sub = bp[4];
    std::string suffix;
    for (size_t i = 5; i < bp.size(); ++i) {
        suffix += '.';
        suffix += bp[i];
    }
    const MixerRoute* route = find_entry(std::span<const MixerRoute>(kMixerRoutes), sub,
                                         [](const MixerRoute& r) { return r.sub; });
    if (!route)
        return;
    if (sub == "gate" && suffix == ".e_score_correction_bias") {
        name = "model.layers." + layer_idx + ".mlp.gate.bias";
        return;
    }
    name = "model.layers.";
    name += layer_idx;
    name += route->head;
    if (route->append_sub)
        name += sub;
    name += suffix;
}

// Nemotron-H uses backbone.embeddings/norm_f top-level and backbone.layers.N.mixer.<sub>
// for ALL per-layer weights (Mamba2, Attention, MoE share the mixer namespace). Translated
// to model.layers.N.<self_attn|mamba|mlp>.<...> so the existing matchers pick them up;
// otherwise every tensor falls through to "unrecognised", stays null, and the first forward
// hits an IMA reading uninitialised memory.
void nemotron_h_canonical_name(std::string& name) {
    if (name == "backbone.embeddings.weight") {
        name = "model.embed_tokens.weight";
        return;
    }
    if (name == "backbone.norm_f.weight") {
        name = "model.norm.weight";
        return;
    }
    if (!name.starts_with("backbone.layers."))
        return;
    const std::vector<std::string> bp = split(name, '.');
    // bp = [backbone, layers, N, ...]
    if (bp.size() < 4)
        return;
    // backbone.layers.N.norm.weight → input layernorm
    if (bp.size() == 5 && bp[3] == "norm" && bp[4] == "weight")
        name = "model.layers." + bp[2] + ".input_layernorm.weight";
    else if (bp.size() >= 5 && bp[3] == "mixer")
        nemotron_h_mixer_name(bp, name);
}

// Rewrites `name` into the model.layers.* namespace the matchers read; anything other than Keep
// is dropped by the caller as that skip class.
NameFate canonical_name(const ApplyFlags& f, std::string& name) {
    if (f.needs_multimodal_strip) {
        if (is_wrapper_vision_name(name))
            return NameFate::Vision;  // not an LM weight; routed by the vision mapper when there is a tower
        // Gemma-4 audio tower + embedder: read by load_gemma4_audio_from_checkpoint when the
        // checkpoint carries the tower, otherwise a lost modality, counted apart.
        if (is_wrapper_audio_name(name))
            return NameFate::Audio;
        if (is_wrapper_mtp_name(name))
            return NameFate::Mtp;
        name = strip_wrapper_lm_prefix(name);
    }
    base_model_canonical_name(name);
    if (!arch_canonical_name(f.arch, f.declared_layers, name))
        return NameFate::Mtp;
    if (f.is_nemotron_h)
        nemotron_h_canonical_name(name);
    return NameFate::Keep;
}

// Top-level (non-layer) weights: name -> Model slot, debug-log label.
struct TopSlot {
    std::string_view name;
    Tensor Model::* slot;
    const char* label;
};
constexpr TopSlot kTopSlots[] = {
    {"model.embed_tokens.weight", &Model::tok_emb_, "tok_emb"},
    {"model.norm.weight", &Model::out_norm_, "out_norm"},
    {"lm_head.weight", &Model::out_proj_, "out_proj"},
    {kLmHeadRowScaleTensor, &Model::out_proj_row_scales_, "out_proj row scales"},
    // Qwen4Exp: the final hyper-connection mixer (use_combine=False: no inject weight).
    {"model.hyper_connection_mixer.hc_norm.weight", &Model::hc_mixer_norm_, "hc_mixer"},
    {"model.hyper_connection_mixer.input_mix_weight_down.weight", &Model::hc_mixer_down_, "hc_mixer"},
    {"model.hyper_connection_mixer.input_mix_weight_up.weight", &Model::hc_mixer_up_, "hc_mixer"},
};

// Assigned / Unused (Gemma-4 KV-shared k/v) / Other (not a top-level name). No name in kTopSlots
// starts with model.layers. or is a Gemma-4 PLE model name, so the lookup order is free.
Gemma4ETensor assign_top_level(bool gemma4_layout, Model& model, const std::string& name, const Tensor& t) {
    if (const TopSlot* top = find_entry(std::span<const TopSlot>(kTopSlots), name,
                                        [](const TopSlot& s) { return s.name; })) {
        model.*(top->slot) = t;
        IMP_LOG_DEBUG("  assigned: %s -> %s", name.c_str(), top->label);
        return Gemma4ETensor::Assigned;
    }
    // Gemma-4 E-variant PLE tensors, and the unused k/v of KV-shared layers.
    const Gemma4ETensor g4 = assign_gemma4_e_tensor(gemma4_layout, model, name, t);
    if (g4 != Gemma4ETensor::Other)
        return g4;
    // NVFP4 prequant LM head scales (Model Optimizer/llm-compressor): routed into the load-time
    // scratch map under key "out_proj"; Phase 0 promote() in executor_pre_dequant.cpp copies the
    // device pointer onto model.out_proj_'s sidecars and clears the entry.
    if (name == "lm_head.weight_scale" || name == "lm_head.weight_scale_2" || name == "lm_head.input_scale") {
        const std::string kind = name.substr(8);  // strip "lm_head."
        route_nvfp4_scale(model, "out_proj", kind, t);
        IMP_LOG_DEBUG("  assigned: %s -> nvfp4_scratch_[out_proj].%s", name.c_str(), kind.c_str());
        return Gemma4ETensor::Assigned;
    }
    return Gemma4ETensor::Other;
}

// The layer-level part of one tensor: index, slot, verdict. false = refuse the checkpoint.
bool assign_layer_weight(const ApplyFlags& f, Model& model, const std::string& name,
                         const std::vector<std::string>& parts, const Tensor& t, ApplyTally& tally) {
    int layer_idx = parse_int(parts[2]);
    if (layer_idx < 0) {
        IMP_LOG_WARN("WeightMap: bad layer index in: %s", name.c_str());
        tally.unrecognised();
        return true;
    }
    if (!ensure_layer(model, layer_idx)) {
        tally.unrecognised();
        return true;
    }
    TransformerLayer& layer = model.layers_[layer_idx];
    // NVFP4 scale tensors (ModelOpt pre-quantized) route to nvfp4_scratch_ under "L<i>.<slot>".
    const std::string layer_key_prefix = "L" + std::to_string(layer_idx) + ".";
    const LayerCtx ctx{
        model, layer, parts, t, layer_key_prefix, f.arch, f.gemma4_layout, f.gemma4_moe_layout};
    const LayerMatch m = match_layer_tensor(ctx);
    if (m == LayerMatch::Refuse)
        return false;

    // FP8 KV dequant scales (kv_cache.fp8_scale=checkpoint); a scalar never becomes a Tensor slot.
    const bool matched = kv_scale_matched(m == LayerMatch::Yes, parts, t, name, layer.kv_ckpt_k_scale,
                                          layer.kv_ckpt_v_scale);
    if (matched) {
        IMP_LOG_DEBUG("  assigned: %s -> layer %d", name.c_str(), layer_idx);
        tally.layer_assigned(layer_idx);
    } else {
        weight_map_report::name("unrecognised layer weight", name, tally.stats.unrecognised);
        tally.unrecognised();
    }
    return true;
}

// One checkpoint tensor through rewrite, top-level and layer matching. false = refuse the checkpoint.
bool apply_one(const ApplyFlags& f, Model& model, const std::string& orig_name, const Tensor& tensor,
               ApplyTally& tally) {
    std::string name = orig_name;
    if (const NameFate fate = canonical_name(f, name); fate != NameFate::Keep) {
        tally.skip(fate);
        return true;
    }
    auto parts = split(name, '.');

    // Stamped copy of the tensor with its semantic kind filled in.
    // All field assignments below use `t` so that kind is preserved.
    Tensor t = tensor;
    t.kind = match_tensor_kind(name);

    const Gemma4ETensor top = assign_top_level(f.gemma4_layout, model, name, t);
    if (top == Gemma4ETensor::Assigned) {
        ++tally.assigned;
        return true;
    }
    if (top == Gemma4ETensor::Unused) {
        ++tally.skipped;
        ++tally.stats.kv_shared;
        return true;
    }

    // The MTP head is a sidecar with its own loader/naming (mtp.layers.N.*), not a weight of
    // the main model, so it is not a finding here: reporting it as unrecognised produced 270
    // WARN lines on Nemotron-3.5-Lightning for a head that loaded correctly, which is worse
    // than silence for the "unrecognised weight name" grep signal.
    if (!parts.empty() && parts[0] == "mtp") {
        IMP_LOG_DEBUG("  MTP head tensor, read by the MTP loader: %s", name.c_str());
        ++tally.mtp_sidecar;
        return true;
    }
    if (parts.size() < 4 || parts[0] != "model" || parts[1] != "layers") {
        weight_map_report::name("unrecognised weight name", name, tally.stats.unrecognised);
        tally.unrecognised();
        return true;
    }
    return assign_layer_weight(f, model, name, parts, t, tally);
}

// A MoE model whose experts were all skipped loads, runs, and answers with garbage
// (routing picks null-tensor experts; gpt-oss-20b BF16 logged "unrecognised layer weight"
// on every layer and generated ":!!!!!!!!!!"). Deliberately narrow: fires only when the
// config declares experts and NOT ONE layer carries any expert representation (per-expert
// 2-D, Gemma-4 packed pair, or gpt-oss packed blocks); a partially mapped MoE stays a warning.
bool any_expert_tensor(const Model& model) {
    // Per-expert vectors are resized by ensure_expert as soon as any expert-shaped name is
    // seen, so non-empty says nothing; only non-null `data` means a weight arrived. Checking
    // only expert_w_gate fired on every up/down-only MoE (the whole Nemotron-H family has no
    // gate projection); a guard that cries wolf on a working model and whose verdict nobody
    // reads is worse than none, so ask about the projections that actually must be there.
    auto any_data = [](const std::vector<Tensor>& v) {
        for (const auto& w : v)
            if (w.data)
                return true;
        return false;
    };
    for (const auto& layer : model.layers_) {
        if (any_data(layer.expert_w_gate) || any_data(layer.expert_w_up) || any_data(layer.expert_w_down) ||
            layer.expert_gate_packed.data || layer.expert_gate_up_packed_blocks.data ||
            layer.expert_down_packed.data || layer.expert_down_packed_blocks.data) {
            return true;
        }
    }
    return false;
}

void log_apply_summary(ModelArch arch, const Model& model, const ApplyTally& tally) {
    const int skipped = tally.skipped;
    const WeightMap::SkipStats& stats = tally.stats;
    if (tally.mtp_sidecar > 0)
        IMP_LOG_INFO(
            "WeightMap (%s): assigned %d tensors, skipped %d, %d MTP sidecar (own loader), "
            "layers=%d, experts=%d",
            model_arch_name(arch), tally.assigned, skipped, tally.mtp_sidecar, model.config_.n_layers,
            model.config_.n_experts);
    else
        IMP_LOG_INFO(
            "WeightMap (%s): assigned %d tensors, skipped %d, "
            "layers=%d, experts=%d",
            model_arch_name(arch), tally.assigned, skipped, model.config_.n_layers, model.config_.n_experts);

    // The breakdown of that "skipped" number, so the modality drops are
    // greppable instead of arithmetic. Printed only when something was
    // dropped, so a text-only load stays as quiet as it was.
    if (skipped > 0)
        IMP_LOG_INFO("  skipped: %d vision, %d audio, %d KV-shared k/v, %d MTP head, %d unrecognised",
                     stats.vision, stats.audio, stats.kv_shared, stats.mtp, stats.unrecognised);
    weight_map_report::total(stats.unrecognised);

    // Audio tensors without a loaded tower (Gemma-4-12B ships the embedder alone) are a whole
    // lost modality, said out loud once.
    if (stats.audio > 0 && !model.audio_tower)
        IMP_LOG_WARN(
            "WeightMap: %d audio tensor(s) dropped (model.embed_audio.* / model.audio_tower.*) with no "
            "usable audio tower; this checkpoint runs without audio input.",
            stats.audio);
}

// Validate that essential weights were populated.
void warn_missing_essentials(const Model& model) {
    if (!model.tok_emb_.data) {
        IMP_LOG_WARN("WeightMap: token embedding (tok_emb) was not found");
    }
    if (final_norm_missing(model)) {
        IMP_LOG_WARN("WeightMap: output norm (out_norm) was not found");
    }
    if (!model.out_proj_.data) {
        // Some models tie lm_head to embed_tokens.
        IMP_LOG_WARN(
            "WeightMap: output projection (out_proj) was not found "
            "(may be tied to embed_tokens)");
    }
}

}  // namespace

bool WeightMap::apply_weights(Model& model, const std::unordered_map<std::string, Tensor>& tensors) {
    if (tensors.empty()) {
        IMP_LOG_ERROR("WeightMap: no tensors to apply");
        return false;
    }

    const bool gemma4_layout = (arch_ == ModelArch::GEMMA4);
    const bool is_qwen36_moe = (arch_ == ModelArch::QWEN36_MOE);
    // Multimodal "ForConditionalGeneration" wrappers (Gemma-4-VL, Qwen3.5-VL, Qwen3.6-VL) share
    // model.language_model.* / model.vision_tower.* (resp. model.visual.*) plus an mtp.* head.
    // Text-only variants ship bare model.* keys, so the strip is prefix-guarded and a no-op there.
    const bool needs_multimodal_strip = gemma4_layout || is_qwen36_moe || (arch_ == ModelArch::QWEN35) ||
                                        (arch_ == ModelArch::QWEN4_EXP) || model.config_.multimodal_wrapper;
    // declared_layers: before MTP layers could extend it
    const ApplyFlags flags{arch_,
                           gemma4_layout,
                           gemma4_layout && (model.config_.n_experts > 0),
                           needs_multimodal_strip,
                           arch_ == ModelArch::NEMOTRON_H_MOE,
                           model.config_.n_layers};

    ApplyTally tally;
    for (auto& [orig_name, tensor] : tensors)
        if (!apply_one(flags, model, orig_name, tensor, tally))
            return false;

    // Update n_layers in the config to reflect what we actually loaded.
    model.config_.n_layers = static_cast<int>(model.layers_.size());

    // Update n_experts from the first layer that has experts.
    for (auto& layer : model.layers_) {
        int ne = static_cast<int>(layer.expert_w_gate.size());
        if (ne > 0) {
            model.config_.n_experts = std::max(model.config_.n_experts, ne);
        }
    }

    tally.stats.total = tally.skipped;
    skip_stats_ = tally.stats;
    tally.layer_filled.resize(model.layers_.size());
    const auto gap = std::ranges::find(tally.layer_filled, false);
    first_empty_layer_ = gap == tally.layer_filled.end() ? -1
                                                         : static_cast<int>(gap - tally.layer_filled.begin());
    log_apply_summary(arch_, model, tally);

    // Vision tower, when the config loader recognised one: same shard map as the LM, own mapper.
    if (model.vision_tower)
        load_vision_tower_weights(tensors, model);

    if (model.config_.n_experts > 0 && !any_expert_tensor(model)) {
        IMP_LOG_ERROR(
            "WeightMap: the config declares %d experts per layer but not one expert tensor was "
            "recognised (%d tensors skipped). This checkpoint stores its experts in a layout imp "
            "does not read — loading it would route through null experts and generate garbage.",
            model.config_.n_experts, tally.skipped);
        return false;
    }

    if (tally.assigned == 0) {
        weight_map_report::nothing_assigned(arch_, tally.skipped);
        return false;
    }

    warn_missing_essentials(model);
    return true;
}

bool WeightMap::has_empty_layer(int n_layers) const {
    if (first_empty_layer_ >= 0)
        IMP_LOG_ERROR(
            "SafeTensors: layer %d of %d has no weights: incomplete checkpoint or a stray layer name",
            first_empty_layer_, n_layers);
    return first_empty_layer_ >= 0;
}

}  // namespace imp
