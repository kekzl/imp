#include "tensor_policy.h"

#include "model/json_util.h"
#include "model/nvfp4_module_policy.h"
#include "model/safetensors_loader.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace imp::quantize {
namespace {

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.ends_with(suf);
}

bool contains(const std::string& s, const char* what) { return s.contains(what); }

bool is_float_dtype(const std::string& dtype) { return dtype == "BF16" || dtype == "F16"; }

}  // namespace

// A weight qualifies when it's a 2-D linear matrix the runtime reads through the NVFP4 GEMM
// path. Norms/biases (1-D) and embeddings (full precision, no decode-hot-path bandwidth win)
// are copied through untouched; K must be a multiple of 16 (the micro-block size).
bool should_quantize(const RawTensor& t, bool quantize_lm_head, std::string& why_not) {
    if (!is_float_dtype(t.dtype)) {
        why_not = "dtype " + t.dtype + " (already quantized or unsupported)";
        return false;
    }
    // Rank checked BEFORE the name, so a 3-D stack is diagnosed as a stack regardless of name:
    // the reverse order made this branch unreachable, since no real stacked checkpoint names the
    // tensor `.weight` (see find_stacked_expert_tensors).
    if (t.shape.size() == 3) {
        why_not =
            "3-D stacked tensor: an expert stack is split per expert first (expert_destack.h), "
            "anything else stays as it is";
        return false;
    }
    if (!ends_with(t.name, ".weight")) {
        why_not = "not a .weight tensor";
        return false;
    }
    if (t.shape.size() != 2) {
        why_not = std::to_string(t.shape.size()) + "-D";
        return false;
    }
    // Role exclusions live in src/model/nvfp4_module_policy.h, which the LOADER also calls to
    // decide whether an unpacked module should have been packed. One list, so the writer's silence
    // and the reader's refusal cannot disagree about which roles are exempt.
    if (imp::nvfp4_policy::role_excluded(t.name, t.shape[1], quantize_lm_head, why_not))
        return false;
    return true;
}

std::string gdn_projection_role(const std::string& name) {
    static const std::string kMixer = ".linear_attn.";
    static const std::string kWeight = ".weight";
    // Mamba-2 mixer (Nemotron-H, #2475): in_proj, out_proj; its attention and MoE layers share the
    // `.mixer.` prefix but not these leaves.
    // LFM2 short conv: conv.in_proj ([B | C | x]), conv.out_proj.
    if (ends_with(name, ".mixer.in_proj.weight") || ends_with(name, ".conv.in_proj.weight"))
        return "in";
    if (ends_with(name, ".mixer.out_proj.weight") || ends_with(name, ".conv.out_proj.weight"))
        return "out";
    const size_t p = name.find(kMixer);
    if (p == std::string::npos || !ends_with(name, kWeight))
        return "";
    const size_t start = p + kMixer.size();
    if (name.size() < start + kWeight.size())
        return "";
    const std::string leaf = name.substr(start, name.size() - kWeight.size() - start);
    // in_proj_qkv / in_proj_z / in_proj_a / in_proj_b (Qwen3.5+), in_proj_qkvz / in_proj_ba
    // (Qwen3-Next), out_proj. norm / conv1d / A_log / dt_bias are not projections.
    if (leaf == "out_proj")
        return "out";
    if (leaf == "in_proj_z")
        return "gate";
    if (leaf.starts_with("in_proj"))
        return "in";
    return "";
}

bool is_gdn_projection(const std::string& name) { return !gdn_projection_role(name).empty(); }

bool valid_keep_gdn_proj_selection(const std::string& sel) {
    if (sel.empty() || sel == "all" || sel == "true")
        return true;
    size_t pos = 0;
    while (pos <= sel.size()) {
        const size_t comma = sel.find(',', pos);
        const std::string item = sel.substr(pos,
                                            comma == std::string::npos ? std::string::npos : comma - pos);
        if (item != "in" && item != "gate" && item != "out")
            return false;
        if (comma == std::string::npos)
            break;
        pos = comma + 1;
    }
    return true;
}

bool keep_gdn_projection(const std::string& name, const std::string& sel) {
    if (sel.empty())
        return false;
    const std::string role = gdn_projection_role(name);
    if (role.empty())
        return false;
    if (sel == "all" || sel == "true")
        return true;
    return ("," + sel + ",").contains("," + role + ",");
}

Fp8SourceAction fp8_source_action(const RawTensor& weight, bool gated, bool quantize_lm_head,
                                  std::string& why_not) {
    if (gated) {
        why_not = "fused Q+gate projection (--keep-attn-gate)";
        return Fp8SourceAction::WidenToFullPrecision;
    }
    // Ask about the widened form. The dtype gate in should_quantize would
    // otherwise refuse every FP8 tensor as "already quantized" before it ever
    // looked at the role, and the roles are the whole point of this call.
    RawTensor widened = weight;
    widened.dtype = "BF16";
    return should_quantize(widened, quantize_lm_head, why_not) ? Fp8SourceAction::Quantize
                                                               : Fp8SourceAction::WidenToFullPrecision;
}

bool writer_quantizes(const RawTensor& t, const QuantizeContext& c) {
    if (c.stacked)
        return true;
    if (keep_gdn_projection(t.name, c.keep_gdn_sel))
        return false;
    std::string why;
    if (c.fp8_paired)
        return fp8_source_action(t, c.gated, c.quantize_lm_head, why) == Fp8SourceAction::Quantize;
    return !c.gated && should_quantize(t, c.quantize_lm_head, why);
}

size_t nvfp4_output_bytes(int64_t N, int64_t K) {
    if (N <= 0 || K <= 0)
        return 0;
    const size_t n = static_cast<size_t>(N), k = static_cast<size_t>(K);
    return (n * k / 2)       // packed FP4 nibbles, two per byte
           + (n * k / 16)    // one FP8 E4M3 micro-scale per 16 values
           + sizeof(float);  // the per-tensor F32 scale
}

std::vector<const RawTensor*> find_fused_gate_q_projections(const std::vector<RawTensor>& tensors) {
    return find_fused_gate_q_projections(std::vector<const std::vector<RawTensor>*>{&tensors});
}

std::vector<const RawTensor*> find_fused_gate_q_projections(
    const std::vector<const std::vector<RawTensor>*>& shards) {
    static const std::string kQ = ".q_proj.weight";
    static const std::string kO = ".o_proj.weight";
    // Compared per LAYER, keyed on the shared prefix. Pairing a q_proj against
    // some other layer's o_proj would report the wrong set the moment a hybrid
    // gives its layers different head counts.
    std::map<std::string, int64_t> o_proj_cols;
    for (const auto* tensors : shards)
        for (const auto& t : *tensors) {
            if (t.shape.size() == 2 && ends_with(t.name, kO))
                o_proj_cols[t.name.substr(0, t.name.size() - kO.size())] = t.shape[1];
        }
    std::vector<const RawTensor*> out;
    for (const auto* tensors : shards)
        for (const auto& t : *tensors) {
            if (t.shape.size() != 2 || !ends_with(t.name, kQ))
                continue;
            const auto it = o_proj_cols.find(t.name.substr(0, t.name.size() - kQ.size()));
            // No o_proj for this layer means no reference; a bare "shape[0] is even"
            // test would flag every ordinary projection, so say nothing instead.
            if (it != o_proj_cols.end() && t.shape[0] == 2 * it->second)
                out.push_back(&t);
        }
    return out;
}

std::vector<const RawTensor*> find_stacked_expert_tensors(const std::vector<RawTensor>& tensors) {
    std::vector<const RawTensor*> out;
    for (const auto& t : tensors) {
        // Rank 3 alone is not enough: conv1d kernels, patch embeddings and
        // position tables are 3-D too, and none of them is a reason to refuse a
        // checkpoint. "expert" in the name is what makes it the MoE bulk.
        if (t.shape.size() == 3 && is_float_dtype(t.dtype) && contains(t.name, "expert"))
            out.push_back(&t);
    }
    return out;
}

std::expected<std::vector<std::filesystem::path>, std::string> source_shard_files(
    const std::filesystem::path& in_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> shards;
    const fs::path index = in_dir / "model.safetensors.index.json";
    std::error_code ec;
    if (fs::exists(index, ec)) {
        std::ifstream f(index, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        JsonParser parser(text);
        const JValue root = parser.parse();
        const JValue* wm = (f && parser.ok() && root.type == JType::OBJECT) ? jobj_find(root, "weight_map")
                                                                            : nullptr;
        if (!wm || wm->type != JType::OBJECT)
            return std::unexpected("cannot read the weight_map of " + index.string());
        std::set<std::string> names;
        for (const auto& kv : wm->obj)
            if (kv.value.type == JType::STRING)
                names.insert(kv.value.str_val);
        for (const auto& n : names) {
            if (!safetensors_shard_name_is_safe(n))
                return std::unexpected("shard name escapes the model directory: '" + n + "' in " +
                                       index.string());
            if (!fs::is_regular_file(in_dir / n, ec))
                return std::unexpected(index.string() + " names a missing shard: " + n);
            shards.push_back(in_dir / n);
        }
    } else {
        for (const auto& e : fs::directory_iterator(in_dir, ec))
            if (e.path().extension() == ".safetensors")
                shards.push_back(e.path());
    }
    if (shards.empty())
        return std::unexpected("no .safetensors files in " + in_dir.string());
    std::ranges::sort(shards);
    return shards;
}

}  // namespace imp::quantize
