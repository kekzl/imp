#include "fp8_keep.h"

#include "checkpoint_out.h"
#include "tensor_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace imp::quantize {

namespace {

const char* group_of_module(const std::string& parent, const std::string& module) {
    if (parent == "self_attn") {
        if (module == "q_proj" || module == "k_proj" || module == "v_proj")
            return "qkv";
        if (module == "o_proj")
            return "o";
    } else if (parent == "mlp") {
        if (module == "gate_proj" || module == "up_proj")
            return "gate_up";
        if (module == "down_proj")
            return "down";
    } else if (parent == "linear_attn") {
        // Siblings of one fused group share an NVFP4 tensor scale (checkpoint_out.cpp kFusedSets).
        if (module == "in_proj_qkv" || module == "in_proj_z" || module == "in_proj_qkvz")
            return "gdn_in";
        if (module == "in_proj_a" || module == "in_proj_b" || module == "in_proj_ba")
            return "gdn_ba";
        if (module == "out_proj")
            return "gdn_out";
    } else if (parent == "mixer") {  // Mamba-2 (Nemotron-H): one in_proj, one out_proj
        if (module == "in_proj")
            return "gdn_in";
        if (module == "out_proj")
            return "gdn_out";
    }
    return nullptr;
}

constexpr const char* kGroups[] = {"qkv", "o", "gate_up", "down", "gdn_in", "gdn_ba", "gdn_out", "experts"};

bool valid_group(const std::string& g) {
    return std::ranges::any_of(kGroups, [&](const char* k) { return g == k; });
}

bool is_index(const std::string& s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

// <prefix>.layers.<L>.<rest...>.weight split at '.', layer first; empty when the name is no such weight.
std::vector<std::string> layer_parts(const std::string& weight_name) {
    static const std::string kLayers = ".layers.", kW = ".weight";
    const size_t p = weight_name.find(kLayers);
    // mtp.layers.<L> numbers the MTP head's own layers: never a body unit.
    if (p == std::string::npos || !weight_name.ends_with(kW) || weight_name.starts_with("mtp."))
        return {};
    const std::string rest = weight_name.substr(p + kLayers.size(),
                                                weight_name.size() - p - kLayers.size() - kW.size());
    std::vector<std::string> parts;
    std::stringstream ss(rest);
    for (std::string s; std::getline(ss, s, '.');)
        parts.push_back(s);
    if (parts.empty() || !is_index(parts[0]))
        return {};
    return parts;
}

// Routed expert projection: [L, experts, e, proj] (Gemma-4 destacked) or [L, mlp|mixer, experts, e,
// proj].
bool is_expert(const std::vector<std::string>& parts) {
    const size_t n = parts.size();
    if (n < 4 || parts[n - 3] != "experts" || !is_index(parts[n - 2]))
        return false;
    const std::string& proj = parts[n - 1];
    if (proj != "gate_proj" && proj != "up_proj" && proj != "down_proj")
        return false;
    return n == 4 || (n == 5 && (parts[1] == "mlp" || parts[1] == "mixer"));
}

}  // namespace

std::string fp8_unit_of(const std::string& weight_name) {
    const std::vector<std::string> parts = layer_parts(weight_name);
    if (parts.empty())
        return "";
    if (is_expert(parts))
        return parts[0] + ".experts";
    // Dense and GDN: <L>.<parent>.<module>, nothing between parent and module.
    if (parts.size() != 3)
        return "";
    const char* g = group_of_module(parts[1], parts[2]);
    return g ? parts[0] + "." + g : "";
}

std::string fp8_unit_class(const std::string& unit) {
    const size_t dot = unit.find('.');
    if (dot == std::string::npos)
        return "";
    const std::string g = unit.substr(dot + 1);
    if (!valid_group(g))
        return "";
    if (g == "experts")
        return "experts";
    return g.starts_with("gdn_") ? "gdn" : "dense";
}

bool parse_fp8_unit_classes(const std::string& spec, std::set<std::string>& out, std::string& err) {
    for (size_t b = 0; b <= spec.size();) {
        const size_t c = std::min(spec.find(',', b), spec.size());
        const std::string e = spec.substr(b, c - b);
        b = c + 1;
        if (e != "dense" && e != "gdn" && e != "experts") {
            err = "'" + e + "': expected a list of dense | gdn | experts";
            return false;
        }
        out.insert(e);
    }
    return true;
}

bool parse_fp8_budget(const std::string& v, double& percent, double& mib, std::string& err) {
    percent = mib = -1.0;
    double unit = 0.0;  // 0 = percent, else MiB per suffix unit
    std::string num = v;
    if (v.ends_with("MiB") || v.ends_with("GiB")) {
        unit = v.ends_with("GiB") ? 1024.0 : 1.0;
        num = v.substr(0, v.size() - 3);
    }
    err = "'" + v + "': expected a percent >= 0 or a size like 1181.25MiB / 1.2GiB";
    if (num.empty())
        return false;
    char* end = nullptr;
    const double x = std::strtod(num.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(x) || !(x >= 0.0))
        return false;
    err.clear();
    if (unit == 0.0)
        percent = x;
    else
        mib = x * unit;
    return true;
}

size_t fp8_budget_bytes(size_t pure_bytes, double percent, double mib) {
    if (mib >= 0.0)
        return static_cast<size_t>(mib * 1048576.0);
    if (percent >= 0.0)
        return static_cast<size_t>(static_cast<double>(pure_bytes) * percent / 100.0);
    return 0;
}

std::vector<std::string> fp8_calib_kinds(const std::string& weight_name) {
    const std::string unit = fp8_unit_of(weight_name);
    if (unit.empty())
        return {};
    const std::string g = unit.substr(unit.find('.') + 1);
    if (g == "experts") {
        const std::vector<std::string> parts = layer_parts(weight_name);
        if (parts.back() == "down_proj")
            return {"EXPERT_DOWN." + parts[parts.size() - 2]};
        return {"EXPERT_UP"};
    }
    if (g == "qkv")
        return {"WQ", "WK", "WV"};
    if (g == "o")
        return {"WO"};
    if (g == "gate_up")
        return {"W_GATE", "W_UP"};
    if (g == "down")
        return {"W_DOWN"};
    if (g == "gdn_in")
        return {"SSM_IN", "GDN_GATE", "GDN_INPUT_PACKED"};
    if (g == "gdn_ba")
        return {"GDN_ALPHA", "GDN_BETA", "GDN_ALPHA_BETA_PACKED"};
    return {"SSM_OUT"};  // gdn_out
}

std::vector<float> fp8_diag_weights(const CalibrationStats& stats, const std::string& weight_name,
                                    int64_t K) {
    const std::vector<std::string> kinds = fp8_calib_kinds(weight_name);
    if (kinds.empty() || K <= 0)
        return {};
    const int layer = std::stoi(fp8_unit_of(weight_name));
    const CalibrationEntry* e = nullptr;
    for (const std::string& k : kinds)
        if (const CalibrationEntry* c = stats.find(layer, k);
            c && c->mean_sq.size() == static_cast<size_t>(K)) {
            e = c;
            break;
        }
    if (!e)
        return {};
    std::vector<float> w = e->mean_sq;
    if (!kinds[0].starts_with("EXPERT_"))
        return w;
    // An expert sees a share of the layer's tokens: rows of its down input over a dense entry's rows.
    const std::vector<std::string> parts = layer_parts(weight_name);
    const CalibrationEntry* routed = stats.find(layer, "EXPERT_DOWN." + parts[parts.size() - 2]);
    uint64_t tokens = 0;
    for (const CalibrationEntry& c : stats.entries)
        if (c.layer == layer && !c.kind.starts_with("EXPERT_"))
            tokens = std::max(tokens, c.rows);
    const double share = routed && tokens ? static_cast<double>(routed->rows) / static_cast<double>(tokens)
                                          : 0.0;
    for (float& x : w)
        x = static_cast<float>(x * share);
    return w;
}

double diag_output_loss(const std::vector<float>& err, const std::vector<float>& w,
                        const std::vector<float>& col_scale, int64_t N, int64_t K) {
    const size_t k = static_cast<size_t>(K);
    if (N <= 0 || K <= 0 || err.size() != static_cast<size_t>(N) * k || w.size() != k ||
        (!col_scale.empty() && col_scale.size() != k))
        return -1.0;
    std::vector<double> wj(k);
    for (size_t j = 0; j < k; j++) {
        const double s = !col_scale.empty() && col_scale[j] > 0.0f ? col_scale[j] : 1.0;
        wj[j] = w[j] / (s * s);
    }
    double loss = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(N); i++) {
        const float* r = err.data() + (i * k);
        for (size_t j = 0; j < k; j++)
            loss += static_cast<double>(r[j]) * r[j] * wj[j];
    }
    return loss;
}

bool parse_fp8_keep_list(const std::string& spec, std::vector<std::string>& out, std::string& err) {
    // Split by hand: getline drops a trailing empty entry ("27.down," would pass).
    for (size_t b = 0; !spec.empty() && b <= spec.size();) {
        const size_t c = std::min(spec.find(',', b), spec.size());
        const std::string e = spec.substr(b, c - b);
        b = c + 1;
        const size_t dot = e.find('.');
        const std::string layer = dot == std::string::npos ? "" : e.substr(0, dot);
        const std::string group = dot == std::string::npos ? "" : e.substr(dot + 1);
        const bool layer_ok = layer == "*" ||
                              (!layer.empty() && layer.find_first_not_of("0123456789") == std::string::npos);
        if (!layer_ok || !valid_group(group)) {
            err = "'" + e + "': expected <layer|*>.<qkv|o|gate_up|down|gdn_in|gdn_ba|gdn_out|experts>";
            return false;
        }
        out.push_back(e);
    }
    if (out.empty()) {
        err = "empty unit list";
        return false;
    }
    return true;
}

bool fp8_keep_list_matches(const std::vector<std::string>& list, const std::string& unit) {
    const size_t dot = unit.find('.');
    if (unit.empty() || dot == std::string::npos)
        return false;
    const std::string any = "*" + unit.substr(dot);
    return std::ranges::any_of(list, [&](const std::string& e) { return e == unit || e == any; });
}

bool parse_fp8_rank_text(const std::string& text, std::map<std::string, double>& out, std::string& err) {
    std::stringstream ss(text);
    int line_no = 0;
    for (std::string line; std::getline(ss, line);) {
        line_no++;
        if (const size_t h = line.find('#'); h != std::string::npos)
            line.resize(h);
        std::stringstream ls(line);
        std::string unit, score_s, extra;
        if (!(ls >> unit))
            continue;
        char* end = nullptr;
        const bool has_score = static_cast<bool>(ls >> score_s);
        const double score = has_score ? std::strtod(score_s.c_str(), &end) : 0.0;
        std::vector<std::string> one;
        std::string unit_err;
        if (!has_score || end == score_s.c_str() || *end != '\0' || !std::isfinite(score) || (ls >> extra) ||
            !parse_fp8_keep_list(unit, one, unit_err) || unit.starts_with("*")) {
            err = "line " + std::to_string(line_no) + ": expected '<layer>.<group> <score>'";
            return false;
        }
        out[unit] = score;
    }
    if (out.empty()) {
        err = "no unit in the rank file";
        return false;
    }
    return true;
}

size_t fp8_output_bytes(int64_t N, int64_t K) {
    if (N <= 0 || K <= 0)
        return 0;
    return (static_cast<size_t>(N) * static_cast<size_t>(K)) + sizeof(float);
}

size_t fp8_extra_bytes(int64_t N, int64_t K) {
    const size_t fp8 = fp8_output_bytes(N, K), nv = nvfp4_output_bytes(N, K);
    return fp8 > nv ? fp8 - nv : 0;
}

std::set<std::string> select_fp8_units(std::vector<Fp8Unit> units, size_t budget_bytes) {
    auto density = [](const Fp8Unit& u) {
        return u.extra_bytes ? u.score / static_cast<double>(u.extra_bytes) : 0.0;
    };
    std::stable_sort(units.begin(), units.end(),
                     [&](const Fp8Unit& a, const Fp8Unit& b) { return density(a) > density(b); });
    std::set<std::string> picked;
    size_t used = 0;
    for (const Fp8Unit& u : units) {
        if (u.score <= 0.0 || used + u.extra_bytes > budget_bytes)
            continue;
        used += u.extra_bytes;
        picked.insert(u.unit);
    }
    return picked;
}

std::string mixed_precision_layers_json(const std::vector<std::string>& nvfp4_modules,
                                        const std::vector<std::string>& fp8_modules,
                                        const std::string& indent) {
    std::string s = "{";
    bool first = true;
    auto add = [&](const std::string& m, const char* spec) {
        s += (first ? "\n" : ",\n") + indent + "  \"" + json_escape(m) + "\": " + spec;
        first = false;
    };
    for (const auto& m : nvfp4_modules)
        add(m, "{\"quant_algo\": \"NVFP4\", \"group_size\": 16}");
    for (const auto& m : fp8_modules)
        add(m, "{\"quant_algo\": \"FP8\"}");
    return s + "\n" + indent + "}";
}

std::vector<SafeTensorsOut> fp8_weight_outputs(const std::string& weight_name, int64_t N, int64_t K,
                                               const uint8_t* codes, const float* scale,
                                               const float* input_scale) {
    const std::string base = weight_name.substr(0, weight_name.size() - std::string(".weight").size());
    std::vector<SafeTensorsOut> out = {
        {weight_name, "F8_E4M3", {N, K}, codes, static_cast<size_t>(N) * static_cast<size_t>(K)},
        {base + ".weight_scale", "F32", {1}, scale, sizeof(float)}};
    if (input_scale)
        out.push_back({base + ".input_scale", "F32", {1}, input_scale, sizeof(float)});
    return out;
}

float fp8_input_scale(const std::vector<float>& max_abs, const std::vector<float>& col_scale, int64_t K) {
    if (K <= 0 || max_abs.size() != static_cast<size_t>(K))
        return 0.0f;
    const bool scaled = col_scale.size() == static_cast<size_t>(K);
    float amax = 0.0f;
    for (size_t c = 0; c < max_abs.size(); c++) {
        const float s = scaled && col_scale[c] > 0.0f ? col_scale[c] : 1.0f;
        amax = std::max(amax, max_abs[c] / s);
    }
    return std::isfinite(amax) && amax > 0.0f ? amax / 448.0f : 0.0f;
}

}  // namespace imp::quantize
