#include "model/llm_compressor_loader.h"

#include "core/logging.h"
#include "model/json_util.h"
#include "model/mtp_head.h"

#include <fstream>
#include <sstream>
#include <string_view>
#include <vector>

namespace imp::llm_compressor {

namespace {

bool try_rename_suffix(std::string& name, std::string_view from, std::string_view to) {
    if (name.size() < from.size())
        return false;
    if (!name.ends_with(from))
        return false;
    name.replace(name.size() - from.size(), from.size(), to);
    return true;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.starts_with(prefix);
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.ends_with(suffix);
}

// Recognized projection names whose `.scale` is NOT a Gemma-4 extra.
// If a tensor name segment immediately before `.scale` matches one of these,
// the tensor passes through (handled later by weight_map).
bool is_proj_segment(std::string_view name_before_dot_scale) {
    // Last segment between dots — find last '.' in the substring.
    auto pos = name_before_dot_scale.rfind('.');
    std::string_view last = (pos == std::string_view::npos) ? name_before_dot_scale
                                                            : name_before_dot_scale.substr(pos + 1);
    return last == "q_proj" || last == "k_proj" || last == "v_proj" || last == "o_proj" ||
           last == "gate_proj" || last == "up_proj" || last == "down_proj";
}

// Strip leading/trailing whitespace and optionally a matching pair of quotes.
std::string trim_value(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t'))
        sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
        sv.remove_suffix(1);
    if (sv.size() >= 2 && (sv.front() == '\'' || sv.front() == '"') && sv.front() == sv.back()) {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

// Parse a bracket-array `[a, b, c]` (single-line). Returns vector of values.
std::vector<std::string> parse_bracket_array(std::string_view body) {
    std::vector<std::string> out;
    auto lb = body.find('[');
    auto rb = body.rfind(']');
    if (lb == std::string_view::npos || rb == std::string_view::npos || rb <= lb)
        return out;
    std::string_view inner = body.substr(lb + 1, rb - lb - 1);

    size_t start = 0;
    bool in_quote = false;
    char quote_char = 0;
    for (size_t i = 0; i <= inner.size(); i++) {
        bool at_end = (i == inner.size());
        char c = at_end ? ',' : inner[i];
        if (!at_end && in_quote) {
            if (c == quote_char)
                in_quote = false;
            continue;
        }
        if (!at_end && (c == '\'' || c == '"')) {
            in_quote = true;
            quote_char = c;
            continue;
        }
        if (c == ',') {
            std::string item = trim_value(inner.substr(start, i - start));
            if (!item.empty())
                out.push_back(std::move(item));
            start = i + 1;
        }
    }
    return out;
}

// std::stoi(s), or `fallback` on a malformed or out-of-range value (best-effort YAML parse).
int stoi_or(const std::string& s, int fallback) {
    try {
        return std::stoi(s);
    } catch (...) {
        return fallback;
    }
}

}  // namespace

bool name_is_vision(const std::string& in) {
    return starts_with(in, "model.vision_tower.") || starts_with(in, "model.visual.") ||
           starts_with(in, "vision_tower.") || starts_with(in, "multi_modal_projector.");
}

// One rule for the whole loader: this decides the shard drop, load_shard()
// decides the divert, and probe_mtp_head() decides what the operator is told.
// #1384 was three sites answering one question and one of them disagreeing.
bool name_is_mtp(const std::string& in) { return imp::name_is_mtp_tensor(in); }

bool name_is_skipped(const std::string& in, bool keep_vision) {
    if (name_is_vision(in))
        return !keep_vision;
    return name_is_mtp(in);
}

bool name_is_unused(const std::string& in, bool keep_vision, bool keep_mtp) {
    if (name_is_vision(in))
        return !keep_vision;
    if (name_is_mtp(in))
        return !keep_mtp;  // skipped by translate_name, but diverted, not dropped
    // Qwen4Exp n-gram table (F8 shards, I64 hash buffers, scale): NGramTable reads them
    // host-side; the 51 GiB shard must never be populated by the standard loader.
    return name_is_ple_host_table(in);
}

bool name_is_ple_host_table(const std::string& in) { return in.contains(".ple.ple_embedding."); }

NameTranslation translate_name(const std::string& in, TranslationCounters& counters, bool keep_vision) {
    std::string out = in;

    // Step 0: vision tensors the caller asked to keep are left untouched, returned BEFORE the
    // rename steps - the vision mapper matches the literal checkpoint spelling, so a prefix
    // strip or .weight_packed rename here would silently unmap the slot instead of failing.
    if (keep_vision && name_is_vision(out)) {
        counters.vision_kept++;
        return {NameTranslation::EMIT, std::move(out)};
    }

    // Step 1: skip patterns (vision tower / multimodal projector / MTP head).
    if (name_is_skipped(out, keep_vision)) {
        // Each under its own name: Qwen3.8-27B-NVFP4-vllm's 15 MTP tensors read as "15 vision".
        if (name_is_vision(out))
            counters.vision_skipped++;
        else
            counters.mtp_skipped++;
        return {NameTranslation::SKIP, ""};
    }

    // Step 2: counts Gemma-4 extras (.layer_scalar, .per_expert_scale), still emitted -
    // weight_map routes them to the {ffn_gate_inp,expert_down,layer_out}_scale slots the
    // forward path applies.
    if (ends_with(out, ".layer_scalar") || ends_with(out, ".per_expert_scale")) {
        counters.gemma4_extras++;
    } else if (ends_with(out, ".scale")) {
        std::string_view before_scale(out.data(), out.size() - 6);  // strip ".scale"
        if (!is_proj_segment(before_scale)) {
            counters.gemma4_extras++;
        }
    }

    // Step 3: prefix strip. Gemma-4: model.language_model.<rest> -> model.<rest>. Mistral3:
    // language_model.<rest> -> <rest> (e.g. lm_head.weight keeps no prefix). (a) wins when
    // both could match: it is a strict superset prefix.
    static constexpr const char kGemma4Prefix[] = "model.language_model.";
    static constexpr size_t kGemma4PrefixLen = sizeof(kGemma4Prefix) - 1;
    static constexpr const char kMistral3Prefix[] = "language_model.";
    static constexpr size_t kMistral3PrefixLen = sizeof(kMistral3Prefix) - 1;
    if (starts_with(out, kGemma4Prefix)) {
        out = "model." + out.substr(kGemma4PrefixLen);
        counters.prefix_strips++;
    } else if (starts_with(out, kMistral3Prefix)) {
        out = out.substr(kMistral3PrefixLen);
        counters.prefix_strips++;
    }

    // Step 4: suffix renames (mutually exclusive).
    if (try_rename_suffix(out, ".weight_packed", ".weight")) {
        counters.suffix_renames++;
        return {NameTranslation::EMIT, std::move(out)};
    }
    if (try_rename_suffix(out, ".weight_global_scale", ".weight_scale_2")) {
        counters.suffix_renames++;
        return {NameTranslation::EMIT, std::move(out)};
    }
    if (try_rename_suffix(out, ".input_global_scale", ".input_scale")) {
        counters.suffix_renames++;
        return {NameTranslation::EMIT, std::move(out)};
    }

    // Step 5: pass through (still increments prefix_strips counter from above
    // if we did strip; suffix_renames stays 0 in that case).
    counters.passed_through++;
    return {NameTranslation::EMIT, std::move(out)};
}

void log_summary(const TranslationCounters& c) {
    IMP_LOG_INFO(
        "llm-compressor format: %d suffix renames, %d prefix strips, "
        "%d vision tensors skipped, %d vision tensors kept, %d MTP tensors outside the main map, "
        "%d Gemma-4 extras emitted, %d pass-through",
        c.suffix_renames, c.prefix_strips, c.vision_skipped, c.vision_kept, c.mtp_skipped, c.gemma4_extras,
        c.passed_through);
}

// Count leading spaces (tabs counted as 4) to track YAML block scope.
static int count_indent(const std::string& line) {
    int n = 0;
    for (char c : line) {
        if (c == ' ')
            n++;
        else if (c == '\t')
            n += 4;
        else
            break;
    }
    return n;
}

bool parse_recipe_yaml(const std::string& model_dir, imp::HFConfigLoader::NvFP4Config& cfg) {
    std::ifstream in(model_dir + "/recipe.yaml");
    if (!in.good())
        return false;

    std::string scheme;
    std::vector<std::string> ignore_list;
    bool seen_quant_mod = false;

    // Indent-aware tracking for the config_groups: group_0: weights: {...} schema
    // (Mistral3/SmoothQuant). weights_indent>=0 means inside that block; captures the numeric
    // quantization signature.
    int config_groups_indent = -1;
    int weights_indent = -1;
    int weights_num_bits = -1;
    std::string weights_type;
    int weights_group_size = -1;

    // Multi-line bracket-array accumulator for `ignore: [..., ..., \n  ...]`.
    std::string ignore_buf;
    bool collecting_ignore = false;

    std::string line;
    while (std::getline(in, line)) {
        if (collecting_ignore) {
            ignore_buf.push_back(' ');
            ignore_buf.append(line);
            if (ignore_buf.contains(']')) {
                ignore_list = parse_bracket_array(ignore_buf);
                collecting_ignore = false;
                ignore_buf.clear();
            }
            continue;
        }

        int indent = count_indent(line);
        std::string_view sv(line);
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t'))
            sv.remove_prefix(1);

        // Indent-based exits — only fire on non-empty content lines so blank
        // lines don't bogusly close a block.
        if (!sv.empty()) {
            if (weights_indent >= 0 && indent <= weights_indent) {
                weights_indent = -1;
            }
            if (config_groups_indent >= 0 && indent <= config_groups_indent) {
                config_groups_indent = -1;
                weights_indent = -1;
            }
        }

        if (sv.starts_with("QuantizationModifier:")) {
            seen_quant_mod = true;
            // A new modifier block resets any prior config_groups state.
            config_groups_indent = -1;
            weights_indent = -1;
            continue;
        }
        if (!seen_quant_mod)
            continue;

        if (sv.starts_with("config_groups:")) {
            config_groups_indent = indent;
            continue;
        }
        if (config_groups_indent >= 0 && sv.starts_with("weights:")) {
            weights_indent = indent;
            continue;
        }

        if (weights_indent >= 0) {
            if (sv.starts_with("num_bits:")) {
                weights_num_bits = stoi_or(trim_value(sv.substr(9)), weights_num_bits);
            } else if (sv.starts_with("type:")) {
                weights_type = trim_value(sv.substr(5));
            } else if (sv.starts_with("group_size:")) {
                weights_group_size = stoi_or(trim_value(sv.substr(11)), weights_group_size);
            }
            continue;
        }

        if (sv.starts_with("scheme:")) {
            scheme = trim_value(sv.substr(7));
        } else if (sv.starts_with("ignore:")) {
            std::string body(sv.substr(7));
            if (body.contains('[') && !body.contains(']')) {
                ignore_buf = std::move(body);
                collecting_ignore = true;
            } else {
                ignore_list = parse_bracket_array(body);
            }
        } else if (sv.starts_with("group_size:")) {
            cfg.group_size = stoi_or(trim_value(sv.substr(11)), cfg.group_size);
        }
    }

    if (!seen_quant_mod) {
        IMP_LOG_ERROR("recipe.yaml has no QuantizationModifier block");
        return false;
    }

    // If no simple `scheme:` line appeared, infer NVFP4 from the elaborate
    // `config_groups.group_0.weights.{num_bits: 4, type: float}` shape.
    if (scheme.empty() && weights_num_bits == 4 && weights_type == "float") {
        scheme = "NVFP4";
        if (weights_group_size > 0)
            cfg.group_size = weights_group_size;
    }

    if (scheme != "NVFP4" && scheme != "NVFP4_W4A16") {
        // Soft fail: false means "no NVFP4 metadata to apply". The SafeTensors loader then loads
        // with whatever wire dtype gives (typically FP16/BF16/FP8), keeping unsupported
        // llm-compressor schemes (W8A8-INT8, FP8, ...) alive instead of hard-blocking the load.
        IMP_LOG_WARN(
            "recipe.yaml scheme '%s' is not natively supported by imp "
            "(only NVFP4 / NVFP4_W4A16). Falling back to the on-wire dtype; "
            "weights will load but quantization metadata is ignored.",
            scheme.c_str());
        return false;
    }

    cfg.exclude_modules = std::move(ignore_list);
    cfg.format = imp::HFConfigLoader::NvFP4Format::LLM_COMPRESSOR;
    IMP_LOG_INFO("NVFP4 model (llm-compressor): scheme=%s, group_size=%d, exclude=%zu modules",
                 scheme.c_str(), cfg.group_size, cfg.exclude_modules.size());
    return true;
}

// NVFP4 weights whose group declares no input_activations are W4A16 (vLLM serves them so). imp reads
// prompts at W4A4 anyway: Qwen3.8-27B PPL 4.5392 vs 4.4739 (docs/LIMITATIONS.md).
static void warn_declared_a16(const JValue& qc) {
    const JValue* groups = jobj_find(qc, "config_groups");
    if (!groups || groups->type != JType::OBJECT)
        return;
    for (const auto& [name, group] : groups->obj) {
        const JValue* w = group.type == JType::OBJECT ? jobj_find(group, "weights") : nullptr;
        if (!w || w->type != JType::OBJECT)
            continue;
        int num_bits = 0;
        std::string type;
        jobj_opt_int(*w, "num_bits", num_bits);
        jobj_opt_string(*w, "type", type);
        const JValue* act = jobj_find(group, "input_activations");
        if (num_bits == 4 && type == "float" && (!act || act->type != JType::OBJECT))
            IMP_LOG_WARN(
                "config.json declares 16-bit activations for its 4-bit weights (%s, W4A16); imp rounds "
                "prompt activations to 4-bit (W4A4), perplexity can be higher. "
                "gemm.nvfp4_prompt_a16_attn=true keeps attention at 16-bit",
                name.c_str());
    }
}

bool read_config_ignore_list(const std::string& model_dir, std::vector<std::string>& out) {
    const std::string text = read_file(model_dir + "/config.json");
    if (text.empty())
        return false;
    JsonParser parser(text);
    const JValue root = parser.parse();
    if (!parser.ok() || root.type != JType::OBJECT)
        return false;
    const JValue* qc = jobj_find(root, "quantization_config");
    if (!qc || qc->type != JType::OBJECT)
        return false;
    const JValue* ignore = jobj_find(*qc, "ignore");
    warn_declared_a16(*qc);
    log_unread_keys(model_dir + "/config.json", "quantization_config", *qc);  // scheme: recipe.yaml
    if (!ignore || ignore->type != JType::ARRAY)
        return false;
    out.clear();
    for (const JValue& v : ignore->arr)
        if (v.type == JType::STRING)
            out.push_back(v.str_val);
    return !out.empty();
}

bool parse_compressed_tensors_config(const std::string& model_dir, imp::HFConfigLoader::NvFP4Config& cfg) {
    const std::string text = read_file(model_dir + "/config.json");
    if (text.empty())
        return false;
    JsonParser parser(text);
    const JValue root = parser.parse();
    if (!parser.ok() || root.type != JType::OBJECT)
        return false;

    const JValue* qc = jobj_find(root, "quantization_config");
    if (!qc || qc->type != JType::OBJECT)
        return false;
    std::string method;
    if (!jobj_get_string(*qc, "quant_method", method) || method != "compressed-tensors")
        return false;

    // The scheme lives in config_groups; a checkpoint may carry several, NVFP4 claimed only if
    // one is NVFP4-shaped. The five fields tested match vLLM's _is_nvfp4_format(), so the two
    // engines cannot disagree about a checkpoint from this check.
    int group_size = 0;
    bool found_nvfp4 = false;
    std::string other_scheme;
    const JValue* groups = jobj_find(*qc, "config_groups");
    if (groups && groups->type == JType::OBJECT) {
        for (const auto& [_, group] : groups->obj) {
            if (group.type != JType::OBJECT)
                continue;
            const JValue* w = jobj_find(group, "weights");
            if (!w || w->type != JType::OBJECT)
                continue;
            int num_bits = 0, gs = 0;
            std::string type, strategy;
            jobj_opt_int(*w, "num_bits", num_bits);
            jobj_opt_int(*w, "group_size", gs);
            jobj_opt_string(*w, "type", type);
            jobj_opt_string(*w, "strategy", strategy);
            if (num_bits == 4 && type == "float" && gs == 16 && strategy == "tensor_group") {
                found_nvfp4 = true;
                group_size = gs;
                break;
            }
            other_scheme = std::to_string(num_bits) + "-bit " + (type.empty() ? "?" : type) + " " +
                           (strategy.empty() ? "?" : strategy);
        }
    }
    if (!found_nvfp4) {
        // Same soft fail as the recipe path: load with the wire dtype rather than block. Logged,
        // not silent - an unsupported compressed-tensors scheme otherwise arrives as "some
        // unquantized model".
        std::string fmt;
        jobj_opt_string(*qc, "format", fmt);
        IMP_LOG_WARN(
            "config.json declares compressed-tensors (format=%s, weights=%s) but no NVFP4 group "
            "(4-bit float, group_size 16, tensor_group). Falling back to the on-wire dtype.",
            fmt.empty() ? "?" : fmt.c_str(), other_scheme.empty() ? "?" : other_scheme.c_str());
        return false;
    }

    cfg.group_size = group_size;
    cfg.exclude_modules.clear();
    const JValue* ignore = jobj_find(*qc, "ignore");
    if (ignore && ignore->type == JType::ARRAY) {
        for (const JValue& v : ignore->arr)
            if (v.type == JType::STRING)
                cfg.exclude_modules.push_back(v.str_val);
    }
    cfg.format = imp::HFConfigLoader::NvFP4Format::LLM_COMPRESSOR;
    IMP_LOG_INFO("NVFP4 model (compressed-tensors, config.json): group_size=%d, exclude=%zu modules",
                 cfg.group_size, cfg.exclude_modules.size());
    warn_declared_a16(*qc);
    log_unread_keys(model_dir + "/config.json", "quantization_config", *qc);
    return true;
}

}  // namespace imp::llm_compressor
