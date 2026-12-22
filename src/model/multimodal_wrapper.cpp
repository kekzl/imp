#include "model/multimodal_wrapper.h"

#include "core/logging.h"
#include "model/model.h"
#include "vision/gemma4v_vision_load.h"
#include "vision/internvl_vision.h"
#include "vision/muse_vision.h"
#include "vision/qwen3vl_vision_config.h"
#include "vision/qwen3vl_vision_load.h"
#include "vision/vision_family.h"

#include <filesystem>
#include <string_view>
#include <utility>

namespace imp {

std::string wrapped_lm_architecture(const JValue& root, const std::string& top_arch) {
    if (top_arch != "InternVLForConditionalGeneration")
        return top_arch;
    const JValue* tc = jobj_find(root, "text_config");
    const JValue* ta = tc ? jobj_find(*tc, "architectures") : nullptr;
    if (!ta || ta->type != JType::ARRAY || ta->arr.empty())
        return top_arch;
    IMP_LOG_INFO("%s: language model from text_config: %s", top_arch.c_str(), ta->arr[0].str_val.c_str());
    return ta->arr[0].str_val;
}

bool is_wrapper_vision_name(const std::string& n) {
    static constexpr std::string_view kPrefixes[] = {"model.vision_tower.",   "model.visual.",
                                                     "model.embed_vision.",   "vision_tower.",
                                                     "model.vision_adapter.", "model.vision_projection.",
                                                     "multi_modal_projector."};
    for (const std::string_view p : kPrefixes)
        if (n.starts_with(p))
            return true;
    return false;
}

bool is_wrapper_audio_name(const std::string& n) {
    return n.starts_with("model.embed_audio.") || n.starts_with("model.audio_tower.");
}

bool is_wrapper_mtp_name(const std::string& n) {
    return n.starts_with("mtp.") || n.starts_with("model.mtp.");
}

std::string strip_wrapper_lm_prefix(const std::string& n) {
    static constexpr std::pair<std::string_view, std::string_view> kRenames[] = {
        {"model.language_model.", "model."},
        {"language_model.model.", "model."},
        {"language_model.lm_head.", "lm_head."},
        {"language_model.embed_tokens.", "model.embed_tokens."},
    };
    for (const auto& [from, to] : kRenames)
        if (n.starts_with(from))
            return std::string(to) + n.substr(from.size());
    return n;
}

// Multimodal vision-tower detection from vision_config. Family from the registry
// (vision_family.h); the SafeTensors keep-the-vision-tensors gate asks the same registry one step
// earlier (vision_tower_supported()). Anything not parsed says so: no silent text-only degrade.
void load_vision_tower_config(const JValue& root, std::unique_ptr<VisionModel>* out_vision_tower) {
    const JValue* vc = jobj_find(root, "vision_config");
    if (!vc || vc->type != JType::OBJECT)
        return;
    std::string vision_type;
    jobj_opt_string(*vc, "model_type", vision_type);
    const VisionFamily family = vision_family_of(vision_type);
    if (family == VisionFamily::Inkling2) {
        jobj_mark_read(root, "vision_config");  // inkling_vision.cu parse_vision_config logs it
        return;  // the engine loads this tower itself (vision/inkling_vision.h)
    }
    if (family != VisionFamily::None && !vision_family_loadable(family))
        IMP_LOG_WARN(
            "%s vision tower recognised (model_type='%s'); this build has no encoder for it, text-only",
            vision_family_name(family), vision_type.c_str());
    bool parsed = false;
    if (vision_family_loadable(family) && out_vision_tower) {
        const auto parsed_cfg = family == VisionFamily::InternVL ? parse_internvl_vision_config(root)
                                : family == VisionFamily::Gemma4 ? parse_gemma4v_vision_config(root)
                                : family == VisionFamily::Muse   ? parse_muse_vision_config(root)
                                                                 : parse_qwen3vl_vision_config(*vc);
        if (parsed_cfg) {
            *out_vision_tower = std::make_unique<VisionModel>();
            (*out_vision_tower)->config = *parsed_cfg;
            parsed = true;
            const VisionConfig& c = (*out_vision_tower)->config;
            if (c.is_gemma4v) {
                IMP_LOG_INFO(
                    "%s vision tower: depth=%d hidden=%d heads=%d ff=%d patch=%d pool=%d pos=%d rope=%.0f",
                    vision_family_name(family), c.num_layers, c.hidden_size, c.num_heads, c.intermediate_size,
                    c.patch_size, c.n_merge, c.pos_embed_grid, c.rope_theta);
            } else {
                IMP_LOG_INFO(
                    "%s vision tower: depth=%d hidden=%d heads=%d patch=%d merge=%d pos_grid=%dx%d out=%d "
                    "deepstack=%zu",
                    vision_family_name(family), c.num_layers, c.hidden_size, c.num_heads, c.patch_size,
                    c.merge_size, c.pos_embed_grid, c.pos_embed_grid, c.out_hidden_size,
                    c.deepstack_indexes.size());
            }
        } else {
            // Refusing beats loading a tower whose geometry we misread.
            IMP_LOG_WARN("%s vision_config rejected (%s), text-only", vision_family_name(family),
                         parsed_cfg.error().c_str());
        }
    }
    if (!parsed)
        IMP_LOG_WARN(
            "Multimodal model detected (vision_config present, model_type='%s'). "
            "imp's SafeTensors loader handles only the language head; the "
            "vision tower will be skipped. Multimodal SafeTensors support is "
            "a separate audit item (#18).",
            vision_type.empty() ? "?" : vision_type.c_str());
}

// processor_config.json beside config.json: its path, and whether it parsed into `proc`.
static std::pair<std::string, bool> read_processor_config(const Model& model, JValue& proc) {
    namespace fs = std::filesystem;
    const fs::path src(model.source_path());
    std::error_code ec;
    const std::string dir = fs::is_directory(src, ec) ? src.string() : src.parent_path().string();
    const std::string path = dir + "/processor_config.json";
    return {path, fs::exists(path, ec) && parse_json_file(path, proc)};
}

// Muse Glimmer: processor_config.json when present, then the tensors.
static std::expected<int, std::string> load_muse_tower(const std::unordered_map<std::string, Tensor>& tensors,
                                                       Model& model) {
    JValue proc;
    const auto [path, have] = read_processor_config(model, proc);
    if (const JValue* ip = have ? jobj_find(proc, "image_processor") : nullptr) {
        if (auto ok = apply_muse_processor_config(*ip, model.vision_tower->config); !ok)
            return std::unexpected(ok.error());
        log_unread_keys(path, "image_processor", *ip);
    }
    return load_muse_vision_tensors(tensors, *model.vision_tower);
}

// Gemma-4: processor_config.json (image geometry, pixel affine) beside config.json, then the tensors.
static void load_gemma4v_tower_weights(const std::unordered_map<std::string, Tensor>& tensors, Model& model) {
    VisionModel& tower = *model.vision_tower;
    JValue proc;
    const auto [path, have] = read_processor_config(model, proc);
    const JValue* ip = have ? jobj_find(proc, "image_processor") : nullptr;
    if (!have)
        IMP_LOG_WARN(
            "Gemma-4 vision: no readable %s, image geometry from config.json vision_soft_tokens_per_image",
            path.c_str());
    auto fail = [&](const std::string& why) {
        IMP_LOG_WARN("Gemma-4 vision tower not loaded (%s), continuing text-only", why.c_str());
        model.vision_tower.reset();
    };
    if (have && !ip) {
        fail(path + " has no image_processor");
        return;
    }
    if (auto ok = apply_gemma4v_processor_config(ip, tower.config); !ok) {
        fail(ok.error());
        return;
    }
    if (ip)
        log_unread_keys(path, "image_processor", *ip);
    const auto loaded = load_gemma4v_vision_tensors(tensors, tower);
    if (!loaded) {
        fail(loaded.error());
        return;
    }
    const VisionConfig& c = tower.config;
    IMP_LOG_INFO(
        "Vision tower (Gemma-4): %d tensors assigned, %d unknown; %dx%d px, %d tokens per image -> width %d",
        loaded->assigned, loaded->unknown, c.image_size, c.image_size, c.num_image_tokens, tower.lm_d_model);
}

// Routes the vision tower's tensors through its family's loader. An incomplete tower is dropped
// (text-only) rather than handed to the encoder with null slots.
void load_vision_tower_weights(const std::unordered_map<std::string, Tensor>& tensors, Model& model) {
    VisionModel& tower = *model.vision_tower;
    if (tower.config.is_gemma4v) {
        load_gemma4v_tower_weights(tensors, model);
        return;
    }
    if (tower.config.is_internvl || tower.config.is_muse) {
        const auto used = tower.config.is_muse ? load_muse_tower(tensors, model)
                                               : load_internvl_vision_tensors(tensors, tower);
        if (used) {
            IMP_LOG_INFO("Vision tower (%s): %d tensors assigned (%zu blocks)",
                         tower.config.is_muse ? "Muse Glimmer" : "InternVL", *used, tower.layers.size());
            return;
        }
        IMP_LOG_WARN("Vision tower incomplete (%s), continuing text-only", used.error().c_str());
        model.vision_tower.reset();
        return;
    }
    const auto loaded = load_qwen3vl_vision_tensors(tensors, tower);
    if (loaded) {
        IMP_LOG_INFO("Vision tower: %d tensors assigned (%zu blocks, %zu deepstack mergers)",
                     loaded->assigned, tower.layers.size(), tower.deepstack_mergers.size());
        return;
    }
    const auto& e = loaded.error();
    IMP_LOG_WARN("Vision tower incomplete (%s; %d assigned, %d unknown, %d missing), continuing text-only",
                 e.what.c_str(), e.stats.assigned, e.stats.unknown, e.stats.missing);
    model.vision_tower.reset();
}

}  // namespace imp
