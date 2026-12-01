#include "model_context.h"

#include "model/arch_registry.h"
#include "model/model_arch.h"
#include "runtime/engine_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <utility>

namespace imp_server {

int advertised_context_tokens(int declared, int configured, int arch_cap) {
    if (configured > 0)
        return configured;
    return declared > 0 ? std::min(declared, arch_cap > 0 ? arch_cap : imp::kAutoMaxSeqLenCap) : 0;
}

namespace {

using json = nlohmann::ordered_json;

std::optional<std::string> first_architecture(const json& obj) {
    const auto a = obj.find("architectures");
    if (a == obj.end() || !a->is_array() || a->empty() || !(*a)[0].is_string())
        return std::nullopt;
    return (*a)[0].get<std::string>();
}

// The loader's detect_arch: architectures[0] (InternVL: text_config's), else model_type.
std::optional<imp::ModelArch> config_arch(const json& root) {
    if (auto top = first_architecture(root)) {
        if (*top == "InternVLForConditionalGeneration") {
            const auto tc = root.find("text_config");
            if (tc != root.end() && tc->is_object())
                if (auto inner = first_architecture(*tc))
                    top = inner;
        }
        return imp::find_arch(imp::ArchSource::HF_CLASS, *top);
    }
    const auto mt = root.find("model_type");
    if (mt == root.end() || !mt->is_string())
        return std::nullopt;
    return imp::find_arch(imp::ArchSource::HF_MODEL_TYPE, mt->get<std::string>());
}

// Same object the loader reads (HFConfigLoader::load_config): text_config when it is an object.
DeclaredContext read_config(const std::filesystem::path& config) {
    std::ifstream in(config);
    if (!in)
        return {};
    const auto root = json::parse(in, nullptr, /*allow_exceptions=*/false);
    if (!root.is_object())
        return {};
    DeclaredContext d;
    if (const auto arch = config_arch(root))
        d.arch_cap = imp::auto_max_seq_len_cap(*arch);
    const auto text = root.find("text_config");
    const auto& eff = (text != root.end() && text->is_object()) ? *text : root;
    const auto it = eff.find("max_position_embeddings");
    if (it == eff.end() || !it->is_number_integer())
        return d;
    const auto v = it->get<long long>();
    d.tokens = v > 0 && v <= 1LL << 30 ? static_cast<int>(v) : 0;
    return d;
}

}  // namespace

DeclaredContext declared_context(const std::string& model_path) {
    namespace fs = std::filesystem;
    const fs::path config = fs::path(model_path) / "config.json";
    std::error_code ec;
    const auto mtime = fs::last_write_time(config, ec);
    if (ec)
        return {};  // GGUF file or a dir without config.json
    static std::mutex mu;
    static std::map<std::string, std::pair<fs::file_time_type, DeclaredContext>> cache;
    std::lock_guard lock(mu);
    if (const auto hit = cache.find(model_path); hit != cache.end() && hit->second.first == mtime)
        return hit->second.second;
    const DeclaredContext d = read_config(config);
    cache[model_path] = {mtime, d};
    return d;
}

}  // namespace imp_server
