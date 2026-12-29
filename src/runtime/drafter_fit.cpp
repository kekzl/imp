#include "runtime/drafter_fit.h"

#include "model/json_util.h"

#include <fstream>
#include <sstream>

namespace imp {

std::string drafter_target_mismatch(const std::string& dir, const DrafterTarget& target) {
    std::ifstream f(dir + "/config.json");
    if (!f)
        return "";
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    JsonParser parser(text);
    const JValue cfg = parser.parse();
    if (!parser.ok() || cfg.type != JType::OBJECT)
        return "";
    const auto differs = [&](const char* key, int have) -> std::string {
        const int want = jobj_num_or<int>(cfg, key, 0);
        if (want <= 0 || want == have)
            return "";
        return std::string(key) + " " + std::to_string(want) + ", the model has " + std::to_string(have);
    };
    if (std::string s = differs("hidden_size", target.d_model); !s.empty())
        return s;
    if (std::string s = differs("vocab_size", target.vocab_size); !s.empty())
        return s;
    return differs("num_target_layers", target.n_layers);
}

}  // namespace imp
