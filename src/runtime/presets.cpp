#include "runtime/presets.h"

namespace imp {

SamplingDefaults get_sampling_defaults(ModelArch arch) {
    SamplingDefaults d;
    model_arch_sampling_defaults(arch, d.temperature, d.top_p, d.top_k);
    return d;
}

SamplingDefaults resolve_sampling_defaults(ModelArch arch, const GenerationConfig& gen) {
    SamplingDefaults d = get_sampling_defaults(arch);
    if (gen.temperature >= 0.0f)
        d.temperature = gen.temperature;
    if (gen.top_p >= 0.0f)
        d.top_p = gen.top_p;
    if (gen.top_k >= 0)
        d.top_k = gen.top_k;
    if (gen.min_p >= 0.0f)
        d.min_p = gen.min_p;
    if (gen.repetition_penalty > 0.0f)
        d.repetition_penalty = gen.repetition_penalty;
    return d;
}

}  // namespace imp
