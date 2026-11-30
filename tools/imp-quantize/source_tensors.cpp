#include "source_tensors.h"

#include "checkpoint_out.h"
#include "fp8_source.h"
#include "tensor_policy.h"

#include "quant/awq_transform.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace imp::quantize {

namespace {

// Fresh copy of a 1-D producer with 1/s folded in, in the tensor's ORIGINAL dtype: the loader
// reads by dtype, and the +1 of a unit-offset norm is added at load on BF16-source paths only, so
// `offset` comes from the plan (a norm folded as plain loads and is a different model).
std::vector<unsigned char> folded_copy(const RawTensor& t, const std::vector<float>& div, NormOffset offset,
                                       bool& ok) {
    std::vector<unsigned char> out(t.nbytes);
    std::memcpy(out.data(), t.data, t.nbytes);
    ok = awq_apply_vector_div(out.data(), static_cast<size_t>(t.numel()), t.dtype, div, offset);
    return out;
}

}  // namespace

const std::vector<float>& plan_vec(const std::map<std::string, std::vector<float>>& m,
                                   const std::string& name) {
    static const std::vector<float> kNone;
    auto it = m.find(name);
    return (it == m.end()) ? kNone : it->second;
}

std::expected<std::vector<uint16_t>, std::string> tensor_as_fp16(
    const RawTensor& t, const std::map<std::string, const RawTensor*>& fp8_scale_of, const awq::Plan& plan) {
    std::vector<uint16_t> out;
    if (const auto it = fp8_scale_of.find(t.name); it != fp8_scale_of.end()) {
        auto widened = fp8_scaled_to_fp16(t, *it->second);
        if (!widened)
            return std::unexpected(widened.error());
        out = std::move(*widened);
    } else {
        auto raw = raw_to_fp16(t);
        if (!raw)
            return std::unexpected(raw.error());
        out = std::move(*raw);
    }
    awq_apply_matrix(out, t.shape[0], t.shape[1], plan_vec(plan.row_div, t.name),
                     plan_vec(plan.col_scale, t.name));
    return out;
}

bool write_kept_tensor(const RawTensor& t, const awq::Plan& plan,
                       const std::map<std::string, const RawTensor*>& fp8, bool dry_run,
                       std::vector<std::vector<unsigned char>>& folded_store,
                       std::vector<std::vector<uint16_t>>& widened_store, std::vector<SafeTensorsOut>& out) {
    const void* data = t.data;
    if (const auto vd = plan.vec_div.find(t.name); vd != plan.vec_div.end() && !dry_run) {
        bool folded = false;
        const auto off = plan.vec_offset.find(t.name);
        folded_store.push_back(folded_copy(t, vd->second,
                                           off == plan.vec_offset.end() ? NormOffset::Plain : off->second,
                                           folded));
        if (!folded) {
            fprintf(stderr,
                    "  %s: cannot fold the AWQ scale into a %s tensor of %lld elements "
                    "- refusing to write a half-transformed checkpoint\n",
                    t.name.c_str(), t.dtype.c_str(), (long long)t.numel());
            return false;
        }
        data = folded_store.back().data();
    }
    if (dry_run || t.shape.size() != 2 ||
        (!plan.row_div.contains(t.name) && !plan.col_scale.contains(t.name))) {
        out.push_back({t.name, t.dtype, t.shape, data, t.nbytes});
        return true;
    }
    auto h = tensor_as_fp16(t, fp8, plan);
    if (!h) {
        fprintf(stderr, "  %s: %s\n", t.name.c_str(), h.error().c_str());
        return false;
    }
    widened_store.push_back(std::move(*h));
    out.push_back({t.name, "F16", t.shape, widened_store.back().data(),
                   widened_store.back().size() * sizeof(uint16_t)});
    return true;
}

bool plan_fused_scales(const std::vector<std::unique_ptr<RawSafeTensors>>& opened, const Options& opt,
                       const std::set<std::string>& fp8_scale_names,
                       const std::set<std::string>& gated_q_proj,
                       const std::map<std::string, const RawTensor*>& fp8_scale_of, const awq::Plan& plan,
                       std::map<std::string, float>& forced_scale) {
    std::map<std::string, std::vector<const RawTensor*>> groups;
    for (const auto& src : opened) {
        for (const auto& t : src->tensors()) {
            if (fp8_scale_names.contains(t.name) || gated_q_proj.contains(t.name))
                continue;
            // Asks the policy exactly as the writer does: a kept tensor's absmax never reaches a sibling.
            std::string why;
            const bool refused = keep_gdn_projection(t.name, opt.keep_gdn_proj) ||
                                 (fp8_scale_of.contains(t.name)
                                      ? fp8_source_action(t, false, opt.quantize_lm_head, why) !=
                                            Fp8SourceAction::Quantize
                                      : !should_quantize(t, opt.quantize_lm_head, why));
            if (refused)
                continue;
            const std::string key = fusion_group_key(t.name);
            if (!key.empty())
                groups[key].push_back(&t);
        }
    }
    size_t n_shared = 0, n_groups = 0;
    for (auto& [key, members] : groups) {
        if (members.size() < 2)
            continue;  // a group of one shares with nobody
        float amax = 0.0f;
        for (const RawTensor* t : members) {
            const auto h = tensor_as_fp16(*t, fp8_scale_of, plan);
            if (!h) {
                fprintf(stderr, "  %s: %s\n", t->name.c_str(), h.error().c_str());
                return false;
            }
            amax = std::max(amax, fp16_absmax(h->data(), h->size()));
        }
        const float s = export_tensor_scale(amax);
        for (const RawTensor* t : members)
            forced_scale[t->name] = s;
        n_shared += members.size();
        n_groups++;
    }
    if (n_groups)
        printf("fused layers: %zu tensors in %zu groups share a tensor scale\n", n_shared, n_groups);
    return true;
}

}  // namespace imp::quantize
