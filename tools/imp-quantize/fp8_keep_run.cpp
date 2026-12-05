#include "fp8_keep_run.h"

#include "checkpoint_out.h"
#include "fp8_head.h"
#include "fp8_keep.h"
#include "gptq.h"
#include "quantize_weight.h"
#include "tensor_policy.h"

#include "core/fp_bits.h"
#include "core/logging.h"
#include "quant/calibration_hessian.h"
#include "quant/fp8_quant.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>

namespace imp::quantize {

namespace {

constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// src - decode(NVFP4 codes), row-major.
std::vector<float> nvfp4_error(const std::vector<uint16_t>& h, const Quantized& q, int64_t N, int64_t K) {
    std::vector<float> e(h.size());
    for (int64_t i = 0; i < N; i++)
        for (int64_t j = 0; j < K; j++) {
            const size_t idx = (static_cast<size_t>(i) * K) + j;
            const unsigned char byte = q.packed[idx / 2];
            const unsigned char nib = (j % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
            const float mag = kE2M1[nib & 0x07] *
                              e4m3_to_float(q.micro[(static_cast<size_t>(i) * (K / 16)) + (j / 16)]) *
                              q.tensor_scale;
            e[idx] = half_to_float(h[idx]) - ((nib & 0x08) ? -mag : mag);
        }
    return e;
}

std::vector<float> fp8_error(const std::vector<uint16_t>& h, const Fp8Weight& f) {
    std::vector<float> e(h.size());
    for (size_t i = 0; i < h.size(); i++)
        e[i] = half_to_float(h[i]) - (e4m3_to_float(f.codes[i]) * f.scale);
    return e;
}

bool read_text(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

}  // namespace

std::expected<Fp8Weight, std::string> quantize_fp8_tensor(const std::vector<uint16_t>& h_fp16, int64_t N,
                                                          int64_t K) {
    const size_t n = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (h_fp16.size() != n || n > static_cast<size_t>(INT_MAX))
        return std::unexpected("FP8 weight of " + std::to_string(n) +
                               " elements: size mismatch or above INT_MAX");
    Fp8Weight out;
    const float amax = fp16_absmax(h_fp16.data(), n);
    out.scale = amax > 0.0f ? amax / 448.0f : 1.0f;
    void *d_in = nullptr, *d_out = nullptr;
    bool ok = cudaMalloc(&d_in, n * sizeof(uint16_t)) == cudaSuccess &&
              cudaMalloc(&d_out, n) == cudaSuccess &&
              cudaMemcpy(d_in, h_fp16.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        quantize_fp16_to_fp8_e4m3_scaled(d_in, d_out, static_cast<int>(n), out.scale);
        out.codes.resize(n);
        ok = cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(out.codes.data(), d_out, n, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    IMP_CUDA_CHECK_LOG(cudaFree(d_in));
    IMP_CUDA_CHECK_LOG(cudaFree(d_out));
    if (!ok)
        return std::unexpected("FP8 quantization failed on the device");
    return out;
}

std::string Fp8Keep::score_units(const Options& opt,
                                 const std::map<std::string, std::vector<const RawTensor*>>& members,
                                 const ForcedOf& forced_of,
                                 const std::map<std::string, std::vector<float>>& col_scale,
                                 std::map<std::string, double>& scores) {
    char magic[8] = {};
    std::ifstream probe(opt.fp8_score, std::ios::binary);
    if (!probe)
        return "--fp8-score " + opt.fp8_score + ": cannot open";
    probe.read(magic, sizeof(magic));
    const bool hessian = std::memcmp(magic, "IMPHES01", 8) == 0;
    const bool diag = std::memcmp(magic, "IMPCAL", 6) == 0;
    if (!hessian && !diag) {
        std::string text, err;
        if (!read_text(opt.fp8_score, text) || !parse_fp8_rank_text(text, scores, err))
            return "--fp8-score " + opt.fp8_score + ": " + err;
        printf("FP8 keep: %zu unit scores from %s\n", scores.size(), opt.fp8_score.c_str());
        return "";
    }
    if (opt.dry_run)
        return "--fp8-score with a Hessian or calibration file needs the weights: not with --dry-run";
    std::vector<HessianIndexEntry> index;
    CalibrationStats stats;
    if (std::string err = hessian ? read_hessian_index(opt.fp8_score, index)
                                  : read_calibration_stats(opt.fp8_score, stats);
        !err.empty())
        return err;
    static const std::vector<float> kNoScale;
    // Loss of one error matrix: tr(dW H dW^T) with H / (s_i s_j), or the diagonal proxy
    // sum dW^2 E[x^2] / s^2 (fp8_keep.h), both in the AWQ-scaled space. Empty + `why` = no statistic.
    auto loss_fn = [&](const RawTensor& t,
                       std::string& why) -> std::function<double(const std::vector<float>&)> {
        const int64_t N = t.shape[0], K = t.shape[1];
        const auto cs_it = col_scale.find(t.name);
        const std::vector<float>& cs = cs_it != col_scale.end() && cs_it->second.size() == size_t(K)
                                           ? cs_it->second
                                           : kNoScale;
        if (diag) {
            auto w = fp8_diag_weights(stats, t.name, K);
            if (w.empty()) {
                why = "no IMPCAL02+ mean_sq of width " + std::to_string(K) + " for " + t.name;
                return {};
            }
            return [w = std::move(w), &cs, N, K](const std::vector<float>& e) {
                return diag_output_loss(e, w, cs, N, K);
            };
        }
        const HessianIndexEntry* he = nullptr;
        for (const std::string& k : fp8_calib_kinds(t.name))
            if (const HessianIndexEntry* c = find_hessian(index, gptq::layer_of(t.name), k); c && c->K == K) {
                he = c;
                break;
            }
        if (!he) {
            why = "no Hessian of width " + std::to_string(K) + " for " + t.name +
                  " (experts have none: score them with an IMPCAL02+ file)";
            return {};
        }
        auto H = std::make_shared<std::vector<float>>();
        if (std::string err = read_hessian(opt.fp8_score, *he, *H); !err.empty()) {
            why = err;
            return {};
        }
        if (!cs.empty())
            for (int64_t i = 0; i < K; i++)
                for (int64_t j = 0; j < K; j++)
                    (*H)[(static_cast<size_t>(i) * K) + j] /= cs[i] * cs[j];
        return [H, N, K](const std::vector<float>& e) {
            const auto l = gptq::output_loss(e, *H, N, K);
            return l ? *l : -1.0;
        };
    };
    for (const auto& [unit, ts] : members) {
        double gain = 0.0;
        for (const RawTensor* t : ts) {
            const int64_t N = t->shape[0], K = t->shape[1];
            std::string why;
            const auto loss = loss_fn(*t, why);
            if (!loss)
                return why + " in " + opt.fp8_score;
            const auto h = fp16_of_(*t);
            if (!h)
                return t->name + ": " + h.error();
            const auto q = quantize_one(*h, N, K, forced_of(t->name));
            const auto f = quantize_fp8_tensor(*h, N, K);
            if (!q || !f)
                return t->name + ": " + (q ? f.error() : q.error());
            const double l_nv = loss(nvfp4_error(*h, *q, N, K));
            const double l_f8 = loss(fp8_error(*h, *f));
            if (l_nv < 0.0 || l_f8 < 0.0)
                return t->name + ": output loss failed (size mismatch)";
            printf("  fp8-score %-48s nvfp4 %.6g fp8 %.6g\n", t->name.c_str(), l_nv, l_f8);
            gain += l_nv - l_f8;
        }
        scores[unit] = gain;
    }
    return "";
}

std::string Fp8Keep::plan(const Options& opt, const std::vector<std::unique_ptr<RawSafeTensors>>& opened,
                          const Pred& nvfp4_target, Fp16Of fp16_of, const ForcedOf& forced_of,
                          const std::map<std::string, std::vector<float>>& col_scale) {
    const bool budgeted = opt.fp8_budget >= 0.0 || opt.fp8_budget_mib >= 0.0;
    if (opt.fp8_keep.empty() && !budgeted)
        return opt.fp8_score.empty() ? "" : "--fp8-score needs --fp8-budget";
    if (opt.format != OutputFormat::Modelopt)
        return "--fp8-keep / --fp8-budget declare Modelopt MIXED_PRECISION: not with --format vllm";
    if (budgeted && opt.fp8_score.empty())
        return "--fp8-budget needs --fp8-score (F.hess, an IMPCAL02+ calibration file or a rank file)";
    std::set<std::string> classes;
    if (std::string err; !parse_fp8_unit_classes(opt.fp8_units, classes, err))
        return "--fp8-units " + err;
    fp16_of_ = std::move(fp16_of);
    col_scale_ = &col_scale;
    if (!opt.dry_run && !opt.calib_file.empty())
        if (std::string err = read_calibration_stats(opt.calib_file, calib_); !err.empty())
            return err;

    // Units and the pure NVFP4 export size the budget is a percent of.
    std::map<std::string, std::vector<const RawTensor*>> members;
    std::map<std::string, size_t> extra;
    size_t pure = 0;
    for (const auto& src : opened)
        for (const auto& t : src->tensors()) {
            std::string why;
            const bool nv = nvfp4_target(t);
            if (t.name == "lm_head.weight" && opt.lm_head == LmHeadExport::Fp8 && fp8_head_writable(t, why))
                pure += fp8_head_bytes(t.shape[0], t.shape[1]);
            else
                pure += nv ? nvfp4_output_bytes(t.shape[0], t.shape[1]) : t.nbytes;
            const std::string u = nv ? fp8_unit_of(t.name) : "";
            if (u.empty())
                continue;
            members[u].push_back(&t);
            extra[u] += fp8_extra_bytes(t.shape[0], t.shape[1]);
        }
    if (members.empty())
        return "--fp8-keep / --fp8-budget: no projection with an FP8 unit (fp8_keep.h) would be NVFP4 here";

    if (!opt.fp8_keep.empty()) {
        std::vector<std::string> list;
        std::string err;
        if (!parse_fp8_keep_list(opt.fp8_keep, list, err))
            return "--fp8-keep " + err;
        for (const auto& [u, ts] : members)
            if (fp8_keep_list_matches(list, u))
                units_.insert(u);
    }
    if (budgeted) {
        // Only the --fp8-units classes are scored and ranked; --fp8-keep above names units directly.
        std::map<std::string, std::vector<const RawTensor*>> ranked_members;
        for (const auto& [u, ts] : members)
            if (classes.contains(fp8_unit_class(u)))
                ranked_members.emplace(u, ts);
        std::map<std::string, double> scores;
        if (std::string err = score_units(opt, ranked_members, forced_of, col_scale, scores); !err.empty())
            return err;
        std::vector<Fp8Unit> ranked;
        for (const auto& [u, ts] : ranked_members) {
            const auto s = scores.find(u);
            ranked.push_back({u, s == scores.end() ? 0.0 : s->second, extra[u]});
        }
        std::ranges::stable_sort(ranked, [](const Fp8Unit& a, const Fp8Unit& b) {
            return a.score / double(a.extra_bytes) > b.score / double(b.extra_bytes);
        });
        for (size_t i = 0; i < ranked.size(); i++)
            printf("  fp8-rank %3zu %-12s score %.6g extra %.2f MiB\n", i + 1, ranked[i].unit.c_str(),
                   ranked[i].score, ranked[i].extra_bytes / 1048576.0);
        const size_t budget = fp8_budget_bytes(pure, opt.fp8_budget, opt.fp8_budget_mib);
        printf("FP8 keep: budget %.2f MiB over %zu ranked unit(s) of class %s\n", budget / 1048576.0,
               ranked.size(), opt.fp8_units.c_str());
        for (const auto& u : select_fp8_units(ranked, budget))
            units_.insert(u);
    }
    if (std::ranges::any_of(units_, [](const std::string& u) { return fp8_unit_class(u) == "experts"; }))
        printf(
            "  note: FP8 expert units: the runtime's native NVFP4 MoE cache takes NVFP4 experts only\n"
            "        (cache_moe_native_nvfp4_), such a layer leaves the cached fast path; unmeasured\n");
    size_t added = 0, n_tensors = 0;
    std::string list;
    for (const auto& u : units_) {
        added += extra[u];
        n_tensors += members[u].size();
        list += (list.empty() ? "" : ",") + u;
    }
    printf(
        "FP8 keep: %zu unit(s), %zu tensor(s), +%.2f MiB = +%.2f %% over the pure NVFP4 export (%.2f MiB)\n"
        "  units: %s\n",
        units_.size(), n_tensors, added / 1048576.0, pure ? 100.0 * double(added) / double(pure) : 0.0,
        pure / 1048576.0, list.empty() ? "(none)" : list.c_str());
    return "";
}

bool Fp8Keep::selected(const std::string& weight_name) const {
    return !units_.empty() && units_.contains(fp8_unit_of(weight_name));
}

bool Fp8Keep::emit(const RawTensor& t, bool dry_run, std::vector<SafeTensorsOut>& out, size_t& bytes_out) {
    const int64_t N = t.shape[0], K = t.shape[1];
    bytes_out += fp8_output_bytes(N, K);
    fp8_modules_.push_back(t.name.substr(0, t.name.size() - std::string(".weight").size()));
    if (dry_run) {
        printf("  FP8   %-58s [%lld,%lld] per-tensor E4M3 (--fp8-keep)\n", t.name.c_str(),
               static_cast<long long>(N), static_cast<long long>(K));
        return true;
    }
    const auto h = fp16_of_(t);
    if (!h) {
        fprintf(stderr, "  %s: %s\n", t.name.c_str(), h.error().c_str());
        return false;
    }
    auto f = quantize_fp8_tensor(*h, N, K);
    if (!f) {
        fprintf(stderr, "  %s: %s\n", t.name.c_str(), f.error().c_str());
        return false;
    }
    f->input_scale = static_input_scale(t.name, K);
    if (f->input_scale <= 0.0f && n_dynamic_++ == 0)
        printf(
            "  note: %s has no max|x| in --calib (IMPCAL03): written without input_scale, the runtime\n"
            "        scales each FP8 call by its batch absmax, so rows depend on their batch neighbours\n",
            t.name.c_str());
    store_.push_back(std::move(*f));
    const Fp8Weight& w = store_.back();
    for (const auto& o : fp8_weight_outputs(t.name, N, K, w.codes.data(), &w.scale,
                                            w.input_scale > 0.0f ? &w.input_scale : nullptr))
        out.push_back(o);
    return true;
}

float Fp8Keep::static_input_scale(const std::string& weight_name, int64_t K) const {
    // The calibrator keys the shared input under each consumer's kind; max over the weight's kinds.
    std::vector<float> amax;
    for (const std::string& k : fp8_calib_kinds(weight_name)) {
        const CalibrationEntry* e = calib_.find(gptq::layer_of(weight_name), k);
        if (!e || e->max_abs.size() != static_cast<size_t>(K))
            continue;
        if (amax.empty())
            amax = e->max_abs;
        else
            for (size_t c = 0; c < amax.size(); c++)
                amax[c] = std::max(amax[c], e->max_abs[c]);
    }
    static const std::vector<float> kNone;
    const std::vector<float>* cs = &kNone;
    if (col_scale_)
        if (const auto it = col_scale_->find(weight_name); it != col_scale_->end())
            cs = &it->second;
    return fp8_input_scale(amax, *cs, K);
}

std::string Fp8Keep::quantized_layers_json(const std::string& indent) const {
    return fp8_modules_.empty() ? "" : mixed_precision_layers_json(nvfp4_modules_, fp8_modules_, indent);
}

}  // namespace imp::quantize
