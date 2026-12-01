#include "model/looped_adapter.h"

#include "core/fp_bits.h"
#include "model/json_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>

namespace imp {

namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull << 20;
constexpr int64_t kMaxElems = 1ll << 31;  // one tensor; the 27B adapter's largest is 10240 x 128

bool fail(std::string* why, std::string msg) {
    if (why != nullptr)
        *why = std::move(msg);
    return false;
}

// Element count of a shape, -1 on a negative dim or overflow past kMaxElems.
int64_t shape_elems(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0 || (d > 0 && n > kMaxElems / d))
            return -1;
        n *= d;
    }
    return n;
}

}  // namespace

namespace {

struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
    bool have_off = false;
};

StEntry parse_entry(const JValue& tv) {
    StEntry e;
    for (const auto& [tk, tvv] : tv.obj) {
        if (tk == "dtype")
            e.dtype = tvv.str_val;
        else if (tk == "shape" && tvv.type == JType::ARRAY)
            for (const JValue& d : tvv.arr)
                e.shape.push_back(d.as_int());
        else if (tk == "data_offsets" && tvv.type == JType::ARRAY && tvv.arr.size() == 2) {
            e.off0 = static_cast<uint64_t>(tvv.arr[0].num_val);
            e.off1 = static_cast<uint64_t>(tvv.arr[1].num_val);
            e.have_off = true;
        }
    }
    return e;
}

// One tensor's bytes as F32; the extent is checked against the shape and the file first.
bool read_entry(std::ifstream& f, uint64_t data_base, uint64_t fsize, const std::string& key,
                const StEntry& e, std::vector<float>* out, std::string* why) {
    const int64_t n = shape_elems(e.shape);
    const uint64_t es = e.dtype == "F32" ? 4 : (e.dtype == "BF16" || e.dtype == "F16") ? 2 : 0;
    if (!e.have_off || n < 0 || es == 0 || e.off1 < e.off0 ||
        e.off1 - e.off0 != static_cast<uint64_t>(n) * es || data_base + e.off1 > fsize)
        return fail(why, "tensor '" + key + "': unsupported dtype or bad extent");
    std::vector<uint8_t> raw(e.off1 - e.off0);
    f.seekg(static_cast<std::streamoff>(data_base + e.off0));
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size())))
        return fail(why, "tensor '" + key + "': short read");
    out->resize(static_cast<size_t>(n));
    if (es == 4) {
        std::memcpy(out->data(), raw.data(), raw.size());
        return true;
    }
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw.data() + (2 * i), 2);
        (*out)[static_cast<size_t>(i)] = e.dtype == "BF16" ? bf16_to_float(h) : half_to_float(h);
    }
    return true;
}

// The JSON header object and the offset where tensor data starts; false with why.
bool read_header(std::ifstream& f, const std::string& path, uint64_t* fsize, uint64_t* data_base,
                 JValue* root, std::string* why) {
    f.seekg(0, std::ios::end);
    *fsize = static_cast<uint64_t>(f.tellg());
    f.seekg(0);
    uint64_t hdr_len = 0;
    if (*fsize < 8 || !f.read(reinterpret_cast<char*>(&hdr_len), 8) || hdr_len == 0 ||
        hdr_len > kMaxHeaderBytes || 8 + hdr_len > *fsize)
        return fail(why, "bad safetensors header in " + path);
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    JsonParser p(hdr);
    *root = p.parse();
    if (!p.ok() || root->type != JType::OBJECT)
        return fail(why, "safetensors header is not a JSON object");
    *data_base = 8 + hdr_len;
    return true;
}

}  // namespace

bool LoopedTensors::load(const std::string& path, std::string* why) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return fail(why, "cannot open " + path);
    uint64_t fsize = 0, data_base = 0;
    JValue root;
    if (!read_header(f, path, &fsize, &data_base, &root, why))
        return false;
    for (const auto& [key, tv] : root.obj) {
        if (key == "__metadata__" || tv.type != JType::OBJECT)
            continue;
        StEntry e = parse_entry(tv);
        std::vector<float> v;
        if (!read_entry(f, data_base, fsize, key, e, &v, why))
            return false;
        t_[key] = T{std::move(e.shape), std::move(v)};
    }
    return true;
}

const std::vector<float>* LoopedTensors::get(const std::string& name) const {
    const auto it = t_.find(name);
    return it == t_.end() ? nullptr : &it->second.data;
}

const std::vector<int64_t>* LoopedTensors::shape(const std::string& name) const {
    const auto it = t_.find(name);
    return it == t_.end() ? nullptr : &it->second.shape;
}

void LoopedTensors::put(const std::string& name, std::vector<int64_t> shape, std::vector<float> data) {
    t_[name] = T{std::move(shape), std::move(data)};
}

bool looped_read_plan_json(const std::string& ckpt_path, LoopedPlan* plan, std::string* why) {
    namespace fs = std::filesystem;
    const fs::path jp = fs::path(ckpt_path).replace_extension(".json");
    std::ifstream f(jp);
    if (!f)
        return fail(why, "missing loop config " + jp.string());
    const std::string js((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    JsonParser p(js);
    const JValue root = p.parse();
    if (!p.ok() || root.type != JType::OBJECT)
        return fail(why, jp.string() + " is not a JSON object");
    const JValue* lc = jobj_find(root, "loop_config");
    const JValue& c = (lc != nullptr && lc->type == JType::OBJECT) ? *lc : root;
    jobj_opt_int(c, "core_start", plan->core_start);
    jobj_opt_int(c, "core_end", plan->core_end);
    jobj_opt_int(c, "lora_rank", plan->lora_rank);
    jobj_opt_float(c, "lora_alpha", plan->lora_alpha);
    jobj_opt_int(c, "entry_rank", plan->entry_rank);
    jobj_opt_int(c, "mixer_rank", plan->mixer_rank);
    jobj_opt_int(c, "coda_lora_layers", plan->coda_lora_layers);
    if (const JValue* pp = jobj_find(c, "per_pass_conditioning"); pp != nullptr && pp->type == JType::NUMBER)
        plan->per_pass = pp->num_val != 0.0;
    int t_max = 0;
    jobj_opt_int(root, "T_max", t_max);
    plan->max_slot = t_max >= 2 ? t_max - 2 : -1;
    log_unread_keys(jp.string(), "root", root);
    if (plan->core_start < 0 || plan->core_end <= plan->core_start || plan->core_end > 4096)
        return fail(why, "loop config core range is invalid");
    return true;
}

namespace {

// a + pass[pi] + rem[ri] over d, or a alone when the per-pass tables are absent or per_pass is off.
bool fold_vec(const LoopedTensors& t, const std::string& base, const std::string& pass_k,
              const std::string& rem_k, const LoopedPlan& plan, int pi, int ri, size_t d,
              std::vector<float>* out, std::string* why) {
    const std::vector<float>* b = t.get(base);
    if (b == nullptr || b->size() != d)
        return fail(why, "missing or misshapen " + base);
    *out = *b;
    const std::vector<float>* tp = t.get(pass_k);
    const std::vector<float>* tr = t.get(rem_k);
    if (!plan.per_pass || tp == nullptr || tr == nullptr)
        return true;
    const auto* sp = t.shape(pass_k);
    const int n_slots = static_cast<int>((*sp)[0]);
    if (tp->size() != static_cast<size_t>(n_slots) * d || tr->size() != tp->size())
        return fail(why, "misshapen " + pass_k);
    const size_t po = static_cast<size_t>(looped_clamp_slot(pi, n_slots, plan.max_slot)) * d;
    const size_t ro = static_cast<size_t>(looped_clamp_slot(ri, n_slots, plan.max_slot)) * d;
    for (size_t i = 0; i < d; ++i)
        (*out)[i] += (*tp)[po + i] + (*tr)[ro + i];
    return true;
}

bool copy_shaped(const LoopedTensors& t, const std::string& k, std::vector<int64_t> want,
                 std::vector<float>* out, std::string* why) {
    const auto* s = t.shape(k);
    if (s == nullptr || *s != want)
        return fail(why, "missing or misshapen " + k);
    *out = *t.get(k);
    return true;
}

// The reference fold_lora_pair; pi < 0 = no per-pass gate (coda).
bool fold_lora(const LoopedTensors& t, const std::string& prefix, const LoopedPlan& plan, int pi, int ri,
               LoopedLora* out, bool* present, std::string* why) {
    const auto* sa = t.shape(prefix + ".lora_a");
    const auto* sb = t.shape(prefix + ".lora_b");
    *present = sa != nullptr && sb != nullptr;
    if (!*present)
        return true;
    if (sa->size() != 2 || sb->size() != 2 || (*sa)[0] != (*sb)[1] || (*sa)[0] <= 0)
        return fail(why, "misshapen LoRA pair " + prefix);
    const int r = static_cast<int>((*sa)[0]);
    out->r = r, out->K = static_cast<int>((*sa)[1]), out->N = static_cast<int>((*sb)[0]);
    out->A = *t.get(prefix + ".lora_a");
    const std::vector<float>& b = *t.get(prefix + ".lora_b");
    const float scale = plan.lora_alpha > 0.0f ? plan.lora_alpha / static_cast<float>(r) : 1.0f;
    std::vector<float> gate(static_cast<size_t>(r), 1.0f);
    const std::vector<float>* tp = t.get(prefix + ".pass_delta");
    const std::vector<float>* tr = t.get(prefix + ".rem_delta");
    if (pi >= 0 && plan.per_pass && tp != nullptr && tr != nullptr) {
        const int n_slots = static_cast<int>((*t.shape(prefix + ".pass_delta"))[0]);
        if (tp->size() != static_cast<size_t>(n_slots) * r || tr->size() != tp->size())
            return fail(why, "misshapen " + prefix + ".pass_delta");
        const size_t po = static_cast<size_t>(looped_clamp_slot(pi, n_slots, plan.max_slot)) * r;
        const size_t ro = static_cast<size_t>(looped_clamp_slot(ri, n_slots, plan.max_slot)) * r;
        for (int k = 0; k < r; ++k)
            gate[static_cast<size_t>(k)] += (*tp)[po + k] + (*tr)[ro + k];
    }
    out->B.resize(b.size());
    for (size_t o = 0; o < static_cast<size_t>(out->N); ++o)
        for (size_t k = 0; k < static_cast<size_t>(r); ++k)
            out->B[(o * r) + k] = b[(o * r) + k] * gate[k] * scale;
    return true;
}

// Every adapted projection of one layer under `prefix` (core_steps.i.layer / coda.j).
bool fold_layer_loras(const LoopedTensors& t, const std::string& prefix, int layer, const LoopedPlan& plan,
                      int pi, int ri, std::vector<LoopedLora>* out, std::string* why) {
    static const char* const kSub[] = {
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj",
        "self_attn.q_proj",        "self_attn.k_proj",      "self_attn.v_proj",      "self_attn.o_proj",
        "mlp.gate_proj",           "mlp.up_proj",           "mlp.down_proj"};
    for (const char* sub : kSub) {
        LoopedLora l;
        bool present = false;
        if (!fold_lora(t, prefix + "." + sub, plan, pi, ri, &l, &present, why))
            return false;
        if (!present)
            continue;
        l.layer = layer, l.sub = sub;
        out->push_back(std::move(l));
    }
    return true;
}

}  // namespace

bool looped_fold(const LoopedTensors& t, const LoopedPlan& plan, int hidden, int d_ff, LoopedFolded* out,
                 std::string* why) {
    (void)d_ff;
    LoopedFolded f;
    f.plan = plan;
    const size_t d = static_cast<size_t>(hidden);
    const int64_t er = plan.entry_rank, mr = plan.mixer_rank, hd = hidden;
    for (int p = 1; p < plan.passes; ++p) {
        const int pi = p - 1, ri = plan.passes - 1 - p;
        LoopedEntry e;
        const std::string w = "workspace_entry.";
        if (!copy_shaped(t, w + "norm_s.weight", {hd}, &e.norm_s, why) ||
            !copy_shaped(t, w + "norm_a.weight", {hd}, &e.norm_a, why) ||
            !copy_shaped(t, w + "entry_a", {er, 2 * hd}, &e.a, why) ||
            !copy_shaped(t, w + "entry_b", {hd, er}, &e.b, why) ||
            !fold_vec(t, w + "g_state_base", w + "g_state_pass", w + "g_state_rem", plan, pi, ri, d, &e.gs,
                      why) ||
            !fold_vec(t, w + "g_mix_base", w + "g_mix_pass", w + "g_mix_rem", plan, pi, ri, d, &e.gm, why))
            return false;
        for (float& v : e.gs)
            v = std::tanh(v);
        f.entries.push_back(std::move(e));
        std::vector<LoopedMixer> pass_mixers;
        for (int i = 0; i < plan.core_len(); ++i) {
            const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
            LoopedMixer mx;
            if (!copy_shaped(t, m + "norm.weight", {hd}, &mx.norm, why) ||
                !copy_shaped(t, m + "mix_a", {mr, hd}, &mx.a, why) ||
                !copy_shaped(t, m + "mix_b", {hd, mr}, &mx.b, why) ||
                !fold_vec(t, m + "gamma", m + "gamma_pass", m + "gamma_rem", plan, pi, ri, d, &mx.g, why) ||
                !fold_vec(t, m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", plan, pi, ri, d, &mx.dk,
                          why))
                return false;
            pass_mixers.push_back(std::move(mx));
            if (!fold_layer_loras(t, "core_steps." + std::to_string(i) + ".layer", plan.pass_layer(p, i),
                                  plan, pi, ri, &f.loras, why))
                return false;
        }
        f.mixers.push_back(std::move(pass_mixers));
    }
    const int n_coda = std::min(plan.coda_lora_layers, plan.base_layers - plan.core_end);
    for (int j = 0; plan.passes > 1 && j < n_coda; ++j)
        if (!fold_layer_loras(t, "coda." + std::to_string(j), plan.coda_layer(plan.core_end + j), plan, -1,
                              -1, &f.loras, why))
            return false;
    *out = std::move(f);
    return true;
}

}  // namespace imp
