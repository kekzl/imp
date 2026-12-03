// Looped Qwen3.8 executor hooks (model/looped_adapter.h). The model's layer list is already expanded
// (Model::expand_loop): pass p's copy of core step i executes at plan.pass_layer(p, i) with its own KV
// and GDN slots, so the hooks only move the residual stream between passes:
//   before core_start: anchor = h
//   before a pass's first layer: m_prev = h (the previous pass's output), h = entry_p(anchor, m_prev)
//   before every pass layer: h = mixer_{p,i}(h, m_prev)
//   before the coda: h = LoopCD(h, m_prev) (m_prev = pass T-2's output, or m0 for cd_ref first)

#include "exec/layer_extras/layer_extras.h"

#include "compute/looped_kernels.h"
#include "core/logging.h"
#include "exec/layer_extras/looped_device.h"
#include "exec/executor_kernels.h"
#include "model/looped_adapter.h"
#include "model/model.h"

#include <cuda_runtime.h>

#include <vector>

namespace imp {

namespace {

// Host slab builder: appends an array and remembers its float offset.
struct Slab {
    std::vector<float> v;
    size_t put(const std::vector<float>& x) {
        const size_t o = v.size();
        v.insert(v.end(), x.begin(), x.end());
        return o;
    }
    // B [d, r] -> Bt [r, d], the layout the rank-up kernel reads coalesced.
    size_t put_transposed(const std::vector<float>& b, int d, int r) {
        const size_t o = v.size();
        v.resize(o + b.size());
        for (int c = 0; c < d; ++c)
            for (int j = 0; j < r; ++j)
                v[o + (static_cast<size_t>(j) * d) + c] = b[(static_cast<size_t>(c) * r) + j];
        return o;
    }
};

}  // namespace

bool LayerExtras::looped_install(const LoopedFolded& f, cudaStream_t stream, std::string* why) {
    const auto& cfg = svc_.model->config();
    const LoopedPlan& p = f.plan;
    const int d = cfg.d_model, r = p.entry_rank, L = p.core_len();
    if (f.entries.empty() || f.mixers.size() != f.entries.size() || p.mixer_rank != r ||
        cfg.n_layers != p.total_layers()) {
        *why = "folded adapter does not match the expanded model";
        return false;
    }
    // Entry A / Bt / norms and each step's mixer A / Bt / norm are shared by every pass; only the
    // folded gates differ per pass.
    Slab s;
    struct EntryOff {
        size_t ns, na, A, Bt;
        std::vector<size_t> gs, gm;
    } eo;
    const LoopedEntry& e0 = f.entries[0];
    eo.ns = s.put(e0.norm_s), eo.na = s.put(e0.norm_a), eo.A = s.put(e0.a),
    eo.Bt = s.put_transposed(e0.b, d, r);
    for (const LoopedEntry& e : f.entries) {
        eo.gs.push_back(s.put(e.gs));
        eo.gm.push_back(s.put(e.gm));
    }
    struct MixOff {
        size_t norm, A, Bt;
    };
    std::vector<MixOff> mo(static_cast<size_t>(L));
    std::vector<std::vector<std::pair<size_t, size_t>>> gdk(f.mixers.size());
    for (int i = 0; i < L; ++i) {
        const LoopedMixer& m = f.mixers[0][static_cast<size_t>(i)];
        mo[static_cast<size_t>(i)] = {s.put(m.norm), s.put(m.a), s.put_transposed(m.b, d, r)};
    }
    for (size_t pp = 0; pp < f.mixers.size(); ++pp)
        for (const LoopedMixer& m : f.mixers[pp])
            gdk[pp].emplace_back(s.put(m.g), s.put(m.dk));

    auto dev = std::make_shared<LoopedDevice>();
    dev->plan = p;
    dev->rank = r;
    dev->max_rows = svc_.max_tokens;
    dev->params = DeviceOwned<void>::allocate_plain(s.v.size() * sizeof(float));
    // Pageable host source: drain the copy before the slab goes out of scope.
    if (!dev->params ||
        cudaMemcpyAsync(dev->params.get(), s.v.data(), s.v.size() * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        *why = "adapter upload failed";
        return false;
    }
    const float* base = static_cast<const float*>(dev->params.get());
    for (size_t pp = 0; pp < f.entries.size(); ++pp) {
        dev->entry.push_back(
            {base + eo.ns, base + eo.na, base + eo.A, base + eo.Bt, base + eo.gs[pp], base + eo.gm[pp]});
        std::vector<LoopedDevice::Mixer> pm;
        for (int i = 0; i < L; ++i) {
            const MixOff& o = mo[static_cast<size_t>(i)];
            pm.push_back({base + o.norm, base + o.A, base + o.Bt,
                          base + gdk[pp][static_cast<size_t>(i)].first,
                          base + gdk[pp][static_cast<size_t>(i)].second});
        }
        dev->mixer.push_back(std::move(pm));
    }
    const size_t row_halves = static_cast<size_t>(svc_.max_tokens) * d;
    const int n_stream_bufs = p.cd_ref_first ? 3 : 2;
    const size_t stream_bytes = static_cast<size_t>(n_stream_bufs) * row_halves * sizeof(half);
    const size_t scratch_bytes = looped_scratch_floats(svc_.max_tokens, d, r) * sizeof(float);
    dev->bufs = DeviceOwned<void>::allocate_plain(stream_bytes + scratch_bytes);
    if (!dev->bufs) {
        *why = "pass buffers do not fit";
        return false;
    }
    half* hb = static_cast<half*>(dev->bufs.get());
    dev->anchor = hb, dev->m_prev = hb + row_halves,
    dev->m0 = p.cd_ref_first ? hb + (2 * row_halves) : nullptr;
    dev->scratch = reinterpret_cast<float*>(static_cast<char*>(dev->bufs.get()) + stream_bytes);

    // The recurrent slot map was built at init over the base list: one slot per executed GDN layer now.
    svc_.ssm_layer_map.assign(cfg.n_layers, -1);
    int ssm_idx = 0;
    for (int i = 0; i < cfg.n_layers; i++)
        if (svc_.model->layer(i).ssm_in.data != nullptr)
            svc_.ssm_layer_map[i] = ssm_idx++;
    IMP_LOG_INFO(
        "Looped: %d passes over layers %d..%d, %d executed layers (%d recurrent), adapter %.1f MiB, "
        "pass buffers %.1f MiB, LoopCD omega %.3f ref %s",
        p.passes, p.core_start, p.core_end - 1, cfg.n_layers, ssm_idx,
        (s.v.size() * sizeof(float)) / (1024.0 * 1024.0), (stream_bytes + scratch_bytes) / (1024.0 * 1024.0),
        p.cd_omega, p.cd_ref_first ? "first" : "prev");
    svc_.looped = std::move(dev);
    return true;
}

void LayerExtras::looped_before_layer_(int layer, int n, cudaStream_t stream) {
    if (!svc_.looped)
        return;
    LoopedDevice& L = *svc_.looped;
    const LoopedPlan& p = L.plan;
    if (layer < p.core_start || (layer > p.core_start && layer < p.core_end) || layer > p.coda_start())
        return;
    const int d = svc_.model->config().d_model;
    half* h = static_cast<half*>(svc_.view_tokens(svc_.hidden, n).data);
    const size_t bytes = static_cast<size_t>(n) * d * sizeof(half);
    if (layer == p.core_start) {
        device_copy_async(L.anchor, h, bytes, stream);
        return;
    }
    const LoopedScratch scr = looped_scratch_carve(L.scratch, n, d, L.rank);
    if (layer == p.coda_start()) {
        looped_cd(h, p.cd_ref_first ? L.m0 : L.m_prev, p.cd_omega, n, d, stream);
        return;
    }
    const int rel = layer - p.core_end;
    const int pass = 1 + (rel / p.core_len()), step = rel % p.core_len();
    if (step == 0) {
        device_copy_async(L.m_prev, h, bytes, stream);
        if (pass == 1 && L.m0 != nullptr)
            device_copy_async(L.m0, h, bytes, stream);
        const LoopedDevice::Entry& e = L.entry[static_cast<size_t>(pass - 1)];
        looped_entry({L.anchor, L.m_prev, e.norm_s, e.norm_a, e.A, e.Bt, e.gs, e.gm, n, d, L.rank, h}, scr,
                     stream);
    }
    const LoopedDevice::Mixer& m = L.mixer[static_cast<size_t>(pass - 1)][static_cast<size_t>(step)];
    looped_mixer({h, L.m_prev, m.norm, m.A, m.Bt, m.g, m.dk, n, d, L.rank}, scr, stream);
}

}  // namespace imp
