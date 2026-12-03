// GraphExecutor's Inkling2-Loop branch: the standard path embeds, norms and projects; the 48 layer
// applications run in exec/inkling_forward.h, one kept sequence per slot.

#include "exec/executor.h"
#include "memory/vram_query.h"

#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "core/logging.h"
#include "core/qtype.h"
#include "exec/inkling_draft.h"
#include "exec/inkling_forward.h"
#include "exec/inkling_slab.h"
#include "model/inkling_weights.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <tuple>

namespace imp {

namespace {

// out = [pos[n]; ids[n]]: one device-to-host copy per call instead of two.
__global__ void inkling_pack_rows_k(const int* pos, const int32_t* ids, int n, int32_t* out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = pos[i];
        out[n + i] = ids[i];
    }
}

}  // namespace

InklingRuntime::~InklingRuntime() {
    // I5: before the slots, drafts and weights go (the order the hand frees had).
    d_rows.reset();
}

int InklingRuntime::bind(int req, std::span<const int32_t> tokens) {
    // Smallest first: (longer kept prefix, holds a checkpoint, decodes without lookahead); the table
    // breaks a tie by bind tick.
    return table.bind(req, [&](size_t i) {
        return std::tuple(-slots[i]->match(tokens), slots[i]->reusable(), !slots[i]->has_lookahead());
    });
}

bool InklingRuntime::init_slots(const InklingWeights& wt, VRAMAllocator& alloc, int max_tokens, int ctx,
                                int want, InklingSlab& slab, const InklingDraftConfig* draft, int vocab) {
    // Conv state and sliding rings of every slot, lookahead regions of the first two: one allocation
    // (2 x 81920: 2 x 1124 + 2 x 187 MiB).
    const int fit = slab.allocate(alloc, inkling_slab_layout(wt.cfg, max_tokens, draft, vocab), want);
    if (fit < want)
        IMP_LOG_WARN("inkling2_loop: the recurrent slab takes %d of %d sequence slots (%.0f MiB each)", fit,
                     want, slab.layout().slot_bytes / 1048576.0);
    if (slab.layout().look.bytes > 0)
        IMP_LOG_INFO("inkling2_loop: %d lookahead regions of %.1f MiB in the slab (draft rings, planes)",
                     slab.look_slots(), slab.layout().look.bytes / 1048576.0);
    for (int i = 0; i < fit; ++i) {
        auto f = std::make_unique<InklingForward>();
        // The first slot's per-call buffers serve every slot: they run one after the other.
        if (!f->init(wt, alloc, max_tokens, ctx, slots.empty() ? nullptr : slots[0].get(),
                     /*own_kv=*/false, slab.slot(i))) {
            IMP_LOG_WARN("inkling2_loop: sequence slot %d of %d does not fit", i + 1, want);
            break;  // fewer slots than asked for: the engine lowers its batch size
        }
        f->set_lora(&lora);
        f->set_snapshot_draft(draft);  // every slot's entries hold the draft part: any slot restores them
        slots.push_back(std::move(f));
    }
    if (slots.empty())
        return false;
    // I8B32 copies of the dense projections for the decode steps (inkling_dense8_fits; draft contexts,
    // library reserve and the KV pool's growth come later): 2 slots at 32768 or 81920 take them.
    size_t need = 0, free_b = 0;
    for (const InklingLayer& ly : wt.layers)
        need += (static_cast<size_t>(ly.proj_rows) * wt.cfg.hidden +
                 static_cast<size_t>(wt.cfg.hidden) * wt.cfg.n_heads * wt.cfg.head_dim) *
                17 / 16;
    auto d8 = std::make_unique<InklingDense8>();
    (void)vram_fits(0, 0, 0, &free_b);
    if (inkling_dense8_fits(free_b, need) && build_inkling_dense8(wt, alloc, *d8)) {
        for (auto& f : slots)
            f->set_dense8(d8.get());
        dense8 = std::move(d8);
        IMP_LOG_INFO("inkling2_loop: dense projections of the decode steps as I8B32, %.0f MiB",
                     need / 1048576.0);
    } else {
        IMP_LOG_INFO(
            "inkling2_loop: decode steps read the fp16 dense projections (%.0f MiB free, I8B32 copies "
            "need %.0f MiB + %.0f MiB spare)",
            free_b / 1048576.0, need / 1048576.0, kInklingDense8Spare / 1048576.0);
    }
    max_ctx = ctx;
    resumed.assign(slots.size(), -1);
    va = &alloc;
    rows_cap = max_tokens;
    d_rows = VramOwned<int32_t>(alloc, 2 * static_cast<size_t>(max_tokens), "inkling_state");
    cap = std::min(max_tokens, InklingForward::kSeg);
    table = InklingSlotTable(slots.size());
    return true;
}

std::unique_ptr<InklingRuntime> make_inkling_runtime(const Model& model, VRAMAllocator* va, int max_tokens,
                                                     int max_ctx, int slots, InklingSlab* slab,
                                                     bool lookahead) {
    const std::string& dir = model.inkling_dir;
    if (dir.empty())
        return nullptr;
    // The engine's KV plan holds the draft's pool layer on the same condition (Engine::inkling_kv_layers_).
    InklingDraftConfig dc;
    const bool look = lookahead && std::filesystem::exists(dir + "/mtp.safetensors") &&
                      parse_inkling_draft_config(dir, dc);
    auto rt = std::make_unique<InklingRuntime>();
    const bool ok = va && slab && model.token_embedding().data && model.output_proj().data &&
                    model.output_norm().data && load_inkling_weights(dir, rt->w, *va, /*with_vocab=*/false) &&
                    rt->init_slots(rt->w, *va, max_tokens, max_ctx, slots > 0 ? slots : 2, *slab,
                                   look ? &dc : nullptr, model.config().vocab_size);
    if (!ok)
        throw std::runtime_error("inkling2_loop: " + dir + " could not be loaded (see the error above)");
    return rt;
}

int GraphExecutor::run_inkling_(const InferenceState& state, Tensor& h, int n, cudaStream_t stream) {
    if (!inkling_)
        return model_->config().n_layers;
    InklingRuntime& rt = *inkling_;
    const size_t N = static_cast<size_t>(n);
    rt.logit_src = nullptr;
    // Host reads of the rows' positions and tokens: this path is eager. Slots are keyed by request
    // id only (inkling_slot_table.h); unbound ids throw.
    const bool decode = !state.is_prefill;
    if (decode && state.n_sequences != n)
        throw std::runtime_error("inkling2_loop: a decode call carries one row per sequence");
    if (decode)
        rt.table.rows_to_slots(state.h_seq_ids, n, rt.row_slot);
    rt.ids.resize(N);
    rt.pos.resize(N);
    rt.rows.resize(2 * N);
    bool ok = h.qtype == QType::F16 && rt.d_rows && n <= rt.rows_cap;
    if (ok) {
        inkling_pack_rows_k<<<1, 256, 0, stream>>>(state.positions, state.token_ids, n, rt.d_rows.get());
        IMP_CUDA_CHECK_LAUNCH();
        // The copy waits for the stream's work.
        ok = cudaMemcpyAsync(rt.rows.data(), rt.d_rows.get(), 2 * N * sizeof(int32_t), cudaMemcpyDeviceToHost,
                             stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess;
        std::copy_n(rt.rows.begin(), N, rt.pos.begin());
        std::copy_n(rt.rows.begin() + static_cast<std::ptrdiff_t>(N), N, rt.ids.begin());
    }
    half* hd = static_cast<half*>(h.data);
    // Every slot reads its K/V through a copy of its row's block table (its captured steps bake the copy).
    if (ok && !state.block_tables)
        throw std::runtime_error("inkling2_loop: a forward without KV block tables");
    if (ok && !decode) {
        // One sequence on its request's slot; a forward outside a request may start an unbound slot 0.
        const int s = state.prefill_req_id >= 0 ? rt.table.slot_of(state.prefill_req_id) : 0;
        if (state.prefill_req_id < 0 && (rt.pos[0] != 0 || rt.table.bound(0)))
            throw std::runtime_error("inkling2_loop: a prefill without a request id at position " +
                                     std::to_string(rt.pos[0]) + " (only position 0 of an unbound slot 0)");
        InklingForward& f = *rt.slots[static_cast<size_t>(s)];
        f.set_table(state.block_tables, (rt.pos[0] + n + kKVBlockSize - 1) / kKVBlockSize, stream);
        ok = f.run(hd, n, rt.pos[0], stream, rt.ids.data(),
                   state.vision_embeddings ? state.vision_token_id : -1);
    }
    // Decode: one row per sequence, each on the slot its request is bound to.
    if (ok && decode) {
        ok = rt.decode(hd, static_cast<size_t>(h.shape[1]), state.block_tables, state.max_blocks_per_seq,
                       stream);
        if (ok && N == 1)
            inkling_look_logits_(rt.row_slot[0], stream);
    }
    if (!ok)
        throw std::runtime_error("inkling2_loop: forward failed at position " + std::to_string(rt.pos[0]));
    return 0;
}

// A lookahead call's rows go through the LM head in one pass (0.30 ms of head weights per pass, whatever
// the rows): the step and the steps served from the call then copy their row instead.
void GraphExecutor::inkling_look_logits_(int slot, cudaStream_t stream) {
    InklingRuntime& rt = *inkling_;
    const InklingForward& f = *rt.slots[static_cast<size_t>(slot)];
    float* stash = static_cast<size_t>(slot) < rt.look_logits.size()
                       ? rt.look_logits[static_cast<size_t>(slot)]
                       : nullptr;
    const int row = f.look_row();
    if (!stash || row < 0)
        return;
    const int64_t V = model_->config().vocab_size;
    if (row == 0) {
        int rows = 0;
        const half* hs = f.look_states(rows);
        const int64_t hshape[2] = {rows, model_->config().d_model}, lshape[2] = {rows, V};
        Tensor ht(const_cast<half*>(hs), QType::F16, 2, hshape, true);
        Tensor lt(stash, QType::F32, 2, lshape, true);
        rt.look_serial[static_cast<size_t>(slot)] = -1;
        if (!lm_head_fp8_(ht, lt, stream))
            return;
        rt.look_serial[static_cast<size_t>(slot)] = f.spec_stats().steps;
    }
    // A call that ran while two sequences decoded has no logits here: its rows take the head themselves.
    if (rt.look_serial[static_cast<size_t>(slot)] != f.spec_stats().steps)
        return;
    rt.logit_src = stash + static_cast<size_t>(row) * static_cast<size_t>(V);
}

bool GraphExecutor::inkling_take_logits_(Tensor& lg, cudaStream_t stream) {
    if (!inkling_ || !inkling_->logit_src || lg.shape[0] != 1)
        return false;
    const float* src = inkling_->logit_src;
    inkling_->logit_src = nullptr;
    return cudaMemcpyAsync(lg.data, src, static_cast<size_t>(lg.shape[1]) * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

// LM-head dispatch for the per-row FP8 E4M3 head (gemm.nvfp4_lm_head=fp8, #2156). One kernel
// family for n==1 decode, batched decode, ragged prefill and --perplexity: row bits never depend on n.
// Stays on GraphExecutor: an Inkling2 lookahead row takes its stored logits first.
bool GraphExecutor::lm_head_fp8_(const Tensor& h, Tensor& lg, cudaStream_t stream) {
    const FP8CacheEntry& e = wcache_.lm_head_fp8;
    if (e.weight.data == nullptr)
        return false;
    if (inkling_take_logits_(lg, stream))  // a row of an Inkling2 lookahead call: its logits exist
        return true;
    // Phase 4b may have freed the source head: no fallback exists past this point.
    IMP_CHECK(h.qtype == QType::F16 && lg.qtype == QType::F32,
              "FP8 LM head: hidden %s / logits %s, need F16 / F32", qtype_name(h.qtype),
              qtype_name(lg.qtype));
    const auto& cfg = model_->config();
    const int n = static_cast<int>(h.shape[0]);
    Tensor no = view_tokens(norm_out_, n);
    rmsnorm(h, model_->output_norm(), no, cfg.rms_norm_eps, stream, norm_w_off_);
    return gemv_fp8_rowscale_fp32(e.weight.data, e.d_row_scales, static_cast<const half*>(no.data),
                                  static_cast<float*>(lg.data), cfg.vocab_size, cfg.d_model, n, stream);
}

bool InklingRuntime::decode(half* h, size_t ld, const int* tables, int stride, cudaStream_t s) {
    const size_t N = row_slot.size();
    peer_f.clear(), peer_h.clear(), peer_pos.clear(), peer_ids.clear();
    bool ok = true;
    // A row its slot's stored lookahead call serves is a copy; one row left runs (and may draft) alone.
    const auto flush = [&] {
        if (peer_f.size() > 1 &&
            slots.front()->run_peers(peer_h, peer_f, peer_ids.data(), peer_pos.data(), s)) {
            ++batched_steps;
        } else {
            for (size_t r = 0; ok && r < peer_f.size(); ++r)
                ok = peer_f[r]->run(peer_h[r], 1, peer_pos[r], s, &peer_ids[r]);
        }
        peer_f.clear(), peer_h.clear(), peer_pos.clear(), peer_ids.clear();
    };
    for (size_t i = 0; ok && i < N; ++i) {
        InklingForward& f = *slots[static_cast<size_t>(row_slot[i])];
        f.set_table(tables + i * static_cast<size_t>(stride), stride, s);
        half* row = h + i * ld;
        if (N == 1 || !batch_rows || f.serves(pos[i], ids[i])) {
            ok = f.run(row, 1, pos[i], s, &ids[i]);
            continue;
        }
        peer_f.push_back(&f), peer_h.push_back(row), peer_pos.push_back(pos[i]), peer_ids.push_back(ids[i]);
        if (peer_f.size() == static_cast<size_t>(InklingForward::kGraphRows))
            flush();
    }
    if (ok)
        flush();
    return ok;
}

int InklingRuntime::bind_match(int req, std::span<const int32_t> tokens) {
    const int s = bind(req, tokens);
    return s < 0 ? -1 : slots[static_cast<size_t>(s)]->match(tokens);
}

// No bound slot is taken from its request: -1 fails the request.
int InklingRuntime::resume(int req, std::span<const int32_t> tokens, int offset, cudaStream_t s, bool& first,
                           const void* snap, bool snap_draft, bool* restored) {
    int slot = table.find(req);
    first = slot < 0 || resumed[static_cast<size_t>(slot)] != req;
    if (!first)
        return offset;  // a later chunk of the same prefill
    if (slot < 0)
        slot = bind(req, tokens);
    if (slot < 0)
        return -1;
    resumed[static_cast<size_t>(slot)] = req;
    InklingForward& f = *slots[static_cast<size_t>(slot)];
    const bool from_snap = snap && offset > 0 && f.match(tokens) < offset &&
                           f.restore(tokens, snap, offset, s, snap_draft);
    if (restored)
        *restored = from_snap;
    if (from_snap)
        return offset;
    return f.rewind(tokens, s, offset);
}

bool InklingRuntime::bind_kv(KVCache& kv) {
    if (slots.empty())
        return false;
    const InklingConfig& c = slots.front()->config();  // the weights the slots run (w in the engine)
    const InklingKvLayout l = inkling_kv_apps(c, kv.n_layers() > inkling_kv_apps(c, false).n_global);
    if (kv.accounting_only() || kv.qtype() != QType::F16 || kv.block_size() != kKVBlockSize ||
        kv.n_kv_heads() != c.n_kv_heads || kv.head_dim() != c.head_dim || kv.n_layers() != l.n_layers()) {
        IMP_LOG_ERROR(
            "inkling2_loop: the KV pool (%d layers, %s, %d-row blocks, %d x %d) is not the %d fp16 layers of "
            "16 rows x %d x %d the forward writes",
            kv.n_layers(), qtype_name(kv.qtype()), kv.block_size(), kv.n_kv_heads(), kv.head_dim(),
            l.n_layers(), c.n_kv_heads, c.head_dim);
        return false;
    }
    kv_k.clear(), kv_v.clear();
    for (int i = 0; i < l.n_layers(); ++i) {
        kv_k.push_back(static_cast<half*>(kv.k_ptr(i, 0)));
        kv_v.push_back(static_cast<half*>(kv.v_ptr(i, 0)));
    }
    draft_layer = l.draft_layer;
    for (auto& f : slots)
        if (!f->bind_kv(kv_k, kv_v))
            return false;
    IMP_LOG_INFO("inkling2_loop: %d full-attention applications%s read their K/V from the paged KV pool",
                 l.n_global, l.draft_layer >= 0 ? " and the draft's context" : "");
    return true;
}

// The checkpoint's draft model behind every slot's decode lookahead; without it (no mtp.safetensors,
// no FP8 view of the LM head, speculative.mtp_k = 0, no VRAM) the slots decode one row per step.
void GraphExecutor::inkling_attach_draft(cudaStream_t stream) {
    if (!inkling_ || inkling_->draft_tried)
        return;
    InklingRuntime& rt = *inkling_;
    rt.draft_tried = true;
    const Tensor& emb = model_->token_embedding();
    InklingHeadView head;
    head.vocab = model_->config().vocab_size;
    const bool region = inkling_slab_ && inkling_slab_->look_slots() > 0;
    if (!inkling_lookahead_ || rt.draft_layer < 0 || !region || emb.qtype != QType::F16 || !emb.data ||
        !gemm_.lm_head_fp8_view(head.w8, head.row_scales)) {
        IMP_LOG_INFO("inkling2_loop: decode lookahead off (%s)",
                     !inkling_lookahead_  ? "speculative.mtp_k = 0"
                     : rt.draft_layer < 0 ? "no draft layer in the KV pool"
                     : !region            ? "no lookahead region in the slab"
                                          : "needs an fp16 embedding table and the FP8 LM head");
        return;
    }
    auto w = std::make_shared<InklingDraftWeights>();
    if (!w->load(model_->inkling_dir, *vram_alloc_, rt.w.embed_norm, head, stream))
        return;
    rt.draft_w = w;
    // The first kInklingLookaheadSlots slots get a draft context: its full-context layer in the pool, its
    // local rings, the slot's lookahead planes and logits in the slot's lookahead region of the slab.
    const size_t dl = static_cast<size_t>(rt.draft_layer);
    int on = 0;
    for (size_t i = 0; i < rt.slots.size(); ++i) {
        const InklingLookRegion look = inkling_slab_->look(static_cast<int>(i));
        if (!look || look.l->vocab != head.vocab)
            break;
        InklingForward& slot = *rt.slots[i];
        auto d = std::make_shared<InklingDraft>();
        if (!d->init(*w, *vram_alloc_, rt.max_ctx, rt.cap, InklingForward::kSeg + InklingForward::kSlack,
                     /*own_kv=*/false, look) ||
            !d->bind_kv(rt.kv_k[dl], rt.kv_v[dl], slot.table()) ||
            !slot.enable_lookahead(d->hooks(), w->cfg.taps, static_cast<const half*>(emb.data), look))
            break;
        rt.drafts.push_back(std::move(d));
        rt.look_logits.push_back(look.at<float>(look.l->logits));
        rt.look_serial.push_back(-1);
        ++on;
    }
    IMP_LOG_INFO("inkling2_loop: decode lookahead on %d of %zu slots, %d drafts per step", on,
                 rt.slots.size(), w->cfg.block - 1);
}

}  // namespace imp
