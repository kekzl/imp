// forward_logits diagnostics: moved out of executor_forward.cu verbatim (bodies unchanged).
#include "exec/executor_forward_diag.h"

#include "core/cuda_errors.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/executor_debug.h"
#include "exec/forward_profile.h"
#include "exec/sparse_attn_select.h"
#include "memory/kv_cache.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace imp::forward_diag {

void ForwardProfile::begin(const DispatchPolicy& dp, int n_layers, cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (dp.diagnostics.profile)
        IMP_CUDA_CHECK_LOG(cudaStreamIsCapturing(stream, &capture));
    const bool do_profile = forward_profile_allowed(dp.diagnostics.profile, capture);
    static int profile_step_ = 0;
    bool profiling = do_profile;
    profile_idx = profiling ? profile_step_++ : 0;
    // Skip first 2 decode steps (warmup / graph capture attempt)
    active = profiling && (profile_idx >= 2);
    if (!active)
        return;
    // cudaEventDefault: timing enabled (needed by cudaEventElapsedTime).
    (void)ev_start.create(cudaEventDefault);
    (void)ev_emb.create(cudaEventDefault);
    (void)ev_lm.create(cudaEventDefault);
    ev_attn.resize(n_layers);
    ev_ffn.resize(n_layers);
    for (int i = 0; i < n_layers; i++) {
        (void)ev_attn[i].create(cudaEventDefault);
        (void)ev_ffn[i].create(cudaEventDefault);
    }
    IMP_CUDA_CHECK_LOG(cudaEventRecord(ev_start, stream));
}

void ForwardProfile::emb_done(cudaStream_t stream) {
    if (active)
        IMP_CUDA_CHECK_LOG(cudaEventRecord(ev_emb, stream));
}

void ForwardProfile::attn_done(int i, cudaStream_t stream) {
    if (active)
        IMP_CUDA_CHECK_LOG(cudaEventRecord(ev_attn[i], stream));
}

void ForwardProfile::ffn_done(int i, cudaStream_t stream) {
    if (active)
        IMP_CUDA_CHECK_LOG(cudaEventRecord(ev_ffn[i], stream));
}

// ---- Profile summary ----
void ForwardProfile::report(int n_layers, cudaStream_t stream) {
    static float acc_total = 0, acc_attn = 0, acc_ffn = 0, acc_lm = 0;
    if (!active)
        return;
    IMP_CUDA_CHECK_LOG(cudaEventRecord(ev_lm, stream));
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));

    ProfileElapsed elapsed;
    float t_emb = 0, t_lm = 0;
    float t_attn_total = 0, t_ffn_total = 0;
    elapsed(&t_emb, ev_start, ev_emb);

    cudaEvent_t prev = ev_emb;
    for (int i = 0; i < n_layers; i++) {
        float t_attn = 0, t_ffn = 0;
        elapsed(&t_attn, prev, ev_attn[i]);
        elapsed(&t_ffn, ev_attn[i], ev_ffn[i]);
        t_attn_total += t_attn;
        t_ffn_total += t_ffn;
        prev = ev_ffn[i];
    }
    elapsed(&t_lm, prev, ev_lm);

    float t_total = 0;
    elapsed(&t_total, ev_start, ev_lm);
    elapsed.report();
    acc_total += t_total;
    acc_attn += t_attn_total;
    acc_ffn += t_ffn_total;
    acc_lm += t_lm;

    int steps_profiled = profile_idx - 1;  // subtract warmup steps
    // Print every 32 steps
    if ((profile_idx & 31) == 0) {
        IMP_LOG_INFO(
            "PROFILE avg over %d steps: total=%.2fms  attn=%.2fms (%.0f%%)  "
            "ffn/moe=%.2fms (%.0f%%)  lm_head=%.2fms (%.0f%%)  "
            "(per-layer: attn=%.3fms  ffn=%.3fms)",
            steps_profiled, acc_total / steps_profiled, acc_attn / steps_profiled,
            100.0f * acc_attn / acc_total, acc_ffn / steps_profiled, 100.0f * acc_ffn / acc_total,
            acc_lm / steps_profiled, 100.0f * acc_lm / acc_total, acc_attn / steps_profiled / n_layers,
            acc_ffn / steps_profiled / n_layers);
    }

    // Cleanup handled by ProfileEvents RAII destructor.
}

void debug_dump_inputs(const InferenceState& state, int n, int decode_step) {
    if (!debug_forward_enabled())
        return;
    std::vector<int32_t> h_ids(n);
    IMP_CUDA_CHECK_LOG(
        cudaMemcpy(h_ids.data(), state.token_ids, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::string ids_line;
    for (int i = 0; i < n; i++) {
        ids_line += ' ';
        ids_line += std::to_string(h_ids[i]);
    }
    IMP_LOG_DEBUG("[DEBUG_FWD] [step=%d] input_tokens (%d):%s", decode_step, n, ids_line.c_str());
    // Dump positions
    std::vector<int> h_pos(n);
    IMP_CUDA_CHECK_LOG(cudaMemcpy(h_pos.data(), state.positions, n * sizeof(int), cudaMemcpyDeviceToHost));
    std::string pos_line;
    for (int i = 0; i < std::min(n, 30); i++) {
        pos_line += ' ';
        pos_line += std::to_string(h_pos[i]);
    }
    IMP_LOG_DEBUG("[DEBUG_FWD] [step=%d] positions (%d):%s", decode_step, n, pos_line.c_str());
}

// Binary dump: write the full FP16 hidden state to file
void dump_embedding_bin(const DispatchPolicy& dp, const Tensor& h, int n, int d_model, int decode_step,
                        cudaStream_t stream) {
    if (dp.diagnostics.dump_hidden_dir.empty())
        return;
    std::vector<half> h_buf(static_cast<int64_t>(n) * d_model);
    // `stream` is non-blocking: a bare cudaMemcpy read h before the lookup wrote it.
    if (debug_sync_d2h(h_buf.data(), h.data, h_buf.size() * sizeof(half), stream, "embed dump")) {
        char fname[256];
        snprintf(fname, sizeof(fname), "/tmp/imp_embed_step%d.bin", decode_step);
        FILE* f = fopen(fname, "wb");
        if (f) {
            fwrite(h_buf.data(), sizeof(half), h_buf.size(), f);
            fclose(f);
        }
        IMP_LOG_DEBUG("[DUMP_BIN] Wrote %s (%zu halfs)", fname, h_buf.size());
    }
}

// hidden_[n] after the attention / GDN / SSM block. view_hidden(n) == view_tokens(h, n): h is hidden_[n].
void debug_after_mixer(const GraphExecutor& ex, int i, int n, int decode_step, bool gdn, bool ssm, bool attn,
                       cudaStream_t stream) {
    char buf[64];
    snprintf(buf, sizeof(buf), "[step=%d] after_layer%02d_%s", decode_step, i,
             gdn    ? "gdn"
             : ssm  ? "ssm"
             : attn ? "attn"
                    : "none");
    debug_tensor_stats_all(buf, ex.view_hidden(n), stream);
    const bool dump_this_layer = debug_forward_enabled();
    if (dump_this_layer) {
        char rbuf[64];
        snprintf(rbuf, sizeof(rbuf), "[step=%d] attn_out-%d", decode_step, i);
        debug_tensor_rows(rbuf, ex.view_hidden(n), stream);
    }
}

// hidden_[n] after the FFN / MoE block, plus the per-layer binary dump.
void debug_after_ffn(const GraphExecutor& ex, int i, int n, int decode_step, bool moe, bool dense_ffn,
                     int d_model, cudaStream_t stream) {
    char buf[64];
    snprintf(buf, sizeof(buf), "[step=%d] after_layer%02d_%s", decode_step, i,
             moe ? "moe" : (dense_ffn ? "ffn" : "no_ffn"));
    debug_tensor_stats_all(buf, ex.view_hidden(n), stream);
    const bool dump_this_layer = debug_forward_enabled();
    if (dump_this_layer) {
        char rbuf[64];
        snprintf(rbuf, sizeof(rbuf), "[step=%d] moe_out-%d", decode_step, i);
        debug_tensor_rows(rbuf, ex.view_hidden(n), stream);
    }

    // Binary dump of the full hidden state for diffing builds/quantizations
    // layer by layer. dump_hidden_dir="<path>" -> layers 0/5/15/29; "all" ->
    // every layer. Keys off its own diagnostics switch only, independent of
    // arch-specific branches, so every model (not just Gemma-4) gets dumps.
    {
        const std::string& dh = ex.dispatch_policy().diagnostics.dump_hidden_dir;
        if (!dh.empty() && (dh == "all" || i == 0 || i == 5 || i == 15 || i == 29)) {
            std::vector<half> h_buf(static_cast<size_t>(n) * d_model);
            const bool read_ok = debug_sync_d2h(h_buf.data(), ex.view_hidden(n).data,
                                                h_buf.size() * sizeof(half), stream, "layer dump");
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/imp_L%02d_step%d_n%d.bin", dh == "all" ? "/tmp" : dh.c_str(),
                     i, decode_step, n);
            if (FILE* f = read_ok ? fopen(fname, "wb") : nullptr) {
                fwrite(h_buf.data(), sizeof(half), h_buf.size(), f);
                fclose(f);
            }
        }
    }
}

// Debug readback of layer i's out-scale and the first 8 hidden values (decode only).
void debug_layer_out_scale(const GraphExecutor& ex, const Tensor& scale, int i, int n, int decode_step,
                           cudaStream_t stream) {
    half h_scale;
    if (debug_d2h_async(&h_scale, scale.data, sizeof(half), stream, "out_scale") && (i == 0 || i == 29))
        IMP_LOG_DEBUG("[DEBUG_FWD] L%d_out_scale = %.6f", i, __half2float(h_scale));
    // Dump FP16 hidden after scale for all layers (decode only)
    half h_tmp[8];
    if (n == 1 && debug_forward_enabled() &&
        debug_d2h_async(h_tmp, ex.view_hidden(n).data, 8 * sizeof(half), stream, "layer dump")) {
        IMP_LOG_DEBUG("[DUMP] step=%d L%02d h=[%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f]", decode_step, i,
                      __half2float(h_tmp[0]), __half2float(h_tmp[1]), __half2float(h_tmp[2]),
                      __half2float(h_tmp[3]), __half2float(h_tmp[4]), __half2float(h_tmp[5]),
                      __half2float(h_tmp[6]), __half2float(h_tmp[7]));
    }
}

// Sparse decode attention: batched key min/max update, all KV layers in
// one launch, for every forward that wrote KV (decode, spec verify,
// prefill chunks alike) - the per-layer inline form this replaced cost
// serving prefill wall. Selection runs at decode time only, so
// end-of-chunk updates keep metadata complete before the first decode step.
void update_sparse_key_minmax(const InferenceState& state, cudaStream_t stream) {
    if (state.kv_cache != nullptr && state.kv_cache->key_minmax_enabled() && state.block_tables != nullptr &&
        state.n_tokens > 0) {
        KVCache* kvc = state.kv_cache;
        const int n_kv = kvc->n_layers();
        const int64_t k_stride = (n_kv > 1) ? static_cast<char*>(kvc->k_ptr(1, 0)) -
                                                  static_cast<char*>(kvc->k_ptr(0, 0))
                                            : 0;
        const int64_t mm_stride = (n_kv > 1) ? static_cast<char*>(kvc->key_minmax_ptr(1, 0)) -
                                                   static_cast<char*>(kvc->key_minmax_ptr(0, 0))
                                             : 0;
        // NVFP4 keys are packed nibbles plus a parallel UE4M3 group-scale
        // region; both are needed to reconstruct a key value. Null for the
        // other dtypes, which carry no scale pool.
        void* const k_sc = kvc->k_scale_ptr(0, 0);
        const int64_t sc_stride = (k_sc != nullptr && n_kv > 1)
                                      ? static_cast<char*>(kvc->k_scale_ptr(1, 0)) - static_cast<char*>(k_sc)
                                      : 0;
        sparse_update_key_minmax_all_layers({.cache_dtype = kvc->qtype(),
                                             .k_base = kvc->k_ptr(0, 0),
                                             .k_layer_stride_bytes = k_stride,
                                             .k_scale_base = k_sc,
                                             .sc_layer_stride_bytes = sc_stride,
                                             .minmax_base = kvc->key_minmax_ptr(0, 0),
                                             .mm_layer_stride_bytes = mm_stride,
                                             .positions = state.positions,
                                             .block_tables = state.block_tables,
                                             .seq_offsets = state.seq_offsets,
                                             .n_layers = n_kv,
                                             .n_kv_heads = kvc->n_kv_heads(),
                                             .head_dim = kvc->head_dim(),
                                             .block_size = kvc->block_size(),
                                             .n_tokens = state.n_tokens,
                                             .max_blocks_per_seq = state.max_blocks_per_seq,
                                             .n_sequences = state.n_sequences,
                                             .stream = stream});
    }
}

namespace {
// [DUMP_GDN] readback: sync, then each layer's FP32 state. false = ERROR logged, the pass is not written.
bool read_gdn_state(SSMState& ssm, int seq, int n_layers, size_t layer_bytes, float* dst,
                    cudaStream_t stream) {
    if (!debug_cuda_ok(cudaStreamSynchronize(stream), "DUMP_GDN"))
        return false;
    const size_t per_layer = layer_bytes / sizeof(float);
    for (int l = 0; l < n_layers; l++)
        if (!debug_cuda_ok(cudaMemcpy(dst + (l * per_layer), ssm.h_state(seq, l), layer_bytes,
                                      cudaMemcpyDeviceToHost),
                           "DUMP_GDN"))
            return false;
    return true;
}
}  // namespace

// Gated-DeltaNet recurrent-state dump: state is FP32 by the checkpoint's
// own contract (mamba_ssm_dtype) because a downcast diverges quietly over
// tens of thousands of tokens, which final logits alone can't distinguish
// from a healthy state. gdn_state.npy holds the LAST pass;
// gdn_state_stats.jsonl appends one line (RMS, non-finite count) per pass,
// the drift curve. Skipped under graph capture, same reason as the logit dump.
void dump_gdn_state(const DispatchPolicy& dp, const InferenceState& state, int n, cudaStream_t stream) {
    if (dp.diagnostics.dump_gdn_state_dir.empty() || state.ssm_state == nullptr || state.ssm_seq_id < 0)
        return;
    cudaStreamCaptureStatus gcap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &gcap) != cudaSuccess)
        gcap = cudaStreamCaptureStatusNone;
    if (gcap != cudaStreamCaptureStatusNone || state.ssm_state->h_dtype() != QType::F32)
        return;
    const std::string& gdir = dp.diagnostics.dump_gdn_state_dir;
    const int n_gdn = state.ssm_state->n_ssm_layers();
    const size_t hb = state.ssm_state->h_bytes();
    const int per_layer = static_cast<int>(hb / sizeof(float));
    static int gdn_pass = 0;
    std::vector<float> all(static_cast<size_t>(n_gdn) * per_layer);
    if (!read_gdn_state(*state.ssm_state, state.ssm_seq_id, n_gdn, hb, all.data(), stream))
        return;  // pass not written, gdn_pass not advanced
    double ss = 0.0;
    float mn = all.empty() ? 0.0f : all[0], mx = mn;
    size_t nonfinite = 0;
    for (float v : all) {
        if (!std::isfinite(v)) {
            nonfinite++;
            continue;
        }
        ss += static_cast<double>(v) * v;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    const double rms = all.empty() ? 0.0 : std::sqrt(ss / static_cast<double>(all.size()));
    write_npy_fp32((gdir + "/gdn_state.npy").c_str(), all.data(), n_gdn, per_layer);
    if (FILE* jf = fopen((gdir + "/gdn_state_stats.jsonl").c_str(), "a")) {
        fprintf(jf,
                "{\"pass\":%d,\"in_tokens\":%d,\"layers\":%d,\"per_layer\":%d,"
                "\"rms\":%.8g,\"min\":%.8g,\"max\":%.8g,\"nonfinite\":%zu}\n",
                gdn_pass, n, n_gdn, per_layer, rms, static_cast<double>(mn), static_cast<double>(mx),
                nonfinite);
        fclose(jf);
    }
    IMP_LOG_INFO("[DUMP_GDN] pass=%d in=%d layers=%d rms=%.6g min=%.4g max=%.4g nonfinite=%zu", gdn_pass, n,
                 n_gdn, rms, static_cast<double>(mn), static_cast<double>(mx), nonfinite);
    gdn_pass++;
}

}  // namespace imp::forward_diag
