// /v1/embeddings on the decoder path (#1005): request preparation, per-chunk pooling, finish.
// Mean pooling sums the final-norm state of every chunk; last-token embedders
// (ModelConfig::embed_last_token_pool, Qwen3-Embedding) pool the final-norm state of the appended end token
// on the last chunk only. Also the rerank score read and the encoder embedder (#836).

#include "runtime/output/output_capture.h"
#include "runtime/request.h"
#include "compute/encoder_forward.h"
#include "core/tensor.h"
#include "exec/executor.h"
#include "memory/mem_account.h"
#include "model/model.h"
#include "core/cuda_errors.h"
#include "core/logging.h"

#include <algorithm>
#include <vector>

namespace imp {

void EncoderWorkspaceDeleter::operator()(EncoderWorkspace* ws) const noexcept { delete ws; }

void OutputCapture::embed_prepare(Request& req) const {
    const int32_t eos = svc_.model->config().embed_append_token;
    if (req.embedding_request && eos >= 0 && (req.input_tokens.empty() || req.input_tokens.back() != eos))
        req.input_tokens.push_back(eos);  // HF TemplateProcessing appends it; encode() does not
}

void OutputCapture::embed_accumulate_chunk(Request& req, int chunk_len, cudaStream_t stream,
                                           bool last_chunk) {
    const Model& model = *svc_.model;
    const bool last_token = model.config().embed_last_token_pool;
    if (last_token && !last_chunk)
        return;
    const int d_model = static_cast<int>(model.config().d_model);
    if (!d_embed_pool_scratch_) {
        d_embed_pool_scratch_ = VramOwned<float>(svc_.vram, static_cast<size_t>(d_model),
                                                 "embed_pool_scratch");
        if (!d_embed_pool_scratch_) {
            IMP_LOG_ERROR("VRAMAllocator failed for embed pool scratch (%d floats)", d_model);
            return;
        }
    }
    if (last_token)
        svc_.executor->pool_hidden_last(chunk_len, d_embed_pool_scratch_.get(), stream);
    else
        svc_.executor->pool_hidden_sum(chunk_len, d_embed_pool_scratch_.get(), stream);
    std::vector<float> partial(d_model);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(partial.data(), d_embed_pool_scratch_.get(),
                                       static_cast<size_t>(d_model) * sizeof(float), cudaMemcpyDeviceToHost,
                                       stream));
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    if (req.embedding_out.empty())
        req.embedding_out.assign(d_model, 0.0f);
    for (int d = 0; d < d_model; d++)
        req.embedding_out[d] += partial[d];
}

void OutputCapture::embed_finish(Request& req) const {
    const size_t total = req.input_tokens.size();
    if (svc_.model->config().embed_last_token_pool || total == 0 || req.embedding_out.empty())
        return;
    const float inv = 1.0f / static_cast<float>(total);
    for (float& v : req.embedding_out)
        v *= inv;
}

void OutputCapture::score_capture(Request& req, const Tensor& logits, cudaStream_t stream) {
    if (req.score_token_ids.empty() || logits.data == nullptr)
        return;
    // logits is [n_rows, vocab]; a cross-encoder's verdict lives at the LAST
    // position, which is the row the sampler would have used.
    const int64_t n_rows = logits.ndim >= 2 ? logits.shape[0] : 1;
    const int64_t vocab = logits.ndim >= 2 ? logits.shape[1] : logits.shape[0];
    const float* last_row = static_cast<const float*>(logits.data) +
                            (static_cast<size_t>(n_rows - 1) * static_cast<size_t>(vocab));
    req.score_out.assign(req.score_token_ids.size(), 0.0f);
    // One D2H per id: the ids are a handful (yes/no), so a full-row copy would
    // move 600 KB to read 8 bytes.
    for (size_t i = 0; i < req.score_token_ids.size(); i++) {
        const int32_t id = req.score_token_ids[i];
        if (id < 0 || id >= static_cast<int32_t>(vocab))
            continue;
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(&req.score_out[i], last_row + id, sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
}

bool OutputCapture::init_encoder() {
    Model& model = *svc_.model;
    const cudaStream_t stream = svc_.decode_stream;
    auto ews = std::make_unique<imp::EncoderWorkspace>();
    int cap = model.config_.max_seq_len > 0 ? model.config_.max_seq_len : 2048;
    if (svc_.rt.max_seq_len > 0)
        cap = std::min(cap, svc_.rt.max_seq_len);
    if (!imp::encoder_workspace_init(*ews, model, cap, stream))
        return false;
    const size_t pool_before = release_on_free_pool_reserved(ReleasePool::Q8Sources);
    const int dropped = imp::encoder_drop_sources(model, stream);
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    IMP_LOG_INFO("encoder: freed %d projection sources (Q8 release pool %.1f -> %.1f MiB)", dropped,
                 pool_before / 1048576.0, release_on_free_pool_reserved(ReleasePool::Q8Sources) / 1048576.0);
    encoder_ws_.reset(ews.release());
    IMP_LOG_INFO("Encoder embedder ready (arch=%s, max_tokens=%d, d=%d)", model_arch_name(model.config_.arch),
                 cap, model.config_.d_model);
    return true;
}

bool OutputCapture::encoder_embed(std::span<const int32_t> tokens, std::vector<float>& out) {
    if (encoder_ws_ == nullptr || !svc_.model) {
        IMP_LOG_ERROR("encoder_embed: no encoder workspace (not an encoder model?)");
        return false;
    }
    auto* ews = encoder_ws_.get();
    out.resize(svc_.model->config_.d_model);
    return imp::encoder_embed(*svc_.model, *ews, tokens, out.data(), svc_.decode_stream);
}

int OutputCapture::encoder_max_tokens() const { return encoder_ws_ ? encoder_ws_->max_tokens : 0; }

void OutputCapture::free_encoder() {
    // Encoder embedder workspace cleanup (#836)
    if (encoder_ws_) {
        imp::encoder_workspace_free(*encoder_ws_);
        encoder_ws_.reset();
    }
}

}  // namespace imp
